"""Sequential orchestrator for the MuJoCo sim + stretch flow.

Runs the scene object by object (instead of batch_runner.process_scene's
whole-scene stages):

    0. Load scene (meshes, plane, walls, gemini) via the existing SceneLoader.
       `gemini` + `walls` + `floor` form the static environment.
    For each dynamic object in mask-lifted lowest-height order:
       1. Place (load mesh from input exp).
       2. Pen-resolve against (env + frozen_statics).
       3. Sim (freeze-on-first-contact, grace from contact) → l2c_settled_1.
       4. Stretch (optional) → write stretched GLB + pkl under output_exp/final/.
       5. Pen-resolve on stretched (only if stretched).
       6. Sim on stretched (only if stretched) → l2c_final.
       7. Freeze: reload the post-stretch object from output_exp/final/ as a
          static collider for subsequent iterations.

Writes:
  - {output_exp}/physics_output/{scene}_transforms.npy
  - {output_exp}/physics_output/{scene}_result.json (truncated)
  - {output_exp}/physics_output/{scene}_pose_record.npz (concatenated, NaN-padded)
  - {output_exp}/physics_output/{scene}_sequential_meta.json
  - {output_exp}/physics_initialization.json  (unless --disable-stretch)
  - {output_exp}/final/{obj_id}/optimized_mesh.glb + .pkl (unless --disable-stretch)
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set

import numpy as np

from core.simulator import PhysicsSimulator, ObjectPose, FirstContactRecord
from core.pose_recorder import PoseRecorder
from core.transform_utils import (
    compose_l2c_after_physics,
    get_world_rotation,
    save_transforms,
)
from sim_config.physics_config import PhysicsConfig
from sim_config.scene_config import PlaneParams
from sim_data.mesh_loader import LoadedMesh, MeshLoader
from sim_data.scene_loader import SceneData

from sequential.mask_ordering import compute_order
from sequential.single_resolver import SingleObjectPenetrationResolver, SingleResolveResult
from sequential.stretcher import Stretcher, StretchConfig, StretchResult
from sequential.pose_concat import ConcatenatedPoseRecorder
from sequential.init_json_writer import write_physics_initialization


@dataclass
class SequentialOptions:
    disable_stretch: bool = False
    # bbox_bottom uses the fitter-adjusted world bbox min projected onto up_dir
    # (consistent with penetration_resolver). mask_lift orders by the lowest
    # lifted mask point, which is sensitive to mask-boundary leakage and occlusion.
    order_strategy: str = "bbox_bottom"            # "mask_lift" | "bbox_bottom"
    mask_source_dir: Optional[Path] = None         # dir containing raw_mask.jpg per object
    mask_lift_depth_percentile_clip: float = 10.0  # drop bottom/top N% of depth before lifting
    # Prepend wall-touching objects to the ordering (far-first by input-camera Z)
    # to avoid foreground objects blocking wall-touching objects' escape paths.
    # Detected via pre-flight mj_forward on each mesh vs. walls; floor-only
    # contacts are intentionally excluded.
    prepend_wall_touching: bool = True
    wall_touching_margin: float = 0.01  # 10mm, matches enhanced resolver
    resolver_mode: str = "enhanced"
    disable_penetration_resolve: bool = False
    freeze_after_penetration: bool = False
    env_priority_adjustment: bool = False
    rotation_threshold: float = 45.0
    record_poses: bool = True
    pose_record_every: int = 5
    include_gemini_in_simulation: bool = False
    coacd_threshold: float = 0.05
    gemini_coacd_threshold: float = 0.02
    cache_dir_name: str = "coacd_cache"
    coacd_precompute_dir: Optional[Path] = None
    coacd_require_cache: bool = True
    # View-aligned penetration resolver.
    # Default OFF: when None, the resolver runs the existing weighted-mean
    # path with zero overhead. When set, runner builds a RenderContext at
    # scene entry and threads it to SingleObjectPenetrationResolver.
    view_aligned_config: Optional[object] = None  # ViewAlignedConfig
    no_wall_hang: bool = False
    save_stage_finals: bool = False
    plane_subdir: Optional[str] = None
    resample_config: Optional[object] = None  # ResampleIntegrationConfig


@dataclass
class _PerObjectResult:
    obj_id: str
    obj_name: str
    l2c_initial: np.ndarray                        # pre-pen-resolve
    l2c_adjusted_1: np.ndarray                     # post pen-1
    l2c_settled_1: np.ndarray                      # post sim-1
    l2c_final: np.ndarray                          # final (= settled_1 if no stretch, else settled_2)
    stretch: Optional[StretchResult] = None
    pen_resolve_1: Optional[SingleResolveResult] = None
    pen_resolve_2: Optional[SingleResolveResult] = None
    first_contact: Optional[FirstContactRecord] = None
    reject_rollback_1: Optional[dict] = None
    reject_rollback_2: Optional[dict] = None
    resample: Optional[dict] = None
    wall_clock_sec: float = 0.0

    # Source for the frozen-static hand-off to the next iteration. These are
    # in-memory pointers only — settled GLB/pkl files are not re-read from
    # disk for frozen statics.
    #   frozen_source_mesh: the LoadedMesh whose `convex_part_paths` we want to
    #       reuse (stretched mesh if stretch ran, else the original dynamic_mesh).
    #   l2c_coacd_bake: the l2c that was passed into `decompose_mesh` when
    #       `frozen_source_mesh.convex_part_paths` were written. Needed so the
    #       frozen static's body.pos/quat can encode the rigid delta from CoACD
    #       bake pose → l2c_final.
    frozen_source_mesh: Optional[LoadedMesh] = None
    l2c_coacd_bake: Optional[np.ndarray] = None


def _resolve_obj_id_to_mask_map(
    scene_dir: Path,
    mask_source_dir: Path,
    dynamic_meshes,
    stage_stem: str,
    verbose: bool = True,
) -> Dict[str, Path]:
    """Map fitter obj_id → raw_mask.jpg path using mesh_mapping.json.

    In NVS mode (the standard pipeline) fitter obj_id = output_idx + 1, but
    the raw-mask folder under ``{stage_stem}/meshes/`` is indexed by
    ``output_idx``. We consult ``mesh_mapping.json`` to resolve the correct
    folder per dynamic mesh. If the mapping is missing we fall back to
    direct name matching (GT-mode convention: folder == obj_id).
    """
    import json as _json

    out: Dict[str, Path] = {}
    mapping_path = scene_dir / stage_stem / "meshes" / "mesh_mapping.json"
    mapping_loaded = False
    obj_id_to_output_idx: Dict[int, int] = {}
    if mapping_path.exists():
        try:
            mapping = _json.load(open(mapping_path, "r"))
            for e in mapping.get("meshes", []):
                output_idx = int(e["output_idx"])
                # NVS mode: fitter_obj_id = output_idx + 1. This matches the
                # convention SceneLoader._load_gemini_mesh_names uses.
                fitter_obj = output_idx + 1
                obj_id_to_output_idx[fitter_obj] = output_idx
            mapping_loaded = True
        except Exception as e:  # pragma: no cover — defensive
            if verbose:
                print(f"  [mask_ordering] could not read mesh_mapping.json: {e}")

    for mesh in dynamic_meshes:
        obj_id_str = Path(mesh.glb_path).parent.name
        try:
            obj_id_int = int(obj_id_str)
        except ValueError:
            continue
        # 1) explicit mapping (NVS mode): fitter_id → output_idx → folder
        if mapping_loaded and obj_id_int in obj_id_to_output_idx:
            folder = str(obj_id_to_output_idx[obj_id_int])
            p = mask_source_dir / folder / "raw_mask.jpg"
            if p.exists():
                out[obj_id_str] = p
                continue
        # 2) NVS-without-mapping heuristic: folder = obj_id - 1
        p_shift = mask_source_dir / str(obj_id_int - 1) / "raw_mask.jpg"
        if p_shift.exists():
            out[obj_id_str] = p_shift
            continue
        # 3) GT-mode direct match: folder == obj_id
        p_direct = mask_source_dir / obj_id_str / "raw_mask.jpg"
        if p_direct.exists():
            out[obj_id_str] = p_direct
            continue

    if verbose:
        resolved = sum(1 for _ in out.values())
        print(f"  [mask_ordering] mask-path mapping resolved for {resolved}/{len(dynamic_meshes)} "
              f"dynamic meshes (source: {'mesh_mapping.json' if mapping_loaded else 'heuristic'})")
    return out


def _apply_pen_delta_to_l2c(l2c_pre: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Add a world-space translation delta to an l2c without mutating inputs.

    Matches the pattern in :func:`batch_runner.process_scene` where the
    pen-resolver's adjustment is propagated into `mesh.l2c_initial` so
    downstream transforms reflect the adjusted start pose.
    """
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = np.asarray(delta, dtype=np.float64)
    return T @ l2c_pre


def _quat_wxyz_from_R(R_mat: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation as _R
    q_xyzw = _R.from_matrix(R_mat).as_quat()
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)


def _make_frozen_static(
    source_mesh: LoadedMesh,
    l2c_final: np.ndarray,
    l2c_coacd_bake: np.ndarray,
) -> LoadedMesh:
    """Build a static LoadedMesh positioned at ``l2c_final`` without re-running
    CoACD or writing anything to disk.

    The CoACD parts on disk (``source_mesh.convex_part_paths``) were transformed
    via ``l2c_coacd_bake`` at load time. For a MuJoCo static body, we can shift
    them to ``l2c_final`` by stamping the rigid delta ``M = l2c_final @
    inv(l2c_coacd_bake)`` onto ``initial_position / initial_rotation`` — the
    MJCF builder wires those fields straight into ``body.pos / body.quat``.

    ``M`` is assumed to be SE(3) (translation + rotation). Anisotropic scale is
    already baked into both l2c's matching columns so ``M`` comes out with unit
    column norms to within numerical noise.
    """
    from dataclasses import replace as _dc_replace

    M = np.asarray(l2c_final, dtype=np.float64) @ np.linalg.inv(
        np.asarray(l2c_coacd_bake, dtype=np.float64)
    )
    R_mat = M[:3, :3]
    # Normalize column-wise to strip residual scale noise before quaternion conv.
    col_norms = np.linalg.norm(R_mat, axis=0)
    col_norms = np.where(col_norms < 1e-12, 1.0, col_norms)
    R_mat = R_mat / col_norms
    quat = _quat_wxyz_from_R(R_mat)
    t_vec = np.asarray(M[:3, 3], dtype=np.float64)

    return _dc_replace(
        source_mesh,
        name=f"{source_mesh.name}__frozen",
        initial_position=t_vec,
        initial_rotation=quat,
        l2c_initial=np.asarray(l2c_final, dtype=np.float64),
    )


class SequentialRunner:
    """Object-by-object sim + stretch driver."""

    def __init__(
        self,
        physics_config: PhysicsConfig,
        stretch_config: StretchConfig,
        options: SequentialOptions,
        verbose: bool = True,
        vlm_friction_priority: bool = True,
    ):
        self.physics_config = physics_config
        self.stretch_cfg = stretch_config
        self.options = options
        self.verbose = verbose
        # Forwarded to PhysicsSimulator → MJCFBuilder. See mjcf_builder docstring.
        self.vlm_friction_priority = vlm_friction_priority

    def _log(self, msg: str):
        if self.verbose:
            print(msg, flush=True)

    @staticmethod
    def _derive_stage_stem(scene_dir: Path, mask_source_dir: Path) -> str:
        """Return the ``stage2_input*`` directory name derived from the mask
        source. Matches ``SceneLoader._derive_stage_stem`` convention."""
        try:
            rel = Path(mask_source_dir).resolve().relative_to(Path(scene_dir).resolve())
        except ValueError:
            rel = Path(mask_source_dir)
        for part in rel.parts:
            if part.startswith("stage2_input"):
                return part
        return "stage2_input_v2"

    @staticmethod
    def _mirror_planes(scene_dir: Path, plane_subdir: Optional[str], exp_dir: Path) -> None:
        """Attach the source planes/ directory to an ablation materialization dir.

        Opt-in; the default sequential output does not include planes/.
        """
        if not plane_subdir:
            return
        src = scene_dir / plane_subdir
        dst = exp_dir / "planes"
        if not src.exists():
            return
        exp_dir.mkdir(parents=True, exist_ok=True)
        if dst.exists() or dst.is_symlink():
            if dst.is_symlink() or dst.is_file():
                dst.unlink()
            else:
                shutil.rmtree(dst)
        try:
            dst.symlink_to(src.resolve(), target_is_directory=True)
        except OSError:
            shutil.copytree(src, dst)

    def _stage_final_dirs(self, scene_data: SceneData, output_exp_dir: Path) -> Dict[str, Path]:
        if not self.options.save_stage_finals:
            return {}
        names = ("presim", "postsim1", "stretch", "postsim2")
        out = {
            name: output_exp_dir.parent / f"{output_exp_dir.name}_{name}"
            for name in names
        }
        for exp_dir in out.values():
            (exp_dir / "final").mkdir(parents=True, exist_ok=True)
            self._mirror_planes(scene_data.data_dir, self.options.plane_subdir, exp_dir)
        return out

    def _write_stage_snapshot(
        self,
        stage_final_dirs: Dict[str, Path],
        stage: str,
        obj_id: str,
        source_glb: Path,
        source_pkl: Path,
        l2c_orig: np.ndarray,
        l2c_stage: np.ndarray,
    ) -> None:
        exp_dir = stage_final_dirs.get(stage)
        if exp_dir is None:
            return
        obj_dir = exp_dir / "final" / str(obj_id)
        obj_dir.mkdir(parents=True, exist_ok=True)
        self._write_settled_pkl(
            obj_dir=obj_dir,
            l2c_settled=np.asarray(l2c_stage, dtype=np.float64),
            source_pkl=source_pkl,
        )
        self._write_settled_glb(
            obj_dir=obj_dir,
            source_glb=source_glb,
            l2c_orig=np.asarray(l2c_orig, dtype=np.float64),
            l2c_settled=np.asarray(l2c_stage, dtype=np.float64),
        )

    # ------------------------------------------------------------------
    # Main entry
    # ------------------------------------------------------------------
    def process_scene(
        self,
        scene_data: SceneData,
        mesh_loader: MeshLoader,
        output_exp_dir: Path,
        output_sim_subdir: str = "physics_output",
    ) -> Dict:
        """Run the full sequential cycle and write outputs for one scene.

        Returns a summary dict (for callers that want to log per-scene status).
        """
        scene_id = scene_data.scene_id
        plane = scene_data.plane
        gravity_p3d = plane.gravity_direction
        up_dir = -gravity_p3d

        input_exp_dir = scene_data.output_dir  # we will override output
        # The SceneLoader sets output_dir to spec.output_dir (usually
        # {input_exp}/{physics_output}). We ignore it and use our own.
        sim_out_dir = output_exp_dir / output_sim_subdir
        sim_out_dir.mkdir(parents=True, exist_ok=True)
        final_out_dir = output_exp_dir / "final"
        final_out_dir.mkdir(parents=True, exist_ok=True)

        # --- Partition meshes ------------------------------------------
        gemini_names: Set[str] = set(scene_data.gemini_mesh_names) if not self.options.include_gemini_in_simulation else set()
        all_meshes = list(scene_data.meshes)
        env_gemini: List[LoadedMesh] = [m for m in all_meshes if m.name in gemini_names]
        dynamic_candidates: List[LoadedMesh] = [m for m in all_meshes if m.name not in gemini_names]

        self._log(
            f"\n[SEQ] scene={scene_id}: {len(dynamic_candidates)} dynamic, "
            f"{len(env_gemini)} gemini-static, {len(scene_data.wall_meshes)} walls"
        )

        if not dynamic_candidates:
            self._log("[SEQ] No dynamic objects — skipping scene")
            return {"scene_id": scene_id, "status": "skipped_no_dynamic", "num_processed": 0}

        # --- Order objects ---------------------------------------------
        # Step A: optionally split off the wall-touching subset and place them
        # first (far-first by input-camera Z). This is orthogonal to
        # --order-strategy and applied as a pre-pend only; remaining objects
        # follow the existing strategy unchanged.
        wall_touching_names: Set[str] = set()
        if self.options.prepend_wall_touching and scene_data.wall_meshes:
            from sequential.wall_contact_check import find_wall_touching
            wall_touching_names = find_wall_touching(
                dynamic_meshes=dynamic_candidates,
                plane=plane,
                physics_config=self.physics_config,
                wall_meshes=scene_data.wall_meshes,
                wall_collision_part_paths=scene_data.wall_collision_part_paths,
                contact_margin=self.options.wall_touching_margin,
                verbose=self.verbose,
            )
            if wall_touching_names:
                self._log(
                    f"[SEQ] wall-touching subset "
                    f"({len(wall_touching_names)}/{len(dynamic_candidates)}): "
                    f"{sorted(wall_touching_names)}"
                )
            else:
                self._log("[SEQ] wall-touching subset: (empty)")

        wall_set = [m for m in dynamic_candidates if m.name in wall_touching_names]
        rest_set = [m for m in dynamic_candidates if m.name not in wall_touching_names]

        # Wall subset: far-first (descending P3D-world center-of-mass Z),
        # tie-break on obj_id lex order for determinism.
        wall_sorted = sorted(
            wall_set,
            key=lambda m: (-float(m.center_of_mass[2]), Path(m.glb_path).parent.name),
        )
        wall_order_ids = [Path(m.glb_path).parent.name for m in wall_sorted]
        if wall_sorted:
            self._log("[SEQ] wall-order (far-first by Z):")
            for m in wall_sorted:
                self._log(f"    obj_id={Path(m.glb_path).parent.name} "
                          f"name={m.name} Z={float(m.center_of_mass[2]):+.4f}")

        # Step B: existing strategy on the remaining objects.
        if self.options.order_strategy == "mask_lift":
            self._log(
                "[SEQ][WARN] order_strategy=mask_lift is flagged as UNRELIABLE. "
                "Mask-boundary leakage + partial occlusions cause the lifted "
                "PCD's lowest-point to diverge from the object's true lowest "
                "world height, even with depth percentile clipping. The default "
                "is now `bbox_bottom` (fitter-adjusted world bbox min along "
                "up_dir). Use `--order-strategy bbox_bottom` for reliable order."
            )
        if self.options.order_strategy == "mask_lift" and self.options.mask_source_dir is not None:
            # Resolve per-object mask path via mesh_mapping.json. In NVS mode
            # fitter obj_id = output_idx + 1 (so the folder name under
            # {stage_stem}/meshes/ differs from obj_id by 1), and a naive
            # {mask_source}/{obj_id}/ lookup would point at the wrong mask.
            obj_id_to_mask_path = _resolve_obj_id_to_mask_map(
                scene_dir=scene_data.data_dir,
                mask_source_dir=self.options.mask_source_dir,
                dynamic_meshes=rest_set,
                stage_stem=self._derive_stage_stem(
                    scene_data.data_dir,
                    self.options.mask_source_dir,
                ),
                verbose=self.verbose,
            )
            order_results = compute_order(
                scene_dir=scene_data.data_dir,
                mask_source_dir=self.options.mask_source_dir,
                dynamic_meshes=rest_set,
                up_dir=up_dir,
                verbose=self.verbose,
                obj_id_to_mask_path=obj_id_to_mask_path,
                depth_percentile_clip=self.options.mask_lift_depth_percentile_clip,
            )
            rest_order_ids = [r.obj_id for r in order_results]
        else:
            # Bbox-bottom fallback (stable, deterministic)
            sorted_by_bbox = sorted(
                rest_set,
                key=lambda m: (float(np.dot(m.bounding_box_min, up_dir)), Path(m.glb_path).parent.name),
            )
            rest_order_ids = [Path(m.glb_path).parent.name for m in sorted_by_bbox]

        obj_order = wall_order_ids + rest_order_ids
        # Save for meta dump.
        self._wall_touching_names_this_scene: Set[str] = set(wall_touching_names)

        mesh_by_obj_id = {Path(m.glb_path).parent.name: m for m in dynamic_candidates}
        stage_final_dirs = self._stage_final_dirs(scene_data, output_exp_dir)

        resample_runtime = None
        resample_gate = None
        if self.options.resample_config is not None:
            if self.options.mask_source_dir is None:
                raise RuntimeError("--resample-integration requires --mask-source-subdir")
            from sequential.resample_integration import InlineResampleRuntime, StretchCandidateGate

            resample_runtime = InlineResampleRuntime(
                scene_dir=scene_data.data_dir,
                mask_source_dir=self.options.mask_source_dir,
                output_exp_dir=output_exp_dir,
                config=self.options.resample_config,
                verbose=self.verbose,
            )
            resample_gate = StretchCandidateGate(
                min_stretch_ratio=self.options.resample_config.min_stretch_ratio
            )

        # --- Wall-hang constraints (from fixed_on_wall.txt) -------------
        # SceneLoader already parses `{stage_stem}/meshes/fixed_on_wall.txt`
        # into `scene_data.wall_hang_specs`. As in batch_runner, all
        # constraints are computed up-front and filtered per object at sim time.
        wall_hang_constraints: List = []
        if self.options.no_wall_hang:
            self._log("[SEQ] wall-hang: disabled by --no-wall-hang")
        elif getattr(scene_data, "wall_hang_specs", None) and scene_data.wall_meshes:
            try:
                from core.wall_hang_utils import compute_wall_hang_constraints
                wall_hang_constraints = compute_wall_hang_constraints(
                    specs=scene_data.wall_hang_specs,
                    meshes=dynamic_candidates,
                    wall_meshes=scene_data.wall_meshes,
                    gravity_direction=plane.gravity_direction,
                    verbose=self.verbose,
                )
                if wall_hang_constraints:
                    self._log(
                        f"[SEQ] wall-hang: {len(wall_hang_constraints)} constraint(s) "
                        f"for {len({c.mesh_name for c in wall_hang_constraints})} object(s)"
                    )
            except Exception as e:
                self._log(f"[SEQ] WARN: wall-hang computation failed ({e}); proceeding without")
                wall_hang_constraints = []
        elif getattr(scene_data, "wall_hang_specs", None):
            self._log("[SEQ] WARN: fixed_on_wall.txt present but no wall meshes loaded — skipping wall-hang")

        # --- View-aligned penetration resolver context ------
        # Build the per-scene RenderContext lazily, only when the option is
        # set. Flag-OFF path (default) skips this branch entirely so the
        # heavy imports (nvdiffrast, trimesh, cv2) never load.
        render_ctx = None
        per_scene_va_cfg = None
        if self.options.view_aligned_config is not None:
            from dataclasses import replace as _dc_replace
            from core.view_aligned_selection import build_render_context  # lazy
            if self.options.mask_source_dir is None:
                raise RuntimeError(
                    "view-aligned penetration resolver requires --mask-source-subdir "
                    "to be set (input view raw_mask.jpg lookup)"
                )
            stage_stem_va = self._derive_stage_stem(
                scene_data.data_dir, self.options.mask_source_dir
            )
            obj_id_paths = _resolve_obj_id_to_mask_map(
                scene_dir=scene_data.data_dir,
                mask_source_dir=self.options.mask_source_dir,
                dynamic_meshes=dynamic_candidates,
                stage_stem=stage_stem_va,
                verbose=self.verbose,
            )
            obj_id_to_mask_dir = {
                k: Path(v).parent.name for k, v in obj_id_paths.items()
            }
            # Per-scene debug dir under the experiment output:
            # {output_exp}/{sim_subdir}/{scene}/var_pen_debug/
            per_scene_debug_dir = (
                output_exp_dir / output_sim_subdir / scene_id / "var_pen_debug"
            )
            per_scene_va_cfg = _dc_replace(
                self.options.view_aligned_config,
                debug_dir=per_scene_debug_dir,
            )
            render_ctx = build_render_context(
                scene_dir=scene_data.data_dir,
                stage_stem=stage_stem_va,
                mask_source_dir=self.options.mask_source_dir,
                obj_id_to_mask_dir=obj_id_to_mask_dir,
                cfg=per_scene_va_cfg,
            )
            self._log(
                f"[SEQ][var-pen] RenderContext built: "
                f"views={list(render_ctx.cameras.keys())}, "
                f"target_hw={render_ctx.target_hw}, "
                f"debug_dir={per_scene_debug_dir}"
            )

        # --- Per-object loop -------------------------------------------
        single_resolver = SingleObjectPenetrationResolver(
            resolver_mode=self.options.resolver_mode,
            verbose=self.verbose,
            view_aligned=self.options.view_aligned_config is not None,
            view_aligned_config=per_scene_va_cfg,
            render_ctx=render_ctx,
        )
        stretcher: Optional[Stretcher] = None
        if not self.options.disable_stretch:
            stretcher = Stretcher(config=self.stretch_cfg, verbose=self.verbose)

        concat_recorder = ConcatenatedPoseRecorder()
        # Register objects up-front so column order is stable (respects order).
        for obj_id in obj_order:
            concat_recorder.register_object(mesh_by_obj_id[obj_id].name)

        frozen_statics: List[LoadedMesh] = []
        stretch_results: List[StretchResult] = []
        per_obj_records: List[_PerObjectResult] = []
        final_transforms: Dict[str, np.ndarray] = {}
        final_poses: Dict[str, ObjectPose] = {}
        first_contact_records: Dict[str, FirstContactRecord] = {}

        for idx, obj_id in enumerate(obj_order):
            self._log(
                f"\n[SEQ] --- Object {idx + 1}/{len(obj_order)}: obj_id={obj_id} ---"
            )
            t0 = time.time()

            dynamic_mesh = mesh_by_obj_id[obj_id]
            obj_wall_hang = [
                c for c in wall_hang_constraints if c.mesh_name == dynamic_mesh.name
            ] or None
            record = self._process_one_object(
                dynamic_mesh=dynamic_mesh,
                plane=plane,
                env_gemini=env_gemini,
                frozen_statics=frozen_statics,
                wall_meshes=scene_data.wall_meshes,
                wall_collision_part_paths=scene_data.wall_collision_part_paths,
                wall_hang_constraints=obj_wall_hang,
                stretcher=stretcher,
                single_resolver=single_resolver,
                concat_recorder=concat_recorder,
                output_final_dir=final_out_dir,
                stage_final_dirs=stage_final_dirs,
                gravity_p3d=gravity_p3d,
                obj_idx=idx,
                mesh_loader=mesh_loader,
                resample_runtime=resample_runtime,
                resample_gate=resample_gate,
            )
            record.wall_clock_sec = time.time() - t0
            per_obj_records.append(record)

            # Track final transforms / poses for summary outputs.
            final_transforms[dynamic_mesh.name] = record.l2c_final
            final_poses[dynamic_mesh.name] = _l2c_to_pose(record.l2c_final)
            if record.first_contact is not None:
                first_contact_records[dynamic_mesh.name] = record.first_contact
            if record.stretch is not None:
                stretch_results.append(record.stretch)

            # Frozen-static hand-off to the next iteration — in-memory only.
            # We reuse the LoadedMesh whose CoACD parts are already baked on
            # disk (at `l2c_coacd_bake`), then stamp the rigid delta to
            # `l2c_final` onto body.pos / body.quat so MuJoCo renders the
            # parts at the post-sim-2 pose without re-running CoACD or
            # writing a new GLB.
            if record.frozen_source_mesh is not None and record.l2c_coacd_bake is not None:
                frozen_statics.append(
                    _make_frozen_static(
                        source_mesh=record.frozen_source_mesh,
                        l2c_final=record.l2c_final,
                        l2c_coacd_bake=record.l2c_coacd_bake,
                    )
                )
                if (
                    render_ctx is not None
                    and per_scene_va_cfg is not None
                    and getattr(per_scene_va_cfg, "penalize_prev_visible_overlap", False)
                ):
                    render_ctx.register_prev_dynamic(
                        obj_id_str=record.obj_id,
                        mesh=record.frozen_source_mesh,
                        l2c_bake=record.l2c_coacd_bake,
                        l2c_final=record.l2c_final,
                    )

        # --- Write aggregate outputs -----------------------------------
        self._write_outputs(
            scene_id=scene_id,
            sim_out_dir=sim_out_dir,
            output_exp_dir=output_exp_dir,
            final_transforms=final_transforms,
            final_poses=final_poses,
            first_contact_records=first_contact_records,
            per_obj_records=per_obj_records,
            concat_recorder=concat_recorder,
            stretch_results=stretch_results,
            obj_order=obj_order,
            mesh_by_obj_id=mesh_by_obj_id,
            gravity_p3d=gravity_p3d,
        )

        return {
            "scene_id": scene_id,
            "status": "ok",
            "num_processed": len(obj_order),
            "num_stretched": sum(1 for r in stretch_results if r.did_stretch),
            "output_exp_dir": str(output_exp_dir),
        }

    # ------------------------------------------------------------------
    # Single-object cycle
    # ------------------------------------------------------------------
    def _process_one_object(
        self,
        dynamic_mesh: LoadedMesh,
        plane: PlaneParams,
        env_gemini: List[LoadedMesh],
        frozen_statics: List[LoadedMesh],
        wall_meshes: list,
        wall_collision_part_paths: list,
        wall_hang_constraints: Optional[list],
        stretcher: Optional[Stretcher],
        single_resolver: SingleObjectPenetrationResolver,
        concat_recorder: ConcatenatedPoseRecorder,
        output_final_dir: Path,
        stage_final_dirs: Dict[str, Path],
        gravity_p3d: np.ndarray,
        obj_idx: int,
        mesh_loader: MeshLoader,
        resample_runtime=None,
        resample_gate=None,
    ) -> _PerObjectResult:
        obj_id = Path(dynamic_mesh.glb_path).parent.name
        obj_name = dynamic_mesh.name

        if dynamic_mesh.l2c_initial is None:
            raise RuntimeError(
                f"{obj_name}: missing l2c_initial (no optimized_transform.pkl?)"
            )
        l2c_initial_pre = dynamic_mesh.l2c_initial.copy()

        static_pool = list(env_gemini) + list(frozen_statics)

        # Wall-hung objects bypass var-pen (force legacy weighted-mean) because
        # var-pen's larger pen-resolve displacements break the pre-computed
        # mjEQ_CONNECT anchors set at the obj's FDP-initial pose. See
        # `single_resolver.resolve()`'s force_legacy explanation.
        is_wall_hung_obj = bool(wall_hang_constraints)
        if is_wall_hung_obj and self.options.view_aligned_config is not None:
            self._log(
                f"  [SEQ][var-pen] obj_{obj_name} is wall-hung → forcing "
                f"legacy weighted-mean for both pen-resolve stages."
            )

        # Stage 1: pen-resolve-1 against env + frozen
        if self.options.disable_penetration_resolve:
            pen_1 = SingleResolveResult(
                obj_name=dynamic_mesh.name,
                was_adjusted=False,
                physics_disabled=False,
                adjustment_vector=np.zeros(3, dtype=np.float64),
                adjusted_position=np.asarray(dynamic_mesh.initial_position, dtype=np.float64),
                original_position=np.asarray(dynamic_mesh.initial_position, dtype=np.float64),
                diagnostic=None,
            )
            self._log("  [SEQ] Penetration resolve disabled for this object")
        else:
            pen_1 = single_resolver.resolve(
                dynamic_mesh=dynamic_mesh,
                plane=plane,
                physics_config=self.physics_config,
                statics=static_pool,
                wall_meshes=wall_meshes,
                wall_collision_part_paths=wall_collision_part_paths,
                env_priority_adjustment=self.options.env_priority_adjustment,
                force_legacy=is_wall_hung_obj,
            )

        if pen_1.was_adjusted:
            delta = pen_1.adjusted_position - pen_1.original_position
            dynamic_mesh.initial_position = pen_1.adjusted_position.copy()
            dynamic_mesh.l2c_initial = _apply_pen_delta_to_l2c(l2c_initial_pre, delta)
        l2c_adjusted_1 = dynamic_mesh.l2c_initial.copy()
        input_pkl = dynamic_mesh.glb_path.parent / "optimized_transform.pkl"
        self._write_stage_snapshot(
            stage_final_dirs=stage_final_dirs,
            stage="presim",
            obj_id=obj_id,
            source_glb=dynamic_mesh.glb_path,
            source_pkl=input_pkl,
            l2c_orig=l2c_initial_pre,
            l2c_stage=l2c_adjusted_1,
        )

        if self.options.freeze_after_penetration:
            # Ablation semantics: the object is inserted, penetration-resolved,
            # and immediately converted to a frozen static. No sim-1 is run, so
            # later objects in the sequential order see exactly this pose.
            obj_dir = output_final_dir / str(obj_id)
            obj_dir.mkdir(parents=True, exist_ok=True)
            self._write_settled_pkl(
                obj_dir=obj_dir,
                l2c_settled=l2c_adjusted_1,
                source_pkl=input_pkl,
            )
            self._write_settled_glb(
                obj_dir=obj_dir,
                source_glb=dynamic_mesh.glb_path,
                l2c_orig=l2c_initial_pre,
                l2c_settled=l2c_adjusted_1,
            )
            return _PerObjectResult(
                obj_id=obj_id,
                obj_name=obj_name,
                l2c_initial=l2c_initial_pre,
                l2c_adjusted_1=l2c_adjusted_1,
                l2c_settled_1=l2c_adjusted_1,
                l2c_final=l2c_adjusted_1,
                stretch=None,
                pen_resolve_1=pen_1,
                pen_resolve_2=None,
                first_contact=None,
                resample=None,
                frozen_source_mesh=dynamic_mesh,
                l2c_coacd_bake=l2c_initial_pre,
            )

        # Stage 2: physics sim
        l2c_settled_1, first_contact_1, rel_transform_1, reject_rollback_1 = self._run_single_sim(
            dynamic_mesh=dynamic_mesh,
            plane=plane,
            statics=static_pool,
            wall_meshes=wall_meshes,
            wall_collision_part_paths=wall_collision_part_paths,
            wall_hang_constraints=wall_hang_constraints,
            concat_recorder=concat_recorder,
            stint_tag=f"obj_{obj_idx}_{obj_name}/sim_1",
        )
        self._write_stage_snapshot(
            stage_final_dirs=stage_final_dirs,
            stage="postsim1",
            obj_id=obj_id,
            source_glb=dynamic_mesh.glb_path,
            source_pkl=input_pkl,
            l2c_orig=l2c_initial_pre,
            l2c_stage=l2c_settled_1,
        )

        # No stretch → we're done after stage 2.
        if stretcher is None:
            # `_seq/final/{oid}/` holds the post-sim-1
            # snapshot in --disable-stretch mode (no stretch step exists, so
            # sim-1 IS the final pose). We still write the settled GLB + pkl
            # here as the downstream-facing artifact. Frozen-static handoff
            # to the next iteration does NOT round-trip through these files.
            obj_dir = output_final_dir / str(obj_id)
            obj_dir.mkdir(parents=True, exist_ok=True)
            self._write_settled_pkl(
                obj_dir=obj_dir,
                l2c_settled=l2c_settled_1,
                source_pkl=input_pkl,
            )
            self._write_settled_glb(
                obj_dir=obj_dir,
                source_glb=dynamic_mesh.glb_path,
                l2c_orig=l2c_initial_pre,
                l2c_settled=l2c_settled_1,
            )

            return _PerObjectResult(
                obj_id=obj_id,
                obj_name=obj_name,
                l2c_initial=l2c_initial_pre,
                l2c_adjusted_1=l2c_adjusted_1,
                l2c_settled_1=l2c_settled_1,
                l2c_final=l2c_settled_1,
                stretch=None,
                pen_resolve_1=pen_1,
                pen_resolve_2=None,
                first_contact=first_contact_1,
                reject_rollback_1=reject_rollback_1,
                resample=None,
                frozen_source_mesh=dynamic_mesh,
                l2c_coacd_bake=l2c_initial_pre,
            )

        # Stage 3: stretch (writes stretched GLB + pkl to output/final)
        # Pass l2c_adjusted_1 so the stretcher's gravity-alignment gate is
        # computed from after-pen → after-sim (pure sim motion) instead of
        # pre-pen → after-sim, which would let a strong pen-resolver lift
        # pollute gravity_ratio / lateral_mag and spuriously reject stretch.
        # The scale *amount* (Δs from D_g) still uses pre-pen → after-sim.
        stretch = stretcher.apply(
            obj_id=obj_id,
            obj_name=obj_name,
            input_glb_path=dynamic_mesh.glb_path,
            input_pkl_path=input_pkl,
            l2c_settled=l2c_settled_1,
            gravity_p3d=gravity_p3d,
            output_final_dir=output_final_dir,
            l2c_after_pen=l2c_adjusted_1,
        )

        resample_info = None
        resample_used = False
        should_attempt_resample = (
            resample_runtime is not None
            and resample_gate is not None
            and resample_gate.should_attempt_resample(stretch)
        )
        if should_attempt_resample:
            try:
                res = resample_runtime.try_resample(
                    obj_id=obj_id,
                    obj_name=obj_name,
                    input_glb_path=dynamic_mesh.glb_path,
                    input_pkl_path=input_pkl,
                    l2c_initial=l2c_initial_pre,
                    l2c_settled_1=l2c_settled_1,
                    gravity_p3d=gravity_p3d,
                    output_final_dir=output_final_dir,
                    stretch_result=stretch,
                )
                resample_info = res.to_json()
                resample_used = res.used
                if not res.used:
                    stretch.extra.update(
                        {
                            "resample_integration": True,
                            "resample_mode": self.options.resample_config.mode,
                            "resample_used": False,
                            "resample_reason": res.reason,
                            "resample_vlm_gate": res.vlm_gate,
                        }
                    )
            except Exception as exc:
                reason = f"resample_error: {type(exc).__name__}: {exc}"
                # With post_align_mode=fitter, resample failures are re-raised;
                # otherwise the stretched mesh is kept.
                if str(getattr(self.options.resample_config, "post_align_mode", "oobb")).lower() == "fitter":
                    print(f"  [resample] {obj_name}: {reason}; "
                          f"post_align_mode=fitter → re-raising (hard fail).")
                    raise
                print(f"  [resample] {obj_name}: {reason}; keeping stretched mesh")
                resample_info = {
                    "attempted": True,
                    "used": False,
                    "mode": self.options.resample_config.mode,
                    "reason": reason,
                }
                stretch.extra.update(
                    {
                        "resample_integration": True,
                        "resample_mode": self.options.resample_config.mode,
                        "resample_used": False,
                        "resample_reason": reason,
                    }
                )
        elif resample_runtime is not None:
            resample_info = {
                "attempted": False,
                "used": False,
                "mode": self.options.resample_config.mode,
                "reason": "below_min_stretch_ratio_or_not_scale_adjusted",
                "min_stretch_ratio": self.options.resample_config.min_stretch_ratio,
            }
        self._write_stage_snapshot(
            stage_final_dirs=stage_final_dirs,
            stage="stretch",
            obj_id=obj_id,
            source_glb=stretch.stretched_glb_path or dynamic_mesh.glb_path,
            source_pkl=stretch.stretched_pkl_path or input_pkl,
            l2c_orig=stretch.l2c_new,
            l2c_stage=stretch.l2c_new,
        )

        if not stretch.did_stretch:
            # Fallback bucket (rot > threshold) or skip bucket → no re-sim.
            # The stretcher wrote an unchanged-pose GLB/pkl at l2c_new = l2c_orig.
            # Frozen-static for next iterations: reuse the ORIGINAL dynamic_mesh
            # (its CoACD parts are baked at l2c_initial_pre = l2c_orig = l2c_new),
            # so the rigid delta to l2c_final is identity.
            self._write_stage_snapshot(
                stage_final_dirs=stage_final_dirs,
                stage="postsim2",
                obj_id=obj_id,
                source_glb=stretch.stretched_glb_path or dynamic_mesh.glb_path,
                source_pkl=stretch.stretched_pkl_path or input_pkl,
                l2c_orig=stretch.l2c_new,
                l2c_stage=stretch.l2c_new,
            )
            return _PerObjectResult(
                obj_id=obj_id,
                obj_name=obj_name,
                l2c_initial=l2c_initial_pre,
                l2c_adjusted_1=l2c_adjusted_1,
                l2c_settled_1=l2c_settled_1,
                l2c_final=stretch.l2c_new,
                stretch=stretch,
                pen_resolve_1=pen_1,
                pen_resolve_2=None,
                first_contact=first_contact_1,
                reject_rollback_1=reject_rollback_1,
                resample=resample_info,
                frozen_source_mesh=dynamic_mesh,
                l2c_coacd_bake=l2c_initial_pre,
            )

        # Stage 4: reload stretched mesh and run pen-resolve-2 + sim-2.
        if stretch.stretched_glb_path is None or stretch.stretched_pkl_path is None:
            raise RuntimeError(f"{obj_name}: stretcher did not produce output paths")

        # The stretcher already promoted coacd_world/ for the stretched dir
        # (stretcher._promote_stretched_coacd_world via promote_coacd_world_via_delta).
        # So mesh_loader's fast-path hits straight from
        # {stretched_dir}/coacd_world/ — no need to forward source MD5 hints.
        stretched_mesh = self._reload_mesh(
            mesh_loader=mesh_loader,
            glb_path=stretch.stretched_glb_path,
            desired_name=obj_name,
            gemini_ids_override={str(obj_id)} if str(obj_id) in mesh_loader.gemini_mesh_ids else set(),
            allow_runtime_decompose=resample_used,
            force_vhacd_decompose=resample_used,
        )

        # Capture the CoACD bake pose BEFORE pen_2 mutates `l2c_initial` in
        # place. `decompose_mesh` wrote the convex parts at
        # `stretched_mesh.l2c_initial @ canonical` (= stretcher's l2c_new) to
        # disk; the frozen-static hand-off later needs this exact l2c to undo
        # it and re-apply the sim-2 pose via body.pos / body.quat.
        l2c_coacd_bake_stretched = stretched_mesh.l2c_initial.copy()

        if self.options.disable_penetration_resolve:
            pen_2 = SingleResolveResult(
                obj_name=stretched_mesh.name,
                was_adjusted=False,
                physics_disabled=False,
                adjustment_vector=np.zeros(3, dtype=np.float64),
                adjusted_position=np.asarray(stretched_mesh.initial_position, dtype=np.float64),
                original_position=np.asarray(stretched_mesh.initial_position, dtype=np.float64),
                diagnostic=None,
            )
        else:
            pen_2 = single_resolver.resolve(
                dynamic_mesh=stretched_mesh,
                plane=plane,
                physics_config=self.physics_config,
                statics=static_pool,
                wall_meshes=wall_meshes,
                wall_collision_part_paths=wall_collision_part_paths,
                env_priority_adjustment=self.options.env_priority_adjustment,
                force_legacy=is_wall_hung_obj,
            )

        if pen_2.was_adjusted:
            delta2 = pen_2.adjusted_position - pen_2.original_position
            stretched_mesh.initial_position = pen_2.adjusted_position.copy()
            stretched_mesh.l2c_initial = _apply_pen_delta_to_l2c(stretched_mesh.l2c_initial, delta2)

        l2c_settled_2, first_contact_2, rel_transform_2, reject_rollback_2 = self._run_single_sim(
            dynamic_mesh=stretched_mesh,
            plane=plane,
            statics=static_pool,
            wall_meshes=wall_meshes,
            wall_collision_part_paths=wall_collision_part_paths,
            wall_hang_constraints=wall_hang_constraints,
            concat_recorder=concat_recorder,
            stint_tag=f"obj_{obj_idx}_{obj_name}/sim_2",
        )
        self._write_stage_snapshot(
            stage_final_dirs=stage_final_dirs,
            stage="postsim2",
            obj_id=obj_id,
            source_glb=stretched_mesh.glb_path,
            source_pkl=stretch.stretched_pkl_path,
            l2c_orig=l2c_coacd_bake_stretched,
            l2c_stage=l2c_settled_2,
        )

        # Disk contract: `_seq/final/{oid}/` stays at the stretcher output
        # (pen_1 + sim_1 + stretch), WITHOUT the pen_2 / sim_2 delta baked in.
        # Pen_2 + sim_2 corrections live only in-memory on `StretchResult` so
        # they feed `physics_initialization.json` (consumed by downstream
        # post-sim) while the on-disk GLB/pkl remain the materialisation
        # artifact users expect.
        self._update_stretch_result_to_post_sim2(
            stretch_result=stretch,
            l2c_after_sim2=l2c_settled_2,
        )

        return _PerObjectResult(
            obj_id=obj_id,
            obj_name=obj_name,
            l2c_initial=l2c_initial_pre,
            l2c_adjusted_1=l2c_adjusted_1,
            l2c_settled_1=l2c_settled_1,
            l2c_final=l2c_settled_2,
            stretch=stretch,
            pen_resolve_1=pen_1,
            pen_resolve_2=pen_2,
            first_contact=first_contact_2 or first_contact_1,
            reject_rollback_1=reject_rollback_1,
            reject_rollback_2=reject_rollback_2,
            resample=resample_info,
            frozen_source_mesh=stretched_mesh,
            l2c_coacd_bake=l2c_coacd_bake_stretched,
        )

    # ------------------------------------------------------------------
    # Sim helper
    # ------------------------------------------------------------------
    def _run_single_sim(
        self,
        dynamic_mesh: LoadedMesh,
        plane: PlaneParams,
        statics: List[LoadedMesh],
        wall_meshes: list,
        wall_collision_part_paths: list,
        wall_hang_constraints: Optional[list],
        concat_recorder: ConcatenatedPoseRecorder,
        stint_tag: str,
    ):
        """Run one sub-sim for a single dynamic object vs. statics.

        Returns (l2c_settled, first_contact_record, relative_transform, rollback_record).
        """
        simulator = PhysicsSimulator(
            self.physics_config,
            verbose=self.verbose,
            vlm_friction_priority=self.vlm_friction_priority,
        )
        simulator.initialize(
            meshes=[dynamic_mesh],
            plane=plane,
            dynamic_names={dynamic_mesh.name},
            excluded_names=set(),
            static_meshes=list(statics) if statics else None,
            initial_positions=None,
            wall_meshes=wall_meshes,
            wall_collision_part_paths=wall_collision_part_paths,
            wall_hang_constraints=wall_hang_constraints,
        )

        recorder: Optional[PoseRecorder] = None
        render_cb = None
        if self.options.record_poses:
            recorder = concat_recorder.begin_stint(self.options.pose_record_every)
            render_cb = recorder.record

        result = simulator.run(
            render_callback=render_cb,
            record_every=self.options.pose_record_every,
        )

        if recorder is not None:
            concat_recorder.finalize_stint(recorder, dt=self.physics_config.dt, tag=stint_tag)

        # Compose canonical final from mesh.l2c_initial (post-pen) + rel transform.
        rel = result.transforms.get(dynamic_mesh.name, np.eye(4))
        l2c_settled = compose_l2c_after_physics(dynamic_mesh.l2c_initial, rel)
        fc = result.first_contact_records.get(dynamic_mesh.name)
        rb = result.reject_rollback_records.get(dynamic_mesh.name)
        rb_json = None
        if rb is not None:
            rb_json = {
                "step": rb.step,
                "sim_time": rb.sim_time,
                "position": rb.pose.position.tolist(),
                "rotation": rb.pose.rotation.tolist(),
                "contact_points": [p.tolist() for p in rb.contact_points],
                "contact_normals": [n.tolist() for n in rb.contact_normals],
                "contact_objects": rb.contact_objects,
                "reason": rb.reason,
            }
        return l2c_settled, fc, rel, rb_json

    # ------------------------------------------------------------------
    # Reload helpers (stretched / frozen static)
    # ------------------------------------------------------------------
    def _reload_mesh(
        self,
        mesh_loader: MeshLoader,
        glb_path: Path,
        desired_name: str,
        gemini_ids_override: Optional[Set[str]] = None,
        allow_runtime_decompose: bool = False,
        force_vhacd_decompose: bool = False,
    ) -> LoadedMesh:
        """Load a single GLB via the shared MeshLoader.

        We override the loader's ``loaded_meshes`` bookkeeping: since the new
        mesh has the same name as the original, we drop the old entry before
        inserting the reloaded one.

        Stretched-mesh contract: the stretcher pre-populates
        ``{stretched_dir}/coacd_world/`` (see
        stretcher._promote_stretched_coacd_world), so mesh_loader's fast-path
        is the only thing that runs here. No source-MD5 hints needed.

        Resampled-mesh contract: inline SAM3D replaces the stretched GLB with
        new topology and clears ``coacd_world/``. That mesh has no corresponding
        collision mesh, so its runtime rebuild must use VHACD directly.
        """
        if desired_name in mesh_loader.loaded_meshes:
            mesh_loader.loaded_meshes.pop(desired_name, None)
        old_require_cache = mesh_loader.coacd_require_cache
        old_cache_dir_name = mesh_loader.cache_dir_name
        old_coacd_threshold = mesh_loader.coacd_threshold
        old_gemini_threshold = mesh_loader.gemini_coacd_threshold
        if allow_runtime_decompose:
            mesh_loader.coacd_require_cache = False
        if force_vhacd_decompose:
            import shutil
            stale_world = Path(glb_path).parent / "coacd_world"
            if stale_world.exists():
                shutil.rmtree(stale_world, ignore_errors=True)
            # Bypass scene-level canonical cache for resample.
            #
            # The cache is keyed by obj_id (parent dir name), not by mesh
            # content, so an entry for `meshes/{N}/sam3d.glb` must not be
            # used for a resampled mesh with different topology. The shared
            # cache is left intact; a transient flag makes
            # mesh_loader.load_mesh skip cache lookup and save for this
            # single decompose.
            mesh_loader.cache_dir_name = "vhacd_cache"
            mesh_loader.coacd_threshold = 100000.0
            mesh_loader.gemini_coacd_threshold = 200000.0
            mesh_loader._runtime_force_fresh_canonical = True
            if self.verbose:
                print(f"  [resample] {desired_name}: rebuilding collision with VHACD "
                      f"(bypassing shared canonical cache)")
        try:
            return mesh_loader.load_mesh(
                glb_path,
                name=desired_name,
                decompose=True,
            )
        finally:
            mesh_loader.coacd_require_cache = old_require_cache
            mesh_loader.cache_dir_name = old_cache_dir_name
            mesh_loader.coacd_threshold = old_coacd_threshold
            mesh_loader.gemini_coacd_threshold = old_gemini_threshold

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------
    @staticmethod
    def _write_settled_pkl(
        obj_dir: Path,
        l2c_settled: np.ndarray,
        source_pkl: Path,
    ) -> Path:
        """Write a minimal object-fitter-format pkl reflecting ``l2c_settled``.

        Preserves the source scale_xyz but derives R/T from l2c_settled.
        (Assumes ``l2c_settled = T @ R @ diag(s_source)`` since the sim
        rigidly moves the mesh without changing scale.)
        """
        import pickle
        with open(source_pkl, "rb") as f:
            data = pickle.load(f)
        s_src = np.asarray(data.get("scale_xyz", np.array([1, 1, 1])), dtype=np.float64).reshape(3)
        # Extract (R, T) from l2c_settled given fixed s_src.
        RS = np.asarray(l2c_settled[:3, :3], dtype=np.float64)
        # Remove per-axis scale: R = RS @ diag(1/s_src)
        inv_s = np.where(np.abs(s_src) > 1e-12, 1.0 / s_src, 1.0)
        R = RS * inv_s  # broadcasting: multiplies each column by inv_s[i]
        T = np.asarray(l2c_settled[:3, 3], dtype=np.float64)
        payload = {
            "rotation": R.astype(np.float32),
            "translation": T.astype(np.float32),
            "scale_xyz": s_src.astype(np.float32),
            "l2c_transform": np.asarray(l2c_settled, dtype=np.float32),
        }
        pkl_path = obj_dir / "optimized_transform.pkl"
        with open(pkl_path, "wb") as f:
            pickle.dump(payload, f)
        return pkl_path

    @staticmethod
    def _write_settled_glb(
        obj_dir: Path,
        source_glb: Path,
        l2c_orig: np.ndarray,
        l2c_settled: np.ndarray,
    ) -> Path:
        """Transform source GLB vertices by ``l2c_settled @ inv(l2c_orig)`` and
        write a fresh GLB at ``{obj_dir}/optimized_mesh.glb``.

        Preserves vertex colors when present — otherwise the downstream viz
        renders the stored mesh as a uniform gray, obscuring the stretch/sim
        transition.
        """
        import trimesh
        mesh = trimesh.load(str(source_glb), force="mesh", process=False)
        M = l2c_settled @ np.linalg.inv(l2c_orig)
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        verts_h = np.hstack([verts, np.ones((verts.shape[0], 1))])
        new_verts = (M @ verts_h.T).T[:, :3]

        vertex_colors = None
        visual = getattr(mesh, "visual", None)
        if visual is not None and hasattr(visual, "vertex_colors"):
            vc = getattr(visual, "vertex_colors", None)
            if vc is not None and len(vc) == len(verts):
                vertex_colors = np.asarray(vc).copy()

        out_mesh = trimesh.Trimesh(
            vertices=new_verts.astype(np.float32),
            faces=mesh.faces,
            vertex_colors=vertex_colors,
            process=False,
        )
        glb_path = obj_dir / "optimized_mesh.glb"
        out_mesh.export(str(glb_path))
        # Canonical geometry is preserved (M is rigid+scale only) → promote
        # source coacd_world via the same delta. The companion pkl was
        # written by _write_settled_pkl just before this call, so the
        # coacd_world meta can bind to both final files.
        promoted = False
        try:
            from mesh.decomposer import promote_coacd_world_via_delta
            transform_pkl = obj_dir / "optimized_transform.pkl"
            ok, msg = promote_coacd_world_via_delta(
                src_obj_dir=Path(source_glb).parent,
                dst_obj_dir=obj_dir,
                delta_world=M,
                dst_mesh_path=glb_path,
                dst_transform_pkl=transform_pkl if transform_pkl.exists() else None,
            )
            promoted = ok
            if not ok:
                print(f"  [seq] coacd_world promote skip ({source_glb.parent.name} → {obj_dir.name}): {msg}")
        except Exception as e:
            print(f"  [seq] WARN coacd_world promote failed: {e}")
        if not promoted:
            stale_world = obj_dir / "coacd_world"
            if stale_world.exists():
                shutil.rmtree(stale_world, ignore_errors=True)
        return glb_path

    @staticmethod
    def _update_stretch_result_to_post_sim2(
        stretch_result: StretchResult,
        l2c_after_sim2: np.ndarray,
    ) -> None:
        """In-memory only: update ``stretch_result`` so the fields consumed by
        ``physics_initialization.json`` reflect the full pipeline
        (pen_1 + sim_1 + stretch + pen_2 + sim_2) while the GLB/pkl on disk
        keep the stretcher's original (pen_1 + sim_1 + stretch) pose.

        We deliberately do NOT touch disk — the `_seq/final/` materialisation
        is meant to be the "pre-post-sim" snapshot. Downstream post-sim
        consumers read `physics_initialization.json`, which is backed by this
        StretchResult.
        """
        R_new = get_world_rotation(l2c_after_sim2)
        T_new = np.asarray(l2c_after_sim2[:3, 3], dtype=np.float64)
        stretch_result.R_new = R_new.astype(np.float64)
        stretch_result.T_new = T_new.astype(np.float64)
        # `s_new` stays untouched — rigid-body sim does not change scale.
        stretch_result.l2c_new = np.asarray(l2c_after_sim2, dtype=np.float64)

    # ------------------------------------------------------------------
    # Outputs aggregation
    # ------------------------------------------------------------------
    def _write_outputs(
        self,
        scene_id: str,
        sim_out_dir: Path,
        output_exp_dir: Path,
        final_transforms: Dict[str, np.ndarray],
        final_poses: Dict[str, ObjectPose],
        first_contact_records: Dict[str, FirstContactRecord],
        per_obj_records: List[_PerObjectResult],
        concat_recorder: ConcatenatedPoseRecorder,
        stretch_results: List[StretchResult],
        obj_order: List[str],
        mesh_by_obj_id: Dict[str, LoadedMesh],
        gravity_p3d: np.ndarray,
    ) -> None:
        # 1) {scene}_transforms.npy (canonical->world per object)
        save_transforms(sim_out_dir / f"{scene_id}_transforms.npy", final_transforms)

        # 2) {scene}_result.json (truncated summary)
        result_dict = {
            "engine": "mujoco_sequential",
            "scene_id": scene_id,
            "num_processed": len(per_obj_records),
            "transforms": {k: v.tolist() for k, v in final_transforms.items()},
            "final_poses": {
                name: {"position": pose.position.tolist(), "rotation": pose.rotation.tolist()}
                for name, pose in final_poses.items()
            },
            "adjustment_order": [mesh_by_obj_id[oid].name for oid in obj_order],
        }
        with open(sim_out_dir / f"{scene_id}_result.json", "w") as f:
            json.dump(result_dict, f, indent=2)

        # 3) first contact data (freeze-mode compatible format)
        if first_contact_records:
            fc_data = {"objects": {
                name: {
                    "step": rec.step,
                    "sim_time": rec.sim_time,
                    "position": rec.pose.position.tolist(),
                    "rotation": rec.pose.rotation.tolist(),
                    "contact_points": [p.tolist() for p in rec.contact_points],
                    "contact_normals": [n.tolist() for n in rec.contact_normals],
                    "contact_objects": rec.contact_objects,
                }
                for name, rec in first_contact_records.items()
            }}
            with open(sim_out_dir / f"{scene_id}_first_contact_data.json", "w") as f:
                json.dump(fc_data, f, indent=2)

        # 4) concatenated pose record (NaN-padded)
        if self.options.record_poses:
            concat_recorder.save(sim_out_dir / f"{scene_id}_pose_record.npz")

        # 5) sequential meta (per-object diagnostics)
        meta = {
            "scene_id": scene_id,
            "order": [mesh_by_obj_id[oid].name for oid in obj_order],
            "per_object": [],
            "disable_stretch": self.options.disable_stretch,
            "disable_penetration_resolve": self.options.disable_penetration_resolve,
            "freeze_after_penetration": self.options.freeze_after_penetration,
            "no_wall_hang": self.options.no_wall_hang,
            "save_stage_finals": self.options.save_stage_finals,
            "resample_integration": self.options.resample_config is not None,
            "resample_mode": (
                self.options.resample_config.mode
                if self.options.resample_config is not None else None
            ),
            "order_strategy": self.options.order_strategy,
            "prepend_wall_touching": self.options.prepend_wall_touching,
            "wall_touching_names": sorted(
                getattr(self, "_wall_touching_names_this_scene", set())
            ),
        }
        for r in per_obj_records:
            entry = {
                "obj_id": r.obj_id,
                "obj_name": r.obj_name,
                "wall_clock_sec": r.wall_clock_sec,
                "l2c_initial": r.l2c_initial.tolist(),
                "l2c_settled_1": r.l2c_settled_1.tolist(),
                "l2c_final": r.l2c_final.tolist(),
                "pen_resolve_1": {
                    "was_adjusted": r.pen_resolve_1.was_adjusted if r.pen_resolve_1 else None,
                    "physics_disabled": r.pen_resolve_1.physics_disabled if r.pen_resolve_1 else None,
                    "adjustment_vector": r.pen_resolve_1.adjustment_vector.tolist() if r.pen_resolve_1 else None,
                },
                "pen_resolve_2": {
                    "was_adjusted": r.pen_resolve_2.was_adjusted if r.pen_resolve_2 else None,
                    "physics_disabled": r.pen_resolve_2.physics_disabled if r.pen_resolve_2 else None,
                    "adjustment_vector": r.pen_resolve_2.adjustment_vector.tolist() if r.pen_resolve_2 else None,
                } if r.pen_resolve_2 else None,
                "stretch": {
                    "bucket": r.stretch.rotation_bucket,
                    "rotation_angle_deg": r.stretch.rotation_angle_deg,
                    "lateral_displacement": r.stretch.lateral_displacement,
                    "D_gravity": r.stretch.D_gravity,
                    "gravity_ratio": r.stretch.gravity_ratio,
                    "scale_adjusted": r.stretch.scale_adjusted,
                    "adjusted_axis": r.stretch.adjusted_axis,
                    "delta_s": r.stretch.delta_s,
                    "scale_direction": r.stretch.scale_direction,
                    "did_stretch": r.stretch.did_stretch,
                } if r.stretch is not None else None,
                "resample": r.resample,
                "reject_rollback_1": r.reject_rollback_1,
                "reject_rollback_2": r.reject_rollback_2,
                "first_contact_step": r.first_contact.step if r.first_contact else None,
                "first_contact_sim_time": r.first_contact.sim_time if r.first_contact else None,
            }
            meta["per_object"].append(entry)
        with open(sim_out_dir / f"{scene_id}_sequential_meta.json", "w") as f:
            json.dump(meta, f, indent=2)

        # 6) physics_initialization.json — only when stretch is enabled.
        if not self.options.disable_stretch and stretch_results:
            write_physics_initialization(
                out_path=output_exp_dir / "physics_initialization.json",
                scene_id=scene_id,
                gravity_p3d=np.asarray(gravity_p3d, dtype=np.float64),
                stretch_results=stretch_results,
                cfg={
                    "rotation_accept_deg": self.stretch_cfg.rotation_accept_deg,
                    "rotation_reject_deg": self.stretch_cfg.rotation_reject_deg,
                    "lateral_displacement_threshold": self.stretch_cfg.lateral_displacement_threshold,
                    "gravity_alignment_for_scale": self.stretch_cfg.gravity_alignment_for_scale,
                    "min_displacement": self.stretch_cfg.min_displacement,
                },
                rotation_threshold_deg=self.options.rotation_threshold,
                frozen_obj_names=[mesh_by_obj_id[oid].name for oid in obj_order],
            )

        self._log(f"\n[SEQ] Wrote sequential outputs to {sim_out_dir}")
        if not self.options.disable_stretch:
            self._log(f"[SEQ] Wrote physics_initialization.json to {output_exp_dir}")


def _l2c_to_pose(l2c: np.ndarray) -> ObjectPose:
    """Derive an (position, quaternion wxyz) pose from an l2c with anisotropic
    scale baked in. Rotation is recovered via column-norm normalization."""
    from core.transform_utils import get_world_rotation
    R = get_world_rotation(l2c)
    # R → wxyz quaternion
    from scipy.spatial.transform import Rotation as _R
    quat_xyzw = _R.from_matrix(R).as_quat()  # xyzw
    quat_wxyz = np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]], dtype=np.float64)
    pos = np.asarray(l2c[:3, 3], dtype=np.float64)
    return ObjectPose(position=pos, rotation=quat_wxyz)
