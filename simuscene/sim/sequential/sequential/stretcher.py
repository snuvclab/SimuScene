"""Per-object stretch/shrink applied inline during the sequential sim.

Applies the default-mode regularization logic with a rotation-bucket rule:

  - ``angle < rot_accept``     → ``R_new = R_sim @ R1`` (trust the sim outright)
  - ``rot_accept ≤ angle ≤ rot_reject``
                               → ``R_new = slerp(R1, R_sim @ R1, 0.5)``
  - ``angle > rot_reject``     → ``R_new = R1`` and ``T_new = T1``
                                  (fall back to fitter pose — **never reject**)

The translation midpoint and the gravity-aligned scale update match the
regularize filter's default-mode semantics.

Output: writes ``optimized_mesh.glb`` + ``optimized_transform.pkl`` into
``{output_exp}/final/{obj_id}/``. Serves two roles:
  1. Internal state for the re-penetration-resolve + re-sim step via ``MeshLoader``
     — face count preserved, ``l2c_new = T_new @ R_new @ diag(s_new)`` round-
     trips to the original canonical, so cached CoACD hulls stay correct.
  2. Final downstream artifact.

The written GLB and pkl are consistent under ``world = l2c @ canonical``.
Topology-changing shape correction is handled separately by DRO resampling
(``resample_integration.py``).
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation, Slerp

from core.transform_utils import (
    get_world_rotation,
    p3d_to_standard,  # noqa: F401
    standard_to_p3d,
)


@dataclass
class StretchConfig:
    rotation_accept_deg: float = 30.0          # < this: trust R_sim
    rotation_reject_deg: float = 45.0          # > this: fall back to R1
    lateral_displacement_threshold: float = 0.3
    gravity_alignment_for_scale: float = 0.5
    min_displacement: float = 0.005
    min_scale_ratio: float = 0.5               # clamp on shrink


@dataclass
class StretchResult:
    obj_id: str
    obj_name: str

    # New target transform components (standard convention)
    R_new: np.ndarray                   # (3, 3)
    T_new: np.ndarray                   # (3,)
    s_new: np.ndarray                   # (3,)
    l2c_new: np.ndarray                 # (4, 4) = T @ R @ diag(s)

    # Decision metadata
    rotation_angle_deg: float
    rotation_bucket: str                # "accept" | "slerp" | "fallback" | "skip"
    lateral_displacement: float
    D_gravity: float
    gravity_ratio: float
    scale_adjusted: bool
    adjusted_axis: Optional[int]        # 0/1/2 or None
    delta_s: Optional[float]
    scale_direction: Optional[str]      # "enlarge" | "shrink" | None
    did_stretch: bool                   # True iff any stretch-related change applied

    # Paths of artifacts written to disk
    stretched_glb_path: Optional[Path] = None
    stretched_pkl_path: Optional[Path] = None

    # Raw diagnostics for per-object metadata dump
    extra: Dict = field(default_factory=dict)


def _rotation_matrix_angle_deg(R: np.ndarray) -> float:
    """Angle (degrees) corresponding to rotation matrix ``R``."""
    tr = float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    return float(np.degrees(np.arccos(tr)))


def _load_fitter_pkl(pkl_path: Path) -> Dict:
    """Load the object-fitter pkl. Returns the dict as-is (keys: rotation,
    translation, scale_xyz, l2c_transform)."""
    with open(pkl_path, "rb") as f:
        return pickle.load(f)


def _build_l2c(R: np.ndarray, T: np.ndarray, s_xyz: np.ndarray) -> np.ndarray:
    """Compose standard column-major l2c from (R, T, s). ``R`` must be
    orthonormal; ``s_xyz`` is per-axis canonical scale."""
    l2c = np.eye(4, dtype=np.float64)
    l2c[:3, :3] = R @ np.diag(np.asarray(s_xyz, dtype=np.float64))
    l2c[:3, 3] = np.asarray(T, dtype=np.float64)
    return l2c


class Stretcher:
    """Apply the stretch/shrink + pose averaging step for a single object."""

    def __init__(self, config: StretchConfig, verbose: bool = True):
        self.cfg = config
        self.verbose = verbose

    def _log(self, msg: str):
        if self.verbose:
            print(msg)

    def apply(
        self,
        obj_id: str,
        obj_name: str,
        input_glb_path: Path,                # source (immutable) GLB
        input_pkl_path: Path,                # source (immutable) pkl
        l2c_settled: np.ndarray,             # (4, 4) standard, after sim
        gravity_p3d: np.ndarray,             # (3,) unit gravity direction
        output_final_dir: Path,              # destination: {output_exp}/final/{obj_id}/
        l2c_after_pen: Optional[np.ndarray] = None,  # (4, 4) post-pen, pre-sim; falls back to l2c_orig
    ) -> StretchResult:
        """Compute stretched (R, T, s) and write stretched GLB + pkl.

        If the object's motion falls under ``min_displacement``, no stretch is
        applied — we still write the original pose into the output dir so the
        sequential runner has a consistent source for step-5's re-sim.

        The apply_scale gate (``gravity_ratio``, ``lateral_mag``, ``disp_mag``
        checks) is computed from ``l2c_after_pen → l2c_settled`` when
        ``l2c_after_pen`` is provided — this isolates the **sim** motion from
        any pen-resolver lift/shift so a strong pen delta doesn't pollute the
        gravity-alignment judgement. The scale amount still uses pre-pen D_g
        (from ``l2c_orig``) so it captures the fitter's under/over-reach.
        """
        fitter_data = _load_fitter_pkl(input_pkl_path)
        R1 = np.asarray(fitter_data["rotation"], dtype=np.float64)
        T1 = np.asarray(fitter_data["translation"], dtype=np.float64).reshape(3)
        s1 = np.asarray(fitter_data["scale_xyz"], dtype=np.float64).reshape(3)

        l2c_orig = _build_l2c(R1, T1, s1)

        # Scale-amount basis: pre-pen → after-sim (captures fitter's reach error).
        displacement = l2c_settled[:3, 3] - l2c_orig[:3, 3]
        disp_mag = float(np.linalg.norm(displacement))
        D_g = float(np.dot(displacement, gravity_p3d))
        lateral = displacement - D_g * gravity_p3d
        lateral_mag = float(np.linalg.norm(lateral))

        # Gate basis: after-pen → after-sim when available (isolates sim motion
        # from the pen-resolver's lift). Falls back to pre-pen basis for
        # backward compatibility when the caller doesn't pass l2c_after_pen.
        if l2c_after_pen is not None:
            gate_ref_pos = np.asarray(l2c_after_pen[:3, 3], dtype=np.float64)
            gate_basis = "after_pen"
        else:
            gate_ref_pos = l2c_orig[:3, 3]
            gate_basis = "pre_pen"
        disp_gate = l2c_settled[:3, 3] - gate_ref_pos
        disp_gate_mag = float(np.linalg.norm(disp_gate))
        D_g_gate = float(np.dot(disp_gate, gravity_p3d))
        lateral_gate = disp_gate - D_g_gate * gravity_p3d
        lateral_gate_mag = float(np.linalg.norm(lateral_gate))

        # Rotation (R_sim maps canonical-body frame from initial to final)
        R_orig = get_world_rotation(l2c_orig)
        R_settled = get_world_rotation(l2c_settled)
        R_sim = R_settled @ R_orig.T
        rot_deg = _rotation_matrix_angle_deg(R_sim)

        # Decide rotation/translation bucket
        if disp_mag < self.cfg.min_displacement and rot_deg < 1e-3:
            # Nothing happened during sim (object barely moved). Still emit
            # an unchanged copy so the re-simulation step can reload it.
            bucket = "skip"
            R_new = R1
            T_new = T1
            did_stretch = False
            self._log(f"  [stretch] {obj_name}: skip (|disp|={disp_mag:.4f}m, rot={rot_deg:.2f}°)")
        elif rot_deg < self.cfg.rotation_accept_deg:
            bucket = "accept"
            R_new = R_sim @ R1
            T_new = 0.5 * (T1 + l2c_settled[:3, 3])
            did_stretch = True
        elif rot_deg <= self.cfg.rotation_reject_deg:
            # SLERP 0.5 between R1 and R_settled
            bucket = "slerp"
            R2 = R_sim @ R1
            key_rots = Rotation.from_matrix(np.stack([R1, R2], axis=0))
            slerp = Slerp([0.0, 1.0], key_rots)
            R_new = slerp([0.5]).as_matrix()[0]
            T_new = 0.5 * (T1 + l2c_settled[:3, 3])
            did_stretch = True
        else:
            # rot > reject threshold → never reject; fall back to fitter pose
            bucket = "fallback"
            R_new = R1
            T_new = T1
            did_stretch = False
            self._log(f"  [stretch] {obj_name}: rot {rot_deg:.1f}° > {self.cfg.rotation_reject_deg}° → fallback to R1/T1")

        # Scale: gravity-aligned canonical axis, signed.
        s_new = s1.copy()
        axis_idx: Optional[int] = None
        delta_s: Optional[float] = None
        scale_direction: Optional[str] = None
        scale_adjusted = False

        # Gate uses after-pen basis (cleans pen-lift noise out of the
        # gravity-alignment judgement). Scale *amount* below still uses D_g
        # from pre-pen basis.
        gravity_ratio = abs(D_g_gate) / disp_gate_mag if disp_gate_mag > 1e-12 else 0.0

        # Only apply scale change when:
        #   (a) the sim actually moved the object (after-pen basis),
        #   (b) lateral sim motion is within budget (after-pen basis),
        #   (c) sim motion is gravity-aligned enough (after-pen basis).
        apply_scale = (
            bucket not in ("fallback", "skip")
            and lateral_gate_mag <= self.cfg.lateral_displacement_threshold
            and gravity_ratio >= self.cfg.gravity_alignment_for_scale
            and disp_gate_mag >= self.cfg.min_displacement
        )

        if apply_scale:
            # Canonical verts recovered from source GLB + source l2c.
            mesh = trimesh.load(str(input_glb_path), force="mesh", process=False)
            world_verts = np.asarray(mesh.vertices, dtype=np.float64)
            l2c_inv = np.linalg.inv(l2c_orig)
            canonical_verts = (l2c_inv[:3, :3] @ (world_verts - l2c_orig[:3, 3]).T).T
            B_canon = canonical_verts.max(axis=0) - canonical_verts.min(axis=0)

            gravity_local_R1 = R1.T @ gravity_p3d
            axis_idx = int(np.argmax(np.abs(gravity_local_R1)))

            if B_canon[axis_idx] > 1e-6:
                delta_s = float(D_g / B_canon[axis_idx])
                new_s_k = s1[axis_idx] + delta_s
                min_scale = s1[axis_idx] * self.cfg.min_scale_ratio
                if new_s_k < min_scale:
                    self._log(
                        f"  [stretch] {obj_name}: clamping new_s={new_s_k:.4f} → {min_scale:.4f} "
                        f"(axis {axis_idx}, s1={s1[axis_idx]:.4f})"
                    )
                    new_s_k = min_scale
                if new_s_k > 1e-6:
                    s_new[axis_idx] = new_s_k
                    scale_adjusted = True
                    scale_direction = "enlarge" if D_g > 0 else "shrink"
                    did_stretch = True

        # Compose new l2c and write stretched GLB + pkl.
        l2c_new = _build_l2c(R_new, T_new, s_new)
        stretched_glb, stretched_pkl = self._write_output(
            obj_id=obj_id,
            output_final_dir=output_final_dir,
            input_glb_path=input_glb_path,
            l2c_orig=l2c_orig,
            l2c_new=l2c_new,
            R_new=R_new,
            T_new=T_new,
            s_new=s_new,
        )

        self._log(
            f"  [stretch] {obj_name}: bucket={bucket} rot={rot_deg:.2f}° "
            f"D_g={D_g:+.4f}m lateral={lateral_mag:.4f}m "
            f"gate({gate_basis}): |disp|={disp_gate_mag:.4f}m "
            f"lateral={lateral_gate_mag:.4f}m ratio={gravity_ratio:.3f} "
            + (f"axis={axis_idx} Δs={delta_s:+.4f}" if scale_adjusted else "no-scale")
        )

        return StretchResult(
            obj_id=obj_id,
            obj_name=obj_name,
            R_new=R_new,
            T_new=T_new,
            s_new=s_new,
            l2c_new=l2c_new,
            rotation_angle_deg=rot_deg,
            rotation_bucket=bucket,
            lateral_displacement=lateral_mag,
            D_gravity=D_g,
            gravity_ratio=gravity_ratio,
            scale_adjusted=scale_adjusted,
            adjusted_axis=axis_idx,
            delta_s=delta_s,
            scale_direction=scale_direction,
            did_stretch=did_stretch,
            stretched_glb_path=stretched_glb,
            stretched_pkl_path=stretched_pkl,
            extra={
                "R_sim_angle_deg": rot_deg,
                "sim_displacement_p3d": displacement.tolist(),
                "bucket_thresholds": {
                    "accept_deg": self.cfg.rotation_accept_deg,
                    "reject_deg": self.cfg.rotation_reject_deg,
                },
                "gravity_direction_p3d": np.asarray(gravity_p3d, dtype=np.float64).tolist(),
                "gate_basis": gate_basis,
                "gate_displacement_p3d": disp_gate.tolist(),
                "gate_disp_mag": disp_gate_mag,
                "gate_D_gravity": D_g_gate,
                "gate_lateral_mag": lateral_gate_mag,
            },
        )

    # --------------------------------------------------------------
    # Output IO
    # --------------------------------------------------------------
    def _write_output(
        self,
        obj_id: str,
        output_final_dir: Path,
        input_glb_path: Path,
        l2c_orig: np.ndarray,
        l2c_new: np.ndarray,
        R_new: np.ndarray,
        T_new: np.ndarray,
        s_new: np.ndarray,
    ) -> tuple[Path, Path]:
        """Write stretched GLB + pkl. Race-safe (per-scene per-exp dir)."""
        obj_dir = output_final_dir / str(obj_id)
        obj_dir.mkdir(parents=True, exist_ok=True)

        # Canonical recovery from source GLB.
        mesh = trimesh.load(str(input_glb_path), force="mesh", process=False)
        world_verts = np.asarray(mesh.vertices, dtype=np.float64)
        l2c_orig_inv = np.linalg.inv(l2c_orig)
        canonical_verts = (l2c_orig_inv[:3, :3] @ (world_verts - l2c_orig[:3, 3]).T).T

        # Stretched world verts = l2c_new @ canonical (l2c_new applies new R, T, s).
        new_world = (l2c_new[:3, :3] @ canonical_verts.T).T + l2c_new[:3, 3]

        # Preserve vertex colors if the source GLB carries them — without this
        # the stretched GLB renders as a uniform gray in the viz, making the
        # stretch transition visually ambiguous.
        vertex_colors = None
        visual = getattr(mesh, "visual", None)
        if visual is not None and hasattr(visual, "vertex_colors"):
            vc = getattr(visual, "vertex_colors", None)
            if vc is not None and len(vc) == len(world_verts):
                vertex_colors = np.asarray(vc).copy()

        stretched = trimesh.Trimesh(
            vertices=new_world.astype(np.float32),
            faces=mesh.faces,
            vertex_colors=vertex_colors,
            process=False,
        )

        glb_path = obj_dir / "optimized_mesh.glb"
        stretched.export(str(glb_path))

        # Write pkl in object-fitter format (standard column-major l2c + scale_xyz).
        pkl_path = obj_dir / "optimized_transform.pkl"
        pkl_payload = {
            "rotation": R_new.astype(np.float32),
            "translation": T_new.astype(np.float32),
            "scale_xyz": s_new.astype(np.float32),
            "l2c_transform": l2c_new.astype(np.float32),
        }
        with open(pkl_path, "wb") as f:
            pickle.dump(pkl_payload, f)

        # Promote stretched coacd_world/ from the input mesh's coacd_world/.
        # Only the l2c changed (canonical geometry untouched), so each world-
        # space part can be re-baked by `delta = l2c_new @ inv(l2c_orig)`.
        # This keeps the simulator's load_world_parts_if_fresh fast-path
        # alive after stretch, mirroring the fitter-side promotion in
        # logger.save_final_results / collision_cache_helper.
        try:
            self._promote_stretched_coacd_world(
                input_glb_path=input_glb_path,
                output_glb_path=glb_path,
                output_obj_dir=obj_dir,
                l2c_orig=l2c_orig,
                l2c_new=l2c_new,
                obj_id=obj_id,
            )
        except Exception as e:
            self._log(f"  [stretch] WARN: coacd_world promote failed for {obj_id}: {e}")

        # Carry physical_properties.json forward alongside the stretched GLB —
        # mesh_loader's --require-vlm-physics path looks for it next to the
        # GLB on reload (runner._reload_mesh).
        from sim_data.physical_properties_io import copy_physical_properties_sibling
        copy_physical_properties_sibling(input_glb_path.parent, obj_dir)

        return glb_path, pkl_path

    def _promote_stretched_coacd_world(
        self,
        input_glb_path: Path,
        output_glb_path: Path,
        output_obj_dir: Path,
        l2c_orig: np.ndarray,
        l2c_new: np.ndarray,
        obj_id: str,
    ) -> None:
        """Re-bake input coacd_world/ → output coacd_world/ via delta transform.

        delta = l2c_new @ inv(l2c_orig); applied to each cached world part
        yields the stretched-world parts. Delegated to the shared helper
        so meta.json schema stays consistent across all promote sites.
        Silently skips when input coacd_world/ is absent.
        """
        from mesh.decomposer import promote_coacd_world_via_delta

        delta = l2c_new @ np.linalg.inv(l2c_orig)
        output_pkl = output_obj_dir / "optimized_transform.pkl"
        ok, msg = promote_coacd_world_via_delta(
            src_obj_dir=input_glb_path.parent,
            dst_obj_dir=output_obj_dir,
            delta_world=delta,
            dst_mesh_path=output_glb_path,
            dst_transform_pkl=output_pkl if output_pkl.exists() else None,
        )
        if ok:
            self._log(f"  [stretch] {obj_id}: {msg}")
        else:
            self._log(f"  [stretch] {obj_id}: coacd_world promote skip ({msg})")


def copy_source_object(
    obj_id: str,
    input_glb_path: Path,
    input_pkl_path: Path,
    output_final_dir: Path,
) -> tuple[Path, Path]:
    """Helper to copy an object from input exp into the output exp's final/
    without modifying its geometry.

    Used when the sequential loop decides NOT to stretch (--disable-stretch
    mode's per-object "place and freeze" is still reloaded for subsequent
    iterations, and we want the reload to succeed out of the output dir).
    Race-safe: writes only to `{output_exp}/final/{obj_id}/`.
    """
    import shutil

    obj_dir = output_final_dir / str(obj_id)
    obj_dir.mkdir(parents=True, exist_ok=True)
    dst_glb = obj_dir / input_glb_path.name
    dst_pkl = obj_dir / input_pkl_path.name
    shutil.copy2(str(input_glb_path), str(dst_glb))
    shutil.copy2(str(input_pkl_path), str(dst_pkl))

    from sim_data.physical_properties_io import copy_physical_properties_sibling
    copy_physical_properties_sibling(input_glb_path.parent, obj_dir)

    return dst_glb, dst_pkl
