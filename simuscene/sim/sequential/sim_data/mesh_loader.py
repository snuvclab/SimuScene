"""
Mesh loading without USD dependency.
Loads GLB meshes via trimesh, computes properties, and prepares for MuJoCo.

Operational contract:

  1. Source of truth for dynamic object geometry:
        {exp_subdir}/final/{obj_id}/optimized_mesh.glb
        {exp_subdir}/final/{obj_id}/optimized_transform.pkl
     trimesh.load(..., force="mesh") loads vertices AS-IS and the body's
     initial pose is HARDCODED to identity (pos=[0,0,0], quat=[1,0,0,0]).
     This relies on the convention that optimized_mesh.glb vertices are
     already in P3D world space (= camera space since input cam = identity).

  2. Collision geometry is NOT the raw mesh — it is CoACD convex parts.
     CoACD runs on the canonical mesh (l2c_inv @ world_verts), caches the
     canonical parts at {stage_stem}/{cache_dir_name}/{obj_id}_t{thr}/, then
     transforms parts to world space via l2c_transform at load time. This
     means optimized_transform.pkl MUST exist and MUST be consistent with
     optimized_mesh.glb — otherwise colliders drift silently from the
     visual mesh. Missing pkl → hard error.

  3. Cache key is file-MD5 (simuscene/common/cache_meta.py, schema v3): MD5 of the source
     GLB plus its companion transforms pkl identifies the canonical
     geometry. Precompute is expected to run on the meshes variant (e.g.
     stage2_input/meshes_resampled/{id}/sam3d.glb), and the cache is
     reused here by applying the runtime l2c from optimized_transform.pkl.

     Runtime fast-path: if final/{obj_id}/coacd_world/meta.json records an
     MD5 matching the current optimized_mesh.glb, we load the world-space
     OBJs directly — no CoACD, no cache lookup, no l2c transform.

  4. Gemini (adjusted) objects get a FINER CoACD threshold:
     `t = gemini_coacd_threshold if folder_name in gemini_mesh_ids else coacd_threshold`
     gemini_mesh_ids is populated by SceneLoader from
     {stage_stem}/meshes/mesh_mapping.json (output_idx → folder id, +1 in NVS).
     Gemini objects are also force-static by default in MuJoCo (see
     batch_runner.gemini_force_static_names), so they never contribute
     displacement to the regularize filter output.

  5. Mass / inertia are derived from bbox volume at MJCF build time
     (mjcf_builder._add_mesh_body), not from the mesh itself. This file
     only computes bbox + center_of_mass for MJCF consumption.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import numpy as np
import trimesh


@dataclass
class LoadedMesh:
    """Represents a loaded mesh with its properties."""

    name: str
    mesh_id: int
    glb_path: Path
    obj_path: Optional[Path]  # Converted OBJ path

    # Geometry info
    num_vertices: int
    num_faces: int

    # Computed properties
    center_of_mass: np.ndarray  # (3,)
    bounding_box_min: np.ndarray  # (3,)
    bounding_box_max: np.ndarray  # (3,)

    # Initial transform (from GLB world-space vertices)
    initial_position: np.ndarray  # (3,)
    initial_rotation: np.ndarray  # (4,) quaternion wxyz

    # Canonical->world transform from pkl (optional)
    l2c_initial: Optional[np.ndarray] = None  # (4,4)

    # Convex decomposition part paths
    convex_part_paths: Optional[List[Path]] = None

    # VLM-estimated physical properties (optional).
    # Populated from {glb_path.parent}/physical_properties.json when present.
    physical_properties: Optional[dict] = None

    @property
    def bounding_box_center(self) -> np.ndarray:
        return (self.bounding_box_min + self.bounding_box_max) / 2

    @property
    def bounding_box_size(self) -> np.ndarray:
        return self.bounding_box_max - self.bounding_box_min


class MeshLoader:
    """
    Loads GLB meshes and prepares them for MuJoCo simulation.
    No USD or Isaac Sim dependency.
    """

    def __init__(
        self,
        default_mass: float = 50.0,
        transform_filename: str = "optimized_transform.pkl",
        coacd_threshold: float = 0.05,
        gemini_coacd_threshold: float = 0.02,
        coacd_precompute_dir: Optional[Path] = None,
        coacd_require_cache: bool = False,
        gemini_mesh_ids: Optional[set] = None,
        cache_dir_name: str = "coacd_cache",
        use_vlm_physics: bool = True,
        require_vlm_physics: bool = False,
    ):
        self.default_mass = default_mass
        self.transform_filename = transform_filename
        self.coacd_threshold = coacd_threshold
        self.gemini_coacd_threshold = gemini_coacd_threshold
        self.coacd_precompute_dir = coacd_precompute_dir
        self.coacd_require_cache = coacd_require_cache
        self.gemini_mesh_ids = gemini_mesh_ids or set()
        self.cache_dir_name = cache_dir_name
        # VLM physics flags:
        #   use_vlm_physics=False  → skip JSON lookup entirely (kill switch)
        #   require_vlm_physics=True → missing JSON raises RuntimeError
        #   else (default) → load JSON if present, silently fall back otherwise
        self.use_vlm_physics = use_vlm_physics
        self.require_vlm_physics = require_vlm_physics
        self.loaded_meshes: Dict[str, LoadedMesh] = {}
        # Transient flag set by callers (e.g., runner._reload_mesh after
        # resample) to force fresh canonical decomposition for the next
        # load_mesh call AND skip writing to the scene-level shared cache.
        # Resets to False after each load_mesh call.
        self._runtime_force_fresh_canonical: bool = False

    @staticmethod
    def extract_mesh_id(glb_path: Path) -> int:
        """Extract mesh ID from path (e.g., obj_0 -> 0)."""
        parent_name = glb_path.parent.name
        if "_" in parent_name:
            parts = parent_name.split("_")
            for part in reversed(parts):
                try:
                    return int(part)
                except ValueError:
                    continue
        try:
            return int(parent_name)
        except ValueError:
            return 0

    def load_mesh(
        self,
        glb_path: Path,
        name: Optional[str] = None,
        decompose: bool = True,
    ) -> LoadedMesh:
        """
        Load a single GLB mesh.

        Args:
            glb_path: Path to GLB file
            name: Optional name (defaults to stem + mesh_id)
            decompose: If True, run convex decomposition

        Returns:
            LoadedMesh instance
        """
        from mesh.converter import convert_glb_to_obj
        from mesh.decomposer import decompose_mesh

        glb_path = Path(glb_path)
        mesh_id = self.extract_mesh_id(glb_path)

        if name is None:
            name = f"{glb_path.stem}{mesh_id}"

        # Load mesh with trimesh
        mesh = trimesh.load(str(glb_path), force="mesh")
        vertices = np.array(mesh.vertices, dtype=np.float64)

        # Compute properties
        center_of_mass = vertices.mean(axis=0)
        bbox_min = vertices.min(axis=0)
        bbox_max = vertices.max(axis=0)

        # Initial position = identity (GLB vertices are already in world space)
        initial_pos = np.zeros(3, dtype=np.float64)
        initial_rot = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        # Convert to OBJ
        obj_path = convert_glb_to_obj(glb_path)

        # Load canonical->world transform from pkl (needed before decomposition)
        l2c_initial = None
        transform_pkl = glb_path.parent / self.transform_filename
        if transform_pkl.exists():
            try:
                from core.transform_utils import load_l2c_from_pkl
                l2c_initial = load_l2c_from_pkl(transform_pkl)
            except Exception as e:
                print(f"  Warning: Could not load transform from {transform_pkl}: {e}")

        # Convex decomposition (canonical space + l2c transform)
        convex_part_paths = None
        if decompose:
            if l2c_initial is None:
                raise RuntimeError(
                    f"CoACD requires l2c_transform (optimized_transform.pkl) but not found for {glb_path}. "
                    f"Ensure {transform_pkl} exists with 'l2c_transform' and 'scale_xyz' keys."
                )
            from mesh.decomposer import (
                verify_convex_parts, get_cache_meta, load_world_parts_if_fresh,
            )
            # Use finer threshold for Gemini (static collider) meshes. Fall
            # back to the regular threshold's cache when the Gemini one is
            # missing (same as the sequential runner); keeps mixed-
            # precompute scenarios runnable without manual recompute.
            folder_name = glb_path.parent.name  # e.g., "1", "2", ...
            is_gemini = folder_name in self.gemini_mesh_ids
            t = self.gemini_coacd_threshold if is_gemini else self.coacd_threshold
            fallback_thresholds = (
                [self.coacd_threshold]
                if is_gemini and self.coacd_threshold != self.gemini_coacd_threshold
                else None
            )

            # Read+consume the transient force-fresh flag.
            # When True (set by runner._reload_mesh after resample), bypass
            # both fast-path AND scene-level canonical cache for this single
            # load_mesh — and don't write the new canonical to the shared
            # cache (resample mesh has different topology than what the
            # cache was built for; we must not overwrite the shared entry).
            force_fresh = bool(getattr(self, "_runtime_force_fresh_canonical", False))
            self._runtime_force_fresh_canonical = False

            # Fast path: coacd_world/ next to the mesh. The unified verifier
            # opens its meta.json and re-hashes every (path, md5) pair it
            # recorded — so any drift in optimized_mesh.glb OR
            # optimized_transform.pkl invalidates atomically.
            fast_paths = None if force_fresh else load_world_parts_if_fresh(glb_path.parent)
            if fast_paths is not None:
                world_parts = [trimesh.load(str(p), force="mesh") for p in fast_paths]
                convex_part_paths = list(fast_paths)
                verify_convex_parts(mesh, world_parts, name=name or f"mesh{mesh_id}",
                                    outer_shell_used=False)
            else:
                _runtime_pkl = transform_pkl if transform_pkl.exists() else None
                world_parts, part_paths = decompose_mesh(
                    glb_path,
                    threshold=t,
                    precompute_dir=self.coacd_precompute_dir,
                    l2c_transform=l2c_initial,
                    require_cache=self.coacd_require_cache,
                    cache_dir_name=self.cache_dir_name,
                    fallback_thresholds=fallback_thresholds,
                    transform_pkl=_runtime_pkl,
                    force_recompute=force_fresh,
                    skip_save_canonical_cache=force_fresh,
                )
                convex_part_paths = part_paths

                # Check if outer shell was used during decomposition
                meta = get_cache_meta(glb_path, t, self.coacd_precompute_dir, cache_dir_name=self.cache_dir_name)
                outer_shell_used = meta.get("outer_shell_only", False) if meta else False

                # Verify convex parts match actual mesh surface
                verify_convex_parts(mesh, world_parts, name=name or f"mesh{mesh_id}",
                                    outer_shell_used=outer_shell_used)

        # VLM-estimated physical properties (optional). Loader does NOT fall back
        # to the source mesh_src dir — the upstream step (fitter / materialize_
        # postsim) is responsible for placing the JSON next to optimized_mesh.glb.
        physical_properties = None
        if self.use_vlm_physics:
            phys_path = glb_path.parent / "physical_properties.json"
            if phys_path.is_file():
                try:
                    import json
                    with open(phys_path, "r") as f:
                        physical_properties = json.load(f)
                except Exception as e:
                    print(f"  [vlm_phys] WARN: failed to parse {phys_path}: {e}")
                    physical_properties = None
            if physical_properties is None and self.require_vlm_physics:
                raise RuntimeError(
                    f"--require-vlm-physics set but physical_properties.json missing "
                    f"or unreadable at {phys_path}"
                )

        loaded = LoadedMesh(
            name=name,
            mesh_id=mesh_id,
            glb_path=glb_path,
            obj_path=obj_path,
            num_vertices=len(vertices),
            num_faces=len(mesh.faces),
            center_of_mass=center_of_mass,
            bounding_box_min=bbox_min,
            bounding_box_max=bbox_max,
            initial_position=initial_pos,
            initial_rotation=initial_rot,
            l2c_initial=l2c_initial,
            convex_part_paths=convex_part_paths,
            physical_properties=physical_properties,
        )

        self.loaded_meshes[name] = loaded
        return loaded

    def load_meshes(
        self,
        glb_paths: List[Path],
        decompose: bool = True,
    ) -> List[LoadedMesh]:
        """
        Load multiple meshes.

        Args:
            glb_paths: List of paths to GLB files
            decompose: If True, run convex decomposition on all meshes

        Returns:
            List of LoadedMesh instances
        """
        loaded = []
        for path in glb_paths:
            mesh = self.load_mesh(path, decompose=decompose)
            loaded.append(mesh)
            print(f"  Loaded: {mesh.name} ({mesh.num_vertices} verts, {mesh.num_faces} faces)")

        return loaded

    def clear(self):
        """Clear loaded meshes."""
        self.loaded_meshes.clear()
