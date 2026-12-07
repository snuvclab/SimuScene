"""
Scene loader — orchestrates loading of meshes, filters, and plane parameters.
No USD or Isaac Sim dependency.
"""

from pathlib import Path
from typing import List, Optional, Set
from dataclasses import dataclass, field
import json
import numpy as np
import trimesh

from sim_config.scene_config import SceneSpec, PlaneParams, MeshLoadingConfig
from sim_data.filter import get_filter_ids, collect_valid_mesh_paths, FilterResult
from sim_data.mesh_loader import MeshLoader, LoadedMesh
from core.wall_hang_utils import WallHangSpec, load_wall_hang_file, map_indices_to_mesh_names
from mesh.wall_collision import prepare_wall_collision_proxy


@dataclass
class SceneData:
    """Complete data for a single scene."""

    scene_id: str
    data_dir: Path
    output_dir: Path

    # Loaded data
    meshes: List[LoadedMesh]
    plane: PlaneParams
    filter_result: FilterResult

    # Mesh paths for reference
    glb_paths: List[Path]

    # Static meshes (treated like ground)
    static_meshes: List[LoadedMesh] = None
    static_glb_paths: List[Path] = None

    # Gemini objects identified from mesh_mapping.json (may be force-static by policy)
    gemini_mesh_names: Set[str] = field(default_factory=set)

    # Wall meshes (static collision barriers)
    wall_meshes: List[trimesh.Trimesh] = field(default_factory=list)
    wall_collision_part_paths: List[List[Path]] = field(default_factory=list)

    # Wall-hung objects (connect constraints)
    wall_hang_specs: List[WallHangSpec] = field(default_factory=list)

    def __post_init__(self):
        if self.static_meshes is None:
            self.static_meshes = []
        if self.static_glb_paths is None:
            self.static_glb_paths = []

    def __repr__(self):
        return (
            f"SceneData(id={self.scene_id}, "
            f"meshes={len(self.meshes)}, "
            f"static_meshes={len(self.static_meshes)}, "
            f"excluded={len(self.filter_result.excluded_ids)})"
        )


class SceneLoader:
    """
    Loads complete scene data from a SceneSpec.
    No Isaac Sim dependency.
    """

    def __init__(
        self,
        mesh_config: Optional[MeshLoadingConfig] = None,
        coacd_threshold: float = 0.05,
        gemini_coacd_threshold: float = 0.02,
        coacd_precompute_dir: Optional[Path] = None,
        verbose: bool = True,
        cache_dir_name: str = "coacd_cache",
        no_gemini_classification: bool = False,
        use_vlm_physics: bool = True,
        require_vlm_physics: bool = False,
    ):
        self.mesh_config = mesh_config or MeshLoadingConfig()
        self.coacd_threshold = coacd_threshold
        self.gemini_coacd_threshold = gemini_coacd_threshold
        self.coacd_precompute_dir = coacd_precompute_dir
        self.verbose = verbose
        self.cache_dir_name = cache_dir_name
        # When True, force the Gemini-adjusted set to be empty so every object
        # uses the main coacd_threshold and remains a normal dynamic body.
        self.no_gemini_classification = no_gemini_classification
        # VLM physics flags forwarded to MeshLoader (see mesh_loader.py).
        self.use_vlm_physics = use_vlm_physics
        self.require_vlm_physics = require_vlm_physics
        self._mesh_loader: Optional[MeshLoader] = None

    def _log(self, msg: str):
        if self.verbose:
            print(msg, flush=True)

    def _get_mesh_loader(self) -> MeshLoader:
        """Get or create mesh loader."""
        if self._mesh_loader is None:
            self._mesh_loader = MeshLoader(
                default_mass=self.mesh_config.default_mass,
                transform_filename=self.mesh_config.transform_filename,
                coacd_threshold=self.coacd_threshold,
                gemini_coacd_threshold=self.gemini_coacd_threshold,
                coacd_precompute_dir=self.coacd_precompute_dir,
                coacd_require_cache=self.mesh_config.coacd_require_cache,
                cache_dir_name=self.cache_dir_name,
                use_vlm_physics=self.use_vlm_physics,
                require_vlm_physics=self.require_vlm_physics,
            )
        return self._mesh_loader

    @staticmethod
    def _derive_stage_stem(mesh_subdir: str) -> str:
        """Derive stage stem (e.g. 'stage2_input' or 'stage2_input_v2') from mesh_subdir path."""
        parts = Path(mesh_subdir).parts
        for part in parts:
            if part.startswith("stage2_input"):
                return part
        return "stage2_input"

    def _get_gemini_folder_ids(self, data_dir: Path, mesh_subdir: str = "") -> set:
        """Get Gemini object folder IDs (final/ indexing) from mesh_mapping.json.

        Returns set of folder name strings, e.g., {"1"} for NVS mode.
        """
        stage_stem = self._derive_stage_stem(mesh_subdir)
        mapping_path = data_dir / stage_stem / "meshes" / "mesh_mapping.json"
        if not mapping_path.exists():
            return set()
        try:
            with open(mapping_path, "r") as f:
                mapping = json.load(f)
        except (json.JSONDecodeError, IOError):
            return set()

        ids = set()
        for mesh_info in mapping.get("meshes", []):
            if mesh_info.get("source") == "adjusted":
                ids.add(str(mesh_info["output_idx"] + 1))
        return ids

    def _load_gemini_mesh_names(
        self,
        data_dir: Path,
        mesh_filename: str,
        loaded_meshes: List[LoadedMesh],
        mesh_subdir: str = "",
    ) -> Set[str]:
        """Identify Gemini object mesh names from mesh_mapping.json.

        Gemini objects (source="adjusted") are background objects generated from
        empty scene inpainting. They are identified here so downstream physics
        code can choose whether to keep them force-static or simulate them.

        Args:
            data_dir: Scene root directory (e.g., .../pencil_case/)
            mesh_filename: GLB filename stem (e.g., "optimized_mesh")
            loaded_meshes: Already-loaded meshes (to match names)
            mesh_subdir: Mesh subdirectory path (used to derive stage stem)

        Returns:
            Set of MuJoCo mesh names that are Gemini objects.
        """
        # mesh_mapping.json is always at {scene_dir}/{stage_stem}/meshes/
        stage_stem = self._derive_stage_stem(mesh_subdir)
        mapping_path = data_dir / stage_stem / "meshes" / "mesh_mapping.json"
        if not mapping_path.exists():
            return set()

        try:
            with open(mapping_path, "r") as f:
                mapping = json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            self._log(f"  Warning: Could not read mesh_mapping.json: {e}")
            return set()

        # Collect Gemini (adjusted) output_idx values
        gemini_output_idxs = set()
        for mesh_info in mapping.get("meshes", []):
            if mesh_info.get("source") == "adjusted":
                gemini_output_idxs.add(mesh_info["output_idx"])

        if not gemini_output_idxs:
            return set()

        # Map output_idx to MuJoCo mesh names.
        # In NVS mode (the standard pipeline), fitter obj_id = output_idx + 1.
        # The final/ directory uses fitter obj_ids as folder names.
        # MuJoCo mesh name = "{glb_stem}{folder_number}" (from mesh_loader.py).
        # We match by checking which loaded mesh IDs correspond to Gemini output_idxs.
        loaded_ids = {m.mesh_id: m.name for m in loaded_meshes}
        gemini_names = set()

        # Try both direct mapping and +1 offset (NVS mode)
        for idx in gemini_output_idxs:
            # NVS mode: fitter_obj_id = output_idx + 1
            nvs_id = idx + 1
            if nvs_id in loaded_ids:
                gemini_names.add(loaded_ids[nvs_id])
            # Direct mapping (non-NVS mode)
            elif idx in loaded_ids:
                gemini_names.add(loaded_ids[idx])

        if gemini_names:
            self._log(f"  Gemini objects: {sorted(gemini_names)}")

        return gemini_names

    def _collect_static_mesh_paths(
        self,
        mesh_dir: Path,
        mesh_filename: str = "sam3d.glb",
    ) -> List[Path]:
        """Collect paths to static mesh files (no filtering)."""
        paths = []
        for subdir in sorted(mesh_dir.iterdir()):
            if not subdir.is_dir() or subdir.name == "aligned_meshes":
                continue
            mesh_path = subdir / mesh_filename
            if mesh_path.exists():
                paths.append(mesh_path)
        return paths

    def load_scene(
        self,
        spec: SceneSpec,
        plane_file_override: Optional[Path] = None,
    ) -> SceneData:
        """
        Load complete scene from specification.

        Args:
            spec: Scene specification
            plane_file_override: Optional override for plane file path

        Returns:
            SceneData with all loaded components
        """
        self._log(f"\n{'='*60}")
        self._log(f"Loading scene: {spec.scene_id}")
        self._log(f"{'='*60}")

        spec.output_dir.mkdir(parents=True, exist_ok=True)

        # Step 1: Apply filters
        self._log("\n--- Filtering ---")
        filter_result = get_filter_ids(
            mesh_dir=spec.mesh_dir,
            filter_ids_file=spec.filter_ids_file,
            post_filter_json=spec.post_filter_json,
            data_dir=spec.data_dir,
        )
        self._log(f"Valid objects: {len(filter_result.valid_ids)}")
        self._log(f"Excluded objects: {len(filter_result.excluded_ids)}")

        # Step 2: Collect valid mesh paths
        glb_paths = collect_valid_mesh_paths(
            mesh_dir=spec.mesh_dir,
            filter_result=filter_result,
            mesh_filename=spec.mesh_filename,
        )
        self._log(f"\nFound {len(glb_paths)} mesh files")

        if not glb_paths:
            raise ValueError(f"No valid mesh files found in {spec.mesh_dir}")

        # Step 3: Load plane parameters
        self._log("\n--- Loading plane parameters ---")
        plane_path = plane_file_override or spec.get_plane_file_path()

        if not plane_path.exists():
            raise FileNotFoundError(f"Plane file not found: {plane_path}")

        plane = PlaneParams.from_npy(plane_path)
        self._log(f"Plane normal: {plane.normal}")
        self._log(f"Plane point: {plane.point}")

        # Step 4: Identify Gemini folder IDs (needed for CoACD threshold selection)
        if self.no_gemini_classification:
            gemini_folder_ids = set()
            self._log("  (--no-gemini-classification: every object uses main CoACD threshold)")
        else:
            gemini_folder_ids = self._get_gemini_folder_ids(spec.data_dir, spec.mesh_subdir)

        # Step 5: Load meshes (Gemini meshes use finer CoACD threshold)
        self._log("\n--- Loading meshes ---")
        loader = self._get_mesh_loader()
        loader.clear()
        loader.gemini_mesh_ids = gemini_folder_ids
        meshes = loader.load_meshes(glb_paths)
        self._log(f"\nLoaded {len(meshes)} meshes")

        # Step 6: Load static meshes if specified
        static_meshes = []
        static_glb_paths = []
        if spec.mesh_static_dir is not None and spec.mesh_static_dir.exists():
            self._log("\n--- Loading static meshes ---")
            static_glb_paths = self._collect_static_mesh_paths(
                spec.mesh_static_dir, spec.mesh_filename
            )
            if static_glb_paths:
                static_meshes = loader.load_meshes(static_glb_paths)
                self._log(f"\nLoaded {len(static_meshes)} static meshes")

        # Step 7: Map Gemini folder IDs to mesh names
        if self.no_gemini_classification:
            gemini_mesh_names = set()
        else:
            gemini_mesh_names = self._load_gemini_mesh_names(
                data_dir=spec.data_dir,
                mesh_filename=spec.mesh_filename,
                loaded_meshes=meshes,
                mesh_subdir=spec.mesh_subdir,
            )

        # Step 8: Load wall meshes (if they exist)
        wall_meshes = []
        wall_collision_part_paths = []
        wall_dir = spec.wall_mesh_dir
        if wall_dir.exists():
            wall_files = sorted(wall_dir.glob("wall_*.glb"))
            for wf in wall_files:
                self._log(f"  Loading wall mesh: {wf.name}")
                try:
                    wall_mesh = trimesh.load(str(wf), force="mesh")
                    # Convert from CV space to P3D space (flip X, Y)
                    verts = np.array(wall_mesh.vertices, dtype=np.float64)
                    verts[:, 0] = -verts[:, 0]
                    verts[:, 1] = -verts[:, 1]
                    wall_mesh.vertices = verts
                    collision_parts = prepare_wall_collision_proxy(
                        mesh_path=wf,
                        mesh=wall_mesh,
                        cache_dir_name=self.cache_dir_name,
                        verbose=self.verbose,
                    )
                    wall_meshes.append(wall_mesh)
                    wall_collision_part_paths.append(collision_parts)
                except Exception as e:
                    self._log(f"  Warning: Failed to load wall mesh {wf}: {e}")
            if wall_meshes:
                self._log(f"Loaded {len(wall_meshes)} wall meshes")

        # Step 8b: Extra static-collision mesh (e.g. a background mesh such as
        # pre-baked ground_aligned_p3d.glb). Already in P3D frame — no vertex
        # transform at load time. Loaded unconditionally on wall_dir, so an
        # empty <exp>/planes/ directory is still fine.
        extra_path = getattr(spec, "extra_wall_glb_path", None)
        if extra_path is not None and Path(extra_path).is_file():
            self._log(f"  Loading extra wall mesh (pre-baked P3D): {extra_path}")
            try:
                self._log(f"  [DEBUG] trimesh.load start for extra wall...")
                extra_mesh = trimesh.load(str(extra_path), force="mesh")
                self._log(f"  [DEBUG] trimesh.load done: {len(extra_mesh.vertices)} verts, "
                          f"{len(extra_mesh.faces)} faces")
                # Decimate very large meshes to prevent freeze in
                # classify_wall_mesh / _repair_mesh / CoACD.
                _EXTRA_WALL_MAX_FACES = 50_000
                if len(extra_mesh.faces) > _EXTRA_WALL_MAX_FACES:
                    self._log(f"  Decimating extra wall mesh from {len(extra_mesh.faces)} "
                              f"to {_EXTRA_WALL_MAX_FACES} faces")
                    extra_mesh = extra_mesh.simplify_quadric_decimation(_EXTRA_WALL_MAX_FACES)
                    self._log(f"  Decimated: {len(extra_mesh.vertices)} verts, "
                              f"{len(extra_mesh.faces)} faces")
                self._log(f"  [DEBUG] prepare_wall_collision_proxy start...")
                collision_parts = prepare_wall_collision_proxy(
                    mesh_path=extra_path,
                    mesh=extra_mesh,
                    cache_dir_name=self.cache_dir_name,
                    verbose=self.verbose,
                )
                wall_meshes.append(extra_mesh)
                wall_collision_part_paths.append(collision_parts)
                self._log(f"  Extra wall mesh loaded ({len(extra_mesh.vertices)} verts, "
                          f"{len(extra_mesh.faces)} faces)")
            except Exception as e:
                self._log(f"  Warning: Failed to load extra wall mesh {extra_path}: {e}")

        # Step 9: Load wall-hang specs (fixed_on_wall.txt)
        wall_hang_specs = []
        stage_stem = self._derive_stage_stem(spec.mesh_subdir)
        wall_hang_path = spec.data_dir / stage_stem / "meshes" / "fixed_on_wall.txt"
        index_to_pins = load_wall_hang_file(wall_hang_path)
        if index_to_pins:
            if not wall_meshes:
                self._log(f"  Warning: fixed_on_wall.txt found but no wall meshes loaded — skipping wall-hang")
            else:
                # Mirror eval_physics_plausibility._exp_subdir_is_zero_indexed:
                # external baselines (gen3dsr / 3dregen) keep final/{i}/ at GT
                # 0-indexed, while our pipeline emits 1-indexed final/{i}/.
                exp_path_str = str(spec.output_dir)
                nvs_mode = not (("gen3dsr" in exp_path_str) or ("3dregen" in exp_path_str))
                wall_hang_specs = map_indices_to_mesh_names(index_to_pins, meshes, nvs_mode=nvs_mode)
                if wall_hang_specs:
                    self._log(f"  Wall-hung objects (nvs_mode={nvs_mode}): {[(s.mesh_name, s.num_pins) for s in wall_hang_specs]}")

        return SceneData(
            scene_id=spec.scene_id,
            data_dir=spec.data_dir,
            output_dir=spec.output_dir,
            meshes=meshes,
            plane=plane,
            filter_result=filter_result,
            glb_paths=glb_paths,
            static_meshes=static_meshes,
            static_glb_paths=static_glb_paths,
            gemini_mesh_names=gemini_mesh_names,
            wall_meshes=wall_meshes,
            wall_collision_part_paths=wall_collision_part_paths,
            wall_hang_specs=wall_hang_specs,
        )

    def cleanup(self):
        """Clean up resources."""
        if self._mesh_loader:
            self._mesh_loader.clear()
