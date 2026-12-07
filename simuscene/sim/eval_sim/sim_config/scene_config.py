"""
Scene and batch configuration for data pipeline.
Handles data_dir structure, filtering, and batch processing setup.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Dict, Any
import numpy as np



@dataclass
class SceneSpec:
    """
    Specification for a single scene to process.
    Defines data directory structure and filtering options.
    """
    
    # Required
    scene_id: str
    data_dir: Path
    
    # Mesh directory structure
    mesh_subdir: str = "meshes/0/sam3d_prefiltered"
    mesh_static_subdir: Optional[str] = None  # Static meshes (treated like ground)
    mesh_filename: str = "sam3d.glb"  # GLB filename within each object folder
    
    # Filtering
    filter_ids_file: Optional[str] = "filter_ids.txt"  # Relative to mesh_subdir
    post_filter_json: Optional[str] = None  # e.g., "masks/0/gpt_vl_filter_output.json"

    # Plane parameters
    plane_subdir: str = "planes"  # Subdirectory containing floor_plane_params_cv.npy

    # Wall parameters (defaults to plane_subdir if None)
    wall_subdir: Optional[str] = None

    # Extra static-collision mesh loaded alongside the wall_*.glb files.
    # Optional pre-baked background mesh (e.g. ground_aligned_p3d.glb from an
    # external baseline) loaded as an additional static wall body. Already in P3D frame — no vertex transform at load.
    extra_wall_glb_path: Optional[Path] = None

    # Output
    output_subdir: str = "physics_output"
    
    # Processing options
    skip_if_exists: bool = False
    render_result: bool = True
    
    def __post_init__(self):
        self.data_dir = Path(self.data_dir)
        if self.extra_wall_glb_path is not None:
            self.extra_wall_glb_path = Path(self.extra_wall_glb_path)
    
    @property
    def mesh_dir(self) -> Path:
        return self.data_dir / self.mesh_subdir

    @property
    def mesh_static_dir(self) -> Optional[Path]:
        """Directory for static meshes (treated like ground)."""
        if self.mesh_static_subdir is None:
            return None
        return self.data_dir / self.mesh_static_subdir

    @property
    def output_dir(self) -> Path:
        return self.data_dir / self.output_subdir
    
    @property
    def wall_mesh_dir(self) -> Path:
        """Directory to look for wall_*.glb files."""
        subdir = self.wall_subdir or self.plane_subdir
        return self.data_dir / subdir

    def get_plane_file_path(self, custom_output_dir: Optional[Path] = None) -> Path:
        """Get full path to plane parameters file."""
        return self.data_dir / self.plane_subdir / "floor_plane_params_cv.npy"


@dataclass
class MeshLoadingConfig:
    """Configuration for mesh loading behavior."""
    
    # Coordinate system handling
    # Set to True if you need to cancel any automatic transforms
    cancel_auto_transform: bool = False
    
    # Origin handling
    # If True, compute CoM and set it explicitly for physics
    compute_and_set_com: bool = True
    
    # Mass settings
    default_mass: float = 1.0
    use_density: bool = False  # If True, compute mass from volume
    density: float = 1000.0  # kg/m^3 (water density as default)

    # Transform pkl filename (for canonical->world transform loading)
    transform_filename: str = "optimized_transform.pkl"

    # If True, error on CoACD cache miss (requires precompute_coacd.py first)
    coacd_require_cache: bool = False


@dataclass
class BatchConfig:
    """Configuration for batch processing multiple scenes."""
    
    scenes: List[SceneSpec] = field(default_factory=list)
    
    # Shared configs
    mesh_loading: MeshLoadingConfig = field(default_factory=MeshLoadingConfig)
    
    # Processing
    continue_on_error: bool = True  # Skip scenes that fail (e.g. missing dirs)
    verbose: bool = True
    
    # Output
    batch_output_dir: Optional[Path] = None  # If set, override individual scene outputs
    save_batch_summary: bool = True
    
    @classmethod
    def from_data_dirs(
        cls,
        data_dirs: List[Path],
        **scene_kwargs,
    ) -> "BatchConfig":
        """Create batch config from list of data directories."""
        scenes = []
        for data_dir in data_dirs:
            scene_id = data_dir.name
            scenes.append(SceneSpec(
                scene_id=scene_id,
                data_dir=data_dir,
                **scene_kwargs,
            ))
        return cls(scenes=scenes)
    
    @classmethod
    def from_parent_dir(
        cls,
        parent_dir: Path,
        pattern: str = "*",
        **scene_kwargs,
    ) -> "BatchConfig":
        """Create batch config from all subdirectories matching pattern."""
        parent_dir = Path(parent_dir)
        plane_subdir = scene_kwargs.get("plane_subdir", "planes")
        data_dirs = sorted([
            d for d in parent_dir.glob(pattern)
            if (d.is_dir() and \
                (d / 'images' / '0' / "input.png").exists()
                    )
        ])
        return cls.from_data_dirs(data_dirs, **scene_kwargs)


@dataclass
class PlaneParams:
    """Ground plane parameters."""
    
    normal: np.ndarray  # (3,) unit normal
    point: np.ndarray   # (3,) point on plane
    
    @classmethod
    def from_npy(cls, path: Path) -> "PlaneParams":
        """
        Load from npy file.
        Expected format: [nx, ny, nz, px, py, pz]
        """
        params = np.load(path)

        if True:
            # plane params are stored in OpenCV convention
            # convert from cv into p3d space and flip gravity direction
            params[0] = -params[0]
            params[1] = -params[1]
            params[3] = -params[3]
            params[4] = -params[4]
        params[:3] = - params[:3]


        normal = params[0:3].astype(np.float64)
        point = params[3:6].astype(np.float64)

        # Normalize
        normal = normal / np.linalg.norm(normal)
        
        return cls(normal=normal, point=point)
    
    @property
    def gravity_direction(self) -> np.ndarray:
        """Gravity points opposite to plane normal."""
        return -self.normal
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "normal": self.normal.tolist(),
            "point": self.point.tolist(),
        }
