"""
Data loading for Object Fitter.

Loads meshes from input view (meshes/0/{mesh_subdir}).
Loads cameras and masks from _gt_videos.
"""

import json
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import trimesh

from fitter_utils import (
    to_4x4, opencv_to_p3d_camera, decompose_l2c_transform, compose_l2c_transform,
    rotation_6d_to_matrix, matrix_to_rotation_6d, p3d_matrix_to_standard
)


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class ObjectState:
    """Optimizable state for a single object.

    The mesh (sam3d.glb) is stored in P3D camera space.
    We optimize R, T, and per-axis scale (via bbox_size) on top of initial l2c.

    Scaling approach:
    - canonical_verts are in local space (unit-ish scale)
    - init_bbox_size is the initial bounding box extents
    - log_bbox_scale (3,) are optimizable per-axis scale factors
    - Current bbox = init_bbox_size * exp(log_bbox_scale)
    - Per-axis scale applied as: v_world = R @ (v_canonical * scale_xyz) + t
    """
    obj_id: int

    # Initial l2c transform (from transforms.pkl)
    init_l2c: np.ndarray  # (4, 4)
    init_rotation: np.ndarray  # (3, 3)
    init_translation: np.ndarray  # (3,)
    init_scale: float  # Initial uniform scale (from decomposition)

    # Mesh vertices/faces in LOCAL space (before l2c)
    canonical_verts: torch.Tensor  # (V, 3)
    canonical_faces: torch.Tensor  # (F, 3)

    # For visualization
    color: np.ndarray  # (3,) RGB [0, 255]

    # Initial bbox size (for per-axis scaling reference)
    bbox_size: np.ndarray  # (3,) initial extents [bx, by, bz]

    # Vertex colors from GLB mesh (optional, for textured rendering)
    vertex_colors: Optional[torch.Tensor] = None  # (V, 3) float32 [0, 1]

    # Pre-computed CoACD collision pieces in LOCAL space (optional)
    collision_pieces: Optional[List[np.ndarray]] = None  # List of (V_i, 3) per convex piece
    collision_faces: Optional[List[np.ndarray]] = None   # List of (F_i, 3) per convex piece

    # Scale mode
    isotropic_scale: bool = False  # If True, use single uniform scale instead of per-axis

    # Optimizable parameters
    rotation_6d: nn.Parameter = None  # (6,)
    translation: nn.Parameter = None  # (3,)
    log_bbox_scale: nn.Parameter = None  # (1,) if isotropic, (3,) if anisotropic

    def __post_init__(self):
        device = self.canonical_verts.device

        R_tensor = torch.tensor(self.init_rotation, dtype=torch.float32, device=device)
        rot_6d = matrix_to_rotation_6d(R_tensor.unsqueeze(0)).squeeze(0)
        self.rotation_6d = nn.Parameter(rot_6d)

        self.translation = nn.Parameter(
            torch.tensor(self.init_translation, dtype=torch.float32, device=device)
        )

        # Scale factors - initialize with the decomposed uniform scale
        # canonical_verts = original_verts @ l2c_inv, so we need to apply l2c to get back
        # The original l2c had uniform scale init_scale, so start each axis with that
        init_log_scale = np.log(self.init_scale)
        if self.isotropic_scale:
            self.log_bbox_scale = nn.Parameter(
                torch.tensor([init_log_scale], dtype=torch.float32, device=device)
            )
        else:
            self.log_bbox_scale = nn.Parameter(
                torch.tensor([init_log_scale, init_log_scale, init_log_scale],
                            dtype=torch.float32, device=device)
            )

        # Store init_bbox_size as tensor for convenience
        self._init_bbox_size_tensor = torch.tensor(
            self.bbox_size, dtype=torch.float32, device=device
        )

    def get_rotation_matrix(self) -> torch.Tensor:
        return rotation_6d_to_matrix(self.rotation_6d.unsqueeze(0)).squeeze(0)

    def get_scale(self) -> torch.Tensor:
        """Get per-axis scale factors (3,). Uniform if isotropic."""
        if self.isotropic_scale:
            return torch.exp(self.log_bbox_scale).expand(3)
        return torch.exp(self.log_bbox_scale)

    def get_current_bbox_size(self) -> torch.Tensor:
        """Get current bbox size = init_bbox_size * scale."""
        return self._init_bbox_size_tensor * self.get_scale()

    def get_l2c_transform(self) -> torch.Tensor:
        """Get local-to-camera transform with per-axis scaling.

        Returns (4, 4) matrix that applies: v_world = R @ (S @ v_local) + t
        where S is diagonal per-axis scale matrix.
        """
        R = self.get_rotation_matrix()  # (3, 3)
        s = self.get_scale()  # (3,)
        t = self.translation  # (3,)

        # Build transform: R @ diag(s) gives rotation with per-axis scaling
        l2c = torch.eye(4, device=R.device, dtype=R.dtype)
        l2c[:3, :3] = R @ torch.diag(s)  # Per-axis scaling then rotation
        l2c[:3, 3] = t
        return l2c

    def get_world_verts(self) -> torch.Tensor:
        """Get mesh vertices in world (P3D camera) space with per-axis scaling."""
        R = self.get_rotation_matrix()  # (3, 3)
        s = self.get_scale()  # (3,)
        t = self.translation  # (3,)

        # Apply per-axis scaling, then rotation, then translation
        # v_world = R @ (v_canonical * s) + t
        scaled_verts = self.canonical_verts * s  # (V, 3) * (3,) broadcasts
        rotated_verts = torch.einsum('ij,vj->vi', R, scaled_verts)  # (V, 3)
        return rotated_verts + t

    def get_com(self) -> torch.Tensor:
        return self.get_world_verts().mean(dim=0)

    def parameters(self) -> List[nn.Parameter]:
        return [self.rotation_6d, self.translation, self.log_bbox_scale]


def load_collision_pieces(
    mesh_dir: Path, obj_id: int
) -> Tuple[Optional[List[np.ndarray]], Optional[List[np.ndarray]]]:
    """Load pre-computed CoACD collision pieces from disk.

    Looks for OBJ files in {mesh_dir}/{obj_id}/collision/.
    Pieces are in GLB coordinate space (same as the original mesh).

    Returns:
        (verts_list, faces_list) — lists of per-piece vertex/face arrays,
        or (None, None) if no collision directory exists.
    """
    collision_dir = mesh_dir / str(obj_id) / "collision"
    if not collision_dir.exists():
        return None, None

    obj_files = sorted(collision_dir.glob("*.obj"))
    if not obj_files:
        return None, None

    verts_list, faces_list = [], []
    for obj_file in obj_files:
        piece = trimesh.load(str(obj_file), force='mesh')
        verts_list.append(piece.vertices.astype(np.float32))
        faces_list.append(piece.faces.astype(np.int64))

    return verts_list, faces_list


def compute_collision_pieces_coacd(
    vertices: np.ndarray,
    faces: np.ndarray,
    threshold: float = 0.05,
    max_convex_hull: int = -1,
    mcts_iterations: int = 150,
    mcts_nodes: int = 20,
    max_ch_vertex: int = 256,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Compute CoACD convex decomposition from canonical mesh vertices/faces.

    Runs CoACD directly on the provided mesh. Input and output are both in
    canonical (object-local) space — no coordinate transforms needed.

    Args:
        vertices: (V, 3) mesh vertices in canonical space.
        faces: (F, 3) face indices.
        threshold: Concavity threshold (lower = more pieces, higher fidelity).
        max_convex_hull: Max number of convex hulls (-1 = unlimited).
        mcts_iterations: MCTS search iterations.
        mcts_nodes: MCTS search nodes.
        max_ch_vertex: Max vertices per convex hull.

    Returns:
        (verts_list, faces_list) — lists of per-piece numpy arrays in canonical space.
    """
    import coacd
    coacd.set_log_level("error")

    mesh = coacd.Mesh(vertices.astype(np.float64), faces.astype(np.int32))
    result = coacd.run_coacd(
        mesh,
        threshold=threshold,
        max_convex_hull=max_convex_hull,
        mcts_iterations=mcts_iterations,
        mcts_nodes=mcts_nodes,
        max_ch_vertex=max_ch_vertex,
    )

    verts_list, faces_list = [], []
    for piece_verts, piece_faces in result:
        verts_list.append(np.asarray(piece_verts, dtype=np.float32))
        faces_list.append(np.asarray(piece_faces, dtype=np.int64))

    return verts_list, faces_list


@dataclass
class CameraData:
    """Camera data for rendering."""
    subvid_id: str
    frame_idx: int
    c2w: np.ndarray  # (4, 4) P3D convention, relative to input
    w2c: np.ndarray  # (4, 4)
    intrinsic: np.ndarray  # (3, 3) pixel coords
    image_size: Tuple[int, int]  # (W, H)
    gt_mask: Optional[np.ndarray] = None  # (H, W) int with obj_ids


@dataclass
class MaskConfidenceData:
    """Mask confidence data from SAM3 tracking.

    Contains raw logit masks and instance confidence scores for weighting losses.

    Attributes:
        raw_soft_masks: Dict[obj_id, Tensor(T, H, W)] - unbounded logits (~-10 to +10)
        instance_confidence: Dict[obj_id, Tensor(T,)] - per-frame confidence (0.0 to 1.0)
        n_frames: Number of frames
        available: Whether soft masks and confidence data are available
    """
    raw_soft_masks: Optional[Dict[int, torch.Tensor]] = None  # Dict[obj_id, (T, H, W)]
    instance_confidence: Optional[Dict[int, torch.Tensor]] = None  # Dict[obj_id, (T,)]
    n_frames: int = 0
    available: bool = False


@dataclass
class PlaneParams:
    """Ground plane parameters for contact loss.

    Stores plane normal and a point on the plane. The plane is defined as:
    (v - point) · normal = 0

    The normal should point "up" (away from gravity).
    """
    normal: np.ndarray  # (3,) unit normal pointing up
    point: np.ndarray   # (3,) point on plane

    @classmethod
    def from_npy(cls, path: Path) -> "PlaneParams":
        """Load from floor_plane_params_cv.npy with CV to P3D conversion.

        Expected format: [nx, ny, nz, px, py, pz]
        Applies coordinate conversion from OpenCV (X-right, Y-down, Z-forward)
        to PyTorch3D (X-left, Y-up, Z-forward).
        """
        params = np.load(str(path)).copy()

        # Convert from CV to P3D space (flip X, Y for both normal and point)
        params[0] = -params[0]  # normal X
        params[1] = -params[1]  # normal Y
        params[3] = -params[3]  # point X
        params[4] = -params[4]  # point Y
        # Flip normal direction (original normal points down into ground)
        params[:3] = -params[:3]

        normal = params[0:3].astype(np.float64)
        point = params[3:6].astype(np.float64)

        # Normalize
        normal = normal / np.linalg.norm(normal)

        return cls(normal=normal, point=point)

    def distance_to_plane(self, points: torch.Tensor) -> torch.Tensor:
        """Compute signed distance from points to plane.

        Args:
            points: (..., 3) tensor of 3D points

        Returns:
            (...,) tensor of signed distances (positive = above plane)
        """
        normal_t = torch.tensor(self.normal, dtype=points.dtype, device=points.device)
        point_t = torch.tensor(self.point, dtype=points.dtype, device=points.device)
        return torch.einsum('...i,i->...', points - point_t, normal_t)


@dataclass
class ContactInfo:
    """Contact information for an object from physics simulation.

    Stores which vertices of this object are in contact with the ground
    or other objects.
    """
    obj_id: int
    mesh_id: int
    object_name: str  # e.g., "object_0"
    contact_vertex_ids: np.ndarray  # (N,) indices into canonical_verts
    contact_normals: np.ndarray     # (N, 3) per-vertex contact normals (pointing away from contact)
    contact_objects: List[str]      # "ground" or "object_X" for each vertex

    def get_ground_contact_ids(self) -> np.ndarray:
        """Get vertex IDs that are in contact with ground."""
        if len(self.contact_vertex_ids) == 0:
            return np.array([], dtype=np.int64)
        mask = np.array([obj == "ground" for obj in self.contact_objects])
        return self.contact_vertex_ids[mask]

    def get_ground_contact_normals(self) -> np.ndarray:
        """Get contact normals for ground-contacted vertices."""
        if len(self.contact_vertex_ids) == 0:
            return np.zeros((0, 3), dtype=np.float64)
        mask = np.array([obj == "ground" for obj in self.contact_objects])
        return self.contact_normals[mask]

    def get_object_contacts(self) -> Dict[str, np.ndarray]:
        """Get vertex IDs grouped by which object they contact.

        Returns:
            Dict mapping contact_object_name -> array of vertex ids
        """
        result: Dict[str, List[int]] = {}
        for vid, obj in zip(self.contact_vertex_ids, self.contact_objects):
            if obj == "ground":
                continue
            if obj not in result:
                result[obj] = []
            result[obj].append(vid)
        return {k: np.array(v, dtype=np.int64) for k, v in result.items()}

    def get_object_contact_normals(self) -> Dict[str, np.ndarray]:
        """Get contact normals grouped by which object they contact.

        Returns:
            Dict mapping contact_object_name -> (K, 3) array of normals
        """
        result: Dict[str, List[np.ndarray]] = {}
        for i, (vid, obj) in enumerate(zip(self.contact_vertex_ids, self.contact_objects)):
            if obj == "ground":
                continue
            if obj not in result:
                result[obj] = []
            result[obj].append(self.contact_normals[i])
        return {k: np.array(v, dtype=np.float64) for k, v in result.items()}


@dataclass
class ContactCorrespondence:
    """Pre-computed vertex correspondences for object-object contacts.

    Stores vertex correspondences between two objects in contact.
    Used for normal-aligned contact loss.
    """
    obj_a_id: int                   # Object A's obj_id
    obj_b_id: int                   # Object B's obj_id
    v_a_indices: np.ndarray         # (K,) vertex indices on object A
    v_b_indices: np.ndarray         # (K,) corresponding vertex indices on object B
    normals: np.ndarray             # (K, 3) contact normals (from A's perspective, pointing toward B)


# =============================================================================
# Data Loader
# =============================================================================

class ObjectFitterDataLoader:
    """Load meshes from input view and cameras from gt_videos."""

    def __init__(self, scene_dir: Path, config: dict):
        self.scene_dir = scene_dir
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.mesh_subdir = config['data']['mesh_subdir']
        self.video_source = config['data']['video_source']
        self.max_mean_bbox = config['data']['max_mean_bbox']
        self.use_moge_intrinsics = config['data'].get('use_moge_intrinsics', False)
        self.skip_filter_ids = config['data'].get('skip_filter_ids', False)
        self.nvs_mode = config['data'].get('nvs_mode', False)
        self.render_size = config['data'].get('render_size', 1024)
        self.isotropic_scale = config['data'].get('isotropic_scale', False)
        self.only_input_view = config['data'].get('only_input_view', False)
        self.mesh_source = config['data'].get('mesh_source', 'meshes')
        self.nvs_camera_subdir = config['data'].get('nvs_camera_subdir', 'pi3')
        self.nvs_pose_source = config['data'].get('nvs_pose_source', 'pi3')

        # Cached
        self._vggt_data: Dict[str, Dict] = {}
        self._cameras: Dict[str, Dict[int, CameraData]] = {}
        self._input_intrinsic: Optional[np.ndarray] = None
        self._input_image_size: Optional[Tuple[int, int]] = None
        self._render_resolution: Optional[Tuple[int, int]] = None  # (W_render, H_render)
        self._filter_ids: set = set()  # Object IDs to exclude

        # Mask confidence data (from SAM3 tracking logits)
        self._mask_confidence: Dict[str, MaskConfidenceData] = {}  # subvid_id -> data
        self._mask_confidence_available: bool = False  # True if ANY subvid has confidence data

    def _compute_aspect_ratio_crop(
        self, padded_W: int, padded_H: int, target_aspect: float
    ) -> Tuple[int, int, int, int]:
        """Compute center crop to match target aspect ratio.

        NVS frames are zero-padded. This computes the crop region to
        restore the original aspect ratio.

        Args:
            padded_W, padded_H: Padded image size
            target_aspect: Target aspect ratio (W/H)

        Returns:
            (x_start, y_start, crop_W, crop_H)
        """
        current_aspect = padded_W / padded_H

        if current_aspect > target_aspect:
            # Image is wider than target, crop width (center crop horizontally)
            crop_H = padded_H
            crop_W = int(padded_H * target_aspect)
            x_start = (padded_W - crop_W) // 2
            y_start = 0
        else:
            # Image is taller than target, crop height (center crop vertically)
            crop_W = padded_W
            crop_H = int(padded_W / target_aspect)
            x_start = 0
            y_start = (padded_H - crop_H) // 2

        return x_start, y_start, crop_W, crop_H

    def _apply_crop_to_intrinsic(
        self, intr: np.ndarray, x_start: int, y_start: int
    ) -> np.ndarray:
        """Adjust intrinsic matrix after cropping.

        Args:
            intr: (3, 3) intrinsic matrix
            x_start, y_start: Crop origin

        Returns:
            Adjusted intrinsic matrix
        """
        intr_cropped = intr.copy()
        intr_cropped[0, 2] -= x_start  # cx
        intr_cropped[1, 2] -= y_start  # cy
        return intr_cropped

    def _compute_render_resolution(self, W_orig: int, H_orig: int) -> Tuple[int, int]:
        """Compute render resolution from original aspect ratio.

        Always scales so longest edge equals render_size while preserving aspect ratio.
        This ensures consistent memory usage regardless of original image size.

        Args:
            W_orig, H_orig: Original image dimensions

        Returns:
            (W_render, H_render) tuple
        """
        if self._render_resolution is not None:
            return self._render_resolution

        # Always scale to render_size for consistent memory usage
        if W_orig >= H_orig:
            W_render = self.render_size
            H_render = int(H_orig * self.render_size / W_orig)
        else:
            H_render = self.render_size
            W_render = int(W_orig * self.render_size / H_orig)

        self._render_resolution = (W_render, H_render)
        print(f"  [Render resolution] {W_orig}x{H_orig} -> {W_render}x{H_render}")
        return W_render, H_render

    def _scale_intrinsics_to_size(
        self, K: np.ndarray, W_src: int, H_src: int, W_dst: int, H_dst: int
    ) -> np.ndarray:
        """Scale intrinsics from source size to destination size.

        Args:
            K: (3, 3) intrinsic matrix for source size
            W_src, H_src: Source image size
            W_dst, H_dst: Destination image size

        Returns:
            Scaled intrinsic matrix for destination size
        """
        K_scaled = K.copy()
        scale_x = W_dst / W_src
        scale_y = H_dst / H_src
        K_scaled[0, 0] *= scale_x  # fx
        K_scaled[1, 1] *= scale_y  # fy
        K_scaled[0, 2] *= scale_x  # cx
        K_scaled[1, 2] *= scale_y  # cy
        return K_scaled

    def _load_input_intrinsics(self) -> Tuple[np.ndarray, Tuple[int, int]]:
        """Load intrinsics for input frame at RENDER resolution.

        All cameras (input and NVS) use the same render resolution for consistency.

        GT mode: Load from depths/0/depth.npz (MoGe format)
        NVS mode:
          - Get ORIGINAL image size from depth.npz
          - Get vggt intrinsics (for NVS padded size) and adjust to original aspect
          - Scale to render resolution

        Returns:
            (intrinsic, image_size) where image_size is render resolution
        """
        if self._input_intrinsic is not None:
            return self._input_intrinsic, self._input_image_size

        if self.nvs_mode:
            # ============================================================
            # Step 1: Get ORIGINAL image size from depth.npz
            # ============================================================
            depth_path = self.scene_dir.parent / 'depths' / '0' / 'depth.npz'
            if not depth_path.exists():
                raise FileNotFoundError(f"Depth file not found: {depth_path}")

            depth_data = np.load(str(depth_path))
            H_orig, W_orig = depth_data['depth'].shape
            K_norm = depth_data['intrinsics']  # Normalized [0,1]
            print(f"  [NVS mode] Original input size from depth: {W_orig}x{H_orig}")

            # Build intrinsics at original size from depth
            K_orig = K_norm.copy()
            K_orig[0, 0] *= W_orig  # fx
            K_orig[1, 1] *= H_orig  # fy
            K_orig[0, 2] *= W_orig  # cx
            K_orig[1, 2] *= H_orig  # cy

            # ============================================================
            # If only_input_view, use depth intrinsics directly (no NVS videos needed)
            # ============================================================
            if self.only_input_view:
                print("  [NVS mode + only_input_view] Using depth intrinsics directly (no NVS videos needed)")

                # Scale to render resolution
                W_render, H_render = self._compute_render_resolution(W_orig, H_orig)
                K = self._scale_intrinsics_to_size(K_orig, W_orig, H_orig, W_render, H_render)

                print(f"  [NVS mode] Depth intrinsics: fx={K_orig[0,0]:.1f}, fy={K_orig[1,1]:.1f}")
                print(f"  [NVS mode] Render intrinsics: fx={K[0,0]:.1f}, fy={K[1,1]:.1f}, cx={K[0,2]:.1f}, cy={K[1,2]:.1f}")

                self._input_intrinsic = K
                self._input_image_size = (W_render, H_render)
                return K, (W_render, H_render)

            # ============================================================
            # Step 2: Get vggt intrinsics (for NVS padded size)
            # ============================================================
            videos_dir = self.scene_dir / self.video_source
            if not videos_dir.exists():
                raise FileNotFoundError(f"Video directory not found: {videos_dir}")

            # Find first subvid with vggt output
            vggt_path = None
            for subvid_dir in sorted(videos_dir.iterdir()):
                if not subvid_dir.is_dir():
                    continue
                candidate = subvid_dir / self.nvs_camera_subdir / 'output.pkl'
                if candidate.exists():
                    vggt_path = candidate
                    break

            if vggt_path is None:
                raise FileNotFoundError(
                    f"No {self.nvs_camera_subdir}/output.pkl found in {videos_dir}"
                )

            with open(vggt_path, 'rb') as f:
                vggt_data = pickle.load(f)

            intrinsics = vggt_data['intrinsic']
            frame_indices = vggt_data.get('frame_indices', [])

            # Find input frame (frame_idx = -1)
            input_idx = None
            for vggt_idx, fidx in enumerate(frame_indices):
                if fidx == -1:
                    input_idx = vggt_idx
                    break

            if input_idx is None:
                input_idx = 0

            K_vggt = intrinsics[input_idx].copy()
            # vggt intrinsics are for NVS padded size
            W_nvs = int(K_vggt[0, 2] * 2)
            H_nvs = int(K_vggt[1, 2] * 2)
            print(f"  [NVS mode] NVS padded size from vggt: {W_nvs}x{H_nvs}")

            # ============================================================
            # Step 3: Adjust vggt intrinsics from NVS size to original aspect
            # NVS frame = original image CENTER-PADDED to different aspect
            # To go back: compute crop (shift cx, cy only for pure crop)
            # ============================================================
            orig_aspect = W_orig / H_orig

            # Compute what crop region in NVS frame corresponds to original aspect
            x_start, y_start, crop_W, crop_H = self._compute_aspect_ratio_crop(
                W_nvs, H_nvs, orig_aspect
            )

            # Adjust intrinsics for crop (fx, fy stay same, cx, cy shift)
            K_cropped = K_vggt.copy()
            K_cropped[0, 2] -= x_start  # cx
            K_cropped[1, 2] -= y_start  # cy

            print(f"  [NVS mode] Crop region: ({crop_W}x{crop_H})")
            print(f"  [NVS mode] After crop: fx={K_cropped[0,0]:.1f}, fy={K_cropped[1,1]:.1f}, cx={K_cropped[0,2]:.1f}, cy={K_cropped[1,2]:.1f}")

            # ============================================================
            # Step 4: Scale to render resolution
            # ============================================================
            W_render, H_render = self._compute_render_resolution(W_orig, H_orig)
            K = self._scale_intrinsics_to_size(K_cropped, crop_W, crop_H, W_render, H_render)

            print(f"  [NVS mode] Render intrinsics: fx={K[0,0]:.1f}, fy={K[1,1]:.1f}, cx={K[0,2]:.1f}, cy={K[1,2]:.1f}")

            self._input_intrinsic = K
            self._input_image_size = (W_render, H_render)
            return K, (W_render, H_render)
        else:
            # GT mode: load from depths/0/depth.npz
            depth_path = self.scene_dir / 'depths' / '0' / 'depth.npz'
            if not depth_path.exists():
                raise FileNotFoundError(f"Depth file not found: {depth_path}")

            data = np.load(str(depth_path))
            K_norm = data['intrinsics']  # Normalized [0,1]
            depth = data['depth']
            H_orig, W_orig = depth.shape

            # Build intrinsics at original size
            K_orig = K_norm.copy()
            K_orig[0, 0] *= W_orig
            K_orig[1, 1] *= H_orig
            K_orig[0, 2] *= W_orig
            K_orig[1, 2] *= H_orig

            # Scale to render resolution
            W_render, H_render = self._compute_render_resolution(W_orig, H_orig)
            K = self._scale_intrinsics_to_size(K_orig, W_orig, H_orig, W_render, H_render)

            self._input_intrinsic = K
            self._input_image_size = (W_render, H_render)
            return K, (W_render, H_render)

    def load_input_meshes(self) -> Dict[int, ObjectState]:
        """Load meshes from mesh directory.

        GT mode: meshes/0/{mesh_subdir}/{obj_id}/
        NVS mode: meshes/{obj_id}/

        Excludes objects listed in filter_ids.txt if present.
        """
        if self.nvs_mode:
            # NVS mode: {mesh_source}/{obj_id}/
            mesh_dir = self.scene_dir / self.mesh_source
        else:
            # GT mode: meshes/0/{mesh_subdir}/{obj_id}/
            mesh_dir = self.scene_dir / 'meshes' / '0' / self.mesh_subdir

        if not mesh_dir.exists():
            raise FileNotFoundError(f"Mesh directory not found: {mesh_dir}")

        print(f"Loading meshes from: {mesh_dir}")

        # Load filter_ids if exists (unless skip_filter_ids is set)
        filter_ids = set()
        if not self.skip_filter_ids:
            filter_ids_path = mesh_dir / 'filter_ids.txt'
            if filter_ids_path.exists():
                with open(filter_ids_path, 'r') as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            try:
                                filter_ids.add(int(line))
                            except ValueError:
                                pass
                print(f"Filtering out {len(filter_ids)} objects: {sorted(filter_ids)}")
        else:
            print("Skipping filter_ids (skip_filter_ids=True)")

        # Store filter_ids for use in mask loading
        self._filter_ids = filter_ids

        obj_dirs = sorted([d for d in mesh_dir.iterdir() if d.is_dir()])
        colors = self._generate_colors(len(obj_dirs))

        object_states = {}

        for idx, obj_dir in enumerate(obj_dirs):
            try:
                raw_obj_id = int(obj_dir.name)
            except ValueError:
                continue

            # NVS mode: add +1 offset to avoid conflict with background (0)
            obj_id = raw_obj_id + 1 if self.nvs_mode else raw_obj_id

            # Skip filtered objects (check raw_obj_id for filter)
            if raw_obj_id in filter_ids:
                print(f"  Skipping obj {obj_id}: in filter_ids.txt")
                continue

            mesh_path = obj_dir / 'sam3d.glb'
            transform_path = obj_dir / 'transforms.pkl'

            if not mesh_path.exists() or not transform_path.exists():
                print(f"  Skipping obj {obj_id}: missing files")
                continue

            try:
                mesh = trimesh.load(str(mesh_path))
                if isinstance(mesh, trimesh.Scene):
                    mesh = mesh.to_geometry()

                with open(transform_path, 'rb') as f:
                    tf_data = pickle.load(f)

                l2c = tf_data['l2c_transform']
                if l2c.ndim == 3:
                    l2c = l2c[0]
                if l2c.shape == (3, 4):
                    l2c = to_4x4(l2c)

                # Convert from PyTorch3D row-major to standard column-major format
                # SAM3D saves l2c in P3D format (row-vector convention)
                l2c = p3d_matrix_to_standard(l2c)

                R, t, s = decompose_l2c_transform(l2c)

                bbox_size = mesh.bounding_box.extents
                # Skip size filtering in NVS mode (meshes are pre-filtered)
                if not self.nvs_mode and np.mean(bbox_size) > self.max_mean_bbox:
                    print(f"  Skipping obj {obj_id}: bbox too large ({np.mean(bbox_size):.2f}m)")
                    continue

                l2c_inv = np.linalg.inv(l2c)
                canonical_mesh = mesh.copy()
                canonical_mesh.apply_transform(l2c_inv)

                canonical_verts = torch.tensor(
                    canonical_mesh.vertices, dtype=torch.float32, device=self.device
                )
                canonical_faces = torch.tensor(
                    canonical_mesh.faces, dtype=torch.int64, device=self.device
                )

                # Extract vertex colors from GLB mesh (if available)
                vert_colors_tensor = None
                try:
                    if hasattr(mesh.visual, 'vertex_colors') and mesh.visual.vertex_colors is not None:
                        vc = np.array(mesh.visual.vertex_colors)[:, :3].astype(np.float32) / 255.0
                        vert_colors_tensor = torch.tensor(vc, dtype=torch.float32, device=self.device)
                except Exception:
                    pass

                obj_state = ObjectState(
                    obj_id=obj_id,
                    init_l2c=l2c,
                    init_rotation=R,
                    init_translation=t,
                    init_scale=s,
                    canonical_verts=canonical_verts,
                    canonical_faces=canonical_faces,
                    color=colors[idx],
                    bbox_size=bbox_size,
                    vertex_colors=vert_colors_tensor,
                    isotropic_scale=self.isotropic_scale,
                )

                # Sanity check of the transformation chain
                original_verts = np.array(mesh.vertices)  # sam3d.glb vertices

                # Check 1: Does decompose/compose give same l2c?
                l2c_recomposed = compose_l2c_transform(R, t, s)
                l2c_diff = np.abs(l2c - l2c_recomposed).max()

                # Check 2: Does get_l2c_transform match?
                l2c_from_state = obj_state.get_l2c_transform().detach().cpu().numpy()
                l2c_state_diff = np.abs(l2c - l2c_from_state).max()

                # Check 3: Does canonical + l2c == original?
                world_verts = obj_state.get_world_verts().detach().cpu().numpy()
                verts_diff = np.abs(original_verts - world_verts).max()

                if l2c_diff > 1e-6 or l2c_state_diff > 1e-6 or verts_diff > 1e-4:
                    print(f"  [DEBUG] obj {obj_id}: MISMATCH!")
                    print(f"    l2c decompose/compose diff: {l2c_diff:.6f}")
                    print(f"    l2c vs get_l2c_transform diff: {l2c_state_diff:.6f}")
                    print(f"    verts diff: {verts_diff:.6f}")
                    if l2c_diff > 1e-6:
                        print(f"    l2c:\n{l2c}")
                        print(f"    l2c_recomposed:\n{l2c_recomposed}")
                else:
                    print(f"  [DEBUG] obj {obj_id}: OK (verts_diff={verts_diff:.6f})")

                object_states[obj_id] = obj_state

            except Exception as e:
                print(f"  [WARN] Failed to load obj {obj_id}: {e}")
                continue

        print(f"Loaded {len(object_states)} objects")
        return object_states

    def load_cameras_and_masks(self) -> Dict[str, Dict[int, CameraData]]:
        """Load cameras and masks from video source directory."""
        videos_dir = self.scene_dir / self.video_source
        if not videos_dir.exists():
            raise FileNotFoundError(f"Video directory not found: {videos_dir}")

        input_K, (W_input, H_input) = self._load_input_intrinsics()
        input_aspect = W_input / H_input

        cameras = {}

        for subvid_dir in sorted(videos_dir.iterdir()):
            if not subvid_dir.is_dir():
                continue

            subvid_id = subvid_dir.name

            # Skip directories without the selected NVS camera package
            vggt_path = subvid_dir / self.nvs_camera_subdir / 'output.pkl'
            if not vggt_path.exists():
                print(f"  Skipping {subvid_id}: no {self.nvs_camera_subdir}/output.pkl")
                continue

            with open(vggt_path, 'rb') as f:
                vggt_data = pickle.load(f)

            self._vggt_data[subvid_id] = vggt_data

            extrinsics = vggt_data['extrinsic']
            intrinsics_vggt = vggt_data.get('intrinsic')
            frame_indices = vggt_data.get('frame_indices', [])

            input_c2w_p3d_inv = np.eye(4)
            for vggt_idx, fidx in enumerate(frame_indices):
                if fidx == -1:
                    w2c_opencv = to_4x4(extrinsics[vggt_idx])
                    c2w_opencv = np.linalg.inv(w2c_opencv)
                    c2w_p3d = opencv_to_p3d_camera(c2w_opencv)
                    input_c2w_p3d_inv = np.linalg.inv(c2w_p3d)
                    break

            # Load masks differently based on mode
            if self.nvs_mode:
                # NVS mode: load individual PNG masks from masks/ folder
                masks_dir = subvid_dir / 'masks'
                if not masks_dir.exists():
                    print(f"  Skipping {subvid_id}: no masks directory")
                    continue

                mask_files = sorted(masks_dir.glob('*.png'))
                if not mask_files:
                    print(f"  Skipping {subvid_id}: no mask files")
                    continue

                # Load first mask to get dimensions
                first_mask = cv2.imread(str(mask_files[0]), cv2.IMREAD_UNCHANGED)
                if first_mask is None:
                    print(f"  Skipping {subvid_id}: failed to load mask")
                    continue

                H_padded, W_padded = first_mask.shape[:2]

                # Compute crop for aspect ratio correction
                x_start, y_start, crop_W, crop_H = self._compute_aspect_ratio_crop(
                    W_padded, H_padded, input_aspect
                )

                # Load all masks with cropping
                # Note: Mask PNGs already have +1 offset (0=background, 1=obj_dir_0, 2=obj_dir_1, ...)
                # This matches our obj_id = raw_obj_id + 1 for meshes
                masks = {}
                for mask_file in mask_files:
                    frame_idx = int(mask_file.stem)
                    mask = cv2.imread(str(mask_file), cv2.IMREAD_UNCHANGED)
                    if mask is not None:
                        # Apply center crop
                        mask_cropped = mask[y_start:y_start+crop_H, x_start:x_start+crop_W]
                        masks[frame_idx] = mask_cropped.astype(np.int32)

                H_mask, W_mask = crop_H, crop_W
                use_individual_masks = True
            else:
                # GT mode: load tracked_masks.torch
                masks_path = subvid_dir / 'masks' / 'tracked_masks.torch'
                if not masks_path.exists():
                    continue

                try:
                    mask_data = torch.load(masks_path, map_location='cpu', weights_only=False)
                    if 'raw_masks' in mask_data:
                        masks_array = mask_data['raw_masks'].numpy()
                        print(f"  Using raw_masks for {subvid_id}")
                    else:
                        masks_array = mask_data['masks'].numpy()

                    # Remove filtered object IDs
                    if self._filter_ids and masks_array is not None:
                        for fid in self._filter_ids:
                            masks_array[masks_array == fid] = 0

                    # Convert to dict format for consistency
                    masks = {i: masks_array[i] for i in range(masks_array.shape[0])}
                    H_mask, W_mask = masks_array.shape[1], masks_array.shape[2]
                    use_individual_masks = False

                    # No cropping needed for GT mode
                    x_start, y_start, crop_W, crop_H = 0, 0, W_mask, H_mask

                    # Load mask confidence data (raw logits and instance confidence)
                    raw_soft_masks = mask_data.get('raw_soft_masks', None)
                    instance_confidence = mask_data.get('instance_confidence', None)

                    if raw_soft_masks is not None and instance_confidence is not None:
                        self._mask_confidence[subvid_id] = MaskConfidenceData(
                            raw_soft_masks=raw_soft_masks,
                            instance_confidence=instance_confidence,
                            n_frames=masks_array.shape[0],
                            available=True,
                        )
                    else:
                        self._mask_confidence[subvid_id] = MaskConfidenceData(available=False)

                except Exception as e:
                    print(f"  [WARN] Failed to load masks for {subvid_id}: {e}")
                    continue

            cameras[subvid_id] = {}

            for vggt_idx, fidx in enumerate(frame_indices):
                if fidx < 0:
                    continue
                if vggt_idx >= len(extrinsics):
                    continue

                w2c_opencv = to_4x4(extrinsics[vggt_idx])
                c2w_opencv = np.linalg.inv(w2c_opencv)
                c2w_p3d = opencv_to_p3d_camera(c2w_opencv)
                c2w = input_c2w_p3d_inv @ c2w_p3d
                w2c = np.linalg.inv(c2w)

                # Build intrinsic matrix at render resolution
                # First get intrinsics at native/crop resolution, then scale to render
                W_render, H_render = self._input_image_size  # Already computed in _load_input_intrinsics

                if self.use_moge_intrinsics:
                    moge_path = subvid_dir / 'depths' / str(fidx) / 'depth.npz'
                    if moge_path.exists():
                        moge_data = np.load(str(moge_path))
                        K_norm = moge_data['intrinsics']
                        # Build at mask size then scale to render
                        intr_native = K_norm.copy()
                        intr_native[0, 0] *= W_mask
                        intr_native[1, 1] *= H_mask
                        intr_native[0, 2] *= W_mask
                        intr_native[1, 2] *= H_mask
                        intr = self._scale_intrinsics_to_size(intr_native, W_mask, H_mask, W_render, H_render)
                    else:
                        intr_native = self._scale_vggt_intrinsics(intrinsics_vggt[vggt_idx], W_mask, H_mask)
                        intr = self._scale_intrinsics_to_size(intr_native, W_mask, H_mask, W_render, H_render)
                else:
                    if self.nvs_mode:
                        # For NVS: vggt intrinsics -> crop (shift cx, cy) -> scale to render
                        intr_padded = self._scale_vggt_intrinsics(intrinsics_vggt[vggt_idx], W_padded, H_padded)
                        intr_cropped = self._apply_crop_to_intrinsic(intr_padded, x_start, y_start)
                        # Scale from crop size to render size
                        intr = self._scale_intrinsics_to_size(intr_cropped, crop_W, crop_H, W_render, H_render)
                    else:
                        # GT mode: vggt intrinsics -> scale to render
                        intr_native = self._scale_vggt_intrinsics(intrinsics_vggt[vggt_idx], W_mask, H_mask)
                        intr = self._scale_intrinsics_to_size(intr_native, W_mask, H_mask, W_render, H_render)

                # Get mask for this frame and resize to render resolution
                gt_mask_native = masks.get(fidx, None)
                if gt_mask_native is not None:
                    if gt_mask_native.shape != (H_render, W_render):
                        gt_mask = cv2.resize(gt_mask_native, (W_render, H_render), interpolation=cv2.INTER_NEAREST)
                    else:
                        gt_mask = gt_mask_native
                else:
                    gt_mask = None

                cameras[subvid_id][fidx] = CameraData(
                    subvid_id=subvid_id,
                    frame_idx=fidx,
                    c2w=c2w,
                    w2c=w2c,
                    intrinsic=intr,
                    image_size=(W_render, H_render),
                    gt_mask=gt_mask,
                )

        self._cameras = cameras

        # Check if any subvid has mask confidence data
        n_with_confidence = sum(1 for mc in self._mask_confidence.values() if mc.available)
        if n_with_confidence > 0:
            self._mask_confidence_available = True
            print(f"Loaded cameras from {len(cameras)} subvideos ({n_with_confidence} with mask confidence data)")
        else:
            self._mask_confidence_available = False
            print(f"Loaded cameras from {len(cameras)} subvideos (no mask confidence data)")

        return cameras

    def _scale_vggt_intrinsics(self, K_vggt: np.ndarray, W_target: int, H_target: int) -> np.ndarray:
        intr = K_vggt.copy()
        cx_vggt = intr[0, 2]
        cy_vggt = intr[1, 2]
        W_vggt = cx_vggt * 2
        H_vggt = cy_vggt * 2

        scale_x = W_target / W_vggt
        scale_y = H_target / H_vggt

        intr[0, 0] *= scale_x
        intr[1, 1] *= scale_y
        intr[0, 2] *= scale_x
        intr[1, 2] *= scale_y
        return intr

    def load_input_camera_and_mask(self) -> CameraData:
        """Load input camera (identity) and combined mask."""
        K, (W, H) = self._load_input_intrinsics()

        # Different mesh directory structure for NVS mode
        if self.nvs_mode:
            # NVS mode: {mesh_source}/{obj_id}/raw_mask.jpg
            mesh_dir = self.scene_dir / self.mesh_source
        else:
            # GT mode: meshes/0/{mesh_subdir}/{obj_id}/raw_mask.jpg
            mesh_dir = self.scene_dir / 'meshes' / '0' / self.mesh_subdir

        gt_mask = np.zeros((H, W), dtype=np.int32)

        for obj_dir in mesh_dir.iterdir():
            if not obj_dir.is_dir():
                continue
            try:
                raw_obj_id = int(obj_dir.name)
            except ValueError:
                continue

            # NVS mode: add +1 offset to avoid conflict with background (0)
            obj_id = raw_obj_id + 1 if self.nvs_mode else raw_obj_id

            # Skip filtered objects
            if raw_obj_id in self._filter_ids:
                continue

            mask_path = obj_dir / 'raw_mask.jpg'
            if mask_path.exists():
                mask_img = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if mask_img is not None:
                    if mask_img.shape != (H, W):
                        mask_img = cv2.resize(mask_img, (W, H), interpolation=cv2.INTER_NEAREST)
                    gt_mask[mask_img > 127] = obj_id

        return CameraData(
            subvid_id='input',
            frame_idx=-1,
            c2w=np.eye(4),
            w2c=np.eye(4),
            intrinsic=K,
            image_size=(W, H),
            gt_mask=gt_mask,
        )

    def get_input_image_path(self) -> Path:
        """Get path to input view image.

        Tries common locations:
        - NVS mode: parent_dir/images/0.jpg or parent_dir/images/0.png
        - GT mode: scene_dir/images/0/input.jpg or scene_dir/images/0.jpg

        Returns:
            Path to input image

        Raises:
            FileNotFoundError if no input image found
        """
        # Try common paths
        if self.nvs_mode:
            # NVS mode: scene_dir is stage2_input, images are in parent
            parent_dir = self.scene_dir.parent
            candidates = [
                parent_dir / 'images' / '0.jpg',
                parent_dir / 'images' / '0.png',
                parent_dir / 'images' / '0' / 'input.jpg',
                parent_dir / 'images' / '0' / 'input.png',
            ]
        else:
            # GT mode
            candidates = [
                self.scene_dir / 'images' / '0.jpg',
                self.scene_dir / 'images' / '0.png',
                self.scene_dir / 'images' / '0' / 'input.jpg',
                self.scene_dir / 'images' / '0' / 'input.png',
            ]

        for path in candidates:
            if path.exists():
                return path

        raise FileNotFoundError(f"Input image not found in: {candidates}")

    def get_eval_cameras(self) -> List[CameraData]:
        """Get evaluation cameras from each subvideo.

        NVS mode: use last frame (furthest from input view)
        GT mode: use middle frame
        """
        eval_cameras = []
        for subvid_id, frame_cameras in self._cameras.items():
            if not frame_cameras:
                continue
            frame_indices = sorted(frame_cameras.keys())
            if self.nvs_mode:
                # NVS mode: use last frame
                eval_idx = frame_indices[-1]
            else:
                # GT mode: use middle frame
                eval_idx = frame_indices[len(frame_indices) // 2]
            eval_cameras.append(frame_cameras[eval_idx])
        return eval_cameras

    def sample_novel_cameras(
        self,
        n_samples: int,
        allowed_subvids: Optional[List[str]] = None,
    ) -> List[CameraData]:
        """Sample N random cameras.

        Args:
            n_samples: Number of cameras to sample. If 0, returns empty list.
            allowed_subvids: If provided, only sample from these subvid IDs.
                             If None, sample from all subvids.
        """
        if n_samples <= 0:
            return []

        all_cameras = []
        for subvid_id, frame_cameras in self._cameras.items():
            # Filter by allowed_subvids if specified
            if allowed_subvids is not None and subvid_id not in allowed_subvids:
                continue
            all_cameras.extend(frame_cameras.values())

        if len(all_cameras) == 0:
            return []
        if len(all_cameras) <= n_samples:
            return all_cameras
        indices = np.random.choice(len(all_cameras), n_samples, replace=False)
        return [all_cameras[i] for i in indices]

    def get_max_frame_idx(self, subvid_id: str) -> int:
        """Get the maximum frame index for a given subvid.

        Used for normalizing frame indices when computing cosine view weights.
        """
        if subvid_id not in self._cameras or not self._cameras[subvid_id]:
            return 0
        return max(self._cameras[subvid_id].keys())

    def load_input_depth(self) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
        """Load MoGe depth for input view.

        NVS mode: Load from parent_dir/depths/0/depth.npz (one level up from stage2_input)
        GT mode: Load from scene_dir/depths/0/depth.npz

        Returns:
            depth: (H, W) depth map
            intrinsics: (3, 3) pixel-space intrinsic matrix
            image_size: (W, H)
        """
        if self.nvs_mode:
            # In NVS mode, scene_dir is stage2_input, depths are in parent
            depth_path = self.scene_dir.parent / 'depths' / '0' / 'depth.npz'
        else:
            depth_path = self.scene_dir / 'depths' / '0' / 'depth.npz'

        if not depth_path.exists():
            raise FileNotFoundError(f"Input depth not found: {depth_path}")

        data = np.load(str(depth_path))
        depth = data['depth']
        K_norm = data['intrinsics']
        H, W = depth.shape

        # Convert normalized intrinsics to pixel coordinates
        K = K_norm.copy()
        K[0, 0] *= W
        K[1, 1] *= H
        K[0, 2] *= W
        K[1, 2] *= H

        return depth, K, (W, H)

    def load_pi3_input_from_camera_context(self) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
        """Load Pi3 input depth + K via mv_fdp_camera_utils.load_camera_context.

        For mv-sam3d-derived meshes (mesh_source startswith 'meshes_mv'), the mesh
        is positioned by mv-sam3d using Pi3 (depth, K). Initialization must use the
        same source so chamfer alignment compares like-with-like — otherwise the
        K mismatch is absorbed into mesh scale.

        Returns:
            depth: (H, W) float32 — dsf-scaled metric depth (same metric as mesh translations)
            intrinsics: (3, 3) float64 — Pi3 K rescaled to input image resolution
            image_size: (W, H)
        """
        scripts_dir = Path(__file__).resolve().parent  # mv_fdp_camera_utils.py lives in fitter/
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        from mv_fdp_camera_utils import load_camera_context

        stage_dir_name = self.config['data'].get('stage_dir_name', 'stage2_input')

        cam = load_camera_context(
            self.scene_dir,
            stage_dir=stage_dir_name,
            mesh_source=self.mesh_source,
            pose_source=self.nvs_pose_source,
        )
        depth = cam['input_depth'].astype(np.float32)
        K = cam['K_input'].astype(np.float64)
        H, W = depth.shape
        return depth, K, (W, H)

    def load_vggt_input_depth(self) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
        """Load VGGT-scaled depth for input view.

        Confidence-weighted average of depth_input across all NVS views,
        multiplied by depth_scale_factor for metric depth.

        Returns:
            depth: (H, W) float32 metric depth
            intrinsics: (3, 3) pixel-space intrinsic matrix
            image_size: (W, H)
        """
        pose_path = self.scene_dir / self.video_source / f'{self.nvs_pose_source}_poses.pkl'
        if not pose_path.exists():
            raise FileNotFoundError(f"NVS poses not found: {pose_path}")

        with open(pose_path, 'rb') as f:
            vggt_data = pickle.load(f)

        dsf = vggt_data.get('depth_scale_factor', None)
        if dsf is None or not np.isfinite(dsf):
            raise ValueError(f"Invalid depth_scale_factor={dsf} in {pose_path}")

        weighted_sum = None
        weight_sum = None
        best_view = None
        best_conf = -1.0
        for vn, vd in vggt_data.get('views', {}).items():
            if 'depth_input' not in vd or 'depth_conf_input' not in vd:
                continue
            d = vd['depth_input'].astype(np.float32)
            c = vd['depth_conf_input'].astype(np.float32)
            if weighted_sum is None:
                weighted_sum = d * c
                weight_sum = c.copy()
            else:
                weighted_sum += d * c
                weight_sum += c
            if c.mean() > best_conf:
                best_conf = c.mean()
                best_view = vn

        if weighted_sum is None or best_view is None:
            raise ValueError(f"No NVS depth_input found in views of {pose_path}")

        depth = (weighted_sum / np.clip(weight_sum, 1e-6, None)) * dsf
        depth = np.where(np.isfinite(depth), depth, 0.0).astype(np.float32)
        K = vggt_data['views'][best_view]['intrinsic_input_orig'].astype(np.float64)
        H, W = depth.shape
        return depth, K, (W, H)

    def load_depth_for_camera(self, camera: CameraData) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Load MoGe depth for a specific camera.

        Args:
            camera: CameraData object

        Returns:
            (depth, intrinsics) or None if not available
        """
        if camera.frame_idx == -1:
            # Input view
            try:
                depth, K, _ = self.load_input_depth()
                return depth, K
            except FileNotFoundError:
                return None

        # Novel view: load from _nvs_videos/{subvid}/depths/{frame}/depth.npz
        subvid_dir = self.scene_dir / self.video_source / camera.subvid_id
        depth_path = subvid_dir / 'depths' / str(camera.frame_idx) / 'depth.npz'

        if not depth_path.exists():
            return None

        data = np.load(str(depth_path))
        depth = data['depth']
        K_norm = data['intrinsics']
        H, W = depth.shape

        K = K_norm.copy()
        K[0, 0] *= W
        K[1, 1] *= H
        K[0, 2] *= W
        K[1, 2] *= H

        return depth, K

    def is_mask_confidence_available(self) -> bool:
        """Check if mask confidence data is available for any subvideo."""
        return self._mask_confidence_available

    def get_mask_confidence_for_camera(self, camera: CameraData) -> Optional[MaskConfidenceData]:
        """Get mask confidence data for a specific camera.

        Args:
            camera: CameraData object

        Returns:
            MaskConfidenceData if available for this subvid, else None
        """
        if camera.subvid_id == 'input':
            return None  # No confidence data for input view
        return self._mask_confidence.get(camera.subvid_id)

    def get_soft_mask_for_frame(
        self,
        subvid_id: str,
        frame_idx: int,
        obj_id: int,
    ) -> Optional[torch.Tensor]:
        """Get soft mask (logits) for a specific object at a specific frame.

        Args:
            subvid_id: Subvideo ID
            frame_idx: Frame index
            obj_id: Object ID

        Returns:
            (H, W) tensor of logits if available, else None
        """
        mc = self._mask_confidence.get(subvid_id)
        if mc is None or not mc.available or mc.raw_soft_masks is None:
            return None

        if obj_id not in mc.raw_soft_masks:
            return None

        soft_masks = mc.raw_soft_masks[obj_id]  # (T, H, W)
        if frame_idx >= soft_masks.shape[0]:
            return None

        return soft_masks[frame_idx]  # (H, W)

    def get_instance_confidence_for_frame(
        self,
        subvid_id: str,
        frame_idx: int,
        obj_id: int,
    ) -> Optional[float]:
        """Get instance confidence score for a specific object at a specific frame.

        Args:
            subvid_id: Subvideo ID
            frame_idx: Frame index
            obj_id: Object ID

        Returns:
            Confidence score (0-1) if available, else None
        """
        mc = self._mask_confidence.get(subvid_id)
        if mc is None or not mc.available or mc.instance_confidence is None:
            return None

        if obj_id not in mc.instance_confidence:
            return None

        confidence = mc.instance_confidence[obj_id]  # (T,)
        if frame_idx >= confidence.shape[0]:
            return None

        return confidence[frame_idx].item()

    def load_mesh_mapping(self) -> Dict[str, Any]:
        """Load mesh mapping to identify mesh sources (Gemini vs input image).

        Returns:
            Dict with:
                'gemini_obj_ids': set of obj_ids (with +1 offset for NVS mode) from Gemini
                'input_obj_ids': set of obj_ids from input image
                'raw_mapping': raw mesh_mapping.json content
        """
        mesh_mapping_path = self.scene_dir / 'meshes' / 'mesh_mapping.json'

        result = {
            'gemini_obj_ids': set(),
            'input_obj_ids': set(),
            'raw_mapping': None,
        }

        if not mesh_mapping_path.exists():
            print(f"  [WARN] mesh_mapping.json not found: {mesh_mapping_path}")
            return result

        with open(mesh_mapping_path, 'r') as f:
            mapping = json.load(f)

        result['raw_mapping'] = mapping

        for mesh_info in mapping.get('meshes', []):
            raw_obj_id = mesh_info['output_idx']
            source = mesh_info.get('source', '')

            # NVS mode: add +1 offset to avoid conflict with background (0)
            obj_id = raw_obj_id + 1 if self.nvs_mode else raw_obj_id

            # Skip filtered objects
            if raw_obj_id in self._filter_ids:
                continue

            # "adjusted" source = Gemini meshes (from empty image)
            # "raw" or "raw_vlm_filtered" = input image meshes
            if source == 'adjusted':
                result['gemini_obj_ids'].add(obj_id)
            else:
                result['input_obj_ids'].add(obj_id)

        print(f"  Mesh mapping: {len(result['gemini_obj_ids'])} Gemini, {len(result['input_obj_ids'])} input")
        return result

    def load_gemini_depth(self) -> Optional[Tuple[np.ndarray, np.ndarray, Tuple[int, int]]]:
        """Load Gemini empty image depth.

        Path: parent_dir/gemini_empty_img/0_depths/scaled_depth.npz

        Returns:
            (depth, intrinsics, image_size) or None if not available
        """
        if self.nvs_mode:
            gemini_depth_path = self.scene_dir.parent / 'gemini_empty_img' / '0_depths' / 'scaled_depth.npz'
        else:
            gemini_depth_path = self.scene_dir / 'gemini_empty_img' / '0_depths' / 'scaled_depth.npz'

        if not gemini_depth_path.exists():
            print(f"  [WARN] Gemini depth not found: {gemini_depth_path}")
            return None

        data = np.load(str(gemini_depth_path))
        depth = data['depth']
        K_norm = data['intrinsics']
        H, W = depth.shape

        # Convert normalized intrinsics to pixel coordinates
        K = K_norm.copy()
        K[0, 0] *= W
        K[1, 1] *= H
        K[0, 2] *= W
        K[1, 2] *= H

        print(f"  Loaded Gemini depth: {W}x{H}")
        return depth, K, (W, H)

    def load_gemini_mask(self, gemini_obj_ids: set) -> Optional[np.ndarray]:
        """Load combined mask for Gemini objects using original_raw_mask.jpg.

        Args:
            gemini_obj_ids: set of object IDs that are from Gemini

        Returns:
            Combined mask (H, W) with obj_ids, or None if not available
        """
        if not gemini_obj_ids:
            return None

        K, (W, H) = self._load_input_intrinsics()
        mesh_dir = self.scene_dir / self.mesh_source

        gemini_mask = np.zeros((H, W), dtype=np.int32)
        found_any = False

        for obj_dir in mesh_dir.iterdir():
            if not obj_dir.is_dir():
                continue
            try:
                raw_obj_id = int(obj_dir.name)
            except ValueError:
                continue

            obj_id = raw_obj_id + 1 if self.nvs_mode else raw_obj_id

            if obj_id not in gemini_obj_ids:
                continue

            # Use original_raw_mask.jpg for Gemini meshes
            mask_path = obj_dir / 'original_raw_mask.jpg'
            if not mask_path.exists():
                # Fallback to raw_mask.jpg if original not found
                mask_path = obj_dir / 'raw_mask.jpg'

            if mask_path.exists():
                mask_img = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if mask_img is not None:
                    if mask_img.shape != (H, W):
                        mask_img = cv2.resize(mask_img, (W, H), interpolation=cv2.INTER_NEAREST)
                    gemini_mask[mask_img > 127] = obj_id
                    found_any = True

        if not found_any:
            return None

        print(f"  Loaded Gemini mask for {len(gemini_obj_ids)} objects")
        return gemini_mask

    def load_contact_info(
        self,
        contact_file: Path,
        plane_file: Optional[Path] = None,
        object_states: Optional[Dict[int, "ObjectState"]] = None,
    ) -> Tuple[Dict[int, ContactInfo], Optional[PlaneParams], Dict[str, int], List["ContactCorrespondence"]]:
        """Load contact info from physics result JSON and plane params.

        Computes vertex correspondences for object-object contacts at load time.

        Args:
            contact_file: Path to *_result.json with contacts
            plane_file: Path to floor_plane_params_cv.npy
            object_states: Optional dict of loaded object states (for building name_to_id mapping
                           and computing vertex correspondences)

        Returns:
            (contact_infos, plane_params, name_to_id, correspondences)
            - contact_infos: Dict[obj_id, ContactInfo]
            - plane_params: PlaneParams or None
            - name_to_id: Dict mapping object_name -> obj_id
            - correspondences: List[ContactCorrespondence] for object-object contacts
        """
        contact_infos: Dict[int, ContactInfo] = {}
        plane_params: Optional[PlaneParams] = None
        name_to_id: Dict[str, int] = {}
        correspondences: List[ContactCorrespondence] = []

        # Load plane params if provided
        if plane_file is not None and plane_file.exists():
            plane_params = PlaneParams.from_npy(plane_file)
            print(f"  Loaded plane params from {plane_file}")

        # Load contact info from JSON
        if not contact_file.exists():
            print(f"  [WARN] Contact file not found: {contact_file}")
            return contact_infos, plane_params, name_to_id, correspondences

        with open(contact_file, 'r') as f:
            result_data = json.load(f)

        contacts_data = result_data.get('contacts', {})
        if not contacts_data:
            print(f"  [WARN] No contacts found in {contact_file}")
            return contact_infos, plane_params, name_to_id, correspondences

        # Build mapping from object_name -> obj_id
        # Physics uses 1-based mesh_id (extracted from directory names like "1", "2", "3")
        # In NVS mode: physics mesh_id already matches obj_id directly
        # (obj_id starts from 1 to avoid background=0 conflict)
        for object_name, contact_data in contacts_data.items():
            mesh_id = contact_data.get('mesh_id', -1)
            # Physics outputs 1-based mesh_id which directly matches obj_id in NVS mode
            obj_id = mesh_id if self.nvs_mode else mesh_id

            # Skip if object not in loaded object_states
            if object_states is not None and obj_id not in object_states:
                print(f"    [DEBUG] SKIPPING: {object_name} (mesh_id={mesh_id}, obj_id={obj_id}) - not in object_states {list(object_states.keys())}")
                continue

            contact_vertex_ids = np.array(contact_data.get('contact_vertex_ids', []), dtype=np.int64)
            contact_objects = contact_data.get('contact_objects', [])

            # Load per-vertex contact normals (new field)
            contact_normals_raw = contact_data.get('contact_normals', [])
            if len(contact_normals_raw) > 0:
                contact_normals = np.array(contact_normals_raw, dtype=np.float64)
            else:
                # Fallback: use default up normal if not provided
                contact_normals = np.zeros((len(contact_vertex_ids), 3), dtype=np.float64)
                contact_normals[:, 1] = 1.0  # Default to Y-up

            if len(contact_vertex_ids) == 0:
                continue

            contact_info = ContactInfo(
                obj_id=obj_id,
                mesh_id=mesh_id,
                object_name=object_name,
                contact_vertex_ids=contact_vertex_ids,
                contact_normals=contact_normals,
                contact_objects=contact_objects,
            )
            contact_infos[obj_id] = contact_info
            name_to_id[object_name] = obj_id

        print(f"  Loaded contact info for {len(contact_infos)} objects")
        n_ground = sum(1 for c in contact_infos.values() if len(c.get_ground_contact_ids()) > 0)
        n_object = sum(1 for c in contact_infos.values() if len(c.get_object_contacts()) > 0)
        print(f"    {n_ground} with ground contacts, {n_object} with object contacts")

        # ==========================================================================
        # Compute vertex correspondences for object-object contacts
        # ==========================================================================
        if object_states is not None:
            correspondences = self._compute_contact_correspondences(
                contact_infos, name_to_id, object_states, result_data
            )
            print(f"    Computed {len(correspondences)} object-object correspondences")

        return contact_infos, plane_params, name_to_id, correspondences

    def _compute_contact_correspondences(
        self,
        contact_infos: Dict[int, "ContactInfo"],
        name_to_id: Dict[str, int],
        object_states: Dict[int, "ObjectState"],
        result_data: dict,
    ) -> List["ContactCorrespondence"]:
        """Compute vertex correspondences for object-object contacts.

        Uses contact_points from physics simulation to find nearest vertices
        on the contacted object.

        Args:
            contact_infos: Dict[obj_id, ContactInfo]
            name_to_id: Dict mapping object_name -> obj_id
            object_states: Dict of obj_id -> ObjectState
            result_data: Raw JSON data containing contact_points

        Returns:
            List of ContactCorrespondence objects
        """
        correspondences: List[ContactCorrespondence] = []
        processed_pairs = set()

        contacts_data = result_data.get('contacts', {})
        print(f"    [DEBUG] _compute_contact_correspondences: {len(contact_infos)} contact_infos, {len(contacts_data)} contacts_data")

        for obj_a_id, contact_a in contact_infos.items():
            if obj_a_id not in object_states:
                print(f"    [DEBUG] Skipping obj_a_id={obj_a_id}: not in object_states")
                continue

            # Get contact_points from physics simulation (world positions at physics sim time)
            obj_a_name = contact_a.object_name
            contact_a_data = contacts_data.get(obj_a_name, {})
            contact_points_a_raw = contact_a_data.get('contact_points', [])
            print(f"    [DEBUG] obj_a_id={obj_a_id} ({obj_a_name}): {len(contact_points_a_raw)} contact_points")

            if not contact_points_a_raw:
                print(f"    [DEBUG]   -> No contact_points, skipping")
                continue

            contact_points_a = np.array(contact_points_a_raw, dtype=np.float64)  # (N, 3)

            # Get object-object contacts
            obj_contacts = contact_a.get_object_contacts()  # {obj_name: vertex_ids}
            obj_contact_normals = contact_a.get_object_contact_normals()  # {obj_name: normals}
            print(f"    [DEBUG]   -> obj_contacts: {list(obj_contacts.keys())}")

            for contact_obj_name, v_a_indices in obj_contacts.items():
                # Try direct lookup first
                obj_b_id = name_to_id.get(contact_obj_name)

                # If not found, try to match by extracting short name from USD path
                # e.g., "/World/meshes/optimized_mesh2_2" -> try to match "optimized_mesh2"
                if obj_b_id is None:
                    # Extract last component and try variations
                    short_name = contact_obj_name.split('/')[-1]  # e.g., "optimized_mesh2_2"
                    # Try removing trailing _N suffix (e.g., "optimized_mesh2_2" -> "optimized_mesh2")
                    for name, obj_id in name_to_id.items():
                        if short_name.startswith(name) or name in contact_obj_name:
                            obj_b_id = obj_id
                            print(f"    [DEBUG]   Matched '{contact_obj_name}' -> '{name}' (obj_id={obj_b_id})")
                            break

                if obj_b_id is None or obj_b_id not in object_states:
                    print(f"    [DEBUG]   Could not match contact_obj_name='{contact_obj_name}'")
                    continue

                # Skip if already processed as (B, A) - we'll process bidirectionally
                pair_key = tuple(sorted([obj_a_id, obj_b_id]))
                if pair_key in processed_pairs:
                    continue
                processed_pairs.add(pair_key)

                # Get normals for these contacts
                normals_a = obj_contact_normals.get(contact_obj_name, np.zeros((len(v_a_indices), 3)))

                # Get contact points for object A's vertices contacting B
                # We need to find which indices in the full contact_vertex_ids correspond to this object
                mask_a = np.array([obj == contact_obj_name for obj in contact_a.contact_objects])
                contact_positions_a = contact_points_a[mask_a]  # World positions at physics sim

                # Get object B's world vertices (using current/initial state)
                verts_b = object_states[obj_b_id].get_world_verts().detach().cpu().numpy()  # (V, 3)

                # Find nearest vertex on B for each contact point on A
                v_b_indices = []
                for pos_a in contact_positions_a:
                    # Find nearest vertex on B
                    dists = np.linalg.norm(verts_b - pos_a, axis=1)
                    nearest_idx = np.argmin(dists)
                    v_b_indices.append(nearest_idx)

                v_b_indices = np.array(v_b_indices, dtype=np.int64)

                # Create correspondence A -> B
                corr = ContactCorrespondence(
                    obj_a_id=obj_a_id,
                    obj_b_id=obj_b_id,
                    v_a_indices=v_a_indices,
                    v_b_indices=v_b_indices,
                    normals=normals_a,
                )
                correspondences.append(corr)

                # Also create correspondence B -> A (bidirectional)
                # Check if B has contacts with A
                if obj_b_id in contact_infos:
                    contact_b = contact_infos[obj_b_id]
                    obj_a_name_from_b = contact_a.object_name
                    obj_contacts_b = contact_b.get_object_contacts()
                    obj_contact_normals_b = contact_b.get_object_contact_normals()

                    if obj_a_name_from_b in obj_contacts_b:
                        v_b_indices_ba = obj_contacts_b[obj_a_name_from_b]
                        normals_b = obj_contact_normals_b.get(obj_a_name_from_b, np.zeros((len(v_b_indices_ba), 3)))

                        # Get contact points for B's vertices contacting A
                        obj_b_name = contact_b.object_name
                        contact_b_data = contacts_data.get(obj_b_name, {})
                        contact_points_b_raw = contact_b_data.get('contact_points', [])

                        if contact_points_b_raw:
                            contact_points_b = np.array(contact_points_b_raw, dtype=np.float64)
                            mask_b = np.array([obj == obj_a_name_from_b for obj in contact_b.contact_objects])
                            contact_positions_b = contact_points_b[mask_b]

                            # Get object A's world vertices
                            verts_a = object_states[obj_a_id].get_world_verts().detach().cpu().numpy()

                            # Find nearest vertex on A for each contact point on B
                            v_a_indices_ba = []
                            for pos_b in contact_positions_b:
                                dists = np.linalg.norm(verts_a - pos_b, axis=1)
                                nearest_idx = np.argmin(dists)
                                v_a_indices_ba.append(nearest_idx)

                            v_a_indices_ba = np.array(v_a_indices_ba, dtype=np.int64)

                            # Create correspondence B -> A
                            corr_ba = ContactCorrespondence(
                                obj_a_id=obj_b_id,  # B is now "A" in this correspondence
                                obj_b_id=obj_a_id,  # A is now "B"
                                v_a_indices=v_b_indices_ba,  # B's vertices
                                v_b_indices=v_a_indices_ba,  # A's vertices
                                normals=normals_b,
                            )
                            correspondences.append(corr_ba)

        return correspondences

    def _generate_colors(self, n: int, seed: int = 42) -> np.ndarray:
        np.random.seed(seed)
        hues = np.linspace(0, 1, n, endpoint=False)
        np.random.shuffle(hues)
        colors = []
        for h in hues:
            s, v = 0.8 + np.random.rand() * 0.2, 0.7 + np.random.rand() * 0.3
            c = v * s
            x = c * (1 - abs((h * 6) % 2 - 1))
            m = v - c
            if h < 1/6: r, g, b = c, x, 0
            elif h < 2/6: r, g, b = x, c, 0
            elif h < 3/6: r, g, b = 0, c, x
            elif h < 4/6: r, g, b = 0, x, c
            elif h < 5/6: r, g, b = x, 0, c
            else: r, g, b = c, 0, x
            colors.append([(r + m) * 255, (g + m) * 255, (b + m) * 255])
        return np.array(colors, dtype=np.uint8)
