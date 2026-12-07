"""
Robust Floor Plane Extraction.

Extracts floor plane parameters using:
1. SAM3 floor mask detection + MoGe depth (primary method)
2. Fallback: Use largest mesh object's z_min as floor reference

Output: 6D plane parameters [nx, ny, nz, px, py, pz]
- (nx, ny, nz): plane normal (pointing up)
- (px, py, pz): point on plane (centroid)
"""

import os
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import trimesh
from PIL import Image
from sklearn.linear_model import RANSACRegressor

# SAM3 imports
import sam3
from sam3 import build_sam3_image_model
from sam3.train.data.collator import collate_fn_api as collate
from sam3.model.utils.misc import copy_data_to_device
from sam3.train.data.sam3_image_dataset import (
    InferenceMetadata,
    FindQueryLoaded,
    Image as SAMImage,
    Datapoint,
)
from sam3.train.transforms.basic_for_api import (
    ComposeAPI,
    RandomResizeAPI,
    ToTensorAPI,
    NormalizeAPI,
)
from sam3.eval.postprocessors import PostProcessImage


# =============================================================================
# Constants
# =============================================================================

from simuscene.preprocess._common import ckpt_path
SAM3_CKPT_PATH = str(ckpt_path("sam3", "sam3.pt"))
GLOBAL_COUNTER = 1


# =============================================================================
# SAM3 Helper Functions
# =============================================================================

def create_empty_datapoint():
    """A datapoint is a single image on which we can apply several queries at once."""
    return Datapoint(find_queries=[], images=[])


def set_image(datapoint, pil_image):
    """Add the image to be processed to the datapoint."""
    w, h = pil_image.size
    datapoint.images = [SAMImage(data=pil_image, objects=[], size=[h, w])]


def add_text_prompt(datapoint, text_query):
    """Add a text query to the datapoint."""
    global GLOBAL_COUNTER
    assert len(datapoint.images) == 1, "please set the image first"

    w, h = datapoint.images[0].size
    datapoint.find_queries.append(
        FindQueryLoaded(
            query_text=text_query,
            image_id=0,
            object_ids_output=[],
            is_exhaustive=True,
            query_processing_order=0,
            inference_metadata=InferenceMetadata(
                coco_image_id=GLOBAL_COUNTER,
                original_image_id=GLOBAL_COUNTER,
                original_category_id=1,
                original_size=[w, h],
                object_id=0,
                frame_index=0,
            )
        )
    )
    GLOBAL_COUNTER += 1
    return GLOBAL_COUNTER - 1


def load_sam3_model(detection_threshold: float = 0.3):
    """Load SAM3 model with transform and postprocessor."""
    sam3_root = os.path.dirname(sam3.__file__)
    bpe_path = f"{sam3_root}/assets/bpe_simple_vocab_16e6.txt.gz"

    model = build_sam3_image_model(
        bpe_path=bpe_path,
        checkpoint_path=SAM3_CKPT_PATH
    )

    transform = ComposeAPI(
        transforms=[
            RandomResizeAPI(sizes=1008, max_size=1008, square=True, consistent_transform=False),
            ToTensorAPI(),
            NormalizeAPI(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )

    postprocessor = PostProcessImage(
        max_dets_per_img=-1,
        iou_type="segm",
        use_original_sizes_box=True,
        use_original_sizes_mask=True,
        convert_mask_to_rle=False,
        detection_threshold=detection_threshold,
        to_cpu=False,
    )

    return model, transform, postprocessor


def run_sam3_floor_query(
    sam3_model,
    sam3_transform,
    sam3_postprocessor,
    pil_image: Image.Image,
    phrases: List[str] = ["floor", "ground"],
) -> Tuple[Optional[np.ndarray], float]:
    """Run SAM3 inference to detect floor mask.

    Args:
        sam3_model: SAM3 model
        sam3_transform: SAM3 transform
        sam3_postprocessor: SAM3 postprocessor
        pil_image: Input PIL image
        phrases: Text prompts for floor detection

    Returns:
        floor_mask: Combined floor mask (H, W) or None if no detection
        coverage: Fraction of image covered by floor mask
    """
    global GLOBAL_COUNTER

    h, w = pil_image.size[1], pil_image.size[0]
    total_pixels = h * w
    combined_mask = np.zeros((h, w), dtype=np.uint8)

    for phrase in phrases:
        datapoint = create_empty_datapoint()
        set_image(datapoint, pil_image)
        query_id = add_text_prompt(datapoint, phrase)

        datapoint = sam3_transform(datapoint)
        batch = collate([datapoint], dict_key="dummy")["dummy"]
        batch = copy_data_to_device(batch, torch.device("cuda"), non_blocking=True)

        with torch.no_grad():
            output = sam3_model(batch)

        processed_results = sam3_postprocessor.process_results(output, batch.find_metadatas)

        if query_id in processed_results:
            result = processed_results[query_id]
            if 'masks' in result and len(result['masks']) > 0:
                masks = result['masks']
                scores = result.get('scores', [1.0] * len(masks))

                for mask, score in zip(masks, scores):
                    if isinstance(mask, torch.Tensor):
                        mask_np = mask.cpu().numpy().squeeze()
                    else:
                        mask_np = np.array(mask).squeeze()

                    if mask_np.shape != (h, w):
                        mask_np = cv2.resize(mask_np.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)

                    mask_binary = (mask_np > 0.5).astype(np.uint8)
                    combined_mask = np.maximum(combined_mask, mask_binary)

    coverage = combined_mask.sum() / total_pixels
    if combined_mask.sum() > 0:
        return combined_mask, coverage
    return None, 0.0


# =============================================================================
# Floor Plane Fitting
# =============================================================================

def get_floor_plane_from_mask(
    floor_mask: np.ndarray,
    depth: np.ndarray,
    K: np.ndarray,
    c2w: np.ndarray = None,
    ransac_trials: int = 1000,
    ransac_threshold: float = 0.05,
    min_floor_coverage: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute floor plane in world space from floor mask and depth map.

    Args:
        floor_mask: Binary mask (H, W) indicating floor pixels
        depth: Depth map (H, W) with depth values
        K: Camera intrinsic matrix (3, 3)
        c2w: Camera-to-world transformation (4, 4), default identity
        min_floor_coverage: Minimum fraction of total image pixels required
            for valid depth points and RANSAC inliers (default 0.05 = 5%)
        ransac_trials: Number of RANSAC iterations
        ransac_threshold: RANSAC inlier threshold (meters)

    Returns:
        floor_params: 6D floor plane params [nx, ny, nz, px, py, pz] in OpenCV space
        inlier_points: Points used for plane fitting
        all_points: All 3D points from mask
    """
    if c2w is None:
        c2w = np.eye(4)

    H, W = depth.shape
    mH, mW = floor_mask.shape

    # Resize depth to mask size if needed
    if (H, W) != (mH, mW):
        depth = cv2.resize(depth, (mW, mH), interpolation=cv2.INTER_NEAREST)

    # Scale intrinsics to mask size
    K = K.copy()
    K[0, 0] = K[0, 0] * (mW / W)
    K[1, 1] = K[1, 1] * (mH / H)
    K[0, 2] = K[0, 2] * (mW / W)
    K[1, 2] = K[1, 2] * (mH / H)

    # Get floor pixel coordinates
    floor_coords = np.where(floor_mask)
    v_coords = floor_coords[0]  # row indices
    u_coords = floor_coords[1]  # column indices

    # Get corresponding depth values
    z_vals = depth[v_coords, u_coords]

    # Filter invalid depth
    valid_mask = z_vals > 0
    v_coords = v_coords[valid_mask]
    u_coords = u_coords[valid_mask]
    z_vals = z_vals[valid_mask]

    total_pixels = mH * mW
    min_pixels = min_floor_coverage * total_pixels
    if len(z_vals) < min_pixels:
        raise ValueError(f"Not enough valid depth points: {len(z_vals)} < {min_pixels:.0f} ({min_floor_coverage*100:.0f}% of {total_pixels})")

    # Backproject to camera space
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    x_cam = (u_coords - cx) * z_vals / fx
    y_cam = (v_coords - cy) * z_vals / fy
    z_cam = z_vals

    # Stack into homogeneous coordinates (N, 4)
    points_cam = np.stack([x_cam, y_cam, z_cam, np.ones_like(z_cam)], axis=1)

    # Transform to world space
    points_world = (c2w @ points_cam.T).T[:, :3]  # (N, 3)

    # Fit plane using RANSAC
    # Plane equation: y = a*x + b*z + c (assuming y is height in OpenCV)
    X = points_world[:, [0, 2]]  # x, z coordinates
    y = points_world[:, 1]  # y coordinate (height)

    ransac = RANSACRegressor(
        max_trials=ransac_trials,
        residual_threshold=ransac_threshold,
        random_state=42
    )
    ransac.fit(X, y)

    # Get plane coefficients: y = a*x + b*z + c
    a = ransac.estimator_.coef_[0]
    b = ransac.estimator_.coef_[1]
    c = ransac.estimator_.intercept_

    # Normal vector from equation: ax - y + bz + c = 0
    # Normal: [a, -1, b]
    normal = np.array([a, -1, b])
    normal = normal / np.linalg.norm(normal)

    # Ensure normal points downward (positive y in OpenCV = down)
    if normal[1] < 0:
        normal = -normal

    # Get inlier points
    inlier_mask = ransac.inlier_mask_
    inlier_points = points_world[inlier_mask]

    n_inliers = inlier_mask.sum()
    if n_inliers < min_pixels:
        raise ValueError(f"Not enough RANSAC inliers: {n_inliers} < {min_pixels:.0f} ({min_floor_coverage*100:.0f}% of {total_pixels})")

    # Compute centroid from inliers
    centroid_x = np.mean(inlier_points[:, 0])
    centroid_z = np.mean(inlier_points[:, 2])
    centroid_y = a * centroid_x + b * centroid_z + c
    centroid = np.array([centroid_x, centroid_y, centroid_z])

    # Return as 6D vector: [normal_x, normal_y, normal_z, point_x, point_y, point_z]
    floor_params = np.concatenate([normal, centroid])

    return floor_params, inlier_points, points_world


def convert_cv_to_p3d(floor_params: np.ndarray) -> np.ndarray:
    """Convert floor plane params from OpenCV to P3D coordinate system.

    OpenCV: X-right, Y-down, Z-forward
    P3D: X-left, Y-up, Z-forward

    Args:
        floor_params: [nx, ny, nz, px, py, pz] in OpenCV space

    Returns:
        floor_params_p3d: [nx, ny, nz, px, py, pz] in P3D space
    """
    normal = floor_params[:3]
    point = floor_params[3:]

    # Flip X and Y
    normal_p3d = np.array([-normal[0], -normal[1], normal[2]])
    point_p3d = np.array([-point[0], -point[1], point[2]])

    return np.concatenate([normal_p3d, point_p3d])


def convert_p3d_to_cv(floor_params: np.ndarray) -> np.ndarray:
    """Convert floor plane params from P3D to OpenCV coordinate system.

    P3D: X-left, Y-up, Z-forward
    OpenCV: X-right, Y-down, Z-forward

    Args:
        floor_params: [nx, ny, nz, px, py, pz] in P3D space

    Returns:
        floor_params_cv: [nx, ny, nz, px, py, pz] in OpenCV space
    """
    normal = floor_params[:3]
    point = floor_params[3:]

    # Flip X and Y (same as cv_to_p3d, it's symmetric)
    normal_cv = np.array([-normal[0], -normal[1], normal[2]])
    point_cv = np.array([-point[0], -point[1], point[2]])

    return np.concatenate([normal_cv, point_cv])


def convert_points_cv_to_p3d(points: np.ndarray) -> np.ndarray:
    """Convert 3D points from OpenCV to P3D coordinate system.

    Args:
        points: (N, 3) points in OpenCV space

    Returns:
        points_p3d: (N, 3) points in P3D space
    """
    points_p3d = points.copy()
    points_p3d[:, 0] = -points[:, 0]  # Flip X
    points_p3d[:, 1] = -points[:, 1]  # Flip Y
    return points_p3d


def create_plane_grid_points(
    floor_params: np.ndarray,
    grid_size: float = 5.0,
    num_points: int = 50,
) -> np.ndarray:
    """Create a grid of points on the plane for visualization.

    Args:
        floor_params: 6D plane params [nx, ny, nz, px, py, pz]
        grid_size: Size of the grid (meters)
        num_points: Number of points per axis

    Returns:
        plane_points: (N, 3) points on the plane
    """
    normal = floor_params[:3]
    point_on_plane = floor_params[3:]

    # Normalize the normal vector
    normal = normal / np.linalg.norm(normal)

    # Create two orthogonal vectors on the plane
    if abs(normal[0]) < 0.9:
        temp = np.array([1.0, 0.0, 0.0])
    else:
        temp = np.array([0.0, 1.0, 0.0])

    tangent1 = np.cross(normal, temp)
    tangent1 = tangent1 / np.linalg.norm(tangent1)

    tangent2 = np.cross(normal, tangent1)
    tangent2 = tangent2 / np.linalg.norm(tangent2)

    # Create grid
    u = np.linspace(-grid_size / 2, grid_size / 2, num_points)
    v = np.linspace(-grid_size / 2, grid_size / 2, num_points)
    uu, vv = np.meshgrid(u, v)
    uu = uu.flatten()
    vv = vv.flatten()

    # Generate 3D points on the plane
    plane_points = np.zeros((len(uu), 3))
    for i in range(len(uu)):
        plane_points[i] = point_on_plane + uu[i] * tangent1 + vv[i] * tangent2

    return plane_points


def dump_debug_pcds(
    output_dir: Path,
    floor_params_p3d: np.ndarray,
    inlier_points_cv: Optional[np.ndarray] = None,
    all_points_cv: Optional[np.ndarray] = None,
    method: str = "unknown",
):
    """Dump debug point cloud files for visualization.

    Args:
        output_dir: Output directory
        floor_params_p3d: 6D floor plane params in P3D space
        inlier_points_cv: Inlier points in OpenCV space (optional)
        all_points_cv: All points in OpenCV space (optional)
        method: Method used for floor extraction
    """
    # Create plane grid visualization in P3D space
    plane_grid = create_plane_grid_points(floor_params_p3d, grid_size=5.0, num_points=50)
    pc_plane = trimesh.points.PointCloud(plane_grid)
    pc_plane.export(str(output_dir / 'floor_plane_grid_p3d.ply'))
    print(f"  Saved plane grid PCD: {output_dir / 'floor_plane_grid_p3d.ply'}")

    # Save inlier points in P3D space
    if inlier_points_cv is not None and len(inlier_points_cv) > 0:
        inlier_points_p3d = convert_points_cv_to_p3d(inlier_points_cv)
        pc_inlier = trimesh.points.PointCloud(inlier_points_p3d)
        pc_inlier.export(str(output_dir / 'floor_inlier_points_p3d.ply'))
        print(f"  Saved inlier points PCD: {output_dir / 'floor_inlier_points_p3d.ply'}")

    # Save all points in P3D space
    if all_points_cv is not None and len(all_points_cv) > 0:
        all_points_p3d = convert_points_cv_to_p3d(all_points_cv)
        pc_all = trimesh.points.PointCloud(all_points_p3d)
        pc_all.export(str(output_dir / 'floor_all_points_p3d.ply'))
        print(f"  Saved all points PCD: {output_dir / 'floor_all_points_p3d.ply'}")

    # Also save normal as a line for visualization
    normal = floor_params_p3d[:3]
    point = floor_params_p3d[3:]
    normal_end = point + normal * 0.5  # 0.5m line
    normal_line = np.array([point, normal_end])
    pc_normal = trimesh.points.PointCloud(normal_line)
    pc_normal.export(str(output_dir / 'floor_normal_p3d.ply'))
    print(f"  Saved normal vector PCD: {output_dir / 'floor_normal_p3d.ply'}")


# =============================================================================
# Mesh Mode: Extract floor from optimized meshes
# =============================================================================



# =============================================================================
# Main Extraction Pipeline
# =============================================================================





# =============================================================================
# Main Entry Point
# =============================================================================



