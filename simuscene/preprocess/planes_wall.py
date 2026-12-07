"""
Robust Wall Plane Extraction.

Extracts wall plane parameters using:
1. SAM3 wall mask detection + MoGe depth (primary method)
2. Fallback: Use mesh bounds to infer wall locations

Output: List of 6D plane parameters [nx, ny, nz, px, py, pz] for each wall
- (nx, ny, nz): plane normal (pointing toward camera/interior)
- (px, py, pz): point on plane (centroid)
"""

import math
import os
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import trimesh
from PIL import Image
from sklearn.linear_model import RANSACRegressor
from sklearn.cluster import DBSCAN, KMeans
from scipy.spatial import ConvexHull, KDTree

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


def run_sam3_wall_query(
    sam3_model,
    sam3_transform,
    sam3_postprocessor,
    pil_image: Image.Image,
    phrases: List[str] = ["wall"],
) -> Tuple[List[np.ndarray], List[float]]:
    """Run SAM3 inference to detect wall masks.

    Args:
        sam3_model: SAM3 model
        sam3_transform: SAM3 transform
        sam3_postprocessor: SAM3 postprocessor
        pil_image: Input PIL image
        phrases: Text prompts for wall detection

    Returns:
        wall_masks: List of wall masks (each H, W)
        scores: List of detection scores for each mask
    """
    global GLOBAL_COUNTER

    h, w = pil_image.size[1], pil_image.size[0]
    all_masks = []
    all_scores = []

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
                    all_masks.append(mask_binary)
                    all_scores.append(score)

    return all_masks, all_scores


# =============================================================================
# Wall Plane Fitting
# =============================================================================

def cluster_normals(normals: np.ndarray, eps: float = 0.3) -> List[int]:
    """Cluster plane normals using DBSCAN to group similar orientations.

    Args:
        normals: (N, 3) array of normalized plane normals
        eps: DBSCAN epsilon parameter (smaller = stricter clustering)

    Returns:
        labels: Cluster labels for each normal
    """
    # Use DBSCAN on normalized normals (effectively clustering by angle)
    clustering = DBSCAN(eps=eps, min_samples=1, metric='euclidean')
    labels = clustering.fit_predict(normals)
    return labels


def check_orthogonal_pairs(
    normals: np.ndarray,
    labels: np.ndarray,
    min_angle: float = 80,
    max_angle: float = 100
) -> bool:
    """Check if wall pairs are orthogonal and verify they have different labels.

    Args:
        normals: (N, 3) array of wall normals
        labels: (N,) cluster labels
        min_angle: Minimum angle in degrees to consider orthogonal (default 80°)
        max_angle: Maximum angle in degrees to consider orthogonal (default 100°)

    Returns:
        True if all orthogonal walls have different labels
    """
    unique_labels = np.unique(labels)
    orthogonal_pairs = []

    for i, label_i in enumerate(unique_labels):
        for j in range(i+1, len(unique_labels)):
            label_j = unique_labels[j]

            # Get representative normals for each cluster
            mask_i = labels == label_i
            mask_j = labels == label_j
            normal_i = np.mean(normals[mask_i], axis=0)
            normal_j = np.mean(normals[mask_j], axis=0)

            # Normalize
            normal_i = normal_i / np.linalg.norm(normal_i)
            normal_j = normal_j / np.linalg.norm(normal_j)

            # Compute angle between normals
            cos_angle = np.clip(np.dot(normal_i, normal_j), -1.0, 1.0)
            angle_deg = np.arccos(np.abs(cos_angle)) * 180 / np.pi

            if min_angle <= angle_deg <= max_angle:
                orthogonal_pairs.append((label_i, label_j, angle_deg))

    if orthogonal_pairs:
        print(f"  Found {len(orthogonal_pairs)} orthogonal wall pair(s):")
        for label_i, label_j, angle in orthogonal_pairs:
            print(f"    - Cluster {label_i} and {label_j} at {angle:.1f}° (kept separate ✓)")

    return True


def cluster_normals_enhanced(
    points: np.ndarray,
    normals: np.ndarray,
    angle_threshold: float = 10,
    min_points: int = 100,
    spatial_eps: float = 0.1,
    spatial_min_samples: int = 5,
    n_seeds: int = 12,
) -> np.ndarray:
    """Enhanced normal clustering with KMeans seeding + spatial DBSCAN.

    Based on diorama/scripts/compute_plane_segmentation.py:cluster_normals.

    Algorithm:
    1. KMeans clustering on normals to find seed orientations
    2. For each seed, find points with similar normals (within angle_threshold)
    3. Apply spatial DBSCAN to each normal group for spatial coherence
    4. KDTree-based reassignment of noise points to nearest clusters

    Args:
        points: (N, 3) 3D point coordinates
        normals: (N, 3) normalized normal vectors
        angle_threshold: Max angle difference in degrees for normal similarity (default 10°)
        min_points: Minimum points per cluster (default 100)
        spatial_eps: DBSCAN spatial epsilon (default 0.1 meters)
        spatial_min_samples: DBSCAN min samples (default 5)
        n_seeds: Number of KMeans seed normals (default 12)

    Returns:
        labels: (N,) cluster labels, -1 for noise points
    """
    N = len(normals)
    labels = np.full(N, -1, dtype=int)  # -1 = noise
    remaining_indices = set(range(N))
    current_label = 0

    # Step 1: KMeans to find seed normals
    kmeans = KMeans(n_clusters=min(n_seeds, N), random_state=42)
    kmeans.fit(normals)
    seed_normals = kmeans.cluster_centers_

    # Step 2: For each seed normal, find similar normals and apply spatial DBSCAN
    for seed_normal in seed_normals:
        if len(remaining_indices) < min_points:
            break

        # Find points with similar normals
        cluster_indices = []
        for i in remaining_indices:
            angle = np.arccos(np.clip(np.dot(seed_normal, normals[i]), -1.0, 1.0)) * 180 / np.pi
            if angle <= angle_threshold:
                cluster_indices.append(i)

        if len(cluster_indices) < min_points:
            continue

        # Apply spatial DBSCAN on points with similar normals
        cluster_points = points[cluster_indices]
        dbscan = DBSCAN(eps=spatial_eps, min_samples=spatial_min_samples)
        spatial_labels = dbscan.fit_predict(cluster_points)

        # Assign labels to each spatial subcluster
        unique_spatial = set(spatial_labels)
        if -1 in unique_spatial:
            unique_spatial.remove(-1)

        for spatial_label in unique_spatial:
            subcluster_mask = spatial_labels == spatial_label
            subcluster_indices = np.array(cluster_indices)[subcluster_mask]

            if len(subcluster_indices) >= min_points:
                for idx in subcluster_indices:
                    labels[idx] = current_label
                    remaining_indices.discard(idx)
                current_label += 1

    # Step 3: KDTree reassignment of noise points to nearest clusters
    if current_label > 0:
        labeled_mask = labels != -1
        if np.any(labeled_mask) and np.any(~labeled_mask):
            labeled_points = points[labeled_mask]
            labeled_labels = labels[labeled_mask]

            tree = KDTree(labeled_points)
            noise_points = points[~labeled_mask]

            # Find nearest labeled point for each noise point
            distances, nearest_idx = tree.query(noise_points, k=1)

            # Reassign noise points if close enough (within 3*spatial_eps)
            threshold = 3 * spatial_eps
            noise_indices = np.where(~labeled_mask)[0]
            for i, (dist, idx) in enumerate(zip(distances, nearest_idx)):
                if dist < threshold:
                    labels[noise_indices[i]] = labeled_labels[idx]

    return labels


def _fit_plane_svd(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fit an orthogonal 3D plane to points with PCA/SVD."""
    if len(points) < 3:
        raise ValueError("Need at least 3 points to fit a plane")

    centroid = np.mean(points, axis=0)
    centered = points - centroid
    _, singular_values, vh = np.linalg.svd(centered, full_matrices=False)

    if len(singular_values) < 2 or singular_values[-2] < 1e-8:
        raise ValueError("Degenerate point set for plane fitting")

    normal = vh[-1]
    normal = normal / np.linalg.norm(normal)
    return normal, centroid


def _refit_plane_from_trimmed_inliers(
    inlier_points: np.ndarray,
    initial_normal: np.ndarray,
    initial_point: np.ndarray,
    trim_fraction: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Refit a plane using the lowest-residual subset of RANSAC inliers."""
    initial_normal = initial_normal / np.linalg.norm(initial_normal)

    if len(inlier_points) < 3 or trim_fraction <= 0:
        return initial_normal, initial_point

    trim_fraction = min(trim_fraction, 1.0)
    distances = np.abs(np.dot(inlier_points - initial_point, initial_normal))
    n_keep = max(3, int(np.ceil(len(inlier_points) * trim_fraction)))
    n_keep = min(n_keep, len(inlier_points))
    core_points = inlier_points[np.argsort(distances)[:n_keep]]

    try:
        normal, centroid = _fit_plane_svd(core_points)
    except ValueError:
        return initial_normal, initial_point

    if np.dot(normal, initial_normal) < 0:
        normal = -normal

    return normal, centroid


def _orient_wall_normal_cv(
    normal: np.ndarray,
    point_mean: np.ndarray,
    z_degenerate_threshold: float = 0.1,
    x_eps: float = 1e-6,
) -> np.ndarray:
    """Orient wall normal toward the camera/interior in OpenCV coordinates.

    OpenCV +Z is the optical axis. For non-degenerate walls we force nz < 0.
    For side walls whose normal is almost perpendicular to +Z, use the wall
    position: right-side walls (x > 0) face -X, left-side walls face +X.
    """
    normal = normal / np.linalg.norm(normal)

    if abs(normal[2]) > z_degenerate_threshold:
        if normal[2] > 0:
            normal = -normal
        return normal

    if point_mean[0] > x_eps:
        if normal[0] > 0:
            normal = -normal
    elif point_mean[0] < -x_eps:
        if normal[0] < 0:
            normal = -normal
    elif normal[2] > 0:
        normal = -normal

    return normal


def get_wall_plane_from_mask(
    wall_mask: np.ndarray,
    depth: np.ndarray,
    K: np.ndarray,
    c2w: np.ndarray = None,
    ransac_trials: int = 1000,
    ransac_threshold: float = 0.05,
    min_wall_coverage: float = 0.02,
    post_fit_trim_fraction: float = 0.5,
    normal_z_degenerate_threshold: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute wall plane in world space from wall mask and depth map.

    Args:
        wall_mask: Binary mask (H, W) indicating wall pixels
        depth: Depth map (H, W) with depth values
        K: Camera intrinsic matrix (3, 3)
        c2w: Camera-to-world transformation (4, 4), default identity
        min_wall_coverage: Minimum fraction of total image pixels required
        ransac_trials: Number of RANSAC iterations
        ransac_threshold: RANSAC inlier threshold (meters)
        post_fit_trim_fraction: Fraction of RANSAC inliers with the smallest
            orthogonal residuals used for final SVD plane refit.
        normal_z_degenerate_threshold: If |nz| is below this threshold, orient
            the wall normal by the wall's mean x position instead of z sign.

    Returns:
        wall_params: 6D wall plane params [nx, ny, nz, px, py, pz] in OpenCV space
        inlier_points: Points used for plane fitting
        all_points: All 3D points from mask
    """
    if c2w is None:
        c2w = np.eye(4)

    H, W = depth.shape
    mH, mW = wall_mask.shape

    # Resize depth to mask size if needed
    if (H, W) != (mH, mW):
        depth = cv2.resize(depth, (mW, mH), interpolation=cv2.INTER_NEAREST)

    # Scale intrinsics to mask size
    K = K.copy()
    K[0, 0] = K[0, 0] * (mW / W)
    K[1, 1] = K[1, 1] * (mH / H)
    K[0, 2] = K[0, 2] * (mW / W)
    K[1, 2] = K[1, 2] * (mH / H)

    # Get wall pixel coordinates
    wall_coords = np.where(wall_mask)
    v_coords = wall_coords[0]  # row indices
    u_coords = wall_coords[1]  # column indices

    # Get corresponding depth values
    z_vals = depth[v_coords, u_coords]

    # Filter invalid depth
    valid_mask = z_vals > 0
    v_coords = v_coords[valid_mask]
    u_coords = u_coords[valid_mask]
    z_vals = z_vals[valid_mask]

    total_pixels = mH * mW
    min_pixels = min_wall_coverage * total_pixels
    if len(z_vals) < min_pixels:
        raise ValueError(f"Not enough valid depth points: {len(z_vals)} < {min_pixels:.0f} ({min_wall_coverage*100:.0f}% of {total_pixels})")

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
    # For vertical walls, we fit: x = a*y + b*z + c (X depends on Y and Z)
    # or z = a*x + b*y + c (Z depends on X and Y)
    # We'll try both and pick the one with better conditioning

    def fit_plane_variant(points, target_idx, feature_indices):
        """Fit plane using RANSAC with specified target and features."""
        X = points[:, feature_indices]
        y = points[:, target_idx]

        ransac = RANSACRegressor(
            max_trials=ransac_trials,
            residual_threshold=ransac_threshold,
            random_state=42
        )
        ransac.fit(X, y)

        coef = ransac.estimator_.coef_
        intercept = ransac.estimator_.intercept_
        inlier_mask = ransac.inlier_mask_

        return coef, intercept, inlier_mask

    # Try X = a*Y + b*Z + c (wall perpendicular to X axis)
    try:
        coef_x, intercept_x, inlier_mask_x = fit_plane_variant(points_world, 0, [1, 2])
        n_inliers_x = inlier_mask_x.sum()
    except:
        n_inliers_x = 0

    # Try Z = a*X + b*Y + c (wall perpendicular to Z axis)
    try:
        coef_z, intercept_z, inlier_mask_z = fit_plane_variant(points_world, 2, [0, 1])
        n_inliers_z = inlier_mask_z.sum()
    except:
        n_inliers_z = 0

    # Pick the variant with more inliers
    if n_inliers_x >= n_inliers_z and n_inliers_x > 0:
        # X = a*Y + b*Z + c
        # Normal: [-1, a, b]
        normal = np.array([-1, coef_x[0], coef_x[1]])
        inlier_mask = inlier_mask_x

        # Centroid
        inlier_points = points_world[inlier_mask]
        centroid_y = np.mean(inlier_points[:, 1])
        centroid_z = np.mean(inlier_points[:, 2])
        centroid_x = coef_x[0] * centroid_y + coef_x[1] * centroid_z + intercept_x

    elif n_inliers_z > 0:
        # Z = a*X + b*Y + c
        # Normal: [a, b, -1]
        normal = np.array([coef_z[0], coef_z[1], -1])
        inlier_mask = inlier_mask_z

        # Centroid
        inlier_points = points_world[inlier_mask]
        centroid_x = np.mean(inlier_points[:, 0])
        centroid_y = np.mean(inlier_points[:, 1])
        centroid_z = coef_z[0] * centroid_x + coef_z[1] * centroid_y + intercept_z
    else:
        raise ValueError("Failed to fit wall plane with both variants")

    normal = normal / np.linalg.norm(normal)
    centroid = np.array([centroid_x, centroid_y, centroid_z])

    n_inliers = inlier_mask.sum()
    if n_inliers < min_pixels:
        raise ValueError(f"Not enough RANSAC inliers: {n_inliers} < {min_pixels:.0f} ({min_wall_coverage*100:.0f}% of {total_pixels})")

    inlier_points = points_world[inlier_mask]

    normal, centroid = _refit_plane_from_trimmed_inliers(
        inlier_points,
        normal,
        centroid,
        trim_fraction=post_fit_trim_fraction,
    )

    # Ensure normal points toward camera/interior in OpenCV coordinates.
    normal = _orient_wall_normal_cv(
        normal,
        np.mean(inlier_points, axis=0),
        z_degenerate_threshold=normal_z_degenerate_threshold,
    )

    # Return as 6D vector: [normal_x, normal_y, normal_z, point_x, point_y, point_z]
    wall_params = np.concatenate([normal, centroid])

    return wall_params, inlier_points, points_world


# =============================================================================
# Coordinate Conversion
# =============================================================================

def convert_cv_to_p3d(plane_params: np.ndarray) -> np.ndarray:
    """Convert plane params from OpenCV to P3D coordinate system.

    OpenCV: X-right, Y-down, Z-forward
    P3D: X-left, Y-up, Z-forward

    Args:
        plane_params: [nx, ny, nz, px, py, pz] in OpenCV space

    Returns:
        plane_params_p3d: [nx, ny, nz, px, py, pz] in P3D space
    """
    normal = plane_params[:3]
    point = plane_params[3:]

    # Flip X and Y
    normal_p3d = np.array([-normal[0], -normal[1], normal[2]])
    point_p3d = np.array([-point[0], -point[1], point[2]])

    return np.concatenate([normal_p3d, point_p3d])


def convert_p3d_to_cv(plane_params: np.ndarray) -> np.ndarray:
    """Convert plane params from P3D to OpenCV coordinate system.

    P3D: X-left, Y-up, Z-forward
    OpenCV: X-right, Y-down, Z-forward

    Args:
        plane_params: [nx, ny, nz, px, py, pz] in P3D space

    Returns:
        plane_params_cv: [nx, ny, nz, px, py, pz] in OpenCV space
    """
    normal = plane_params[:3]
    point = plane_params[3:]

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
    plane_params: np.ndarray,
    grid_size: float = 3.0,
    num_points: int = 30,
) -> np.ndarray:
    """Create a grid of points on the plane for visualization.

    Args:
        plane_params: 6D plane params [nx, ny, nz, px, py, pz]
        grid_size: Size of the grid (meters)
        num_points: Number of points per axis

    Returns:
        plane_points: (N, 3) points on the plane
    """
    normal = plane_params[:3]
    point_on_plane = plane_params[3:]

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
    wall_params_list_p3d: List[np.ndarray],
    inlier_points_list_cv: Optional[List[np.ndarray]] = None,
):
    """Dump debug point cloud files for visualization.

    Args:
        output_dir: Output directory
        wall_params_list_p3d: List of 6D wall plane params in P3D space
        inlier_points_list_cv: List of inlier points in OpenCV space (optional)
    """
    for i, wall_params_p3d in enumerate(wall_params_list_p3d):
        # Create plane grid visualization in P3D space
        plane_grid = create_plane_grid_points(wall_params_p3d, grid_size=3.0, num_points=30)
        pc_plane = trimesh.points.PointCloud(plane_grid)
        pc_plane.export(str(output_dir / f'wall_{i}_plane_grid_p3d.ply'))
        print(f"  Saved wall {i} plane grid PCD: {output_dir / f'wall_{i}_plane_grid_p3d.ply'}")

        # Save inlier points in P3D space
        if inlier_points_list_cv is not None and i < len(inlier_points_list_cv):
            inlier_points_cv = inlier_points_list_cv[i]
            if len(inlier_points_cv) > 0:
                inlier_points_p3d = convert_points_cv_to_p3d(inlier_points_cv)
                pc_inlier = trimesh.points.PointCloud(inlier_points_p3d)
                pc_inlier.export(str(output_dir / f'wall_{i}_inlier_points_p3d.ply'))
                print(f"  Saved wall {i} inlier points PCD: {output_dir / f'wall_{i}_inlier_points_p3d.ply'}")

        # Save normal as a line for visualization
        normal = wall_params_p3d[:3]
        point = wall_params_p3d[3:]
        normal_end = point + normal * 0.3  # 0.3m line
        normal_line = np.array([point, normal_end])
        pc_normal = trimesh.points.PointCloud(normal_line)
        pc_normal.export(str(output_dir / f'wall_{i}_normal_p3d.ply'))
        print(f"  Saved wall {i} normal vector PCD: {output_dir / f'wall_{i}_normal_p3d.ply'}")


# =============================================================================
# Wall Mesh Generation (Diorama-style)
# =============================================================================

def rotating_calipers(convex_hull_points: np.ndarray):
    """Find minimum-area bounding rectangle of a 2D convex hull.

    Ported from diorama/utils/arch_util.py.

    Args:
        convex_hull_points: (N, 2) ordered convex hull vertices

    Returns:
        (min_area, rectangle_corners_2d, rotation_angle)
        rectangle_corners_2d: (4, 2) corners of minimal bounding rectangle
    """
    num_points = len(convex_hull_points)
    if num_points == 0:
        return None, None, None

    min_area = float('inf')
    best_rectangle = None
    rotation_angle = 0

    for i in range(num_points):
        p1 = convex_hull_points[i]
        p2 = convex_hull_points[(i + 1) % num_points]
        edge = p2 - p1

        angle = -math.atan2(edge[1], edge[0])
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        rotation_matrix = np.array([[cos_a, -sin_a], [sin_a, cos_a]])

        rotated = np.dot(convex_hull_points, rotation_matrix)
        min_x, min_y = np.min(rotated, axis=0)
        max_x, max_y = np.max(rotated, axis=0)
        area = (max_x - min_x) * (max_y - min_y)

        if area < min_area:
            min_area = area
            rotation_angle = angle
            best_rectangle = np.array([
                [max_x, max_y],
                [min_x, max_y],
                [min_x, min_y],
                [max_x, min_y]
            ])

    cos_a, sin_a = math.cos(-rotation_angle), math.sin(-rotation_angle)
    inv_rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    best_rectangle_rotated = np.dot(best_rectangle, inv_rot)

    return min_area, best_rectangle_rotated, rotation_angle


def create_wall_mesh(
    plane_points_cv: np.ndarray,
    wall_params_cv: np.ndarray,
    extrude_distance: float = 0.5,
) -> trimesh.Trimesh:
    """Create a thick wall box mesh from plane inlier/extent points.

    Uses Diorama-style approach: project points onto plane, find minimal
    bounding rectangle via Rotating Calipers, then extrude into a thick box.

    Args:
        plane_points_cv: (N, 3) points to use for bounding rectangle extent.
                         These should already be near the plane (e.g., filtered
                         by plane distance threshold).
        wall_params_cv: 6D [nx, ny, nz, px, py, pz] in OpenCV space
        extrude_distance: Wall thickness in meters (default 0.5m)

    Returns:
        Wall mesh as trimesh.Trimesh (8 vertices, 12 faces)
    """
    normal = wall_params_cv[:3].copy()
    normal = normal / np.linalg.norm(normal)
    centroid = wall_params_cv[3:].copy()

    # Project all points onto the plane
    dists = np.dot(plane_points_cv - centroid, normal)
    projected = plane_points_cv - np.outer(dists, normal)

    # Create 2D coordinate system on the plane
    # Pick reference axis not collinear with normal
    if abs(normal[0]) < 0.9:
        ref = np.array([1.0, 0.0, 0.0])
    else:
        ref = np.array([0.0, 1.0, 0.0])

    x_axis = np.cross(normal, ref)
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(normal, x_axis)
    y_axis = y_axis / np.linalg.norm(y_axis)

    # Transform projected points to 2D
    rel = projected - centroid
    points_2d = np.column_stack([
        np.dot(rel, x_axis),
        np.dot(rel, y_axis),
    ])

    # Convex hull + Rotating Calipers for minimal bounding rectangle
    if len(points_2d) < 3:
        raise ValueError(f"Need at least 3 points for convex hull, got {len(points_2d)}")

    hull = ConvexHull(points_2d)
    hull_pts = points_2d[hull.vertices]
    _, rect_2d, _ = rotating_calipers(hull_pts)

    if rect_2d is None:
        raise ValueError("Rotating calipers failed to find bounding rectangle")

    # Back-project 4 corners to 3D (front face = wall surface)
    corners_3d = np.zeros((4, 3))
    for i in range(4):
        corners_3d[i] = centroid + rect_2d[i, 0] * x_axis + rect_2d[i, 1] * y_axis

    # Extrude: back face = front face pushed behind wall along -normal
    back_corners_3d = corners_3d + (-normal) * extrude_distance

    # Combine: vertices 0-3 = front face, 4-7 = back face
    vertices = np.vstack([corners_3d, back_corners_3d])

    # Create faces (12 triangles for a closed box)
    faces = [
        # Front face (2 triangles)
        [0, 1, 2], [0, 2, 3],
        # Back face (2 triangles, reversed winding)
        [4, 6, 5], [4, 7, 6],
        # Side faces (4 quads = 8 triangles)
        [0, 4, 5], [0, 5, 1],  # top edge
        [1, 5, 6], [1, 6, 2],  # left edge
        [2, 6, 7], [2, 7, 3],  # bottom edge
        [3, 7, 4], [3, 4, 0],  # right edge
    ]

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
    return mesh


def backproject_mask_to_3d(
    mask: np.ndarray,
    depth: np.ndarray,
    K: np.ndarray,
) -> np.ndarray:
    """Backproject masked pixels to 3D points using depth and intrinsics.

    Args:
        mask: Binary mask (H, W)
        depth: Depth map (H, W)
        K: Camera intrinsic matrix (3, 3)

    Returns:
        points: (N, 3) 3D points in camera/CV space
    """
    H, W = depth.shape
    mH, mW = mask.shape

    if (H, W) != (mH, mW):
        depth = cv2.resize(depth, (mW, mH), interpolation=cv2.INTER_NEAREST)
        K = K.copy()
        K[0, 0] *= mW / W
        K[1, 1] *= mH / H
        K[0, 2] *= mW / W
        K[1, 2] *= mH / H

    v_coords, u_coords = np.where(mask)
    z_vals = depth[v_coords, u_coords]

    valid = z_vals > 0
    v_coords, u_coords, z_vals = v_coords[valid], u_coords[valid], z_vals[valid]

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    x_cam = (u_coords - cx) * z_vals / fx
    y_cam = (v_coords - cy) * z_vals / fy

    return np.stack([x_cam, y_cam, z_vals], axis=1)


def filter_points_by_plane_distance(
    points: np.ndarray,
    wall_params: np.ndarray,
    threshold: float = 0.15,
) -> np.ndarray:
    """Keep only points within threshold distance of a fitted plane.

    Args:
        points: (N, 3) 3D points
        wall_params: 6D [nx, ny, nz, px, py, pz]
        threshold: Max distance from plane (meters)

    Returns:
        filtered_points: (M, 3) points near the plane
    """
    normal = wall_params[:3]
    normal = normal / np.linalg.norm(normal)
    point_on_plane = wall_params[3:]

    dists = np.abs(np.dot(points - point_on_plane, normal))
    mask = dists < threshold
    return points[mask]


# =============================================================================
# Image and Depth Loading
# =============================================================================

def load_image_and_depth(
    scene_dir: Path,
    use_gemini_empty: bool = True,
    fallback_to_input: bool = True,
) -> Tuple[Optional[Image.Image], Optional[np.ndarray], Optional[np.ndarray]]:
    """Load image and depth from either gemini_empty_img or standard paths.

    Args:
        scene_dir: Path to scene directory
        use_gemini_empty: If True, load from gemini_empty_img (default True)
        fallback_to_input: If gemini empty fails, try input.png (default True)

    Returns:
        (pil_image, depth, K): PIL image, depth array, intrinsic matrix (3x3)
        Returns (None, None, None) if loading fails
    """
    image_path = None
    depth_path = None

    # Try gemini empty image first
    if use_gemini_empty:
        gemini_img_dir = scene_dir / 'gemini_empty_img' / '0'
        if gemini_img_dir.exists():
            # Look for filled.png first, then any .png
            if (gemini_img_dir / 'filled.png').exists():
                image_path = gemini_img_dir / 'filled.png'
            else:
                png_files = sorted(gemini_img_dir.glob('*.png'))
                if png_files:
                    image_path = png_files[0]

            # Look for scaled_depth.npz (preferred) or depth.npz
            depth_dir = scene_dir / 'gemini_empty_img' / '0_depths'
            if (depth_dir / 'scaled_depth.npz').exists():
                depth_path = depth_dir / 'scaled_depth.npz'
            elif (depth_dir / 'depth.npz').exists():
                depth_path = depth_dir / 'depth.npz'

            if image_path and depth_path:
                print(f"Using gemini empty image: {image_path.name}")
                print(f"Using gemini empty depth: {depth_path}")

    # Fallback to input.png if needed
    if (image_path is None or depth_path is None) and fallback_to_input:
        print("Gemini empty image not found, falling back to input.png")
        input_path = scene_dir / 'images' / '0' / 'input.png'
        if not input_path.exists():
            input_path = scene_dir / 'images' / '0' / 'input.jpg'

        if input_path.exists():
            image_path = input_path
            depth_path = scene_dir / 'depths' / '0' / 'depth.npz'

    # Load the files
    if image_path is None or not image_path.exists():
        print(f"Image not found")
        return None, None, None

    if depth_path is None or not depth_path.exists():
        print(f"Depth not found")
        return None, None, None

    # Load image
    pil_image = Image.open(image_path).convert("RGB")

    # Load depth
    depth_data = np.load(depth_path)
    depth = depth_data['depth']
    K_norm = depth_data['intrinsics']

    H, W = depth.shape
    K = K_norm.copy()
    K[0, 0] *= W
    K[1, 1] *= H
    K[0, 2] *= W
    K[1, 2] *= H

    return pil_image, depth, K


def load_original_image_and_depth(
    scene_dir: Path,
) -> Tuple[Optional[Image.Image], Optional[np.ndarray], Optional[np.ndarray]]:
    """Load original input image and its depth map."""
    return load_image_and_depth(scene_dir, use_gemini_empty=False, fallback_to_input=True)


def load_clean_image_and_depth(
    scene_dir: Path,
) -> Tuple[Optional[Image.Image], Optional[np.ndarray], Optional[np.ndarray]]:
    """Load clean (gemini empty) image and its depth map."""
    return load_image_and_depth(scene_dir, use_gemini_empty=True, fallback_to_input=False)


# =============================================================================
# Main Extraction Pipeline
# =============================================================================



# =============================================================================
# Main Entry Point
# =============================================================================



