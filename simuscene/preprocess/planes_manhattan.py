"""
Unified Floor/Wall/Up Estimation from Optimized Meshes + Wall Params.

Combines wall plane normals (from SAM3 wall detection) with mesh geometry
to determine:
  1. Up direction (gravity = -up)
  2. Floor plane (offset from lowest mesh vertex)
  3. Rectified wall planes (perpendicular to up)
  4. Wall meshes (re-extruded after rectification)

Up direction estimation:
  - 2+ walls: cross product of most orthogonal wall pair (Manhattan assumption)
  - 1 wall: project mesh-based up estimate onto wall-perpendicular plane
  - 0 walls: mesh local z-axis as up (same as extract_floor_plane_from_mesh.py)

Minimal dependencies: numpy, trimesh, pickle, pathlib, json, argparse, scipy.
No torch, hydra, SAM3, cv2, or sklearn required.

Usage:
    python extract_floor_wall_planes_from_mesh.py \
        --scene_dir /path/to/scenes \
        --mesh_dir relative/path/to/meshes \
        --wall_params_dir planes \
        [--extrude_distance 0.5] \
        [--n_gpu N] [--cur_idx IDX] \
        [--force_rerun] [--debug]
"""

import math
import pickle
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import trimesh
from scipy.spatial import ConvexHull



# =============================================================================
# Utilities (reused from extract_floor_plane_from_mesh.py)
# =============================================================================

def to_numpy(x):
    if isinstance(x, np.ndarray):
        return x
    if hasattr(x, 'cpu'):
        return x.cpu().numpy()
    return np.array(x)


def convert_p3d_to_cv(params: np.ndarray) -> np.ndarray:
    """P3D [nx,ny,nz,px,py,pz] -> CV [nx,ny,nz,px,py,pz]."""
    n, p = params[:3], params[3:]
    return np.concatenate([np.array([-n[0], -n[1], n[2]]),
                           np.array([-p[0], -p[1], p[2]])])


def convert_cv_to_p3d(params: np.ndarray) -> np.ndarray:
    """CV [nx,ny,nz,px,py,pz] -> P3D [nx,ny,nz,px,py,pz]."""
    return convert_p3d_to_cv(params)  # symmetric


# =============================================================================
# Mesh Loading Helpers
# =============================================================================

def load_mesh_transform(obj_dir: Path) -> Optional[Tuple[trimesh.Trimesh, np.ndarray]]:
    """Load mesh + l2c transform from an object directory.

    Returns (mesh, l2c_4x4) or None.
    """
    mesh_file = obj_dir / 'optimized_mesh.glb'
    if not mesh_file.exists():
        mesh_file = obj_dir / 'sam3d.glb'
    if not mesh_file.exists():
        return None

    transform_file = obj_dir / 'optimized_transform.pkl'
    if not transform_file.exists():
        transform_file = obj_dir / 'transforms.pkl'
    if not transform_file.exists():
        return None

    try:
        mesh = trimesh.load(str(mesh_file))
        if isinstance(mesh, trimesh.Scene):
            mesh = mesh.to_geometry()

        with open(transform_file, 'rb') as f:
            tf_data = pickle.load(f)

        if 'l2c_transform' in tf_data:
            l2c = tf_data['l2c_transform']
        elif 'l2w' in tf_data:
            l2c = tf_data['l2w']
        else:
            R = to_numpy(tf_data.get('rotation', np.eye(3)))
            t = to_numpy(tf_data.get('translation', np.zeros(3)))
            s = to_numpy(tf_data.get('scale', 1.0))
            l2c = np.eye(4)
            l2c[:3, :3] = R * s if np.isscalar(s) else R @ np.diag(s.flatten())
            l2c[:3, 3] = t.flatten()

        l2c = to_numpy(l2c)
        if l2c.ndim == 3:
            l2c = l2c[0]
        if l2c.shape == (3, 4):
            l2c = np.vstack([l2c, [0, 0, 0, 1]])

        is_optimized = (transform_file.name == 'optimized_transform.pkl')
        if not is_optimized:
            l2c = l2c.T

        return mesh, l2c
    except Exception as e:
        print(f"  Failed to load {obj_dir.name}: {e}")
        return None


def get_world_vertices(mesh_dir: Path) -> Tuple[np.ndarray, List[str]]:
    """Get all mesh vertices in CV camera space.

    optimized_mesh.glb vertices are in P3D camera space (X-left, Y-up, Z-forward).
    This function converts them to CV space (X-right, Y-down, Z-forward) by flipping X, Y.

    Returns (all_vertices Nx3 in CV space, obj_names list).
    """
    all_verts = []
    obj_names = []

    if not mesh_dir.exists():
        return np.zeros((0, 3)), []

    obj_dirs = []
    for d in mesh_dir.iterdir():
        if d.is_dir():
            try:
                obj_dirs.append((int(d.name), d))
            except ValueError:
                continue
    obj_dirs.sort(key=lambda x: x[0])

    for obj_id, obj_dir in obj_dirs:
        result = load_mesh_transform(obj_dir)
        if result is None:
            continue
        mesh, l2c = result

        # optimized_mesh.glb vertices are already in P3D camera space
        # (pre-transformed by object fitter logger.py), so use them directly.
        # Only apply l2c for raw sam3d.glb (which is in canonical space).
        verts = np.array(mesh.vertices)
        is_pretransformed = (obj_dir / 'optimized_mesh.glb').exists()
        if not is_pretransformed:
            ones = np.ones((len(verts), 1))
            verts_h = np.hstack([verts, ones])
            verts = (l2c @ verts_h.T).T[:, :3]

        # P3D → CV: flip X, Y
        verts_cv = verts.copy()
        verts_cv[:, 0] = -verts[:, 0]
        verts_cv[:, 1] = -verts[:, 1]

        all_verts.append(verts_cv)
        obj_names.append(str(obj_id))

    if all_verts:
        return np.vstack(all_verts), obj_names
    return np.zeros((0, 3)), []


# =============================================================================
# Up Direction Estimation
# =============================================================================

def estimate_up_from_walls(
    wall_params_list_cv: List[np.ndarray],
) -> Optional[np.ndarray]:
    """Estimate up direction from 2+ wall normals via cross product.

    Finds the most orthogonal wall pair and computes up = n1 x n2.
    Sign convention: up_cv[1] < 0 (camera Y is down, so up is -Y).

    Args:
        wall_params_list_cv: List of 6D wall params in CV space

    Returns:
        up_cv (3,) or None if < 2 walls
    """
    normals = [p[:3] / np.linalg.norm(p[:3]) for p in wall_params_list_cv]

    if len(normals) < 2:
        return None

    # Find most orthogonal pair (angle closest to 90 degrees)
    best_pair = None
    best_score = float('inf')  # |angle - 90|

    for i in range(len(normals)):
        for j in range(i + 1, len(normals)):
            cos_angle = np.clip(np.abs(np.dot(normals[i], normals[j])), 0, 1)
            angle_deg = np.degrees(np.arccos(cos_angle))
            score = abs(angle_deg - 90.0)
            if score < best_score:
                best_score = score
                best_pair = (i, j)

    if best_pair is None or best_score > 30.0:
        # No sufficiently orthogonal pair found
        print(f"  No orthogonal wall pair (best deviation: {best_score:.1f} deg)")
        return None

    i, j = best_pair
    up_cv = np.cross(normals[i], normals[j])
    up_cv = up_cv / np.linalg.norm(up_cv)

    # Sign convention: in CV space, Y points down, so "up" should have Y < 0
    if up_cv[1] > 0:
        up_cv = -up_cv

    print(f"  Up from wall cross product (walls {i},{j}, deviation {best_score:.1f} deg): {up_cv}")
    return up_cv


def get_mesh_up_candidates(mesh_dir: Path) -> List[np.ndarray]:
    """Return all 3 canonical-axis up candidates from the first mesh, sorted by
    |Y_cv| descending (best = most aligned with camera vertical first).

    Returns:
        List of up_cv (3,) in CV space, length 0–3.
    """
    if not mesh_dir.exists():
        return []

    obj_dirs = []
    for d in mesh_dir.iterdir():
        if d.is_dir():
            try:
                obj_dirs.append((int(d.name), d))
            except ValueError:
                continue
    obj_dirs.sort(key=lambda x: x[0])

    for obj_id, obj_dir in obj_dirs:
        transform_file = obj_dir / 'optimized_transform.pkl'
        if not transform_file.exists():
            transform_file = obj_dir / 'transforms.pkl'
        if not transform_file.exists():
            continue

        try:
            with open(transform_file, 'rb') as f:
                tf_data = pickle.load(f)
        except Exception:
            continue

        if 'l2c_transform' not in tf_data:
            continue

        l2c = to_numpy(tf_data['l2c_transform'])
        if l2c.ndim == 3:
            l2c = l2c[0]
        if l2c.shape == (3, 4):
            l2c = np.vstack([l2c, [0, 0, 0, 1]])

        is_optimized = (transform_file.name == 'optimized_transform.pkl')
        if not is_optimized:
            l2c = l2c.T

        if 'scale_xyz' in tf_data:
            scale_xyz = to_numpy(tf_data['scale_xyz']).flatten()
        else:
            scale_xyz = np.linalg.norm(l2c[:3, :3], axis=0)

        R = l2c[:3, :3] / scale_xyz

        candidates = []
        for axis_name, axis in [("X", [1, 0, 0]), ("Y", [0, 1, 0]), ("Z", [0, 0, 1])]:
            candidate_p3d = R @ np.array(axis, dtype=np.float64)
            candidate_p3d = candidate_p3d / np.linalg.norm(candidate_p3d)
            # P3D → CV: flip X, Y
            candidate_cv = np.array([-candidate_p3d[0], -candidate_p3d[1], candidate_p3d[2]])
            # Ensure points up: in CV, up direction has negative Y
            if candidate_cv[1] > 0:
                candidate_cv = -candidate_cv
            candidates.append((abs(candidate_cv[1]), axis_name, candidate_cv))

        candidates.sort(key=lambda x: x[0], reverse=True)
        ranked = [c[2] for c in candidates]
        names = [c[1] for c in candidates]
        print(f"  Mesh up candidates from obj {obj_id} (ranked): "
              + ", ".join(f"{name}(|Y|={y_abs:.3f})" for y_abs, name, _ in candidates))
        return ranked

    return []


def get_mesh_up_estimate(mesh_dir: Path) -> Optional[np.ndarray]:
    """Return best mesh up candidate (backward-compat wrapper)."""
    candidates = get_mesh_up_candidates(mesh_dir)
    return candidates[0] if candidates else None


def estimate_up_from_single_wall_and_mesh(
    wall_params_cv: np.ndarray,
    mesh_up_candidates_cv: List[np.ndarray],
    degenerate_threshold: float = 0.9,
) -> np.ndarray:
    """Estimate up by projecting mesh up candidates onto wall-perpendicular plane.

    Tries candidates in order (best-first by |Y_cv|). Skips any candidate
    whose projection onto the wall plane is degenerate (mesh up nearly
    parallel to wall normal). Falls back to the least-degenerate candidate
    if all are degenerate.

    Args:
        wall_params_cv: 6D wall params (only normal used)
        mesh_up_candidates_cv: ranked list of up candidates from get_mesh_up_candidates
        degenerate_threshold: |dot(mesh_up, wall_n)| above which a candidate
            is considered degenerate (default 0.9)

    Returns:
        up_cv (3,) refined up direction
    """
    wall_n = wall_params_cv[:3].copy()
    wall_n = wall_n / np.linalg.norm(wall_n)

    best_fallback = None
    best_fallback_dot = 1.0

    for i, mesh_up in enumerate(mesh_up_candidates_cv):
        dot_val = abs(np.dot(mesh_up, wall_n))
        if dot_val > degenerate_threshold:
            print(f"  Candidate {i}: |dot|={dot_val:.3f} >= {degenerate_threshold} (degenerate), skipping")
            if dot_val < best_fallback_dot:
                best_fallback_dot = dot_val
                best_fallback = mesh_up
            continue

        up = mesh_up - np.dot(mesh_up, wall_n) * wall_n
        up_norm = np.linalg.norm(up)
        if up_norm < 1e-6:
            continue
        up = up / up_norm
        if up[1] > 0:
            up = -up
        print(f"  Up from single wall + mesh candidate {i} (|dot|={dot_val:.3f}): {up}")
        return up

    # All candidates degenerate — use least-degenerate as last resort
    print(f"  Warning: all candidates degenerate, using least-degenerate (|dot|={best_fallback_dot:.3f})")
    up = best_fallback - np.dot(best_fallback, wall_n) * wall_n
    up_norm = np.linalg.norm(up)
    if up_norm < 1e-6:
        return mesh_up_candidates_cv[0]
    up = up / up_norm
    if up[1] > 0:
        up = -up
    return up


# =============================================================================
# Floor Offset
# =============================================================================

def get_floor_offset_from_meshes(
    mesh_dir: Path,
    up_cv: np.ndarray,
) -> Optional[np.ndarray]:
    """Find floor point from lowest mesh vertex along up direction.

    Args:
        mesh_dir: Path to mesh directory
        up_cv: (3,) up direction in CV space

    Returns:
        floor_point (3,) in CV space, or None
    """
    all_verts, obj_names = get_world_vertices(mesh_dir)
    if len(all_verts) == 0:
        return None

    # Height = projection onto up direction
    heights = all_verts @ up_cv
    lowest_idx = np.argmin(heights)
    floor_point = all_verts[lowest_idx]

    print(f"  Floor offset: lowest vertex at height {heights[lowest_idx]:.4f}")
    print(f"  Floor point: {floor_point}")
    return floor_point


# =============================================================================
# Wall Rectification
# =============================================================================

def _orient_wall_normal_cv(
    normal: np.ndarray,
    point_on_wall: np.ndarray,
    z_degenerate_threshold: float = 0.1,
    x_eps: float = 1e-6,
) -> np.ndarray:
    """Orient wall normal toward the camera/interior in OpenCV coordinates."""
    normal = normal / np.linalg.norm(normal)

    if abs(normal[2]) > z_degenerate_threshold:
        if normal[2] > 0:
            normal = -normal
        return normal

    if point_on_wall[0] > x_eps:
        if normal[0] > 0:
            normal = -normal
    elif point_on_wall[0] < -x_eps:
        if normal[0] < 0:
            normal = -normal
    elif normal[2] > 0:
        normal = -normal

    return normal


def rectify_wall_normals(
    wall_params_list_cv: List[np.ndarray],
    up_cv: np.ndarray,
) -> List[np.ndarray]:
    """Rectify wall normals to be exactly perpendicular to up.

    Removes the up component from each wall normal.

    Args:
        wall_params_list_cv: List of 6D wall params
        up_cv: (3,) up direction

    Returns:
        List of rectified 6D wall params
    """
    rectified = []
    for params in wall_params_list_cv:
        p = params.copy()
        n = p[:3].copy()
        n = n / np.linalg.norm(n)

        # Remove up component
        n_rect = n - np.dot(n, up_cv) * up_cv
        norm = np.linalg.norm(n_rect)
        if norm < 1e-6:
            # Wall normal is parallel to up (horizontal plane, not a wall)
            print(f"  Warning: wall normal parallel to up, skipping rectification")
            rectified.append(p)
            continue

        n_rect = n_rect / norm
        n_rect = _orient_wall_normal_cv(n_rect, p[3:])
        angle_change = np.degrees(np.arccos(np.clip(np.dot(n, n_rect), -1, 1)))
        print(f"  Rectified wall normal: {angle_change:.2f} deg change")

        p[:3] = n_rect
        rectified.append(p)

    return rectified


# =============================================================================
# Wall Mesh Re-generation
# =============================================================================

def rotating_calipers(convex_hull_points: np.ndarray):
    """Find minimum-area bounding rectangle of a 2D convex hull."""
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
        rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
        rotated = np.dot(convex_hull_points, rot)
        min_x, min_y = np.min(rotated, axis=0)
        max_x, max_y = np.max(rotated, axis=0)
        area = (max_x - min_x) * (max_y - min_y)
        if area < min_area:
            min_area = area
            rotation_angle = angle
            best_rectangle = np.array([
                [max_x, max_y], [min_x, max_y],
                [min_x, min_y], [max_x, min_y]])

    cos_a, sin_a = math.cos(-rotation_angle), math.sin(-rotation_angle)
    inv_rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    return min_area, np.dot(best_rectangle, inv_rot), rotation_angle


def create_wall_mesh(
    wall_params_cv: np.ndarray,
    extent_points_cv: np.ndarray,
    extrude_distance: float = 0.5,
) -> Optional[trimesh.Trimesh]:
    """Create thick wall box mesh from plane params and extent points."""
    normal = wall_params_cv[:3].copy()
    normal = normal / np.linalg.norm(normal)
    centroid = wall_params_cv[3:].copy()

    dists = np.dot(extent_points_cv - centroid, normal)
    projected = extent_points_cv - np.outer(dists, normal)

    if abs(normal[0]) < 0.9:
        ref = np.array([1.0, 0.0, 0.0])
    else:
        ref = np.array([0.0, 1.0, 0.0])
    x_axis = np.cross(normal, ref)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(normal, x_axis)
    y_axis /= np.linalg.norm(y_axis)

    rel = projected - centroid
    pts_2d = np.column_stack([rel @ x_axis, rel @ y_axis])

    if len(pts_2d) < 3:
        return None

    hull = ConvexHull(pts_2d)
    _, rect_2d, _ = rotating_calipers(pts_2d[hull.vertices])
    if rect_2d is None:
        return None

    corners_3d = centroid + rect_2d[:, 0:1] * x_axis + rect_2d[:, 1:2] * y_axis
    back_corners = corners_3d + (-normal) * extrude_distance
    vertices = np.vstack([corners_3d, back_corners])

    faces = [
        [0, 1, 2], [0, 2, 3],
        [4, 6, 5], [4, 7, 6],
        [0, 4, 5], [0, 5, 1],
        [1, 5, 6], [1, 6, 2],
        [2, 6, 7], [2, 7, 3],
        [3, 7, 4], [3, 4, 0],
    ]
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=True)


# =============================================================================
# Debug Visualization
# =============================================================================



# =============================================================================
# Main Integration
# =============================================================================



# =============================================================================
# Main Entry Point
# =============================================================================



