"""
Wall-hanging utilities — compute anchor points for connect constraints.

Objects listed in fixed_on_wall.txt are hung on nearby walls using MuJoCo
connect (ball-joint) equality constraints. Supports 1-pin (pendulum) and
2-pin (picture-frame) modes.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import json
import numpy as np
import trimesh

from sim_data.mesh_loader import LoadedMesh


@dataclass
class WallHangSpec:
    """Specification for a single wall-hung object."""
    mesh_name: str
    mesh_id: int
    num_pins: int  # 1 or 2


@dataclass
class WallHangConstraint:
    """A single connect constraint to add to the MuJoCo model."""
    mesh_name: str
    wall_body_name: str
    anchor_body1: np.ndarray  # anchor in object body frame (3,)
    anchor_body2: np.ndarray  # anchor in wall body frame (3,)
    pin_index: int = 0  # 0 for single-pin, 0/1 for two-pin
    com: Optional[np.ndarray] = None  # object center of mass (debug)
    wall_distance: float = 0.0  # distance from CoM to nearest wall (debug)


def load_wall_hang_file(
    wall_hang_path: Path,
) -> Dict[int, int]:
    """Read fixed_on_wall.txt → {mesh_index: num_pins}.

    Format: one entry per line. ``<index>`` or ``<index> <num_pins>``.
    Default num_pins = 1.
    """
    if not wall_hang_path.exists():
        return {}

    specs: Dict[int, int] = {}
    with open(wall_hang_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            try:
                idx = int(parts[0])
                num_pins = int(parts[1]) if len(parts) > 1 else 1
                if num_pins not in (1, 2):
                    print(f"  Warning: invalid num_pins={num_pins} for index {idx}, defaulting to 1")
                    num_pins = 1
                specs[idx] = num_pins
            except ValueError:
                print(f"  Warning: could not parse wall-hang line: '{line}'")
    return specs


def map_indices_to_mesh_names(
    index_to_pins: Dict[int, int],
    loaded_meshes: List[LoadedMesh],
    nvs_mode: bool = True,
) -> List[WallHangSpec]:
    """Map mesh indices (from fixed_on_wall.txt) to loaded mesh names.

    `fixed_on_wall.txt` uses GT-style 0-based object indices. Folder-id
    layout depends on the experiment:
    - SimuScene output (NVS mode): final/{i}/ is 1-indexed → folder_id = idx + 1.
    - External baselines like gen3dsr / 3dregen: final/{i}/ keeps the GT
      0-indexed convention → folder_id = idx (no offset).

    `nvs_mode` MUST match the experiment whose meshes are in
    `loaded_meshes`. Caller (scene_loader) detects this from the experiment
    output dir path; mirrors `_exp_subdir_is_zero_indexed` in
    `eval_physics_plausibility.py`.
    """
    id_to_mesh: Dict[int, LoadedMesh] = {m.mesh_id: m for m in loaded_meshes}
    specs = []
    offset = 1 if nvs_mode else 0

    for idx, num_pins in index_to_pins.items():
        target_id = idx + offset
        mesh = id_to_mesh.get(target_id)
        if mesh is None:
            print(
                f"  Warning: wall-hang index {idx} not found in loaded meshes "
                f"(looked up id {target_id}, nvs_mode={nvs_mode})"
            )
            continue
        specs.append(WallHangSpec(mesh_name=mesh.name, mesh_id=mesh.mesh_id, num_pins=num_pins))

    return specs


def compute_wall_hang_constraints(
    specs: List[WallHangSpec],
    meshes: List[LoadedMesh],
    wall_meshes: List[trimesh.Trimesh],
    gravity_direction: np.ndarray,
    verbose: bool = True,
) -> List[WallHangConstraint]:
    """Compute connect-constraint anchors for wall-hung objects.

    For each spec:
      1. Load object mesh vertices (already in P3D world space).
      2. Find nearest wall by CoM distance.
      3. Compute anchor point(s) on the object (top vertex / top-left + top-right).
      4. Project anchors onto wall surface.

    Returns a list of WallHangConstraint (one per pin).
    """
    if not wall_meshes:
        if specs:
            print("  Warning: wall-hang specs present but no wall meshes loaded — skipping")
        return []

    name_to_mesh = {m.name: m for m in meshes}
    anti_gravity = -gravity_direction / np.linalg.norm(gravity_direction)
    constraints = []

    for spec in specs:
        mesh = name_to_mesh.get(spec.mesh_name)
        if mesh is None:
            print(f"  Warning: mesh '{spec.mesh_name}' not found — skipping wall-hang")
            continue

        # Load mesh vertices (world space)
        try:
            tm = trimesh.load(str(mesh.glb_path), force="mesh")
        except Exception as e:
            print(f"  Warning: could not load mesh {mesh.glb_path}: {e}")
            continue
        vertices = np.array(tm.vertices, dtype=np.float64)

        # Find nearest wall
        wall_idx, wall_point = _find_nearest_wall(mesh.center_of_mass, wall_meshes)
        wall_body_name = f"wall_{wall_idx}"
        wall_mesh = wall_meshes[wall_idx]

        # Distance from CoM to wall
        _, dists, _ = trimesh.proximity.closest_point(wall_mesh, [mesh.center_of_mass])
        wall_dist = float(dists[0])

        if verbose:
            print(f"  Wall-hang: {spec.mesh_name} → {wall_body_name} ({spec.num_pins} pin(s)), "
                  f"wall_dist={wall_dist:.4f}m")
            print(f"    CoM: [{mesh.center_of_mass[0]:.4f}, {mesh.center_of_mass[1]:.4f}, {mesh.center_of_mass[2]:.4f}]")
            print(f"    anti_gravity: [{anti_gravity[0]:.4f}, {anti_gravity[1]:.4f}, {anti_gravity[2]:.4f}]")

        # Compute anchor(s) on object
        if spec.num_pins == 1:
            anchors = [_find_top_vertex(vertices, anti_gravity, wall_mesh)]
        else:
            anchors = _find_top_two_vertices(vertices, anti_gravity, wall_mesh, mesh.center_of_mass)

        # Project each anchor onto wall surface → anchor_body2
        for i, anchor_obj in enumerate(anchors):
            anchor_wall = _project_onto_wall(anchor_obj, wall_mesh)
            if verbose:
                print(f"    pin[{i}] obj: [{anchor_obj[0]:.4f}, {anchor_obj[1]:.4f}, {anchor_obj[2]:.4f}]")
                print(f"    pin[{i}] wall: [{anchor_wall[0]:.4f}, {anchor_wall[1]:.4f}, {anchor_wall[2]:.4f}]")
            constraints.append(WallHangConstraint(
                mesh_name=spec.mesh_name,
                wall_body_name=wall_body_name,
                anchor_body1=anchor_obj,
                anchor_body2=anchor_wall,
                pin_index=i,
                com=mesh.center_of_mass.copy(),
                wall_distance=wall_dist,
            ))

    return constraints


def _find_nearest_wall(
    com: np.ndarray,
    wall_meshes: List[trimesh.Trimesh],
) -> Tuple[int, np.ndarray]:
    """Find wall mesh closest to the object center-of-mass."""
    best_idx = 0
    best_dist = float("inf")
    best_point = com.copy()

    for i, wm in enumerate(wall_meshes):
        closest_pts, distances, _ = trimesh.proximity.closest_point(wm, [com])
        d = float(distances[0])
        if d < best_dist:
            best_dist = d
            best_idx = i
            best_point = closest_pts[0]

    return best_idx, best_point


def _select_top_wall_region(
    vertices: np.ndarray,
    anti_gravity: np.ndarray,
    wall_mesh: trimesh.Trimesh,
    top_percentile: float = 80,
) -> Tuple[np.ndarray, np.ndarray]:
    """Select vertices that are both near the top AND close to the wall.

    Strategy: top percentile by height, then among those pick the wall-nearest
    half. This ensures pins are on the wall-facing back of the object, not
    the camera-facing front.

    Returns:
        (candidate_vertices, wall_distances) — filtered subset
    """
    projections = vertices @ anti_gravity
    height_threshold = np.percentile(projections, top_percentile)
    top_mask = projections >= height_threshold
    top_verts = vertices[top_mask]

    if len(top_verts) < 2:
        return top_verts, np.zeros(len(top_verts))

    # Compute wall distance for top vertices
    _, dists, _ = trimesh.proximity.closest_point(wall_mesh, top_verts)
    dists = np.array(dists, dtype=np.float64)

    # Keep wall-nearest half of top region
    dist_median = np.median(dists)
    wall_near_mask = dists <= dist_median
    if wall_near_mask.sum() < 1:
        wall_near_mask = np.ones(len(top_verts), dtype=bool)

    return top_verts[wall_near_mask], dists[wall_near_mask]


def _find_top_vertex(
    vertices: np.ndarray,
    anti_gravity: np.ndarray,
    wall_mesh: trimesh.Trimesh,
) -> np.ndarray:
    """Find the highest, most centered, wall-proximal vertex for 1-pin mode.

    Among top + wall-near candidates, scores by:
      - height (want high)
      - lateral centrality (want centered — avoid asymmetric hang)
    """
    candidates, dists = _select_top_wall_region(vertices, anti_gravity, wall_mesh)

    if len(candidates) == 0:
        projections = vertices @ anti_gravity
        return vertices[np.argmax(projections)].copy()

    if len(candidates) == 1:
        return candidates[0].copy()

    # Compute wall normal for lateral direction
    com = candidates.mean(axis=0)
    wall_normal = _estimate_wall_normal(wall_mesh, com)
    lateral = np.cross(anti_gravity, wall_normal)
    lat_norm = np.linalg.norm(lateral)
    if lat_norm < 1e-6:
        perp = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(anti_gravity, perp)) > 0.9:
            perp = np.array([0.0, 1.0, 0.0])
        lateral = np.cross(anti_gravity, perp)
        lat_norm = np.linalg.norm(lateral)
    lateral = lateral / lat_norm

    # Score: height (normalized) + center penalty (normalized)
    heights = candidates @ anti_gravity
    h_min, h_max = heights.min(), heights.max()
    h_range = h_max - h_min if h_max > h_min else 1.0
    height_score = (heights - h_min) / h_range  # 0..1, higher = better

    lat_proj = candidates @ lateral
    lat_center = (lat_proj.min() + lat_proj.max()) / 2.0
    lat_range = (lat_proj.max() - lat_proj.min()) if (lat_proj.max() > lat_proj.min()) else 1.0
    center_score = 1.0 - np.abs(lat_proj - lat_center) / (lat_range / 2.0 + 1e-8)  # 0..1, centered = better
    center_score = np.clip(center_score, 0, 1)

    combined = height_score * 0.5 + center_score * 0.5
    best_idx = np.argmax(combined)
    return candidates[best_idx].copy()


def _find_top_two_vertices(
    vertices: np.ndarray,
    anti_gravity: np.ndarray,
    wall_mesh: trimesh.Trimesh,
    com: np.ndarray,
) -> List[np.ndarray]:
    """Find two anchor points at the top-left and top-right of the object.

    1. Select top region that is also wall-proximal (back face).
    2. Compute lateral direction (wall-parallel, gravity-perpendicular).
    3. Pick the two vertices with max/min lateral projection.
    """
    candidates, _ = _select_top_wall_region(vertices, anti_gravity, wall_mesh)

    if len(candidates) < 2:
        top_v = _find_top_vertex(vertices, anti_gravity, wall_mesh)
        return [top_v, top_v]

    # Compute wall normal (approximate from closest face)
    wall_normal = _estimate_wall_normal(wall_mesh, com)

    # Lateral = cross(anti_gravity, wall_normal), normalized
    lateral = np.cross(anti_gravity, wall_normal)
    lat_norm = np.linalg.norm(lateral)
    if lat_norm < 1e-6:
        # anti_gravity parallel to wall normal — pick arbitrary perpendicular
        perp = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(anti_gravity, perp)) > 0.9:
            perp = np.array([0.0, 1.0, 0.0])
        lateral = np.cross(anti_gravity, perp)
        lat_norm = np.linalg.norm(lateral)
    lateral = lateral / lat_norm

    # Project candidates onto lateral axis
    lat_proj = candidates @ lateral
    left_idx = np.argmin(lat_proj)
    right_idx = np.argmax(lat_proj)

    return [candidates[left_idx].copy(), candidates[right_idx].copy()]


def _estimate_wall_normal(
    wall_mesh: trimesh.Trimesh,
    point: np.ndarray,
) -> np.ndarray:
    """Estimate outward normal of the wall at the closest face to a point."""
    _, _, face_idx = trimesh.proximity.closest_point(wall_mesh, [point])
    face_normal = wall_mesh.face_normals[face_idx[0]]
    # Ensure normal points toward the object (away from wall interior)
    to_point = point - wall_mesh.vertices[wall_mesh.faces[face_idx[0]][0]]
    if np.dot(face_normal, to_point) < 0:
        face_normal = -face_normal
    return face_normal / np.linalg.norm(face_normal)


def _project_onto_wall(
    point: np.ndarray,
    wall_mesh: trimesh.Trimesh,
) -> np.ndarray:
    """Project a point onto the wall surface (closest point on mesh)."""
    closest_pts, _, _ = trimesh.proximity.closest_point(wall_mesh, [point])
    return closest_pts[0].copy()


def save_wall_hang_debug(
    constraints: List[WallHangConstraint],
    output_dir: Path,
    scene_id: str = "",
):
    """Save wall-hang constraint info to JSON for debugging/visualization."""
    if not constraints:
        return

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = {"objects": {}}
    for c in constraints:
        if c.mesh_name not in data["objects"]:
            data["objects"][c.mesh_name] = {
                "wall_body_name": c.wall_body_name,
                "wall_distance": c.wall_distance,
                "com": c.com.tolist() if c.com is not None else None,
                "pins": [],
            }
        data["objects"][c.mesh_name]["pins"].append({
            "index": c.pin_index,
            "anchor_object": c.anchor_body1.tolist(),
            "anchor_wall": c.anchor_body2.tolist(),
        })

    filename = f"{scene_id}_wall_hang_debug.json" if scene_id else "wall_hang_debug.json"
    path = output_dir / filename
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"  Saved wall-hang debug info: {path}")
