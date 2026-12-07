"""Bbox-level scene metrics used by eval_physics_plausibility.py (``col_sup_bbox``).

Provides the three helpers used by the physics eval:
  load_meshes_from_dir, eval_collision (COL), eval_support (SUP).
"""

from pathlib import Path
from typing import Optional

import numpy as np
import trimesh


# ---------------------------------------------------------------------------
# Mesh Loading
# ---------------------------------------------------------------------------

def load_meshes_from_dir(mesh_dir: Path) -> dict[str, trimesh.Trimesh]:
    """Load all .glb files from a directory as trimesh objects (already in world space)."""
    meshes = {}
    glb_files = sorted(mesh_dir.glob("*.glb"), key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem)
    for glb_path in glb_files:
        try:
            scene_or_mesh = trimesh.load(str(glb_path), force="mesh")
            if isinstance(scene_or_mesh, trimesh.Scene):
                mesh = trimesh.util.concatenate(list(scene_or_mesh.geometry.values()))
            else:
                mesh = scene_or_mesh
            meshes[glb_path.stem] = mesh
        except Exception as e:
            print(f"  [WARN] Failed to load {glb_path.name}: {e}")
    return meshes


# ---------------------------------------------------------------------------
# COL: Collision Metric
# ---------------------------------------------------------------------------

def eval_collision(meshes: dict[str, trimesh.Trimesh],
                   move_amount: float = 0.005,
                   use_convex: bool = True) -> dict:
    """
    Check pairwise mesh collisions with double-check for surface-touching.

    Args:
        meshes: dict of mesh_id -> trimesh.Trimesh
        move_amount: nudge distance for double-check
        use_convex: if True, use convex hulls for faster collision (recommended for high-poly)

    Returns dict with collision_rate, num_objects, num_in_collision, pairs.
    """
    obj_ids = list(meshes.keys())
    n = len(obj_ids)

    # Pre-compute convex hulls for speed
    if use_convex:
        col_meshes = {}
        for oid in obj_ids:
            try:
                col_meshes[oid] = meshes[oid].convex_hull
            except Exception:
                col_meshes[oid] = meshes[oid]
    else:
        col_meshes = meshes

    collision_state = {oid: {"in_collision": False, "colliding_with": []} for oid in obj_ids}
    collision_pairs = []

    for i in range(n):
        manager = trimesh.collision.CollisionManager()
        manager.add_object(obj_ids[i], col_meshes[obj_ids[i]])

        for j in range(i + 1, n):
            t_other = col_meshes[obj_ids[j]]
            in_col, contact_data = manager.in_collision_single(t_other, return_data=True)

            if in_col:
                # Double-check: nudge away from contact center
                contact_pts = np.asarray([c.point for c in contact_data])
                if len(contact_pts) == 0:
                    continue
                move_dir = t_other.centroid - np.mean(contact_pts, axis=0)
                norm = np.linalg.norm(move_dir)
                if norm > 1e-12:
                    move_dir /= norm
                else:
                    move_dir = np.array([0, 0, 1.0])

                moved = t_other.copy()
                moved.apply_translation(move_dir * move_amount)
                still_col = manager.in_collision_single(moved)

                if still_col:
                    collision_state[obj_ids[i]]["in_collision"] = True
                    collision_state[obj_ids[i]]["colliding_with"].append(obj_ids[j])
                    collision_state[obj_ids[j]]["in_collision"] = True
                    collision_state[obj_ids[j]]["colliding_with"].append(obj_ids[i])
                    collision_pairs.append([obj_ids[i], obj_ids[j]])

        manager.remove_object(obj_ids[i])

    num_in_col = sum(1 for v in collision_state.values() if v["in_collision"])
    rate = num_in_col / n if n > 0 else 0.0

    return {
        "collision_rate": round(rate, 4),
        "num_objects": n,
        "num_in_collision": num_in_col,
        "pairs": collision_pairs,
        "per_object": collision_state,
    }


# ---------------------------------------------------------------------------
# SUP: Support Metric
# ---------------------------------------------------------------------------

def eval_support(meshes: dict[str, trimesh.Trimesh],
                 gap_threshold: float = 0.05,
                 xy_overlap_threshold: float = 0.01) -> dict:
    """
    Check if each object is physically supported using bounding-box analysis.
    An object is supported if:
      1. Its bottom Z is near the global floor level (ground-supported), OR
      2. Its bottom Z is near the top Z of another object that overlaps in XY (object-supported)

    Fast O(n^2) bbox comparison — no ray-casting.
    """
    obj_ids = list(meshes.keys())
    n = len(obj_ids)
    if n == 0:
        return {"support_rate": 0.0, "num_objects": 0, "num_supported": 0, "per_object": {}}

    # Precompute bounding boxes
    bounds = {}  # {id: (min_xyz, max_xyz)}
    for oid in obj_ids:
        m = meshes[oid]
        if m.vertices.shape[0] == 0:
            continue
        bounds[oid] = (m.bounds[0].copy(), m.bounds[1].copy())

    # Global floor Z = minimum Z across all objects
    floor_z = min(b[0][2] for b in bounds.values())

    evaluations = {}

    for obj_id in obj_ids:
        if obj_id not in bounds:
            evaluations[obj_id] = {"supported": False, "min_distance": -1, "support_by": "none"}
            continue

        obj_min, obj_max = bounds[obj_id]
        obj_bottom_z = obj_min[2]

        # Check 1: ground support (bottom Z near floor)
        floor_gap = abs(obj_bottom_z - floor_z)
        if floor_gap <= gap_threshold:
            evaluations[obj_id] = {
                "supported": True,
                "min_distance": round(floor_gap, 6),
                "support_by": "floor",
            }
            continue

        # Check 2: object-on-object support
        # An object is supported by another if:
        #   - They overlap in XY (bounding boxes)
        #   - Object's bottom Z is near other's top Z (sitting on top), OR
        #   - Object's bottom Z is within other's Z range (partially inside, e.g. items on a desk)
        best_gap = float("inf")
        best_supporter = None

        for other_id in obj_ids:
            if other_id == obj_id or other_id not in bounds:
                continue
            other_min, other_max = bounds[other_id]

            # Check XY overlap first (fast reject)
            overlap_min_x = max(obj_min[0], other_min[0])
            overlap_max_x = min(obj_max[0], other_max[0])
            overlap_min_y = max(obj_min[1], other_min[1])
            overlap_max_y = min(obj_max[1], other_max[1])

            if overlap_max_x - overlap_min_x <= xy_overlap_threshold or \
               overlap_max_y - overlap_min_y <= xy_overlap_threshold:
                continue

            # Case A: bottom Z near other's top Z (on top)
            z_gap_top = abs(obj_bottom_z - other_max[2])
            # Case B: bottom Z within other's Z range (inside, e.g. monitor on desk surface)
            z_within = other_min[2] <= obj_bottom_z <= other_max[2]
            # Case C: bottom Z slightly above other's top (small gap)
            z_gap_above = obj_bottom_z - other_max[2]

            if z_within:
                gap = 0.0  # perfectly supported (within the other object)
            elif 0 <= z_gap_above <= gap_threshold:
                gap = z_gap_above
            elif z_gap_top <= gap_threshold:
                gap = z_gap_top
            else:
                continue

            if gap < best_gap:
                best_gap = gap
                best_supporter = other_id

        if best_supporter is not None:
            evaluations[obj_id] = {
                "supported": True,
                "min_distance": round(best_gap, 6),
                "support_by": f"object_{best_supporter}",
            }
        else:
            # Not supported — floating
            evaluations[obj_id] = {
                "supported": False,
                "min_distance": round(floor_gap, 6),
                "support_by": "none",
            }

    num_supported = sum(1 for v in evaluations.values() if v["supported"])

    return {
        "support_rate": round(num_supported / n, 4) if n > 0 else 0.0,
        "num_objects": n,
        "num_supported": num_supported,
        "per_object": evaluations,
    }


# ---------------------------------------------------------------------------
# OOR: Object-Object Relationship (image-conditioned, VLM-based)
# ---------------------------------------------------------------------------
