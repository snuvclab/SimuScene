"""
Step 26: Unified Floor + Wall Plane Extraction.

Single-invocation pipeline step that:
  1. Runs SAM3 floor segmentation → RANSAC plane fit
  2. Runs SAM3 wall segmentation → RANSAC plane fit + clustering
  3. Applies Manhattan constraint between floor & wall normals
  4. Saves floor/wall params + wall meshes

Floor plane, wall planes and Manhattan rectification run in one invocation.
Force-overwrites existing plane outputs to avoid stale data.

Conda env: simuscene-seg (needs SAM3, torch, cv2, sklearn)

Usage:
    python -m simuscene.preprocess.s26_planes \
        --scene_dir /path/to/scenes \
        --n_gpu 8 --cur_idx 0 \
        --debug

    # With mesh-based up estimation fallback:
    python -m simuscene.preprocess.s26_planes \
        --scene_dir /path/to/scenes \
        --mesh_dir "<stage_dir>/post_mesh_fitting/<exp>/final" \
        --n_gpu 8 --cur_idx 0
"""

import argparse
import json
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import trimesh
from PIL import Image
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Path setup – import reusable functions from sibling scripts
# ---------------------------------------------------------------------------
from simuscene.preprocess._common import get_scene_dirs
from simuscene.preprocess import planes_floor as _floor_mod
from simuscene.preprocess import planes_wall as _wall_mod

# SAM3 floor detection & RANSAC fitting
load_sam3_model = _floor_mod.load_sam3_model
run_sam3_floor_query = _floor_mod.run_sam3_floor_query
get_floor_plane_from_mask = _floor_mod.get_floor_plane_from_mask
convert_cv_to_p3d = _floor_mod.convert_cv_to_p3d
convert_p3d_to_cv = _floor_mod.convert_p3d_to_cv
create_plane_grid_points = _floor_mod.create_plane_grid_points

# SAM3 wall detection & RANSAC fitting
run_sam3_wall_query = _wall_mod.run_sam3_wall_query
get_wall_plane_from_mask = _wall_mod.get_wall_plane_from_mask
cluster_normals = _wall_mod.cluster_normals
cluster_normals_enhanced = _wall_mod.cluster_normals_enhanced
check_orthogonal_pairs = _wall_mod.check_orthogonal_pairs
load_image_and_depth = _wall_mod.load_image_and_depth
load_original_image_and_depth = _wall_mod.load_original_image_and_depth
load_clean_image_and_depth = _wall_mod.load_clean_image_and_depth
backproject_mask_to_3d = _wall_mod.backproject_mask_to_3d
filter_points_by_plane_distance = _wall_mod.filter_points_by_plane_distance
create_wall_mesh_from_extent = _wall_mod.create_wall_mesh

# Manhattan rectification from the unified script
from simuscene.preprocess.planes_manhattan import (
    estimate_up_from_walls,
    estimate_up_from_single_wall_and_mesh,
    get_mesh_up_estimate,
    get_floor_offset_from_meshes,
    rectify_wall_normals,
)


# =============================================================================
# Cleanup: remove stale outputs before writing new ones
# =============================================================================

STALE_FILES = [
    "floor_plane_params_cv.npy",
    "wall_plane_params_cv.npy",
    "floor_debug.json",
    "walls_debug.json",
    "planes_debug.json",
    "no_floor.txt",
    "no_walls.txt",
    "floor_mask.png",
    "floor_plane_grid_p3d.ply",
    "floor_normal_p3d.ply",
    "floor_inlier_points_p3d.ply",
    "floor_all_points_p3d.ply",
]

STALE_GLOBS = ["wall_mask_*.png", "wall_*.glb", "wall_*_p3d.ply"]


def clean_output_dir(output_dir: Path):
    """Remove all known plane output files to avoid stale data."""
    for fname in STALE_FILES:
        f = output_dir / fname
        if f.exists():
            f.unlink()
    for pattern in STALE_GLOBS:
        for f in output_dir.glob(pattern):
            f.unlink()


# =============================================================================
# Core: Extract floor plane via SAM3
# =============================================================================

def extract_floor_sam3(
    scene_dir: Path,
    sam3_model,
    sam3_transform,
    sam3_postprocessor,
    min_floor_coverage: float = 0.05,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """Run SAM3 floor detection + RANSAC fit.

    Returns:
        (floor_params_cv, floor_mask, inlier_pts_cv, all_pts_cv)
        All None if floor not detected.
    """
    # Use input image (with objects visible — floor is between objects)
    input_path = scene_dir / "images" / "0" / "input.png"
    if not input_path.exists():
        input_path = scene_dir / "images" / "0" / "input.jpg"
    if not input_path.exists():
        return None, None, None, None

    pil_image = Image.open(input_path).convert("RGB")

    floor_mask, coverage = run_sam3_floor_query(
        sam3_model, sam3_transform, sam3_postprocessor, pil_image
    )
    print(f"  Floor: coverage={coverage:.1%}")

    if floor_mask is None or coverage < min_floor_coverage:
        print(f"  Floor: not enough coverage (min={min_floor_coverage:.0%})")
        return None, None, None, None

    # Load depth
    depth_path = scene_dir / "depths" / "0" / "depth.npz"
    if not depth_path.exists():
        print("  Floor: depth not found")
        return None, None, None, None

    depth_data = np.load(depth_path)
    depth = depth_data["depth"]
    K_norm = depth_data["intrinsics"]
    H, W = depth.shape
    K = K_norm.copy()
    K[0, 0] *= W; K[1, 1] *= H; K[0, 2] *= W; K[1, 2] *= H

    try:
        floor_params_cv, inlier_pts, all_pts = get_floor_plane_from_mask(
            floor_mask, depth, K, min_floor_coverage=min_floor_coverage,
        )
        print(f"  Floor: normal={floor_params_cv[:3]}, point={floor_params_cv[3:]}")
        return floor_params_cv, floor_mask, inlier_pts, all_pts
    except Exception as e:
        print(f"  Floor: RANSAC failed: {e}")
        return None, None, None, None


# =============================================================================
# Core: Extract wall planes via SAM3
# =============================================================================

def extract_walls_sam3(
    scene_dir: Path,
    sam3_model,
    sam3_transform,
    sam3_postprocessor,
    min_wall_coverage: float = 0.02,
    max_walls: int = 4,
    use_two_image_mode: bool = True,
    extrude_distance: float = 0.5,
    plane_distance_threshold: float = 0.15,
) -> Tuple[Optional[List[np.ndarray]], List[np.ndarray], List[np.ndarray]]:
    """Run SAM3 wall detection + RANSAC fit + clustering.

    Returns:
        (wall_params_list_cv, wall_masks, wall_extent_pts_list_cv)
        None for first element if no walls detected.
    """
    # Load images
    clean_image, clean_depth, clean_K = None, None, None
    if use_two_image_mode:
        pil_image, depth, K = load_original_image_and_depth(scene_dir)
        if pil_image is not None:
            clean_image, clean_depth, clean_K = load_clean_image_and_depth(scene_dir)
        else:
            pil_image, depth, K = load_image_and_depth(
                scene_dir, use_gemini_empty=True, fallback_to_input=True)
    else:
        pil_image, depth, K = load_image_and_depth(
            scene_dir, use_gemini_empty=True, fallback_to_input=True)

    if pil_image is None or depth is None or K is None:
        return None, [], []

    # SAM3 wall detection
    wall_masks_raw, wall_scores = run_sam3_wall_query(
        sam3_model, sam3_transform, sam3_postprocessor, pil_image
    )
    print(f"  Walls: {len(wall_masks_raw)} mask(s) detected")

    # Clean image wall masks for extent (two-image mode)
    clean_wall_masks = []
    if clean_image is not None:
        clean_wall_masks, _ = run_sam3_wall_query(
            sam3_model, sam3_transform, sam3_postprocessor, clean_image
        )

    if len(wall_masks_raw) == 0:
        return None, [], []

    # Fit planes for each wall mask
    successful = []
    for i, (mask, score) in enumerate(zip(wall_masks_raw, wall_scores)):
        total_px = mask.shape[0] * mask.shape[1]
        cov = mask.sum() / total_px
        if cov < min_wall_coverage:
            continue

        try:
            params_cv, inlier_pts, all_pts = get_wall_plane_from_mask(
                mask, depth, K, min_wall_coverage=min_wall_coverage)

            # Two-image mode: extend from clean image
            extent_pts = inlier_pts
            if clean_image is not None and clean_depth is not None and clean_K is not None:
                clean_pts_list = []
                for cm in clean_wall_masks:
                    pts = backproject_mask_to_3d(cm, clean_depth, clean_K)
                    if len(pts) > 0:
                        clean_pts_list.append(pts)
                if clean_pts_list:
                    all_clean = np.vstack(clean_pts_list)
                    filt = filter_points_by_plane_distance(
                        all_clean, params_cv, threshold=plane_distance_threshold)
                    if len(filt) >= 10:
                        extent_pts = np.vstack([inlier_pts, filt])

            successful.append({
                "params_cv": params_cv,
                "inlier_pts_cv": inlier_pts,
                "extent_pts_cv": extent_pts,
                "coverage": cov,
                "score": score,
                "mask": mask,
            })
        except Exception as e:
            print(f"  Wall {i}: RANSAC failed: {e}")

    if not successful:
        return None, [], []

    # Cluster by normal
    normals = np.array([w["params_cv"][:3] for w in successful])
    labels = cluster_normals(normals, eps=0.3)
    check_orthogonal_pairs(normals, labels)

    # Merge same-cluster walls (keep highest score)
    merged = []
    for label in np.unique(labels):
        idxs = np.where(labels == label)[0]
        scores = [float(successful[i]["score"]) for i in idxs]
        best = idxs[np.argmax(scores)]
        merged.append(successful[best])

    merged = sorted(merged, key=lambda x: float(x["coverage"]), reverse=True)[:max_walls]

    wall_params_list = [w["params_cv"] for w in merged]
    wall_masks_out = [w["mask"] for w in merged]
    wall_extent_pts = [w["extent_pts_cv"] for w in merged]

    for i, w in enumerate(merged):
        print(f"  Wall {i}: normal={w['params_cv'][:3]}, cov={w['coverage']:.1%}")

    return wall_params_list, wall_masks_out, wall_extent_pts


# =============================================================================
# Manhattan Rectification
# =============================================================================

def apply_manhattan_constraint(
    floor_params_cv: Optional[np.ndarray],
    wall_params_list_cv: Optional[List[np.ndarray]],
    mesh_dir: Optional[Path],
) -> Tuple[Optional[np.ndarray], Optional[List[np.ndarray]], np.ndarray, str]:
    """Apply Manhattan constraint between floor and wall planes.

    Cases:
      A. Floor + walls: use floor normal as up, rectify walls to be ⊥ up
      B. Walls only (2+): cross product of orthogonal pair → up
      C. Walls only (1): project mesh-based up onto wall-⊥ plane
      D. Floor only: use floor normal directly
      E. Neither: mesh-based fallback for up direction

    Returns:
        (floor_params_cv, wall_params_list_cv, up_cv, up_source)
    """
    has_floor = floor_params_cv is not None
    n_walls = len(wall_params_list_cv) if wall_params_list_cv else 0

    up_cv = None
    up_source = "none"

    # --- Determine up direction ---

    if has_floor and n_walls >= 2:
        # Case A1: Floor + 2+ walls → cross product from walls (more robust),
        # but validate against floor. If they disagree badly, trust floor.
        wall_up = estimate_up_from_walls(wall_params_list_cv)
        floor_up = -floor_params_cv[:3] / np.linalg.norm(floor_params_cv[:3])
        if wall_up is not None:
            agreement = np.dot(wall_up, floor_up)
            if agreement > 0.7:
                # Good agreement: use wall-derived up (more geometrically constrained)
                up_cv = wall_up
                up_source = f"wall_cross+floor_validated ({n_walls} walls, agree={agreement:.2f})"
            else:
                # Disagree: trust floor (depth-based RANSAC usually reliable)
                up_cv = floor_up
                up_source = f"floor_override (wall disagree={agreement:.2f})"
        else:
            up_cv = floor_up
            up_source = "floor (no orthogonal wall pair)"

    elif has_floor and n_walls == 1:
        # Case A2: Floor + 1 wall → use floor normal as up, wall will be rectified
        up_cv = -floor_params_cv[:3] / np.linalg.norm(floor_params_cv[:3])
        up_source = "floor (1 wall will be rectified)"

    elif has_floor and n_walls == 0:
        # Case D: Floor only
        up_cv = -floor_params_cv[:3] / np.linalg.norm(floor_params_cv[:3])
        up_source = "floor_only"

    elif not has_floor and n_walls >= 2:
        # Case B: Walls only, 2+ → cross product
        up_cv = estimate_up_from_walls(wall_params_list_cv)
        if up_cv is not None:
            up_source = f"wall_cross ({n_walls} walls, no floor)"
        else:
            # No orthogonal pair → try mesh fallback
            if mesh_dir is not None:
                mesh_up = get_mesh_up_estimate(mesh_dir)
                if mesh_up is not None:
                    up_cv = mesh_up
                    up_source = "mesh_fallback (walls not orthogonal)"

    elif not has_floor and n_walls == 1:
        # Case C: 1 wall only → project mesh up onto wall-⊥ plane
        if mesh_dir is not None:
            mesh_up = get_mesh_up_estimate(mesh_dir)
            if mesh_up is not None:
                up_cv = estimate_up_from_single_wall_and_mesh(
                    wall_params_list_cv[0], mesh_up)
                up_source = "wall_project (1 wall + mesh, no floor)"

    # Case E: Neither floor nor walls → mesh fallback
    if up_cv is None and mesh_dir is not None:
        mesh_up = get_mesh_up_estimate(mesh_dir)
        if mesh_up is not None:
            up_cv = mesh_up
            up_source = "mesh_only"

    if up_cv is None:
        print("  ERROR: Could not determine up direction from any source")
        return floor_params_cv, wall_params_list_cv, np.array([0, -1, 0], dtype=np.float64), "default_cv_down"

    # Normalize
    up_cv = up_cv / np.linalg.norm(up_cv)
    print(f"  Up direction (CV): {up_cv} [{up_source}]")

    # --- Rectify walls to be ⊥ up ---
    if n_walls > 0:
        wall_params_list_cv = rectify_wall_normals(wall_params_list_cv, up_cv)

    # --- Rectify floor normal to match up ---
    # Floor normal = -up (pointing DOWN = gravity direction)
    if floor_params_cv is not None:
        floor_params_cv = floor_params_cv.copy()
        floor_params_cv[:3] = -up_cv  # overwrite normal with rectified gravity
    else:
        # No floor seg: derive floor from lowest mesh vertex
        if mesh_dir is not None:
            floor_point = get_floor_offset_from_meshes(mesh_dir, up_cv)
            if floor_point is not None:
                floor_params_cv = np.concatenate([-up_cv, floor_point])
                print(f"  Floor from mesh offset: point={floor_point}")

    return floor_params_cv, wall_params_list_cv, up_cv, up_source


# =============================================================================
# Scene-level processing
# =============================================================================

def process_scene(
    scene_dir: Path,
    output_dir: Path,
    sam3_model,
    sam3_transform,
    sam3_postprocessor,
    mesh_dir: Optional[Path] = None,
    extrude_distance: float = 0.5,
    debug: bool = False,
) -> dict:
    """Process a single scene: floor seg + wall seg + Manhattan + save.

    Args:
        scene_dir: Path to scene (e.g., .../<scene>)
        output_dir: Where to save planes (e.g., scene_dir/planes or exp_dir/planes)
        mesh_dir: Optional path to meshes for fallback up estimation
        extrude_distance: Wall mesh thickness
        debug: Dump PLY files

    Returns:
        Result dict with keys: success, up_source, has_floor, n_walls
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 0: Clean stale outputs
    clean_output_dir(output_dir)
    print(f"  Cleaned stale outputs in {output_dir}")

    result = {
        "success": False,
        "up_source": "none",
        "has_floor": False,
        "n_walls": 0,
        "has_floor_seg": False,
        "has_wall_seg": False,
    }

    # Step 1: Floor segmentation
    print("  --- Floor Segmentation ---")
    floor_params_cv, floor_mask, floor_inlier_pts, floor_all_pts = extract_floor_sam3(
        scene_dir, sam3_model, sam3_transform, sam3_postprocessor)
    result["has_floor_seg"] = floor_params_cv is not None

    # Step 2: Wall segmentation
    print("  --- Wall Segmentation ---")
    wall_params_list, wall_masks, wall_extent_pts = extract_walls_sam3(
        scene_dir, sam3_model, sam3_transform, sam3_postprocessor,
        extrude_distance=extrude_distance)
    result["has_wall_seg"] = wall_params_list is not None and len(wall_params_list) > 0

    # Step 3: Manhattan constraint
    print("  --- Manhattan Rectification ---")
    floor_params_cv, wall_params_list, up_cv, up_source = apply_manhattan_constraint(
        floor_params_cv, wall_params_list, mesh_dir)
    result["up_source"] = up_source

    # --- Save floor ---
    if floor_params_cv is not None:
        np.save(output_dir / "floor_plane_params_cv.npy", floor_params_cv)
        result["has_floor"] = True
        print(f"  Saved floor: normal={floor_params_cv[:3]}, point={floor_params_cv[3:]}")
    else:
        (output_dir / "no_floor.txt").write_text(
            "Floor plane extraction failed (no seg + no mesh fallback).\n")
        print("  No floor plane extracted")

    # Save floor mask
    if floor_mask is not None:
        cv2.imwrite(str(output_dir / "floor_mask.png"), floor_mask * 255)

    # --- Save walls ---
    n_walls = len(wall_params_list) if wall_params_list else 0
    result["n_walls"] = n_walls

    if n_walls > 0:
        np.save(
            output_dir / "wall_plane_params_cv.npy",
            np.stack(wall_params_list).astype(np.float64),
        )
        print(f"  Saved {n_walls} wall plane(s)")

        # Save wall masks and meshes
        for i, (wp, wm) in enumerate(zip(wall_params_list, wall_masks)):
            cv2.imwrite(str(output_dir / f"wall_mask_{i}.png"), wm * 255)

            try:
                extent_pts = wall_extent_pts[i] if i < len(wall_extent_pts) else None
                if extent_pts is not None and len(extent_pts) >= 3:
                    wall_mesh = create_wall_mesh_from_extent(
                        extent_pts, wp, extrude_distance=extrude_distance)
                else:
                    # Fallback: generate default extent from rectified normal
                    wall_mesh = _create_default_wall_mesh(wp, up_cv, extrude_distance)

                if wall_mesh is not None:
                    wall_mesh.export(str(output_dir / f"wall_{i}.glb"))
                    if debug:
                        mesh_p3d = wall_mesh.copy()
                        v = np.array(mesh_p3d.vertices, dtype=np.float64)
                        v[:, 0] = -v[:, 0]
                        v[:, 1] = -v[:, 1]
                        mesh_p3d.vertices = v
                        mesh_p3d.export(str(output_dir / f"wall_{i}_p3d.glb"))
            except Exception as e:
                print(f"  Wall mesh {i} failed: {e}")
    else:
        (output_dir / "no_walls.txt").write_text("No wall planes detected.\n")

    # --- Save debug info ---
    debug_info = {
        "up_source": up_source,
        "up_cv": up_cv.tolist() if up_cv is not None else None,
        "has_floor_seg": result["has_floor_seg"],
        "has_wall_seg": result["has_wall_seg"],
        "n_walls": n_walls,
        "floor_normal_cv": floor_params_cv[:3].tolist() if floor_params_cv is not None else None,
        "floor_point_cv": floor_params_cv[3:].tolist() if floor_params_cv is not None else None,
        "success": floor_params_cv is not None,
    }
    with open(output_dir / "planes_debug.json", "w") as f:
        json.dump(debug_info, f, indent=2)

    result["success"] = floor_params_cv is not None

    # --- Debug PLYs ---
    if debug and floor_params_cv is not None:
        _dump_debug_plys(output_dir, floor_params_cv, up_cv,
                         floor_inlier_pts, floor_all_pts)

    if debug and n_walls > 0:
        for i, (pts_cv, wp) in enumerate(zip(wall_extent_pts, wall_params_list)):
            if pts_cv is not None and len(pts_cv) > 0:
                pts_p3d = pts_cv.copy()
                pts_p3d[:, 0] = -pts_p3d[:, 0]
                pts_p3d[:, 1] = -pts_p3d[:, 1]
                trimesh.points.PointCloud(pts_p3d).export(
                    str(output_dir / f"wall_{i}_inlier_points_p3d.ply"))
            wp_p3d = convert_cv_to_p3d(wp)
            grid = create_plane_grid_points(wp_p3d, grid_size=4.0, num_points=40)
            trimesh.points.PointCloud(grid).export(
                str(output_dir / f"wall_{i}_plane_grid_p3d.ply"))

    return result


def _create_default_wall_mesh(
    wall_params_cv: np.ndarray,
    up_cv: np.ndarray,
    extrude_distance: float,
) -> Optional[trimesh.Trimesh]:
    """Create a default 4m×3m wall mesh from plane params."""
    normal = wall_params_cv[:3] / np.linalg.norm(wall_params_cv[:3])
    centroid = wall_params_cv[3:]

    # Build axes: x_ax = horizontal (⊥ normal and up), y_ax = up
    y_ax = up_cv.copy()
    x_ax = np.cross(y_ax, normal)
    norm = np.linalg.norm(x_ax)
    if norm < 1e-6:
        return None
    x_ax = x_ax / norm

    # 4m wide, 3m tall grid
    us = np.linspace(-2, 2, 20)
    vs = np.linspace(-1.5, 1.5, 15)
    uu, vv = np.meshgrid(us, vs)
    extent_pts = centroid + uu.ravel()[:, None] * x_ax + vv.ravel()[:, None] * y_ax

    return create_wall_mesh_from_extent(extent_pts, wall_params_cv, extrude_distance)


def _dump_debug_plys(
    output_dir: Path,
    floor_params_cv: np.ndarray,
    up_cv: np.ndarray,
    inlier_pts_cv: Optional[np.ndarray],
    all_pts_cv: Optional[np.ndarray],
):
    """Dump debug PLY files in P3D space."""
    floor_p3d = convert_cv_to_p3d(floor_params_cv)
    normal_p3d = floor_p3d[:3]
    point_p3d = floor_p3d[3:]

    # Floor plane grid
    grid = create_plane_grid_points(floor_p3d, grid_size=5.0, num_points=50)
    trimesh.points.PointCloud(grid).export(str(output_dir / "floor_plane_grid_p3d.ply"))

    # Normal arrow
    arrow = np.array([point_p3d, point_p3d + normal_p3d * 0.5])
    trimesh.points.PointCloud(arrow).export(str(output_dir / "floor_normal_p3d.ply"))

    # Inlier points
    if inlier_pts_cv is not None and len(inlier_pts_cv) > 0:
        pts_p3d = inlier_pts_cv.copy()
        pts_p3d[:, 0] = -pts_p3d[:, 0]
        pts_p3d[:, 1] = -pts_p3d[:, 1]
        trimesh.points.PointCloud(pts_p3d).export(
            str(output_dir / "floor_inlier_points_p3d.ply"))

    # All points
    if all_pts_cv is not None and len(all_pts_cv) > 0:
        pts_p3d = all_pts_cv.copy()
        pts_p3d[:, 0] = -pts_p3d[:, 0]
        pts_p3d[:, 1] = -pts_p3d[:, 1]
        trimesh.points.PointCloud(pts_p3d).export(
            str(output_dir / "floor_all_points_p3d.ply"))


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Step 26: Unified floor + wall plane extraction (SAM3 + Manhattan)")
    parser.add_argument("--scene_dir", type=str, required=True,
                        help="Parent dir containing scene subdirectories")
    parser.add_argument("--output_subdir", type=str, default="planes",
                        help="Output subdir name within each scene (default: planes)")
    parser.add_argument("--mesh_dir", type=str, default=None,
                        help="Relative path to mesh dir for fallback up estimation "
                             "(e.g., stage2_input/post_mesh_fitting/.../final)")
    parser.add_argument("--extrude_distance", type=float, default=0.5,
                        help="Wall mesh thickness in meters")
    parser.add_argument("--detection_threshold", type=float, default=0.3,
                        help="SAM3 detection threshold")
    parser.add_argument("--n_gpu", type=int, default=None)
    parser.add_argument("--cur_idx", type=int, default=0)
    parser.add_argument("--force_rerun", action="store_true",
                        help="(Always force — stale outputs are always cleaned)")
    parser.add_argument("--debug", action="store_true",
                        help="Dump PLY point clouds for visualization")
    args = parser.parse_args()

    scene_dir = Path(args.scene_dir)
    n_gpu = args.n_gpu if args.n_gpu is not None else 1
    exp_dirs = get_scene_dirs(scene_dir, n_gpu=n_gpu, cur_idx=args.cur_idx)

    print(f"Processing {len(exp_dirs)} scenes on GPU {args.cur_idx}...")
    print(f"Output subdir: {args.output_subdir}")
    if args.mesh_dir:
        print(f"Mesh fallback dir: {args.mesh_dir}")

    # Enable TF32 + inference mode
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
    torch.inference_mode().__enter__()

    # Load SAM3 model (shared across all scenes)
    print("Loading SAM3 model...")
    sam3_model, sam3_transform, sam3_postprocessor = load_sam3_model(
        detection_threshold=args.detection_threshold)

    results_summary = []

    for exp_dir in tqdm(exp_dirs):
        print(f"\n{'='*60}")
        print(f"Scene: {exp_dir.name}")
        print(f"{'='*60}")

        # Verify scene has images
        if not (exp_dir / "images" / "0" / "input.png").exists():
            if not (exp_dir / "images" / "0" / "input.jpg").exists():
                print("  Skipping: no input image")
                continue

        output_dir = exp_dir / args.output_subdir
        mesh_dir = exp_dir / args.mesh_dir if args.mesh_dir else None

        result = process_scene(
            scene_dir=exp_dir,
            output_dir=output_dir,
            sam3_model=sam3_model,
            sam3_transform=sam3_transform,
            sam3_postprocessor=sam3_postprocessor,
            mesh_dir=mesh_dir,
            extrude_distance=args.extrude_distance,
            debug=args.debug,
        )
        results_summary.append((exp_dir.name, result))

    # Print summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    n_success = sum(1 for _, r in results_summary if r.get("success"))
    n_total = len(results_summary)
    print(f"  {n_success}/{n_total} scenes with floor plane")
    for name, r in results_summary:
        status = "OK" if r.get("success") else "FAIL"
        src = r.get("up_source", "?")
        nw = r.get("n_walls", 0)
        print(f"  {name}: [{status}] up={src}, walls={nw}")

    print("\nDone!")


if __name__ == "__main__":
    main()
