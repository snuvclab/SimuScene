#!/usr/bin/env python
"""
Standalone FDP (FoundationPose) refiner script — runs as subprocess.

Called by fdp_initialization.py via subprocess. Communicates via npz files.

Bypasses FoundationPose.__init__ to avoid:
  - make_rotation_grid() which needs mycpp C++ extension
  - ScorePredictor() auto-creation (unused for tracking)
Instead, manually sets up only the attributes needed by track_one().

Modes:
  --mode single      (default) Single-view refinement
  --mode multiview   Multi-view refinement using NVS views

Input npz keys (single mode):
    rgb:                (H, W, 3) uint8
    depth:              (H, W) float32
    K:                  (3, 3) float32
    n_iter:             scalar int
    obj_ids:            (N,) int array
    obj_{id}_verts:     (V, 3) float32  — scaled vertices
    obj_{id}_faces:     (F, 3) int
    obj_{id}_pose_p3d:  (4, 4) float32  — ob_in_cam in P3D convention

Additional input npz keys (multiview mode):
    n_views:            scalar int
    view_{v}_rgb:       (H, W, 3) uint8
    view_{v}_depth:     (H, W) float32
    view_{v}_K:         (3, 3) float32
    view_{v}_extrinsic: (3, 4) float64  — OpenCV w2c relative to input=identity
    view_{v}_name:      str

Output npz keys:
    obj_{id}_refined_p3d:           (4, 4) float32  — refined ob_in_cam in P3D convention
    obj_{id}_model_center:          (3,) float32
    obj_{id}_per_view_refined_p3d:  (N, 4, 4) float32  — per-view results (multiview only)
    obj_{id}_per_view_scores:       (N,) float32        — ScoreNet scores (if scorer used)
    strategy:                       str                  — fusion strategy used
"""

import argparse
import importlib.machinery
import logging
import os
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np


# ============================================================================
# Mock unavailable packages BEFORE any FDP imports
# ============================================================================

def _setup_mocks():
    """Mock tensorrt and bop_toolkit_lib (not needed for refiner inference)."""
    class FakeTensorRT:
        __version__ = '0.0.0'
        __spec__ = importlib.machinery.ModuleSpec('tensorrt', None)
        __name__ = 'tensorrt'
        __loader__ = None
        __package__ = 'tensorrt'
        __path__ = []
    sys.modules['tensorrt'] = FakeTensorRT()
    sys.modules['bop_toolkit_lib'] = MagicMock()
    sys.modules['bop_toolkit_lib.pose_error'] = MagicMock()


_setup_mocks()


# ============================================================================
# Coordinate Conversion
# ============================================================================

def _p3d_to_opencv(pose_p3d: np.ndarray) -> np.ndarray:
    """ob_in_cam: P3D → OpenCV (negate rows 0,1)."""
    pose_cv = pose_p3d.copy()
    pose_cv[0, :] *= -1
    pose_cv[1, :] *= -1
    return pose_cv


def _opencv_to_p3d(pose_cv: np.ndarray) -> np.ndarray:
    """ob_in_cam: OpenCV → P3D (negate rows 0,1, self-inverse)."""
    pose_p3d = pose_cv.copy()
    pose_p3d[0, :] *= -1
    pose_p3d[1, :] *= -1
    return pose_p3d


def _to_centered_frame(ob_in_cam_cv: np.ndarray, model_center: np.ndarray) -> np.ndarray:
    """Convert ob_in_cam (original mesh) to centered-mesh-frame for FDP.

    pose_centered = ob_in_cam @ inv(tf_to_centered)
    where tf_to_centered = [I, -center; 0, 1]
    """
    pose_centered = ob_in_cam_cv.copy()
    pose_centered[:3, 3] = ob_in_cam_cv[:3, :3] @ model_center + ob_in_cam_cv[:3, 3]
    return pose_centered


# ============================================================================
# Multi-view pose transformation
# ============================================================================

def _transform_pose_to_novel_view(ob_in_cam_cv: np.ndarray, w2c_novel_34: np.ndarray) -> np.ndarray:
    """Transform ob_in_cam from input-camera OpenCV space to novel-camera OpenCV space.

    Since input camera is identity in relative coordinates:
        ob_in_cam_novel_cv = w2c_novel_44 @ ob_in_cam_input_cv

    Args:
        ob_in_cam_cv: (4, 4) ob_in_cam in input camera OpenCV space
        w2c_novel_34: (3, 4) novel camera extrinsic (OpenCV w2c, relative to input=identity)

    Returns: (4, 4) ob_in_cam in novel camera OpenCV space
    """
    w2c_44 = np.eye(4, dtype=np.float64)
    w2c_44[:3, :] = w2c_novel_34
    return (w2c_44 @ ob_in_cam_cv.astype(np.float64)).astype(np.float32)


def _transform_pose_to_input_view(ob_in_cam_novel_cv: np.ndarray, w2c_novel_34: np.ndarray) -> np.ndarray:
    """Transform ob_in_cam from novel-camera OpenCV space back to input-camera space.

    ob_in_cam_input_cv = inv(w2c_novel_44) @ ob_in_cam_novel_cv

    Args:
        ob_in_cam_novel_cv: (4, 4) ob_in_cam in novel camera OpenCV space
        w2c_novel_34: (3, 4) novel camera extrinsic

    Returns: (4, 4) ob_in_cam in input camera OpenCV space
    """
    w2c_44 = np.eye(4, dtype=np.float64)
    w2c_44[:3, :] = w2c_novel_34
    c2w_44 = np.linalg.inv(w2c_44)
    return (c2w_44 @ ob_in_cam_novel_cv.astype(np.float64)).astype(np.float32)


FDP_MAX_SIDE = 1024  # Cap larger side of input RGB for track_one speed


def _resize_fdp_input(rgb, depth, K, max_side=FDP_MAX_SIDE):
    """Resize RGB/depth/K if larger side exceeds max_side. Returns (rgb, depth, K)."""
    import cv2
    h, w = rgb.shape[:2]
    if max(h, w) <= max_side:
        return rgb, depth, K
    scale = max_side / max(h, w)
    h_new, w_new = int(h * scale), int(w * scale)
    rgb = cv2.resize(rgb, (w_new, h_new), interpolation=cv2.INTER_LINEAR)
    depth = cv2.resize(depth.astype(np.float32), (w_new, h_new), interpolation=cv2.INTER_LINEAR)
    K = K.copy()
    K[0, :] *= (w_new / w)
    K[1, :] *= (h_new / h)
    logging.info(f"Resized input {w}x{h} → {w_new}x{h_new} (max_side={max_side})")
    return rgb, depth, K


def _average_poses_svd(poses: list) -> np.ndarray:
    """Average multiple (4,4) poses via SVD rotation averaging + mean translation.

    Uses Markley's SVD method: R_avg = U @ V^T from SVD of sum(R_i).
    """
    if len(poses) == 1:
        return poses[0].copy()

    R_sum = sum(p[:3, :3].astype(np.float64) for p in poses)
    U, _, Vt = np.linalg.svd(R_sum)
    R_avg = U @ Vt
    if np.linalg.det(R_avg) < 0:
        U[:, -1] *= -1
        R_avg = U @ Vt

    t_avg = np.mean([p[:3, 3].astype(np.float64) for p in poses], axis=0)

    result = np.eye(4, dtype=np.float32)
    result[:3, :3] = R_avg.astype(np.float32)
    result[:3, 3] = t_avg.astype(np.float32)
    return result


def _refine_single_view(est, rgb, depth, K, ob_in_cam_cv, model_center, n_iter):
    """Run FDP refinement on one view. Returns refined ob_in_cam in OpenCV space.

    Handles centering, sets pose_last, calls track_one, returns uncentered result.
    """
    import torch

    pose_centered = _to_centered_frame(ob_in_cam_cv, model_center)
    est.pose_last = torch.tensor(pose_centered, dtype=torch.float32, device='cuda')

    refined_ob_in_cam_cv = est.track_one(
        rgb=rgb, depth=depth.astype(np.float32), K=K.astype(np.float64),
        iteration=n_iter,
    )
    return refined_ob_in_cam_cv


def _run_multiview_refinement(est, views, ob_in_cam_input_cv, model_center, n_iter,
                              strategy='average', scorer=None):
    """Multi-view FDP refinement.

    Args:
        est: FoundationPose estimator (pre-setup with mesh)
        views: list of dicts with keys: rgb, depth, K, extrinsic (3x4), name
               views[0] should be the input view (extrinsic=identity)
        ob_in_cam_input_cv: (4,4) initial pose in input camera OpenCV space
        model_center: (3,) mesh bounding box center
        n_iter: refinement iterations per view
        strategy: 'average' | 'scorenet_best' | 'iterative_best'
        scorer: ScorePredictor instance (required for scorenet_best, iterative_best)

    Returns: (refined_ob_in_cam_input_cv, info_dict)
    """
    per_view_refined_input_cv = []
    per_view_names = []

    # Refine independently in each view
    for vi, view in enumerate(views):
        vname = view['name']
        per_view_names.append(vname)

        ext = view['extrinsic']  # (3,4) or None for input view

        # Transform pose to this view's camera space
        if ext is not None and not np.allclose(ext[:3, :3], np.eye(3), atol=1e-3):
            ob_in_cam_view_cv = _transform_pose_to_novel_view(ob_in_cam_input_cv, ext)
        else:
            ob_in_cam_view_cv = ob_in_cam_input_cv.copy()

        # Refine in this view
        refined_view_cv = _refine_single_view(
            est, view['rgb'], view['depth'], view['K'],
            ob_in_cam_view_cv, model_center, n_iter,
        )

        # Transform back to input camera space
        if ext is not None and not np.allclose(ext[:3, :3], np.eye(3), atol=1e-3):
            refined_input_cv = _transform_pose_to_input_view(refined_view_cv, ext)
        else:
            refined_input_cv = refined_view_cv

        per_view_refined_input_cv.append(refined_input_cv)
        logging.info(f"  view '{vname}': refined (n_iter={n_iter})")

    info = {
        'per_view_refined_input_cv': per_view_refined_input_cv,
        'per_view_names': per_view_names,
        'per_view_scores': None,
    }

    if strategy == 'average':
        combined = _average_poses_svd(per_view_refined_input_cv)
        info['combined_method'] = 'svd_average'

    elif strategy == 'scorenet_best':
        assert scorer is not None, "ScoreNet scorer required for scorenet_best strategy"
        # Score each refined pose against the input view observation
        input_view = views[0]
        scores = _score_poses_against_view(
            scorer, est, input_view['rgb'], input_view['depth'], input_view['K'],
            per_view_refined_input_cv, model_center,
        )
        info['per_view_scores'] = scores
        best_idx = int(np.argmax(scores))
        combined = per_view_refined_input_cv[best_idx]
        info['combined_method'] = f'scorenet_best (view={per_view_names[best_idx]}, score={scores[best_idx]:.4f})'
        logging.info(f"  ScoreNet scores: {dict(zip(per_view_names, [f'{s:.4f}' for s in scores]))}")
        logging.info(f"  Best: view '{per_view_names[best_idx]}' (score={scores[best_idx]:.4f})")

    elif strategy == 'iterative_best':
        assert scorer is not None, "ScoreNet scorer required for iterative_best strategy"
        input_view = views[0]
        # Start from the best single-view result
        scores = _score_poses_against_view(
            scorer, est, input_view['rgb'], input_view['depth'], input_view['K'],
            per_view_refined_input_cv, model_center,
        )
        info['per_view_scores'] = scores
        best_idx = int(np.argmax(scores))
        current_best = per_view_refined_input_cv[best_idx]
        best_score = scores[best_idx]
        logging.info(f"  Iterative round 0: best='{per_view_names[best_idx]}' (score={best_score:.4f})")

        # Additional rounds: re-refine from current best in all views
        n_rounds = 3
        for round_i in range(n_rounds):
            candidates = []
            for vi, view in enumerate(views):
                ext = view['extrinsic']
                if ext is not None and not np.allclose(ext[:3, :3], np.eye(3), atol=1e-3):
                    pose_view = _transform_pose_to_novel_view(current_best, ext)
                else:
                    pose_view = current_best.copy()

                refined_view = _refine_single_view(
                    est, view['rgb'], view['depth'], view['K'],
                    pose_view, model_center, max(n_iter // 2, 1),
                )

                if ext is not None and not np.allclose(ext[:3, :3], np.eye(3), atol=1e-3):
                    refined_input = _transform_pose_to_input_view(refined_view, ext)
                else:
                    refined_input = refined_view
                candidates.append(refined_input)

            round_scores = _score_poses_against_view(
                scorer, est, input_view['rgb'], input_view['depth'], input_view['K'],
                candidates, model_center,
            )
            round_best_idx = int(np.argmax(round_scores))
            if round_scores[round_best_idx] > best_score:
                current_best = candidates[round_best_idx]
                best_score = round_scores[round_best_idx]
                logging.info(f"  Iterative round {round_i+1}: improved to '{per_view_names[round_best_idx]}' (score={best_score:.4f})")
            else:
                logging.info(f"  Iterative round {round_i+1}: no improvement (best={best_score:.4f})")
                break

        combined = current_best
        info['combined_method'] = f'iterative_best (score={best_score:.4f})'
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    return combined, info


def _score_poses_against_view(scorer, est, rgb, depth, K, poses_cv, model_center):
    """Score multiple poses against a single observation using ScorePredictor.

    Args:
        scorer: ScorePredictor instance
        est: FoundationPose estimator (for mesh_tensors, glctx, diameter)
        rgb: (H,W,3) observation image
        depth: (H,W) observation depth
        K: (3,3) intrinsics
        poses_cv: list of (4,4) ob_in_cam in OpenCV space
        model_center: (3,) mesh center

    Returns: numpy array of scores (N,)
    """
    import torch

    # Convert poses to centered frame for scorer
    poses_centered = []
    for p in poses_cv:
        pc = _to_centered_frame(p, model_center)
        poses_centered.append(pc)

    ob_in_cams = torch.tensor(np.stack(poses_centered), dtype=torch.float32, device='cuda')

    scores, _ = scorer.predict(
        rgb=rgb,
        depth=depth.astype(np.float32),
        K=K.astype(np.float64),
        ob_in_cams=ob_in_cams,
        mesh=est.mesh,
        mesh_tensors=est.mesh_tensors,
        glctx=est.glctx,
        mesh_diameter=est.diameter,
    )

    return scores.cpu().numpy()


# ============================================================================
# Lightweight FoundationPose wrapper (bypasses __init__)
# ============================================================================

def _setup_fdp_estimator(mesh, refiner, glctx, debug_dir, debug=2):
    """Create a FoundationPose-like object with only track_one deps.

    Manually performs reset_object() logic and sets required attributes,
    skipping make_rotation_grid() and ScorePredictor().
    """
    import torch
    import torch.nn.functional as F
    from Utils import compute_mesh_diameter, toOpen3dCloud, make_mesh_tensors
    from estimater import FoundationPose

    # Create instance without calling __init__
    est = object.__new__(FoundationPose)

    # Attributes from __init__
    est.gt_pose = None
    est.ignore_normal_flip = True
    est.debug = debug
    est.debug_dir = debug_dir
    os.makedirs(debug_dir, exist_ok=True)
    est.glctx = glctx
    est.refiner = refiner
    est.scorer = None
    est.pose_last = None

    # PoseTracker (simple helper, no heavy deps)
    from tools import PoseTracker
    est.tracker = PoseTracker()

    # reset_object() logic — centers mesh
    max_xyz = mesh.vertices.max(axis=0)
    min_xyz = mesh.vertices.min(axis=0)
    est.model_center = (min_xyz + max_xyz) / 2
    est.mesh_ori = mesh.copy()
    mesh = mesh.copy()
    mesh.vertices = mesh.vertices - est.model_center.reshape(1, 3)

    est.diameter = compute_mesh_diameter(model_pts=mesh.vertices, n_sample=10000)
    est.vox_size = max(est.diameter / 20.0, 0.003)
    est.dist_bin = est.vox_size / 2
    est.angle_bin = 20

    pcd = toOpen3dCloud(mesh.vertices, normals=mesh.vertex_normals)
    pcd = pcd.voxel_down_sample(est.vox_size)

    est.max_xyz = np.asarray(pcd.points).max(axis=0)
    est.min_xyz = np.asarray(pcd.points).min(axis=0)
    est.pts = torch.tensor(np.asarray(pcd.points), dtype=torch.float32, device='cuda')
    est.normals = F.normalize(
        torch.tensor(np.asarray(pcd.normals), dtype=torch.float32, device='cuda'),
        dim=-1,
    )
    est.mesh_path = None
    est.mesh = mesh
    est.mesh_tensors = make_mesh_tensors(mesh)

    # symmetry_tfs (default: identity)
    est.symmetry_tfs = torch.eye(4).float().cuda()[None]

    return est


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='FDP refiner subprocess')
    parser.add_argument('--input', type=Path, required=True, help='Input npz path')
    parser.add_argument('--output', type=Path, required=True, help='Output npz path')
    parser.add_argument('--fdp_code_dir', type=str,
                        default=str(Path(__file__).resolve().parents[3] / 'third_party' / 'FoundationPose'))
    parser.add_argument('--debug_dir', type=Path, default=None)
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()

    if 'CUDA_VISIBLE_DEVICES' not in os.environ:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    os.environ['PYOPENGL_PLATFORM'] = 'egl'

    # Import FDP
    if args.fdp_code_dir not in sys.path:
        sys.path.insert(0, args.fdp_code_dir)

    import torch
    import trimesh
    import nvdiffrast.torch as dr
    from learning.training.predict_pose_refine import PoseRefinePredictor

    logging.basicConfig(level=logging.INFO, format='[%(funcName)s()] %(message)s')

    # Load input
    data = dict(np.load(args.input, allow_pickle=True))
    rgb = data['rgb']
    depth = data['depth']
    K = data['K']
    n_iter = int(data['n_iter'])
    obj_ids = data['obj_ids']

    logging.info(f"Input: rgb={rgb.shape}, depth={depth.shape}, K_fx={K[0,0]:.1f}, "
                 f"n_iter={n_iter}, objects={obj_ids.tolist()}")

    # Cap input resolution for speed (track_one extracts 160x160 crops internally)
    import cv2 as _cv2_early
    rgb, depth, K = _resize_fdp_input(rgb, depth, K)

    # Load refiner (once for all objects)
    t0 = time.time()
    refiner = PoseRefinePredictor()
    glctx = dr.RasterizeCudaContext()
    logging.info(f"PoseRefinePredictor loaded ({time.time() - t0:.1f}s)")

    # Import textured mesh renderer
    from Utils import draw_posed_mesh_p3d
    import cv2

    # Downscale RGB for debug rendering (originals can be very large)
    VIZ_MAX_SIDE = 1024
    h_orig, w_orig = rgb.shape[:2]
    scale_viz = min(VIZ_MAX_SIDE / max(h_orig, w_orig), 1.0)
    if scale_viz < 1.0:
        h_viz, w_viz = int(h_orig * scale_viz), int(w_orig * scale_viz)
        rgb_viz = cv2.resize(rgb, (w_viz, h_viz), interpolation=cv2.INTER_LINEAR)
        K_viz = K.copy()
        K_viz[0, :] *= (w_viz / w_orig)
        K_viz[1, :] *= (h_viz / h_orig)
    else:
        rgb_viz = rgb
        K_viz = K

    # Process each object
    results = {}
    for obj_id in obj_ids:
        obj_id = int(obj_id)
        verts = data[f'obj_{obj_id}_verts']
        faces = data[f'obj_{obj_id}_faces']
        pose_p3d = data[f'obj_{obj_id}_pose_p3d']

        logging.info(f"obj_{obj_id}: verts={verts.shape}, faces={faces.shape}")

        # Create mesh
        mesh = trimesh.Trimesh(vertices=verts, faces=faces)
        mesh.fix_normals()

        # Setup lightweight estimator (bypasses make_rotation_grid + ScorePredictor)
        debug_dir_obj = str(args.debug_dir / f'obj_{obj_id}') if args.debug_dir else f'/tmp/fdp_debug_{os.getpid()}_{obj_id}'

        est = _setup_fdp_estimator(
            mesh=mesh,
            refiner=refiner,
            glctx=glctx,
            debug_dir=debug_dir_obj,
            debug=2,
        )

        # Get model_center
        model_center = est.model_center  # numpy (3,)

        # Compose pose: P3D → OpenCV → centered-frame
        ob_in_cam_cv = _p3d_to_opencv(pose_p3d)
        pose_centered = _to_centered_frame(ob_in_cam_cv, model_center)
        est.pose_last = torch.tensor(pose_centered, dtype=torch.float32, device='cuda')

        # === Debug: render textured mesh BEFORE refinement ===
        if args.debug_dir is not None:
            try:
                vis_before, mask_before = draw_posed_mesh_p3d(
                    K=K_viz, img=rgb_viz.copy(), pose=ob_in_cam_cv,
                    mesh=mesh, overlay_alpha=0.7,
                )
                cv2.imwrite(
                    str(Path(debug_dir_obj) / 'textured_before.jpg'),
                    cv2.cvtColor(vis_before, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 90],
                )
            except Exception as e:
                logging.warning(f"obj_{obj_id}: before-render failed: {e}")

        # Run track_one — iterative with per-iteration video capture if debug
        t1 = time.time()
        if args.debug_dir is not None:
            # === Per-iteration refinement with video capture ===
            # Prepare fixed depth visualization (colorized, same size as rgb_viz)
            h_viz, w_viz = rgb_viz.shape[:2]
            depth_for_viz = cv2.resize(depth, (w_viz, h_viz), interpolation=cv2.INTER_NEAREST)
            valid_depth = depth_for_viz > 0
            if valid_depth.any():
                d_min, d_max = depth_for_viz[valid_depth].min(), depth_for_viz[valid_depth].max()
                d_norm = ((depth_for_viz - d_min) / (d_max - d_min + 1e-6) * 255).astype(np.uint8)
                depth_colored = cv2.applyColorMap(d_norm, cv2.COLORMAP_TURBO)
                depth_colored = cv2.cvtColor(depth_colored, cv2.COLOR_BGR2RGB)
                depth_colored[~valid_depth] = 0
            else:
                depth_colored = np.zeros((h_viz, w_viz, 3), dtype=np.uint8)

            video_frames = []
            for iter_i in range(n_iter):
                refined_ob_in_cam_cv = est.track_one(
                    rgb=rgb, depth=depth.astype(np.float32), K=K.astype(np.float64),
                    iteration=1,
                )
                try:
                    vis_overlay, mask_render = draw_posed_mesh_p3d(
                        K=K_viz, img=rgb_viz.copy(), pose=refined_ob_in_cam_cv,
                        mesh=mesh, overlay_alpha=0.7,
                    )
                    # Mask contour on depth
                    depth_with_mask = depth_colored.copy()
                    if mask_render is not None and mask_render.any():
                        contours, _ = cv2.findContours(
                            mask_render.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                        )
                        cv2.drawContours(depth_with_mask, contours, -1, (0, 255, 0), 2)

                    # Add iteration labels
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    iter_text = f'Iter {iter_i + 1}/{n_iter}'
                    cv2.putText(rgb_viz_labeled := rgb_viz.copy(), 'Target', (10, 30), font, 0.8, (255, 255, 255), 2)
                    cv2.putText(vis_overlay, iter_text, (10, 30), font, 0.8, (0, 255, 0), 2)
                    cv2.putText(depth_labeled := depth_colored.copy(), 'Depth', (10, 30), font, 0.8, (255, 255, 255), 2)
                    cv2.putText(depth_with_mask, iter_text, (10, 30), font, 0.8, (0, 255, 0), 2)

                    # 2x2 grid: [target_rgb | overlay] / [depth | depth+mask]
                    row1 = np.concatenate([rgb_viz_labeled, vis_overlay], axis=1)
                    row2 = np.concatenate([depth_labeled, depth_with_mask], axis=1)
                    frame = np.concatenate([row1, row2], axis=0)

                    # Ensure even dims for yuv420p
                    fh, fw = frame.shape[:2]
                    if fh % 2 != 0:
                        frame = frame[:fh - 1]
                    if fw % 2 != 0:
                        frame = frame[:, :fw - 1]

                    video_frames.append(frame)
                except Exception as e:
                    logging.warning(f"obj_{obj_id}: iter {iter_i} render failed: {e}")

            elapsed = time.time() - t1
            logging.info(f"obj_{obj_id}: track_one x{n_iter} done ({elapsed:.2f}s)")

            # Write refinement video
            try:
                import imageio
                video_path = str(Path(debug_dir_obj) / 'refinement.mp4')
                writer = imageio.get_writer(
                    video_path, fps=5, codec='libx264', pixelformat='yuv420p',
                    output_params=['-crf', '28'],
                )
                for f in video_frames:
                    writer.append_data(f)
                writer.close()
                logging.info(f"obj_{obj_id}: saved refinement video ({len(video_frames)} frames) to {video_path}")
            except Exception as e:
                logging.warning(f"obj_{obj_id}: failed to write refinement video: {e}")

            # Save before/after stills (same as before)
            try:
                vis_after, mask_after = draw_posed_mesh_p3d(
                    K=K_viz, img=rgb_viz.copy(), pose=refined_ob_in_cam_cv,
                    mesh=mesh, overlay_alpha=0.7,
                )
                cv2.imwrite(
                    str(Path(debug_dir_obj) / 'textured_after.jpg'),
                    cv2.cvtColor(vis_after, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 90],
                )
                combined = np.concatenate([vis_before, vis_after], axis=1)
                cv2.putText(combined, 'BEFORE', (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                cv2.putText(combined, 'AFTER', (vis_before.shape[1] + 10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                cv2.imwrite(
                    str(Path(debug_dir_obj) / 'textured_compare.jpg'),
                    cv2.cvtColor(combined, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 90],
                )
            except Exception as e:
                logging.warning(f"obj_{obj_id}: after-render failed: {e}")
        else:
            # No debug — run all iterations at once (faster, no video)
            refined_ob_in_cam_cv = est.track_one(
                rgb=rgb, depth=depth.astype(np.float32), K=K.astype(np.float64),
                iteration=n_iter,
            )
            elapsed = time.time() - t1
            logging.info(f"obj_{obj_id}: track_one done ({elapsed:.2f}s)")

        # Convert back to P3D
        refined_p3d = _opencv_to_p3d(refined_ob_in_cam_cv)

        results[f'obj_{obj_id}_refined_p3d'] = refined_p3d.astype(np.float32)
        results[f'obj_{obj_id}_model_center'] = model_center.astype(np.float32)

    # Save output
    np.savez(args.output, **results)
    logging.info(f"Output saved to {args.output}")


def main_multiview():
    """Multi-view FDP refinement entry point."""
    parser = argparse.ArgumentParser(description='FDP multi-view refiner subprocess')
    parser.add_argument('--input', type=Path, required=True, help='Input npz path')
    parser.add_argument('--output', type=Path, required=True, help='Output npz path')
    parser.add_argument('--fdp_code_dir', type=str,
                        default=str(Path(__file__).resolve().parents[3] / 'third_party' / 'FoundationPose'))
    parser.add_argument('--debug_dir', type=Path, default=None)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--strategy', type=str, default='average',
                        choices=['average', 'scorenet_best', 'iterative_best'])
    parser.add_argument('--use_scorer', action='store_true',
                        help='Load ScorePredictor for scoring poses')
    args = parser.parse_args()

    if 'CUDA_VISIBLE_DEVICES' not in os.environ:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    os.environ['PYOPENGL_PLATFORM'] = 'egl'

    if args.fdp_code_dir not in sys.path:
        sys.path.insert(0, args.fdp_code_dir)

    import torch
    import trimesh
    import nvdiffrast.torch as dr
    from learning.training.predict_pose_refine import PoseRefinePredictor

    logging.basicConfig(level=logging.INFO, format='[%(funcName)s()] %(message)s')

    # Load input
    data = dict(np.load(args.input, allow_pickle=True))
    n_views = int(data['n_views'])
    n_iter = int(data['n_iter'])
    obj_ids = data['obj_ids']

    # Parse views and cap resolution for speed
    views = []
    for v in range(n_views):
        v_rgb = data[f'view_{v}_rgb']
        v_depth = data[f'view_{v}_depth']
        v_K = data[f'view_{v}_K']
        v_rgb, v_depth, v_K = _resize_fdp_input(v_rgb, v_depth, v_K)
        view = {
            'rgb': v_rgb,
            'depth': v_depth,
            'K': v_K,
            'extrinsic': data.get(f'view_{v}_extrinsic'),  # None for input view
            'name': str(data.get(f'view_{v}_name', f'view_{v}')),
        }
        views.append(view)

    logging.info(f"Multiview input: {n_views} views, n_iter={n_iter}, "
                 f"strategy={args.strategy}, objects={obj_ids.tolist()}")
    for v in views:
        logging.info(f"  view '{v['name']}': rgb={v['rgb'].shape}, depth={v['depth'].shape}, K_fx={v['K'][0,0]:.1f}")

    # Load refiner
    t0 = time.time()
    refiner = PoseRefinePredictor()
    glctx = dr.RasterizeCudaContext()
    logging.info(f"PoseRefinePredictor loaded ({time.time() - t0:.1f}s)")

    # Optionally load scorer
    scorer = None
    if args.use_scorer or args.strategy in ('scorenet_best', 'iterative_best'):
        try:
            from learning.training.predict_score import ScorePredictor
            t_sc = time.time()
            scorer = ScorePredictor()
            logging.info(f"ScorePredictor loaded ({time.time() - t_sc:.1f}s)")
        except Exception as e:
            logging.warning(f"Failed to load ScorePredictor: {e}")
            if args.strategy in ('scorenet_best', 'iterative_best'):
                logging.error("ScorePredictor required for this strategy, falling back to 'average'")
                args.strategy = 'average'

    # Process each object
    results = {'strategy': np.array(args.strategy)}
    for obj_id in obj_ids:
        obj_id = int(obj_id)
        verts = data[f'obj_{obj_id}_verts']
        faces = data[f'obj_{obj_id}_faces']
        pose_p3d = data[f'obj_{obj_id}_pose_p3d']

        logging.info(f"obj_{obj_id}: verts={verts.shape}, faces={faces.shape}")

        mesh = trimesh.Trimesh(vertices=verts, faces=faces)
        mesh.fix_normals()

        debug_dir_obj = str(args.debug_dir / f'obj_{obj_id}') if args.debug_dir else f'/tmp/fdp_debug_{os.getpid()}_{obj_id}'

        est = _setup_fdp_estimator(
            mesh=mesh, refiner=refiner, glctx=glctx,
            debug_dir=debug_dir_obj, debug=0,  # minimal debug for multi-view
        )
        if scorer is not None:
            est.scorer = scorer

        model_center = est.model_center

        # Initial pose in OpenCV space
        ob_in_cam_input_cv = _p3d_to_opencv(pose_p3d)

        t1 = time.time()
        combined_cv, info = _run_multiview_refinement(
            est=est, views=views,
            ob_in_cam_input_cv=ob_in_cam_input_cv,
            model_center=model_center,
            n_iter=n_iter,
            strategy=args.strategy,
            scorer=scorer,
        )
        elapsed = time.time() - t1
        logging.info(f"obj_{obj_id}: multiview refinement done ({elapsed:.2f}s) — {info.get('combined_method', '')}")

        # Convert combined result to P3D
        refined_p3d = _opencv_to_p3d(combined_cv)
        results[f'obj_{obj_id}_refined_p3d'] = refined_p3d.astype(np.float32)
        results[f'obj_{obj_id}_model_center'] = model_center.astype(np.float32)

        # Per-view results
        per_view_p3d = np.stack([_opencv_to_p3d(p) for p in info['per_view_refined_input_cv']])
        results[f'obj_{obj_id}_per_view_refined_p3d'] = per_view_p3d.astype(np.float32)

        if info['per_view_scores'] is not None:
            results[f'obj_{obj_id}_per_view_scores'] = info['per_view_scores'].astype(np.float32)
            results[f'obj_{obj_id}_per_view_names'] = np.array(info['per_view_names'])

    np.savez(args.output, **results)
    logging.info(f"Output saved to {args.output}")


if __name__ == '__main__':
    # Dispatch based on --mode argument
    import sys as _sys
    if '--mode' in _sys.argv:
        idx = _sys.argv.index('--mode')
        mode = _sys.argv[idx + 1] if idx + 1 < len(_sys.argv) else 'single'
        # Remove --mode and its value before parsing (argparse doesn't know about it)
        _sys.argv = _sys.argv[:idx] + _sys.argv[idx + 2:]
        if mode == 'multiview':
            main_multiview()
        else:
            main()
    else:
        main()
