"""
FoundationPose (FDP) based initialization for the object fitter.

Uses FDP's PoseRefinePredictor for neural render-and-compare refinement
of rotation + translation. Scale is adjusted via heuristic methods
(mask area ratio and/or depth ratio).

FDP inference runs as a subprocess to isolate its heavy dependencies
(pytorch3d, tensorrt, etc.) from the main fitter process.

Usage:
    --init-mode fdp

Key coordinate conventions:
    - the fitter operates in P3D camera space: X-left, Y-up, Z-forward
    - FoundationPose operates in OpenCV camera space: X-right, Y-down, Z-forward
    - ob_in_cam conversion: negate ROWS 0,1 (NOT columns like c2w)
"""

import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, Optional, Set

import cv2
import numpy as np
import torch

# Default path to FoundationPose codebase
_REPO_ROOT = Path(__file__).resolve().parents[3]
FDP_CODE_DIR = str(_REPO_ROOT / 'third_party' / 'FoundationPose')
# FoundationPose refiner weights (inherited by the FDP subprocess).
os.environ.setdefault('FOUNDATIONPOSE_REFINER_DIR', str(Path(os.environ.get('SIMUSCENE_CKPT_ROOT', _REPO_ROOT / 'checkpoints')).resolve() / 'foundationpose_refiner'))

# Path to the subprocess runner scripts (same directory as this file)
FDP_RUNNER_SCRIPT = Path(__file__).parent / 'fdp_runner.py'
# Per-object FDP subprocess timeout (s); raise it on heavily loaded GPUs.
FDP_TIMEOUT_PER_OBJECT_SEC = int(os.environ.get("SIMUSCENE_FDP_TIMEOUT_PER_OBJECT_SEC", "240"))


# ============================================================================
# Compose / Decompose ObjectState <-> FDP pose
# ============================================================================

def _compose_ob_in_cam_p3d(obj_state) -> np.ndarray:
    """Compose ObjectState into ob_in_cam (P3D convention, original mesh frame).

    ObjectState gives: v_cam_p3d = R @ (v_canonical * s) + t = R @ v_scaled + t
    So ob_in_cam_p3d = [R, t; 0, 1]

    Returns:
        (4,4) numpy float32
    """
    R = obj_state.get_rotation_matrix().detach().cpu().numpy()  # (3,3)
    t = obj_state.translation.detach().cpu().numpy()  # (3,)

    ob_in_cam = np.eye(4, dtype=np.float32)
    ob_in_cam[:3, :3] = R
    ob_in_cam[:3, 3] = t
    return ob_in_cam


def _decompose_fdp_result(
    ob_in_cam_p3d: np.ndarray,
    obj_state,
    device: torch.device,
):
    """Apply FDP refined ob_in_cam (P3D convention) to ObjectState.

    Only updates rotation_6d and translation. Scale remains unchanged.
    """
    from fitter_utils import matrix_to_rotation_6d

    R_new = ob_in_cam_p3d[:3, :3].astype(np.float32)
    t_new = ob_in_cam_p3d[:3, 3].astype(np.float32)

    with torch.no_grad():
        R_tensor = torch.tensor(R_new, dtype=torch.float32, device=device)
        rot_6d = matrix_to_rotation_6d(R_tensor.unsqueeze(0)).squeeze(0)
        obj_state.rotation_6d.data = rot_6d
        obj_state.translation.data = torch.tensor(t_new, dtype=torch.float32, device=device)


# ============================================================================
# Subprocess Caller
# ============================================================================

def _build_fdp_input_data(object_states, rgb, depth, K, n_iter, obj_ids=None):
    """Build input npz data dict for a set of objects."""
    if obj_ids is None:
        obj_ids = sorted(object_states.keys())
    input_data = {
        'rgb': rgb,
        'depth': depth.astype(np.float32),
        'K': K.astype(np.float32),
        'n_iter': np.array(n_iter, dtype=np.int32),
        'obj_ids': np.array(obj_ids, dtype=np.int32),
    }
    for obj_id in obj_ids:
        obj_state = object_states[obj_id]
        s = obj_state.get_scale().detach().cpu().numpy()
        scaled_verts = obj_state.canonical_verts.detach().cpu().numpy() * s
        faces = obj_state.canonical_faces.detach().cpu().numpy()
        pose_p3d = _compose_ob_in_cam_p3d(obj_state)
        input_data[f'obj_{obj_id}_verts'] = scaled_verts.astype(np.float32)
        input_data[f'obj_{obj_id}_faces'] = faces.astype(np.int32)
        input_data[f'obj_{obj_id}_pose_p3d'] = pose_p3d
    return input_data


def _launch_fdp_worker(worker_idx, obj_ids, object_states, rgb, depth, K, n_iter,
                       python_exe, fdp_code_dir, debug_dir, gpu, tmpdir):
    """Launch a single FDP subprocess for a chunk of objects. Returns (worker_idx, output_data) or raises."""
    input_path = Path(tmpdir) / f'fdp_input_{worker_idx}.npz'
    output_path = Path(tmpdir) / f'fdp_output_{worker_idx}.npz'

    input_data = _build_fdp_input_data(object_states, rgb, depth, K, n_iter, obj_ids)
    np.savez(input_path, **input_data)

    cmd = [
        python_exe, str(FDP_RUNNER_SCRIPT),
        '--input', str(input_path),
        '--output', str(output_path),
        '--fdp_code_dir', fdp_code_dir,
        '--gpu', str(gpu),
    ]
    if debug_dir is not None:
        cmd.extend(['--debug_dir', str(debug_dir)])

    n_obj = len(obj_ids)
    timeout_sec = max(600, n_obj * FDP_TIMEOUT_PER_OBJECT_SEC)

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
    return worker_idx, result, output_path


# Objects are split across parallel refiner subprocesses on the same GPU; each worker loads
# the refiner (~5 s, ~200 MB VRAM) and runs independently.
FDP_PARALLEL_THRESHOLD = 2  # parallelize when >2 objects (refiner load ~5s overhead per worker)
FDP_MAX_WORKERS = 8  # max parallel FDP subprocesses on same GPU


def _call_fdp_subprocess(
    object_states: dict,
    rgb: np.ndarray,
    depth: np.ndarray,
    K: np.ndarray,
    n_iter: int,
    python_exe: str,
    fdp_code_dir: str,
    debug_dir: Optional[Path] = None,
    gpu: int = 0,
    max_workers: int = FDP_MAX_WORKERS,
) -> dict:
    """Call fdp_runner.py as subprocess and return refined poses.

    When there are many objects (> FDP_PARALLEL_THRESHOLD), splits them into
    chunks and runs multiple subprocesses in parallel for ~Nx speedup.

    Args:
        object_states: Dict[obj_id, ObjectState]
        rgb: (H,W,3) uint8
        depth: (H,W) float32
        K: (3,3) float32
        n_iter: int
        python_exe: Path to python executable (simuscene-sim env)
        fdp_code_dir: Path to FoundationPose codebase
        debug_dir: Optional debug output dir
        gpu: GPU index
        max_workers: Max parallel FDP subprocesses (default FDP_MAX_WORKERS = 8)

    Returns:
        dict with keys:
            obj_{id}_refined_p3d: (4,4) float32
            obj_{id}_model_center: (3,) float32
    """
    n_objects = len(object_states)
    all_obj_ids = sorted(object_states.keys())

    # Decide parallelism
    if n_objects <= FDP_PARALLEL_THRESHOLD:
        n_workers = 1
    else:
        n_workers = min(max_workers, (n_objects + FDP_PARALLEL_THRESHOLD - 1) // FDP_PARALLEL_THRESHOLD)

    with tempfile.TemporaryDirectory(prefix='fdp_') as tmpdir:
        if n_workers == 1:
            # Single subprocess (original path)
            input_path = Path(tmpdir) / 'fdp_input.npz'
            output_path = Path(tmpdir) / 'fdp_output.npz'

            input_data = _build_fdp_input_data(object_states, rgb, depth, K, n_iter)
            np.savez(input_path, **input_data)

            cmd = [
                python_exe, str(FDP_RUNNER_SCRIPT),
                '--input', str(input_path),
                '--output', str(output_path),
                '--fdp_code_dir', fdp_code_dir,
                '--gpu', str(gpu),
            ]
            if debug_dir is not None:
                cmd.extend(['--debug_dir', str(debug_dir)])

            timeout_sec = max(600, n_objects * FDP_TIMEOUT_PER_OBJECT_SEC)
            print(f"  [FDP] Launching subprocess: {' '.join(cmd[:4])} ... "
                  f"({n_objects} objs, timeout={timeout_sec}s)")
            t0 = time.time()

            result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
            elapsed = time.time() - t0

            if result.stdout:
                for line in result.stdout.strip().split('\n'):
                    print(f"  [FDP-sub] {line}")
            if result.stderr:
                for line in result.stderr.strip().split('\n'):
                    if line.strip():
                        logging.warning(f"  [FDP-sub stderr] {line}")
            if result.returncode != 0:
                raise RuntimeError(
                    f"FDP subprocess failed (rc={result.returncode}, {elapsed:.1f}s).\n"
                    f"stderr: {result.stderr[-2000:]}"
                )

            print(f"  [FDP] Subprocess finished ({elapsed:.1f}s)")
            output_data = dict(np.load(output_path, allow_pickle=True))
            return output_data

        # === Parallel mode: split objects into chunks ===
        chunk_size = (n_objects + n_workers - 1) // n_workers
        chunks = [all_obj_ids[i:i + chunk_size] for i in range(0, n_objects, chunk_size)]
        n_workers = len(chunks)  # actual number of chunks

        print(f"  [FDP] Parallel mode: {n_workers} workers × ~{chunk_size} objs each "
              f"({n_objects} total)")
        t0 = time.time()

        from concurrent.futures import ThreadPoolExecutor, as_completed

        merged_output = {}
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            futures = {}
            for wi, chunk_ids in enumerate(chunks):
                future = executor.submit(
                    _launch_fdp_worker, wi, chunk_ids, object_states,
                    rgb, depth, K, n_iter,
                    python_exe, fdp_code_dir, debug_dir, gpu, tmpdir,
                )
                futures[future] = (wi, chunk_ids)

            for future in as_completed(futures):
                wi, chunk_ids = futures[future]
                worker_idx, result, output_path = future.result()

                if result.stdout:
                    for line in result.stdout.strip().split('\n'):
                        print(f"  [FDP-w{worker_idx}] {line}")
                if result.stderr:
                    for line in result.stderr.strip().split('\n'):
                        if line.strip():
                            logging.warning(f"  [FDP-w{worker_idx} stderr] {line}")
                if result.returncode != 0:
                    raise RuntimeError(
                        f"FDP worker {worker_idx} failed (rc={result.returncode}).\n"
                        f"stderr: {result.stderr[-2000:]}"
                    )

                chunk_data = dict(np.load(output_path, allow_pickle=True))
                merged_output.update(chunk_data)
                print(f"  [FDP-w{worker_idx}] Done ({len(chunk_ids)} objs)")

        elapsed = time.time() - t0
        print(f"  [FDP] All {n_workers} workers finished ({elapsed:.1f}s)")
        return merged_output


def _compute_rotation_angle_diff(R1: np.ndarray, R2: np.ndarray) -> float:
    """Compute rotation angle difference in degrees between two rotation matrices."""
    R_diff = R1.T @ R2
    trace = np.clip((np.trace(R_diff) - 1) / 2, -1.0, 1.0)
    return float(np.degrees(np.arccos(trace)))


def _compute_mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Compute IoU between two binary masks."""
    a = mask_a > 0.5
    b = mask_b > 0.5
    intersection = (a & b).sum()
    union = (a | b).sum()
    if union == 0:
        return 0.0
    return float(intersection / union)


def _create_before_after_viz(
    obj_id: int,
    gt_mask: np.ndarray,
    rendered_mask_before: np.ndarray,
    rendered_mask_after: np.ndarray,
    rot_delta_deg: float,
    trans_delta: float,
) -> np.ndarray:
    """Create before/after comparison visualization."""
    H, W = gt_mask.shape[:2]

    def _make_panel(gt_binary, rend_mask, label):
        viz = np.zeros((H, W, 3), dtype=np.uint8)
        gt_bool = gt_binary > 0
        rend_bool = rend_mask > 0.5

        viz[gt_bool, 1] = 128
        viz[rend_bool, 2] = 128
        overlap = gt_bool & rend_bool
        viz[overlap] = [0, 200, 200]

        contours_gt, _ = cv2.findContours(gt_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours_rend, _ = cv2.findContours(rend_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(viz, contours_gt, -1, (0, 255, 0), 1)
        cv2.drawContours(viz, contours_rend, -1, (255, 255, 255), 1)
        cv2.putText(viz, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        return viz

    gt_binary = (gt_mask == obj_id).astype(np.uint8) if gt_mask.max() > 1 else gt_mask.astype(np.uint8)

    panel_before = _make_panel(gt_binary, rendered_mask_before, "BEFORE")
    panel_after = _make_panel(gt_binary, rendered_mask_after, "AFTER")
    combined = np.concatenate([panel_before, panel_after], axis=1)

    info = f"obj_{obj_id} | rot: {rot_delta_deg:.2f}deg | trans: {trans_delta:.4f}"
    cv2.putText(combined, info, (10, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    return combined


# ============================================================================
# Multi-view Before/After Overlay Visualization
# ============================================================================

# Distinct colors for up to 20 objects (BGR for cv2)
_OBJ_COLORS_BGR = [
    (0, 200, 0), (200, 0, 0), (0, 0, 200), (200, 200, 0), (200, 0, 200),
    (0, 200, 200), (255, 128, 0), (128, 0, 255), (0, 255, 128), (255, 0, 128),
    (128, 255, 0), (0, 128, 255), (255, 128, 128), (128, 255, 128), (128, 128, 255),
    (200, 200, 200), (100, 100, 0), (0, 100, 100), (100, 0, 100), (50, 150, 200),
]


def _project_mesh_silhouette(verts_cam: np.ndarray, faces: np.ndarray,
                              K: np.ndarray, img_hw: tuple) -> np.ndarray:
    """Rasterize mesh silhouette via triangle projection.

    Args:
        verts_cam: (V, 3) in camera space (OpenCV: X-right, Y-down, Z-forward)
        faces: (F, 3) int face indices
        K: (3, 3) intrinsics
        img_hw: (H, W) image size

    Returns:
        (H, W) uint8 mask (255 = mesh, 0 = background)
    """
    H, W = img_hw
    proj = (K @ verts_cam.T).T  # (V, 3)
    depth = proj[:, 2]
    # Avoid division by zero
    valid_depth = depth > 0.01
    proj_2d = np.zeros((len(proj), 2), dtype=np.float32)
    proj_2d[valid_depth] = proj[valid_depth, :2] / proj[valid_depth, 2:3]

    mask = np.zeros((H, W), dtype=np.uint8)
    for face in faces:
        if not np.all(valid_depth[face]):
            continue
        pts = proj_2d[face].astype(np.int32)
        cv2.fillConvexPoly(mask, pts, 255)
    return mask


def _render_multiview_fdp_overlay(
    object_verts_world: Dict[int, np.ndarray],
    object_faces: Dict[int, np.ndarray],
    rgb_input: np.ndarray,
    K_input: np.ndarray,
    novel_views: list,
    max_side: int = 768,
) -> np.ndarray:
    """Render mesh silhouettes overlaid on input + novel view images.

    All world verts are in P3D convention (X-left, Y-up, Z-forward).
    Novel view extrinsics are OpenCV w2c (3x4 or 4x4).

    Args:
        object_verts_world: {obj_id: (V, 3) world verts in P3D}
        object_faces: {obj_id: (F, 3) face indices}
        rgb_input: (H, W, 3) input view RGB
        K_input: (3, 3) input intrinsics
        novel_views: list of dicts with 'rgb', 'K', 'extrinsic', 'name'
        max_side: max side for output panels

    Returns:
        (H_panel, W_total, 3) uint8 BGR image: [Input | NV1 | NV2 | ...]
    """
    F_mat = np.array([-1.0, -1.0, 1.0])  # P3D → OpenCV sign flip (per-axis)

    def _make_panel(rgb, K, w2c_cv=None, label=""):
        """Project all objects onto one view."""
        h, w = rgb.shape[:2]
        scale = min(max_side / max(h, w), 1.0)
        if scale < 1.0:
            hr, wr = int(h * scale), int(w * scale)
            rgb_s = cv2.resize(rgb, (wr, hr), interpolation=cv2.INTER_LINEAR)
            K_s = K.copy()
            K_s[0, :] *= wr / w
            K_s[1, :] *= hr / h
        else:
            hr, wr = h, w
            rgb_s = rgb.copy()
            K_s = K.copy()

        # Convert RGB to BGR for cv2
        panel = cv2.cvtColor(rgb_s, cv2.COLOR_RGB2BGR)

        for i, (obj_id, verts_p3d) in enumerate(sorted(object_verts_world.items())):
            # P3D world → OpenCV world
            verts_cv = verts_p3d * F_mat  # (V, 3)

            if w2c_cv is not None:
                # Transform to novel view camera
                ext = w2c_cv
                if ext.shape[0] == 3:
                    ext4 = np.eye(4, dtype=ext.dtype)
                    ext4[:3, :] = ext
                    ext = ext4
                verts_h = np.hstack([verts_cv, np.ones((len(verts_cv), 1))])
                verts_cam = (ext @ verts_h.T).T[:, :3]
            else:
                verts_cam = verts_cv

            faces = object_faces[obj_id]
            silhouette = _project_mesh_silhouette(verts_cam, faces, K_s, (hr, wr))

            color = _OBJ_COLORS_BGR[i % len(_OBJ_COLORS_BGR)]
            # Semi-transparent fill
            mask_bool = silhouette > 0
            overlay = panel.copy()
            overlay[mask_bool] = color
            panel = cv2.addWeighted(panel, 0.6, overlay, 0.4, 0)

            # Contour
            contours, _ = cv2.findContours(silhouette, cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(panel, contours, -1, color, 2)

        if label:
            cv2.putText(panel, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (255, 255, 255), 2)
        return panel

    # Build panels: input + novel views
    panels = [_make_panel(rgb_input, K_input, w2c_cv=None, label="Input")]
    for nv in novel_views or []:
        panels.append(_make_panel(nv['rgb'], nv['K'],
                                  w2c_cv=nv['extrinsic'],
                                  label=nv.get('name', '')))

    # Resize all panels to same height
    target_h = panels[0].shape[0]
    resized = []
    for p in panels:
        if p.shape[0] != target_h:
            scale_p = target_h / p.shape[0]
            p = cv2.resize(p, (int(p.shape[1] * scale_p), target_h),
                           interpolation=cv2.INTER_LINEAR)
        resized.append(p)

    return np.concatenate(resized, axis=1)


def _generate_multiview_overlay(
    object_states: Dict,
    post_align_rotations: Dict,
    post_align_translations: Dict,
    post_align_scales: Dict,
    rgb: np.ndarray,
    K: np.ndarray,
    novel_views: list,
    fdp_debug_dir: Path,
    pre_align_rotations: Optional[Dict] = None,
    pre_align_translations: Optional[Dict] = None,
    pre_align_scales: Optional[Dict] = None,
):
    """Generate 3-row FDP multiview overlay (PRE-ALIGN | POST-ALIGN | POST-FDP).

    If pre_align_* dicts are not provided, falls back to a 2-row overlay
    (POST-ALIGN aka "BEFORE FDP" | POST-FDP).

    Works with both fresh runs (dicts of numpy arrays) and cached runs
    (dicts of lists from JSON, possibly keyed by str).
    """
    from fitter_utils import rotation_6d_to_matrix as _rot6d_to_mat

    try:
        obj_faces = {}
        for obj_id, obj_state in object_states.items():
            obj_faces[obj_id] = obj_state.canonical_faces.cpu().numpy()

        # Keys may be int (fresh run) or str (cached JSON) — try both.
        def _get(d, obj_id):
            if obj_id in d:
                return d[obj_id]
            return d[str(obj_id)]

        def _world_verts_from_state(rot_dict, trans_dict, scale_dict):
            verts = {}
            for obj_id, obj_state in object_states.items():
                rot6d = np.array(_get(rot_dict, obj_id), dtype=np.float32)
                R = _rot6d_to_mat(torch.tensor(rot6d).unsqueeze(0)).squeeze(0).numpy()
                t = np.array(_get(trans_dict, obj_id), dtype=np.float32)
                s = np.exp(float(_get(scale_dict, obj_id)))
                canon = obj_state.canonical_verts.cpu().numpy()
                verts[obj_id] = (R @ (canon * s).T).T + t
            return verts

        # Build stage list: (label, color BGR, world verts dict).
        stages = []
        have_pre = (pre_align_rotations and pre_align_translations and pre_align_scales)
        if have_pre:
            try:
                verts_pre = _world_verts_from_state(
                    pre_align_rotations, pre_align_translations, pre_align_scales)
                stages.append(("PRE-ALIGN", (0, 0, 255), verts_pre))   # red
            except KeyError:
                # Old cached JSON without pre_align — skip pre row.
                have_pre = False

        verts_post_align = _world_verts_from_state(
            post_align_rotations, post_align_translations, post_align_scales)
        stages.append(("POST-ALIGN", (0, 255, 255), verts_post_align))  # yellow

        verts_post_fdp = {}
        for obj_id, obj_state in object_states.items():
            verts_post_fdp[obj_id] = obj_state.get_world_verts().detach().cpu().numpy()
        stages.append(("POST-FDP", (0, 255, 0), verts_post_fdp))         # green

        # Render each stage as one row.
        rendered_rows = []
        for label, color, verts_dict in stages:
            row = _render_multiview_fdp_overlay(
                verts_dict, obj_faces, rgb, K, novel_views, max_side=768)
            cv2.putText(row, label, (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
            rendered_rows.append(row)

        # Match widths (in case label rows had different widths somehow).
        w_max = max(r.shape[1] for r in rendered_rows)
        for i, row in enumerate(rendered_rows):
            if row.shape[1] < w_max:
                pad = np.zeros((row.shape[0], w_max - row.shape[1], 3), dtype=np.uint8)
                rendered_rows[i] = np.concatenate([row, pad], axis=1)

        grid_mv = np.concatenate(rendered_rows, axis=0)
        fdp_debug_dir.mkdir(parents=True, exist_ok=True)
        mv_viz_path = fdp_debug_dir / 'multiview_before_after.jpg'
        cv2.imwrite(str(mv_viz_path), grid_mv, [cv2.IMWRITE_JPEG_QUALITY, 90])
        n_rows = len(stages)
        print(f"  [FDP-MV] Saved {n_rows}-row multiview overlay: {mv_viz_path}")
    except Exception as e:
        print(f"  [FDP-MV] Multiview overlay viz failed: {e}")
        import traceback; traceback.print_exc()


# ============================================================================
# Scale Adjustment (runs in main process, no FDP deps needed)
# ============================================================================

def _compute_depth_ratio_scale(
    obj_state,
    depth_map: np.ndarray,
    gt_mask: np.ndarray,
    obj_id: int,
    rendered_mask: np.ndarray,
    trim_ratio: float = 0.25,
) -> float:
    """Compute scale adjustment using depth ratio.

    Compare median mesh depth vs median GT depth in the overlap region.
    Returns log-scale delta.
    """
    gt_binary = (gt_mask == obj_id).astype(np.uint8) if gt_mask.max() > 1 else gt_mask.astype(np.uint8)
    rend_binary = (rendered_mask > 0.5).astype(np.uint8)

    overlap = (gt_binary > 0) & (rend_binary > 0) & (depth_map > 0)
    if overlap.sum() < 100:
        return 0.0

    gt_depths = depth_map[overlap]
    sorted_gt = np.sort(gt_depths)
    n = len(sorted_gt)
    trim = int(n * trim_ratio)
    gt_median = np.median(sorted_gt[trim:n - trim]) if trim * 2 < n else np.median(gt_depths)

    with torch.no_grad():
        world_verts = obj_state.get_world_verts()
        mesh_depth = world_verts[:, 2].cpu().numpy()
        sorted_mesh = np.sort(mesh_depth)
        n_mesh = len(sorted_mesh)
        trim_mesh = int(n_mesh * 0.1)
        mesh_median = np.median(sorted_mesh[trim_mesh:n_mesh - trim_mesh]) if trim_mesh * 2 < n_mesh else np.median(mesh_depth)

    if mesh_median < 0.01:
        return 0.0

    depth_ratio = np.clip(gt_median / mesh_median, 0.5, 2.0)
    return float(np.log(depth_ratio))


# ============================================================================
# Multi-view Novel View Loading
# ============================================================================

def _load_novel_views_for_fdp(data_loader, K_input: np.ndarray, input_rgb_hw: tuple = None):
    """Load novel views (NVS images + camera parameters) for multiview FDP.

    Uses mv_fdp_camera_utils.load_camera_context if available, otherwise
    loads directly from the scene directory structure.

    Args:
        data_loader: DataLoader instance with scene_dir attribute
        K_input: (3,3) input intrinsics (MoGe — used as fallback only)
        input_rgb_hw: (H, W) of input RGB image, for resizing Pi3 depth to match

    Returns:
        (novel_views, input_override) where:
          novel_views: list of dicts with keys: rgb, depth, K, extrinsic, name
          input_override: dict with 'K', 'depth', 'source' for Pi3-consistent
                          input view, or None if unavailable.
    """
    scene_dir = Path(data_loader.scene_dir)

    # Try loading camera context (auto-detects intrinsics source)
    try:
        # Add scripts dir to path for the import
        scripts_dir = Path(__file__).resolve().parents[1]  # fitter/ (mv_fdp_camera_utils.py)
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        from mv_fdp_camera_utils import load_camera_context

        data_cfg = data_loader.config.get('data', {})
        stage_dir_name = data_cfg.get('stage_dir_name', 'stage2_input')
        cam = load_camera_context(
            scene_dir,
            stage_dir=stage_dir_name,
            mesh_source=data_cfg.get('mesh_source', 'meshes_mv'),
            pose_source=data_cfg.get('nvs_pose_source', 'pi3'),
        )
        novel_views = []
        for vname, vdata in cam['novel_views'].items():
            # scene_dir from data_loader is already the stage dir (e.g. .../stage2_input_v2)
            nvs_img_path = scene_dir / "_nvs_videos" / vname / "images" / "0001.png"
            if not nvs_img_path.exists():
                continue
            nvs_rgb = cv2.cvtColor(cv2.imread(str(nvs_img_path)), cv2.COLOR_BGR2RGB)

            # Load visibility + per-obj 2D masks from tracked_masks.torch.
            # Per-obj masks are passed downstream (MV runner) for per-view
            # per-obj Chamfer scoring during inner-K selection.
            visible_obj_ids = None
            per_obj_mask: dict[int, np.ndarray] = {}
            mask_path = scene_dir / "_nvs_videos" / vname / "masks" / "tracked_masks.torch"
            if mask_path.exists():
                try:
                    mask_data = torch.load(mask_path, map_location='cpu')
                    masks = mask_data['masks']
                    # Frame 1 = NVS frame (0 = input copy)
                    nvs_mask = masks[1] if masks.shape[0] > 1 else masks[0]
                    nvs_mask_np = nvs_mask.numpy() if hasattr(nvs_mask, 'numpy') else nvs_mask
                    visible_obj_ids = set()
                    for inst_id in mask_data.get('instance_ids', []):
                        inst_int = int(inst_id)
                        binary = (nvs_mask_np == inst_id).astype(np.uint8)
                        if binary.sum() > 0:
                            visible_obj_ids.add(inst_int)
                            per_obj_mask[inst_int] = binary
                    logging.info(f"  [FDP] View '{vname}' visibility: "
                                 f"{sorted(visible_obj_ids)} (of {mask_data.get('instance_ids', [])})")
                except Exception as e:
                    logging.warning(f"  [FDP] Failed to load masks for '{vname}': {e}")

            novel_views.append({
                'rgb': nvs_rgb,
                'depth': vdata['depth'],
                'K': vdata['K'],
                'extrinsic': vdata['extrinsic'],
                'name': vname,
                'visible_obj_ids': visible_obj_ids,
                'per_obj_mask': per_obj_mask,
            })

        # Build input view override so input view uses Pi3-consistent K + depth
        input_override = None
        if novel_views:
            pi3_depth = cam['input_depth']   # at Pi3 native resolution (e.g. 1024x1024)
            pi3_K = cam['K_input'].copy()    # rescaled to img_hw by load_camera_context

            # Resize Pi3 depth to input RGB resolution so K and depth are consistent
            if input_rgb_hw is not None:
                tgt_h, tgt_w = input_rgb_hw
                src_h, src_w = pi3_depth.shape
                if (src_h, src_w) != (tgt_h, tgt_w):
                    pi3_depth = cv2.resize(pi3_depth, (tgt_w, tgt_h),
                                           interpolation=cv2.INTER_LINEAR)

            input_override = {
                'K': pi3_K.astype(np.float64),
                'depth': pi3_depth.astype(np.float32),
                'source': cam['source'],
            }
            print(f"  [FDP-MV] Loaded {len(novel_views)} novel views via camera_context "
                  f"(source={cam['source']})")
            print(f"  [FDP-MV] Input override: K_fx={pi3_K[0,0]:.1f}, "
                  f"depth={pi3_depth.shape}")
        return novel_views, input_override

    except Exception as e:
        logging.warning(f"  [FDP-MV] Failed to load camera context: {e}")
        return [], None


# ============================================================================
# Main Entry Point
# ============================================================================

def run_fdp_initialization(
    object_states: Dict[int, 'ObjectState'],
    input_camera: 'CameraData',
    input_depth: np.ndarray,
    input_intrinsics: np.ndarray,
    config: dict,
    output_dir: Path,
    device: torch.device,
    render_size: int = 512,
    gemini_depth: Optional[np.ndarray] = None,
    gemini_mask: Optional[np.ndarray] = None,
    gemini_obj_ids: Optional[Set[int]] = None,
    gemini_rgb: Optional[np.ndarray] = None,
    data_loader=None,
    skip_viz: bool = False,
    pre_align_snapshot: Optional[Dict] = None,
    per_view_states: Optional[Dict] = None,
) -> Dict[int, np.ndarray]:
    """FDP-based initialization: neural render-and-compare refinement.

    Runs FDP PoseRefinePredictor as a subprocess to avoid dependency conflicts.
    Adjusts rotation + translation (default init only adjusts translation).

    Returns:
        cumulative_offsets: Dict[obj_id, (3,) translation offset applied]
    """
    from initialization import (
        DepthMaskInitializer,
        _compute_scale_adjustment,
        _create_grid_image,
        _resize_to_max_side,
    )
    from fitter_utils import matrix_to_rotation_6d

    # === Config ===
    fdp_code_dir = config.get('fdp_code_dir', FDP_CODE_DIR)
    n_iter = config.get('fdp_refine_iterations', 10)
    phase3_n_iter = config.get('fdp_phase3_iterations', 20)
    scale_method = config.get('fdp_scale_method', 'both')
    save_result = config.get('save_result', True)
    load_if_exists = config.get('load_if_exists', True)
    scale_enabled = config.get('scale_enabled', True)
    scale_lr = config.get('scale_lr', 0.1)
    scale_min = config.get('scale_min', 0.5)
    scale_max = config.get('scale_max', 2.0)
    # Python executable for subprocess (default: same as current)
    python_exe = config.get('fdp_python_exe', sys.executable)
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES', config.get('fdp_gpu', 0))
    # Multiview settings
    fdp_mode = config.get('fdp_mode', 'single')  # 'single' or 'multiview'
    fdp_strategy = config.get('fdp_strategy', 'average')  # MV fusion strategy
    # Fusion config
    fuse_method = config.get('fuse_method', None)
    fuse_sync = config.get('fuse_sync', None)
    fuse_relative = config.get('fuse_relative', False)
    fuse_nv_synced = config.get('fuse_nv_synced', 'off')
    # Accept a boolean and convert it to a string
    if fuse_nv_synced is True:
        fuse_nv_synced = 'distribute'
    elif fuse_nv_synced is False:
        fuse_nv_synced = 'off'
    fuse_axis = config.get('fuse_axis', None)
    fuse_damping = config.get('fuse_damping', None)
    fuse_iter_k = config.get('fuse_iter_k', None)
    fuse_rot = config.get('fuse_rot', None)
    log_crops = config.get('log_crops', False)
    rel_anchor_warmup_iters = int(config.get('rel_anchor_warmup_iters', 20))
    triangulate_input_weight = float(config.get('triangulate_input_weight', 2.0))
    # Force per-object refinement video even when fitter viz is disabled.
    fdp_render_video = bool(config.get('fdp_render_video', False))

    # --fdp-strategy triangulate|triangulate-joint is an alias for the
    # corresponding --fuse-method (with the 'average' strategy).
    if fdp_strategy in ('triangulate', 'triangulate-joint'):
        if fuse_method is None:
            fuse_method = fdp_strategy
        fdp_strategy = 'average'

    use_v2 = (
        any(x is not None for x in [fuse_method, fuse_sync, fuse_axis, fuse_damping, fuse_iter_k, fuse_rot])
        or fuse_relative
    )

    gemini_obj_ids = gemini_obj_ids or set()

    # === Output directories ===
    init_dir = output_dir / 'initialization'
    init_dir.mkdir(parents=True, exist_ok=True)
    init_file = init_dir / 'initialization.json'

    fdp_debug_dir = init_dir / 'fdp_debug'
    fdp_debug_dir.mkdir(parents=True, exist_ok=True)
    viz_dir = init_dir / 'viz'
    viz_dir.mkdir(parents=True, exist_ok=True)

    # fdp_runner debug mode is very expensive (per-iteration rendering + mp4 writing).
    # Respect skip_viz by disabling subprocess debug outputs entirely, unless the user
    # explicitly requested per-object refinement video via --fdp-render-video.
    if fdp_render_video:
        fdp_subprocess_debug_dir = fdp_debug_dir
        if skip_viz:
            print(f"  [FDP] --fdp-render-video forces subprocess debug outputs "
                  f"even though skip_viz=True ({fdp_debug_dir})")
    else:
        fdp_subprocess_debug_dir = None if skip_viz else fdp_debug_dir

    # === Try to load cached results ===
    if load_if_exists and init_file.exists():
        print(f"  Loading existing FDP initialization from {init_file}")
        with open(init_file, 'r') as f:
            init_data = json.load(f)

        if init_data.get('init_mode') != 'fdp':
            print(f"  [WARN] Cached init has mode '{init_data.get('init_mode')}', not 'fdp'. Re-running.")
        else:
            for obj_id_str, offset_list in init_data['offsets'].items():
                obj_id = int(obj_id_str)
                if obj_id in object_states:
                    offset = np.array(offset_list, dtype=np.float32)
                    with torch.no_grad():
                        object_states[obj_id].translation.data += torch.tensor(
                            offset, dtype=torch.float32, device=device,
                        )

            if 'adjusted_scales' in init_data:
                for obj_id_str, scale_list in init_data['adjusted_scales'].items():
                    obj_id = int(obj_id_str)
                    if obj_id in object_states:
                        adjusted_scale = np.array(scale_list, dtype=np.float32)
                        if object_states[obj_id].isotropic_scale:
                            adjusted_scale = np.array([adjusted_scale.mean()])
                        with torch.no_grad():
                            object_states[obj_id].log_bbox_scale.data = torch.tensor(
                                adjusted_scale, dtype=torch.float32, device=device,
                            )

            if 'adjusted_rotations' in init_data:
                for obj_id_str, rot6d_list in init_data['adjusted_rotations'].items():
                    obj_id = int(obj_id_str)
                    if obj_id in object_states:
                        with torch.no_grad():
                            object_states[obj_id].rotation_6d.data = torch.tensor(
                                np.array(rot6d_list, dtype=np.float32),
                                dtype=torch.float32, device=device,
                            )

            for obj_id in object_states:
                obj_state = object_states[obj_id]
                obj_state.adjusted_translation = obj_state.translation.detach().cpu().numpy().copy()
                obj_state.adjusted_log_bbox_scale = obj_state.log_bbox_scale.detach().cpu().numpy().copy()
                obj_state.adjusted_rotation_6d = obj_state.rotation_6d.detach().cpu().numpy().copy()

            print(f"  Applied saved FDP initialization to {len(init_data['offsets'])} objects")

            # Generate multiview overlay if missing (always, regardless of fdp_mode / skip_viz)
            mv_viz_path = fdp_debug_dir / 'multiview_before_after.jpg'
            if (not mv_viz_path.exists() and data_loader is not None):
                print(f"  [FDP-MV] Generating multiview overlay from cached data...")
                try:
                    _img_path = data_loader.get_input_image_path()
                    _rgb = cv2.cvtColor(cv2.imread(str(_img_path)), cv2.COLOR_BGR2RGB)
                    _H_rgb, _W_rgb = _rgb.shape[:2]
                    # K/depth source already resolved by main.py — use caller's input_intrinsics/input_depth.
                    _K = input_intrinsics.copy()
                    _novel_views, _ = _load_novel_views_for_fdp(
                        data_loader, _K, input_rgb_hw=(_H_rgb, _W_rgb))
                    _H_d, _W_d = input_depth.shape if input_depth is not None else (_H_rgb, _W_rgb)
                    if (_H_rgb, _W_rgb) != (_H_d, _W_d):
                        _rgb = cv2.resize(_rgb, (_W_d, _H_d), interpolation=cv2.INTER_LINEAR)
                    _generate_multiview_overlay(
                        object_states,
                        init_data.get('post_align_rotations', {}),
                        init_data.get('post_align_translations', {}),
                        init_data.get('post_align_scales', {}),
                        _rgb, _K, _novel_views or [], fdp_debug_dir,
                        pre_align_rotations=init_data.get('pre_align_rotations', {}),
                        pre_align_translations=init_data.get('pre_align_translations', {}),
                        pre_align_scales=init_data.get('pre_align_scales', {}))
                except Exception as e:
                    print(f"  [FDP-MV] Cached multiview overlay failed: {e}")
                    import traceback; traceback.print_exc()

            return {
                int(k): np.array(v, dtype=np.float32)
                for k, v in init_data['offsets'].items()
            }

    # === Load RGB image ===
    if data_loader is None:
        raise ValueError("data_loader is required for FDP initialization (need RGB image)")

    input_image_path = data_loader.get_input_image_path()
    print(f"  [FDP] Loading input image from {input_image_path}")
    rgb = cv2.imread(str(input_image_path))
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    H_rgb, W_rgb = rgb.shape[:2]

    K = input_intrinsics.copy()

    # Load novel views (used for MV fusion + before/after overlay viz).
    # K/depth source-of-truth is decided by main.py (mesh_source-aware) and
    # passed in via input_intrinsics/input_depth — no per-mode override here.
    novel_views = None
    try:
        novel_views, _ = _load_novel_views_for_fdp(
            data_loader, K, input_rgb_hw=(H_rgb, W_rgb))
    except Exception as e:
        print(f"  [FDP-MV] Failed to load novel views for viz: {e}")
        novel_views = None

    if fdp_mode != 'single':
        raise ValueError(f"Only fdp_mode='single' is supported in this release (got {fdp_mode!r})")
    if fdp_mode == 'multiview' and not novel_views:
        print("  [FDP-MV] No novel views found, falling back to single-view")
        fdp_mode = 'single'
        # Triangulate/MV selection requires >=1 novel view — if a scene
        # only ships the input view we silently degrade to SV-FDP here.

    H_depth, W_depth = input_depth.shape
    if (H_rgb, W_rgb) != (H_depth, W_depth):
        print(f"  [FDP] Resizing RGB from {W_rgb}x{H_rgb} to {W_depth}x{H_depth}")
        rgb = cv2.resize(rgb, (W_depth, H_depth), interpolation=cv2.INTER_LINEAR)

    # Resize GT mask to depth resolution
    gt_mask = input_camera.gt_mask
    W_cam, H_cam = input_camera.image_size
    if (H_cam, W_cam) != (H_depth, W_depth):
        gt_mask_depth = cv2.resize(
            gt_mask.astype(np.float32), (W_depth, H_depth),
            interpolation=cv2.INTER_NEAREST,
        ).astype(np.int32)
    else:
        gt_mask_depth = gt_mask

    # Resize Gemini data
    if gemini_mask is not None:
        H_gm, W_gm = gemini_mask.shape
        if (H_gm, W_gm) != (H_depth, W_depth):
            gemini_mask_depth = cv2.resize(
                gemini_mask.astype(np.float32), (W_depth, H_depth),
                interpolation=cv2.INTER_NEAREST,
            ).astype(np.int32)
        else:
            gemini_mask_depth = gemini_mask
    else:
        gemini_mask_depth = None

    if gemini_depth is not None:
        H_gd, W_gd = gemini_depth.shape
        if (H_gd, W_gd) != (H_depth, W_depth):
            gemini_depth_resized = cv2.resize(gemini_depth, (W_depth, H_depth), interpolation=cv2.INTER_LINEAR)
        else:
            gemini_depth_resized = gemini_depth
    else:
        gemini_depth_resized = None

    # Resize Gemini RGB (empty image with Gemini objects) to depth resolution
    if gemini_rgb is not None:
        H_gr, W_gr = gemini_rgb.shape[:2]
        if (H_gr, W_gr) != (H_depth, W_depth):
            gemini_rgb_resized = cv2.resize(gemini_rgb, (W_depth, H_depth), interpolation=cv2.INTER_LINEAR)
        else:
            gemini_rgb_resized = gemini_rgb
    else:
        gemini_rgb_resized = None

    # Create a camera at depth resolution with actual depth intrinsics for mask rendering.
    # input_camera.intrinsic may use fabricated intrinsics (e.g. only_input_view mode),
    # while input_intrinsics (= depth intrinsics from MoGe) are the real ones used by FDP.
    from data_loader import CameraData
    depth_camera = CameraData(
        subvid_id='input',
        frame_idx=-1,
        c2w=input_camera.c2w.copy(),
        w2c=input_camera.w2c.copy(),
        intrinsic=K.copy(),
        image_size=(W_depth, H_depth),
        gt_mask=gt_mask_depth,
    )

    print(f"  [FDP] Input: RGB={rgb.shape}, depth={input_depth.shape}, K_fx={K[0,0]:.1f}")
    print(f"  [FDP] Mode: {fdp_mode}, {n_iter} refine iters (phase3={phase3_n_iter}), scale_method={scale_method}")
    if fdp_mode == 'multiview':
        print(f"  [FDP] MV strategy: {fdp_strategy}")
        if use_v2:
            print(f"  [FDP] V2 fusion: method={fuse_method or 'legacy'}, sync={fuse_sync or 'iterative'}, "
                  f"relative={fuse_relative}, axis={fuse_axis or 'none'}, "
                  f"damping={fuse_damping or 0.8}, iter_k={fuse_iter_k or 1}")
    if gemini_obj_ids:
        print(f"  [FDP] Gemini objects: {sorted(gemini_obj_ids)}")

    # === Store post-alignment state (= state at entry to FDP) ===
    # Note: object_states here have already been mutated by run_initial_alignment_pass.
    # If alignment was disabled, post_align == pre_align.
    post_align_translations = {}
    post_align_rotations = {}
    post_align_scales = {}
    for obj_id, obj_state in object_states.items():
        post_align_translations[obj_id] = obj_state.translation.detach().cpu().numpy().copy()
        post_align_rotations[obj_id] = obj_state.rotation_6d.detach().cpu().numpy().copy()
        post_align_scales[obj_id] = obj_state.log_bbox_scale.data.mean().item()

    # === Extract pre-alignment state from snapshot (caller-supplied) ===
    pre_align_translations = {}
    pre_align_rotations = {}
    pre_align_scales = {}
    for obj_id in object_states:
        if pre_align_snapshot is not None and obj_id in pre_align_snapshot:
            params = pre_align_snapshot[obj_id]
            pre_align_translations[obj_id] = params['translation'].cpu().numpy().copy()
            pre_align_rotations[obj_id] = params['rotation_6d'].cpu().numpy().copy()
            pre_align_scales[obj_id] = params['log_bbox_scale'].mean().item()
        else:
            # Fallback: pre = post (alignment was disabled, or snapshot missing)
            pre_align_translations[obj_id] = post_align_translations[obj_id].copy()
            pre_align_rotations[obj_id] = post_align_rotations[obj_id].copy()
            pre_align_scales[obj_id] = post_align_scales[obj_id]

    # === Setup nvdiffrast initializer for before/after mask rendering ===
    initializer = None
    if not skip_viz:
        initializer = DepthMaskInitializer(device, render_size=render_size)

    # === Step 1: FDP refinement via subprocess ===
    print(f"\n  === Phase 1: FDP Refiner (rotation + translation) ===")

    # Render BEFORE masks for all objects (skip if no viz needed)
    rendered_masks_before = {}
    if not skip_viz:
        for obj_id, obj_state in object_states.items():
            mask_before, _ = initializer.render_single_object(
                obj_id, obj_state, depth_camera, requires_grad=False,
            )
            rendered_masks_before[obj_id] = mask_before.cpu().numpy()

    # Call FDP subprocess (single-view)
    fdp_results = _call_fdp_subprocess(
        object_states=object_states,
        rgb=rgb,
        depth=input_depth,
        K=K,
        n_iter=n_iter,
        python_exe=python_exe,
        fdp_code_dir=fdp_code_dir,
        debug_dir=fdp_subprocess_debug_dir,
        gpu=gpu,
    )

    # Apply results and create visualizations
    per_obj_log = {}
    cumulative_offsets = {obj_id: np.zeros(3, dtype=np.float32) for obj_id in object_states}
    all_before_after_viz = []

    for obj_id, obj_state in object_states.items():
        is_gemini = obj_id in gemini_obj_ids
        R_before = obj_state.get_rotation_matrix().detach().cpu().numpy().copy()
        t_before = obj_state.translation.detach().cpu().numpy().copy()

        # Apply refined pose
        refined_p3d = fdp_results[f'obj_{obj_id}_refined_p3d']
        model_center = fdp_results[f'obj_{obj_id}_model_center']
        _decompose_fdp_result(refined_p3d, obj_state, device)

        R_after = obj_state.get_rotation_matrix().detach().cpu().numpy().copy()
        t_after = obj_state.translation.detach().cpu().numpy().copy()
        rot_delta_deg = _compute_rotation_angle_diff(R_before, R_after)
        trans_delta = float(np.linalg.norm(t_after - t_before))
        cumulative_offsets[obj_id] = t_after - post_align_translations[obj_id]

        tag = " [G]" if is_gemini else ""

        if skip_viz:
            print(f"    obj_{obj_id}{tag}: rot={rot_delta_deg:.2f}deg, trans={trans_delta:.4f}")
            per_obj_log[obj_id] = {
                'is_gemini': is_gemini,
                'rot_delta_deg': rot_delta_deg, 'trans_delta': trans_delta,
            }
        else:
            # Render AFTER mask
            rendered_mask_after, _ = initializer.render_single_object(
                obj_id, obj_state, depth_camera, requires_grad=False,
            )
            rendered_mask_after_np = rendered_mask_after.cpu().numpy()

            # Select GT mask for this object
            if is_gemini and gemini_mask_depth is not None:
                mask_for_obj = gemini_mask_depth
            else:
                mask_for_obj = gt_mask_depth

            # Resize all masks to render resolution for IoU + visualization
            W_target, H_target = initializer._get_target_size(*depth_camera.image_size)
            gt_mask_viz = cv2.resize(mask_for_obj.astype(np.float32), (W_target, H_target),
                                      interpolation=cv2.INTER_NEAREST).astype(np.int32)
            rend_before_viz = cv2.resize(rendered_masks_before[obj_id], (W_target, H_target),
                                          interpolation=cv2.INTER_LINEAR)
            rend_after_viz = cv2.resize(rendered_mask_after_np, (W_target, H_target),
                                         interpolation=cv2.INTER_LINEAR)

            gt_binary = (gt_mask_viz == obj_id).astype(np.uint8)
            iou_before = _compute_mask_iou(gt_binary, rend_before_viz)
            iou_after = _compute_mask_iou(gt_binary, rend_after_viz)

            print(f"    obj_{obj_id}{tag}: rot={rot_delta_deg:.2f}deg, trans={trans_delta:.4f}, "
                  f"IoU: {iou_before:.3f} -> {iou_after:.3f}")

            ba_viz = _create_before_after_viz(
                obj_id=obj_id, gt_mask=gt_mask_viz,
                rendered_mask_before=rend_before_viz, rendered_mask_after=rend_after_viz,
                rot_delta_deg=rot_delta_deg, trans_delta=trans_delta,
            )
            obj_debug_dir = fdp_debug_dir / f'obj_{obj_id}'
            obj_debug_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(obj_debug_dir / 'before_after.jpg'), ba_viz, [cv2.IMWRITE_JPEG_QUALITY, 90])
            all_before_after_viz.append(ba_viz)

            per_obj_log[obj_id] = {
                'is_gemini': is_gemini,
                'R_before': R_before.tolist(), 'R_after': R_after.tolist(),
                't_before': t_before.tolist(), 't_after': t_after.tolist(),
                'rot_delta_deg': rot_delta_deg, 'trans_delta': trans_delta,
                'iou_before': iou_before, 'iou_after': iou_after,
                'model_center': model_center.tolist(),
            }
            with open(obj_debug_dir / 'pose_log.json', 'w') as f:
                json.dump(per_obj_log[obj_id], f, indent=2)

    # Save summary grid
    if all_before_after_viz and not skip_viz:
        resized_panels = [_resize_to_max_side(v, 512) for v in all_before_after_viz]
        grid = _create_grid_image(resized_panels, n_cols=3, cell_size=512)
        cv2.imwrite(str(fdp_debug_dir / 'summary_phase1.jpg'), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])

    # === Step 2: Scale adjustment (Gemini objects only) ===
    scale_log = {}
    if scale_enabled and gemini_obj_ids:
        print(f"\n  === Phase 2: Scale Adjustment (Gemini objects, method={scale_method}) ===")

        for obj_id in sorted(gemini_obj_ids):
            if obj_id not in object_states:
                continue
            obj_state = object_states[obj_id]

            if gemini_mask_depth is not None:
                mask_for_obj = gemini_mask_depth
                depth_for_obj = gemini_depth_resized if gemini_depth_resized is not None else input_depth
            else:
                mask_for_obj = gt_mask_depth
                depth_for_obj = input_depth

            rendered_mask, _ = initializer.render_single_object(
                obj_id, obj_state, depth_camera, requires_grad=False,
            )
            rendered_mask_np = rendered_mask.cpu().numpy()

            # Resize rendered mask to match GT mask / depth resolution
            H_gt, W_gt = mask_for_obj.shape[:2]
            rendered_mask_resized = cv2.resize(
                rendered_mask_np, (W_gt, H_gt), interpolation=cv2.INTER_LINEAR,
            )

            scale_delta_mask = _compute_scale_adjustment(
                obj_state=obj_state, mask_for_obj=mask_for_obj, obj_id=obj_id,
                rendered_mask=rendered_mask_resized, scale_lr=scale_lr,
                scale_min=scale_min, scale_max=scale_max,
            )

            scale_delta_depth = _compute_depth_ratio_scale(
                obj_state=obj_state, depth_map=depth_for_obj,
                gt_mask=mask_for_obj, obj_id=obj_id,
                rendered_mask=rendered_mask_resized,
            )

            if scale_method == 'mask_area':
                scale_delta = scale_delta_mask
                method_used = 'mask_area'
            elif scale_method == 'depth_ratio':
                scale_delta = scale_delta_depth
                method_used = 'depth_ratio'
            else:
                scale_delta = (scale_delta_mask + scale_delta_depth) / 2
                method_used = 'both(avg)'

            if abs(scale_delta) > 1e-5:
                with torch.no_grad():
                    obj_state.log_bbox_scale.data += scale_delta
                print(f"    obj_{obj_id}: mask_area={scale_delta_mask:+.4f}, "
                      f"depth_ratio={scale_delta_depth:+.4f}, "
                      f"applied({method_used})={scale_delta:+.4f} ({np.exp(scale_delta):.3f}x)")
            else:
                print(f"    obj_{obj_id}: no scale adjustment needed")

            scale_log[obj_id] = {
                'scale_delta_mask_area': float(scale_delta_mask),
                'scale_delta_depth_ratio': float(scale_delta_depth),
                'scale_delta_applied': float(scale_delta),
                'method_used': method_used,
            }

    # === Step 3: Re-refine after scale with empty image ===
    if scale_enabled and gemini_obj_ids and gemini_rgb_resized is not None:
        phase3_rgb = gemini_rgb_resized
        phase3_depth = gemini_depth_resized if gemini_depth_resized is not None else input_depth
        print(f"\n  === Phase 3: Re-refine Gemini with empty image ({phase3_n_iter} iters) ===")

        gemini_states = {oid: object_states[oid] for oid in gemini_obj_ids if oid in object_states}

        cycle_results = _call_fdp_subprocess(
            object_states=gemini_states,
            rgb=phase3_rgb, depth=phase3_depth, K=K,
            n_iter=phase3_n_iter,
            python_exe=python_exe,
            fdp_code_dir=fdp_code_dir,
            debug_dir=(fdp_subprocess_debug_dir / 'phase3_empty') if fdp_subprocess_debug_dir is not None else None,
            gpu=gpu,
        )

        for obj_id in sorted(gemini_obj_ids):
            if obj_id not in object_states:
                continue
            obj_state = object_states[obj_id]

            R_before = obj_state.get_rotation_matrix().detach().cpu().numpy().copy()
            t_before = obj_state.translation.detach().cpu().numpy().copy()

            refined_p3d = cycle_results[f'obj_{obj_id}_refined_p3d']
            _decompose_fdp_result(refined_p3d, obj_state, device)

            R_after = obj_state.get_rotation_matrix().detach().cpu().numpy().copy()
            t_after = obj_state.translation.detach().cpu().numpy().copy()
            rot_delta_deg = _compute_rotation_angle_diff(R_before, R_after)
            trans_delta = float(np.linalg.norm(t_after - t_before))
            cumulative_offsets[obj_id] = t_after - post_align_translations[obj_id]

            print(f"      obj_{obj_id}: rot={rot_delta_deg:.2f}deg, trans={trans_delta:.4f}")

    # === Store adjusted values for regularization ===
    adjusted_translations = {}
    adjusted_rotations = {}
    adjusted_scales = {}
    for obj_id, obj_state in object_states.items():
        adjusted_translations[obj_id] = obj_state.translation.detach().cpu().numpy().copy()
        obj_state.adjusted_translation = adjusted_translations[obj_id].copy()
        adjusted_scales[obj_id] = obj_state.log_bbox_scale.detach().cpu().numpy().copy()
        obj_state.adjusted_log_bbox_scale = adjusted_scales[obj_id].copy()
        adjusted_rotations[obj_id] = obj_state.rotation_6d.detach().cpu().numpy().copy()
        obj_state.adjusted_rotation_6d = adjusted_rotations[obj_id].copy()

    # === 3-stage overlay visualization (PRE-ALIGN | POST-ALIGN | POST-FDP) ===
    # Always emit, regardless of fdp_mode / skip_viz — sv-FDP gets the same file
    # (input-view-only when no novel views are available).
    _generate_multiview_overlay(
        object_states,
        post_align_rotations, post_align_translations, post_align_scales,
        rgb, K, novel_views or [], fdp_debug_dir,
        pre_align_rotations=pre_align_rotations,
        pre_align_translations=pre_align_translations,
        pre_align_scales=pre_align_scales)


    # === Save results ===
    if save_result:
        init_data = {
            'offsets': {str(k): v.tolist() for k, v in cumulative_offsets.items()},
            'pre_align_translations': {str(k): v.tolist() for k, v in pre_align_translations.items()},
            'pre_align_rotations': {str(k): v.tolist() for k, v in pre_align_rotations.items()},
            'pre_align_scales': {str(k): float(v) for k, v in pre_align_scales.items()},
            'post_align_translations': {str(k): v.tolist() for k, v in post_align_translations.items()},
            'post_align_rotations': {str(k): v.tolist() for k, v in post_align_rotations.items()},
            'post_align_scales': {str(k): float(v) for k, v in post_align_scales.items()},
            'adjusted_translations': {str(k): v.tolist() for k, v in adjusted_translations.items()},
            'adjusted_rotations': {str(k): v.tolist() for k, v in adjusted_rotations.items()},
            'adjusted_scales': {str(k): v.tolist() for k, v in adjusted_scales.items()},
            'n_iterations': n_iter,
            'config': {k: v for k, v in config.items() if isinstance(v, (str, int, float, bool))},
            'init_mode': 'fdp',
            'per_object_log': {str(k): v for k, v in per_obj_log.items()},
            'scale_log': {str(k): v for k, v in scale_log.items()},
        }
        with open(init_file, 'w') as f:
            json.dump(init_data, f, indent=2)
        print(f"  Saved FDP initialization to {init_file}")

        if scale_log:
            with open(init_dir / 'scale_comparison.json', 'w') as f:
                json.dump(scale_log, f, indent=2)

    # === Final summary ===
    print(f"\n  === FDP Initialization Summary ===")
    for obj_id in sorted(object_states.keys()):
        log = per_obj_log.get(obj_id, {})
        tag = " [G]" if obj_id in gemini_obj_ids else ""
        rot_d = log.get('rot_delta_deg', 0)
        trans_d = log.get('trans_delta', 0)
        iou_b = log.get('iou_before', 0)
        iou_a = log.get('iou_after', 0)
        scale_info = ""
        if obj_id in scale_log:
            sl = scale_log[obj_id]
            scale_info = f", scale={sl['scale_delta_applied']:+.4f}"
        print(f"    obj_{obj_id}{tag}: rot={rot_d:.2f}deg, trans={trans_d:.4f}, "
              f"IoU={iou_b:.3f}->{iou_a:.3f}{scale_info}")

    return cumulative_offsets
