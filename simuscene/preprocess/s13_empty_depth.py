"""
MoGe depth estimation for gemini_empty_img.

This script processes gemini_empty_img/0/*.png (first image)
and saves depth to gemini_empty_img/0_depths/depth.npz

Additionally computes:
- Validity mask: pixels where |input - empty| > threshold (removed objects)
- DINOv3-based semantic validity mask (cosine similarity of dense features)
- Depth scaling factor between original and empty depth

Usage (env simuscene-depth):
    python -m simuscene.preprocess.s13_empty_depth \
        --scene_dir /path/to/scenes \
        --n_gpu 4 --cur_idx 0
"""

import sys
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

from simuscene.preprocess._common import ckpt_path, get_scene_dirs


def save_depth_comparison(
    output_dir: Path,
    empty_depth: np.ndarray,
    scaled_empty_depth: np.ndarray,
    original_depth: np.ndarray,
    unchanged_mask: np.ndarray,
    depth_scale: float,
    obj_mask: np.ndarray = None,
    scale_fit_mask: np.ndarray = None,
):
    """Save depth comparison panels.

    scale_fit_mask: boolean (H,W) — exact pixels used for RANSAC scale fitting.
    obj_mask: boolean (H,W) — object regions for error panel separation.
    """
    # 4th panel: show exact scale-fit region
    if scale_fit_mask is not None:
        fit_depth = np.where(scale_fit_mask, original_depth, 0)
        fit_title = f"Scale fit region ({int(scale_fit_mask.sum())}px)"
    else:
        fit_mask = unchanged_mask & (original_depth > 0)
        fit_depth = np.where(fit_mask, original_depth, 0)
        fit_title = "Scale fit region (DINO bg)"

    depths = [empty_depth, scaled_empty_depth, original_depth, fit_depth]
    titles = [
        "Before scaling (empty)",
        "After scaling (empty)",
        "Original depth",
        fit_title,
    ]

    # Common depth range from all valid (finite & positive) pixels
    all_valid = np.concatenate([d[np.isfinite(d) & (d > 0)] for d in depths
                                if (np.isfinite(d) & (d > 0)).any()])
    if len(all_valid) == 0:
        return
    vmin = float(np.percentile(all_valid, 1))
    vmax = float(np.percentile(all_valid, 99))

    H, W = original_depth.shape
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.5, W / 1000)
    thickness = max(1, int(W / 500))
    bar_w = max(30, W // 15)  # colorbar width

    # Base shared_valid: unchanged region with valid depths (no object mask yet)
    base_valid = (unchanged_mask
                  & np.isfinite(original_depth) & (original_depth > 0)
                  & np.isfinite(scaled_empty_depth) & (scaled_empty_depth > 0))

    # Error map WITHOUT object mask (includes object region)
    error_map_all = np.zeros_like(original_depth)
    error_map_all[base_valid] = np.abs(scaled_empty_depth[base_valid] - original_depth[base_valid])
    err_valid_all = error_map_all[base_valid]
    err_max_all = float(np.percentile(err_valid_all, 99)) if len(err_valid_all) > 0 else 1.0
    mean_err_all = float(np.mean(err_valid_all)) if len(err_valid_all) > 0 else 0.0
    median_err_all = float(np.median(err_valid_all)) if len(err_valid_all) > 0 else 0.0

    # Error map WITH object mask (background only)
    bg_valid = base_valid & (~obj_mask) if obj_mask is not None else base_valid
    error_map_bg = np.zeros_like(original_depth)
    error_map_bg[bg_valid] = np.abs(scaled_empty_depth[bg_valid] - original_depth[bg_valid])
    err_valid_bg = error_map_bg[bg_valid]
    err_max_bg = float(np.percentile(err_valid_bg, 99)) if len(err_valid_bg) > 0 else 1.0
    mean_err_bg = float(np.mean(err_valid_bg)) if len(err_valid_bg) > 0 else 0.0
    median_err_bg = float(np.median(err_valid_bg)) if len(err_valid_bg) > 0 else 0.0

    # Use bg error range as common colormap scale for both error panels
    err_max = err_max_bg

    panels = []
    for title, d in zip(titles, depths):
        valid = np.isfinite(d) & (d > 0)
        d_safe = np.where(valid, d, 0)  # replace NaN/inf with 0
        normed = np.clip((d_safe - vmin) / (vmax - vmin + 1e-8), 0, 1)
        colored = cv2.applyColorMap((normed * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        colored[~valid] = 30  # dark grey for invalid

        # Title background + text
        cv2.rectangle(colored, (0, 0), (W, int(40 * font_scale)), (0, 0, 0), -1)
        cv2.putText(colored, title, (8, int(28 * font_scale)),
                    font, font_scale * 0.7, (255, 255, 255), thickness)
        panels.append(colored)

    def make_error_panel(error_map, valid_mask, title_str):
        err_normed = np.clip(np.nan_to_num(error_map, nan=0) / (err_max + 1e-8), 0, 1)
        panel = cv2.applyColorMap((err_normed * 255).astype(np.uint8), cv2.COLORMAP_HOT)
        panel[~valid_mask] = 30  # dark grey for excluded region
        cv2.rectangle(panel, (0, 0), (W, int(40 * font_scale)), (0, 0, 0), -1)
        cv2.putText(panel, title_str, (8, int(28 * font_scale)),
                    font, font_scale * 0.5, (255, 255, 255), thickness)
        return panel

    err_panel_all = make_error_panel(
        error_map_all, base_valid,
        f"Err w/ obj (mean={mean_err_all:.3f}, med={median_err_all:.3f})"
    )
    err_panel_bg = make_error_panel(
        error_map_bg, bg_valid,
        f"Err bg-only (mean={mean_err_bg:.3f}, med={median_err_bg:.3f})"
    )
    panels.append(err_panel_all)
    panels.append(err_panel_bg)

    # Depth colorbar (TURBO)
    bar = np.linspace(1, 0, H).reshape(H, 1).astype(np.float32)
    bar_colored = cv2.applyColorMap((bar * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    bar_colored = np.repeat(bar_colored, bar_w, axis=1)  # (H, bar_w, 3)
    n_ticks = 5
    for i in range(n_ticks):
        y = int(i / (n_ticks - 1) * (H - 1))
        val = vmax - i / (n_ticks - 1) * (vmax - vmin)
        cv2.putText(bar_colored, f"{val:.2f}", (4, max(y, 12)),
                    font, font_scale * 0.45, (255, 255, 255), 1)

    # Error colorbar (HOT)
    err_bar = cv2.applyColorMap((bar * 255).astype(np.uint8), cv2.COLORMAP_HOT)
    err_bar = np.repeat(err_bar, bar_w, axis=1)
    for i in range(n_ticks):
        y = int(i / (n_ticks - 1) * (H - 1))
        val = err_max * (1.0 - i / (n_ticks - 1))
        cv2.putText(err_bar, f"{val:.3f}", (4, max(y, 12)),
                    font, font_scale * 0.45, (255, 255, 255), 1)

    comparison = np.concatenate(panels + [bar_colored, err_bar], axis=1)

    # Add depth_scale annotation at bottom
    info_h = int(35 * font_scale)
    info_bar = np.zeros((info_h, comparison.shape[1], 3), dtype=np.uint8)
    cv2.putText(info_bar,
                f"depth_scale = {depth_scale:.4f}   depth [{vmin:.2f}, {vmax:.2f}]   "
                f"err_max(99%) = {err_max:.4f}",
                (8, int(22 * font_scale)), font, font_scale * 0.6, (200, 200, 200), thickness)
    comparison = np.concatenate([comparison, info_bar], axis=0)

    out_path = output_dir / "depth_comparison.jpg"
    cv2.imwrite(str(out_path), comparison, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"    Saved depth comparison to {out_path}")


def save_colorized_pcd(
    filepath: Path,
    depth: np.ndarray,
    image: np.ndarray,
    K: np.ndarray,
    mask: np.ndarray = None,
):
    """Convert depth map to colorized point cloud and save as PCD file.

    Args:
        filepath: Output PCD file path
        depth: Depth map (H, W)
        image: RGB image (H, W, 3) in BGR format
        K: Camera intrinsic matrix (3, 3)
        mask: Optional mask (H, W), only include pixels where mask > 0
    """
    H, W = depth.shape

    # Create pixel grid
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    u = u.astype(np.float32)
    v = v.astype(np.float32)

    # Get intrinsic parameters (K is normalized, scale by image dimensions)
    fx, fy = K[0, 0] * W, K[1, 1] * H
    cx, cy = K[0, 2] * W, K[1, 2] * H

    # Compute 3D points
    z = depth
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy

    # Stack to (H, W, 3)
    points = np.stack([x, y, z], axis=-1)

    # Get colors (BGR to RGB)
    colors = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Apply mask if provided
    if mask is not None:
        valid = (depth > 0) & (mask > 0)
    else:
        valid = depth > 0

    # Filter valid points
    points_valid = points[valid].reshape(-1, 3)
    colors_valid = colors[valid].reshape(-1, 3)

    # Write PCD file (binary format for efficiency)
    n_points = len(points_valid)
    with open(filepath, 'wb') as f:
        # Write header
        header = f"""# .PCD v0.7 - Point Cloud Data file format
VERSION 0.7
FIELDS x y z rgb
SIZE 4 4 4 4
TYPE F F F U
COUNT 1 1 1 1
WIDTH {n_points}
HEIGHT 1
VIEWPOINT 0 0 0 1 0 0 0
POINTS {n_points}
DATA binary
"""
        f.write(header.encode('ascii'))

        # Pack RGB into single uint32
        rgb_packed = (colors_valid[:, 0].astype(np.uint32) << 16 |
                      colors_valid[:, 1].astype(np.uint32) << 8 |
                      colors_valid[:, 2].astype(np.uint32))

        # Write binary data
        data = np.zeros(n_points, dtype=[('x', np.float32), ('y', np.float32),
                                          ('z', np.float32), ('rgb', np.uint32)])
        data['x'] = points_valid[:, 0]
        data['y'] = points_valid[:, 1]
        data['z'] = points_valid[:, 2]
        data['rgb'] = rgb_packed
        data.tofile(f)


def load_moge_model(device: torch.device):
    """Load MoGe depth estimation model.

    Args:
        device: torch device to load model on

    Returns:
        Loaded MoGe model
    """
    from moge.model.v2 import MoGeModel

    CKPT_DIR = ckpt_path('moge-2-vitl-normal', 'model.pt')

    print(f"Loading MoGe model from {CKPT_DIR}...")
    model = MoGeModel.from_pretrained(CKPT_DIR).to(device)
    print("MoGe model loaded.")

    return model


def run_moge_depth(
    moge_model,
    image_path: Path,
    output_dir: Path,
    device: torch.device,
    force_rerun: bool = False,
) -> bool:
    """Run MoGe depth estimation on an image.

    Args:
        moge_model: Loaded MoGe model
        image_path: Path to input image
        output_dir: Directory to save depth output
        device: torch device
        force_rerun: Whether to rerun even if output exists

    Returns:
        True if successful, False otherwise
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    depth_npz_path = output_dir / 'depth.npz'

    # Skip if already exists
    if depth_npz_path.exists() and not force_rerun:
        print(f"    Depth already exists: {depth_npz_path}")
        return True

    try:
        # Load image
        img = cv2.imread(str(image_path))
        if img is None:
            print(f"[ERROR] Cannot read image: {image_path}")
            return False

        # Convert to RGB and normalize
        input_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        input_image = torch.tensor(input_image / 255, dtype=torch.float32, device=device).permute(2, 0, 1)

        # Run inference
        with torch.no_grad():
            output = moge_model.infer(input_image)

        # Convert tensors to numpy
        for k in output.keys():
            if isinstance(output[k], torch.Tensor):
                output[k] = output[k].cpu().numpy()

        # Save depth data
        np.savez(depth_npz_path, **output)

        # Save visualization
        depth_map = output["depth"].copy()
        depth_map[depth_map < 0] = 0
        depth_map[depth_map > 15] = 0  # Max depth threshold
        if depth_map.max() > 0:
            depth_viz = (depth_map / depth_map.max() * 255).astype(np.uint8)
        else:
            depth_viz = np.zeros_like(depth_map, dtype=np.uint8)
        cv2.imwrite(str(output_dir / 'depth.jpg'), depth_viz)

        print(f"    Saved depth to {depth_npz_path}")
        return True

    except Exception as e:
        print(f"[ERROR] MoGe failed for {image_path}: {e}")
        return False


def ransac_depth_scale(orig_depth, empty_depth, valid_mask,
                       n_iter=100, inlier_ratio=0.7):
    """RANSAC linear fitting: empty = a * orig + b

    Returns: (a, b)
    """
    x = orig_depth[valid_mask]
    y = empty_depth[valid_mask]
    # Filter out NaN/inf
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    n = len(x)

    if n < 3:
        return 1.0, 0.0

    # Subsample if too many pixels for speed
    if n > 50000:
        idx = np.random.choice(n, 50000, replace=False)
        x, y = x[idx], y[idx]
        n = 50000

    best_a, best_b = 1.0, 0.0
    best_median_res = np.inf
    best_inlier_mask = None
    n_inlier_target = int(n * inlier_ratio)

    for _ in range(n_iter):
        # Sample 2 random points
        idx = np.random.choice(n, 2, replace=False)
        x_s, y_s = x[idx], y[idx]

        dx = x_s[1] - x_s[0]
        if abs(dx) < 1e-8:
            continue
        a = (y_s[1] - y_s[0]) / dx
        b = y_s[0] - a * x_s[0]

        if a <= 0:  # depth scale must be positive
            continue

        # Adaptive threshold: residual at inlier_ratio percentile
        residual = np.abs(y - (a * x + b))
        sorted_res = np.sort(residual)
        thresh = sorted_res[n_inlier_target - 1]
        inlier_mask = residual <= thresh

        median_res = np.median(residual[inlier_mask])
        if median_res < best_median_res:
            best_a, best_b = a, b
            best_median_res = median_res
            best_inlier_mask = inlier_mask

    # Refit on best inliers using least squares
    if best_inlier_mask is not None and best_inlier_mask.sum() > 2:
        x_in = x[best_inlier_mask]
        y_in = y[best_inlier_mask]
        A_mat = np.stack([x_in, np.ones_like(x_in)], axis=1)
        result = np.linalg.lstsq(A_mat, y_in, rcond=None)
        best_a, best_b = result[0]
        if best_a <= 0:
            best_a = 1.0
            best_b = 0.0

    return best_a, best_b


def compute_validity_and_scaling(
    exp_dir: Path,
    empty_image_path: Path,
    output_dir: Path,
    diff_threshold: int = 25,
    force_rerun: bool = False,
    dino_similarity_map: np.ndarray = None,
    dino_sim_threshold: float = 0.7,
    robust_scaling: bool = False,
) -> bool:
    """Compute validity mask and depth scaling between original and empty image.

    When dino_similarity_map is provided, uses DINOv3 cosine similarity instead
    of pixel RGB diff:
        - validity (object regions) = similarity < dino_sim_threshold
        - unchanged (for depth scaling) = similarity >= dino_sim_threshold

    Args:
        exp_dir: Experiment directory containing images/0/input.png and depths/0/depth.npz
        empty_image_path: Path to empty image (gemini_empty_img/0/*.png)
        output_dir: Directory to save outputs (gemini_empty_img/0_depths/)
        diff_threshold: Threshold for pixel difference (sum of 3 channels)
        force_rerun: Whether to rerun even if output exists
        dino_similarity_map: (H,W) float32 in [0,1] from DINOv3. If provided, replaces pixel diff.
        dino_sim_threshold: Threshold for DINOv3 validity (default 0.7)

    Returns:
        True if successful, False otherwise
    """
    validity_mask_path = output_dir / 'validity_mask.npy'
    depth_scale_path = output_dir / 'depth_scale.npy'
    combined_obj_mask = None  # will be set if robust_scaling with VLM mask

    # Skip if already exists
    if validity_mask_path.exists() and depth_scale_path.exists() and not force_rerun:
        print(f"    Validity mask and depth scale already exist")
        return True

    try:
        # Load original input image
        original_image_path = exp_dir / 'images' / '0' / 'input.png'
        if not original_image_path.exists():
            print(f"[ERROR] Original image not found: {original_image_path}")
            return False

        original_img = cv2.imread(str(original_image_path))
        if original_img is None:
            print(f"[ERROR] Cannot read original image: {original_image_path}")
            return False

        # Load empty image
        empty_img = cv2.imread(str(empty_image_path))
        if empty_img is None:
            print(f"[ERROR] Cannot read empty image: {empty_image_path}")
            return False

        # Resize empty image to match original image size if needed
        if empty_img.shape[:2] != original_img.shape[:2]:
            h, w = original_img.shape[:2]
            empty_img = cv2.resize(empty_img, (w, h), interpolation=cv2.INTER_LINEAR)

        # Load original depth
        original_depth_path = exp_dir / 'depths' / '0' / 'depth.npz'
        if not original_depth_path.exists():
            print(f"[ERROR] Original depth not found: {original_depth_path}")
            return False

        original_depth_data = np.load(original_depth_path)
        original_depth = original_depth_data['depth']

        # Load empty depth
        empty_depth_path = output_dir / 'depth.npz'
        if not empty_depth_path.exists():
            print(f"[ERROR] Empty depth not found: {empty_depth_path}")
            return False

        empty_depth_data = np.load(empty_depth_path)
        empty_depth = empty_depth_data['depth']

        # Resize empty depth to match original depth size if needed
        if empty_depth.shape != original_depth.shape:
            h, w = original_depth.shape
            empty_depth = cv2.resize(empty_depth, (w, h), interpolation=cv2.INTER_LINEAR)

        if dino_similarity_map is not None:
            # --- DINOv3-based validity ---
            sim_map = dino_similarity_map
            # Resize sim_map to match image if needed
            if sim_map.shape != original_depth.shape:
                sim_map = cv2.resize(sim_map, (original_depth.shape[1], original_depth.shape[0]),
                                     interpolation=cv2.INTER_LINEAR)

            # validity = low similarity = objects were removed here
            validity_mask = (sim_map < dino_sim_threshold).astype(np.uint8)
            # unchanged = high similarity = same content (furniture)
            unchanged_mask = sim_map >= dino_sim_threshold

            print(f"    Using DINOv3 validity (threshold={dino_sim_threshold}): "
                  f"validity={validity_mask.sum()} px, unchanged={unchanged_mask.sum()} px")
        else:
            # --- Pixel diff-based validity ---
            diff = np.abs(original_img.astype(np.int32) - empty_img.astype(np.int32))
            diff_sum = diff.mean(axis=2)  # mean across RGB channels

            validity_mask = (diff_sum > diff_threshold).astype(np.uint8)
            unchanged_mask = diff_sum <= diff_threshold

            # Save pixel-diff validity masks for multiple thresholds
            thresholds = [5, 10, 15, 25, 35, 50]
            for thrs in thresholds:
                validity_mask_thrs = (diff_sum > thrs).astype(np.uint8)
                validity_viz_thrs = (validity_mask_thrs * 255).astype(np.uint8)
                cv2.imwrite(str(output_dir / f'validity_mask_thrs{thrs}.jpg'), validity_viz_thrs)
            print(f"    Saved pixel-diff validity masks for thresholds: {thresholds}")

        # Save validity mask
        np.save(validity_mask_path, validity_mask)
        print(f"    Saved validity mask to {validity_mask_path}")

        # Save validity mask visualization
        validity_viz = (validity_mask * 255).astype(np.uint8)
        cv2.imwrite(str(output_dir / 'validity_mask.jpg'), validity_viz)

        depth_valid = (np.isfinite(original_depth) & (original_depth > 0)
                       & np.isfinite(empty_depth) & (empty_depth > 0))

        # When robust_scaling, try to load VLM-filtered object mask
        if robust_scaling:
            mask_dir = output_dir.parent / output_dir.name.replace('_depths', '_mask_vlm_filtered')
            mask_torch_path = mask_dir / 'mask.torch'
            if mask_torch_path.exists():
                try:
                    mask_data = torch.load(mask_torch_path, weights_only=False, map_location='cpu')
                    inst_masks = mask_data['instance_masks']  # (N, H, W) uint8
                    # Combine all instance masks into one
                    combined_obj_mask = (inst_masks.sum(dim=0) > 0).numpy()  # (H, W) bool
                    # Resize to match depth shape if needed
                    if combined_obj_mask.shape != original_depth.shape:
                        h, w = original_depth.shape
                        combined_obj_mask = cv2.resize(
                            combined_obj_mask.astype(np.uint8), (w, h),
                            interpolation=cv2.INTER_NEAREST
                        ).astype(bool)
                    # Use object region filtered by DINO unchanged mask for scale fitting
                    valid_for_scale = unchanged_mask & depth_valid & combined_obj_mask
                    print(f"    VLM mask loaded from {mask_torch_path}: "
                          f"using {valid_for_scale.sum()} object pixels for scale fitting")
                except Exception as e:
                    print(f"    [WARN] Failed to load VLM mask: {e}, falling back to DINO unchanged region")
                    valid_for_scale = unchanged_mask & depth_valid
            else:
                print(f"    [INFO] No VLM mask at {mask_torch_path}, falling back to DINO unchanged region")
                valid_for_scale = unchanged_mask & depth_valid
        else:
            # Use DINO unchanged region
            valid_for_scale = (unchanged_mask & depth_valid)

        depth_offset = 0.0  # additive offset b in: empty = a * orig + b
        if valid_for_scale.sum() > 100:  # Need enough valid pixels
            if robust_scaling:
                # RANSAC ax+b fitting
                a, b = ransac_depth_scale(original_depth, empty_depth, valid_for_scale,
                                          n_iter=100, inlier_ratio=0.7)
                depth_scale = a
                depth_offset = b
                print(f"    RANSAC depth scale: a={a:.4f}, b={b:.4f}")
            else:
                # Median ratio
                depth_ratio = empty_depth[valid_for_scale] / original_depth[valid_for_scale]
                depth_scale = np.median(depth_ratio)
        else:
            print(f"    [WARN] Not enough valid pixels for depth scaling, using 1.0")
            depth_scale = 1.0

        # Save depth scale
        np.save(depth_scale_path, np.array(depth_scale))
        print(f"    Saved depth scale ({depth_scale:.4f}) to {depth_scale_path}")

        # Get K from original depth estimation
        K = original_depth_data['intrinsics']  # (3, 3)

        # Scale empty depth to align with original depth (apply affine correction: orig = (empty - b) / a)
        scaled_empty_depth = (empty_depth - depth_offset) / depth_scale

        # Save 4-panel depth comparison: [before | after | original | shared-masked original]
        save_depth_comparison(
            output_dir, empty_depth, scaled_empty_depth,
            original_depth, unchanged_mask, depth_scale,
            obj_mask=combined_obj_mask,
            scale_fit_mask=valid_for_scale,
        )

        # 1. Original depth point cloud (colorized with original image)
        original_pcd_path = output_dir / 'original_depth.pcd'
        save_colorized_pcd(original_pcd_path, original_depth, original_img, K)
        print(f"    Saved original depth pcd to {original_pcd_path}")

        # 2. New/empty depth point cloud (scaled, colorized with empty image)
        empty_pcd_path = output_dir / 'empty_depth.pcd'
        save_colorized_pcd(empty_pcd_path, scaled_empty_depth, empty_img, K)
        print(f"    Saved empty depth pcd (scaled) to {empty_pcd_path}")

        # 3. Masked empty depth point cloud (scaled, only validity mask region)
        masked_empty_pcd_path = output_dir / 'masked_empty_depth.pcd'
        save_colorized_pcd(masked_empty_pcd_path, scaled_empty_depth, empty_img, K, mask=validity_mask)
        print(f"    Saved masked empty depth pcd (scaled) to {masked_empty_pcd_path}")

        # 4. Create combined depth: use scaled_empty_depth in validity mask region, original elsewhere
        combined_depth = original_depth.copy()
        combined_depth[validity_mask > 0] = scaled_empty_depth[validity_mask > 0]

        # Compute pointmap from combined depth using K (K is normalized, scale by image dimensions)
        H, W = combined_depth.shape
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        u = u.astype(np.float32)
        v = v.astype(np.float32)
        fx, fy = K[0, 0] * W, K[1, 1] * H
        cx, cy = K[0, 2] * W, K[1, 2] * H
        z = combined_depth
        x = (u - cx) * z / fx
        y = (v - cy) * z / fy
        pointmap = np.stack([x, y, z], axis=-1)  # (H, W, 3)

        # Save scaled_depth.npz with combined depth, pointmap, and K
        scaled_depth_path = output_dir / 'scaled_depth.npz'
        np.savez(scaled_depth_path, depth=combined_depth, points=pointmap, intrinsics=K)
        print(f"    Saved scaled_depth.npz to {scaled_depth_path}")

        return True

    except Exception as e:
        print(f"[ERROR] Validity/scaling computation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(description="MoGe depth estimation for gemini_empty_img")
    parser.add_argument('--scene_dir', type=Path, required=True,
                        help='Directory containing scene folders')
    parser.add_argument('--n_gpu', type=int, default=1,
                        help='Number of GPUs for parallel processing')
    parser.add_argument('--cur_idx', type=int, default=0,
                        help='Current GPU index')
    parser.add_argument('--force_rerun', action='store_true',
                        help='Force rerun even if output exists')
    parser.add_argument('--diff_threshold', type=int, default=25,
                        help='Threshold for pixel difference (mean of 3 channels)')
    parser.add_argument('--stem_name', type=str, default='gemini_empty_img',
                        help='Stem name for the empty images directory')
    parser.add_argument('--exp_id', type=str, default='0',
                        help='Experiment ID for the empty images directory')
    parser.add_argument('--use_dino_validity', action='store_true',
                        help='Compute DINOv3-based semantic validity mask')
    parser.add_argument('--robust_depth_scaling', action='store_true',
                        help='Use RANSAC ax+b fitting for depth scaling (with dino_thrs=0.5)')

    args = parser.parse_args()
    
    stem_name = args.stem_name
    exp_id = args.exp_id
    

    # Use scene_distributor for consistent GPU distribution
    exp_dir_lists = get_scene_dirs(args.scene_dir, args.n_gpu, args.cur_idx, verbose=False)
    print(f"Found {len(exp_dir_lists)} scenes with {stem_name}/{exp_id}/*.png")
    assert len(exp_dir_lists) > 0, f"No scenes found to process in {args.scene_dir}"

    print(f"Processing {len(exp_dir_lists)} scenes on this GPU")

    # Setup device and load MoGe model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    moge_model = load_moge_model(device)

    # Load DINOv3 model if needed
    dino_model = None
    if args.use_dino_validity:
        from simuscene.preprocess.dino_validity_mask import load_dino_model, compute_dino_validity_mask
        dino_model = load_dino_model(device)
        print("Loaded DINOv3 model for semantic validity mask")

    # Process each scene
    for exp_dir in tqdm(exp_dir_lists, desc="Processing scenes"):
        # Find first .png file in the directory
        gemini_dir = exp_dir / stem_name / exp_id
        if not gemini_dir.exists():
            continue
        
        png_files = sorted(list(gemini_dir.glob("*.png")))
        if len(png_files) == 0:
            continue
        image_path = gemini_dir / 'filled.png'
        if not image_path.exists():
            image_path = png_files[0]
        
        
        print(f"\nProcessing: {image_path}")

        # Output directory: gemini_empty_img/0_depths/
        depth_output_dir = exp_dir / stem_name / f"{exp_id}_depths"

        # Run MoGe depth estimation on empty image
        run_moge_depth(
            moge_model,
            image_path,
            depth_output_dir,
            device,
            force_rerun=args.force_rerun,
        )

        # Compute DINOv3 similarity map first (if requested), so it can feed into validity/scaling
        dino_sim_map = None
        if dino_model is not None:
            original_image_path = exp_dir / 'images' / '0' / 'input.png'
            if original_image_path.exists():
                dino_sim_map = compute_dino_validity_mask(
                    original_image_path,
                    image_path,
                    depth_output_dir,
                    model=dino_model,
                    device=device,
                    force_rerun=args.force_rerun,
                )

        # Compute validity mask and depth scaling
        dino_thrs = 0.5 if args.robust_depth_scaling else 0.7
        compute_validity_and_scaling(
            exp_dir,
            image_path,
            depth_output_dir,
            diff_threshold=args.diff_threshold,
            force_rerun=args.force_rerun,
            dino_similarity_map=dino_sim_map,
            dino_sim_threshold=dino_thrs,
            robust_scaling=args.robust_depth_scaling,
        )

    print("\nDone!")


if __name__ == "__main__":
    main()
