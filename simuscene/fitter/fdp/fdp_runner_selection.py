#!/usr/bin/env python
"""
FDP subprocess with per-iteration pose selection via Chamfer distance.

Variant of fdp_runner.py that targets the single-view fast path only.
All heavy setup/utility code is imported from fdp_runner so this file only
carries the delta: iter-1 loop + per-iter Chamfer + best-of-last-K selection.

Additional input-npz keys beyond fdp_runner.py:
    obj_{id}_raw_mask:  (H, W) uint8 — per-object silhouette at the same
                        resolution as `rgb` BEFORE `_resize_fdp_input`.
                        Empty or missing mask ⇒ selection skipped for that obj.
    pose_selection_cfg: dict (as an object ndarray) with keys
                        {'last_k': int, 'noise_rel': float,
                         'num_points': int, 'min_valid': int}.
                        Missing ⇒ defaults (10, 0.02, 2000, 200).

Additional output-npz keys:
    obj_{id}_pose_history:      (n_iter, 4, 4) float32 — per-iter ob_in_cam_cv (uncentered)
    obj_{id}_chamfer_scores:    (n_iter,) float32
    obj_{id}_selected_idx:      int
    obj_{id}_selection_reason:  str
    obj_{id}_valid_pixel_count: int
    obj_{id}_best_z_bias:       float32 — mean(z_rendered - z_input) over pixels
                                 where both input-mask depth and rendered depth are valid.
                                 NaN if no such pixels. Parent uses the sign of this
                                 to decide isotropic scale direction in retry.
    obj_{id}_bias_valid_pixels: int — # pixels used in the bias computation.

This file does NOT handle multi-view mode and does NOT duplicate fdp_runner's
multi-view/fusion paths. It only writes/reads the *single-view* npz schema.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

# Importing fdp_runner triggers the tensorrt/bop_toolkit mocks at module load.
# Reuse its pure utility functions to avoid duplicating code.
from fdp_runner import (
    _p3d_to_opencv,
    _opencv_to_p3d,
    _to_centered_frame,
    _resize_fdp_input,
    _setup_fdp_estimator,
)


DEFAULT_SELECTION_CFG = {
    "last_k": 10,
    "noise_rel": 0.02,
    "num_points": 2000,
    "min_valid": 200,
}


def _resize_mask_like(mask: np.ndarray, h_new: int, w_new: int) -> np.ndarray:
    """Nearest-neighbor resize + re-threshold to binary uint8."""
    import cv2
    out = cv2.resize(mask.astype(np.uint8), (w_new, h_new), interpolation=cv2.INTER_NEAREST)
    return (out > 0).astype(np.uint8)


def _read_selection_cfg(data: dict) -> dict:
    cfg = dict(DEFAULT_SELECTION_CFG)
    raw = data.get("pose_selection_cfg", None)
    if raw is None:
        return cfg
    # Stored as a 0-d object ndarray by np.savez
    if isinstance(raw, np.ndarray) and raw.shape == ():
        raw = raw.item()
    if isinstance(raw, dict):
        for k, v in raw.items():
            if k in cfg:
                cfg[k] = type(cfg[k])(v)
    return cfg


def main():
    parser = argparse.ArgumentParser(description="FDP refiner subprocess (selection variant)")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fdp_code_dir", type=str,
                        default=str(Path(__file__).resolve().parents[3] / "third_party" / "FoundationPose"))
    parser.add_argument("--debug_dir", type=Path, default=None)
    parser.add_argument("--debug_label", type=str, default="",
                        help="Optional suffix for debug artifacts, e.g. pass1_initial or pass2_retry")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    debug_label = args.debug_label.strip()
    debug_suffix = f"_{debug_label}" if debug_label else ""
    # Per-object scale factors come via the input npz (obj_{id}_applied_scale_factor,
    # set by the parent in pass-2). Default 1.0 when absent (pass-1 / single-pass).

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["PYOPENGL_PLATFORM"] = "egl"

    if args.fdp_code_dir not in sys.path:
        sys.path.insert(0, args.fdp_code_dir)

    import cv2
    import torch
    import trimesh
    import nvdiffrast.torch as dr
    from learning.training.predict_pose_refine import PoseRefinePredictor
    from Utils import draw_posed_mesh_p3d

    # Our selection utilities
    _this_dir = os.path.dirname(os.path.abspath(__file__))
    if _this_dir not in sys.path:
        sys.path.insert(0, _this_dir)
    from pose_quality import (
        lift_pcd, subsample_pcd, chamfer,
        render_metric_depth, select_best_pose,
    )

    logging.basicConfig(level=logging.INFO, format="[%(funcName)s()] %(message)s")

    # --- Load input ---
    data = dict(np.load(args.input, allow_pickle=True))
    rgb = data["rgb"]
    depth = data["depth"]
    K = data["K"]
    n_iter = int(data["n_iter"])
    obj_ids = data["obj_ids"]

    sel_cfg = _read_selection_cfg(data)
    logging.info(f"Selection cfg: {sel_cfg}")
    logging.info(f"Input: rgb={rgb.shape}, depth={depth.shape}, n_iter={n_iter}, "
                 f"objects={obj_ids.tolist()}")

    # --- Resize rgb/depth/K (matches fdp_runner behavior) ---
    h_orig, w_orig = rgb.shape[:2]
    rgb, depth, K = _resize_fdp_input(rgb, depth, K)
    h_new, w_new = rgb.shape[:2]

    # --- Resize per-object raw masks to match ---
    raw_masks: dict[int, np.ndarray | None] = {}
    for obj_id in obj_ids:
        obj_id = int(obj_id)
        key = f"obj_{obj_id}_raw_mask"
        m = data.get(key, None)
        if m is None:
            raw_masks[obj_id] = None
            continue
        if m.shape[:2] != (h_new, w_new):
            m = _resize_mask_like(m, h_new, w_new)
        else:
            m = (m > 0).astype(np.uint8)
        raw_masks[obj_id] = m

    # --- Load FDP refiner once ---
    t0 = time.time()
    refiner = PoseRefinePredictor()
    glctx = dr.RasterizeCudaContext()
    logging.info(f"PoseRefinePredictor loaded ({time.time() - t0:.1f}s)")

    # Downscale RGB for debug-overlay rendering (following fdp_runner.py)
    VIZ_MAX_SIDE = 1024
    h_orig_viz, w_orig_viz = rgb.shape[:2]
    scale_viz = min(VIZ_MAX_SIDE / max(h_orig_viz, w_orig_viz), 1.0)
    if scale_viz < 1.0:
        h_viz, w_viz = int(h_orig_viz * scale_viz), int(w_orig_viz * scale_viz)
        rgb_viz = cv2.resize(rgb, (w_viz, h_viz), interpolation=cv2.INTER_LINEAR)
        K_viz = K.copy()
        K_viz[0, :] *= (w_viz / w_orig_viz)
        K_viz[1, :] *= (h_viz / h_orig_viz)
    else:
        rgb_viz = rgb
        K_viz = K
    # Fixed depth colorization for per-iter overlays
    depth_for_viz = cv2.resize(depth, (rgb_viz.shape[1], rgb_viz.shape[0]),
                               interpolation=cv2.INTER_NEAREST)
    _valid = depth_for_viz > 0
    if _valid.any():
        _dmin, _dmax = depth_for_viz[_valid].min(), depth_for_viz[_valid].max()
        _dnorm = ((depth_for_viz - _dmin) / (_dmax - _dmin + 1e-6) * 255).astype(np.uint8)
        depth_colored = cv2.applyColorMap(_dnorm, cv2.COLORMAP_TURBO)
        depth_colored = cv2.cvtColor(depth_colored, cv2.COLOR_BGR2RGB)
        depth_colored[~_valid] = 0
    else:
        depth_colored = np.zeros_like(rgb_viz)

    device = torch.device("cuda")
    rng = np.random.default_rng(0)

    # --- Process each object ---
    results: dict[str, np.ndarray] = {}

    for obj_id in obj_ids:
        obj_id = int(obj_id)
        verts = data[f"obj_{obj_id}_verts"]
        faces = data[f"obj_{obj_id}_faces"]
        pose_p3d = data[f"obj_{obj_id}_pose_p3d"]
        # Optional per-object applied scale factor (only set by parent on pass-2).
        applied_scale_factor = float(
            data.get(f"obj_{obj_id}_applied_scale_factor", np.float32(1.0))
        )

        mesh = trimesh.Trimesh(vertices=verts, faces=faces)
        mesh.fix_normals()

        debug_dir_obj = (
            str(args.debug_dir / f"obj_{obj_id}") if args.debug_dir
            else f"/tmp/fdp_sel_debug_{os.getpid()}_{obj_id}"
        )
        est = _setup_fdp_estimator(
            mesh=mesh, refiner=refiner, glctx=glctx,
            debug_dir=debug_dir_obj, debug=0,
        )
        model_center = est.model_center

        # Log mesh diagonal and voxel size; both are derived from mesh.vertices
        # and therefore reflect the scale factor applied upstream.
        verts_diagonal = float(np.linalg.norm(verts.max(0) - verts.min(0)))
        logging.info(
            f"obj_{obj_id}: FDP mesh received — "
            f"verts diagonal={verts_diagonal:.4f}m  "
            f"est.diameter={est.diameter:.4f}m  "
            f"vox_size={est.vox_size:.4f}m  ({verts.shape[0]} verts)"
        )

        # Compose initial pose: P3D → OpenCV → centered
        ob_in_cam_cv_init = _p3d_to_opencv(pose_p3d)
        pose_centered = _to_centered_frame(ob_in_cam_cv_init, model_center)
        est.pose_last = torch.tensor(pose_centered, dtype=torch.float32, device=device)

        # --- Precompute input PCD for this object ---
        mask = raw_masks[obj_id]
        input_pcd_sub: "torch.Tensor | None" = None
        valid_count = 0
        if mask is not None and mask.any():
            input_pcd, valid_count = lift_pcd(depth, mask, K, device=device)
            if valid_count >= sel_cfg["min_valid"]:
                input_pcd_sub = subsample_pcd(
                    input_pcd, sel_cfg["num_points"], mode="random", rng=rng,
                )
        logging.info(f"obj_{obj_id}: input_pcd valid={valid_count}")

        # --- Setup per-object debug dir + viz collection ---
        save_debug = args.debug_dir is not None
        if save_debug:
            debug_dir_obj = Path(args.debug_dir) / f"obj_{obj_id}"
            debug_dir_obj.mkdir(parents=True, exist_ok=True)
            # BEFORE overlay
            try:
                vis_before, _ = draw_posed_mesh_p3d(
                    K=K_viz, img=rgb_viz.copy(), pose=ob_in_cam_cv_init,
                    mesh=mesh, overlay_alpha=0.7,
                )
                cv2.imwrite(str(debug_dir_obj / f"textured_before{debug_suffix}.jpg"),
                            cv2.cvtColor(vis_before, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 90])
            except Exception as e:
                logging.warning(f"obj_{obj_id}: before-render failed: {e}")
                vis_before = None

        video_frames: list[np.ndarray] = []

        # --- Refine: iter=1 × n_iter, capture poses + scores + z-bias trend ---
        pose_history = np.zeros((n_iter, 4, 4), dtype=np.float32)
        scores = np.full(n_iter, np.inf, dtype=np.float32)
        # z_bias_history[i] = mean(z_rendered - z_input) at iter i, over pixels
        # where both input-mask depth and rendered depth are valid. NaN ⇒ iter skipped.
        # Sign convention: positive ⇒ rendered is farther than input ⇒ mesh too large.
        z_bias_history = np.full(n_iter, np.nan, dtype=np.float32)
        bias_pixels_history = np.zeros(n_iter, dtype=np.int32)

        t1 = time.time()
        for it in range(n_iter):
            refined_ob_in_cam_cv = est.track_one(
                rgb=rgb, depth=depth.astype(np.float32),
                K=K.astype(np.float64), iteration=1,
            )
            # refined_ob_in_cam_cv is the uncentered pose in OpenCV (camera) space
            pose_history[it] = np.asarray(refined_ob_in_cam_cv, dtype=np.float32)

            # NaN/inf guard
            if not np.isfinite(pose_history[it]).all():
                scores[it] = np.inf
                continue

            if input_pcd_sub is None:
                # No valid input PCD ⇒ skip chamfer; leave as inf. Selection will fallback.
                continue

            # Render current pose (need centered pose since mesh_tensors is centered).
            current_pose_centered = est.pose_last.detach().cpu().numpy()
            try:
                rd, rm = render_metric_depth(
                    est.mesh_tensors, glctx,
                    current_pose_centered, K, h_new, w_new,
                )
            except Exception as e:
                logging.warning(f"obj_{obj_id} iter {it}: render failed: {e}")
                continue

            rendered_pcd, rn = lift_pcd(rd, rm.astype(np.uint8), K, device=device)
            if rn < 10:
                continue
            rendered_pcd_sub = subsample_pcd(
                rendered_pcd, sel_cfg["num_points"], mode="random", rng=rng,
            )
            scores[it] = chamfer(input_pcd_sub, rendered_pcd_sub)

            # Per-iter z-bias: pixel-wise (z_rendered - z_input) over common-valid
            # pixels. Sign reveals the direction FDP is pushing the mesh along the
            # view ray, iter-by-iter — useful to spot "consistently too far" vs
            # "oscillating" regimes without waiting for the final-pose bias.
            both_valid = (mask > 0) & (depth > 0) & rm
            n_both = int(both_valid.sum())
            bias_pixels_history[it] = n_both
            if n_both > 0:
                z_bias_history[it] = float(
                    (rd[both_valid].astype(np.float32)
                     - depth[both_valid].astype(np.float32)).mean()
                )

            # --- Per-iter debug frame ---
            if save_debug:
                try:
                    vis_overlay, mask_render = draw_posed_mesh_p3d(
                        K=K_viz, img=rgb_viz.copy(),
                        pose=refined_ob_in_cam_cv, mesh=mesh, overlay_alpha=0.7,
                    )
                    depth_with_mask = depth_colored.copy()
                    if mask_render is not None and mask_render.any():
                        contours, _ = cv2.findContours(
                            mask_render.astype(np.uint8),
                            cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        cv2.drawContours(depth_with_mask, contours, -1, (0, 255, 0), 2)
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    iter_text = f"Iter {it + 1}/{n_iter}  Chf={scores[it]:.4f}"
                    rgb_lbl = rgb_viz.copy()
                    cv2.putText(rgb_lbl, "Target", (10, 30), font, 0.8, (255, 255, 255), 2)
                    cv2.putText(vis_overlay, iter_text, (10, 30), font, 0.7, (0, 255, 0), 2)
                    depth_lbl = depth_colored.copy()
                    cv2.putText(depth_lbl, "Depth", (10, 30), font, 0.8, (255, 255, 255), 2)
                    cv2.putText(depth_with_mask, iter_text, (10, 30), font, 0.7, (0, 255, 0), 2)
                    row1 = np.concatenate([rgb_lbl, vis_overlay], axis=1)
                    row2 = np.concatenate([depth_lbl, depth_with_mask], axis=1)
                    frame = np.concatenate([row1, row2], axis=0)
                    fh, fw = frame.shape[:2]
                    if fh % 2: frame = frame[:fh - 1]
                    if fw % 2: frame = frame[:, :fw - 1]
                    video_frames.append(frame)
                except Exception as e:
                    logging.warning(f"obj_{obj_id} iter {it}: viz frame failed: {e}")

        elapsed = time.time() - t1
        logging.info(f"obj_{obj_id}: {n_iter} iters in {elapsed:.2f}s, scores = "
                     f"[{', '.join(f'{s:.4f}' for s in scores)}]")

        # --- Select best pose ---
        best_idx, reason = select_best_pose(
            scores, last_k=sel_cfg["last_k"], noise_rel=sel_cfg["noise_rel"],
            valid_count=valid_count, min_valid=sel_cfg["min_valid"],
        )
        logging.info(f"obj_{obj_id}: selected idx={best_idx}/{n_iter-1}, reason={reason}")

        refined_ob_in_cam_cv = pose_history[best_idx]
        refined_p3d = _opencv_to_p3d(refined_ob_in_cam_cv)

        # Compute pixel-wise Z bias at the selected pose: mean(z_rendered - z_input)
        # over pixels where both input mask depth and rendered depth are valid.
        best_bias = float("nan")
        bias_valid_pixels = 0
        if mask is not None and input_pcd_sub is not None:
            best_pose_cv = pose_history[best_idx]
            best_pose_centered = _to_centered_frame(best_pose_cv, model_center)
            try:
                rd, rm = render_metric_depth(
                    est.mesh_tensors, glctx,
                    best_pose_centered, K, h_new, w_new,
                )
                both_valid = (mask > 0) & (depth > 0) & rm
                bias_valid_pixels = int(both_valid.sum())
                if bias_valid_pixels > 0:
                    diffs = rd[both_valid] - depth[both_valid]
                    best_bias = float(diffs.mean())
            except Exception as e:
                logging.warning(f"obj_{obj_id}: best-pose bias render failed: {e}")

        logging.info(f"obj_{obj_id}: z_bias={best_bias} over {bias_valid_pixels} px")

        results[f"obj_{obj_id}_refined_p3d"] = refined_p3d.astype(np.float32)
        results[f"obj_{obj_id}_model_center"] = np.asarray(model_center, dtype=np.float32)
        results[f"obj_{obj_id}_pose_history"] = pose_history
        results[f"obj_{obj_id}_chamfer_scores"] = scores
        results[f"obj_{obj_id}_selected_idx"] = np.int32(best_idx)
        results[f"obj_{obj_id}_selection_reason"] = np.asarray(reason)
        results[f"obj_{obj_id}_valid_pixel_count"] = np.int32(valid_count)
        results[f"obj_{obj_id}_best_z_bias"] = np.float32(best_bias)
        results[f"obj_{obj_id}_bias_valid_pixels"] = np.int32(bias_valid_pixels)
        results[f"obj_{obj_id}_z_bias_history"] = z_bias_history
        results[f"obj_{obj_id}_bias_pixels_history"] = bias_pixels_history
        results[f"obj_{obj_id}_applied_scale_factor"] = np.float32(applied_scale_factor)
        results[f"obj_{obj_id}_mesh_diagonal"] = np.float32(verts_diagonal)

        # --- Write per-object debug artifacts ---
        if save_debug:
            # refinement.mp4: highlight selected frame with green tint
            if video_frames:
                try:
                    import imageio
                    out_frames = []
                    for idx, fr in enumerate(video_frames):
                        fr2 = fr.copy()
                        if idx == best_idx:
                            cv2.rectangle(fr2, (0, 0), (fr2.shape[1] - 1, fr2.shape[0] - 1),
                                          (0, 255, 0), 8)
                            cv2.putText(fr2, "SELECTED", (20, fr2.shape[0] - 20),
                                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
                        out_frames.append(fr2)
                    writer = imageio.get_writer(
                        str(debug_dir_obj / f"refinement{debug_suffix}.mp4"),
                        fps=5, codec="libx264", pixelformat="yuv420p",
                        output_params=["-crf", "28"])
                    for fr in out_frames:
                        writer.append_data(fr)
                    writer.close()
                except Exception as e:
                    logging.warning(f"obj_{obj_id}: refinement.mp4 write failed: {e}")

            # textured_after using selected pose
            try:
                vis_after, _ = draw_posed_mesh_p3d(
                    K=K_viz, img=rgb_viz.copy(),
                    pose=pose_history[best_idx], mesh=mesh, overlay_alpha=0.7,
                )
                cv2.imwrite(str(debug_dir_obj / f"textured_after{debug_suffix}.jpg"),
                            cv2.cvtColor(vis_after, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 90])
            except Exception as e:
                logging.warning(f"obj_{obj_id}: textured_after failed: {e}")

            # chamfer_curve.png (+ z-bias on secondary y-axis)
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                xs = np.arange(n_iter)
                finite = np.isfinite(scores)
                bias_finite = np.isfinite(z_bias_history)

                fig, ax = plt.subplots(figsize=(7.5, 4.0))
                # Chamfer on left y-axis
                if finite.any():
                    ys = np.where(finite, scores, np.nan)
                    ax.plot(xs, ys, marker="o", color="steelblue", label="Chamfer (m)")
                    ax.axvline(best_idx, color="green", linestyle="--", linewidth=1.5,
                               label=f"selected iter={best_idx}")
                    ax.axhline(scores[-1] if np.isfinite(scores[-1]) else 0,
                               color="gray", linestyle=":", linewidth=1,
                               label=f"last iter Chf={scores[-1]:.4f}")
                ax.set_xlabel("iter")
                ax.set_ylabel("Chamfer (m)", color="steelblue")
                ax.tick_params(axis="y", labelcolor="steelblue")
                ax.grid(True, alpha=0.3)

                # Z-bias on right y-axis
                ax2 = ax.twinx()
                if bias_finite.any():
                    bys = np.where(bias_finite, z_bias_history, np.nan)
                    ax2.plot(xs, bys, marker="s", color="darkorange",
                             alpha=0.85, label="z_bias = z_render − z_input (m)")
                ax2.axhline(0.0, color="red", linestyle="-", linewidth=0.8, alpha=0.6)
                ax2.set_ylabel("z-bias (m)  [+farther / -closer]", color="darkorange")
                ax2.tick_params(axis="y", labelcolor="darkorange")

                # Trend summary text for the bias panel
                if bias_finite.any():
                    bias_last10 = z_bias_history[max(0, n_iter - sel_cfg["last_k"]):]
                    bias_last10 = bias_last10[np.isfinite(bias_last10)]
                    if bias_last10.size > 0:
                        bmean = float(bias_last10.mean())
                        direction = (
                            "rendered FARTHER → would shrink"
                            if bmean > 0
                            else "rendered CLOSER → would grow"
                            if bmean < 0
                            else "≈0"
                        )
                        ax2.text(
                            0.98, 0.02,
                            f"last {bias_last10.size} iters mean bias = {bmean:+.4f}m\n{direction}",
                            transform=ax2.transAxes, ha="right", va="bottom", fontsize=8,
                            bbox=dict(boxstyle="round,pad=0.3", fc="wheat", alpha=0.7),
                        )

                pass_tag = f"  [pass={debug_label}]" if debug_label else ""
                scale_tag = (f"  mesh×{applied_scale_factor:.3f}"
                             if abs(applied_scale_factor - 1.0) > 1e-6 else "")
                ax.set_title(
                    f"obj_{obj_id}{pass_tag}{scale_tag}  "
                    f"diag={verts_diagonal:.3f}m  reason={reason}  "
                    f"final_bias={best_bias:+.4f}m"
                )

                # Combined legend (draw both axes' handles)
                h1, l1 = ax.get_legend_handles_labels()
                h2, l2 = ax2.get_legend_handles_labels()
                ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)

                fig.tight_layout()
                fig.savefig(str(debug_dir_obj / f"chamfer_curve{debug_suffix}.png"), dpi=120)
                plt.close(fig)
            except Exception as e:
                logging.warning(f"obj_{obj_id}: chamfer_curve.png failed: {e}")

            # fdp_quality.json
            try:
                import json
                bias_last_k = z_bias_history[max(0, n_iter - sel_cfg["last_k"]):]
                bias_last_k_finite = bias_last_k[np.isfinite(bias_last_k)]
                last_k_mean_bias = (float(bias_last_k_finite.mean())
                                    if bias_last_k_finite.size > 0 else None)
                quality = {
                    "debug_label": debug_label or None,
                    "applied_scale_factor": applied_scale_factor,
                    "mesh_diagonal_m": float(verts_diagonal),
                    "n_iter": int(n_iter),
                    "chamfer_scores": [float(s) if np.isfinite(s) else None for s in scores],
                    "z_bias_history_m": [float(b) if np.isfinite(b) else None
                                         for b in z_bias_history],
                    "bias_pixels_history": [int(n) for n in bias_pixels_history],
                    "last_k_mean_z_bias_m": last_k_mean_bias,
                    "bias_sign_note": "positive = rendered farther than input (mesh too large)",
                    "selected_idx": int(best_idx),
                    "selection_reason": str(reason),
                    "valid_pixel_count": int(valid_count),
                    "best_z_bias_m": float(best_bias) if np.isfinite(best_bias) else None,
                    "bias_valid_pixels": int(bias_valid_pixels),
                    "score_at_selected": float(scores[best_idx]) if np.isfinite(scores[best_idx]) else None,
                    "score_at_last": float(scores[-1]) if np.isfinite(scores[-1]) else None,
                }
                with open(debug_dir_obj / f"fdp_quality{debug_suffix}.json", "w") as fh:
                    json.dump(quality, fh, indent=2)
            except Exception as e:
                logging.warning(f"obj_{obj_id}: fdp_quality.json failed: {e}")

    np.savez(args.output, **results)
    logging.info(f"Output saved to {args.output}")


if __name__ == "__main__":
    main()
