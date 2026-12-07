"""Pose-quality utilities for FDP per-iteration pose selection.

Functions here stay in **OpenCV camera convention** (X-right, Y-down, Z-forward).
Both input-depth-lifted PCD and rendered-depth-lifted PCD live in the same
OpenCV camera space, so there is no coordinate flip to align — the Chamfer
distance between them is directly meaningful.

No dependency on losses.py or the wider fitter codebase. Only numpy + torch.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch


def lift_pcd(
    depth: np.ndarray,
    mask: np.ndarray,
    K: np.ndarray,
    device: torch.device | str = "cuda",
) -> Tuple[torch.Tensor, int]:
    """Back-project masked depth pixels into a 3D point cloud in OpenCV camera space.

    Args:
        depth: (H, W) float depth map in meters. 0 or negative = invalid.
        mask: (H, W) binary/uint8 mask; non-zero = in-object pixels.
        K: (3, 3) pinhole intrinsic (pixel coords).
        device: torch device for the output tensor.

    Returns:
        pcd: (N, 3) float32 tensor, N = # valid pixels (mask & depth>0).
        valid_count: int, number of valid pixels used.
    """
    if depth.ndim != 2 or mask.ndim != 2 or depth.shape != mask.shape:
        raise ValueError(
            f"lift_pcd: depth and mask must be 2D with matching shape, got "
            f"depth={depth.shape}, mask={mask.shape}"
        )

    fx = float(K[0, 0]); fy = float(K[1, 1])
    cx = float(K[0, 2]); cy = float(K[1, 2])

    mask_bool = mask > 0 if mask.dtype != bool else mask
    valid = mask_bool & (depth > 0)
    ys, xs = np.where(valid)
    valid_count = int(ys.size)

    if valid_count == 0:
        return torch.zeros(0, 3, dtype=torch.float32, device=device), 0

    z = depth[ys, xs].astype(np.float32)
    x = (xs.astype(np.float32) - cx) * z / fx
    y = (ys.astype(np.float32) - cy) * z / fy
    pts = np.stack([x, y, z], axis=1)
    return torch.from_numpy(pts).to(device), valid_count


def subsample_pcd(
    pcd: torch.Tensor,
    n: int,
    mode: str = "random",
    rng: np.random.Generator | None = None,
) -> torch.Tensor:
    """Subsample a PCD to at most `n` points.

    If pcd already has <= n points, return as-is.
    """
    N = pcd.shape[0]
    if N <= n or N == 0:
        return pcd
    if mode == "random":
        if rng is None:
            rng = np.random.default_rng(0)
        idx = rng.choice(N, size=n, replace=False)
        idx = torch.from_numpy(np.asarray(idx, dtype=np.int64)).to(pcd.device)
        return pcd.index_select(0, idx)
    elif mode == "stride":
        stride = max(N // n, 1)
        return pcd[::stride][:n]
    else:
        raise ValueError(f"Unknown subsample mode: {mode!r}")


def select_best_pose(
    scores: np.ndarray,
    last_k: int = 10,
    noise_rel: float = 0.02,
    valid_count: int = -1,
    min_valid: int = 200,
) -> Tuple[int, str]:
    """Pick the best pose index from per-iteration Chamfer scores.

    Decision tree (in order):
      1. If `valid_count < min_valid` → last iter (no reliable reference PCD).
         reason = "skipped_sparse_valid".
      2. If all scores are inf/NaN → last iter.
         reason = "skipped_all_invalid".
      3. Consider only the last `last_k` iters (shorter if fewer available).
         - NaN/inf entries are treated as +inf (effectively ignored by argmin).
         - If the finite entries in this window have std < min*noise_rel, the
           fluctuation is at noise level → keep the last iter.
           reason = "noise_fallback_last".
      4. Otherwise → argmin within the window. reason = "best_in_last_k".

    Args:
        scores: (N,) array of per-iteration Chamfer scores. `inf` or `nan`
            marks invalid iterations (e.g., degenerate pose, render failure).
        last_k: window size for selection. If scores is shorter, use all.
        noise_rel: relative noise threshold (std / min).
        valid_count: # valid pixels used to compute Chamfer (for min_valid gate).
            Pass -1 to skip this check.
        min_valid: minimum valid pixel count to trust Chamfer.

    Returns:
        (best_idx, reason): chosen iteration index into `scores`, and a string
            tag describing why. `best_idx` always equals `len(scores)-1` (last
            iter) whenever the reason is a fallback/skip, to preserve baseline
            behavior under degeneracy.
    """
    scores = np.asarray(scores, dtype=np.float64)
    N = len(scores)
    if N == 0:
        return 0, "skipped_empty"

    last_idx = N - 1

    if 0 <= valid_count < min_valid:
        return last_idx, "skipped_sparse_valid"

    finite_mask_all = np.isfinite(scores)
    if not finite_mask_all.any():
        return last_idx, "skipped_all_invalid"

    k = min(last_k, N)
    window = scores[N - k:]
    window_abs = np.arange(N - k, N)  # absolute indices
    finite = np.isfinite(window)
    if not finite.any():
        return last_idx, "skipped_all_invalid_in_window"

    finite_vals = window[finite]
    min_val = finite_vals.min()
    std_val = finite_vals.std()
    if min_val > 0 and std_val < min_val * noise_rel:
        return last_idx, "noise_fallback_last"

    # argmin within finite entries only; convert +inf for NaN so argmin ignores
    safe_window = np.where(finite, window, np.inf)
    local_best = int(np.argmin(safe_window))
    return int(window_abs[local_best]), "best_in_last_k"


def analyze_bias_consistency(
    z_bias_history: np.ndarray,
    last_k: int = 6,
    sign_majority_ratio: float = 0.8,
    snr_min: float = 1.0,
) -> dict:
    """Summarize the per-round z-bias trend to decide whether a scale retry is safe.

    The MV runner records per-round `z_bias_history` (rendered_z − input_z at
    the fused pose for that round). A retry is meaningful only if the bias
    trend is stable — an oscillating sign means FDP is still shuffling the
    mesh around, and shrinking/growing it will not help.

    Args:
        z_bias_history: (n_rounds,) float array. NaN for skipped rounds.
        last_k: consider the last `last_k` rounds (clamped to available).
        sign_majority_ratio: at least this fraction of finite last-K rounds
            must share the majority sign for the signal to count as consistent.
            (e.g., 0.8 = 5 of 6 or stricter).
        snr_min: |mean| / std of the finite last-K biases must exceed this
            for the signal to count as non-noise-driven. 1.0 is moderately
            lax; raise for a stricter "clearly-biased" gate.

    Returns:
        dict with:
          mean_bias_m:     float — mean bias across finite last-K rounds.
          std_bias_m:      float — std of finite last-K biases.
          sign_majority:   float — max(fraction_positive, fraction_negative).
          snr:             float — abs(mean) / std (inf if std==0).
          direction:       int — +1 / -1 / 0 (consistent direction; 0 = unstable).
          suggested_factor: float — 0.95 / 1.05 / 1.0 (latter when unstable).
          consistent:      bool — overall gate passes both tests.
          n_finite:        int — # finite rounds in the window.
    """
    z = np.asarray(z_bias_history, dtype=np.float64)
    n = len(z)
    window = z[max(0, n - last_k):] if n > 0 else z
    finite = window[np.isfinite(window)]
    n_finite = int(finite.size)

    if n_finite < 2:
        return {
            "mean_bias_m": float(finite.mean()) if n_finite == 1 else float("nan"),
            "std_bias_m": 0.0 if n_finite <= 1 else float("nan"),
            "sign_majority": 1.0 if n_finite == 1 else 0.0,
            "snr": float("inf") if n_finite == 1 else 0.0,
            "direction": int(np.sign(finite[0])) if n_finite == 1 else 0,
            "suggested_factor": 1.0,
            "consistent": False,
            "n_finite": n_finite,
        }

    mean = float(finite.mean())
    std = float(finite.std())
    n_pos = int((finite > 0).sum())
    n_neg = int((finite < 0).sum())
    sign_majority = max(n_pos, n_neg) / max(n_finite, 1)
    snr = float("inf") if std < 1e-9 else abs(mean) / std

    majority_dir = 1 if n_pos >= n_neg else -1
    mean_sign = 1 if mean > 0 else (-1 if mean < 0 else 0)

    consistent = (
        sign_majority >= sign_majority_ratio
        and snr >= snr_min
        and mean_sign == majority_dir
        and mean_sign != 0
    )
    direction = mean_sign if consistent else 0

    # Scale direction convention (identical to SV):
    #   bias > 0 (rendered farther than input) ⇒ mesh too large ⇒ 0.95 (shrink)
    #   bias < 0 (rendered closer than input)   ⇒ mesh too small ⇒ 1.05 (grow)
    if direction > 0:
        suggested = 0.95
    elif direction < 0:
        suggested = 1.05
    else:
        suggested = 1.0

    return {
        "mean_bias_m": mean,
        "std_bias_m": std,
        "sign_majority": sign_majority,
        "snr": snr,
        "direction": direction,
        "suggested_factor": suggested,
        "consistent": consistent,
        "n_finite": n_finite,
    }


def render_metric_depth(
    mesh_tensors: dict,
    glctx,
    pose_cv: np.ndarray,
    K: np.ndarray,
    H: int,
    W: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Render a mesh at a given OpenCV pose, returning metric camera-space depth.

    Uses the same nvdiffrast path FoundationPose uses internally, so the
    rendered pose convention automatically matches FDP's est.pose_last.

    Args:
        mesh_tensors: FDP-style mesh_tensors dict (from `make_mesh_tensors`).
            Typically `est.mesh_tensors` — this is the **centered** mesh; the
            pose you pass must be in the corresponding centered frame.
        glctx: nvdiffrast CUDA rasterize context (typically `est.glctx`).
        pose_cv: (4, 4) OpenCV ob_in_cam pose. For FDP, pass the centered pose
            (i.e., `est.pose_last.cpu().numpy()` after `_to_centered_frame`).
        K: (3, 3) pinhole intrinsic at (H, W) resolution.
        H, W: output resolution.

    Returns:
        depth: (H, W) float32 array, meters in OpenCV camera Z. Background = 0.
        mask: (H, W) bool array, True where mesh is rendered.
    """
    # FDP's nvdiffrast_render lives in the FoundationPose submodule; import lazily
    # so this module stays importable without the submodule on sys.path.
    from Utils import nvdiffrast_render

    ob_in_cams = torch.as_tensor(
        pose_cv.reshape(1, 4, 4), dtype=torch.float32, device="cuda"
    )
    _color, depth_t, _normal = nvdiffrast_render(
        K=K.astype(np.float64),
        H=H, W=W,
        ob_in_cams=ob_in_cams,
        glctx=glctx,
        mesh_tensors=mesh_tensors,
        output_size=np.asarray([H, W]),
    )
    # depth_t: (1, H, W) in camera-space Z (meters); background = 0
    depth = depth_t[0].detach().cpu().numpy().astype(np.float32)
    mask = depth > 0
    return depth, mask


def chamfer(A: torch.Tensor, B: torch.Tensor) -> float:
    """Symmetric Chamfer distance between two point clouds (OpenCV space, meters).

    score = 0.5 * (mean_{a in A} min_{b in B} ||a-b|| + mean_{b in B} min_{a in A} ||a-b||)

    Args:
        A: (N, 3) float tensor.
        B: (M, 3) float tensor.

    Returns:
        Python float. Returns math.inf if either PCD is empty.
    """
    if A.numel() == 0 or B.numel() == 0:
        return math.inf
    # Use the non-mm path: torch.cdist's default (matmul-based) expansion has
    # ~1e-4 float noise at unit scale — not acceptable when comparing PCD pairs
    # that differ by mm (object sizes ~0.1–1 m). The explicit pairwise diff
    # computes exact L2 without numerical cancellation.
    d = torch.cdist(A, B, p=2, compute_mode="donot_use_mm_for_euclid_dist")
    d_AB = d.min(dim=1).values.mean()
    d_BA = d.min(dim=0).values.mean()
    return float(0.5 * (d_AB + d_BA).item())
