"""Post-FDP Table/Desk Top-Plane Refinement.

Standalone refinement stage: for objects categorized as `table` or `desk`,
snap the mesh top plane onto a MoGe-detected upper plane, then optimize 4 DOF
(yaw, in-plane tx/ty, isotropic log_s) against the existing FDP pose.

Runs AFTER `extract_floor_wall_planes_from_mesh.py` so the floor plane is
available as the up-direction source. Replaces files in-place under
`{exp_subdir}/final/{obj_id}/` and logs details under
`{exp_subdir}/final_plane_refine_log/{obj_id}/`. A first-run snapshot of
`final/` is preserved under `final_pre_refine/{obj_id}/` so `--force_rerun`
is reproducible.

Decoupled from the fitter's `main.py` / `ObjectState`. Only imports:
- `fdp/pose_quality.py` (standalone: lift_pcd, render_metric_depth, chamfer, subsample_pcd)
- `get_floor_plane_from_mask`, `convert_cv_to_p3d` (inlined below)
- `Utils.make_mesh_tensors` from EnhancedFoundationPose (for nvdiffrast mesh tensor format)



Upper-plane extraction logic (how the MoGe tabletop plane is found)
-------------------------------------------------------------------

Goal: given MoGe metric depth, the object's raw_mask, and the scene's
floor-derived `up` direction, return the 3D plane of the object's *top*
surface (tabletop) plus its RANSAC inlier points, in the OpenCV camera frame.

The implementation lives in `extract_moge_upper_plane_cv()` (steps 1-5);
step 6 is enforced by `_refine_core()` after this function returns.

    ┌──────────────────────────────────────────────────────────────┐
    │ inputs: depth_resized (H,W), raw_mask (H,W), K_px, up_cam_cv │
    └───────────────────────────┬──────────────────────────────────┘
                                │
    (1) Per-pixel surface normals from depth (finite differences, CV frame)
                                │
    (2) Upward-facing filter:
            normal · up_cam_cv > cos(UPWARD_NORMAL_ANGLE_DEG)     [=25 deg]
            AND raw_mask > 0 AND depth > 0
            → `upward_pix` (drops side walls, legs, vertical faces)
            skip if upward_pix.sum() < UPPER_REGION_MIN_PIXELS    [=100 px]
                                │
    (3) Upper-region BAND gate — isolate the tabletop surface by keeping
            pixels in a percentile band of height, not just above a cutoff:
            lift pixels to 3D, h_cam = pts · up_cam_cv
            thr_lo = percentile(h_cam[upward_pix], UPPER_REGION_PERCENTILE_LOW)   [=50]
            thr_hi = percentile(h_cam[upward_pix], UPPER_REGION_PERCENTILE_HIGH)  [=95]
            `upper_gate = upward_pix AND thr_lo <= h_cam <= thr_hi`
            Rationale: `thr_lo` excludes lower surfaces (under-shelf,
            stretcher, floor bleed); `thr_hi` excludes the top-most spikes
            (objects on the tabletop, MoGe depth noise). The SVD refit in
            step 4b recovers the truncated tabletop pixels, so losing the
            top+bottom slices here is harmless for single-tier tables and
            beneficial for multi-tier / cluttered scenes.
            skip if upper_gate.sum() < UPPER_REGION_MIN_PIXELS
                                │
    (4) RANSAC plane fit on `upper_gate` pixels (via get_floor_plane_from_mask,
            c2w=I so output stays in CV camera space):
            inlier iff perpendicular distance <= MOGE_RANSAC_THRESHOLD_M  [=0.01 m]
            trials = MOGE_RANSAC_TRIALS                                    [=1000]
            skip if len(inlier_pts) < MOGE_RANSAC_MIN_INLIERS              [=50]
            flip normal so it points along up_cam_cv (toward camera up)
                                │
    (4b) Inlier expansion + SVD refit on the full mask-and-valid-depth pool:
            steps 1-3 were *selection* only. Drop all pre-filters (upward
            filter, band gate) and consider every pixel in
            (raw_mask AND depth>0) whose perpendicular distance to the
            step-4 plane is <= MOGE_RANSAC_THRESHOLD_M; SVD-refit on that
            expanded set. The 1 cm plane band alone rejects walls, floor
            bleed, under-shelves and off-plane clutter since they lie far
            beyond the band. Recovers tabletop edge pixels lost to noisy
            finite-difference normals at edges plus any truncated by the
            percentile band.
                                │
    (5) Horizontality sanity check on the *fitted* plane:
            |n_d · up_cam_cv| >= cos(NON_HORIZONTAL_MAX_ANGLE_DEG)        [=30 deg]
            else skip NON_HORIZONTAL_DETECTED_PLANE
            (catches RANSAC converging to a wall / tilted surface)
                                │
    returns (n_d_cv, p_d_cv, inlier_pts_cv, diag)                          # end of
                                │                                          # function
    ────────────────────────────┼──────────────────────────────────────────
                                │                                          # in
    (6) Floor-gap guard in `_refine_core`:                                 # caller
            height_gap = (p_d_p3d - floor_centroid_p3d) · up_world_p3d
            if |height_gap| < PLANE_IS_FLOOR_MAX_GAP_M                    [=0.05 m]
                skip PLANE_IS_FLOOR
            (guards against fitting the floor itself, e.g. when the raw_mask
             includes a lot of ground pixels for thin tables)

Tuning notes:
  - UPPER_REGION_PERCENTILE_LOW / _HIGH define the band used only for
    RANSAC selection. LOW excludes below-tabletop surfaces, HIGH excludes
    height spikes (objects sitting on the tabletop, MoGe noise pushing
    isolated pixels above the plane). The 4b expansion recovers the
    truncated tabletop, so this band can be fairly narrow.
  - MOGE_RANSAC_THRESHOLD_M is metric (meters) and defines both the RANSAC
    inlier tolerance and the 4b expansion band. Default 1 cm balances
    coverage vs. tightness; 0.5 cm is a stricter alternative for clean
    flat surfaces.
  - UPPER_REGION_MIN_PIXELS is a raw pixel count — resolution-dependent.
    Consider replacing with a fractional gate if pipeline output sizes
    vary.
  - NON_HORIZONTAL_MAX_ANGLE_DEG rejects non-tabletop fits; borderline
    objects that land just past 30 deg are skipped even though the fit is
    usable. A value of ~35 deg is a safe relaxation.
  - PLANE_IS_FLOOR_MAX_GAP_M is metric; very low tables (<5 cm) can be
    false-rejected as floor — scale-aware or per-object thresholds help.

"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import shutil
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import trimesh


# ---------------------------------------------------------------------------
# Path setup — import FDP utilities and FoundationPose Utils.make_mesh_tensors
# ---------------------------------------------------------------------------

_THIS_DIR = Path(__file__).resolve().parent
_FDP_DIR = _THIS_DIR / "fdp"
_CODES_DIR = _THIS_DIR.parents[1]  # repo root (for simuscene.common.scene_distributor)
for _p in (_FDP_DIR, _THIS_DIR, _CODES_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from pose_quality import (  # noqa: E402
    lift_pcd, subsample_pcd, chamfer, render_metric_depth,
)

# Floor-plane helpers (`get_floor_plane_from_mask`, `convert_cv_to_p3d`), inlined to keep
# this script free of heavy sam3 imports.
from sklearn.linear_model import RANSACRegressor  # noqa: E402


def get_floor_plane_from_mask(
    floor_mask: np.ndarray,
    depth: np.ndarray,
    K: np.ndarray,
    c2w: Optional[np.ndarray] = None,
    ransac_trials: int = 1000,
    ransac_threshold: float = 0.05,
    min_floor_coverage: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inlined copy of 0120_robust_plane_extraction.get_floor_plane_from_mask.

    Fits a plane (y = a*x + b*z + c) via RANSAC to back-projected masked
    depth. Returns `(params_6d, inlier_points, all_points)` in world space
    (`c2w` applied). Normal is forced to point DOWN in CV (normal[1] >= 0) —
    caller must negate for a tabletop.
    """
    if c2w is None:
        c2w = np.eye(4)

    H, W = depth.shape
    mH, mW = floor_mask.shape
    if (H, W) != (mH, mW):
        depth = cv2.resize(depth, (mW, mH), interpolation=cv2.INTER_NEAREST)

    K = K.copy()
    K[0, 0] = K[0, 0] * (mW / W)
    K[1, 1] = K[1, 1] * (mH / H)
    K[0, 2] = K[0, 2] * (mW / W)
    K[1, 2] = K[1, 2] * (mH / H)

    floor_coords = np.where(floor_mask)
    v_coords = floor_coords[0]
    u_coords = floor_coords[1]
    z_vals = depth[v_coords, u_coords]
    valid = z_vals > 0
    v_coords = v_coords[valid]
    u_coords = u_coords[valid]
    z_vals = z_vals[valid]

    total_pixels = mH * mW
    min_pixels = min_floor_coverage * total_pixels
    if len(z_vals) < min_pixels:
        raise ValueError(
            f"Not enough valid depth points: {len(z_vals)} < {min_pixels:.0f} "
            f"({min_floor_coverage * 100:.0f}% of {total_pixels})"
        )

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    x_cam = (u_coords - cx) * z_vals / fx
    y_cam = (v_coords - cy) * z_vals / fy
    z_cam = z_vals
    points_cam = np.stack([x_cam, y_cam, z_cam, np.ones_like(z_cam)], axis=1)
    points_world = (c2w @ points_cam.T).T[:, :3]

    X = points_world[:, [0, 2]]
    y = points_world[:, 1]

    ransac = RANSACRegressor(
        max_trials=ransac_trials,
        residual_threshold=ransac_threshold,
        random_state=42,
    )
    ransac.fit(X, y)

    a = ransac.estimator_.coef_[0]
    b = ransac.estimator_.coef_[1]
    c = ransac.estimator_.intercept_

    normal = np.array([a, -1.0, b])
    normal = normal / np.linalg.norm(normal)
    if normal[1] < 0:
        normal = -normal

    inlier_mask = ransac.inlier_mask_
    inlier_points = points_world[inlier_mask]
    n_inliers = int(inlier_mask.sum())
    if n_inliers < min_pixels:
        raise ValueError(
            f"Not enough RANSAC inliers: {n_inliers} < {min_pixels:.0f} "
            f"({min_floor_coverage * 100:.0f}% of {total_pixels})"
        )

    centroid_x = float(np.mean(inlier_points[:, 0]))
    centroid_z = float(np.mean(inlier_points[:, 2]))
    centroid_y = a * centroid_x + b * centroid_z + c
    centroid = np.array([centroid_x, centroid_y, centroid_z])

    floor_params = np.concatenate([normal, centroid])
    return floor_params, inlier_points, points_world


def convert_cv_to_p3d(floor_params: np.ndarray) -> np.ndarray:
    """Inlined copy of 0120_robust_plane_extraction.convert_cv_to_p3d.

    OpenCV→P3D flip of a 6D plane descriptor [normal (3), point (3)].
    """
    normal = floor_params[:3]
    point = floor_params[3:]
    normal_p3d = np.array([-normal[0], -normal[1], normal[2]])
    point_p3d = np.array([-point[0], -point[1], point[2]])
    return np.concatenate([normal_p3d, point_p3d])


DEFAULT_FDP_CODE_DIR = str(_THIS_DIR.parents[1] / "third_party" / "FoundationPose")


def _ensure_foundationpose_on_path(fdp_code_dir: str) -> None:
    if fdp_code_dir not in sys.path:
        sys.path.insert(0, fdp_code_dir)


# ---------------------------------------------------------------------------
# Constants — thresholds (kept near the top for easy tuning)
# ---------------------------------------------------------------------------

UPWARD_NORMAL_ANGLE_DEG = 25.0
# Upper-region height band: keep points in [LOW, HIGH] percentile of h_cam
# among upward-facing pixels. LOW cuts below-tabletop surfaces (under-shelf,
# stretcher, floor bleed). HIGH cuts spikes above the tabletop (objects on
# the surface, MoGe depth noise pushing isolated pixels above the plane).
UPPER_REGION_PERCENTILE_LOW = 50.0          # keep points >= this percentile
UPPER_REGION_PERCENTILE_HIGH = 95.0         # keep points <= this percentile
UPPER_REGION_MIN_PIXELS = 100
MOGE_RANSAC_MIN_INLIERS = 50
MOGE_RANSAC_THRESHOLD_M = 0.01              # 1 cm — tabletops are flat
MOGE_RANSAC_TRIALS = 1000
NON_HORIZONTAL_MAX_ANGLE_DEG = 30.0
PLANE_IS_FLOOR_MAX_GAP_M = 0.05

EPS_THIN_TIGHT = 0.005                      # 0.5% of canonical up-extent
EPS_THIN_RELAXED = 0.02                     # 2% retry for thin slabs
EPS_THIN_MIN_M = 0.002                      # absolute floor: 2mm (mesh discretization)
CANONICAL_TOP_MIN_VERTICES = 50
DOMINANT_AXIS_CONFIDENCE = 0.8              # if |up_canonical[k]| > this, use axis-k directly

MESH_TOP_NORMAL_OPPOSITE_THR = -0.9999
MESH_TOP_LARGELY_OPPOSITE_THR = -0.5

OBJECT_MASK_MIN_FRACTION = 0.01

ADAM_LR = 0.02
ADAM_MAX_ITERS = 100
ADAM_STALE_STOP = 15
ADAM_REL_IMPROVE_STOP = 1e-3
REG_WEIGHT = 0.002                          # multiplier on chamfer_init.
# Rationale for the low default: the MoGe inlier PCD captures the actual
# tabletop shape (incl. asymmetric footprint / edges), so Chamfer has a
# well-defined unique minimum near the FDP init for normal
# (non-pathologically-symmetric) tables. The regularizer is kept at a small
# non-zero value as a safety net for degenerate symmetric cases (perfectly
# round / square tabletops seen from straight above). Override via
# --reg_weight CLI flag.

BOUND_THETA_DEG = 20.0
BOUND_TXY_M = 0.15
BOUND_LOG_S = 0.25

PCD_SUBSAMPLE_N = 4000


# ---------------------------------------------------------------------------
# Category matching
# ---------------------------------------------------------------------------

DEFAULT_CATEGORIES = ("table", "desk")
DEFAULT_BAN_TOKENS = ("lamp", "keyboard", "phone", "organizer",
                      "tablet", "keypad", "turntable")


def tokenize_phrase_stem(stem: str) -> List[str]:
    """Split a phrase_*.txt stem into lowercased tokens (empty-stripped).

    `stem` is everything after `phrase_` up to `.txt`. Separators: `_`, `,`.
    """
    s = stem.lower()
    # Replace commas with underscores, then split.
    s = s.replace(",", "_")
    return [t for t in s.split("_") if t]


def match_category(tokens: List[str], categories: Tuple[str, ...],
                   ban_tokens: Tuple[str, ...]) -> Optional[str]:
    """Return matched category name, or None.

    Match if any token ∈ categories AND no token ∈ ban_tokens.
    """
    ban = set(ban_tokens)
    if any(t in ban for t in tokens):
        return None
    for cat in categories:
        if cat in tokens:
            return cat
    return None


# ---------------------------------------------------------------------------
# Intrinsic + depth/mask helpers
# ---------------------------------------------------------------------------

def denormalize_intrinsics(K_norm: np.ndarray, W: int, H: int) -> np.ndarray:
    """Denormalize MoGe's normalized K (fx≈0.93, cx=0.5) to pixel-space at (H, W).

    MoGe stores K as normalized where fx, cx are fractions of image width and
    fy, cy are fractions of image height. Pixel-space: fx_px = fx_norm * W, etc.
    """
    K = K_norm.copy().astype(np.float64)
    K[0, 0] *= W
    K[0, 2] *= W
    K[1, 1] *= H
    K[1, 2] *= H
    return K


def load_depth_npz(depth_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load MoGe depth.npz. Returns (depth_HxW_float32, K_norm_3x3)."""
    data = np.load(depth_path)
    if "depth" in data:
        depth = data["depth"].astype(np.float32)
    elif "depth_m" in data:
        depth = data["depth_m"].astype(np.float32)
    else:
        raise KeyError(f"depth.npz missing depth/depth_m key. Keys: {list(data.keys())}")
    if "intrinsics" in data:
        K = data["intrinsics"].astype(np.float64)
    elif "K" in data:
        K = data["K"].astype(np.float64)
    else:
        raise KeyError(f"depth.npz missing intrinsics/K key. Keys: {list(data.keys())}")
    return depth, K


def load_pi3_input_depth(pkl_path: Path,
                         min_conf: float = 0.10) -> Tuple[np.ndarray, np.ndarray]:
    """Load Pi3 input-view metric depth + pixel-space intrinsic from a pose pkl.

    Same loader as the MV plane extractor (planes_mv/). Returns the same `(depth, K)` pair
    so refine_table_plane stays consistent with whatever floor/wall planes the
    MV pipeline produced.

    Schema:
        data = pickle.load(pkl_path)
        view = data["views"]["input"] (or first key if "input" missing)
        depth = view["depth_input"] * data["depth_scale_factor"]
        K     = view["intrinsic_input_orig"]   # already in pixel space
        pixels with view["depth_conf_input"] < min_conf are zeroed.

    Returns:
        depth_metric (H_pi3, W_pi3) float32, low-conf pixels zeroed.
        K_pi3 (3, 3) float64 in pixel space at depth resolution.
    """
    if not pkl_path.is_file():
        raise FileNotFoundError(f"Pi3 pose pickle missing: {pkl_path}")

    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    if not isinstance(data, dict) or "views" not in data:
        raise ValueError(f"Unexpected Pi3 pickle schema in {pkl_path}: "
                         f"top-level keys={list(data.keys()) if isinstance(data, dict) else type(data)}")

    views = data["views"]
    view = views["input"] if "input" in views else views[next(iter(views))]

    depth_input = np.asarray(view["depth_input"], dtype=np.float32)
    conf_input = np.asarray(view["depth_conf_input"], dtype=np.float32)
    K = np.asarray(view["intrinsic_input_orig"], dtype=np.float64).copy()

    scale = data.get("depth_scale_factor", None)
    try:
        scale = float(scale)
    except (TypeError, ValueError):
        scale = float("nan")
    if not np.isfinite(scale) or scale <= 0:
        logging.warning(f"depth_scale_factor invalid ({scale}); falling back to 1.0")
        scale = 1.0
    depth_metric = depth_input * scale

    bad = ~(np.isfinite(depth_metric) & (depth_metric > 0) & (conf_input >= min_conf))
    if bad.any():
        depth_metric = depth_metric.copy()
        depth_metric[bad] = 0.0

    return depth_metric, K


def rescale_intrinsics(K_px: np.ndarray, src_hw: Tuple[int, int],
                       dst_hw: Tuple[int, int]) -> np.ndarray:
    """Rescale a pixel-space K from src (H, W) to dst (H, W)."""
    K = K_px.copy().astype(np.float64)
    sH, sW = src_hw
    dH, dW = dst_hw
    sx = dW / float(sW)
    sy = dH / float(sH)
    K[0, 0] *= sx
    K[0, 2] *= sx
    K[1, 1] *= sy
    K[1, 2] *= sy
    return K


def resize_depth_to_mask(depth: np.ndarray, mask_shape: Tuple[int, int]) -> np.ndarray:
    """INTER_NEAREST resize depth to mask resolution (H, W)."""
    mH, mW = mask_shape
    if depth.shape == (mH, mW):
        return depth
    return cv2.resize(depth, (mW, mH), interpolation=cv2.INTER_NEAREST)


def load_binary_mask(mask_path: Path) -> np.ndarray:
    """Load a mask image, return binary uint8 (H, W) with 0/1 values."""
    img = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Cannot read mask: {mask_path}")
    if img.ndim == 3:
        img = img[..., 0]
    return (img > 127).astype(np.uint8)


# ---------------------------------------------------------------------------
# Normals from depth (finite differences in camera space)
# ---------------------------------------------------------------------------

def compute_normals_from_depth(depth: np.ndarray, mask: np.ndarray,
                                K_px: np.ndarray) -> np.ndarray:
    """Return (H, W, 3) per-pixel OUTWARD normals in OpenCV camera space.

    Derives unit normals from 3D-point finite differences. The cross product
    is `dP/dv × dP/du` (NOT `dP/du × dP/dv`) so the resulting normal points
    TOWARD the camera (−Z side) for visible surfaces — i.e., the geometric
    outward normal. Proof for a flat camera-facing plane (z=const):
        ∂P/∂u ≈ (+a, 0, 0),   ∂P/∂v ≈ (0, +b, 0)
        cross(∂P/∂v, ∂P/∂u) = (0, 0, −ab)     ← −Z = back toward camera ✓
    With the reversed order (cross(du, dv)) the normal would point INTO the
    surface, so upward-facing tabletop pixels would be filtered out and
    downward-facing (underside) pixels kept.

    Invalid pixels (mask=0 or depth<=0) get zero vector.
    """
    H, W = depth.shape
    u = np.arange(W)[None, :].repeat(H, axis=0).astype(np.float32)
    v = np.arange(H)[:, None].repeat(W, axis=1).astype(np.float32)
    fx, fy = K_px[0, 0], K_px[1, 1]
    cx, cy = K_px[0, 2], K_px[1, 2]
    z = depth.astype(np.float32)
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    P = np.stack([x, y, z], axis=-1)  # (H, W, 3)

    dP_du = np.zeros_like(P)
    dP_dv = np.zeros_like(P)
    dP_du[:, 1:-1] = P[:, 2:] - P[:, :-2]
    dP_dv[1:-1, :] = P[2:, :] - P[:-2, :]

    # Outward normal (toward camera) for visible surfaces.
    n = np.cross(dP_dv, dP_du)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    valid = (norm > 1e-6) & (depth > 0)[..., None] & (mask > 0)[..., None]
    n_out = np.where(valid, n / np.where(norm > 1e-6, norm, 1.0), 0.0)
    return n_out.astype(np.float32)


# ---------------------------------------------------------------------------
# Math utilities
# ---------------------------------------------------------------------------

def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if n < 1e-9:
        raise ValueError(f"Cannot normalize zero vector: {v}")
    return v / n


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([
        [0, -v[2], v[1]],
        [v[2], 0, -v[0]],
        [-v[1], v[0], 0],
    ], dtype=np.float64)


def rodrigues_from_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation matrix from unit axis and angle (radians)."""
    K = _skew(axis)
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def rodrigues_align(n_from: np.ndarray, n_to: np.ndarray) -> Tuple[np.ndarray, float]:
    """Minimal rotation sending unit n_from → unit n_to. Returns (R, cos_angle)."""
    cos_a = float(np.clip(n_from @ n_to, -1.0, 1.0))
    if cos_a > 0.9999:
        return np.eye(3), cos_a
    if cos_a < -0.9999:
        raise ValueError("Near-180° rotation has no unique axis")
    axis = np.cross(n_from, n_to)
    axis = _normalize(axis)
    angle = np.arccos(cos_a)
    return rodrigues_from_axis_angle(axis, angle), cos_a


# ---------------------------------------------------------------------------
# P3D ↔ CV conversions (vectors / points, 3-vec)
# ---------------------------------------------------------------------------

_FLIP_P3D_CV = np.array([-1.0, -1.0, 1.0], dtype=np.float64)


def cv_to_p3d_vec(v: np.ndarray) -> np.ndarray:
    """CV ↔ P3D sign flip for a (..., 3) array."""
    return v * _FLIP_P3D_CV


# ---------------------------------------------------------------------------
# Skip-reason enum + per-object result carrier
# ---------------------------------------------------------------------------

class SkipReason:
    NO_FLOOR_PLANE = "no_floor_plane"
    THIN_TOP_INSUFFICIENT = "thin_top_insufficient"
    UPPER_REGION_EMPTY = "upper_region_empty"
    SPARSE_MOGE_PLANE = "sparse_moge_plane"
    MOGE_PLANE_FIT_FAILED = "moge_plane_fit_failed"
    NON_HORIZONTAL_DETECTED_PLANE = "non_horizontal_detected_plane"
    PLANE_IS_FLOOR = "plane_is_floor"
    MESH_TOP_OPPOSITE_TO_DETECTED = "mesh_top_opposite_to_detected"
    OBJECT_MASK_TOO_SMALL = "object_mask_too_small"
    # Pre-condition failures (no top-plane fit attempted):
    MISSING_FDP_OUTPUT = "missing_fdp_output"
    MISSING_DEPTH = "missing_depth"
    MISSING_MASK = "missing_mask"


class RefineSkip(Exception):
    """Raised internally to abort refinement for a specific reason."""

    def __init__(self, reason: str, **extras):
        self.reason = reason
        self.extras = extras
        super().__init__(f"{reason}: {extras}")


@dataclass
class ObjectResult:
    obj_id: int
    phrase_stem: str
    tokens: List[str]
    matched_category: Optional[str] = None
    status: str = "skipped"                 # "success" | "skipped"
    skip_reason: Optional[str] = None
    numeric: Dict[str, float] = field(default_factory=dict)
    dof: Dict[str, float] = field(default_factory=dict)
    chamfer: Dict[str, float] = field(default_factory=dict)
    bounds_hit: Dict[str, bool] = field(default_factory=dict)
    timing_sec: float = 0.0
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Canonical-space top-plane identification
# ---------------------------------------------------------------------------

def reconstruct_canonical_verts(v_world: np.ndarray, R_fdp: np.ndarray,
                                  t_fdp: np.ndarray, s_xyz_fdp: np.ndarray) -> np.ndarray:
    """Invert FDP transform: v_world = R @ (v_can * s_xyz) + t → v_can."""
    # (N, 3) after applying inverse translation, inverse rotation, per-axis divide.
    v_centered = v_world - t_fdp[None, :]
    # Row vectors: v_world_row = v_local_scaled_row @ R.T + t_row, so
    # v_local_scaled_row = (v_world_row - t_row) @ R  (R orthonormal).
    v_local_scaled = v_centered @ R_fdp
    return v_local_scaled / s_xyz_fdp[None, :]


def identify_top_plane_canonical(v_can: np.ndarray, up_canonical: np.ndarray,
                                 ) -> Tuple[np.ndarray, float, float, int]:
    """Pick canonical-space top vertex indices via ε_thin band.

    When `up_canonical` is strongly axis-aligned (|component| > 0.8), we use
    ONLY that canonical axis as the height coordinate. This matters for thin
    slab meshes (e.g., SAM3D tabletop only), where projecting onto a slightly-
    tilted `up_canonical` lets the in-plane spread dominate the extent and
    collapses the top band to a sparse corner cluster.

    Returns (top_idx, eps_used_frac, up_dot_z, dominant_axis).
    Raises RefineSkip on failure.
    """
    up_abs = np.abs(up_canonical)
    dom_axis = int(np.argmax(up_abs))
    dom_confidence = float(up_abs[dom_axis])
    up_dot_z = float(abs(up_canonical[2]))

    if dom_confidence >= DOMINANT_AXIS_CONFIDENCE:
        sign = float(np.sign(up_canonical[dom_axis]))
        h_can = sign * v_can[:, dom_axis]
    else:
        h_can = v_can @ up_canonical

    h_max = float(h_can.max())
    h_min = float(h_can.min())
    extent = h_max - h_min
    if extent < 1e-5:
        raise RefineSkip(SkipReason.THIN_TOP_INSUFFICIENT,
                          canonical_extent_m=extent,
                          dominant_axis=dom_axis,
                          dominant_axis_confidence=dom_confidence)

    for eps_frac in (EPS_THIN_TIGHT, EPS_THIN_RELAXED):
        eps = max(eps_frac * extent, EPS_THIN_MIN_M)
        idx = np.where(h_can > h_max - eps)[0]
        if len(idx) >= CANONICAL_TOP_MIN_VERTICES:
            return idx, eps_frac, up_dot_z, dom_axis
    raise RefineSkip(SkipReason.THIN_TOP_INSUFFICIENT,
                      canonical_top_vertex_count=int(len(idx)),
                      canonical_extent_m=extent,
                      dominant_axis=dom_axis,
                      dominant_axis_confidence=dom_confidence)


def fit_plane_svd(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """SVD plane fit. Returns (unit_normal, centroid)."""
    centroid = points.mean(axis=0)
    centered = points - centroid
    # Smallest singular vector = plane normal
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    normal = vh[-1]
    return _normalize(normal), centroid


# ---------------------------------------------------------------------------
# MoGe upper-plane extraction
# ---------------------------------------------------------------------------

def extract_moge_upper_plane_cv(depth_resized: np.ndarray, raw_mask: np.ndarray,
                                 K_px: np.ndarray, up_cam_cv: np.ndarray,
                                 ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """Extract tabletop plane from MoGe depth restricted to `raw_mask`.

    Returns:
        n_d_cv: (3,) plane normal in CV camera space, pointing UP (toward camera for tabletop).
        p_d_cv: (3,) plane centroid in CV.
        inlier_pts_cv: (K, 3) RANSAC inlier points in CV.
        diag: dict with counts / gates for logging.

    Raises RefineSkip on any failure.
    """
    # Per-pixel normals (CV camera space)
    normals = compute_normals_from_depth(depth_resized, raw_mask, K_px)  # (H, W, 3)

    # Upward-normal filter
    cos_thr = np.cos(np.deg2rad(UPWARD_NORMAL_ANGLE_DEG))
    dot_up = normals @ up_cam_cv
    upward_pix = (dot_up > cos_thr) & (raw_mask > 0) & (depth_resized > 0)

    if upward_pix.sum() < UPPER_REGION_MIN_PIXELS:
        raise RefineSkip(SkipReason.UPPER_REGION_EMPTY,
                          upward_pixel_count=int(upward_pix.sum()))

    # 3D points at every upward pixel for the upper-region gate
    H, W = depth_resized.shape
    u = np.arange(W)[None, :].repeat(H, axis=0)
    v = np.arange(H)[:, None].repeat(W, axis=1)
    fx, fy = K_px[0, 0], K_px[1, 1]
    cx, cy = K_px[0, 2], K_px[1, 2]
    z = depth_resized.astype(np.float32)
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    pts3 = np.stack([x, y, z], axis=-1).astype(np.float32)

    h_cam = pts3[..., 0] * up_cam_cv[0] + pts3[..., 1] * up_cam_cv[1] + pts3[..., 2] * up_cam_cv[2]

    # Upper-region band gate: keep points in [LOW, HIGH] percentile of
    # h_cam among upward-filtered pixels. LOW excludes lower-height
    # surfaces (under-shelf / stretcher / floor bleed); HIGH excludes the
    # top outliers (objects sitting on the tabletop, MoGe height noise).
    h_upward = h_cam[upward_pix]
    thr_h_low = float(np.percentile(h_upward, UPPER_REGION_PERCENTILE_LOW))
    thr_h_high = float(np.percentile(h_upward, UPPER_REGION_PERCENTILE_HIGH))
    upper_gate = upward_pix & (h_cam >= thr_h_low) & (h_cam <= thr_h_high)

    if upper_gate.sum() < UPPER_REGION_MIN_PIXELS:
        raise RefineSkip(SkipReason.UPPER_REGION_EMPTY,
                          upper_gate_pixel_count=int(upper_gate.sum()))

    upper_mask_2d = upper_gate.astype(np.uint8)

    # RANSAC — use existing utility. Pass c2w=I so output is in CV camera space.
    try:
        floor_params_cv, inlier_pts_cv, _ = get_floor_plane_from_mask(
            floor_mask=upper_mask_2d,
            depth=depth_resized,
            K=K_px,
            c2w=np.eye(4),
            ransac_trials=MOGE_RANSAC_TRIALS,
            ransac_threshold=MOGE_RANSAC_THRESHOLD_M,
            min_floor_coverage=0.0,   # bypass internal ratio; we use absolute inlier count
        )
    except Exception as e:
        raise RefineSkip(SkipReason.MOGE_PLANE_FIT_FAILED, error=str(e))

    if len(inlier_pts_cv) < MOGE_RANSAC_MIN_INLIERS:
        raise RefineSkip(SkipReason.SPARSE_MOGE_PLANE,
                          moge_ransac_inlier_count=int(len(inlier_pts_cv)))

    # The utility forces normal[1] >= 0 (DOWN in CV); flip to UP for tabletop.
    n_d_cv = floor_params_cv[:3].astype(np.float64)
    p_d_cv = floor_params_cv[3:].astype(np.float64)
    if n_d_cv @ up_cam_cv < 0:
        n_d_cv = -n_d_cv

    # --- Inlier expansion + SVD refit on the FULL mask-and-valid-depth pool
    # Steps 1-3 were used for plane *selection* (upward filter + band gate +
    # RANSAC). With the plane in hand we drop those pre-filters and consider
    # every pixel in (raw_mask AND depth>0) whose perpendicular distance is
    # <= MOGE_RANSAC_THRESHOLD_M. The plane constraint itself is strong
    # enough (1 cm band) to keep out walls, under-shelves, floor bleed,
    # and off-plane clutter — they sit far beyond that band. Recovers
    # tabletop edge pixels dropped by the noisy finite-difference normals
    # at edges, plus any tabletop points truncated by the percentile band.
    ransac_initial_inlier_count = int(len(inlier_pts_cv))
    mask_valid = (raw_mask > 0) & (depth_resized > 0)
    pts_mask = pts3[mask_valid].reshape(-1, 3).astype(np.float64)
    dist = (pts_mask - p_d_cv) @ n_d_cv
    expanded_mask = np.abs(dist) <= MOGE_RANSAC_THRESHOLD_M
    expanded_pts = pts_mask[expanded_mask]
    if len(expanded_pts) >= ransac_initial_inlier_count:
        n_d_refit, p_d_refit = fit_plane_svd(expanded_pts)
        if n_d_refit @ up_cam_cv < 0:
            n_d_refit = -n_d_refit
        n_d_cv, p_d_cv = n_d_refit, p_d_refit
        inlier_pts_cv = expanded_pts.astype(np.float32)

    # Sanity: must be near-horizontal (applied to the post-refit plane)
    cos_hor = abs(n_d_cv @ up_cam_cv)
    if cos_hor < np.cos(np.deg2rad(NON_HORIZONTAL_MAX_ANGLE_DEG)):
        angle_deg = float(np.rad2deg(np.arccos(np.clip(cos_hor, -1.0, 1.0))))
        raise RefineSkip(SkipReason.NON_HORIZONTAL_DETECTED_PLANE,
                          detected_normal_vs_up_angle_deg=angle_deg)

    diag = dict(
        upward_pixel_count=int(upward_pix.sum()),
        upper_gate_pixel_count=int(upper_gate.sum()),
        ransac_initial_inlier_count=ransac_initial_inlier_count,
        moge_ransac_inlier_count=int(len(inlier_pts_cv)),
    )
    return n_d_cv, p_d_cv, inlier_pts_cv, diag


# ---------------------------------------------------------------------------
# Hard-snap and 4-DOF
# ---------------------------------------------------------------------------

def hard_snap_transform(n_m: np.ndarray, p_m: np.ndarray,
                         n_d: np.ndarray, p_d: np.ndarray
                         ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute single affine T_snap(v) = R_pre @ v + offset_snap.

    Returns (R_pre, offset_snap, delta_snap_vec, cos_alignment).
    - R_pre: (3,3) Rodrigues rotation aligning n_m → n_d (around p_m).
    - offset_snap: (3,) translation such that T_snap(v) = R_pre @ v + offset_snap
      maps the mesh-top plane exactly onto the detected plane.
    - delta_snap_vec: (3,) the translation along n_d that closes the plane gap.
    - cos_alignment: dot(n_m, n_d) before rotation (for logging / skip decision).
    """
    cos_a = float(np.clip(n_m @ n_d, -1.0, 1.0))
    if cos_a < MESH_TOP_NORMAL_OPPOSITE_THR:
        raise RefineSkip(SkipReason.MESH_TOP_OPPOSITE_TO_DETECTED,
                          cos_alignment=cos_a)

    if cos_a > 0.9999:
        R_pre = np.eye(3)
    else:
        R_pre, _ = rodrigues_align(n_m, n_d)

    # After applying R_pre around p_m, normal is n_d but plane-centroid is still p_m.
    # Then we translate along n_d to close the gap (p_d - p_m) · n_d.
    signed_gap = float((p_d - p_m) @ n_d)
    delta_snap = signed_gap * n_d

    offset_snap = (p_m - R_pre @ p_m) + delta_snap
    return R_pre, offset_snap, delta_snap, cos_a


def tangent_basis_on_plane(up_p3d: np.ndarray, n_d: np.ndarray
                            ) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic orthonormal basis on a plane with normal n_d.

    Uses up × n_d unless up is too parallel to n_d (the horizontal-plane case
    where n_d ≈ up), in which case falls back to X × n_d.
    """
    cross = np.cross(up_p3d, n_d)
    if np.linalg.norm(cross) > 1e-3:
        e1 = _normalize(cross)
    else:
        e1 = _normalize(np.cross(np.array([1.0, 0.0, 0.0]), n_d))
    e2 = np.cross(n_d, e1)
    return e1, e2


def torch_rodrigues(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rodrigues rotation on torch — autograd compatible. axis is (3,) unit."""
    # K = skew(axis)
    K = torch.stack([
        torch.stack([torch.zeros_like(axis[0]), -axis[2], axis[1]]),
        torch.stack([axis[2], torch.zeros_like(axis[0]), -axis[0]]),
        torch.stack([-axis[1], axis[0], torch.zeros_like(axis[0])]),
    ])
    sin_a = torch.sin(angle)
    cos_a = torch.cos(angle)
    I = torch.eye(3, dtype=axis.dtype, device=axis.device)
    return I + sin_a * K + (1.0 - cos_a) * (K @ K)


def optimize_4dof(visible_pcd_p3d: torch.Tensor, moge_pcd_p3d: torch.Tensor,
                   n_d_p3d: np.ndarray, e1_p3d: np.ndarray, e2_p3d: np.ndarray,
                   anchor_c_p3d: np.ndarray, device: str = "cuda",
                   reg_weight: float = REG_WEIGHT,
                   ) -> Tuple[Dict[str, float], Dict[str, bool], Dict[str, float]]:
    """Adam optimization over (θ, tx, ty, log_s).

    Returns (dof_dict, bounds_hit_dict, chamfer_dict).
    - dof_dict: {theta_deg, tx_m, ty_m, scale_ratio}
    - bounds_hit_dict: {theta, tx, ty, log_s} True if clamped to bound
    - chamfer_dict: {init, final}
    """
    # Constants as torch tensors
    n_d_t = torch.tensor(n_d_p3d, dtype=torch.float32, device=device)
    e1_t = torch.tensor(e1_p3d, dtype=torch.float32, device=device)
    e2_t = torch.tensor(e2_p3d, dtype=torch.float32, device=device)
    c_t = torch.tensor(anchor_c_p3d, dtype=torch.float32, device=device)

    visible_sub = subsample_pcd(visible_pcd_p3d, PCD_SUBSAMPLE_N)
    moge_sub = subsample_pcd(moge_pcd_p3d, PCD_SUBSAMPLE_N)
    chamfer_init = chamfer(visible_sub, moge_sub)

    # 4 DOF parameters
    theta = torch.zeros(1, dtype=torch.float32, device=device, requires_grad=True)
    tx = torch.zeros(1, dtype=torch.float32, device=device, requires_grad=True)
    ty = torch.zeros(1, dtype=torch.float32, device=device, requires_grad=True)
    log_s = torch.zeros(1, dtype=torch.float32, device=device, requires_grad=True)

    optimizer = torch.optim.Adam([theta, tx, ty, log_s], lr=ADAM_LR)

    # Loss normalization constants (avoid division by 0)
    reg_norm_theta = float(np.deg2rad(10.0))
    reg_norm_t = 0.05
    reg_norm_log_s = 0.1

    best = {"chamfer": chamfer_init, "theta": 0.0, "tx": 0.0, "ty": 0.0, "log_s": 0.0}
    stale = 0

    def T_apply(pts: torch.Tensor) -> torch.Tensor:
        R_yaw = torch_rodrigues(n_d_t, theta.squeeze(0))
        s = torch.exp(log_s)
        centered = pts - c_t
        rotated = centered @ R_yaw.T
        scaled = rotated * s
        return scaled + c_t + tx * e1_t + ty * e2_t

    for it in range(ADAM_MAX_ITERS):
        optimizer.zero_grad()
        transformed = T_apply(visible_sub)
        # Differentiable symmetric Chamfer — reuse `chamfer` is not differentiable
        # (it returns a float). Inline the torch version here:
        d = torch.cdist(transformed, moge_sub, p=2,
                        compute_mode="donot_use_mm_for_euclid_dist")
        d_AB = d.min(dim=1).values.mean()
        d_BA = d.min(dim=0).values.mean()
        chf_t = 0.5 * (d_AB + d_BA)

        reg = ((theta / reg_norm_theta) ** 2
               + (tx / reg_norm_t) ** 2
               + (ty / reg_norm_t) ** 2
               + (log_s / reg_norm_log_s) ** 2)
        loss = chf_t + reg_weight * chamfer_init * reg.squeeze()

        loss.backward()
        optimizer.step()

        # Hard clamps (safety net)
        with torch.no_grad():
            theta.clamp_(-np.deg2rad(BOUND_THETA_DEG), np.deg2rad(BOUND_THETA_DEG))
            tx.clamp_(-BOUND_TXY_M, BOUND_TXY_M)
            ty.clamp_(-BOUND_TXY_M, BOUND_TXY_M)
            log_s.clamp_(-BOUND_LOG_S, BOUND_LOG_S)

            chf_cur = chamfer(T_apply(visible_sub).detach(), moge_sub)

        if chf_cur < best["chamfer"]:
            best = {
                "chamfer": chf_cur,
                "theta": float(theta.item()),
                "tx": float(tx.item()),
                "ty": float(ty.item()),
                "log_s": float(log_s.item()),
            }
            stale = 0
        else:
            stale += 1
        if stale >= ADAM_STALE_STOP:
            break
        if (it >= 20 and
                best["chamfer"] > 0 and
                (best["chamfer"] - chf_cur) / best["chamfer"] < ADAM_REL_IMPROVE_STOP):
            break

    BOUND_EPS = 1e-4
    bounds_hit = {
        "theta": abs(abs(best["theta"]) - np.deg2rad(BOUND_THETA_DEG)) < BOUND_EPS,
        "tx": abs(abs(best["tx"]) - BOUND_TXY_M) < BOUND_EPS,
        "ty": abs(abs(best["ty"]) - BOUND_TXY_M) < BOUND_EPS,
        "log_s": abs(abs(best["log_s"]) - BOUND_LOG_S) < BOUND_EPS,
    }
    dof = {
        "theta_deg": float(np.rad2deg(best["theta"])),
        "tx_m": float(best["tx"]),
        "ty_m": float(best["ty"]),
        "scale_ratio": float(np.exp(best["log_s"])),
    }
    chamfer_dict = {"init": float(chamfer_init), "final": float(best["chamfer"])}
    return dof, bounds_hit, chamfer_dict


# ---------------------------------------------------------------------------
# Transform composition — write refined glb + pkl
# ---------------------------------------------------------------------------

def compose_refined_transform(
    R_fdp: np.ndarray, t_fdp: np.ndarray, s_xyz_fdp: np.ndarray,
    R_pre: np.ndarray, offset_snap: np.ndarray,
    s_iso: float, theta: float,
    n_d_p3d: np.ndarray, e1_p3d: np.ndarray, e2_p3d: np.ndarray,
    anchor_c_p3d: np.ndarray, tx: float, ty: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compose T_total = T_4 ∘ T_snap with FDP's (R, t, s_xyz).

    Returns (R_new, t_new, s_xyz_new) such that
        v_world_new = R_new @ (v_can * s_xyz_new) + t_new.

    The scalar s_iso commutes
    with R_yaw @ R_pre @ R_fdp, preserving the canonical R / diag(s_xyz) / t
    decomposition.
    """
    # Yaw as numpy
    R_yaw = rodrigues_from_axis_angle(n_d_p3d, theta)

    # Linear part of T_total applied to world (before substituting FDP form):
    A = s_iso * (R_yaw @ R_pre)                                # (3,3)

    # Offset part
    delta_plane = tx * e1_p3d + ty * e2_p3d
    b = s_iso * (R_yaw @ (offset_snap - anchor_c_p3d)) + anchor_c_p3d + delta_plane

    # Compose with FDP decomposition:
    # v_world_new = A @ (R_fdp @ diag(s_xyz_fdp) @ v_can + t_fdp) + b
    #             = (s_iso * R_yaw @ R_pre @ R_fdp) @ diag(s_xyz_fdp) @ v_can + A @ t_fdp + b
    # Scalar s_iso commutes: (s_iso * R_comp) @ diag(s_xyz_fdp)
    #   = R_comp @ diag(s_iso * s_xyz_fdp).
    R_new = R_yaw @ R_pre @ R_fdp
    s_xyz_new = s_iso * s_xyz_fdp
    t_new = A @ t_fdp + b
    return R_new, t_new, s_xyz_new


def build_l2c_transform(R: np.ndarray, s_xyz: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Build 4x4: l2c = [R @ diag(s_xyz) | t; 0 0 0 1]."""
    l2c = np.eye(4)
    l2c[:3, :3] = R @ np.diag(s_xyz)
    l2c[:3, 3] = t
    return l2c


def write_refined_outputs(
    glb_path: Path, pkl_path: Path,
    v_can: np.ndarray, faces: np.ndarray,
    R_new: np.ndarray, t_new: np.ndarray, s_xyz_new: np.ndarray,
    current_bbox_fdp: np.ndarray, s_iso: float,
    vertex_colors: Optional[np.ndarray] = None,
) -> None:
    """Write refined optimized_mesh.glb and optimized_transform.pkl.

    Refinement only changes (R, t, s_xyz) — canonical geometry is
    untouched — so the existing coacd_world parts are still valid up to a
    world-space delta:
        delta = l2c_new @ inv(l2c_old)
    We promote them in place rather than forcing a rebuild from the
    canonical cache.
    """
    obj_dir = Path(glb_path).parent
    pkl_path = Path(pkl_path)

    # Snapshot OLD l2c BEFORE we overwrite the pkl. This is what the
    # existing coacd_world parts were baked with.
    old_l2c: Optional[np.ndarray] = None
    if pkl_path.exists():
        try:
            with open(pkl_path, "rb") as _f:
                _old_data = pickle.load(_f)
            ol = _old_data.get("l2c_transform")
            if ol is not None:
                old_l2c = np.asarray(ol, dtype=np.float64)
        except Exception:
            old_l2c = None

    # Build new l2c, write GLB.
    new_l2c = build_l2c_transform(R_new, s_xyz_new, t_new)
    v_world_new = (R_new @ (v_can * s_xyz_new[None, :]).T).T + t_new
    mesh = trimesh.Trimesh(vertices=v_world_new, faces=faces, process=False)
    if vertex_colors is not None:
        mesh.visual.vertex_colors = vertex_colors
    mesh.export(str(glb_path))

    # Write new pkl FIRST so the upcoming coacd_world meta binds to the
    # final post-refine pair atomically.
    transform_data = {
        "rotation": R_new,
        "translation": t_new,
        "scale_xyz": s_xyz_new,
        "current_bbox_size": current_bbox_fdp * s_iso,
        "l2c_transform": new_l2c,
    }
    with open(pkl_path, "wb") as f:
        pickle.dump(transform_data, f)

    # Promote existing coacd_world via delta = new_l2c @ inv(old_l2c).
    # Falls through to clear-stale on any failure (next sim load goes the
    # canonical-cache slow path, which still works).
    promoted = False
    if old_l2c is not None:
        try:
            from collision_cache_helper import promote_coacd_world_via_delta
            delta = new_l2c.astype(np.float64) @ np.linalg.inv(old_l2c)
            ok, msg = promote_coacd_world_via_delta(
                src_obj_dir=obj_dir,
                dst_obj_dir=obj_dir,         # in-place
                delta_world=delta,
                dst_mesh_path=Path(glb_path),
                dst_transform_pkl=pkl_path,
            )
            promoted = ok
            if not ok:
                print(f"  [refine] coacd_world promote skip: {msg}")
        except Exception as e:
            print(f"  [refine] WARN coacd_world promote failed: {e}")
    if not promoted:
        world_dir = obj_dir / "coacd_world"
        if world_dir.exists():
            shutil.rmtree(world_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Debug artifacts
# ---------------------------------------------------------------------------

def dump_point_cloud_ply(path: Path, points: np.ndarray,
                          colors: Optional[np.ndarray] = None) -> None:
    """Tiny ASCII PLY writer — avoids adding open3d dependency."""
    n = points.shape[0]
    has_color = colors is not None
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {n}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        if has_color:
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        if has_color:
            for p, c in zip(points, colors):
                f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {int(c[0])} {int(c[1])} {int(c[2])}\n")
        else:
            for p in points:
                f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")


def render_silhouette_cv(v_world_p3d: np.ndarray, faces: np.ndarray,
                           glctx, K_px: np.ndarray, H: int, W: int
                           ) -> Tuple[np.ndarray, np.ndarray]:
    """Helper — build mesh_tensors and render at identity-flip pose (F4 in OpenCV).

    Returns (depth_HxW, mask_HxW_bool).
    """
    from Utils import make_mesh_tensors  # FoundationPose
    mesh_tmp = trimesh.Trimesh(vertices=v_world_p3d, faces=faces, process=False)
    mesh_tensors = make_mesh_tensors(mesh_tmp)
    F4 = np.diag([-1.0, -1.0, 1.0, 1.0]).astype(np.float64)
    return render_metric_depth(mesh_tensors, glctx, F4, K_px, H, W)


def extract_top_plane_submesh(faces: np.ndarray, top_idx: np.ndarray
                               ) -> Tuple[np.ndarray, np.ndarray]:
    """Keep only faces whose 3 vertices are ALL in top_idx.

    Returns (top_faces, remap_info) where top_faces indexes into the ORIGINAL
    vertex array — compatible with render_silhouette_cv which builds
    mesh_tensors from a Trimesh with (v_world_p3d, top_faces). trimesh will
    auto-prune unused vertices when constructed this way (process=False keeps
    the original indexing, so no remap needed for rendering).
    """
    top_set = set(int(i) for i in top_idx)
    keep = np.array([
        (f[0] in top_set) and (f[1] in top_set) and (f[2] in top_set)
        for f in faces
    ], dtype=bool)
    return faces[keep], keep


def inliers_to_pixel_mask(inlier_pts_cv: np.ndarray, K_px: np.ndarray,
                            H: int, W: int, dilate_px: int = 3) -> np.ndarray:
    """Project 3D CV-space points back to pixel coords and dilate to a mask.

    `dilate_px` controls the per-point marker radius so the mask survives
    downsampling / is visible on high-res overlays.
    """
    mask = np.zeros((H, W), dtype=np.uint8)
    if inlier_pts_cv.size == 0:
        return mask
    uv = _project_points_cv(inlier_pts_cv, K_px, H, W)
    if len(uv) == 0:
        return mask
    mask[uv[:, 1], uv[:, 0]] = 255
    if dilate_px > 0:
        k = 2 * dilate_px + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.dilate(mask, kernel, iterations=1)
    return mask


def _alpha_blend(base_bgr: np.ndarray, mask: np.ndarray,
                  color_bgr: Tuple[int, int, int], alpha: float) -> np.ndarray:
    """Alpha-blend `color_bgr` into `base_bgr` wherever `mask > 0`.

    Returns a new array. `base_bgr` unchanged.
    """
    out = base_bgr.copy()
    if mask is None:
        return out
    m = (mask > 0)
    if not m.any():
        return out
    overlay = np.zeros_like(out)
    overlay[..., 0] = color_bgr[0]
    overlay[..., 1] = color_bgr[1]
    overlay[..., 2] = color_bgr[2]
    out[m] = ((1.0 - alpha) * out[m] + alpha * overlay[m]).astype(np.uint8)
    return out


def compose_overlay_png(
    image_bgr: np.ndarray,
    raw_mask: np.ndarray,
    silhouette_mask: np.ndarray,
    moge_inlier_mask: Optional[np.ndarray] = None,
    mesh_top_mask: Optional[np.ndarray] = None,
    watermark: Optional[str] = None,
) -> np.ndarray:
    """Composite visualization.

    Layer order (drawn back-to-front):
      1. `moge_inlier_mask`  — CYAN filled pixels (alpha 0.45).
      2. `mesh_top_mask`     — YELLOW filled pixels (alpha 0.40).
      3. `raw_mask`          — GREEN contour (2px).
      4. `silhouette_mask`   — RED contour (2px).
      5. watermark text (top-left).

    All mask args are (H, W) uint8/bool at the same resolution as `image_bgr`.
    """
    out = image_bgr.copy()

    if moge_inlier_mask is not None:
        out = _alpha_blend(out, moge_inlier_mask, color_bgr=(255, 255, 0),
                            alpha=0.45)  # cyan

    if mesh_top_mask is not None:
        out = _alpha_blend(out, mesh_top_mask, color_bgr=(0, 255, 255),
                            alpha=0.40)  # yellow

    if raw_mask is not None and raw_mask.sum() > 0:
        contours, _ = cv2.findContours(
            raw_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (0, 200, 0), 2)

    if silhouette_mask is not None and silhouette_mask.sum() > 0:
        sm = silhouette_mask.astype(np.uint8)
        contours, _ = cv2.findContours(sm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (0, 0, 255), 2)

    if watermark:
        cv2.putText(out, watermark, (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (0, 0, 255), 2)

    return out


# ---------------------------------------------------------------------------
# Per-object refinement runner
# ---------------------------------------------------------------------------

@dataclass
class RefineInputs:
    """Immutable inputs for refining a single object."""
    obj_id: int
    phrase_stem: str
    matched_category: str
    glb_path: Path              # final/{obj_id}/optimized_mesh.glb (input)
    pkl_path: Path              # final/{obj_id}/optimized_transform.pkl (input)
    raw_mask_path: Path         # meshes/{obj_id}/raw_mask.jpg
    depth: np.ndarray           # (H_dep, W_dep) float32 metric (MoGe or Pi3)
    K_norm: np.ndarray          # (3, 3) — normalized (MoGe) or pixel-space@depth_res (Pi3)
    image_bgr: np.ndarray       # (H_img, W_img, 3) uint8 for overlay
    floor_params_cv: np.ndarray # (6,) from planes/floor_plane_params_cv.npy
    log_dir: Path               # final_plane_refine_log/{obj_id}/
    glctx: "any"                # nvdiffrast CUDA context
    reg_weight: float = REG_WEIGHT   # 4-DOF regularizer strength
    k_is_pixel: bool = False    # True when K_norm is already pixel-space (Pi3 path)


def refine_one_object(inp: RefineInputs) -> ObjectResult:
    """Run the full refinement for a single object. Always returns an ObjectResult."""
    t_start = time.time()
    tokens = tokenize_phrase_stem(inp.phrase_stem)
    result = ObjectResult(
        obj_id=inp.obj_id,
        phrase_stem=inp.phrase_stem,
        tokens=tokens,
        matched_category=inp.matched_category,
    )
    try:
        _refine_core(inp, result)
        result.status = "success"
    except RefineSkip as e:
        result.status = "skipped"
        result.skip_reason = e.reason
        for k, v in e.extras.items():
            result.numeric[k] = float(v) if isinstance(v, (int, float)) else v
    except Exception as e:
        result.status = "skipped"
        result.skip_reason = "unexpected_error"
        result.error = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
        logging.exception(f"obj_{inp.obj_id}: unexpected error")
    result.timing_sec = time.time() - t_start
    _dump_refine_log(inp, result)
    return result


def _refine_core(inp: RefineInputs, result: ObjectResult) -> None:
    """Main refinement pipeline — raises RefineSkip to abort cleanly."""
    # --- Load FDP outputs ---
    mesh = trimesh.load(str(inp.glb_path), force="mesh", process=False)
    v_world_p3d = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    vertex_colors = None
    if hasattr(mesh.visual, "vertex_colors") and mesh.visual.vertex_colors is not None:
        vc = np.asarray(mesh.visual.vertex_colors)
        if vc.shape[0] == v_world_p3d.shape[0]:
            vertex_colors = vc

    with open(inp.pkl_path, "rb") as f:
        transform_data = pickle.load(f)
    R_fdp = np.asarray(transform_data["rotation"], dtype=np.float64)
    t_fdp = np.asarray(transform_data["translation"], dtype=np.float64)
    s_xyz_fdp = np.asarray(transform_data["scale_xyz"], dtype=np.float64)
    current_bbox_fdp = np.asarray(transform_data["current_bbox_size"], dtype=np.float64)

    # Defensive: orthonormal R_fdp
    det = float(np.linalg.det(R_fdp))
    if abs(det - 1.0) > 1e-2:
        logging.warning(f"obj_{inp.obj_id}: R_fdp det={det:.4f} (expected ~1); continuing")

    # --- Prepare mask, depth, K at mask resolution ---
    raw_mask = load_binary_mask(inp.raw_mask_path)
    Hm, Wm = raw_mask.shape
    mask_frac = float(raw_mask.sum()) / float(Hm * Wm)
    if mask_frac < OBJECT_MASK_MIN_FRACTION:
        raise RefineSkip(SkipReason.OBJECT_MASK_TOO_SMALL,
                          object_mask_fraction=mask_frac)
    result.numeric["object_mask_fraction"] = mask_frac

    depth_resized = resize_depth_to_mask(inp.depth, (Hm, Wm))
    if inp.k_is_pixel:
        # Pi3 path: K is pixel-space at the native Pi3 depth resolution. The
        # NEAREST resize above lifted depth to mask resolution; rescale K to
        # match (so RANSAC / lift_pcd / render_metric_depth all agree).
        K_px = rescale_intrinsics(inp.K_norm, inp.depth.shape, (Hm, Wm))
    else:
        K_px = denormalize_intrinsics(inp.K_norm, Wm, Hm)

    # --- Up direction from floor (CV + P3D) ---
    # floor_params_cv: (6,) [nx, ny, nz, px, py, pz] with normal pointing DOWN in CV.
    # up_cam_cv = -floor_normal_cv
    up_cam_cv = -inp.floor_params_cv[:3].astype(np.float64)
    up_cam_cv = _normalize(up_cam_cv)
    up_world_p3d = cv_to_p3d_vec(up_cam_cv)
    floor_params_p3d = convert_cv_to_p3d(inp.floor_params_cv)
    floor_centroid_p3d = floor_params_p3d[3:].astype(np.float64)

    # --- Canonical-space top identification ---
    v_can = reconstruct_canonical_verts(v_world_p3d, R_fdp, t_fdp, s_xyz_fdp)
    up_canonical = R_fdp.T @ up_world_p3d
    up_canonical = _normalize(up_canonical)
    top_idx, eps_frac, up_dot_z, dom_axis = identify_top_plane_canonical(
        v_can, up_canonical)
    result.numeric["canonical_top_eps_used"] = eps_frac
    result.numeric["canonical_top_vertex_count"] = int(len(top_idx))
    result.numeric["up_canonical_zdot"] = up_dot_z
    result.numeric["canonical_dominant_axis"] = dom_axis

    # Fit mesh-top plane in WORLD (P3D) using the stored indices
    v_top_world = v_world_p3d[top_idx]
    n_m_p3d, p_m_p3d = fit_plane_svd(v_top_world)
    if n_m_p3d @ up_world_p3d < 0:
        n_m_p3d = -n_m_p3d
    result.numeric["mesh_top_normal_p3d"] = list(map(float, n_m_p3d))

    # --- MoGe upper-plane extraction (CV native) ---
    n_d_cv, p_d_cv, inlier_pts_cv, diag = extract_moge_upper_plane_cv(
        depth_resized=depth_resized, raw_mask=raw_mask, K_px=K_px, up_cam_cv=up_cam_cv
    )
    for k, v in diag.items():
        result.numeric[k] = v

    # CV → P3D
    n_d_p3d = cv_to_p3d_vec(n_d_cv)
    p_d_p3d = cv_to_p3d_vec(p_d_cv)
    result.numeric["moge_plane_normal_p3d"] = list(map(float, n_d_p3d))

    # Plane-vs-floor guard
    height_gap = float((p_d_p3d - floor_centroid_p3d) @ up_world_p3d)
    result.numeric["plane_height_above_floor_m"] = height_gap
    if abs(height_gap) < PLANE_IS_FLOOR_MAX_GAP_M:
        raise RefineSkip(SkipReason.PLANE_IS_FLOOR,
                          plane_height_above_floor_m=height_gap)

    # Mesh-vs-detected normal diagnostic
    cos_mesh_det = float(np.clip(n_m_p3d @ n_d_p3d, -1.0, 1.0))
    plane_angle_deg = float(np.rad2deg(np.arccos(abs(cos_mesh_det))))
    result.numeric["plane_angle_deg"] = plane_angle_deg
    plane_height_mismatch = float((p_m_p3d - p_d_p3d) @ n_d_p3d)
    result.numeric["plane_height_mismatch_m"] = plane_height_mismatch

    # --- Hard snap ---
    R_pre, offset_snap, delta_snap, cos_align = hard_snap_transform(
        n_m_p3d, p_m_p3d, n_d_p3d, p_d_p3d)
    result.numeric["hard_snap_cos_alignment"] = float(cos_align)
    if cos_align < MESH_TOP_LARGELY_OPPOSITE_THR:
        logging.warning(f"obj_{inp.obj_id}: mesh_top_largely_opposite (cos={cos_align:.3f})")

    v_world_snapped = v_world_p3d @ R_pre.T + offset_snap
    p_top_snapped = p_m_p3d + delta_snap
    anchor_c_p3d = p_top_snapped

    # Tangent basis on detected plane
    e1_p3d, e2_p3d = tangent_basis_on_plane(up_world_p3d, n_d_p3d)

    # --- Render visible_pcd_init at post-snap pose (CV renderer) ---
    # raw_mask resolution == depth_resized resolution
    H_img, W_img = Hm, Wm
    depth_r, mask_r = render_silhouette_cv(
        v_world_snapped, faces, inp.glctx, K_px, H_img, W_img)
    if mask_r.sum() < 10:
        raise RefineSkip("render_produced_empty_silhouette",
                          rendered_pixel_count=int(mask_r.sum()))

    visible_pcd_cv, _ = lift_pcd(
        depth_r, mask_r.astype(np.uint8), K_px, device="cuda")
    if visible_pcd_cv.shape[0] < 10:
        raise RefineSkip("visible_pcd_init_empty",
                          visible_pcd_count=int(visible_pcd_cv.shape[0]))

    # CV → P3D (torch)
    flip_t = torch.tensor(_FLIP_P3D_CV, dtype=torch.float32, device="cuda")
    visible_pcd_p3d = visible_pcd_cv * flip_t

    moge_pcd_cv, moge_count = lift_pcd(
        depth_resized, raw_mask, K_px, device="cuda")
    if moge_pcd_cv.shape[0] < 10:
        raise RefineSkip("moge_full_pcd_empty",
                          moge_pcd_count=int(moge_pcd_cv.shape[0]))
    moge_pcd_p3d = moge_pcd_cv * flip_t

    # --- 4-DOF optimization ---
    dof, bounds_hit, chamfer_dict = optimize_4dof(
        visible_pcd_p3d=visible_pcd_p3d,
        moge_pcd_p3d=moge_pcd_p3d,
        n_d_p3d=n_d_p3d,
        e1_p3d=e1_p3d, e2_p3d=e2_p3d,
        anchor_c_p3d=anchor_c_p3d,
        device="cuda",
        reg_weight=inp.reg_weight,
    )
    result.numeric["reg_weight"] = inp.reg_weight
    result.dof = dof
    result.bounds_hit = bounds_hit
    result.chamfer = chamfer_dict

    # Post-snap chamfer (before 4-DOF) for the log — recompute
    visible_sub_init = subsample_pcd(visible_pcd_p3d, PCD_SUBSAMPLE_N)
    moge_sub_init = subsample_pcd(moge_pcd_p3d, PCD_SUBSAMPLE_N)
    chamfer_after_snap = chamfer(visible_sub_init, moge_sub_init)
    result.chamfer["after_snap"] = float(chamfer_after_snap)

    # --- Compose + write outputs ---
    # Isotropic scale ratio
    s_iso = float(dof["scale_ratio"])
    theta_rad = float(np.deg2rad(dof["theta_deg"]))

    R_new, t_new, s_xyz_new = compose_refined_transform(
        R_fdp=R_fdp, t_fdp=t_fdp, s_xyz_fdp=s_xyz_fdp,
        R_pre=R_pre, offset_snap=offset_snap,
        s_iso=s_iso, theta=theta_rad,
        n_d_p3d=n_d_p3d, e1_p3d=e1_p3d, e2_p3d=e2_p3d,
        anchor_c_p3d=anchor_c_p3d,
        tx=float(dof["tx_m"]), ty=float(dof["ty_m"]),
    )

    write_refined_outputs(
        glb_path=inp.glb_path, pkl_path=inp.pkl_path,
        v_can=v_can, faces=faces,
        R_new=R_new, t_new=t_new, s_xyz_new=s_xyz_new,
        current_bbox_fdp=current_bbox_fdp, s_iso=s_iso,
        vertex_colors=vertex_colors,
    )

    # --- Debug artifacts ---
    log_dir = inp.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)

    # PLYs: canonical-top + MoGe inliers (in P3D)
    dump_point_cloud_ply(log_dir / "mesh_top_canonical.ply", v_can[top_idx])
    inlier_pts_p3d = inlier_pts_cv * _FLIP_P3D_CV
    dump_point_cloud_ply(log_dir / "moge_plane_inliers_p3d.ply", inlier_pts_p3d)

    # Plane params
    np.savez(log_dir / "plane_params.npz",
             n_d_cv=n_d_cv, p_d_cv=p_d_cv,
             n_d_p3d=n_d_p3d, p_d_p3d=p_d_p3d,
             n_m_p3d=n_m_p3d, p_m_p3d=p_m_p3d,
             floor_params_cv=inp.floor_params_cv,
             floor_params_p3d=floor_params_p3d,
             R_pre=R_pre, offset_snap=offset_snap,
             R_new=R_new, t_new=t_new, s_xyz_new=s_xyz_new)

    # --- Debug masks (image-space, independent binary PNGs) ---
    # 1. MoGe plane inlier pixel mask: project each CV-space inlier back to
    #    image and dilate so it's visible on high-res overlays. Dilate size
    #    scales with image resolution so a 3000-px-tall image still shows
    #    clearly.
    dilate_px = max(3, min(Hm, Wm) // 400)
    moge_inlier_mask = inliers_to_pixel_mask(inlier_pts_cv, K_px, Hm, Wm,
                                              dilate_px=dilate_px)
    cv2.imwrite(str(log_dir / "moge_inlier_pixel_mask.png"), moge_inlier_mask)

    # 1b. MoGe inlier mask overlaid on the input image — standalone,
    #     no other layers, for easy spatial inspection. Uses bright magenta
    #     (high contrast against wood/wall/skin tones) at high opacity.
    img_mm_for_inlier = cv2.resize(inp.image_bgr, (Wm, Hm),
                                     interpolation=cv2.INTER_LINEAR)
    moge_inlier_overlay = _alpha_blend(img_mm_for_inlier, moge_inlier_mask,
                                         color_bgr=(255, 0, 255), alpha=0.70)
    if raw_mask.sum() > 0:
        contours, _ = cv2.findContours(
            raw_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(moge_inlier_overlay, contours, -1, (0, 200, 0), 2)
    txt_scale = max(1.0, min(Hm, Wm) / 800.0)
    cv2.putText(moge_inlier_overlay,
                f"MoGe inliers (n={int(len(inlier_pts_cv))}, dilate={dilate_px}px)",
                (20, int(50 * txt_scale)), cv2.FONT_HERSHEY_SIMPLEX,
                txt_scale, (255, 0, 255), max(2, int(2 * txt_scale)))
    cv2.imwrite(str(log_dir / "moge_inlier_overlay.png"), moge_inlier_overlay)

    # 2. Mesh top-plane sub-mesh rendered silhouette (BEFORE refine).
    top_faces_before, _ = extract_top_plane_submesh(faces, top_idx)
    if len(top_faces_before) > 0:
        _, top_mask_before = render_silhouette_cv(
            v_world_p3d, top_faces_before, inp.glctx, K_px, Hm, Wm)
    else:
        top_mask_before = np.zeros((Hm, Wm), dtype=bool)
    cv2.imwrite(str(log_dir / "mesh_top_plane_mask_before.png"),
                (top_mask_before.astype(np.uint8) * 255))
    result.numeric["mesh_top_plane_face_count"] = int(len(top_faces_before))
    result.numeric["mesh_top_plane_pixel_count_before"] = int(top_mask_before.sum())

    # --- Overlays — resize input image to mask resolution for consistent overlay ---
    img_mm = cv2.resize(inp.image_bgr, (Wm, Hm), interpolation=cv2.INTER_LINEAR)

    # Before: FDP-rendered silhouette
    _, m_before = render_silhouette_cv(v_world_p3d, faces, inp.glctx, K_px, Hm, Wm)
    before_img = compose_overlay_png(
        img_mm, raw_mask, m_before,
        moge_inlier_mask=moge_inlier_mask,
        mesh_top_mask=top_mask_before,
        watermark="BEFORE (FDP)",
    )
    cv2.imwrite(str(log_dir / "before_overlay.png"), before_img)

    # After: refined silhouette + re-rendered top sub-mesh
    v_world_refined = (R_new @ (v_can * s_xyz_new[None, :]).T).T + t_new
    _, m_after = render_silhouette_cv(v_world_refined, faces, inp.glctx, K_px, Hm, Wm)
    if len(top_faces_before) > 0:
        _, top_mask_after = render_silhouette_cv(
            v_world_refined, top_faces_before, inp.glctx, K_px, Hm, Wm)
    else:
        top_mask_after = np.zeros((Hm, Wm), dtype=bool)
    cv2.imwrite(str(log_dir / "mesh_top_plane_mask_after.png"),
                (top_mask_after.astype(np.uint8) * 255))
    result.numeric["mesh_top_plane_pixel_count_after"] = int(top_mask_after.sum())

    after_img = compose_overlay_png(
        img_mm, raw_mask, m_after,
        moge_inlier_mask=moge_inlier_mask,
        mesh_top_mask=top_mask_after,
        watermark="AFTER (REFINED)",
    )
    cv2.imwrite(str(log_dir / "after_overlay.png"), after_img)


def _project_points_cv(pts_cv: np.ndarray, K_px: np.ndarray,
                        H: int, W: int) -> np.ndarray:
    """Project CV-space 3D points to pixel (u, v). Drops pts behind camera / out of frame."""
    if pts_cv.size == 0:
        return np.zeros((0, 2), dtype=np.int32)
    x, y, z = pts_cv[:, 0], pts_cv[:, 1], pts_cv[:, 2]
    valid = z > 1e-6
    u = K_px[0, 0] * x[valid] / z[valid] + K_px[0, 2]
    v = K_px[1, 1] * y[valid] / z[valid] + K_px[1, 2]
    on_img = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return np.stack([u[on_img], v[on_img]], axis=-1).astype(np.int32)


def _json_safe(value):
    """Recursively convert numpy types to JSON-native."""
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return [_json_safe(v) for v in value.tolist()]
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _dump_refine_log(inp: RefineInputs, result: ObjectResult) -> None:
    """Write refine_log.json regardless of success/skip."""
    log_dir = inp.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "obj_id": result.obj_id,
        "phrase_stem": result.phrase_stem,
        "tokens": result.tokens,
        "matched_category": result.matched_category,
        "status": result.status,
        "skip_reason": result.skip_reason,
        "numeric": result.numeric,
        "dof": result.dof,
        "chamfer": result.chamfer,
        "bounds_hit": result.bounds_hit,
        "timing_sec": result.timing_sec,
        "error": result.error,
    }
    with open(log_dir / "refine_log.json", "w") as f:
        json.dump(_json_safe(payload), f, indent=2)


# ---------------------------------------------------------------------------
# Per-scene orchestration — backup, stride, discovery
# ---------------------------------------------------------------------------

def discover_scenes(scene_dir: Path, n_gpu: int, cur_idx: int) -> List[Path]:
    """Return scenes assigned to this (n_gpu, cur_idx) stride.

    Semantics match `extract_floor_wall_planes_from_mesh.py:846-850`:
      - If `scene_dir/images` exists, treat `scene_dir` as a SINGLE scene.
      - Otherwise, treat `scene_dir` as a PARENT directory containing many
        scenes and use `scene_distributor.get_scene_dirs` for balanced
        stride distribution across GPUs.
    """
    if (scene_dir / "images").is_dir():
        # Single-scene path: GPU 0 only; other GPUs no-op.
        return [scene_dir] if cur_idx == 0 else []
    # Parent directory: delegate to the shared scene distributor.
    from simuscene.common.scene_distributor import get_scene_dirs  # noqa: WPS433
    return list(get_scene_dirs(scene_dir, n_gpu=n_gpu, cur_idx=cur_idx))


def find_matched_objects(
    scene_dir: Path, stage_dir: str, categories: Tuple[str, ...],
    ban_tokens: Tuple[str, ...],
) -> List[Tuple[int, int, str, str]]:
    """Return [(mesh_id, final_id, phrase_stem, matched_category)] for all matches.

    Convention in this repo:
      - `meshes/{mesh_id}/`              — 0-indexed (0, 1, 2, ...)
      - `post_mesh_fitting/<exp>/final/{final_id}/` — 1-indexed

    So `final_id = mesh_id + 1`. We carry both so callers can build the right
    paths in each directory tree.
    """
    meshes_dir = scene_dir / stage_dir / "meshes"
    if not meshes_dir.is_dir():
        return []
    matches = []
    for obj_dir in sorted(meshes_dir.iterdir()):
        if not obj_dir.is_dir() or not obj_dir.name.isdigit():
            continue
        phrase_files = list(obj_dir.glob("phrase_*.txt"))
        if not phrase_files:
            continue
        phrase_file = phrase_files[0]
        stem = phrase_file.stem[len("phrase_"):]
        tokens = tokenize_phrase_stem(stem)
        matched = match_category(tokens, categories, ban_tokens)
        if matched is not None:
            mesh_id = int(obj_dir.name)
            final_id = mesh_id + 1
            matches.append((mesh_id, final_id, stem, matched))
    return matches


def snapshot_final_to_backup(final_dir: Path, backup_dir: Path,
                               obj_ids: List[int]) -> None:
    """First-run: copy final/{obj_id}/ → final_pre_refine/{obj_id}/ for each obj.

    If the backup dir for an obj already exists, leave it alone (idempotent).
    """
    backup_dir.mkdir(parents=True, exist_ok=True)
    for oid in obj_ids:
        src = final_dir / str(oid)
        dst = backup_dir / str(oid)
        if not src.is_dir():
            continue
        if dst.is_dir():
            continue
        shutil.copytree(src, dst)


def restore_final_from_backup(final_dir: Path, backup_dir: Path,
                                obj_ids: List[int]) -> None:
    """Restore final/{obj_id}/ from backup — for --force_rerun."""
    for oid in obj_ids:
        src = backup_dir / str(oid)
        dst = final_dir / str(oid)
        if not src.is_dir():
            continue
        if dst.is_dir():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)


# ---------------------------------------------------------------------------
# Scene entry point
# ---------------------------------------------------------------------------

def process_scene(
    scene_dir: Path, stage_dir: str, exp_subdir: str,
    categories: Tuple[str, ...], ban_tokens: Tuple[str, ...],
    force_rerun: bool, glctx,
    reg_weight: float = REG_WEIGHT,
    depth_source: str = "moge",
    pi3_pose_pkl: Optional[str] = None,
    pi3_min_conf: float = 0.10,
) -> Dict:
    """Process one scene. Returns the summary dict."""
    exp_path = scene_dir / exp_subdir
    final_dir = exp_path / "final"
    backup_dir = exp_path / "final_pre_refine"
    log_root = exp_path / "final_plane_refine_log"
    planes_dir = exp_path / "planes"
    floor_npy = planes_dir / "floor_plane_params_cv.npy"

    summary = {
        "scene": str(scene_dir),
        "exp_subdir": exp_subdir,
        "matched": 0,
        "refined": 0,
        "skipped": 0,
        "skip_reasons": {},
        "per_object": [],
    }

    if not final_dir.is_dir():
        logging.warning(f"{scene_dir.name}: final/ missing at {final_dir}")
        summary["scene_skip_reason"] = SkipReason.MISSING_FDP_OUTPUT
        return summary
    if not floor_npy.is_file():
        logging.warning(f"{scene_dir.name}: floor plane missing at {floor_npy}")
        summary["scene_skip_reason"] = SkipReason.NO_FLOOR_PLANE
        return summary

    matches = find_matched_objects(scene_dir, stage_dir, categories, ban_tokens)
    summary["matched"] = len(matches)
    summary["mesh_to_final_mapping"] = [
        {"mesh_id": m[0], "final_id": m[1], "phrase_stem": m[2], "matched_category": m[3]}
        for m in matches
    ]
    if not matches:
        return _write_summary(log_root, summary)

    # Depth + image (scene-level — reused across objects).
    # Source switches between MoGe `depth.npz` (default) and Pi3 input-view
    # depth (`{stage_dir}/_nvs_videos/<pkl>`). Pi3 is needed for multi-view
    # inputs where FDP and floor/wall planes were fit against Pi3 depth —
    # using MoGe there mismatches the planes.
    summary["depth_source"] = depth_source
    if depth_source == "pi3":
        if not pi3_pose_pkl:
            raise ValueError("pi3_pose_pkl is required when depth_source='pi3'")
        pi3_pkl_path = scene_dir / pi3_pose_pkl
        summary["pi3_pose_pkl"] = str(pi3_pkl_path)
        if not pi3_pkl_path.is_file():
            logging.warning(f"{scene_dir.name}: Pi3 pose pickle missing at {pi3_pkl_path}")
            summary["scene_skip_reason"] = SkipReason.MISSING_DEPTH
            return summary
        depth_raw, K_norm = load_pi3_input_depth(pi3_pkl_path, min_conf=pi3_min_conf)
        k_is_pixel = True
    else:
        depth_npz_path = scene_dir / "depths" / "0" / "depth.npz"
        if not depth_npz_path.is_file():
            logging.warning(f"{scene_dir.name}: depth.npz missing at {depth_npz_path}")
            summary["scene_skip_reason"] = SkipReason.MISSING_DEPTH
            return summary
        depth_raw, K_norm = load_depth_npz(depth_npz_path)
        k_is_pixel = False

    image_candidates = [
        scene_dir / "images" / "0" / "input.png",
        scene_dir / "images" / "0" / "input.jpg",
        scene_dir / "images" / "0000.png",
        scene_dir / "images" / "0000.jpg",
        scene_dir / "images" / "0.png",
        scene_dir / "images" / "0.jpg",
    ]
    image_path = next((p for p in image_candidates if p.is_file()), None)
    if image_path is not None:
        image_bgr = cv2.imread(str(image_path))
    else:
        # Fallback: blank 3-channel uint8 image sized to the depth (overlay
        # compose resizes to mask shape). Avoids downstream shape/dtype errors.
        dH, dW = depth_raw.shape[:2]
        image_bgr = np.zeros((dH, dW, 3), dtype=np.uint8)
        logging.warning(f"{scene_dir.name}: input image not found; overlay will be blank")

    floor_params_cv = np.load(floor_npy).astype(np.float64)

    # Backup / restore — both keyed on final_id (the dirs inside final/)
    matched_final_ids = [m[1] for m in matches]
    snapshot_final_to_backup(final_dir, backup_dir, matched_final_ids)
    if force_rerun:
        restore_final_from_backup(final_dir, backup_dir, matched_final_ids)

    # Per-object loop
    for (mesh_id, final_id, stem, category) in matches:
        # final/ uses 1-indexed (final_id); meshes/ uses 0-indexed (mesh_id).
        glb = final_dir / str(final_id) / "optimized_mesh.glb"
        pkl = final_dir / str(final_id) / "optimized_transform.pkl"
        raw_mask = scene_dir / stage_dir / "meshes" / str(mesh_id) / "raw_mask.jpg"
        # Log dir keyed by final_id to match the output layout
        # (`final/<id>/` ↔ `final_plane_refine_log/<id>/`).
        log_dir = log_root / str(final_id)

        missing_input = None
        if not glb.is_file() or not pkl.is_file():
            missing_input = SkipReason.MISSING_FDP_OUTPUT
        elif not raw_mask.is_file():
            missing_input = SkipReason.MISSING_MASK

        if missing_input is not None:
            res = ObjectResult(
                obj_id=final_id, phrase_stem=stem,
                tokens=tokenize_phrase_stem(stem),
                matched_category=category,
                status="skipped", skip_reason=missing_input,
            )
            res.numeric["mesh_id_0indexed"] = mesh_id
            _dump_refine_log(
                RefineInputs(
                    obj_id=final_id, phrase_stem=stem, matched_category=category,
                    glb_path=glb, pkl_path=pkl, raw_mask_path=raw_mask,
                    depth=depth_raw, K_norm=K_norm, image_bgr=image_bgr,
                    floor_params_cv=floor_params_cv, log_dir=log_dir,
                    glctx=glctx, reg_weight=reg_weight,
                    k_is_pixel=k_is_pixel,
                ),
                res,
            )
        else:
            inp = RefineInputs(
                obj_id=final_id, phrase_stem=stem, matched_category=category,
                glb_path=glb, pkl_path=pkl, raw_mask_path=raw_mask,
                depth=depth_raw, K_norm=K_norm, image_bgr=image_bgr,
                floor_params_cv=floor_params_cv, log_dir=log_dir,
                glctx=glctx, reg_weight=reg_weight,
                k_is_pixel=k_is_pixel,
            )
            res = refine_one_object(inp)
            res.numeric["mesh_id_0indexed"] = mesh_id

        if res.status == "success":
            summary["refined"] += 1
        else:
            summary["skipped"] += 1
            key = res.skip_reason or "unknown"
            summary["skip_reasons"][key] = summary["skip_reasons"].get(key, 0) + 1

        summary["per_object"].append({
            "mesh_id": mesh_id,
            "final_id": final_id,
            "phrase_stem": stem,
            "status": res.status, "skip_reason": res.skip_reason,
            "chamfer_final": res.chamfer.get("final", None),
            "chamfer_init": res.chamfer.get("init", None),
            "timing_sec": res.timing_sec,
        })

    return _write_summary(log_root, summary)


def _write_summary(log_root: Path, summary: Dict) -> Dict:
    log_root.mkdir(parents=True, exist_ok=True)
    with open(log_root / "refine_summary.json", "w") as f:
        json.dump(_json_safe(summary), f, indent=2)
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Post-FDP table/desk top-plane refinement")
    p.add_argument("--scene_dir", type=Path, required=True,
                    help="Single scene directory (e.g., .../IMG_0062).")
    p.add_argument("--stage_dir", type=str, default="stage2_input_v2",
                    help="Name of the stage directory under scene_dir (default: stage2_input_v2).")
    p.add_argument("--exp_subdir", type=str, required=True,
                    help="Relative path from scene_dir to the experiment root that contains "
                         "final/ and planes/ (e.g., stage2_input_v2/post_mesh_fitting/<exp>_fdp_only).")
    p.add_argument("--categories", nargs="+", default=list(DEFAULT_CATEGORIES),
                    help="Category tokens to match. Default: %(default)s.")
    p.add_argument("--ban_tokens", nargs="+", default=list(DEFAULT_BAN_TOKENS),
                    help="Tokens that disqualify a phrase even if a category token is present.")
    p.add_argument("--n_gpu", type=int, default=1)
    p.add_argument("--cur_idx", type=int, default=0)
    p.add_argument("--force_rerun", action="store_true",
                    help="Restore final/ from final_pre_refine/ before processing matched objects.")
    p.add_argument("--reg_weight", type=float, default=REG_WEIGHT,
                    help=f"Regularizer strength (multiplier on chamfer_init). "
                         f"Default {REG_WEIGHT}. 0 disables entirely; 0.02 was the "
                         f"original plan value (strong retention to FDP init).")
    p.add_argument("--fdp_code_dir", type=str, default=DEFAULT_FDP_CODE_DIR,
                    help="Path to EnhancedFoundationPose (for Utils.make_mesh_tensors).")
    p.add_argument("--depth_source", type=str, default="moge",
                    choices=("moge", "pi3"),
                    help="Source for the input-view metric depth + intrinsic. "
                         "'moge' (default): scene_dir/depths/0/depth.npz. "
                         "'pi3': scene_dir/<--pi3_pose_pkl> (Pi3 pose pickle, "
                         "as used by the MV plane extractor). "
                         "Use 'pi3' for multi-view inputs where FDP and floor/wall "
                         "planes were fit against Pi3 depth.")
    p.add_argument("--pi3_pose_pkl", type=str, default=None,
                    help="Relative path (from scene_dir) to the Pi3 pose pkl, e.g. "
                         "'stage2_input_v3/_nvs_videos/pi3_wo_depth_inj_poses.pkl'. "
                         "Required when --depth_source pi3.")
    p.add_argument("--pi3_min_conf", type=float, default=0.10,
                    help="Pi3 depth confidence floor; below this depth pixels are "
                         "zeroed (matches MV plane extractor default).")
    p.add_argument("--log_level", type=str, default="INFO")
    args = p.parse_args()

    if args.depth_source == "pi3" and not args.pi3_pose_pkl:
        raise SystemExit("--pi3_pose_pkl is required when --depth_source pi3")

    logging.basicConfig(level=getattr(logging, args.log_level.upper()),
                         format="[refine_table_plane] %(levelname)s %(message)s")

    # CUDA_VISIBLE_DEVICES is assumed set by the launcher.
    _ensure_foundationpose_on_path(args.fdp_code_dir)

    # Verify Utils.make_mesh_tensors importable early
    try:
        from Utils import make_mesh_tensors  # noqa: F401
    except Exception as e:
        raise SystemExit(f"Cannot import Utils.make_mesh_tensors from {args.fdp_code_dir}: {e}")

    import nvdiffrast.torch as dr
    glctx = dr.RasterizeCudaContext()

    # Scene discovery + stride distribution (single-scene or parent-dir).
    scenes = discover_scenes(args.scene_dir, n_gpu=args.n_gpu, cur_idx=args.cur_idx)
    if not scenes:
        logging.warning(f"No scenes assigned to worker {args.cur_idx}/{args.n_gpu} "
                         f"under {args.scene_dir}")
        return

    logging.info(f"Worker {args.cur_idx}/{args.n_gpu}: processing {len(scenes)} scenes")
    for scene in scenes:
        logging.info(f"Processing scene {scene}")
        summary = process_scene(
            scene_dir=scene, stage_dir=args.stage_dir,
            exp_subdir=args.exp_subdir,
            categories=tuple(args.categories),
            ban_tokens=tuple(args.ban_tokens),
            force_rerun=args.force_rerun,
            glctx=glctx,
            reg_weight=args.reg_weight,
            depth_source=args.depth_source,
            pi3_pose_pkl=args.pi3_pose_pkl,
            pi3_min_conf=args.pi3_min_conf,
        )
        logging.info(f"  matched={summary['matched']} refined={summary['refined']} "
                      f"skipped={summary['skipped']} reasons={summary['skip_reasons']}")


if __name__ == "__main__":
    main()
