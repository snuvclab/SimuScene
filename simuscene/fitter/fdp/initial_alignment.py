"""Pre-FDP rough alignment of (translation, isotropic scale) — closed-form ICP.

Why this exists: SAM3D meshes (especially MV-SAM3D) sometimes start very far
from the actual object — wrong scale, wrong depth. FDP itself relies on
crop-based silhouette matching that can fail to recover from such initial
mismatches. We run a fast 4-DOF alignment (R fixed; t and s only) against the
input-view depth-lifted PCD before FDP starts.

Algorithm
---------
1. Render the canonical mesh once at the initial (R, t, s) to identify the
   set of *front-facing* (visible, not back-face, not self-occluded) vertices.
   Reuse this subset for the entire ICP loop — since R is fixed and only
   (t, s) changes, the visible set drifts negligibly. (No input_mask filter:
   we use ASYMMETRIC chamfer, so mesh verts without target correspondence
   are penalty-free; filtering them is unnecessary.)
2. Closed-form ICP loop (default ~50 iters):
   - Mesh PCD: x_i = R · (s · v_canonical_i) + t for visible vertex i.
   - Correspondence: each target depth-lifted point y_j ↦ nearest x_i
     (asymmetric — every target needs a match; mesh verts without a matching
     target are penalty-free, naturally robust to any kind of occlusion).
   - Closed-form solve for new (s*, t*) given matched pairs (X_j = R·v_i*, y_j):
       s* = Σ <(X_j − X̄), (y_j − ȳ)> / Σ ||X_j − X̄||²
       t* = ȳ − s* · X̄
   - Scale regularization toward initial (Tikhonov in log-scale):
       log(s_new) = (1 − α)·log(s*) + α·log(s_init)
     α ∈ [0, 1] is `scale_reg_alpha`. α=0 ⇒ pure ICP, α=1 ⇒ scale frozen at
     init. SAM3D scale comes from the MoGe-depth bbox and is usually
     approximately right, so penalizing deviation prevents single-step ICP
     overshoot (an unregularized closed-form solve can grow the scale by
     several times on bad correspondences).
   - t* recomputed with the regularized s_new, so translation always satisfies
     centroid alignment for the chosen scale (no joint-drift balloon).

Why asymmetric (target → mesh):
- Self-occluded mesh verts have no target correspondence → asymmetric never
  penalizes them → over-shrink concern dissolved without artifices.
- Scene-occluded regions (other object blocks part of this object) → target
  PCD simply doesn't have points there → asymmetric naturally ignores them
  (no penalty, no over-shrink). No need to know other objects' masks.

Why closed-form, not GD:
- (t, s) coupling: GD lets t and s drift jointly into pathological troughs
  (bigger mesh + push-away keeps target→mesh near zero while scale balloons).
- Closed-form per iter: each iter produces (s, t) optimal under the *current*
  correspondences with t = ȳ − s · X̄ as a constraint, so the t-s coupling
  trough doesn't exist within a single iter. Only inter-iter correspondence
  drift remains, which is what scale regularization tames.

Hook (object fitter): `run_initial_alignment_pass(...)` is called from
main.py before the FDP init step, mutating obj_state.translation and
obj_state.log_bbox_scale in place. Default OFF — opt-in via
`fdp.initial_alignment.enable: true` in config.
"""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Lazy FDP-submodule setup (only when render is actually needed)
# ---------------------------------------------------------------------------

_FDP_SUBMODULE_INITED = False


def _ensure_fdp_submodule(fdp_code_dir: Optional[str] = None):
    """Self-mock tensorrt + bop_toolkit_lib and add FDP path to sys.path so we
    can import `Utils.make_mesh_tensors` and friends. Idempotent."""
    global _FDP_SUBMODULE_INITED
    if _FDP_SUBMODULE_INITED:
        return
    import importlib.machinery
    import os
    import sys
    from unittest.mock import MagicMock

    class _FakeTensorRT:
        __version__ = "0.0.0"
        __spec__ = importlib.machinery.ModuleSpec("tensorrt", None)
        __name__ = "tensorrt"
        __loader__ = None
        __package__ = "tensorrt"
        __path__ = []

    sys.modules.setdefault("tensorrt", _FakeTensorRT())
    sys.modules.setdefault("bop_toolkit_lib", MagicMock())
    sys.modules.setdefault("bop_toolkit_lib.pose_error", MagicMock())

    if fdp_code_dir is None:
        fdp_code_dir = os.environ.get(
            "FDP_CODE_DIR",
            str(Path(__file__).resolve().parents[3] / "third_party" / "FoundationPose"),
        )
    if fdp_code_dir not in sys.path:
        sys.path.insert(0, fdp_code_dir)
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    _FDP_SUBMODULE_INITED = True


# ---------------------------------------------------------------------------
# Visibility extraction (render once, front-face only — no mask filter)
# ---------------------------------------------------------------------------

def find_visible_vertices(
    canonical_verts_scaled: np.ndarray,  # (V, 3) at INITIAL (R, t, s) — i.e., scaled by init_s
    faces: np.ndarray,                    # (F, 3) int
    pose_cv: np.ndarray,                  # (4, 4) ob_in_cam (uncentered) at the init (R, t)
    K: np.ndarray, H: int, W: int,
    fdp_code_dir: Optional[str] = None,
    depth_eps_factor: float = 0.01,       # eps = depth_eps_factor * mesh_diagonal
    loose: bool = False,                  # if True, skip in-bounds check
    target_mask: Optional[np.ndarray] = None,  # HxW bool/uint8 — for IoU
):
    """Render mesh once at the initial pose; return indices of vertices that
    appear on the rendered front face (visible from camera, not back-face,
    not self-occluded by the mesh's own front).

    Uses depth-consistency: for each vertex, project to 2D, check that the
    rendered depth at that pixel agrees with the vertex's own camera-space Z
    within an epsilon proportional to mesh diagonal.

    Args:
        loose: If True, vertices outside the image plane (u/v out of bounds)
            but with z>0 are still marked visible (no self-occlusion check
            possible there — conservatively treat as visible). Useful when
            initial pose puts the mesh partially or fully off-screen.
        target_mask: If provided, also returns IoU of the rendered silhouette
            against this mask (for pre-displacement gating).

    Returns:
        If `target_mask is None`:
            (V_visible,) int array of indices.
        Else:
            (visible_idx, iou_initial) tuple where iou_initial is float in [0, 1].
    """
    _ensure_fdp_submodule(fdp_code_dir)

    import torch
    import trimesh
    import nvdiffrast.torch as dr

    mesh = trimesh.Trimesh(
        vertices=np.asarray(canonical_verts_scaled, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
    )
    mesh.fix_normals()

    try:
        from Utils import make_mesh_tensors
    except ImportError:
        logging.warning("[initial_alignment] FDP Utils import failed; "
                         "skipping render-based visibility, using all vertices")
        all_idx = np.arange(canonical_verts_scaled.shape[0])
        if target_mask is None:
            return all_idx
        return all_idx, 0.0

    mesh_tensors = make_mesh_tensors(mesh)
    glctx = dr.RasterizeCudaContext()

    try:
        from .pose_quality import render_metric_depth
    except ImportError:
        from pose_quality import render_metric_depth

    # The caller passes the pose in P3D world convention (consistent with
    # ObjectState/canonical), but render_metric_depth + pinhole projection both
    # need OpenCV camera convention. Apply per-axis sign flip before rendering
    # and projection so silhouette `rm` lands in OpenCV image plane (matching
    # raw_mask), and v_cam projects to correct (u, v) for self-occlusion + IoU.
    F4 = np.diag([-1.0, -1.0, 1.0, 1.0])
    pose_cv_render = (F4 @ pose_cv.astype(np.float64)).astype(np.float64)

    rd, rm = render_metric_depth(mesh_tensors, glctx, pose_cv_render, K, H, W)

    extents = canonical_verts_scaled.max(axis=0) - canonical_verts_scaled.min(axis=0)
    diag = float(np.linalg.norm(extents))
    depth_eps = max(depth_eps_factor * diag, 1e-3)

    R = pose_cv_render[:3, :3]
    t = pose_cv_render[:3, 3]
    v_cam = (R @ canonical_verts_scaled.T).T + t.reshape(1, 3)
    z = v_cam[:, 2]
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    valid_z = z > 1e-4
    z_safe = np.where(valid_z, z, 1.0)
    u = np.round(fx * v_cam[:, 0] / z_safe + cx).astype(int)
    v_pix = np.round(fy * v_cam[:, 1] / z_safe + cy).astype(int)

    in_frame = valid_z & (u >= 0) & (u < W) & (v_pix >= 0) & (v_pix < H)

    visible = np.zeros(canonical_verts_scaled.shape[0], dtype=bool)
    idx_in = np.where(in_frame)[0]
    if len(idx_in) > 0:
        u_in = u[idx_in]
        v_in = v_pix[idx_in]
        rendered_at = rd[v_in, u_in]
        mask_at = rm[v_in, u_in]
        consistent = mask_at & (np.abs(rendered_at - z[idx_in]) < depth_eps)
        visible[idx_in[consistent]] = True

    if loose:
        # Verts that are in front of camera but outside the image plane:
        # mark visible (we cannot self-occlusion-check them, so be inclusive).
        visible |= (valid_z & ~in_frame)

    n_vis = int(visible.sum())
    logging.info(
        f"[initial_alignment] visible (front-facing) verts: "
        f"{n_vis}/{len(canonical_verts_scaled)} "
        f"(depth_eps={depth_eps*1000:.1f}mm, loose={loose})"
    )
    visible_idx = np.where(visible)[0]

    if target_mask is None:
        return visible_idx

    # IoU between rendered silhouette and target mask
    tm = target_mask.astype(bool)
    rm_b = rm.astype(bool) if rm.dtype != bool else rm
    if tm.shape != rm_b.shape:
        # Defensive — the target mask normally matches the render size.
        tm_resized = cv2.resize(tm.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        tm = tm_resized
    inter = int((rm_b & tm).sum())
    union = int((rm_b | tm).sum())
    iou = float(inter) / float(union) if union > 0 else 0.0
    return visible_idx, iou


# ---------------------------------------------------------------------------
# Closed-form ICP (asymmetric, scale-regularized) — R fixed, optimize (s, t)
# ---------------------------------------------------------------------------

def align_translation_scale_icp(
    canonical_verts_visible: np.ndarray,  # (V_vis, 3) UNSCALED canonical verts
    init_R: np.ndarray,                   # (3, 3) fixed rotation, in input cam OpenCV space
    init_t: np.ndarray,                   # (3,) initial translation
    init_s: float,                        # initial isotropic scale
    target_pcd: np.ndarray,               # (M, 3) input-cam OpenCV space
    n_iter: int = 50,
    target_subsample: int = 2000,
    scale_reg_alpha: float = 0.3,         # 0 = pure ICP, 1 = scale frozen at init
    rollback_if_worse: bool = True,
    trim_ratio: float = 0.0,              # drop top-x of correspondence distances per iter (0 = off)
) -> dict:
    """Closed-form ICP for (s, t); R fixed.

    Loss minimized per iteration (under fixed correspondences):
        Σ_j ||y_j − (s · X_{i*(j)} + t)||²   +   λ · (log(s) − log(s_init))²

    where X_i = R · v_canonical_i and i*(j) = argmin_i ||y_j − (s_prev · X_i + t_prev)||
    (asymmetric: target → mesh).

    The fit term is closed-form in (s, t). We solve the unregularized closed
    form first, then apply regularization in log-scale via convex combination:
        log(s_new) = (1 − α) · log(s*_unreg) + α · log(s_init)
    Translation is recomputed as t = ȳ − s_new · X̄ so that centroid alignment
    holds for the regularized scale.

    Args:
        scale_reg_alpha: convex weight on `log(init_s)` in {0, 1}. α=0 ⇒ pure
            closed-form ICP (can over-shoot); α=0.3 ⇒ moderate pull toward
            init; α=1 ⇒ scale frozen. Recommended: 0.2–0.5.
        trim_ratio: optional outlier rejection — drop the top-x of target
            points by correspondence distance each iter before solving.
            Helps when mask edges leak background depth into target_pcd.
        rollback_if_worse: if final asymmetric chamfer is higher than the
            initial one, return init_t/init_s (no-op). Last-ditch safety.

    Returns dict with: t, s, init_t, init_s, loss_history, s_history,
        t_history, n_visible, n_target, rolled_back, trim_kept_history.
    """
    if not (0.0 <= scale_reg_alpha <= 1.0):
        raise ValueError(f"scale_reg_alpha must be in [0,1], got {scale_reg_alpha}")
    if not (0.0 <= trim_ratio < 1.0):
        raise ValueError(f"trim_ratio must be in [0,1), got {trim_ratio}")

    # --- Pre-rotate canonical verts (rotation is fixed) ---
    R = init_R.astype(np.float64)
    canon = canonical_verts_visible.astype(np.float64)
    X = canon @ R.T  # (V, 3) — rotated, unscaled

    # --- Subsample target ---
    target = target_pcd.astype(np.float64)
    if target.shape[0] > target_subsample:
        rng = np.random.default_rng(0)
        idx = rng.choice(target.shape[0], target_subsample, replace=False)
        target = target[idx]
    n_target = int(target.shape[0])

    # --- Asymmetric chamfer (target → mesh) — used for tracking + rollback ---
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        cKDTree = None

    def asym_loss(s_v: float, t_v: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """Return (mean_dist, dists, nn_idx)."""
        x_curr = s_v * X + t_v.reshape(1, 3)  # (V, 3)
        if cKDTree is not None:
            tree = cKDTree(x_curr)
            d, nn = tree.query(target, k=1)
        else:
            # Fallback O(NM) — shouldn't trigger on a real env
            diff = target[:, None, :] - x_curr[None, :, :]
            d2 = (diff * diff).sum(axis=2)
            nn = d2.argmin(axis=1)
            d = np.sqrt(d2[np.arange(target.shape[0]), nn])
        return float(d.mean()), d, nn

    log_s_init = math.log(max(float(init_s), 1e-6))

    s = float(init_s)
    t = init_t.astype(np.float64).copy()

    loss_init, _, _ = asym_loss(s, t)
    loss_history = [loss_init]
    s_history = [s]
    t_history = [t.tolist()]
    trim_kept_history: list[int] = []

    for _ in range(n_iter):
        # 1. Correspondences at current (s, t)
        _, dists, nn_idx = asym_loss(s, t)

        # 2. Optional outlier trim
        if trim_ratio > 0:
            n_keep = max(int(target.shape[0] * (1.0 - trim_ratio)), 16)
            keep = np.argsort(dists)[:n_keep]
            X_match = X[nn_idx[keep]]   # (n_keep, 3)
            Y_match = target[keep]       # (n_keep, 3)
        else:
            X_match = X[nn_idx]          # (M, 3)
            Y_match = target              # (M, 3)
        trim_kept_history.append(int(X_match.shape[0]))

        # 3. Closed-form (s*, t*) without regularization
        X_mean = X_match.mean(axis=0)
        Y_mean = Y_match.mean(axis=0)
        Xc = X_match - X_mean
        Yc = Y_match - Y_mean
        denom = float((Xc * Xc).sum())
        if denom < 1e-12:
            # Degenerate (all canonical correspondences at one point)
            break
        s_unreg = float((Xc * Yc).sum() / denom)
        s_unreg = max(s_unreg, 1e-6)  # disallow negative scale

        # 4. Scale regularization in log-scale (convex combo)
        log_s_unreg = math.log(s_unreg)
        log_s_new = (1.0 - scale_reg_alpha) * log_s_unreg + scale_reg_alpha * log_s_init
        s_new = math.exp(log_s_new)

        # 5. t consistent with the regularized scale (centroid alignment)
        t_new = Y_mean - s_new * X_mean

        s, t = s_new, t_new
        loss_curr, _, _ = asym_loss(s, t)
        loss_history.append(loss_curr)
        s_history.append(s)
        t_history.append(t.tolist())

    final_t, final_s = t, s
    rolled_back = False
    if rollback_if_worse and loss_history[-1] > loss_init:
        logging.warning(
            f"[initial_alignment] ICP worsened the asymmetric chamfer "
            f"({loss_init:.4f} → {loss_history[-1]:.4f}); rolling back."
        )
        final_t = np.asarray(init_t, dtype=np.float64)
        final_s = float(init_s)
        rolled_back = True

    return {
        "t": final_t,
        "s": final_s,
        "init_t": np.asarray(init_t, dtype=np.float64),
        "init_s": float(init_s),
        "loss_history": loss_history,
        "s_history": s_history,
        "t_history": t_history,
        "n_visible": int(canonical_verts_visible.shape[0]),
        "n_target": n_target,
        "rolled_back": rolled_back,
        "trim_kept_history": trim_kept_history,
        "scale_reg_alpha": float(scale_reg_alpha),
    }


# ---------------------------------------------------------------------------
# Adam GD (asymmetric chamfer + log-scale Tikhonov reg) — R fixed, optimize (s, t)
# ---------------------------------------------------------------------------

def align_translation_scale_gd(
    canonical_verts_visible: np.ndarray,  # (V_vis, 3) UNSCALED canonical verts
    init_R: np.ndarray,                   # (3, 3) fixed rotation
    init_t: np.ndarray,                   # (3,) initial translation
    init_s: float,                        # initial isotropic scale
    target_pcd: np.ndarray,               # (M, 3) input-cam OpenCV space
    n_iter: int = 50,
    lr: float = 0.01,                     # Adam lr on translation
    scale_lr: Optional[float] = None,     # separate lr on log_s (default: same as lr)
    target_subsample: int = 2000,
    scale_reg_lambda: float = 1.0,        # weight on (log s − log s_init)² penalty
    rollback_if_worse: bool = True,
) -> dict:
    """Adam GD on (t, log_s); R fixed.

    Loss minimized:
        L = (1/M) Σ_j min_i ||y_j − (s · R · v_i + t)||
            + λ · (log s − log s_init)²   ← Tikhonov in log-scale

    Asymmetric chamfer (target → mesh): mesh verts without target
    correspondence are penalty-free → robust to occlusion.

    Why GD when ICP also exists:
    - GD's gradient stays well-defined even when correspondences degenerate
      (all targets matching to one mesh vertex). The chamfer loss w.r.t. (t, s)
      still has a meaningful direction (push mesh toward target cluster).
    - ICP closed-form's denominator Σ‖X − X̄‖² → 0 in the same situation.
    - Trade-off: GD needs more iters (no Hessian info), but for 4-DOF and 50
      iters that's negligible.

    Args:
        scale_reg_lambda: Tikhonov weight on log-scale deviation. Default 1.0
            balances chamfer (~0.1–1.0 in meters) and reg term (typical
            log-deviation ~0.1–0.5 → squared 0.01–0.25). Higher = scale stays
            closer to init, lower = more freedom (balloon risk).
    """
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    R = torch.tensor(init_R.astype(np.float64), dtype=torch.float32, device=device)
    canon = torch.tensor(canonical_verts_visible.astype(np.float64),
                          dtype=torch.float32, device=device)
    x_canon = canon @ R.T  # (V, 3) — pre-rotated, unscaled

    target = torch.tensor(target_pcd.astype(np.float64),
                           dtype=torch.float32, device=device)
    if target.shape[0] > target_subsample:
        # Seeded subsample so the FDP initial alignment is reproducible run-to-run.
        # Seed via SIMUSCENE_SEED (default 0).
        _gen = torch.Generator(device=device)
        _gen.manual_seed(int(os.environ.get("SIMUSCENE_SEED", "0")))
        idx = torch.randperm(target.shape[0], device=device, generator=_gen)[:target_subsample]
        target = target[idx]
    n_target = int(target.shape[0])

    log_s_init = math.log(max(float(init_s), 1e-6))
    log_s_init_t = torch.tensor(log_s_init, dtype=torch.float32, device=device)

    t_param = torch.tensor(init_t.astype(np.float64),
                           dtype=torch.float32, device=device,
                           requires_grad=True)
    log_s = torch.tensor(log_s_init,
                         dtype=torch.float32, device=device,
                         requires_grad=True)
    s_lr = float(scale_lr) if scale_lr is not None else float(lr)
    opt = torch.optim.Adam([
        {'params': [t_param], 'lr': float(lr)},
        {'params': [log_s],   'lr': s_lr},
    ])

    def _asym_chamfer_only(t_v, log_s_v):
        s_v = torch.exp(log_s_v)
        x_curr = s_v * x_canon + t_v  # (V, 3)
        d = torch.cdist(target, x_curr, p=2,
                        compute_mode="donot_use_mm_for_euclid_dist")
        return d.min(dim=1).values.mean()

    def _full_loss(t_v, log_s_v):
        chamfer = _asym_chamfer_only(t_v, log_s_v)
        reg = scale_reg_lambda * (log_s_v - log_s_init_t) ** 2
        return chamfer + reg, float(chamfer.item()), float(reg.item())

    with torch.no_grad():
        loss_init_chamfer = float(_asym_chamfer_only(t_param, log_s).item())

    loss_history = [loss_init_chamfer]
    s_history = [float(init_s)]
    t_history = [list(np.asarray(init_t, dtype=np.float64))]
    for _ in range(n_iter):
        loss, _, _ = _full_loss(t_param, log_s)
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            loss_history.append(float(_asym_chamfer_only(t_param, log_s).item()))
            s_history.append(float(torch.exp(log_s).item()))
            t_history.append(t_param.detach().cpu().numpy().tolist())

    final_t = t_param.detach().cpu().numpy().astype(np.float64)
    final_s = float(torch.exp(log_s).item())
    rolled_back = False
    if rollback_if_worse and loss_history[-1] > loss_init_chamfer:
        logging.warning(
            f"[initial_alignment-GD] worsened asymmetric chamfer "
            f"({loss_init_chamfer:.4f} → {loss_history[-1]:.4f}); rolling back."
        )
        final_t = np.asarray(init_t, dtype=np.float64)
        final_s = float(init_s)
        rolled_back = True

    return {
        "t": final_t,
        "s": final_s,
        "init_t": np.asarray(init_t, dtype=np.float64),
        "init_s": float(init_s),
        "loss_history": loss_history,
        "s_history": s_history,
        "t_history": t_history,
        "n_visible": int(canonical_verts_visible.shape[0]),
        "n_target": n_target,
        "rolled_back": rolled_back,
        "scale_reg_lambda": float(scale_reg_lambda),
        "lr": float(lr),
        "scale_lr": s_lr,
        "method": "gd",
    }


# ---------------------------------------------------------------------------
# Multi-start wrapper: try multiple shrink starts, pick best by bi-chamfer
# ---------------------------------------------------------------------------

def _bidirectional_chamfer(mesh_p3d: np.ndarray, target_p3d: np.ndarray,
                             w_t2m: float = 1.0, w_m2t: float = 0.2) -> float:
    """Asymmetric-weighted bi-chamfer (mesh and target both in P3D space).

    Default weighting: target→mesh (1.0) is primary signal (every depth-lifted
    target point should have a mesh nearby — this is what we directly observe);
    mesh→target (0.2) is a softer guard against over-grow (only 20% weight so
    the small-mesh bias is suppressed).

    Args:
        w_t2m: weight on  mean_j min_i ||target_j − mesh_i||
        w_m2t: weight on  mean_i min_j ||mesh_i − target_j||
    Returns:
        w_t2m · L_t2m + w_m2t · L_m2t  (lower = better)
    """
    import torch
    if mesh_p3d.size == 0 or target_p3d.size == 0:
        return float('inf')
    a = torch.from_numpy(mesh_p3d.astype(np.float32))
    b = torch.from_numpy(target_p3d.astype(np.float32))
    d = torch.cdist(a, b, p=2, compute_mode="donot_use_mm_for_euclid_dist")
    # d shape: (N_mesh, M_target)
    l_m2t = float(d.min(dim=1).values.mean().item())
    l_t2m = float(d.min(dim=0).values.mean().item())
    return w_t2m * l_t2m + w_m2t * l_m2t


def _project_silhouette_p3d(verts_p3d: np.ndarray, faces: np.ndarray,
                             K: np.ndarray, H: int, W: int) -> np.ndarray:
    """Rasterize triangle silhouette of a P3D-world mesh onto the image plane
    (OpenCV pinhole). Returns uint8 (H, W) mask. Same convention as
    fdp_initialization._render_multiview_fdp_overlay (F_mat sign flip + cv2
    fillPoly per triangle)."""
    import cv2
    F_mat = np.array([-1.0, -1.0, 1.0])
    verts_cv = verts_p3d * F_mat
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    z = verts_cv[:, 2]
    valid = z > 1e-3
    if not valid.any():
        return np.zeros((H, W), dtype=np.uint8)
    z_safe = np.where(valid, z, 1.0)
    u = (fx * verts_cv[:, 0] / z_safe + cx)
    v = (fy * verts_cv[:, 1] / z_safe + cy)
    sil = np.zeros((H, W), dtype=np.uint8)
    for f in faces:
        if not (valid[f[0]] and valid[f[1]] and valid[f[2]]):
            continue
        pts = np.array([(u[f[0]], v[f[0]]),
                        (u[f[1]], v[f[1]]),
                        (u[f[2]], v[f[2]])], dtype=np.int32)
        if (pts[:, 0].max() < 0 or pts[:, 0].min() >= W or
            pts[:, 1].max() < 0 or pts[:, 1].min() >= H):
            continue
        cv2.fillPoly(sil, [pts], 255)
    return sil


def _mask_iou_with_occlusion(rendered_mask: np.ndarray,
                              input_mask: np.ndarray,
                              other_masks_union: Optional[np.ndarray]) -> float:
    """Standard IoU between rendered mesh silhouette and the input-mask of
    this object (with other-obj-mask exclusion). Symmetric — penalizes both
    over-grow (rendered extends beyond input) and under-cover (rendered
    misses input). Diagnostic only by default; use recall for selection."""
    rm = rendered_mask > 0
    im = input_mask > 0
    valid = ~(other_masks_union > 0) if other_masks_union is not None else np.ones_like(rm)
    inter = (rm & im & valid).sum()
    union = ((rm | im) & valid).sum()
    return float(inter) / float(max(union, 1))


def _mask_recall_with_occlusion(rendered_mask: np.ndarray,
                                  input_mask: np.ndarray,
                                  other_masks_union: Optional[np.ndarray]) -> float:
    """Recall on the input-mask side (with other-obj-mask exclusion):
        recall = |rendered ∩ input ∩ valid| / |input ∩ valid|

    Asks ONE question: "what fraction of the input mask (the visible part of
    the object) does the mesh cover?" — pure under-cover signal, no precision
    penalty. The over-grow guard is provided separately by the asym-weighted
    bi-chamfer (mesh→target term).

    Why recall over IoU here:
    - IoU's precision side counts mesh pixels that fall in unsegmented
      background as bad — but if there are unsegmented objects in the
      background, that signal is unreliable / spurious.
    - Recall is unaffected by what's outside input_mask, so it's a clean
      "did we cover the target?" measure regardless of background segmentation
      quality.

    Returns recall ∈ [0, 1]; 1.0 = full coverage of (visible portion of)
    the object. Returns 0.0 when input_mask ∩ valid is empty (everything
    occluded by other objects)."""
    rm = rendered_mask > 0
    im = input_mask > 0
    valid = ~(other_masks_union > 0) if other_masks_union is not None else np.ones_like(rm)
    inter = (rm & im & valid).sum()
    denom = (im & valid).sum()
    return float(inter) / float(max(denom, 1))


def align_translation_scale_gd_multistart(
    canonical_verts_visible: np.ndarray,
    init_R: np.ndarray,
    init_t: np.ndarray,
    init_s: float,
    target_pcd: np.ndarray,
    shrink_factors=(1.0, 0.75, 0.5),       # tries init_s × each
    n_iter_per_start: int = 50,
    lr: float = 0.01,
    scale_lr: Optional[float] = None,
    target_subsample: int = 2000,
    scale_reg_lambda: float = 0.1,
    rollback_if_worse: bool = True,
    # Arguments for coverage-based (recall / IoU) selection
    canonical_verts_full: Optional[np.ndarray] = None,
    canonical_faces: Optional[np.ndarray] = None,
    K: Optional[np.ndarray] = None,
    H: Optional[int] = None,
    W: Optional[int] = None,
    input_mask: Optional[np.ndarray] = None,
    other_masks_union: Optional[np.ndarray] = None,
    selection: str = "recall",             # "recall" / "iou" / "bi_chamfer" / "combined"
    iou_weight: float = 0.5,               # combined: weight on coverage-norm (rest = on bi-norm).
                                           # "coverage" = recall (default) or IoU depending on
                                           # `coverage_metric`.
    coverage_metric: str = "recall",       # "recall" or "iou": which 2D coverage metric to use
                                           # for selection / combined.
    bi_w_t2m: float = 1.0,                 # bi-chamfer weight on target→mesh
    bi_w_m2t: float = 0.2,                 # bi-chamfer weight on mesh→target (softer)
) -> dict:
    """Run GD from multiple shrunk init scales; pick the best result.

    Selection metric:
      - "iou": rasterize each candidate's full silhouette, compute IoU vs
        input_mask with other-obj-mask exclusion. Scale-unbiased (penalizes
        both over and under).
      - "bi_chamfer": symmetric chamfer on visible mesh PCD vs target PCD
        (biased toward smaller meshes).

    Downward pressure on scale comes from the multiple shrunk starts; the
    selection picks whichever survived best. Each individual GD candidate
    uses asymmetric chamfer (no over-shrink internally).

    Returns the winning candidate's dict, augmented with `candidates` (per-
    start metrics) and `selected_factor`.
    """
    # 2D coverage metrics (recall / IoU) need silhouette rendering.
    need_coverage = (selection in ("iou", "recall", "combined")
                     and canonical_verts_full is not None
                     and canonical_faces is not None and K is not None
                     and H is not None and W is not None and input_mask is not None)
    use_iou = need_coverage

    candidates = []
    for f in shrink_factors:
        s_start = float(init_s) * float(f)
        res = align_translation_scale_gd(
            canonical_verts_visible=canonical_verts_visible,
            init_R=init_R,
            init_t=init_t,
            init_s=s_start,
            target_pcd=target_pcd,
            n_iter=n_iter_per_start,
            lr=lr,
            scale_lr=scale_lr,
            target_subsample=target_subsample,
            scale_reg_lambda=scale_reg_lambda,
            rollback_if_worse=rollback_if_worse,
        )

        # Always compute (weighted) bi-chamfer for diagnostic logging.
        x_canon_rot_vis = canonical_verts_visible @ init_R.T
        mesh_world_vis = res['s'] * x_canon_rot_vis + np.asarray(res['t']).reshape(1, 3)
        bi_L = _bidirectional_chamfer(mesh_world_vis, target_pcd,
                                       w_t2m=bi_w_t2m, w_m2t=bi_w_m2t)

        # Compute BOTH recall and IoU on full mesh silhouette (when args provided).
        # Both are logged for diagnostic; only the selected metric drives selection.
        iou = float('nan'); recall = float('nan')
        if need_coverage:
            x_full = canonical_verts_full @ init_R.T
            verts_world_full = res['s'] * x_full + np.asarray(res['t']).reshape(1, 3)
            sil = _project_silhouette_p3d(verts_world_full, canonical_faces, K, H, W)
            iou = _mask_iou_with_occlusion(sil, input_mask, other_masks_union)
            recall = _mask_recall_with_occlusion(sil, input_mask, other_masks_union)

        candidates.append({
            'factor': float(f),
            's_start': s_start,
            's_final': res['s'],
            't_final': np.asarray(res['t']).tolist(),
            'asym_L': res['loss_history'][-1] if res['loss_history'] else float('nan'),
            'bi_L': bi_L,
            'iou': iou,
            'recall': recall,
            'rolled_back': bool(res.get('rolled_back')),
        })

    # --- Selection ---
    coverage_key = "recall" if coverage_metric == "recall" else "iou"
    if selection == "combined" and need_coverage:
        # Within-candidate-set min-max normalize each metric to [0, 1]:
        #   cov_score = (cov − min) / (max − min)              (1 = best)
        #   bi_score  = 1 − (bi  − min) / (max − min)          (1 = best)
        # combined = w_cov · cov_score + (1 − w_cov) · bi_score
        covs = np.array([c[coverage_key] for c in candidates], dtype=np.float64)
        bis = np.array([c['bi_L'] for c in candidates], dtype=np.float64)
        denom_c = max(float(covs.max() - covs.min()), 1e-6)
        denom_b = max(float(bis.max() - bis.min()), 1e-6)
        cov_norm = (covs - covs.min()) / denom_c
        bi_norm = 1.0 - (bis - bis.min()) / denom_b
        combined = iou_weight * cov_norm + (1.0 - iou_weight) * bi_norm
        for i, c in enumerate(candidates):
            c['coverage_norm'] = float(cov_norm[i])
            c['bi_norm'] = float(bi_norm[i])
            c['combined'] = float(combined[i])
        best_idx = int(np.argmax(combined))
    elif selection == "recall" and need_coverage:
        best_idx = int(np.argmax([c['recall'] for c in candidates]))
    elif selection == "iou" and need_coverage:
        best_idx = int(np.argmax([c['iou'] for c in candidates]))
    else:
        best_idx = int(np.argmin([c['bi_L'] for c in candidates]))
    best = candidates[best_idx]
    winner = {
        't': np.asarray(best['t_final'], dtype=np.float64),
        's': float(best['s_final']),
        'init_t': np.asarray(init_t, dtype=np.float64),
        'init_s': float(init_s),
        # use winner's last-iter asym chamfer as headline loss
        'loss_history': [candidates[0]['asym_L'], best['asym_L']],
        's_history': [float(init_s), float(best['s_final'])],
        't_history': [list(np.asarray(init_t)), best['t_final']],
        'n_visible': int(canonical_verts_visible.shape[0]),
        'n_target': int(target_pcd.shape[0] if target_pcd.shape[0] <= target_subsample else target_subsample),
        'rolled_back': bool(best['rolled_back']),
        'scale_reg_lambda': float(scale_reg_lambda),
        'method': 'gd_multistart',
        'candidates': candidates,
        'selected_factor': float(best['factor']),
    }
    return winner


# ---------------------------------------------------------------------------
# Pre-displacement helper
# ---------------------------------------------------------------------------

# IoU threshold below which mesh visible-mean is displaced toward target PCD mean
_PRE_DISPLACE_IOU_THRESHOLD = 0.05


def _maybe_pre_displace(
    canonical_verts_scaled: np.ndarray,    # canonical verts × s_view (V, 3)
    visible_idx_loose: np.ndarray,         # indices from find_visible_vertices(loose=True)
    R_view: np.ndarray, t_view: np.ndarray,
    target_pcd: np.ndarray,
    iou_initial: float,
    obj_id: int = -1, view_name: str = '',
):
    """If initial silhouette IoU vs mask is below threshold, displace t_view
    so that mesh-visible-vertex centroid (in view space) coincides with target
    PCD centroid. Multistart that follows uses this displaced t as init_t,
    factor only varies scale.

    Returns: (t_view_new, displaced: bool, displacement: (3,) or None)
    """
    if iou_initial >= _PRE_DISPLACE_IOU_THRESHOLD:
        return t_view, False, None
    if visible_idx_loose.size == 0:
        return t_view, False, None
    visible_canon_scaled = canonical_verts_scaled[visible_idx_loose]
    mesh_view = (R_view @ visible_canon_scaled.T).T + t_view.reshape(1, 3)
    mesh_mean = mesh_view.mean(axis=0)
    target_mean = np.asarray(target_pcd, dtype=np.float64).mean(axis=0)
    displacement = target_mean - mesh_mean
    t_new = t_view + displacement
    print(
        f"    obj_{obj_id} view={view_name}: initial IoU={iou_initial:.3f} "
        f"< {_PRE_DISPLACE_IOU_THRESHOLD} → pre-displace by "
        f"({displacement[0]:+.3f}, {displacement[1]:+.3f}, {displacement[2]:+.3f})"
    )
    return t_new, True, displacement


# ---------------------------------------------------------------------------
# Per-view initial alignment
#
# Each (obj, view) pair runs its own chamfer in that view's camera space.
# - Per-view starting RT comes from per_view_poses.pkl (front from ObjectState).
# - Result stored in per_view_states[obj_id][view_name] (used by the FDP per-view start).
# - Front-view result is written back to ObjectState (single-pose contract);
#   the FDP per-view start consumes per_view_states directly.
# ---------------------------------------------------------------------------

# OpenCV ↔ P3D camera-frame sign flip
_F_FLIP = np.diag([-1.0, -1.0, 1.0, 1.0])


def _opencv_w2c_to_p3d_w2c(w2c_cv: np.ndarray) -> np.ndarray:
    """Convert (3,4) or (4,4) OpenCV w2c to (4,4) P3D w2c via per-axis sign flip."""
    if w2c_cv.shape == (3, 4):
        w2c_4 = np.eye(4, dtype=np.float64)
        w2c_4[:3, :] = w2c_cv
        w2c_cv = w2c_4
    return _F_FLIP @ w2c_cv.astype(np.float64) @ _F_FLIP


def _detect_per_view_init(data_loader, mesh_source: Optional[str]) -> bool:
    """Auto-detect: per_view_init applies when mesh_source is mv-sam3d AND
    per_view_poses.pkl exists for at least one object."""
    if mesh_source is None or not mesh_source.startswith('meshes_mv'):
        return False
    scene_dir = Path(data_loader.scene_dir)
    mesh_dir = scene_dir / mesh_source
    if not mesh_dir.exists():
        return False
    for obj_dir in mesh_dir.iterdir():
        if obj_dir.is_dir() and (obj_dir / 'per_view_poses.pkl').exists():
            return True
    return False


def _input_space_to_view_space(R_input, t_input, s, w2c_cv_4x4):
    """Transform (R, t, s) input-world → view-camera P3D space.
    Front view (w2c=None) is identity."""
    if w2c_cv_4x4 is None:
        return R_input.copy(), t_input.copy(), s
    w2c_p3d = _opencv_w2c_to_p3d_w2c(w2c_cv_4x4)
    R_view = w2c_p3d[:3, :3] @ R_input
    t_view = w2c_p3d[:3, :3] @ t_input + w2c_p3d[:3, 3]
    return R_view, t_view, s


def _view_space_to_input_space(R_view, t_view, s, w2c_cv_4x4):
    """Inverse of _input_space_to_view_space."""
    if w2c_cv_4x4 is None:
        return R_view.copy(), t_view.copy(), s
    w2c_p3d = _opencv_w2c_to_p3d_w2c(w2c_cv_4x4)
    Rwc = w2c_p3d[:3, :3].T  # rigid: c2w.R = w2c.R^T
    twc = -Rwc @ w2c_p3d[:3, 3]
    R_input = Rwc @ R_view
    t_input = Rwc @ t_view + twc
    return R_input, t_input, s


def _load_per_view_starting_rts(
    scene_dir: Path, mesh_source: str, obj_ids: list, object_states: dict,
) -> dict:
    """Per-obj per-view starting (R, t, s) in input world space.
    Front: from ObjectState. NV: per_view_poses.pkl[view].input_space_l2c_matrix."""
    import pickle, sys, torch
    fitter_dir = str(Path(__file__).resolve().parents[1])
    if fitter_dir not in sys.path:
        sys.path.insert(0, fitter_dir)
    from fitter_utils import decompose_l2c_transform, p3d_matrix_to_standard, to_4x4

    mesh_dir = scene_dir / mesh_source
    per_obj = {}
    for oid in obj_ids:
        obj_state = object_states[oid]
        with torch.no_grad():
            R0 = obj_state.get_rotation_matrix().cpu().numpy().astype(np.float64)
            t0 = obj_state.translation.cpu().numpy().astype(np.float64)
            s0 = float(obj_state.get_scale().cpu().numpy().mean())
        view_rts = {'front': (R0, t0, s0)}

        raw_oid = oid - 1  # NVS-mode: object_states is 1-indexed, mesh dir is 0-indexed
        pose_path = mesh_dir / str(raw_oid) / 'per_view_poses.pkl'
        if pose_path.exists():
            try:
                with open(pose_path, 'rb') as f:
                    pvp = pickle.load(f)
                for entry in pvp:
                    vname = entry.get('view_name')
                    if vname == 'front' or vname is None:
                        continue
                    l2c = entry.get('input_space_l2c_matrix')
                    if l2c is None:
                        continue
                    if l2c.ndim == 3:
                        l2c = l2c[0]
                    if l2c.shape == (3, 4):
                        l2c = to_4x4(l2c)
                    l2c_std = p3d_matrix_to_standard(l2c)
                    Rv, tv, sv = decompose_l2c_transform(l2c_std)
                    view_rts[vname] = (Rv.astype(np.float64), tv.astype(np.float64), float(sv))
            except Exception as e:
                logging.warning(f"  obj_{oid}: per_view_poses.pkl load failed ({e})")
        per_obj[oid] = view_rts
    return per_obj


def _load_per_view_data(
    scene_dir: Path, mesh_source: str, pose_source: str, stage_dir_name: str,
    input_depth: np.ndarray, input_intrinsics: np.ndarray,
    obj_ids: list, data_loader,
):
    """Per-view (depth, K, w2c_cv) + per-obj per-view masks.
    Front view: caller-provided (input_depth, input_intrinsics) + raw_mask.jpg.
    NV views: from camera_context.npz + tracked_masks.torch frame 1."""
    import sys
    scripts_dir = Path(__file__).resolve().parents[1]  # fitter/ (mv_fdp_camera_utils.py)
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from mv_fdp_camera_utils import load_camera_context

    try:
        from fdp.fdp_initialization_sel import _collect_raw_masks
    except ImportError:
        from fdp_initialization_sel import _collect_raw_masks

    H_in, W_in = input_depth.shape[:2]
    views = {
        'front': {'depth': input_depth, 'K': input_intrinsics.astype(np.float64),
                  'w2c_cv': None},
    }

    cam = load_camera_context(
        scene_dir, stage_dir=stage_dir_name,
        mesh_source=mesh_source, pose_source=pose_source,
    )
    for vname, vdata in cam['novel_views'].items():
        if vdata.get('extrinsic') is None:
            continue
        views[vname] = {
            'depth': vdata['depth'].astype(np.float32),
            'K': vdata['K'].astype(np.float64),
            'w2c_cv': vdata['extrinsic'].astype(np.float64),
        }

    # Front masks: raw_mask.jpg per obj
    front_masks = _collect_raw_masks(data_loader, obj_ids, (H_in, W_in))
    per_obj = {oid: {'front': front_masks.get(oid)} for oid in obj_ids}

    # NV masks: tracked_masks.torch frame 1
    import torch as _torch
    import cv2 as _cv2
    for vname, vdata in views.items():
        if vname == 'front':
            continue
        H_v, W_v = vdata['depth'].shape[:2]
        mask_path = scene_dir / '_nvs_videos' / vname / 'masks' / 'tracked_masks.torch'
        if not mask_path.exists():
            for oid in obj_ids:
                per_obj[oid][vname] = None
            continue
        try:
            mdata = _torch.load(mask_path, map_location='cpu', weights_only=False)
            masks = mdata.get('masks')
            if masks is None or masks.shape[0] < 2:
                for oid in obj_ids:
                    per_obj[oid][vname] = None
                continue
            mtensor = masks[1]
            mnp = mtensor.numpy() if hasattr(mtensor, 'numpy') else mtensor
            H_m, W_m = mnp.shape
            inst_ids = list(mdata.get('instance_ids', []))
            for oid in obj_ids:
                raw_oid = oid - 1
                target_id = None
                for cand in (raw_oid, oid):
                    if cand in inst_ids:
                        target_id = cand
                        break
                if target_id is None:
                    per_obj[oid][vname] = None
                    continue
                bin_m = (mnp == target_id).astype(np.uint8)
                if (H_m, W_m) != (H_v, W_v):
                    bin_m = _cv2.resize(bin_m, (W_v, H_v), interpolation=_cv2.INTER_NEAREST)
                per_obj[oid][vname] = bin_m > 0
        except Exception as e:
            logging.warning(f"  view {vname}: tracked_masks load failed ({e})")
            for oid in obj_ids:
                per_obj[oid][vname] = None

    return views, per_obj


def _run_per_view_alignment_pass(
    object_states: dict,
    input_depth: np.ndarray,
    input_intrinsics: np.ndarray,
    data_loader,
    mesh_source: str,
    pose_source: str,
    stage_dir_name: str,
    fdp_code_dir: Optional[str],
    method: str, n_iter: int, target_subsample: int,
    scale_reg_alpha: float, scale_reg_lambda: float,
    gd_lr: float, gd_scale_lr: Optional[float],
    multistart_factors, multistart_selection: str,
    multistart_coverage_metric: str, multistart_iou_weight: float,
    multistart_bi_w_t2m: float, multistart_bi_w_m2t: float,
    rollback_if_worse: bool, trim_ratio: float, min_visible_verts: int,
    output_dir: Optional[Path],
):
    """Per-view chamfer for each (obj, view). Front result → ObjectState.
    Returns (per_view_states, diag)."""
    import torch
    try:
        from .pose_quality import lift_pcd
    except ImportError:
        from pose_quality import lift_pcd

    obj_ids = sorted(object_states.keys())
    scene_dir = Path(data_loader.scene_dir)

    views, per_obj_masks = _load_per_view_data(
        scene_dir, mesh_source, pose_source, stage_dir_name,
        input_depth, input_intrinsics, obj_ids, data_loader,
    )
    per_obj_start_rts = _load_per_view_starting_rts(
        scene_dir, mesh_source, obj_ids, object_states,
    )

    print(f"\n  === FDP Initial Alignment (PER-VIEW, METHOD={method.upper()}) ===")
    print(f"  Views: {list(views.keys())}; Objects: {len(obj_ids)}")

    per_view_states: dict = {}
    diag: dict = {}

    for oid in obj_ids:
        obj_state = object_states[oid]
        per_view_states[oid] = {}
        diag[oid] = {'per_view': {}}

        with torch.no_grad():
            canon_v = obj_state.canonical_verts.cpu().numpy().astype(np.float64)
            canon_f = obj_state.canonical_faces.cpu().numpy().astype(np.int64)

        for vname, vdata in views.items():
            view_diag = {}
            R_input_start, t_input_start, s_start = per_obj_start_rts[oid].get(
                vname, per_obj_start_rts[oid]['front'],
            )

            mask = per_obj_masks[oid].get(vname)
            if mask is None or not mask.any():
                view_diag = {'skipped': True, 'reason': 'no_mask'}
                per_view_states[oid][vname] = {
                    'R': R_input_start, 't': t_input_start, 's': s_start,
                }
                diag[oid]['per_view'][vname] = view_diag
                continue

            # Input-space → view-space starting RT
            R_view_start, t_view_start, s_view_start = _input_space_to_view_space(
                R_input_start, t_input_start, s_start, vdata['w2c_cv'],
            )

            # Lift target PCD (OpenCV view space) → flip to P3D view space
            depth_v = vdata['depth']
            K_v = vdata['K']
            H_v, W_v = depth_v.shape[:2]
            target_t, n_valid = lift_pcd(depth_v, mask.astype(np.uint8), K_v, device='cpu')
            target_pcd = target_t.cpu().numpy() * np.array([-1.0, -1.0, 1.0], dtype=np.float64)

            if n_valid < 100:
                view_diag = {'skipped': True, 'reason': 'sparse_target', 'n_valid': int(n_valid)}
                per_view_states[oid][vname] = {
                    'R': R_input_start, 't': t_input_start, 's': s_start,
                }
                diag[oid]['per_view'][vname] = view_diag
                continue

            # Visibility filter in view space (loose=True: include verts off-screen)
            # AND compute initial silhouette IoU vs mask for pre-displacement gating.
            canonical_scaled = canon_v * s_view_start
            pose_init = np.eye(4, dtype=np.float64)
            pose_init[:3, :3] = R_view_start
            pose_init[:3, 3] = t_view_start
            try:
                visible_idx, iou_initial = find_visible_vertices(
                    canonical_verts_scaled=canonical_scaled,
                    faces=canon_f,
                    pose_cv=pose_init,
                    K=K_v, H=H_v, W=W_v,
                    fdp_code_dir=fdp_code_dir,
                    loose=True,
                    target_mask=mask.astype(np.uint8),
                )
            except Exception as e:
                visible_idx = np.array([], dtype=np.int64)
                iou_initial = 0.0

            if visible_idx.size < min_visible_verts:
                view_diag = {
                    'skipped': True, 'reason': 'too_few_visible',
                    'n_visible': int(visible_idx.size),
                    'iou_initial': float(iou_initial),
                }
                per_view_states[oid][vname] = {
                    'R': R_input_start, 't': t_input_start, 's': s_start,
                }
                diag[oid]['per_view'][vname] = view_diag
                continue

            canonical_visible = canon_v[visible_idx]

            # Pre-displace t if initial IoU is too low (mv-sam3d outliers).
            # Multistart afterwards uses displaced t as init_t; shrink_factors only varies scale.
            t_view_start, _displaced, _disp_vec = _maybe_pre_displace(
                canonical_verts_scaled=canonical_scaled,
                visible_idx_loose=visible_idx,
                R_view=R_view_start, t_view=t_view_start,
                target_pcd=target_pcd,
                iou_initial=iou_initial,
                obj_id=oid, view_name=vname,
            )

            other_union = np.zeros((H_v, W_v), dtype=bool)
            for other_oid in obj_ids:
                if other_oid == oid:
                    continue
                m = per_obj_masks[other_oid].get(vname)
                if m is not None:
                    other_union |= (m > 0)

            try:
                if method == 'icp':
                    result = align_translation_scale_icp(
                        canonical_verts_visible=canonical_visible,
                        init_R=R_view_start, init_t=t_view_start, init_s=s_view_start,
                        target_pcd=target_pcd,
                        n_iter=n_iter,
                        target_subsample=target_subsample,
                        scale_reg_alpha=scale_reg_alpha,
                        rollback_if_worse=rollback_if_worse,
                        trim_ratio=trim_ratio,
                    )
                elif method == 'gd_multistart':
                    result = align_translation_scale_gd_multistart(
                        canonical_verts_visible=canonical_visible,
                        init_R=R_view_start, init_t=t_view_start, init_s=s_view_start,
                        target_pcd=target_pcd,
                        shrink_factors=tuple(multistart_factors),
                        n_iter_per_start=n_iter,
                        lr=gd_lr, scale_lr=gd_scale_lr,
                        target_subsample=target_subsample,
                        scale_reg_lambda=scale_reg_lambda,
                        rollback_if_worse=rollback_if_worse,
                        canonical_verts_full=canon_v,
                        canonical_faces=canon_f,
                        K=K_v, H=H_v, W=W_v,
                        input_mask=mask.astype(np.uint8), other_masks_union=other_union,
                        selection=multistart_selection,
                        coverage_metric=multistart_coverage_metric,
                        iou_weight=multistart_iou_weight,
                        bi_w_t2m=multistart_bi_w_t2m, bi_w_m2t=multistart_bi_w_m2t,
                    )
                else:  # gd
                    result = align_translation_scale_gd(
                        canonical_verts_visible=canonical_visible,
                        init_R=R_view_start, init_t=t_view_start, init_s=s_view_start,
                        target_pcd=target_pcd,
                        n_iter=n_iter, lr=gd_lr, scale_lr=gd_scale_lr,
                        target_subsample=target_subsample,
                        scale_reg_lambda=scale_reg_lambda,
                        rollback_if_worse=rollback_if_worse,
                    )
            except Exception as e:
                logging.warning(f"  obj_{oid} view {vname}: alignment failed ({e})")
                per_view_states[oid][vname] = {
                    'R': R_input_start, 't': t_input_start, 's': s_start,
                }
                diag[oid]['per_view'][vname] = {
                    'skipped': True, 'reason': f'align_exception: {e}',
                }
                continue

            t_view_final = np.asarray(result['t'], dtype=np.float64)
            s_view_final = float(result['s'])
            if not (np.all(np.isfinite(t_view_final)) and np.isfinite(s_view_final)):
                per_view_states[oid][vname] = {
                    'R': R_input_start, 't': t_input_start, 's': s_start,
                }
                diag[oid]['per_view'][vname] = {'skipped': True, 'reason': 'nan_in_result'}
                continue

            R_view_final = R_view_start  # fixed in chamfer
            R_input_final, t_input_final, s_input_final = _view_space_to_input_space(
                R_view_final, t_view_final, s_view_final, vdata['w2c_cv'],
            )
            per_view_states[oid][vname] = {
                'R': R_input_final, 't': t_input_final, 's': s_input_final,
            }
            diag[oid]['per_view'][vname] = {
                'skipped': False,
                'init_t_input': t_input_start.tolist(),
                'final_t_input': t_input_final.tolist(),
                'init_s': float(s_start),
                'final_s': float(s_input_final),
                'loss_history': list(result.get('loss_history', [])),
                's_history': list(result.get('s_history', [])),
                'n_visible': int(result.get('n_visible', visible_idx.size)),
                'n_target': int(result.get('n_target', n_valid)),
                'selected_factor': result.get('selected_factor'),
            }

        # Write FRONT-view result back to ObjectState (single-pose contract).
        # The FDP per-view start consumes per_view_states directly.
        front_state = per_view_states[oid].get('front')
        if front_state is not None:
            with torch.no_grad():
                obj_state.translation.data = torch.tensor(
                    front_state['t'].astype(np.float32),
                    dtype=torch.float32, device=obj_state.translation.device,
                )
                new_log_s = math.log(max(front_state['s'], 1e-6))
                obj_state.log_bbox_scale.data.fill_(new_log_s)
                # R is fixed in chamfer — no rotation update.

        f = diag[oid]['per_view'].get('front', {})
        nv_ok = sum(
            1 for k, v in diag[oid]['per_view'].items()
            if k != 'front' and not v.get('skipped')
        )
        nv_total = len(views) - 1
        if not f.get('skipped'):
            print(
                f"    obj_{oid}: front s {f.get('init_s', 0):.3f}→{f.get('final_s', 0):.3f}, "
                f"NV refined {nv_ok}/{nv_total}"
            )
        else:
            print(f"    obj_{oid}: front SKIP ({f.get('reason')}), NV refined {nv_ok}/{nv_total}")

    # Dump per-view diagnostic
    if output_dir is not None:
        out_dir = Path(output_dir) / 'initialization'
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            import json

            def _to_jsonable(o):
                if isinstance(o, np.ndarray):
                    return o.tolist()
                if isinstance(o, (np.float32, np.float64)):
                    return float(o)
                if isinstance(o, (np.int32, np.int64)):
                    return int(o)
                if isinstance(o, dict):
                    return {str(k): _to_jsonable(v) for k, v in o.items()}
                if isinstance(o, (list, tuple)):
                    return [_to_jsonable(x) for x in o]
                return o
            with open(out_dir / 'initial_alignment.json', 'w') as f:
                json.dump(_to_jsonable(diag), f, indent=2)

            # Also dump per_view_states (FDP per-view input)
            pvs_jsonable = {
                str(oid): {
                    vname: {
                        'R': v['R'].tolist(),
                        't': v['t'].tolist(),
                        's': float(v['s']),
                    }
                    for vname, v in vdict.items()
                }
                for oid, vdict in per_view_states.items()
            }
            with open(out_dir / 'per_view_states.json', 'w') as f:
                json.dump(pvs_jsonable, f, indent=2)
        except Exception as e:
            logging.warning(f"[per_view_init] diag dump failed: {e}")

    return per_view_states, diag


# ---------------------------------------------------------------------------
# Pass-orchestrator: iterate over object_states + mutate them
# ---------------------------------------------------------------------------

def run_initial_alignment_pass(
    object_states: dict,
    input_depth: np.ndarray,
    input_intrinsics: np.ndarray,
    data_loader,
    fdp_code_dir: Optional[str] = None,
    method: str = "icp",                  # "icp" / "gd" / "gd_multistart"
    n_iter: int = 50,
    target_subsample: int = 2000,
    scale_reg_alpha: float = 0.3,         # ICP: log-scale convex weight on init
    scale_reg_lambda: float = 1.0,        # GD:  Tikhonov weight on (log s − log s_init)²
    gd_lr: float = 0.01,                  # GD:  Adam lr on translation
    gd_scale_lr: Optional[float] = None,  # GD:  separate Adam lr on log_s (defaults to gd_lr)
    multistart_factors=(1.0, 0.75, 0.5),  # gd_multistart: shrink factors to try
    multistart_selection: str = "combined",   # "recall" / "iou" / "bi_chamfer" / "combined"
    multistart_coverage_metric: str = "recall",  # "recall" or "iou" (for selection / combined)
    multistart_iou_weight: float = 0.5,    # combined: weight on coverage-norm
    multistart_bi_w_t2m: float = 1.0,      # bi-chamfer asymmetric weights
    multistart_bi_w_m2t: float = 0.2,
    rollback_if_worse: bool = True,
    trim_ratio: float = 0.0,              # ICP only: outlier rejection
    min_visible_verts: int = 100,
    output_dir: Optional[Path] = None,
    # per-view init for mv-sam3d meshes
    mesh_source: Optional[str] = None,
    pose_source: Optional[str] = None,
    stage_dir_name: Optional[str] = None,
    per_view_init: Optional[bool] = None,  # None = auto-detect; True/False = force
):
    """Run alignment for every object in `object_states` and mutate them in
    place. Reads each object's `raw_mask.jpg` to lift a target PCD from the
    input depth (mask is for the *target* PCD; mesh PCD uses front-face
    visible verts without mask filtering).

    For mv-sam3d meshes, if `per_view_poses.pkl` is
    present and `mesh_source.startswith('meshes_mv')`, runs per-view chamfer
    alignment instead of input-only. Returns the per_view_states dict; otherwise
    returns the per-obj diagnostic dict.

    Diagnostic JSON dumped to `output_dir/initialization/initial_alignment.json`.
    Per-view path additionally dumps `output_dir/initialization/per_view_states.json`.
    """
    import torch

    # === Per-view branch ===
    if per_view_init is None:
        per_view_init = _detect_per_view_init(data_loader, mesh_source)
    if per_view_init and mesh_source is None:
        logging.warning("[init_align] per_view_init requested but mesh_source is None; "
                        "falling back to single-view alignment")
        per_view_init = False
    if per_view_init:
        _pose_src = pose_source or getattr(data_loader, 'nvs_pose_source', 'pi3')
        _stage_name = stage_dir_name or data_loader.config.get('data', {}).get(
            'stage_dir_name', 'stage2_input',
        )
        per_view_states, _diag = _run_per_view_alignment_pass(
            object_states=object_states,
            input_depth=input_depth,
            input_intrinsics=input_intrinsics,
            data_loader=data_loader,
            mesh_source=mesh_source,
            pose_source=_pose_src,
            stage_dir_name=_stage_name,
            fdp_code_dir=fdp_code_dir,
            method=method, n_iter=n_iter, target_subsample=target_subsample,
            scale_reg_alpha=scale_reg_alpha, scale_reg_lambda=scale_reg_lambda,
            gd_lr=gd_lr, gd_scale_lr=gd_scale_lr,
            multistart_factors=multistart_factors,
            multistart_selection=multistart_selection,
            multistart_coverage_metric=multistart_coverage_metric,
            multistart_iou_weight=multistart_iou_weight,
            multistart_bi_w_t2m=multistart_bi_w_t2m,
            multistart_bi_w_m2t=multistart_bi_w_m2t,
            rollback_if_worse=rollback_if_worse,
            trim_ratio=trim_ratio, min_visible_verts=min_visible_verts,
            output_dir=output_dir,
        )
        return per_view_states

    try:
        from .pose_quality import lift_pcd
    except ImportError:
        from pose_quality import lift_pcd

    try:
        from fdp.fdp_initialization_sel import _collect_raw_masks
    except ImportError:
        from fdp_initialization_sel import _collect_raw_masks

    H_in, W_in = input_depth.shape[:2]
    obj_ids = sorted(object_states.keys())
    raw_masks = _collect_raw_masks(data_loader, obj_ids, (H_in, W_in))

    if method not in ("icp", "gd", "gd_multistart"):
        raise ValueError(f"method must be 'icp' / 'gd' / 'gd_multistart', got {method!r}")

    diag: dict = {}
    if method == "icp":
        print(f"\n  === FDP Initial Alignment (METHOD=ICP, asym chamfer, scale-reg α={scale_reg_alpha}) ===")
    elif method == "gd_multistart":
        print(f"\n  === FDP Initial Alignment (METHOD=GD-multistart, factors={list(multistart_factors)}, "
              f"λ={scale_reg_lambda}, n_iter/start={n_iter}) ===")
    else:
        _slr = gd_scale_lr if gd_scale_lr is not None else gd_lr
        print(f"\n  === FDP Initial Alignment (METHOD=GD, asym chamfer, λ={scale_reg_lambda}, "
              f"lr_t={gd_lr}, lr_s={_slr}) ===")
    print(f"  {len(obj_ids)} objects; input depth {H_in}x{W_in}")
    for oid in obj_ids:
        obj_state = object_states[oid]
        mask = raw_masks.get(oid)
        if mask is None or not mask.any():
            print(f"    obj_{oid}: SKIP — raw_mask missing/empty")
            diag[oid] = {"skipped": True, "reason": "no_mask"}
            continue

        target_t, n_valid = lift_pcd(input_depth, mask, input_intrinsics, device="cpu")
        target_pcd = target_t.cpu().numpy()
        # Frame consistency: lift_pcd returns OpenCV camera space (X-right, Y-down,
        # Z-forward). obj_state.translation and canonical_verts are in P3D world
        # space (X-left, Y-up, Z-forward). Convert target into P3D so chamfer
        # compares like-with-like. Without this, alignment minimizes a chamfer
        # between mismatched frames and pulls meshes to physically wrong places.
        target_pcd = target_pcd * np.array([-1.0, -1.0, 1.0], dtype=np.float64)
        if n_valid < 100:
            print(f"    obj_{oid}: SKIP — only {n_valid} valid input pixels")
            diag[oid] = {"skipped": True, "reason": "sparse_target", "n_valid": n_valid}
            continue

        with torch.no_grad():
            R_init = obj_state.get_rotation_matrix().cpu().numpy().astype(np.float64)
            t_init = obj_state.translation.cpu().numpy().astype(np.float64)
            s_init = float(obj_state.get_scale().cpu().numpy().mean())
            canon_v = obj_state.canonical_verts.cpu().numpy().astype(np.float64)
            canon_f = obj_state.canonical_faces.cpu().numpy().astype(np.int64)

        canonical_scaled = canon_v * s_init
        pose_init = np.eye(4, dtype=np.float64)
        pose_init[:3, :3] = R_init
        pose_init[:3, 3] = t_init
        try:
            visible_idx, iou_initial = find_visible_vertices(
                canonical_verts_scaled=canonical_scaled,
                faces=canon_f,
                pose_cv=pose_init,
                K=input_intrinsics, H=H_in, W=W_in,
                fdp_code_dir=fdp_code_dir,
                loose=True,
                target_mask=mask.astype(np.uint8),
            )
        except Exception as e:
            logging.warning(f"  obj_{oid}: visibility render failed ({e}); skipping")
            visible_idx = np.array([], dtype=np.int64)
            iou_initial = 0.0

        if visible_idx.size == 0:
            print(f"    obj_{oid}: SKIP — no front-facing verts (mesh entirely back-faced or off-screen)")
            diag[oid] = {
                "skipped": True,
                "reason": "no_visible_verts",
                "init_t": t_init.tolist(),
                "init_s": s_init,
            }
            continue
        if visible_idx.size < min_visible_verts:
            print(f"    obj_{oid}: SKIP — only {visible_idx.size} front-facing verts "
                  f"(< min {min_visible_verts}); ICP would be noisy")
            diag[oid] = {
                "skipped": True,
                "reason": "too_few_visible_verts",
                "n_visible": int(visible_idx.size),
                "init_t": t_init.tolist(),
                "init_s": s_init,
            }
            continue

        canonical_visible = canon_v[visible_idx]  # UNSCALED — alignment fits s

        # Pre-displace t if initial silhouette IoU < threshold.
        t_init, _displaced, _ = _maybe_pre_displace(
            canonical_verts_scaled=canonical_scaled,
            visible_idx_loose=visible_idx,
            R_view=R_init, t_view=t_init,
            target_pcd=target_pcd,
            iou_initial=iou_initial,
            obj_id=oid, view_name='input',
        )

        if method == "icp":
            result = align_translation_scale_icp(
                canonical_verts_visible=canonical_visible,
                init_R=R_init, init_t=t_init, init_s=s_init,
                target_pcd=target_pcd,
                n_iter=n_iter,
                target_subsample=target_subsample,
                scale_reg_alpha=scale_reg_alpha,
                rollback_if_worse=rollback_if_worse,
                trim_ratio=trim_ratio,
            )
            result.setdefault("method", "icp")
        elif method == "gd_multistart":
            # Build other-objs mask union for occlusion-aware IoU selection.
            other_union = np.zeros((H_in, W_in), dtype=bool)
            for other_oid in obj_ids:
                if other_oid == oid: continue
                other_m = raw_masks.get(other_oid)
                if other_m is not None:
                    other_union |= (other_m > 0)
            result = align_translation_scale_gd_multistart(
                canonical_verts_visible=canonical_visible,
                init_R=R_init, init_t=t_init, init_s=s_init,
                target_pcd=target_pcd,
                shrink_factors=tuple(multistart_factors),
                n_iter_per_start=n_iter,
                lr=gd_lr,
                scale_lr=gd_scale_lr,
                target_subsample=target_subsample,
                scale_reg_lambda=scale_reg_lambda,
                rollback_if_worse=rollback_if_worse,
                canonical_verts_full=canon_v,
                canonical_faces=canon_f,
                K=input_intrinsics, H=H_in, W=W_in,
                input_mask=mask, other_masks_union=other_union,
                selection=multistart_selection,
                coverage_metric=multistart_coverage_metric,
                iou_weight=multistart_iou_weight,
                bi_w_t2m=multistart_bi_w_t2m,
                bi_w_m2t=multistart_bi_w_m2t,
            )
        else:  # gd
            result = align_translation_scale_gd(
                canonical_verts_visible=canonical_visible,
                init_R=R_init, init_t=t_init, init_s=s_init,
                target_pcd=target_pcd,
                n_iter=n_iter,
                lr=gd_lr,
                scale_lr=gd_scale_lr,
                target_subsample=target_subsample,
                scale_reg_lambda=scale_reg_lambda,
                rollback_if_worse=rollback_if_worse,
            )

        # Guard against NaN/inf in alignment result. If GD diverged or chamfer
        # eval at init was already NaN (possible for small/thin objects whose
        # visibility filter or target lift gives ill-conditioned inputs), do NOT mutate
        # obj_state — fall back to the raw SAM3D R/t/s already loaded into it.
        result_t = np.asarray(result["t"], dtype=np.float64)
        result_s = float(result["s"])
        if not (np.all(np.isfinite(result_t)) and np.isfinite(result_s)):
            print(
                f"    obj_{oid}: NaN/inf in alignment result "
                f"(s={result_s}, t={result_t.tolist()}); "
                f"falling back to raw SAM3D R/t/s (no mutation)"
            )
            diag[oid] = {
                "skipped": True,
                "reason": "nan_in_result",
                "method": result.get("method", method),
                "init_t": t_init.tolist(),
                "init_s": s_init,
                "final_t": result_t.tolist(),
                "final_s": result_s,
                "loss_history": result.get("loss_history"),
                "s_history": result.get("s_history"),
                "n_visible": result.get("n_visible"),
                "n_target": result.get("n_target"),
                "selected_factor": result.get("selected_factor"),
                "candidates": result.get("candidates"),
            }
            # Dump repro data for offline debugging (input arrays + per-candidate diag).
            if output_dir is not None:
                try:
                    import json as _json
                    nan_dir = Path(output_dir) / "initialization" / "nan_dumps" / f"obj_{oid}"
                    nan_dir.mkdir(parents=True, exist_ok=True)
                    np.savez(
                        nan_dir / "inputs.npz",
                        canonical_visible=canonical_visible.astype(np.float64),
                        canon_v=canon_v.astype(np.float64),
                        canon_f=canon_f.astype(np.int64),
                        visible_idx=visible_idx.astype(np.int64),
                        target_pcd=target_pcd.astype(np.float64),
                        R_init=R_init.astype(np.float64),
                        t_init=t_init.astype(np.float64),
                        s_init=np.float64(s_init),
                        K=np.asarray(input_intrinsics, dtype=np.float64),
                        H=np.int64(H_in), W=np.int64(W_in),
                        mask=mask.astype(np.uint8),
                    )
                    with open(nan_dir / "diag.json", "w") as _f:
                        _json.dump({
                            "obj_id": int(oid),
                            "method": result.get("method", method),
                            "result_t": result_t.tolist(),
                            "result_s": result_s,
                            "selected_factor": result.get("selected_factor"),
                            "candidates": result.get("candidates"),
                            "loss_history": result.get("loss_history"),
                            "s_history": result.get("s_history"),
                            "init_t": t_init.tolist(),
                            "init_s": s_init,
                            "n_visible": int(canonical_visible.shape[0]),
                            "n_target": int(target_pcd.shape[0]),
                        }, _f, indent=2, default=lambda x: float(x) if isinstance(x, np.floating) else None)
                    print(f"      [dumped repro inputs to {nan_dir}]")
                except Exception as _e:
                    logging.warning(f"  obj_{oid}: failed to dump NaN repro: {_e}")
            continue

        with torch.no_grad():
            obj_state.translation.data = torch.tensor(
                result_t, dtype=torch.float32,
                device=obj_state.translation.device,
            )
            new_log_s = math.log(max(result_s, 1e-6))
            log_bbox_scale = obj_state.log_bbox_scale.data
            log_bbox_scale.fill_(new_log_s)

        delta_t = result_t - t_init
        ratio_s = result_s / max(s_init, 1e-6)
        loss_first = result["loss_history"][0] if result["loss_history"] else float("nan")
        loss_last = result["loss_history"][-1] if result["loss_history"] else float("nan")
        rb_tag = "  ROLLED-BACK (worsened)" if result.get("rolled_back") else ""
        print(
            f"    obj_{oid}: Δt=({delta_t[0]:+.3f},{delta_t[1]:+.3f},{delta_t[2]:+.3f})m "
            f"s ratio={ratio_s:.3f}  asym-chamfer {loss_first:.4f} → {loss_last:.4f}"
            f"{rb_tag}  "
            f"(visible verts {result['n_visible']}, target pts {result['n_target']})"
        )
        diag[oid] = {
            "skipped": False,
            "method": result.get("method", method),
            "rolled_back": bool(result.get("rolled_back")),
            "init_t": t_init.tolist(),
            "final_t": result_t.tolist(),
            "init_s": s_init,
            "final_s": result_s,
            "loss_history": result["loss_history"],
            "s_history": result["s_history"],
            "n_visible": result["n_visible"],
            "n_target": result["n_target"],
            "scale_reg_alpha": result.get("scale_reg_alpha"),
            "scale_reg_lambda": result.get("scale_reg_lambda"),
            "lr": result.get("lr"),
            "scale_lr": result.get("scale_lr"),
            "iters_run": len(result["loss_history"]) - 1,
            "selected_factor": result.get("selected_factor"),
            "candidates": result.get("candidates"),
        }

    if output_dir is not None:
        try:
            import json
            out_dir = Path(output_dir) / "initialization"
            out_dir.mkdir(parents=True, exist_ok=True)
            with open(out_dir / "initial_alignment.json", "w") as f:
                json.dump({str(k): v for k, v in diag.items()}, f, indent=2)
        except Exception as e:
            logging.warning(f"[initial_alignment] failed to dump diag json: {e}")

    return diag
