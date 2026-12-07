#!/usr/bin/env python3
"""
eval_physics_plausibility.py

Evaluate physical plausibility of 3D object arrangements by:
  A) Running a MuJoCo gravity-settle simulation and measuring displacement
  B) Measuring post-sim support / penetration from MuJoCo contacts
  C) Reporting pre-sim bbox COL/SUP as auxiliary debug-only fields
  D) Measuring input alignment via mask IoU (ABO, also on post-sim poses, with
     free_plus_hanging / free_only filtered variants)

The MuJoCo settle runs simuscene/sim/eval_sim/main.py in a subprocess (a separate,
behaviour-frozen eval simulator). Static PNG visualisations are written only with
``--save-viz``.

Usage:
  # Single scene, physics only
  python eval_physics_plausibility.py \
      --scene-dir /path/to/scene \
      --exp-subdir stage2_input/post_mesh_fitting/try_X \
      --run-physics --skip-iou

  # Batch mode with IoU
  python eval_physics_plausibility.py \
      --parent-dir /path/to/parent \
      --exp-subdir stage2_input/post_mesh_fitting/try_X \
      --run-physics \
      --n-gpu 4 --cur-idx 0

Eval input contract:
  - Physics sim (A) reads dynamic object meshes STRICTLY from
    {scene_dir}/{exp_subdir}/final/{obj_id}/optimized_mesh.glb and the
    sibling optimized_transform.pkl. No other source is consulted for the
    simulated mesh/RT — see _run_physics_for_mode → MUJOCO_MAIN subprocess.
  - Object filtering: {exp_subdir}/final/filter_ids.txt and
    {stage_stem}/gpt_vl_filter_output.json (exclusion lists only).
  - CoACD collider cache lives at {stage_stem}/coacd_cache*/{obj_id}_t*/,
    keyed by face-count hash. Parts stored in canonical space and
    transformed to world via l2c_transform at load time.
  - Metadata-only reads outside final/ (no mesh geometry):
      {stage_stem}/meshes/mesh_mapping.json  (Gemini obj_id detection)
      {stage_stem}/meshes/fixed_on_wall.txt  (wall-hang pins)
      {exp_subdir}/planes/{floor,wall}_*     (scene environment)
  - IoU (C) reads GT masks and input-view intrinsics from
    {stage_stem}/{reference_source}/ but predicted object meshes are still
    loaded from {exp_subdir}/final/.
"""

import argparse
import functools
import json
import os
import pickle
import shutil
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import trimesh

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
EVAL_SIM_DIR = REPO_ROOT / "simuscene" / "sim" / "eval_sim"
MUJOCO_MAIN = EVAL_SIM_DIR / "main.py"


# ---------------------------------------------------------------------------
# Metric descriptions
# ---------------------------------------------------------------------------
# Canonical, verbose explanations of every metric written to eval_result.json.
# Emitted verbatim under `eval_result.json["metric_descriptions"]` and also
# surfaced by downstream collect_* scripts at the bottom of summary tables so
# readers can decode cryptic column names without hunting through code.
#
# Keys are dotted paths into the result dict. Values should state:
#   - what the number means in plain words,
#   - how it's computed (denominator/numerator),
#   - and for thresholded metrics, what threshold drives them (including
#     penetration_epsilon — always also stored as `penetration_epsilon_m` in
#     the metric sub-dict itself so results remain self-describing).
METRIC_DESCRIPTIONS: Dict[str, str] = {
    # --- Object category classification (physics[*].object_categories) ---
    "object_categories.num_objects":
        "Total number of dynamic (non-background) objects in the post-sim result.",
    "object_categories.num_penetrating":
        "Objects with at least one post-sim contact whose penetration depth "
        "exceeds `penetration_epsilon_m` meters. Object-level count (one object "
        "with multiple deep contacts still counts once).",
    "object_categories.num_hanging":
        "Objects flagged as wall-mounted by the VLM (entries in "
        "{stage_stem}/meshes/fixed_on_wall.txt), mapped to sim mesh names via "
        "the folder-index offset (ours: +1, gen3dsr/3dregen: +0). Excludes any "
        "hanging object that also penetrates (priority: penetrating > hanging).",
    "object_categories.num_free":
        "Objects that are NEITHER penetrating NOR hanging — i.e. fully "
        "self-supported under gravity without a pinning constraint. "
        "Higher is better: this is the count of truly free-standing objects.",
    "object_categories.num_free_plus_half_hanging":
        "num_free + 0.5 * num_hanging. Hanging objects are counted as half "
        "because they DO stay in place in the scene, but only because of the "
        "VLM-tagged wall pin — they are not demonstrating self-support.",
    "object_categories.pct_free":
        "num_free / num_objects.",
    "object_categories.pct_free_plus_half_hanging":
        "(num_free + 0.5 * num_hanging) / num_objects.",
    "object_categories.pct_penetrating":
        "num_penetrating / num_objects. Lower is better.",
    "object_categories.pct_hanging":
        "num_hanging / num_objects (informational — depends on the scene).",

    # --- Stabilized-free metric (physics[*].stabilized_free) ---
    "stabilized_free.pct_stabilized_free_primary":
        "Fraction of TOTAL objects (denominator = num_objects, not num_free) "
        "that are free AND whose |final_pos - init_pos| < primary_threshold_m. "
        "Combines penetration-free + self-supporting + small-motion into one "
        "number. Primary threshold defaults to 0.05 m (5 cm).",
    "stabilized_free.pct_stabilized_free_<thr>":
        "Same as pct_stabilized_free_primary but at a specific displacement "
        "threshold <thr>. A threshold sweep lets you check sensitivity.",
    "stabilized_free.num_free":
        "Count of objects that are neither penetrating nor hanging (matches "
        "object_categories.num_free) — provided here to read stabilized_free "
        "independently.",

    # --- Freely interactable metric (physics[*].interactable_free) ---
    "interactable_free.num_interactable_primary":
        "Count of objects that are (1) free = not penetrating AND not "
        "hanging, (2) settled — moved less than primary_threshold_m (default "
        "5cm), AND (3) have at least one post-sim contact with ground or "
        "another object. Excludes sim glitches where an object stops in "
        "midair with zero contacts.",
    "interactable_free.pct_interactable_primary":
        "num_interactable_primary / num_objects. The strictest 'freely "
        "interactable' rate: fraction of objects that end up as valid, "
        "resting, self-supporting scene items.",
    "interactable_free.num_interactable_<thr>":
        "Threshold sweep of num_interactable_primary; settlement bound "
        "changes, free + contact requirements unchanged.",
    "interactable_free.num_free_with_contact":
        "Count of free objects that have any post-sim contact, ignoring "
        "settlement. Useful as a ceiling for num_interactable_<thr>.",
    "interactable_free.interactable_object_names":
        "List of object names that passed the full filter at "
        "primary_threshold_m. Provided for debugging / per-scene audits.",

    # --- Contact metrics (existing, described here for completeness) ---
    "contact_mujoco.penetration_epsilon_m":
        "Penetration threshold (meters). A contact pair is flagged as "
        "'penetrating' iff its penetration depth (from MuJoCo) exceeds this. "
        "Default 0.002 m (2 mm). Controls every penetration-derived metric "
        "(num_penetrating, penetration_rate_mujoco, category_counts, "
        "stabilized_free, filtered ABOs).",
    "contact_mujoco.penetration_rate_mujoco":
        "num_penetrating_objects / num_objects. Lower is better.",
    "contact_mujoco.support_rate_mujoco":
        "Fraction of objects with any contact (ground or object). Higher is "
        "better (as a proxy for 'something holds this up').",

    # --- Displacement metrics (existing) ---
    "displacement.aggregate.pct_stable_5cm":
        "Fraction of objects whose |final_pos - init_pos| < 5 cm. Measures "
        "pre-sim → post-sim COM drift ONLY (not true velocity convergence).",
    "displacement.aggregate.pct_settled_<thr>":
        "Same as pct_stable but at an arbitrary displacement threshold.",

    # --- Input alignment (per-object IoU) ---
    "input_alignment.ABO":
        "Average Best Overlap: mean over each GT mask of its best IoU against "
        "any predicted mask. Denominator is N_gt (all GT objects, always). "
        "Filtering the predicted pool (see *_free_plus_hanging / *_free_only) "
        "makes excluded preds contribute 0, penalizing scenes that rely on "
        "them.",
    "input_alignment.per_object_iou":
        "Dict {gt_obj_id: IoU}. Uses direct ID pairing: GT idx `i` is paired "
        "with the predicted mesh at folder id `i + offset` (offset = 0 for "
        "gen3dsr/3dregen, 1 for ours). A value of 0 here means either miss or "
        "the pred is filtered out.",
    "input_alignment.mean_per_object_iou":
        "Mean of per_object_iou over GT ids. Like ABO but uses FIXED ID "
        "pairing rather than best-match: picks up misplaced/swapped "
        "predictions that ABO would hide.",
    "input_alignment_presim":
        "Mask IoU measured on the RAW predicted meshes ({exp_subdir}/final), "
        "before any sim. Reports pose accuracy from pipeline output alone.",
    "input_alignment_after_sim":
        "Mask IoU measured on POST-SIM settled meshes ({exp_subdir}/<eval_out>"
        "/settled_final). Captures how much the sim perturbed alignment.",
    "input_alignment_after_sim_free_plus_hanging":
        "Post-sim input_alignment restricted to predicted objects that are "
        "NOT penetrating (i.e. free ∪ hanging). Penetrating preds are dropped "
        "from the pred pool before computing ABO/per-object-IoU, so their GT "
        "rows see 0 best-IoU. Measures 'how good is the pose of the objects "
        "that physics deemed acceptable'.",
    "input_alignment_after_sim_free_only":
        "Post-sim input_alignment restricted to predicted objects that are "
        "neither penetrating nor hanging. Most strict filter — measures "
        "fully-free objects only.",
}

# ---------------------------------------------------------------------------
# Import reusable functions from eval_scene_metrics.py
# ---------------------------------------------------------------------------
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO_ROOT))
from eval_scene_metrics import eval_collision, eval_support, load_meshes_from_dir
from simuscene.common.scene_distributor import get_scene_dirs
from simuscene.sim.eval_sim.core.transform_utils import (
    get_world_rotation,
    glb_to_final_transform,
    load_l2c_from_pkl,
    load_transforms,
)


# ---------------------------------------------------------------------------
# IoU metric functions
# ---------------------------------------------------------------------------
from PIL import Image
from scipy.optimize import linear_sum_assignment


def load_binary_mask(path: Path, thr: int = 128) -> np.ndarray:
    return np.array(Image.open(path).convert("L"), dtype=np.uint8) >= thr


def compute_iou_matrix(gt_masks: np.ndarray, pred_masks: np.ndarray) -> np.ndarray:
    N, H, W = gt_masks.shape
    M = pred_masks.shape[0]
    gt_flat = gt_masks.reshape(N, -1).astype(np.int32)
    pr_flat = pred_masks.reshape(M, -1).astype(np.int32)
    gt_area = gt_flat.sum(axis=1).astype(np.int64)
    pr_area = pr_flat.sum(axis=1).astype(np.int64)
    inter = gt_flat @ pr_flat.T
    inter = inter.astype(np.int64)
    union = gt_area[:, None] + pr_area[None, :] - inter
    iou = np.zeros((N, M), dtype=np.float32)
    valid = union > 0
    iou[valid] = (inter[valid] / union[valid]).astype(np.float32)
    return iou


def abo_and_symmetric_covering(iou: np.ndarray, N_gt: int, M_pred: int) -> Dict[str, float]:
    if N_gt == 0 and M_pred == 0:
        return {"ABO": 0.0, "SymmetricCovering": 0.0}
    if M_pred == 0 or iou.size == 0:
        return {"ABO": 0.0, "SymmetricCovering": 0.0}
    abo = float(iou.max(axis=1).mean()) if N_gt > 0 else 0.0
    rev = float(iou.max(axis=0).mean()) if M_pred > 0 else 0.0
    return {"ABO": abo, "SymmetricCovering": 0.5 * (abo + rev)}


def hungarian_prf_at_threshold(
    iou: np.ndarray, t: float, M_pred: int, N_gt: int,
    dummy_cost: float = 1.0001, invalid_cost: float = 1e6,
) -> Dict[str, float]:
    if N_gt == 0 and M_pred == 0:
        return {"threshold": t, "TP": 0., "FP": 0., "FN": 0., "Precision": 0., "Recall": 0., "F1": 0.}
    if M_pred == 0 or iou.size == 0:
        return {"threshold": t, "TP": 0., "FP": float(M_pred), "FN": float(N_gt),
                "Precision": 0., "Recall": 0., "F1": 0.}
    N, M = N_gt, M_pred
    K = max(N, M)
    cost = np.full((K, K), dummy_cost, dtype=np.float64)
    cost[:N, :M] = 1.0 - iou
    cost[:N, :M][iou < t] = invalid_cost
    row_ind, col_ind = linear_sum_assignment(cost)
    tp = sum(1 for r, c in zip(row_ind, col_ind) if r < N and c < M and cost[r, c] < invalid_cost)
    fp, fn = M - tp, N - tp
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"threshold": t, "TP": float(tp), "FP": float(fp), "FN": float(fn),
            "Precision": precision, "Recall": recall, "F1": f1}


# ---------------------------------------------------------------------------
# Mask rendering (PyRender-based, simplified for identity camera in P3D space)
# ---------------------------------------------------------------------------
import pyrender


def _render_depth_only(renderer: pyrender.OffscreenRenderer, scene: pyrender.Scene) -> np.ndarray:
    out = renderer.render(scene, flags=pyrender.RenderFlags.DEPTH_ONLY)
    if isinstance(out, np.ndarray):
        return out.astype(np.float32)
    if isinstance(out, (tuple, list)):
        for x in out:
            if isinstance(x, np.ndarray) and x.ndim == 2 and np.issubdtype(x.dtype, np.floating):
                return x.astype(np.float32)
        if len(out) >= 2 and isinstance(out[1], np.ndarray):
            return out[1].astype(np.float32)
    raise ValueError("Cannot extract depth from render() output")


def render_instance_masks(
    glb_paths: List[str],
    intrinsics_ndc: np.ndarray,
    render_size: int = 2048,
    znear: float = 0.01,
    zfar: float = 50.0,
    depth_eps_abs: float = 1e-3,
    depth_eps_rel: float = 1e-3,
) -> List[np.ndarray]:
    """
    Render per-object binary masks from GLB files using PyRender.

    Meshes are assumed to be in P3D camera space (X-left, Y-up, Z-forward).
    PyRender uses OpenGL convention (X-right, Y-up, Z-backward), so we apply
    a flip transform: negate X and Z.

    Args:
        glb_paths: list of GLB file paths
        intrinsics_ndc: 3x3 NDC intrinsics (fx_ndc, fy_ndc, cx=0.5, cy=0.5)
        render_size: output image size. An int gives a square image;
            pass (H, W) to preserve the source image aspect ratio.

    Returns:
        list of binary mask arrays (H, W), one per object
    """
    H, W = _as_render_hw(render_size)
    fx_ndc = float(intrinsics_ndc[0, 0])
    fy_ndc = float(intrinsics_ndc[1, 1])
    fx_px = fx_ndc * W
    fy_px = fy_ndc * H
    cx_px = float(intrinsics_ndc[0, 2]) * W
    cy_px = float(intrinsics_ndc[1, 2]) * H

    cam = pyrender.IntrinsicsCamera(fx=fx_px, fy=fy_px, cx=cx_px, cy=cy_px, znear=znear, zfar=zfar)

    # P3D -> OpenGL: flip X and Z
    # P3D: X-left, Y-up, Z-forward
    # OpenGL: X-right, Y-up, Z-backward
    p3d_to_gl = np.array([
        [-1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, -1, 0],
        [0, 0, 0, 1],
    ], dtype=np.float32)

    # Camera at origin, looking down -Z in OpenGL (which is +Z in P3D)
    cam_pose = np.eye(4, dtype=np.float32)

    r = pyrender.OffscreenRenderer(viewport_width=W, viewport_height=H)

    # Render all objects together for depth comparison
    scene_all = pyrender.Scene(bg_color=[0, 0, 0, 0], ambient_light=[0, 0, 0, 1.0])
    scene_all.add(cam, pose=cam_pose)
    for p in glb_paths:
        _add_mesh_to_scene_with_transform(scene_all, p, p3d_to_gl)
    depth_all = _render_depth_only(r, scene_all)

    if not np.any(depth_all > 0):
        r.delete()
        return [np.zeros((H, W), dtype=bool) for _ in glb_paths]

    tol = np.maximum(depth_eps_abs, depth_eps_rel * depth_all)
    masks = []

    for glb_path in glb_paths:
        scene_i = pyrender.Scene(bg_color=[0, 0, 0, 0], ambient_light=[0, 0, 0, 1.0])
        scene_i.add(cam, pose=cam_pose)
        _add_mesh_to_scene_with_transform(scene_i, glb_path, p3d_to_gl)
        depth_i = _render_depth_only(r, scene_i)

        valid = (depth_i > 0) & (depth_all > 0)
        if not np.any(valid):
            masks.append(np.zeros((H, W), dtype=bool))
            continue
        vis = valid & (np.abs(depth_i - depth_all) <= tol)
        masks.append(vis)

    r.delete()
    return masks


def _add_mesh_to_scene_with_transform(pr_scene: pyrender.Scene, glb_path: str, world_T: np.ndarray):
    """Add GLB mesh with a world transform applied."""
    flat_mat = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=[0.8, 0.8, 0.8, 1.0], metallicFactor=0.0, roughnessFactor=1.0,
    )
    tm = trimesh.load(glb_path, force="mesh")
    if isinstance(tm, trimesh.Scene):
        tm = trimesh.util.concatenate(list(tm.geometry.values()))
    pr_mesh = pyrender.Mesh.from_trimesh(tm, material=flat_mat, smooth=True)
    pr_scene.add(pr_mesh, pose=world_T)


# ---------------------------------------------------------------------------
# Physics simulation runner
# ---------------------------------------------------------------------------

def run_mujoco_settle(
    scene_dir: Path,
    exp_subdir: str,
    physics_output_subdir: str = "physics_eval_output",
    max_time: float = 5.0,
    pose_record_every: int = 10,
    physics_dt: float = None,
    physics_mode: str = "gravity-alignment",
    force_rerun: bool = False,
    coacd_require_cache: bool = True,
    cache_dir_name: str = "coacd_cache",
    use_wall: bool = False,
    include_gemini_in_simulation: bool = False,
    coacd_threshold: float = 0.05,
    gemini_coacd_threshold: float = None,
    subprocess_timeout: int = 1200,
    no_gemini_classification: bool = False,
    extra_wall_glb: Optional[str] = None,
    no_vlm_physics: bool = False,
    require_vlm_physics: bool = False,
    no_vlm_friction_priority: bool = False,
    no_wall_hang: bool = False,
) -> Optional[Path]:
    """Run MuJoCo gravity-settle as subprocess. Returns path to contact_result.json."""
    output_subdir = f"{exp_subdir}/{physics_output_subdir}"
    result_json = scene_dir / output_subdir / "contact_result.json"

    if result_json.exists() and not force_rerun:
        print(f"  [SKIP] Physics results exist: {result_json}")
        return result_json

    mesh_subdir = f"{exp_subdir}/final"
    plane_subdir = f"{exp_subdir}/planes"

    if not (scene_dir / mesh_subdir).exists():
        print(f"  [SKIP] No meshes: {scene_dir / mesh_subdir}")
        return None
    if not (scene_dir / plane_subdir).exists():
        print(f"  [SKIP] No planes: {scene_dir / plane_subdir}")
        return None

    # Wall support is handled in the main MuJoCo path.
    wall_subdir = None
    if use_wall:
        wall_dir = scene_dir / plane_subdir
        wall_files = list(wall_dir.glob("wall_*.glb")) if wall_dir.exists() else []
        if wall_files:
            wall_subdir = plane_subdir
            print(f"  Using mujoco with {len(wall_files)} wall(s)")

    # EVAL MODE: uses same physics mode system as pipeline
    # - NO --pre-adjust-position (no penetration resolution)
    # - --selective-physics all (all objects dynamic)
    # - NO freeze/rollback/filter (pure gravity settle for evaluation)
    cmd = [
        sys.executable, str(MUJOCO_MAIN),
        "--batch",
        "--parent-dir", str(scene_dir.parent),
        "--pattern", scene_dir.name,
        "--mesh-subdir", mesh_subdir,
        "--mesh-filename", "optimized_mesh.glb",
        "--plane-subdir", plane_subdir,
        "--output-subdir", output_subdir,
        "--physics-mode", physics_mode,
        "--max-time", str(max_time),
        "--selective-physics", "all",
        "--record-poses",
        "--pose-record-every", str(pose_record_every),
        "--coacd-threshold", str(coacd_threshold),
    ]
    if gemini_coacd_threshold is not None:
        cmd.extend(["--gemini-coacd-threshold", str(gemini_coacd_threshold)])
    if include_gemini_in_simulation:
        cmd.append("--include-gemini-in-simulation")
    if physics_dt is not None:
        cmd.extend(["--dt", str(physics_dt)])
    if wall_subdir:
        cmd.extend(["--wall-subdir", wall_subdir])
    if coacd_require_cache:
        cmd.append("--coacd-require-cache")
    if cache_dir_name != "coacd_cache":
        cmd.extend(["--cache-dir-name", cache_dir_name])
    if no_gemini_classification:
        cmd.append("--no-gemini-classification")
    if extra_wall_glb:
        cmd.extend(["--extra-wall-glb", str(extra_wall_glb)])
    if no_wall_hang:
        cmd.append("--no-wall-hang")
    # VLM physics forwarding. Defaults match mujoco/main.py defaults.
    if no_vlm_physics:
        cmd.append("--no-vlm-physics")
    if require_vlm_physics:
        cmd.append("--require-vlm-physics")
    if no_vlm_friction_priority:
        cmd.append("--no-vlm-friction-priority")

    print(f"  Running MuJoCo settle: {scene_dir.name}")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=subprocess_timeout)
        if result.returncode != 0:
            err_msg = f"MuJoCo failed for {scene_dir.name} (rc={result.returncode})"
            if result.stderr:
                err_msg += f"\n  stderr: {result.stderr[-500:]}"
            if result.stdout:
                err_msg += f"\n  stdout (last 500): {result.stdout[-500:]}"
                # save full stdout to a log file for debugging
                log_path = scene_dir / output_subdir / "mujoco_full_stdout.log"
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with open(log_path, "w") as f:
                    f.write(result.stdout)
                err_msg += f"\n  Full stdout saved to: {log_path}"
            raise RuntimeError(err_msg)
        # Show key lines from stdout (skip noise)
        for line in result.stdout.split('\n'):
            if any(kw in line.lower() for kw in ['error', 'skip', 'found', 'scene', 'mesh', 'saved']):
                print(f"    mujoco: {line.strip()}")
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"MuJoCo timed out for {scene_dir.name}")

    if result_json.exists():
        return result_json
    # Try to find the result json (may use scene_id in name)
    output_dir = scene_dir / output_subdir
    for f in output_dir.glob("contact_result.json"):
        return f
    print(f"  [ERROR] contact_result.json not found after sim")
    return None


# ---------------------------------------------------------------------------
# Physics displacement metrics
# ---------------------------------------------------------------------------

def load_floor_plane_p3d(plane_dir: Path) -> Optional[np.ndarray]:
    """Load floor plane normal in P3D space (Y-up). Returns unit gravity direction."""
    plane_path = plane_dir / "floor_plane_params_cv.npy"
    if not plane_path.exists():
        return None
    params_cv = np.load(plane_path)  # [nx, ny, nz, px, py, pz] in CV space
    normal_cv = params_cv[:3]
    # CV -> P3D: negate X and Y
    normal_p3d = normal_cv.copy()
    normal_p3d[0] = -normal_cv[0]
    normal_p3d[1] = -normal_cv[1]
    norm = np.linalg.norm(normal_p3d)
    if norm < 1e-8:
        return np.array([0.0, -1.0, 0.0])  # default: gravity = -Y in P3D
    normal_p3d /= norm
    # normal_p3d points toward ground. Gravity direction = normal_p3d (downward)
    return normal_p3d


def compute_peak_metrics_from_trajectory(
    physics_output_dir: Path,
) -> Dict[str, Dict[str, float]]:
    """Compute peak displacement and rotation from sim_poses.npz trajectory.

    Returns:
        dict of object_name -> {peak_disp, peak_rot_angle, peak_energy}
        Empty dict if no trajectory file found.
    """
    sim_poses_files = list(physics_output_dir.glob("*_sim_poses.npz"))
    if not sim_poses_files:
        return {}

    sim_data = np.load(sim_poses_files[0], allow_pickle=True)
    object_names = list(sim_data["object_names"])
    poses = sim_data["poses"]  # (N_frames, M_objects, 4, 4)
    n_frames = poses.shape[0]

    if n_frames < 2:
        return {}

    result = {}
    for obj_idx, obj_name in enumerate(object_names):
        # Frame 0 = initial state
        T0 = poses[0, obj_idx]  # (4, 4)
        R0 = T0[:3, :3]
        t0 = T0[:3, 3]

        max_disp = 0.0
        max_rot = 0.0

        for frame_idx in range(1, n_frames):
            Ti = poses[frame_idx, obj_idx]
            Ri = Ti[:3, :3]
            ti = Ti[:3, 3]

            # Displacement from initial
            disp = float(np.linalg.norm(ti - t0))

            # Rotation angle from initial: R_rel = Ri @ R0^T
            R_rel = Ri @ R0.T
            # Angle from rotation matrix: trace(R) = 1 + 2*cos(θ)
            trace_val = np.clip((np.trace(R_rel) - 1.0) / 2.0, -1.0, 1.0)
            rot_angle = float(np.degrees(np.arccos(trace_val)))

            max_disp = max(max_disp, disp)
            max_rot = max(max_rot, rot_angle)

        result[obj_name] = {
            "peak_disp": round(max_disp, 6),
            "peak_rot_angle": round(max_rot, 2),
        }

    return result


def compute_displacement_metrics(
    physics_result: dict,
    gravity_dir: Optional[np.ndarray],
    displacement_thresholds: List[float] = [0.005, 0.01, 0.05],
    disp_clip: float = 1.0,
    rot_clip: float = 180.0,
    peak_metrics: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """Extract displacement metrics from contact_result.json.

    Args:
        disp_clip: Max displacement (m) for clipped mean/energy.
            Objects exceeding this are capped to prevent explosion artifacts
            from dominating the aggregate. Raw values still in per_object.
        rot_clip: Max rotation (deg) for clipped mean.
    """

    pose_comp = physics_result.get("pose_comparison", {})
    validity = physics_result.get("validity_filter", {})
    validity_details = validity.get("object_details", {}) if isinstance(validity, dict) else {}

    per_object = {}
    displacements = []
    rotations = []
    disp_gravity_list = []
    disp_lateral_list = []

    for name, pc in pose_comp.items():
        init_pos = np.array(pc.get("initial_position", [0, 0, 0]))
        final_pos = np.array(pc.get("final_position", [0, 0, 0]))
        disp_total = float(pc.get("displacement", np.linalg.norm(final_pos - init_pos)))

        # Rotation from validity filter
        rot_angle = 0.0
        if name in validity_details:
            rot_angle = float(validity_details[name].get("rotation_angle", 0.0))

        # Gravity/lateral decomposition
        disp_vec = final_pos - init_pos
        if gravity_dir is not None and np.linalg.norm(disp_vec) > 1e-8:
            disp_gravity = abs(float(np.dot(disp_vec, gravity_dir)))
            disp_lateral = float(np.sqrt(max(0, disp_total ** 2 - disp_gravity ** 2)))
        else:
            disp_gravity = disp_total
            disp_lateral = 0.0

        disp_c = min(disp_total, disp_clip)
        rot_c = min(rot_angle, rot_clip)
        energy_final = disp_c ** 2 + np.deg2rad(rot_c) ** 2

        obj_data = {
            "disp_total": round(disp_total, 6),
            "disp_gravity": round(disp_gravity, 6),
            "disp_lateral": round(disp_lateral, 6),
            "rot_angle": round(rot_angle, 2),
            "energy_final": round(energy_final, 6),
            "exploded": disp_total > disp_clip,
        }

        # Peak metrics from trajectory
        if peak_metrics and name in peak_metrics:
            pm = peak_metrics[name]
            pd = pm["peak_disp"]
            pr = pm["peak_rot_angle"]
            pd_c = min(pd, disp_clip)
            pr_c = min(pr, rot_clip)
            energy_peak = pd_c ** 2 + np.deg2rad(pr_c) ** 2
            obj_data["peak_disp"] = round(pd, 6)
            obj_data["peak_rot_angle"] = round(pr, 2)
            obj_data["energy_peak"] = round(energy_peak, 6)

        per_object[name] = obj_data
        displacements.append(disp_total)
        rotations.append(rot_angle)
        disp_gravity_list.append(disp_gravity)
        disp_lateral_list.append(disp_lateral)

    n = len(displacements)
    if n == 0:
        return {"per_object": {}, "aggregate": {"num_objects": 0}}

    disps_raw = np.array(displacements)
    rots_raw = np.array(rotations)
    grav_raw = np.array(disp_gravity_list)
    lat_raw = np.array(disp_lateral_list)

    # Clipped versions: cap exploded objects
    disps = np.clip(disps_raw, 0, disp_clip)
    rots = np.clip(rots_raw, 0, rot_clip)
    grav = np.clip(grav_raw, 0, disp_clip)
    lat = np.clip(lat_raw, 0, disp_clip)

    n_exploded = int((disps_raw > disp_clip).sum())

    aggregate = {
        "num_objects": n,
        "num_exploded": n_exploded,
        "disp_clip": disp_clip,
        "rot_clip": rot_clip,
        # Clipped stats (for fair comparison)
        "mean_disp": round(float(disps.mean()), 6),
        "median_disp": round(float(np.median(disps)), 6),
        "max_disp": round(float(disps.max()), 6),
        "mean_disp_gravity": round(float(grav.mean()), 6),
        "mean_disp_lateral": round(float(lat.mean()), 6),
        "mean_rot_angle": round(float(rots.mean()), 2),
        "median_rot_angle": round(float(np.median(rots)), 2),
        "max_rot_angle": round(float(rots.max()), 2),
        # Raw (unclipped) stats for reference
        "raw_mean_disp": round(float(disps_raw.mean()), 6),
        "raw_max_disp": round(float(disps_raw.max()), 6),
        "raw_mean_rot_angle": round(float(rots_raw.mean()), 2),
        # Energy-like metrics (clipped)
        # Translational: E_t ∝ disp^2
        # Rotational: E_r ∝ (rot_rad)^2  (proxy; real KE = 0.5*I*ω^2, I unknown)
        # Combined: E = disp^2 + (rot_rad)^2  (units mixed but both dimensionless after normalization)
        #
        # Normalize rotation to radians so both terms are in comparable scale:
        #   disp in meters (0~1m clipped), rot in radians (0~π clipped)
        "mean_disp_energy": round(float((disps ** 2).mean()), 6),
        "total_disp_energy": round(float((disps ** 2).sum()), 6),
        "mean_rot_energy": round(float((np.deg2rad(rots) ** 2).mean()), 6),
        "total_rot_energy": round(float((np.deg2rad(rots) ** 2).sum()), 6),
        # Combined energy (final): translational + rotational
        "mean_energy_final": round(float((disps ** 2 + np.deg2rad(rots) ** 2).mean()), 6),
        "total_energy_final": round(float((disps ** 2 + np.deg2rad(rots) ** 2).sum()), 6),
        # Raw (unclipped) versions
        "mean_disp_energy_raw": round(float((disps_raw ** 2).mean()), 6),
        "mean_energy_final_raw": round(float((disps_raw ** 2 + np.deg2rad(rots_raw) ** 2).mean()), 6),
    }

    # Peak metrics from trajectory (if available)
    if peak_metrics:
        peak_disps_raw = []
        peak_rots_raw = []
        for name in pose_comp.keys():
            if name in peak_metrics:
                peak_disps_raw.append(peak_metrics[name]["peak_disp"])
                peak_rots_raw.append(peak_metrics[name]["peak_rot_angle"])
        if peak_disps_raw:
            pd_raw = np.array(peak_disps_raw)
            pr_raw = np.array(peak_rots_raw)
            pd = np.clip(pd_raw, 0, disp_clip)
            pr = np.clip(pr_raw, 0, rot_clip)

            aggregate["peak_mean_disp"] = round(float(pd.mean()), 6)
            aggregate["peak_median_disp"] = round(float(np.median(pd)), 6)
            aggregate["peak_mean_rot"] = round(float(pr.mean()), 2)
            aggregate["peak_mean_energy"] = round(float((pd ** 2 + np.deg2rad(pr) ** 2).mean()), 6)
            aggregate["peak_mean_energy_raw"] = round(float((pd_raw ** 2 + np.deg2rad(pr_raw) ** 2).mean()), 6)

    # Settled percentages (use raw values)
    for thr in displacement_thresholds:
        key = f"pct_settled_{thr}".replace(".", "p")
        aggregate[key] = round(float((disps_raw < thr).mean()), 4)

    # Count-based metrics: how many objects moved beyond threshold
    aggregate["num_moved_5cm"] = int((disps_raw >= 0.05).sum())
    aggregate["num_moved_10cm"] = int((disps_raw >= 0.10).sum())
    aggregate["num_moved_50cm"] = int((disps_raw >= 0.50).sum())
    aggregate["pct_stable_5cm"] = round(float((disps_raw < 0.05).mean()), 4)

    aggregate["pct_low_rotation_5deg"] = round(float((rots_raw < 5.0).mean()), 4)

    return {"per_object": per_object, "aggregate": aggregate}


# ---------------------------------------------------------------------------
# Hanging / Free / Penetrating classification
# ---------------------------------------------------------------------------

def _exp_subdir_is_zero_indexed(exp_subdir: str) -> bool:
    """Return True if this experiment's final/ folder names follow GT-idx (0-indexed).

    Our pipeline emits 1-indexed folder names under final/ (folder N ↔ GT idx N-1),
    while external baselines (gen3dsr, 3dregen) keep them 0-indexed. Mirrors the
    gt_exp_idx_offset logic in compute_input_alignment().
    """
    return ("gen3dsr" in exp_subdir) or ("3dregen" in exp_subdir)


def _gt_idx_offset_for_exp(exp_subdir: str) -> int:
    """Offset added to the GT/raw object index when mapping to final/ folder ids.

    - Ours (1-indexed folders): offset = 1  →  GT idx 3 ↔ folder 4 ↔ optimized_mesh4
    - gen3dsr / 3dregen (0-indexed): offset = 0  →  GT idx 3 ↔ folder 3 ↔ optimized_mesh3
    """
    return 0 if _exp_subdir_is_zero_indexed(exp_subdir) else 1


def _load_hanging_object_names(
    scene_dir: Path,
    stage_stem: str,
    exp_subdir: str,
) -> set:
    """Read fixed_on_wall.txt and map GT indices → sim mesh names.

    fixed_on_wall.txt lives at {stage_stem}/meshes/fixed_on_wall.txt. Each line
    is "<gt_idx> [num_pins]". We translate gt_idx to the simulator's mesh name
    (`optimized_mesh{gt_idx + offset}`). The offset follows the same rule as
    compute_input_alignment (1 for ours, 0 for gen3dsr/3dregen).

    These are objects flagged by the VLM as wall-mounted. Even when eval sim
    runs with --no-wall-hang (default, which means no connect constraints),
    this classification is still meaningful: a wall-mounted object sitting in
    midair without support is expected to fall and should NOT be counted as
    "fully free / self-supported".
    """
    wall_file = scene_dir / stage_stem / "meshes" / "fixed_on_wall.txt"
    if not wall_file.exists():
        return set()
    offset = _gt_idx_offset_for_exp(exp_subdir)
    names = set()
    try:
        with open(wall_file) as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                try:
                    gt_idx = int(s.split()[0])
                except (ValueError, IndexError):
                    continue
                names.add(f"optimized_mesh{gt_idx + offset}")
    except Exception as e:
        print(f"  [WARN] failed to read {wall_file}: {e}")
    return names


# ---------------------------------------------------------------------------
# Contact/support metrics
# ---------------------------------------------------------------------------

def compute_contact_metrics(
    physics_result: dict,
    penetration_epsilon: float = 0.002,
) -> Dict[str, Any]:
    """Extract contact metrics from MuJoCo simulation results."""
    contacts = physics_result.get("contacts", {})
    n = len(contacts)
    if n == 0:
        return {
            "num_objects": 0,
            "support_rate_mujoco": 0.0,
            "ground_contact_rate": 0.0,
            "obj_contact_rate": 0.0,
            "penetration_epsilon_m": penetration_epsilon,
            "penetration_metrics_available": False,
            "penetration_rate_mujoco": -1.0,
            "ground_penetration_rate": -1.0,
            "obj_penetration_rate": -1.0,
            "num_penetrating_objects": 0,
            "num_ground_penetrating_objects": 0,
            "num_obj_penetrating_objects": 0,
            "num_penetrating_contacts": 0,
            "max_penetration_depth": 0.0,
            "mean_max_penetration_depth": 0.0,
            "mean_contact_count": 0.0,
        }

    ground_names = {"ground", "floor_plane", "floor", "ground_plane"}
    n_ground = 0
    n_obj = 0
    n_any = 0
    n_pen = 0
    n_ground_pen = 0
    n_obj_pen = 0
    total_contacts = 0
    total_penetrating_contacts = 0
    penetrating_object_depths = []
    penetration_metrics_available = False
    per_object = {}

    for name, cdata in contacts.items():
        contact_objects = cdata.get("contact_objects", [])
        n_contacts = cdata.get("num_contacts", len(contact_objects))
        total_contacts += n_contacts

        raw_pen_depths = cdata.get("penetration_depths")
        if raw_pen_depths is not None:
            penetration_metrics_available = True
            penetration_depths = [float(d) for d in raw_pen_depths]
        else:
            penetration_depths = []

        has_ground = any(co.lower() in ground_names for co in contact_objects)
        has_obj = any(co.lower() not in ground_names for co in contact_objects)
        has_any = len(contact_objects) > 0
        penetrating_indices = [i for i, d in enumerate(penetration_depths) if d > penetration_epsilon]
        has_pen = len(penetrating_indices) > 0
        has_ground_pen = any(
            i < len(contact_objects) and contact_objects[i].lower() in ground_names
            for i in penetrating_indices
        )
        has_obj_pen = any(
            i < len(contact_objects) and contact_objects[i].lower() not in ground_names
            for i in penetrating_indices
        )
        max_pen_depth = max((penetration_depths[i] for i in penetrating_indices), default=0.0)

        if has_ground:
            n_ground += 1
        if has_obj:
            n_obj += 1
        if has_any:
            n_any += 1
        if has_pen:
            n_pen += 1
            penetrating_object_depths.append(max_pen_depth)
        if has_ground_pen:
            n_ground_pen += 1
        if has_obj_pen:
            n_obj_pen += 1
        total_penetrating_contacts += len(penetrating_indices)

        per_object[name] = {
            "has_ground_contact": has_ground,
            "has_object_contact": has_obj,
            "n_contacts": n_contacts,
            "contact_objects": contact_objects,
            "has_penetration": has_pen,
            "has_ground_penetration": has_ground_pen,
            "has_object_penetration": has_obj_pen,
            "n_penetrating_contacts": len(penetrating_indices),
            "max_penetration_depth": round(max_pen_depth, 6),
        }

    result = {
        "num_objects": n,
        "support_rate_mujoco": round(n_any / n, 4),
        "ground_contact_rate": round(n_ground / n, 4),
        "obj_contact_rate": round(n_obj / n, 4),
        "penetration_epsilon_m": penetration_epsilon,
        "penetration_metrics_available": penetration_metrics_available,
        "mean_contact_count": round(total_contacts / n, 2),
        "per_object": per_object,
    }
    if penetration_metrics_available:
        result.update({
            "penetration_rate_mujoco": round(n_pen / n, 4),
            "ground_penetration_rate": round(n_ground_pen / n, 4),
            "obj_penetration_rate": round(n_obj_pen / n, 4),
            "num_penetrating_objects": n_pen,
            "num_ground_penetrating_objects": n_ground_pen,
            "num_obj_penetrating_objects": n_obj_pen,
            "num_penetrating_contacts": total_penetrating_contacts,
            "max_penetration_depth": round(
                max(penetrating_object_depths) if penetrating_object_depths else 0.0, 6
            ),
            "mean_max_penetration_depth": round(
                float(np.mean(penetrating_object_depths)) if penetrating_object_depths else 0.0, 6
            ),
        })
    else:
        result.update({
            "penetration_rate_mujoco": -1.0,
            "ground_penetration_rate": -1.0,
            "obj_penetration_rate": -1.0,
            "num_penetrating_objects": 0,
            "num_ground_penetrating_objects": 0,
            "num_obj_penetrating_objects": 0,
            "num_penetrating_contacts": 0,
            "max_penetration_depth": 0.0,
            "mean_max_penetration_depth": 0.0,
        })
    return result


# ---------------------------------------------------------------------------
# Free / Hanging / Penetrating object classification + stabilized-free metric
# ---------------------------------------------------------------------------

def _collect_object_names(physics_result: dict) -> List[str]:
    """Canonical list of simulated object names — uses `contacts` as the
    source of truth so the count matches `contact_mujoco.num_objects`.

    `pose_comparison` drops static/constrained objects (e.g. wall-hung ones
    pinned via MuJoCo connect constraints) because there is no meaningful
    pre→post pose to compare. Using pose_comparison here would silently
    exclude wall-hung objects from the hanging category, making %Free and
    %Free+½Hanging indistinguishable.
    """
    c = physics_result.get("contacts", {})
    if isinstance(c, dict) and c:
        return list(c.keys())
    pc = physics_result.get("pose_comparison", {})
    return list(pc.keys()) if isinstance(pc, dict) else []


def _collect_penetrating_names(
    physics_result: dict, penetration_epsilon: float
) -> set:
    """Objects whose max post-sim penetration depth exceeds `penetration_epsilon`."""
    pen = set()
    contacts = physics_result.get("contacts", {})
    if not isinstance(contacts, dict):
        return pen
    for name, cdata in contacts.items():
        raw = cdata.get("penetration_depths")
        if raw is None:
            continue
        depths = [float(d) for d in raw]
        if any(d > penetration_epsilon for d in depths):
            pen.add(name)
    return pen


def compute_category_counts(
    physics_result: dict,
    hanging_obj_names: set,
    penetration_epsilon: float = 0.002,
) -> Dict[str, Any]:
    """Classify each post-sim object as penetrating / hanging / free.

    Categories are mutually exclusive with this priority: penetrating > hanging > free.
    Rationale: a wall-hung object that still penetrates another mesh is a failure,
    not a "successfully hanging" object.

    Returns (among others):
      - num_free:   not penetrating AND not hanging
      - num_free_plus_half_hanging: num_free + 0.5 * num_hanging
        (hanging counts as half of a fully-free object: supported, but via a
         VLM-tagged pin rather than on its own.)
    """
    all_names = _collect_object_names(physics_result)
    n = len(all_names)
    if n == 0:
        return {
            "num_objects": 0,
            "num_penetrating": 0,
            "num_hanging": 0,
            "num_free": 0,
            "num_free_plus_half_hanging": 0.0,
            "pct_penetrating": -1.0,
            "pct_hanging": -1.0,
            "pct_free": -1.0,
            "pct_free_plus_half_hanging": -1.0,
            "penetration_epsilon_m": penetration_epsilon,
            "free_object_names": [],
            "hanging_object_names": [],
            "penetrating_object_names": [],
        }

    pen_names = _collect_penetrating_names(physics_result, penetration_epsilon)
    hang_names_in_sim = set(hanging_obj_names) & set(all_names)
    # priority: penetrating > hanging > free
    hang_effective = hang_names_in_sim - pen_names
    free_names = set(all_names) - pen_names - hang_effective

    num_pen = len(pen_names)
    num_hang = len(hang_effective)
    num_free = len(free_names)
    num_free_half = num_free + 0.5 * num_hang

    return {
        "num_objects": n,
        "num_penetrating": num_pen,
        "num_hanging": num_hang,
        "num_free": num_free,
        "num_free_plus_half_hanging": round(num_free_half, 2),
        "pct_penetrating": round(num_pen / n, 4),
        "pct_hanging": round(num_hang / n, 4),
        "pct_free": round(num_free / n, 4),
        "pct_free_plus_half_hanging": round(num_free_half / n, 4),
        "penetration_epsilon_m": penetration_epsilon,
        "free_object_names": sorted(free_names),
        "hanging_object_names": sorted(hang_effective),
        "penetrating_object_names": sorted(pen_names),
    }


def compute_stabilized_metrics(
    physics_result: dict,
    hanging_obj_names: set,
    displacement_thresholds: List[float] = [0.005, 0.01, 0.05],
    primary_threshold: float = 0.05,
    penetration_epsilon: float = 0.002,
) -> Dict[str, Any]:
    """Fraction of TOTAL objects that are both 'free' (not penetrating, not hanging)
    AND settled (|final_pos - init_pos| < thr).

    Denominator is num_objects (total), not num_free — so this metric penalizes
    scenes whose "free" pool is small because many objects penetrated. The
    primary threshold is 5 cm (matches pct_stable_5cm) but we also report the
    full `displacement_thresholds` sweep for ablation.
    """
    all_names = _collect_object_names(physics_result)
    n = len(all_names)
    pose_comp = physics_result.get("pose_comparison", {})

    if n == 0:
        out: Dict[str, Any] = {"num_objects": 0}
        for thr in displacement_thresholds:
            out[f"pct_stabilized_free_{str(thr).replace('.', 'p')}"] = -1.0
            out[f"num_stabilized_free_{str(thr).replace('.', 'p')}"] = 0
        out["primary_threshold_m"] = primary_threshold
        out["pct_stabilized_free_primary"] = -1.0
        out["num_stabilized_free_primary"] = 0
        out["penetration_epsilon_m"] = penetration_epsilon
        return out

    pen_names = _collect_penetrating_names(physics_result, penetration_epsilon)
    hang_names_in_sim = set(hanging_obj_names) & set(all_names)
    free_names = set(all_names) - pen_names - (hang_names_in_sim - pen_names)

    # Per-object displacements.
    # Static/constrained objects (e.g. wall-hung) are absent from
    # pose_comparison because they don't move. Treat them as disp=0 so they
    # count as "settled" if they're in the free pool — though in practice
    # such objects are classified as hanging and excluded from free_names.
    disp_by_name: Dict[str, float] = {name: 0.0 for name in all_names}
    for name, pc in pose_comp.items():
        init_pos = np.array(pc.get("initial_position", [0, 0, 0]))
        final_pos = np.array(pc.get("final_position", [0, 0, 0]))
        disp_by_name[name] = float(pc.get("displacement", np.linalg.norm(final_pos - init_pos)))

    # Also include `primary_threshold` explicitly if not already in the sweep
    all_thrs = list(displacement_thresholds)
    if primary_threshold not in all_thrs:
        all_thrs.append(primary_threshold)

    out: Dict[str, Any] = {
        "num_objects": n,
        "num_free": len(free_names),
        "primary_threshold_m": primary_threshold,
        "penetration_epsilon_m": penetration_epsilon,
    }
    for thr in all_thrs:
        num_stab = sum(
            1 for name in free_names if disp_by_name.get(name, 0.0) < thr
        )
        key = str(thr).replace(".", "p")
        out[f"num_stabilized_free_{key}"] = int(num_stab)
        out[f"pct_stabilized_free_{key}"] = round(num_stab / n, 4)

    pkey = str(primary_threshold).replace(".", "p")
    out["pct_stabilized_free_primary"] = out[f"pct_stabilized_free_{pkey}"]
    out["num_stabilized_free_primary"] = out[f"num_stabilized_free_{pkey}"]
    return out


def compute_interactable_metrics(
    physics_result: dict,
    hanging_obj_names: set,
    displacement_thresholds: List[float] = [0.005, 0.01, 0.05],
    primary_threshold: float = 0.05,
    penetration_epsilon: float = 0.002,
) -> Dict[str, Any]:
    """Count objects that are actually usable as stand-alone scene items.

    `freely_interactable` = `free` ∩ `settled(<thr)` ∩ `has_any_contact` where
      - free = not penetrating AND not hanging
      - settled = |final_pos - init_pos| < thr (default 5 cm)
      - has_any_contact = at least one post-sim contact (ground OR another obj)

    The contact requirement separates *resting on something* from *floating in
    midair*. After a sim blow-up an object can end up free + "settled" (didn't
    move much if it stopped fast) but with zero contacts — those are scene
    glitches, not interactable objects.
    """
    all_names = _collect_object_names(physics_result)
    n = len(all_names)
    pose_comp = physics_result.get("pose_comparison", {})
    contacts = physics_result.get("contacts", {}) or {}

    if n == 0:
        out: Dict[str, Any] = {"num_objects": 0, "num_free": 0}
        for thr in displacement_thresholds:
            key = str(thr).replace(".", "p")
            out[f"num_interactable_{key}"] = 0
            out[f"pct_interactable_{key}"] = -1.0
        out["primary_threshold_m"] = primary_threshold
        out["num_interactable_primary"] = 0
        out["pct_interactable_primary"] = -1.0
        out["penetration_epsilon_m"] = penetration_epsilon
        return out

    pen_names = _collect_penetrating_names(physics_result, penetration_epsilon)
    hang_names_in_sim = set(hanging_obj_names) & set(all_names)
    free_names = set(all_names) - pen_names - (hang_names_in_sim - pen_names)

    disp_by_name: Dict[str, float] = {name: 0.0 for name in all_names}
    for name, pc in pose_comp.items():
        init_pos = np.array(pc.get("initial_position", [0, 0, 0]))
        final_pos = np.array(pc.get("final_position", [0, 0, 0]))
        disp_by_name[name] = float(pc.get("displacement", np.linalg.norm(final_pos - init_pos)))

    def has_any_contact(name: str) -> bool:
        cd = contacts.get(name, {})
        contact_objects = cd.get("contact_objects", []) or []
        n_contacts = cd.get("num_contacts", len(contact_objects))
        return bool(n_contacts) or bool(contact_objects)

    contacted_names = {name for name in all_names if has_any_contact(name)}

    all_thrs = list(displacement_thresholds)
    if primary_threshold not in all_thrs:
        all_thrs.append(primary_threshold)

    out: Dict[str, Any] = {
        "num_objects": n,
        "num_free": len(free_names),
        "num_free_with_contact": len(free_names & contacted_names),
        "primary_threshold_m": primary_threshold,
        "penetration_epsilon_m": penetration_epsilon,
    }
    for thr in all_thrs:
        num_int = sum(
            1 for name in free_names
            if disp_by_name.get(name, 0.0) < thr and name in contacted_names
        )
        key = str(thr).replace(".", "p")
        out[f"num_interactable_{key}"] = int(num_int)
        out[f"pct_interactable_{key}"] = round(num_int / n, 4)

    pkey = str(primary_threshold).replace(".", "p")
    out["num_interactable_primary"] = out[f"num_interactable_{pkey}"]
    out["pct_interactable_primary"] = out[f"pct_interactable_{pkey}"]
    # Names for debugging (listing which objects passed the full filter).
    interactable_names = sorted(
        name for name in free_names
        if disp_by_name.get(name, 0.0) < primary_threshold and name in contacted_names
    )
    out["interactable_object_names"] = interactable_names
    return out


def compute_bbox_col_sup(mesh_dir: Path) -> Dict[str, Any]:
    """Run legacy bbox-based COL/SUP on pre-simulation meshes.

    This is kept only as an auxiliary/debug field. The main SUP metric is
    contact_mujoco.support_rate_mujoco (post-sim).
    """
    # Load meshes from individual object directories
    meshes = {}
    if not mesh_dir.exists():
        return {"collision_rate": -1, "support_rate_bbox": -1}

    for obj_dir in sorted(mesh_dir.iterdir()):
        if not obj_dir.is_dir():
            continue
        glb = obj_dir / "optimized_mesh.glb"
        if not glb.exists():
            continue
        try:
            mesh = trimesh.load(str(glb), force="mesh")
            if isinstance(mesh, trimesh.Scene):
                mesh = trimesh.util.concatenate(list(mesh.geometry.values()))
            meshes[obj_dir.name] = mesh
        except Exception as e:
            print(f"  [WARN] Failed to load {glb}: {e}")

    if len(meshes) == 0:
        return {"collision_rate": -1, "support_rate_bbox": -1}

    result = {"num_objects": len(meshes)}

    try:
        col_result = eval_collision(meshes)
        result["collision_rate"] = col_result["collision_rate"]
        result["num_in_collision"] = col_result["num_in_collision"]
    except Exception as e:
        print(f"  [WARN] eval_collision failed (FCL missing?): {e}")
        result["collision_rate"] = -1

    sup_result = eval_support(meshes)
    result["support_rate_bbox"] = sup_result["support_rate"]
    result["num_supported_bbox"] = sup_result["num_supported"]

    return result


# ---------------------------------------------------------------------------
# Input alignment (mask IoU)
# ---------------------------------------------------------------------------

def _load_intrinsics_from_base(base_dir: Path, obj_ids: List[str]) -> Optional[np.ndarray]:
    import pickle
    if not base_dir.exists():
        return None
    for oid in obj_ids:
        tf_path = base_dir / oid / "transforms.pkl"
        if not tf_path.exists():
            continue
        try:
            tf_data = pickle.load(open(tf_path, "rb"))
            if "intrinsics" in tf_data:
                return np.asarray(tf_data["intrinsics"], dtype=np.float64)
        except Exception:
            continue
    return None


def _nvs_pose_pkl_candidates(scene_dir: Path, stage_stem: str, camera_source: str) -> List[Path]:
    pose_name = f"{camera_source}_poses.pkl"
    return [
        scene_dir / stage_stem / "_nvs_videos" / pose_name,
        scene_dir / "_nvs_videos" / pose_name,
        scene_dir / "stage2_input" / "_nvs_videos" / pose_name,
        scene_dir / "stage2_input_v2" / "_nvs_videos" / pose_name,
    ]


def _load_pi3_input_intrinsics_ndc(
    scene_dir: Path, stage_stem: str, camera_source: str
) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """Load input-view intrinsic from {camera_source}_poses.pkl, normalized to NDC.

    The input camera K is shared across views, so we pick the first view that
    carries `intrinsic_input_orig` + `input_size`.
    Returns (K_ndc, debug). K_ndc is None if the pkl is missing or malformed.
    """
    debug: Dict[str, Any] = {"camera_source": camera_source, "candidates": []}
    for pkl_path in _nvs_pose_pkl_candidates(scene_dir, stage_stem, camera_source):
        debug["candidates"].append(str(pkl_path))
        if not pkl_path.exists():
            continue
        try:
            with open(pkl_path, "rb") as f:
                data = pickle.load(f)
        except Exception as e:
            debug["error"] = f"failed to load {pkl_path}: {e}"
            continue
        views = data.get("views") or {}
        for v_name, vd in views.items():
            K_px = vd.get("intrinsic_input_orig")
            in_size = vd.get("input_size")
            if K_px is None or in_size is None:
                continue
            K_px = np.asarray(K_px, dtype=np.float64)
            W, H = int(in_size[0]), int(in_size[1])
            debug["loaded_from"] = str(pkl_path)
            debug["view"] = v_name
            debug["input_size"] = (W, H)
            return _normalize_pixel_intrinsics(K_px, W, H), debug
        debug["error"] = f"no view in {pkl_path} has intrinsic_input_orig + input_size"
    return None, debug


def _select_eval_intrinsics(
    scene_dir: Path,
    stage_stem: str,
    reference_source: str,
    obj_ids: List[str],
    intrinsics_source: str = "auto",
    camera_source: Optional[str] = None,
) -> tuple[Optional[np.ndarray], Optional[str], Dict[str, Any]]:
    """
    Select intrinsics for mask rendering.

    For meshes_mv* reference sources, the fitter assumed the input camera was
    the Pi3 camera (variant given by `camera_source`, e.g. "pi3_wo_depth_inj").
    The transforms.pkl saved alongside meshes_mv* does NOT carry an "intrinsics"
    key, and the MoGe K in `meshes/`'s transforms.pkl would not match the
    fitter's camera, so the input-view K is read from
    `_nvs_videos/{camera_source}_poses.pkl`.

    For reference_source="meshes" (SV pipeline), `camera_source` is ignored:
    the K stored in meshes/{id}/transforms.pkl is authoritative.

    Returns (K_ndc, source_name, debug_dict).
    """
    candidates: Dict[str, np.ndarray] = {}
    nvs_input_dbg: Dict[str, Any] = {}

    use_nvs_input = (
        reference_source.startswith("meshes_mv")
        and camera_source
        and camera_source != "synthetic"
    )
    if use_nvs_input:
        K_nvs, nvs_input_dbg = _load_pi3_input_intrinsics_ndc(
            scene_dir, stage_stem, camera_source
        )
        if K_nvs is None:
            raise FileNotFoundError(
                f"reference_source={reference_source} requires input intrinsics "
                f"from _nvs_videos/{camera_source}_poses.pkl, but none was found "
                f"or no view carries intrinsic_input_orig+input_size. "
                f"Debug: {nvs_input_dbg}"
            )
        candidates["nvs_input"] = K_nvs

    for src in ("meshes", "meshes_mv", reference_source):
        if src in candidates:
            continue
        base = scene_dir / stage_stem / src
        k = _load_intrinsics_from_base(base, obj_ids)
        if k is not None:
            candidates[src] = k

    if intrinsics_source == "mesh_source":
        intrinsics_source = "reference_source"

    if "nvs_input" in candidates:
        # meshes_mv* path: NVS input K wins over any transforms.pkl-derived K.
        order = ["nvs_input", reference_source, "meshes", "meshes_mv"]
    elif intrinsics_source == "reference_source":
        order = [reference_source, "meshes", "meshes_mv"]
    elif intrinsics_source in ("meshes", "meshes_mv"):
        order = [intrinsics_source, reference_source, "meshes", "meshes_mv"]
    else:
        # auto: prefer requested reference source, then SV meshes, then MV meshes
        order = [reference_source, "meshes", "meshes_mv"]

    selected = None
    selected_name = None
    for name in order:
        if name in candidates:
            selected = candidates[name]
            selected_name = name
            break

    debug: Dict[str, Any] = {
        "requested": intrinsics_source,
        "reference_source": reference_source,
        "camera_source": camera_source,
        "nvs_input": nvs_input_dbg if use_nvs_input else None,
        "available": sorted(candidates.keys()),
    }
    for name, k in candidates.items():
        debug[name] = {
            "fx": float(k[0, 0]),
            "fy": float(k[1, 1]),
            "cx": float(k[0, 2]),
            "cy": float(k[1, 2]),
        }
    if "meshes" in candidates and "meshes_mv" in candidates:
        a, b = candidates["meshes"], candidates["meshes_mv"]
        debug["meshes_vs_meshes_mv_absdiff"] = {
            "fx": float(abs(a[0, 0] - b[0, 0])),
            "fy": float(abs(a[1, 1] - b[1, 1])),
            "cx": float(abs(a[0, 2] - b[0, 2])),
            "cy": float(abs(a[1, 2] - b[1, 2])),
        }
    return selected, selected_name, debug


def _rewrite_settled_object_mesh(
    src_obj_dir: Path,
    dst_obj_dir: Path,
    l2c_final: np.ndarray,
) -> Optional[str]:
    """Materialize one object at its settled pose under an eval-local mesh tree."""
    src_glb = src_obj_dir / "optimized_mesh.glb"
    src_pkl = src_obj_dir / "optimized_transform.pkl"
    if not src_glb.exists():
        return "missing optimized_mesh.glb"
    if not src_pkl.exists():
        return "missing optimized_transform.pkl"

    l2c_initial = load_l2c_from_pkl(src_pkl)
    if l2c_initial is None:
        return "failed to load optimized_transform.pkl"

    mesh = trimesh.load(str(src_glb), force="mesh")
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(list(mesh.geometry.values()))

    verts_old = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces)
    T_rel = glb_to_final_transform(l2c_initial, l2c_final)
    verts_new = (T_rel[:3, :3] @ verts_old.T).T + T_rel[:3, 3]

    dst_obj_dir.mkdir(parents=True, exist_ok=True)
    new_mesh = trimesh.Trimesh(vertices=verts_new, faces=faces, process=False)
    try:
        vc = getattr(mesh.visual, "vertex_colors", None)
        if vc is not None and len(vc) == len(verts_new):
            new_mesh.visual.vertex_colors = vc
    except Exception:
        pass
    new_mesh.export(str(dst_obj_dir / "optimized_mesh.glb"))

    # Carry forward VLM physical_properties.json if present next to source.
    try:
        src_phys = src_obj_dir / "physical_properties.json"
        if src_phys.is_file():
            shutil.copy2(str(src_phys), str(dst_obj_dir / "physical_properties.json"))
    except Exception as e:
        print(f"  [vlm_phys] WARN: failed to copy {src_obj_dir}/physical_properties.json: {e}")

    # Write the settled pkl too — both files must be on disk BEFORE the
    # coacd_world promote below, since _save_world_parts hashes mesh+pkl
    # into meta.json.
    dst_pkl_path = dst_obj_dir / "optimized_transform.pkl"
    try:
        with open(src_pkl, "rb") as f:
            pkl_old = pickle.load(f)
        pkl_new = dict(pkl_old)
        pkl_new["l2c_transform"] = np.asarray(l2c_final, dtype=np.float64)
        pkl_new["rotation"] = get_world_rotation(l2c_final).astype(np.float32)
        pkl_new["translation"] = np.asarray(l2c_final[:3, 3], dtype=np.float32)
        pkl_new["scale_xyz"] = np.linalg.norm(l2c_final[:3, :3], axis=0).astype(np.float32)
        pkl_new["current_bbox_size"] = (verts_new.max(axis=0) - verts_new.min(axis=0)).astype(np.float32)
        with open(dst_pkl_path, "wb") as f:
            pickle.dump(pkl_new, f)
    except Exception as e:
        return f"failed to write settled pkl: {e}"

    # Settle is a rigid world-delta (T_rel) on canonical-preserving geometry,
    # so the src coacd_world parts can be re-baked instead of recomputed.
    promoted = False
    try:
        from simuscene.sim.eval_sim.mesh.decomposer import promote_coacd_world_via_delta
        ok, msg = promote_coacd_world_via_delta(
            src_obj_dir=src_obj_dir,
            dst_obj_dir=dst_obj_dir,
            delta_world=np.asarray(T_rel, dtype=np.float64),
            dst_mesh_path=dst_obj_dir / "optimized_mesh.glb",
            dst_transform_pkl=dst_pkl_path,
        )
        promoted = ok
        if not ok:
            print(f"  [eval-rewrite] coacd_world promote skip ({src_obj_dir.name} → {dst_obj_dir.name}): {msg}")
    except Exception as e:
        print(f"  [eval-rewrite] WARN coacd_world promote failed: {e}")
    if not promoted:
        stale_world = dst_obj_dir / "coacd_world"
        if stale_world.exists():
            shutil.rmtree(stale_world, ignore_errors=True)

    return None


def _materialize_after_sim_mesh_dir(
    scene_dir: Path,
    exp_subdir: str,
    physics_output_dir: Path,
    settled_mesh_dir: Path,
    force_rerun: bool = False,
) -> Optional[Path]:
    """Create an eval-local settled-final mesh tree from eval-sim transforms."""
    src_final = scene_dir / exp_subdir / "final"
    transforms_path = physics_output_dir / f"{scene_dir.name}_transforms.npy"

    if not src_final.exists() or not transforms_path.exists():
        return None
    if settled_mesh_dir.exists():
        if force_rerun:
            shutil.rmtree(settled_mesh_dir)
        else:
            return settled_mesh_dir

    settled_mesh_dir.mkdir(parents=True, exist_ok=True)
    transforms = load_transforms(transforms_path)

    filter_ids = src_final / "filter_ids.txt"
    if filter_ids.exists():
        shutil.copy2(str(filter_ids), str(settled_mesh_dir / "filter_ids.txt"))

    for obj_dir in sorted(src_final.iterdir()):
        if not obj_dir.is_dir():
            continue
        if not (obj_dir / "optimized_mesh.glb").exists():
            continue

        dst_obj_dir = settled_mesh_dir / obj_dir.name
        try:
            obj_name = f"optimized_mesh{int(obj_dir.name)}"
        except ValueError:
            obj_name = f"optimized_mesh{obj_dir.name}"

        if obj_name in transforms:
            err = _rewrite_settled_object_mesh(
                src_obj_dir=obj_dir,
                dst_obj_dir=dst_obj_dir,
                l2c_final=np.asarray(transforms[obj_name], dtype=np.float64),
            )
            if err is not None:
                print(f"  [WARN] settled mesh materialization failed for {obj_dir.name}: {err}")
                shutil.copytree(obj_dir, dst_obj_dir, dirs_exist_ok=True)
        else:
            shutil.copytree(obj_dir, dst_obj_dir, dirs_exist_ok=True)

    return settled_mesh_dir


def _compute_after_sim_input_alignment(
    scene_dir: Path,
    exp_subdir: str,
    physics_output_dir: Path,
    args: argparse.Namespace,
    pred_filter_sets: Optional[Dict[str, set]] = None,
) -> Dict[str, Any]:
    """Measure input alignment on the settled meshes produced by eval-sim.

    Optional `pred_filter_sets` forwards to compute_input_alignment so we can
    compute e.g. free+hanging / free-only ABO variants in a single render pass.
    """
    settled_mesh_dir = physics_output_dir / "settled_final"
    settled_dir = _materialize_after_sim_mesh_dir(
        scene_dir=scene_dir,
        exp_subdir=exp_subdir,
        physics_output_dir=physics_output_dir,
        settled_mesh_dir=settled_mesh_dir,
        force_rerun=args.force_rerun,
    )
    if settled_dir is None:
        return {"error": "missing eval-sim transforms"}
    return compute_input_alignment(
        scene_dir=scene_dir,
        exp_subdir=exp_subdir,
        thresholds=args.iou_thresholds,
        render_size=args.render_size,
        reference_source=args.reference_source,
        stage_stem=args.stage_stem,
        intrinsics_source=args.iou_intrinsics_source,
        camera_source=getattr(args, "camera_source", None),
        mesh_dir=settled_dir,
        pred_filter_sets=pred_filter_sets,
    )


def _alignment_metrics_from_iou(
    iou: np.ndarray,
    gt_obj_ids: List[str],
    pred_obj_ids: List[str],
    thresholds: List[float],
    effective_pred_count: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute ABO/F1/per-object-IoU from an (N_gt × M_pred) IoU matrix.

    Split out so filtered variants can reuse a single render pass. Pred columns
    that should be excluded are expected to be zeroed by the caller before
    invocation — we do not filter here, we only summarize.

    M_pred is derived from `iou.shape[1]` (matrix width is the source of
    truth). `effective_pred_count` is reported alongside as metadata so the
    reader knows how many preds were actually kept after filtering.
    """
    N_gt = len(gt_obj_ids)
    M_pred = int(iou.shape[1]) if iou.size > 0 else 0
    kept = effective_pred_count if effective_pred_count is not None else len(pred_obj_ids)
    if iou.size == 0 or N_gt == 0:
        return {
            "ABO": 0.0, "SymCov": 0.0, "F1_050": 0.0, "F1_mean": 0.0,
            "per_threshold": {}, "per_object_iou": {}, "mean_per_object_iou": 0.0,
            "num_gt": N_gt, "num_pred": M_pred, "num_pred_kept": kept,
        }

    abo_sym = abo_and_symmetric_covering(iou, N_gt, M_pred)

    per_threshold = {}
    f1_values = []
    for t in thresholds:
        prf = hungarian_prf_at_threshold(iou, t, M_pred, N_gt)
        per_threshold[str(t)] = prf
        f1_values.append(prf["F1"])

    # Per-object IoU by FIXED ID pairing: GT gt_obj_ids[i] is paired with the
    # predicted mesh at the same list index (see caller: preds were built from
    # gt_obj_ids → folder id). A zeroed-out column (filtered-out pred) yields 0.
    per_object_iou: Dict[str, float] = {}
    for i, oid in enumerate(gt_obj_ids):
        if i < iou.shape[0] and i < iou.shape[1]:
            per_object_iou[oid] = round(float(iou[i, i]), 4)
    mean_poi = (
        round(float(np.mean(list(per_object_iou.values()))), 4)
        if per_object_iou else 0.0
    )

    return {
        "ABO": round(abo_sym["ABO"], 4),
        "SymCov": round(abo_sym["SymmetricCovering"], 4),
        "F1_050": round(per_threshold.get("0.5", {}).get("F1", 0.0), 4),
        "F1_mean": round(float(np.mean(f1_values)), 4) if f1_values else 0.0,
        "per_threshold": per_threshold,
        "per_object_iou": per_object_iou,
        "mean_per_object_iou": mean_poi,
        "num_gt": N_gt,
        "num_pred": M_pred,
        "num_pred_kept": kept,
    }


def compute_input_alignment(
    scene_dir: Path,
    exp_subdir: str,
    thresholds: List[float] = [0.1, 0.3, 0.5, 0.7, 0.9],
    render_size: int = 2048,
    reference_source: str = "meshes",
    stage_stem: str = "stage2_input",
    intrinsics_source: str = "auto",
    camera_source: Optional[str] = None,
    mesh_dir: Optional[Path] = None,
    pred_filter_sets: Optional[Dict[str, set]] = None,
) -> Dict[str, Any]:
    """Compare rendered mesh masks against input segmentation masks.

    pred_filter_sets: optional dict of {variant_name: set of mesh_name strings
    (e.g. "optimized_mesh4") to INCLUDE}. For each variant, excluded preds have
    their IoU column zeroed before aggregating — ABO denominator stays N_gt so
    excluded preds are penalized like misses. The default/all-preds metrics
    are always computed at the top level; variants land under
    `filtered_variants`.
    """
    mesh_dir = mesh_dir or (scene_dir / exp_subdir / "final")
    gt_mask_base = scene_dir / stage_stem / "meshes"        # hard-code the GT reference source

    if not mesh_dir.exists() or not gt_mask_base.exists():
        return {"error": "missing directories"}

    # Find object IDs (directories in final/)
    obj_ids = sorted(
        [d.name for d in mesh_dir.iterdir() if d.is_dir() and (d / "optimized_mesh.glb").exists()],
        key=lambda x: int(x) if x.isdigit() else x,
    )
    if not obj_ids:
        return {"error": "no objects found"}

    render_hw = _resolve_eval_render_hw(
        scene_dir=scene_dir,
        stage_stem=stage_stem,
        reference_source=reference_source,
        max_side=render_size,
        obj_ids=obj_ids,
    )
    render_h, render_w = render_hw

    # gt always 0-base, final can be 0-base (3d-regen | gen3dsr) or 1-base (ours)
    gt_exp_idx_offset = _gt_idx_offset_for_exp(exp_subdir)

    # Load GT masks. Resize each to render_size immediately — per-object masks
    # within a single scene can have DIFFERENT shapes (e.g. Gemini-adjusted
    # objects' raw_mask.jpg may be at a different resolution than SAM3 masks),
    # which would otherwise crash np.stack below.
    import cv2 as _cv2_early
    gt_masks = []
    gt_obj_ids = []
    for oid in obj_ids:
        mask_path = gt_mask_base / str(int(oid) - gt_exp_idx_offset) / "raw_mask.jpg"
        if not mask_path.exists():
            continue
        m = load_binary_mask(mask_path)
        if m.shape != render_hw:
            m = _cv2_early.resize(
                m.astype(np.uint8),
                (render_w, render_h),
                interpolation=_cv2_early.INTER_NEAREST,
            ) > 0
        gt_masks.append(m)
        gt_obj_ids.append(str(int(oid)-gt_exp_idx_offset))

    if not gt_masks:
        return {"error": "no GT masks found"}

    gt_masks_arr = np.stack(gt_masks, axis=0)

    intrinsics_ndc, intr_src, intr_dbg = _select_eval_intrinsics(
        scene_dir=scene_dir,
        stage_stem=stage_stem,
        reference_source=reference_source,
        obj_ids=gt_obj_ids,
        intrinsics_source=intrinsics_source,
        camera_source=camera_source,
    )
    if intrinsics_ndc is None:
        return {"error": "no intrinsics found in transforms.pkl"}

    # Render predicted masks. `pred_obj_ids` tracks sim mesh names for filters.
    pred_folder_ids = [str(int(oid) + gt_exp_idx_offset) for oid in gt_obj_ids]
    pred_mesh_names = [f"optimized_mesh{fid}" for fid in pred_folder_ids]
    glb_paths = [str(mesh_dir / fid / "optimized_mesh.glb") for fid in pred_folder_ids]
    pred_masks = render_instance_masks(glb_paths, intrinsics_ndc, render_size=render_hw)

    # Resize GT masks if needed
    if gt_masks_arr.shape[1] != render_h or gt_masks_arr.shape[2] != render_w:
        import cv2
        resized = []
        for m in gt_masks_arr:
            r = cv2.resize(m.astype(np.uint8), (render_w, render_h), interpolation=cv2.INTER_NEAREST)
            resized.append(r > 0)
        gt_masks_arr = np.stack(resized, axis=0)

    pred_masks_arr = np.stack(pred_masks, axis=0)

    # Full IoU matrix (all preds); filtered variants are derived by zeroing
    # columns that correspond to excluded pred mesh names.
    iou_full = compute_iou_matrix(gt_masks_arr, pred_masks_arr)

    # All-preds metrics
    base = _alignment_metrics_from_iou(iou_full, gt_obj_ids, pred_mesh_names, thresholds)

    # Filtered variants
    filtered_variants: Dict[str, Any] = {}
    if pred_filter_sets:
        for variant_name, include_names in pred_filter_sets.items():
            include_cols = np.array(
                [name in include_names for name in pred_mesh_names], dtype=bool
            )
            iou_masked = iou_full.copy()
            if iou_masked.shape[1] > 0:
                iou_masked[:, ~include_cols] = 0.0
            kept_preds = [pred_mesh_names[i] for i in range(len(pred_mesh_names)) if include_cols[i]]
            # Keep matrix width = full M so ABO/F1 shape-math stays consistent;
            # zeroed columns act as penalty for excluded preds.
            v = _alignment_metrics_from_iou(
                iou_masked, gt_obj_ids, pred_mesh_names, thresholds,
                effective_pred_count=len(kept_preds),
            )
            v["pred_filter_name"] = variant_name
            v["pred_filter_kept_names"] = kept_preds
            v["pred_filter_dropped_names"] = [
                pred_mesh_names[i] for i in range(len(pred_mesh_names)) if not include_cols[i]
            ]
            filtered_variants[variant_name] = v

    result = dict(base)
    result.update({
        "intrinsics_source": intr_src,
        "intrinsics_debug": intr_dbg,
        "render_hw": [int(render_h), int(render_w)],
        "pred_mesh_names": pred_mesh_names,
        "gt_obj_ids": gt_obj_ids,
    })
    if filtered_variants:
        result["filtered_variants"] = filtered_variants
    return result


# ---------------------------------------------------------------------------
# Visualization: save debug images/video for visual verification
# ---------------------------------------------------------------------------
import cv2

PALETTE = [
    (255, 80, 80), (80, 200, 255), (80, 255, 120), (255, 200, 60),
    (200, 80, 255), (255, 160, 80), (80, 255, 220), (180, 255, 80),
    (255, 80, 200), (80, 120, 255),
]

# Per-object colors for physics visualization (distinct, saturated)
OBJ_COLORS = [
    [0.9, 0.3, 0.3], [0.3, 0.7, 0.9], [0.3, 0.9, 0.4], [0.9, 0.8, 0.2],
    [0.7, 0.3, 0.9], [0.9, 0.6, 0.3], [0.3, 0.9, 0.8], [0.7, 0.9, 0.3],
    [0.9, 0.3, 0.7], [0.3, 0.5, 0.9], [0.6, 0.9, 0.6], [0.9, 0.5, 0.5],
]
BG_MESH_COLOR = [0.65, 0.65, 0.70]
P3D_TO_GL = np.array([[-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], dtype=np.float32)
CV_TO_GL = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], dtype=np.float32)


def _as_render_hw(render_size) -> Tuple[int, int]:
    """Return (H, W) for either legacy square int or explicit (H, W) size."""
    if isinstance(render_size, (tuple, list)):
        if len(render_size) != 2:
            raise ValueError(f"render_size tuple/list must be (H, W), got {render_size}")
        return max(1, int(render_size[0])), max(1, int(render_size[1]))
    return max(1, int(render_size)), max(1, int(render_size))


def _read_image_hw(path: Path) -> Optional[Tuple[int, int]]:
    """Read image dimensions as (H, W) without assuming a specific file type."""
    if not path.exists():
        return None
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None or img.ndim < 2:
        return None
    return int(img.shape[0]), int(img.shape[1])


def _scale_hw_to_max_side(hw: Tuple[int, int], max_side: int) -> Tuple[int, int]:
    """Scale (H, W) so its longest side equals max_side while preserving aspect."""
    H, W = int(hw[0]), int(hw[1])
    if H <= 0 or W <= 0:
        return max(1, int(max_side)), max(1, int(max_side))
    scale = float(max_side) / float(max(H, W))
    return max(1, int(round(H * scale))), max(1, int(round(W * scale)))


def _resolve_reference_hw(
    scene_dir: Path,
    stage_stem: str,
    reference_source: str,
    obj_ids: Optional[List[str]] = None,
) -> Optional[Tuple[int, int]]:
    """Find the original input/mask size that normalized intrinsics refer to."""
    input_hw = _read_image_hw(scene_dir / "images" / "0" / "input.png")
    if input_hw is not None:
        return input_hw

    candidates: List[Path] = []
    for src in (reference_source, "meshes"):
        base = scene_dir / stage_stem / src
        if obj_ids:
            candidates.extend(base / str(oid) / "raw_mask.jpg" for oid in obj_ids)
        if base.exists():
            candidates.extend(sorted(base.glob("*/raw_mask.jpg")))
    for path in candidates:
        hw = _read_image_hw(path)
        if hw is not None:
            return hw
    return None


def _resolve_eval_render_hw(
    scene_dir: Path,
    stage_stem: str,
    reference_source: str,
    max_side: int,
    obj_ids: Optional[List[str]] = None,
) -> Tuple[int, int]:
    """Use --render-size as a max side, preserving the input camera aspect ratio."""
    ref_hw = _resolve_reference_hw(scene_dir, stage_stem, reference_source, obj_ids)
    if ref_hw is None:
        return max(1, int(max_side)), max(1, int(max_side))
    return _scale_hw_to_max_side(ref_hw, max_side)


def _normalize_pixel_intrinsics(K_px: np.ndarray, width: int, height: int) -> np.ndarray:
    """Convert pixel-space intrinsics into the normalized format used by eval rendering."""
    K_ndc = np.asarray(K_px, dtype=np.float64).copy()
    K_ndc[0, :] /= float(width)
    K_ndc[1, :] /= float(height)
    return K_ndc


def _load_render_mesh(glb_path: str):
    """Load a mesh or concatenated scene for visualization."""
    tm = trimesh.load(glb_path, force="mesh")
    if isinstance(tm, trimesh.Scene):
        tm = trimesh.util.concatenate(list(tm.geometry.values()))
    return tm


@functools.lru_cache(maxsize=32)
def _load_static_collision_meshes(mesh_paths_key: Tuple[str, ...]):
    """Load and concatenate static collision meshes stored in CV space."""
    meshes = [_load_render_mesh(mesh_path) for mesh_path in mesh_paths_key]
    if not meshes:
        raise ValueError("No static collision meshes provided")
    if len(meshes) == 1:
        return meshes[0]
    return trimesh.util.concatenate(meshes)


def _add_static_collision_meshes(
    scene: pyrender.Scene,
    static_mesh_paths: Optional[List[str]],
    material_factory,
):
    """Add the exact static collision meshes used during sim to pyrender scene."""
    if not static_mesh_paths:
        return
    mesh_paths = tuple(str(Path(p)) for p in static_mesh_paths if Path(p).exists())
    if not mesh_paths:
        return
    try:
        static_tm = _load_static_collision_meshes(mesh_paths)
    except Exception:
        return
    bg_mat = material_factory(BG_MESH_COLOR, 1.0)
    static_mesh = pyrender.Mesh.from_trimesh(static_tm, material=bg_mat, smooth=True)
    scene.add(static_mesh, pose=CV_TO_GL.copy())


def _find_convex_parts(glb_path: str, threshold: float = 0.05, cache_dir_name: str = "coacd_cache") -> Optional[List[Path]]:
    """Find world-space CoACD convex parts for a mesh.

    Always use coacd_world/ (world-space transformed parts) for visualization.
    coacd_cache/ contains canonical-space parts which are NOT suitable for rendering.

    coacd_world/ is written by the MuJoCo sim using the l2c active at sim time,
    so the visualization reflects that transform.
    """
    mesh_path = Path(glb_path)
    # coacd_world alongside mesh (world-space, ready for rendering)
    coacd_world = mesh_path.parent / "coacd_world"
    if coacd_world.exists():
        parts = sorted(coacd_world.glob("part_*.obj"))
        if parts:
            return parts
    return None


def _render_colored_scene(
    glb_paths: List[str],
    intrinsics_ndc: np.ndarray,
    render_size: int = 1024,
    extra_transforms: Optional[Dict[str, np.ndarray]] = None,
    use_convex: bool = False,
    static_mesh_paths: Optional[List[str]] = None,
) -> np.ndarray:
    """
    Render colored meshes from input camera view. Returns (H, W, 3) uint8 RGB.
    extra_transforms: dict of obj_name -> 4x4 relative transform to apply.
    use_convex: if True, render CoACD convex parts instead of original mesh.
    """
    H, W = _as_render_hw(render_size)
    fx_px = float(intrinsics_ndc[0, 0]) * W
    fy_px = float(intrinsics_ndc[1, 1]) * H
    cx_px = float(intrinsics_ndc[0, 2]) * W
    cy_px = float(intrinsics_ndc[1, 2]) * H

    cam = pyrender.IntrinsicsCamera(fx=fx_px, fy=fy_px, cx=cx_px, cy=cy_px, znear=0.01, zfar=50.0)

    scene = pyrender.Scene(bg_color=[40, 40, 40, 255], ambient_light=[0.3, 0.3, 0.3, 1.0])
    scene.add(cam, pose=np.eye(4, dtype=np.float32))
    # Add directional light
    light = pyrender.DirectionalLight(intensity=3.0)
    scene.add(light, pose=np.eye(4, dtype=np.float32))
    material_factory = lambda rgb, alpha=1.0: pyrender.MetallicRoughnessMaterial(
        baseColorFactor=[rgb[0], rgb[1], rgb[2], alpha],
        metallicFactor=0.1,
        roughnessFactor=0.7,
        alphaMode="BLEND" if alpha < 1.0 else "OPAQUE",
    )
    _add_static_collision_meshes(scene, static_mesh_paths, material_factory)

    for idx, glb_path in enumerate(glb_paths):
        color = OBJ_COLORS[idx % len(OBJ_COLORS)]

        # Apply physics transform if provided
        obj_name = Path(glb_path).parent.name  # e.g., "1" -> "optimized_mesh1"
        pose = P3D_TO_GL.copy()
        if extra_transforms is not None:
            for key_candidate in [f"optimized_mesh{obj_name}", obj_name]:
                if key_candidate in extra_transforms:
                    rel_T = np.array(extra_transforms[key_candidate], dtype=np.float32)
                    pose = P3D_TO_GL @ rel_T
                    break

        if use_convex:
            # Render each convex part with slight color variation
            convex_parts = _find_convex_parts(glb_path)
            if convex_parts:
                for pi, part_path in enumerate(convex_parts):
                    try:
                        part_mesh = trimesh.load(str(part_path), force="mesh")
                    except Exception:
                        continue
                    # Vary color per part for visibility
                    c = [max(0.0, min(1.0, color[j] + ((pi * 17) % 60 - 30) / 255.0)) for j in range(3)]
                    mat = material_factory(c, 1.0)
                    pr_mesh = pyrender.Mesh.from_trimesh(part_mesh, material=mat, smooth=False)
                    scene.add(pr_mesh, pose=pose)
            else:
                # Fallback: no convex parts found, render original with transparency
                try:
                    tm = _load_render_mesh(glb_path)
                except Exception:
                    continue
                mat = material_factory(color, 0.5)
                pr_mesh = pyrender.Mesh.from_trimesh(tm, material=mat, smooth=True)
                scene.add(pr_mesh, pose=pose)
        else:
            mat = material_factory(color, 1.0)
            try:
                tm = _load_render_mesh(glb_path)
            except Exception:
                continue
            pr_mesh = pyrender.Mesh.from_trimesh(tm, material=mat, smooth=True)
            scene.add(pr_mesh, pose=pose)

    r = pyrender.OffscreenRenderer(viewport_width=W, viewport_height=H)
    color_img, _ = r.render(scene)
    r.delete()
    return np.array(color_img, dtype=np.uint8, copy=True)


def save_physics_visualization(
    scene_dir: Path,
    exp_subdir: str,
    physics_result: dict,
    out_dir: Path,
    render_size: int = 1024,
    reference_source: str = "meshes",
    stage_stem: str = "stage2_input",
) -> Optional[Path]:
    """
    Save before/after physics visualization:
    - Left: original mesh arrangement (before physics)
    - Right: after physics transform applied
    - Bottom: per-object displacement bar chart + annotations
    """
    import pickle

    mesh_dir = scene_dir / exp_subdir / "final"
    gt_mask_base = scene_dir / stage_stem / "meshes"  # always use original SV masks as GT

    if not mesh_dir.exists():
        return None

    # Collect GLB paths
    obj_dirs = sorted(
        [d for d in mesh_dir.iterdir() if d.is_dir() and (d / "optimized_mesh.glb").exists()],
        key=lambda d: int(d.name) if d.name.isdigit() else d.name,
    )
    if not obj_dirs:
        return None
    glb_paths = [str(d / "optimized_mesh.glb") for d in obj_dirs]
    render_hw = _resolve_eval_render_hw(
        scene_dir=scene_dir,
        stage_stem=stage_stem,
        reference_source=reference_source,
        max_side=render_size,
        obj_ids=[d.name for d in obj_dirs],
    )
    render_h, render_w = render_hw

    # Load intrinsics
    intrinsics_ndc = None
    for oid in [d.name for d in obj_dirs]:
        for base in [gt_mask_base, mesh_dir]:
            tf_path = base / oid / "transforms.pkl"
            if tf_path.exists():
                tf_data = pickle.load(open(tf_path, "rb"))
                if "intrinsics" in tf_data:
                    intrinsics_ndc = tf_data["intrinsics"]
                    break
        if intrinsics_ndc is not None:
            break

    # Fallback: meshes_mv may lack intrinsics, try meshes/
    if intrinsics_ndc is None and reference_source != "meshes":
        fallback_base = scene_dir / stage_stem / "meshes"
        if fallback_base.exists():
            for sub in sorted(fallback_base.iterdir()):
                tf_path = sub / "transforms.pkl"
                if tf_path.exists():
                    tf_data = pickle.load(open(tf_path, "rb"))
                    if "intrinsics" in tf_data:
                        intrinsics_ndc = tf_data["intrinsics"]
                        break

    if intrinsics_ndc is None:
        print("  [WARN] No intrinsics found for physics viz")
        return None

    # Get transforms from physics result
    transforms = physics_result.get("transforms", {})

    # Render before/after with original mesh
    before_img = _render_colored_scene(glb_paths, intrinsics_ndc, render_size=render_hw)
    after_img = _render_colored_scene(glb_paths, intrinsics_ndc, render_size=render_hw,
                                       extra_transforms=transforms)
    # Render before/after with convex decomposition
    before_convex = _render_colored_scene(glb_paths, intrinsics_ndc, render_size=render_hw,
                                           use_convex=True)
    after_convex = _render_colored_scene(glb_paths, intrinsics_ndc, render_size=render_hw,
                                          extra_transforms=transforms, use_convex=True)

    # Load input image for reference
    input_img_path = scene_dir / "images" / "0" / "input.png"
    if input_img_path.exists():
        input_img = cv2.imread(str(input_img_path))
        input_img = cv2.resize(input_img, (render_w, render_h))
        input_img = cv2.cvtColor(input_img, cv2.COLOR_BGR2RGB)
    else:
        input_img = np.zeros((render_h, render_w, 3), dtype=np.uint8) + 40

    # Create info panel with displacement per object
    info_img = np.zeros((render_h, render_w, 3), dtype=np.uint8) + 30
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_ref = min(render_h, render_w)
    fs = text_ref / 1024 * 0.55
    th = max(1, int(text_ref / 1024 * 1.5))

    def put(img, text, pos, color=(200, 200, 200)):
        cv2.putText(img, text, pos, font, fs, (0, 0, 0), th + 2, cv2.LINE_AA)
        cv2.putText(img, text, pos, font, fs, color, th, cv2.LINE_AA)

    put(info_img, f"Scene: {scene_dir.name}", (10, 30))
    put(info_img, f"Exp: {exp_subdir.split('/')[-1]}", (10, 60))
    y = 100

    # Per-object displacement info
    pose_comp = physics_result.get("pose_comparison", {})
    contacts = physics_result.get("contacts", {})
    ground_names = {"ground", "floor_plane", "floor", "ground_plane"}

    # Sort by displacement (descending)
    items = sorted(pose_comp.items(), key=lambda x: x[1].get("displacement", 0), reverse=True)
    max_disp = max((v.get("displacement", 0) for _, v in items), default=1.0) or 1.0

    for name, pc in items:
        disp = pc.get("displacement", 0)
        rot = pc.get("rotation_deg", 0)
        # Contact info
        co = contacts.get(name, {}).get("contact_objects", [])
        has_ground = any(c.lower() in ground_names for c in co)
        contact_str = "GND" if has_ground else ("OBJ" if co else "FLOAT")

        # Color bar
        bar_w = int((disp / max_disp) * max(1, render_w - 200))
        bar_color = (80, 200, 80) if disp < 0.01 else (200, 200, 80) if disp < 0.05 else (200, 80, 80)
        cv2.rectangle(info_img, (150, y - 12), (150 + bar_w, y + 4), bar_color, -1)

        put(info_img, f"{name[-1:]:>2}:", (10, y), (180, 180, 180))
        put(info_img, f"{disp:.3f}m  {rot:.1f}deg  [{contact_str}]", (155 + bar_w + 5, y),
            (180, 220, 255))
        y += int(28 * text_ref / 1024)
        if y > render_h - 30:
            break

    # Add labels
    def put_label(img, text):
        cv2.putText(img, text, (10, 25), font, fs * 1.2, (0, 0, 0), th + 2, cv2.LINE_AA)
        cv2.putText(img, text, (10, 25), font, fs * 1.2, (255, 255, 255), th, cv2.LINE_AA)

    put_label(input_img, "Input Image")
    put_label(before_img, "Before (Mesh)")
    put_label(before_convex, "Before (Convex)")
    put_label(after_img, "After (Mesh)")
    put_label(after_convex, "After (Convex)")
    put_label(info_img, "Per-Object Displacement")

    # Compose 2x3 grid: [Input | Before Mesh | Before Convex]
    #                    [After Mesh | After Convex | Info]
    top = np.concatenate([input_img, before_img, before_convex], axis=1)
    bottom = np.concatenate([after_img, after_convex, info_img], axis=1)
    final = np.concatenate([top, bottom], axis=0)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "physics_visualization.png"
    cv2.imwrite(str(out_path), cv2.cvtColor(final, cv2.COLOR_RGB2BGR))
    print(f"  Physics viz saved: {out_path}")
    return out_path


def _composite_masks(masks: np.ndarray, H: int, W: int) -> np.ndarray:
    """Composite K boolean masks into colored RGB (H, W, 3)."""
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    for i, m in enumerate(masks):
        color = PALETTE[i % len(PALETTE)]
        for c in range(3):
            canvas[m, c] = color[c]
    return canvas


def save_visualization(
    scene_dir: Path,
    exp_subdir: str,
    out_dir: Path,
    render_size: int = 1024,
    reference_source: str = "meshes",
    stage_stem: str = "stage2_input",
    intrinsics_source: str = "auto",
    camera_source: Optional[str] = None,
) -> Optional[Path]:
    """
    Save a visualization image showing GT masks vs rendered masks side-by-side,
    plus per-object IoU annotations. Returns path to saved image/video.
    """
    import pickle

    mesh_dir = scene_dir / exp_subdir / "final"
    gt_mask_base = scene_dir / stage_stem / "meshes"  # always use original SV masks as GT
    input_img_path = scene_dir / "images" / "0" / "input.png"

    if not mesh_dir.exists() or not gt_mask_base.exists():
        return None

    obj_ids = sorted(
        [d.name for d in mesh_dir.iterdir() if d.is_dir() and (d / "optimized_mesh.glb").exists()],
        key=lambda x: int(x) if x.isdigit() else x,
    )

    # Load GT masks and pred masks using the same folder-index convention as
    # compute_input_alignment(): GT masks are 0-indexed, while our final/ dirs
    # are usually 1-indexed and external baselines can be 0-indexed.
    gt_exp_idx_offset = _gt_idx_offset_for_exp(exp_subdir)
    gt_masks = []
    gt_obj_ids = []
    pred_folder_ids = []
    for oid in obj_ids:
        gt_oid = str(int(oid) - gt_exp_idx_offset)
        mask_path = gt_mask_base / gt_oid / "raw_mask.jpg"
        if not mask_path.exists():
            continue
        m = load_binary_mask(mask_path)
        gt_masks.append(m)
        gt_obj_ids.append(gt_oid)
        pred_folder_ids.append(oid)

    if not gt_masks:
        return None

    render_hw = _resolve_eval_render_hw(
        scene_dir=scene_dir,
        stage_stem=stage_stem,
        reference_source=reference_source,
        max_side=render_size,
        obj_ids=gt_obj_ids,
    )
    render_h, render_w = render_hw

    gt_masks = [
        cv2.resize(m.astype(np.uint8), (render_w, render_h), interpolation=cv2.INTER_NEAREST) > 0
        for m in gt_masks
    ]
    gt_masks_arr = np.stack(gt_masks, axis=0)

    intrinsics_ndc, intr_src, intr_dbg = _select_eval_intrinsics(
        scene_dir=scene_dir,
        stage_stem=stage_stem,
        reference_source=reference_source,
        obj_ids=gt_obj_ids,
        intrinsics_source=intrinsics_source,
        camera_source=camera_source,
    )
    if intrinsics_ndc is None:
        return None

    glb_paths = [str(mesh_dir / oid / "optimized_mesh.glb") for oid in pred_folder_ids]
    pred_masks = render_instance_masks(glb_paths, intrinsics_ndc, render_size=render_hw)
    pred_masks_arr = np.stack(pred_masks, axis=0)

    # Compute per-object IoU
    iou = compute_iou_matrix(gt_masks_arr, pred_masks_arr)

    # Create composites
    gt_composite = _composite_masks(gt_masks_arr, render_h, render_w)
    pred_composite = _composite_masks(pred_masks_arr, render_h, render_w)

    # Load input image if available
    if input_img_path.exists():
        input_img = cv2.imread(str(input_img_path))
        input_img = cv2.resize(input_img, (render_w, render_h))
        input_img = cv2.cvtColor(input_img, cv2.COLOR_BGR2RGB)
    else:
        input_img = np.zeros((render_h, render_w, 3), dtype=np.uint8)

    # Overlay masks on input image (semi-transparent)
    gt_overlay = input_img.copy()
    pred_overlay = input_img.copy()
    alpha = 0.5
    gt_mask_any = gt_masks_arr.any(axis=0)
    pred_mask_any = pred_masks_arr.any(axis=0)
    gt_overlay[gt_mask_any] = (alpha * gt_composite[gt_mask_any] + (1 - alpha) * gt_overlay[gt_mask_any]).astype(np.uint8)
    pred_overlay[pred_mask_any] = (alpha * pred_composite[pred_mask_any] + (1 - alpha) * pred_overlay[pred_mask_any]).astype(np.uint8)

    # Save GT vs render side-by-side
    concat = np.concatenate([gt_overlay, pred_overlay], axis=1)
    put_header = concat.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_ref = min(render_h, render_w)
    fs = text_ref / 1024 * 0.65
    th = max(1, int(text_ref / 1024 * 2))
    cv2.putText(put_header, "GT masks", (10, 28), font, fs, (255, 255, 255), th, cv2.LINE_AA)
    cv2.putText(put_header, "Rendered masks", (render_w + 10, 28), font, fs, (255, 255, 255), th, cv2.LINE_AA)
    cv2.putText(put_header, f"intrinsics: {intr_src}", (10, render_h - 14), font, fs * 0.8, (200, 230, 255), th, cv2.LINE_AA)
    concat_path = out_dir / "abo_gt_render_concat.png"
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(concat_path), cv2.cvtColor(put_header, cv2.COLOR_RGB2BGR))

    # Create difference map using best-match IoU assignment
    # For each GT mask, find the best-matching pred mask
    diff_img = np.zeros((render_h, render_w, 3), dtype=np.uint8)
    gt_all = gt_masks_arr.any(axis=0)
    pred_all = pred_masks_arr.any(axis=0)
    both_any = gt_all & pred_all
    gt_only_any = gt_all & ~pred_all
    pred_only_any = pred_all & ~gt_all
    diff_img[both_any] = [0, 200, 0]       # green = overlap
    diff_img[gt_only_any] = [200, 0, 0]    # red = GT only
    diff_img[pred_only_any] = [0, 0, 200]  # blue = pred only

    # Add text annotations
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = text_ref / 1024 * 0.7
    thickness = max(1, int(text_ref / 1024 * 2))

    def put_text(img, text, pos, color=(255, 255, 255)):
        cv2.putText(img, text, pos, font, font_scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
        cv2.putText(img, text, pos, font, font_scale, color, thickness, cv2.LINE_AA)

    put_text(gt_overlay, "GT Masks (input)", (10, 30))
    put_text(pred_overlay, "Pred Masks (rendered)", (10, 30))
    put_text(diff_img, "Diff (G=overlap R=GT B=pred)", (10, 30))

    # Per-object best-match IoU text on diff image
    for i, oid in enumerate(gt_obj_ids):
        best_iou = float(iou[i].max()) if i < iou.shape[0] and iou.shape[1] > 0 else 0.0
        ys, xs = np.where(gt_masks_arr[i])
        if len(ys) > 0:
            cy, cx = int(ys.mean()), int(xs.mean())
            color = PALETTE[i % len(PALETTE)]
            put_text(diff_img, f"#{oid} IoU={best_iou:.2f}", (cx - 40, cy), color)

    # Compose final: 2x2 grid
    top = np.concatenate([gt_overlay, pred_overlay], axis=1)
    # For bottom-right, add displacement info if available
    info_img = np.zeros((render_h, render_w, 3), dtype=np.uint8) + 30
    put_text(info_img, f"Scene: {scene_dir.name}", (10, 40), (200, 200, 200))
    put_text(info_img, f"Exp: {exp_subdir.split('/')[-1]}", (10, 80), (200, 200, 200))

    # Load displacement data if available
    eval_json = out_dir / "eval_result.json"
    if eval_json.exists():
        with open(eval_json) as f:
            eval_data = json.load(f)
        d = eval_data.get("displacement", {}).get("aggregate", {})
        c = eval_data.get("contact_mujoco", {})
        ia = eval_data.get("input_alignment", {})
        y = 130
        metrics_text = [
            f"#Objects: {d.get('num_objects', '?')}",
            f"Mean Disp: {d.get('mean_disp', -1):.4f} m",
            f"Median Disp: {d.get('median_disp', -1):.4f} m",
            f"Max Disp: {d.get('max_disp', -1):.4f} m",
            f"Mean Rot: {d.get('mean_rot_angle', -1):.1f} deg",
            f"% Settled <1cm: {d.get('pct_settled_0p01', -1):.1%}",
            f"% Settled <5cm: {d.get('pct_settled_0p05', -1):.1%}",
            f"",
            f"Support (MuJoCo): {c.get('support_rate_mujoco', -1):.1%}",
            f"Penetration Rate: {c.get('penetration_rate_mujoco', -1):.1%}",
            f"Max Pen Depth: {c.get('max_penetration_depth', 0.0):.4f} m",
            f"Ground Contact: {c.get('ground_contact_rate', -1):.1%}",
            f"",
            f"ABO: {ia.get('ABO', -1):.3f}",
            f"SymCov: {ia.get('SymCov', -1):.3f}",
            f"F1@0.5: {ia.get('F1_050', -1):.3f}",
            f"intrinsics src: {ia.get('intrinsics_source', intr_src)}",
        ]
        for txt in metrics_text:
            put_text(info_img, txt, (10, y), (180, 220, 255))
            y += int(35 * text_ref / 1024)

    bottom = np.concatenate([diff_img, info_img], axis=1)
    final = np.concatenate([top, bottom], axis=0)

    # Save
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "eval_visualization.png"
    cv2.imwrite(str(out_path), cv2.cvtColor(final, cv2.COLOR_RGB2BGR))
    print(f"  Visualization saved: {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Main per-scene evaluation
# ---------------------------------------------------------------------------

EVAL_PHYSICS_MODES = ["gravity-alignment", "default"]
PHYSICS_MODE_SHORT = {"gravity-alignment": "GA", "default": "DF"}


def _run_physics_for_mode(
    scene_dir: Path,
    exp_subdir: str,
    mode: str,
    args: argparse.Namespace,
    coacd_require_cache: bool = True,
) -> Dict[str, Any]:
    """Run physics sim + compute metrics for a single physics mode."""
    physics_output_subdir = f"physics_eval_output_{PHYSICS_MODE_SHORT[mode]}"
    physics_json = None

    if args.run_physics:
        reference_source = getattr(args, 'reference_source', 'meshes')
        # Cache dir: explicit > auto-derived from reference_source
        cache_dir_name = getattr(args, 'cache_dir_name', None)
        if cache_dir_name is None:
            cache_dir_name = "coacd_cache_mv" if "meshes_mv" in reference_source else "coacd_cache"
        requested_eval_dt = getattr(args, "eval_dt", None)
        # Default timestep 1/120 s for evaluation (1/480 is slower); overridable by flag.
        eval_dt = requested_eval_dt
        if eval_dt is None and mode == "gravity-alignment":
            eval_dt = 1.0 / 120.0
        mode_default_dt = 1.0 / 120.0 if mode == "default" else 1.0 / 480.0
        resolved_dt = eval_dt if eval_dt is not None else mode_default_dt
        est_steps = int(float(args.max_time) / float(resolved_dt))
        print(
            f"  Eval sim cfg [{PHYSICS_MODE_SHORT[mode]}]: "
            f"dt={resolved_dt:.6f}s, max_time={float(args.max_time):.2f}s "
            f"(~{est_steps} steps), pose_every={args.pose_record_every}"
        )
        # Resolve per-scene absolute path for --extra-wall-glb from the
        # pipeline-level relative spec.
        extra_wall_glb_abs = None
        extra_wall_rel = getattr(args, 'extra_wall_glb_relative', None)
        if extra_wall_rel:
            candidate = scene_dir / extra_wall_rel
            if candidate.is_file():
                extra_wall_glb_abs = str(candidate)
            else:
                print(f"  [WARN] extra_wall_glb_relative={extra_wall_rel} "
                      f"resolves to {candidate} but file does not exist. "
                      f"Skipping extra wall mesh for this scene.")

        physics_json = run_mujoco_settle(
            scene_dir, exp_subdir,
            physics_output_subdir=physics_output_subdir,
            max_time=args.max_time,
            pose_record_every=args.pose_record_every,
            physics_dt=eval_dt,
            physics_mode=mode,
            force_rerun=args.force_rerun,
            coacd_require_cache=coacd_require_cache,
            cache_dir_name=cache_dir_name,
            use_wall=getattr(args, 'use_wall', False),
            include_gemini_in_simulation=getattr(args, 'include_gemini_in_simulation', False),
            coacd_threshold=getattr(args, 'coacd_threshold', 0.05),
            gemini_coacd_threshold=getattr(args, 'gemini_coacd_threshold', None),
            subprocess_timeout=getattr(args, 'mujoco_timeout', 1200),
            no_gemini_classification=getattr(args, 'no_gemini_classification', False),
            extra_wall_glb=extra_wall_glb_abs,
            no_vlm_physics=getattr(args, 'no_vlm_physics', False),
            require_vlm_physics=getattr(args, 'require_vlm_physics', False),
            no_vlm_friction_priority=getattr(args, 'no_vlm_friction_priority', False),
            no_wall_hang=getattr(args, 'no_wall_hang', False),
        )
    else:
        candidate = scene_dir / exp_subdir / physics_output_subdir / "contact_result.json"
        if candidate.exists():
            physics_json = candidate

    if physics_json is not None and physics_json.exists():
        with open(physics_json) as f:
            physics_result = json.load(f)

        plane_dir = scene_dir / exp_subdir / "planes"
        gravity_dir = load_floor_plane_p3d(plane_dir)
        peak_metrics = compute_peak_metrics_from_trajectory(physics_json.parent)

        disp_metrics = compute_displacement_metrics(
            physics_result, gravity_dir, args.displacement_thresholds,
            disp_clip=args.disp_clip, rot_clip=args.rot_clip,
            peak_metrics=peak_metrics,
        )
        contact_metrics = compute_contact_metrics(
            physics_result,
            penetration_epsilon=args.penetration_epsilon,
        )
        hanging_obj_names = _load_hanging_object_names(
            scene_dir, args.stage_stem, exp_subdir,
        )
        category_counts = compute_category_counts(
            physics_result, hanging_obj_names,
            penetration_epsilon=args.penetration_epsilon,
        )
        stabilized_free = compute_stabilized_metrics(
            physics_result, hanging_obj_names,
            displacement_thresholds=args.displacement_thresholds,
            primary_threshold=0.05,
            penetration_epsilon=args.penetration_epsilon,
        )
        interactable_free = compute_interactable_metrics(
            physics_result, hanging_obj_names,
            displacement_thresholds=args.displacement_thresholds,
            primary_threshold=0.05,
            penetration_epsilon=args.penetration_epsilon,
        )
        return {
            "displacement": disp_metrics,
            "contact_mujoco": contact_metrics,
            "object_categories": category_counts,
            "stabilized_free": stabilized_free,
            "interactable_free": interactable_free,
            "_hanging_obj_names": sorted(hanging_obj_names),
            "_physics_json": physics_json,
            "_physics_result": physics_result,
        }
    else:
        return {
            "displacement": {"aggregate": {"num_objects": 0}},
            "contact_mujoco": {"num_objects": 0},
            "object_categories": {"num_objects": 0},
            "stabilized_free": {"num_objects": 0},
            "interactable_free": {"num_objects": 0},
        }


def evaluate_scene(
    scene_dir: Path,
    exp_subdir: str,
    args: argparse.Namespace,
    coacd_require_cache: bool = True,
) -> Dict[str, Any]:
    """Run full evaluation for one scene."""
    scene_name = scene_dir.name
    result: Dict[str, Any] = {"scene": scene_name, "exp_subdir": exp_subdir}
    print(
        f"  Eval inputs: pred_mesh_root={exp_subdir}/final, "
        f"reference_source={args.reference_source}"
    )

    # --- A. Physics displacement ---
    # If --physics-mode is specified, run only that mode; otherwise run both
    modes_to_run = [args.physics_mode] if getattr(args, 'physics_mode', None) else EVAL_PHYSICS_MODES
    result["physics"] = {}
    primary_physics_json = None
    primary_physics_result = None
    presim_iou_metrics: Dict[str, Any] | None = None

    if not args.skip_iou:
        presim_iou_metrics = compute_input_alignment(
            scene_dir,
            exp_subdir,
            thresholds=args.iou_thresholds,
            render_size=args.render_size,
            reference_source=args.reference_source,
            stage_stem=args.stage_stem,
            intrinsics_source=args.iou_intrinsics_source,
            camera_source=getattr(args, "camera_source", None),
        )
        intr_dbg = presim_iou_metrics.get("intrinsics_debug", {}) if isinstance(presim_iou_metrics, dict) else {}
        diff = intr_dbg.get("meshes_vs_meshes_mv_absdiff", {}) if isinstance(intr_dbg, dict) else {}
        if diff and any(float(diff.get(k, 0.0)) > 0.02 for k in ("fx", "fy", "cx", "cy")):
            print(
                "  [WARN] Intrinsics mismatch (meshes vs meshes_mv): "
                f"fx={diff.get('fx', 0):.4f}, fy={diff.get('fy', 0):.4f}, "
                f"cx={diff.get('cx', 0):.4f}, cy={diff.get('cy', 0):.4f}"
            )
    else:
        presim_iou_metrics = {"skipped": True}

    for mode in modes_to_run:
        tag = PHYSICS_MODE_SHORT[mode]
        print(f"  Physics mode: {mode} ({tag})")
        mode_result = _run_physics_for_mode(
            scene_dir, exp_subdir, mode, args, coacd_require_cache
        )
        mode_entry = {
            "displacement": mode_result["displacement"],
            "contact_mujoco": mode_result["contact_mujoco"],
            "object_categories": mode_result.get("object_categories", {}),
            "stabilized_free": mode_result.get("stabilized_free", {}),
            "interactable_free": mode_result.get("interactable_free", {}),
        }
        if not args.skip_iou:
            mode_entry["input_alignment_presim"] = presim_iou_metrics
            physics_json = mode_result.get("_physics_json")
            if physics_json is not None:
                # Build pred filter variants from post-sim category names.
                cats = mode_result.get("object_categories", {}) or {}
                free_names = set(cats.get("free_object_names", []) or [])
                hang_names = set(cats.get("hanging_object_names", []) or [])
                filter_sets: Dict[str, set] = {
                    "free_plus_hanging": free_names | hang_names,
                    "free_only": free_names,
                }
                mode_entry["input_alignment_after_sim"] = _compute_after_sim_input_alignment(
                    scene_dir=scene_dir,
                    exp_subdir=exp_subdir,
                    physics_output_dir=physics_json.parent,
                    args=args,
                    pred_filter_sets=filter_sets,
                )
            else:
                mode_entry["input_alignment_after_sim"] = {"error": "missing physics results"}
        else:
            mode_entry["input_alignment_presim"] = {"skipped": True}
            mode_entry["input_alignment_after_sim"] = {"skipped": True}
        result["physics"][mode] = mode_entry
        # Primary mode (first = gravity-alignment) for visualization and top-level keys
        if primary_physics_json is None and "_physics_json" in mode_result:
            primary_physics_json = mode_result["_physics_json"]
            primary_physics_result = mode_result["_physics_result"]

    if not args.run_physics and not result["physics"]:
        print(f"  [WARN] No eval physics results. Use --run-physics to run clean sim.")

    # Top-level keys mirror the primary mode (gravity-alignment)
    primary_mode = modes_to_run[0]
    result["displacement"] = result["physics"][primary_mode]["displacement"]
    result["contact_mujoco"] = result["physics"][primary_mode]["contact_mujoco"]
    result["object_categories"] = result["physics"][primary_mode].get("object_categories", {})
    result["stabilized_free"] = result["physics"][primary_mode].get("stabilized_free", {})
    result["interactable_free"] = result["physics"][primary_mode].get("interactable_free", {})
    result["input_alignment_presim"] = result["physics"][primary_mode]["input_alignment_presim"]
    result["input_alignment"] = result["physics"][primary_mode]["input_alignment_after_sim"]

    # Self-describing metadata: penetration threshold + metric descriptions go
    # into the JSON so downstream summary tables can surface them without
    # hard-coding knowledge of which eval script produced them.
    result["eval_config"] = {
        "penetration_epsilon_m": float(args.penetration_epsilon),
        "displacement_thresholds_m": [float(t) for t in args.displacement_thresholds],
        "stabilized_free_primary_threshold_m": 0.05,
        "disp_clip_m": float(args.disp_clip),
        "rot_clip_deg": float(args.rot_clip),
        "iou_thresholds": [float(t) for t in args.iou_thresholds],
        "reference_source": args.reference_source,
        "stage_stem": args.stage_stem,
        "iou_intrinsics_source": args.iou_intrinsics_source,
    }
    result["metric_descriptions"] = dict(METRIC_DESCRIPTIONS)

    # # --- A-bis. Scale normalization ---
    # # Scene scale = diagonal of the union bbox over all finalized FG meshes.
    # # Optional: normalize displacement/energy metrics by scene scale (disabled).
    # scene_diag_m = _compute_scene_diagonal(scene_dir / exp_subdir / "final")
    # result["scene_diag_m"] = scene_diag_m
    # for mode_key in list(result["physics"].keys()):
    #     mode_agg = result["physics"][mode_key].get("displacement", {}).get("aggregate")
    #     if isinstance(mode_agg, dict):
    #         _inject_normalized_metrics(mode_agg, scene_diag_m)
    # top_agg = result["displacement"].get("aggregate") if isinstance(result.get("displacement"), dict) else None
    # if isinstance(top_agg, dict):
    #     _inject_normalized_metrics(top_agg, scene_diag_m)

    # --- B. Bbox COL/SUP on pre-sim meshes (aux/debug only) ---
    mesh_dir = scene_dir / exp_subdir / "final"
    bbox_metrics = compute_bbox_col_sup(mesh_dir)
    result["col_sup_bbox"] = bbox_metrics

    # --- C. Save visualization ---
    out_dir = scene_dir / exp_subdir / args.output_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "eval_result.json", "w") as f:
        json.dump(result, f, indent=2)

    viz_size = min(args.render_size, 1024)

    # Physics before/after visualization + simulation video (primary mode only).
    # Visualisations are optional (--save-viz) and never affect the metrics.
    if primary_physics_json is not None and args.save_viz:
        phys_viz = save_physics_visualization(
            scene_dir, exp_subdir, primary_physics_result, out_dir,
            render_size=viz_size,
            reference_source=args.reference_source,
            stage_stem=args.stage_stem,
        )
        if phys_viz:
            result["physics_viz_path"] = str(phys_viz)


    # Mask IoU visualization
    if not args.skip_iou and args.save_viz:
        viz_path = save_visualization(
            scene_dir, exp_subdir, out_dir,
            render_size=viz_size,
            reference_source=args.reference_source,
            stage_stem=args.stage_stem,
            intrinsics_source=args.iou_intrinsics_source,
            camera_source=getattr(args, "camera_source", None),
        )
        if viz_path:
            result["iou_viz_path"] = str(viz_path)

    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Physics plausibility evaluation")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--scene-dir", type=Path, help="Single scene directory")
    g.add_argument("--parent-dir", type=Path, help="Parent directory (batch mode)")

    p.add_argument("--exp-subdir", type=str, required=True,
                    help="Evaluated experiment subdir under each scene. Predicted meshes are read from "
                         "{exp_subdir}/final, e.g. stage2_input/post_mesh_fitting/try_X")
    p.add_argument("--run-physics", action="store_true", help="Run MuJoCo settle simulation")
    p.add_argument("--skip-iou", action="store_true", help="Skip mask IoU computation")
    p.add_argument("--force-rerun", action="store_true", help="Force rerun even if results exist")
    p.add_argument("--max-time", type=float, default=5.0, help="MuJoCo max simulation time")
    p.add_argument("--pose-record-every", type=int, default=10,
                    help="Record one pose every N simulation steps (default: 10)")
    p.add_argument("--eval-dt", type=float, default=None,
                    help="Override eval simulation timestep (seconds). "
                         "If unset, GA uses 1/120 for speed and DF uses its default (1/120).")
    p.add_argument("--mujoco-timeout", type=int, default=1200,
                    help="Subprocess timeout (sec) for each MuJoCo run (default: 1200 = 20 min)")
    p.add_argument("--physics-mode", default=None,
                    choices=["default", "gravity-alignment"],
                    help="Run only this physics mode (default: run both GA + DF)")
    p.add_argument("--render-size", type=int, default=2048, help="Mask render resolution")
    p.add_argument("--displacement-thresholds", type=float, nargs="+", default=[0.005, 0.01, 0.05])
    p.add_argument("--disp-clip", type=float, default=1.0,
                    help="Clip displacement to this max (m) for aggregate stats. Objects beyond are 'exploded'.")
    p.add_argument("--rot-clip", type=float, default=180.0,
                    help="Clip rotation to this max (deg) for aggregate stats.")
    p.add_argument("--penetration-epsilon", type=float, default=0.002,
                    help="Minimum penetration depth (m) counted as true post-sim penetration "
                         "(default: 0.002 = 2mm).")
    p.add_argument("--iou-thresholds", type=float, nargs="+", default=[0.1, 0.3, 0.5, 0.7, 0.9])
    p.add_argument("--n-gpu", type=int, default=1, help="Number of workers")
    p.add_argument("--cur-idx", type=int, default=0, help="Current worker index")
    p.add_argument("--output-tag", type=str, default="physics_eval", help="Output subdirectory name")
    p.add_argument("--fail-fast", action="store_true",
                    help="Stop immediately when any scene evaluation fails")
    p.add_argument("--log-file", type=str, default=None,
                    help="Save CLI output to this text file (in addition to stdout)")
    p.add_argument("--max-eval-workers", type=int, default=4,
                    help="Max parallel workers for scene evaluation (default: 4)")
    p.add_argument("--reference-source", type=str, default=None,
                    help="Reference source directory under stage2_input/ used for IoU masks, "
                         "input-view intrinsics, and raw baseline materialization (default: meshes)")
    p.add_argument("--mesh-source", type=str, default=None,
                    help="Alias of --reference-source")
    p.add_argument("--stage-stem", type=str, default="stage2_input",
                    help="Stage directory name under each scene (default: stage2_input)")
    p.add_argument("--camera-source", type=str, default="pi3",
                    help="NVS pose pickle stem (e.g. 'pi3', 'pi3_wo_depth_inj', 'pi3_refined'). "
                         "Drives two things: "
                         "(1) sim-video NVS side cameras (loaded from "
                         "_nvs_videos/{camera_source}_poses.pkl); "
                         "(2) input-view intrinsics for IoU/mask rendering when "
                         "--reference-source is meshes_mv* (the fitter assumed this Pi3 K). "
                         "For --reference-source=meshes (SV pipeline) the input K comes from "
                         "meshes/{id}/transforms.pkl and this flag is ignored for input K. "
                         "Use 'synthetic' to fabricate side/top cameras from scene center; "
                         "incompatible with meshes_mv* reference sources.")
    p.add_argument("--use-wall", action="store_true",
                    help="Enable wall collision meshes (if wall_*.glb exist in planes/)")
    p.add_argument("--extra-wall-glb-relative", type=str, default=None,
                    help="Relative path (from each scene_dir) to an extra static-collision "
                         "mesh loaded alongside wall_*.glb. e.g. a pre-baked background mesh "
                         "'<exp_subdir>/ground_aligned_p3d.glb'. The per-scene absolute path "
                         "is resolved here and forwarded to MuJoCo main.py via --extra-wall-glb.")
    p.add_argument("--coacd-threshold", type=float, default=0.05,
                    help="Decomposition threshold for cache lookup (100000 for VHACD)")
    p.add_argument("--gemini-coacd-threshold", type=float, default=None,
                    help="Decomposition threshold for Gemini objects")
    p.add_argument("--include-gemini-in-simulation", action="store_true",
                    help="Allow Gemini (adjusted) objects to stay dynamic during MuJoCo evaluation runs")
    p.add_argument("--cache-dir-name", type=str, default=None,
                    help="Cache directory name (auto-derived from reference-source family if not set, "
                         "e.g. vhacd_cache_mv)")
    p.add_argument("--no-gemini-classification", action="store_true",
                    help="Force the Gemini-adjusted set to be empty for both CoACD precompute "
                         "lookup and runtime threshold/static decisions. Use it for meshes that have no "
                         "empty-image objects.")
    # VLM physical properties forwarding (see mujoco/mesh/mjcf_builder.py)
    p.add_argument("--no-vlm-physics", action="store_true",
                    help="Kill switch: forward --no-vlm-physics to the MuJoCo settle subprocess.")
    p.add_argument("--require-vlm-physics", action="store_true",
                    help="Hard-fail if any final/{id}/physical_properties.json missing.")
    p.add_argument("--no-vlm-friction-priority", action="store_true",
                    help="Disable priority=1 on VLM-friction geoms (pair-max fallback).")
    p.add_argument("--no-wall-hang", action="store_true",
                    help="Disable wall-hang connect constraints during physics settle even when "
                         "fixed_on_wall.txt is present. Forwards --no-wall-hang to MuJoCo. "
                         "Use to ablate the wall-hang mechanism's contribution to plausibility.")
    p.add_argument("--save-viz", action="store_true",
                    help="Also write eval_visualization.png / physics viz / simulation_video.mp4 "
                         "(off by default; metrics are identical either way).")
    p.add_argument("--iou-intrinsics-source", type=str, default="auto",
                    choices=["auto", "reference_source", "mesh_source", "meshes", "meshes_mv"],
                    help="Intrinsics source for mask-IoU/ABO rendering")

    args = p.parse_args()
    args.reference_source_alias_used = args.reference_source is None and args.mesh_source is not None
    args.reference_source_overrode_legacy = (
        args.reference_source is not None and
        args.mesh_source is not None and
        args.reference_source != args.mesh_source
    )
    legacy_mesh_source = args.mesh_source
    args.reference_source = args.reference_source or legacy_mesh_source or "meshes"
    args.mesh_source = args.reference_source  # --mesh-source is an alias of --reference-source
    if args.iou_intrinsics_source == "mesh_source":
        args.iou_intrinsics_source = "reference_source"
    if args.pose_record_every < 1:
        p.error("--pose-record-every must be >= 1")
    if args.eval_dt is not None and args.eval_dt <= 0:
        p.error("--eval-dt must be > 0")
    return args


def collect_scenes(args) -> List[Path]:
    """Collect scene directories with GPU striding."""
    if args.scene_dir:
        return [args.scene_dir]

    scenes = get_scene_dirs(args.parent_dir, args.n_gpu, args.cur_idx)
    # Filter out hidden directories (prefixed with .)
    scenes = [s for s in scenes if not s.name.startswith(".")]
    return scenes


def _extract_input_alignment_metrics(
    r: Dict[str, Any],
    physics_mode: Optional[str] = None,
    prefer_after_sim: bool = True,
) -> Dict[str, Any]:
    """Read per-mode input-alignment metrics with backward-compatible fallbacks."""
    fallback_keys = ["input_alignment"] if prefer_after_sim else ["input_alignment_presim", "input_alignment"]

    if physics_mode and "physics" in r and physics_mode in r["physics"]:
        pm = r["physics"][physics_mode]
        primary_key = "input_alignment_after_sim" if prefer_after_sim else "input_alignment_presim"
        ia = pm.get(primary_key)
        if isinstance(ia, dict) and ia:
            return ia

    for key in fallback_keys:
        ia = r.get(key)
        if isinstance(ia, dict) and ia:
            return ia
    return {}


def _extract_summary_row(r: Dict, physics_mode: Optional[str] = None) -> Dict:
    """Extract key metrics from a result dict.

    If physics_mode is given, reads from r["physics"][mode]; otherwise
    falls back to top-level r["displacement"]/r["contact_mujoco"] (backward compat).
    """
    if physics_mode and "physics" in r and physics_mode in r["physics"]:
        pm = r["physics"][physics_mode]
        d = pm.get("displacement", {}).get("aggregate", {})
        c = pm.get("contact_mujoco", {})
    else:
        d = r.get("displacement", {}).get("aggregate", {})
        c = r.get("contact_mujoco", {})
    ia = _extract_input_alignment_metrics(r, physics_mode=physics_mode, prefer_after_sim=True)
    return {
        "n": d.get("num_objects", 0),
        "n_exp": d.get("num_exploded", 0),
        "md": d.get("mean_disp", -1),
        "e_fin": d.get("mean_energy_final", -1),
        "e_pk": d.get("peak_mean_energy", -1),
        "mr": d.get("mean_rot_angle", -1),
        "n5cm": d.get("num_moved_5cm", 0),
        "n50cm": d.get("num_moved_50cm", 0),
        "pstb": d.get("pct_stable_5cm", -1),
        "sup": c.get("support_rate_mujoco", -1),
        "pen": c.get("penetration_rate_mujoco", -1),
        "abo": ia.get("ABO", -1),
        "f1": ia.get("F1_050", -1),
    }


def _format_row(s: Dict, cols: list) -> str:
    """Format one data row from extracted summary."""
    vals = []
    for name, key, cw, fmt in cols:
        v = s[key]
        if isinstance(v, int):
            vals.append(f"{v:>{cw}}")
        elif fmt.endswith("%"):
            vals.append(f"{v:>{cw}{fmt}}" if v >= 0 else f"{'N/A':>{cw}}")
        else:
            vals.append(f"{v:>{cw}{fmt}}" if v >= 0 else f"{'N/A':>{cw}}")
    return " ".join(vals)


def _format_delta_row(s: Dict, bl: Dict, cols: list) -> str:
    """Format delta row (cur - baseline)."""
    deltas = []
    for name, key, cw, fmt in cols:
        cv, bv = s[key], bl[key]
        if isinstance(cv, int):
            if bv >= 0 and cv >= 0:
                deltas.append(f"{cv - bv:>+{cw}d}")
            else:
                deltas.append(f"{'':>{cw}}")
        elif fmt.endswith("%"):
            if bv >= 0 and cv >= 0:
                deltas.append(f"{cv - bv:>+{cw}.1%}")
            else:
                deltas.append(f"{'':>{cw}}")
        else:
            if bv >= 0 and cv >= 0:
                deltas.append(f"{cv - bv:>+{cw}{fmt}}")
            else:
                deltas.append(f"{'':>{cw}}")
    return " ".join(deltas)


def print_summary_table(all_results: List[Dict], baseline_results: Optional[Dict[str, Dict]] = None):
    """Print summary table with both physics modes. If baseline provided, show deltas."""
    has_bl = baseline_results is not None and len(baseline_results) > 0

    # Detect physics modes in results
    physics_modes = []
    for r in all_results:
        if "physics" in r:
            physics_modes = list(r["physics"].keys())
            break
    if not physics_modes:
        physics_modes = [None]  # no per-mode data

    # Column definitions: (header, key, width, fmt)
    cols = [
        ("MeanD",   "md",    7, ".3f"),
        ("E_fin",   "e_fin", 7, ".3f"),
        ("E_peak",  "e_pk",  7, ".3f"),
        ("MeanRot", "mr",    7, ".1f"),
        ("#>5cm",   "n5cm",  5, "d"),
        ("#>50cm",  "n50cm", 6, "d"),
        ("%Stb5cm", "pstb",  7, ".1%"),
        ("SUP",     "sup",   5, ".1%"),
        ("PEN",     "pen",   5, ".1%"),
    ]

    mode_col = len(physics_modes) > 1
    # Build header
    hdr = f"{'Scene':<12} "
    if mode_col:
        hdr += f"{'Mode':<4} "
    hdr += f"{'#Obj':>4} {'#Exp':>4} "
    hdr += " ".join(f"{name:>{w}}" for name, _, w, _ in cols)
    w = len(hdr) + 5
    print("\n" + "=" * w)
    print(hdr)
    print("-" * w)

    # Aggregate accumulators per mode
    agg = {m: {c[1]: [] for c in cols} for m in physics_modes}
    bl_agg = {c[1]: [] for c in cols}

    for r in all_results:
        for mi, mode in enumerate(physics_modes):
            s = _extract_summary_row(r, physics_mode=mode)
            tag = PHYSICS_MODE_SHORT.get(mode, "??") if mode else ""

            scene_label = r['scene'] if mi == 0 else ""
            line = f"{scene_label:<12} "
            if mode_col:
                line += f"{tag:<4} "
            line += f"{s['n']:>4} {s['n_exp']:>4} "
            line += _format_row(s, cols)
            print(line)

            # Baseline delta (only for primary mode)
            if has_bl and mi == 0 and r['scene'] in baseline_results:
                bl = _extract_summary_row(baseline_results[r['scene']], physics_mode=mode)
                delta_line = f"{'  (delta)':<12} "
                if mode_col:
                    delta_line += f"{'':>4} "
                delta_line += f"{'':>4} {'':>4} "
                delta_line += _format_delta_row(s, bl, cols)
                print(delta_line)
                for name, key, cw, fmt in cols:
                    bv = bl[key]
                    if isinstance(bv, int) or bv >= 0:
                        bl_agg[key].append(bv)

            # Collect for aggregate
            for name, key, cw, fmt in cols:
                v = s[key]
                if isinstance(v, int) or v >= 0:
                    agg[mode][key].append(v)

    print("-" * w)

    def _m(lst):
        return np.mean(lst) if lst else -1

    # Mean rows per mode
    for mode in physics_modes:
        tag = PHYSICS_MODE_SHORT.get(mode, "??") if mode else ""
        mean_vals = []
        for name, key, cw, fmt in cols:
            v = _m(agg[mode][key])
            if fmt == "d":
                mean_vals.append(f"{'':>{cw}}")
            elif fmt.endswith("%"):
                mean_vals.append(f"{v:>{cw}{fmt}}" if v >= 0 else f"{'N/A':>{cw}}")
            else:
                mean_vals.append(f"{v:>{cw}{fmt}}" if v >= 0 else f"{'N/A':>{cw}}")
        line = f"{'MEAN':<12} "
        if mode_col:
            line += f"{tag:<4} "
        line += f"{'':>4} {'':>4} "
        line += " ".join(mean_vals)
        print(line)

    # Mean delta row (primary mode only)
    if has_bl and any(bl_agg[c[1]] for c in cols):
        primary = physics_modes[0]
        tag = PHYSICS_MODE_SHORT.get(primary, "??") if primary else ""
        mean_deltas = []
        for name, key, cw, fmt in cols:
            cv, bv = _m(agg[primary][key]), _m(bl_agg[key])
            if fmt == "d":
                mean_deltas.append(f"{'':>{cw}}")
            elif bv >= 0 and cv >= 0:
                d = cv - bv
                if fmt.endswith("%"):
                    mean_deltas.append(f"{d:>+{cw}.1%}")
                else:
                    mean_deltas.append(f"{d:>+{cw}{fmt}}")
            else:
                mean_deltas.append(f"{'':>{cw}}")
        line = f"{'  (delta)':<12} "
        if mode_col:
            line += f"{'':>4} "
        line += f"{'':>4} {'':>4} "
        line += " ".join(mean_deltas)
        print(line)

    print("=" * w)


class TeeLogger:
    """Tee stdout to both terminal and a log file."""
    def __init__(self, log_path: str):
        self.terminal = sys.stdout
        self.log = open(log_path, "a")

    def write(self, msg):
        self.terminal.write(msg)
        self.log.write(msg)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        self.log.close()


def main():
    args = parse_args()

    # Setup log file tee
    tee = None
    if args.log_file:
        tee = TeeLogger(args.log_file)
        sys.stdout = tee

    if args.reference_source_alias_used:
        print(f"[WARN] --mesh-source is deprecated; use --reference-source {args.reference_source}")
    if args.reference_source_overrode_legacy:
        print(
            f"[WARN] Both --reference-source ({args.reference_source}) and "
            f"--mesh-source were provided; using --reference-source"
        )

    scenes = collect_scenes(args)
    print(
        f"Evaluating {len(scenes)} scenes with exp_subdir={args.exp_subdir} "
        f"(pred_mesh_root={args.exp_subdir}/final, reference_source={args.reference_source})"
    )

    max_workers = min(args.max_eval_workers, len(scenes)) or 1

    # --- Main evaluation (parallel) ---

    def _eval_one(scene_dir):
        print(f"\n--- {scene_dir.name} ---")
        result = evaluate_scene(scene_dir, args.exp_subdir, args)
        out_dir = scene_dir / args.exp_subdir / args.output_tag
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "eval_result.json"
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"  Saved: {out_path}")
        return result

    all_results = []
    for scene_dir in scenes:
        try:
            all_results.append(_eval_one(scene_dir))
        except Exception as e:
            print(f"  [ERROR] {scene_dir.name}: {e}")
            traceback.print_exc()
            if args.fail_fast:
                raise

    # Summary with baseline comparison
    if all_results:
        print_summary_table(all_results)

        # Save aggregate summary
        if args.parent_dir:
            summary_dir = args.parent_dir / "_physics_eval_summary"
            summary_dir.mkdir(parents=True, exist_ok=True)
            exp_tag = args.exp_subdir.replace("/", "_")
            summary_path = summary_dir / f"{exp_tag}.json"
            with open(summary_path, "w") as f:
                json.dump(all_results, f, indent=2)
            print(f"\nAggregate saved: {summary_path}")

    if tee:
        sys.stdout = tee.terminal
        tee.close()
        print(f"Log saved: {args.log_file}")


if __name__ == "__main__":
    main()
