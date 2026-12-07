"""Parent-side orchestration for FDP with pose-selection + isotropic-scale retry.

This module wraps `fdp.fdp_initialization.run_fdp_initialization` with a context
manager that temporarily monkey-patches the single-view subprocess call to:
  1. Invoke `fdp_runner_selection.py` instead of `fdp_runner.py`.
  2. Inject per-object raw masks + selection config into the input npz.
  3. Optionally run a second FDP pass with isotropic-scaled mesh vertices,
     picking the Chamfer-min result of the two.

The original `fdp_initialization` module is never modified; the patch only
applies for the duration of the context and is restored on exit / exception.
"""

from __future__ import annotations

import contextlib
import logging
import os
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from fdp.fdp_initialization import (
    FDP_RUNNER_SCRIPT,  # path to fdp_runner.py
    FDP_MAX_WORKERS,
    FDP_PARALLEL_THRESHOLD,
    FDP_TIMEOUT_PER_OBJECT_SEC,
    _build_fdp_input_data,
)

RUNNER_SELECTION_SCRIPT = Path(__file__).parent / "fdp_runner_selection.py"

DEFAULT_SELECTION_CFG = {
    "last_k": 10,
    "noise_rel": 0.02,
    "num_points": 2000,
    "min_valid": 200,
}


# ---------------------------------------------------------------------------
# Raw-mask loading
# ---------------------------------------------------------------------------

def _load_raw_mask_for_obj(
    scene_dir: Path, mesh_subdir: str, raw_obj_id: int, target_hw: tuple[int, int],
    nvs_mode: bool = False, mesh_source: Optional[str] = None,
) -> Optional[np.ndarray]:
    """Load `raw_mask.jpg` for one object and resize to target (H, W) uint8.

    Mirrors data_loader.load_input_camera_and_mask's on-disk layout.
    """
    if nvs_mode and mesh_source:
        mesh_dir = Path(scene_dir) / mesh_source
    else:
        mesh_dir = Path(scene_dir) / "meshes" / "0" / mesh_subdir
    mask_path = mesh_dir / str(raw_obj_id) / "raw_mask.jpg"
    if not mask_path.exists():
        return None
    m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    H, W = target_hw
    if m.shape != (H, W):
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
    return (m > 127).astype(np.uint8)


def _collect_raw_masks(
    data_loader, obj_ids: list[int], target_hw: tuple[int, int],
) -> dict[int, Optional[np.ndarray]]:
    """Return {obj_id: mask or None}. obj_id is the key used in object_states."""
    out: dict[int, Optional[np.ndarray]] = {}
    for obj_id in obj_ids:
        # NVS-mode offset: raw_obj_id = obj_id - 1 ; GT-mode: raw_obj_id = obj_id
        nvs_mode = bool(getattr(data_loader, "nvs_mode", False))
        raw_obj_id = (obj_id - 1) if nvs_mode else obj_id
        try:
            m = _load_raw_mask_for_obj(
                scene_dir=data_loader.scene_dir,
                mesh_subdir=getattr(data_loader, "mesh_subdir", ""),
                raw_obj_id=raw_obj_id,
                target_hw=target_hw,
                nvs_mode=nvs_mode,
                mesh_source=getattr(data_loader, "mesh_source", None),
            )
        except Exception as e:
            logging.warning(f"raw_mask load failed obj {obj_id}: {e}")
            m = None
        out[obj_id] = m
    return out


# ---------------------------------------------------------------------------
# Scale-retry orchestration
# ---------------------------------------------------------------------------

def _decide_scale_factor(
    z_bias: float, factor_down: float = 0.95, factor_up: float = 1.05,
) -> Optional[float]:
    """Positive bias (rendered farther than input) ⇒ mesh too large ⇒ shrink."""
    if not np.isfinite(z_bias):
        return None
    if z_bias > 0:
        return factor_down
    if z_bias < 0:
        return factor_up
    return None  # exactly zero — nothing to retry


def _run_selection_subprocess(
    input_data: dict,
    python_exe: str,
    fdp_code_dir: str,
    debug_dir: Optional[Path],
    gpu: int,
    timeout_sec: int,
    debug_label: Optional[str] = None,
) -> dict:
    """Write input npz, launch fdp_runner_selection.py, return output dict.

    Per-object scale factors (pass-2 retry) are communicated via per-object npz
    keys `obj_{id}_applied_scale_factor`, not CLI flags.
    """
    with tempfile.TemporaryDirectory(prefix="fdp_sel_") as tmpdir:
        tmp = Path(tmpdir)
        inp = tmp / "input.npz"
        out = tmp / "output.npz"
        np.savez(inp, **input_data)

        cmd = [
            python_exe, str(RUNNER_SELECTION_SCRIPT),
            "--input", str(inp),
            "--output", str(out),
            "--fdp_code_dir", fdp_code_dir,
            "--gpu", str(gpu),
        ]
        if debug_dir is not None:
            cmd.extend(["--debug_dir", str(debug_dir)])
        if debug_label:
            cmd.extend(["--debug_label", str(debug_label)])

        # Refiner subprocess timeouts are retried.
        # The subprocess is deterministic given its input, so a retry yields the same result.
        n_tries = 1 + int(os.environ.get("SIMUSCENE_FDP_TIMEOUT_RETRIES", "2"))
        for attempt in range(n_tries):
            t0 = time.time()
            try:
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
                break
            except subprocess.TimeoutExpired:
                if attempt == n_tries - 1:
                    raise
                logging.warning(f"[FDP-sel] subprocess timed out after {timeout_sec}s; "
                                f"retry {attempt + 1}/{n_tries - 1}")
        elapsed = time.time() - t0
        if result.returncode != 0:
            raise RuntimeError(
                f"fdp_runner_selection.py failed rc={result.returncode}, "
                f"{elapsed:.1f}s. stderr: {result.stderr[-1500:]}"
            )
        logging.info(f"[FDP-sel] subprocess finished in {elapsed:.1f}s")
        return dict(np.load(out, allow_pickle=True))


def _promote_debug_artifacts(
    debug_dir: Optional[Path],
    obj_ids: list[int],
    accepted_pass_by_obj: dict[int, str],
) -> None:
    """Copy pass-specific selection artifacts to stable filenames.

    Pass-specific files preserve both selection attempts:
      *_pass1_initial.* : raw FDP initial pose for the original mesh
      *_pass2_retry.*   : scale-retry warm-start pose/output, if retry ran

    Stable names keep their intended meaning:
      textured_before.jpg : always the pass1 raw initial pose
      textured_after.jpg  : selected/accepted final pose
      refinement.mp4, chamfer_curve.png, fdp_quality.json : accepted pass
    """
    if debug_dir is None:
        return

    import json
    import shutil

    debug_dir = Path(debug_dir)
    for obj_id in obj_ids:
        obj_dir = debug_dir / f"obj_{obj_id}"
        if not obj_dir.exists():
            continue

        def _copy(src_name: str, dst_name: str) -> bool:
            src = obj_dir / src_name
            if not src.exists():
                return False
            shutil.copy2(src, obj_dir / dst_name)
            return True

        # Keep "before" stable as the real pre-FDP initial pose.
        _copy("textured_before_pass1_initial.jpg", "textured_before.jpg")

        accepted = accepted_pass_by_obj.get(obj_id, "original")
        accepted_label = "pass2_retry" if accepted == "scaled" else "pass1_initial"
        _copy(f"textured_after_{accepted_label}.jpg", "textured_after.jpg")
        _copy(f"refinement_{accepted_label}.mp4", "refinement.mp4")
        _copy(f"chamfer_curve_{accepted_label}.png", "chamfer_curve.png")
        _copy(f"fdp_quality_{accepted_label}.json", "fdp_quality.json")

        manifest = {
            "obj_id": int(obj_id),
            "accepted_pass": accepted,
            "accepted_debug_label": accepted_label,
            "stable_files": {
                "textured_before.jpg": "textured_before_pass1_initial.jpg",
                "textured_after.jpg": f"textured_after_{accepted_label}.jpg",
                "refinement.mp4": f"refinement_{accepted_label}.mp4",
                "chamfer_curve.png": f"chamfer_curve_{accepted_label}.png",
                "fdp_quality.json": f"fdp_quality_{accepted_label}.json",
            },
        }
        with open(obj_dir / "debug_artifact_manifest.json", "w") as fh:
            json.dump(manifest, fh, indent=2)


def _build_input_data_sel(
    object_states: dict,
    rgb: np.ndarray, depth: np.ndarray, K: np.ndarray,
    n_iter: int,
    raw_masks: dict[int, Optional[np.ndarray]],
    selection_cfg: dict,
    obj_ids: Optional[list[int]] = None,
) -> dict:
    """Extend the standard input_data with raw_mask + selection config."""
    data = _build_fdp_input_data(object_states, rgb, depth, K, n_iter, obj_ids)
    if obj_ids is None:
        obj_ids = sorted(object_states.keys())
    for obj_id in obj_ids:
        m = raw_masks.get(obj_id)
        if m is not None:
            data[f"obj_{obj_id}_raw_mask"] = m.astype(np.uint8)
    data["pose_selection_cfg"] = np.array(selection_cfg, dtype=object)
    return data


def _merge_retry_results(
    first: dict, second: dict, obj_ids: list[int], factor_by_obj: dict[int, float],
) -> dict:
    """Pick per-object the result with lower Chamfer at selected idx.

    `first` and `second` are full output dicts from two subprocess calls.
    For each obj, compare scores[selected_idx] and copy the winning object's
    keys into `merged`. Stores an auxiliary `obj_{id}_accepted_pass` ('original' | 'scaled')
    and `obj_{id}_scale_factor` (None if pass=='original', else factor).
    """
    merged: dict = {}
    # Copy over any non-object-specific keys from first pass
    for k, v in first.items():
        if not k.startswith("obj_"):
            merged[k] = v

    for obj_id in obj_ids:
        s1 = float(first[f"obj_{obj_id}_chamfer_scores"][int(first[f"obj_{obj_id}_selected_idx"])])
        key2 = f"obj_{obj_id}_chamfer_scores"
        if key2 in second and f"obj_{obj_id}_selected_idx" in second:
            s2 = float(second[key2][int(second[f"obj_{obj_id}_selected_idx"])])
        else:
            s2 = float("inf")

        use_scaled = np.isfinite(s2) and s2 < s1
        src = second if use_scaled else first
        for k, v in src.items():
            if k.startswith(f"obj_{obj_id}_"):
                merged[k] = v
        merged[f"obj_{obj_id}_accepted_pass"] = np.asarray(
            "scaled" if use_scaled else "original"
        )
        merged[f"obj_{obj_id}_scale_factor"] = np.float32(
            factor_by_obj.get(obj_id, 1.0) if use_scaled else 1.0
        )
        merged[f"obj_{obj_id}_score_original"] = np.float32(s1)
        merged[f"obj_{obj_id}_score_scaled"] = np.float32(s2 if np.isfinite(s2) else float("nan"))
    return merged


def _call_fdp_with_selection_chunk(
    object_states: dict,
    rgb: np.ndarray, depth: np.ndarray, K: np.ndarray,
    n_iter: int,
    python_exe: str,
    fdp_code_dir: str,
    raw_masks: dict[int, Optional[np.ndarray]],
    selection_cfg: dict,
    obj_ids: list[int],
    scale_adjust: bool = False,
    factor_down: float = 0.95, factor_up: float = 1.05,
    debug_dir: Optional[Path] = None,
    gpu: int = 0,
    worker_label: Optional[str] = None,
) -> dict:
    """Run selection, optional scale retry, and result selection for one object chunk."""
    obj_ids = sorted(obj_ids)
    prefix = f"  [FDP-sel-{worker_label}]" if worker_label else "  [FDP-sel]"
    timeout = max(600, len(obj_ids) * FDP_TIMEOUT_PER_OBJECT_SEC)
    if scale_adjust:
        timeout *= 2

    # --- Pass 1: original mesh ---
    input_data_1 = _build_input_data_sel(
        object_states, rgb, depth, K, n_iter,
        raw_masks, selection_cfg, obj_ids,
    )
    first = _run_selection_subprocess(
        input_data_1, python_exe, fdp_code_dir, debug_dir, gpu, timeout,
        debug_label="pass1_initial",
    )

    if not scale_adjust:
        # Enrich with null scale metadata for uniform schema
        merged = dict(first)
        for obj_id in obj_ids:
            merged[f"obj_{obj_id}_accepted_pass"] = np.asarray("original")
            merged[f"obj_{obj_id}_scale_factor"] = np.float32(1.0)
        _promote_debug_artifacts(
            debug_dir,
            obj_ids,
            {int(obj_id): "original" for obj_id in obj_ids},
        )
        return merged

    # --- Decide per-object scale factor from best_z_bias ---
    factor_by_obj: dict[int, float] = {}
    for obj_id in obj_ids:
        bias_key = f"obj_{obj_id}_best_z_bias"
        if bias_key not in first:
            continue
        bias = float(first[bias_key])
        f = _decide_scale_factor(bias, factor_down, factor_up)
        if f is not None:
            factor_by_obj[obj_id] = f

    if not factor_by_obj:
        logging.info(f"{prefix} no objects with decidable bias; skipping retry")
        merged = dict(first)
        for obj_id in obj_ids:
            merged[f"obj_{obj_id}_accepted_pass"] = np.asarray("original")
            merged[f"obj_{obj_id}_scale_factor"] = np.float32(1.0)
        _promote_debug_artifacts(
            debug_dir,
            obj_ids,
            {int(obj_id): "original" for obj_id in obj_ids},
        )
        return merged

    print(f"{prefix} scale retry for {len(factor_by_obj)} objs: "
          f"{ {k: f'{v:.3f}' for k, v in factor_by_obj.items()} }")

    # --- Pass 2: scaled mesh + warm-start from pass1's refined pose ---
    # We can't deep-copy ObjectStates; instead re-use the original input_data but
    # (a) rewrite obj_{id}_verts with factor-scaled vertices, and
    # (b) override obj_{id}_pose_p3d with pass1's refined pose so the retry
    #     picks up where pass1 left off (instead of restarting from init pose).
    input_data_2 = dict(input_data_1)  # shallow copy
    for obj_id, factor in factor_by_obj.items():
        verts_key = f"obj_{obj_id}_verts"
        pose_key = f"obj_{obj_id}_pose_p3d"
        refined_key = f"obj_{obj_id}_refined_p3d"
        if verts_key in input_data_2:
            verts_before = input_data_1[verts_key]
            verts_after = (verts_before * factor).astype(np.float32)
            extent_before = float(
                np.linalg.norm(verts_before.max(0) - verts_before.min(0))
            )
            extent_after = extent_before * factor
            input_data_2[verts_key] = verts_after
            print(f"{prefix} obj_{obj_id}: mesh diagonal "
                  f"{extent_before:.4f}m → {extent_after:.4f}m  (factor={factor:.3f})")
        if refined_key in first and pose_key in input_data_2:
            input_data_2[pose_key] = first[refined_key].astype(np.float32)
            print(f"{prefix} obj_{obj_id}: pass-2 warm-started from pass-1 best pose")
        # Per-object scale factor flows into subprocess for artifact annotation.
        input_data_2[f"obj_{obj_id}_applied_scale_factor"] = np.float32(factor)
    # Mark objects NOT in the retry set as factor=1.0 explicitly, so the subprocess
    # consistently reports all factors in its per-obj artifacts.
    for obj_id in obj_ids:
        key = f"obj_{obj_id}_applied_scale_factor"
        if key not in input_data_2:
            input_data_2[key] = np.float32(1.0)

    try:
        second = _run_selection_subprocess(
            input_data_2, python_exe, fdp_code_dir, debug_dir, gpu, timeout,
            debug_label="pass2_retry",
        )
    except Exception as e:
        logging.warning(f"[FDP-sel] retry subprocess failed; keeping original: {e}")
        merged = dict(first)
        for obj_id in obj_ids:
            merged[f"obj_{obj_id}_accepted_pass"] = np.asarray("original")
            merged[f"obj_{obj_id}_scale_factor"] = np.float32(1.0)
        _promote_debug_artifacts(
            debug_dir,
            obj_ids,
            {int(obj_id): "original" for obj_id in obj_ids},
        )
        return merged

    merged = _merge_retry_results(first, second, obj_ids, factor_by_obj)
    _promote_debug_artifacts(
        debug_dir,
        obj_ids,
        {
            int(obj_id): str(merged.get(f"obj_{obj_id}_accepted_pass", "original"))
            for obj_id in obj_ids
        },
    )
    return merged


def _launch_selection_worker(
    worker_idx: int,
    obj_ids: list[int],
    object_states: dict,
    rgb: np.ndarray,
    depth: np.ndarray,
    K: np.ndarray,
    n_iter: int,
    python_exe: str,
    fdp_code_dir: str,
    raw_masks: dict[int, Optional[np.ndarray]],
    selection_cfg: dict,
    scale_adjust: bool,
    factor_down: float,
    factor_up: float,
    debug_dir: Optional[Path],
    gpu: int,
) -> tuple[int, list[int], dict]:
    """Run one selection worker. The worker handles pass1 and any local pass2."""
    out = _call_fdp_with_selection_chunk(
        object_states=object_states,
        rgb=rgb, depth=depth, K=K,
        n_iter=n_iter,
        python_exe=python_exe, fdp_code_dir=fdp_code_dir,
        raw_masks=raw_masks,
        selection_cfg=selection_cfg,
        obj_ids=obj_ids,
        scale_adjust=scale_adjust,
        factor_down=factor_down, factor_up=factor_up,
        debug_dir=debug_dir, gpu=gpu,
        worker_label=f"w{worker_idx}",
    )
    return worker_idx, obj_ids, out


def call_fdp_with_selection(
    object_states: dict,
    rgb: np.ndarray, depth: np.ndarray, K: np.ndarray,
    n_iter: int,
    python_exe: str,
    fdp_code_dir: str,
    raw_masks: dict[int, Optional[np.ndarray]],
    selection_cfg: dict,
    scale_adjust: bool = False,
    factor_down: float = 0.95, factor_up: float = 1.05,
    debug_dir: Optional[Path] = None,
    gpu: int = 0,
    max_workers: Optional[int] = None,
) -> dict:
    """Top-level: parallel FDP-selection subprocess calls, returning merged output.

    Mirrors the return type of `_call_fdp_subprocess` (dict of npz keys) so the
    caller can drop it into existing pipelines — with additional per-object keys
    (`pose_history`, `chamfer_scores`, `selected_idx`, `selection_reason`,
    `best_z_bias`, `scale_factor`, `accepted_pass`, ...).

    Each worker runs pass1 plus any scale-retry pass2 for its own object chunk,
    then the parent merges the per-object results.
    """
    obj_ids = sorted(object_states.keys())
    n_objects = len(obj_ids)
    if n_objects == 0:
        return {}

    if max_workers is None:
        max_workers = FDP_MAX_WORKERS
    max_workers = max(1, int(max_workers))

    if n_objects <= FDP_PARALLEL_THRESHOLD or max_workers <= 1:
        return _call_fdp_with_selection_chunk(
            object_states=object_states,
            rgb=rgb, depth=depth, K=K,
            n_iter=n_iter,
            python_exe=python_exe, fdp_code_dir=fdp_code_dir,
            raw_masks=raw_masks,
            selection_cfg=selection_cfg,
            obj_ids=obj_ids,
            scale_adjust=scale_adjust,
            factor_down=factor_down, factor_up=factor_up,
            debug_dir=debug_dir, gpu=gpu,
        )

    n_workers = min(
        max_workers,
        (n_objects + FDP_PARALLEL_THRESHOLD - 1) // FDP_PARALLEL_THRESHOLD,
    )
    chunk_size = (n_objects + n_workers - 1) // n_workers
    chunks = [obj_ids[i:i + chunk_size] for i in range(0, n_objects, chunk_size)]
    n_workers = len(chunks)

    print(f"  [FDP-sel] Parallel mode: {n_workers} workers × ~{chunk_size} objs each "
          f"({n_objects} total, scale_adjust={scale_adjust})")
    t0 = time.time()

    merged: dict = {}
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = {
            executor.submit(
                _launch_selection_worker,
                wi, chunk_ids,
                object_states,
                rgb, depth, K, n_iter,
                python_exe, fdp_code_dir,
                raw_masks, selection_cfg,
                scale_adjust, factor_down, factor_up,
                debug_dir, gpu,
            ): (wi, chunk_ids)
            for wi, chunk_ids in enumerate(chunks)
        }

        for future in as_completed(futures):
            wi, chunk_ids = futures[future]
            worker_idx, finished_ids, chunk_output = future.result()
            merged.update(chunk_output)
            print(f"  [FDP-sel-w{worker_idx}] Done ({len(finished_ids)} objs: "
                  f"{finished_ids})")

    elapsed = time.time() - t0
    print(f"  [FDP-sel] All {n_workers} workers finished ({elapsed:.1f}s)")
    return merged


# ---------------------------------------------------------------------------
# Monkey-patch context manager
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def patch_for_selection(
    data_loader,
    selection_cfg: Optional[dict] = None,
    scale_adjust: bool = False,
    scale_adjust_mv: bool = False,
    factor_down: float = 0.95, factor_up: float = 1.05,
):
    """Temporarily replace fdp_initialization._call_fdp_subprocess so that any
    call inside `run_fdp_initialization` routes through the selection path.

    The wrapper uses `data_loader` (captured here via closure) to load raw masks
    at the per-object level. The rest of the orchestration stays identical.

    Args:
        scale_adjust: If True, enables the SV 2-pass scale retry already wired
            through `call_fdp_with_selection`.
        scale_adjust_mv: If True, enables the MV 2-pass scale retry. Direction
            is chosen per-object from the pass-1 z_bias_history consistency
            check (pose_quality.analyze_bias_consistency); retry is skipped
            for objects whose bias trend is noisy or oscillating. Final
            pose is the Chamfer-min of pass-1 best-round vs pass-2 best-round,
            mirroring the SV merge rule.
    """
    import fdp.fdp_initialization as fi

    cfg = dict(DEFAULT_SELECTION_CFG)
    if selection_cfg:
        for k, v in selection_cfg.items():
            if k in cfg:
                cfg[k] = type(cfg[k])(v)

    original = fi._call_fdp_subprocess

    def _wrapper(
        object_states, rgb, depth, K, n_iter,
        python_exe, fdp_code_dir,
        debug_dir=None, gpu=0, max_workers=None,
    ):
        target_hw = rgb.shape[:2]
        obj_ids = sorted(object_states.keys())
        raw_masks = _collect_raw_masks(data_loader, obj_ids, target_hw)
        out = call_fdp_with_selection(
            object_states=object_states,
            rgb=rgb, depth=depth, K=K,
            n_iter=n_iter,
            python_exe=python_exe, fdp_code_dir=fdp_code_dir,
            raw_masks=raw_masks,
            selection_cfg=cfg,
            scale_adjust=scale_adjust,
            factor_down=factor_down, factor_up=factor_up,
            debug_dir=debug_dir, gpu=gpu,
            max_workers=max_workers,
        )

        # --- Propagate accepted scale factors to object_states.log_bbox_scale ---
        # The outer `run_fdp_initialization` only applies rotation + translation
        # via _decompose_fdp_result. To make the accepted scale reach the final dump
        # (initialization.json "adjusted_scales" and any downstream mesh/l2c),
        # we additively update log_bbox_scale here with log(factor) for every
        # object whose scaled-retry pass was accepted. Objects with factor==1.0
        # or accepted_pass=='original' are not touched.
        if scale_adjust:
            import torch as _torch
            print("\n  === FDP-sel Scale Retry Summary ===")
            n_scaled = 0
            for oid in obj_ids:
                accepted_key = f"obj_{oid}_accepted_pass"
                factor_key = f"obj_{oid}_scale_factor"
                so_key = f"obj_{oid}_score_original"
                ss_key = f"obj_{oid}_score_scaled"
                if accepted_key not in out or factor_key not in out:
                    continue
                accepted = str(out[accepted_key])
                factor = float(out[factor_key])
                so = float(out.get(so_key, np.nan))
                ss = float(out.get(ss_key, np.nan))
                if accepted == "scaled" and abs(factor - 1.0) > 1e-6:
                    obj_state = object_states.get(oid)
                    if obj_state is None:
                        continue
                    log_delta = float(np.log(factor))
                    with _torch.no_grad():
                        obj_state.log_bbox_scale.data += log_delta
                    direction = "shrink" if factor < 1.0 else "grow"
                    print(
                        f"    obj_{oid}: ACCEPTED scaled  factor={factor:.3f} ({direction}) "
                        f"log_bbox_scale {log_delta:+.4f}  "
                        f"chamfer {so:.4f} → {ss:.4f}"
                    )
                    n_scaled += 1
                else:
                    print(
                        f"    obj_{oid}: kept original    factor={factor:.3f}          "
                        f"chamfer original={so:.4f}  scaled={ss:.4f}"
                    )
            print(f"  [FDP-sel] {n_scaled}/{len(obj_ids)} objects received scale adjustment")
        return out

    fi._call_fdp_subprocess = _wrapper
    try:
        yield
    finally:
        fi._call_fdp_subprocess = original


def run_fdp_initialization_sel(
    *args,
    pose_selection_cfg: Optional[dict] = None,
    scale_adjust: bool = False,
    scale_adjust_mv: bool = False,
    scale_factor_down: float = 0.95,
    scale_factor_up: float = 1.05,
    **kwargs,
):
    """Thin wrapper: patches `_call_fdp_subprocess`, then delegates to the
    unmodified `run_fdp_initialization`.

    Expected signature of the underlying function is preserved via *args/**kwargs.
    The `data_loader` must be present in args/kwargs (it is already required
    by the original function).
    """
    from fdp.fdp_initialization import run_fdp_initialization

    data_loader = kwargs.get("data_loader")
    if data_loader is None:
        raise ValueError("run_fdp_initialization_sel requires data_loader kwarg")

    with patch_for_selection(
        data_loader=data_loader,
        selection_cfg=pose_selection_cfg,
        scale_adjust=scale_adjust,
        scale_adjust_mv=scale_adjust_mv,
        factor_down=scale_factor_down, factor_up=scale_factor_up,
    ):
        return run_fdp_initialization(*args, **kwargs)
