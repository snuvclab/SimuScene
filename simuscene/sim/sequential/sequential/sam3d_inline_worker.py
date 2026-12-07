#!/usr/bin/env python3
"""Long-lived SAM3D worker for sequential inline resampling.

Protocol: one JSON request per stdin line, one JSON response per stdout line.
All verbose SAM3D logs are redirected to stderr so stdout stays machine-readable.
"""

from __future__ import annotations

import contextlib
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path


# --- fd-level stdout isolation -----------------------------------------------
# Some C extensions used downstream (notably PyTorch3D's CUDA rasterizer)
# write directly to fd 1 via printf — bypassing Python's contextlib.
# redirect_stdout(sys.stderr). Their warnings then leak into the JSON
# response channel and corrupt _read_response on the parent side
# ("Bin size was too small in the coarse rasterization phase. …" → JSON
# decode error). The fix is at the file-descriptor level: dup the original
# fd 1 to a private fd, point fd 1 at fd 2 (so any C-level printf hits the
# parent's stderr / log file), and reattach Python's sys.stdout to the
# saved fd so JSON responses still reach the parent's stdout pipe.
sys.stdout.flush()
_SAVED_STDOUT_FD = os.dup(1)
os.dup2(2, 1)
sys.stdout = os.fdopen(_SAVED_STDOUT_FD, "w", buffering=1)


import cv2  # noqa: E402  (must come after fd redirect to silence its banners)
import numpy as np  # noqa: E402


# --- Diagnostic logging (stderr; stdout is reserved for JSON responses) ---
def _wlog(msg: str) -> None:
    """Timestamped worker log line; goes to stderr so it never collides with
    the JSON response channel on stdout. Force-flushed."""
    ts = time.strftime("%H:%M:%S", time.localtime()) + f".{int((time.time() % 1) * 1000):03d}"
    sys.stderr.write(f"[WORKER pid={os.getpid()} t={ts}] {msg}\n")
    sys.stderr.flush()


_THIS = Path(__file__).resolve()
_REPO_ROOT = _THIS.parents[4]  # simuscene/sim/sequential/sequential/<this> -> repo root
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _load_runtime(overlay_ckpt: Path | None):
    with contextlib.redirect_stdout(sys.stderr):
        # simuscene.sam3d.resampler puts third_party/sam-3d-objects (+ notebook/) on sys.path.
        from simuscene.sam3d.resampler import (
            load_depth_and_pointmap,
            load_sam3d_model,
            run_single_inference_and_save,
        )
        from simuscene.sam3d.decoupled_crop import install_patch
        from simuscene.sam3d.dro_overlay import apply_ss_generator_overlay
        from inference import load_image

        model = load_sam3d_model()
        install_patch(model)
        overlay_meta = None
        if overlay_ckpt is not None:
            overlay_meta = apply_ss_generator_overlay(model, overlay_ckpt)
    return {
        "model": model,
        "load_image": load_image,
        "load_depth_and_pointmap": load_depth_and_pointmap,
        "run_single_inference_and_save": run_single_inference_and_save,
        "cache": {},
        "overlay_meta": overlay_meta,
    }


def _scene_inputs(rt: dict, scene_dir: Path, input_path: Path, depth_path: Path):
    key = (str(scene_dir), str(input_path), str(depth_path))
    cache = rt["cache"]
    if key not in cache:
        with contextlib.redirect_stdout(sys.stderr):
            image = rt["load_image"](str(input_path))
            img_cv2 = cv2.imread(str(input_path))
            if img_cv2 is None:
                raise RuntimeError(f"failed to read input image: {input_path}")
            img_cv2 = img_cv2[..., ::-1]
            points_tensor, intrinsics = rt["load_depth_and_pointmap"](depth_path)
        cache[key] = {
            "image": image,
            "img_cv2": img_cv2,
            "points_tensor": points_tensor,
            "intrinsics": intrinsics,
        }
    return cache[key]


def _handle(rt: dict, req: dict) -> dict:
    if req.get("cmd") == "shutdown":
        return {"ok": True, "shutdown": True}
    if req.get("cmd") != "resample":
        raise ValueError(f"unknown cmd: {req.get('cmd')}")

    from simuscene.sam3d.decoupled_crop import clear_decoupled, register_decoupled

    scene_dir = Path(req["scene_dir"])
    input_path = Path(req["input_path"])
    depth_path = Path(req["depth_path"])
    dst_dir = Path(req["dst_dir"])
    cond_mask_path = Path(req["cond_mask_path"])
    crop_mask_path = Path(req["crop_mask_path"])

    cond = cv2.imread(str(cond_mask_path), cv2.IMREAD_GRAYSCALE)
    crop = cv2.imread(str(crop_mask_path), cv2.IMREAD_GRAYSCALE)
    if cond is None:
        raise RuntimeError(f"failed to read cond mask: {cond_mask_path}")
    if crop is None:
        raise RuntimeError(f"failed to read crop mask: {crop_mask_path}")
    cond = (cond > 127).astype(np.uint8)
    crop = (crop > 127).astype(np.uint8)

    _wlog(f"resample dispatch: dst_dir={dst_dir} phrase={req.get('phrase')!r} seed={req.get('seed')}")
    inputs = _scene_inputs(rt, scene_dir, input_path, depth_path)
    _wlog(f"resample: scene_inputs ready (image shape={inputs['image'].size if hasattr(inputs['image'], 'size') else 'unk'})")
    clear_decoupled()
    register_decoupled(cond_mask=cond.astype(bool), crop_mask=crop.astype(bool))
    _wlog("resample: about to enter run_single_inference_and_save (under redirect_stdout=stderr)")
    t0 = time.monotonic()
    try:
        with contextlib.redirect_stdout(sys.stderr):
            ok = rt["run_single_inference_and_save"](
                inference_model=rt["model"],
                image=inputs["image"],
                mask=cond,
                img_cv2=inputs["img_cv2"],
                phrase=str(req.get("phrase") or "object"),
                seed=int(req.get("seed", 42)),
                dst_dir=dst_dir,
                points_tensor=inputs["points_tensor"],
                intrinsics=inputs["intrinsics"],
                simplify_mesh=bool(req.get("simplify_mesh", True)),
                use_zooming_stage2=False,
                skip_canonical_render=False,
            )
        _wlog(f"resample: run_single_inference_and_save returned ok={ok!r} after {time.monotonic()-t0:.1f}s")
    finally:
        _wlog("resample: clear_decoupled() begin")
        clear_decoupled()
        _wlog("resample: clear_decoupled() done")
    resp = {"ok": bool(ok), "dst_dir": str(dst_dir)}
    _wlog(f"resample: returning resp={resp}")
    return resp


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ss-generator-overlay-ckpt", type=Path, default=None)
    args = ap.parse_args()
    _wlog(f"main: starting worker, ckpt={args.ss_generator_overlay_ckpt}")
    try:
        _wlog("main: loading runtime…")
        rt = _load_runtime(args.ss_generator_overlay_ckpt)
        _wlog("main: runtime ready, sending startup ack")
        print(json.dumps({"ok": True, "ready": True, "overlay_meta": rt.get("overlay_meta")}), flush=True)
        _wlog("main: startup ack flushed; entering stdin loop")
        for line in sys.stdin:
            _wlog(f"main: received stdin line (len={len(line)} bytes)")
            try:
                req = json.loads(line)
                _wlog(f"main: parsed req cmd={req.get('cmd')!r}")
                resp = _handle(rt, req)
                _wlog(f"main: _handle returned ok={resp.get('ok')!r}")
            except Exception as exc:
                _wlog(f"main: _handle raised {type(exc).__name__}: {exc}")
                traceback.print_exc(file=sys.stderr)
                resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            payload = json.dumps(resp)
            _wlog(f"main: about to print response (len={len(payload)} chars, head={payload[:80]!r})")
            print(payload, flush=True)
            _wlog("main: response printed+flushed; awaiting next request")
            if resp.get("shutdown"):
                _wlog("main: shutdown ack; exiting cleanly")
                return 0
        _wlog("main: stdin EOF; exiting cleanly")
    except Exception as exc:
        _wlog(f"main: top-level exception {type(exc).__name__}: {exc}")
        traceback.print_exc(file=sys.stderr)
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
