"""Inline DRO resampling for the sequential stretch stage.

After sim-1 + stretch, objects whose stretch ratio exceeds ``min_stretch_ratio``
are re-generated with SAM3D (+ the DRO LoRA overlay on the sparse-structure
generator), conditioned on the original mask plus contact hints at the settled
object's lowest points. The new mesh is translated so its OOBB center matches
the stretched target (``align_oobb_translation``) and replaces the stretched
mesh in ``final/<id>/``.

SAM3D runs in a persistent worker process (``sam3d_inline_worker.py``) inside the
``simuscene-sam3d`` conda env, talking JSON lines over stdin/stdout.
"""

from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import trimesh

import time as _time

from core.transform_utils import load_l2c_from_pkl  # noqa: E402
from sim_data.physical_properties_io import copy_physical_properties_sibling  # noqa: E402


def _plog(msg: str) -> None:
    """Timestamped parent-side log line (stderr) for worker IPC tracing."""
    if not os.environ.get("SIMUSCENE_WORKER_IPC_LOG"):
        return
    ts = _time.strftime("%H:%M:%S", _time.localtime()) + f".{int((_time.time() % 1) * 1000):03d}"
    sys.stderr.write(f"[PARENT pid={os.getpid()} t={ts}] {msg}\n")
    sys.stderr.flush()


@dataclass
class ResampleIntegrationConfig:
    enabled: bool = False
    mode: str = "dro"
    seed: int = 42
    hint_radius: int = 8
    height_pct: float = 0.5
    min_stretch_ratio: float = 0.15
    align_oobb_translation: bool = True
    post_align_mode: str = "oobb"
    simplify_mesh: bool = True
    sam3d_env: str = "simuscene-sam3d"
    # LoRA overlay checkpoint for SAM3D's sparse-structure generator (DRO fine-tune).
    ss_generator_overlay_ckpt: Optional[str] = None
    # Write per-object mask debug PNGs under sam3d_dro_resample/<obj>/mask_debug/.
    debug_dumps: bool = False


@dataclass
class ResampleIntegrationResult:
    attempted: bool
    used: bool
    reason: str
    sam3d_output_dir: Optional[Path] = None
    vlm_gate: Optional[dict] = None
    oobb_alignment: Optional[dict] = None
    mode: str = "dro"

    def to_json(self) -> dict:
        return {
            "attempted": bool(self.attempted),
            "used": bool(self.used),
            "reason": self.reason,
            "mode": self.mode,
            "sam3d_output_dir": str(self.sam3d_output_dir) if self.sam3d_output_dir else None,
            "vlm_gate": self.vlm_gate,
            "oobb_alignment": self.oobb_alignment,
        }


class StretchCandidateGate:
    """Gate for selecting stretch results that should enter resampling.

    Kept deliberately small: the policy is exactly the existing stretch
    candidate signal.  Future VLM/physics predicates can be added here without
    changing the runner's per-object control flow.
    """

    def __init__(self, min_stretch_ratio: float = 0.15):
        self.min_stretch_ratio = float(min_stretch_ratio)

    def should_attempt_resample(self, stretch_result) -> bool:
        if not bool(getattr(stretch_result, "did_stretch", False)):
            return False
        axis = getattr(stretch_result, "adjusted_axis", None)
        delta_s = getattr(stretch_result, "delta_s", None)
        s_new = getattr(stretch_result, "s_new", None)
        if axis is None or delta_s is None or s_new is None:
            return False
        try:
            new_axis_scale = float(np.asarray(s_new, dtype=np.float64).reshape(3)[int(axis)])
            orig_axis_scale = new_axis_scale - float(delta_s)
            if abs(orig_axis_scale) < 1e-12:
                return False
            return abs(float(delta_s)) / abs(orig_axis_scale) >= self.min_stretch_ratio
        except Exception:
            return False




_GLOBAL_WORKER = None


def _find_depth_path(scene_dir: Path) -> Path:
    depth_path = scene_dir / "depths" / "0" / "depth.npz"
    if not depth_path.exists():
        depth_path = scene_dir / "depths" / "0" / "depth_moge.npz"
    if not depth_path.exists():
        raise FileNotFoundError(f"no depth npz found under {scene_dir / 'depths' / '0'}")
    return depth_path


class _Sam3DWorkerClient:
    def __init__(self, env_name: str, overlay_ckpt: Optional[str]):
        worker_path = Path(__file__).resolve().parent / "sam3d_inline_worker.py"
        conda_exe = os.environ.get("CONDA_EXE", "conda")
        cmd = [
            conda_exe,
            "run",
            "--no-capture-output",
            "-p" if os.sep in env_name else "-n",  # env path (prefix env) or env name
            env_name,
            "python",
            "-u",
            str(worker_path),
        ]
        if overlay_ckpt:
            cmd.extend(["--ss-generator-overlay-ckpt", str(overlay_ckpt)])
        env = os.environ.copy()
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
            env=env,
        )
        ready = self._read_response()
        if not ready.get("ok") or not ready.get("ready"):
            raise RuntimeError(f"SAM3D worker failed to start: {ready}")

    def _read_response(self) -> dict:
        if self.proc.stdout is None:
            raise RuntimeError("SAM3D worker stdout pipe missing")
        _plog(f"DRO _read_response: about to readline() worker_pid={self.proc.pid}")
        line = self.proc.stdout.readline()
        _plog(f"DRO _read_response: readline returned (len={len(line)} bytes, head={line[:120]!r})")
        if not line:
            code = self.proc.poll()
            raise RuntimeError(f"SAM3D worker exited before response (code={code})")
        try:
            return json.loads(line)
        except json.JSONDecodeError as exc:
            _plog(f"DRO _read_response: JSONDecodeError on line head={line[:120]!r}; raising")
            raise

    def request(self, payload: dict) -> dict:
        if self.proc.stdin is None:
            raise RuntimeError("SAM3D worker stdin pipe missing")
        cmd = payload.get("cmd")
        _plog(f"DRO request: sending cmd={cmd!r} dst_dir={payload.get('dst_dir')!r}")
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        _plog("DRO request: stdin flushed; awaiting response")
        resp = self._read_response()
        _plog(f"DRO request: response received ok={resp.get('ok')!r}")
        if not resp.get("ok"):
            raise RuntimeError(f"SAM3D worker error: {resp.get('error')}")
        return resp


def _get_worker(env_name: str, overlay_ckpt: Optional[str]) -> _Sam3DWorkerClient:
    global _GLOBAL_WORKER
    if _GLOBAL_WORKER is None:
        _GLOBAL_WORKER = _Sam3DWorkerClient(env_name, overlay_ckpt)
    return _GLOBAL_WORKER


def _resolve_source_obj_dir(mask_source_dir: Path, obj_id: str) -> Path:
    obj_i = int(obj_id)
    candidates = [
        mask_source_dir / str(obj_i - 1),
        mask_source_dir / str(obj_i),
    ]
    for cand in candidates:
        if (cand / "raw_mask.jpg").exists():
            return cand
    raise FileNotFoundError(
        f"raw_mask.jpg not found for obj_id={obj_id}; tried "
        + ", ".join(str(c / "raw_mask.jpg") for c in candidates)
    )


def _read_mask(mask_path: Path, target_hw: tuple[int, int]) -> np.ndarray:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise RuntimeError(f"failed to read mask: {mask_path}")
    h, w = target_hw
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return (mask > 127).astype(np.uint8)


def _read_phrase(obj_dir: Path) -> str:
    for p in sorted(obj_dir.glob("phrase_*.txt")):
        try:
            txt = p.read_text().strip()
            return txt or p.stem.replace("phrase_", "").replace("_", " ")
        except Exception:
            return p.stem.replace("phrase_", "").replace("_", " ")
    return "object"


def _standard_l2c_to_fitter_payload(l2c: np.ndarray) -> dict:
    l2c = np.asarray(l2c, dtype=np.float64)
    RS = l2c[:3, :3]
    scale = np.linalg.norm(RS, axis=0)
    scale = np.where(scale < 1e-12, 1.0, scale)
    R = RS / scale.reshape(1, 3)
    T = l2c[:3, 3]
    return {
        "rotation": R.astype(np.float32),
        "translation": T.astype(np.float32),
        "scale_xyz": scale.astype(np.float32),
        "l2c_transform": l2c.astype(np.float32),
    }


def _aabb_corners(bounds: np.ndarray) -> np.ndarray:
    lo = np.asarray(bounds[0], dtype=np.float64)
    hi = np.asarray(bounds[1], dtype=np.float64)
    return np.asarray(
        [
            [lo[0], lo[1], lo[2]],
            [lo[0], lo[1], hi[2]],
            [lo[0], hi[1], lo[2]],
            [lo[0], hi[1], hi[2]],
            [hi[0], lo[1], lo[2]],
            [hi[0], lo[1], hi[2]],
            [hi[0], hi[1], lo[2]],
            [hi[0], hi[1], hi[2]],
        ],
        dtype=np.float64,
    )


def _mesh_oobb(mesh: trimesh.Trimesh) -> dict:
    try:
        box = mesh.bounding_box_oriented
        points = np.asarray(box.vertices, dtype=np.float64)
        center = np.asarray(box.centroid, dtype=np.float64)
        extents = np.asarray(box.extents, dtype=np.float64)
        method = "oriented"
    except Exception:
        bounds = np.asarray(mesh.bounds, dtype=np.float64)
        points = _aabb_corners(bounds)
        center = points.mean(axis=0)
        extents = bounds[1] - bounds[0]
        method = "aabb_fallback"
    return {
        "points": points,
        "center": center,
        "extents": extents,
        "method": method,
    }


def _symmetric_nearest_rms(src_pts: np.ndarray, dst_pts: np.ndarray) -> float:
    src = np.asarray(src_pts, dtype=np.float64).reshape(-1, 3)
    dst = np.asarray(dst_pts, dtype=np.float64).reshape(-1, 3)
    if len(src) == 0 or len(dst) == 0:
        return float("nan")
    d2 = np.sum((src[:, None, :] - dst[None, :, :]) ** 2, axis=2)
    vals = np.concatenate([np.min(d2, axis=1), np.min(d2, axis=0)], axis=0)
    return float(np.sqrt(np.mean(vals)))


def _fit_oobb_translation_to_target(
    source_mesh: trimesh.Trimesh,
    target_mesh: trimesh.Trimesh,
) -> tuple[np.ndarray, dict]:
    """Translation-only OOBB fit.

    With translation as the only degree of freedom, the least-squares fit of
    corresponding OOBB samples has a closed-form solution: align OOBB centers.
    We still report symmetric nearest-corner RMS before/after as a sanity check.
    """
    src = _mesh_oobb(source_mesh)
    tgt = _mesh_oobb(target_mesh)
    delta = np.asarray(tgt["center"] - src["center"], dtype=np.float64)
    before = _symmetric_nearest_rms(src["points"], tgt["points"])
    after = _symmetric_nearest_rms(src["points"] + delta.reshape(1, 3), tgt["points"])
    return delta, {
        "enabled": True,
        "method": "translation_oobb_center_lsq",
        "source_oobb_method": src["method"],
        "target_oobb_method": tgt["method"],
        "translation_delta": delta.tolist(),
        "translation_norm": float(np.linalg.norm(delta)),
        "source_center_before": src["center"].tolist(),
        "target_center": tgt["center"].tolist(),
        "source_center_after": (src["center"] + delta).tolist(),
        "source_extents": src["extents"].tolist(),
        "target_extents": tgt["extents"].tolist(),
        "corner_chamfer_rms_before": before,
        "corner_chamfer_rms_after": after,
    }


def _draw_contact_hints(base_mask: np.ndarray, pixels: list[tuple[int, int]], radius: int) -> np.ndarray:
    out = base_mask.copy().astype(np.uint8)
    for x, y in pixels:
        cv2.circle(out, (int(x), int(y)), int(radius), 1, thickness=-1)
    return out


def _overlay_mask(rgb: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    out = rgb.copy()
    m = mask > 0
    if np.any(m):
        out[m] = (0.45 * out[m].astype(np.float32) + 0.55 * np.array(color, dtype=np.float32)).astype(np.uint8)
    return out


def _crop_to_mask_union(img: np.ndarray, *masks: np.ndarray, pad_frac: float = 0.18) -> np.ndarray:
    union = np.zeros(img.shape[:2], dtype=bool)
    for m in masks:
        union |= np.asarray(m) > 0
    if not np.any(union):
        return img.copy()
    ys, xs = np.where(union)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    pad = int(max(16, pad_frac * max(y1 - y0, x1 - x0)))
    y0 = max(0, y0 - pad)
    x0 = max(0, x0 - pad)
    y1 = min(img.shape[0], y1 + pad)
    x1 = min(img.shape[1], x1 + pad)
    return img[y0:y1, x0:x1].copy()


class InlineResampleRuntime:
    def __init__(
        self,
        scene_dir: Path,
        mask_source_dir: Path,
        output_exp_dir: Path,
        config: ResampleIntegrationConfig,
        verbose: bool = True,
    ):
        self.scene_dir = Path(scene_dir)
        self.mask_source_dir = Path(mask_source_dir)
        self.output_exp_dir = Path(output_exp_dir)
        self.cfg = config
        self.verbose = verbose

        input_path = self.scene_dir / "images" / "0" / "input.png"
        if not input_path.exists():
            raise FileNotFoundError(f"input image not found: {input_path}")
        self.input_path = input_path
        self.img_cv2 = cv2.imread(str(input_path))
        if self.img_cv2 is None:
            raise RuntimeError(f"failed to read input image: {input_path}")
        self.img_cv2 = self.img_cv2[..., ::-1]
        self.img_h, self.img_w = self.img_cv2.shape[:2]

        if self.cfg.mode != "dro":
            raise ValueError(f"unsupported resample mode: {self.cfg.mode} (only 'dro')")

        self.depth_path = _find_depth_path(self.scene_dir)
        self.depth_intrinsics = np.load(str(self.depth_path))["intrinsics"].reshape(3, 3).astype(np.float64)
        self.worker = _get_worker(self.cfg.sam3d_env, self.cfg.ss_generator_overlay_ckpt)
        if self.verbose:
            print(
                f"[SEQ][resample] mode={self.cfg.mode} worker ready "
                f"(env={self.cfg.sam3d_env}, depth={self.depth_path.name})"
            )

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)

    def _project_points(self, pts_p3d: np.ndarray, fallback_mask: np.ndarray) -> list[tuple[int, int]]:
        intr = np.asarray(self.depth_intrinsics, dtype=np.float64).reshape(3, 3).copy()
        if intr[0, 0] < 10.0:
            intr[0, :] *= fallback_mask.shape[1]
            intr[1, :] *= fallback_mask.shape[0]

        F = np.diag([-1.0, -1.0, 1.0, 1.0])
        pts = np.asarray(pts_p3d, dtype=np.float64).reshape(-1, 3)
        pts_h = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float64)])
        pts_cv = (F @ pts_h.T).T[:, :3]
        z = pts_cv[:, 2]
        valid = z > 1e-8
        uv = (intr @ pts_cv.T).T
        uv = uv[:, :2] / (uv[:, 2:3] + 1e-8)
        valid &= (uv[:, 0] >= 0) & (uv[:, 0] < fallback_mask.shape[1])
        valid &= (uv[:, 1] >= 0) & (uv[:, 1] < fallback_mask.shape[0])

        pixels = [(int(round(x)), int(round(y))) for x, y in uv[valid]]
        if pixels:
            return pixels

        ys, xs = np.where(fallback_mask > 0)
        if len(xs) == 0:
            raise RuntimeError("cannot place contact hint: original mask is empty")
        bottom_y = int(ys.max())
        bottom_x = int(np.median(xs[ys == bottom_y])) if np.any(ys == bottom_y) else int(np.median(xs))
        return [(bottom_x, bottom_y)]

    def _lowest_points(
        self,
        mesh_path: Path,
        l2c_initial: np.ndarray,
        l2c_settled: np.ndarray,
        gravity_p3d: np.ndarray,
    ) -> np.ndarray:
        mesh = trimesh.load(str(mesh_path), force="mesh", process=False)
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        M = np.asarray(l2c_settled, dtype=np.float64) @ np.linalg.inv(np.asarray(l2c_initial, dtype=np.float64))
        verts_h = np.hstack([verts, np.ones((verts.shape[0], 1), dtype=np.float64)])
        posed = (M @ verts_h.T).T[:, :3]

        g = np.asarray(gravity_p3d, dtype=np.float64)
        g = g / (np.linalg.norm(g) + 1e-12)
        heights = posed @ (-g)
        min_h = float(heights.min())
        max_h = float(heights.max())
        cutoff = min_h + (max_h - min_h) * (float(self.cfg.height_pct) / 100.0)
        idx = np.where(heights <= cutoff)[0]
        if len(idx) == 0:
            idx = np.array([int(np.argmin(heights))])
        return posed[idx]

    def _dump_mask_debug(
        self,
        dst_dir: Path,
        cond_mask: np.ndarray,
        crop_mask: np.ndarray,
        obj_id: str,
        phrase: str,
    ) -> None:
        dst_dir.mkdir(parents=True, exist_ok=True)
        cond_overlay = _overlay_mask(self.img_cv2, cond_mask, (255, 215, 0))
        crop_overlay = _overlay_mask(self.img_cv2, crop_mask, (0, 220, 255))
        union_overlay = _overlay_mask(cond_overlay, crop_mask, (0, 220, 255))

        panels = np.concatenate([self.img_cv2, cond_overlay, crop_overlay, union_overlay], axis=1)
        crop_panels = _crop_to_mask_union(panels, np.tile(cond_mask, (1, 4)), np.tile(crop_mask, (1, 4)))
        cv2.imwrite(str(dst_dir / "rgb_mask_full.png"), panels[..., ::-1])
        cv2.imwrite(str(dst_dir / "rgb_mask_crop.png"), crop_panels[..., ::-1])
        cv2.imwrite(str(dst_dir / "rgb_cond_mask_full.png"), cond_overlay[..., ::-1])
        cv2.imwrite(str(dst_dir / "rgb_cond_mask_crop.png"), _crop_to_mask_union(cond_overlay, cond_mask)[..., ::-1])
        cv2.imwrite(str(dst_dir / "rgb_contact_crop_mask_full.png"), crop_overlay[..., ::-1])
        cv2.imwrite(str(dst_dir / "rgb_contact_crop_mask_crop.png"), _crop_to_mask_union(crop_overlay, crop_mask)[..., ::-1])
        with open(dst_dir / "mask_debug_meta.json", "w") as f:
            json.dump(
                {
                    "obj_id": obj_id,
                    "phrase": phrase,
                    "panels": ["rgb", "cond_mask_overlay_yellow", "contact_crop_mask_overlay_cyan", "union_overlay"],
                    "cond_mask_pixels": int(cond_mask.sum()),
                    "crop_mask_pixels": int(crop_mask.sum()),
                },
                f,
                indent=2,
            )

    def _finalize_sam3d_output(
        self,
        *,
        sam_out: Path,
        output_final_dir: Path,
        obj_id: str,
        obj_name: str,
        input_glb_path: Path,
        stretch_result,
        gate_info: Optional[dict],
        reason: str,
        cond_mask: Optional[np.ndarray] = None,
    ) -> ResampleIntegrationResult:
        obj_dir = Path(output_final_dir) / str(obj_id)
        obj_dir.mkdir(parents=True, exist_ok=True)
        dst_glb = obj_dir / "optimized_mesh.glb"
        dst_pkl = obj_dir / "optimized_transform.pkl"

        mesh = trimesh.load(str(sam_out / "sam3d.glb"), force="mesh", process=False)
        l2c = load_l2c_from_pkl(sam_out / "transforms.pkl")
        if l2c is None:
            raise RuntimeError(f"could not load SAM3D transform: {sam_out / 'transforms.pkl'}")

        post_align_mode = str(getattr(self.cfg, "post_align_mode", "oobb")).lower()
        oobb_alignment: dict = {"enabled": False, "reason": "disabled"}

        if post_align_mode != "oobb":
            raise ValueError(f"unsupported post_align_mode={post_align_mode!r} (only 'oobb')")
        if bool(self.cfg.align_oobb_translation):
            target_glb = getattr(stretch_result, "stretched_glb_path", None)
            if target_glb is not None and Path(target_glb).exists():
                target_mesh = trimesh.load(str(target_glb), force="mesh", process=False)
                delta, oobb_alignment = _fit_oobb_translation_to_target(mesh, target_mesh)
                if np.isfinite(delta).all() and float(np.linalg.norm(delta)) > 0.0:
                    mesh = mesh.copy()
                    mesh.vertices = np.asarray(mesh.vertices, dtype=np.float64) + delta.reshape(1, 3)
                    l2c = np.asarray(l2c, dtype=np.float64).copy()
                    l2c[:3, 3] += delta
                mesh.export(str(sam_out / "sam3d_oobb_aligned.glb"))
                with open(sam_out / "oobb_alignment.json", "w") as f:
                    json.dump(oobb_alignment, f, indent=2)
                self._log(
                    f"  [resample:{self.cfg.mode}] {obj_name}: OOBB translation fit "
                    f"|Δ|={oobb_alignment.get('translation_norm', 0.0):.4f}m "
                    f"rms={oobb_alignment.get('corner_chamfer_rms_before')}→"
                    f"{oobb_alignment.get('corner_chamfer_rms_after')}"
                )
            else:
                oobb_alignment = {
                    "enabled": False,
                    "reason": "missing_stretched_target_glb",
                    "target_glb": str(target_glb) if target_glb else None,
                }
        mesh.export(str(dst_glb))
        with open(dst_pkl, "wb") as f:
            pickle.dump(_standard_l2c_to_fitter_payload(l2c), f)

        stale_world = obj_dir / "coacd_world"
        if stale_world.exists():
            import shutil

            shutil.rmtree(stale_world, ignore_errors=True)
        copy_physical_properties_sibling(Path(input_glb_path).parent, obj_dir)

        payload = _standard_l2c_to_fitter_payload(l2c)
        stretch_result.R_new = payload["rotation"].astype(np.float64)
        stretch_result.T_new = payload["translation"].astype(np.float64)
        stretch_result.s_new = payload["scale_xyz"].astype(np.float64)
        stretch_result.l2c_new = np.asarray(l2c, dtype=np.float64)
        stretch_result.stretched_glb_path = dst_glb
        stretch_result.stretched_pkl_path = dst_pkl
        extra_update = {
            "resample_integration": True,
            "resample_mode": self.cfg.mode,
            "resample_used": True,
            "resample_sam3d_output_dir": str(sam_out),
            "resample_vlm_gate": gate_info,
            "resample_oobb_alignment": oobb_alignment,
            "resample_post_align_mode": post_align_mode,
        }
        stretch_result.extra.update(extra_update)
        self._log(f"  [resample:{self.cfg.mode}] {obj_name}: used SAM3D output ({sam_out})")
        return ResampleIntegrationResult(
            attempted=True,
            used=True,
            reason=reason,
            sam3d_output_dir=sam_out,
            vlm_gate=gate_info,
            oobb_alignment=oobb_alignment,
            mode=self.cfg.mode,
        )

    def try_resample(
        self,
        obj_id: str,
        obj_name: str,
        input_glb_path: Path,
        input_pkl_path: Path,
        l2c_initial: np.ndarray,
        l2c_settled_1: np.ndarray,
        gravity_p3d: np.ndarray,
        output_final_dir: Path,
        stretch_result,
    ) -> ResampleIntegrationResult:
        source_obj_dir = _resolve_source_obj_dir(self.mask_source_dir, obj_id)
        cond_mask = _read_mask(source_obj_dir / "raw_mask.jpg", (self.img_h, self.img_w))
        phrase = _read_phrase(source_obj_dir)
        lowest_pts = self._lowest_points(input_glb_path, l2c_initial, l2c_settled_1, gravity_p3d)
        pixels = self._project_points(lowest_pts, cond_mask)
        crop_mask = _draw_contact_hints(cond_mask, pixels, self.cfg.hint_radius)

        stretch_meta = {
            "bucket": stretch_result.rotation_bucket,
            "rotation_angle_deg": stretch_result.rotation_angle_deg,
            "D_gravity": stretch_result.D_gravity,
            "gravity_ratio": stretch_result.gravity_ratio,
            "lateral_displacement": stretch_result.lateral_displacement,
            "scale_adjusted": stretch_result.scale_adjusted,
            "adjusted_axis": stretch_result.adjusted_axis,
            "delta_s": stretch_result.delta_s,
        }
        gate_info = {"enabled": False, "pass": True, "reason": "vlm_gate_off"}

        sam_out = self.output_exp_dir / "sam3d_dro_resample" / "0" / f"obj_{obj_id}"
        sam_out.mkdir(parents=True, exist_ok=True)
        if self.cfg.debug_dumps:
            self._dump_mask_debug(sam_out / "mask_debug", cond_mask, crop_mask, obj_id, phrase)
        cond_mask_path = sam_out / "cond_mask_raw.jpg"
        crop_mask_path = sam_out / "crop_mask_contact.jpg"
        cv2.imwrite(str(cond_mask_path), (cond_mask * 255).astype(np.uint8))
        cv2.imwrite(str(crop_mask_path), (crop_mask * 255).astype(np.uint8))
        with open(sam_out / "resample_input_meta.json", "w") as f:
            json.dump(
                {
                    "obj_id": obj_id,
                    "obj_name": obj_name,
                    "source_obj_dir": str(source_obj_dir),
                    "input_glb_path": str(input_glb_path),
                    "input_pkl_path": str(input_pkl_path),
                    "hint_radius": self.cfg.hint_radius,
                    "height_pct": self.cfg.height_pct,
                    "num_lowest_points": int(len(lowest_pts)),
                    "num_projected_pixels": int(len(pixels)),
                    "vlm_gate": gate_info,
                    "stretch_meta": stretch_meta,
                },
                f,
                indent=2,
            )

        if self.worker is None:
            raise RuntimeError("DRO SAM3D worker is not initialized")
        resp = self.worker.request(
            {
                "cmd": "resample",
                "scene_dir": str(self.scene_dir),
                "input_path": str(self.input_path),
                "depth_path": str(self.depth_path),
                "dst_dir": str(sam_out),
                "cond_mask_path": str(cond_mask_path),
                "crop_mask_path": str(crop_mask_path),
                "phrase": phrase,
                "seed": int(self.cfg.seed),
                "simplify_mesh": bool(self.cfg.simplify_mesh),
            }
        )
        if not resp.get("ok"):
            raise RuntimeError(f"SAM3D inline resampling failed for obj_id={obj_id}")

        return self._finalize_sam3d_output(
            sam_out=sam_out,
            output_final_dir=output_final_dir,
            obj_id=obj_id,
            obj_name=obj_name,
            input_glb_path=input_glb_path,
            stretch_result=stretch_result,
            gate_info=gate_info,
            reason="sam3d_resampled",
            cond_mask=cond_mask,
        )
