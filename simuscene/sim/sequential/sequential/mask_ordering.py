"""Order objects by mask-lifted lowest-point height along gravity.

For each object, unproject its `raw_mask` pixels with the scene's MoGe depth
and pixel-space intrinsics (input camera = identity = P3D world), then take
the minimum projection onto `up_dir` as the object's "lowest point". Objects
are simulated in ascending order (bottom first), matching the resolver's
bottom-up convention.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple  # noqa: F401

import cv2
import numpy as np


@dataclass
class MaskLiftResult:
    obj_id: str                  # folder name (e.g., "1")
    height: float                # min(points @ up_dir), lower = processed earlier
    num_valid_pixels: int        # count of mask pixels with valid depth
    source: str                  # "mask_lift" or "bbox_bottom_fallback"


def _load_moge_depth(scene_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load MoGe depth + pixel-space intrinsics from `depths/0/depth.npz`.

    Returns:
        depth: (H, W) float32 metric depth.
        K: (3, 3) pixel-space intrinsics.
    """
    depth_path = scene_dir / "depths" / "0" / "depth.npz"
    if not depth_path.exists():
        raise FileNotFoundError(f"MoGe depth not found: {depth_path}")
    data = np.load(str(depth_path))
    depth = np.asarray(data["depth"], dtype=np.float32)
    K_norm = np.asarray(data["intrinsics"], dtype=np.float64)
    H, W = depth.shape
    K = K_norm.copy()
    K[0, 0] *= W
    K[1, 1] *= H
    K[0, 2] *= W
    K[1, 2] *= H
    return depth, K


def _resolve_mask_path(
    mask_source_dir: Path,
    obj_id: str,
    mask_filename: str = "raw_mask.jpg",
) -> Optional[Path]:
    """Resolve `raw_mask.jpg` for an object.

    Checks `{mask_source_dir}/{obj_id}/{mask_filename}` only — path resolution
    is the caller's responsibility.
    """
    p = mask_source_dir / str(obj_id) / mask_filename
    return p if p.exists() else None


def _unproject_mask_points(
    depth: np.ndarray,
    K: np.ndarray,
    mask: np.ndarray,
    depth_percentile_clip: float = 10.0,
) -> np.ndarray:
    """Return (N, 3) P3D-world points for valid (mask>0 AND depth>0) pixels.

    Camera is identity (P3D convention), so camera-frame == world-frame.

    Convention: MoGe gives us depth (Z along camera forward) and pixel-space
    intrinsics. Standard pinhole unprojection yields **OpenCV-camera-space**
    points (X-right, Y-down, Z-forward). P3D world space is
    **X-left, Y-up, Z-forward**, so we negate X and Y to convert — otherwise
    the resulting ``points @ up_dir`` is in a completely different half-space
    than the fitter's world mesh.

    ``depth_percentile_clip`` drops pixels whose depth falls in the bottom
    or top X% of the masked distribution. This guards against mask-boundary
    leakage onto the background/foreground. Pass 0.0 to disable.
    """
    H, W = depth.shape
    if mask.shape[:2] != (H, W):
        mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)
    valid = (mask > 127) & np.isfinite(depth) & (depth > 1e-6)
    ys, xs = np.where(valid)
    if xs.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    zs = depth[ys, xs].astype(np.float64)

    # Percentile clip on raw depth values. Leaves the middle (100-2*clip)%.
    if depth_percentile_clip > 0 and zs.size >= 20:
        lo = float(np.percentile(zs, depth_percentile_clip))
        hi = float(np.percentile(zs, 100.0 - depth_percentile_clip))
        keep = (zs >= lo) & (zs <= hi)
        if keep.any():
            ys = ys[keep]; xs = xs[keep]; zs = zs[keep]

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    # OpenCV unprojection → flip signs on X,Y to land in P3D world space.
    X = -((xs.astype(np.float64) - cx) / fx * zs)
    Y = -((ys.astype(np.float64) - cy) / fy * zs)
    Z = zs
    return np.stack([X, Y, Z], axis=-1)


def compute_order(
    scene_dir: Path,
    mask_source_dir: Path,
    dynamic_meshes,
    up_dir: np.ndarray,
    mask_filename: str = "raw_mask.jpg",
    verbose: bool = True,
    obj_id_to_mask_path: Optional[Dict[str, Path]] = None,
    depth_percentile_clip: float = 10.0,
) -> List[MaskLiftResult]:
    """Return dynamic_meshes re-ordered by lowest-point height ascending.

    Args:
        scene_dir: Scene root (contains `depths/0/depth.npz`).
        mask_source_dir: Directory holding per-object `raw_mask.jpg` (e.g.,
            `{scene}/{stage_stem}/meshes`). When ``obj_id_to_mask_path`` is
            not provided, the lookup falls back to
            ``{mask_source_dir}/{obj_id}/{mask_filename}`` — this works only
            when ``obj_id`` in ``final/`` equals the folder name in
            ``{mask_source_dir}``, i.e. GT mode. For NVS mode the caller MUST
            pass ``obj_id_to_mask_path`` (e.g. resolved via
            ``mesh_mapping.json``).
        dynamic_meshes: List of LoadedMesh (must have ``.glb_path``; its parent
            name is used as ``obj_id``).
        up_dir: (3,) unit up vector in P3D world.
        obj_id_to_mask_path: Explicit mapping ``obj_id → raw_mask.jpg`` path.
            Takes precedence over ``mask_source_dir`` when provided.
        depth_percentile_clip: Percentile (each tail) of depth values to drop
            when lifting the mask PCD. Guards against mask-boundary leakage.

    Falls back to bbox-bottom when mask/depth is unusable.
    Tie-breaks on obj_id lex order for determinism.
    """
    try:
        depth, K = _load_moge_depth(scene_dir)
    except Exception as e:
        if verbose:
            print(f"  [mask_ordering] depth load failed ({e}); falling back to bbox-bottom")
        depth, K = None, None

    results: List[MaskLiftResult] = []
    up = np.asarray(up_dir, dtype=np.float64)

    for mesh in dynamic_meshes:
        # obj_id = folder name holding optimized_mesh.glb (e.g., "1").
        obj_id = Path(mesh.glb_path).parent.name

        height: Optional[float] = None
        source = "bbox_bottom_fallback"
        num_valid = 0

        if depth is not None:
            mask_path: Optional[Path] = None
            if obj_id_to_mask_path is not None:
                mp = obj_id_to_mask_path.get(obj_id)
                if mp is not None and Path(mp).exists():
                    mask_path = Path(mp)
            if mask_path is None:
                mask_path = _resolve_mask_path(mask_source_dir, obj_id, mask_filename)
            if mask_path is not None:
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if mask is not None:
                    pts = _unproject_mask_points(
                        depth, K, mask,
                        depth_percentile_clip=depth_percentile_clip,
                    )
                    if pts.shape[0] > 0:
                        height = float(np.min(pts @ up))
                        source = "mask_lift"
                        num_valid = int(pts.shape[0])

        if height is None:
            # Fallback: bbox bottom along up_dir (existing resolver convention).
            height = float(np.dot(mesh.bounding_box_min, up))
            if verbose:
                print(f"  [mask_ordering] {mesh.name}: using bbox bottom h={height:.4f}")

        results.append(MaskLiftResult(
            obj_id=obj_id,
            height=height,
            num_valid_pixels=num_valid,
            source=source,
        ))

    results.sort(key=lambda r: (r.height, r.obj_id))
    if verbose:
        print("  [mask_ordering] order (bottom→top):")
        for r in results:
            print(f"    obj_id={r.obj_id}  h={r.height:+.4f}  src={r.source}  px={r.num_valid_pixels}")
    return results
