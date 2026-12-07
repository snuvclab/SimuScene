"""
Collision-cache promotion helper for the fitter.

Promotes canonical-space CoACD/VHACD parts (precomputed by sim's
precompute_{coacd,vhacd}.py — meta.json records absolute paths + MD5 of
the source sam3d.glb + transforms.pkl) into world-space coacd_world/
alongside final/{obj_id}/optimized_mesh.glb. The simulator's
`load_world_parts_if_fresh` then hits this fast-path directly: it
self-validates against final/'s mesh+pkl MD5 and never needs to know
which source the canonical cache was originally keyed by.

Verify + schema constants are imported from ``simuscene/common/cache_meta.py`` so the
fitter, the simulator's decomposer modules, and any baseline-eval flow
all agree on what "fresh" means.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root (for simuscene.*)
from simuscene.common.cache_meta import (  # noqa: E402
    _verify_meta_sources,
    write_meta_dict,
)


def _load_cached_canonical_parts(cache_dir: Path) -> Optional[List[trimesh.Trimesh]]:
    """Load canonical-space parts only if meta's recorded sources are
    still on disk and unchanged."""
    meta_path = cache_dir / "meta.json"
    if not meta_path.exists():
        return None
    with open(meta_path, "r") as f:
        meta = json.load(f)
    if meta.get("space") != "canonical":
        return None
    if not _verify_meta_sources(meta):
        return None
    num_parts = meta.get("num_parts", 0)
    parts: List[trimesh.Trimesh] = []
    for i in range(num_parts):
        part_path = cache_dir / f"part_{i:03d}.obj"
        if not part_path.exists():
            return None
        parts.append(trimesh.load(str(part_path), force="mesh"))
    return parts


def _apply_transform(vertices: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Match decomposer._apply_transform exactly (column-major homogeneous)."""
    ones = np.ones((vertices.shape[0], 1), dtype=vertices.dtype)
    homo = np.hstack([vertices, ones])
    return (transform @ homo.T).T[:, :3]


def _transform_part(part: trimesh.Trimesh, transform: np.ndarray) -> trimesh.Trimesh:
    new_verts = _apply_transform(part.vertices, transform)
    return trimesh.Trimesh(vertices=new_verts, faces=part.faces)


def _save_world_parts(
    obj_dir: Path,
    world_parts: List[trimesh.Trimesh],
    optimized_mesh_path: Path,
    optimized_transform_path: Optional[Path] = None,
) -> List[Path]:
    """Mirror of decomposer._save_world_parts. Records FINAL mesh + pkl
    paths/MD5s under obj_dir/coacd_world/meta.json so the sim's fast-path
    self-checks against final/{id}/ — never against the source mesh."""
    world_dir = obj_dir / "coacd_world"
    world_dir.mkdir(parents=True, exist_ok=True)
    part_paths = []
    for i, part in enumerate(world_parts):
        part_path = world_dir / f"part_{i:03d}.obj"
        part.export(str(part_path), file_type="obj")
        part_paths.append(part_path)

    meta = write_meta_dict(
        Path(optimized_mesh_path),
        Path(optimized_transform_path) if optimized_transform_path else None,
        extra={"num_parts": len(world_parts)},
    )
    with open(world_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    return part_paths


def promote_coacd_world_via_delta(
    src_obj_dir: Path,
    dst_obj_dir: Path,
    delta_world: np.ndarray,
    dst_mesh_path: Path,
    dst_transform_pkl: Optional[Path] = None,
) -> Tuple[bool, str]:
    """Mirror of decomposer.promote_coacd_world_via_delta. Re-bake
    src_obj_dir/coacd_world/part_*.obj via a world-space delta transform
    and dump under dst_obj_dir/coacd_world/.

        delta_world = l2c_new @ inv(l2c_old)
        v_world_new = delta_world @ v_world_old
    """
    import shutil
    src_world = Path(src_obj_dir) / "coacd_world"
    src_meta_path = src_world / "meta.json"
    if not src_meta_path.is_file():
        return False, f"src coacd_world meta missing at {src_world}"
    try:
        src_meta = json.loads(src_meta_path.read_text())
    except (OSError, json.JSONDecodeError) as e:
        return False, f"src coacd_world meta unreadable: {e}"
    num_parts = int(src_meta.get("num_parts", 0))
    if num_parts <= 0:
        return False, "src coacd_world has 0 parts"
    new_parts: List[trimesh.Trimesh] = []
    for i in range(num_parts):
        sp = src_world / f"part_{i:03d}.obj"
        if not sp.exists():
            return False, f"src part {sp.name} missing"
        try:
            p = trimesh.load(str(sp), force="mesh", process=False)
        except Exception as e:
            return False, f"failed to load {sp.name}: {e}"
        new_parts.append(_transform_part(p, delta_world))

    dst_world = Path(dst_obj_dir) / "coacd_world"
    if dst_world.exists():
        shutil.rmtree(dst_world, ignore_errors=True)
    _save_world_parts(
        Path(dst_obj_dir), new_parts, Path(dst_mesh_path),
        optimized_transform_path=dst_transform_pkl,
    )
    return True, f"promoted {num_parts} parts from {src_world}"


def promote_canonical_to_world(
    obj_dir: Path,
    optimized_mesh_path: Path,
    l2c: np.ndarray,
    src_glb: Path,
    src_pkl: Optional[Path],
    cache_dirs: List[Path],
    optimized_transform_path: Optional[Path] = None,
) -> Tuple[bool, str]:
    """Promote canonical parts → world parts under obj_dir/coacd_world/.

    The canonical cache is verified via meta-recorded source check (the
    cache's own meta.json is authoritative). The output coacd_world meta
    binds to FINAL's optimized_mesh.glb + optimized_transform.pkl so the
    runtime fast-path self-validates against the final/ directory.

    Args:
        obj_dir: final/{obj_id}/ directory.
        optimized_mesh_path: obj_dir/optimized_mesh.glb (must already exist).
        l2c: (4,4) canonical→world transform from optimized_transform.pkl.
        src_glb: Source sam3d.glb the canonical cache was keyed by — only
            needed for sanity / debug; verification uses cache meta itself.
        src_pkl: Source transforms.pkl (informational only, same as above).
        cache_dirs: Probe in order — primary first, then fallbacks.
        optimized_transform_path: obj_dir/optimized_transform.pkl. Recorded
            in coacd_world meta so a later l2c retune invalidates the fast
            path.

    Returns:
        (success, reason). On success, coacd_world/ is populated. On failure,
        coacd_world/ is left untouched (caller decides whether to clear).
    """
    if not src_glb.exists():
        return False, f"src_glb missing: {src_glb}"

    canonical_parts: Optional[List[trimesh.Trimesh]] = None
    used_dir: Optional[Path] = None
    for cache_dir in cache_dirs:
        canonical_parts = _load_cached_canonical_parts(cache_dir)
        if canonical_parts is not None:
            used_dir = cache_dir
            break

    if canonical_parts is None:
        probe_str = ", ".join(str(d) for d in cache_dirs)
        return False, f"cache miss (probed {probe_str})"

    world_parts = [_transform_part(p, l2c) for p in canonical_parts]
    _save_world_parts(
        obj_dir, world_parts, optimized_mesh_path,
        optimized_transform_path=optimized_transform_path,
    )
    return True, f"promoted from {used_dir}"
