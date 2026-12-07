"""
Single source-of-truth for collision-cache metadata schema and verification.

Two cache types share this module:

1. Canonical cache (`{scene}/stage2_input*/vhacd_cache*/{obj_id}_t{thr}/`)
   — Convex parts in canonical (l2c-inverse) space, keyed by source
   `meshes/{i}/sam3d.glb` + `transforms.pkl`.

2. Coacd_world cache (`{scene}/.../final/{i}/coacd_world/`)
   — Convex parts in world space, keyed by `optimized_mesh.glb` +
   `optimized_transform.pkl` of the same `final/` dir.

Both record `(mesh_path, mesh_md5)` and optional `(transform_path,
transform_md5)` in `meta.json`. Verify mechanism is identical (re-hash the
files at recorded paths and compare to recorded MD5s); the SEMANTIC
difference (canonical vs world) is the caller's responsibility — fail
mode determines whether to re-precompute (canonical) or re-promote (world).

Schema version 3: `(mesh_md5, transform_md5)` field names with strict
verify; meta files with a version below 3 are rejected (cache recomputed).
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Optional, Tuple


CACHE_SCHEMA_VERSION = 3


def _file_md5(path: Path, chunk_size: int = 1 << 20) -> str:
    """Return MD5 hex of a file's raw bytes (streamed)."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _compute_source_md5(
    glb_path: Path, pkl_path: Optional[Path]
) -> Tuple[str, Optional[str]]:
    """Compute MD5 of the source GLB and its companion transforms pkl.

    Returns (glb_md5, pkl_md5). pkl_md5 is None iff the pkl path is
    None or doesn't exist — caller is responsible for deciding whether
    a missing pkl is acceptable.
    """
    glb_md5 = _file_md5(Path(glb_path))
    pkl_md5 = _file_md5(Path(pkl_path)) if pkl_path and Path(pkl_path).exists() else None
    return glb_md5, pkl_md5


def _verify_meta_sources(meta: dict) -> bool:
    """Strict verify (v3-only).

    Returns True iff:
    - meta version == 3
    - mesh_path is set, file exists, MD5 matches recorded mesh_md5
    - transform_path/transform_md5 are EITHER both None (transform not
      bound) OR both set and the file matches recorded transform_md5

    Any missing/null mesh field, version mismatch, or partially-bound
    transform pair → False (forces upstream regen).
    """
    if meta.get("version") != CACHE_SCHEMA_VERSION:
        return False

    mesh_path = meta.get("mesh_path")
    mesh_md5 = meta.get("mesh_md5")
    if not mesh_path or not mesh_md5:
        return False
    p = Path(mesh_path)
    if not p.exists():
        return False
    try:
        if _file_md5(p) != mesh_md5:
            return False
    except OSError:
        return False

    transform_path = meta.get("transform_path")
    transform_md5 = meta.get("transform_md5")
    # Both-None is legitimate (caller didn't bind a transform).
    # Both-set is required when binding. Anything else = malformed.
    if transform_path is None and transform_md5 is None:
        return True
    if transform_path is None or transform_md5 is None:
        return False
    tp = Path(transform_path)
    if not tp.exists():
        return False
    try:
        return _file_md5(tp) == transform_md5
    except OSError:
        return False


def write_meta_dict(
    mesh_path: Path,
    transform_path: Optional[Path],
    *,
    extra: Optional[dict] = None,
) -> dict:
    """Build a v3 meta dict from a (mesh, transform) pair.

    Computes MD5s. transform_path may be None (or a non-existent path) —
    both transform fields will be set to None in that case.

    `extra` lets callers append cache-type-specific fields (e.g.
    `num_parts`, `threshold`, `space`, `outer_shell_only`).
    """
    mesh_path_abs = Path(mesh_path).resolve()
    try:
        mesh_md5 = _file_md5(mesh_path_abs)
    except OSError:
        mesh_md5 = None

    transform_path_abs: Optional[Path] = None
    transform_md5: Optional[str] = None
    if transform_path is not None:
        tp = Path(transform_path)
        if tp.exists():
            try:
                transform_path_abs = tp.resolve()
                transform_md5 = _file_md5(transform_path_abs)
            except OSError:
                transform_path_abs = None
                transform_md5 = None

    meta = {
        "version": CACHE_SCHEMA_VERSION,
        "mesh_path": str(mesh_path_abs),
        "mesh_md5": mesh_md5,
        "transform_path": str(transform_path_abs) if transform_path_abs else None,
        "transform_md5": transform_md5,
    }
    if extra:
        meta.update(extra)
    return meta


def invalidate_collider_cache(obj_dir: Path) -> None:
    """Delete `obj_dir/coacd_world/` if it exists.

    Call this anywhere `optimized_mesh.glb` is (re)written WITHOUT a
    matching delta-promote — keeps the mesh↔collider pair consistent.
    """
    world_dir = Path(obj_dir) / "coacd_world"
    if world_dir.exists():
        shutil.rmtree(world_dir, ignore_errors=True)
