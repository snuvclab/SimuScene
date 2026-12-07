"""
Convex decomposition for MuJoCo collision geometry.
MuJoCo uses convex hulls for all mesh collision — concave meshes must be
decomposed into multiple convex parts.

Uses CoACD (Approximate Convex Decomposition) as default method.
Results are cached alongside source meshes for reuse across iterations.

Cache design (see ``simuscene/common/cache_meta.py`` for schema + verify):
  - Cache key = file MD5 of source GLB + companion transforms pkl.
  - Precompute runs on the "meshes variant" source
    (e.g., meshes_resampled/{id}/sam3d.glb + transforms.pkl). The resulting
    canonical-space parts are shared with sim/eval, which operate on
    final/{id}/optimized_mesh.glb. The canonical parts are transformed to
    world space via the optimized l2c_transform at load time.
  - Runtime fast path: sim/eval prefers final/{id}/coacd_world/ directly if
    its self-recorded MD5 matches the current optimized_mesh.glb. This avoids
    recomputing world-space OBJs on every run.
"""

import json
import shutil
import sys
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # repo root (for simuscene.*)
from simuscene.common.cache_meta import (  # noqa: E402
    _verify_meta_sources,
    write_meta_dict,
)


def _get_cache_dir(
    mesh_path: Path,
    threshold: float,
    precompute_dir: Optional[Path] = None,
    cache_obj_id: Optional[str] = None,
    cache_dir_name: str = "coacd_cache",
) -> Path:
    """Get the cache directory for decomposition results.

    Uses a scene-level shared directory so that CoACD results are reused across
    pipeline iterations (where meshes are rigidly transformed but topology-identical).
    Cache dir: {scene}/stage2_input/{cache_dir_name}/{obj_id}_t{threshold}/
    Falls back to alongside-mesh caching if the expected directory structure isn't found.

    Args:
        cache_obj_id: Override the object ID used in cache key.
            Useful when precomputing from meshes/ (0-indexed) but caching
            with final/ keys (1-indexed in NVS mode).
        cache_dir_name: Name of the cache directory under stage2_input/.
            Use "coacd_cache_mv" for meshes_mv to avoid collisions with meshes.
    """
    obj_id = cache_obj_id or mesh_path.parent.name

    if precompute_dir is not None:
        return precompute_dir / f"{obj_id}_t{threshold:.3f}"

    # Try to find scene-level cache dir by walking up from mesh path
    # Expected: .../stage2_input/.../final/{obj_id}/mesh.glb
    #       or: .../stage2_input/meshes/{obj_id}/sam3d.glb
    try:
        p = mesh_path.parent
        for _ in range(6):  # at most 6 levels up
            p = p.parent
            if p.name.startswith("stage2_input"):
                scene_cache = p / cache_dir_name
                return scene_cache / f"{obj_id}_t{threshold:.3f}"
    except Exception:
        pass

    # Fallback: cache alongside source mesh
    return mesh_path.parent / cache_dir_name / f"{mesh_path.stem}_t{threshold:.3f}"


def _load_cached_decomposition(cache_dir: Path) -> Optional[List[trimesh.Trimesh]]:
    """Load canonical-space convex parts from cache_dir if its meta.json
    still references unchanged source files. Single verification path.
    """
    meta_path = cache_dir / "meta.json"
    if not meta_path.exists():
        return None
    try:
        with open(meta_path, "r") as f:
            meta = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    if meta.get("space") != "canonical":
        print(f"  [CoACD] Rejecting old world-space cache at {cache_dir}")
        return None
    if not _verify_meta_sources(meta):
        print(
            f"  [CoACD] Cache source verify failed at {cache_dir} "
            f"(version={meta.get('version')} mesh={meta.get('mesh_path')} "
            f"md5={meta.get('mesh_md5')}). Rejecting."
        )
        return None
    num_parts = meta.get("num_parts", 0)
    parts = []
    for i in range(num_parts):
        part_path = cache_dir / f"part_{i:03d}.obj"
        if not part_path.exists():
            return None
        parts.append(trimesh.load(str(part_path), force="mesh"))
    return parts


def _save_decomposition(
    cache_dir: Path,
    parts: List[trimesh.Trimesh],
    source_glb_path: Path,
    source_pkl_path: Optional[Path],
    threshold: float,
    used_outer_shell: bool = False,
) -> List[Path]:
    """Save decomposition results to cache. Meta records absolute (path,
    md5) for each source file — see _verify_meta_sources.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)

    part_paths = []
    for i, part in enumerate(parts):
        part_path = cache_dir / f"part_{i:03d}.obj"
        part.export(str(part_path), file_type="obj")
        part_paths.append(part_path)

    meta = write_meta_dict(
        Path(source_glb_path),
        Path(source_pkl_path) if source_pkl_path else None,
        extra={
            "threshold": threshold,
            "num_parts": len(parts),
            "space": "canonical",
            "outer_shell_only": used_outer_shell,
        },
    )
    with open(cache_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    return part_paths


def get_cache_meta(
    mesh_path: Path,
    threshold: float,
    precompute_dir: Optional[Path] = None,
    cache_obj_id: Optional[str] = None,
    cache_dir_name: str = "coacd_cache",
) -> Optional[dict]:
    """Read meta.json from cache dir for a given mesh. Returns None if not found."""
    cache_dir = _get_cache_dir(Path(mesh_path), threshold, precompute_dir, cache_obj_id, cache_dir_name)
    meta_path = cache_dir / "meta.json"
    if not meta_path.exists():
        return None
    with open(meta_path, "r") as f:
        return json.load(f)


def decompose_mesh(
    mesh_or_path,
    threshold: float = 0.05,
    max_convex_hull: int = -1,
    precompute_dir: Optional[Path] = None,
    force_recompute: bool = False,
    l2c_transform: Optional[np.ndarray] = None,
    require_cache: bool = False,
    cache_obj_id: Optional[str] = None,
    cache_dir_name: str = "coacd_cache",
    transform_pkl: Optional[Path] = None,
    save_world_parts: bool = True,
    fallback_thresholds: Optional[List[float]] = None,
    skip_save_canonical_cache: bool = False,
) -> Tuple[List[trimesh.Trimesh], List[Path]]:
    """
    Decompose a mesh into convex parts using CoACD.

    Cache contract (schema v3, file-MD5 keyed; see simuscene/common/cache_meta.py):
      - One verification model: meta.json records (path, md5) for each
        source file. Fresh ⇔ each recorded file still has the recorded MD5.
      - Sim/eval can hit a cache that precompute populated for a different
        file (e.g. cache built from meshes_variant/{id}/sam3d.glb is reused
        when decomposing final/{id}/optimized_mesh.glb): the verification
        runs against meta's recorded source, not against the decomposed
        file. As long as the recorded source is intact, the cache is valid.

    If l2c_transform is provided, CoACD runs on the canonical-space mesh
    (inverse-transformed) and the results are cached in canonical space.
    The cached canonical parts are transformed to world space via
    l2c_transform and dumped to {mesh_dir}/coacd_world/ for the runtime
    fast-path.

    Args:
        mesh_or_path: trimesh.Trimesh or Path to mesh file
        threshold: CoACD threshold (or VHACD resolution when >1)
        precompute_dir: Optional shared cache directory override
        force_recompute: Force recomputation even if cached
        l2c_transform: Optional (4,4) canonical->world transform
        require_cache: Raise if cache miss (for eval scripts)
        transform_pkl: Companion pkl for `mesh_or_path`. Both sides share it:
            - on cache write: bound into canonical-cache meta as the source pkl
            - on world dump: bound into coacd_world meta as the runtime pkl
        save_world_parts: If True, dump world-space OBJs next to mesh_path.

    Returns:
        (parts, part_paths): World-space convex parts and their file paths
    """
    # Load mesh if path given
    if isinstance(mesh_or_path, (str, Path)):
        mesh_path = Path(mesh_or_path)
        mesh = trimesh.load(str(mesh_path), force="mesh")
    else:
        mesh = mesh_or_path
        mesh_path = None

    # If l2c_transform provided, convert world mesh to canonical for CoACD
    canonical_mesh = mesh
    if l2c_transform is not None:
        l2c_inv = np.linalg.inv(l2c_transform)
        canonical_verts = _apply_transform(mesh.vertices, l2c_inv)
        canonical_mesh = trimesh.Trimesh(vertices=canonical_verts, faces=mesh.faces)

    # Resolve cache dir. Primary threshold first, then caller-supplied
    # fallback thresholds — see the sequential runner for the full rationale
    # (Gemini-finer precompute may be missing when a regular-threshold cache
    # is present and functionally equivalent).
    cache_dir = None
    probe_order: List[Tuple[float, Path]] = []
    if mesh_path is not None:
        primary_dir = _get_cache_dir(mesh_path, threshold, precompute_dir,
                                      cache_obj_id, cache_dir_name)
        probe_order.append((threshold, primary_dir))
        cache_dir = primary_dir
        if fallback_thresholds:
            seen = {float(threshold)}
            for ft in fallback_thresholds:
                ft = float(ft)
                if ft in seen:
                    continue
                seen.add(ft)
                probe_order.append(
                    (ft, _get_cache_dir(mesh_path, ft, precompute_dir,
                                          cache_obj_id, cache_dir_name))
                )

        if not force_recompute:
            for probe_i, (probe_t, probe_dir) in enumerate(probe_order):
                cached = _load_cached_decomposition(probe_dir)
                if cached is None:
                    continue
                if probe_i > 0:
                    print(f"  [CoACD] Primary threshold {threshold} cache missed; "
                          f"using fallback threshold {probe_t} at {probe_dir}")
                cache_dir = probe_dir
                if l2c_transform is not None:
                    world_parts = [_transform_part(p, l2c_transform) for p in cached]
                else:
                    world_parts = cached
                if save_world_parts and mesh_path is not None:
                    world_part_paths = _save_world_parts(
                        cache_dir, world_parts, mesh_path,
                        transform_pkl=transform_pkl,
                    )
                else:
                    world_part_paths = [cache_dir / f"part_{i:03d}.obj" for i in range(len(world_parts))]
                valid = [(p, pp) for p, pp in zip(world_parts, world_part_paths) if len(p.vertices) >= 4]
                if len(valid) < len(world_parts):
                    print(f"  [CoACD] Removed {len(world_parts) - len(valid)} degenerate part(s) with < 4 vertices")
                    world_parts = [v[0] for v in valid]
                    world_part_paths = [v[1] for v in valid]
                return world_parts, world_part_paths

    # Run convex decomposition on canonical mesh
    use_vhacd = "vhacd" in cache_dir_name
    if require_cache:
        method_name = "VHACD" if use_vhacd else "CoACD"
        probe_paths_str = "\n    ".join(str(pd) for _, pd in probe_order)
        raise RuntimeError(
            f"{method_name} cache miss for {mesh_path} (--coacd-require-cache is set). "
            f"Run precompute_{cache_dir_name.split('_')[0]}.py first. "
            f"Tried the following cache locations (primary + fallbacks):\n    {probe_paths_str}"
        )

    if use_vhacd:
        resolution = int(threshold) if threshold > 1 else 100000
        canonical_parts = _run_vhacd(canonical_mesh, resolution=resolution)
        used_outer_shell = False
        print(f"  VHACD decomposition: {len(canonical_parts)} convex parts (resolution={resolution})")
    else:
        canonical_parts, used_outer_shell = _decompose_with_quality_retry(canonical_mesh, threshold, max_convex_hull)

    # Save canonical parts to cache (only if we have a source path to record).
    # skip_save_canonical_cache=True bypasses this — used by callers (e.g.
    # resample path) whose request mesh differs in canonical from what the
    # shared scene-level cache was built for. We still produce world_parts
    # for the caller and dump per-experiment coacd_world/ below; we just
    # don't overwrite the shared canonical cache that other experiments rely on.
    if cache_dir is not None and mesh_path is not None and not skip_save_canonical_cache:
        _save_decomposition(
            cache_dir, canonical_parts,
            source_glb_path=mesh_path, source_pkl_path=transform_pkl,
            threshold=threshold,
            used_outer_shell=used_outer_shell,
        )

    # Transform to world space
    if l2c_transform is not None:
        world_parts = [_transform_part(p, l2c_transform) for p in canonical_parts]
    else:
        world_parts = canonical_parts

    # Save world-space OBJs for MuJoCo
    world_part_paths = []
    if save_world_parts and mesh_path is not None and cache_dir is not None:
        world_part_paths = _save_world_parts(
            cache_dir, world_parts, mesh_path,
            transform_pkl=transform_pkl,
        )
    elif cache_dir is not None:
        world_part_paths = [cache_dir / f"part_{i:03d}.obj" for i in range(len(world_parts))]
        for i, part in enumerate(world_parts):
            part.export(str(world_part_paths[i]), file_type="obj")

    # Filter out degenerate parts (MuJoCo requires >= 4 vertices per convex mesh)
    if world_parts:
        valid = [(p, pp) for p, pp in zip(world_parts, world_part_paths) if len(p.vertices) >= 4]
        n_removed = len(world_parts) - len(valid)
        if n_removed > 0:
            print(f"  [CoACD] Removed {n_removed} degenerate part(s) with < 4 vertices")
            world_parts = [v[0] for v in valid]
            world_part_paths = [v[1] for v in valid]

    return world_parts, world_part_paths


def _apply_transform(vertices: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Apply 4x4 transform to vertices. Returns (N, 3)."""
    ones = np.ones((vertices.shape[0], 1), dtype=vertices.dtype)
    homo = np.hstack([vertices, ones])
    return (transform @ homo.T).T[:, :3]


def _transform_part(part: trimesh.Trimesh, transform: np.ndarray) -> trimesh.Trimesh:
    """Apply 4x4 transform to a convex part."""
    new_verts = _apply_transform(part.vertices, transform)
    return trimesh.Trimesh(vertices=new_verts, faces=part.faces)


def _save_world_parts(
    cache_dir: Path,
    world_parts: List[trimesh.Trimesh],
    mesh_path: Path,
    transform_pkl: Optional[Path] = None,
) -> List[Path]:
    """Save world-space convex parts as OBJs alongside the source mesh.

    Saved to: {mesh_dir}/coacd_world/part_000.obj + meta.json. Same schema
    as canonical cache meta — absolute (path, md5) for mesh + transform —
    so the same _verify_meta_sources can validate both.
    """
    world_dir = mesh_path.parent / "coacd_world"
    world_dir.mkdir(parents=True, exist_ok=True)
    part_paths = []
    for i, part in enumerate(world_parts):
        part_path = world_dir / f"part_{i:03d}.obj"
        part.export(str(part_path), file_type="obj")
        part_paths.append(part_path)

    meta = write_meta_dict(
        Path(mesh_path), Path(transform_pkl) if transform_pkl else None,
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
    """Re-bake src_obj_dir/coacd_world/part_*.obj via a world-space delta
    transform and dump under dst_obj_dir/coacd_world/.

    Use this whenever optimized_mesh.glb is rewritten via a *rigid (or
    rigid+scale) world-space delta* — canonical geometry is preserved, so
    the cached colliders are valid up to the same delta:

        delta_world = l2c_new @ inv(l2c_old)

    Then:  v_world_new = delta_world @ v_world_old.

    The output meta.json binds to dst_mesh_path + dst_transform_pkl
    (absolute paths + MD5s) so the runtime fast-path self-validates
    against the just-written final files. Caller is responsible for
    making sure dst_mesh_path / dst_transform_pkl on disk are the
    final-snapshot pair before calling.

    Returns (ok, message). On failure, dst coacd_world/ is left untouched
    so the caller can decide whether to fall through to a full rebuild.
    """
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

    # Wipe dst first so a smaller part count doesn't leak stale higher-index
    # files. (Same dir as src is supported — we read all parts above before
    # touching dst.)
    dst_world = Path(dst_obj_dir) / "coacd_world"
    if dst_world.exists():
        shutil.rmtree(dst_world, ignore_errors=True)

    _save_world_parts(
        Path(dst_obj_dir), new_parts, Path(dst_mesh_path),
        transform_pkl=dst_transform_pkl,
    )
    return True, f"promoted {num_parts} parts from {src_world}"


def load_world_parts_if_fresh(obj_dir: Path) -> Optional[List[Path]]:
    """Runtime fast-path: return world-space part OBJ paths if
    obj_dir/coacd_world/meta.json's recorded sources still hash to their
    recorded MD5s. Stale entries are auto-cleared.
    """
    world_dir = Path(obj_dir) / "coacd_world"
    meta_path = world_dir / "meta.json"
    if not world_dir.exists() or not meta_path.exists():
        return None
    try:
        with open(meta_path, "r") as f:
            meta = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    if not _verify_meta_sources(meta):
        print(
            f"  [coacd_world] STALE at {world_dir}: source verify failed "
            f"(mesh={meta.get('mesh_path')} transform={meta.get('transform_path')}). "
            f"Clearing."
        )
        shutil.rmtree(world_dir, ignore_errors=True)
        return None
    num_parts = meta.get("num_parts", 0)
    part_paths = [world_dir / f"part_{i:03d}.obj" for i in range(num_parts)]
    if not all(p.exists() for p in part_paths):
        return None
    return part_paths


def _run_vhacd(mesh: trimesh.Trimesh, resolution: int = 100000, max_hulls: int = 64, max_vertices: int = 64) -> List[trimesh.Trimesh]:
    """Run V-HACD via trimesh (uses vhacdx backend). Returns list of convex parts."""
    result = mesh.convex_decomposition(
        maxConvexHulls=max_hulls,
        resolution=resolution,
        maxNumVerticesPerCH=max_vertices,
    )
    if not isinstance(result, list):
        result = [result]
    return result


def _run_coacd(mesh: trimesh.Trimesh, threshold: float, max_convex_hull: int = -1) -> List[trimesh.Trimesh]:
    """Run CoACD on a mesh and return convex parts."""
    try:
        import coacd
        coacd_mesh = coacd.Mesh(mesh.vertices, mesh.faces)
        result = coacd.run_coacd(
            coacd_mesh,
            threshold=threshold,
            max_convex_hull=max_convex_hull,
        )
        return [trimesh.Trimesh(vertices=vs, faces=fs) for vs, fs in result]
    except ImportError:
        print("Warning: coacd not installed. Falling back to convex hull.")
        return [mesh.convex_hull]


def _quick_verify(mesh: trimesh.Trimesh, parts: List[trimesh.Trimesh], tolerance: float = 0.01) -> float:
    """Quick verification: returns within_tolerance percentage."""
    n_samples = min(3000, max(500, len(mesh.vertices)))
    try:
        sample_pts, _ = trimesh.sample.sample_surface(mesh, n_samples)
    except Exception:
        sample_pts = mesh.vertices
    merged = trimesh.util.concatenate(parts)
    _, distances, _ = trimesh.proximity.closest_point(merged, sample_pts)
    return float(np.mean(distances < tolerance) * 100)


def _decompose_with_quality_retry(
    canonical_mesh: trimesh.Trimesh,
    threshold: float,
    max_convex_hull: int = -1,
    quality_threshold: float = 95.0,
    max_parts_limit: int = 200,
) -> List[trimesh.Trimesh]:
    """Run CoACD with automatic quality improvement.

    1. Run default CoACD → verify
    2. If within_1cm < 95%, try extracting outer shell (remove nested internal surfaces)
    3. Increase max_convex_hull (2x each step, up to 400) and pick best result
    """
    # Step 1: Default decomposition
    parts = _run_coacd(canonical_mesh, threshold, max_convex_hull)
    pct = _quick_verify(canonical_mesh, parts)
    print(f"  CoACD decomposition: {len(parts)} convex parts (threshold={threshold}), within_1cm={pct:.1f}%")

    if pct >= quality_threshold:
        return parts, False

    # Quality below threshold — try to improve
    best_parts = parts
    best_pct = pct
    target_mesh = canonical_mesh

    # Step 2: Try outer shell extraction
    outer = _extract_outer_shell(canonical_mesh)
    verify_mesh = canonical_mesh  # mesh to verify against
    if outer is not None:
        outer_parts = _run_coacd(outer, threshold, max_convex_hull)
        # Verify against outer shell only — internal surfaces are unreachable by collision
        outer_pct = _quick_verify(outer, outer_parts)
        print(f"  CoACD outer-shell retry: {len(outer_parts)} parts, within_1cm={outer_pct:.1f}% (outer surface)")
        if outer_pct > best_pct:
            best_parts = outer_parts
            best_pct = outer_pct
            target_mesh = outer
            verify_mesh = outer  # verify against outer shell from now on
        if best_pct >= quality_threshold:
            return best_parts, True

    # Step 3: Increase max_convex_hull, doubling each time up to max_parts_limit
    n_hulls = max(len(best_parts) * 2, 50)
    while n_hulls <= max_parts_limit and best_pct < quality_threshold:
        retry_parts = _run_coacd(target_mesh, threshold, max_convex_hull=n_hulls)
        retry_pct = _quick_verify(verify_mesh, retry_parts)
        print(f"  CoACD retry (max_hulls={n_hulls}): {len(retry_parts)} parts, within_1cm={retry_pct:.1f}%")
        if retry_pct > best_pct:
            best_parts = retry_parts
            best_pct = retry_pct
        if best_pct >= quality_threshold:
            break
        n_hulls *= 2

    if best_pct < quality_threshold:
        print(f"  [CoACD] Warning: best within_1cm={best_pct:.1f}% "
              f"(target {quality_threshold}%) with {len(best_parts)} parts")

    used_outer = (outer is not None and verify_mesh is outer)
    return best_parts, used_outer


def _extract_outer_shell(mesh: trimesh.Trimesh) -> Optional[trimesh.Trimesh]:
    """Extract outer shell from a mesh with nested internal surfaces.

    Detects "sphere-in-sphere" topology where internal surfaces cause
    CoACD to waste convex parts on unreachable interior geometry.

    Method: For each face, cast a ray along its outward normal. If the ray
    hits another face, this face is interior (occluded from outside).
    Faces whose outward ray escapes are part of the outer shell.

    Returns:
        Outer shell mesh, or None if the mesh doesn't have internal surfaces.
    """
    face_centers = mesh.triangles_center
    face_normals = mesh.face_normals

    # Cast rays from each face center along its normal (slightly offset to avoid self-hit)
    ray_origins = face_centers + face_normals * 0.001
    hits = mesh.ray.intersects_any(ray_origins, face_normals)
    outer_mask = ~hits

    n_outer = outer_mask.sum()
    n_total = len(mesh.faces)

    # If 90%+ faces are outer, no internal shell problem
    if n_outer > n_total * 0.9:
        return None

    outer_mesh = mesh.submesh([np.where(outer_mask)[0]], append=True)
    print(f"  [CoACD] Extracted outer shell: {n_outer}/{n_total} faces "
          f"(area {outer_mesh.area:.3f} vs {mesh.area:.3f})")
    return outer_mesh


def _scale_mesh(mesh: trimesh.Trimesh, scale: np.ndarray) -> trimesh.Trimesh:
    """Apply scale factor to a mesh's vertices."""
    scaled_verts = mesh.vertices * scale
    return trimesh.Trimesh(vertices=scaled_verts, faces=mesh.faces)


def verify_convex_parts(
    world_mesh: trimesh.Trimesh,
    world_parts: List[trimesh.Trimesh],
    name: str = "",
    tolerance: float = 0.01,
    outer_shell_used: bool = False,
) -> dict:
    """Verify that convex parts match the actual mesh surface.

    Samples points on the original mesh surface and checks that each point
    is close to at least one convex part surface.

    If outer_shell_used=True, verifies only against the outer shell
    (internal surfaces are unreachable by collision).

    Args:
        world_mesh: The actual world-space mesh
        world_parts: Convex parts (world-space, from canonical + l2c transform)
        name: Object name for logging
        tolerance: Max acceptable distance in meters (default 1cm)
        outer_shell_used: If True, extract outer shell for verification

    Returns:
        Dict with verification results
    """
    verify_mesh = world_mesh
    if outer_shell_used:
        outer = _extract_outer_shell(world_mesh)
        if outer is not None:
            verify_mesh = outer

    # Sample points on mesh surface
    n_samples = min(5000, max(1000, len(verify_mesh.vertices)))
    try:
        sample_points, _ = trimesh.sample.sample_surface(verify_mesh, n_samples)
    except Exception:
        sample_points = verify_mesh.vertices

    # Merge all convex parts into one mesh for proximity query
    merged_parts = trimesh.util.concatenate(world_parts)

    # For each sample point, find closest point on merged convex hull
    closest_points, distances, _ = trimesh.proximity.closest_point(merged_parts, sample_points)

    mean_dist = float(np.mean(distances))
    max_dist = float(np.max(distances))
    pct_within = float(np.mean(distances < tolerance) * 100)

    ok = max_dist < tolerance * 5  # allow 5x tolerance for worst case
    status = "OK" if ok else "MISMATCH"

    # Also check bbox alignment
    mesh_bbox = world_mesh.bounds  # (2, 3) — always use full mesh bbox
    parts_bbox = merged_parts.bounds
    bbox_diff = np.abs(mesh_bbox - parts_bbox).max()

    suffix = " (outer-shell)" if outer_shell_used else ""
    print(f"  [VERIFY CoACD] {name}: {status} | "
          f"mean_dist={mean_dist:.4f}m, max_dist={max_dist:.4f}m, "
          f"within_{tolerance*100:.0f}cm={pct_within:.1f}%, "
          f"bbox_diff={bbox_diff:.4f}m, "
          f"n_parts={len(world_parts)}{suffix}")

    return {
        "ok": ok,
        "name": name,
        "mean_distance": mean_dist,
        "max_distance": max_dist,
        "pct_within_tolerance": pct_within,
        "bbox_diff": bbox_diff,
        "n_parts": len(world_parts),
        "n_samples": len(sample_points),
        "outer_shell_used": outer_shell_used,
    }


def precompute_decompositions(
    mesh_dir: Path,
    threshold: float = 0.05,
    mesh_filename: str = "optimized_mesh.glb",
    output_dir: Optional[Path] = None,
) -> dict:
    """
    Precompute CoACD decompositions for all meshes in a directory.
    Call this before simulation to cache results.

    Args:
        mesh_dir: Directory containing mesh subdirectories (e.g., obj_0/, obj_1/)
        threshold: CoACD threshold
        mesh_filename: Name of mesh file in each subdirectory
        output_dir: Optional shared output directory for all caches

    Returns:
        Dict mapping mesh name to number of convex parts
    """
    results = {}
    for subdir in sorted(mesh_dir.iterdir()):
        if not subdir.is_dir():
            continue
        mesh_path = subdir / mesh_filename
        if not mesh_path.exists():
            continue

        parts, _ = decompose_mesh(
            mesh_path,
            threshold=threshold,
            precompute_dir=output_dir,
        )
        results[subdir.name] = len(parts)
        print(f"  {subdir.name}: {len(parts)} convex parts")

    return results
