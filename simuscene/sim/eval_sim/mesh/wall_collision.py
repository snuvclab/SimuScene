"""Wall collision proxy generation for MuJoCo.

Keeps original wall meshes for geometry queries (wall-hang, closest-point),
while generating collision-friendly proxies for physics.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import trimesh

from mesh.decomposer import _run_coacd


WALL_COACD_THRESHOLD = 0.2
WALL_COACD_MAX_HULLS = 16
THIN_OBB_MIN_OVER_MAX = 0.08
THIN_OBB_MIN_OVER_MID = 0.12
THIN_PLANE_RESIDUAL_NORM = 0.03
# Thin background shells are used only as static collision barriers, so we
# bias toward a thicker proxy to avoid sliver contacts and Hessian issues.
THICKEN_RATIO = 0.05
THICKEN_MIN_M = 0.02
THICKEN_MAX_M = 0.08
THICKEN_DEFAULT_M = 0.03
SIMPLE_WALL_VOLUME_RATIO = 0.98
SIMPLE_WALL_MAX_HULL_VERTS = 32
SIMPLE_WALL_MAX_HULL_FACES = 64
PROXY_RECIPE_VERSION = 2


def _mesh_topology_hash(mesh: trimesh.Trimesh) -> str:
    payload = np.array([len(mesh.vertices), len(mesh.faces)], dtype=np.int64).tobytes()
    return hashlib.md5(payload).hexdigest()[:12]


def _cache_root(mesh_path: Path, cache_dir_name: str) -> Path:
    mesh_path = Path(mesh_path)
    try:
        p = mesh_path
        for _ in range(8):
            p = p.parent
            if p.name.startswith("stage2_input"):
                return p / f"{cache_dir_name}_walls"
    except Exception:
        pass
    return mesh_path.parent / f"{cache_dir_name}_walls"


def _wall_cache_dir(
    mesh_path: Path,
    cache_dir_name: str,
    variant: str,
    threshold: float,
    max_convex_hull: int,
    thickness: float,
) -> Path:
    root = _cache_root(mesh_path, cache_dir_name)
    parent_stem = mesh_path.parent.name.replace("/", "_")
    base = (
        f"{parent_stem}_{mesh_path.stem}_"
        f"{variant}_t{threshold:.3f}_h{max_convex_hull}_th{thickness:.4f}"
    )
    return root / base


def _load_cached_parts(cache_dir: Path, expected_meta: Dict[str, object]) -> Optional[List[Path]]:
    meta_path = cache_dir / "meta.json"
    if not meta_path.exists():
        return None
    try:
        with open(meta_path, "r") as f:
            meta = json.load(f)
    except Exception:
        return None
    for key, val in expected_meta.items():
        if meta.get(key) != val:
            return None
    num_parts = int(meta.get("num_parts", 0))
    paths = [cache_dir / f"part_{i:03d}.obj" for i in range(num_parts)]
    if not paths or not all(p.exists() for p in paths):
        return None
    return paths


def _save_parts(cache_dir: Path, parts: List[trimesh.Trimesh], meta: Dict[str, object]) -> List[Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, part in enumerate(parts):
        part_path = cache_dir / f"part_{i:03d}.obj"
        part.export(str(part_path), file_type="obj")
        paths.append(part_path)
    meta = dict(meta)
    meta["num_parts"] = len(paths)
    with open(cache_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    return paths


def _order_boundary_loops(edges: np.ndarray) -> List[List[int]]:
    adjacency: Dict[int, List[int]] = {}
    for a, b in edges.tolist():
        adjacency.setdefault(int(a), []).append(int(b))
        adjacency.setdefault(int(b), []).append(int(a))

    remaining = {tuple(sorted((int(a), int(b)))) for a, b in edges.tolist()}
    loops: List[List[int]] = []

    while remaining:
        edge = next(iter(remaining))
        start, nxt = edge
        loop = [start, nxt]
        remaining.remove(edge)
        prev = start
        cur = nxt

        while True:
            candidates = adjacency.get(cur, [])
            next_vertex = None
            for cand in candidates:
                if cand == prev:
                    continue
                cand_edge = tuple(sorted((cur, cand)))
                if cand_edge in remaining:
                    next_vertex = cand
                    remaining.remove(cand_edge)
                    break
            if next_vertex is None:
                break
            if next_vertex == loop[0]:
                break
            loop.append(next_vertex)
            prev, cur = cur, next_vertex

        if len(loop) >= 3:
            loops.append(loop)
    return loops


def _repair_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    mesh = mesh.copy()
    try:
        mesh.merge_vertices()
    except Exception:
        pass
    try:
        mesh.update_faces(mesh.nondegenerate_faces())
    except Exception:
        pass
    try:
        mesh.update_faces(mesh.unique_faces())
    except Exception:
        pass
    try:
        mesh.remove_unreferenced_vertices()
    except Exception:
        pass
    try:
        mesh.fix_normals()
    except Exception:
        pass
    return mesh


def _is_mujoco_stable_part(mesh: trimesh.Trimesh) -> bool:
    """Reject rank-deficient or near-planar hull parts that destabilize MuJoCo."""
    try:
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        if len(verts) < 4 or len(faces) < 4:
            return False
        if not np.isfinite(verts).all():
            return False
        bounds = np.asarray(mesh.bounds, dtype=np.float64)
        extents = bounds[1] - bounds[0]
        max_extent = float(np.max(extents))
        if not np.isfinite(max_extent) or max_extent <= 1e-8:
            return False
        tol = max(1e-8, max_extent * 1e-7)
        rank = int(np.linalg.matrix_rank(verts - verts.mean(axis=0), tol=tol))
        min_extent = float(np.min(extents))
        thin_ratio = float(min_extent / max_extent) if max_extent > 0 else 0.0
        return rank >= 3 and min_extent > tol and thin_ratio > 1e-5
    except Exception:
        return False


def _component_offset_sign(vertices: np.ndarray, normals: np.ndarray, thickness: float) -> float:
    plus = np.linalg.norm(vertices + normals * thickness, axis=1).mean()
    minus = np.linalg.norm(vertices - normals * thickness, axis=1).mean()
    return 1.0 if plus >= minus else -1.0


def _component_one_sided_thickening(component: trimesh.Trimesh, thickness: float) -> trimesh.Trimesh:
    component = component.copy()
    component.remove_unreferenced_vertices()
    component = _repair_mesh(component)

    verts = np.asarray(component.vertices, dtype=np.float64)
    faces = np.asarray(component.faces, dtype=np.int64)
    if len(verts) < 3 or len(faces) < 1:
        raise ValueError("component too small for thickening")

    normals = np.asarray(component.vertex_normals, dtype=np.float64)
    if normals.shape != verts.shape:
        raise ValueError("invalid vertex normals")
    norms = np.linalg.norm(normals, axis=1)
    if np.any(norms < 1e-8):
        raise ValueError("degenerate vertex normals")
    normals = normals / norms[:, None]

    sign = _component_offset_sign(verts, normals, thickness)
    offset_verts = verts + sign * thickness * normals

    edges_unique = component.edges_unique
    counts = np.bincount(component.edges_unique_inverse, minlength=len(edges_unique))
    boundary_edges = np.asarray(edges_unique[counts == 1], dtype=np.int64)
    if len(boundary_edges) == 0:
        raise ValueError("no boundary edges found for open sheet thickening")

    loops = _order_boundary_loops(boundary_edges)
    if not loops:
        raise ValueError("failed to order boundary loops")

    n = len(verts)
    thick_faces = [faces, faces[:, ::-1] + n]
    side_faces = []
    for loop in loops:
        m = len(loop)
        for i in range(m):
            a = loop[i]
            b = loop[(i + 1) % m]
            side_faces.append([a, b, b + n])
            side_faces.append([a, b + n, a + n])

    all_vertices = np.vstack([verts, offset_verts])
    all_faces = np.vstack(thick_faces + [np.asarray(side_faces, dtype=np.int64)])
    thickened = trimesh.Trimesh(vertices=all_vertices, faces=all_faces, process=False)
    thickened = _repair_mesh(thickened)
    if len(thickened.vertices) < 4 or len(thickened.faces) < 4:
        raise ValueError("thickened mesh is degenerate")
    return thickened


def build_one_sided_thickened_wall(
    mesh: trimesh.Trimesh,
    origin: np.ndarray = np.zeros(3),
    thickness: Optional[float] = None,
) -> trimesh.Trimesh:
    """Create a thin solid by keeping the near-origin sheet and offsetting outward."""
    del origin  # Direction is derived from radial distance to world origin per component.
    extents = np.sort(np.asarray(mesh.bounding_box_oriented.primitive.extents, dtype=np.float64))
    nonzero = extents[extents > 1e-6]
    if thickness is None:
        base = float(nonzero.min()) if len(nonzero) > 0 else THICKEN_DEFAULT_M
        thickness = float(np.clip(base * THICKEN_RATIO, THICKEN_MIN_M, THICKEN_MAX_M))

    parts = []
    for component in mesh.split(only_watertight=False):
        if len(component.vertices) < 3 or len(component.faces) < 1:
            continue
        parts.append(_component_one_sided_thickening(component, thickness))

    if not parts:
        raise ValueError("no valid components for wall thickening")

    thickened = trimesh.util.concatenate(parts)
    thickened = _repair_mesh(thickened)
    return thickened


def classify_wall_mesh(mesh: trimesh.Trimesh) -> Dict[str, object]:
    """Classify wall mesh into simple convex, thin sheet, or complex."""
    mesh = _repair_mesh(mesh)
    obb_extents = np.sort(np.asarray(mesh.bounding_box_oriented.primitive.extents, dtype=np.float64))
    max_extent = float(max(obb_extents[-1], 1e-12))
    mid_extent = float(max(obb_extents[1], 1e-12))
    thin_ratio_max = float(obb_extents[0] / max_extent)
    thin_ratio_mid = float(obb_extents[0] / mid_extent)

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    centered = verts - verts.mean(axis=0)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    normal = vh[-1]
    dists = np.abs(centered @ normal)
    plane_fit_mean = float(dists.mean())
    plane_fit_norm = float(plane_fit_mean / max_extent)

    hull = mesh.convex_hull
    hull_volume = float(abs(hull.volume)) if len(hull.faces) > 0 else 0.0
    mesh_volume = float(abs(mesh.volume)) if mesh.is_watertight else 0.0
    volume_ratio = float(mesh_volume / hull_volume) if hull_volume > 1e-12 else 0.0
    components = mesh.split(only_watertight=False)

    is_simple = (
        mesh.is_watertight
        and len(components) == 1
        and volume_ratio >= SIMPLE_WALL_VOLUME_RATIO
        and len(hull.vertices) <= SIMPLE_WALL_MAX_HULL_VERTS
        and len(hull.faces) <= SIMPLE_WALL_MAX_HULL_FACES
    )
    is_thin_sheet = (
        not is_simple
        and (
            thin_ratio_max < THIN_OBB_MIN_OVER_MAX
            or thin_ratio_mid < THIN_OBB_MIN_OVER_MID
            or plane_fit_norm < THIN_PLANE_RESIDUAL_NORM
        )
    )

    if is_simple:
        kind = "simple"
    elif is_thin_sheet:
        kind = "thin_sheet"
    else:
        kind = "complex"

    return {
        "kind": kind,
        "is_watertight": bool(mesh.is_watertight),
        "obb_extents": obb_extents.tolist(),
        "thin_ratio_min_over_max": thin_ratio_max,
        "thin_ratio_min_over_mid": thin_ratio_mid,
        "plane_fit_mean_norm": plane_fit_norm,
        "volume_ratio": volume_ratio,
        "num_components": len(components),
    }


def prepare_wall_collision_proxy(
    mesh_path: Path,
    mesh: Optional[trimesh.Trimesh] = None,
    cache_dir_name: str = "coacd_cache",
    verbose: bool = True,
) -> List[Path]:
    """Generate or load wall collision proxy parts."""
    mesh_path = Path(mesh_path)
    mesh = _repair_mesh(mesh.copy() if mesh is not None else trimesh.load(str(mesh_path), force="mesh"))
    classification = classify_wall_mesh(mesh)
    kind = str(classification["kind"])

    extents = np.sort(np.asarray(mesh.bounding_box_oriented.primitive.extents, dtype=np.float64))
    nonzero = extents[extents > 1e-6]
    thickness = float(
        np.clip(
            (float(nonzero.min()) if len(nonzero) > 0 else THICKEN_DEFAULT_M) * THICKEN_RATIO,
            THICKEN_MIN_M,
            THICKEN_MAX_M,
        )
    )
    use_thickening = kind == "thin_sheet"
    variant = "simple" if kind == "simple" else ("thin_coacd" if use_thickening else "raw_coacd")
    cache_dir = _wall_cache_dir(
        mesh_path,
        cache_dir_name=cache_dir_name,
        variant=variant,
        threshold=WALL_COACD_THRESHOLD,
        max_convex_hull=WALL_COACD_MAX_HULLS,
        thickness=thickness if use_thickening else 0.0,
    )

    expected_meta = {
        "proxy_recipe_version": PROXY_RECIPE_VERSION,
        "mesh_hash": _mesh_topology_hash(mesh),
        "source_mtime_ns": mesh_path.stat().st_mtime_ns,
        "kind": kind,
        "engine": "convex_hull" if kind == "simple" else "coacd",
        "threshold": WALL_COACD_THRESHOLD,
        "max_convex_hull": WALL_COACD_MAX_HULLS,
        "thickening_applied": use_thickening,
        "thickness": round(thickness if use_thickening else 0.0, 6),
    }
    cached = _load_cached_parts(cache_dir, expected_meta)
    if cached is not None:
        if verbose:
            print(f"  Wall collision cache hit: {mesh_path.name} ({kind}, n_parts={len(cached)})")
        return cached

    proxy_mesh = mesh
    thickening_applied = False
    convex_hull_fallback = False
    if use_thickening:
        if mesh.is_watertight:
            proxy_mesh = mesh.convex_hull
            convex_hull_fallback = True
            if verbose:
                print(f"  Wall collision: {mesh_path.name} thin watertight shell -> convex-hull fallback")
        else:
            try:
                proxy_mesh = build_one_sided_thickened_wall(mesh, thickness=thickness)
                thickening_applied = True
                if verbose:
                    print(f"  Wall collision: {mesh_path.name} thin_sheet -> one-sided thickening ({thickness:.4f}m)")
            except Exception as exc:
                if verbose:
                    print(f"  [WARN] Wall thickening failed for {mesh_path.name}: {exc}. Falling back to convex hull.")
                proxy_mesh = mesh.convex_hull
                convex_hull_fallback = True

    if kind == "simple":
        parts = [proxy_mesh.convex_hull]
    elif convex_hull_fallback:
        parts = [proxy_mesh]
    else:
        parts = _run_coacd(proxy_mesh, threshold=WALL_COACD_THRESHOLD, max_convex_hull=WALL_COACD_MAX_HULLS)
        if not parts:
            parts = [proxy_mesh.convex_hull]

    valid_parts = [p for p in parts if _is_mujoco_stable_part(p)]
    if not valid_parts:
        valid_parts = [proxy_mesh.convex_hull]
    valid_parts = [_repair_mesh(p) for p in valid_parts]

    meta = dict(expected_meta)
    meta["thickening_applied"] = thickening_applied
    meta["convex_hull_fallback"] = convex_hull_fallback
    saved = _save_parts(cache_dir, valid_parts, meta)
    if verbose:
        label = (
            "simple convex hull" if kind == "simple"
            else ("convex hull fallback" if convex_hull_fallback
                  else ("thickened CoACD" if thickening_applied else "raw CoACD"))
        )
        print(f"  Wall collision proxy ready: {mesh_path.name} -> {label}, n_parts={len(saved)}")
    return saved
