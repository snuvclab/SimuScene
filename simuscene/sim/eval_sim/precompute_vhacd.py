"""
Precompute V-HACD decompositions for all meshes in canonical space.

Fast alternative to precompute_coacd.py — single V-HACD call per mesh,
no quality retries or verification.

Usage (single scene):
    python precompute_vhacd.py \
        --data-dir /path/to/scene \
        --mesh-subdir "stage2_input/meshes_mv"

Usage (batch with GPU distribution):
    python precompute_vhacd.py \
        --batch --parent-dir /path/to/scenes \
        --mesh-subdir "stage2_input/meshes_mv" \
        --n-gpu 8 --cur-idx 0
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repo root (for simuscene.*)

import numpy as np
import trimesh

from mesh.decomposer import (
    _get_cache_dir,
    _load_cached_decomposition,
    _save_decomposition,
    _verify_meta_sources,
    _apply_transform,
    get_cache_meta,
)
from core.transform_utils import load_l2c_from_pkl


def _run_vhacd(mesh, resolution=100000, max_hulls=64, max_vertices=64):
    """Run V-HACD via trimesh (uses vhacdx backend). Returns list of convex parts."""
    result = mesh.convex_decomposition(
        maxConvexHulls=max_hulls,
        resolution=resolution,
        maxNumVerticesPerCH=max_vertices,
    )
    if not isinstance(result, list):
        result = [result]
    return result


def _derive_stage_stem(mesh_subdir: str) -> str:
    """Derive stage stem (e.g. 'stage2_input' or 'stage2_input_v2') from mesh_subdir path."""
    for part in Path(mesh_subdir).parts:
        if part.startswith("stage2_input"):
            return part
    return "stage2_input"


def _get_gemini_obj_ids(data_dir: Path, mesh_subdir: str = "") -> set:
    """Get Gemini (adjusted) object IDs from mesh_mapping.json."""
    stage_stem = _derive_stage_stem(mesh_subdir)
    mapping_path = data_dir / stage_stem / "meshes" / "mesh_mapping.json"
    if not mapping_path.exists():
        return set()
    try:
        with open(mapping_path, "r") as f:
            mapping = json.load(f)
    except (json.JSONDecodeError, IOError):
        return set()
    gemini_folder_ids = set()
    for mesh_info in mapping.get("meshes", []):
        if mesh_info.get("source") == "adjusted":
            gemini_folder_ids.add(str(mesh_info["output_idx"] + 1))
    return gemini_folder_ids


def _decompose_one(
    glb_path_str, pkl_path_str, l2c, resolution, max_hulls, max_vertices,
    cache_obj_id, cache_dir_name, subdir_name,
):
    """Decompose a single mesh with V-HACD. Used as a thread worker."""
    glb_path = Path(glb_path_str)
    pkl_path = Path(pkl_path_str) if pkl_path_str else None
    mesh = trimesh.load(str(glb_path), force="mesh")

    # Canonical space
    if l2c is not None:
        l2c_inv = np.linalg.inv(l2c)
        canonical_verts = _apply_transform(mesh.vertices, l2c_inv)
        canonical_mesh = trimesh.Trimesh(vertices=canonical_verts, faces=mesh.faces)
    else:
        canonical_mesh = mesh

    cache_dir = _get_cache_dir(
        glb_path, float(resolution),
        cache_obj_id=cache_obj_id, cache_dir_name=cache_dir_name,
    )

    # Double-check in worker — may have been populated concurrently
    cached = _load_cached_decomposition(cache_dir)
    if cached is not None:
        n_parts = len([p for p in cached if len(p.vertices) >= 4])
        return subdir_name, n_parts, True

    # Run V-HACD
    canonical_parts = _run_vhacd(canonical_mesh, resolution, max_hulls, max_vertices)

    # Save canonical parts to cache (records source paths + MD5s)
    _save_decomposition(
        cache_dir, canonical_parts,
        source_glb_path=glb_path, source_pkl_path=pkl_path,
        threshold=float(resolution),
    )

    # Count valid parts
    n_valid = len([p for p in canonical_parts if len(p.vertices) >= 4])
    return subdir_name, n_valid, False


def precompute_scene(
    data_dir: Path,
    mesh_subdir: str,
    mesh_filename: str = "sam3d.glb",
    transform_filename: str = "transforms.pkl",
    resolution: int = 100000,
    gemini_resolution: int = 200000,
    max_hulls: int = 64,
    max_vertices: int = 64,
    nvs_mode: bool = False,
    verbose: bool = True,
    cache_dir_name: str = "vhacd_cache",
    max_mesh_workers: int = 4,
    no_gemini_classification: bool = False,
) -> dict:
    """Precompute V-HACD for all meshes in a scene."""
    mesh_dir = data_dir / mesh_subdir
    if not mesh_dir.exists():
        if verbose:
            print(f"  SKIP: {mesh_dir} does not exist")
        return {}

    # Any dir named "meshes" or "meshes_*" is treated as a 0-indexed canonical mesh dir.
    # The +1 offset (applied below when nvs_mode) remaps to final/{id}/ (1-indexed).
    # Prefix match covers tagged variants like meshes_resampled without list maintenance.
    is_meshes_dir = mesh_dir.name == "meshes" or mesh_dir.name.startswith("meshes_")
    if no_gemini_classification:
        gemini_ids = set()
        if verbose:
            print(f"  --no-gemini-classification: all objects use main resolution {resolution}")
    else:
        gemini_ids = _get_gemini_obj_ids(data_dir, mesh_subdir)
        if gemini_ids and verbose:
            print(f"  Gemini objects (finer V-HACD): folder IDs {sorted(gemini_ids)}")

    results = {}
    tasks = []

    for subdir in sorted(mesh_dir.iterdir()):
        if not subdir.is_dir():
            continue
        glb_path = subdir / mesh_filename
        if not glb_path.exists():
            continue

        pkl_path = subdir / transform_filename
        l2c = load_l2c_from_pkl(pkl_path)
        if l2c is None:
            raise RuntimeError(
                f"V-HACD precompute requires l2c_transform but not found: {pkl_path}"
            )

        # NVS mode offset
        cache_obj_id = None
        if is_meshes_dir and nvs_mode:
            try:
                cache_obj_id = str(int(subdir.name) + 1)
            except ValueError:
                pass

        check_id = cache_obj_id or subdir.name
        res = gemini_resolution if check_id in gemini_ids else resolution

        # Skip if cache exists and meta's recorded sources still match
        meta = get_cache_meta(glb_path, float(res), cache_obj_id=cache_obj_id, cache_dir_name=cache_dir_name)
        if meta is not None and meta.get("space") == "canonical" and _verify_meta_sources(meta):
            if verbose:
                print(f"  {subdir.name} (key={check_id}): cache hit (n_parts={meta.get('num_parts', '?')})")
            results[subdir.name] = {"n_parts": meta.get("num_parts", 0)}
            continue
        if meta is not None and verbose:
            print(
                f"  {subdir.name} (key={check_id}): cache stale "
                f"(recorded mesh={meta.get('mesh_path')} md5={meta.get('mesh_md5')}). Recomputing..."
            )

        tasks.append((
            str(glb_path), str(pkl_path), l2c, res, max_hulls, max_vertices,
            cache_obj_id, cache_dir_name, subdir.name,
        ))

    if not tasks:
        return results

    # Parallel within-scene decomposition
    from concurrent.futures import ThreadPoolExecutor, as_completed

    workers = min(max_mesh_workers, len(tasks))
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_decompose_one, *t): t[-1] for t in tasks}
            for future in as_completed(futures):
                name, n_parts, was_cached = future.result()
                results[name] = {"n_parts": n_parts}
                if verbose:
                    tag = "cache hit" if was_cached else f"{n_parts} parts"
                    print(f"  {name}: {tag}")
    else:
        for t in tasks:
            name, n_parts, was_cached = _decompose_one(*t)
            results[name] = {"n_parts": n_parts}
            if verbose:
                tag = "cache hit" if was_cached else f"{n_parts} parts"
                print(f"  {name}: {tag}")

    return results


def _process_scene(
    scene_dir_str, mesh_subdir, mesh_filename, transform_filename,
    resolution, gemini_resolution, max_hulls, max_vertices,
    nvs_mode, cache_dir_name, no_gemini_classification=False,
):
    """Worker function for subprocess-based parallelism (module-level for pickling)."""
    scene_dir = Path(scene_dir_str)
    results = precompute_scene(
        data_dir=scene_dir,
        mesh_subdir=mesh_subdir,
        mesh_filename=mesh_filename,
        transform_filename=transform_filename,
        resolution=resolution,
        gemini_resolution=gemini_resolution,
        max_hulls=max_hulls,
        max_vertices=max_vertices,
        nvs_mode=nvs_mode,
        verbose=False,
        cache_dir_name=cache_dir_name,
        max_mesh_workers=4,
        no_gemini_classification=no_gemini_classification,
    )
    parts = sum(r["n_parts"] for r in results.values())
    return scene_dir.name, len(results) > 0, parts


def main():
    parser = argparse.ArgumentParser(
        description="Precompute V-HACD decompositions (canonical space, fast)")
    parser.add_argument("--batch", action="store_true")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--parent-dir", type=str, default=None)
    parser.add_argument("--mesh-subdir", type=str, required=True)
    parser.add_argument("--mesh-filename", type=str, default="optimized_mesh.glb")
    parser.add_argument("--transform-filename", type=str, default="optimized_transform.pkl")
    parser.add_argument("--vhacd-resolution", type=int, default=100000,
                        help="V-HACD voxel resolution (higher = more precise, slower)")
    parser.add_argument("--gemini-vhacd-resolution", type=int, default=200000,
                        help="Finer V-HACD resolution for Gemini static collider meshes")
    parser.add_argument("--vhacd-max-hulls", type=int, default=64,
                        help="Maximum number of convex hulls per mesh")
    parser.add_argument("--vhacd-max-vertices", type=int, default=64,
                        help="Maximum vertices per convex hull")
    parser.add_argument("--nvs-mode", action="store_true",
                        help="NVS mode: meshes/ is 0-indexed, cache keys use +1 offset")
    parser.add_argument("--n-gpu", type=int, default=1)
    parser.add_argument("--cur-idx", type=int, default=0)
    parser.add_argument("--cache-dir-name", type=str, default=None,
                        help="Cache directory name under stage2_input/ "
                             "(default: auto-detect, e.g. vhacd_cache_mv for meshes_mv)")
    parser.add_argument("--no-gemini-classification", action="store_true",
                        help="Force the Gemini-adjusted set to be empty so every object uses "
                             "the main vhacd-resolution. Use it for meshes that have no "
                             "empty-image objects.")
    args = parser.parse_args()

    # Auto-detect cache dir name
    if args.cache_dir_name is None:
        mesh_dir_name = Path(args.mesh_subdir).name
        if mesh_dir_name == "meshes_mv":
            args.cache_dir_name = "vhacd_cache_mv"
        else:
            args.cache_dir_name = "vhacd_cache"

    if args.batch:
        assert args.parent_dir, "--parent-dir required for batch mode"
        from simuscene.common.scene_distributor import get_scene_dirs
        scene_dirs = get_scene_dirs(Path(args.parent_dir), args.n_gpu, args.cur_idx)
        print(f"Precompute V-HACD: {len(scene_dirs)} scenes (GPU {args.cur_idx}/{args.n_gpu})")
    else:
        assert args.data_dir, "--data-dir required for single mode"
        scene_dirs = [Path(args.data_dir)]

    t0 = time.time()
    total_parts = 0
    n_processed = 0

    max_workers = min(8, len(scene_dirs))

    if max_workers > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        print(f"Running with {max_workers} parallel workers")
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    _process_scene,
                    str(scene_dir),
                    args.mesh_subdir,
                    args.mesh_filename,
                    args.transform_filename,
                    args.vhacd_resolution,
                    args.gemini_vhacd_resolution,
                    args.vhacd_max_hulls,
                    args.vhacd_max_vertices,
                    args.nvs_mode,
                    args.cache_dir_name,
                    args.no_gemini_classification,
                ): scene_dir
                for scene_dir in scene_dirs
            }
            for future in as_completed(futures):
                name, had_results, parts = future.result()
                total_parts += parts
                if had_results:
                    n_processed += 1
                print(f"  [{n_processed}/{len(scene_dirs)}] {name}: {parts} parts")
    else:
        for scene_dir in scene_dirs:
            print(f"\n{'='*60}")
            print(f"Scene: {scene_dir.name}")
            print(f"{'='*60}")
            results = precompute_scene(
                data_dir=scene_dir,
                mesh_subdir=args.mesh_subdir,
                mesh_filename=args.mesh_filename,
                transform_filename=args.transform_filename,
                resolution=args.vhacd_resolution,
                gemini_resolution=args.gemini_vhacd_resolution,
                max_hulls=args.vhacd_max_hulls,
                max_vertices=args.vhacd_max_vertices,
                nvs_mode=args.nvs_mode,
                cache_dir_name=args.cache_dir_name,
                no_gemini_classification=args.no_gemini_classification,
            )
            for name, r in results.items():
                total_parts += r["n_parts"]
            if results:
                n_processed += 1

    elapsed = time.time() - t0
    print(f"\nDone: {n_processed} scenes, {total_parts} total convex parts ({elapsed:.1f}s)")


if __name__ == "__main__":
    main()
