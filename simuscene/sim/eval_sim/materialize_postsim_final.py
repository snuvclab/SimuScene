"""
Materialize post-sim pose as a new final/ directory.

Reads a source exp_subdir's settled-pose transform output plus final/ and
writes a new exp_subdir (mirroring final/ layout) whose meshes sit at the
settled pose after gravity + penetration-resolution. The new exp_subdir can
be fed to eval_physics_plausibility.py unchanged.

Per-scene flow:

  1. Read {src_exp}/{physics_subdir}/{scene_name}_transforms.npy — a dict
     keyed by obj_name="optimized_mesh{N}" → 4x4 canonical->settled_world l2c.
     Dynamic objects only (static/validity-rejected/proximity-excluded absent).
  2. For each obj_dir in {src_exp}/final/:
       Case A (in transforms): apply T_rel = l2c_final @ inv(l2c_initial) to
         world verts, rebuild the fitter-format pkl from l2c_final, write
         optimized_mesh.glb + optimized_transform.pkl to {dst_exp}/final/{id}/.
       Case B (not in transforms): copy optimized_mesh.glb + .pkl unchanged.
  3. filter_ids.txt copied if present.
  4. {dst_exp}/planes → symlink to {src_exp}/planes (copytree fallback).

Rigid body sim preserves scale: col-norms of l2c_final[:3,:3] equal pre-sim
scale_xyz to 1e-7 in practice. A 1e-4 sanity check warns on drift.
CoACD cache is SHARED across src/dst because the canonical-space decomposition
is keyed on face-count hash and the decomposer's walk-up finds the same
{stage_stem}/coacd_cache*/{obj_id}_t*/ directory from either.

Usage:
    python materialize_postsim_final.py \
        --batch_dir <OUTPUT_DIR> \
        --n_gpu N --cur_idx I \
        --src-exp-subdir stage2_input_v2/post_mesh_fitting/<stem> \
        --dst-exp-subdir stage2_input_v2/post_mesh_fitting/<stem>_postsim \
        [--physics-subdir physics_output] \
        [--force-rerun]
"""

import argparse
import os
import pickle
import shutil
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import trimesh

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
sys.path.insert(0, str(REPO_ROOT))                       # for simuscene.common
sys.path.insert(0, str(SCRIPT_DIR))                      # for core.transform_utils

from simuscene.common.scene_distributor import get_scene_dirs
from core.transform_utils import (
    load_l2c_from_pkl,
    glb_to_final_transform,
    get_world_rotation,
    load_transforms,
)


CENTROID_TOL = 1e-4   # metres
SCALE_TOL = 1e-4


def _symlink_planes(src_planes: Path, dst_planes: Path, force_rerun: bool):
    """Symlink dst_planes → src_planes. Copytree fallback on OSError."""
    if dst_planes.is_symlink() or dst_planes.exists():
        if force_rerun:
            if dst_planes.is_symlink() or dst_planes.is_file():
                dst_planes.unlink()
            else:
                shutil.rmtree(dst_planes)
        else:
            return
    dst_planes.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(src_planes.resolve(), dst_planes)
    except OSError as e:
        print(f"  [WARN] symlink failed ({e}), falling back to copytree")
        shutil.copytree(src_planes, dst_planes)


def _materialize_dynamic(
    src_obj_dir: Path,
    dst_obj_dir: Path,
    l2c_final: np.ndarray,
) -> Optional[str]:
    """Write post-sim glb + pkl for one dynamic object.

    Returns None on success, or a short error string.
    """
    src_glb = src_obj_dir / "optimized_mesh.glb"
    src_pkl = src_obj_dir / "optimized_transform.pkl"
    if not src_glb.exists() or not src_pkl.exists():
        return f"missing src files ({src_glb.name} or {src_pkl.name})"

    l2c_initial = load_l2c_from_pkl(src_pkl)
    if l2c_initial is None:
        return "could not load l2c_initial from pkl"

    with open(src_pkl, "rb") as f:
        pkl_old = pickle.load(f)

    mesh = trimesh.load(str(src_glb), force="mesh")
    verts_old = np.array(mesh.vertices, dtype=np.float64)
    faces = np.array(mesh.faces)

    # Relative world → world transform
    T_rel = glb_to_final_transform(l2c_initial, l2c_final)

    # Apply to verts
    verts_new = (T_rel[:3, :3] @ verts_old.T).T + T_rel[:3, 3]

    # Rebuild fitter pkl fields from l2c_final
    R_new = get_world_rotation(l2c_final)
    s_xyz_new = np.linalg.norm(l2c_final[:3, :3], axis=0)
    t_new = l2c_final[:3, 3].copy()
    new_bbox = verts_new.max(axis=0) - verts_new.min(axis=0)

    new_pkl = {
        "rotation": R_new.astype(np.float32),
        "translation": t_new.astype(np.float32),
        "scale_xyz": s_xyz_new.astype(np.float32),
        "current_bbox_size": new_bbox.astype(np.float32),
        "l2c_transform": l2c_final.astype(np.float64),
    }

    # Sanity: centroid prediction should match actual to within CENTROID_TOL
    predicted = T_rel[:3, :3] @ verts_old.mean(axis=0) + T_rel[:3, 3]
    actual = verts_new.mean(axis=0)
    centroid_err = float(np.linalg.norm(predicted - actual))
    if centroid_err > CENTROID_TOL:
        print(f"  [WARN] {src_obj_dir.name}: centroid mismatch "
              f"{centroid_err:.6f}m (tol {CENTROID_TOL})")

    # Sanity: scale should be invariant under rigid sim
    if "scale_xyz" in pkl_old:
        s_old = np.asarray(pkl_old["scale_xyz"], dtype=np.float64)
        scale_err = float(np.linalg.norm(s_xyz_new - s_old))
        if scale_err > SCALE_TOL:
            print(f"  [WARN] {src_obj_dir.name}: scale drift "
                  f"old={s_old} new={s_xyz_new} err={scale_err:.6f}")

    dst_obj_dir.mkdir(parents=True, exist_ok=True)

    # Export mesh (preserve vertex colors if present)
    new_mesh = trimesh.Trimesh(vertices=verts_new, faces=faces, process=False)
    if hasattr(mesh, "visual") and hasattr(mesh.visual, "vertex_colors"):
        try:
            vc = mesh.visual.vertex_colors
            if vc is not None and len(vc) == len(verts_new):
                new_mesh.visual.vertex_colors = vc
        except Exception:
            pass
    new_mesh.export(str(dst_obj_dir / "optimized_mesh.glb"))
    # Write pkl too — both files must be on disk BEFORE the coacd_world
    # promote below, since _save_world_parts hashes mesh+pkl into meta.json.
    with open(dst_obj_dir / "optimized_transform.pkl", "wb") as f:
        pickle.dump(new_pkl, f)

    # Settle is a rigid world-delta on canonical-preserving geometry, so
    # re-bake src coacd_world via T_rel instead of forcing a rebuild.
    promoted = False
    try:
        from mesh.decomposer import promote_coacd_world_via_delta
        ok, msg = promote_coacd_world_via_delta(
            src_obj_dir=src_obj_dir,
            dst_obj_dir=dst_obj_dir,
            delta_world=np.asarray(T_rel, dtype=np.float64),
            dst_mesh_path=dst_obj_dir / "optimized_mesh.glb",
            dst_transform_pkl=dst_obj_dir / "optimized_transform.pkl",
        )
        promoted = ok
        if not ok:
            print(f"  [postsim] coacd_world promote skip ({src_obj_dir.name} → {dst_obj_dir.name}): {msg}")
    except Exception as e:
        print(f"  [postsim] WARN coacd_world promote failed: {e}")
    if not promoted:
        stale_world = dst_obj_dir / "coacd_world"
        if stale_world.exists():
            shutil.rmtree(stale_world, ignore_errors=True)

    # Carry forward VLM physical_properties.json if present (see
    # sim_data/physical_properties_io.py for semantics).
    from sim_data.physical_properties_io import copy_physical_properties_sibling
    copy_physical_properties_sibling(src_obj_dir, dst_obj_dir)

    return None


def _copy_static(src_obj_dir: Path, dst_obj_dir: Path):
    """Copy optimized_mesh.glb + optimized_transform.pkl + coacd_world/ unchanged.

    Static objects don't move (T_rel = identity), so the cached colliders
    are still valid for dst. Carry them via the same promote helper that
    handles the dynamic case — with identity delta, this loads each src
    part, applies I, and re-saves with meta.json bound to dst's mesh+pkl
    paths/MD5s. That keeps the runtime fast-path alive AND decouples dst's
    meta from src's filesystem state (no path coupling — survives src move).
    """
    dst_obj_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("optimized_mesh.glb", "optimized_transform.pkl"):
        src = src_obj_dir / fname
        if src.exists():
            shutil.copy2(str(src), str(dst_obj_dir / fname))

    promoted = False
    try:
        from mesh.decomposer import promote_coacd_world_via_delta
        ok, msg = promote_coacd_world_via_delta(
            src_obj_dir=src_obj_dir,
            dst_obj_dir=dst_obj_dir,
            delta_world=np.eye(4),
            dst_mesh_path=dst_obj_dir / "optimized_mesh.glb",
            dst_transform_pkl=dst_obj_dir / "optimized_transform.pkl",
        )
        promoted = ok
        if not ok:
            print(f"  [postsim/static] coacd_world carry skip ({src_obj_dir.name} → {dst_obj_dir.name}): {msg}")
    except Exception as e:
        print(f"  [postsim/static] WARN coacd_world carry failed: {e}")
    if not promoted:
        stale_world = dst_obj_dir / "coacd_world"
        if stale_world.exists():
            shutil.rmtree(stale_world, ignore_errors=True)
    # Carry forward VLM physical_properties.json if present.
    from sim_data.physical_properties_io import copy_physical_properties_sibling
    copy_physical_properties_sibling(src_obj_dir, dst_obj_dir)


def process_scene(
    scene_dir: Path,
    src_exp_subdir: str,
    dst_exp_subdir: str,
    physics_subdir: str,
    force_rerun: bool,
) -> Dict[str, int]:
    """Materialize post-sim final for a single scene. Raises on hard failure."""
    scene_name = scene_dir.name
    src_exp = scene_dir / src_exp_subdir
    dst_exp = scene_dir / dst_exp_subdir

    src_final = src_exp / "final"
    src_physics = src_exp / physics_subdir
    transforms_path = src_physics / f"{scene_name}_transforms.npy"

    if not src_final.exists():
        raise FileNotFoundError(f"src final/ missing: {src_final}")
    if not transforms_path.exists():
        raise FileNotFoundError(f"transforms.npy missing: {transforms_path}")

    transforms = load_transforms(transforms_path)
    print(f"[{scene_name}] transforms.npy: {len(transforms)} dynamic entries")

    dst_final = dst_exp / "final"
    dst_final.mkdir(parents=True, exist_ok=True)

    n_dynamic = 0
    n_static_copy = 0
    n_skipped = 0
    n_errors = 0

    for obj_dir in sorted(src_final.iterdir()):
        if not obj_dir.is_dir():
            continue
        try:
            obj_id = int(obj_dir.name)
        except ValueError:
            continue  # skip non-integer dirs (e.g. "aligned_meshes")

        obj_name = f"optimized_mesh{obj_id}"
        dst_obj_dir = dst_final / obj_dir.name

        # Rerun gate
        if (dst_obj_dir / "optimized_mesh.glb").exists() and not force_rerun:
            n_skipped += 1
            continue

        if obj_name in transforms:
            l2c_final = np.asarray(transforms[obj_name], dtype=np.float64)
            err = _materialize_dynamic(obj_dir, dst_obj_dir, l2c_final)
            if err is not None:
                print(f"  [ERROR] {obj_dir.name}: {err}")
                n_errors += 1
            else:
                n_dynamic += 1
                print(f"  obj {obj_id}: materialized (dynamic)")
        else:
            _copy_static(obj_dir, dst_obj_dir)
            n_static_copy += 1
            print(f"  obj {obj_id}: copied unchanged (absent from transforms)")

    # Copy filter_ids.txt if present
    src_filter = src_final / "filter_ids.txt"
    if src_filter.exists():
        shutil.copy2(str(src_filter), str(dst_final / "filter_ids.txt"))
        print(f"  copied filter_ids.txt")

    # Symlink planes/
    src_planes = src_exp / "planes"
    if src_planes.exists():
        _symlink_planes(src_planes, dst_exp / "planes", force_rerun)
    else:
        print(f"  [WARN] src planes/ missing: {src_planes}")

    print(f"[{scene_name}] materialized={n_dynamic} copied={n_static_copy} "
          f"skipped={n_skipped} errors={n_errors} → {dst_exp}")

    return {
        "dynamic": n_dynamic,
        "static": n_static_copy,
        "skipped": n_skipped,
        "errors": n_errors,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Materialize post-sim pose as a new exp_subdir (mirrors final/).",
    )
    parser.add_argument("--batch_dir", type=Path, required=True,
                        help="Parent directory containing scene subdirectories.")
    parser.add_argument("--n_gpu", type=int, default=1,
                        help="Number of GPUs/workers for scene distribution.")
    parser.add_argument("--cur_idx", type=int, default=0,
                        help="Current GPU/worker index (0-based).")
    parser.add_argument("--src-exp-subdir", type=str, required=True,
                        help="Source exp subdirectory relative to each scene.")
    parser.add_argument("--dst-exp-subdir", type=str, required=True,
                        help="Destination exp subdirectory relative to each scene.")
    parser.add_argument("--physics-subdir", type=str, default="physics_output",
                        help="Settled-pose transform subdirectory under the source exp.")
    parser.add_argument("--force-rerun", action="store_true",
                        help="Overwrite existing destination files.")
    args = parser.parse_args()

    scene_dirs = get_scene_dirs(args.batch_dir, args.n_gpu, args.cur_idx)
    print(f"\n=== materialize_postsim_final ===")
    print(f"  {len(scene_dirs)} scenes assigned to worker {args.cur_idx}/{args.n_gpu}")
    print(f"  src: {args.src_exp_subdir}")
    print(f"  dst: {args.dst_exp_subdir}")
    print(f"  physics_subdir: {args.physics_subdir}")
    print(f"  force_rerun: {args.force_rerun}")

    total = {"dynamic": 0, "static": 0, "skipped": 0, "errors": 0}
    n_processed = 0
    for i, scene_dir in enumerate(scene_dirs):
        print(f"\n--- [{i+1}/{len(scene_dirs)}] {scene_dir.name} ---")
        src_exp = scene_dir / args.src_exp_subdir
        if not src_exp.exists():
            print(f"  [SKIP] src exp missing: {src_exp}")
            continue
        try:
            stats = process_scene(
                scene_dir,
                args.src_exp_subdir,
                args.dst_exp_subdir,
                args.physics_subdir,
                args.force_rerun,
            )
        except FileNotFoundError as e:
            # A scene whose upstream step failed must not stop the remaining scenes.
            print(f"  [ERROR] {scene_dir.name}: {e}")
            total["errors"] += 1
            continue
        for k in total:
            total[k] += stats[k]
        n_processed += 1

    print(f"\n=== Done: {n_processed} scenes processed ===")
    print(f"  dynamic={total['dynamic']} static={total['static']} "
          f"skipped={total['skipped']} errors={total['errors']}")

    if total["errors"] > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
