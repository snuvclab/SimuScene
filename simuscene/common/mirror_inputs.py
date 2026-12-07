#!/usr/bin/env python
"""Mirror the stage-2 inputs of every scene from a (read-only) DATA_ROOT into RUN_ROOT.

Only the files stage 2 actually reads are copied (as real files, symlinks are
dereferenced), so nothing downstream can ever write back into DATA_ROOT:

  images/0/input.png                         (required)
  depths/0/depth.npz                         (required, MoGe depth + intrinsics)
  planes/{floor,wall}_plane_params_cv.npy    (optional, scene floor / wall planes)
  gemini_empty_img/0/filled.png              (optional, empty-scene image)
  gemini_empty_img/0_depths/scaled_depth.npz (optional, empty-scene depth)
  <stage_dir>/<mesh_source>/                 (required, per-object SAM3D meshes, copied whole)

Usage: python -m simuscene.common.mirror_inputs DATA_ROOT RUN_ROOT [--stage-dir stage2_input_v3]
"""
import argparse
import shutil
import sys
from pathlib import Path

OPTIONAL_FILES = [
    "planes/floor_plane_params_cv.npy",
    "planes/wall_plane_params_cv.npy",
    "gemini_empty_img/0/filled.png",
    "gemini_empty_img/0_depths/scaled_depth.npz",
]


def _copy(src: Path, dst: Path, overwrite: bool):
    if dst.exists() and not overwrite:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src.resolve(), dst)


def mirror_scene(scene: Path, out: Path, stage_dir: str, mesh_source: str, overwrite: bool) -> bool:
    img = next((p for p in [scene / "images/0/input.png", scene / "images/0/input.jpg"] if p.exists()), None)
    depth = scene / "depths/0/depth.npz"
    meshes = scene / stage_dir / mesh_source
    if img is None or not depth.exists() or not meshes.is_dir():
        print(f"  [skip] {scene.name}: missing images/0/input.*, depths/0/depth.npz or {stage_dir}/{mesh_source}/")
        return False
    if img.suffix == ".png":
        _copy(img, out / "images/0/input.png", overwrite)
    elif overwrite or not (out / "images/0/input.png").exists():
        # Downstream steps (S2 resample worker, SAM3D) read images/0/input.png.
        from PIL import Image
        (out / "images/0").mkdir(parents=True, exist_ok=True)
        Image.open(img).convert("RGB").save(out / "images/0/input.png")
    _copy(depth, out / "depths/0/depth.npz", overwrite)
    for rel in OPTIONAL_FILES:
        if (scene / rel).exists():
            _copy(scene / rel, out / rel, overwrite)
    dst_meshes = out / stage_dir / mesh_source
    if overwrite and dst_meshes.exists():
        shutil.rmtree(dst_meshes)
    if not dst_meshes.exists():
        shutil.copytree(meshes.resolve(), dst_meshes, symlinks=False)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_root", type=Path)
    ap.add_argument("run_root", type=Path)
    ap.add_argument("--stage-dir", default="stage2_input_v3")
    ap.add_argument("--mesh-source", default="meshes")
    ap.add_argument("--scenes", nargs="*", default=None, help="optional subset of scene names")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    if a.run_root.resolve() == a.data_root.resolve():
        sys.exit("RUN_ROOT must differ from DATA_ROOT")
    scenes = [d for d in sorted(a.data_root.iterdir()) if d.is_dir() and (d / "images").is_dir()]
    if a.scenes:
        scenes = [d for d in scenes if d.name in set(a.scenes)]
    n = sum(mirror_scene(s, a.run_root / s.name, a.stage_dir, a.mesh_source, a.overwrite) for s in scenes)
    print(f"Mirrored {n}/{len(scenes)} scenes from {a.data_root} -> {a.run_root}")
    return 0 if n else 1


if __name__ == "__main__":
    sys.exit(main())
