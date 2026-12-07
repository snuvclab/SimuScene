"""Regenerate SAM3D meshes (sam3d.glb + transforms.pkl) from released per-object masks.

Equivalent to steps 17 + 18 + 21 for the objects that step 21 kept, using the per-object masks
shipped in <scene>/<stage2_stem>/meshes/<idx>/ and mesh_mapping.json:

  source == "adjusted" (empty-image object, step 18):
      mask  = original_raw_mask.jpg   (the step-18 mask, before step 21 subtracted input-object masks)
      image = gemini_empty_img/0/filled.png
      depth = gemini_empty_img/0_depths/scaled_depth.npz
              (depth.npz if the object was re-sampled by the VLM mesh check, i.e. seed != 42 —
               the step-18 VLM retry uses the un-scaled depth; see resampler.retry_depth_path_18)
  otherwise (input-image object, step 17):
      mask  = raw_mask.jpg,  image = images/0/input.png,  depth = depths/0/depth.npz

Settings identical to steps 17/18: seed 42 (or per-object "sam3d_seed" from mesh_mapping.json
entries / sam3d_seed.txt), mesh-only decode, no zoom stage 2, 20k-face pymeshlab simplification.

The step-21 outputs (raw_mask.jpg, original_raw_mask.jpg, input_masked.png, phrase_*.txt,
mesh_mapping.json) are copied unchanged; only SAM3D outputs are regenerated.

Usage (env simuscene-sam3d):
  python -m simuscene.preprocess.sam3d_from_masks --data_root <DATA> --out_root <OUT> [--n_gpu N --cur_idx i]
If --out_root differs from --data_root, the scene inputs (images/, depths/, gemini_empty_img/) are
symlinked into the output scene directory.
"""
import argparse
import json
import shutil
from pathlib import Path

import pymeshlab  # noqa: F401  (import before torch in the simuscene-sam3d env)

from simuscene.sam3d.resampler import (DEFAULT_SEED, load_depth_and_pointmap, load_sam3d_model,  # noqa: E402
                                       run_single_inference_and_save)
from simuscene.preprocess._common import get_scene_dirs  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

LINK_INPUTS = ("images", "depths", "gemini_empty_img")
COPY_FILES = ("raw_mask.jpg", "original_raw_mask.jpg", "input_masked.png")
SAM3D_OUTPUTS = ("sam3d.glb", "transforms.pkl", "sam3d_canonical_5views.jpg", "reproj_on_input.png")


def _object_seed(entry: dict, obj_dir: Path) -> int:
    if entry.get("sam3d_seed") is not None:
        return int(entry["sam3d_seed"])
    f = obj_dir / "sam3d_seed.txt"
    if f.exists():
        return int(f.read_text().strip())
    return DEFAULT_SEED


def _object_inputs(scene: Path, entry: dict, obj_dir: Path, seed: int):
    """(image_path, depth_path, mask_path) used to generate this object."""
    if entry.get("source") == "adjusted":
        depth_dir = scene / "gemini_empty_img" / "0_depths"
        depth = depth_dir / "scaled_depth.npz"
        if seed != DEFAULT_SEED or not depth.exists():
            depth = depth_dir / "depth.npz"
        mask = obj_dir / "original_raw_mask.jpg"
        if not mask.exists():
            mask = obj_dir / "raw_mask.jpg"
        return scene / "gemini_empty_img" / "0" / "filled.png", depth, mask
    depth = scene / "depths" / "0" / "depth.npz"
    if not depth.exists():
        depth = scene / "depths" / "0" / "depth_moge.npz"
    return scene / "images" / "0" / "input.png", depth, obj_dir / "raw_mask.jpg"


def _phrase(obj_dir: Path) -> str:
    files = sorted(obj_dir.glob("phrase_*.txt"))
    return files[0].read_text().strip() if files else "object"


def process_scene(model, data_scene: Path, out_scene: Path, stage2_stem: str, force_rerun: bool,
                  simplify_mesh: bool = True, single_source: bool = False) -> dict:
    """single_source=True (the input_only route): every object, including empty-image
    ("adjusted") ones, is re-generated from the INPUT image with its raw_mask.jpg (seed 42, no zoom),
    and mesh_mapping.json is dropped so stage 2 treats all objects as input-image objects."""
    from inference import load_image

    in_meshes = data_scene / stage2_stem / "meshes"
    mapping_path = in_meshes / "mesh_mapping.json"
    if mapping_path.exists() and not single_source:
        mapping = json.loads(mapping_path.read_text())
    else:
        # Scenes without mesh_mapping.json have no empty-image objects: every object is an
        # input-image object (same SAM3D call as step 17: input image + MoGe depth + raw_mask,
        # seed 42, no zoom).
        ids = sorted(int(d.name) for d in in_meshes.iterdir() if d.is_dir() and d.name.isdigit())
        mapping = {"meshes": [{"output_idx": i, "source": "raw_vlm_filtered", "original_id": i} for i in ids]}
        print(f"[INFO] {data_scene.name}: no mesh_mapping.json -> {len(ids)} input-image objects")

    out_scene.mkdir(parents=True, exist_ok=True)
    if out_scene.resolve() != data_scene.resolve():
        for name in LINK_INPUTS:
            src, dst = data_scene / name, out_scene / name
            if src.exists() and not dst.exists():
                dst.symlink_to(src.resolve())
    out_meshes = out_scene / stage2_stem / "meshes"
    out_meshes.mkdir(parents=True, exist_ok=True)
    if mapping_path.exists() and not single_source and out_meshes.resolve() != in_meshes.resolve():
        shutil.copy2(mapping_path, out_meshes / "mesh_mapping.json")
    if single_source and (out_meshes / "mesh_mapping.json").exists():
        # keep provenance, but stage 2 must not see it (no empty-image objects in this route)
        shutil.move(str(out_meshes / "mesh_mapping.json"), str(out_meshes / "mesh_mapping.pre_single_source.json"))

    cache = {}
    n_done = 0
    for entry in mapping["meshes"]:
        idx = entry["output_idx"]
        obj_in, obj_out = in_meshes / str(idx), out_meshes / str(idx)
        if (obj_out / "sam3d.glb").exists() and (obj_out / "transforms.pkl").exists() and not force_rerun:
            print(f"[SKIP] {data_scene.name}/{idx}: sam3d.glb exists")
            continue
        obj_out.mkdir(parents=True, exist_ok=True)
        if obj_out.resolve() != obj_in.resolve():
            for name in COPY_FILES:
                if (obj_in / name).exists():
                    shutil.copy2(obj_in / name, obj_out / name)
            for f in obj_in.glob("phrase_*.txt"):
                shutil.copy2(f, obj_out / f.name)

        seed = DEFAULT_SEED if single_source else _object_seed(entry, obj_in)
        img_path, depth_path, mask_path = _object_inputs(data_scene, entry, obj_in, seed)
        key = (str(img_path), str(depth_path))
        if key not in cache:
            img_rgb = cv2.imread(str(img_path))[..., ::-1].copy()
            cache[key] = (load_image(str(img_path)), img_rgb, *load_depth_and_pointmap(depth_path))
        image, img_rgb, points, intr = cache[key]

        mask = (cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        mask = cv2.resize(mask, (img_rgb.shape[1], img_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        print(f"[SAM3D] {data_scene.name}/{idx} source={entry.get('source')} seed={seed} "
              f"img={img_path.name} depth={depth_path.name} mask={mask_path.name} ({int(mask.sum())} px)")

        tmp = obj_out / "_sam3d_tmp"
        if tmp.exists():
            shutil.rmtree(tmp)
        ok = run_single_inference_and_save(
            inference_model=model, image=image, mask=mask, img_cv2=img_rgb, phrase=_phrase(obj_in), seed=seed,
            dst_dir=tmp, points_tensor=points, intrinsics=intr, simplify_mesh=simplify_mesh,
            use_zooming_stage2=False, save_reproj=True)
        if ok:
            for name in SAM3D_OUTPUTS:
                if (tmp / name).exists():
                    shutil.move(str(tmp / name), str(obj_out / name))
            for name in ("input_masked.png", "raw_mask.jpg"):  # only if the dataset did not ship them
                if not (obj_out / name).exists() and (tmp / name).exists():
                    shutil.move(str(tmp / name), str(obj_out / name))
            n_done += 1
        else:
            shutil.copy2(tmp / "error.log", obj_out / "sam3d_error.log")
        shutil.rmtree(tmp, ignore_errors=True)
    return {"scene": data_scene.name, "n_objects": len(mapping["meshes"]), "n_generated": n_done}


def main():
    ap = argparse.ArgumentParser(description="Regenerate SAM3D meshes from released per-object masks")
    ap.add_argument("--data_root", type=Path, required=True)
    ap.add_argument("--out_root", type=Path, required=True)
    ap.add_argument("--stage2_stem", default="stage2_input_v3")
    ap.add_argument("--n_gpu", type=int, default=1)
    ap.add_argument("--cur_idx", type=int, default=0)
    ap.add_argument("--force_rerun", action="store_true")
    ap.add_argument("--scenes", nargs="*", default=None, help="optional subset of scene names")
    ap.add_argument("--single_source", action="store_true",
                    help="input_only route: regenerate every object from the input image and set mesh_mapping.json aside")
    ap.add_argument("--scenes_file", type=Path, default=None,
                    help="pipelines.tsv (scene<TAB>route); only scenes whose route equals --route")
    ap.add_argument("--route", default="input_only", help="route selected from --scenes_file (default input_only)")
    args = ap.parse_args()

    scenes = get_scene_dirs(args.data_root, args.n_gpu, args.cur_idx)
    if args.scenes:
        scenes = [s for s in scenes if s.name in set(args.scenes)]
    if args.scenes_file is not None:
        routes = dict(l.split("\t")[:2] for l in args.scenes_file.read_text().split("\n") if "\t" in l and not l.startswith("#"))
        scenes = [s for s in scenes if routes.get(s.name, "").strip() == args.route]
    if not scenes:
        print(f"[INFO] no scenes to process for this worker ({args.data_root})")
        return
    model = load_sam3d_model()
    for scene in scenes:
        print(process_scene(model, scene, args.out_root / scene.name, args.stage2_stem, args.force_rerun,
                            single_source=args.single_source))


if __name__ == "__main__":
    main()
