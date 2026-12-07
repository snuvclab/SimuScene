"""SAM3D per-object mesh generation (preprocessing steps 17 / 18) + optional VLM mesh check & seed retry.

Two uses:
  (a) CLI for preprocessing:
        python -m simuscene.sam3d.resampler --step 17 --scene_dir <ROOT> --max_attempts 0 \
            --simplify_mesh --use_raw_mask --force_rerun --filter_obj_by_size --vlm_filtered_mask
        python -m simuscene.sam3d.resampler --step 18 --scene_dir <ROOT> --max_attempts 0 \
            --simplify_mesh --use_raw_mask --use_empty_depth --filter_obj_by_size --vlm_filtered_mask
  (b) library for the inline DRO resample worker:
        from simuscene.sam3d.resampler import load_sam3d_model, load_depth_and_pointmap, \
            run_single_inference_and_save

Step 17: objects of the input image   images/0/input.png + depths/0/depth.npz
         masks  masks_sq_vlm_filtered/0/mask.torch  -> meshes/0/sam3d_prefiltered_sq_vlm_filtered_raw/<id>/
Step 18: objects of the empty image   gemini_empty_img/0/filled.png + gemini_empty_img/0_depths/scaled_depth.npz
         masks  gemini_empty_img/0_mask_vlm_filtered/mask.torch (+ vlm keep ids)
                -> gemini_empty_img/0_sam3d_raw_edepth_vlm_filtered/<id>/

Per object: sam3d.glb (camera/P3D space, simplified to 20k faces), transforms.pkl, raw_mask.jpg,
input_masked.png, phrase_*.txt, sam3d_canonical_5views.jpg, reproj_on_input.png.
"""
import argparse
import json
import pickle
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pymeshlab  # noqa: F401  (must be imported before torch in the simuscene-sam3d env)

from simuscene.sam3d.paths import REPO_ROOT, ckpt_path, setup_sam3d_env

setup_sam3d_env()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import trimesh  # noqa: E402
from PIL import Image  # noqa: E402
from tqdm import tqdm  # noqa: E402

from simuscene.sam3d.mesh_utils import simplify_with_pymeshlab  # noqa: E402,F401

DEFAULT_SEED = 42
N_MAX_OBJS = 15
SIMPLIFY_TARGET_FACES = 20_000


# ---------------------------------------------------------------------------
# Model / data loading
# ---------------------------------------------------------------------------

def load_sam3d_model(overlay_ckpt: Optional[Path] = None):
    """Load SAM3D inference model (expensive, call once). Optionally merge the DRO LoRA overlay."""
    from inference import Inference
    config_path = ckpt_path("sam-3d-objects", "checkpoints", "pipeline.yaml")
    model = Inference(str(config_path), compile=False)
    if overlay_ckpt is not None:
        from simuscene.sam3d.dro_overlay import apply_ss_generator_overlay
        apply_ss_generator_overlay(model, overlay_ckpt)
    return model


def load_depth_and_pointmap(depth_path: Path):
    """Load pointmap & intrinsics from a MoGe depth.npz, transform pointmap to PyTorch3D camera space."""
    from pytorch3d.transforms import Transform3d
    from sam3d_objects.pipeline.inference_pipeline_pointmap import camera_to_pytorch3d_camera

    depth_data = np.load(depth_path)
    pointmap = torch.from_numpy(depth_data['points']).float()
    camera_convention_transform = (
        Transform3d()
        .rotate(camera_to_pytorch3d_camera(device=pointmap.device).rotation)
        .to(pointmap.device)
    )
    points_tensor = camera_convention_transform.transform_points(pointmap)
    intrinsics = torch.from_numpy(depth_data['intrinsics'].reshape(3, 3).astype(np.float32)).float()
    return points_tensor, intrinsics


def render_mesh_p3d(mesh: trimesh.Trimesh, intrinsics: np.ndarray, image_size: tuple,
                    device: str = "cuda") -> np.ndarray:
    """Render a trimesh (P3D camera space, identity camera) with given intrinsics -> HxWx3 uint8 RGB.
    Normalized intrinsics (fx < 10) are denormalized to pixels."""
    from pytorch3d.renderer import (BlendParams, HardPhongShader, MeshRasterizer, MeshRenderer,
                                    PerspectiveCameras, PointLights, RasterizationSettings,
                                    TexturesVertex)
    from pytorch3d.structures import Meshes

    imgH, imgW = image_size
    verts = torch.from_numpy(mesh.vertices.astype(np.float32).copy()).float().to(device)
    faces = torch.from_numpy(mesh.faces.astype(np.int64)).long().to(device)
    if mesh.visual.vertex_colors is not None:
        vcolors = mesh.visual.vertex_colors[:, :3].astype(np.float32) / 255.0
    else:
        vcolors = np.ones((len(mesh.vertices), 3), dtype=np.float32) * 0.7
    vcolors = torch.from_numpy(vcolors.astype(np.float32)).float().to(device)
    p3d_mesh = Meshes(verts=[verts], faces=[faces],
                      textures=TexturesVertex(verts_features=vcolors.unsqueeze(0)))

    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    if fx < 10:
        fx, fy, cx, cy = fx * imgW, fy * imgH, cx * imgW, cy * imgH

    cameras = PerspectiveCameras(
        device=device,
        R=torch.eye(3, dtype=torch.float32, device=device).unsqueeze(0),
        T=torch.zeros(1, 3, dtype=torch.float32, device=device),
        focal_length=torch.tensor([[float(fx), float(fy)]], dtype=torch.float32, device=device),
        principal_point=torch.tensor([[float(cx), float(cy)]], dtype=torch.float32, device=device),
        image_size=torch.tensor([[imgH, imgW]], dtype=torch.float32, device=device),
        in_ndc=False,
    )
    raster_settings = RasterizationSettings(image_size=(imgH, imgW), blur_radius=0.0, faces_per_pixel=1,
                                            bin_size=0, cull_backfaces=False)
    lights = PointLights(device=device, location=[[0.0, 0.0, -3.0]], ambient_color=[[1.0, 1.0, 1.0]],
                         diffuse_color=[[0.0, 0.0, 0.0]], specular_color=[[0.0, 0.0, 0.0]])
    renderer = MeshRenderer(
        rasterizer=MeshRasterizer(cameras=cameras, raster_settings=raster_settings),
        shader=HardPhongShader(device=device, cameras=cameras, lights=lights,
                               blend_params=BlendParams(background_color=(0.0, 0.0, 0.0))),
    )
    with torch.no_grad():
        images = renderer(p3d_mesh)
    return (images[0, ..., :3].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)


def _save_reproj(mesh: trimesh.Trimesh, intrinsics: torch.Tensor, img_rgb: np.ndarray, dst: Path) -> None:
    """Per-object reprojection on the input view (1x3: input | rendered | overlay)."""
    imgH, imgW = img_rgb.shape[:2]
    try:
        render = render_mesh_p3d(mesh, intrinsics.numpy(), (imgH, imgW), device="cuda")
        m = render.sum(axis=-1) > 0
        overlay = img_rgb.copy()
        overlay[m] = (0.2 * overlay[m].astype(np.float32) + 0.8 * render[m].astype(np.float32)).astype(np.uint8)
        Image.fromarray(np.concatenate([img_rgb, render, overlay], axis=1)).save(dst)
    except Exception as e:
        print(f"[WARN] Failed to render per-object reproj ({dst}): {e}")


# ---------------------------------------------------------------------------
# Single-object inference
# ---------------------------------------------------------------------------

def run_single_inference_and_save(
    inference_model,
    image,  # PIL/np image from inference.load_image
    mask: np.ndarray,  # HxW uint8 {0,1}
    img_cv2: np.ndarray,  # HxWx3 RGB
    phrase: str,
    seed: int,
    dst_dir: Path,
    points_tensor: Optional[torch.Tensor] = None,
    intrinsics: Optional[torch.Tensor] = None,
    simplify_mesh: bool = False,
    use_zooming_stage2: bool = False,
    skip_canonical_render: bool = False,
    save_reproj: bool = False,
) -> bool:
    """Run SAM3D inference for a single object with given seed and save outputs.
    Returns True on success, False on failure."""
    from pytorch3d.transforms import quaternion_to_matrix
    from sam3d_objects.data.dataset.tdfy.transforms_3d import compose_transform

    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    try:
        kwargs = dict(seed=seed, decode_formats=["mesh"], use_zooming_stage2=use_zooming_stage2)
        if points_tensor is not None:
            kwargs["pointmap"] = points_tensor.clone().detach()
        if intrinsics is not None:
            kwargs["intrinsics"] = intrinsics.clone().detach()
        output = inference_model(image, mask, **kwargs)
    except Exception as e:
        print(f"[ERROR] Inference failed (seed={seed}): {e}")
        with open(dst_dir / "error.log", "w") as f:
            f.write(str(e))
        return False

    masked_img = img_cv2 * mask[..., None]
    masked_img = np.concatenate([masked_img, mask[..., None] * 255], axis=-1)
    Image.fromarray(masked_img).save(dst_dir / "input_masked.png")

    safe_phrase = phrase.replace(" ", "_").replace("/", "_")
    with open(dst_dir / f"phrase_{safe_phrase}.txt", "w") as f:
        f.write(str(phrase))

    cv2.imwrite(str(dst_dir / "raw_mask.jpg"), (mask * 255).astype(np.uint8))

    if use_zooming_stage2 and "stage2_input_rgb_image" in output:
        stage2_img = output["stage2_input_rgb_image"].squeeze().permute(1, 2, 0).cpu().numpy() * 255
        cv2.imwrite(str(dst_dir / "stage2_input.png"), stage2_img[..., ::-1].astype(np.uint8))

    quat_l2c = output['rotation']
    scale_l2c = output['scale']
    trans_l2c = output['translation']
    R_l2c = quaternion_to_matrix(quat_l2c)
    l2c_transform = compose_transform(scale=scale_l2c, rotation=R_l2c, translation=trans_l2c)

    mesh_verts_rgba = output['mesh'][0].vertex_attrs.cpu().numpy()[:, :4]  # [0,1]
    mesh_verts_rgba = np.clip(mesh_verts_rgba * 255.0, 0, 255).astype(np.uint8)
    mesh_verts = l2c_transform.transform_points(output['mesh'][0].vertices.unsqueeze(0))
    mesh_verts = mesh_verts.squeeze(0).cpu().numpy()
    mesh_faces = output['mesh'][0].faces.cpu().numpy()

    if simplify_mesh:
        try:
            V2, F2, C2 = simplify_with_pymeshlab(mesh_verts, mesh_faces, mesh_verts_rgba, SIMPLIFY_TARGET_FACES)
        except Exception:
            print(f"[WARN] Mesh simplification failed (seed={seed}). Using original.")
            V2, F2, C2 = mesh_verts, mesh_faces, mesh_verts_rgba
    else:
        V2, F2, C2 = mesh_verts, mesh_faces, mesh_verts_rgba

    mesh = trimesh.Trimesh(vertices=V2, faces=F2, vertex_colors=C2, process=False)
    mesh.export(dst_dir / "sam3d.glb")

    with open(dst_dir / "transforms.pkl", "wb") as f:
        pickle.dump({
            'l2c_transform': l2c_transform.get_matrix().cpu().numpy(),
            'rotation': R_l2c.cpu().numpy(),
            'scale': scale_l2c.cpu().numpy(),
            'translation': trans_l2c.cpu().numpy(),
            '6d_rot_normalized': output['6drotation_normalized'].cpu().numpy(),
            'intrinsics': output['intrinsics'].cpu().numpy(),
        }, f)

    # 5-view canonical render from the exported glb (inverted back to canonical via transforms.pkl).
    if not skip_canonical_render:
        try:
            # Render the raw SAM3D output mesh (canonical frame). This image
            # is what the step-18 VLM mesh check judges.
            from simuscene.sam3d.canonical_render import render_5views_cross_mesh
            render_5views_cross_mesh(output['mesh'][0], str(dst_dir / "sam3d_canonical_5views.jpg"), image_size=512)
        except Exception as e:
            print(f"[ERROR] Failed to render canonical views (seed={seed}): {e}")
            with open(dst_dir / "canonical_views_error.log", "w") as f:
                f.write(str(e))

    if save_reproj and intrinsics is not None:
        _save_reproj(mesh, intrinsics, img_cv2, dst_dir / "reproj_on_input.png")

    print(f"  Saved mesh (seed={seed}) to {dst_dir}")
    return True


def copy_instance_files(src_dir: Path, dst_dir: Path):
    """Copy key per-instance files from src to dst."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    key_files = [
        "sam3d.glb", "sam3d_canonical_5views.jpg", "input_masked.png", "raw_mask.jpg", "transforms.pkl",
        "vlm_mesh_check.json", "vlm_mesh_check_input.jpg", "vlm_mesh_check_prompt.txt", "stage2_input.png",
        "reproj_on_input.png",
    ]
    for f in src_dir.glob("phrase_*.txt"):
        shutil.copy2(f, dst_dir / f.name)
    for fname in key_files:
        if (src_dir / fname).exists():
            shutil.copy2(src_dir / fname, dst_dir / fname)


# ---------------------------------------------------------------------------
# Scene jobs for steps 17 / 18
# ---------------------------------------------------------------------------

def _save_tag_17(args) -> str:
    tag = '_sq'
    if args.vlm_filtered_mask:
        tag += '_vlm_filtered'
    tag += '_raw' if args.use_raw_mask else '_inst'
    if args.use_zooming_stage2:
        tag += '_zoom2'
    return tag


def _save_tag_18(args) -> str:
    tag = '_raw' if args.use_raw_mask else '_inst'
    if args.use_zooming_stage2:
        tag += '_zoom2'
    if args.use_empty_depth:
        tag += '_edepth'
    if args.vlm_filtered_mask:
        tag += '_vlm_filtered'
    return tag


def load_vlm_filter_keep_ids(vlm_debug_path: Path):
    """Return set of "keep" IDs from a vlm_filter_debug.json, or None if unavailable."""
    if not vlm_debug_path.exists():
        return None
    with open(vlm_debug_path) as f:
        vlm_debug = json.load(f)
    keep_list = vlm_debug.get('keep')
    if isinstance(keep_list, list) and len(keep_list) > 0:
        if isinstance(keep_list[0], dict):
            return set(item['id'] for item in keep_list if 'id' in item)
        return set(keep_list)
    return None


def load_masks_from_torch(mask_data_path: Path, use_raw_mask: bool) -> Tuple[Dict[int, np.ndarray], dict]:
    """Read a mask.torch (instance_masks [1,H,W] ids, raw_masks {id: HxW}, phrases[0][0] {id: str})."""
    mask_info = torch.load(mask_data_path, weights_only=False, map_location='cpu')
    phrases = mask_info['phrases'][0][0]
    if len(phrases) == 0:
        return {}, phrases
    all_masks = mask_info['instance_masks'][0]
    raw_masks_dict = mask_info.get('raw_masks')
    use_raw = use_raw_mask and raw_masks_dict is not None
    if use_raw_mask and not use_raw:
        print(f"[WARN] --use_raw_mask but raw_masks not found in {mask_data_path}; using instance_masks.")
    masks = {}
    for i in all_masks.reshape(-1).unique().tolist():
        if i == 0:
            continue
        if use_raw and i in raw_masks_dict:
            m = raw_masks_dict[i]
            mask = m.numpy().astype(bool) if isinstance(m, torch.Tensor) else np.array(m).astype(bool)
        else:
            mask = (all_masks == i).numpy().astype(bool)
        masks[i] = mask
    return masks, phrases


def select_by_size(masks: Dict[int, np.ndarray], filter_obj_by_size: bool) -> List[int]:
    """Keep the N_MAX_OBJS largest (2D bbox area) objects if there are more than N_MAX_OBJS."""
    if filter_obj_by_size and len(masks) > N_MAX_OBJS:
        def bbox_area(m):
            m = m[-1] if m.ndim == 3 else m
            h0, h1 = np.where(np.any(m, axis=1))[0][[0, -1]]
            w0, w1 = np.where(np.any(m, axis=0))[0][[0, -1]]
            return (h1 - h0) * (w1 - w0)
        ids = sorted(masks.keys(), key=lambda k: bbox_area(masks[k]), reverse=True)[:N_MAX_OBJS]
        print(f"Filtered objects by size: {len(masks)} -> {len(ids)}")
        return ids
    return sorted(masks.keys())


def step17_paths(args, scene: Path) -> Tuple[Path, Path, Path, Path]:
    """(output_path, input_img_path, depth_path, mask_data_path) for step 17 (raw_images mode, view 0)."""
    mask_stem = args.mask_stem_name or ('masks_sq_vlm_filtered' if args.vlm_filtered_mask else 'masks_sq')
    output_path = scene / 'meshes' / '0' / (args.out_path or ('sam3d_prefiltered' + _save_tag_17(args)))
    depth_path = scene / 'depths' / '0' / 'depth.npz'
    if not depth_path.exists():
        depth_path = scene / 'depths' / '0' / 'depth_moge.npz'
    return output_path, scene / 'images' / '0' / 'input.png', depth_path, scene / mask_stem / '0' / 'mask.torch'


def step18_paths(args, scene: Path) -> Tuple[Path, Optional[Path], Path, Path]:
    """(output_path, input_img_path, depth_path, mask_dir) for step 18."""
    gdir = scene / args.stem_name
    output_path = gdir / f'{args.exp_id}_sam3d{_save_tag_18(args)}'
    filled = gdir / args.exp_id / 'filled.png'
    if filled.exists():
        input_img_path = filled
    else:
        pngs = sorted((gdir / args.exp_id).glob('*.png')) if (gdir / args.exp_id).exists() else []
        input_img_path = pngs[0] if pngs else None
    if args.use_empty_depth:
        depth_path = gdir / f'{args.exp_id}_depths' / 'scaled_depth.npz'
        if not depth_path.exists():
            depth_path = gdir / f'{args.exp_id}_depths' / 'depth.npz'
    else:
        depth_path = scene / 'depths' / '0' / 'depth.npz'
    mask_dir = gdir / (f'{args.exp_id}_mask_vlm_filtered' if args.vlm_filtered_mask else f'{args.exp_id}_mask')
    return output_path, input_img_path, depth_path, mask_dir


def retry_depth_path_18(args, scene: Path) -> Path:
    """Depth used by the VLM-retry phase of step 18.

    The retry phase uses `<exp_id>_depths/depth.npz` (un-scaled MoGe depth of the empty image)
    rather than `scaled_depth.npz` used by the first attempt, so retried objects reproduce the
    released meshes.
    """
    if args.use_empty_depth:
        return scene / args.stem_name / f'{args.exp_id}_depths' / 'depth.npz'
    return scene / 'depths' / '0' / 'depth.npz'


def run_scene_objects(model, output_path: Path, input_img_path: Path, depth_path: Path,
                      masks: Dict[int, np.ndarray], phrases: dict, ids: List[int], args) -> None:
    """Run SAM3D for each selected object of a scene and write <output_path>/<id>/..."""
    from inference import load_image

    img_cv2 = cv2.imread(str(input_img_path))[..., ::-1].copy()  # RGB
    image = load_image(str(input_img_path))
    points_tensor, intrinsics = load_depth_and_pointmap(depth_path)
    output_path.mkdir(parents=True, exist_ok=True)

    for i in tqdm(ids, desc="Processing instances"):
        mask = masks[i]
        if mask.ndim == 3:
            mask = mask[-1]
        mask = cv2.resize(mask.astype(np.uint8), (img_cv2.shape[1], img_cv2.shape[0]),
                          interpolation=cv2.INTER_NEAREST)
        print(f"Mask ID: {i}, Size: {int(mask.sum())}")
        run_single_inference_and_save(
            inference_model=model, image=image, mask=mask, img_cv2=img_cv2,
            phrase=str(phrases[i]) if i in phrases else "object", seed=args.seed,
            dst_dir=output_path / str(i), points_tensor=points_tensor, intrinsics=intrinsics,
            simplify_mesh=args.simplify_mesh, use_zooming_stage2=args.use_zooming_stage2,
            save_reproj=True,
        )

    # Scene-level done marker (placeholder layout; splat rendering is not used in the release).
    inp = cv2.resize(cv2.imread(str(input_img_path)), (512, 512))
    cv2.imwrite(str(output_path / "reproj_on_input.png"),
                np.concatenate([inp, np.zeros_like(inp), np.zeros_like(inp)], axis=1))


def run_step(args, model, scenes: List[Path]) -> List[Tuple[Path, Path, Path]]:
    """Generate meshes for every scene. Returns [(output_path, input_img, retry_depth)]."""
    done = []
    for scene in tqdm(scenes, desc=f"Step {args.step}"):
        if args.step == "17":
            output_path, input_img_path, depth_path, mask_path = step17_paths(args, scene)
            if not input_img_path.exists():
                continue
            if not mask_path.exists():
                print(f"[WARN] Mask not found: {mask_path}. Skipping.")
                continue
            retry_depth = depth_path
        else:
            output_path, input_img_path, depth_path, mask_dir = step18_paths(args, scene)
            mask_path = mask_dir / 'mask.torch'
            if input_img_path is None or not mask_path.exists() or not depth_path.exists():
                print(f"[WARN] {scene.name}: missing empty image / mask / depth, skipping.")
                continue
            retry_depth = retry_depth_path_18(args, scene)

        done.append((output_path, input_img_path, retry_depth))
        if (output_path / "reproj_on_input.png").exists():
            if not args.force_rerun:
                print(f"Skipping {scene.name}: output exists ({output_path})")
                continue
            shutil.rmtree(output_path)

        masks, phrases = load_masks_from_torch(mask_path, args.use_raw_mask)
        if not masks:
            print(f"[WARN] No detection found in {mask_path}. Skipping.")
            continue
        if args.step == "18" and args.vlm_filtered_mask:
            keep = load_vlm_filter_keep_ids(mask_dir / 'vlm_request' / 'vlm_filter_debug.json')
            if keep is not None:
                masks = {k: v for k, v in masks.items() if k in keep}
                print(f"[VLM Filter] keep ids {sorted(keep)} -> {len(masks)} objects")
        ids = select_by_size(masks, args.filter_obj_by_size)
        print(f"[INFO] {scene.name}: {len(ids)} objects, mask={mask_path}, depth={depth_path}")
        run_scene_objects(model, output_path, input_img_path, depth_path, masks, phrases, ids, args)
    return done


# ---------------------------------------------------------------------------
# VLM mesh check + seed retry
# ---------------------------------------------------------------------------

def resample_scene_objects(output_path: Path, input_img_path: Path, depth_path: Path, vlm_checker,
                           max_attempts: int, vlm_confidence_threshold: float, simplify_mesh: bool,
                           use_zooming_stage2: bool, base_seed: int = DEFAULT_SEED, inference_model=None):
    """VLM-check existing objects in output_path and retry failed ones with seeds base_seed+1..
    Returns summary dict (also written to resampler_summary.json by the caller)."""
    from inference import load_image

    summary = {"objects": {}, "total_objects": 0, "passed_initial": 0, "retried": 0, "final_passed": 0}
    instance_dirs = sorted([d for d in output_path.iterdir() if d.is_dir() and d.name.isdigit()],
                           key=lambda d: int(d.name))
    if not instance_dirs:
        return summary
    summary["total_objects"] = len(instance_dirs)

    failed_objects = {}
    for inst_dir in instance_dirs:
        inst_id = inst_dir.name
        if not (inst_dir / "sam3d.glb").exists():
            summary["objects"][inst_id] = {"status": "inference_failed", "attempts": 0, "best_seed": None}
            continue
        if not (inst_dir / "sam3d_canonical_5views.jpg").exists():
            summary["objects"][inst_id] = {"status": "no_render", "attempts": 0, "best_seed": None}
            continue
        attempts_dir = inst_dir / "_attempts" / f"seed_{base_seed}"
        attempts_dir.mkdir(parents=True, exist_ok=True)
        for f in inst_dir.iterdir():
            if f.is_file():
                shutil.copy2(f, attempts_dir / f.name)
        res = vlm_checker.check_mesh_from_dir(mesh_instance_dir=attempts_dir, input_image_path=input_img_path)
        conf = res.get("confidence", 0)
        if res.get("pass", True) and conf >= vlm_confidence_threshold:
            summary["passed_initial"] += 1
            summary["objects"][inst_id] = {"status": "passed", "attempts": 1, "best_seed": base_seed,
                                           "confidence": conf}
            print(f"[Resampler] {inst_id}: PASS (seed={base_seed}, conf={conf:.2f})")
        else:
            failed_objects[inst_id] = {"best_seed": base_seed, "best_confidence": conf, "inst_dir": inst_dir}
            print(f"[Resampler] {inst_id}: FAIL (seed={base_seed}, conf={conf:.2f})")

    if not failed_objects:
        summary["final_passed"] = summary["passed_initial"]
        return summary

    print(f"\n[Resampler] Retrying {len(failed_objects)} objects (up to {max_attempts - 1} more attempts)...")
    summary["retried"] = len(failed_objects)
    if inference_model is None:
        inference_model = load_sam3d_model()
    image = load_image(str(input_img_path))
    img_cv2 = cv2.imread(str(input_img_path))[..., ::-1].copy()
    points_tensor, intrinsics = (None, None)
    if depth_path is not None and depth_path.exists():
        points_tensor, intrinsics = load_depth_and_pointmap(depth_path)

    for inst_id, info in failed_objects.items():
        inst_dir, best_seed, best_conf = info["inst_dir"], info["best_seed"], info["best_confidence"]
        mask_path = inst_dir / "raw_mask.jpg"
        if not mask_path.exists():
            mask_path = inst_dir / "_attempts" / f"seed_{base_seed}" / "raw_mask.jpg"
        if not mask_path.exists():
            summary["objects"][inst_id] = {"status": "no_mask_for_retry", "attempts": 1, "best_seed": base_seed}
            continue
        mask = (cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        mask = cv2.resize(mask, (img_cv2.shape[1], img_cv2.shape[0]), interpolation=cv2.INTER_NEAREST)
        phrase_files = list(inst_dir.glob("phrase_*.txt"))
        phrase = phrase_files[0].read_text().strip() if phrase_files else "object"

        n_attempts = 1
        for attempt_idx in range(1, max_attempts):
            seed = base_seed + attempt_idx
            n_attempts = attempt_idx + 1
            attempt_dir = inst_dir / "_attempts" / f"seed_{seed}"
            print(f"[Resampler] {inst_id}: trying seed={seed} (attempt {n_attempts}/{max_attempts})")
            if not run_single_inference_and_save(
                    inference_model=inference_model, image=image, mask=mask, img_cv2=img_cv2, phrase=phrase,
                    seed=seed, dst_dir=attempt_dir, points_tensor=points_tensor, intrinsics=intrinsics,
                    simplify_mesh=simplify_mesh, use_zooming_stage2=use_zooming_stage2, save_reproj=True):
                continue
            res = vlm_checker.check_mesh_from_dir(mesh_instance_dir=attempt_dir, input_image_path=input_img_path)
            conf = res.get("confidence", 0)
            if conf > best_conf:
                best_conf, best_seed = conf, seed
            if res.get("pass", True) and conf >= vlm_confidence_threshold:
                print(f"[Resampler] {inst_id}: PASS (seed={seed}, conf={conf:.2f})")
                break
            print(f"[Resampler] {inst_id}: FAIL (seed={seed}, conf={conf:.2f})")

        best_attempt_dir = inst_dir / "_attempts" / f"seed_{best_seed}"
        if best_attempt_dir.exists():
            for f in inst_dir.iterdir():
                if f.is_file():
                    f.unlink()
            copy_instance_files(best_attempt_dir, inst_dir)
            print(f"[Resampler] {inst_id}: selected best seed={best_seed} (conf={best_conf:.2f})")
        final_passed = best_conf >= vlm_confidence_threshold
        summary["objects"][inst_id] = {"status": "passed" if final_passed else "failed_all",
                                       "attempts": n_attempts, "best_seed": best_seed, "confidence": best_conf}
        if final_passed:
            summary["final_passed"] += 1

    summary["final_passed"] += summary["passed_initial"]
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description='SAM3D mesh generation for steps 17/18 (+ VLM mesh check & retry)')
    p.add_argument('--step', type=str, required=True, choices=['17', '18'],
                   help='17 = input-image objects, 18 = empty-image objects')
    p.add_argument('--max_attempts', type=int, default=0,
                   help='Max total attempts per object (0 = no VLM check)')
    p.add_argument('--vlm_confidence_threshold', type=float, default=0.5)
    p.add_argument('--vlm_backend', type=str, default=None,
                   help='VLM backend for the mesh check (default: env VLM_BACKEND / auto)')
    p.add_argument('--scene_dir', type=Path, required=True)
    p.add_argument('--simplify_mesh', action='store_true')
    p.add_argument('--skip_saving_splats', action='store_true', help='(kept for CLI compatibility; always on)')
    p.add_argument('--n_gpu', type=int, default=1)
    p.add_argument('--cur_idx', type=int, default=0)
    p.add_argument('--force_rerun', action='store_true')
    p.add_argument('--filter_obj_by_size', action='store_true')
    p.add_argument('--use_raw_mask', action='store_true')
    p.add_argument('--use_zooming_stage2', action='store_true')
    p.add_argument('--vlm_filtered_mask', action='store_true')
    p.add_argument('--seed', type=int, default=DEFAULT_SEED)
    p.add_argument('--sam3d_ss_generator_overlay_ckpt', type=Path, default=None,
                   help='Optional DRO LoRA overlay checkpoint')
    # step 17
    p.add_argument('--mode', default='raw_images', choices=['raw_images'])
    p.add_argument('--out_path', type=str, default=None)
    p.add_argument('--mask_stem_name', type=str, default=None)
    # step 18
    p.add_argument('--use_empty_depth', action='store_true')
    p.add_argument('--stem_name', type=str, default='gemini_empty_img')
    p.add_argument('--exp_id', type=str, default='0')
    args = p.parse_args()

    from simuscene.common.scene_distributor import get_scene_dirs
    scenes = get_scene_dirs(args.scene_dir, args.n_gpu, args.cur_idx, verbose=False)
    assert scenes, f"No scenes found in {args.scene_dir}"
    model = load_sam3d_model(args.sam3d_ss_generator_overlay_ckpt)
    done = run_step(args, model, scenes)

    if args.max_attempts <= 0:
        print("[Resampler] max_attempts=0, done (no VLM check).")
        return

    from simuscene.sam3d.vlm_mesh_check import VLMMeshChecker
    vlm_checker = VLMMeshChecker(backend=args.vlm_backend)
    for output_path, input_img_path, retry_depth in done:
        if not output_path.exists():
            continue
        print(f"\n[Resampler] Checking {output_path}")
        summary = resample_scene_objects(
            output_path=output_path, input_img_path=input_img_path, depth_path=retry_depth,
            vlm_checker=vlm_checker, max_attempts=args.max_attempts,
            vlm_confidence_threshold=args.vlm_confidence_threshold, simplify_mesh=args.simplify_mesh,
            use_zooming_stage2=args.use_zooming_stage2, base_seed=args.seed, inference_model=model)
        with open(output_path / "resampler_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
    print("\n[Resampler] Done.")


if __name__ == "__main__":
    main()
