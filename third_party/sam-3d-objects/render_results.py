"""
We use GS for rendering (not blender here)
"""
from copy import deepcopy
import os

# not ideal to put that here
os.environ["CUDA_HOME"] = os.environ["CONDA_PREFIX"]
os.environ["LIDRA_SKIP_INIT"] = "true"

import argparse

from PIL import Image
from tqdm import tqdm
from pathlib import Path

import cv2
import torch
import pickle
import imageio
import numpy as np

import json
import trimesh
import sys
sys.path.append("notebook")

from mesh_alignment import crop_mesh_with_mask, extract_target_points, align_mesh_to_pointcloud
from sam3d_objects.model.backbone.tdfy_dit.representations.gaussian.gaussian_model import Gaussian
from inference import Inference, ready_gaussian_for_video_rendering, load_image, load_masks, display_image, make_scene, render_video, interactive_visualizer
from sam3d_objects.model.backbone.tdfy_dit.utils import render_utils


def align_meshes(args):
    input_img_path = args.data_path / 'input.png'
    data_dir = args.data_path.parents[1] 
    exp_id = args.data_path.stem

    # load depths / intrinsics
    first_rgb = cv2.imread(str(input_img_path))
    height, width = first_rgb.shape[:2]
    depth_path = data_dir / 'depths' / exp_id / 'depth.npz'
    if depth_path.exists():
        # It's mono-image case
        depth_data = np.load(depth_path)
        first_depth = depth_data['depth']
        first_depth = cv2.resize(first_depth, (width, height), interpolation=cv2.INTER_NEAREST)
        
        K = depth_data['intrinsics']  # (3, 3)
        K[0,0] = K[0,0] * width
        K[1,1] = K[1,1] * height
        K[0,2] = K[0,2] * width
        K[1,2] = K[1,2] * height
        
        vggt2metric = depth_data.get('vggt2metric', 1.0)
        if isinstance(vggt2metric, np.ndarray):
            vggt2metric = vggt2metric.item()
    else:
        raise ValueError("Depth file not found!")
    
    
    print(f"[INFO] Using vggt2metric: {vggt2metric}")
    

    focal_length = K[0,0]  # assuming fx == fy
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Now loop through meshes
    if args.pre_filtering:
        print("[INFO] Using pre-filtered masks!")
        mesh_dir = data_dir / 'meshes' / exp_id / 'sam3d_prefiltered'
    else:
        mesh_dir = data_dir / 'meshes' / exp_id / 'sam3d'
    gs_outputs = []
    aligned_mesh_dir = mesh_dir / 'aligned_meshes'
    aligned_mesh_dir.mkdir(exist_ok=True)
    for mesh_subdir in mesh_dir.iterdir():
        if not mesh_subdir.is_dir():
            continue

        if mesh_subdir.stem == 'aligned_meshes':
            continue
        
        # load mesh
        raw_mask = cv2.imread(str(mesh_subdir / 'raw_mask.png'))
        if len(raw_mask.shape) == 3:
            raw_mask = raw_mask[..., -1]
        mask = (raw_mask > 0)
        mask = torch.from_numpy(mask).to(device)


        # Load splat
        gs = Gaussian(
            sh_degree=0,
            aabb=[-0.5, -0.5, -0.5, 1.0, 1.0, 1.0],
            mininum_kernel_size=0.0009,
            scaling_bias=0.004,
            # opacity_bias=0.1,
            opacity_bias=0.1,
            scaling_activation='softplus'
        )
        gs.load_ply(mesh_subdir / 'sam3d_splat.ply')


        # Load transformations
        with open(mesh_subdir / 'transforms.pkl', 'rb') as f:
            transformation = pickle.load(f)


        # Get mesh (already transformed)
        mesh = trimesh.load(mesh_subdir / 'sam3d.glb', force='mesh')
        vertices = torch.from_numpy(mesh.vertices).float().to(device)
        faces = torch.from_numpy(mesh.faces).long().to(device)
        
        rot = torch.from_numpy(transformation['rotation']).to(device)
        scale = torch.from_numpy(np.array(transformation['scale'])).to(device)
        translation = torch.from_numpy(transformation['translation']).to(device)
        if rot.squeeze().ndim == 2:
            from pytorch3d.transforms.rotation_conversions import matrix_to_quaternion
            rot = matrix_to_quaternion(rot)

        gs_outputs.append({
            'gaussian': [gs],
            'rotation': rot,
            'scale': scale,
            'translation': translation,
        })

        if True:
            # save individual rendering
            render_gs = [{
                'gaussian': [deepcopy(gs)],
                'rotation': rot,
                'scale': scale,
                'translation': translation,
            }]
            render_gs = make_scene(*render_gs)
            render_gs = ready_gaussian_for_video_rendering(render_gs)
            
            video = render_video(
                render_gs,
                r=1,
                fov=60,
                resolution=512,
            )["color"]
            
            imageio.mimsave(
                str(mesh_subdir / "mesh_render.gif"),
                video,
                format="GIF",
                duration=1000 / 15,  # default assuming 15fps from the input MP4
                loop=0,  # 0 means loop indefinitely
            )
        


        full_aligned_vertices = (vertices * 1/vggt2metric)
        new_mesh = mesh.copy()
        new_mesh.vertices = full_aligned_vertices.cpu().numpy()
        new_mesh.export(aligned_mesh_dir / f'{mesh_subdir.stem}.glb')
    

    # merge scene
    scene_gs = make_scene(*gs_outputs, global_scale=1/vggt2metric)
    # scene_gs = ready_gaussian_for_video_rendering(scene_gs)

    # export gaussian splatting (as point cloud)
    scene_gs.save_ply(mesh_dir / f"aligned_scene.ply")
    scene_gs.save_pcd(mesh_dir / f"aligned_scene_pcd.ply")

    return scene_gs
    
    

def load_cameras(args, cond_render_name='set0'):
    # 2. Load camera parameters
    print("Loading VGGT data!")
    
    #   2.1 In case of SVC
    if (args.cam_dir / 'transforms.json').exists():
        with open(args.cam_dir / 'transforms.json', 'r') as f:
            cam_data = json.load(f)['frames']
            
        with open(args.cam_dir / 'train_test_split_2.json', 'r') as f:
            train_test_split = json.load(f)

        intrinsics = []
        c2ws = []
        img_fdict = {}
        for idx, cam in enumerate(cam_data):
            c2w_gl = np.array(cam['transform_matrix'], dtype=np.float32)
            c2w_cv = c2w_gl.copy() @ np.diag([1, -1, -1, 1])
            fl_x = cam['fl_x']
            fl_y = cam['fl_y']
            cx = cam['cx']
            cy = cam['cy']
            height = cam['h']
            width = cam['w']
            
            if cx < 1:
                # need scaling
                K = np.array([
                    [fl_x * width, 0, cx * width],
                    [0, fl_y * height, cy * height],
                    [0, 0, 1]
                ], dtype=np.float32)
            else:
                K = np.array([
                    [fl_x, 0, cx],
                    [0, fl_y, cy],
                    [0, 0, 1]
                ], dtype=np.float32)
            
            c2ws.append(c2w_cv)
            intrinsics.append(K)
            img_fdict[idx] = args.cam_dir / cam['file_path']
        
        c2ws = np.stack(c2ws, axis=0).astype(np.float32)
        Ks = np.stack(intrinsics, axis=0).astype(np.float32)
        
        imgH = height
        imgW = width
    
    #   2.1 In case of TJC
    elif (args.cam_dir / 'cameras.pkl').exists():
        with open(args.cam_dir / 'cameras.pkl', 'rb') as f:
            cam_dict = pickle.load(f)
        
        c2ws = cam_dict['c2ws']  # (S, 4, 4)
        intrinsics = cam_dict['intrinsics']  # (S, 3, 3)
        c2ws = c2ws.astype(np.float32)  # (S, 4, 4)
        Ks = intrinsics.astype(np.float32)  # (S, 3, 3)
        
        first_img = cv2.imread(str(args.cam_dir / 'first_frame.png'))
        assert first_img is not None, f"Failed to load {args.cam_dir / 'first_frame.png'}"
        imgH, imgW = first_img.shape[:2]
        
        img_fdict = {}
        img_id = 0
        img_fdict[img_id] = args.cam_dir / 'first_frame.png'
    else:
        raise ValueError("No valid camera data found in cam_dir!")
    
    # We need to transform c2ws, so that first c2w be identity
    first_c2w_inv = np.linalg.inv(c2ws[0])
    for i in range(len(c2ws)):
        c2ws[i] = first_c2w_inv @ c2ws[i]
        

    return c2ws, Ks, imgH, imgW


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Hunyuan 3D Demo')
    parser.add_argument('--cam_dir', type=Path, required=True)
    parser.add_argument('--data_path', type=Path, help='Path to the input image / dir')
    parser.add_argument('--pre_filtering', action='store_true', help='Whether to use pre-filtered masks')
    args = parser.parse_args()

    cond_render_name = 'set0_sam6d' if not args.pre_filtering else 'set0_sam6d_prefiltered'

    aligned_scene = align_meshes(args)
    c2ws, Ks, imgH, imgW = load_cameras(args, cond_render_name=cond_render_name)
    
    
    bg_color=(0, 0, 0)
    
    # 0. align cameras on fist frame
    first_c2w_inv = np.linalg.inv(c2ws[0])
    c2ws = first_c2w_inv[None, ...] @ c2ws  # rebase

    
    # Load camera to render
    p3d2cv = np.diag([-1, -1, 1, 1])        # (gs are in p3d coord system)
    c2ws = np.stack([p3d2cv @ c2w for c2w in c2ws], axis=0)  # (S, 4, 4)
    w2cs = np.linalg.inv(c2ws)  # (S, 4, 4)
    extr = w2cs
    intr = Ks  # (S, 3, 3)
    
    # intr should be in normlized coords
    intr[:, 0, :] = intr[:, 0, :] / imgW
    intr[:, 1, :] = intr[:, 1, :] / imgH

    extr = torch.from_numpy(extr).float().cuda()
    intr = torch.from_numpy(intr).float().cuda()

    renderings = render_utils.render_frames(
        aligned_scene,
        extr,
        intr,
        {"resolution": (imgH, imgW), "bg_color": bg_color, "backend": "gsplat"},
    )
    renderings = renderings['color']


    # renderings = render_utils.render_frames(aligned_scene,extr,intr,{"resolution": (imgH, imgW), "bg_color": bg_color, "backend": "gsplat"})['color']
    # Image.fromarray(renderings[i]).save(output_dir / 'rendering' / f'{i:04d}.png')
    # save video as gif
    

    # Setup output directories
    output_dir = args.cam_dir / 'cond_renderings' / cond_render_name
    output_dir.mkdir(parents=True, exist_ok=True) 
    (output_dir / 'rendering').mkdir(exist_ok=True)
    (output_dir / 'mask').mkdir(exist_ok=True)
    (output_dir / '_viz').mkdir(exist_ok=True)
    
    for i in range(len(renderings)):
        img = renderings[i]
        Image.fromarray(img).save(output_dir / 'rendering' / f'{i:04d}.png')

    imageio.mimsave(
        str(output_dir / "scene.gif"),
        renderings,
        format="GIF",
        duration=1000 / 15,  # default assuming 15fps from the input MP4
        loop=0,  # 0 means loop indefinitely
    )

    
    if True:
        # also do with black BG to get alpha-mask
        bg_color = (255, 255, 255)

    


    







