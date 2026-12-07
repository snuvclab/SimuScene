"""Shared camera context loader for MV-FDP scripts.

Auto-detects which intrinsics/depth MV-SAM3D used and provides a unified interface.

Priority:
  1. camera_context.npz (authoritative — saved by run_mv_sam3d.py alongside meshes_mv/)
  2. Pi3 fallback (confidence-weighted depth from pi3_poses.pkl)
  3. MoGe fallback (depths/0/depth.npz)
"""

import logging
import pickle
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)


def _resolve_scene_and_stage_dir(scene_dir: Path, stage_dir: str):
    """Resolve scene root and stage directory path from input.

    Accepts either:
    - scene root path (.../32) + stage_dir='stage2_input' (or stage2_input_v2)
    - stage directory path directly (.../32/stage2_input_v2)
    """
    scene_dir = Path(scene_dir)

    # Case 1: scene root provided
    stage_path = scene_dir / stage_dir
    if stage_path.exists():
        return scene_dir, stage_path

    # Case 2: stage dir provided directly
    if scene_dir.name == stage_dir and scene_dir.exists():
        return scene_dir.parent, scene_dir

    # Case 3: heuristic fallback if caller gave stage dir directly with a custom name
    if scene_dir.exists() and ((scene_dir / '_nvs_videos').exists() or (scene_dir / 'meshes').exists()):
        return scene_dir.parent, scene_dir

    # Fallback: return the inputs unchanged (later lookups fail with a missing-file message)
    return scene_dir, stage_path


def _load_input_hw(scene_root: Path):
    """Load input image resolution from common image paths under scene root."""
    candidates = [
        scene_root / 'images' / '0' / 'input.png',
        scene_root / 'images' / '0' / 'input.jpg',
        scene_root / 'images' / '0.png',
        scene_root / 'images' / '0.jpg',
    ]
    for p in candidates:
        if not p.exists():
            continue
        img = cv2.imread(str(p))
        if img is not None:
            return img.shape[:2]

    raise FileNotFoundError(
        f"Could not read input image from expected paths: {candidates}"
    )


def load_camera_context(
    scene_dir: Path,
    img_hw: tuple = None,
    stage_dir: str = 'stage2_input',
    mesh_source: str = 'meshes_mv',
    pose_source: str = 'pi3',
) -> dict:
    """Load camera intrinsics, depth, and extrinsics matching what MV-SAM3D used.

    Args:
        scene_dir: Scene root (.../<scene>) OR stage dir (.../<scene>/stage2_input_v2).
        img_hw: (H, W) of input image — for intrinsic rescaling. If None, read from scene images.
        stage_dir: Stage directory name (default: 'stage2_input').
        mesh_source: Mesh directory name whose camera_context.npz should be preferred.
        pose_source: Pose package to load from _nvs_videos.

    Returns:
        {
            'input_depth': (H, W) float32,
            'K_input': (3, 3) float64,
            'novel_views': {
                'left': {'depth': ..., 'K': ..., 'extrinsic': ..., 'name': ...},
                ...
            },
            'source': str,  # 'camera_context_npz', 'pi3_fallback', 'moge_fallback'
            'depth_scale_factor': float,
        }
    """
    scene_root, stage_path = _resolve_scene_and_stage_dir(Path(scene_dir), stage_dir)

    if img_hw is None:
        img_hw = _load_input_hw(scene_root)
    img_h, img_w = img_hw

    # Load pose pkl (needed for extrinsics in all paths)
    pose_pkl, pose_data = _load_pose_pkl(stage_path, pose_source)

    # Try camera_context.npz first
    ctx_path = stage_path / mesh_source / 'camera_context.npz'
    if ctx_path.exists():
        return _load_from_camera_context(ctx_path, stage_path, pose_data, img_h, img_w,
                                          mesh_source=mesh_source)

    # Fallback: Pi3 depth
    if pose_data is not None:
        return _load_from_pose_pkl(pose_data, scene_root, stage_path, img_h, img_w, source_name=pose_pkl)

    # Last resort: MoGe
    return _load_from_moge(scene_root, img_h, img_w)


def _load_pose_pkl(stage_path: Path, pose_source: str = 'pi3'):
    """Load the requested pose pkl from stage_dir/_nvs_videos."""
    nvs_dir = stage_path / '_nvs_videos'
    preferred = {
        'pi3': 'pi3_poses.pkl',
        'pi3_refined': 'pi3_refined_poses.pkl',
        'vggt': 'vggt_poses.pkl',
    }.get(pose_source, f'{pose_source}_poses.pkl')
    candidates = [preferred]
    for fallback in ['pi3_poses.pkl', 'pi3_refined_poses.pkl', 'vggt_poses.pkl']:
        if fallback not in candidates:
            candidates.append(fallback)
    for name in candidates:
        path = nvs_dir / name
        if path.exists():
            with open(path, 'rb') as f:
                return name, pickle.load(f)
    return None, None


def _load_from_camera_context(ctx_path, stage_path, pose_data, img_h, img_w,
                               mesh_source=None):
    """Load from camera_context.npz (authoritative path)."""
    ctx = np.load(str(ctx_path))
    pointmaps = ctx['pointmaps_sam3d']  # (N, 3, H, W)
    intrinsics = ctx['intrinsics']      # (N, 3, 3)

    n_views = len(pointmaps)

    # View name mapping — pass the actual mesh_source dir so step 1 of the
    # lookup checks the matching meshes_mv variant.
    view_names = _get_view_names(stage_path, n_views, mesh_source=mesh_source)

    # Input view (view 0)
    depth_0 = pointmaps[0, 2, :, :]  # Z channel
    depth_0 = np.where(depth_0 > 0.002, depth_0, 0.0).astype(np.float32)
    K_0 = intrinsics[0].astype(np.float64)

    # Rescale if pointmap resolution != input image resolution
    pm_h, pm_w = depth_0.shape
    if (pm_h, pm_w) != (img_h, img_w):
        K_0[0, :] *= img_w / pm_w
        K_0[1, :] *= img_h / pm_h
        depth_0 = cv2.resize(depth_0, (img_w, img_h), interpolation=cv2.INTER_LINEAR)

    # Novel views
    novel_views = {}
    for vi in range(1, n_views):
        vname = view_names[vi] if vi < len(view_names) else f'view_{vi}'
        if vname == 'front':
            continue

        depth_v = pointmaps[vi, 2, :, :]
        depth_v = np.where(depth_v > 0.002, depth_v, 0.0).astype(np.float32)
        K_v = intrinsics[vi].astype(np.float64)

        # Rescale to pointmap-0 resolution (already done by build_da3_npz, but verify)
        if depth_v.shape != (pm_h, pm_w):
            K_v[0, :] *= pm_w / depth_v.shape[1]
            K_v[1, :] *= pm_h / depth_v.shape[0]
            depth_v = cv2.resize(depth_v, (pm_w, pm_h), interpolation=cv2.INTER_LINEAR)

        # Get extrinsic from pose pkl
        ext = None
        if pose_data is not None:
            vd = pose_data.get('views', {}).get(vname)
            if vd is not None:
                ext = vd.get('extrinsic_novel', np.eye(3, 4, dtype=np.float64))

        # For rendering on NVS images, need K at NVS image resolution (not pointmap-0 resolution)
        nvs_img_path = stage_path / '_nvs_videos' / vname / 'images' / '0001.png'
        if nvs_img_path.exists():
            nvs_img = cv2.imread(str(nvs_img_path))
            if nvs_img is not None:
                nvs_h, nvs_w = nvs_img.shape[:2]
                K_nvs = K_v.copy()
                K_nvs[0, :] *= nvs_w / pm_w
                K_nvs[1, :] *= nvs_h / pm_h
                depth_nvs = cv2.resize(depth_v, (nvs_w, nvs_h), interpolation=cv2.INTER_LINEAR)
            else:
                K_nvs = K_v
                depth_nvs = depth_v
        else:
            K_nvs = K_v
            depth_nvs = depth_v

        novel_views[vname] = {
            'depth': depth_nvs,
            'K': K_nvs,
            'extrinsic': ext.astype(np.float64) if ext is not None else None,
            'name': vname,
        }

    dsf = pose_data.get('depth_scale_factor', 1.0) if pose_data else 1.0
    log.info(f"Camera source: camera_context.npz (K_input fx={K_0[0,0]:.1f})")

    return {
        'input_depth': depth_0,
        'K_input': K_0.astype(np.float32),
        'novel_views': novel_views,
        'source': 'camera_context_npz',
        'depth_scale_factor': dsf,
    }


def _load_from_pose_pkl(pose_data, scene_root, stage_path, img_h, img_w, source_name='pi3_poses.pkl'):
    """Fallback: load from pi3_poses.pkl / vggt_poses.pkl."""
    dsf = pose_data.get('depth_scale_factor', 1.0)

    # Input depth: confidence-weighted average across views
    weighted_sum = None
    weight_sum = None
    best_view = None
    best_conf = -1.0
    for vn, vd in pose_data.get('views', {}).items():
        if 'depth_input' not in vd or 'depth_conf_input' not in vd:
            continue
        d = vd['depth_input'].astype(np.float32)
        c = vd['depth_conf_input'].astype(np.float32)
        if weighted_sum is None:
            weighted_sum = d * c
            weight_sum = c.copy()
        else:
            weighted_sum += d * c
            weight_sum += c
        if c.mean() > best_conf:
            best_conf = c.mean()
            best_view = vn

    if weighted_sum is not None and best_view is not None:
        input_depth = (weighted_sum / np.clip(weight_sum, 1e-6, None)) * dsf
        input_depth = np.where(np.isfinite(input_depth), input_depth, 0.0).astype(np.float32)
        K_raw = pose_data['views'][best_view]['intrinsic_input_orig'].astype(np.float64)
        dh, dw = pose_data['views'][best_view]['depth_input'].shape[:2]
        K_input = K_raw.copy()
        K_input[0, :] *= img_w / dw
        K_input[1, :] *= img_h / dh
        source = f"{source_name.replace('.pkl','')}_fallback"
    else:
        # No depth_input available, fall through to MoGe
        return _load_from_moge(scene_root, img_h, img_w)

    # Novel views
    novel_views = {}
    for vname in ['left', 'right', 'top']:
        vd = pose_data.get('views', {}).get(vname)
        if vd is None or 'depth_novel' not in vd:
            continue
        depth_novel = vd['depth_novel'].astype(np.float32) * dsf
        conf = vd.get('depth_conf_novel')
        if conf is not None:
            depth_novel[conf < 0.3] = 0

        K_novel = vd['intrinsic_novel_orig'].astype(np.float64)
        ext = vd.get('extrinsic_novel', np.eye(3, 4, dtype=np.float64))

        novel_views[vname] = {
            'depth': depth_novel,
            'K': K_novel,
            'extrinsic': ext.astype(np.float64),
            'name': vname,
        }

    log.info(f"Camera source: {source} (K_input fx={K_input[0,0]:.1f})")

    return {
        'input_depth': input_depth,
        'K_input': K_input.astype(np.float32),
        'novel_views': novel_views,
        'source': source,
        'depth_scale_factor': dsf,
    }


def _load_from_moge(scene_root, img_h, img_w):
    """Last resort fallback: MoGe depth.npz."""
    depth_path = scene_root / 'depths' / '0' / 'depth.npz'
    depth_data = np.load(str(depth_path))
    input_depth = depth_data['depth'].astype(np.float32)
    K_norm = depth_data['intrinsics'].astype(np.float64)
    K_input = K_norm.copy()
    K_input[0, :] *= img_w
    K_input[1, :] *= img_h

    log.warning(f"Camera source: moge_fallback (K_input fx={K_input[0,0]:.1f})")

    return {
        'input_depth': input_depth,
        'K_input': K_input.astype(np.float32),
        'novel_views': {},
        'source': 'moge_fallback',
        'depth_scale_factor': 1.0,
    }


def _get_view_names(stage_path, n_views, mesh_source=None):
    """Get view name ordering. 3-step lookup, each gating on disk presence:

    1. `<stage>/<mesh_source>/<obj>/mv_info.pkl['views_used']` — authoritative
       record from MV-SAM3D generation. Uses the caller-provided `mesh_source`
       (e.g. `meshes_mv_naive`, `meshes_mv_refined`).
    2. `<stage>/_nvs_videos/chosen_view.txt` — single-view flow writes the
       chosen NVS direction here.
    3. Directory scan of `<stage>/_nvs_videos/`: any subdir that has
       `images/0001.png` and is not a helper dir (vggsfm_*, pi3*). Most
       robust against rename drift since it reads the actual disk layout.

    Index 0 is always 'front' (the input view).

    Returns: list of view names, length up to `n_views`.
    """
    # 1) mv_info.pkl in the actual mesh dir provided by the caller.
    if mesh_source:
        mesh_dir = stage_path / mesh_source
        if mesh_dir.exists():
            for obj_dir in sorted(mesh_dir.iterdir()):
                if not obj_dir.is_dir():
                    continue
                info_path = obj_dir / 'mv_info.pkl'
                if info_path.exists():
                    try:
                        with open(info_path, 'rb') as f:
                            info = pickle.load(f)
                        if 'views_used' in info and info['views_used']:
                            return info['views_used']
                    except Exception:
                        pass

    # 2) chosen_view.txt
    chosen_txt = stage_path / '_nvs_videos' / 'chosen_view.txt'
    if chosen_txt.exists():
        try:
            chosen = chosen_txt.read_text().strip()
            if chosen:
                return (['front', chosen])[:n_views]
        except Exception:
            pass

    # 3) Directory scan of _nvs_videos/.
    nvs_dir = stage_path / '_nvs_videos'
    if nvs_dir.exists():
        disk_views = []
        for d in sorted(nvs_dir.iterdir()):
            if not d.is_dir():
                continue
            if d.name.startswith('vggsfm_') or d.name.startswith('pi3'):
                continue
            if (d / 'images' / '0001.png').exists():
                disk_views.append(d.name)
        if disk_views:
            return (['front'] + disk_views)[:n_views]

    # All three lookups failed — return empty so callers can detect
    # configuration problems instead of silently falling back to a
    # hardcoded name that may mismatch disk state.
    return []
