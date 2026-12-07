"""
Logging and visualization for Object Fitter.

Supports wandb and local file logging.
Works with both pytorch3d and nvdiffrast backends.
"""

import pickle
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch
import trimesh

from data_loader import ObjectState, CameraData
from fitter_utils import compose_l2c_transform


def _add_label(img: np.ndarray, label: str, font_scale: float = 0.6) -> np.ndarray:
    """Add text label to top-left of image."""
    img = img.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 2
    color = (255, 255, 255)  # White text
    bg_color = (0, 0, 0)  # Black background

    # Get text size
    (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)

    # Draw background rectangle
    padding = 4
    cv2.rectangle(img, (0, 0), (text_w + padding * 2, text_h + baseline + padding * 2), bg_color, -1)

    # Draw text
    cv2.putText(img, label, (padding, text_h + padding), font, font_scale, color, thickness)

    return img


def _mask_to_rgb(mask: np.ndarray, obj_colors: Dict[int, np.ndarray]) -> np.ndarray:
    """Convert instance mask to RGB visualization."""
    H, W = mask.shape
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    for obj_id, color in obj_colors.items():
        rgb[mask == obj_id] = color
    return rgb


class Logger:
    """Logger with wandb and local file support."""

    def __init__(
        self,
        output_dir: Path,
        config: dict,
        exp_name: str,
        use_wandb: bool = False,
        wandb_project: str = "simuscene_fitter",
        data_dir_name: str = "",
        key_prefix: str = "",
        shared_wandb_run: Optional[Any] = None,
        step_offset: int = 0,
        verbose: bool = False,
    ):
        """Initialize logger.

        Args:
            output_dir: Base output directory
            config: Configuration dictionary
            exp_name: Experiment name (creates subdirectory)
            use_wandb: Enable wandb logging
            wandb_project: Wandb project name
            data_dir_name: Scene/data directory name for wandb run name
            key_prefix: Prefix for all wandb log keys (e.g., "round_00/" for grouping)
            shared_wandb_run: Existing wandb run to reuse (skips wandb.init if provided)
            step_offset: Offset to add to iteration when logging to wandb (for multi-phase runs)
            verbose: Enable verbose print statements (default: False, use tqdm only)
        """
        self.config = config
        self.exp_name = exp_name
        self.use_wandb = use_wandb
        self.key_prefix = key_prefix
        self.step_offset = step_offset
        self.verbose = verbose

        # Output directory with exp_name subdirectory
        self.output_dir = output_dir / exp_name
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Create subdirectories
        self.vis_dir = self.output_dir / 'visualizations'
        self.vis_dir.mkdir(exist_ok=True)
        self.ckpt_dir = self.output_dir / 'checkpoints'
        self.ckpt_dir.mkdir(exist_ok=True)

        # History
        self.losses_history = []

        # Cache for initial renderings (before optimization)
        self._initial_renders: Optional[List[np.ndarray]] = None
        self._gt_mask_renders: Optional[List[np.ndarray]] = None

        # Track whether we own the wandb run (for finish())
        self._owns_wandb_run = False

        # Initialize wandb (or reuse shared run)
        self.wandb_run = None
        if use_wandb:
            if shared_wandb_run is not None:
                # Reuse existing run (don't call wandb.init)
                self.wandb_run = shared_wandb_run
                self._owns_wandb_run = False
                print(f"Wandb: reusing shared run with prefix '{key_prefix}'")
            else:
                try:
                    import wandb
                    # Wandb run name: exp_name + data_dir_name for distinguishability
                    wandb_name = f"{exp_name}_{data_dir_name}" if data_dir_name else exp_name
                    self.wandb_run = wandb.init(
                        project=wandb_project,
                        name=wandb_name,
                        config=config,
                        dir=str(self.output_dir),
                    )
                    self._owns_wandb_run = True
                    print(f"Wandb initialized: {wandb.run.url}")
                except ImportError as e:
                    import sys
                    print(f"[WARN] Failed to import wandb: {e}")
                    print(f"[DEBUG] Python executable: {sys.executable}")
                    self.use_wandb = False
                except Exception as e:
                    print(f"[WARN] Failed to initialize wandb: {e}")
                    self.use_wandb = False

    def cache_initial_state(
        self,
        object_states: Dict[int, ObjectState],
        renderer: Any,
        eval_cameras: List[CameraData],
        input_camera: Optional[CameraData],
    ):
        """Cache initial renderings and GT masks before optimization starts."""
        # Get object colors for mask visualization
        obj_colors = {obj_id: obj_state.color for obj_id, obj_state in object_states.items()}

        # Render initial state
        initial_renders = []
        gt_mask_renders = []

        if input_camera is not None:
            # Initial render
            init_rgb = renderer.render_rgb_for_logging(object_states, input_camera)
            initial_renders.append(init_rgb)

            # GT mask
            if input_camera.gt_mask is not None:
                gt_rgb = _mask_to_rgb(input_camera.gt_mask, obj_colors)
                # Resize to match render size
                H, W = init_rgb.shape[:2]
                gt_rgb = cv2.resize(gt_rgb, (W, H), interpolation=cv2.INTER_NEAREST)
            else:
                gt_rgb = np.zeros_like(init_rgb)
            gt_mask_renders.append(gt_rgb)

        for cam in eval_cameras[:4]:
            # Initial render
            init_rgb = renderer.render_rgb_for_logging(object_states, cam)
            initial_renders.append(init_rgb)

            # GT mask
            if cam.gt_mask is not None:
                gt_rgb = _mask_to_rgb(cam.gt_mask, obj_colors)
                H, W = init_rgb.shape[:2]
                gt_rgb = cv2.resize(gt_rgb, (W, H), interpolation=cv2.INTER_NEAREST)
            else:
                gt_rgb = np.zeros_like(init_rgb)
            gt_mask_renders.append(gt_rgb)

        # Pad to 5 images
        if initial_renders:
            while len(initial_renders) < 5:
                initial_renders.append(np.zeros_like(initial_renders[0]))
                gt_mask_renders.append(np.zeros_like(gt_mask_renders[0]))

        self._initial_renders = initial_renders
        self._gt_mask_renders = gt_mask_renders
        print(f"Cached initial state: {len(initial_renders)} views")

    def log_iteration(
        self,
        iteration: int,
        losses: Dict[str, float],
        per_object_losses: Optional[Dict[str, Dict[int, float]]] = None,
        object_states: Optional[Dict[int, ObjectState]] = None,
        renderer: Optional[Any] = None,
        eval_cameras: Optional[List[CameraData]] = None,
        input_camera: Optional[CameraData] = None,
        extra_metrics: Optional[Dict[str, float]] = None,
    ):
        """Log iteration with losses and optional visualization.

        Args:
            iteration: Current iteration number
            losses: Dict of scaled losses (e.g., {'input_mask': 0.5, 'nvs_mask': 0.3, 'reg': 0.01, 'total': 0.81})
            per_object_losses: Dict of per-object losses by loss type
                e.g., {'input_mask': {1: 0.1, 2: 0.2}, 'reg': {1: 0.01, 2: 0.02}}
            object_states: For visualization
            renderer: For visualization
            eval_cameras: For visualization
            input_camera: For visualization
            extra_metrics: Additional metrics to merge into the same wandb.log call
        """
        # Store history
        self.losses_history.append({'iteration': iteration, **losses})

        # Log to wandb
        if self.use_wandb and self.wandb_run is not None:
            import wandb

            # Apply key prefix (for grouping rounds in one-by-one mode)
            prefix = self.key_prefix
            log_dict = {f"{prefix}loss/{k}": v for k, v in losses.items()}

            # Log per-object losses (grouped by loss type)
            if per_object_losses is not None:
                for loss_type, obj_losses in per_object_losses.items():
                    for obj_id, loss_val in obj_losses.items():
                        if isinstance(loss_val, torch.Tensor):
                            loss_val = loss_val.item()
                        log_dict[f"{prefix}per_obj/{loss_type}/obj_{obj_id}"] = loss_val

            # Log individual object losses (grouped by object) - easier to track problematic objects
            # Format: indiv_loss/{obj_id}_mask, indiv_loss/{obj_id}_pcd, etc.
            if per_object_losses is not None:
                # Collect all object IDs
                all_obj_ids = set()
                for obj_losses in per_object_losses.values():
                    all_obj_ids.update(obj_losses.keys())

                for obj_id in all_obj_ids:
                    # Input mask loss
                    if 'input_mask' in per_object_losses and obj_id in per_object_losses['input_mask']:
                        val = per_object_losses['input_mask'][obj_id]
                        log_dict[f"{prefix}indiv_loss/{obj_id}_input_mask"] = val.item() if isinstance(val, torch.Tensor) else val

                    # NVS mask loss
                    if 'nvs_mask' in per_object_losses and obj_id in per_object_losses['nvs_mask']:
                        val = per_object_losses['nvs_mask'][obj_id]
                        log_dict[f"{prefix}indiv_loss/{obj_id}_nvs_mask"] = val.item() if isinstance(val, torch.Tensor) else val

                    # PCD depth loss
                    if 'pcd_depth' in per_object_losses and obj_id in per_object_losses['pcd_depth']:
                        val = per_object_losses['pcd_depth'][obj_id]
                        log_dict[f"{prefix}indiv_loss/{obj_id}_pcd"] = val.item() if isinstance(val, torch.Tensor) else val

                    # Regularization loss
                    if 'reg' in per_object_losses and obj_id in per_object_losses['reg']:
                        val = per_object_losses['reg'][obj_id]
                        log_dict[f"{prefix}indiv_loss/{obj_id}_reg"] = val.item() if isinstance(val, torch.Tensor) else val

                    # Blur mask loss
                    if 'blur_mask' in per_object_losses and obj_id in per_object_losses['blur_mask']:
                        val = per_object_losses['blur_mask'][obj_id]
                        log_dict[f"{prefix}indiv_loss/{obj_id}_blur"] = val.item() if isinstance(val, torch.Tensor) else val

                    # Bbox projection loss
                    if 'bbox_proj' in per_object_losses and obj_id in per_object_losses['bbox_proj']:
                        val = per_object_losses['bbox_proj'][obj_id]
                        log_dict[f"{prefix}indiv_loss/{obj_id}_bbox"] = val.item() if isinstance(val, torch.Tensor) else val

                    # Total loss for this object (sum of all available losses)
                    obj_total = 0.0
                    for loss_type, obj_losses in per_object_losses.items():
                        if obj_id in obj_losses:
                            val = obj_losses[obj_id]
                            obj_total += val.item() if isinstance(val, torch.Tensor) else val
                    log_dict[f"{prefix}indiv_loss/{obj_id}_total"] = obj_total

            # Log per-axis scale and current bbox size
            if object_states is not None:
                for obj_id, obj_state in object_states.items():
                    with torch.no_grad():
                        # Per-axis scale factors (3,)
                        scale_xyz = obj_state.get_scale()  # (3,)
                        sx, sy, sz = scale_xyz[0].item(), scale_xyz[1].item(), scale_xyz[2].item()

                        # Current bbox size (init_bbox * scale)
                        current_bbox = obj_state.get_current_bbox_size()  # (3,)
                        bx, by, bz = current_bbox[0].item(), current_bbox[1].item(), current_bbox[2].item()

                    # Log per-axis scale factors
                    log_dict[f"{prefix}scale/obj_{obj_id}/sx"] = sx
                    log_dict[f"{prefix}scale/obj_{obj_id}/sy"] = sy
                    log_dict[f"{prefix}scale/obj_{obj_id}/sz"] = sz
                    log_dict[f"{prefix}scale/obj_{obj_id}/mean"] = (sx + sy + sz) / 3

                    # Log current bbox size (world-space dimensions)
                    log_dict[f"{prefix}bbox/obj_{obj_id}/bx"] = bx
                    log_dict[f"{prefix}bbox/obj_{obj_id}/by"] = by
                    log_dict[f"{prefix}bbox/obj_{obj_id}/bz"] = bz

                    # Log aspect ratios (current, not static anymore!)
                    if by > 1e-6:
                        log_dict[f"{prefix}bbox/obj_{obj_id}/bx_by"] = bx / by
                        log_dict[f"{prefix}bbox/obj_{obj_id}/bz_by"] = bz / by

            if extra_metrics:
                log_dict.update(extra_metrics)

            wandb.log(log_dict, step=iteration + self.step_offset)

        # Render visualization periodically
        log_interval = self.config['logging']['log_interval']
        if iteration % log_interval == 0:
            if object_states is not None and renderer is not None:
                self._render_visualization(
                    iteration, object_states, renderer,
                    eval_cameras or [], input_camera
                )

    def _render_visualization(
        self,
        iteration: int,
        object_states: Dict[int, ObjectState],
        renderer: Any,
        eval_cameras: List[CameraData],
        input_camera: Optional[CameraData],
    ):
        """Render and save visualization.

        Creates a 3-row visualization:
        - Row 1: Initial renderings (before optimization)
        - Row 2: GT masks
        - Row 3: Current rendered state
        """
        # Current renders
        current_renders = []

        # Render input view
        if input_camera is not None:
            input_rgb = renderer.render_rgb_for_logging(object_states, input_camera)
            current_renders.append(input_rgb)

        # Render eval views
        for cam in eval_cameras[:4]:
            rgb = renderer.render_rgb_for_logging(object_states, cam)
            current_renders.append(rgb)

        # Pad to 5 images
        if current_renders:
            while len(current_renders) < 5:
                current_renders.append(np.zeros_like(current_renders[0]))

            # Resize target
            target_h = min(current_renders[0].shape[0], 400)
            scale = target_h / current_renders[0].shape[0]
            target_w = int(current_renders[0].shape[1] * scale)

            # View labels
            view_labels = ["input", "nvs1", "nvs2", "nvs3", "nvs4"]

            # Prepare rows
            rows = []

            # Row 1: Initial renders (if cached)
            if self._initial_renders is not None:
                init_row = []
                for i, img in enumerate(self._initial_renders):
                    resized = cv2.resize(img, (target_w, target_h))
                    labeled = _add_label(resized, f"init ({view_labels[i]})")
                    init_row.append(labeled)
                rows.append(np.concatenate(init_row, axis=1))

            # Row 2: Current renders
            current_row = []
            for i, img in enumerate(current_renders):
                resized = cv2.resize(img, (target_w, target_h))
                labeled = _add_label(resized, f"rendered ({view_labels[i]})")
                current_row.append(labeled)
            rows.append(np.concatenate(current_row, axis=1))

            # Row 3: GT masks (if cached)
            if self._gt_mask_renders is not None:
                gt_row = []
                for i, img in enumerate(self._gt_mask_renders):
                    resized = cv2.resize(img, (target_w, target_h))
                    labeled = _add_label(resized, f"GT ({view_labels[i]})")
                    gt_row.append(labeled)
                rows.append(np.concatenate(gt_row, axis=1))

            # Combine all rows vertically
            combined = np.concatenate(rows, axis=0)

            # Save
            out_path = self.vis_dir / f'iter_{iteration:05d}.jpg'
            cv2.imwrite(str(out_path), cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))
            if self.verbose:
                print(f"Saved visualization ({len(rows)} rows) to: {out_path}")

            # Log to wandb
            if self.use_wandb and self.wandb_run is not None:
                import wandb
                vis_key = f"{self.key_prefix}visualization" if self.key_prefix else "visualization"
                wandb.log({
                    vis_key: wandb.Image(combined, caption=f"Iteration {iteration}")
                }, step=iteration + self.step_offset)

    def save_checkpoint(self, iteration: int, object_states: Dict[int, ObjectState]):
        """Save checkpoint."""
        checkpoint = {'iteration': iteration, 'objects': {}}
        for obj_id, obj_state in object_states.items():
            checkpoint['objects'][obj_id] = {
                'rotation_6d': obj_state.rotation_6d.data.cpu().numpy(),
                'translation': obj_state.translation.data.cpu().numpy(),
                'log_bbox_scale': obj_state.log_bbox_scale.data.cpu().numpy(),
            }

        with open(self.ckpt_dir / f'checkpoint_{iteration:05d}.pkl', 'wb') as f:
            pickle.dump(checkpoint, f)
        with open(self.ckpt_dir / 'checkpoint_latest.pkl', 'wb') as f:
            pickle.dump(checkpoint, f)

        # Save losses history
        with open(self.output_dir / 'losses_history.pkl', 'wb') as f:
            pickle.dump(self.losses_history, f)

    def save_final_results(
        self,
        object_states: Dict[int, ObjectState],
        source_mesh_root: Optional[Path] = None,
        collider_cache_dir: Optional[Path] = None,
        collider_threshold: Optional[float] = None,
        collider_gemini_threshold: Optional[float] = None,
        gemini_obj_ids: Optional[set] = None,
        nvs_mode: bool = False,
    ):
        """Save final optimized meshes and transforms.

        If `source_mesh_root` is provided and per-object subdirs like
        `{source_mesh_root}/{obj_id}/physical_properties.json` exist, carry
        those JSONs over next to the new optimized_mesh.glb so downstream
        MuJoCo sim / eval can pick up VLM-estimated physical properties.

        If `collider_cache_dir` is provided AND `source_mesh_root` resolves
        to a directory carrying the canonical CoACD/VHACD precompute (its
        meta.json records absolute paths + MD5 of sam3d.glb + transforms.pkl),
        additionally promote the canonical parts to world space via the
        just-built l2c and dump them to obj_dir/coacd_world/. The simulator's
        `load_world_parts_if_fresh` fast-path then reads these directly —
        validating against the final/'s own mesh+pkl MD5, no source-side
        wiring needed.

        On promotion failure (cache miss / source missing), any stale
        coacd_world/ snapshot is cleared.

        Indexing contract:
          - `obj_id` here matches `object_states`' keys (NVS 1-indexed when
            nvs_mode=True; raw 0-indexed otherwise).
          - source GLB lives at `source_mesh_root/{raw_obj_id}/sam3d.glb`
            where raw_obj_id = obj_id-1 (NVS) or obj_id.
          - cache dir lives at `collider_cache_dir/{obj_id}_t{thr:.3f}/`
            (precompute uses NVS obj_id directly via cache_obj_id).
          - `gemini_obj_ids` is the NVS-1-indexed Gemini set built by
            data_loader.load_mesh_mapping (matches `obj_state.obj_id`).
        """
        final_dir = self.output_dir / 'final'
        final_dir.mkdir(exist_ok=True)

        for obj_id, obj_state in object_states.items():
            obj_dir = final_dir / str(obj_id)
            obj_dir.mkdir(exist_ok=True)

            with torch.no_grad():
                R = obj_state.get_rotation_matrix().cpu().numpy()
                t = obj_state.translation.cpu().numpy()
                s_xyz = obj_state.get_scale().cpu().numpy()  # (3,) per-axis scale
                current_bbox = obj_state.get_current_bbox_size().cpu().numpy()

            # Build l2c transform with per-axis scaling: R @ diag(s) + t
            l2c = np.eye(4)
            l2c[:3, :3] = R @ np.diag(s_xyz)
            l2c[:3, 3] = t

            transform_data = {
                'rotation': R,
                'translation': t,
                'scale_xyz': s_xyz,  # Per-axis scale factors
                'current_bbox_size': current_bbox,
                'l2c_transform': l2c,
            }
            with open(obj_dir / 'optimized_transform.pkl', 'wb') as f:
                pickle.dump(transform_data, f)

            # Save mesh: apply per-axis scaling then rotation then translation
            canonical_verts = obj_state.canonical_verts.cpu().numpy()
            canonical_faces = obj_state.canonical_faces.cpu().numpy()

            # v_world = R @ (v_canonical * s) + t
            scaled_verts = canonical_verts * s_xyz  # Per-axis scaling
            rotated_verts = (R @ scaled_verts.T).T  # Rotation
            world_verts = rotated_verts + t  # Translation

            mesh = trimesh.Trimesh(vertices=world_verts, faces=canonical_faces)
            if hasattr(obj_state, 'vertex_colors') and obj_state.vertex_colors is not None:
                vc = obj_state.vertex_colors
                if hasattr(vc, 'cpu'):
                    vc = vc.cpu().numpy()
                mesh.visual.vertex_colors = vc
                
            mesh.export(str(obj_dir / 'optimized_mesh.glb'))

            # Promote canonical CoACD/VHACD cache → world-space coacd_world/
            # so sim hits load_world_parts_if_fresh fast-path. On any failure,
            # clear any stale coacd_world/.
            promoted = False
            if (
                collider_cache_dir is not None
                and source_mesh_root is not None
                and collider_threshold is not None
            ):
                try:
                    from collision_cache_helper import promote_canonical_to_world
                    raw_obj_id = (obj_id - 1) if nvs_mode else obj_id
                    src_dir = Path(source_mesh_root) / str(raw_obj_id)
                    src_glb = src_dir / 'sam3d.glb'
                    src_pkl = src_dir / 'transforms.pkl'

                    is_gemini = (
                        gemini_obj_ids is not None
                        and obj_id in gemini_obj_ids
                    )
                    primary_t = (
                        collider_gemini_threshold
                        if (is_gemini and collider_gemini_threshold is not None)
                        else collider_threshold
                    )
                    cache_root = Path(collider_cache_dir)
                    probe_dirs = [cache_root / f"{obj_id}_t{primary_t:.3f}"]
                    # Gemini fallback: if Gemini-finer cache absent, try the
                    # regular threshold's cache (mirrors mesh_loader.py
                    # fallback_thresholds for is_gemini).
                    if (
                        is_gemini
                        and collider_gemini_threshold is not None
                        and collider_threshold != collider_gemini_threshold
                    ):
                        probe_dirs.append(cache_root / f"{obj_id}_t{collider_threshold:.3f}")

                    ok, reason = promote_canonical_to_world(
                        obj_dir=obj_dir,
                        optimized_mesh_path=obj_dir / 'optimized_mesh.glb',
                        l2c=l2c,
                        src_glb=src_glb,
                        src_pkl=src_pkl,
                        cache_dirs=probe_dirs,
                        optimized_transform_path=obj_dir / 'optimized_transform.pkl',
                    )
                    if ok:
                        promoted = True
                        print(f"  [collider] obj {obj_id}: {reason}")
                    else:
                        print(f"  [collider] obj {obj_id}: skip ({reason})")
                except Exception as e:
                    print(f"  [collider] obj {obj_id}: WARN exception during promote: {e}")

            if not promoted:
                # Clear stale collider snapshot so sim rebuilds lazily.
                world_dir = obj_dir / 'coacd_world'
                if world_dir.exists():
                    shutil.rmtree(world_dir, ignore_errors=True)

            # Carry forward VLM physical_properties.json from the source mesh
            # dir if the caller gave us one. Silent if no source JSON.
            #
            # Indexing: source_mesh_root is the raw mesh variant dir
            # (0-indexed under NVS) while obj_id is 1-indexed in NVS mode.
            # Use the same raw_obj_id derivation as the collider promotion
            # block above so the right source file is read.
            if source_mesh_root is not None:
                raw_obj_id_for_vlm = (obj_id - 1) if nvs_mode else obj_id
                src_obj_dir = Path(source_mesh_root) / str(raw_obj_id_for_vlm)
                src_phys = src_obj_dir / 'physical_properties.json'
                if src_phys.is_file():
                    try:
                        shutil.copy2(str(src_phys), str(obj_dir / 'physical_properties.json'))
                    except Exception as e:
                        print(f"  [vlm_phys] WARN: failed to copy {src_phys} → {obj_dir}: {e}")

        print(f"Saved final results to: {final_dir}")

    def generate_optimization_video(self, fps: int = 10):
        """Generate video from optimization visualization images using imageio-ffmpeg.

        Args:
            fps: Frames per second
        """
        import glob

        # Find all visualization images
        pattern = str(self.vis_dir / 'iter_*.jpg')
        images = sorted(glob.glob(pattern))

        if not images:
            print("No visualization images found, skipping video generation")
            return

        video_path = self.output_dir / 'optimization.mp4'

        try:
            import imageio
            writer = imageio.get_writer(
                str(video_path),
                fps=fps,
                codec='libx264',
                pixelformat='yuv420p',
                output_params=['-crf', '23'],
            )

            for img_path in images:
                frame = imageio.imread(img_path)
                writer.append_data(frame)

            writer.close()
            print(f"Saved optimization video to: {video_path}")
        except ImportError:
            print("[WARN] imageio-ffmpeg not installed, skipping video generation")
        except Exception as e:
            print(f"[WARN] Failed to generate optimization video: {e}")

    def finish(self):
        """Finish logging (generate video and optionally close wandb)."""
        # Generate optimization video
        self.generate_optimization_video(fps=self.config['logging']['video'].get('fps', 10))

        # Only finish wandb if we own the run (not shared)
        if self.use_wandb and self.wandb_run is not None and self._owns_wandb_run:
            import wandb
            wandb.finish()


# =============================================================================
# Turntable Comparison Video
# =============================================================================

def snapshot_object_states(
    object_states: Dict[int, ObjectState],
) -> Dict[int, Dict[str, torch.Tensor]]:
    """Snapshot the optimizable parameters and mesh geometry of all objects.

    Returns:
        Dict mapping obj_id -> {'rotation_6d', 'translation', 'log_bbox_scale',
        'canonical_verts', 'canonical_faces', 'vertex_colors'}
        as detached CPU tensor clones.
    """
    snapshot = {}
    for obj_id, obj_state in object_states.items():
        snapshot[obj_id] = {
            'rotation_6d': obj_state.rotation_6d.data.detach().cpu().clone(),
            'translation': obj_state.translation.data.detach().cpu().clone(),
            'log_bbox_scale': obj_state.log_bbox_scale.data.detach().cpu().clone(),
            'canonical_verts': obj_state.canonical_verts.detach().cpu().clone(),
            'canonical_faces': obj_state.canonical_faces.detach().cpu().clone(),
            'vertex_colors': obj_state.vertex_colors.detach().cpu().clone() if obj_state.vertex_colors is not None else None,
        }
    return snapshot


