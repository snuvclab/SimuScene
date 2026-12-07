"""
Depth/Mask alignment initialization for Object Fitter.

Before the main optimization loop, this module aligns meshes to observed
depth and mask data using iterative translation adjustments.

Key features:
- Z-direction: Align rendered depth mean to MoGe depth mean
- XY-direction: Align rendered mask center to GT mask center
- Iterative: Move incrementally to preserve initial estimation weight
- Save/load: Cache results for reuse
- Visualization: Generate per-object grid image (5xN layout, jpg)
"""

from pathlib import Path
from typing import Dict, Tuple, List, Optional

import cv2
import numpy as np
import torch
import nvdiffrast.torch as dr

from data_loader import ObjectState, CameraData
from losses import _depth_to_pcd


def _get_center_mask(mask: np.ndarray, center_ratio: float = 0.7) -> np.ndarray:
    """Get center region of mask based on bounding box."""
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return mask

    y_min, y_max = ys.min(), ys.max()
    x_min, x_max = xs.min(), xs.max()

    h = y_max - y_min
    w = x_max - x_min

    margin_y = int(h * (1 - center_ratio) / 2)
    margin_x = int(w * (1 - center_ratio) / 2)

    center_mask = np.zeros_like(mask)
    center_mask[y_min + margin_y:y_max - margin_y,
                x_min + margin_x:x_max - margin_x] = 1

    return (mask > 0) & (center_mask > 0)


def _trimmed_mean(values: np.ndarray, trim_ratio: float = 0.1) -> float:
    """Compute trimmed mean by removing outliers from both ends."""
    if len(values) == 0:
        return 0.0

    sorted_vals = np.sort(values)
    n = len(sorted_vals)
    trim_count = int(n * trim_ratio)

    if trim_count * 2 >= n:
        return np.median(sorted_vals)

    return np.mean(sorted_vals[trim_count:n - trim_count])


def _compute_mask_center(mask: np.ndarray) -> Tuple[float, float]:
    """Compute center of mass of binary mask. Returns (cx, cy) in pixels."""
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return 0.0, 0.0
    return float(np.mean(xs)), float(np.mean(ys))


def _pixel_to_3d_offset(
    dx_pixel: float,
    dy_pixel: float,
    depth: float,
    fx: float,
    fy: float,
) -> Tuple[float, float]:
    """Convert pixel offset to 3D offset at given depth.

    Returns offset in P3D camera space (X-left, Y-up).
    """
    # OpenCV: dx_pixel positive = move right in image
    # P3D: X-left, so positive dx_pixel = negative X offset
    dx_3d = -dx_pixel * depth / fx
    dy_3d = -dy_pixel * depth / fy
    return dx_3d, dy_3d


def _blur_binary_mask(mask: np.ndarray, kernel_size: int) -> np.ndarray:
    """Apply Gaussian blur to binary mask.

    Args:
        mask: Binary mask (H, W), uint8 or float
        kernel_size: Gaussian kernel size in pixels (must be odd, will be made odd if even)

    Returns:
    Returns:
        Blurred mask (H, W), float32 in [0, 1]
    """
    if kernel_size <= 0:
        return mask.astype(np.float32)

    # Ensure kernel size is odd
    if kernel_size % 2 == 0:
        kernel_size += 1

    # Convert to float if needed
    mask_float = mask.astype(np.float32)
    if mask_float.max() > 1:
        mask_float = mask_float / 255.0

    # Apply Gaussian blur
    blurred = cv2.GaussianBlur(mask_float, (kernel_size, kernel_size), 0)
    return blurred


def _resize_to_max_side(img: np.ndarray, max_side: int = 512) -> np.ndarray:
    """Resize image so larger side equals max_side."""
    h, w = img.shape[:2]
    if max(h, w) <= max_side:
        return img

    scale = max_side / max(h, w)
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _create_grid_image(
    images: List[np.ndarray],
    n_cols: int = 5,
    cell_size: int = 512,
) -> np.ndarray:
    """Create grid image from list of images with black padding.

    Args:
        images: List of images (can be different sizes)
        n_cols: Number of columns in grid
        cell_size: Size of each cell (larger side)

    Returns:
        Grid image with images arranged in n_cols x N_rows layout
    """
    if not images:
        return np.zeros((cell_size, cell_size, 3), dtype=np.uint8)

    n_images = len(images)
    n_rows = (n_images + n_cols - 1) // n_cols

    # Resize all images and determine cell dimensions
    resized = []
    max_h, max_w = 0, 0
    for img in images:
        img_resized = _resize_to_max_side(img, cell_size)
        resized.append(img_resized)
        max_h = max(max_h, img_resized.shape[0])
        max_w = max(max_w, img_resized.shape[1])

    # Create grid
    grid = np.zeros((n_rows * max_h, n_cols * max_w, 3), dtype=np.uint8)

    for idx, img in enumerate(resized):
        row = idx // n_cols
        col = idx % n_cols
        h, w = img.shape[:2]

        # Center image in cell
        y_offset = row * max_h + (max_h - h) // 2
        x_offset = col * max_w + (max_w - w) // 2

        grid[y_offset:y_offset + h, x_offset:x_offset + w] = img

    return grid


class DepthMaskInitializer:
    """Fast depth/mask alignment using nvdiffrast."""

    def __init__(self, device: torch.device, render_size: int = 512):
        self.device = device
        self.render_size = render_size
        self.glctx = dr.RasterizeCudaContext()

    def _get_target_size(self, W: int, H: int) -> Tuple[int, int]:
        """Compute target render size maintaining aspect ratio."""
        if max(W, H) > self.render_size:
            scale = self.render_size / max(W, H)
            return int(W * scale), int(H * scale)
        return W, H

    def _build_mvp_matrix(
        self,
        w2c: np.ndarray,
        intrinsic: np.ndarray,
        W: int,
        H: int,
    ) -> torch.Tensor:
        """Build MVP matrix for nvdiffrast (same as renderer_nvdiffrast.py)."""
        fx, fy = intrinsic[0, 0], intrinsic[1, 1]
        cx, cy = intrinsic[0, 2], intrinsic[1, 2]
        near, far = 0.01, 100.0

        view = torch.tensor(w2c, dtype=torch.float32, device=self.device)

        proj = torch.zeros(4, 4, dtype=torch.float32, device=self.device)
        proj[0, 0] = -2 * fx / W
        proj[1, 1] = -2 * fy / H
        proj[0, 2] = (2 * cx - W) / W
        proj[1, 2] = -(H - 2 * cy) / H
        proj[2, 2] = (far + near) / (far - near)
        proj[2, 3] = -2 * far * near / (far - near)
        proj[3, 2] = 1.0

        return proj @ view

    def render_depth_and_mask(
        self,
        object_states: Dict[int, ObjectState],
        camera: CameraData,
    ) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], np.ndarray]:
        """Render depth and mask for each object (JOINT rendering - occlusion applies).

        Returns:
            per_object_depths: Dict[obj_id, (H, W) depth array]
            per_object_masks: Dict[obj_id, (H, W) binary mask]
            combined_mask: (H, W) combined instance mask with obj_ids
        """
        if not object_states:
            return {}, {}, np.array([])

        obj_ids = list(object_states.keys())
        W, H = camera.image_size
        W_target, H_target = self._get_target_size(W, H)

        # Combine all meshes
        all_verts = []
        all_faces = []
        face_ranges = {}
        vert_offset = 0
        face_offset = 0

        for obj_id in obj_ids:
            obj_state = object_states[obj_id]
            verts = obj_state.get_world_verts()
            faces = obj_state.canonical_faces

            all_verts.append(verts)
            all_faces.append(faces + vert_offset)

            num_faces = faces.shape[0]
            face_ranges[obj_id] = (face_offset, num_faces)

            vert_offset += verts.shape[0]
            face_offset += num_faces

        combined_verts = torch.cat(all_verts, dim=0)
        combined_faces = torch.cat(all_faces, dim=0).int()

        # Scale intrinsics
        scale_x = W_target / W
        scale_y = H_target / H
        intr = camera.intrinsic.copy()
        intr[0, 0] *= scale_x
        intr[1, 1] *= scale_y
        intr[0, 2] *= scale_x
        intr[1, 2] *= scale_y

        mvp = self._build_mvp_matrix(camera.w2c, intr, W_target, H_target)
        mvp = mvp.unsqueeze(0)

        # Transform vertices
        verts_homo = torch.cat([
            combined_verts,
            torch.ones(combined_verts.shape[0], 1, device=self.device)
        ], dim=1)
        verts_clip = torch.einsum('nij,vj->nvi', mvp, verts_homo)

        # Rasterize
        with torch.no_grad():
            rast_out, _ = dr.rasterize(
                self.glctx,
                verts_clip.contiguous(),
                combined_faces.contiguous(),
                resolution=[H_target, W_target],
            )

        # rast_out: (1, H, W, 4) - [u, v, z, triangle_id+1]
        triangle_ids = rast_out[0, :, :, 3].long().cpu().numpy()
        z_buffer = rast_out[0, :, :, 2].cpu().numpy()

        # Extract per-object depth and mask
        per_object_depths = {}
        per_object_masks = {}
        combined_mask = np.zeros((H_target, W_target), dtype=np.int32)

        for obj_id in obj_ids:
            start_face, num_faces = face_ranges[obj_id]
            obj_mask = (triangle_ids >= start_face + 1) & (triangle_ids <= start_face + num_faces)

            obj_depth = np.zeros((H_target, W_target), dtype=np.float32)
            if obj_mask.any():
                obj_depth[obj_mask] = z_buffer[obj_mask]

            per_object_masks[obj_id] = obj_mask.astype(np.uint8)
            per_object_depths[obj_id] = obj_depth
            combined_mask[obj_mask] = obj_id

        return per_object_depths, per_object_masks, combined_mask

    def render_single_object(
        self,
        obj_id: int,
        obj_state: ObjectState,
        camera: CameraData,
        requires_grad: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Render a SINGLE object separately (no occlusion from other objects).

        This is used for initialization to get correct masks regardless of
        initial occlusion state.

        Args:
            obj_id: Object ID
            obj_state: Object state with mesh and transform
            camera: Camera data
            requires_grad: If True, returns differentiable mask for gradient-based alignment

        Returns:
            rendered_mask: (H, W) soft mask [0-1] if requires_grad, else uint8
            rendered_depth: (H, W) depth in camera space (Z coordinate)
        """
        W, H = camera.image_size
        W_target, H_target = self._get_target_size(W, H)

        # Get world vertices (with gradients if needed)
        if requires_grad:
            verts = obj_state.get_world_verts()  # keeps gradient
        else:
            verts = obj_state.get_world_verts().detach()

        faces = obj_state.canonical_faces.int()

        # Scale intrinsics
        scale_x = W_target / W
        scale_y = H_target / H
        intr = camera.intrinsic.copy()
        intr[0, 0] *= scale_x
        intr[1, 1] *= scale_y
        intr[0, 2] *= scale_x
        intr[1, 2] *= scale_y

        mvp = self._build_mvp_matrix(camera.w2c, intr, W_target, H_target)
        mvp = mvp.unsqueeze(0)  # (1, 4, 4)

        # Transform vertices to clip space
        verts_homo = torch.cat([
            verts,
            torch.ones(verts.shape[0], 1, device=self.device)
        ], dim=1)  # (V, 4)
        verts_clip = torch.einsum('nij,vj->nvi', mvp, verts_homo)  # (1, V, 4)

        # Rasterize
        # Ensure contiguous tensors for nvdiffrast
        verts_clip_contig = verts_clip.contiguous()
        faces_contig = faces.contiguous()

        if requires_grad:
            rast_out, _ = dr.rasterize(
                self.glctx,
                verts_clip_contig,
                faces_contig,
                resolution=[H_target, W_target],
            )
            # Antialiased mask for gradients
            # All inputs must be contiguous for antialias
            color = (rast_out[..., 3:4] > 0).float().contiguous()
            mask = dr.antialias(
                color,
                rast_out.contiguous(),
                verts_clip_contig,
                faces_contig,
            )
            rendered_mask = mask[0, :, :, 0]  # (H, W), differentiable
        else:
            with torch.no_grad():
                rast_out, _ = dr.rasterize(
                    self.glctx,
                    verts_clip_contig,
                    faces_contig,
                    resolution=[H_target, W_target],
                )
            rendered_mask = (rast_out[0, :, :, 3] > 0).float()

        # Extract depth (camera-space Z from mesh vertices, not clip-space z)
        # We need actual depth in P3D camera space for Z adjustment
        with torch.no_grad():
            # Transform vertices to camera space (before projection)
            w2c_tensor = torch.tensor(camera.w2c, dtype=torch.float32, device=self.device)
            verts_cam = torch.einsum('ij,vj->vi', w2c_tensor[:3, :3], verts.detach()) + w2c_tensor[:3, 3]
            # In P3D camera space, Z is forward (depth)
            depth_values = verts_cam[:, 2]  # (V,)

            # For each pixel, get depth from the rendered triangle
            triangle_ids = rast_out[0, :, :, 3].long()  # (H, W)
            valid_mask = triangle_ids > 0

            # Get face vertex indices
            rendered_depth = torch.zeros(H_target, W_target, device=self.device)
            if valid_mask.any():
                # Use mean depth of visible vertices as approximation
                # More accurate: interpolate per-pixel, but mean is good enough for initialization
                mean_depth = depth_values.mean()
                rendered_depth[valid_mask] = mean_depth

        return rendered_mask, rendered_depth

    def render_single_object_with_depth(
        self,
        obj_id: int,
        obj_state: ObjectState,
        camera: CameraData,
        requires_grad: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Render a single object with proper per-pixel depth via dr.interpolate.

        Unlike render_single_object which returns mean vertex depth,
        this returns actual per-pixel depth by interpolating camera-space Z
        across each triangle face.

        Args:
            obj_id: Object ID
            obj_state: Object state with mesh and transform
            camera: Camera data
            requires_grad: If True, mask and depth are differentiable

        Returns:
            rendered_mask: (H, W) soft mask [0-1]
            rendered_depth: (H, W) per-pixel depth in P3D camera space Z
        """
        W, H = camera.image_size
        W_target, H_target = self._get_target_size(W, H)

        # Get world vertices (with gradients if needed)
        if requires_grad:
            verts = obj_state.get_world_verts()
        else:
            verts = obj_state.get_world_verts().detach()

        faces = obj_state.canonical_faces.int()

        # Scale intrinsics
        scale_x = W_target / W
        scale_y = H_target / H
        intr = camera.intrinsic.copy()
        intr[0, 0] *= scale_x
        intr[1, 1] *= scale_y
        intr[0, 2] *= scale_x
        intr[1, 2] *= scale_y

        mvp = self._build_mvp_matrix(camera.w2c, intr, W_target, H_target)
        mvp = mvp.unsqueeze(0)  # (1, 4, 4)

        # Transform vertices to clip space
        verts_homo = torch.cat([
            verts,
            torch.ones(verts.shape[0], 1, device=self.device)
        ], dim=1)  # (V, 4)
        verts_clip = torch.einsum('nij,vj->nvi', mvp, verts_homo)  # (1, V, 4)

        verts_clip_contig = verts_clip.contiguous()
        faces_contig = faces.contiguous()

        if requires_grad:
            rast_out, _ = dr.rasterize(
                self.glctx,
                verts_clip_contig,
                faces_contig,
                resolution=[H_target, W_target],
            )
            # Antialiased mask for gradients
            color = (rast_out[..., 3:4] > 0).float().contiguous()
            mask = dr.antialias(
                color,
                rast_out.contiguous(),
                verts_clip_contig,
                faces_contig,
            )
            rendered_mask = mask[0, :, :, 0]  # (H, W), differentiable
        else:
            with torch.no_grad():
                rast_out, _ = dr.rasterize(
                    self.glctx,
                    verts_clip_contig,
                    faces_contig,
                    resolution=[H_target, W_target],
                )
            rendered_mask = (rast_out[0, :, :, 3] > 0).float()

        # Per-pixel depth via dr.interpolate
        # Transform vertices to camera space
        w2c_tensor = torch.tensor(camera.w2c, dtype=torch.float32, device=self.device)
        if requires_grad:
            verts_cam = torch.einsum('ij,vj->vi', w2c_tensor[:3, :3], verts) + w2c_tensor[:3, 3]
        else:
            verts_cam = torch.einsum('ij,vj->vi', w2c_tensor[:3, :3], verts.detach()) + w2c_tensor[:3, 3]

        # Depth attribute: camera-space Z (P3D: Z is forward)
        depth_attr = verts_cam[:, 2:3].contiguous()  # (V, 1)
        depth_attr_batch = depth_attr.unsqueeze(0)  # (1, V, 1)

        interp_depth, _ = dr.interpolate(
            depth_attr_batch, rast_out, faces_contig,
        )
        rendered_depth = interp_depth[0, :, :, 0]  # (H, W)

        # Zero out background pixels
        fg_mask = (rast_out[0, :, :, 3] > 0).float()
        rendered_depth = rendered_depth * fg_mask

        return rendered_mask, rendered_depth

    def compute_alignment_offset(
        self,
        obj_id: int,
        obj_state: ObjectState,
        rendered_depth: np.ndarray,
        rendered_mask: np.ndarray,
        input_depth: np.ndarray,
        gt_mask: np.ndarray,
        intrinsics: np.ndarray,
        config: dict,
    ) -> np.ndarray:
        """Compute translation offset for one object.

        Returns:
            offset: (3,) translation offset in P3D camera space
        """
        center_ratio = config.get('center_ratio', 0.7)
        trim_ratio = config.get('trim_ratio', 0.1)
        step_size = config.get('step_size', 0.5)

        fx, fy = intrinsics[0, 0], intrinsics[1, 1]

        # Get GT mask for this object
        obj_gt_mask = (gt_mask == obj_id).astype(np.uint8)

        if obj_gt_mask.sum() < 10 or rendered_mask.sum() < 10:
            return np.zeros(3, dtype=np.float32)

        # Resize masks/depths if needed
        H_gt, W_gt = obj_gt_mask.shape
        H_rend, W_rend = rendered_mask.shape

        if (H_gt, W_gt) != (H_rend, W_rend):
            obj_gt_mask = cv2.resize(obj_gt_mask, (W_rend, H_rend), interpolation=cv2.INTER_NEAREST)
            input_depth_resized = cv2.resize(input_depth, (W_rend, H_rend), interpolation=cv2.INTER_LINEAR)
            # Scale intrinsics
            scale_x = W_rend / W_gt
            scale_y = H_rend / H_gt
            fx = fx * scale_x
            fy = fy * scale_y
        else:
            input_depth_resized = input_depth

        # === Z offset from depth ===
        # Get center masks
        gt_center = _get_center_mask(obj_gt_mask, center_ratio)
        rend_center = _get_center_mask(rendered_mask, center_ratio)

        # Get depth values
        gt_valid = gt_center & (input_depth_resized > 0)
        rend_valid = rend_center & (rendered_depth > 0)

        if gt_valid.sum() < 10 or rend_valid.sum() < 10:
            z_offset = 0.0
            mean_depth = 1.0
        else:
            gt_depths = input_depth_resized[gt_valid]
            # For rendered depth, we need actual depth, not clip-space z
            # Use mesh center depth as approximation
            world_verts = obj_state.get_world_verts().detach().cpu().numpy()
            mean_depth = float(np.mean(world_verts[:, 2]))  # Z in P3D = depth

            gt_mean = _trimmed_mean(gt_depths, trim_ratio)
            z_offset = (gt_mean - mean_depth) * step_size

        # === XY offset from mask center ===
        gt_cx, gt_cy = _compute_mask_center(obj_gt_mask)
        rend_cx, rend_cy = _compute_mask_center(rendered_mask)

        dx_pixel = (gt_cx - rend_cx) * step_size
        dy_pixel = (gt_cy - rend_cy) * step_size

        # Convert to 3D offset at mean depth
        dx_3d, dy_3d = _pixel_to_3d_offset(dx_pixel, dy_pixel, mean_depth, fx, fy)

        return np.array([dx_3d, dy_3d, z_offset], dtype=np.float32)

    def create_per_object_visualization(
        self,
        obj_id: int,
        gt_mask: np.ndarray,
        rendered_mask: np.ndarray,
        offset: np.ndarray,
        gt_depth_mean: Optional[float] = None,
        mesh_depth_mean: Optional[float] = None,
        blur_kernel_size: int = 0,
        state: str = "optimizing",
        scale_delta: float = 0.0,
        icp_angle_deg: float = 0.0,
    ) -> np.ndarray:
        """Create visualization for a single object showing GT vs rendered mask.

        Args:
            obj_id: Object ID
            gt_mask: Full GT instance mask
            rendered_mask: Full rendered instance mask
            offset: Applied translation offset (3,)
            gt_depth_mean: Mean GT depth value (for display)
            mesh_depth_mean: Mean mesh depth value (for display)
            blur_kernel_size: Kernel size for Gaussian blur on GT mask (0 = no blur)
            state: Object state - "optimizing", "icp_active", "scale_active", "converged"
            scale_delta: Scale adjustment delta (log-scale) for display when scale_active
            icp_angle_deg: ICP rotation delta in degrees (for display when icp_active)

        Returns:
            Visualization image for this object (GT left, rendered right, overlay)
        """
        H, W = gt_mask.shape[:2]
        H_rend, W_rend = rendered_mask.shape[:2]

        # Resize GT to match rendered size if needed
        if (H, W) != (H_rend, W_rend):
            gt_mask_resized = cv2.resize(gt_mask.astype(np.float32), (W_rend, H_rend),
                                         interpolation=cv2.INTER_NEAREST).astype(np.int32)
        else:
            gt_mask_resized = gt_mask

        # Get binary masks for this object
        gt_binary = (gt_mask_resized == obj_id).astype(np.uint8)
        rend_binary = (rendered_mask == obj_id).astype(np.uint8)

        # Apply blur to GT mask if enabled
        if blur_kernel_size > 0:
            gt_blurred = _blur_binary_mask(gt_binary, blur_kernel_size)
        else:
            gt_blurred = gt_binary.astype(np.float32)

        # Create colored visualization (green=GT, red=rendered, yellow=overlap)
        vis = np.zeros((H_rend, W_rend, 3), dtype=np.uint8)

        # GT (with blur) in green channel (use intensity for blurred)
        if blur_kernel_size > 0:
            vis[:, :, 1] = (gt_blurred * 200).astype(np.uint8)
        else:
            vis[gt_binary > 0, 1] = 200

        # Rendered only: red (overlay on top)
        vis[rend_binary > 0, 2] = 200

        # Overlap: yellow (where both are significant)
        if blur_kernel_size > 0:
            overlap = (gt_blurred > 0.3) & (rend_binary > 0)
        else:
            overlap = (gt_binary > 0) & (rend_binary > 0)
        vis[overlap] = [0, 200, 200]

        # Add contours for clarity
        contours_gt, _ = cv2.findContours(gt_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours_rend, _ = cv2.findContours(rend_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours_gt, -1, (0, 255, 0), 1)
        cv2.drawContours(vis, contours_rend, -1, (255, 255, 255), 1)

        # Add labels
        font = cv2.FONT_HERSHEY_SIMPLEX
        offset_mag = np.linalg.norm(offset)

        # Line 1: Object ID and offset
        label1 = f"obj_{obj_id} | off={offset_mag:.3f}"
        cv2.putText(vis, label1, (10, 55), font, 1.8, (255, 255, 255), 4)

        # Line 2: Depth comparison (GT vs Mesh)
        if gt_depth_mean is not None and mesh_depth_mean is not None:
            depth_diff = gt_depth_mean - mesh_depth_mean
            label2 = f"d: GT={gt_depth_mean:.2f} M={mesh_depth_mean:.2f} ({depth_diff:+.2f})"
            cv2.putText(vis, label2, (10, 115), font, 1.44, (255, 255, 0), 3)

        # Line 3: Scale adjustment (only when scale_active)
        if state == "scale_active" and scale_delta != 0.0:
            scale_factor = np.exp(scale_delta)
            label3 = f"scale: {scale_delta:+.4f} ({scale_factor:.3f}x)"
            cv2.putText(vis, label3, (10, 170), font, 1.44, (0, 128, 255), 3)  # Orange text

        # Line 3 (alt): ICP info (when icp_active)
        if state == "icp_active" and icp_angle_deg > 0:
            icp_trans_mag = np.linalg.norm(offset[:2]) if len(offset) >= 2 else 0.0
            label3 = f"ICP: rot={icp_angle_deg:.2f}deg t={icp_trans_mag:.4f}"
            cv2.putText(vis, label3, (10, 170), font, 1.44, (200, 200, 0), 3)  # Teal text

        # Add colored boundary box based on state
        border_thickness = 8
        if state == "converged":
            border_color = (128, 128, 128)  # Grey (BGR)
        elif state == "post_scale_transl":
            border_color = (255, 0, 255)  # Magenta/Purple (BGR)
        elif state == "scale_active":
            border_color = (0, 0, 255)  # Red (BGR)
        elif state == "icp_active":
            border_color = (200, 200, 0)  # Teal (BGR)
        else:  # "optimizing"
            border_color = (255, 128, 0)  # Blue (BGR)

        cv2.rectangle(vis, (0, 0), (W_rend - 1, H_rend - 1), border_color, border_thickness)

        return vis


def _compute_scale_adjustment(
    obj_state: ObjectState,
    mask_for_obj: np.ndarray,
    obj_id: int,
    rendered_mask: np.ndarray,
    scale_lr: float = 0.1,
    scale_min: float = 0.5,
    scale_max: float = 2.0,
) -> float:
    """Compute isotropic scale adjustment using mean of mask area and bbox area ratios.

    Uses two metrics for more robust scale estimation:
    1. Mask area ratio: sqrt(gt_area / rend_area)
    2. Bbox area ratio: sqrt(gt_bbox_area / rend_bbox_area)
    Final scale factor is the mean of these two.

    Args:
        obj_state: Object state with current scale
        mask_for_obj: GT instance mask
        obj_id: Object ID
        rendered_mask: Rendered mask (H, W) float or binary
        scale_lr: Learning rate for scale update
        scale_min: Minimum allowed scale factor
        scale_max: Maximum allowed scale factor

    Returns:
        Delta to add to log_bbox_scale (same value for all 3 axes)
    """
    # Get GT mask for this object
    gt_binary = (mask_for_obj == obj_id).astype(np.uint8)
    gt_area = gt_binary.sum()

    # Get rendered mask
    rend_binary = (rendered_mask > 0.5).astype(np.uint8)
    rend_area = rend_binary.sum()

    if gt_area < 100 or rend_area < 100:
        return 0.0

    # Compute mask area ratio
    mask_area_ratio = gt_area / rend_area
    mask_scale_factor = np.sqrt(mask_area_ratio)

    # Compute bbox area ratio
    # Get bbox for GT mask
    gt_ys, gt_xs = np.where(gt_binary > 0)
    gt_bbox_w = gt_xs.max() - gt_xs.min() + 1
    gt_bbox_h = gt_ys.max() - gt_ys.min() + 1
    gt_bbox_area = gt_bbox_w * gt_bbox_h

    # Get bbox for rendered mask
    rend_ys, rend_xs = np.where(rend_binary > 0)
    rend_bbox_w = rend_xs.max() - rend_xs.min() + 1
    rend_bbox_h = rend_ys.max() - rend_ys.min() + 1
    rend_bbox_area = rend_bbox_w * rend_bbox_h

    bbox_area_ratio = gt_bbox_area / rend_bbox_area
    bbox_scale_factor = np.sqrt(bbox_area_ratio)

    # Take mean of mask and bbox scale factors
    scale_factor = (mask_scale_factor + bbox_scale_factor) / 2.0

    # Clamp scale factor for stability
    scale_factor = np.clip(scale_factor, 0.5, 2.0)

    # Convert to log-scale delta: log(current * factor) - log(current) = log(factor)
    log_delta = np.log(scale_factor) * scale_lr

    # Check current scale and clamp to prevent exceeding bounds
    current_log_scale = obj_state.log_bbox_scale.data.mean().item()
    new_log_scale = current_log_scale + log_delta

    # Clamp to [log(scale_min), log(scale_max)]
    log_min = np.log(scale_min)
    log_max = np.log(scale_max)
    clamped_new = np.clip(new_log_scale, log_min, log_max)

    # Compute actual delta after clamping
    actual_delta = clamped_new - current_log_scale

    return float(actual_delta)


