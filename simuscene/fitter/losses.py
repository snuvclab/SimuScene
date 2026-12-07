"""Depth -> point-cloud helper used by the FDP initialiser (initialization.DepthMaskInitializer).
"""

from typing import Optional, Tuple

import numpy as np
import torch


def _depth_to_pcd(
    depth: np.ndarray,
    mask: np.ndarray,
    intrinsics: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    """Convert masked depth map to 3D point cloud in P3D camera space.

    P3D convention: X-left, Y-up, Z-forward
    OpenCV/depth convention: X-right, Y-down, Z-forward

    Args:
        depth: (H, W) depth map
        mask: (H, W) binary mask for this object
        intrinsics: (3, 3) camera intrinsics (pixel coords)
        device: torch device

    Returns:
        pcd: (N, 3) point cloud in P3D camera space
    """
    H, W = depth.shape
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]

    # Get valid pixels
    valid = mask & (depth > 0)
    ys, xs = np.where(valid)

    if len(ys) == 0:
        return torch.zeros(0, 3, device=device)

    z = depth[ys, xs]

    # OpenCV convention: X-right, Y-down
    x_opencv = (xs - cx) * z / fx
    y_opencv = (ys - cy) * z / fy

    # Convert to P3D convention: X-left, Y-up
    x_p3d = -x_opencv
    y_p3d = -y_opencv
    z_p3d = z

    pcd = np.stack([x_p3d, y_p3d, z_p3d], axis=1)
    return torch.tensor(pcd, dtype=torch.float32, device=device)
