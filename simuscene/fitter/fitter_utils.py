"""
Utility functions for Object Fitter.

Coordinate transformations and other helpers.
"""

from typing import Tuple
import numpy as np
import torch


# =============================================================================
# 6D Rotation Representation (PyTorch3D-free implementation)
# =============================================================================

def rotation_6d_to_matrix(d6: torch.Tensor) -> torch.Tensor:
    """Convert 6D rotation representation to 3x3 rotation matrix.

    Based on "On the Continuity of Rotation Representations in Neural Networks"
    https://arxiv.org/abs/1812.07035

    Args:
        d6: (..., 6) 6D rotation representation

    Returns:
        matrix: (..., 3, 3) rotation matrix
    """
    a1, a2 = d6[..., :3], d6[..., 3:6]

    # Gram-Schmidt orthogonalization
    b1 = a1 / (torch.norm(a1, dim=-1, keepdim=True) + 1e-8)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = b2 / (torch.norm(b2, dim=-1, keepdim=True) + 1e-8)
    b3 = torch.cross(b1, b2, dim=-1)

    return torch.stack([b1, b2, b3], dim=-1)


def matrix_to_rotation_6d(matrix: torch.Tensor) -> torch.Tensor:
    """Convert 3x3 rotation matrix to 6D rotation representation.

    Args:
        matrix: (..., 3, 3) rotation matrix

    Returns:
        d6: (..., 6) 6D rotation representation (first two columns flattened)
    """
    # Take first two columns and flatten column-wise: [col0, col1]
    col0 = matrix[..., :, 0]  # (..., 3)
    col1 = matrix[..., :, 1]  # (..., 3)
    return torch.cat([col0, col1], dim=-1)  # (..., 6)


def to_4x4(mat: np.ndarray) -> np.ndarray:
    """Convert 3x4 matrix to 4x4."""
    if mat.shape == (4, 4):
        return mat
    mat_4x4 = np.eye(4)
    mat_4x4[:3, :] = mat
    return mat_4x4


def p3d_matrix_to_standard(mat: np.ndarray) -> np.ndarray:
    """Convert PyTorch3D row-major matrix to standard column-major format.

    PyTorch3D Transform3d uses row-vector convention:
        transformed = points @ M  (points as row vectors)

    Standard (OpenGL/trimesh) uses column-vector convention:
        transformed = M @ points  (points as column vectors)

    The conversion is simply transpose: M_standard = M_p3d.T
    """
    return mat.T


def opencv_to_p3d_camera(c2w_opencv: np.ndarray) -> np.ndarray:
    """Convert camera pose from OpenCV to PyTorch3D convention.

    OpenCV: X-right, Y-down, Z-forward
    PyTorch3D: X-left, Y-up, Z-forward
    """
    c2w_p3d = c2w_opencv.copy()
    c2w_p3d[:3, 0] *= -1  # Flip X
    c2w_p3d[:3, 1] *= -1  # Flip Y
    return c2w_p3d


def decompose_l2c_transform(l2c: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Decompose l2c_transform (4x4) into rotation, translation, scale.

    Args:
        l2c: (4, 4) local-to-camera transform

    Returns:
        R: (3, 3) rotation matrix
        t: (3,) translation vector
        s: scalar scale
    """
    R_scaled = l2c[:3, :3]
    t = l2c[:3, 3]
    scale = np.linalg.norm(R_scaled[:, 0])
    R = R_scaled / scale
    return R, t, scale


def compose_l2c_transform(R: np.ndarray, t: np.ndarray, s: float) -> np.ndarray:
    """Compose l2c_transform from rotation, translation, scale.

    Args:
        R: (3, 3) rotation matrix
        t: (3,) translation vector
        s: scalar scale

    Returns:
        l2c: (4, 4) local-to-camera transform
    """
    l2c = np.eye(4)
    l2c[:3, :3] = s * R
    l2c[:3, 3] = t
    return l2c
