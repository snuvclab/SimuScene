
"""
Canonical <-> World transform utilities.

Single source of truth for all transform conversions in the simulation pipeline.

Convention:
  - l2c ("local-to-camera") = canonical -> world (standard column-major 4x4)
  - Standard column-major: l2c @ [canonical_point; 1] = [world_point; 1]
  - Inverse: inv(l2c) @ world_point = canonical_point
  - P3D row-major <-> standard column-major = transpose

  transforms.pkl (SAM3D) stores l2c_transform in P3D row-major format → transpose.
  optimized_transform.pkl (object fitter) stores in standard column-major → no transpose.
  Detection: 'scale_xyz' key is present only in optimized_transform.pkl.

Reference:
  - simuscene/fitter/fitter_utils.py
  - simuscene/fitter/data_loader.py
"""

import pickle
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Convention conversion
# ---------------------------------------------------------------------------

def p3d_to_standard(mat: np.ndarray) -> np.ndarray:
    """Convert PyTorch3D row-major matrix to standard column-major.

    P3D: transformed = points @ M  (row vectors)
    Standard: transformed = M @ points  (column vectors)
    """
    return mat.T


def standard_to_p3d(mat: np.ndarray) -> np.ndarray:
    """Convert standard column-major matrix to PyTorch3D row-major."""
    return mat.T


def _to_4x4(mat: np.ndarray) -> np.ndarray:
    """Ensure matrix is 4x4 (handles 3x4 input)."""
    if mat.shape == (4, 4):
        return mat
    out = np.eye(4)
    out[:3, :] = mat
    return out


# ---------------------------------------------------------------------------
# l2c I/O
# ---------------------------------------------------------------------------

def load_l2c_from_pkl(pkl_path) -> Optional[np.ndarray]:
    """Load canonical->world 4x4 transform from pickle file.

    Supports two formats:
      1. Object fitter: 'l2c_transform' key, stored in P3D row-major.
      2. SAM3D: 'scale', 'rotation', 'translation' keys (P3D convention).

    Args:
        pkl_path: Path to the pkl file. Accepts str or Path.

    Returns:
        Standard column-major 4x4 ndarray, or None if file does not exist.
    """
    pkl_path = Path(pkl_path)
    if not pkl_path.exists():
        return None

    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    if "l2c_transform" in data:
        l2c_raw = np.array(data["l2c_transform"], dtype=np.float64)
        if l2c_raw.ndim == 3:
            l2c_raw = l2c_raw[0]
        l2c_raw = _to_4x4(l2c_raw)

        if "scale_xyz" in data:
            # Object fitter output (optimized_transform.pkl):
            # l2c is already standard column-major (built from standard R, t, s
            # by ObjectState.get_l2c_transform: l2c[:3,:3] = R @ diag(s), l2c[:3,3] = t).
            return l2c_raw
        else:
            # SAM3D original (transforms.pkl):
            # l2c is P3D row-major, needs transpose to standard column-major.
            return p3d_to_standard(l2c_raw)

    if "scale" in data and "rotation" in data and "translation" in data:
        # SAM3D format: compose l2c in P3D convention then transpose.
        # P3D convention: l2c = Scale @ Rotate @ Translate
        # In row-vector form: p' = p @ S @ R @ T
        # Composing as 4x4 in P3D format:
        scale = np.array(data["scale"], dtype=np.float64)
        rotation = np.array(data["rotation"], dtype=np.float64)  # (3,3)
        translation = np.array(data["translation"], dtype=np.float64)  # (3,)

        # Build P3D row-major matrix: S @ R @ T
        # Scale: diag(scale) in top-left 3x3
        S = np.eye(4)
        S[0, 0], S[1, 1], S[2, 2] = scale[0], scale[1], scale[2]

        # Rotation: 3x3 in top-left (P3D stores as row-major rotation)
        R = np.eye(4)
        R[:3, :3] = rotation

        # Translation: in last row (P3D row-major convention)
        T = np.eye(4)
        T[3, :3] = translation

        l2c_p3d = S @ R @ T
        return p3d_to_standard(l2c_p3d)

    return None


def save_l2c_to_pkl(pkl_path, l2c_standard: np.ndarray):
    """Save canonical->world transform as pkl in P3D format (for compatibility).

    Args:
        pkl_path: Output path.
        l2c_standard: 4x4 standard column-major canonical->world transform.
    """
    pkl_path = Path(pkl_path)
    l2c_p3d = standard_to_p3d(l2c_standard)
    data = {"l2c_transform": l2c_p3d.astype(np.float32)}
    with open(pkl_path, "wb") as f:
        pickle.dump(data, f)


# ---------------------------------------------------------------------------
# Transform composition
# ---------------------------------------------------------------------------

def compose_l2c_after_physics(
    l2c_adjusted: np.ndarray,
    relative_transform: np.ndarray,
) -> np.ndarray:
    """Compute final canonical->world after adjustment + physics.

    l2c_final = T_sim @ l2c_adjusted

    Args:
        l2c_adjusted: (4,4) canonical -> adjusted_world (directly measured from
            actual vertex positions)
        relative_transform: (4,4) transform from adjusted -> final world

    Returns:
        (4,4) canonical -> final_world
    """
    return relative_transform @ l2c_adjusted


def glb_to_final_transform(
    l2c_initial: np.ndarray,
    l2c_final: np.ndarray,
) -> np.ndarray:
    """Compute single 4x4 that maps GLB world-space vertices to final position.

    Since GLB vertices are in initial world space:
      final_verts = l2c_final @ inv(l2c_initial) @ glb_verts

    Returns: l2c_final @ inv(l2c_initial)
    """
    return l2c_final @ np.linalg.inv(l2c_initial)


# ---------------------------------------------------------------------------
# Decomposition / extraction
# ---------------------------------------------------------------------------

def decompose_l2c(l2c: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Decompose l2c into rotation, translation, uniform scale.

    Assumes l2c[:3,:3] = s * R where s is uniform scale.

    Returns:
        R: (3,3) rotation matrix (orthonormal)
        t: (3,) translation
        s: scalar scale
    """
    R_scaled = l2c[:3, :3]
    t = l2c[:3, 3].copy()
    s = float(np.linalg.norm(R_scaled[:, 0]))
    R = R_scaled / s if s > 1e-12 else np.eye(3)
    return R, t, s


def get_world_position(l2c: np.ndarray) -> np.ndarray:
    """Extract world-space position from l2c. Returns (3,) array."""
    return l2c[:3, 3].copy()


def get_world_rotation(l2c: np.ndarray) -> np.ndarray:
    """Extract world-space rotation (scale-normalized 3x3) from l2c.

    Handles anisotropic scale: l2c[:3,:3] = R @ diag(s) where s may differ per axis.
    Each column k has norm = s_k, so per-column normalization recovers the pure rotation R.
    """
    R_scaled = l2c[:3, :3]
    col_norms = np.linalg.norm(R_scaled, axis=0)  # (3,) = [s0, s1, s2]
    col_norms = np.where(col_norms > 1e-12, col_norms, 1.0)
    return R_scaled / col_norms


def compute_displacement(l2c_initial: np.ndarray, l2c_final: np.ndarray) -> np.ndarray:
    """World-space displacement from initial to final. Returns (3,)."""
    return l2c_final[:3, 3] - l2c_initial[:3, 3]


def compute_rotation_change(
    l2c_initial: np.ndarray, l2c_final: np.ndarray
) -> np.ndarray:
    """Relative rotation R_rel such that R_final = R_rel @ R_initial.

    Returns (3,3) rotation matrix.
    """
    R_init = get_world_rotation(l2c_initial)
    R_final = get_world_rotation(l2c_final)
    return R_final @ R_init.T


# ---------------------------------------------------------------------------
# transforms.npy I/O (canonical_to_world only)
# ---------------------------------------------------------------------------


def save_transforms(
    path,
    canonical_transforms: Dict[str, np.ndarray],
):
    """Save canonical->world transforms as .npy.

    Args:
        path: Output .npy path.
        canonical_transforms: Dict[obj_name, 4x4 canonical->world].
    """
    path = Path(path)
    np.save(path, canonical_transforms, allow_pickle=True)


def load_transforms(path) -> Dict[str, np.ndarray]:
    """Load canonical->world transforms from .npy.

    Returns:
        Dict[obj_name, 4x4 ndarray] (canonical->world).
    """
    path = Path(path)
    return np.load(path, allow_pickle=True).item()


# ---------------------------------------------------------------------------
# sim_poses.npz I/O
# ---------------------------------------------------------------------------

def save_sim_poses(
    path,
    timesteps: np.ndarray,
    sim_times: np.ndarray,
    object_names: list,
    poses: np.ndarray,
    fmt: str = "canonical_to_world",
):
    """Save per-frame canonical->world poses as .npz.

    Args:
        path: Output .npz path.
        timesteps: (N,) int array of step indices.
        sim_times: (N,) float array of elapsed times.
        object_names: List of M object names.
        poses: (N, M, 4, 4) canonical->world transforms per frame.
        fmt: Format tag, e.g. "canonical_to_world" or "world_pose".
    """
    np.savez(
        str(path),
        timesteps=np.array(timesteps, dtype=np.int32),
        sim_times=np.array(sim_times, dtype=np.float32),
        object_names=np.array(object_names, dtype=object),
        poses=np.array(poses, dtype=np.float32),
        fmt=np.array(fmt),
    )


def load_sim_poses(path) -> dict:
    """Load per-frame canonical->world poses from .npz.

    Returns:
        Dict with keys: timesteps, sim_times, object_names, poses.
    """
    path = Path(path)
    data = np.load(str(path), allow_pickle=True)

    return {
        "timesteps": data["timesteps"],
        "sim_times": data["sim_times"],
        "object_names": data["object_names"].tolist()
        if hasattr(data["object_names"], "tolist")
        else list(data["object_names"]),
        "poses": data["poses"],
    }


# ---------------------------------------------------------------------------
# Transform verification (debug)
# ---------------------------------------------------------------------------

def verify_transform(
    canonical_verts: np.ndarray,
    l2c: np.ndarray,
    actual_verts: np.ndarray,
    name: str = "",
    tolerance: float = 0.01,
) -> Dict:
    """Verify a canonical->world transform by comparing vertices.

    Applies ``l2c`` to ``canonical_verts`` and compares with ``actual_verts``.

    Args:
        canonical_verts: (N, 3) canonical-space vertices.
        l2c: (4, 4) canonical->world transform to verify.
        actual_verts: (M, 3) actual world-space vertices.
        name: Object name for logging.
        tolerance: Max acceptable center error in metres.

    Returns:
        Dict with verification result and debug info:
          ok, center_err, max_err, mean_err, predicted_center, actual_center,
          n_canonical_verts, n_actual_verts, l2c, name.
    """
    canonical_verts = np.asarray(canonical_verts, dtype=np.float64)
    actual_verts = np.asarray(actual_verts, dtype=np.float64)

    # Apply l2c to canonical verts
    ones = np.ones((canonical_verts.shape[0], 1), dtype=np.float64)
    homo = np.hstack([canonical_verts, ones])  # (N, 4)
    predicted = (l2c @ homo.T).T[:, :3]  # (N, 3)

    # Compare centres
    pred_center = np.mean(predicted, axis=0)
    actual_center = np.mean(actual_verts, axis=0)
    center_err = float(np.linalg.norm(pred_center - actual_center))

    # Per-vertex error (only if vertex count matches)
    if predicted.shape[0] == actual_verts.shape[0]:
        per_vert_err = np.linalg.norm(predicted - actual_verts, axis=1)
        max_err = float(np.max(per_vert_err))
        mean_err = float(np.mean(per_vert_err))
    else:
        max_err = center_err
        mean_err = center_err

    ok = center_err < tolerance
    status = "OK" if ok else "MISMATCH"
    print(f"  [VERIFY] {name}: {status} | "
          f"center_err={center_err:.6f} max_err={max_err:.6f} mean_err={mean_err:.6f} | "
          f"predicted_center=[{pred_center[0]:.4f}, {pred_center[1]:.4f}, {pred_center[2]:.4f}] "
          f"actual_center=[{actual_center[0]:.4f}, {actual_center[1]:.4f}, {actual_center[2]:.4f}]")

    if not ok:
        print(f"  [VERIFY]   l2c translation: {l2c[:3, 3]}")
        print(f"  [VERIFY]   l2c rotation trace: {np.trace(l2c[:3, :3]):.4f}")
        print(f"  [VERIFY]   #canonical_verts={canonical_verts.shape[0]} "
              f"#actual_verts={actual_verts.shape[0]}")

    return {
        "ok": ok,
        "name": name,
        "center_err": center_err,
        "max_err": max_err,
        "mean_err": mean_err,
        "predicted_center": pred_center.tolist(),
        "actual_center": actual_center.tolist(),
        "n_canonical_verts": canonical_verts.shape[0],
        "n_actual_verts": actual_verts.shape[0],
        "l2c_translation": l2c[:3, 3].tolist(),
        "l2c_rotation_trace": float(np.trace(l2c[:3, :3])),
    }


def dump_canonical_mesh(
    glb_path,
    l2c_initial: np.ndarray,
    output_path,
) -> bool:
    """Dump the canonical mesh (``inv(l2c_initial) @ glb_verts``) as GLB.

    Args:
        glb_path: Path to the original GLB file (world-space verts).
        l2c_initial: (4,4) canonical->world transform.
        output_path: Where to write the canonical GLB.

    Returns:
        True on success.
    """
    import trimesh as _trimesh

    glb_path = Path(glb_path)
    output_path = Path(output_path)

    if not glb_path.exists():
        print(f"  [CANONICAL] SKIP — GLB not found: {glb_path}")
        return False

    mesh = _trimesh.load(str(glb_path), force="mesh")
    verts = np.array(mesh.vertices, dtype=np.float64)

    inv_l2c = np.linalg.inv(l2c_initial)
    ones = np.ones((verts.shape[0], 1), dtype=np.float64)
    homo = np.hstack([verts, ones])
    canonical_verts = (inv_l2c @ homo.T).T[:, :3]

    canonical_mesh = _trimesh.Trimesh(
        vertices=canonical_verts.astype(np.float32),
        faces=mesh.faces,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canonical_mesh.export(str(output_path))

    canon_center = np.mean(canonical_verts, axis=0)
    print(f"  [CANONICAL] {glb_path.parent.name}: "
          f"center=[{canon_center[0]:.4f}, {canon_center[1]:.4f}, {canon_center[2]:.4f}] "
          f"saved to {output_path}")
    return True
