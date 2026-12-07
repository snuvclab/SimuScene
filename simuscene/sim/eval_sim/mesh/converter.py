"""
GLB to OBJ mesh converter.
MuJoCo does not support GLB format, so we convert to OBJ.
"""

from pathlib import Path
from typing import Optional
import numpy as np
import trimesh


def convert_glb_to_obj(
    glb_path: Path,
    output_path: Optional[Path] = None,
    force_reconvert: bool = False,
) -> Path:
    """
    Convert a GLB file to OBJ format.

    Args:
        glb_path: Path to input GLB file
        output_path: Optional output path. If None, saves alongside GLB with .obj extension.
        force_reconvert: If True, reconvert even if cached OBJ exists.

    Returns:
        Path to the output OBJ file
    """
    glb_path = Path(glb_path)
    if not glb_path.exists():
        raise FileNotFoundError(f"GLB file not found: {glb_path}")

    if output_path is None:
        output_path = glb_path.with_suffix(".obj")
    output_path = Path(output_path)

    # Use cached version if available
    if output_path.exists() and not force_reconvert:
        return output_path

    # Load GLB and export as OBJ
    mesh = trimesh.load(str(glb_path), force="mesh")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(output_path), file_type="obj")

    return output_path


def load_mesh_from_glb(glb_path: Path) -> trimesh.Trimesh:
    """
    Load a GLB file as a trimesh object.

    Args:
        glb_path: Path to GLB file

    Returns:
        trimesh.Trimesh object
    """
    return trimesh.load(str(glb_path), force="mesh")
