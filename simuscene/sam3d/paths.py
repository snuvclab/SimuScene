"""Repository / checkpoint path resolution (no absolute machine paths).

SIMUSCENE_CKPT_ROOT  directory with model weights (default: <repo>/checkpoints)
"""
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
THIRD_PARTY = REPO_ROOT / "third_party"
SAM3D_ROOT = THIRD_PARTY / "sam-3d-objects"


def ckpt_root() -> Path:
    env = os.environ.get("SIMUSCENE_CKPT_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return (REPO_ROOT / "checkpoints").resolve()


def ckpt_path(*parts: str) -> Path:
    return ckpt_root().joinpath(*parts)


def setup_sam3d_env() -> None:
    """Put the vendored sam-3d-objects (+ its notebook/ helpers) first on sys.path."""
    os.environ.setdefault("CUDA_HOME", os.environ.get("CONDA_PREFIX", ""))
    os.environ["LIDRA_SKIP_INIT"] = "true"
    for p in (SAM3D_ROOT / "notebook", SAM3D_ROOT):
        sp = str(p)
        if sp in sys.path:
            sys.path.remove(sp)
        sys.path.insert(0, sp)
