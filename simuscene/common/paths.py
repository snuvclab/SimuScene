"""Repository / checkpoint path resolution (no absolute machine paths).

SIMUSCENE_CKPT_ROOT   directory with model weights (default: <repo>/checkpoints)
SIMUSCENE_FDP_PYTHON  python executable used for the FoundationPose refiner
                      subprocess (default: the current interpreter)
"""
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
THIRD_PARTY = REPO_ROOT / "third_party"
FOUNDATIONPOSE_ROOT = THIRD_PARTY / "FoundationPose"


def ckpt_root() -> Path:
    env = os.environ.get("SIMUSCENE_CKPT_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return (REPO_ROOT / "checkpoints").resolve()


def ckpt_path(*parts: str) -> Path:
    return ckpt_root().joinpath(*parts)


def foundationpose_refiner_dir() -> Path:
    """Directory holding the FoundationPose refiner weights (model_best.pth + config.yml)."""
    return ckpt_path("foundationpose_refiner")


def fdp_python_exe() -> str:
    return os.environ.get("SIMUSCENE_FDP_PYTHON", sys.executable)


def add_repo_to_syspath() -> None:
    p = str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)
