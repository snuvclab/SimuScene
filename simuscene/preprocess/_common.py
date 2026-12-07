"""Shared helpers for preprocessing steps: repo/checkpoint paths and scene distribution."""
from pathlib import Path

from simuscene.common.scene_distributor import get_scene_dirs  # noqa: F401
from simuscene.sam3d.paths import REPO_ROOT, THIRD_PARTY, ckpt_path, ckpt_root  # noqa: F401

PREPROCESS_DIR = Path(__file__).resolve().parent

