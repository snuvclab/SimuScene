"""Scene discovery + deterministic GPU split used by every stage-2 script.

A scene directory is any sub-directory of the run root that contains an
``images/`` sub-directory. Scenes are sorted by name and split by stride:
worker ``cur_idx`` of ``n_gpu`` processes ``scenes[cur_idx::n_gpu]``.
"""
from pathlib import Path
from typing import List


def discover_scenes(parent_dir: Path) -> List[Path]:
    parent_dir = Path(parent_dir)
    if not parent_dir.exists():
        raise FileNotFoundError(f"Parent directory not found: {parent_dir}")
    return [d for d in sorted(parent_dir.iterdir()) if d.is_dir() and (d / "images").is_dir()]


def get_scene_dirs(parent_dir: Path, n_gpu: int = 1, cur_idx: int = 0,
                   verbose: bool = True, strategy: str = "stride") -> List[Path]:
    """Return the scene dirs assigned to worker ``cur_idx`` (stride split)."""
    if cur_idx < 0 or cur_idx >= n_gpu:
        raise ValueError(f"cur_idx={cur_idx} out of range for n_gpu={n_gpu}")
    all_scenes = discover_scenes(parent_dir)
    assigned = all_scenes[cur_idx::n_gpu]
    if verbose:
        print(f"Scene distribution [stride]: {len(assigned)}/{len(all_scenes)} scenes (GPU {cur_idx}/{n_gpu})")
        for s in assigned:
            print(f"  - {s.name}")
    return assigned


def add_distribution_args(parser, prefix: str = "") -> None:
    """Add --n_gpu/--n-gpu and --cur_idx/--cur-idx to an argparse parser."""
    if prefix:
        prefix = prefix + "_"
    parser.add_argument(f'--{prefix}n_gpu', f'--{prefix}n-gpu', type=int, default=1,
                        help='Total number of GPU workers')
    parser.add_argument(f'--{prefix}cur_idx', f'--{prefix}cur-idx', type=int, default=0,
                        help='Current GPU index (0-based)')


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("parent_dir", type=Path)
    add_distribution_args(ap)
    a = ap.parse_args()
    for s in get_scene_dirs(a.parent_dir, a.n_gpu, a.cur_idx, verbose=False):
        print(s)
