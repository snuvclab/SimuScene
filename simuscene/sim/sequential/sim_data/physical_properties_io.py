"""Helpers for carrying `physical_properties.json` alongside per-object
`optimized_mesh.glb` writes (VLM physics propagation to `final/{id}/`).

One-liner semantics:
  copy_physical_properties_sibling(src_dir, dst_dir)
    - If `src_dir/physical_properties.json` exists, copy it next to `dst_dir`.
    - Silent if source missing (expected when the VLM
      physical-properties step was not run).
    - Exceptions during copy are logged but not raised.

"""

from pathlib import Path
import shutil


def copy_physical_properties_sibling(src_dir: Path, dst_dir: Path) -> bool:
    """Copy physical_properties.json next to optimized_mesh.glb, if source has one.

    Returns True iff the copy actually happened.
    """
    try:
        src = Path(src_dir) / "physical_properties.json"
        if not src.is_file():
            return False
        dst = Path(dst_dir) / "physical_properties.json"
        Path(dst_dir).mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(src), str(dst))
        return True
    except Exception as e:
        print(f"  [vlm_phys] WARN: failed to copy physical_properties.json "
              f"{src_dir} → {dst_dir}: {e}")
        return False
