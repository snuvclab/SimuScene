"""
Initialize scenes from a directory of images + MoGe depth estimation.

For each image file in INPUT_DIR:
- Creates {output_dir}/{image_stem}/images/0/input.png
- Runs MoGe depth estimation -> {output_dir}/{image_stem}/depths/0/depth.npz

Alternatively (--scene_dir), run MoGe on existing scenes <scene_dir>/<scene>/images/0/input.png.

Usage (env simuscene-depth):
    python -m simuscene.preprocess.s10_moge_depth --input_dir /path/to/images --output_dir /path/to/output
    python -m simuscene.preprocess.s10_moge_depth --scene_dir /path/to/scenes [--force_rerun]
"""

import argparse
from pathlib import Path
from typing import List

import cv2
import numpy as np
import torch
from tqdm import tqdm

from simuscene.preprocess._common import ckpt_path, get_scene_dirs


def load_moge_model(device: torch.device):
    """Load MoGe depth estimation model."""
    from moge.model.v2 import MoGeModel

    moge_ckpt = ckpt_path("moge-2-vitl-normal", "model.pt")
    print(f"Loading MoGe model from {moge_ckpt}...")
    model = MoGeModel.from_pretrained(moge_ckpt).to(device)
    print("MoGe model loaded.")
    return model


def run_moge_depth(
    moge_model,
    image_path: Path,
    output_dir: Path,
    device: torch.device,
    force_rerun: bool = False,
) -> bool:
    """Run MoGe depth estimation on an image.

    Args:
        moge_model: Loaded MoGe model
        image_path: Path to input image
        output_dir: Directory to save depth output
        device: torch device

    Returns:
        True if successful, False otherwise
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    depth_npz_path = output_dir / "depth.npz"

    if depth_npz_path.exists() and not force_rerun:
        print(f"    Depth already exists: {depth_npz_path}")
        return True

    try:
        img = cv2.imread(str(image_path))
        if img is None:
            print(f"[ERROR] Cannot read image: {image_path}")
            return False

        input_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        input_image = torch.tensor(
            input_image / 255, dtype=torch.float32, device=device
        ).permute(2, 0, 1)

        with torch.no_grad():
            output = moge_model.infer(input_image)

        for k in output.keys():
            if isinstance(output[k], torch.Tensor):
                output[k] = output[k].cpu().numpy()

        np.savez(depth_npz_path, **output)

        # Save visualization
        depth_map = output["depth"].copy()
        depth_map[depth_map < 0] = 0
        depth_map[depth_map > 15] = 0
        if depth_map.max() > 0:
            depth_viz = (depth_map / depth_map.max() * 255).astype(np.uint8)
        else:
            depth_viz = np.zeros_like(depth_map, dtype=np.uint8)
        cv2.imwrite(str(output_dir / "depth.jpg"), depth_viz)

        print(f"    Saved depth to {depth_npz_path}")
        return True

    except Exception as e:
        print(f"[ERROR] MoGe failed for {image_path}: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Initialize scenes from images + MoGe depth"
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        default=None,
        help="Directory containing input images (*.jpg, *.png, *.jpeg)",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Output directory (each image becomes a scene subdirectory)",
    )
    parser.add_argument(
        "--max_images",
        type=int,
        default=-1,
        help="Maximum number of images to process (-1 for all)",
    )
    parser.add_argument(
        "--n_gpu", type=int, default=1, help="Number of GPUs for parallel processing"
    )
    parser.add_argument(
        "--cur_idx", type=int, default=0, help="Current GPU index"
    )
    parser.add_argument(
        "--force_rerun",
        action="store_true",
        help="Force rerun even if output exists",
    )
    parser.add_argument(
        "--scene_dir",
        type=Path,
        default=None,
        help="Existing scenes root: run MoGe on <scene>/images/0/input.png (instead of --input_dir)",
    )
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.scene_dir is not None:
        scenes = get_scene_dirs(args.scene_dir, args.n_gpu, args.cur_idx)
        moge_model = load_moge_model(device)
        for scene in tqdm(scenes, desc="MoGe depth"):
            inp = scene / "images" / "0" / "input.png"
            if inp.exists():
                run_moge_depth(moge_model, inp, scene / "depths" / "0", device, args.force_rerun)
        return
    assert args.input_dir is not None and args.output_dir is not None, "--input_dir/--output_dir or --scene_dir"

    # Collect all images
    image_files: List[Path] = sorted(
        list(args.input_dir.glob("*.jpg"))
        + list(args.input_dir.glob("*.png"))
        + list(args.input_dir.glob("*.jpeg"))
    )
    print(f"Found {len(image_files)} images in {args.input_dir}")

    if len(image_files) == 0:
        print("[ERROR] No image files found!")
        return

    # Limit count
    if args.max_images > 0:
        image_files = image_files[: args.max_images]

    # Split across GPUs using scene_distributor pattern
    if args.n_gpu > 1:
        image_files = image_files[args.cur_idx :: args.n_gpu]
    assert len(image_files) > 0, f"No images found to process in {args.input_dir}"

    print(f"Processing {len(image_files)} images (GPU {args.cur_idx}/{args.n_gpu})")

    # Load MoGe model
    moge_model = load_moge_model(device)

    success_count = 0
    fail_count = 0

    for img_path in tqdm(image_files, desc="Processing images"):
        scene_name = img_path.stem
        scene_dir = args.output_dir / scene_name
        image_dir = scene_dir / "images" / "0"
        depth_dir = scene_dir / "depths" / "0"
        input_path = image_dir / "input.png"

        # Skip if already processed
        if (
            not args.force_rerun
            and input_path.exists()
            and (depth_dir / "depth.npz").exists()
        ):
            print(f"  {scene_name}: already processed, skipping")
            success_count += 1
            continue

        print(f"  {scene_name}: processing...")

        # Copy image as input.png
        image_dir.mkdir(parents=True, exist_ok=True)
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"  [ERROR] Cannot read: {img_path}")
            fail_count += 1
            continue
        cv2.imwrite(str(input_path), img)

        # Run MoGe depth
        ok = run_moge_depth(moge_model, input_path, depth_dir, device, args.force_rerun)
        if ok:
            success_count += 1
        else:
            fail_count += 1

    print(f"\nDone: {success_count} success, {fail_count} failed")


if __name__ == "__main__":
    main()
