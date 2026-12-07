"""
Collect meshes for physics simulation (VLM filtered version).

This script:
1. Loads meshes from VLM-filtered paths
2. Copies valid meshes from:
    - gemini_empty_img/0_sam3d_raw_edepth_vlm_filtered/{id}/ or the zoom2 variant
    - meshes/0/sam3d_prefiltered_sq_vlm_filtered_raw/{id}/ or the zoom2 variant
3. For empty/adjusted meshes: subtracts union of raw mesh masks from empty mask
4. Outputs to stage2_input/meshes/ starting from index 0
5. Works even if filter_ids.txt doesn't exist (copies all meshes)

Usage:
    python -m simuscene.preprocess.s21_collect_meshes --scene_dir /path/to/scenes --n_gpu 4 --cur_idx 0
"""

import argparse
import json
import shutil
import cv2
import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm

from simuscene.preprocess._common import get_scene_dirs


def load_filter_ids(filter_ids_path: Path) -> set:
    """Load filter IDs from text file. Returns empty set if file doesn't exist."""
    if not filter_ids_path.exists():
        return set()

    filter_ids = set()
    with open(filter_ids_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    filter_ids.add(int(line))
                except ValueError:
                    pass
    return filter_ids


def load_vlm_filter_debug(vlm_debug_path: Path) -> dict:
    """
    Load VLM filter debug info from JSON file.

    Expected format:
    {
        "valid_ids": [0, 1, 2, ...],
        "invalid_ids": [3, 4, ...],
        ...
    }

    Returns dict with valid/invalid info, or None if file doesn't exist.
    """
    if not vlm_debug_path.exists():
        return None

    with open(vlm_debug_path, 'r') as f:
        debug_info = json.load(f)

    return debug_info


def get_valid_mesh_ids_from_vlm_debug(vlm_debug: dict) -> set:
    """
    Extract valid mesh IDs from VLM filter debug info.

    Expected format:
    {
        "keep": [{"id": 1, "reason": "..."}, ...],
        "filter": [{"id": 2, "reason": "..."}, ...],
        "reasoning": "..."
    }

    Returns set of valid (keep) IDs.
    """
    if vlm_debug is None:
        return None

    # Primary format: "keep" is a list of dicts with "id" key
    if 'keep' in vlm_debug:
        keep_list = vlm_debug['keep']
        if isinstance(keep_list, list):
            if len(keep_list) > 0 and isinstance(keep_list[0], dict):
                # List of dicts with "id" key
                return set(item['id'] for item in keep_list if 'id' in item)
            else:
                # Simple list of IDs
                return set(keep_list)

    # Fallback: try other key names for valid IDs
    valid_keys = ['valid_ids', 'keep_ids', 'valid']
    for key in valid_keys:
        if key in vlm_debug:
            ids = vlm_debug[key]
            if isinstance(ids, list):
                if len(ids) > 0 and isinstance(ids[0], dict):
                    return set(item['id'] for item in ids if 'id' in item)
                else:
                    return set(ids)

    # If no valid_ids found, try to get filter IDs and invert
    if 'filter' in vlm_debug and 'all_ids' in vlm_debug:
        filter_list = vlm_debug['filter']
        if isinstance(filter_list, list) and len(filter_list) > 0 and isinstance(filter_list[0], dict):
            filter_ids = set(item['id'] for item in filter_list if 'id' in item)
        else:
            filter_ids = set(filter_list)
        all_ids = set(vlm_debug['all_ids'])
        return all_ids - filter_ids

    return None


def load_valid_mask_ids(mask_path: Path) -> list:
    """Load mask.torch and return list of valid mask IDs."""
    if not mask_path.exists():
        return []

    mask_data = torch.load(mask_path, weights_only=False, map_location='cpu')

    # Get IDs from raw_masks or instance_masks
    if 'raw_masks' in mask_data and mask_data['raw_masks'] is not None:
        return sorted(list(mask_data['raw_masks'].keys()))
    elif 'instance_masks' in mask_data:
        instance_masks = mask_data['instance_masks']
        if len(instance_masks.shape) == 3:
            instance_masks = instance_masks[0]  # Remove batch dim if present
        unique_ids = instance_masks.reshape(-1).unique().tolist()
        return sorted([i for i in unique_ids if i != 0])

    return []


def load_mask_from_torch(mask_path: Path, mask_id: int) -> np.ndarray:
    """
    Load a specific mask from mask.torch file.

    Args:
        mask_path: Path to mask.torch file
        mask_id: The mask ID to load

    Returns:
        Boolean mask (H, W) or None if not found
    """
    if not mask_path.exists():
        return None

    mask_data = torch.load(mask_path, weights_only=False, map_location='cpu')

    # Try raw_masks first
    if 'raw_masks' in mask_data and mask_data['raw_masks'] is not None:
        if mask_id in mask_data['raw_masks']:
            mask = mask_data['raw_masks'][mask_id]
            if isinstance(mask, torch.Tensor):
                mask = mask.numpy()
            return mask.astype(bool)

    # Fall back to instance_masks
    if 'instance_masks' in mask_data:
        instance_masks = mask_data['instance_masks']
        if len(instance_masks.shape) == 3:
            instance_masks = instance_masks[0]
        if isinstance(instance_masks, torch.Tensor):
            instance_masks = instance_masks.numpy()
        mask = (instance_masks == mask_id)
        return mask.astype(bool)

    return None


def load_raw_mask(mask_path: Path) -> np.ndarray:
    """
    Load raw_mask.jpg and convert to binary mask.
    Returns boolean mask (H, W).
    """
    if not mask_path.exists():
        return None

    img = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None

    # Convert to binary: divide by 255, threshold at 0.5
    mask = (img / 255.0) > 0.5
    return mask.astype(bool)


def resolve_first_existing_dir(base_dir: Path, candidates: list[str]) -> Path:
    """Return the first existing child directory matching one of the candidates."""
    for name in candidates:
        candidate = base_dir / name
        if candidate.exists():
            return candidate
    return base_dir / candidates[0]


def create_union_mask(raw_mesh_dir: Path, valid_mesh_ids: list, target_shape: tuple = None) -> np.ndarray:
    """
    Create union of all raw masks from valid mesh IDs.

    Args:
        raw_mesh_dir: Path to raw mesh directory
        valid_mesh_ids: List of valid mesh IDs (not filtered)
        target_shape: Optional (H, W) to resize masks to

    Returns:
        Union mask as boolean array
    """
    union_mask = None

    for mesh_id in valid_mesh_ids:
        mask_path = raw_mesh_dir / str(mesh_id) / 'raw_mask.jpg'
        mask = load_raw_mask(mask_path)

        if mask is None:
            continue

        # Resize if needed
        if target_shape is not None and mask.shape != target_shape:
            mask = cv2.resize(mask.astype(np.uint8), (target_shape[1], target_shape[0]),
                            interpolation=cv2.INTER_NEAREST).astype(bool)

        if union_mask is None:
            union_mask = mask.copy()
        else:
            # Resize union_mask if shapes don't match
            if union_mask.shape != mask.shape:
                union_mask = cv2.resize(union_mask.astype(np.uint8), (mask.shape[1], mask.shape[0]),
                                       interpolation=cv2.INTER_NEAREST).astype(bool)
            union_mask = union_mask | mask

    return union_mask


def dilate_mask(mask: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Dilate mask by given kernel size."""
    if mask is None:
        return None

    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    dilated = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1)
    return dilated.astype(bool)


def copy_mesh_folder(src_dir: Path, dst_dir: Path) -> bool:
    """Copy mesh folder from src to dst."""
    if not src_dir.exists():
        return False

    dst_dir.mkdir(parents=True, exist_ok=True)

    # Copy all files in the source directory
    for item in src_dir.iterdir():
        if item.is_file():
            shutil.copy2(item, dst_dir / item.name)
        elif item.is_dir():
            shutil.copytree(item, dst_dir / item.name, dirs_exist_ok=True)

    return True


def process_adjusted_mesh(src_mesh_dir: Path, dst_mesh_dir: Path,
                         union_mask: np.ndarray, original_input_path: Path,
                         dilation_kernel: int = 5) -> bool:
    """
    Process and copy adjusted mesh with mask subtraction.

    1. Copy all files from src to dst
    2. Copy raw_mask.jpg as original_raw_mask.jpg
    3. Subtract dilated union_mask from the empty mask
    4. Save new raw_mask.jpg
    5. Create input_masked.png using new mask and original input

    Args:
        src_mesh_dir: Source mesh directory (adjusted/empty)
        dst_mesh_dir: Destination mesh directory
        union_mask: Union of all raw mesh masks (will be subtracted)
        original_input_path: Path to original input image (data_dir/images/0/input.png)
        dilation_kernel: Kernel size for mask dilation

    Returns:
        True if successful
    """
    if not src_mesh_dir.exists():
        return False

    dst_mesh_dir.mkdir(parents=True, exist_ok=True)

    # Copy all files first (skip raw_mask.jpg and input_masked.png as we'll create new ones)
    for item in src_mesh_dir.iterdir():
        if item.is_file():
            if item.name == 'raw_mask.jpg':
                # Copy as original_raw_mask.jpg
                shutil.copy2(item, dst_mesh_dir / 'original_raw_mask.jpg')
            elif item.name == 'input_masked.png':
                continue  # Skip, we'll create new one
            else:
                shutil.copy2(item, dst_mesh_dir / item.name)
        elif item.is_dir():
            shutil.copytree(item, dst_mesh_dir / item.name, dirs_exist_ok=True)

    # Load the empty mesh's raw_mask from the source directory
    empty_mask_path = src_mesh_dir / 'raw_mask.jpg'
    empty_mask = load_raw_mask(empty_mask_path)

    if empty_mask is None:
        print(f"[WARN] No raw_mask.jpg found in {src_mesh_dir}")
        return True  # Still consider successful since files were copied

    # Get the target shape from empty_mask
    target_shape = empty_mask.shape

    # Process union_mask if available
    if union_mask is not None:
        # Resize union_mask to match empty_mask resolution
        if union_mask.shape != target_shape:
            union_mask_resized = cv2.resize(union_mask.astype(np.uint8),
                                           (target_shape[1], target_shape[0]),
                                           interpolation=cv2.INTER_NEAREST).astype(bool)
        else:
            union_mask_resized = union_mask

        # Dilate the union mask
        union_mask_dilated = dilate_mask(union_mask_resized, kernel_size=dilation_kernel)

        # Subtract union mask from empty mask
        new_mask = empty_mask & (~union_mask_dilated)
    else:
        new_mask = empty_mask

    # Save new raw_mask.jpg
    new_mask_path = dst_mesh_dir / 'raw_mask.jpg'
    cv2.imwrite(str(new_mask_path), (new_mask.astype(np.uint8) * 255))

    # Create input_masked.png using new mask and original input
    if original_input_path.exists():
        original_input = cv2.imread(str(original_input_path))
        if original_input is not None:
            input_h, input_w = original_input.shape[:2]

            # Resize new_mask to match input resolution if needed
            if new_mask.shape != (input_h, input_w):
                mask_for_input = cv2.resize(new_mask.astype(np.uint8), (input_w, input_h),
                                           interpolation=cv2.INTER_NEAREST).astype(bool)
            else:
                mask_for_input = new_mask

            # Create RGBA masked image
            masked_img = original_input * mask_for_input[..., None]
            masked_img_rgba = np.concatenate([masked_img, (mask_for_input[..., None] * 255).astype(np.uint8)], axis=-1)

            # Save input_masked.png
            cv2.imwrite(str(dst_mesh_dir / 'input_masked.png'), masked_img_rgba)

    return True


def process_scene(data_dir: Path, force_rerun: bool = False, output_tag='stage2_input') -> dict:
    """
    Process a single scene directory with VLM-filtered paths.

    Args:
        data_dir: Path to scene directory (e.g., .../<scene>/)
        force_rerun: Whether to overwrite existing outputs

    Returns:
        dict with processing results
    """
    result = {
        'scene': data_dir.name,
        'success': False,
        'n_meshes_copied': 0,
        'error': None
    }

    # Define paths - VLM filtered versions
    gemini_empty_dir = data_dir / 'gemini_empty_img'
    adjusted_mesh_dir = resolve_first_existing_dir(
        gemini_empty_dir,
        [
            '0_sam3d_raw_edepth_vlm_filtered',
            '0_sam3d_raw_zoom2_edepth_vlm_filtered',
        ],
    )
    mask_dir = gemini_empty_dir / '0_mask'
    # VLM filter debug path - required for determining valid meshes
    vlm_filter_debug_path = gemini_empty_dir / '0_mask_vlm_filtered' / 'vlm_request' / 'vlm_filter_debug.json'
    # VLM filtered raw mesh directory
    raw_mesh_dir = resolve_first_existing_dir(
        data_dir / 'meshes' / '0',
        [
            'sam3d_prefiltered_sq_vlm_filtered_raw',
            'sam3d_prefiltered_sq_vlm_filtered_raw_zoom2',
            'sam3d_sq_vlm_filtered_raw',
            'sam3d_sq_vlm_filtered_raw_zoom2',
        ],
    )
    output_dir = data_dir / output_tag / 'meshes'
    original_input_path = data_dir / 'images' / '0' / 'input.png'

    # Load VLM filter debug info (OK if file doesn't exist — will use all meshes)
    vlm_debug = load_vlm_filter_debug(vlm_filter_debug_path)
    vlm_valid_ids = get_valid_mesh_ids_from_vlm_debug(vlm_debug)
    if vlm_valid_ids is not None:
        print(f"[INFO] {data_dir.name}: VLM valid mesh IDs: {sorted(vlm_valid_ids)}")
    else:
        print(f"[WARN] {data_dir.name}: Could not determine valid IDs from VLM debug, will use all meshes")

    # Check if already processed
    if output_dir.exists() and not force_rerun:
        # Check if there are any meshes
        existing_meshes = [d for d in output_dir.iterdir() if d.is_dir()]
        if existing_meshes:
            print(f"[SKIP] {data_dir.name}: Output already exists with {len(existing_meshes)} meshes")
            result['success'] = True
            result['n_meshes_copied'] = len(existing_meshes)
            return result

    # Check if raw_mesh_dir exists
    if not raw_mesh_dir.exists():
        print(f"[SKIP] {data_dir.name}: VLM filtered mesh dir not found: {raw_mesh_dir}")
        result['success'] = True
        return result

    # Load filter IDs - OK if they don't exist (will be empty set)
    raw_filter_ids_path = raw_mesh_dir / 'filter_ids.txt'
    adjusted_filter_ids_path = adjusted_mesh_dir / 'filter_ids.txt'

    raw_filter_ids = load_filter_ids(raw_filter_ids_path)
    if raw_filter_ids_path.exists():
        print(f"[INFO] {data_dir.name}: Loaded {len(raw_filter_ids)} raw filter IDs: {sorted(raw_filter_ids)}")
    else:
        print(f"[INFO] {data_dir.name}: No filter_ids.txt in raw mesh dir, using all meshes")

    adjusted_filter_ids = load_filter_ids(adjusted_filter_ids_path)
    if adjusted_filter_ids_path.exists():
        print(f"[INFO] {data_dir.name}: Loaded {len(adjusted_filter_ids)} adjusted filter IDs: {sorted(adjusted_filter_ids)}")
    else:
        print(f"[INFO] {data_dir.name}: No filter_ids.txt in adjusted mesh dir, using all meshes")

    # Load valid mask IDs from mask.torch
    mask_path = mask_dir / 'mask.torch'
    all_mask_ids = load_valid_mask_ids(mask_path)
    print(f"[INFO] {data_dir.name}: Found {len(all_mask_ids)} mask IDs: {all_mask_ids}")

    # Clear output directory if force_rerun
    if output_dir.exists() and force_rerun:
        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    # First, collect valid raw mesh IDs (for union mask computation)
    # For raw meshes: only use filter_ids.txt (no VLM filtering)
    raw_mesh_valid_ids = []
    if raw_mesh_dir.exists():
        for d in raw_mesh_dir.iterdir():
            if d.is_dir() and d.name.isdigit():
                mesh_id = int(d.name)
                # Only filter by filter_ids.txt (if exists)
                if mesh_id in raw_filter_ids:
                    print(f"[SKIP] {data_dir.name}: Raw mesh ID {mesh_id} in filter_ids.txt")
                    continue
                # Also check if it has sam3d.glb
                if (d / 'sam3d.glb').exists():
                    raw_mesh_valid_ids.append(mesh_id)
    raw_mesh_valid_ids = sorted(raw_mesh_valid_ids)
    print(f"[INFO] {data_dir.name}: Valid raw mesh IDs for union: {raw_mesh_valid_ids}")

    # Create union mask from all valid raw meshes
    # Use a reference mask to determine target shape
    reference_mask_shape = None
    if adjusted_mesh_dir.exists():
        for d in adjusted_mesh_dir.iterdir():
            if d.is_dir() and d.name.isdigit():
                ref_mask_path = d / 'raw_mask.jpg'
                if ref_mask_path.exists():
                    ref_mask = load_raw_mask(ref_mask_path)
                    if ref_mask is not None:
                        reference_mask_shape = ref_mask.shape
                        print(f"[INFO] {data_dir.name}: Reference mask shape: {reference_mask_shape}")
                        break

    union_mask = create_union_mask(raw_mesh_dir, raw_mesh_valid_ids, target_shape=reference_mask_shape)
    if union_mask is not None:
        print(f"[INFO] {data_dir.name}: Created union mask with shape {union_mask.shape}")
    else:
        print(f"[WARN] {data_dir.name}: No union mask created (no valid raw masks found)")

    output_idx = 0
    copied_meshes = []

    # Part 1: Copy meshes from adjusted_mesh_dir (gemini_empty based)
    # Only copy IDs that pass VLM filter and are NOT in adjusted_filter_ids
    # Also apply mask subtraction
    if adjusted_mesh_dir.exists():
        adjusted_mesh_ids = []
        for d in adjusted_mesh_dir.iterdir():
            if d.is_dir() and d.name.isdigit():
                adjusted_mesh_ids.append(int(d.name))
        adjusted_mesh_ids = sorted(adjusted_mesh_ids)

        for mesh_id in adjusted_mesh_ids:
            # Primary filter: VLM valid IDs (if available)
            if vlm_valid_ids is not None:
                if mesh_id not in vlm_valid_ids:
                    print(f"[SKIP] {data_dir.name}: Adjusted mesh ID {mesh_id} not in VLM valid IDs")
                    continue
            # Secondary filter: filter_ids.txt
            if mesh_id in adjusted_filter_ids:
                print(f"[SKIP] {data_dir.name}: Skipping filtered ID {mesh_id} from adjusted meshes")
                continue

            src_mesh_dir = adjusted_mesh_dir / str(mesh_id)
            dst_mesh_dir = output_dir / str(output_idx)

            # Use special processing for adjusted meshes (mask subtraction)
            if process_adjusted_mesh(src_mesh_dir, dst_mesh_dir, union_mask, original_input_path):
                print(f"[COPY] {data_dir.name}: {src_mesh_dir.name} -> {output_idx} (from adjusted, with mask subtraction)")
                copied_meshes.append({
                    'output_idx': output_idx,
                    'source': 'adjusted',
                    'original_id': mesh_id
                })
                output_idx += 1

    # Part 2: Copy meshes from raw_mesh_dir (VLM filtered SAM3D output)
    # Only copy IDs that are NOT in raw_filter_ids, starting from smallest index
    if raw_mesh_dir.exists():
        for mesh_id in raw_mesh_valid_ids:  # Already filtered and sorted
            src_mesh_dir = raw_mesh_dir / str(mesh_id)
            dst_mesh_dir = output_dir / str(output_idx)

            if copy_mesh_folder(src_mesh_dir, dst_mesh_dir):
                print(f"[COPY] {data_dir.name}: {src_mesh_dir.name} -> {output_idx} (from raw/vlm_filtered)")
                copied_meshes.append({
                    'output_idx': output_idx,
                    'source': 'raw_vlm_filtered',
                    'original_id': mesh_id
                })
                output_idx += 1

    # Save mapping info
    if copied_meshes:
        mapping_path = output_dir / 'mesh_mapping.json'
        with open(mapping_path, 'w') as f:
            json.dump({
                'vlm_valid_ids': sorted(list(vlm_valid_ids)) if vlm_valid_ids else None,
                'adjusted_filter_ids': sorted(list(adjusted_filter_ids)),
                'raw_filter_ids': sorted(list(raw_filter_ids)),
                'meshes': copied_meshes
            }, f, indent=2)

    result['success'] = True
    result['n_meshes_copied'] = len(copied_meshes)
    print(f"[DONE] {data_dir.name}: Copied {len(copied_meshes)} meshes to {output_dir}")

    return result


def main():
    parser = argparse.ArgumentParser(description='Collect meshes for physics simulation (VLM filtered version)')
    parser.add_argument('--scene_dir', type=Path, required=True,
                        help='Path to the scene directory containing all scenes (e.g., /path/to/scenes)')
    parser.add_argument('--n_gpu', type=int, default=1,
                        help='Number of parallel processes')
    parser.add_argument('--cur_idx', type=int, default=0,
                        help='Current process index (0-indexed)')
    parser.add_argument('--force_rerun', action='store_true',
                        help='Force rerun even if output exists')
    parser.add_argument('--output_tag', type=str, default='stage2_input',
                        help='Output tag for the output directory (default: stage2_input)')
    args = parser.parse_args()

    scene_dir = args.scene_dir

    # Use scene_distributor for consistent scene assignment
    scene_dirs = get_scene_dirs(scene_dir, args.n_gpu, args.cur_idx)
    assert len(scene_dirs) > 0, f"No scenes found to process in {scene_dir}"

    # Process each scene
    results = []
    for data_dir in tqdm(scene_dirs, desc="Processing scenes"):
        try:
            result = process_scene(data_dir, force_rerun=args.force_rerun, output_tag=args.output_tag)
            results.append(result)
        except Exception as e:
            import traceback
            print(f"[ERROR] {data_dir.name}: {e}")
            traceback.print_exc()
            results.append({
                'scene': data_dir.name,
                'success': False,
                'n_meshes_copied': 0,
                'error': str(e)
            })

    # Summary
    successful = sum(1 for r in results if r['success'])
    total_meshes = sum(r['n_meshes_copied'] for r in results)
    print(f"\n=== Summary ===")
    print(f"Processed: {len(results)} scenes")
    print(f"Successful: {successful}")
    print(f"Total meshes copied: {total_meshes}")

    failed = [r for r in results if not r['success']]
    if failed:
        print(f"\nFailed scenes:")
        for r in failed:
            print(f"  - {r['scene']}: {r['error']}")


if __name__ == '__main__':
    main()
