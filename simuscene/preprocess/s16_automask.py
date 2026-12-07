"""
Automated mask sampling pipeline.
Leverage RAM with SAM3 for segmentation.
"""

import json
import os
import sys
import copy
from pathlib import Path
from typing import Dict, List, Tuple

import hydra
from omegaconf import DictConfig

import torch
import cv2
import shutil
import numpy as np
from PIL import Image
from pycg import image
from tqdm import tqdm
from ram import inference_ram

# SAM3 imports
import sam3
from sam3 import build_sam3_image_model
from sam3.train.data.collator import collate_fn_api as collate
from sam3.model.utils.misc import copy_data_to_device
from sam3.train.data.sam3_image_dataset import InferenceMetadata, FindQueryLoaded, Image as SAMImage, Datapoint
from sam3.train.transforms.basic_for_api import ComposeAPI, RandomResizeAPI, ToTensorAPI, NormalizeAPI
from sam3.eval.postprocessors import PostProcessImage



from simuscene.preprocess._common import ckpt_path, get_scene_dirs

RAM_CKPT_PATH = str(ckpt_path("recognize-anything-plus-model", "ram_plus_swin_large_14m.pth"))
SAM3_CKPT_PATH = str(ckpt_path("sam3", "sam3.pt"))

ENCODE_VAE = True


# SAM3 helper functions
GLOBAL_COUNTER = 1
MIN_AREA_THRS = 100

def create_empty_datapoint():
    """A datapoint is a single image on which we can apply several queries at once."""
    return Datapoint(find_queries=[], images=[])

def set_image(datapoint, pil_image):
    """Add the image to be processed to the datapoint."""
    w, h = pil_image.size
    datapoint.images = [SAMImage(data=pil_image, objects=[], size=[h, w])]

def add_text_prompt(datapoint, text_query):
    """Add a text query to the datapoint."""
    global GLOBAL_COUNTER
    assert len(datapoint.images) == 1, "please set the image first"

    w, h = datapoint.images[0].size
    datapoint.find_queries.append(
        FindQueryLoaded(
            query_text=text_query,
            image_id=0,
            object_ids_output=[],
            is_exhaustive=True,
            query_processing_order=0,
            inference_metadata=InferenceMetadata(
                coco_image_id=GLOBAL_COUNTER,
                original_image_id=GLOBAL_COUNTER,
                original_category_id=1,
                original_size=[w, h],
                object_id=0,
                frame_index=0,
            )
        )
    )
    GLOBAL_COUNTER += 1
    return GLOBAL_COUNTER - 1


def load_sam3_model(detection_threshold: float = 0.5):
    """Load SAM3 model with transform and postprocessor.

    Args:
        detection_threshold: Confidence threshold for filtering detections.
                            Lower values yield more masks but with more noise.
                            Default: 0.5. SAM3 eval default: 0.3.
    """
    sam3_root = os.path.dirname(sam3.__file__)
    bpe_path = f"{sam3_root}/assets/bpe_simple_vocab_16e6.txt.gz"

    model = build_sam3_image_model(
        bpe_path=bpe_path,
        checkpoint_path=SAM3_CKPT_PATH
    )

    transform = ComposeAPI(
        transforms=[
            RandomResizeAPI(sizes=1008, max_size=1008, square=True, consistent_transform=False),
            ToTensorAPI(),
            NormalizeAPI(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )

    postprocessor = PostProcessImage(
        max_dets_per_img=-1,
        iou_type="segm",
        use_original_sizes_box=True,
        use_original_sizes_mask=True,
        convert_mask_to_rle=False,
        detection_threshold=detection_threshold,
        to_cpu=False,
    )

    return model, transform, postprocessor





def load_rampp_model(image_size=384):
    from ram.models import ram_plus
    from ram import get_transform

    
    ram_trsf = get_transform(image_size=image_size)
    model = ram_plus(pretrained=RAM_CKPT_PATH, image_size=image_size, vit='swin_l')
    model.eval()

    return model, ram_trsf


def visualize_individual_masks(
    raw_masks: Dict[int, np.ndarray],
    instance_phrases: Dict[int, str],
    output_path: Path,
    target_width: int = 256,
    grid_columns: int = 10,
    validity_ratios: Dict[int, float] = None,
) -> None:
    """Visualize each mask individually and save as a grid image.

    Args:
        raw_masks: Dict mapping instance_id -> raw boolean mask (H, W)
        instance_phrases: Dict mapping instance_id -> phrase
        output_path: Path to save the output image
        target_width: Width to resize each individual mask image
        grid_columns: Number of columns in the output grid
        validity_ratios: Optional dict mapping instance_id -> validity ratio (0-1)
    """
    if len(raw_masks) == 0:
        return

    np.random.seed(42)
    individual_images = []

    for instance_id, mask in raw_masks.items():
        if isinstance(mask, torch.Tensor):
            mask_np = mask.cpu().numpy()
        else:
            mask_np = mask

        # Get original dimensions
        h, w = mask_np.shape[:2]

        # Calculate target height to maintain aspect ratio
        scale = target_width / w
        target_height = int(h * scale)

        # Colorize the mask with a random color
        color = np.random.randint(50, 255, size=3)
        colored_mask = np.zeros((h, w, 3), dtype=np.uint8)
        colored_mask[mask_np > 0] = color

        # Resize to target width
        colored_mask_resized = cv2.resize(colored_mask, (target_width, target_height), interpolation=cv2.INTER_NEAREST)

        # Add phrase text on top-left
        phrase = instance_phrases.get(instance_id, f"ID:{instance_id}")
        # Truncate phrase if too long
        max_chars = 25
        if len(phrase) > max_chars:
            phrase = phrase[:max_chars-2] + ".."

        # Append validity ratio if provided
        if validity_ratios is not None and instance_id in validity_ratios:
            ratio = validity_ratios[instance_id]
            phrase = f"{phrase} ({ratio:.2%})"

        # Scale font based on target_width (base: 256px -> 0.5 scale)
        font_scale = max(0.4, target_width / 256 * 0.5)
        thickness = max(1, int(target_width / 256))
        font = cv2.FONT_HERSHEY_SIMPLEX

        # Get text size for background rectangle
        (text_w, text_h), baseline = cv2.getTextSize(phrase, font, font_scale, thickness)

        # Draw background rectangle for text
        padding = 4
        cv2.rectangle(
            colored_mask_resized,
            (0, 0),
            (text_w + padding * 2, text_h + baseline + padding * 2),
            (0, 0, 0),
            -1
        )

        # Draw text
        cv2.putText(
            colored_mask_resized,
            phrase,
            (padding, text_h + padding),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA
        )

        individual_images.append(colored_mask_resized)

    if len(individual_images) == 0:
        return

    # Calculate grid layout
    n_images = len(individual_images)
    n_cols = min(grid_columns, n_images)
    n_rows = (n_images + n_cols - 1) // n_cols

    # Find max height among all images for consistent row heights
    max_height = max(img.shape[0] for img in individual_images)

    # Pad images to have same height
    padded_images = []
    for img in individual_images:
        h, w = img.shape[:2]
        if h < max_height:
            pad_bottom = max_height - h
            padded = cv2.copyMakeBorder(img, 0, pad_bottom, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            padded_images.append(padded)
        else:
            padded_images.append(img)

    # Create rows
    rows = []
    for row_idx in range(n_rows):
        start_idx = row_idx * n_cols
        end_idx = min(start_idx + n_cols, n_images)
        row_images = padded_images[start_idx:end_idx]

        # Pad last row if needed
        if len(row_images) < n_cols:
            blank = np.zeros((max_height, target_width, 3), dtype=np.uint8)
            row_images.extend([blank] * (n_cols - len(row_images)))

        row = np.concatenate(row_images, axis=1)
        rows.append(row)

    # Concatenate all rows
    grid = np.concatenate(rows, axis=0)

    # Save as JPEG
    cv2.imwrite(str(output_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    print(f"Saved individual mask visualization to {output_path}")


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    """Colorize a mask with unique colors for each instance."""
    unique_ids = np.unique(mask)
    colored = np.zeros((*mask.shape, 3), dtype=np.uint8)

    np.random.seed(42)
    for uid in unique_ids:
        if uid == 0:
            continue
        color = np.random.randint(50, 255, size=3)
        colored[mask == uid] = color

    return colored

def get_instance_imgs(rgb_img: np.ndarray, instance_mask: np.ndarray, instance_phrases: Dict[int, str]) -> np.ndarray:
    """Generate visualization image with instance masks and labels.

    Args:
        rgb_img: RGB image as numpy array (H, W, 3), uint8
        instance_mask: Instance segmentation mask (H, W), each pixel has instance ID
        instance_phrases: Dict mapping instance_id -> phrase

    Returns:
        Visualization image with masks overlaid
    """
    img_h, img_w = rgb_img.shape[:2]

    # Convert RGB to grayscale to avoid confusion with mask colors
    rgb_gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
    rgb_gray = cv2.cvtColor(rgb_gray, cv2.COLOR_GRAY2RGB)  # Convert back to 3-channel

    inst_np = instance_mask
    instance_img = colorize_mask(inst_np).astype(np.float64)

    # Adaptive font scaling based on image size (base: 800px -> 0.6 scale)
    base_dim = max(img_h, img_w)
    font_scale = max(0.5, base_dim / 800 * 0.6)
    font_thickness = max(1, int(base_dim / 800 * 1.5))
    bbox_thickness = max(2, int(base_dim / 800 * 3))
    padding = max(5, int(base_dim / 800 * 8))

    for instance_id, instance_phrase in instance_phrases.items():
        if instance_id <= 0:
            continue
        inst_mask = inst_np == instance_id
        if inst_mask.sum() == 0:
            continue

        h_indices = np.where(np.any(inst_mask, axis=1))[0]
        w_indices = np.where(np.any(inst_mask, axis=0))[0]
        if len(h_indices) == 0 or len(w_indices) == 0:
            continue
        h_min, h_max = h_indices[[0, -1]]
        w_min, w_max = w_indices[[0, -1]]

        # Draw bounding box
        x1, y1, x2, y2 = int(w_min), int(h_min), int(w_max), int(h_max)
        color = instance_img[inst_np == instance_id].mean(axis=0)
        bbox_color = tuple(map(int, color.tolist()))
        cv2.rectangle(instance_img.astype(np.uint8), (x1, y1), (x2, y2), bbox_color, bbox_thickness)
        instance_img = instance_img.astype(np.float64)

        # Draw object ID and description label
        label = f"{instance_id}: {instance_phrase}"
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)[0]

        # Background for text
        top = max(y1 - label_size[1] - padding, 0)
        right = min(x1 + label_size[0] + padding, instance_img.shape[1])
        left = right - (label_size[0] + padding)
        bottom = top + label_size[1] + padding
        cv2.rectangle(instance_img.astype(np.uint8), (left, top), (right, bottom), bbox_color, -1)
        instance_img = instance_img.astype(np.float64)

    # Second pass: draw text labels
    for instance_id, instance_phrase in instance_phrases.items():
        if instance_id <= 0:
            continue
        inst_mask = inst_np == instance_id
        if inst_mask.sum() == 0:
            continue

        h_indices = np.where(np.any(inst_mask, axis=1))[0]
        w_indices = np.where(np.any(inst_mask, axis=0))[0]
        if len(h_indices) == 0 or len(w_indices) == 0:
            continue
        h_min, h_max = h_indices[[0, -1]]
        w_min, w_max = w_indices[[0, -1]]
        x1, y1, x2, y2 = int(w_min), int(h_min), int(w_max), int(h_max)

        label = f"{instance_id}:{instance_phrase}"
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)[0]

        top = max(y1 - label_size[1] - padding, 0)
        right = min(x1 + label_size[0] + padding, instance_img.shape[1])
        left = right - (label_size[0] + padding)
        bottom = top + label_size[1] + padding

        cv2.putText(instance_img.astype(np.uint8), label, (left + 3, bottom - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), font_thickness)

    # Third pass: draw ID numbers in mask centers
    for instance_id, instance_phrase in instance_phrases.items():
        if instance_id <= 0:
            continue
        inst_mask = inst_np == instance_id
        if inst_mask.sum() == 0:
            continue

        h_indices = np.where(np.any(inst_mask, axis=1))[0]
        w_indices = np.where(np.any(inst_mask, axis=0))[0]
        if len(h_indices) == 0 or len(w_indices) == 0:
            continue
        h_min, h_max = h_indices[[0, -1]]
        w_min, w_max = w_indices[[0, -1]]
        x1, y1, x2, y2 = int(w_min), int(h_min), int(w_max), int(h_max)

        # Find inner center of the mask
        mask = (inst_mask > 0).astype(np.uint8)
        padded = np.pad(mask, pad_width=1, mode='constant', constant_values=0)
        dist = cv2.distanceTransform(padded, cv2.DIST_L2, 5)
        _, max_val, _, max_loc = cv2.minMaxLoc(dist)
        center_y, center_x = max_loc[1] - 1, max_loc[0] - 1

        try:
            text_img = image.text(f"({instance_id})", font_size=13)
            th, tw = text_img.shape[:2]
            instance_img = image.place_image(
                text_img,
                instance_img,
                max(center_x - tw // 2, x1),
                max(center_y - th // 2, y1),
            )
        except (IndexError, Exception):
            pass

    if instance_img.dtype == np.float64:
        instance_img = (instance_img[..., :3] * 255).astype(np.uint8)

    instance_img = cv2.resize(instance_img, (img_w, img_h))
    result = cv2.addWeighted(rgb_gray, 0.5, instance_img, 0.5, 0)
    return result

def get_mask_bbox_max_side(mask: np.ndarray) -> int:
    """Get the maximum side length of the mask's bounding box."""
    if mask.sum() == 0:
        return 0
    h_indices = np.where(np.any(mask > 0, axis=1))[0]
    w_indices = np.where(np.any(mask > 0, axis=0))[0]
    if len(h_indices) == 0 or len(w_indices) == 0:
        return 0
    h = h_indices[-1] - h_indices[0] + 1
    w = w_indices[-1] - w_indices[0] + 1
    return max(h, w)


def _run_sam3_core(
    sam3_model,
    sam3_transform,
    sam3_postprocessor,
    pil_image: Image.Image,
    phrase: str,
) -> List[Tuple[np.ndarray, float]]:
    """Core SAM3 inference at a single scale."""
    global GLOBAL_COUNTER

    datapoint = create_empty_datapoint()
    set_image(datapoint, pil_image)
    query_id = add_text_prompt(datapoint, phrase)

    datapoint = sam3_transform(datapoint)
    batch = collate([datapoint], dict_key="dummy")["dummy"]
    batch = copy_data_to_device(batch, torch.device("cuda"), non_blocking=True)

    with torch.no_grad():
        output = sam3_model(batch)

    processed_results = sam3_postprocessor.process_results(output, batch.find_metadatas)

    h, w = pil_image.size[1], pil_image.size[0]
    results = []

    if query_id in processed_results:
        result = processed_results[query_id]
        if 'masks' in result and len(result['masks']) > 0:
            masks = result['masks']
            scores = result['scores'] if 'scores' in result else [1.0] * len(masks)

            for mask, score in zip(masks, scores):
                if isinstance(mask, torch.Tensor):
                    mask_np = mask.cpu().numpy().squeeze()
                else:
                    mask_np = np.array(mask).squeeze()

                if mask_np.shape != (h, w):
                    mask_np = cv2.resize(mask_np.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)

                mask_binary = (mask_np > 0.5).astype(np.uint8)
                results.append((mask_binary, float(score) if isinstance(score, (int, float)) else score.item()))

    return results


def merge_multiscale_results(
    results_list: List[List[Tuple[np.ndarray, float]]],
    iou_threshold: float = 0.5,
) -> List[Tuple[np.ndarray, float]]:
    """Merge results from multiple scales, preferring higher confidence for overlapping masks."""
    all_results = []
    for scale_idx, results in enumerate(results_list):
        for mask, score in results:
            all_results.append((mask, score, scale_idx))

    if len(all_results) == 0:
        return []

    # Sort by score descending - higher confidence masks are processed first
    all_results.sort(key=lambda x: x[1], reverse=True)

    kept = []
    kept_masks = []

    for mask, score, scale_idx in all_results:
        is_duplicate = False
        for kept_mask in kept_masks:
            iou = compute_mask_iou(mask, kept_mask)
            if iou >= iou_threshold:
                is_duplicate = True
                break

        if not is_duplicate:
            kept.append((mask, score))
            kept_masks.append(mask)

    return kept


def run_sam3_inference_single_query(
    sam3_model,
    sam3_transform,
    sam3_postprocessor,
    pil_image: Image.Image,
    phrase: str,
    multiscale: bool = True,
    downscale_size: int = 1024,
    large_mask_threshold: int = 800,
    large_mask_min_confidence: float = 0.6,
) -> List[Tuple[np.ndarray, float]]:
    """Run SAM3 inference with optional multi-scale fusion for better accuracy.

    Args:
        sam3_model, sam3_transform, sam3_postprocessor: SAM3 components
        pil_image: Input image
        phrase: Text prompt
        multiscale: If True, run at both original and downscaled resolution
        downscale_size: Target max side for downscaled inference
        large_mask_threshold: Bbox size threshold to consider a mask "large"
        large_mask_min_confidence: Minimum confidence for large masks from original scale

    Returns:
        List of (mask, score) tuples for each detected instance
    """
    w, h = pil_image.size
    orig_size = (w, h)
    max_side = max(w, h)

    # Run at original resolution
    results_orig = _run_sam3_core(sam3_model, sam3_transform, sam3_postprocessor, pil_image, phrase)

    if not multiscale or max_side <= downscale_size:
        return results_orig

    # Filter original results: for large masks, require higher confidence
    results_orig_filtered = []
    results_orig_large_lowconf = []

    for mask, score in results_orig:
        bbox_max = get_mask_bbox_max_side(mask)
        if bbox_max > large_mask_threshold:
            if score >= large_mask_min_confidence:
                results_orig_filtered.append((mask, score))
            else:
                results_orig_large_lowconf.append((mask, score, bbox_max))
        else:
            results_orig_filtered.append((mask, score))

    if len(results_orig_large_lowconf) > 0:
        print(f"      Filtered {len(results_orig_large_lowconf)} large low-conf masks from original scale")

    # Run at downscaled resolution
    scale = downscale_size / max_side
    new_w, new_h = int(w * scale), int(h * scale)
    pil_image_small = pil_image.resize((new_w, new_h), Image.LANCZOS)

    results_small = _run_sam3_core(sam3_model, sam3_transform, sam3_postprocessor, pil_image_small, phrase)

    # Resize masks back to original size
    results_small_resized = []
    for mask, score in results_small:
        mask_resized = cv2.resize(mask.astype(np.float32), orig_size, interpolation=cv2.INTER_NEAREST)
        mask_resized = (mask_resized > 0.5).astype(np.uint8)
        results_small_resized.append((mask_resized, score))

    # Merge results from both scales
    merged = merge_multiscale_results(
        [results_orig_filtered, results_small_resized],
        iou_threshold=0.5,
    )

    print(f"      Multi-scale: orig={len(results_orig_filtered)}, small={len(results_small_resized)}, merged={len(merged)}")

    return merged


def keep_largest_connected_component(mask: np.ndarray) -> np.ndarray:
    """Keep only the largest connected component in a binary mask.

    Args:
        mask: Binary mask (H, W) with values 0 or 1

    Returns:
        Binary mask with only the largest connected component
    """
    if mask.sum() == 0:
        return mask

    # Find connected components
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )

    if num_labels <= 1:  # Only background
        return mask

    # Find the largest component (excluding background which is label 0)
    # stats[:, cv2.CC_STAT_AREA] gives area of each component
    component_areas = stats[1:, cv2.CC_STAT_AREA]  # Exclude background
    largest_component_label = np.argmax(component_areas) + 1  # +1 because we excluded background

    # Create mask with only the largest component
    largest_mask = (labels == largest_component_label).astype(np.uint8)

    return largest_mask


def compute_mask_iou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """Compute IoU between two binary masks."""
    intersection = np.logical_and(mask1 > 0, mask2 > 0).sum()
    union = np.logical_or(mask1 > 0, mask2 > 0).sum()
    if union == 0:
        return 0.0
    return intersection / union


def compute_containment_ratio(mask_small: np.ndarray, mask_large: np.ndarray) -> float:
    """Compute what fraction of mask_small is contained within mask_large."""
    small_area = (mask_small > 0).sum()
    if small_area == 0:
        return 0.0
    intersection = np.logical_and(mask_small > 0, mask_large > 0).sum()
    return intersection / small_area


def get_base_phrases(phrase: str) -> List[str]:
    """Extract base phrases from a potentially merged phrase.

    E.g., "a car, a vehicle" -> ["a car", "a vehicle"]
    """
    return [p.strip() for p in phrase.split(',')]


def phrase_matches_forbidden(phrase: str, forbidden_phrases: set, first_only: bool = True) -> bool:
    """Check if phrase matches any forbidden phrase.

    Args:
        phrase: The phrase to check (may be merged like 'a car, a vehicle')
        forbidden_phrases: Set of forbidden phrases
        first_only: If True, only check the first phrase (highest confidence). Default True.
    """
    base_phrases = get_base_phrases(phrase)

    # Only check first phrase if first_only is True
    phrases_to_check = [base_phrases[0]] if (first_only and base_phrases) else base_phrases

    for base in phrases_to_check:
        base_lower = base.lower().strip()
        for forbidden in forbidden_phrases:
            forbidden_lower = forbidden.lower().strip()
            if forbidden_lower in base_lower or base_lower in forbidden_lower:
                return True
    return False


def merge_redundant_masks(
    all_mask_data: List[Tuple[np.ndarray, str, int, float]],
    same_prompt_iou_threshold: float = 0.75,
    diff_prompt_iou_threshold: float = 0.90,
    containment_threshold: float = 0.90,
) -> List[Tuple[np.ndarray, str, int, float]]:
    """Merge redundant masks based on IoU thresholds.

    Case 1: Different prompts (e.g., "a vehicle" vs "a car") with IoU > 90%
            -> Merge into one mask with combined phrase "a vehicle, a car"

    Case 2: Same prompt with IoU > 75%
            -> Merge into one mask, keep original phrase

    Case 3: Small mask >90% contained in larger mask
            -> Skip the smaller mask entirely (don't merge, just discard)

    Args:
        all_mask_data: List of (mask_binary, phrase, mask_area, score)
        same_prompt_iou_threshold: IoU threshold for same prompt merging
        diff_prompt_iou_threshold: IoU threshold for different prompt merging
        containment_threshold: If >this fraction of smaller mask is in larger, skip smaller

    Returns:
        Merged list of (mask_binary, phrase, mask_area, score)
    """
    if len(all_mask_data) <= 1:
        return all_mask_data

    # Sort by area (largest first) for consistent merging
    all_mask_data = sorted(all_mask_data, key=lambda x: x[2], reverse=True)

    # Track which masks have been merged or skipped
    merged = [False] * len(all_mask_data)
    result = []

    for i in range(len(all_mask_data)):
        if merged[i]:
            continue

        mask_i, phrase_i, area_i, score_i = all_mask_data[i]
        base_phrases_i = set(get_base_phrases(phrase_i))

        # Collect all masks that should merge with mask_i
        merge_candidates = [(mask_i, phrase_i, area_i, score_i)]

        for j in range(i + 1, len(all_mask_data)):
            if merged[j]:
                continue

            mask_j, phrase_j, area_j, score_j = all_mask_data[j]
            base_phrases_j = set(get_base_phrases(phrase_j))

            # Case 3: Check containment first - if smaller mask is mostly inside larger, skip it
            # mask_j is always smaller or equal since we sorted by area (largest first)
            containment = compute_containment_ratio(mask_j, mask_i)
            if containment >= containment_threshold:
                print(f"    Skipping '{phrase_j}' ({area_j}px): {containment*100:.1f}% contained in '{phrase_i}'")
                merged[j] = True
                continue

            iou = compute_mask_iou(mask_i, mask_j)

            # Check if prompts are the same (Case 2) or different (Case 1)
            # Two phrases are "same" if they share any base phrase
            is_same_prompt = len(base_phrases_i & base_phrases_j) > 0

            if is_same_prompt:
                threshold = same_prompt_iou_threshold
            else:
                threshold = diff_prompt_iou_threshold

            if iou >= threshold:
                merge_candidates.append((mask_j, phrase_j, area_j, score_j))
                merged[j] = True

        # Merge all candidates
        if len(merge_candidates) == 1:
            result.append(merge_candidates[0])
        else:
            # Use union of all masks
            merged_mask = merge_candidates[0][0].copy()
            phrase_score_pairs = []  # (phrase, score) pairs for ordering by confidence
            total_score = 0.0
            max_area = 0

            for mask, phrase, area, score in merge_candidates:
                merged_mask = np.logical_or(merged_mask, mask > 0).astype(np.uint8)
                # Collect each base phrase with its score
                for base_phrase in get_base_phrases(phrase):
                    phrase_score_pairs.append((base_phrase, score))
                total_score += score
                max_area = max(max_area, area)

            # Sort phrases by score (highest first), deduplicate while preserving order
            phrase_score_pairs.sort(key=lambda x: x[1], reverse=True)
            seen = set()
            ordered_phrases = []
            for phrase, _ in phrase_score_pairs:
                if phrase not in seen:
                    seen.add(phrase)
                    ordered_phrases.append(phrase)

            # Create merged phrase (ordered by confidence, highest first)
            merged_phrase = ', '.join(ordered_phrases)
            avg_score = total_score / len(merge_candidates)
            merged_area = (merged_mask > 0).sum()

            print(f"    Merged {len(merge_candidates)} masks: {merged_phrase} (IoU-based)")
            result.append((merged_mask, merged_phrase, merged_area, avg_score))

        merged[i] = True

    return result


def run_sam3_inference(
    sam3_model,
    sam3_transform,
    sam3_postprocessor,
    pil_image: Image.Image,
    phrases: List[str],
    single_query_mode: bool = False,
    keep_largest_only: bool = False,
    multiscale: bool = True,
) -> Tuple[np.ndarray, Dict[int, str], Dict[int, np.ndarray], Dict[int, int]]:
    """Run SAM3 inference on an image with text prompts.

    Args:
        sam3_model: Loaded SAM3 model
        sam3_transform: SAM3 transform
        sam3_postprocessor: SAM3 postprocessor
        pil_image: PIL Image to process
        phrases: List of text prompts for segmentation
        single_query_mode: If True, process each phrase independently for potentially
                          better quality at the cost of slower inference. When False,
                          all phrases are batched together which is faster but may have
                          slightly different results due to cross-attention interactions.
        keep_largest_only: If True, keep only the largest connected component of each mask
                          and reject masks whose largest component is smaller than MIN_AREA_THRS.

    Returns:
        instance_mask: (H, W) numpy array with instance IDs
        instance_phrases: Dict mapping instance_id -> phrase
        raw_masks: Dict mapping instance_id -> raw boolean mask (H, W)
        mask_areas_original: Dict mapping instance_id -> original mask area (before overlap removal)
    """
    global GLOBAL_COUNTER

    h, w = pil_image.size[1], pil_image.size[0]
    instance_mask = np.zeros((h, w), dtype=np.int32)
    instance_phrases = {}
    raw_masks = {}

    # Collect all masks first with their metadata
    all_mask_data = []  # List of (mask_binary, phrase, mask_area, score)

    if single_query_mode:
        # Process each phrase independently - slower but potentially better quality
        # Each query gets the model's full attention without competition from other prompts
        for phrase in tqdm(phrases, desc="Processing phrases (single-query mode)", leave=False):
            results = run_sam3_inference_single_query(
                sam3_model, sam3_transform, sam3_postprocessor, pil_image, phrase,
                multiscale=multiscale,
            )

            for mask_binary, score in results:
                mask_area = (mask_binary > 0).sum()
                if mask_area > MIN_AREA_THRS:
                    all_mask_data.append((mask_binary, phrase, mask_area, score))
    else:
        # Batched mode - faster but queries share attention
        # Create datapoint and add all text prompts
        datapoint = create_empty_datapoint()
        set_image(datapoint, pil_image)

        query_ids = {}
        for phrase in phrases:
            query_id = add_text_prompt(datapoint, phrase)
            query_ids[query_id] = phrase

        # Transform and run inference
        datapoint = sam3_transform(datapoint)
        batch = collate([datapoint], dict_key="dummy")["dummy"]
        batch = copy_data_to_device(batch, torch.device("cuda"), non_blocking=True)

        with torch.no_grad():
            output = sam3_model(batch)

        processed_results = sam3_postprocessor.process_results(output, batch.find_metadatas)

        for query_id, phrase in query_ids.items():
            if query_id not in processed_results:
                continue

            result = processed_results[query_id]
            if 'masks' not in result or len(result['masks']) == 0:
                continue

            masks = result['masks']
            scores = result['scores'] if 'scores' in result else [1.0] * len(masks)

            for mask_idx, (mask, score) in enumerate(zip(masks, scores)):
                if isinstance(mask, torch.Tensor):
                    mask_np = mask.cpu().numpy().squeeze()
                else:
                    mask_np = np.array(mask).squeeze()

                # Resize mask to original image size if needed
                if mask_np.shape != (h, w):
                    mask_np = cv2.resize(mask_np.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)

                # Convert to binary
                mask_binary = (mask_np > 0.5).astype(np.uint8)
                mask_area = (mask_binary > 0).sum()

                if mask_area > MIN_AREA_THRS:
                    all_mask_data.append((mask_binary, phrase, mask_area, score))

    # Merge redundant masks based on IoU
    print(f"  Before merging: {len(all_mask_data)} masks")
    all_mask_data = merge_redundant_masks(
        all_mask_data,
        same_prompt_iou_threshold=0.75,
        diff_prompt_iou_threshold=0.80,
    )
    print(f"  After merging: {len(all_mask_data)} masks")

    # Optionally keep only the largest connected component of each mask
    if keep_largest_only:
        filtered_mask_data = []
        for mask_binary, phrase, mask_area, score in all_mask_data:
            largest_mask = keep_largest_connected_component(mask_binary)
            largest_area = (largest_mask > 0).sum()
            if largest_area > MIN_AREA_THRS:
                filtered_mask_data.append((largest_mask, phrase, largest_area, score))
            else:
                print(f"    Rejected '{phrase}': largest component ({largest_area} px) < threshold ({MIN_AREA_THRS} px)")
        print(f"  After keep_largest_only filtering: {len(filtered_mask_data)} masks (was {len(all_mask_data)})")
        all_mask_data = filtered_mask_data

    # Sort masks by area (largest first) to prioritize large masks
    all_mask_data.sort(key=lambda x: x[2], reverse=True)

    if len(all_mask_data) > 0:
        print(f"  Assigning {len(all_mask_data)} masks (largest to smallest):")
        for i, (_, phrase, area, _) in enumerate(all_mask_data[:3]):
            print(f"    #{i+1}: {phrase} ({area} px)")

    # Assign masks to instance_mask in order of size (largest first)
    instance_id = 1
    mask_areas_original = {}  # Track original mask areas for sorting
    for mask_binary, phrase, mask_area, score in all_mask_data:
        # Only add mask where not already assigned (allow overlap)
        new_mask_region = (mask_binary > 0)
        if new_mask_region.sum() > MIN_AREA_THRS:  # minimum area threshold
            instance_mask[new_mask_region] = instance_id
            instance_phrases[instance_id] = phrase
            raw_masks[instance_id] = mask_binary.astype(bool)  # Store raw boolean mask
            mask_areas_original[instance_id] = mask_area  # Store original area
            instance_id += 1

    return instance_mask, instance_phrases, raw_masks, mask_areas_original


def filter_by_validity_mask(
    instance_mask: np.ndarray,
    instance_phrases: Dict[int, str],
    raw_masks: Dict[int, np.ndarray],
    mask_areas_original: Dict[int, int],
    validity_mask: np.ndarray,
    validity_ratio_threshold: float = 0.8,
) -> Tuple[np.ndarray, Dict[int, str], Dict[int, np.ndarray], Dict[int, int], Dict[int, float]]:
    """Filter out masks that are not sufficiently covered by the validity mask.

    The validity mask indicates regions where objects were removed (difference between
    original and empty image). Masks should be mostly within these regions.

    Args:
        instance_mask: (H, W) numpy array with instance IDs
        instance_phrases: Dict mapping instance_id -> phrase
        raw_masks: Dict mapping instance_id -> raw boolean mask (H, W)
        mask_areas_original: Dict mapping instance_id -> original mask area
        validity_mask: Binary mask (H, W) indicating valid regions (removed objects)
        validity_ratio_threshold: Minimum ratio of mask pixels within validity region (default 0.8)

    Returns:
        Filtered instance_mask, instance_phrases, raw_masks, mask_areas_original, validity_ratios
    """
    if validity_mask is None or len(raw_masks) == 0:
        return instance_mask, instance_phrases, raw_masks, mask_areas_original, {}

    # Compute validity ratio for each mask
    validity_ratios = {}
    keep_ids = []
    rejected_ids = []

    print(f"  Validity mask filtering (threshold={validity_ratio_threshold}):")
    for instance_id, mask in raw_masks.items():
        mask_bool = mask > 0 if mask.dtype != bool else mask
        mask_area = mask_bool.sum()

        if mask_area == 0:
            validity_ratios[instance_id] = 0.0
            rejected_ids.append(instance_id)
            continue

        # Compute how much of the mask is within the validity region
        valid_pixels = np.logical_and(mask_bool, validity_mask > 0).sum()
        validity_ratio = valid_pixels / mask_area
        validity_ratios[instance_id] = validity_ratio

        phrase = instance_phrases.get(instance_id, f"ID:{instance_id}")
        status = "KEEP" if validity_ratio >= validity_ratio_threshold else "REJECT"
        print(f"    [{status}] ID {instance_id}: {phrase} - validity={validity_ratio*100:.1f}%")

        if validity_ratio >= validity_ratio_threshold:
            keep_ids.append(instance_id)
        else:
            rejected_ids.append(instance_id)

    print(f"  Validity filtering: {len(keep_ids)} kept, {len(rejected_ids)} rejected")

    if not keep_ids:
        h, w = instance_mask.shape
        return np.zeros((h, w), dtype=np.int32), {}, {}, {}, validity_ratios

    # Re-index (sorted by area, largest first)
    keep_ids_sorted = sorted(keep_ids, key=lambda x: mask_areas_original.get(x, 0), reverse=True)
    old_to_new = {old: new for new, old in enumerate(keep_ids_sorted, start=1)}

    # Create new instance mask
    new_mask = np.zeros_like(instance_mask)
    for old, new in old_to_new.items():
        new_mask[instance_mask == old] = new

    # Re-index dictionaries
    new_phrases = {old_to_new[old]: phrase for old, phrase in instance_phrases.items() if old in old_to_new}
    new_raw_masks = {old_to_new[old]: mask for old, mask in raw_masks.items() if old in old_to_new}
    new_areas = {old_to_new[old]: area for old, area in mask_areas_original.items() if old in old_to_new}
    new_validity_ratios = {old_to_new[old]: validity_ratios[old] for old in keep_ids}

    return new_mask, new_phrases, new_raw_masks, new_areas, new_validity_ratios


def post_filter_detections(
    instance_mask: np.ndarray,
    instance_phrases: Dict[int, str],
    raw_masks: Dict[int, np.ndarray],
    mask_areas_original: Dict[int, int],
    forbidden_phrases: set,
) -> Tuple[np.ndarray, Dict[int, str], Dict[int, np.ndarray], Dict[int, int]]:
    """Filter out detections with forbidden phrases and re-index IDs."""
    if not forbidden_phrases:
        return instance_mask, instance_phrases, raw_masks, mask_areas_original

    # Identify instances to keep
    keep_ids = [id for id, phrase in instance_phrases.items()
                if not phrase_matches_forbidden(phrase, forbidden_phrases)]

    removed_count = len(instance_phrases) - len(keep_ids)
    if removed_count > 0:
        removed_phrases = [phrase for id, phrase in instance_phrases.items()
                          if phrase_matches_forbidden(phrase, forbidden_phrases)]
        print(f"  Post-filtering removed {removed_count} instances with forbidden phrases: {removed_phrases}")

    if not keep_ids:
        h, w = instance_mask.shape
        return np.zeros((h, w), dtype=np.int32), {}, {}, {}

    # Re-index (sorted by area, largest first)
    keep_ids_sorted = sorted(keep_ids, key=lambda x: mask_areas_original.get(x, 0), reverse=True)
    old_to_new = {old: new for new, old in enumerate(keep_ids_sorted, start=1)}

    # Create new instance mask
    new_mask = np.zeros_like(instance_mask)
    for old, new in old_to_new.items():
        new_mask[instance_mask == old] = new

    # Re-index dictionaries
    new_phrases = {old_to_new[old]: phrase for old, phrase in instance_phrases.items() if old in old_to_new}
    new_raw_masks = {old_to_new[old]: mask for old, mask in raw_masks.items() if old in old_to_new}
    new_areas = {old_to_new[old]: area for old, area in mask_areas_original.items() if old in old_to_new}

    print(f"  Post-filtering: {len(instance_phrases)} -> {len(new_phrases)} instances")
    return new_mask, new_phrases, new_raw_masks, new_areas


@hydra.main(version_base=None, config_path="configs", config_name="default")
def run(args: DictConfig) -> None:
    # Enable TF32 for better performance on Ampere GPUs
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Use bfloat16 for inference
    torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
    torch.inference_mode().__enter__()

    # Load models
    print("Loading RAM++ model...")
    ram_pp, ram_trsf = load_rampp_model()
    ram_pp = ram_pp.to("cuda")

    print("Loading SAM3 model...")
    detection_threshold = getattr(args, 'detection_threshold', 0.5)
    print(f"Using detection_threshold: {detection_threshold}")
    sam3_model, sam3_transform, sam3_postprocessor = load_sam3_model(detection_threshold=detection_threshold)

    scene_dir = Path(args.scene_dir)

    # Use scene_distributor for consistent GPU distribution
    scene_dirs = get_scene_dirs(scene_dir, args.n_gpu, args.cur_idx, verbose=False)

    # Apply existing filtering logic: map to images/0 subdirectory
    exp_dir_lists = []
    for exp_dir in scene_dirs:
        if not (exp_dir / 'images' / '0' / "input.png").exists():
            continue
        exp_dir_lists.append(exp_dir / 'images' / '0')
    assert len(exp_dir_lists) > 0, f"No scenes found to process in {scene_dir}"

    print(f"Processing {len(exp_dir_lists)} images...")



    save_stem_name = "masks"

    use_article = getattr(args, 'use_article', False)
    single_query_mode = getattr(args, 'single_query_mode', False)
    keep_largest_only = getattr(args, 'keep_largest_only', False)
    multiscale = getattr(args, 'multiscale', True)  # Default True for better accuracy
    use_final_filtered_phrases = getattr(args, 'use_final_filtered_phrases', False)
    use_post_phrase_filtering = getattr(args, 'use_post_phrase_filtering', False)
    use_validity_mask_filtering = getattr(args, 'use_validity_mask_filtering', False)
    validity_mask_threshold = getattr(args, 'validity_mask_threshold', 15)
    validity_ratio_threshold = getattr(args, 'validity_ratio_threshold', 0.8)
    use_dino_validity = getattr(args, 'use_dino_validity', False)
    dino_validity_threshold = getattr(args, 'dino_validity_threshold', 50)  # sim < 0.70 → validity

    if multiscale:
        print("Using multi-scale inference for improved large object detection")
    if single_query_mode:
        save_stem_name += "_sq"
    if use_article:
        save_stem_name += "_w_article"
    if keep_largest_only:
        # save_stem_name += "_largest"
        print("Using keep_largest_only mode: only largest connected component of each mask will be kept")
    else:
        save_stem_name += "_wo_largestmerging"
    if use_final_filtered_phrases:
        save_stem_name += "_vlm_filtered"
        print("Using VLM-filtered phrases from images/0/vlm_filtering/final_filtered_phrases.json")
    if use_post_phrase_filtering:
        save_stem_name += "_post_filtered"
        print("Using post-phrase-filtering mode: detect with all phrases, filter afterward")
    if use_validity_mask_filtering:
        print(f"Using validity mask filtering: threshold={validity_mask_threshold}, ratio={validity_ratio_threshold}")
    if use_dino_validity:
        print(f"Using DINOv2 validity mask filtering: dino_threshold={dino_validity_threshold}, ratio={validity_ratio_threshold}")

    output_tag = getattr(args, 'output_tag', '')
    if output_tag:
        save_stem_name += f"_{output_tag}"
        print(f"Output tag: {output_tag} → save_stem_name={save_stem_name}")

    for exp_input_dir in tqdm(exp_dir_lists):
        output_dir = exp_input_dir.parents[1] / save_stem_name / exp_input_dir.name
        # Check if result already exists
        if (not getattr(args, 'only_phrase_detects', False)) and \
           (output_dir / "mask.torch").exists() and (not getattr(args, 'force_rerun', False)):
            print(f"Skip existing: {exp_input_dir}")
            continue
        elif getattr(args, 'only_phrase_detects', False) and \
             (output_dir / "detected_phrases.json").exists() and (not getattr(args, 'force_rerun', False)):
            print(f"Skip existing phrase detection: {exp_input_dir}")
            continue
        elif getattr(args, 'force_rerun', False):
            print(f"Force re-running: {exp_input_dir}")
            shutil.rmtree(output_dir, ignore_errors=True)
            

        # Load image
        image_path = exp_input_dir / "input.png"
        if not image_path.exists():
            print(f"Image not found: {image_path}")
            continue

        pil_image = Image.open(image_path).convert("RGB")
        rgb_np = np.array(pil_image)

        # Get phrases - either post-filtering mode, VLM-filtered, or RAM++
        forbidden_phrases = set()

        if use_post_phrase_filtering:
            # POST-PHRASE-FILTERING MODE: Load all phrases, detect, then filter
            vlm_dir = exp_input_dir.parents[1] / 'images' / '0' / 'vlm_filtering'

            # Load filtered_phrases.json (all phrases)
            all_phrases_path = vlm_dir / 'filtered_phrases.json'
            if not all_phrases_path.exists():
                raise FileNotFoundError(f"filtered_phrases.json not found at {all_phrases_path}")
            with open(all_phrases_path, 'r') as f:
                all_phrases = json.load(f)

            # Load final_filtered_phrases.json (kept phrases)
            final_phrases_path = vlm_dir / 'final_filtered_phrases.json'
            if not final_phrases_path.exists():
                raise FileNotFoundError(f"final_filtered_phrases.json not found at {final_phrases_path}")
            with open(final_phrases_path, 'r') as f:
                final_phrases = json.load(f)

            # Compute forbidden phrases
            forbidden_phrases = set(all_phrases) - set(final_phrases)
            detected_phrases = all_phrases

            print(f"Post-phrase-filtering: {len(all_phrases)} phrases, {len(forbidden_phrases)} forbidden: {forbidden_phrases}")
        elif use_final_filtered_phrases:
            # Load pre-filtered phrases from VLM filtering output
            # filtered_phrases_path = exp_input_dir.parents[1] / 'images' / '0' / 'vlm_filtering' / 'final_filtered_phrases.json'
            filtered_phrases_path = exp_input_dir.parents[1] / 'images' / '0' / 'vlm_filtering' / 'filtered_phrases.json'
            
            if not filtered_phrases_path.exists():
                raise FileNotFoundError(
                    f"final_filtered_phrases.json not found at {filtered_phrases_path}. "
                    f"Run VLM filtering first (step 11, s11_prompt_filtering) to generate filtered phrases."
                )
            with open(filtered_phrases_path, 'r') as f:
                detected_phrases = json.load(f)
            print(f"Loaded VLM-filtered phrases: {detected_phrases}")
        else:
            # Run RAM++ for tag detection
            detected_phrases = []
            with torch.no_grad():
                img = ram_trsf(copy.deepcopy(pil_image))
                img = img.unsqueeze(0).to("cuda")
                tags = inference_ram(img, ram_pp)
                tags = [t.strip() for t in tags[0].split("|")]
                detected_phrases.extend(tags)
            detected_phrases = list(set(detected_phrases))
            print(f"Detected Phrases: {detected_phrases}")

        image_folder = exp_input_dir.parents[1] / save_stem_name / exp_input_dir.name
        image_folder.mkdir(parents=True, exist_ok=True)
        with open(image_folder / "detected_phrases.json", 'w') as f:
            json.dump(detected_phrases, f, indent=4)
        if getattr(args, 'only_phrase_detects', False):
            # Handle only_phrase_detects mode
            continue

        # Use only RAM detected phrases (no predefined)
        phrases = detected_phrases

        # Optionally prepend article "a " to phrases for better instance separation
        if use_article:
            phrases = [f"a {p}" for p in phrases]
            print(f"Using article prefix: {phrases[:3]}...")

        # Save the phrases actually used for detection (for debugging)
        if use_final_filtered_phrases or use_post_phrase_filtering:
            with open(image_folder / "used_phrases.json", 'w') as f:
                json.dump(phrases, f, indent=4)
            print(f"Saved used phrases ({len(phrases)}) to {image_folder / 'used_phrases.json'}")

        # Get single_query_mode setting
        if single_query_mode:
            print(f"Using single-query mode (slower but potentially better quality)")

        # Run SAM3 inference
        instance_mask, instance_phrases, raw_masks, mask_areas_original = run_sam3_inference(
            sam3_model,
            sam3_transform,
            sam3_postprocessor,
            pil_image,
            phrases,
            single_query_mode=single_query_mode,
            keep_largest_only=keep_largest_only,
            multiscale=multiscale,
        )

        # Apply post-phrase-filtering if enabled
        if use_post_phrase_filtering and forbidden_phrases:
            # Save "before filtering" visualization
            image_folder = exp_input_dir.parents[1] / save_stem_name / exp_input_dir.name
            image_folder.mkdir(parents=True, exist_ok=True)
            visualize_individual_masks(
                raw_masks,
                instance_phrases,
                image_folder / "mask_viz_indiv_before_filter.jpg",
                target_width=256,
                grid_columns=10,
            )

            # Apply post-filtering
            instance_mask, instance_phrases, raw_masks, mask_areas_original = post_filter_detections(
                instance_mask, instance_phrases, raw_masks, mask_areas_original, forbidden_phrases
            )

        # Apply validity mask filtering if enabled
        validity_ratios = {}
        if use_dino_validity or use_validity_mask_filtering:
            exp_dir = exp_input_dir.parents[1]

            # Choose validity mask source: DINOv2 (preferred) or pixel diff
            if use_dino_validity:
                validity_mask_path = exp_dir / 'gemini_empty_img' / '0_depths' / f'dino_validity_mask_thrs{dino_validity_threshold}.jpg'
                print(f"  Using DINOv2 validity mask: {validity_mask_path}")
            else:
                validity_mask_path = exp_dir / 'gemini_empty_img' / '0_depths' / f'validity_mask_thrs{validity_mask_threshold}.jpg'

            if validity_mask_path.exists():
                validity_mask_img = cv2.imread(str(validity_mask_path), cv2.IMREAD_GRAYSCALE)
                # Convert from 0-255 to binary (threshold at 128)
                validity_mask = (validity_mask_img > 128).astype(np.uint8)

                # Resize validity mask to match instance mask if needed
                if validity_mask.shape != instance_mask.shape:
                    h, w = instance_mask.shape
                    validity_mask = cv2.resize(validity_mask, (w, h), interpolation=cv2.INTER_NEAREST)

                # Compute validity ratios first (for visualization)
                pre_filter_validity_ratios = {}
                for instance_id, mask in raw_masks.items():
                    mask_bool = mask > 0 if mask.dtype != bool else mask
                    mask_area = mask_bool.sum()
                    if mask_area > 0:
                        valid_pixels = np.logical_and(mask_bool, validity_mask > 0).sum()
                        pre_filter_validity_ratios[instance_id] = valid_pixels / mask_area
                    else:
                        pre_filter_validity_ratios[instance_id] = 0.0

                # Save "before validity filtering" visualization with validity ratios
                image_folder = exp_input_dir.parents[1] / save_stem_name / exp_input_dir.name
                image_folder.mkdir(parents=True, exist_ok=True)
                visualize_individual_masks(
                    raw_masks,
                    instance_phrases,
                    image_folder / "mask_viz_indiv_before_validity_filter.jpg",
                    target_width=256,
                    grid_columns=10,
                    validity_ratios=pre_filter_validity_ratios,
                )

                # Snapshot pre-filter masks (for downstream comparison viz)
                pre_filter_instance_mask = instance_mask.copy()
                pre_filter_phrases = dict(instance_phrases)
                pre_filter_raw_masks = {k: v.copy() for k, v in raw_masks.items()}
                pre_filter_mask_areas = dict(mask_areas_original)
                pre_filter_sorted_indices = sorted(
                    pre_filter_mask_areas, key=pre_filter_mask_areas.get, reverse=True
                )
                pre_filter_save = {
                    'instance_masks': torch.from_numpy(pre_filter_instance_mask).unsqueeze(0).to(torch.uint8),
                    'phrases': [[pre_filter_phrases]],
                    'sorted_indices': pre_filter_sorted_indices,
                    'raw_masks': {k: torch.from_numpy(v) for k, v in pre_filter_raw_masks.items()},
                }
                torch.save(pre_filter_save, image_folder / "mask_pre_validity.torch")
                print(f"  Saved pre-validity masks ({len(pre_filter_sorted_indices)} instances) to {image_folder / 'mask_pre_validity.torch'}")

                # Apply validity mask filtering
                instance_mask, instance_phrases, raw_masks, mask_areas_original, validity_ratios = filter_by_validity_mask(
                    instance_mask, instance_phrases, raw_masks, mask_areas_original,
                    validity_mask, validity_ratio_threshold
                )

                # Save validity ratios report
                validity_report_path = image_folder / "validity_ratios.json"
                with open(validity_report_path, 'w') as f:
                    report = {
                        "type": "dino" if use_dino_validity else "pixel_diff",
                        "threshold": dino_validity_threshold if use_dino_validity else validity_mask_threshold,
                        "ratio_threshold": validity_ratio_threshold,
                        "validity_ratios": {str(k): v for k, v in validity_ratios.items()},
                    }
                    json.dump(report, f, indent=4)
                print(f"  Saved validity ratios to {validity_report_path}")
            else:
                print(f"  [WARN] Validity mask not found: {validity_mask_path}, skipping validity filtering")

        # Convert to a (1, H, W) uint8 instance-id tensor
        all_masks = torch.from_numpy(instance_mask).unsqueeze(0).to(torch.uint8)

        # Use original mask areas for sorting (before overlap removal)
        # This maintains the size-based priority we used during assignment
        sorted_indices = sorted(mask_areas_original, key=mask_areas_original.get, reverse=True)

        print(f"Detected {len(sorted_indices)} instances, sorted by size (largest first):"[:80])
        for idx in sorted_indices[:5]:  # Print top 5
            area = mask_areas_original[idx]
            phrase = instance_phrases[idx]
            print(f"  ID {idx}: {phrase} (area: {area} px)")

        # Generate visualization
        instance_viz = get_instance_imgs(rgb_np, instance_mask, instance_phrases)

        # Save results
        image_folder = exp_input_dir.parents[1] / save_stem_name / exp_input_dir.name
        image_folder.mkdir(parents=True, exist_ok=True)

        # Save visualization
        h, w = instance_viz.shape[:2]
        smaller_side = 576
        scale = smaller_side / min(h, w)
        img_h, img_w = int(h * scale), int(w * scale)

        instance_viz_resized = cv2.resize(instance_viz, (img_w, img_h))
        cv2.imwrite(str(image_folder / "mask_viz.jpg"), cv2.cvtColor(instance_viz_resized, cv2.COLOR_RGB2BGR))

        # Save individual mask visualization
        visualize_individual_masks(
            raw_masks,
            instance_phrases,
            image_folder / "mask_viz_indiv.jpg",
            target_width=256,
            grid_columns=10,
        )

        # Convert raw masks to torch tensors for saving
        raw_masks_torch = {k: torch.from_numpy(v) for k, v in raw_masks.items()}

        # Save mask data (matching original format)
        # Convert instance_phrases to nested format for compatibility
        phrases_compat = [[instance_phrases]]

        save_dict = {
            'instance_masks': all_masks,
            'phrases': phrases_compat,
            'sorted_indices': sorted_indices,
            'raw_masks': raw_masks_torch,  # Add raw boolean masks
        }

        save_path = image_folder / "mask.torch"
        torch.save(save_dict, save_path)

        print(f"Saved masks to {save_path}")

    print("Done.")


if __name__ == "__main__":
    run()
