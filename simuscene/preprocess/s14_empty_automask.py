"""
Automated mask sampling pipeline for gemini_empty_img.
Leverage RAM with SAM3 for segmentation.
Input: gemini_empty_img/0/*.png (first image)
Output: gemini_empty_img/0_mask/
"""

import sys
import json
import os
import copy
from pathlib import Path
import shutil
from typing import Dict, List, Tuple

import hydra
from omegaconf import DictConfig

import torch
import cv2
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

from simuscene.preprocess._common import ckpt_path, get_scene_dirs
from sam3.train.data.sam3_image_dataset import InferenceMetadata, FindQueryLoaded, Image as SAMImage, Datapoint
from sam3.train.transforms.basic_for_api import ComposeAPI, RandomResizeAPI, ToTensorAPI, NormalizeAPI
from sam3.eval.postprocessors import PostProcessImage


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
    """Load SAM3 model with transform and postprocessor."""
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
) -> None:
    """Visualize each mask individually and save as a grid image."""
    if len(raw_masks) == 0:
        return

    np.random.seed(42)
    individual_images = []

    for instance_id, mask in raw_masks.items():
        if isinstance(mask, torch.Tensor):
            mask_np = mask.cpu().numpy()
        else:
            mask_np = mask

        h, w = mask_np.shape[:2]
        scale = target_width / w
        target_height = int(h * scale)

        color = np.random.randint(50, 255, size=3)
        colored_mask = np.zeros((h, w, 3), dtype=np.uint8)
        colored_mask[mask_np > 0] = color

        colored_mask_resized = cv2.resize(colored_mask, (target_width, target_height), interpolation=cv2.INTER_NEAREST)

        phrase = instance_phrases.get(instance_id, f"ID:{instance_id}")
        max_chars = 25
        if len(phrase) > max_chars:
            phrase = phrase[:max_chars-2] + ".."

        font_scale = max(0.4, target_width / 256 * 0.5)
        thickness = max(1, int(target_width / 256))
        font = cv2.FONT_HERSHEY_SIMPLEX

        (text_w, text_h), baseline = cv2.getTextSize(phrase, font, font_scale, thickness)

        padding = 4
        cv2.rectangle(
            colored_mask_resized,
            (0, 0),
            (text_w + padding * 2, text_h + baseline + padding * 2),
            (0, 0, 0),
            -1
        )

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

    n_images = len(individual_images)
    n_cols = min(grid_columns, n_images)
    n_rows = (n_images + n_cols - 1) // n_cols

    max_height = max(img.shape[0] for img in individual_images)

    padded_images = []
    for img in individual_images:
        h, w = img.shape[:2]
        if h < max_height:
            pad_bottom = max_height - h
            padded = cv2.copyMakeBorder(img, 0, pad_bottom, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            padded_images.append(padded)
        else:
            padded_images.append(img)

    rows = []
    for row_idx in range(n_rows):
        start_idx = row_idx * n_cols
        end_idx = min(start_idx + n_cols, n_images)
        row_images = padded_images[start_idx:end_idx]

        if len(row_images) < n_cols:
            blank = np.zeros((max_height, target_width, 3), dtype=np.uint8)
            row_images.extend([blank] * (n_cols - len(row_images)))

        row = np.concatenate(row_images, axis=1)
        rows.append(row)

    grid = np.concatenate(rows, axis=0)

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
    """Generate visualization image with instance masks and labels."""
    img_h, img_w = rgb_img.shape[:2]

    rgb_gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
    rgb_gray = cv2.cvtColor(rgb_gray, cv2.COLOR_GRAY2RGB)

    inst_np = instance_mask
    instance_img = colorize_mask(inst_np).astype(np.float64)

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

        x1, y1, x2, y2 = int(w_min), int(h_min), int(w_max), int(h_max)
        color = instance_img[inst_np == instance_id].mean(axis=0)
        bbox_color = tuple(map(int, color.tolist()))
        cv2.rectangle(instance_img.astype(np.uint8), (x1, y1), (x2, y2), bbox_color, bbox_thickness)
        instance_img = instance_img.astype(np.float64)

        label = f"{instance_id}: {instance_phrase}"
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)[0]

        top = max(y1 - label_size[1] - padding, 0)
        right = min(x1 + label_size[0] + padding, instance_img.shape[1])
        left = right - (label_size[0] + padding)
        bottom = top + label_size[1] + padding
        cv2.rectangle(instance_img.astype(np.uint8), (left, top), (right, bottom), bbox_color, -1)
        instance_img = instance_img.astype(np.float64)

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
    """Merge results from multiple scales, preferring higher confidence for overlapping masks.

    Args:
        results_list: List of results from different scales, each is List[(mask, score)]
        iou_threshold: IoU threshold to consider masks as duplicates

    Returns:
        Deduplicated list of (mask, score) tuples
    """
    # Flatten all results with scale info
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
        # Check if this mask overlaps significantly with any kept mask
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
        List of (mask, score) tuples
    """
    w, h = pil_image.size
    orig_size = (w, h)
    max_side = max(w, h)

    # Run at original resolution
    results_orig = _run_sam3_core(sam3_model, sam3_transform, sam3_postprocessor, pil_image, phrase)

    if not multiscale or max_side <= downscale_size:
        # No need for multi-scale, just return original results
        return results_orig

    # Filter original results: for large masks, require higher confidence
    results_orig_filtered = []
    results_orig_large_lowconf = []  # Track what we're filtering out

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
    """Keep only the largest connected component in a binary mask."""
    if mask.sum() == 0:
        return mask

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )

    if num_labels <= 1:
        return mask

    component_areas = stats[1:, cv2.CC_STAT_AREA]
    largest_component_label = np.argmax(component_areas) + 1

    largest_mask = (labels == largest_component_label).astype(np.uint8)

    return largest_mask


def compute_mask_iou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """Compute IoU between two binary masks."""
    intersection = np.logical_and(mask1 > 0, mask2 > 0).sum()
    union = np.logical_or(mask1 > 0, mask2 > 0).sum()
    if union == 0:
        return 0.0
    return intersection / union


def get_base_phrases(phrase: str) -> List[str]:
    """Extract base phrases from a potentially merged phrase."""
    return [p.strip() for p in phrase.split(',')]


def merge_redundant_masks(
    all_mask_data: List[Tuple[np.ndarray, str, int, float]],
    same_prompt_iou_threshold: float = 0.75,
    diff_prompt_iou_threshold: float = 0.90,
) -> List[Tuple[np.ndarray, str, int, float]]:
    """Merge redundant masks based on IoU thresholds."""
    if len(all_mask_data) <= 1:
        return all_mask_data

    all_mask_data = sorted(all_mask_data, key=lambda x: x[2], reverse=True)

    merged = [False] * len(all_mask_data)
    result = []

    for i in range(len(all_mask_data)):
        if merged[i]:
            continue

        mask_i, phrase_i, area_i, score_i = all_mask_data[i]
        base_phrases_i = set(get_base_phrases(phrase_i))

        merge_candidates = [(mask_i, phrase_i, area_i, score_i)]

        for j in range(i + 1, len(all_mask_data)):
            if merged[j]:
                continue

            mask_j, phrase_j, area_j, score_j = all_mask_data[j]
            base_phrases_j = set(get_base_phrases(phrase_j))

            iou = compute_mask_iou(mask_i, mask_j)

            is_same_prompt = len(base_phrases_i & base_phrases_j) > 0

            if is_same_prompt:
                threshold = same_prompt_iou_threshold
            else:
                threshold = diff_prompt_iou_threshold

            if iou >= threshold:
                merge_candidates.append((mask_j, phrase_j, area_j, score_j))
                merged[j] = True

        if len(merge_candidates) == 1:
            result.append(merge_candidates[0])
        else:
            merged_mask = merge_candidates[0][0].copy()
            all_phrases = set()
            total_score = 0.0
            max_area = 0

            for mask, phrase, area, score in merge_candidates:
                merged_mask = np.logical_or(merged_mask, mask > 0).astype(np.uint8)
                all_phrases.update(get_base_phrases(phrase))
                total_score += score
                max_area = max(max_area, area)

            merged_phrase = ', '.join(sorted(all_phrases))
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
    """Run SAM3 inference on an image with text prompts."""
    global GLOBAL_COUNTER

    h, w = pil_image.size[1], pil_image.size[0]
    instance_mask = np.zeros((h, w), dtype=np.int32)
    instance_phrases = {}
    raw_masks = {}

    all_mask_data = []

    if single_query_mode:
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
        datapoint = create_empty_datapoint()
        set_image(datapoint, pil_image)

        query_ids = {}
        for phrase in phrases:
            query_id = add_text_prompt(datapoint, phrase)
            query_ids[query_id] = phrase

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

                if mask_np.shape != (h, w):
                    mask_np = cv2.resize(mask_np.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)

                mask_binary = (mask_np > 0.5).astype(np.uint8)
                mask_area = (mask_binary > 0).sum()

                if mask_area > MIN_AREA_THRS:
                    all_mask_data.append((mask_binary, phrase, mask_area, score))

    print(f"  Before merging: {len(all_mask_data)} masks")
    all_mask_data = merge_redundant_masks(
        all_mask_data,
        same_prompt_iou_threshold=0.75,
        diff_prompt_iou_threshold=0.80,
    )
    print(f"  After merging: {len(all_mask_data)} masks")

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

    all_mask_data.sort(key=lambda x: x[2], reverse=True)

    if len(all_mask_data) > 0:
        print(f"  Assigning {len(all_mask_data)} masks (largest to smallest):")
        for i, (_, phrase, area, _) in enumerate(all_mask_data[:3]):
            print(f"    #{i+1}: {phrase} ({area} px)")

    instance_id = 1
    mask_areas_original = {}
    for mask_binary, phrase, mask_area, score in all_mask_data:
        new_mask_region = (mask_binary > 0)
        if new_mask_region.sum() > MIN_AREA_THRS:
            instance_mask[new_mask_region] = instance_id
            instance_phrases[instance_id] = phrase
            raw_masks[instance_id] = mask_binary.astype(bool)
            mask_areas_original[instance_id] = mask_area
            instance_id += 1

    return instance_mask, instance_phrases, raw_masks, mask_areas_original


@hydra.main(version_base=None, config_path="configs", config_name="default")
def run(args: DictConfig) -> None:
    # Enable TF32 for better performance on Ampere GPUs
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    
    stem_name = str(args.get('stem_name', 'gemini_empty_img'))
    exp_id = str(args.get('exp_id', '0'))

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
    exp_dir_lists = get_scene_dirs(scene_dir, args.n_gpu, args.cur_idx, verbose=False)
    assert len(exp_dir_lists) > 0, f"No scenes found to process in {scene_dir}"

    print(f"Processing {len(exp_dir_lists)} images...")

    use_article = getattr(args, 'use_article', False)
    single_query_mode = getattr(args, 'single_query_mode', False)
    keep_largest_only = getattr(args, 'keep_largest_only', False)
    multiscale = getattr(args, 'multiscale', True)  # Default True for better accuracy
    use_vlm_filtered_phrases = getattr(args, 'use_vlm_filtered_phrases', False)
    use_input_dominant_phrases = getattr(args, 'use_input_dominant_phrases', False)
    use_vlm_rampp_filtering = getattr(args, 'use_vlm_rampp_filtering', True)  # VLM filter on RAM++ phrases
    use_dino_validity = getattr(args, 'use_dino_validity', False)
    dino_validity_threshold = getattr(args, 'dino_validity_threshold', 70)  # sim < 0.70 → validity region
    dino_overlap_threshold = getattr(args, 'dino_overlap_threshold', 0.8)  # reject if >= 80% in validity

    if use_dino_validity:
        print(f"Using inverse DINO validity filtering on empty masks: "
              f"dino_thrs={dino_validity_threshold}, overlap_thrs={dino_overlap_threshold}")

    if keep_largest_only:
        print("Using keep_largest_only mode: only largest connected component of each mask will be kept")
    if multiscale:
        print("Using multi-scale inference for improved large object detection")
    if use_input_dominant_phrases:
        print("Using input_dominant phrases from images/0/vlm_filtering/input_dominant_result.json")
    elif use_vlm_filtered_phrases:
        print("Using VLM-filtered phrases from gemini_empty_img/vlm_filtering/")

    # Initialize VLM filtering module (lazy — only if needed)
    vlm_filter = None
    if use_vlm_rampp_filtering and not use_input_dominant_phrases and not use_vlm_filtered_phrases:
        print("VLM RAM++ filtering enabled: will filter RAM++ phrases via OpenAI VLM")
        from simuscene.preprocess.s11_prompt_filtering import PromptFilteringModule
        vlm_filter = PromptFilteringModule()

    # Determine output suffix for VLM filtered mode
    if use_input_dominant_phrases or use_vlm_filtered_phrases or vlm_filter is not None:
        output_suffix = "_vlm_filtered"
    else:
        output_suffix = ""

    for exp_dir in tqdm(exp_dir_lists):
        # Output directory: gemini_empty_img/0_mask{_vlm_filtered}/
        output_dir = exp_dir / stem_name / f"{exp_id}_mask{output_suffix}"
        
        
        gemini_dir = exp_dir / stem_name / exp_id
        if not gemini_dir.exists():
            continue
        
        # Find first .png file in the directory
        png_files = sorted(list(gemini_dir.glob("*.png")))
        if len(png_files) == 0:
            continue
        if (gemini_dir / 'filled.png').exists():
            image_path = gemini_dir / 'filled.png'
        else:
            image_path = png_files[0]
            

        # Check if result already exists
        if (output_dir / "mask.torch").exists() and (not getattr(args, 'force_rerun', False)):
            print(f"Skip existing: {exp_dir}")
            continue
        elif (output_dir / "mask.torch").exists():
            shutil.rmtree(output_dir, ignore_errors=True)

        print(f"Processing: {image_path}")

        pil_image = Image.open(image_path).convert("RGB")
        rgb_np = np.array(pil_image)

        # Get phrases - either from input_dominant, VLM-filtered file, or RAM++
        if use_input_dominant_phrases:
            # Load phrases from input_dominant_result.json (from input_get_dominant mode)
            input_dominant_path = exp_dir / 'images' / '0' / 'vlm_filtering' / 'input_dominant_result.json'
            if input_dominant_path.exists():
                with open(input_dominant_path, 'r') as f:
                    dominant_data = json.load(f)
                detected_phrases = []
                if dominant_data.get('detailed_description'):
                    detected_phrases.append(dominant_data['detailed_description'])
                if dominant_data.get('dominant_category'):
                    detected_phrases.append(dominant_data['dominant_category'])
                print(f"Loaded input_dominant phrases: {detected_phrases}")
            else:
                raise FileNotFoundError(f"input_dominant_result.json not found at {input_dominant_path}. Run input_get_dominant mode first.")
        elif use_vlm_filtered_phrases:
            # Load pre-filtered phrases from VLM filtering output
            filtered_phrases_path = exp_dir / stem_name / 'vlm_filtering' / 'dominant_category.json'
            if filtered_phrases_path.exists():
                with open(filtered_phrases_path, 'r') as f:
                    vlm_data = json.load(f)
                vlm_dominant_category = vlm_data.get('dominant_category')
                vlm_detailed_dominant_category = vlm_data.get('detailed_dominant_category')
                # Use both dominant and detailed categories as phrases (VLM will handle duplicates)
                detected_phrases = []
                if vlm_dominant_category:
                    detected_phrases.append(vlm_dominant_category)
                if vlm_detailed_dominant_category:
                    detected_phrases.append(vlm_detailed_dominant_category)
                print(f"Loaded VLM-filtered phrases: {detected_phrases}")
            else:
                print(f"[WARN] VLM-filtered phrases not found at {filtered_phrases_path}. Falling back to RAM++.")
                print(f"       Run VLM filtering first (step 11, s11_prompt_filtering) to generate filtered phrases.")
                use_vlm_filtered_phrases = False  # Fall back to RAM++ for this scene

        if not use_input_dominant_phrases and not use_vlm_filtered_phrases:
            # Run RAM++ for tag detection
            detected_phrases = []
            with torch.no_grad():
                img = ram_trsf(copy.deepcopy(pil_image))
                img = img.unsqueeze(0).to("cuda")
                tags = inference_ram(img, ram_pp)
                tags = [t.strip() for t in tags[0].split("|")]
                detected_phrases.extend(tags)
            detected_phrases = list(set(detected_phrases))
            print(f"Detected RAM++ Phrases ({len(detected_phrases)}): {detected_phrases}")

            # VLM filtering on RAM++ phrases
            if vlm_filter is not None and len(detected_phrases) > 0:
                vlm_save_dir = output_dir / "vlm_filtering"
                vlm_save_dir.mkdir(parents=True, exist_ok=True)

                # Save raw RAM++ phrases
                with open(vlm_save_dir / "rampp_raw_phrases.json", 'w') as f:
                    json.dump(detected_phrases, f, indent=4)

                print(f"  Running VLM filtering on {len(detected_phrases)} RAM++ phrases...")
                try:
                    filtered_phrases, debug_info = vlm_filter.filter_input_prompts_v2(
                        detected_phrases,
                        image_path=image_path,
                        save_dir=vlm_save_dir,
                    )
                    print(f"  VLM filtered: {len(detected_phrases)} → {len(filtered_phrases)} phrases")
                    print(f"  Filtered phrases: {filtered_phrases}")

                    # Save filtering results
                    with open(vlm_save_dir / "filtered_phrases.json", 'w') as f:
                        json.dump(filtered_phrases, f, indent=4)
                    with open(vlm_save_dir / "filtering_debug.json", 'w') as f:
                        json.dump(debug_info, f, indent=2, default=str)
                    with open(vlm_save_dir / "filtering_summary.json", 'w') as f:
                        json.dump({
                            "raw_count": len(detected_phrases),
                            "filtered_count": len(filtered_phrases),
                            "raw_phrases": detected_phrases,
                            "filtered_phrases": filtered_phrases,
                            "removed_phrases": [p for p in detected_phrases if p not in filtered_phrases],
                        }, f, indent=2)

                    detected_phrases = filtered_phrases
                except Exception as e:
                    import traceback
                    print(f"  [WARN] VLM filtering failed, using raw RAM++ phrases: {e}")
                    traceback.print_exc()
                    with open(vlm_save_dir / "filtering_error.json", 'w') as f:
                        json.dump({"error": str(e)}, f, indent=2)

        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "detected_phrases.json", 'w') as f:
            json.dump(detected_phrases, f, indent=4)

        if getattr(args, 'only_phrase_detects', False):
            continue

        phrases = detected_phrases

        if use_article:
            phrases = [f"a {p}" for p in phrases]
            print(f"Using article prefix: {phrases[:3]}...")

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

        all_masks = torch.from_numpy(instance_mask).unsqueeze(0).to(torch.uint8)

        sorted_indices = sorted(mask_areas_original, key=mask_areas_original.get, reverse=True)

        print(f"Detected {len(sorted_indices)} instances, sorted by size (largest first):"[:80])
        for idx in sorted_indices[:5]:
            area = mask_areas_original[idx]
            phrase = instance_phrases[idx]
            print(f"  ID {idx}: {phrase} (area: {area} px)")

        # --- Inverse DINO validity filtering ---
        # Empty masks that overlap heavily with the DINO validity region
        # (= where content changed = Gemini inpainted) are likely hallucinated.
        # Masks with high overlap are rejected.
        if use_dino_validity and len(raw_masks) > 0:
            dino_validity_path = exp_dir / 'gemini_empty_img' / '0_depths' / f'dino_validity_mask_thrs{dino_validity_threshold}.jpg'
            if dino_validity_path.exists():
                validity_img = cv2.imread(str(dino_validity_path), cv2.IMREAD_GRAYSCALE)
                validity_mask = (validity_img > 128).astype(np.uint8)

                # Resize if needed
                if validity_mask.shape != instance_mask.shape:
                    h_m, w_m = instance_mask.shape
                    validity_mask = cv2.resize(validity_mask, (w_m, h_m), interpolation=cv2.INTER_NEAREST)

                # Save pre-filter viz
                visualize_individual_masks(
                    raw_masks, instance_phrases,
                    output_dir / "mask_viz_indiv_before_dino_filter.jpg",
                    target_width=256, grid_columns=10,
                )

                keep_ids = []
                rejected_ids = []
                print(f"  Inverse DINO validity filtering (reject if overlap >= {dino_overlap_threshold}):")
                for inst_id, mask in raw_masks.items():
                    mask_bool = mask > 0 if mask.dtype != bool else mask
                    mask_area = mask_bool.sum()
                    if mask_area == 0:
                        rejected_ids.append(inst_id)
                        continue
                    overlap = np.logical_and(mask_bool, validity_mask > 0).sum()
                    overlap_ratio = overlap / mask_area
                    phrase = instance_phrases.get(inst_id, f"ID:{inst_id}")
                    if overlap_ratio >= dino_overlap_threshold:
                        print(f"    [REJECT] ID {inst_id}: {phrase} - validity_overlap={overlap_ratio*100:.1f}%")
                        rejected_ids.append(inst_id)
                    else:
                        print(f"    [KEEP]   ID {inst_id}: {phrase} - validity_overlap={overlap_ratio*100:.1f}%")
                        keep_ids.append(inst_id)

                print(f"  DINO filtering: {len(keep_ids)} kept, {len(rejected_ids)} rejected")

                if keep_ids:
                    # Re-index
                    keep_sorted = sorted(keep_ids, key=lambda x: mask_areas_original.get(x, 0), reverse=True)
                    old_to_new = {old: new for new, old in enumerate(keep_sorted, start=1)}
                    new_mask = np.zeros_like(instance_mask)
                    for old, new in old_to_new.items():
                        new_mask[instance_mask == old] = new
                    instance_mask = new_mask
                    instance_phrases = {old_to_new[old]: instance_phrases[old] for old in keep_ids if old in instance_phrases}
                    raw_masks = {old_to_new[old]: raw_masks[old] for old in keep_ids if old in raw_masks}
                    mask_areas_original = {old_to_new[old]: mask_areas_original[old] for old in keep_ids if old in mask_areas_original}
                else:
                    h_m, w_m = instance_mask.shape
                    instance_mask = np.zeros((h_m, w_m), dtype=np.int32)
                    instance_phrases = {}
                    raw_masks = {}
                    mask_areas_original = {}
            else:
                print(f"  [WARN] DINO validity mask not found: {dino_validity_path}, skipping")

        instance_viz = get_instance_imgs(rgb_np, instance_mask, instance_phrases)

        # Save visualization
        h, w = instance_viz.shape[:2]
        smaller_side = 576
        scale = smaller_side / min(h, w)
        img_h, img_w = int(h * scale), int(w * scale)

        instance_viz_resized = cv2.resize(instance_viz, (img_w, img_h))
        cv2.imwrite(str(output_dir / "mask_viz.jpg"), cv2.cvtColor(instance_viz_resized, cv2.COLOR_RGB2BGR))

        visualize_individual_masks(
            raw_masks,
            instance_phrases,
            output_dir / "mask_viz_indiv.jpg",
            target_width=256,
            grid_columns=10,
        )

        raw_masks_torch = {k: torch.from_numpy(v) for k, v in raw_masks.items()}

        phrases_compat = [[instance_phrases]]

        save_dict = {
            'instance_masks': all_masks,
            'phrases': phrases_compat,
            'sorted_indices': sorted_indices,
            'raw_masks': raw_masks_torch,
        }

        save_path = output_dir / "mask.torch"
        torch.save(save_dict, save_path)

        print(f"Saved masks to {save_path}")

    print("Done.")


if __name__ == "__main__":
    run()
