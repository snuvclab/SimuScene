"""
OpenAI VLM-based Object Filtering Module

Filters invalid masks using VLM:
1. Subparts of other objects / scene-level objects (wall, living room, etc.)
2. Phrases corresponding to lifted objects in empty image (if provided)

All filtering decisions are made by VLM - no heuristic pre-filtering.
"""



import sys
import json
import base64
import cv2
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import List, Dict, Set, Tuple, Optional
from tqdm import tqdm
import torch
from simuscene.common.vlm_client import OpenAIChatCompat

from simuscene.preprocess._common import get_scene_dirs



@dataclass
class BoundingBox:
    """Bounding box representation"""
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float = 1.0

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)


@dataclass
class DetectedObject:
    """Represents a detected object in the scene"""
    id: int
    bbox: BoundingBox
    description: str
    confidence: float
    mask: Optional[np.ndarray] = None


class VLMFilteringModule:
    """VLM-based filtering using OpenAI GPT-Vision"""

    def __init__(self, model: str = "gpt-5.2"):
        self.client = OpenAIChatCompat()  # backend from env VLM_BACKEND (claude|codex|qwen|openai|auto)
        self.model = model

    def encode_image(self, image: np.ndarray) -> str:
        """Encode image to base64 for API"""
        _, buffer = cv2.imencode(".png", image)
        return base64.b64encode(buffer).decode("utf-8")

    def create_annotated_image(self, image: np.ndarray, detected_objects: List[DetectedObject]) -> np.ndarray:
        """Create annotated image with bounding boxes and IDs"""
        annotated = image.copy()

        def generate_distinct_colors(n):
            import colorsys
            colors = []
            for i in range(n):
                hue = i / n
                saturation, value = 0.9, 0.9
                rgb = colorsys.hsv_to_rgb(hue, saturation, value)
                colors.append((int(rgb[2] * 255), int(rgb[1] * 255), int(rgb[0] * 255)))
            return colors

        # Larger font settings
        FONT_SCALE = 1.0
        FONT_THICKNESS = 2
        ID_FONT_SCALE = 1.5
        ID_FONT_THICKNESS = 3

        bbox_colors = generate_distinct_colors(len(detected_objects))
        for i, obj in enumerate(detected_objects):
            color = bbox_colors[i]
            x1, y1, x2, y2 = map(int, [obj.bbox.x1, obj.bbox.y1, obj.bbox.x2, obj.bbox.y2])
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 4)

            # Label text - put INSIDE the bbox to avoid cropping
            label = f"{obj.id}: {obj.description}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, FONT_THICKNESS)[0]

            # Position label inside bbox at top-left with padding
            label_x = x1 + 5
            label_y = y1 + label_size[1] + 10  # Inside bbox, below top edge

            # Draw label background for readability
            cv2.rectangle(annotated,
                         (label_x - 2, label_y - label_size[1] - 5),
                         (label_x + label_size[0] + 2, label_y + 5),
                         (255, 255, 255), -1)
            cv2.putText(annotated, label, (label_x, label_y),
                        cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, (0, 0, 0), FONT_THICKNESS)

            # Draw large ID in center
            center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
            id_text = str(obj.id)
            id_size = cv2.getTextSize(id_text, cv2.FONT_HERSHEY_SIMPLEX, ID_FONT_SCALE, ID_FONT_THICKNESS)[0]
            circle_radius = max(id_size[0], id_size[1]) // 2 + 12
            cv2.circle(annotated, (center_x, center_y), circle_radius, color, -1)
            cv2.circle(annotated, (center_x, center_y), circle_radius, (0, 0, 0), 3)
            cv2.putText(annotated, id_text,
                       (center_x - id_size[0] // 2, center_y + id_size[1] // 2),
                       cv2.FONT_HERSHEY_SIMPLEX, ID_FONT_SCALE, (0, 0, 0), ID_FONT_THICKNESS)
        return annotated

    def filter_all_by_vlm(
        self,
        image: np.ndarray,
        detected_objects: List[DetectedObject],
        phrases: Dict[int, str],
        empty_image: Optional[np.ndarray] = None,
        empty_phrases: Optional[Dict[int, str]] = None,
        mask_viz: Optional[np.ndarray] = None,
        empty_filter_result: Optional[np.ndarray] = None,
        empty_filter_info: Optional[Dict] = None,
        save_dir: Optional[Path] = None,
    ) -> Tuple[Set[int], Set[int], Dict]:
        """
        Use VLM to filter ALL objects in a single call.

        Args:
            image: Input image
            detected_objects: List of detected objects
            phrases: Dict mapping ID to phrase
            empty_image: Optional empty scene image (for lifted object filtering)
            empty_phrases: Optional phrases from empty image
            mask_viz: Optional mask visualization image to concatenate
            empty_filter_result: Optional VLM filter result from empty image filtering
            empty_filter_info: Optional dict with 'keep' and 'filter' lists from empty image VLM filtering
            save_dir: Optional directory to save debug outputs (prompt + image before API call)

        Returns:
            valid_ids: IDs that should be kept
            invalid_ids: IDs that should be filtered
            debug_info: Debug information from VLM
        """
        if not detected_objects:
            return set(), set(), {}

        # Debug: print image dimensions
        print(f"  Input image shape: {image.shape}")

        # Create annotated image
        annotated = self.create_annotated_image(image, detected_objects)
        print(f"  Annotated image shape: {annotated.shape}")

        img_h, img_w = image.shape[:2]

        # Build layout description for VLM prompt
        layout_parts = []

        # Check if we have 4 images (original, annotated, mask_viz, empty_filter_result) -> use 2x2 grid
        has_4_images = mask_viz is not None and empty_filter_result is not None

        if has_4_images:
            # 2x2 grid layout:
            # | Original (top-left)     | Annotated (top-right)        |
            # | Mask Viz (bottom-left)  | Empty Filter (bottom-right)  |
            print(f"  Using 2x2 grid layout for 4 images")

            # Resize all images to same size
            target_h, target_w = img_h, img_w

            # Resize annotated to match original
            annotated_resized = cv2.resize(annotated, (target_w, target_h))

            # Resize mask_viz
            mask_viz_resized = cv2.resize(mask_viz, (target_w, target_h))

            # Resize empty_filter_result
            efr_resized = cv2.resize(empty_filter_result, (target_w, target_h))

            # Create top row: original | annotated
            top_row = np.concatenate([image, annotated_resized], axis=1)
            # Create bottom row: mask_viz | empty_filter_result
            bottom_row = np.concatenate([mask_viz_resized, efr_resized], axis=1)
            # Combine rows
            combined = np.concatenate([top_row, bottom_row], axis=0)

            layout_parts.append("TOP-LEFT: Original input image - the scene you are analyzing")
            layout_parts.append("TOP-RIGHT: Annotated image - bounding boxes with IDs for each detected object")
            layout_parts.append("BOTTOM-LEFT: Mask visualization - colored segmentation masks showing object regions")
            layout_parts.append("BOTTOM-RIGHT: Empty image filter result - objects that REMAIN in the scene after lifting (background elements)")

            print(f"  Combined 2x2 grid shape: {combined.shape}")

        else:
            # Standard layout for 2-3 images
            # Determine concat direction based on aspect ratio
            # Landscape (width > height) -> vertical concat (stack top-bottom) -> more square result
            # Portrait (height > width) -> horizontal concat (stack left-right) -> more square result
            is_landscape = img_w > img_h
            concat_direction = "vertical" if is_landscape else "horizontal"
            print(f"  Image aspect: {'landscape' if is_landscape else 'portrait'} -> {concat_direction} concat")

            if concat_direction == "vertical":
                # Vertical concat: stack images top to bottom
                if image.shape[1] != annotated.shape[1]:
                    print(f"  Warning: width mismatch, resizing annotated")
                    annotated = cv2.resize(annotated, (image.shape[1], annotated.shape[0]))
                combined = np.concatenate([image, annotated], axis=0)
                layout_parts.append("TOP: Original input image - the scene you are analyzing")
                layout_parts.append("BOTTOM: Annotated image - bounding boxes with IDs for each detected object")
                print(f"  Combined image shape (after vertical concat): {combined.shape}")
            else:
                # Horizontal concat: stack images left to right
                if image.shape[0] != annotated.shape[0]:
                    print(f"  Warning: height mismatch, resizing annotated")
                    annotated = cv2.resize(annotated, (annotated.shape[1], image.shape[0]))
                combined = np.concatenate([image, annotated], axis=1)
                layout_parts.append("LEFT: Original input image - the scene you are analyzing")
                layout_parts.append("RIGHT: Annotated image - bounding boxes with IDs for each detected object")
                print(f"  Combined image shape (after horizontal concat): {combined.shape}")

            # Add mask_viz if provided (but no empty_filter_result)
            if mask_viz is not None:
                print(f"  Mask viz shape: {mask_viz.shape}")
                viz_h, viz_w = mask_viz.shape[:2]

                if concat_direction == "vertical":
                    target_w = combined.shape[1]
                    scale = target_w / viz_w
                    new_h = int(viz_h * scale)
                    mask_viz_resized = cv2.resize(mask_viz, (target_w, new_h))
                    combined = np.concatenate([combined, mask_viz_resized], axis=0)
                    layout_parts.append("FURTHER BELOW: Mask visualization - colored segmentation masks showing object regions")
                else:
                    target_h = combined.shape[0]
                    scale = target_h / viz_h
                    new_w = int(viz_w * scale)
                    mask_viz_resized = cv2.resize(mask_viz, (new_w, target_h))
                    combined = np.concatenate([combined, mask_viz_resized], axis=1)
                    layout_parts.append("FURTHER RIGHT: Mask visualization - colored segmentation masks showing object regions")

                print(f"  Mask viz resized shape: {mask_viz_resized.shape}")
                print(f"  Combined image shape (after mask_viz concat): {combined.shape}")

            # Add empty filter result if provided (but no mask_viz)
            elif empty_filter_result is not None:
                print(f"  Empty filter result shape: {empty_filter_result.shape}")
                efr_h, efr_w = empty_filter_result.shape[:2]

                if concat_direction == "vertical":
                    target_w = combined.shape[1]
                    scale = target_w / efr_w
                    new_h = int(efr_h * scale)
                    efr_resized = cv2.resize(empty_filter_result, (target_w, new_h))
                    combined = np.concatenate([combined, efr_resized], axis=0)
                    layout_parts.append("FURTHER BELOW: Empty image filter result - objects that REMAIN after lifting (background elements)")
                else:
                    target_h = combined.shape[0]
                    scale = target_h / efr_h
                    new_w = int(efr_w * scale)
                    efr_resized = cv2.resize(empty_filter_result, (new_w, target_h))
                    combined = np.concatenate([combined, efr_resized], axis=1)
                    layout_parts.append("FURTHER RIGHT: Empty image filter result - objects that REMAIN after lifting (background elements)")

                print(f"  Empty filter result resized shape: {efr_resized.shape}")
                print(f"  Combined image shape (after empty_filter_result concat): {combined.shape}")

        # Build layout description string
        layout_description = "\n".join([f"  - {part}" for part in layout_parts])

        # Resize combined image if larger side exceeds 2560 (for API efficiency)
        MAX_COMBINED_SIDE = 2560
        comb_h, comb_w = combined.shape[:2]
        if max(comb_h, comb_w) > MAX_COMBINED_SIDE:
            scale = MAX_COMBINED_SIDE / max(comb_h, comb_w)
            new_h, new_w = int(comb_h * scale), int(comb_w * scale)
            print(f"  Resizing combined image from ({comb_h}, {comb_w}) to ({new_h}, {new_w}) for API")
            combined = cv2.resize(combined, (new_w, new_h))

        b64_image = self.encode_image(combined)

        # Build detection list with bbox info and mask area
        detection_lines = []
        for obj in detected_objects:
            bbox = obj.bbox
            bbox_str = f"bbox=[{int(bbox.x1)},{int(bbox.y1)},{int(bbox.x2)},{int(bbox.y2)}]"
            # Use actual mask area if available, otherwise use bbox area
            if obj.mask is not None:
                mask_area = int(obj.mask.sum())
            else:
                mask_area = int(bbox.width * bbox.height)
            detection_lines.append(f"  ID {obj.id}: \"{obj.description}\" {bbox_str} mask_area={mask_area}px")
        detection_str = "\n".join(detection_lines)

        # Build empty image info if available
        empty_info = ""
        if empty_phrases:
            empty_phrases_str = "\n".join([f"  - {v}" for v in empty_phrases.values()])
            empty_info = f"""
EMPTY IMAGE DETECTIONS (objects visible after removal - these indicate what was BEHIND removed objects):
{empty_phrases_str}

If an object in the main image matches something detected in the empty image, it may indicate
that object was removed/lifted and we're now seeing what was behind it."""

        if empty_filter_result is not None or empty_filter_info is not None:
            empty_info += """

EMPTY IMAGE FILTER RESULT (shown in the visual input):
The "Empty image VLM filter result" shows objects that REMAINED valid after filtering the empty scene.
These are objects that exist in the scene AFTER some objects were removed/lifted.
If you see similar objects in both the main image and this filter result, those objects may be
background elements that were revealed after lifting foreground objects - consider filtering them."""

        # Add detailed filter info if available
        if empty_filter_info is not None:
            kept_items = empty_filter_info.get('keep', [])
            filtered_items = empty_filter_info.get('filter', [])

            if kept_items:
                kept_str = "\n".join([f"  - ID {item['id']}: {item.get('reason', 'N/A')}" for item in kept_items])
                empty_info += f"""

OBJECTS KEPT IN EMPTY IMAGE (these are background elements revealed after lifting):
{kept_str}

IMPORTANT: If any object in the main image has similar description/location to these kept empty-image objects,
it likely means that object was REVEALED after lifting - consider filtering it from main image."""

            if filtered_items:
                filtered_str = "\n".join([f"  - ID {item['id']}: {item.get('reason', 'N/A')}" for item in filtered_items])
                empty_info += f"""

OBJECTS FILTERED FROM EMPTY IMAGE (already removed as invalid):
{filtered_str}"""

        system_prompt = """You are an expert at filtering object detections for 3D reconstruction.

Your task: Decide which detected objects should be KEPT (valid for 3D lifting) or FILTERED OUT (invalid).

FILTER OUT these types of objects:
1. SCENE-LEVEL elements: floor, wall, ceiling, room, background, ground, sky, building exterior
   - These are not individual objects but parts of the environment
   - This includes thin/flat coverings that span an ENTIRE structural surface (floor, wall, or ceiling)
   - If a detected object is essentially a surface layer covering the whole floor/wall/ceiling (e.g., wall-to-wall carpet, wallpaper, floor tiling), treat it as part of the environment
   - However, KEEP partial coverings that only occupy a portion of a surface and exist as independent, placeable objects (e.g., an area rug on a floor, a tapestry on a wall)
2. SUBPARTS of other detected objects:
   - If "table" is detected, filter out "table leg", "table surface", etc.
   - If "chair" is detected, filter out "chair arm", "chair back", etc.
   - Look at the full list to identify parent-child relationships
   - USE BBOX INFO: If object A's bbox is mostly contained within object B's bbox, A may be a subpart of B
   - Smaller area objects that overlap with larger objects are likely subparts
3. NON-PHYSICAL detections: shadows, reflections, light effects
4. OVERLY ABSTRACT: "area", "space", "section", "part"

KEEP these types of objects:
1. HOLDER/CONTAINER objects that hold other items - these are STATIC and should ALWAYS be kept:
   - shelf, bookshelf, wall shelf, mounted shelf, floating shelf
   - rack, wall rack, storage rack
   - cabinet, cupboard, wardrobe, closet
   - These objects hold other items and are valid standalone 3D objects
2. FURNITURE: table, chair, sofa, bed, desk (these are valid even if large)
3. DISTINCT OBJECTS: appliances, lamps, plants, decorations, electronics
4. STANDALONE items that can be independently reconstructed in 3D

IMPORTANT GUIDELINES:
- Be CONSERVATIVE - when in doubt, KEEP the object (we want dense reconstruction)
- Keep at least 1-2 objects if possible
- "shelf", "rack", "bookshelf", "wall shelf" are VALID furniture, NOT scene-level
- Even if attached to wall, shelf/rack is still a valid object (not part of wall)
- Only filter objects that are CLEARLY problematic

Output strictly as JSON:
{
  "keep": [{"id": int, "reason": str}],
  "filter": [{"id": int, "reason": str}],
  "reasoning": str
}"""

        user_prompt = f"""Analyze ALL detected objects and decide which to keep or filter.

VISUAL INPUT LAYOUT:
{layout_description}

The annotated image shows bounding boxes with colored borders around each detected object.
Each object has a label "ID: description" inside its bounding box, and a large ID number in the center.

DETECTED OBJECTS (with bbox=[x1,y1,x2,y2] coordinates and area in pixels):
Use the bbox info to identify subparts - if one object's bbox is mostly inside another's, it's likely a subpart.
{detection_str}
{empty_info}

For EACH object, decide if it should be kept (valid 3D object) or filtered (scene-level/subpart/invalid).
Be conservative - prefer to KEEP objects when uncertain.
Remember: shelves, racks, and storage furniture should be KEPT even if wall-mounted.

Return JSON with 'keep', 'filter', and 'reasoning'."""

        # Save debug info before API call
        if save_dir:
            save_dir.mkdir(parents=True, exist_ok=True)
            # Save the combined image that will be sent to VLM
            img_path = save_dir / "vlm_request_image.jpg"
            # Ensure image is valid (H, W, C) with reasonable dimensions
            if combined.ndim == 3 and combined.shape[0] > 1 and combined.shape[1] > 1:
                success = cv2.imwrite(str(img_path), combined)
                if success:
                    print(f"  Saved VLM request image: {img_path} (shape: {combined.shape})")
                else:
                    print(f"  Warning: Failed to save VLM request image")
            else:
                print(f"  Warning: Invalid image shape for saving: {combined.shape}")
            # Save the prompts
            with open(save_dir / "vlm_request_prompt.txt", "w") as f:
                f.write("=== SYSTEM PROMPT ===\n")
                f.write(system_prompt)
                f.write("\n\n=== USER PROMPT ===\n")
                f.write(user_prompt)
            print(f"Saved debug info to {save_dir}")

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{b64_image}"}
                            }
                        ],
                    },
                ],
                reasoning_effort="medium",
            )
            raw = response.choices[0].message.content.strip()
            print(f"VLM filter response:\n{raw}")

            # Parse JSON - handle markdown code blocks
            json_str = raw
            if "```json" in json_str:
                json_str = json_str.split("```json")[1].split("```")[0]
            elif "```" in json_str:
                json_str = json_str.split("```")[1].split("```")[0]

            result = json.loads(json_str.strip())

            valid_ids = {item["id"] for item in result.get("keep", [])}
            invalid_ids = {item["id"] for item in result.get("filter", [])}
            reasoning = result.get("reasoning", "")

            print(f"\nVLM reasoning: {reasoning}")
            print(f"Keep IDs: {valid_ids}")
            print(f"Filter IDs: {invalid_ids}")

            debug_info = {
                "keep": result.get("keep", []),
                "filter": result.get("filter", []),
                "reasoning": reasoning,
                "raw_response": raw,
            }

            return valid_ids, invalid_ids, debug_info

        except Exception as e:
            print(f"[Warning] VLM filtering failed: {e}")
            import traceback
            traceback.print_exc()
            # On failure, keep all objects (be conservative)
            all_ids = {obj.id for obj in detected_objects}
            return all_ids, set(), {"error": str(e)}

    def filter_objects(
        self,
        image: np.ndarray,
        detected_objects: List[DetectedObject],
        phrases: Dict[int, str],
        empty_image: Optional[np.ndarray] = None,
        empty_phrases: Optional[Dict[int, str]] = None,
        mask_viz: Optional[np.ndarray] = None,
        empty_filter_result: Optional[np.ndarray] = None,
        empty_filter_info: Optional[Dict] = None,
        save_dir: Optional[Path] = None,
    ) -> Tuple[Set[int], Set[int], Dict]:
        """
        Main filtering function - uses VLM for all decisions.

        Args:
            image: Input image
            detected_objects: List of detected objects
            phrases: Dict mapping ID to phrase
            empty_image: Optional empty scene image
            empty_phrases: Optional phrases from empty image
            mask_viz: Optional mask visualization image
            empty_filter_result: Optional VLM filter result from empty image filtering
            empty_filter_info: Optional dict with 'keep' and 'filter' lists from empty image VLM filtering
            save_dir: Optional directory to save debug outputs

        Returns:
            valid_ids: IDs to keep
            filtered_ids: IDs to filter out
            debug_info: Debug information dict
        """
        print(f"\n[VLM Filtering] Processing {len(detected_objects)} objects...")

        # Single VLM call to filter all objects
        valid_ids, filtered_ids, debug_info = self.filter_all_by_vlm(
            image=image,
            detected_objects=detected_objects,
            phrases=phrases,
            empty_image=empty_image,
            empty_phrases=empty_phrases,
            mask_viz=mask_viz,
            empty_filter_result=empty_filter_result,
            empty_filter_info=empty_filter_info,
            save_dir=save_dir,
        )

        # Handle any objects not classified by VLM (keep them to be conservative)
        all_ids = {obj.id for obj in detected_objects}
        classified_ids = valid_ids | filtered_ids
        unclassified = all_ids - classified_ids
        if unclassified:
            print(f"  Keeping unclassified objects: {[phrases.get(i, i) for i in unclassified]}")
            valid_ids |= unclassified

        print(f"\n[Result] Valid: {len(valid_ids)}, Filtered: {len(filtered_ids)}")
        print(f"  Valid phrases: {[phrases.get(i, i) for i in valid_ids]}")
        print(f"  Filtered phrases: {[phrases.get(i, i) for i in filtered_ids]}")

        # Save debug outputs
        if save_dir:
            save_dir.mkdir(parents=True, exist_ok=True)
            with open(save_dir / "vlm_filter_debug.json", "w") as f:
                json.dump(debug_info, f, indent=2, default=str)

            # Save annotated images
            valid_objects = [obj for obj in detected_objects if obj.id in valid_ids]
            if valid_objects:
                valid_annotated = self.create_annotated_image(image, valid_objects)
                print(f"  Saving vlm_filter_result.jpg with shape: {valid_annotated.shape}")
                cv2.imwrite(str(save_dir / "vlm_filter_result.jpg"), valid_annotated)

            # Save pre-filter annotated image
            all_annotated = self.create_annotated_image(image, detected_objects)
            print(f"  Saving vlm_filter_input.jpg with shape: {all_annotated.shape}")
            cv2.imwrite(str(save_dir / "vlm_filter_input.jpg"), all_annotated)

        return valid_ids, filtered_ids, debug_info


def save_filter_ids(path: Path, ids: Set[int]) -> None:
    """Save filter IDs to a text file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        for id_ in sorted(ids):
            f.write(f"{id_}\n")


def load_mask_data(mask_path: Path) -> Tuple[Dict[int, str], torch.Tensor]:
    """Load mask data from torch file."""
    try:
        mask_info = torch.load(mask_path, weights_only=False, map_location='cpu')
    except TypeError:
        mask_info = torch.load(mask_path, map_location='cpu')

    # Handle different mask formats
    if 'phrases' in mask_info:
        if isinstance(mask_info['phrases'], dict):
            phrases = mask_info['phrases']
        else:
            phrases = mask_info['phrases'][0][0]  # Original format
    else:
        phrases = {}

    if 'instance_masks' in mask_info:
        if isinstance(mask_info['instance_masks'], torch.Tensor):
            all_masks = mask_info['instance_masks']
        else:
            all_masks = mask_info['instance_masks'][0]
    else:
        all_masks = None

    return phrases, all_masks


def build_detected_objects(
    phrases: Dict[int, str],
    all_masks: torch.Tensor
) -> List[DetectedObject]:
    """Build DetectedObject list from phrases and masks."""
    detected_objects = []

    for pk in sorted(phrases.keys()):
        if pk == 0:
            continue  # skip background

        phrase = phrases[pk]
        mask = (all_masks == pk).cpu().numpy().astype(np.bool_)

        if mask.sum() == 0:
            continue

        # Get bounding box
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        if not rows.any() or not cols.any():
            continue

        h_min, h_max = np.where(rows)[0][[0, -1]]
        w_min, w_max = np.where(cols)[0][[0, -1]]

        bbox = BoundingBox(
            x1=float(w_min), y1=float(h_min),
            x2=float(w_max), y2=float(h_max),
            confidence=1.0
        )

        obj = DetectedObject(
            id=int(pk) if isinstance(pk, (int, np.integer)) else pk.item(),
            description=phrase,
            confidence=1.0,
            bbox=bbox,
            mask=mask
        )
        detected_objects.append(obj)

    return detected_objects


def filter_ids_by_vlm(
    data_dir: Path,
    mesh_dir: Path,
    mask_path: Path,
    save: bool = True,
    empty_image_mode: bool = False,
) -> Tuple[Set[int], Set[int]]:
    """
    Filter object IDs using VLM.

    Args:
        data_dir: Directory containing image data
        mesh_dir: Directory to save filter_ids.txt
        mask_path: Path to mask.torch file
        save: Whether to save results
        empty_image_mode: If True, process empty image instead of main image

    Returns:
        valid_ids: IDs to keep
        filtered_ids: IDs to filter out
    """
    # Load mask data
    phrases, all_masks = load_mask_data(mask_path)
    if not phrases or all_masks is None:
        print(f"Warning: Could not load mask data from {mask_path}")
        return set(), set()

    # Squeeze extra dimensions from mask (e.g., [1, H, W] -> [H, W])
    while all_masks.ndim > 2:
        all_masks = all_masks.squeeze(0)
        print(f"Squeezed mask dimension, new shape: {all_masks.shape}")

    print(f"Loaded {len(phrases)} phrases from {mask_path}")
    print(f"Mask shape: {all_masks.shape}")
    print(f"Phrases: {phrases}")

    # Determine image path and load image
    if empty_image_mode:
        # Use empty image
        empty_img_dir = data_dir / 'gemini_empty_img' / '0'
        if not empty_img_dir.exists():
            print(f"Warning: Empty image directory not found: {empty_img_dir}")
            return set(), set()

        # Look for filled.png specifically (the cleaned/empty image output)
        img_path = empty_img_dir / 'filled.png'
        if not img_path.exists():
            # Fallback: try first image, but skip _input_resized.png (raw input)
            img_files = sorted([
                f for f in empty_img_dir.glob("*.png")
                if not f.name.startswith("_")
            ])
            if not img_files:
                img_files = sorted([
                    f for f in empty_img_dir.glob("*.jpg")
                    if not f.name.startswith("_")
                ])
            if not img_files:
                print(f"Warning: No images found in {empty_img_dir}")
                return set(), set()
            img_path = img_files[0]
        print(f"Using empty image: {img_path}")
    else:
        # Use main image
        img_path = data_dir / 'images' / '0' / 'input.png'
        if not img_path.exists():
            # Try masks_sq parent
            img_path = mask_path.parent.parent.parent / 'images' / '0' / 'input.png'
        if not img_path.exists():
            print(f"Warning: Input image not found")
            return set(), set()

    # Load image
    image = cv2.imread(str(img_path))
    if image is None:
        print(f"Warning: Could not load image from {img_path}")
        return set(), set()

    print(f"Loaded image from {img_path}, shape: {image.shape}")

    # Resize image to match mask size if needed
    if all_masks is not None:
        mask_h, mask_w = all_masks.shape[:2]
        img_h, img_w = image.shape[:2]
        print(f"Mask shape: {all_masks.shape}, Image shape: ({img_h}, {img_w})")
        if (img_h, img_w) != (mask_h, mask_w):
            print(f"Resizing image from ({img_h}, {img_w}) to ({mask_h}, {mask_w})")
            image = cv2.resize(image, (mask_w, mask_h))
            print(f"After resize, image shape: {image.shape}")

    # Resize large images so max side <= 2048 (preserves annotation detail)
    MAX_SIDE = 2048
    img_h, img_w = image.shape[:2]
    if max(img_h, img_w) > MAX_SIDE:
        scale = MAX_SIDE / max(img_h, img_w)
        new_h, new_w = int(img_h * scale), int(img_w * scale)
        print(f"Image too large, resizing from ({img_h}, {img_w}) to ({new_h}, {new_w}) (scale: {scale:.3f})")
        image = cv2.resize(image, (new_w, new_h))
        # Also resize mask to match
        if all_masks is not None:
            all_masks = torch.nn.functional.interpolate(
                all_masks.unsqueeze(0).unsqueeze(0).float(),
                size=(new_h, new_w),
                mode='nearest'
            ).squeeze(0).squeeze(0).to(all_masks.dtype)
            print(f"Resized mask to match: {all_masks.shape}")

    # Build detected objects
    detected_objects = build_detected_objects(phrases, all_masks)
    print(f"Built {len(detected_objects)} detected objects")

    # Load mask_viz.jpg if available
    mask_viz = None
    mask_viz_path = mask_path.parent / 'mask_viz.jpg'
    if not mask_viz_path.exists():
        mask_viz_path = mask_path.parent / 'mask_viz.png'
    if mask_viz_path.exists():
        mask_viz = cv2.imread(str(mask_viz_path))
        if mask_viz is not None:
            print(f"Loaded mask viz from {mask_viz_path}, shape: {mask_viz.shape}")
        else:
            print(f"Warning: Could not load mask viz from {mask_viz_path}")
    else:
        print(f"No mask_viz found at {mask_viz_path.parent}")

    # Check for empty image data (for main image mode)
    empty_image = None
    empty_phrases = None
    empty_filter_result = None
    empty_filter_info = None  # Dict with 'keep' and 'filter' lists from VLM filtering

    if not empty_image_mode:
        # empty_mask_dir = data_dir / 'gemini_empty_img' / '0_mask'
        empty_mask_dir = data_dir / 'gemini_empty_img' / '0_mask_vlm_filtered'
        
        
        if empty_mask_dir.exists():
            empty_mask_path = empty_mask_dir / 'mask.torch'
            if empty_mask_path.exists():
                print(f"Found empty image mask at {empty_mask_path}")
                empty_phrases, _ = load_mask_data(empty_mask_path)

                # Load empty image
                empty_img_dir = data_dir / 'gemini_empty_img' / '0'
                if empty_img_dir.exists():
                    img_files = sorted(list(empty_img_dir.glob("*.png")))
                    if not img_files:
                        img_files = sorted(list(empty_img_dir.glob("*.jpg")))
                    if img_files:
                        empty_image = cv2.imread(str(img_files[0]))
                        print(f"Loaded empty image from {img_files[0]}")

            # Load empty filter result (vlm_filter_result.jpg from empty image filtering)
            # Check the vlm_request subdir first, then the parent mask dir
            empty_filter_result_path = empty_mask_dir / 'vlm_request' / 'vlm_filter_result.jpg'
            if not empty_filter_result_path.exists():
                empty_filter_result_path = empty_mask_dir / 'vlm_request' / 'vlm_filter_result.png'
            if not empty_filter_result_path.exists():
                # Directly in the mask dir
                empty_filter_result_path = empty_mask_dir / 'vlm_filter_result.jpg'
            if not empty_filter_result_path.exists():
                empty_filter_result_path = empty_mask_dir / 'vlm_filter_result.png'
            if empty_filter_result_path.exists():
                empty_filter_result = cv2.imread(str(empty_filter_result_path))
                if empty_filter_result is not None:
                    print(f"Loaded empty filter result from {empty_filter_result_path}, shape: {empty_filter_result.shape}")
                else:
                    print(f"Warning: Could not load empty filter result from {empty_filter_result_path}")
            else:
                print(f"No empty filter result found at {empty_mask_dir}")

            # Load empty filter debug info (vlm_filter_debug.json with keep/filter lists)
            empty_filter_debug_path = empty_mask_dir / 'vlm_request' / 'vlm_filter_debug.json'
            if not empty_filter_debug_path.exists():
                empty_filter_debug_path = empty_mask_dir / 'vlm_filter_debug.json'
            if empty_filter_debug_path.exists():
                try:
                    with open(empty_filter_debug_path, 'r') as f:
                        empty_filter_info = json.load(f)
                    print(f"Loaded empty filter debug info from {empty_filter_debug_path}")
                    if 'keep' in empty_filter_info:
                        print(f"  Kept IDs: {[item['id'] for item in empty_filter_info['keep']]}")
                    if 'filter' in empty_filter_info:
                        print(f"  Filtered IDs: {[item['id'] for item in empty_filter_info['filter']]}")
                except Exception as e:
                    print(f"Warning: Could not load empty filter debug info: {e}")
            else:
                print(f"No empty filter debug info found at {empty_mask_dir}")

    # Initialize VLM filter
    vlm_filter = VLMFilteringModule(model="gpt-5.2")

    # Create vlm_request subdirectory under mask directory for VLM debug outputs
    vlm_save_dir = mask_path.parent / 'vlm_request' if save else None

    # Run filtering
    valid_ids, filtered_ids, debug_info = vlm_filter.filter_objects(
        image=image,
        detected_objects=detected_objects,
        phrases=phrases,
        empty_image=empty_image,
        empty_phrases=empty_phrases,
        mask_viz=mask_viz,
        empty_filter_result=empty_filter_result,
        empty_filter_info=empty_filter_info,
        save_dir=vlm_save_dir,
    )

    # Save filter_ids.txt
    if save:
        filter_ids_path = mesh_dir / 'filter_ids.txt'
        save_filter_ids(filter_ids_path, filtered_ids)
        print(f"Saved {len(filtered_ids)} filtered IDs to {filter_ids_path}")

    # Save filtered_mask.torch with filtered IDs removed
    if save and filtered_ids:
        # Re-load full original mask data (preserve all keys/structure)
        orig_data = torch.load(str(mask_path), weights_only=False, map_location='cpu')

        # Filter instance_masks: zero out filtered IDs
        inst_masks = orig_data['instance_masks'].clone()
        for fid in filtered_ids:
            inst_masks[inst_masks == fid] = 0

        # Filter phrases: preserve nested structure if present
        if isinstance(orig_data['phrases'], dict):
            filt_phrases = {k: v for k, v in orig_data['phrases'].items()
                          if k in valid_ids or k == 0}
        else:
            # Nested list format: phrases[0][0] is the dict
            orig_phrase_dict = orig_data['phrases'][0][0]
            filt_phrase_dict = {k: v for k, v in orig_phrase_dict.items()
                              if k in valid_ids or k == 0}
            filt_phrases = [[filt_phrase_dict]]

        # Filter sorted_indices: keep only valid IDs
        filt_sorted = [i for i in orig_data.get('sorted_indices', [])
                      if i in valid_ids]

        # Filter raw_masks: keep only valid IDs
        filt_raw_masks = {}
        if 'raw_masks' in orig_data and orig_data['raw_masks'] is not None:
            filt_raw_masks = {k: v for k, v in orig_data['raw_masks'].items()
                            if k in valid_ids}

        # Build filtered data with same structure
        filtered_data = {
            'instance_masks': inst_masks,
            'phrases': filt_phrases,
            'sorted_indices': filt_sorted,
            'raw_masks': filt_raw_masks,
        }

        filtered_mask_path = mask_path.parent / 'filtered_mask.torch'
        torch.save(filtered_data, filtered_mask_path)

        orig_ids = sorted(orig_data['phrases'][0][0].keys()
                         if not isinstance(orig_data['phrases'], dict)
                         else orig_data['phrases'].keys())
        print(f"Saved filtered mask to {filtered_mask_path}")
        print(f"  Original IDs: {orig_ids}")
        print(f"  Filtered out: {sorted(filtered_ids)}")
        print(f"  Remaining valid: {sorted(valid_ids)}")

    return valid_ids, filtered_ids


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Filter object IDs using OpenAI VLM")
    parser.add_argument("--scene_dir", type=Path, required=True, help="Scene directory")
    parser.add_argument('--data_mode', default='gen_images', choices=['gen_images', 'raw_images'],
                        help='Operation mode')
    parser.add_argument("--empty_image_mode", action="store_true",
                        help="Process empty image instead of main image")
    parser.add_argument("--mask_stem_name", type=str, default='raw_mask',
                        help="Stem name for mask directory (default: raw_mask)")
    parser.add_argument("--mesh_stem_name", type=str, default='meshes/0/sam3d_prefiltered',
                        help="Stem name for mesh directory (default: meshes/0/sam3d_prefiltered)")
    parser.add_argument("--enforce_rerun", action="store_true",
                        help="Force rerun even if filter_ids.txt exists")
    parser.add_argument('--n_gpu', type=int, default=1, help='Number of parallel processes')
    parser.add_argument('--cur_idx', type=int, default=0, help='Current process index')
    args = parser.parse_args()

    # Build experiment directory list
    if args.data_mode not in ('raw_images', 'gen_images'):
        raise ValueError(f"Unknown mode: {args.data_mode}")

    # Use scene_distributor for consistent GPU distribution
    all_exp_dirs = get_scene_dirs(args.scene_dir, args.n_gpu, args.cur_idx, verbose=False)

    # Filter for scenes with required input file
    exp_dir_lists = []
    for exp_dir in all_exp_dirs:
        if (exp_dir / 'images' / '0' / "input.png").exists():
            exp_dir_lists.append(exp_dir)

    assert len(exp_dir_lists) > 0, f"No scenes found to process in {args.scene_dir}"

    print(f"Processing {len(exp_dir_lists)} scenes...")

    for exp_dir in tqdm(exp_dir_lists):
        print(f"\nProcessing {exp_dir.name}...")

        # Determine mask and mesh paths
        if args.empty_image_mode:
            # mask_path = exp_dir / 'gemini_empty_img' / '0_mask' / 'mask.torch'
            # mesh_dir = exp_dir / 'gemini_empty_img' / '0_mask'
            mask_path = exp_dir / 'gemini_empty_img' / '0_mask_vlm_filtered' / 'mask.torch'
            mesh_dir = exp_dir / 'gemini_empty_img' / '0_mask_vlm_filtered'
            
        else:
            mask_path = exp_dir / args.mask_stem_name / 'mask.torch'
            mesh_dir = exp_dir / args.mesh_stem_name

        if not mask_path.exists():
            print(f"Warning: Mask not found at {mask_path}, skipping...")
            continue

        # Check if already processed
        filter_ids_path = mesh_dir / 'filter_ids.txt'
        if filter_ids_path.exists() and not args.enforce_rerun:
            print(f"Filter IDs already exist at {filter_ids_path}, skipping... (use --enforce_rerun)")
            continue

        try:
            valid_ids, filtered_ids = filter_ids_by_vlm(
                data_dir=exp_dir,
                mesh_dir=mesh_dir,
                mask_path=mask_path,
                save=True,
                empty_image_mode=args.empty_image_mode,
            )

            print(f"Results for {exp_dir.name}:")
            print(f"  Valid IDs: {len(valid_ids)}")
            print(f"  Filtered IDs: {len(filtered_ids)}")

        except Exception as e:
            print(f"Error processing {exp_dir}: {e}")
            import traceback
            traceback.print_exc()
            continue

    print("\nFiltering complete.")
