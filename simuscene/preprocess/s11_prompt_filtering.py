"""
VLM-based Prompt Filtering Module (step 11; any vlm_client backend via env VLM_BACKEND)

Four modes:
1. Input image mode (--mode input): Filter RAM++ detected phrases to remove scene-level things,
   subparts, and duplicates
2. Empty image mode (--mode empty): Get single dominant category from empty scene
3. Full mode (--mode full): Combine input filtering + empty image analysis
4. Input get dominant mode (--mode input_get_dominant): Get dominant category from input image
   and generate customized editing prompt to remove everything except the dominant object

Includes RAM++ integration to detect phrases if detected_phrases.json doesn't exist.
"""

import sys
import json
import copy
import base64
import argparse
from pathlib import Path
from typing import List, Dict, Set, Tuple, Optional
from datetime import datetime

import cv2
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from simuscene.common.vlm_client import OpenAIChatCompat

from simuscene.preprocess._common import ckpt_path, get_scene_dirs



# RAM++ checkpoint path
RAM_CKPT_PATH = str(ckpt_path("recognize-anything-plus-model", "ram_plus_swin_large_14m.pth"))

# Max image size for VLM (to save communication cost)
MAX_IMAGE_SIZE = 1536


def load_rampp_model(image_size=384):
    """Load RAM++ model for phrase detection."""
    from ram.models import ram_plus
    from ram import get_transform

    ram_trsf = get_transform(image_size=image_size)
    model = ram_plus(pretrained=RAM_CKPT_PATH, image_size=image_size, vit='swin_l')
    model.eval()

    return model, ram_trsf


def run_rampp_detection(pil_image: Image.Image, ram_model, ram_transform) -> List[str]:
    """Run RAM++ to detect phrases from image."""
    from ram import inference_ram

    with torch.no_grad():
        img = ram_transform(copy.deepcopy(pil_image))
        img = img.unsqueeze(0).to("cuda")
        tags = inference_ram(img, ram_model)
        tags = [t.strip() for t in tags[0].split("|")]

    return list(set(tags))


def resize_image_for_vlm(image: np.ndarray, max_size: int = MAX_IMAGE_SIZE) -> np.ndarray:
    """Resize image so larger side <= max_size."""
    h, w = image.shape[:2]
    if max(h, w) <= max_size:
        return image

    scale = max_size / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    print(f"  Resized image from ({h}, {w}) to ({new_h}, {new_w})")
    return resized


def encode_image_to_base64(image: np.ndarray) -> str:
    """Encode numpy image to base64 string."""
    _, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return base64.b64encode(buffer).decode("utf-8")


def save_communication_log(
    save_dir: Path,
    filename: str,
    system_prompt: str,
    user_prompt: str,
    response: str,
    image_path: Optional[Path] = None,
):
    """Save full communication log to file."""
    save_dir.mkdir(parents=True, exist_ok=True)

    log_content = f"""{'='*80}
COMMUNICATION LOG
Timestamp: {datetime.now().isoformat()}
{'='*80}

=== SYSTEM PROMPT ===
{system_prompt}

=== USER PROMPT ===
{user_prompt}

=== IMAGE ===
{'Attached: ' + str(image_path) if image_path else 'No image attached'}

=== RAW RESPONSE ===
{response}

{'='*80}
"""

    with open(save_dir / filename, "w") as f:
        f.write(log_content)


class PromptFilteringModule:
    """VLM-based prompt filtering using OpenAI GPT."""

    def __init__(self, model: str = "gpt-5.2"):
        self.client = OpenAIChatCompat()  # backend from env VLM_BACKEND (claude|codex|qwen|openai|auto)
        self.model = model

    def filter_input_prompts(
        self,
        phrases: List[str],
        image_path: Optional[Path] = None,
        save_dir: Optional[Path] = None,
        dominant_category: Optional[str] = None,
    ) -> Tuple[List[str], Dict]:
        """
        Mode 1: Filter input image prompts.

        Remove:
        - Scene-level things (floor, wall, ceiling, room, building, etc.)
        - Subparts of other objects (door, handle, leg, surface, etc.)
        - Duplicated prompts (keep only one representative, e.g., shelf vs bookshelf)

        Args:
            phrases: List of detected phrases from RAM++
            image_path: Optional path to input image for visual context
            save_dir: Optional directory to save debug outputs

        Returns:
            filtered_phrases: List of filtered phrases to keep
            debug_info: Debug information dict
        """
        if not phrases:
            return [], {}

        phrases_str = "\n".join([f"  - {p}" for p in phrases])

        system_prompt = """You are an expert at filtering object detection prompts for 3D reconstruction.

Your task: Filter the detected phrases to keep only valid, standalone 3D objects.

FILTER OUT (be conservative - only filter these specific types):
1. SCENE-LEVEL elements: floor, wall, ceiling, room, building, office, house, background, ground, sky, interior, exterior, space, area
2. SUBPARTS of other objects: door, handle, leg, arm, surface, top, back, seat, drawer, panel, frame, base, shelf (if bookshelf also exists)
3. PURE ADJECTIVES/COLORS only: white, black, modern, contemporary, style, design (NOT category nouns)
4. DUPLICATES: If similar items exist (e.g., "shelf" and "bookshelf", or "chair" and "office chair"), keep only the more specific one

KEEP these types (be inclusive):
1. FURNITURE: table, desk, chair, sofa, bed, bookshelf, cabinet, wardrobe, bureau
2. APPLIANCES: computer, monitor, lamp, refrigerator, microwave
3. STANDALONE OBJECTS: plant, decoration, box, bag, book stack, mouse
4. STORAGE: bookcase, shelving unit, rack, file cabinet
5. CATEGORY TERMS that represent physical objects: office supply, equipment, electronics, kitchenware (these ARE reconstructable)

IMPORTANT: Do NOT filter category terms like "office supply", "equipment", "electronics" - these represent actual physical objects that can be reconstructed.

Return JSON:
{
  "keep": ["phrase1", "phrase2", ...],
  "filter": ["phrase1", "phrase2", ...],
  "reasoning": "brief explanation"
}"""

        if dominant_category:
            system_prompt += f"""

ADDITIONAL IMPORTANT RULE:
6. DOMINANT STRUCTURAL CATEGORY: The dominant structural element in this scene is "{dominant_category}".
   This is the main base/support structure where objects are placed on.
   You MUST filter out any phrases that match this category (exact match, variants, or parts of it).
   For example, if dominant category is "desk", filter out "desk", "office desk", "wooden desk", "desk surface", etc.
   If dominant category is "table", filter out "table", "dining table", "coffee table", etc."""

        user_prompt = f"""Filter these detected phrases for 3D object reconstruction.

DETECTED PHRASES:
{phrases_str}

Rules:
1. Remove scene-level elements (floor, wall, ceiling, room, building, office, etc.)
2. Remove subparts if the parent object exists (e.g., remove "shelf" if "bookshelf" exists)
3. Remove duplicates - keep the more specific version (e.g., keep "office chair" over "chair")
4. Remove ONLY pure adjectives/colors (white, modern, style) - NOT category nouns
5. KEEP category terms like "office supply", "equipment" - they represent physical objects
{f'6. IMPORTANT: The dominant structural category is "{dominant_category}" - this MUST be filtered out along with any variants.' if dominant_category else ''}
Return JSON with 'keep', 'filter', and 'reasoning'."""

        # Build message content
        user_content = [{"type": "text", "text": user_prompt}]

        # Add image if provided
        if image_path and image_path.exists():
            image = cv2.imread(str(image_path))
            if image is not None:
                image = resize_image_for_vlm(image)
                b64_image = encode_image_to_base64(image)
                user_content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64_image}"}
                })
                # Save resized image
                if save_dir:
                    save_dir.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(save_dir / "input_image.jpg"), image)

        raw = ""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                reasoning_effort="medium",
            )
            content = response.choices[0].message.content
            if content is None:
                raise ValueError("OpenAI API returned None content. This may indicate content filtering or API issue.")
            raw = content.strip()
            print(f"VLM response:\n{raw}")

            # Save communication log
            if save_dir:
                save_communication_log(
                    save_dir, "filter_input_log.txt",
                    system_prompt, user_prompt, raw, image_path
                )

            # Parse JSON
            json_str = raw
            if "```json" in json_str:
                json_str = json_str.split("```json")[1].split("```")[0]
            elif "```" in json_str:
                json_str = json_str.split("```")[1].split("```")[0]

            result = json.loads(json_str.strip())

            keep_phrases = result.get("keep", [])
            filter_phrases = result.get("filter", [])
            reasoning = result.get("reasoning", "")

            print(f"\nKeep: {keep_phrases}")
            print(f"Filter: {filter_phrases}")
            print(f"Reasoning: {reasoning}")

            debug_info = {
                "keep": keep_phrases,
                "filter": filter_phrases,
                "reasoning": reasoning,
                "raw_response": raw,
            }

            # Save debug info
            if save_dir:
                with open(save_dir / "filter_input_result.json", "w") as f:
                    json.dump(debug_info, f, indent=2)

            return keep_phrases, debug_info

        except Exception as e:
            print(f"[Warning] VLM filtering failed: {e}")
            import traceback
            traceback.print_exc()
            # Save error log
            if save_dir:
                save_communication_log(
                    save_dir, "filter_input_log.txt",
                    system_prompt, user_prompt, f"ERROR: {e}\n{raw}", image_path
                )
            # On failure, return all phrases
            return phrases, {"error": str(e)}

    def get_empty_dominant_category(
        self,
        phrases: List[str],
        image_path: Optional[Path] = None,
        save_dir: Optional[Path] = None,
    ) -> Tuple[Optional[str], Dict]:
        """
        Mode 2: Get single dominant category from empty image.

        The empty image shows what remains after lifting objects.
        We want to find the dominant category that was revealed (e.g., floor area, wall).

        Args:
            phrases: List of detected phrases from empty image RAM++
            image_path: Optional path to empty image for visual context
            save_dir: Optional directory to save debug outputs

        Returns:
            dominant_category: Single dominant category string, or None if should skip
            debug_info: Debug information dict
        """
        if not phrases:
            return None, {"skip": True, "reason": "No phrases detected"}

        phrases_str = "\n".join([f"  - {p}" for p in phrases])

        system_prompt = """You are analyzing an image showing what remains AFTER some objects were lifted/removed from a scene.

Your task: From the DETECTED PHRASES list, identify the SINGLE most dominant BASE/SUPPORT STRUCTURE that remains.

The dominant category should be:
- The main BASE or SUPPORT structure where lifted objects were sitting on
- Could be furniture (desk, table, shelf, rack, cabinet) OR background element (floor, carpet, ground)
- The most central and visually prominent remaining element

IMPORTANT RULES:
1. You MUST choose from the detected phrases list - do NOT invent new categories
2. Choose the element that serves as the BASE/SUPPORT for the lifted objects
3. DO NOT choose overly broad scene-level terms like "room", "office", "interior", "space" - these are too abstract
4. If multiple candidates exist, choose the most visually dominant one in the image
5. If no clear dominant category exists, set skip=true

Return JSON:
{
  "dominant_category": "exact_phrase_from_list" or null,
  "detailed_dominant_category": "descriptive phrase with color/shape/material" or null,
  "confidence": "high/medium/low",
  "reasoning": "brief explanation",
  "skip": true/false
}

For "detailed_dominant_category": Add visual descriptors like color (white, black, brown, wooden), shape (rectangular, L-shaped), or material (metal, wooden, glass) to help with detection. Example: if dominant_category is "desk", detailed might be "white wooden desk" or "black L-shaped desk"."""

        user_prompt = f"""Analyze this image (after some objects were removed).

DETECTED PHRASES (you MUST choose from this list):
{phrases_str}

Rules:
1. Choose ONE phrase from the list above as the dominant category (the main base/support structure)
2. It should be the element that other lifted objects were sitting on
3. Could be furniture (desk, table, shelf) OR background (floor, carpet, ground)
4. DO NOT choose overly broad terms like "room", "office", "interior", "space"
5. Also provide a "detailed_dominant_category" with visual descriptors (color, shape, material) for better detection

Return JSON with 'dominant_category' (must be exact phrase from list), 'detailed_dominant_category' (with descriptors), 'confidence', 'reasoning', and 'skip'."""

        # Build message content
        user_content = [{"type": "text", "text": user_prompt}]

        # Add image if provided
        if image_path and image_path.exists():
            image = cv2.imread(str(image_path))
            if image is not None:
                image = resize_image_for_vlm(image)
                b64_image = encode_image_to_base64(image)
                user_content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64_image}"}
                })
                # Save resized image
                if save_dir:
                    save_dir.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(save_dir / "empty_image.jpg"), image)

        raw = ""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                reasoning_effort="medium",
            )
            content = response.choices[0].message.content
            if content is None:
                raise ValueError("OpenAI API returned None content. This may indicate content filtering or API issue.")
            raw = content.strip()
            print(f"VLM response:\n{raw}")

            # Save communication log
            if save_dir:
                save_communication_log(
                    save_dir, "empty_dominant_log.txt",
                    system_prompt, user_prompt, raw, image_path
                )

            # Parse JSON
            json_str = raw
            if "```json" in json_str:
                json_str = json_str.split("```json")[1].split("```")[0]
            elif "```" in json_str:
                json_str = json_str.split("```")[1].split("```")[0]

            result = json.loads(json_str.strip())

            skip = result.get("skip", False)
            dominant_category = result.get("dominant_category") if not skip else None
            detailed_dominant_category = result.get("detailed_dominant_category") if not skip else None
            confidence = result.get("confidence", "unknown")
            reasoning = result.get("reasoning", "")

            print(f"\nDominant category: {dominant_category}")
            print(f"Detailed dominant category: {detailed_dominant_category}")
            print(f"Skip: {skip}")
            print(f"Confidence: {confidence}")
            print(f"Reasoning: {reasoning}")

            debug_info = {
                "dominant_category": dominant_category,
                "detailed_dominant_category": detailed_dominant_category,
                "skip": skip,
                "confidence": confidence,
                "reasoning": reasoning,
                "raw_response": raw,
            }

            # Save debug info
            if save_dir:
                with open(save_dir / "empty_dominant_result.json", "w") as f:
                    json.dump(debug_info, f, indent=2)

            return dominant_category, debug_info

        except Exception as e:
            print(f"[Warning] VLM analysis failed: {e}")
            import traceback
            traceback.print_exc()
            # Save error log
            if save_dir:
                save_communication_log(
                    save_dir, "empty_dominant_log.txt",
                    system_prompt, user_prompt, f"ERROR: {e}\n{raw}", image_path
                )
            return None, {"error": str(e), "skip": True}

    def remove_category_from_prompts(
        self,
        phrases: List[str],
        category_to_remove: str,
        image_path: Optional[Path] = None,
        save_dir: Optional[Path] = None,
    ) -> Tuple[List[str], Dict]:
        """
        Mode 3: Remove prompts matching a category from the input phrases.

        Args:
            phrases: List of filtered phrases from input image
            category_to_remove: Category to remove (dominant structural category)
            image_path: Optional path to input image for visual context
            save_dir: Optional directory to save debug outputs

        Returns:
            final_phrases: List of phrases after category removal
            debug_info: Debug information dict with per-phrase reasoning
        """
        if not phrases:
            return [], {}

        if not category_to_remove:
            return phrases, {"skip": True, "reason": "No category to remove"}

        phrases_str = "\n".join([f"  - {p}" for p in phrases])

        system_prompt = """You are filtering object prompts to remove items matching a specific dominant structural category.

The category to remove represents the main structural/base element in the scene - this is the fixture that other objects are placed on/in and should NOT be reconstructed as a liftable object.

For EACH phrase in the list, you must:
1. Determine if it matches the dominant category (should be removed)
2. Provide individual reasoning for your decision

Be conservative: only remove phrases that clearly match the category semantically.

Return JSON with per-phrase analysis:
{
  "analysis": [
    {
      "phrase": "phrase_name",
      "action": "keep" or "remove",
      "reasoning": "specific reason why this phrase should be kept or removed"
    },
    ...
  ],
  "summary": "brief overall summary"
}"""

        user_prompt = f"""Remove phrases matching this dominant structural category: "{category_to_remove}"

PHRASES TO ANALYZE (analyze EACH one individually):
{phrases_str}

For EACH phrase above:
1. Determine if it semantically matches or is part of "{category_to_remove}"
2. Provide specific reasoning for your decision

A phrase should be REMOVED if:
- It IS the dominant category itself (e.g., "desk" matches "desk")
- It's a specific variant of the category (e.g., "wooden desk" matches "desk")
- It's a part of the category (e.g., "desk drawer" matches "desk")

A phrase should be KEPT if:
- It's a distinct object ON/NEAR the category but not part of it (e.g., "monitor" should be kept even if on a desk)
- It's semantically different from the category

Return JSON with 'analysis' array (one entry per phrase with phrase, action, reasoning) and 'summary'."""

        # Build message content
        user_content = [{"type": "text", "text": user_prompt}]

        # Add image if provided
        if image_path and image_path.exists():
            image = cv2.imread(str(image_path))
            if image is not None:
                image = resize_image_for_vlm(image)
                b64_image = encode_image_to_base64(image)
                user_content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64_image}"}
                })

        raw = ""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                reasoning_effort="medium",
            )

            # Debug: print full response info
            print(f"[DEBUG] Response finish_reason: {response.choices[0].finish_reason}")
            print(f"[DEBUG] Response message: {response.choices[0].message}")
            if hasattr(response.choices[0].message, 'refusal') and response.choices[0].message.refusal:
                print(f"[DEBUG] Refusal: {response.choices[0].message.refusal}")

            content = response.choices[0].message.content
            if content is None:
                # Try to get more info about why content is None
                msg = response.choices[0].message
                error_details = f"finish_reason={response.choices[0].finish_reason}"
                if hasattr(msg, 'refusal') and msg.refusal:
                    error_details += f", refusal={msg.refusal}"
                raise ValueError(f"OpenAI API returned None content. {error_details}")
            raw = content.strip()
            print(f"VLM response:\n{raw}")

            # Save communication log
            if save_dir:
                save_communication_log(
                    save_dir, "remove_category_log.txt",
                    system_prompt, user_prompt, raw, image_path
                )

            # Parse JSON
            json_str = raw
            if "```json" in json_str:
                json_str = json_str.split("```json")[1].split("```")[0]
            elif "```" in json_str:
                json_str = json_str.split("```")[1].split("```")[0]

            result = json.loads(json_str.strip())

            # Parse per-phrase analysis
            analysis = result.get("analysis", [])
            summary = result.get("summary", "")

            keep_phrases = []
            remove_phrases = []
            analysis_with_reasoning = []

            for item in analysis:
                phrase = item.get("phrase", "")
                action = item.get("action", "keep").lower()
                reasoning = item.get("reasoning", "")

                if phrase:
                    analysis_with_reasoning.append({
                        "phrase": phrase,
                        "action": action,
                        "reasoning": reasoning
                    })

                    if action == "remove":
                        remove_phrases.append(phrase)
                    else:
                        keep_phrases.append(phrase)

            # Check for any phrases not in the analysis (keep them by default)
            analyzed_phrases = {item.get("phrase", "").lower() for item in analysis}
            for phrase in phrases:
                if phrase.lower() not in analyzed_phrases:
                    print(f"[Warning] Phrase '{phrase}' was not analyzed, keeping it by default")
                    keep_phrases.append(phrase)
                    analysis_with_reasoning.append({
                        "phrase": phrase,
                        "action": "keep",
                        "reasoning": "Not analyzed by VLM, kept by default"
                    })

            print(f"\n[Category Removal] Per-phrase analysis:")
            for item in analysis_with_reasoning:
                status = "REMOVE" if item["action"] == "remove" else "KEEP"
                print(f"  [{status}] {item['phrase']}: {item['reasoning']}")
            print(f"\nSummary: {summary}")
            print(f"Keep: {keep_phrases}")
            print(f"Remove: {remove_phrases}")

            debug_info = {
                "keep": keep_phrases,
                "remove": remove_phrases,
                "category_removed": category_to_remove,
                "analysis_with_reasoning": analysis_with_reasoning,
                "summary": summary,
                "raw_response": raw,
            }

            # Save debug info
            if save_dir:
                with open(save_dir / "remove_category_result.json", "w") as f:
                    json.dump(debug_info, f, indent=2)

            return keep_phrases, debug_info

        except Exception as e:
            print(f"[Warning] VLM filtering failed: {e}")
            import traceback
            traceback.print_exc()
            # Save error log
            if save_dir:
                save_communication_log(
                    save_dir, "remove_category_log.txt",
                    system_prompt, user_prompt, f"ERROR: {e}\n{raw}", image_path
                )
            return phrases, {"error": str(e)}

    def verify_missed_liftable_objects(
        self,
        filtered_phrases: List[str],
        image_path: Path,
        save_dir: Optional[Path] = None,
        dominant_category: Optional[str] = None,
    ) -> Tuple[List[str], Dict]:
        """
        Stage 2 for input mode: Ask GPT if any liftable objects were missed.

        Args:
            filtered_phrases: List of phrases after Stage 1 filtering
            image_path: Path to input image
            save_dir: Optional directory to save debug outputs
            dominant_category: Optional dominant structural category that was intentionally filtered out

        Returns:
            updated_phrases: List of phrases with any missed objects added
            debug_info: Debug information dict
        """
        if not image_path or not image_path.exists():
            return filtered_phrases, {"skip": True, "reason": "No image provided"}

        phrases_str = "\n".join([f"  - {p}" for p in filtered_phrases])

        system_prompt = """You are verifying completeness of detected objects for 3D reconstruction.

Your task: Check if any visible standalone objects were missed in the detection list.
For each missed object found, provide individual reasoning.

LIFTABLE OBJECTS include:
- FURNITURE: tables, chairs, sofas, beds, desks, shelves, cabinets, wardrobes, bureaus, ottomans, stools, benches
- APPLIANCES: computers, monitors, lamps, fans, refrigerators, microwaves, air conditioners, printers, scanners
- DECORATIONS: plants, vases, sculptures, picture frames, clocks, artwork, mirrors, candles, figurines
- CONTAINERS: boxes, bags, baskets, bins, cases, storage containers, trash cans, buckets
- ELECTRONICS: keyboards, mice, phones, tablets, speakers, headphones, cables, routers, chargers
- PERSONAL ITEMS: books, bags, backpacks, clothing items on furniture, umbrellas, hats
- OFFICE SUPPLIES: pens, staplers, organizers, file holders, paper trays, tape dispensers
- KITCHEN ITEMS: cups, mugs, bottles, plates, utensils, kettles, toasters
- ANY other distinct physical object with clear boundaries that could be reconstructed as a 3D model

DO NOT add:
- Scene elements: floor, wall, ceiling, room, building, background, sky, ground, window (as structure), door (as structure)
- Object parts: handles, legs, surfaces, drawers, buttons, screens (unless standalone device)
- Items semantically covered by existing list (e.g., don't add "laptop" if "computer" exists, don't add "seat" if "chair" exists)
- Partially visible or heavily occluded objects
- Very small objects that are hard to distinguish
- Abstract concepts or materials (wood, metal, fabric)
- The DOMINANT STRUCTURAL CATEGORY (if specified below) — this was intentionally filtered out in a prior step and MUST NOT be re-added

Return JSON with individual reasoning for each missed object:
{
  "missed_objects": [
    {
      "object": "object_name",
      "reasoning": "why this object was missed and why it should be added"
    },
    ...
  ],
  "is_complete": true/false
}

If no objects are missed, return:
{
  "missed_objects": [],
  "is_complete": true
}"""

        dominant_note = ""
        if dominant_category:
            dominant_note = f"""
IMPORTANT: The dominant structural category "{dominant_category}" was INTENTIONALLY filtered out in a prior step.
Do NOT re-add "{dominant_category}" or any of its variants (e.g., if dominant is "coffee table", do NOT add "table", "glass table", "side table", etc.).
"""

        user_prompt = f"""I have filtered the detected objects in this image to the following list:

CURRENT LIST:
{phrases_str}
{dominant_note}
TASK: Looking at the image carefully, are there any VISIBLE standalone objects that are NOT covered by this list?
For each missed object, provide individual reasoning explaining why it should be added.

Be thorough but conservative:
- Add objects only if they are clearly visible and distinct
- Do not add objects that are semantically similar to existing ones
- Do not add scene elements or object parts
{f'- Do NOT add the dominant structural category "{dominant_category}" or its variants — it was intentionally excluded' if dominant_category else ''}

Return JSON with 'missed_objects' (array with object and reasoning for each) and 'is_complete'."""

        # Build message content
        user_content = [{"type": "text", "text": user_prompt}]

        # Add image
        image = cv2.imread(str(image_path))
        if image is not None:
            image = resize_image_for_vlm(image)
            b64_image = encode_image_to_base64(image)
            user_content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64_image}"}
            })

        raw = ""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                reasoning_effort="medium",
            )
            content = response.choices[0].message.content
            if content is None:
                raise ValueError("OpenAI API returned None content.")
            raw = content.strip()
            print(f"[Stage 2] VLM response:\n{raw}")

            # Save communication log
            if save_dir:
                save_communication_log(
                    save_dir, "verify_missed_log.txt",
                    system_prompt, user_prompt, raw, image_path
                )

            # Parse JSON
            json_str = raw
            if "```json" in json_str:
                json_str = json_str.split("```json")[1].split("```")[0]
            elif "```" in json_str:
                json_str = json_str.split("```")[1].split("```")[0]

            result = json.loads(json_str.strip())

            missed_objects_raw = result.get("missed_objects", [])
            is_complete = result.get("is_complete", True)

            # Parse missed objects (now array of {object, reasoning})
            missed_objects = []
            missed_objects_with_reasoning = []
            for item in missed_objects_raw:
                if isinstance(item, dict):
                    obj_name = item.get("object", "")
                    obj_reasoning = item.get("reasoning", "")
                    if obj_name:
                        missed_objects.append(obj_name)
                        missed_objects_with_reasoning.append({
                            "object": obj_name,
                            "reasoning": obj_reasoning
                        })
                elif isinstance(item, str):
                    # Fallback for old format
                    missed_objects.append(item)
                    missed_objects_with_reasoning.append({
                        "object": item,
                        "reasoning": "No individual reasoning provided"
                    })

            print(f"\n[Stage 2] Missed objects: {missed_objects}")
            print(f"[Stage 2] Is complete: {is_complete}")
            for item in missed_objects_with_reasoning:
                print(f"  - {item['object']}: {item['reasoning']}")

            # Combine filtered phrases with missed objects
            updated_phrases = list(filtered_phrases)
            for obj in missed_objects:
                if obj not in updated_phrases:
                    updated_phrases.append(obj)

            debug_info = {
                "original_filtered": filtered_phrases,
                "missed_objects": missed_objects,
                "missed_objects_with_reasoning": missed_objects_with_reasoning,
                "is_complete": is_complete,
                "raw_response": raw,
            }

            # Save debug info
            if save_dir:
                save_dir.mkdir(parents=True, exist_ok=True)
                with open(save_dir / "verify_missed_result.json", "w") as f:
                    json.dump(debug_info, f, indent=2)

            return updated_phrases, debug_info

        except Exception as e:
            print(f"[Warning] Stage 2 verification failed: {e}")
            import traceback
            traceback.print_exc()
            # Save error log
            if save_dir:
                save_communication_log(
                    save_dir, "verify_missed_log.txt",
                    system_prompt, user_prompt, f"ERROR: {e}\n{raw}", image_path
                )
            # On failure, return original phrases
            return filtered_phrases, {"error": str(e)}

    def verify_missed_dominant_fixture(
        self,
        dominant_category: Optional[str],
        detailed_dominant_category: Optional[str],
        phrases: List[str],
        image_path: Path,
        save_dir: Optional[Path] = None,
    ) -> Tuple[Optional[str], Optional[str], Dict]:
        """
        Stage 2 for empty mode: Verify if the dominant fixture was correctly identified.

        Args:
            dominant_category: Dominant category from Stage 1
            detailed_dominant_category: Detailed description from Stage 1
            phrases: Original detected phrases
            image_path: Path to empty image
            save_dir: Optional directory to save debug outputs

        Returns:
            final_dominant: Final dominant category (may be corrected)
            final_detailed: Final detailed description (may be corrected)
            debug_info: Debug information dict
        """
        if not image_path or not image_path.exists():
            return dominant_category, detailed_dominant_category, {"skip": True, "reason": "No image provided"}

        if dominant_category is None:
            return None, None, {"skip": True, "reason": "No dominant category from Stage 1"}

        phrases_str = "\n".join([f"  - {p}" for p in phrases])

        system_prompt = """You are verifying the identification of the main base/support structure in an image.

Context: Some objects have been lifted/removed from a scene. This image shows what remains.
Your task is to verify if the identified "dominant category" is correct - this should be the central supporting structure that other objects were placed on.

The dominant category should be:
- The main BASE or SUPPORT structure where lifted objects were sitting on
- Could be furniture (desk, table, shelf, rack, cabinet) OR background element (floor, carpet, ground)
- The most central and visually prominent remaining element

Examples:
- If objects were lifted from a desk → dominant category = "desk"
- If objects were lifted from the floor → dominant category = "floor"
- If objects were lifted from a shelf → dominant category = "shelf"

DO NOT choose overly broad scene-level terms like "room", "office", "interior", "space" - these are too abstract.

Return JSON:
{
  "is_correct": true/false,
  "corrected_dominant": "new_category" or null (if is_correct=true),
  "corrected_detailed": "descriptive phrase with color/shape/material" or null,
  "reasoning": "explanation of your verification"
}"""

        user_prompt = f"""Verify the dominant category identification in this image.

CURRENT IDENTIFICATION:
- Dominant category: "{dominant_category}"
- Detailed description: "{detailed_dominant_category}"

ORIGINAL DETECTED PHRASES:
{phrases_str}

TASK: Is this the correct dominant category (main base/support structure)?
1. Is "{dominant_category}" the central supporting element where objects were placed?
2. Is there a more appropriate base/support structure that was missed?
3. Is the current choice too broad or abstract (like "room", "office")?

Return JSON with 'is_correct', 'corrected_dominant' (if changing), 'corrected_detailed', and 'reasoning'."""

        # Build message content
        user_content = [{"type": "text", "text": user_prompt}]

        # Add image
        image = cv2.imread(str(image_path))
        if image is not None:
            image = resize_image_for_vlm(image)
            b64_image = encode_image_to_base64(image)
            user_content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64_image}"}
            })

        raw = ""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                reasoning_effort="medium",
            )
            content = response.choices[0].message.content
            if content is None:
                raise ValueError("OpenAI API returned None content.")
            raw = content.strip()
            print(f"[Stage 2] VLM response:\n{raw}")

            # Save communication log
            if save_dir:
                save_communication_log(
                    save_dir, "verify_fixture_log.txt",
                    system_prompt, user_prompt, raw, image_path
                )

            # Parse JSON
            json_str = raw
            if "```json" in json_str:
                json_str = json_str.split("```json")[1].split("```")[0]
            elif "```" in json_str:
                json_str = json_str.split("```")[1].split("```")[0]

            result = json.loads(json_str.strip())

            is_correct = result.get("is_correct", True)
            corrected_dominant = result.get("corrected_dominant")
            corrected_detailed = result.get("corrected_detailed")
            reasoning = result.get("reasoning", "")

            print(f"\n[Stage 2] Is correct: {is_correct}")
            print(f"[Stage 2] Corrected dominant: {corrected_dominant}")
            print(f"[Stage 2] Corrected detailed: {corrected_detailed}")
            print(f"[Stage 2] Reasoning: {reasoning}")

            # Determine final values
            if is_correct:
                final_dominant = dominant_category
                final_detailed = detailed_dominant_category
            else:
                final_dominant = corrected_dominant if corrected_dominant else dominant_category
                final_detailed = corrected_detailed if corrected_detailed else detailed_dominant_category

            debug_info = {
                "original_dominant": dominant_category,
                "original_detailed": detailed_dominant_category,
                "is_correct": is_correct,
                "corrected_dominant": corrected_dominant,
                "corrected_detailed": corrected_detailed,
                "final_dominant": final_dominant,
                "final_detailed": final_detailed,
                "reasoning": reasoning,
                "raw_response": raw,
            }

            # Save debug info
            if save_dir:
                save_dir.mkdir(parents=True, exist_ok=True)
                with open(save_dir / "verify_fixture_result.json", "w") as f:
                    json.dump(debug_info, f, indent=2)

            return final_dominant, final_detailed, debug_info

        except Exception as e:
            print(f"[Warning] Stage 2 fixture verification failed: {e}")
            import traceback
            traceback.print_exc()
            # Save error log
            if save_dir:
                save_communication_log(
                    save_dir, "verify_fixture_log.txt",
                    system_prompt, user_prompt, f"ERROR: {e}\n{raw}", image_path
                )
            # On failure, return original values
            return dominant_category, detailed_dominant_category, {"error": str(e)}

    def filter_input_prompts_v2(
        self,
        phrases: List[str],
        image_path: Optional[Path] = None,
        save_dir: Optional[Path] = None,
        dominant_category: Optional[str] = None,
    ) -> Tuple[List[str], Dict]:
        """
        V2: Two-stage filtering for input mode.

        Stage 1: Existing filter logic (remove scene-level, subparts, duplicates)
        Stage 2: Verify missed objects

        Args:
            phrases: List of detected phrases from RAM++
            image_path: Optional path to input image for visual context
            save_dir: Optional directory to save debug outputs

        Returns:
            final_phrases: List of final filtered phrases
            debug_info: Combined debug information dict
        """
        print("\n=== Input Filtering V2 (Two-Stage) ===")

        # Stage 1: Existing filter logic
        print("\n--- Stage 1: Initial filtering ---")
        stage1_filtered, stage1_debug = self.filter_input_prompts(
            phrases, image_path=image_path, save_dir=save_dir,
            dominant_category=dominant_category,
        )
        print(f"Stage 1 result: {stage1_filtered}")

        # Stage 2: Verify missed objects
        print("\n--- Stage 2: Verify missed objects ---")
        if image_path and image_path.exists():
            final_phrases, stage2_debug = self.verify_missed_liftable_objects(
                stage1_filtered, image_path, save_dir=save_dir,
                dominant_category=dominant_category,
            )
        else:
            print("No image provided, skipping Stage 2")
            final_phrases = stage1_filtered
            stage2_debug = {"skip": True, "reason": "No image provided"}

        print(f"\nFinal phrases (V2): {final_phrases}")

        # Combine debug info
        combined_debug = {
            "version": "v2",
            "stage1": stage1_debug,
            "stage2": stage2_debug,
            "original_phrases": phrases,
            "stage1_filtered": stage1_filtered,
            "final_phrases": final_phrases,
        }

        return final_phrases, combined_debug

    def get_empty_dominant_category_v2(
        self,
        phrases: List[str],
        image_path: Optional[Path] = None,
        save_dir: Optional[Path] = None,
    ) -> Tuple[Optional[str], Dict]:
        """
        V2: Two-stage dominant category detection for empty mode.

        Stage 1: Existing dominant category logic
        Stage 2: Verify missed fixtures

        Args:
            phrases: List of detected phrases from empty image RAM++
            image_path: Optional path to empty image for visual context
            save_dir: Optional directory to save debug outputs

        Returns:
            final_dominant: Final dominant category string, or None if should skip
            debug_info: Combined debug information dict
        """
        print("\n=== Empty Dominant Category V2 (Two-Stage) ===")

        # Stage 1: Existing dominant category logic
        print("\n--- Stage 1: Initial dominant category detection ---")
        dominant_cat, stage1_debug = self.get_empty_dominant_category(
            phrases, image_path=image_path, save_dir=save_dir
        )
        detailed_dominant = stage1_debug.get("detailed_dominant_category")
        print(f"Stage 1 result: {dominant_cat} (detailed: {detailed_dominant})")

        # Stage 2: Verify missed fixtures
        print("\n--- Stage 2: Verify dominant fixture ---")
        if image_path and image_path.exists() and dominant_cat:
            final_dominant, final_detailed, stage2_debug = self.verify_missed_dominant_fixture(
                dominant_cat, detailed_dominant, phrases, image_path, save_dir=save_dir
            )
        else:
            if not image_path or not image_path.exists():
                print("No image provided, skipping Stage 2")
                stage2_debug = {"skip": True, "reason": "No image provided"}
            else:
                print("No dominant category from Stage 1, skipping Stage 2")
                stage2_debug = {"skip": True, "reason": "No dominant category from Stage 1"}
            final_dominant = dominant_cat
            final_detailed = detailed_dominant

        print(f"\nFinal dominant category (V2): {final_dominant} (detailed: {final_detailed})")

        # Combine debug info
        combined_debug = {
            "version": "v2",
            "stage1": stage1_debug,
            "stage2": stage2_debug,
            "original_phrases": phrases,
            "stage1_dominant": dominant_cat,
            "stage1_detailed": detailed_dominant,
            "final_dominant": final_dominant,
            "final_detailed": final_detailed,
            "detailed_dominant_category": final_detailed,  # For compatibility
            "skip": stage1_debug.get("skip", False),
        }

        return final_dominant, combined_debug

    def get_input_dominant_category_and_prompt(
        self,
        image_path: Path,
        save_dir: Optional[Path] = None,
    ) -> Tuple[Optional[str], Optional[str], Dict]:
        """
        Mode input_get_dominant: Get dominant category from input image and generate editing prompt.

        Analyzes the input image to identify the most dominant/structural object
        (the main occluded structural thing) and generates a customized prompt
        for image editing that removes everything except that dominant object.

        Args:
            image_path: Path to input image
            save_dir: Optional directory to save debug outputs

        Returns:
            dominant_category: The identified dominant category (e.g., "desk", "shelf", "table")
            editing_prompt: Customized editing prompt to remove everything except dominant object
            debug_info: Debug information dict
        """
        if not image_path or not image_path.exists():
            return None, None, {"error": "Image not found", "skip": True}

        # Fixed prefix that will be prepended to VLM's editing prompt
        FIXED_PROMPT_PREFIX = "Maintain the current camera angle, position, view, background structure, lighting and aspect ratio. "

        system_prompt = """You are an expert at analyzing indoor scenes to identify the dominant structural element.

Your task: Identify the dominant structural/base CATEGORY in the scene where other objects are placed on or around.

The dominant category should be:
- The main STRUCTURAL or BASE element in the scene (e.g., desk, table, shelf, rack, cabinet, counter, bookcase)
- Something that serves as a platform or container for other smaller objects
- The most visually prominent supporting structure
- Could also be a large container or host structure (box, frame, display case)

IMPORTANT - Multiple instances:
- If there are MULTIPLE instances of the same category (e.g., two shelves, three tables), ALL of them should be kept
- Focus on identifying the dominant CATEGORY, not a single instance
- The editing prompt should preserve ALL instances of that category

DO NOT choose:
- Small movable objects (lamps, monitors, plants, decorations)
- Scene-level abstract terms (room, office, interior, space, background)
- Floor or walls (unless they are truly the only base structure)
- People or animals

For the editing prompt, you will generate instructions to:
- Remove all small objects and movable items
- Retain ALL instances of the dominant structural category and their immediate base/support
- If the dominant element is ON something (e.g., desk on floor), keep both

IMPORTANT: Do NOT include phrases like "Maintain the current camera angle..." in your editing_prompt - this will be added automatically.

Return JSON:
{
  "dominant_category": "exact category name (e.g., desk, bookshelf, table, cabinet)",
  "detailed_description": "descriptive phrase with visual details (e.g., white wooden desk, black metal shelves)",
  "num_instances": 1 or more (how many instances of this category are visible),
  "editing_prompt": "Editing instructions WITHOUT the camera/lighting prefix - focus on what to remove and what to keep",
  "confidence": "high/medium/low",
  "reasoning": "brief explanation of why this is the dominant structural element"
}

Example editing prompts (note: these do NOT include camera/lighting instructions):
- For "desk": "Remove all objects on and around the desk including monitors, keyboards, lamps, plants, and decorations. Retain only the desk itself and the floor/wall behind it. The desk should appear clean and empty."
- For "bookshelf" (2 instances): "Remove all books, decorations, and small items from both bookshelves. Retain only the bookshelf structures themselves and the wall/floor they stand on. Both bookshelves should appear empty."
- For "display cabinet": "Remove all items inside and around the display cabinet. Retain only the cabinet structure itself. The cabinet should appear empty and clean."
"""

        user_prompt = """Analyze this image and identify the dominant structural element.

Look for:
1. The main furniture piece or structure that serves as a base/platform for other objects
2. The most prominent supporting structure in the scene
3. If there are MULTIPLE instances of the same category (e.g., two shelves), count them and keep ALL

Then generate a customized editing prompt that would remove everything EXCEPT this dominant structure (and its base like floor/wall).

REMINDER: Do NOT include "Maintain the current camera angle..." in your editing_prompt - this will be added automatically.

Return JSON with 'dominant_category', 'detailed_description', 'num_instances', 'editing_prompt', 'confidence', and 'reasoning'."""

        # Build message content
        user_content = [{"type": "text", "text": user_prompt}]

        # Add image
        image = cv2.imread(str(image_path))
        if image is not None:
            image = resize_image_for_vlm(image)
            b64_image = encode_image_to_base64(image)
            user_content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64_image}"}
            })
            # Save resized image
            if save_dir:
                save_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(save_dir / "input_image_for_dominant.jpg"), image)

        raw = ""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                reasoning_effort="medium",
            )
            content = response.choices[0].message.content
            if content is None:
                raise ValueError("OpenAI API returned None content.")
            raw = content.strip()
            print(f"[input_get_dominant] VLM response:\n{raw}")

            # Save communication log
            if save_dir:
                save_communication_log(
                    save_dir, "input_get_dominant_log.txt",
                    system_prompt, user_prompt, raw, image_path
                )

            # Parse JSON
            json_str = raw
            if "```json" in json_str:
                json_str = json_str.split("```json")[1].split("```")[0]
            elif "```" in json_str:
                json_str = json_str.split("```")[1].split("```")[0]

            result = json.loads(json_str.strip())

            dominant_category = result.get("dominant_category")
            detailed_description = result.get("detailed_description")
            num_instances = result.get("num_instances", 1)
            raw_editing_prompt = result.get("editing_prompt", "")
            confidence = result.get("confidence", "unknown")
            reasoning = result.get("reasoning", "")

            # Prepend the fixed prefix to the editing prompt
            editing_prompt = FIXED_PROMPT_PREFIX + raw_editing_prompt

            print(f"\n[input_get_dominant] Dominant category: {dominant_category}")
            print(f"[input_get_dominant] Detailed description: {detailed_description}")
            print(f"[input_get_dominant] Num instances: {num_instances}")
            print(f"[input_get_dominant] Confidence: {confidence}")
            print(f"[input_get_dominant] Reasoning: {reasoning}")
            print(f"[input_get_dominant] Editing prompt (with prefix):\n{editing_prompt}")

            debug_info = {
                "dominant_category": dominant_category,
                "detailed_description": detailed_description,
                "num_instances": num_instances,
                "editing_prompt": editing_prompt,
                "raw_editing_prompt": raw_editing_prompt,
                "confidence": confidence,
                "reasoning": reasoning,
                "raw_response": raw,
            }

            # Save debug info
            if save_dir:
                save_dir.mkdir(parents=True, exist_ok=True)
                with open(save_dir / "input_get_dominant_result.json", "w") as f:
                    json.dump(debug_info, f, indent=2)

            return dominant_category, editing_prompt, debug_info

        except Exception as e:
            print(f"[Warning] input_get_dominant failed: {e}")
            import traceback
            traceback.print_exc()
            # Save error log
            if save_dir:
                save_communication_log(
                    save_dir, "input_get_dominant_log.txt",
                    system_prompt, user_prompt, f"ERROR: {e}\n{raw}", image_path
                )
            return None, None, {"error": str(e), "skip": True}

    def verify_objects_in_empty_scene(
        self,
        filtered_phrases: List[str],
        empty_image_path: Path,
        save_dir: Optional[Path] = None,
    ) -> Tuple[List[str], Dict]:
        """
        Full mode v2: Check which objects from filtered_phrases exist in empty scene.

        Objects that exist in empty scene should be filtered out (they are fixtures/background).
        Returns phrases that do NOT exist in empty scene (actual liftable objects).

        Args:
            filtered_phrases: List of phrases from input mode filtering
            empty_image_path: Path to empty scene image
            save_dir: Optional directory to save debug outputs

        Returns:
            final_phrases: List of phrases that do NOT exist in empty scene
            debug_info: Debug information dict with per-object reasoning
        """
        if not filtered_phrases:
            return [], {"skip": True, "reason": "No phrases to check"}

        if not empty_image_path or not empty_image_path.exists():
            return filtered_phrases, {"skip": True, "reason": "No empty image provided"}

        phrases_str = "\n".join([f"  - {p}" for p in filtered_phrases])

        system_prompt = """You are checking which objects from a list are visible in an image.

Context: Some objects have been lifted/removed from a scene. This image shows what remains after the removal.
Your task is to determine which objects from the given list are still visible in this image.

For EACH object in the list, determine if it is VISIBLE in the image.
Analyze each object individually with its own reasoning.

Return JSON with one entry per object:
{
  "analysis": [
    {
      "object": "object_name",
      "exists_in_empty": true/false,
      "reasoning": "detailed reason why this specific object is or isn't visible in the image"
    },
    ...
  ]
}

EXAMPLES:
- If the list contains "desk" and you see a desk in the image → exists_in_empty: true
- If the list contains "monitor" and you don't see any monitor → exists_in_empty: false
- If the list contains "chair" and you see something that looks like a chair or office chair → exists_in_empty: true

IMPORTANT:
- Analyze EACH object individually with its own reasoning
- Look carefully at the image
- An object "exists" if you can clearly see it or something very similar (consider semantic similarity)
- Be conservative: if unsure whether an object is visible, assume it is NOT visible (exists_in_empty: false)"""

        user_prompt = f"""Look at this image and check which objects from the following list are visible.

Note: Some objects have been lifted/removed from this scene. I need to know which objects from my list are still visible in this image.

OBJECTS TO CHECK:
{phrases_str}

For EACH object above:
1. Look carefully at the image
2. Determine if this object (or something semantically similar) is visible
3. Provide reasoning for your decision

Return JSON with 'analysis' array containing object, exists_in_empty (true if visible), and reasoning for each."""

        # Build message content
        user_content = [{"type": "text", "text": user_prompt}]

        # Add empty image
        image = cv2.imread(str(empty_image_path))
        if image is not None:
            image = resize_image_for_vlm(image)
            b64_image = encode_image_to_base64(image)
            user_content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64_image}"}
            })
            # Save resized empty image
            if save_dir:
                save_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(save_dir / "empty_image_for_verification.jpg"), image)

        raw = ""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                reasoning_effort="medium",
            )
            content = response.choices[0].message.content
            if content is None:
                raise ValueError("OpenAI API returned None content.")
            raw = content.strip()
            print(f"[Full Mode V2] VLM response:\n{raw}")

            # Save communication log
            if save_dir:
                save_communication_log(
                    save_dir, "verify_empty_scene_log.txt",
                    system_prompt, user_prompt, raw, empty_image_path
                )

            # Parse JSON
            json_str = raw
            if "```json" in json_str:
                json_str = json_str.split("```json")[1].split("```")[0]
            elif "```" in json_str:
                json_str = json_str.split("```")[1].split("```")[0]

            result = json.loads(json_str.strip())

            analysis = result.get("analysis", [])

            # Separate objects into two lists
            objects_in_empty = []
            objects_not_in_empty = []
            analysis_with_reasoning = []

            for item in analysis:
                obj_name = item.get("object", "")
                exists_in_empty = item.get("exists_in_empty", False)
                reasoning = item.get("reasoning", "")

                if obj_name:
                    analysis_with_reasoning.append({
                        "object": obj_name,
                        "exists_in_empty": exists_in_empty,
                        "reasoning": reasoning
                    })

                    if exists_in_empty:
                        objects_in_empty.append(obj_name)
                    else:
                        objects_not_in_empty.append(obj_name)

            # Also check for any phrases not in the analysis (keep them by default)
            analyzed_objects = {item.get("object", "").lower() for item in analysis}
            for phrase in filtered_phrases:
                if phrase.lower() not in analyzed_objects:
                    print(f"[Warning] Object '{phrase}' was not analyzed, keeping it by default")
                    objects_not_in_empty.append(phrase)
                    analysis_with_reasoning.append({
                        "object": phrase,
                        "exists_in_empty": False,
                        "reasoning": "Not analyzed by VLM, kept by default"
                    })

            print(f"\n[Full Mode V2] Objects IN empty scene (to filter out): {objects_in_empty}")
            print(f"[Full Mode V2] Objects NOT in empty scene (to keep): {objects_not_in_empty}")
            print(f"\n[Full Mode V2] Per-object analysis:")
            for item in analysis_with_reasoning:
                status = "FILTER" if item["exists_in_empty"] else "KEEP"
                print(f"  [{status}] {item['object']}: {item['reasoning']}")

            debug_info = {
                "version": "v2",
                "input_phrases": filtered_phrases,
                "objects_in_empty_scene": objects_in_empty,
                "objects_not_in_empty_scene": objects_not_in_empty,
                "analysis_with_reasoning": analysis_with_reasoning,
                "raw_response": raw,
            }

            # Save debug info
            if save_dir:
                save_dir.mkdir(parents=True, exist_ok=True)
                with open(save_dir / "verify_empty_scene_result.json", "w") as f:
                    json.dump(debug_info, f, indent=2)

            return objects_not_in_empty, debug_info

        except Exception as e:
            print(f"[Warning] Full mode V2 verification failed: {e}")
            import traceback
            traceback.print_exc()
            # Save error log
            if save_dir:
                save_communication_log(
                    save_dir, "verify_empty_scene_log.txt",
                    system_prompt, user_prompt, f"ERROR: {e}\n{raw}", empty_image_path
                )
            # On failure, return all phrases
            return filtered_phrases, {"error": str(e)}


def load_or_detect_phrases(
    image_path: Path,
    phrases_json_path: Path,
    ram_model=None,
    ram_transform=None,
) -> List[str]:
    """Load phrases from JSON or run RAM++ detection if not exists."""
    if phrases_json_path.exists():
        with open(phrases_json_path, 'r') as f:
            phrases = json.load(f)
        print(f"Loaded {len(phrases)} phrases from {phrases_json_path}")
        return phrases

    # Need to run RAM++
    if ram_model is None or ram_transform is None:
        print("Loading RAM++ model...")
        ram_model, ram_transform = load_rampp_model()
        ram_model = ram_model.to("cuda")

    print(f"Running RAM++ detection on {image_path}...")
    pil_image = Image.open(image_path).convert("RGB")
    phrases = run_rampp_detection(pil_image, ram_model, ram_transform)

    # Save detected phrases
    phrases_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(phrases_json_path, 'w') as f:
        json.dump(phrases, f, indent=4)
    print(f"Saved {len(phrases)} detected phrases to {phrases_json_path}")

    return phrases


def process_scene(
    exp_dir: Path,
    mode: str,
    mask_stem_name: str = "raw_mask",
    ram_model=None,
    ram_transform=None,
    vlm_filter: Optional[PromptFilteringModule] = None,
    version: str = "v2",
) -> Dict:
    """
    Process a single scene based on mode.

    Args:
        exp_dir: Experiment directory
        mode: One of "input", "empty", "full"
        mask_stem_name: Stem name for mask directory
        ram_model: Optional preloaded RAM++ model
        ram_transform: Optional preloaded RAM++ transform
        vlm_filter: Optional preloaded VLM filter module
        version: "v1" for single-stage, "v2" for two-stage (default)

    Returns:
        Result dict with processed phrases and debug info
    """
    result = {"exp_dir": str(exp_dir), "mode": mode, "version": version}

    if vlm_filter is None:
        vlm_filter = PromptFilteringModule()

    if mode == "input":
        # Mode 1: Filter input image prompts
        image_path = exp_dir / 'images' / '0' / 'input.png'
        mask_dir = exp_dir / mask_stem_name
        phrases_path = mask_dir / 'detected_phrases.json'

        if not image_path.exists():
            print(f"Input image not found: {image_path}")
            return {"error": "Input image not found"}

        phrases = load_or_detect_phrases(image_path, phrases_path, ram_model, ram_transform)
        print(f"Original phrases: {phrases}")

        # Save dir: data_dir / images / 0 / vlm_filtering
        save_dir = exp_dir / 'images' / '0' / 'vlm_filtering'

        # Load dominant category from input_get_dominant if available
        dominant_category = None
        dominant_result_path = save_dir / 'input_dominant_result.json'
        if dominant_result_path.exists():
            with open(dominant_result_path, 'r') as f:
                dominant_result = json.load(f)
            dominant_category = dominant_result.get("dominant_category")
            if dominant_category:
                print(f"Loaded dominant category from input_get_dominant: {dominant_category}")

        # Use v1 or v2 method based on version
        if version == "v2":
            print(f"\n[Using V2 two-stage filtering]")
            filtered_phrases, debug_info = vlm_filter.filter_input_prompts_v2(
                phrases, image_path=image_path, save_dir=save_dir,
                dominant_category=dominant_category,
            )
        else:
            print(f"\n[Using V1 single-stage filtering]")
            filtered_phrases, debug_info = vlm_filter.filter_input_prompts(
                phrases, image_path=image_path, save_dir=save_dir,
                dominant_category=dominant_category,
            )

        # Save filtered phrases in save_dir
        save_dir.mkdir(parents=True, exist_ok=True)
        with open(save_dir / 'filtered_phrases.json', 'w') as f:
            json.dump(filtered_phrases, f, indent=4)

        result["original_phrases"] = phrases
        result["filtered_phrases"] = filtered_phrases
        result["debug_info"] = debug_info
        result["save_dir"] = str(save_dir)

    elif mode == "empty":
        # Mode 2: Get dominant category from empty image
        empty_img_dir = exp_dir / 'gemini_empty_img' / '0'
        empty_mask_dir = exp_dir / 'gemini_empty_img' / '0_mask'

        if not empty_img_dir.exists():
            print(f"Empty image directory not found: {empty_img_dir}")
            return {"error": "Empty image directory not found", "skip": True}

        # Find image in empty dir
        img_files = sorted(list(empty_img_dir.glob("*.png")))
        if not img_files:
            img_files = sorted(list(empty_img_dir.glob("*.jpg")))
        if not img_files:
            print(f"No images found in {empty_img_dir}")
            return {"error": "No empty image found", "skip": True}

        image_path = empty_img_dir / 'filled.png'
        if not image_path.exists():
            image_path = img_files[0]
        phrases_path = empty_mask_dir / 'detected_phrases.json'

        phrases = load_or_detect_phrases(image_path, phrases_path, ram_model, ram_transform)
        print(f"Empty image phrases: {phrases}")

        # Save dir: data_dir / gemini_empty_img / vlm_filtering
        save_dir = exp_dir / 'gemini_empty_img' / 'vlm_filtering'

        # Use v1 or v2 method based on version
        if version == "v2":
            print(f"\n[Using V2 two-stage dominant category detection]")
            dominant_category, debug_info = vlm_filter.get_empty_dominant_category_v2(
                phrases, image_path=image_path, save_dir=save_dir
            )
        else:
            print(f"\n[Using V1 single-stage dominant category detection]")
            dominant_category, debug_info = vlm_filter.get_empty_dominant_category(
                phrases, image_path=image_path, save_dir=save_dir
            )

        # Save result in save_dir
        save_dir.mkdir(parents=True, exist_ok=True)
        with open(save_dir / 'dominant_category.json', 'w') as f:
            json.dump({
                "dominant_category": dominant_category,
                "detailed_dominant_category": debug_info.get("detailed_dominant_category"),
                "skip": debug_info.get("skip", False),
                "version": version,
            }, f, indent=4)

        result["phrases"] = phrases
        result["dominant_category"] = dominant_category
        result["detailed_dominant_category"] = debug_info.get("detailed_dominant_category")
        result["debug_info"] = debug_info
        result["save_dir"] = str(save_dir)

    elif mode == "input_get_dominant":
        # Mode: Get dominant category and editing prompt from input image
        image_path = exp_dir / 'images' / '0' / 'input.png'

        if not image_path.exists():
            print(f"Input image not found: {image_path}")
            return {"error": "Input image not found"}

        # Save dir: data_dir / images / 0 / vlm_filtering
        save_dir = exp_dir / 'images' / '0' / 'vlm_filtering'

        dominant_category, editing_prompt, debug_info = vlm_filter.get_input_dominant_category_and_prompt(
            image_path, save_dir=save_dir
        )

        # Save result
        save_dir.mkdir(parents=True, exist_ok=True)
        output_data = {
            "dominant_category": dominant_category,
            "detailed_description": debug_info.get("detailed_description"),
            "num_instances": debug_info.get("num_instances", 1),
            "editing_prompt": editing_prompt,
            "raw_editing_prompt": debug_info.get("raw_editing_prompt"),
            "confidence": debug_info.get("confidence"),
            "reasoning": debug_info.get("reasoning"),
        }
        with open(save_dir / 'input_dominant_result.json', 'w') as f:
            json.dump(output_data, f, indent=4)

        # Save editing prompt as clean_prompt.txt next to input.png
        images_dir = exp_dir / 'images' / '0'
        if editing_prompt:
            with open(images_dir / 'clean_prompt.txt', 'w') as f:
                f.write(editing_prompt)
            print(f"Saved editing prompt to {images_dir / 'clean_prompt.txt'}")

        result["dominant_category"] = dominant_category
        result["detailed_description"] = debug_info.get("detailed_description")
        result["num_instances"] = debug_info.get("num_instances", 1)
        result["editing_prompt"] = editing_prompt
        result["debug_info"] = debug_info
        result["save_dir"] = str(save_dir)

    elif mode == "full":
        # Mode 3: Combine input filtering + empty image analysis
        # Prerequisites: mode=input must have been run first
        # V1: Uses dominant category from mode=empty to remove matching phrases
        # V2: Uses VLM to check each phrase against empty image directly

        # Check for input image
        image_path = exp_dir / 'images' / '0' / 'input.png'
        if not image_path.exists():
            print(f"Input image not found: {image_path}")
            return {"error": "Input image not found"}

        # Check for filtered_phrases.json from mode=input
        input_vlm_dir = exp_dir / 'images' / '0' / 'vlm_filtering'
        filtered_phrases_path = input_vlm_dir / 'filtered_phrases.json'
        if not filtered_phrases_path.exists():
            raise FileNotFoundError(
                f"filtered_phrases.json not found at {filtered_phrases_path}. "
                f"Run mode=input first: python -m simuscene.preprocess.s11_prompt_filtering --mode input"
            )

        # Load filtered phrases from mode=input
        with open(filtered_phrases_path, 'r') as f:
            filtered_phrases = json.load(f)
        print(f"Loaded filtered phrases from mode=input: {filtered_phrases}")
        result["filtered_phrases"] = filtered_phrases

        # Find empty image
        empty_img_dir = exp_dir / 'gemini_empty_img' / '0'
        empty_image_path = None
        if empty_img_dir.exists():
            img_files = sorted(list(empty_img_dir.glob("*.png")))
            if not img_files:
                img_files = sorted(list(empty_img_dir.glob("*.jpg")))
            if img_files:
                empty_image_path = empty_img_dir / 'filled.png'
                if not empty_image_path.exists():
                    empty_image_path = img_files[0]

        if version == "v2":
            # V2: Use VLM to check each phrase against empty image directly
            print(f"\n[Using V2 full mode: VLM checks objects against empty image]")

            if empty_image_path is None:
                print("No empty image found, using filtered phrases as final")
                result["final_phrases"] = filtered_phrases
                final_reasoning = {
                    "version": "v2",
                    "skip": True,
                    "reason": "No empty image found",
                    "final_count": len(filtered_phrases),
                }
            else:
                final_phrases, verify_debug = vlm_filter.verify_objects_in_empty_scene(
                    filtered_phrases, empty_image_path, save_dir=input_vlm_dir
                )
                print(f"Final phrases: {final_phrases}")

                result["final_phrases"] = final_phrases
                result["verify_debug"] = verify_debug

                # Build final reasoning summary for v2
                final_reasoning = {
                    "version": "v2",
                    "input_phrases_count": len(filtered_phrases),
                    "objects_filtered_out": verify_debug.get("objects_in_empty_scene", []),
                    "objects_kept": verify_debug.get("objects_not_in_empty_scene", []),
                    "analysis_with_reasoning": verify_debug.get("analysis_with_reasoning", []),
                    "final_count": len(final_phrases),
                    "summary": f"Started with {len(filtered_phrases)} filtered phrases. "
                               f"Filtered out {len(verify_debug.get('objects_in_empty_scene', []))} objects visible in empty scene. "
                               f"Final count: {len(final_phrases)} phrases."
                }

            result["final_reasoning"] = final_reasoning

        else:
            # V1: Use dominant category from INPUT IMAGE to remove matching phrases
            print(f"\n[Using V1 full mode: Remove phrases matching dominant category from INPUT image]")

            # Check for input_dominant_result.json from mode=input_get_dominant
            input_dominant_path = input_vlm_dir / 'input_dominant_result.json'
            if not input_dominant_path.exists():
                raise FileNotFoundError(
                    f"input_dominant_result.json not found at {input_dominant_path}. "
                    f"Run mode=input_get_dominant first: python -m simuscene.preprocess.s11_prompt_filtering --mode input_get_dominant"
                )

            # Load input filtering reasoning if available
            input_result_path = input_vlm_dir / 'filter_input_result.json'
            input_reasoning = ""
            if input_result_path.exists():
                with open(input_result_path, 'r') as f:
                    input_result = json.load(f)
                input_reasoning = input_result.get("reasoning", "")

            # Load dominant category from INPUT IMAGE (mode=input_get_dominant)
            with open(input_dominant_path, 'r') as f:
                input_dominant_result = json.load(f)
            dominant_category = input_dominant_result.get("dominant_category")
            detailed_description = input_dominant_result.get("detailed_description")
            dominant_reasoning = input_dominant_result.get("reasoning", "")
            skip_dominant = input_dominant_result.get("skip", False) if dominant_category is None else False
            print(f"Loaded dominant category from INPUT image: {dominant_category}")
            print(f"  Detailed description: {detailed_description}")
            print(f"  Reasoning: {dominant_reasoning}")
            result["dominant_category"] = dominant_category
            result["detailed_description"] = detailed_description

            # Remove phrases matching dominant category using VLM
            analysis_with_reasoning = []
            if dominant_category and not skip_dominant:
                print(f"\nRemoving phrases matching dominant category: {dominant_category}")
                final_phrases, remove_debug = vlm_filter.remove_category_from_prompts(
                    filtered_phrases, dominant_category,
                    image_path=image_path,  # Include input image for context
                    save_dir=input_vlm_dir
                )
                print(f"Final phrases: {final_phrases}")

                result["final_phrases"] = final_phrases
                result["remove_debug"] = remove_debug
                analysis_with_reasoning = remove_debug.get("analysis_with_reasoning", [])
            else:
                print("\nNo dominant category to remove - using filtered phrases as final")
                result["final_phrases"] = filtered_phrases
                # Create default reasoning for each phrase (all kept)
                for phrase in filtered_phrases:
                    analysis_with_reasoning.append({
                        "phrase": phrase,
                        "action": "keep",
                        "reasoning": "No dominant category detected, kept by default"
                    })

            # Build final reasoning summary for v1
            final_reasoning = {
                "version": "v1",
                "step1_input_filtering": {
                    "original_count": len(filtered_phrases),
                    "reasoning": input_reasoning,
                },
                "step2_input_dominant": {
                    "dominant_category": dominant_category,
                    "detailed_description": detailed_description,
                    "skip": skip_dominant,
                    "reasoning": dominant_reasoning,
                },
                "step3_category_removal": {
                    "category_removed": dominant_category if (dominant_category and not skip_dominant) else None,
                    "analysis_with_reasoning": analysis_with_reasoning,
                },
                "final_count": len(result["final_phrases"]),
                "summary": f"Started with {len(filtered_phrases)} filtered phrases. "
                           f"{'Removed phrases matching dominant category: ' + dominant_category + '.' if (dominant_category and not skip_dominant) else 'No category removal needed.'} "
                           f"Final count: {len(result['final_phrases'])} phrases."
            }
            result["final_reasoning"] = final_reasoning

        # Save final result with reasoning
        input_vlm_dir.mkdir(parents=True, exist_ok=True)
        with open(input_vlm_dir / 'final_filtered_phrases.json', 'w') as f:
            json.dump(result["final_phrases"], f, indent=4)

        with open(input_vlm_dir / 'final_reasoning.json', 'w') as f:
            json.dump(final_reasoning, f, indent=4)
        print(f"\nSaved final reasoning to {input_vlm_dir / 'final_reasoning.json'}")

    else:
        raise ValueError(f"Unknown mode: {mode}")

    return result


def main():
    parser = argparse.ArgumentParser(description="Filter prompts using OpenAI VLM")
    parser.add_argument("--scene_dir", type=Path, required=True, help="Scene directory")
    parser.add_argument("--mode", type=str, default="full",
                        choices=["input", "empty", "full", "input_get_dominant"],
                        help="Mode: input (filter input prompts), empty (get dominant category), full (complete pipeline), input_get_dominant (get dominant category + editing prompt from input image)")
    parser.add_argument("--mask_stem_name", type=str, default="raw_mask",
                        help="Stem name for mask directory")
    parser.add_argument("--enforce_rerun", action="store_true",
                        help="Force rerun even if results exist")
    parser.add_argument("--version", type=str, default="v2",
                        choices=["v1", "v2"],
                        help="Version: v1 (single-stage), v2 (two-stage with verification, default)")
    parser.add_argument('--n_gpu', type=int, default=1, help='Number of parallel processes')
    parser.add_argument('--cur_idx', type=int, default=0, help='Current process index')
    args = parser.parse_args()

    # Enable TF32 for better performance
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Load RAM++ model only for input/empty modes (not needed for full/input_get_dominant modes)
    ram_model, ram_transform = None, None
    if args.mode in ["input", "empty"]:
        print("Loading RAM++ model...")
        ram_model, ram_transform = load_rampp_model()
        ram_model = ram_model.to("cuda")
    else:
        print(f"Skipping RAM++ model loading (not needed for {args.mode} mode)")

    # Initialize VLM filter
    vlm_filter = PromptFilteringModule()

    # Use scene_distributor to get consistently ordered/distributed scenes
    exp_dir_lists = get_scene_dirs(args.scene_dir, args.n_gpu, args.cur_idx, verbose=False)
    assert len(exp_dir_lists) > 0, f"No scenes found to process in {args.scene_dir}"

    print(f"Processing {len(exp_dir_lists)} scenes in mode: {args.mode} (version: {args.version})")

    for exp_dir in tqdm(exp_dir_lists):
        print(f"\n{'='*60}")
        print(f"Processing {exp_dir.name}... (version: {args.version})")

        # Check if already processed
        if args.mode == "full":
            result_file = exp_dir / 'images' / '0' / 'vlm_filtering' / 'final_filtered_phrases.json'
        elif args.mode == "input":
            result_file = exp_dir / 'images' / '0' / 'vlm_filtering' / 'filtered_phrases.json'
        elif args.mode == "input_get_dominant":
            result_file = exp_dir / 'images' / '0' / 'vlm_filtering' / 'input_dominant_result.json'
        else:  # empty
            result_file = exp_dir / 'gemini_empty_img' / 'vlm_filtering' / 'dominant_category.json'

        if result_file.exists() and not args.enforce_rerun:
            print(f"Result already exists at {result_file}, skipping... (use --enforce_rerun)")
            continue

        try:
            result = process_scene(
                exp_dir=exp_dir,
                mode=args.mode,
                mask_stem_name=args.mask_stem_name,
                ram_model=ram_model,
                ram_transform=ram_transform,
                version=args.version,
                vlm_filter=vlm_filter,
            )

            if "error" in result:
                print(f"Error: {result['error']}")
            else:
                print(f"Success!")
                if "final_phrases" in result:
                    print(f"Final phrases: {result['final_phrases']}")
                elif "editing_prompt" in result:
                    # input_get_dominant mode
                    print(f"Dominant category: {result['dominant_category']}")
                    print(f"Editing prompt: {result['editing_prompt']}")
                elif "filtered_phrases" in result:
                    print(f"Filtered phrases: {result['filtered_phrases']}")
                elif "dominant_category" in result:
                    print(f"Dominant category: {result['dominant_category']}")

        except Exception as e:
            print(f"Error processing {exp_dir}: {e}")
            import traceback
            traceback.print_exc()
            continue

    print("\nFiltering complete.")


if __name__ == "__main__":
    main()
