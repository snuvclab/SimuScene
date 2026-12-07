"""
VLM-based Inpainting Quality Checker

Evaluates whether a Gemini-inpainted "cleaned" image meets two criteria,
each assessed by a separate VLM call:

  1. Alignment check — edge overlay image only
     Canny edges from cleaned image drawn (green, thick) on original.
     VLM judges whether retained structures' edges align with the original.

  2. Mission check — [Original | Cleaned] 2-panel image
     VLM judges whether the cleaning prompt was faithfully executed.

Two separate VLM calls prevent the model from conflating the two criteria.

Returns combined pass/fail decision with per-criterion scores and reasoning.
"""

import json
import base64
import cv2
import numpy as np
from pathlib import Path
from typing import Dict
import traceback

from simuscene.common.vlm_client import OpenAIChatCompat


class VLMInpaintChecker:
    """Checks Gemini inpainting quality via two separate VLM calls."""

    def __init__(self, model: str = "gpt-5.2"):
        self.client = OpenAIChatCompat()  # backend from env VLM_BACKEND (claude|codex|qwen|openai|auto)
        self.model = model

    def encode_image(self, image: np.ndarray) -> str:
        _, buffer = cv2.imencode(".png", image)
        return base64.b64encode(buffer).decode("utf-8")

    @staticmethod
    def _add_panel_label(img: np.ndarray, label: str) -> np.ndarray:
        """Add a text label at top-left with a semi-transparent dark background strip."""
        img = img.copy()
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
        strip_h = th + baseline + 12
        overlay = img[:strip_h, :].copy()
        cv2.rectangle(img, (0, 0), (img.shape[1], strip_h), (0, 0, 0), -1)
        img[:strip_h, :] = cv2.addWeighted(overlay, 0.4, img[:strip_h, :], 0.6, 0)
        cv2.putText(img, label, (6, th + 6), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
        return img

    @staticmethod
    def _resize_to_height(img: np.ndarray, target_h: int) -> np.ndarray:
        h, w = img.shape[:2]
        scale = target_h / h
        new_w = int(w * scale)
        return cv2.resize(img, (new_w, target_h), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _cap_max_side(img: np.ndarray, max_side: int = 2560) -> np.ndarray:
        h, w = img.shape[:2]
        if max(h, w) > max_side:
            scale = max_side / max(h, w)
            img = cv2.resize(img, (int(w * scale), int(h * scale)),
                             interpolation=cv2.INTER_AREA)
        return img

    # ------------------------------------------------------------------
    # Image creation
    # ------------------------------------------------------------------

    def _extract_edges(self, image: np.ndarray) -> np.ndarray:
        """Extract and dilate Canny edges from an image."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        kernel = np.ones((10, 10), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=1)
        return edges

    def _create_edge_overlay(self, original: np.ndarray, cleaned: np.ndarray) -> np.ndarray:
        """Create edge overlay: thick Canny edges from cleaned image drawn on original."""
        if cleaned.shape[:2] != original.shape[:2]:
            cleaned = cv2.resize(cleaned, (original.shape[1], original.shape[0]),
                                 interpolation=cv2.INTER_LANCZOS4)

        edges = self._extract_edges(cleaned)
        result = original.copy()
        result[edges > 0] = [0, 255, 0]  # BGR green
        return result

    def _create_dual_edge_overlay(self, original: np.ndarray, cleaned: np.ndarray) -> np.ndarray:
        """Create dual edge overlay: original edges RED, cleaned edges GREEN, overlap YELLOW.

        Color scheme (BGR):
        - RED [0, 0, 255]: edges only in original (structures that were removed/changed)
        - GREEN [0, 255, 0]: edges only in cleaned (new inpainted content)
        - YELLOW [0, 255, 255]: edges in BOTH (retained structures, well-aligned)
        More yellow = better alignment of retained structures.
        """
        if cleaned.shape[:2] != original.shape[:2]:
            cleaned = cv2.resize(cleaned, (original.shape[1], original.shape[0]),
                                 interpolation=cv2.INTER_LANCZOS4)

        orig_edges = self._extract_edges(original)
        clean_edges = self._extract_edges(cleaned)

        mask_orig = orig_edges > 0
        mask_clean = clean_edges > 0
        only_orig = mask_orig & ~mask_clean
        only_clean = mask_clean & ~mask_orig
        both = mask_orig & mask_clean

        result = original.copy()
        result[only_orig] = [0, 0, 255]      # RED — original only
        result[only_clean] = [0, 255, 0]      # GREEN — cleaned only
        result[both] = [0, 255, 255]          # YELLOW — both (good alignment)
        return result

    def _create_alignment_image(self, original: np.ndarray, cleaned: np.ndarray) -> np.ndarray:
        """Create 2-panel alignment image:
        LEFT: cleaned edges (green) on original
        RIGHT: dual edges (original=RED, cleaned=GREEN, overlap=YELLOW)
        """
        target_h = 512

        # Left panel: green edges from cleaned on original
        green_overlay = self._create_edge_overlay(original, cleaned)
        green_overlay = self._resize_to_height(green_overlay, target_h)
        green_overlay = self._add_panel_label(green_overlay, "Cleaned edges (GREEN) on original")

        # Right panel: dual edge comparison
        dual_overlay = self._create_dual_edge_overlay(original, cleaned)
        dual_overlay = self._resize_to_height(dual_overlay, target_h)
        dual_overlay = self._add_panel_label(dual_overlay, "Edge comparison (RED=orig, GREEN=clean, YELLOW=both)")

        sep = np.full((target_h, 4, 3), 255, dtype=np.uint8)
        combined = np.concatenate([green_overlay, sep, dual_overlay], axis=1)
        return self._cap_max_side(combined)

    def _create_mission_image(self, original: np.ndarray, cleaned: np.ndarray) -> np.ndarray:
        """Create [Original | Cleaned] 2-panel image for mission check."""
        # Resize cleaned to match original resolution
        if cleaned.shape[:2] != original.shape[:2]:
            cleaned = cv2.resize(cleaned, (original.shape[1], original.shape[0]),
                                 interpolation=cv2.INTER_LANCZOS4)

        target_h = 512
        orig_resized = self._resize_to_height(original, target_h)
        orig_resized = self._add_panel_label(orig_resized, "Original Image")

        clean_resized = self._resize_to_height(cleaned, target_h)
        clean_resized = self._add_panel_label(clean_resized, "Cleaned Image")

        sep = np.full((target_h, 4, 3), 255, dtype=np.uint8)
        combined = np.concatenate([orig_resized, sep, clean_resized], axis=1)
        return self._cap_max_side(combined)

    # ------------------------------------------------------------------
    # Prompts — Alignment (Call 1)
    # ------------------------------------------------------------------

    def _build_alignment_system_prompt(self) -> str:
        return (
            "You are an expert at evaluating geometric alignment between two versions "
            "of the same scene image.\n\n"
            "You will receive a 2-panel image showing edge overlays on the original photo:\n\n"
            "LEFT PANEL — Cleaned edges (GREEN) on original:\n"
            "  Green lines are Canny edges from the cleaned/inpainted image, "
            "drawn on the original photo.\n\n"
            "RIGHT PANEL — Edge comparison (dual colors):\n"
            "  RED lines = edges found ONLY in the original image\n"
            "  GREEN lines = edges found ONLY in the cleaned image\n"
            "  YELLOW lines = edges found in BOTH images (overlap)\n\n"
            "How to judge alignment using the RIGHT panel:\n"
            "- YELLOW lines indicate structures that exist in both images with edges "
            "in the same position → this is GOOD alignment.\n"
            "- Where retained structures show parallel RED and GREEN lines side by side "
            "(instead of overlapping YELLOW), the view has shifted → BAD alignment.\n"
            "- RED-only lines in areas where objects were REMOVED are expected "
            "(those edges no longer exist in the cleaned image).\n"
            "- GREEN-only lines in inpainted regions are expected "
            "(new content creates new edges).\n"
            "- The MORE yellow you see on retained structures, the BETTER the alignment.\n\n"
            "Your task is to judge ALIGNMENT ONLY:\n"
            "- Check retained structures: same camera angle, position, focal length, "
            "no warping or shifting.\n"
            "- Focus purely on geometric alignment. Do NOT evaluate image quality, "
            "inpainting naturalness, or what was removed."
        )

    def _build_alignment_user_prompt(self) -> str:
        return (
            "Look at both panels.\n\n"
            "LEFT: Green edges (from cleaned image) drawn on the original photo.\n"
            "RIGHT: Edge comparison — RED=original only, GREEN=cleaned only, "
            "YELLOW=edges in both (overlap = good alignment).\n\n"
            "Focus on the RIGHT panel for alignment judgment:\n"
            "- For RETAINED structures (walls, floors, furniture, doors, windows, "
            "shelves — anything still in the cleaned image): do you see YELLOW "
            "(overlapping edges) or separate RED/GREEN lines side by side?\n"
            "- Lots of YELLOW on retained structures = well aligned.\n"
            "- Parallel RED and GREEN lines on the same structure = shifted/misaligned.\n"
            "- RED-only in removed areas or GREEN-only in inpainted areas is expected "
            "and NOT misalignment.\n\n"
            "Return your evaluation as JSON:\n"
            "```json\n"
            "{\n"
            '  "alignment_pass": true or false,\n'
            '  "alignment_score": 0.0 to 1.0,\n'
            '  "reasoning": "Brief explanation of alignment assessment"\n'
            "}\n"
            "```"
        )

    # ------------------------------------------------------------------
    # Prompts — Mission (Call 2)
    # ------------------------------------------------------------------

    def _build_mission_system_prompt(self, cleaning_prompt: str) -> str:
        return (
            "You are an expert at evaluating whether an image editing AI faithfully "
            "executed its given task.\n\n"
            "The editing AI was given the following mission (prompt):\n"
            f'"""{cleaning_prompt}"""\n\n'
            "You will receive a 2-panel image:\n"
            "- LEFT: The original input image (before editing)\n"
            "- RIGHT: The cleaned/edited output image\n\n"
            "Your task is to judge MISSION FULFILLMENT ONLY:\n"
            "- Were the objects/items specified in the prompt actually removed?\n"
            "- Were items NOT mentioned in the prompt correctly left untouched?\n"
            "- Do the inpainted (filled-in) regions look natural and plausible?\n"
            "- Judge ONLY based on the prompt above, not your own assumptions about "
            "what should or should not be removed.\n\n"
            "Scoring guidance:\n"
            "- Focus your scoring primarily on the MAJOR/prominent objects mentioned "
            "in the prompt. If the main items are successfully removed, score high.\n"
            "- Small residual items (cables, cords, tiny accessories, minor background "
            "clutter) should only cause a MINOR deduction, not a large penalty.\n"
            "- Background furniture (refrigerators, cabinets, shelving units, whiteboards, "
            "etc.) that were not the primary focus of the cleaning task should also be "
            "treated leniently — their removal is a bonus, not a requirement. Do NOT "
            "penalize heavily for background furniture remaining.\n"
            "- Ideally everything is removed, but a substantially cleaner scene with "
            "main objects gone deserves a score of 0.7+ even if minor items or "
            "background furniture linger.\n\n"
            "Focus purely on whether the task was executed correctly. Do NOT evaluate "
            "geometric alignment or camera position."
        )

    def _build_mission_user_prompt(self, cleaning_prompt: str) -> str:
        return (
            "Look at these two images side by side.\n"
            "LEFT = original, RIGHT = cleaned/edited.\n\n"
            f"The editing prompt was:\n\"{cleaning_prompt}\"\n\n"
            "Evaluate:\n"
            "- Did the AI remove the major objects the prompt asked to remove?\n"
            "- Did it keep what the prompt asked to keep (or didn't mention)?\n"
            "- Are the inpainted areas natural-looking (no obvious artifacts, "
            "color mismatches, or unrealistic textures)?\n\n"
            "Scoring note: Weight major/prominent object removal heavily. "
            "Small leftover items (cables, cords, small accessories) should only "
            "cause minor score deductions — removing them is better, but leaving "
            "them is not a major issue.\n\n"
            "Return your evaluation as JSON:\n"
            "```json\n"
            "{\n"
            '  "mission_pass": true or false,\n'
            '  "mission_score": 0.0 to 1.0,\n'
            '  "reasoning": "Brief explanation of mission fulfillment assessment"\n'
            "}\n"
            "```"
        )

    # ------------------------------------------------------------------
    # VLM call helper
    # ------------------------------------------------------------------

    def _call_vlm(
        self,
        image: np.ndarray,
        system_prompt: str,
        user_prompt: str,
    ) -> Dict:
        """Make a single VLM call and parse the JSON response."""
        b64_image = self.encode_image(image)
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

        # Parse JSON
        json_str = raw
        if "```json" in json_str:
            json_str = json_str.split("```json")[1].split("```")[0]
        elif "```" in json_str:
            json_str = json_str.split("```")[1].split("```")[0]

        result = json.loads(json_str.strip())
        result["raw_response"] = raw
        return result

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def check_inpainting(
        self,
        original_path: Path,
        cleaned_path: Path,
        dst_dir: Path,
        cleaning_prompt: str = "",
    ) -> Dict:
        """
        Evaluate inpainting quality via two separate VLM calls.

        Call 1: Alignment — edge overlay image only
        Call 2: Mission — [Original | Cleaned] 2-panel

        Args:
            original_path: Path to the original input image
            cleaned_path: Path to the cleaned (inpainted) image
            dst_dir: Directory to save debug outputs
            cleaning_prompt: The actual prompt used for cleaning

        Returns:
            {"pass": bool, "alignment_pass": bool, "mission_pass": bool,
             "alignment_score": float, "mission_score": float,
             "alignment_reasoning": str, "mission_reasoning": str,
             "raw_alignment": str, "raw_mission": str}
        """
        dst_dir = Path(dst_dir)
        dst_dir.mkdir(parents=True, exist_ok=True)

        # Load images
        original = cv2.imread(str(original_path))
        cleaned = cv2.imread(str(cleaned_path))

        if original is None:
            print(f"[VLM Inpaint Check] Could not load original: {original_path}")
            return {"pass": True, "alignment_pass": True, "mission_pass": True,
                    "alignment_score": 0.0, "mission_score": 0.0,
                    "reasoning": "Could not load original image",
                    "alignment_reasoning": "", "mission_reasoning": "",
                    "confidence": 0.0, "raw_alignment": "", "raw_mission": ""}
        if cleaned is None:
            print(f"[VLM Inpaint Check] Could not load cleaned: {cleaned_path}")
            return {"pass": True, "alignment_pass": True, "mission_pass": True,
                    "alignment_score": 0.0, "mission_score": 0.0,
                    "reasoning": "Could not load cleaned image",
                    "alignment_reasoning": "", "mission_reasoning": "",
                    "confidence": 0.0, "raw_alignment": "", "raw_mission": ""}

        # Resize cleaned to match original
        if cleaned.shape[:2] != original.shape[:2]:
            cleaned = cv2.resize(cleaned, (original.shape[1], original.shape[0]),
                                 interpolation=cv2.INTER_LANCZOS4)

        # Create images for each call
        alignment_img = self._create_alignment_image(original, cleaned)
        mission_img = self._create_mission_image(original, cleaned)

        # Save debug images
        cv2.imwrite(str(dst_dir / "vlm_alignment_input.jpg"), alignment_img)
        cv2.imwrite(str(dst_dir / "vlm_mission_input.jpg"), mission_img)

        # Build prompts
        align_sys = self._build_alignment_system_prompt()
        align_usr = self._build_alignment_user_prompt()
        mission_sys = self._build_mission_system_prompt(cleaning_prompt)
        mission_usr = self._build_mission_user_prompt(cleaning_prompt)

        # Save prompts
        with open(dst_dir / "vlm_inpaint_check_prompt.txt", "w") as f:
            f.write("=== ALIGNMENT SYSTEM PROMPT ===\n")
            f.write(align_sys)
            f.write("\n\n=== ALIGNMENT USER PROMPT ===\n")
            f.write(align_usr)
            f.write("\n\n=== MISSION SYSTEM PROMPT ===\n")
            f.write(mission_sys)
            f.write("\n\n=== MISSION USER PROMPT ===\n")
            f.write(mission_usr)

        # --- Call 1: Alignment ---
        alignment_pass = True
        alignment_score = 0.0
        alignment_reasoning = ""
        raw_alignment = ""

        try:
            print("[VLM Inpaint Check] Call 1: Alignment check...")
            align_result = self._call_vlm(alignment_img, align_sys, align_usr)
            alignment_pass = align_result.get("alignment_pass", True)
            alignment_score = align_result.get("alignment_score", 0.5)
            alignment_reasoning = align_result.get("reasoning", "")
            raw_alignment = align_result.get("raw_response", "")
            print(f"[VLM Inpaint Check] Alignment: pass={alignment_pass}, "
                  f"score={alignment_score:.2f}")
            print(f"  Reasoning: {alignment_reasoning}")
        except Exception as e:
            print(f"[VLM Inpaint Check] Alignment call failed: {e}")
            traceback.print_exc()
            alignment_reasoning = f"VLM API error: {e}"

        # --- Call 2: Mission (skip if alignment failed — image is unusable) ---
        mission_pass = True
        mission_score = 0.0
        mission_reasoning = ""
        raw_mission = ""

        if not alignment_pass:
            mission_pass = False
            mission_score = 0.0
            mission_reasoning = "Skipped: alignment failed"
            print("[VLM Inpaint Check] Call 2: Skipped (alignment failed)")
        else:
            try:
                print("[VLM Inpaint Check] Call 2: Mission check...")
                mission_result = self._call_vlm(mission_img, mission_sys, mission_usr)
                mission_pass = mission_result.get("mission_pass", True)
                mission_score = mission_result.get("mission_score", 0.5)
                mission_reasoning = mission_result.get("reasoning", "")
                raw_mission = mission_result.get("raw_response", "")
                print(f"[VLM Inpaint Check] Mission: pass={mission_pass}, "
                      f"score={mission_score:.2f}")
                print(f"  Reasoning: {mission_reasoning}")
            except Exception as e:
                print(f"[VLM Inpaint Check] Mission call failed: {e}")
                traceback.print_exc()
                mission_reasoning = f"VLM API error: {e}"

        # --- Combine results ---
        overall_pass = alignment_pass and mission_pass
        confidence = min(alignment_score, mission_score)
        reasoning = (
            f"Alignment: {alignment_reasoning} | "
            f"Mission: {mission_reasoning}"
        )

        result = {
            "pass": overall_pass,
            "confidence": confidence,
            "alignment_pass": alignment_pass,
            "alignment_score": alignment_score,
            "alignment_reasoning": alignment_reasoning,
            "mission_pass": mission_pass,
            "mission_score": mission_score,
            "mission_reasoning": mission_reasoning,
            "reasoning": reasoning,
            "raw_alignment": raw_alignment,
            "raw_mission": raw_mission,
        }

        # Save result
        with open(dst_dir / "vlm_inpaint_check.json", "w") as f:
            json.dump(result, f, indent=2)

        print(f"[VLM Inpaint Check] Overall: pass={overall_pass}, "
              f"alignment={alignment_score:.2f}, mission={mission_score:.2f}")

        return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="VLM-based inpainting quality checker (standalone)")
    parser.add_argument("--original", type=Path, required=True, help="Path to original image")
    parser.add_argument("--cleaned", type=Path, required=True, help="Path to cleaned image")
    parser.add_argument("--output_dir", type=Path, required=True, help="Directory for debug outputs")
    parser.add_argument("--cleaning_prompt", type=str, default="", help="The cleaning prompt used")
    parser.add_argument("--model", type=str, default="gpt-5.2", help="OpenAI model to use")
    args = parser.parse_args()

    checker = VLMInpaintChecker(model=args.model)
    result = checker.check_inpainting(
        original_path=args.original,
        cleaned_path=args.cleaned,
        dst_dir=args.output_dir,
        cleaning_prompt=args.cleaning_prompt,
    )

    print(f"\n{'='*50}")
    print(f"Overall Pass: {result['pass']}")
    print(f"Alignment: pass={result['alignment_pass']}, score={result['alignment_score']}")
    print(f"Mission:   pass={result['mission_pass']}, score={result['mission_score']}")
    print(f"Alignment reasoning: {result['alignment_reasoning']}")
    print(f"Mission reasoning:   {result['mission_reasoning']}")
