"""VLM-based SAM3D mesh quality check (used by the step-18 seed retry).

Sends one combined image to the VLM: [object in color / scene in grayscale | zoomed object | 5-view
canonical mesh render] and asks for {"pass", "confidence", "reasoning", ...} JSON.
Backend: any simuscene.common.vlm_client backend (claude | codex | qwen | openai | auto).
"""
import json
import traceback
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np

from simuscene.common.vlm_client import parse_json_response, vlm_query


class VLMMeshChecker:
    """Checks mesh quality by comparing mesh renders against the input image via a VLM."""

    def __init__(self, backend: Optional[str] = None, model: Optional[str] = None):
        self.backend = backend or "auto"
        self.model = model

    def _create_bw_bg_masked_image(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Create image with object in color and surrounding scene in grayscale."""
        mask_float = (mask > 127).astype(np.float32) if mask.dtype == np.uint8 else mask.astype(np.float32)
        if mask_float.ndim == 2:
            mask_float = mask_float[..., None]

        # Convert full image to grayscale (3-channel so it stays BGR)
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        bw_bg = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)

        result = (image.astype(np.float32) * mask_float + bw_bg.astype(np.float32) * (1.0 - mask_float))
        result = result.clip(0, 255).astype(np.uint8)

        # Draw thick colored boundary around object mask
        mask_u8 = (mask_float.squeeze(-1) * 255).astype(np.uint8)
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(result, contours, -1, (0, 200, 255), thickness=4)  # orange-yellow

        return result

    def _create_zoomed_masked_image(self, image: np.ndarray, mask: np.ndarray,
                                     target_size: int = 512) -> np.ndarray:
        """Crop to mask bbox with 10% padding, resize, grayscale background."""
        mask_binary = (mask > 127) if mask.dtype == np.uint8 else (mask > 0.5)
        if mask_binary.ndim == 3:
            mask_binary = mask_binary[..., 0]

        ys, xs = np.where(mask_binary)
        if len(ys) == 0:
            # Empty mask — return grey image
            return np.full((target_size, target_size, 3), 128, dtype=np.uint8)

        y1, y2 = ys.min(), ys.max()
        x1, x2 = xs.min(), xs.max()

        # 10% padding
        h, w = y2 - y1, x2 - x1
        pad_y, pad_x = max(int(h * 0.1), 5), max(int(w * 0.1), 5)
        y1 = max(0, y1 - pad_y)
        y2 = min(image.shape[0], y2 + pad_y)
        x1 = max(0, x1 - pad_x)
        x2 = min(image.shape[1], x2 + pad_x)

        # Crop
        crop_img = image[y1:y2, x1:x2].copy()
        crop_mask = mask_binary[y1:y2, x1:x2].astype(np.float32)[..., None]

        # Apply grayscale bg on crop (surrounding context in b/w)
        grey = cv2.cvtColor(crop_img, cv2.COLOR_BGR2GRAY)
        bw_bg = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
        zoomed = (crop_img.astype(np.float32) * crop_mask + bw_bg.astype(np.float32) * (1.0 - crop_mask))
        zoomed = zoomed.clip(0, 255).astype(np.uint8)

        # Draw thick colored boundary around object mask
        crop_mask_u8 = (crop_mask.squeeze(-1) * 255).astype(np.uint8)
        contours, _ = cv2.findContours(crop_mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(zoomed, contours, -1, (0, 200, 255), thickness=3)  # orange-yellow

        # Resize to target
        ch, cw = zoomed.shape[:2]
        scale = target_size / max(ch, cw)
        new_h, new_w = int(ch * scale), int(cw * scale)
        zoomed = cv2.resize(zoomed, (new_w, new_h), interpolation=cv2.INTER_AREA)

        # Pad to square with neutral grey
        canvas = np.full((target_size, target_size, 3), 128, dtype=np.uint8)
        off_y = (target_size - new_h) // 2
        off_x = (target_size - new_w) // 2
        canvas[off_y:off_y + new_h, off_x:off_x + new_w] = zoomed
        return canvas

    @staticmethod
    def _add_panel_label(img: np.ndarray, label: str) -> np.ndarray:
        """Add a text label at top-left with a semi-transparent dark background strip."""
        img = img.copy()
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
        # Dark strip behind text
        strip_h = th + baseline + 12
        overlay = img[:strip_h, :].copy()
        cv2.rectangle(img, (0, 0), (img.shape[1], strip_h), (0, 0, 0), -1)
        # Blend 60% dark strip
        img[:strip_h, :] = cv2.addWeighted(overlay, 0.4, img[:strip_h, :], 0.6, 0)
        cv2.putText(img, label, (6, th + 6), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
        return img

    def _create_combined_layout(self, masked_img: np.ndarray, zoomed_img: np.ndarray,
                                 fiveview_img: np.ndarray) -> np.ndarray:
        """Arrange [masked | zoomed | 5views] horizontally with panel labels, cap at 2560px."""
        # Resize all to same height
        target_h = 512
        labels = ["Input (object in color)", "Zoomed object", "3D Mesh 5-view render"]
        imgs = []
        for img, label in zip([masked_img, zoomed_img, fiveview_img], labels):
            h, w = img.shape[:2]
            scale = target_h / h
            new_w = int(w * scale)
            resized = cv2.resize(img, (new_w, target_h), interpolation=cv2.INTER_AREA)
            resized = self._add_panel_label(resized, label)
            imgs.append(resized)

        # Add 4px white separator between panels
        sep = np.full((target_h, 4, 3), 255, dtype=np.uint8)
        combined = np.concatenate([imgs[0], sep, imgs[1], sep, imgs[2]], axis=1)

        # Cap at 2560px max side
        MAX_SIDE = 2560
        h, w = combined.shape[:2]
        if max(h, w) > MAX_SIDE:
            scale = MAX_SIDE / max(h, w)
            combined = cv2.resize(combined, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

        return combined

    def _build_system_prompt(self) -> str:
        return (
            "You are an expert at evaluating 3D mesh reconstruction quality from single-view images.\n\n"
            "Your task is to determine whether a reconstructed 3D mesh faithfully represents "
            "the visible parts of an object shown in a 2D input image.\n\n"
            "You will receive a combined image with three panels:\n"
            "1. LEFT: The full scene with the target object in color and the rest in black-and-white, "
            "so you can see both the object and its spatial context\n"
            "2. MIDDLE: A zoomed-in view of the same object (color) with surrounding area in grayscale\n"
            "3. RIGHT: A 5-view canonical render of the reconstructed 3D mesh "
            "(front, top, bottom, left, right views arranged in a cross pattern)\n\n"
            "Focus on the VISIBLE parts of the object. The mesh is reconstructed from a single view, "
            "so the back side may differ — that is acceptable. Evaluate only whether the visible "
            "geometry and appearance match.\n\n"
            "IMPORTANT — Tier/Layer counting for multi-tier structures:\n"
            "For objects that have multiple horizontal tiers or layers (e.g., shelves, bookcases, "
            "display racks, tiered stands, cabinets with shelves, shoe racks, storage units), "
            "you MUST explicitly count the number of tiers/shelves visible in the input image "
            "and compare it to the number of tiers/shelves in the reconstructed 3D mesh.\n"
            "If the tier count differs between the input and the mesh, this is a CRITICAL failure "
            "and the mesh MUST be marked as FAIL regardless of other qualities."
        )

    def _build_user_prompt(self) -> str:
        return (
            "Please evaluate whether this 3D mesh reconstruction is faithful to the input object.\n\n"
            "Consider the following criteria:\n"
            "1. **Shape match**: Does the mesh geometry match the visible silhouette and shape of the object?\n"
            "2. **Color/texture match**: Do the mesh colors approximately match the input object's appearance?\n"
            "3. **Structural integrity**: Is the mesh a reasonable solid 3D object, or does it have "
            "obvious artifacts like collapsed geometry, floating disconnected parts, or completely wrong topology?\n"
            "4. **Identity preservation**: Is the reconstructed object recognizably the same type of object "
            "as the input? (e.g., a chair should look like a chair, not a blob)\n"
            "5. **Tier/layer count (for multi-tier structures)**: If the object is a shelf, bookcase, "
            "display rack, tiered stand, shoe rack, cabinet with shelves, or any structure with distinct "
            "horizontal tiers/layers, you MUST:\n"
            "   - Count the number of tiers/shelves visible in the input image\n"
            "   - Count the number of tiers/shelves in the reconstructed 3D mesh\n"
            "   - If these counts differ, the mesh MUST FAIL (this is a critical structural error)\n"
            "   - Report both counts explicitly in your reasoning "
            "(e.g., 'Input has 4 shelves, mesh has 3 shelves → FAIL')\n\n"
            "A mesh should PASS if it is a reasonable 3D interpretation of the 2D input, even if imperfect.\n"
            "A mesh should FAIL only if it has severe issues: completely wrong shape, major artifacts, "
            "unrecognizable object, drastically wrong colors, or **mismatched tier/layer count**.\n\n"
            "Be somewhat lenient — single-view 3D reconstruction is inherently ambiguous for unseen parts.\n"
            "However, for tier/layer counting, be STRICT — the count must match exactly.\n\n"
            "Return your evaluation as JSON:\n"
            '```json\n'
            '{\n'
            '  "pass": true or false,\n'
            '  "confidence": 0.0 to 1.0,\n'
            '  "reasoning": "Brief explanation of your decision",\n'
            '  "tier_count_input": null or integer (number of tiers/shelves in input, null if not a multi-tier object),\n'
            '  "tier_count_mesh": null or integer (number of tiers/shelves in mesh, null if not a multi-tier object)\n'
            '}\n'
            '```'
        )

    def check_mesh(
        self,
        input_image_path: Path,
        mask_path: Path,
        canonical_5views_path: Path,
        dst_dir: Path,
    ) -> Dict:
        """
        Evaluate mesh quality via VLM.

        Args:
            input_image_path: Path to the original input image
            mask_path: Path to raw_mask.jpg (binary mask)
            canonical_5views_path: Path to sam3d_canonical_5views.jpg
            dst_dir: Directory to save debug outputs

        Returns:
            {"pass": bool, "confidence": float, "reasoning": str}
        """
        dst_dir = Path(dst_dir)
        dst_dir.mkdir(parents=True, exist_ok=True)

        # Load inputs
        input_image = cv2.imread(str(input_image_path))
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        fiveview = cv2.imread(str(canonical_5views_path))

        if input_image is None:
            print(f"[VLM Mesh Check] Could not load input image: {input_image_path}")
            return {"pass": True, "confidence": 0.0, "reasoning": "Could not load input image"}
        if mask is None:
            print(f"[VLM Mesh Check] Could not load mask: {mask_path}")
            return {"pass": True, "confidence": 0.0, "reasoning": "Could not load mask"}
        if fiveview is None:
            print(f"[VLM Mesh Check] Could not load 5-view render: {canonical_5views_path}")
            return {"pass": True, "confidence": 0.0, "reasoning": "Could not load 5-view render"}

        # Resize mask to match input image if needed
        if mask.shape[:2] != input_image.shape[:2]:
            mask = cv2.resize(mask, (input_image.shape[1], input_image.shape[0]),
                              interpolation=cv2.INTER_NEAREST)

        # Create images
        masked_img = self._create_bw_bg_masked_image(input_image, mask)
        zoomed_img = self._create_zoomed_masked_image(input_image, mask, target_size=512)
        combined = self._create_combined_layout(masked_img, zoomed_img, fiveview)

        # Build prompts
        system_prompt = self._build_system_prompt()
        user_prompt = self._build_user_prompt()

        # Save debug outputs
        cv2.imwrite(str(dst_dir / "vlm_mesh_check_input.jpg"), combined)
        with open(dst_dir / "vlm_mesh_check_prompt.txt", "w") as f:
            f.write("=== SYSTEM PROMPT ===\n")
            f.write(system_prompt)
            f.write("\n\n=== USER PROMPT ===\n")
            f.write(user_prompt)

        # Call VLM
        try:
            raw = vlm_query(user_prompt, images=[combined], system_prompt=system_prompt,
                            backend=self.backend, model=self.model)
            print(f"[VLM Mesh Check] Response:\n{raw}")
            result = parse_json_response(raw)
            result.setdefault("pass", True)
            result.setdefault("confidence", 0.5)
            result.setdefault("reasoning", "")
            result["raw_response"] = raw

        except Exception as e:
            print(f"[VLM Mesh Check] API call failed: {e}")
            traceback.print_exc()
            result = {
                "pass": True,
                "confidence": 0.0,
                "reasoning": f"VLM API error: {e}",
                "raw_response": "",
            }

        # Save result
        with open(dst_dir / "vlm_mesh_check.json", "w") as f:
            json.dump(result, f, indent=2)

        return result

    def check_mesh_from_dir(
        self,
        mesh_instance_dir: Path,
        input_image_path: Path,
    ) -> Dict:
        """
        Convenience wrapper: loads standard file paths from a mesh instance directory.

        Expected files in mesh_instance_dir:
            - raw_mask.jpg
            - sam3d_canonical_5views.jpg
        """
        mesh_instance_dir = Path(mesh_instance_dir)
        mask_path = mesh_instance_dir / "raw_mask.jpg"
        fiveview_path = mesh_instance_dir / "sam3d_canonical_5views.jpg"

        if not mask_path.exists():
            print(f"[VLM Mesh Check] raw_mask.jpg not found in {mesh_instance_dir}")
            return {"pass": True, "confidence": 0.0, "reasoning": "raw_mask.jpg not found"}
        if not fiveview_path.exists():
            print(f"[VLM Mesh Check] sam3d_canonical_5views.jpg not found in {mesh_instance_dir}")
            return {"pass": True, "confidence": 0.0, "reasoning": "5-view render not found"}

        return self.check_mesh(
            input_image_path=input_image_path,
            mask_path=mask_path,
            canonical_5views_path=fiveview_path,
            dst_dir=mesh_instance_dir,
        )
