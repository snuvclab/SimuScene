"""
VLM-based Wall-Hang Detection Module

For each object in <stage2_stem>/meshes/, queries a VLM (claude | codex | qwen | openai) to determine whether
the object is "standing" (floor-supported) or "hanging" (wall/ceiling-mounted).

Outputs fixed_on_wall.txt listing mesh indices of hanging objects, with optional
pin count (1 = can swing, 2 = rigidly mounted).

Debug logs (request image, prompt, response) are saved per-object under
  meshes/{idx}/wall_hang_vlm_debug/
and a scene-level summary under
  meshes/wall_hang_vlm_debug/
"""

import json
import argparse
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, Optional
from tqdm import tqdm

from simuscene.common.vlm_client import BACKENDS, vlm_query
from simuscene.preprocess._common import get_scene_dirs


SYSTEM_PROMPT = """You are an expert at analyzing how objects are physically supported in indoor scenes.
Your task: determine whether a specific highlighted object is "standing" (resting on a surface via gravity) or "hanging" (directly attached to a wall/ceiling, and would fall if that attachment were removed).

CRITICAL RULE: Only classify the object's OWN attachment. Do NOT trace the support chain further. If an object is simply resting on top of something — even a wall-mounted shelf — it is "standing". Whether the shelf itself is hanging is irrelevant."""

USER_PROMPT_TEMPLATE = """Analyze the highlighted object in the image.

IMAGE LAYOUT:
- LEFT: Scene with the target object highlighted (colored mask overlay + bounding box + label)
- RIGHT: Same scene with background desaturated to grayscale — the full-color region is the target object

TARGET OBJECT:
- Mesh index: {idx}
- Description: "{phrase}"
- Bounding box: [{x1}, {y1}, {x2}, {y2}]

Determine this object's physical support type. You MUST reason through these steps explicitly:

STEP 1 — IDENTIFY THE OBJECT: What is this object and where exactly is it in the scene?

STEP 2 — HOW IS THIS OBJECT ITSELF SUPPORTED?
  Ask: "If I only remove this object's own attachment point, does it fall?"
  - Is it RESTING ON a surface (floor, desk, shelf, another object)? Gravity keeps it there with no attachment needed → "standing".
  - Is it DIRECTLY ATTACHED to a wall or ceiling (screwed, bolted, nailed, hung on a hook)? Removing that attachment causes it to fall → "hanging".
  - STOP HERE. Do NOT ask whether the surface it rests on is itself hanging or floor-connected. That is irrelevant.

  Examples:
  - Book on a wall-mounted shelf → book just RESTS on shelf surface → "standing" (the shelf's status is irrelevant)
  - Vase on a floating desk → vase RESTS on desk → "standing"
  - Wall-mounted shelf itself → shelf is ATTACHED to wall, remove attachment → falls → "hanging"
  - Picture frame hung on a nail → frame is ATTACHED to wall → "hanging"
  - Coat on a hook → coat is ATTACHED to hook → "hanging"
  - TV on a TV stand → TV RESTS on stand → "standing"
  - Wall-mounted TV → TV is ATTACHED to wall bracket → "hanging"
  - Object leaning against wall but sitting on floor → RESTS on floor → "standing"

STEP 3 — (Only if hanging) DETERMINE PIN COUNT:
  - 1 pin: hangs from a single point, could swing/rotate (e.g., coat on hook, hanging plant, pendant lamp)
  - 2 pins: rigidly mounted at multiple points, cannot rotate (e.g., picture frame, wall-mounted TV, mirror, towel rack, shelf brackets)

Return ONLY valid JSON (no markdown, no extra text):
{{
  "step1_identify": "what is this object and where is it?",
  "step2_own_support": "how is THIS object supported? resting on what surface, OR attached to what wall/ceiling point?",
  "support": "standing" or "hanging",
  "standing_on": "the immediate surface/object it rests on (e.g., 'wall-mounted shelf', 'floor', 'wooden desk'). Use null if hanging.",
  "hanging_from": "what it is directly mounted/hung on (e.g., 'wall nail', 'ceiling bracket', 'wall hook'). Use null if standing.",
  "num_pins": 0 for standing, 1 or 2 for hanging
}}"""



def compose_query_image(
    scene_image: np.ndarray,
    mask: np.ndarray,
    phrase: str,
    idx: int,
    overlay_color: Tuple[int, int, int] = (0, 255, 0),
    overlay_alpha: float = 0.35,
) -> np.ndarray:
    """
    Create two-panel image:
      LEFT:  scene + colored mask overlay + bbox + label
      RIGHT: grayscale scene background + full-color object region + bbox + label
    """
    h, w = scene_image.shape[:2]
    mask_bool = mask > 127

    # Compute bbox from mask
    ys, xs = np.where(mask_bool)
    if len(ys) == 0:
        return scene_image  # empty mask fallback
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())

    # --- Left panel: scene + colored mask overlay + bbox ---
    left = scene_image.copy()
    # Semi-transparent color overlay on mask region
    overlay = left.copy()
    overlay[mask_bool] = overlay_color
    cv2.addWeighted(overlay, overlay_alpha, left, 1 - overlay_alpha, 0, left)
    # Draw bbox
    cv2.rectangle(left, (x1, y1), (x2, y2), overlay_color, 3)
    # Draw label
    label = f"{idx}: {phrase}"
    font_scale, thickness = 0.8, 2
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    # Background for label readability
    lx, ly = x1 + 4, y1 + th + 8
    cv2.rectangle(left, (lx - 2, ly - th - 4), (lx + tw + 2, ly + 4), (255, 255, 255), -1)
    cv2.putText(left, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness)

    # --- Right panel: grayscale bg + color object ---
    gray = cv2.cvtColor(scene_image, cv2.COLOR_BGR2GRAY)
    right = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    right[mask_bool] = scene_image[mask_bool]
    # Same bbox + label on right
    cv2.rectangle(right, (x1, y1), (x2, y2), overlay_color, 3)
    cv2.rectangle(right, (lx - 2, ly - th - 4), (lx + tw + 2, ly + 4), (255, 255, 255), -1)
    cv2.putText(right, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness)

    # Concatenate horizontally
    combined = np.concatenate([left, right], axis=1)

    # Resize if too large for API
    MAX_SIDE = 2560
    ch, cw = combined.shape[:2]
    if max(ch, cw) > MAX_SIDE:
        scale = MAX_SIDE / max(ch, cw)
        combined = cv2.resize(combined, (int(cw * scale), int(ch * scale)))

    return combined, (x1, y1, x2, y2)


def parse_json_response(raw: str) -> dict:
    """Parse JSON from VLM response, handling markdown code blocks."""
    text = raw.strip()
    if "```json" in text:
        text = text.split("```json")[1].split("```")[0]
    elif "```" in text:
        text = text.split("```")[1].split("```")[0]
    return json.loads(text.strip())


def query_vlm(
    combined_image: np.ndarray,
    idx: int,
    phrase: str,
    bbox: Tuple[int, int, int, int],
    backend: str = "auto",
    model: Optional[str] = None,
    base_url: str = "http://localhost:8000/v1",
) -> dict:
    """Send a single object query to VLM and return parsed result."""
    x1, y1, x2, y2 = bbox
    user_prompt = USER_PROMPT_TEMPLATE.format(
        idx=idx, phrase=phrase, x1=x1, y1=y1, x2=x2, y2=y2
    )

    raw = vlm_query(
        prompt=user_prompt,
        images=[combined_image],
        system_prompt=SYSTEM_PROMPT,
        backend=backend,
        model=model,
        base_url=base_url,
        return_call_info=True,
    )
    raw, call_info = raw
    parsed = parse_json_response(raw)
    return parsed, raw, user_prompt, call_info


def get_mesh_phrase(mesh_dir: Path) -> str:
    """Read object phrase from phrase_*.txt file in mesh dir."""
    phrase_files = list(mesh_dir.glob("phrase_*.txt"))
    if not phrase_files:
        return "unknown object"
    # Use first phrase file, read content
    text = phrase_files[0].read_text().strip()
    if text:
        return text
    # Fallback: extract from filename
    name = phrase_files[0].stem.replace("phrase_", "").replace("_", " ")
    return name


def process_object_query(
    mesh_d: Path,
    scene_image: np.ndarray,
    img_h: int,
    img_w: int,
    backend: str,
    model: Optional[str],
    base_url: str,
) -> Dict:
    idx = int(mesh_d.name)
    phrase = get_mesh_phrase(mesh_d)

    mask_path = mesh_d / "raw_mask.jpg"
    if not mask_path.exists():
        return {"idx": idx, "phrase": phrase, "error": "no mask"}

    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return {"idx": idx, "phrase": phrase, "error": "mask load failed"}

    if mask.shape[:2] != (img_h, img_w):
        mask = cv2.resize(mask, (img_w, img_h), interpolation=cv2.INTER_NEAREST)

    if (mask > 127).sum() == 0:
        return {"idx": idx, "phrase": phrase, "error": "empty mask"}

    combined, bbox = compose_query_image(scene_image, mask, phrase, idx)

    debug_dir = mesh_d / "wall_hang_vlm_debug"
    debug_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(debug_dir / "vlm_request_image.jpg"), combined)

    try:
        parsed, raw_response, user_prompt, call_info = query_vlm(
            combined, idx, phrase, bbox,
            backend=backend, model=model, base_url=base_url,
        )

        with open(debug_dir / "vlm_prompt.txt", "w") as f:
            f.write("=== SYSTEM PROMPT ===\n")
            f.write(SYSTEM_PROMPT)
            f.write("\n\n=== USER PROMPT ===\n")
            f.write(user_prompt)

        with open(debug_dir / "vlm_response.json", "w") as f:
            json.dump(
                {"raw_response": raw_response, "parsed": parsed, "vlm_call": call_info},
                f, indent=2, ensure_ascii=False,
            )

        support = parsed.get("support", "standing")
        standing_on = parsed.get("standing_on")
        hanging_from = parsed.get("hanging_from")
        num_pins = parsed.get("num_pins", 0)
        support_chain = parsed.get("step2_support_chain", "")

        result_entry = {
            "idx": idx,
            "phrase": phrase,
            "support": support,
            "standing_on": standing_on,
            "hanging_from": hanging_from,
            "num_pins": num_pins,
            "step1_identify": parsed.get("step1_identify", ""),
            "step2_support_chain": support_chain,
            "step3_wall_attachment": parsed.get("step3_wall_attachment", ""),
            "vlm_call": call_info,
        }

        if support == "hanging":
            pin_count = max(1, int(num_pins))
            result_entry["hanging_tuple"] = (idx, pin_count)
            result_entry["message"] = (
                f"idx={idx} ({phrase}): HANGING from '{hanging_from}', "
                f"pins={pin_count} | chain: {support_chain}"
            )
        else:
            result_entry["message"] = (
                f"idx={idx} ({phrase}): STANDING on '{standing_on}' | chain: {support_chain}"
            )
        return result_entry

    except Exception as e:
        error_payload = {
            "idx": idx,
            "phrase": phrase,
            "error": str(e),
            "traceback": traceback.format_exc(),
        }
        with open(debug_dir / "error.json", "w") as f:
            json.dump(error_payload, f, indent=2, ensure_ascii=False)
        return error_payload


def process_scene(
    scene_dir: Path,
    stage2_stem: str,
    backend: str = "auto",
    model: Optional[str] = None,
    base_url: str = "http://localhost:8000/v1",
    force_rerun: bool = False,
    max_concurrent_vlm: int = 1,
) -> Optional[Dict]:
    """Process a single scene: query VLM per object, write fixed_on_wall.txt."""
    meshes_dir = scene_dir / stage2_stem / "meshes"
    output_file = meshes_dir / "fixed_on_wall.txt"

    if not meshes_dir.exists():
        print(f"  [SKIP] meshes dir not found: {meshes_dir}")
        return None

    if output_file.exists() and not force_rerun:
        print(f"  [SKIP] already exists: {output_file}")
        return None

    # Load scene input image
    input_img_path = scene_dir / "images" / "0" / "input.png"
    if not input_img_path.exists():
        print(f"  [SKIP] input image not found: {input_img_path}")
        return None

    scene_image = cv2.imread(str(input_img_path))
    if scene_image is None:
        print(f"  [SKIP] failed to load: {input_img_path}")
        return None

    img_h, img_w = scene_image.shape[:2]

    # Discover mesh subdirs (numeric names only)
    mesh_dirs = sorted(
        [d for d in meshes_dir.iterdir() if d.is_dir() and d.name.isdigit()],
        key=lambda d: int(d.name),
    )

    if not mesh_dirs:
        print(f"  [SKIP] no mesh folders in {meshes_dir}")
        return None

    print(f"  Found {len(mesh_dirs)} mesh folders, scene image: {img_w}x{img_h}")

    hanging_results = []
    all_results = []
    max_workers = max(1, int(max_concurrent_vlm))
    if max_workers == 1:
        iterator = tqdm(mesh_dirs, desc=f"  {scene_dir.name}", leave=False)
        for mesh_d in iterator:
            result_entry = process_object_query(
                mesh_d, scene_image, img_h, img_w,
                backend=backend, model=model, base_url=base_url,
            )
            all_results.append(result_entry)
            if "hanging_tuple" in result_entry:
                hanging_results.append(tuple(result_entry["hanging_tuple"]))
            msg = result_entry.get("message")
            if msg:
                print(f"    {msg}")
            elif "error" in result_entry:
                print(f"    [ERROR] idx={result_entry['idx']}: {result_entry['error']}")
    else:
        print(f"  Running VLM queries with max_concurrent_vlm={max_workers}")
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(
                    process_object_query,
                    mesh_d, scene_image, img_h, img_w,
                    backend, model, base_url,
                )
                for mesh_d in mesh_dirs
            ]
            for future in tqdm(as_completed(futures), total=len(futures), desc=f"  {scene_dir.name}", leave=False):
                result_entry = future.result()
                all_results.append(result_entry)
                if "hanging_tuple" in result_entry:
                    hanging_results.append(tuple(result_entry["hanging_tuple"]))
                msg = result_entry.get("message")
                if msg:
                    print(f"    {msg}")
                elif "error" in result_entry:
                    print(f"    [ERROR] idx={result_entry['idx']}: {result_entry['error']}")

    all_results.sort(key=lambda x: x.get("idx", -1))
    hanging_results.sort(key=lambda x: x[0])

    # Write fixed_on_wall.txt
    with open(output_file, "w") as f:
        for idx, num_pins in hanging_results:
            if num_pins > 1:
                f.write(f"{idx} {num_pins}\n")
            else:
                f.write(f"{idx}\n")

    print(f"  Wrote {output_file} with {len(hanging_results)} hanging objects")

    # Save scene-level summary
    scene_debug_dir = meshes_dir / "wall_hang_vlm_debug"
    scene_debug_dir.mkdir(parents=True, exist_ok=True)
    with open(scene_debug_dir / "summary.json", "w") as f:
        json.dump(
            {
                "scene": scene_dir.name,
                "total_objects": len(mesh_dirs),
                "hanging_count": len(hanging_results),
                "hanging_indices": [h[0] for h in hanging_results],
                "objects": all_results,
            },
            f, indent=2, ensure_ascii=False,
        )

    return {
        "scene": scene_dir.name,
        "hanging": hanging_results,
        "total": len(mesh_dirs),
    }


def main():
    parser = argparse.ArgumentParser(description="VLM-based wall-hang detection")
    parser.add_argument("--input_dir", type=str, required=True,
                        help="Parent directory containing scene folders")
    parser.add_argument("--stage2_stem", type=str, default="stage2_input_v3",
                        help="Stage2 directory name")
    parser.add_argument("--model", type=str, default=None,
                        help="Model name override (default: backend-specific)")
    parser.add_argument("--vlm_backend", type=str, default="auto", choices=list(BACKENDS),
                        help="VLM backend (auto reads VLM_BACKEND env var)")
    parser.add_argument("--qwen_base_url", type=str, default="http://localhost:8000/v1",
                        help="vLLM server base URL (used when backend=qwen)")
    parser.add_argument("--force_rerun", action="store_true",
                        help="Overwrite existing fixed_on_wall.txt")
    parser.add_argument("--max_concurrent_vlm", type=int, default=1,
                        help="Number of concurrent per-object VLM requests within each process")
    parser.add_argument("--n_gpu", type=int, default=1)
    parser.add_argument("--cur_idx", type=int, default=0)
    args = parser.parse_args()

    # Get scene dirs
    scene_dirs = get_scene_dirs(
        Path(args.input_dir),
        n_gpu=args.n_gpu,
        cur_idx=args.cur_idx,
    )
    print(f"Processing {len(scene_dirs)} scenes (n_gpu={args.n_gpu}, cur_idx={args.cur_idx})")
    print(f"VLM backend: {args.vlm_backend}, model: {args.model or '(default)'}")

    results = []
    for scene_dir in tqdm(scene_dirs, desc="Scenes"):
        print(f"\n=== {scene_dir.name} ===")
        result = process_scene(
            scene_dir, args.stage2_stem,
            backend=args.vlm_backend, model=args.model,
            base_url=args.qwen_base_url, force_rerun=args.force_rerun,
            max_concurrent_vlm=args.max_concurrent_vlm,
        )
        if result:
            results.append(result)

    # Summary
    print(f"\n{'='*60}")
    print(f"Done. Processed {len(results)} scenes.")
    for r in results:
        hanging_str = ", ".join(f"{idx}(pins={p})" for idx, p in r["hanging"]) if r["hanging"] else "none"
        print(f"  {r['scene']}: {r['total']} objects, hanging=[{hanging_str}]")


if __name__ == "__main__":
    main()
