"""
Gemini Inpainting Resampler — all-in-one Gemini generation + VLM quality check + retry.

Step 12 with VLM-based quality gating:
  1. Generate cleaned image via Gemini API (or local model backend)
  2. VLM-check alignment and object removal quality
  3. Retry up to --max_attempts times if quality insufficient
  4. Archive all attempts, track statistics

Usage (env simuscene-seg; needs GEMINI_API_KEY; the VLM check uses any vlm_client backend via VLM_BACKEND):
  python -m simuscene.preprocess.s12_gemini_empty --scene_dir /path/to/scenes --max_attempts 5
  python -m simuscene.preprocess.s12_gemini_empty --scene_dir /path/to/scenes --skip_vlm_check
"""

import os
import sys
import argparse
import json
import shutil
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional
from tqdm import tqdm

from google import genai
from google.genai import types
from PIL import Image

from simuscene.preprocess._common import get_scene_dirs
from simuscene.preprocess.vlm_inpaint_check import VLMInpaintChecker


# Gemini defaults
DEFAULT_MODEL = "gemini-3-pro-image-preview"
DEFAULT_PROMPT = (
    "Maintain the current camera angle, position, view, background structure, "
    "lighting and aspect ratio. Remove all small objects and movable furniture "
    "(such as chairs or floor lamps). Retain permanent fixtures and large furniture "
    "(such as built-in shelving, racks, or heavy tables). In cases where removing "
    "all objects would leave the scene entirely empty, preserve the primary container "
    "or base structure—such as a box, frame, or host object—to ensure the room is "
    "not reduced to just walls and floor."
)


def _write_log(log_path: Path, lines: list) -> None:
    with open(log_path, "w") as f:
        f.write("\n".join(lines))


def generate_cleaned_image(
    input_path: Path,
    output_dir: Path,
    prompt: str,
    model: str = DEFAULT_MODEL,
    api_max_retries: int = 3,
    api_retry_delay: float = 30.0,
) -> bool:
    """
    Generate a cleaned image via Gemini API.

    Retries up to api_max_retries times on server errors (with api_retry_delay
    seconds between attempts). This is separate from the VLM quality retry loop.

    Args:
        input_path: Path to input image
        output_dir: Directory to save filled.png and filling_log.txt
        prompt: Editing prompt for Gemini
        model: Gemini model name
        api_max_retries: Max retries on server/API errors (default: 3)
        api_retry_delay: Seconds to wait between retries (default: 10)

    Returns:
        True if successful, False otherwise
    """
    import time
    import base64
    from io import BytesIO

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "filled.png"
    log_path = output_dir / "filling_log.txt"

    log_lines = [
        f"Timestamp: {datetime.now().isoformat()}",
        f"Input: {input_path}",
        f"Output: {output_path}",
        f"Model: {model}",
        f"Prompt: {prompt}",
        "",
    ]

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set (required for Gemini image generation, step 12).")
    client = genai.Client(
        api_key=api_key,
        http_options={"timeout": 600_000},  # 10 min timeout
    )
    image = Image.open(input_path)
    original_size = image.size
    log_lines.append(f"Input image size: {original_size}")

    # Resize if larger axis exceeds 2560px to reduce communication overhead
    MAX_SIDE = 2560
    if max(image.size) > MAX_SIDE:
        image.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
        log_lines.append(f"Resized to: {image.size}")

    for api_try in range(api_max_retries):
        try:
            response = client.models.generate_content(
                model=model,
                contents=[prompt, image],
                config=types.GenerateContentConfig(
                    response_modalities=['TEXT', 'IMAGE']
                )
            )

            saved = False
            for part in response.candidates[0].content.parts:
                if part.inline_data is not None:
                    image_data = part.inline_data.data
                    if isinstance(image_data, str):
                        image_data = base64.b64decode(image_data)

                    output_image = Image.open(BytesIO(image_data))
                    log_lines.append(f"Raw output image size: {output_image.size}")
                    if output_image.size != original_size:
                        output_image = output_image.resize(original_size, Image.Resampling.LANCZOS)
                        log_lines.append(f"Post-resized output image to input size: {output_image.size}")
                    output_image.save(output_path)
                    log_lines.append(f"Output image saved: {output_path}")
                    log_lines.append(f"Output image size: {output_image.size}")
                    saved = True
                    break
                elif part.text is not None:
                    log_lines.append(f"Model text response: {part.text}")

            if not saved:
                log_lines.append("ERROR: No image generated in response")
                _write_log(log_path, log_lines)
                return False

            log_lines.append("SUCCESS")
            _write_log(log_path, log_lines)
            return True

        except Exception as e:
            import traceback
            tb_str = traceback.format_exc()
            log_lines.append(f"API error (try {api_try + 1}/{api_max_retries}): {str(e)}")
            log_lines.append(tb_str)
            print(f"    Gemini API error (try {api_try + 1}/{api_max_retries}):\n{tb_str}")
            if api_try < api_max_retries - 1:
                log_lines.append(f"Waiting {api_retry_delay}s before retry...")
                print(f"    Retrying in {api_retry_delay}s...")
                time.sleep(api_retry_delay)
            else:
                log_lines.append(f"All {api_max_retries} API retries exhausted")
                _write_log(log_path, log_lines)
                assert False, (
                    f"Gemini API failed {api_max_retries} times consecutively. "
                    f"Last error: {e}"
                )

    _write_log(log_path, log_lines)
    return False


def _archive_attempt(src_dir: Path, attempt_dir: Path) -> None:
    """Copy filled.png and filling_log.txt to attempt archive directory."""
    attempt_dir.mkdir(parents=True, exist_ok=True)
    for fname in ["filled.png", "filling_log.txt"]:
        src = src_dir / fname
        if src.exists():
            shutil.copy2(src, attempt_dir / fname)


def _generate(input_path, output_dir, prompt, model):
    """Generate the empty-scene image with Gemini."""
    return generate_cleaned_image(input_path, output_dir, prompt, model)


def process_scene_with_vlm(
    exp_dir: Path,
    prompt: str,
    vlm_checker: VLMInpaintChecker,
    max_attempts: int,
    model: str = DEFAULT_MODEL,
    enforce_rerun: bool = False,
) -> Dict:
    """
    Process a single scene: Gemini generation + VLM check + retry.

    Returns summary dict with all attempt results.
    """
    input_path = exp_dir / "images" / "0" / "input.png"
    output_dir = exp_dir / "gemini_empty_img" / "0"
    output_path = output_dir / "filled.png"
    summary_path = output_dir / "resampler_summary.json"

    scene_name = exp_dir.name

    if not input_path.exists():
        print(f"  [{scene_name}] Input not found: {input_path}")
        return {"scene": scene_name, "status": "no_input", "total_attempts": 0,
                "passed": False, "all_attempts": []}

    # Check if already processed with VLM check
    if summary_path.exists() and not enforce_rerun:
        print(f"  [{scene_name}] Already processed (resampler_summary.json exists), skipping")
        with open(summary_path) as f:
            return json.load(f)

    # Clean previous output when enforce_rerun
    if enforce_rerun and output_dir.exists():
        print(f"  [{scene_name}] enforce_rerun: removing previous output {output_dir}")
        shutil.rmtree(output_dir)

    summary = {
        "scene": scene_name,
        "total_attempts": 0,
        "best_attempt": 0,
        "best_confidence": 0.0,
        "passed": False,
        "all_attempts": [],
    }

    # Best selection priority: alignment-passing attempts first, then by confidence.
    # Among alignment-passing attempts, pick highest confidence.
    # If none pass alignment, pick highest alignment_score.
    best_attempt_idx = 0
    best_confidence = -1.0
    best_alignment_score = -1.0
    best_has_alignment_pass = False

    for attempt_idx in range(max_attempts):
        attempt_dir = output_dir / "_attempts" / f"attempt_{attempt_idx}"
        print(f"  [{scene_name}] Attempt {attempt_idx}/{max_attempts - 1}...")

        success = _generate(input_path, output_dir, prompt, model)
        summary["total_attempts"] = attempt_idx + 1

        if not success:
            print(f"  [{scene_name}] Generation failed on attempt {attempt_idx}")
            # Archive failed attempt
            _archive_attempt(output_dir, attempt_dir)
            attempt_result = {
                "attempt": attempt_idx,
                "generation_success": False,
                "pass": False,
                "confidence": 0.0,
                "alignment_pass": False,
                "alignment_score": 0.0,
                "alignment_reasoning": "Generation failed",
                "mission_pass": False,
                "mission_score": 0.0,
                "mission_reasoning": "Generation failed",
                "reasoning": "Generation failed",
            }
            summary["all_attempts"].append(attempt_result)
            if attempt_idx < max_attempts - 1:
                print(f"  [{scene_name}] Waiting 30s before next API attempt...")
                time.sleep(30)
            continue

        # Archive to _attempts/attempt_N/
        _archive_attempt(output_dir, attempt_dir)

        # VLM check
        vlm_result = vlm_checker.check_inpainting(
            original_path=input_path,
            cleaned_path=attempt_dir / "filled.png",
            dst_dir=attempt_dir,
            cleaning_prompt=prompt,
        )

        passed = vlm_result.get("pass", True)
        confidence = vlm_result.get("confidence", 0.0)
        align_pass = vlm_result.get("alignment_pass", True)
        align_score = vlm_result.get("alignment_score", 0.0)

        attempt_result = {
            "attempt": attempt_idx,
            "generation_success": True,
            "pass": passed,
            "confidence": confidence,
            "alignment_pass": align_pass,
            "alignment_score": align_score,
            "alignment_reasoning": vlm_result.get("alignment_reasoning", ""),
            "mission_pass": vlm_result.get("mission_pass", True),
            "mission_score": vlm_result.get("mission_score", 0.0),
            "mission_reasoning": vlm_result.get("mission_reasoning", ""),
            "reasoning": vlm_result.get("reasoning", ""),
        }
        summary["all_attempts"].append(attempt_result)

        # Track best — prioritize alignment-passing attempts
        is_better = False
        if align_pass and not best_has_alignment_pass:
            # First alignment-passing attempt always wins
            is_better = True
        elif align_pass and best_has_alignment_pass:
            # Both pass alignment: compare confidence
            is_better = confidence > best_confidence
        elif not align_pass and not best_has_alignment_pass:
            # Neither passes alignment: compare alignment_score
            is_better = align_score > best_alignment_score

        if is_better:
            best_confidence = confidence
            best_alignment_score = align_score
            best_has_alignment_pass = align_pass
            best_attempt_idx = attempt_idx

        if passed:
            print(f"  [{scene_name}] PASS on attempt {attempt_idx} (conf={confidence:.2f})")
            summary["passed"] = True
            break
        else:
            print(f"  [{scene_name}] FAIL on attempt {attempt_idx} "
                  f"(conf={confidence:.2f}, align={align_score:.2f}"
                  f"{'✓' if align_pass else '✗'}, "
                  f"mission={vlm_result.get('mission_score', 0):.2f})")
            if attempt_idx < max_attempts - 1:
                print(f"  [{scene_name}] Waiting 30s before next API attempt...")
                time.sleep(30)

    # Copy best attempt to top-level
    summary["best_attempt"] = best_attempt_idx
    summary["best_confidence"] = max(best_confidence, 0.0)  # clamp -1.0 default to 0.0

    best_dir = output_dir / "_attempts" / f"attempt_{best_attempt_idx}"
    if best_dir.exists() and (best_dir / "filled.png").exists():
        shutil.copy2(best_dir / "filled.png", output_dir / "filled.png")
        if (best_dir / "filling_log.txt").exists():
            shutil.copy2(best_dir / "filling_log.txt", output_dir / "filling_log.txt")
        print(f"  [{scene_name}] Selected attempt {best_attempt_idx} as best (conf={best_confidence:.2f})")

    # Save summary
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    return summary


def process_scene_simple(
    exp_dir: Path,
    prompt: str,
    model: str = DEFAULT_MODEL,
    enforce_rerun: bool = False,
) -> Dict:
    """Process a single scene without VLM checking."""
    input_path = exp_dir / "images" / "0" / "input.png"
    output_dir = exp_dir / "gemini_empty_img" / "0"
    output_path = output_dir / "filled.png"
    scene_name = exp_dir.name

    if not input_path.exists():
        print(f"  [{scene_name}] Input not found: {input_path}")
        return {"scene": scene_name, "status": "no_input", "passed": False}

    if output_path.exists() and not enforce_rerun:
        print(f"  [{scene_name}] Output exists, skipping")
        return {"scene": scene_name, "status": "skipped", "passed": True}

    # Clean previous output when enforce_rerun
    if enforce_rerun and output_dir.exists():
        print(f"  [{scene_name}] enforce_rerun: removing previous output {output_dir}")
        shutil.rmtree(output_dir)

    success = _generate(input_path, output_dir, prompt, model)
    return {"scene": scene_name, "status": "success" if success else "failed", "passed": success}


def main():
    parser = argparse.ArgumentParser(
        description="Gemini Inpainting Resampler — generation + VLM check + retry"
    )
    parser.add_argument("--scene_dir", type=Path, required=True,
                        help="Parent directory containing scene subdirectories")
    parser.add_argument("--max_attempts", type=int, default=10,
                        help="Maximum retry attempts per scene (default: 10)")
    parser.add_argument("--skip_vlm_check", action="store_true",
                        help="Skip VLM checking (single Gemini call)")
    parser.add_argument("--enforce_rerun", action="store_true",
                        help="Force rerun even if output exists")
    parser.add_argument("--use_predefined_prompt", action="store_true",
                        help="Use predefined prompt instead of clean_prompt.txt from step 11a")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL,
                        help=f"Gemini model to use (default: {DEFAULT_MODEL})")

    parser.add_argument("--n_gpu", type=int, default=1,
                        help="Number of parallel processes")
    parser.add_argument("--cur_idx", type=int, default=0,
                        help="Current process index")
    args = parser.parse_args()

    # Discover scene directories
    # Use scene_distributor for consistent GPU distribution
    exp_dir_lists = get_scene_dirs(args.scene_dir, args.n_gpu, args.cur_idx, verbose=False)

    # Filter for scenes with required input file
    filtered_exp_dir_lists = []
    for exp_dir in exp_dir_lists:
        if (exp_dir / "images" / "0" / "input.png").exists():
            filtered_exp_dir_lists.append(exp_dir)
    exp_dir_lists = filtered_exp_dir_lists

    assert len(exp_dir_lists) > 0, f"No scenes found to process in {args.scene_dir}"

    print(f"Processing {len(exp_dir_lists)} scenes...")
    print(f"Backend: Gemini ({args.model})")
    print(f"VLM check: {'disabled' if args.skip_vlm_check else 'enabled'}")
    if not args.skip_vlm_check:
        print(f"Max attempts: {args.max_attempts}")

    # Initialize VLM checker
    vlm_checker = None
    if not args.skip_vlm_check:
        vlm_checker = VLMInpaintChecker()

    all_summaries = []

    for exp_dir in tqdm(exp_dir_lists):
        print(f"\nProcessing {exp_dir.name}...")

        # Load prompt
        if args.use_predefined_prompt:
            prompt = DEFAULT_PROMPT
        else:
            prompt_path = exp_dir / "images" / "0" / "clean_prompt.txt"
            if not prompt_path.exists():
                print(f"  clean_prompt.txt not found, using predefined prompt")
                prompt = DEFAULT_PROMPT
            else:
                prompt = prompt_path.read_text().strip()
                print(f"  Loaded prompt: {prompt[:80]}...")

        if args.skip_vlm_check:
            summary = process_scene_simple(
                exp_dir, prompt, args.model, args.enforce_rerun,
            )
        else:
            summary = process_scene_with_vlm(
                exp_dir, prompt, vlm_checker, args.max_attempts,
                args.model, args.enforce_rerun,
            )

        all_summaries.append(summary)

    # Print aggregate statistics
    print(f"\n{'='*60}")
    print("AGGREGATE STATISTICS")
    print(f"{'='*60}")

    total = len(all_summaries)
    if args.skip_vlm_check:
        passed = sum(1 for s in all_summaries if s.get("passed", False))
        print(f"Total scenes: {total}")
        print(f"Passed: {passed}/{total} ({100*passed/total:.1f}%)")
    else:
        passed = sum(1 for s in all_summaries if s.get("passed", False))
        with_attempts = [s for s in all_summaries if s.get("total_attempts", 0) > 0]

        # Initial pass rate (attempt 0 only)
        initial_passed = sum(
            1 for s in all_summaries
            if s.get("all_attempts") and len(s["all_attempts"]) > 0
            and s["all_attempts"][0].get("pass", False)
        )
        scenes_with_vlm = sum(
            1 for s in all_summaries if s.get("all_attempts") and len(s["all_attempts"]) > 0
        )

        # Average attempts
        avg_attempts = (sum(s.get("total_attempts", 0) for s in with_attempts) / len(with_attempts)
                        if with_attempts else 0)

        # Average confidence
        confs = [s.get("best_confidence", 0) for s in with_attempts if s.get("best_confidence", 0) > 0]
        avg_conf = sum(confs) / len(confs) if confs else 0

        # Retry distribution
        retry_counts = {}
        for s in with_attempts:
            n = s.get("total_attempts", 0)
            retry_counts[n] = retry_counts.get(n, 0) + 1

        print(f"Total scenes: {total}")
        if scenes_with_vlm > 0:
            print(f"Initial pass rate: {initial_passed}/{scenes_with_vlm} ({100*initial_passed/scenes_with_vlm:.1f}%)")
        print(f"Final pass rate: {passed}/{total} ({100*passed/total:.1f}%)")
        print(f"Average attempts: {avg_attempts:.1f}")
        print(f"Average best confidence: {avg_conf:.2f}")
        print(f"Retry distribution: {dict(sorted(retry_counts.items()))}")

    print(f"{'='*60}")


if __name__ == "__main__":
    main()
