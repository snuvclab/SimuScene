# SimuScene preprocessing

Runner: `bash scripts/run_preprocess.sh <IMAGE_DIR|DATA_ROOT> <OUT_ROOT> <GPU_LIST> [--from-masks] [--vlm-backend claude|codex|qwen|openai|auto] [--steps ...]`
(environment: `configs/preprocess.env`; checkpoints under `$SIMUSCENE_CKPT_ROOT`).

| step | module | env | output (per scene) |
|---|---|---|---|
| 10 | `s10_moge_depth` | simuscene-depth | `images/0/input.png`, `depths/0/depth.{npz,jpg}` |
| 11a | `s11_prompt_filtering --mode input_get_dominant` | simuscene-seg | `images/0/clean_prompt.txt`, `images/0/vlm_filtering/input_dominant_result.json` |
| 11b | `s11_prompt_filtering --mode input` | simuscene-seg | `raw_mask/detected_phrases.json`, `images/0/vlm_filtering/filtered_phrases.json` |
| 12 | `s12_gemini_empty` (GEMINI_API_KEY) | simuscene-seg | `gemini_empty_img/0/filled.png` |
| 13 | `s13_empty_depth` | simuscene-depth | `gemini_empty_img/0_depths/{scaled_depth.npz, dino_validity_mask_thrs*.jpg, ...}` |
| 14 | `s14_empty_automask` (Hydra) | simuscene-seg | `gemini_empty_img/0_mask_vlm_filtered/mask.torch` |
| 15 | `s15_vlm_mask_filtering --empty_image_mode` | simuscene-seg | `gemini_empty_img/0_mask_vlm_filtered/vlm_request/vlm_filter_debug.json` |
| 16 | `s16_automask` (Hydra) | simuscene-seg | `masks_sq_vlm_filtered/0/mask.torch` |
| 17 | `simuscene.sam3d.resampler --step 17` | simuscene-sam3d | `meshes/0/sam3d_prefiltered_sq_vlm_filtered_raw/<id>/` |
| 18 | `simuscene.sam3d.resampler --step 18` | simuscene-sam3d | `gemini_empty_img/0_sam3d_raw_edepth_vlm_filtered/<id>/` |
| 21 | `s21_collect_meshes` | simuscene-sam3d | `stage2_input_v3/meshes/<idx>/` + `mesh_mapping.json` |
| 21b/21c | `sam3d_from_masks --route input_only`; `mesh_mapping.json` set aside | simuscene-sam3d | only with `--pipelines` |
| 26 | `s26_planes` | simuscene-seg | `planes/{floor,wall}_plane_params_cv.npy, wall_*.glb, planes_debug.json` |
| 28 | `s28_wall_hang` | simuscene-seg | `stage2_input_v3/meshes/fixed_on_wall.txt` |

`--from-masks` (released data): `sam3d_from_masks` regenerates `sam3d.glb` + `transforms.pkl` for every
object in `mesh_mapping.json` from the shipped masks (steps 17/18 settings; empty-image objects use
`original_raw_mask.jpg` + `filled.png` + `scaled_depth.npz`), then runs 26 and 28.
`--pipelines FILE` (tab-separated `<scene> <route>`) selects a per-scene route: `standard` (default),
`input_only` (step 21b regenerates every object from the input image) or `empty_as_regular`
(step 21c sets `mesh_mapping.json` aside so empty-image meshes are treated as regular objects);
`input_only` and `empty_as_regular` scenes run steps 17/18 with `--use_zooming_stage2`.

A per-object seed other than 42 (objects re-sampled by the step-18 VLM mesh check) is read from the
mapping entry key `sam3d_seed` or `<idx>/sam3d_seed.txt`.

All VLM calls go through `simuscene.common.vlm_client` (env `VLM_BACKEND`).
