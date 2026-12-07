#!/bin/bash
# SimuScene preprocessing: single image -> per-object SAM3D meshes + floor/wall planes + wall-hang labels.
#
#   bash scripts/run_preprocess.sh <IMAGE_DIR | DATA_ROOT> <OUT_ROOT> <GPU_LIST> [options]
#
#   IMAGE_DIR   flat directory of images (*.png/*.jpg); each image becomes scene <OUT_ROOT>/<stem>/
#   DATA_ROOT   directory of scenes (<scene>/images/0/input.png, ...), e.g. the released data/genwild50
#   GPU_LIST    comma-separated GPU ids, one worker per GPU (e.g. "5" or "4,5,6,7")
#
# Options
#   --from-masks          Use the released per-object masks (<scene>/<STAGE2_STEM>/meshes/<id>/ +
#                         mesh_mapping.json) and empty image + depth; regenerate SAM3D meshes, then
#                         planes (26) and wall-hang (28). Requires DATA_ROOT.
#   --vlm-backend NAME    claude | codex | qwen | openai | auto   (default: claude)
#   --steps LIST          comma-separated subset of steps to run (default: all steps of the mode)
#                         full mode:      10,11a,11b,12,13,14,15,16,17,18,21,21b,21c,26,28
#                         --from-masks:   sam3d,26,28
#   --stage2-stem NAME    default stage2_input_v3
#   --pipelines FILE      per-scene preprocessing settings (data/genwild50/pipelines.tsv)
#   --force               re-run steps whose outputs exist (where the step supports it)
#
# Full mode needs GEMINI_API_KEY for step 12 (empty-scene image generation); all text/image VLM
# queries (11, 12-check, 15, 18-mesh-check, 28) go through simuscene.common.vlm_client.
set -eo pipefail

usage() { sed -n '2,24p' "$0"; exit 1; }
[[ $# -lt 3 ]] && usage
INPUT="$(realpath "$1")"; OUT_ROOT="$2"; GPU_LIST="$3"; shift 3

MODE=full
VLM_BACKEND_ARG=claude
STEPS=""
STAGE2_STEM=stage2_input_v3
PIPELINES=""
FORCE=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --from-masks) MODE=from_masks; shift ;;
        --vlm-backend) VLM_BACKEND_ARG="$2"; shift 2 ;;
        --steps) STEPS="$2"; shift 2 ;;
        --stage2-stem) STAGE2_STEM="$2"; shift 2 ;;
        --force) FORCE=1; shift ;;
        --pipelines) PIPELINES="$(realpath "$2")"; shift 2 ;;
        -h|--help) usage ;;
        *) echo "Unknown option: $1" >&2; usage ;;
    esac
done
case "$VLM_BACKEND_ARG" in claude|codex|qwen|openai|auto) ;; *) echo "bad --vlm-backend $VLM_BACKEND_ARG" >&2; exit 1 ;; esac

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export REPO_ROOT
source "${REPO_ROOT}/configs/preprocess.env"
export VLM_BACKEND="${VLM_BACKEND_ARG}"

mkdir -p "${OUT_ROOT}"
OUT_ROOT="$(realpath "${OUT_ROOT}")"
LOG_DIR="${OUT_ROOT}/_logs"
mkdir -p "${LOG_DIR}"

IFS=',' read -r -a GPUS <<< "${GPU_LIST}"
N_GPU=${#GPUS[@]}

if [[ -z "${STEPS}" ]]; then
    if [[ "${MODE}" == "from_masks" ]]; then STEPS="sam3d,26,28"; else STEPS="10,11a,11b,12,13,14,15,16,17,18,21,21b,21c,26,28"; fi
fi
want() { [[ ",${STEPS}," == *",$1,"* ]]; }
# step <name> <env> <cmd...>: run_step only if <name> is selected (failures abort the script)
step() { want "$1" || return 0; run_step "$@"; }

set +u
source "${CONDA_SH}"

# run_step <name> <conda_env> <cmd...>   — runs cmd once per GPU worker (CUR_IDX/N_GPU substituted)
run_step() {
    local name="$1" env="$2"; shift 2
    conda activate "${env}"
    local t0=$(date +%s) pids=() i
    echo "[$(date +%T)] === step ${name} (env ${env}, ${N_GPU} worker(s)) ==="
    for i in "${!GPUS[@]}"; do
        local cmd=("${@//__CUR_IDX__/$i}")
        cmd=("${cmd[@]//__N_GPU__/$N_GPU}")
        (
            cd "${LOG_DIR}"
            export CUDA_VISIBLE_DEVICES="${GPUS[$i]}"
            [[ "${env}" == "${ENV_SAM3D}" ]] && export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH}"
            "${cmd[@]}"
        ) > "${LOG_DIR}/step_${name}_w${i}.log" 2>&1 &
        pids+=($!)
    done
    local rc=0
    for i in "${!pids[@]}"; do wait "${pids[$i]}" || { rc=$?; echo "  [!] worker $i failed (rc=$rc): ${LOG_DIR}/step_${name}_w${i}.log"; }; done
    echo "[$(date +%T)]     step ${name} done in $(( $(date +%s) - t0 ))s (rc=${rc})"
    return ${rc}
}

PY="python -m simuscene.preprocess"
FORCE_FLAG=(); [[ ${FORCE} == 1 ]] && FORCE_FLAG=(--force_rerun)
DIST=(--n_gpu __N_GPU__ --cur_idx __CUR_IDX__)
HYDRA_DIST=(n_gpu=__N_GPU__ cur_idx=__CUR_IDX__ hydra.run.dir="${LOG_DIR}/hydra" hydra.output_subdir=null)

echo "SimuScene preprocessing: mode=${MODE} input=${INPUT} out=${OUT_ROOT} gpus=${GPU_LIST} vlm=${VLM_BACKEND} steps=${STEPS}"
echo "  SIMUSCENE_CKPT_ROOT=${SIMUSCENE_CKPT_ROOT}"

# ---------------------------------------------------------------------------
if [[ "${MODE}" == "from_masks" ]]; then
    step sam3d "${ENV_SAM3D}" \
        $PY.sam3d_from_masks --data_root "${INPUT}" --out_root "${OUT_ROOT}" --stage2_stem "${STAGE2_STEM}" \
        "${DIST[@]}" "${FORCE_FLAG[@]}"
else
    # Step 10: scenes + MoGe-2 depth
    if want 10; then
        if compgen -G "${INPUT}/*.png" > /dev/null || compgen -G "${INPUT}/*.jpg" > /dev/null || compgen -G "${INPUT}/*.jpeg" > /dev/null; then
            run_step 10 "${ENV_DEPTH}" $PY.s10_moge_depth --input_dir "${INPUT}" --output_dir "${OUT_ROOT}" "${DIST[@]}" "${FORCE_FLAG[@]}"
        else
            # DATA_ROOT with scenes: copy input images into OUT_ROOT (copy, never symlink: steps write next to them)
            if [[ "${INPUT}" != "${OUT_ROOT}" ]]; then
                for s in "${INPUT}"/*/images/0/input.png; do
                    sc="$(basename "$(dirname "$(dirname "$(dirname "$s")")")")"
                    mkdir -p "${OUT_ROOT}/${sc}/images/0"
                    [[ -e "${OUT_ROOT}/${sc}/images/0/input.png" ]] || cp "$s" "${OUT_ROOT}/${sc}/images/0/input.png"
                done
            fi
            run_step 10 "${ENV_DEPTH}" $PY.s10_moge_depth --scene_dir "${OUT_ROOT}" "${DIST[@]}" "${FORCE_FLAG[@]}"
        fi
    fi
    # Step 11a: dominant category + editing prompt for the empty image (VLM)
    step 11a "${ENV_SEG}" $PY.s11_prompt_filtering --scene_dir "${OUT_ROOT}" --mode input_get_dominant "${DIST[@]}"
    # Step 11b: RAM++ phrases -> VLM filtering
    step 11b "${ENV_SEG}" $PY.s11_prompt_filtering --scene_dir "${OUT_ROOT}" --mode input --enforce_rerun "${DIST[@]}"
    # Step 12: empty-scene image (Gemini image generation + VLM check, up to 5 attempts)
    step 12 "${ENV_SEG}" $PY.s12_gemini_empty --scene_dir "${OUT_ROOT}" --model gemini-3-pro-image-preview --max_attempts 5 "${DIST[@]}"
    # Step 13: MoGe depth on the empty image, scaled to the input depth (+ DINOv3 validity masks)
    step 13 "${ENV_DEPTH}" $PY.s13_empty_depth --scene_dir "${OUT_ROOT}" --use_dino_validity --robust_depth_scaling "${DIST[@]}"
    # Step 14: automask on the empty image (RAM++/dominant phrases + SAM3)
    step 14 "${ENV_SEG}" $PY.s14_empty_automask +scene_dir="${OUT_ROOT}" +detection_threshold=0.25 \
        single_query_mode=true +keep_largest_only=true +use_input_dominant_phrases=true "${HYDRA_DIST[@]}"
    # Step 15: VLM filtering of empty-image masks
    step 15 "${ENV_SEG}" $PY.s15_vlm_mask_filtering --scene_dir "${OUT_ROOT}" --data_mode raw_images --empty_image_mode "${DIST[@]}"
    # Step 16: main automask on the input image (filtered phrases + SAM3 + DINO validity)
    step 16 "${ENV_SEG}" $PY.s16_automask +scene_dir="${OUT_ROOT}" +detection_threshold=0.15 \
        single_query_mode=true +keep_largest_only=true +use_final_filtered_phrases=true +use_dino_validity=true \
        +dino_validity_threshold=70 "${HYDRA_DIST[@]}"
    # Step 17: SAM3D on input-image objects
    # Per-scene routes (--pipelines): symlinked scene roots so that 17/18 run with the route's options.
    R_STD="${OUT_ROOT}"; R_ZOOM=""
    if [[ -n "${PIPELINES}" ]]; then
        R_STD="${OUT_ROOT}/_routes/std"; R_ZOOM="${OUT_ROOT}/_routes/zoom2"
        rm -rf "${OUT_ROOT}/_routes"; mkdir -p "${R_STD}" "${R_ZOOM}"
        while IFS=$'\t' read -r sc route _; do
            [[ -z "${sc}" || "${sc}" == \#* || ! -d "${OUT_ROOT}/${sc}" ]] && continue
            route="${route//[[:space:]]/}"
            case "${route}" in standard|input_only|empty_as_regular) ;; *) echo "unknown route '${route}' for scene ${sc} in ${PIPELINES}" >&2; exit 1 ;; esac
            if [[ "${route}" == input_only || "${route}" == empty_as_regular ]]; then ln -s "../../${sc}" "${R_ZOOM}/${sc}"; else ln -s "../../${sc}" "${R_STD}/${sc}"; fi
        done < "${PIPELINES}"
        [[ -n "$(ls -A "${R_ZOOM}")" ]] || R_ZOOM=""
        [[ -n "$(ls -A "${R_STD}")" ]] || R_STD=""
    fi
    if [[ -n "${R_STD}" ]]; then
        step 17 "${ENV_SAM3D}" python -m simuscene.sam3d.resampler --step 17 --max_attempts 0 \
            --scene_dir "${R_STD}" --skip_saving_splats --simplify_mesh --use_raw_mask --force_rerun \
            --filter_obj_by_size --vlm_filtered_mask "${DIST[@]}"
        # Step 18: SAM3D on empty-image objects (+ VLM mesh check & seed retry)
        step 18 "${ENV_SAM3D}" python -m simuscene.sam3d.resampler --step 18 \
            --max_attempts "${SAM3D_MESH_CHECK_ATTEMPTS_18}" --vlm_backend "${VLM_BACKEND}" \
            --scene_dir "${R_STD}" --skip_saving_splats --simplify_mesh --use_raw_mask --use_empty_depth \
            --filter_obj_by_size --vlm_filtered_mask "${DIST[@]}" "${FORCE_FLAG[@]}"
    fi
    if [[ -n "${R_ZOOM}" ]]; then
        want 17 && run_step 17z "${ENV_SAM3D}" python -m simuscene.sam3d.resampler --step 17 --max_attempts 0 \
            --scene_dir "${R_ZOOM}" --skip_saving_splats --simplify_mesh --use_raw_mask --use_zooming_stage2 \
            --force_rerun --filter_obj_by_size --vlm_filtered_mask "${DIST[@]}"
        want 18 && run_step 18z "${ENV_SAM3D}" python -m simuscene.sam3d.resampler --step 18 \
            --max_attempts "${SAM3D_MESH_CHECK_ATTEMPTS_18}" --vlm_backend "${VLM_BACKEND}" \
            --scene_dir "${R_ZOOM}" --skip_saving_splats --simplify_mesh --use_raw_mask --use_zooming_stage2 \
            --use_empty_depth --filter_obj_by_size --vlm_filtered_mask --force_rerun "${DIST[@]}"
    fi
    # Step 21: collect meshes -> <STAGE2_STEM>/meshes + mesh_mapping.json
    step 21 "${ENV_SAM3D}" $PY.s21_collect_meshes --scene_dir "${OUT_ROOT}" --output_tag "${STAGE2_STEM}" --force_rerun "${DIST[@]}"
    # Step 21b (input_only scenes): re-generate every object from the input image; mesh_mapping.json is set aside.
    if [[ -n "${PIPELINES}" ]]; then
        step 21b "${ENV_SAM3D}" $PY.sam3d_from_masks --data_root "${OUT_ROOT}" --out_root "${OUT_ROOT}" \
            --stage2_stem "${STAGE2_STEM}" --single_source --force_rerun --scenes_file "${PIPELINES}" \
            --route input_only "${DIST[@]}"
        # Step 21c (empty_as_regular scenes): set mesh_mapping.json aside so empty-image meshes are treated as regular objects.
        if want 21c; then
            echo "[$(date +%T)] === step 21c (set mesh_mapping.json aside for empty_as_regular scenes) ==="
            while IFS=$'\t' read -r sc route; do
                [[ "${route}" == "empty_as_regular" ]] || continue
                mm="${OUT_ROOT}/${sc}/${STAGE2_STEM}/meshes/mesh_mapping.json"
                [[ -f "${mm}" ]] && mv "${mm}" "${mm%.json}.unused.json"
            done < <(grep -v '^#' "${PIPELINES}")
        fi
    fi
fi

# Step 26: floor / wall planes (SAM3 + RANSAC + Manhattan)
step 26 "${ENV_SEG}" $PY.s26_planes --scene_dir "${OUT_ROOT}" --output_subdir planes --debug "${DIST[@]}"
# Step 28: wall-hang detection -> <STAGE2_STEM>/meshes/fixed_on_wall.txt
step 28 "${ENV_SEG}" $PY.s28_wall_hang --input_dir "${OUT_ROOT}" --stage2_stem "${STAGE2_STEM}" \
    --max_concurrent_vlm 5 --vlm_backend "${VLM_BACKEND}" "${DIST[@]}" "${FORCE_FLAG[@]}"

[[ "${SIMUSCENE_SHARE_OUTPUTS:-0}" == 1 ]] && chmod -R a+rwX "${OUT_ROOT}" 2>/dev/null || true
echo "Preprocessing finished: ${OUT_ROOT}"
