#!/bin/bash
# =============================================================================
# SimuScene stage 2: SAM3D meshes -> simulation-ready scene + physics metrics.
#
#   bash scripts/run_stage2.sh <DATA_ROOT> <GPU_LIST> [EXP_NAME]
#     DATA_ROOT  dir of scenes: <scene>/{images/0/input.png, depths/0/depth.npz,
#                planes/*_plane_params_cv.npy?, gemini_empty_img/...?,
#                <STAGE_DIR>/meshes/<id>/{sam3d.glb,transforms.pkl,raw_mask.jpg,phrase_*.txt}}
#                (read-only: inputs are copied into RUN_ROOT first)
#     GPU_LIST   comma-separated GPU ids, one worker per GPU (e.g. 4,5,6,7)
#     EXP_NAME   experiment name (default: ours)
#
#   Env overrides: RUN_ROOT (default <repo>/runs/<basename DATA_ROOT>_<EXP_NAME>),
#   STAGES (default "mirror vh s1 s2 s3 agg"), and anything in configs/ours_genwild.env.
#
# Steps per worker (scenes split by stride, scenes[i::N]):
#   S1  FDP fitter -> floor/wall planes -> table/desk rectification -> planes   (<EXP>_fdp_only)
#   S2  sequential MuJoCo sim + stretch + inline DRO resample (SAM3D worker)  (<EXP>_fdp_seq)
#   S3  physics eval on fdp_seq, materialise post-sim scene, eval again       (<EXP>_fdp_seq_postsim)
# Finally: aggregate metrics over all scenes (paper table row).
# =============================================================================
set -eo pipefail

DATA_ROOT="${1:?usage: run_stage2.sh <DATA_ROOT> <GPU_LIST> [EXP_NAME]}"
GPU_LIST="${2:?usage: run_stage2.sh <DATA_ROOT> <GPU_LIST> [EXP_NAME]}"
[ -n "${3:-}" ] && export EXP_NAME="$3"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${CONFIG:-${REPO_ROOT}/configs/ours_genwild.env}"
# shellcheck source=../configs/ours_genwild.env
source "${CONFIG}"

DATA_ROOT="$(cd "${DATA_ROOT}" && pwd)"
RUN_ROOT="${RUN_ROOT:-${REPO_ROOT}/runs/$(basename "${DATA_ROOT}")_${EXP_NAME}}"
STAGES="${STAGES:-mirror vh s1 s2 s3 agg}"
IFS=',' read -r -a GPUS <<< "${GPU_LIST}"
N_GPUS="${#GPUS[@]}"

ITER0_EXP="${STAGE_DIR}/post_mesh_fitting/${EXP_NAME}_fdp_only"
SEQ_EXP="${STAGE_DIR}/post_mesh_fitting/${EXP_NAME}_fdp_seq"
POST_EXP="${SEQ_EXP}_postsim"
LOG_DIR="${RUN_ROOT}/_logs"
mkdir -p "${RUN_ROOT}" "${LOG_DIR}"

has_stage() { [[ " ${STAGES} " == *" $1 "* ]]; }

activate_main_env() {
    # shellcheck disable=SC1090
    source "${CONDA_SH}"
    conda activate "${ENV_SIM}"
    # Conda-provided shared libs first (e.g. libcrypto matching the env's _ssl).
    export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
    export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
}

echo "============================================================"
echo " SimuScene stage 2"
echo "   DATA_ROOT : ${DATA_ROOT}"
echo "   RUN_ROOT  : ${RUN_ROOT}"
echo "   EXP_NAME  : ${EXP_NAME}   STAGE_DIR: ${STAGE_DIR}   MESH_SRC: ${MESH_SRC}"
echo "   GPUs      : ${GPU_LIST} (${N_GPUS} workers)   STAGES: ${STAGES}"
echo "   DRO ckpt  : ${DRO_CKPT}"
echo "============================================================"
[ -f "${DRO_CKPT}" ] || { echo "ERROR: DRO checkpoint not found: ${DRO_CKPT}" >&2; exit 1; }

activate_main_env
if has_stage mirror; then
    python -m simuscene.common.mirror_inputs "${DATA_ROOT}" "${RUN_ROOT}" \
        --stage-dir "${STAGE_DIR}" --mesh-source "${MESH_SRC}" | tee "${LOG_DIR}/mirror.log"
fi

# -----------------------------------------------------------------------------
# One worker = one GPU, processes scenes[cur_idx::N_GPUS] through S1..S3.
# -----------------------------------------------------------------------------
run_worker() {
    local cur_idx="$1"
    export CUDA_VISIBLE_DEVICES="$2"
    local dist=(--n_gpu "${N_GPUS}" --cur_idx "${cur_idx}")
    local dist2=(--n-gpu "${N_GPUS}" --cur-idx "${cur_idx}")
    activate_main_env
    cd "${REPO_ROOT}/simuscene"
    # A failing scene must not stop the other scenes/stages of this worker: each step logs a
    # warning and the worker exits non-zero at the end (scripts skip scenes whose inputs are missing).
    local rc=0
    w() { "$@" || { echo "[WARN] step failed (rc=$?): ${*:0:3} ..." >&2; rc=1; }; }

    if has_stage vh; then
        # VHACD collision decomposition of the canonical SAM3D meshes.
        # The fitter promotes these parts to world space; without this cache the sim would decompose the
        # fitted world-space mesh instead, which gives different hulls (and more penetration).
        echo "[VH] VHACD precompute on ${STAGE_DIR}/${MESH_SRC}"
        ( cd sim/eval_sim && python precompute_vhacd.py --batch --parent-dir "${RUN_ROOT}" \
            --mesh-subdir "${STAGE_DIR}/${MESH_SRC}" --mesh-filename sam3d.glb --transform-filename transforms.pkl \
            --vhacd-resolution "${DECOMP_THRESHOLD}" --gemini-vhacd-resolution "${GEMINI_DECOMP_THRESHOLD}" \
            --nvs-mode --cache-dir-name "${DECOMP_CACHE_DIR}" "${dist2[@]}" ) || { echo "[WARN] step failed: VHACD precompute" >&2; rc=1; }
    fi

    if has_stage s1; then
        echo "[S1a] FDP fitter"
        w python fitter/main.py --batch_dir "${RUN_ROOT}" --stage_dir "${STAGE_DIR}" \
            --exp_name "${EXP_NAME}_fdp_only" --mesh_source "${MESH_SRC}" \
            --nvs_camera_subdir "${NVS_CAMERA_SOURCE}" --nvs_pose_source "${NVS_CAMERA_SOURCE}" \
            --dump_init_as_final --only_input_view --backend nvdiffrast --init-mode "${FDP_INIT_MODE}" \
            --collider-cache-dir-name "${DECOMP_CACHE_DIR}" --collider-threshold "${DECOMP_THRESHOLD}" \
            --collider-gemini-threshold "${GEMINI_DECOMP_THRESHOLD}" ${FDP_FLAGS} "${dist[@]}" --force_rerun
        echo "[S1b] floor/wall planes from fitted meshes"
        w python fitter/extract_floor_wall_planes_from_mesh.py --scene_dir "${RUN_ROOT}" \
            --mesh_dir "${ITER0_EXP}/final" "${dist[@]}" --force_rerun --debug --strict
        echo "[S1c] table/desk top-plane rectification"
        # shellcheck disable=SC2086
        w python fitter/refine_table_plane.py --scene_dir "${RUN_ROOT}" --stage_dir "${STAGE_DIR}" \
            --exp_subdir "${ITER0_EXP}" --categories ${TABLE_CATEGORIES} "${dist[@]}" --force_rerun
        echo "[S1d] re-extract planes after rectification"
        w python fitter/extract_floor_wall_planes_from_mesh.py --scene_dir "${RUN_ROOT}" \
            --mesh_dir "${ITER0_EXP}/final" "${dist[@]}" --force_rerun --debug --strict
    fi

    if has_stage s2; then
        echo "[S2] sequential MuJoCo sim + stretch + inline DRO resample"
        w python sim/sequential/main.py --batch --parent-dir "${RUN_ROOT}" \
            --input-exp-subdir "${ITER0_EXP}" --output-exp-subdir "${SEQ_EXP}" \
            --mesh-subdir final --mesh-filename optimized_mesh.glb \
            --plane-subdir "${ITER0_EXP}/planes" --wall-subdir "${ITER0_EXP}/planes" \
            --mask-source-subdir "${STAGE_DIR}/${MESH_SRC}" --output-subdir physics_output \
            "${dist2[@]}" --pose-record-every "${SEQ_POSE_RECORD_EVERY}" \
            --physics-mode gravity-alignment --resolver-mode enhanced \
            --freeze-grace-period "${SEQ_FREEZE_GRACE}" --freeze-grace-from-contact \
            --order-strategy "${SEQ_ORDER_STRATEGY}" --no-prepend-wall-touching \
            --wall-touching-margin "${SEQ_WALL_TOUCHING_MARGIN}" \
            --rotation-threshold "${SEQ_ROTATION_THRESHOLD}" \
            --stretch-rotation-accept-threshold "${SEQ_STRETCH_ROT_ACCEPT}" \
            --lateral-displacement-threshold "${SEQ_LATERAL_DISP_THRESHOLD}" \
            --gravity-alignment-for-scale "${SEQ_GRAVITY_ALIGN_FOR_SCALE}" \
            --coacd-threshold "${DECOMP_THRESHOLD}" --gemini-coacd-threshold "${GEMINI_DECOMP_THRESHOLD}" \
            --cache-dir-name "${DECOMP_CACHE_DIR}" --include-gemini-in-simulation --env-priority-adjustment \
            --resample-integration --resample-mode "${RESAMPLE_MODE}" --resample-sam3d-env "${ENV_SAM3D}" \
            --resample-seed "${RESAMPLE_SEED}" --resample-min-stretch-ratio "${RESAMPLE_MIN_STRETCH_RATIO}" \
            --resample-ss-generator-overlay-ckpt "${DRO_CKPT}" \
            --no-vlm-physics --require-vlm-physics
        # Eval reads <exp>/planes: share the fitter planes with the sequential output.
        w python - "${RUN_ROOT}" "${N_GPUS}" "${cur_idx}" "${ITER0_EXP}" "${SEQ_EXP}" <<'PY'
import os, sys
from pathlib import Path
from simuscene.common.scene_distributor import get_scene_dirs
root, n, i, it0, seq = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
for scene in get_scene_dirs(root, n, i, verbose=False):
    src, dst = scene / it0 / "planes", scene / seq / "planes"
    if not src.exists():
        continue
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(os.path.relpath(src, dst.parent), target_is_directory=True)
PY
    fi

    if has_stage s3; then
        local eval_args=(--parent-dir "${RUN_ROOT}" --stage-stem "${STAGE_DIR}" --run-physics
            --physics-mode "${EVAL_MODE}" --max-time "${EVAL_MAX_TIME}"
            --pose-record-every "${EVAL_POSE_RECORD_EVERY}" --render-size "${EVAL_RENDER_SIZE}"
            --disp-clip "${EVAL_DISP_CLIP}" --reference-source "${MESH_SRC}"
            --coacd-threshold "${DECOMP_THRESHOLD}" --gemini-coacd-threshold "${GEMINI_DECOMP_THRESHOLD}"
            --cache-dir-name "${DECOMP_CACHE_DIR}" "${dist2[@]}" --camera-source "${NVS_CAMERA_SOURCE}"
            --use-wall --include-gemini-in-simulation --no-vlm-physics --require-vlm-physics
            --force-rerun)
        echo "[S3a] physics eval on ${SEQ_EXP}"
        w python eval/eval_physics_plausibility.py --exp-subdir "${SEQ_EXP}" "${eval_args[@]}" \
            --log-file "${LOG_DIR}/eval_summary_gpu${cur_idx}.txt"
        echo "[S3b] materialise post-sim scene -> ${POST_EXP}"
        w python sim/eval_sim/materialize_postsim_final.py --batch_dir "${RUN_ROOT}" "${dist[@]}" \
            --src-exp-subdir "${SEQ_EXP}" --dst-exp-subdir "${POST_EXP}" \
            --physics-subdir physics_output --force-rerun
        echo "[S3c] physics eval on ${POST_EXP}"
        w python eval/eval_physics_plausibility.py --exp-subdir "${POST_EXP}" "${eval_args[@]}" \
            --log-file "${LOG_DIR}/eval_summary_gpu${cur_idx}.txt"
    fi
    return "${rc}"
}

if has_stage vh || has_stage s1 || has_stage s2 || has_stage s3; then
    pids=()
    for i in "${!GPUS[@]}"; do
        log="${LOG_DIR}/worker_gpu${GPUS[$i]}.log"
        echo "Launching worker ${i}/${N_GPUS} on GPU ${GPUS[$i]} -> ${log}"
        ( run_worker "${i}" "${GPUS[$i]}" ) > "${log}" 2>&1 &
        pids+=($!)
    done
    fail=0
    for i in "${!pids[@]}"; do
        if ! wait "${pids[$i]}"; then
            echo "ERROR: worker ${i} (GPU ${GPUS[$i]}) failed; see ${LOG_DIR}/worker_gpu${GPUS[$i]}.log" >&2
            fail=1
        fi
    done
fi

if has_stage agg; then
    python -m simuscene.eval.aggregate_metrics "${RUN_ROOT}" --stage-dir "${STAGE_DIR}" \
        --exp "${EXP_NAME}_fdp_seq_postsim" --json "${RUN_ROOT}/metrics_${EXP_NAME}.json" \
        | tee "${LOG_DIR}/metrics_${EXP_NAME}.txt"
fi
[[ "${SIMUSCENE_SHARE_OUTPUTS:-0}" == 1 ]] && chmod -R a+rwX "${RUN_ROOT}" 2>/dev/null || true
echo "Done. Outputs under ${RUN_ROOT}/<scene>/${STAGE_DIR}/post_mesh_fitting/${EXP_NAME}_*"

if [ "${fail:-0}" != "0" ]; then
    echo "ERROR: some scenes/steps failed (see ${LOG_DIR}/worker_gpu*.log, grep WARN); metrics above cover the scenes that finished." >&2
    exit 1
fi
