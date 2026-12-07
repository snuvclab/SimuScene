#!/bin/bash
# Launch a local vLLM server for Qwen3.6-35B-A3B-FP8 (VLM backend "qwen").
#
#   bash scripts/launch_qwen_vllm.sh <GPU> [PORT=8000]
#
# QWEN_WEIGHTS_PARENT must be the directory that CONTAINS the "Qwen3.6-35B-A3B-FP8" folder.
# We cd there and serve "./Qwen3.6-35B-A3B-FP8" so the served model id matches the
# client default in simuscene/common/vlm_client.py (_QWEN_DEFAULT_MODEL).
# Then:  export VLM_BACKEND=qwen VLM_QWEN_BASE_URL=http://localhost:<PORT>/v1
set -euo pipefail

GPU="${1:?usage: $0 <GPU> [PORT]}"
PORT="${2:-8000}"
MODEL_ID="./Qwen3.6-35B-A3B-FP8"
QWEN_WEIGHTS_PARENT="${QWEN_WEIGHTS_PARENT:?set QWEN_WEIGHTS_PARENT to the dir containing ${MODEL_ID#./}}"
VLLM_ENV="${VLLM_ENV:-vllm}"

if [[ ! -d "${QWEN_WEIGHTS_PARENT}/${MODEL_ID#./}" ]]; then
    echo "ABORT: weights not found at ${QWEN_WEIGHTS_PARENT}/${MODEL_ID#./}" >&2
    exit 66
fi

set +u
source "${CONDA_SH:-/opt/conda/etc/profile.d/conda.sh}"
conda activate "${VLLM_ENV}"
set -u

cd "${QWEN_WEIGHTS_PARENT}"
echo "[launch_qwen_vllm] gpu=${GPU} port=${PORT} model=${MODEL_ID} cwd=${PWD}"
export CUDA_VISIBLE_DEVICES="${GPU}"
exec vllm serve "${MODEL_ID}" \
    --port "${PORT}" \
    --tensor-parallel-size 1 \
    --max-model-len 16384 \
    --max-num-seqs 48 \
    --gpu-memory-utilization 0.9 \
    --reasoning-parser qwen3
