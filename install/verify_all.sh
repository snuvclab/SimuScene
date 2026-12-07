#!/bin/bash
# Verify all SimuScene envs (imports, tiny CUDA ops, entry points, checkpoints).
#
#   [SIMUSCENE_ENV_ROOT=DIR] [SIMUSCENE_CKPT_ROOT=DIR] bash install/verify_all.sh [--only depth,seg,sam3d,sim] [--no-ckpt]
#
# Env names/paths come from configs/{preprocess,ours_genwild}.env (ENV_DEPTH, ENV_SEG, ENV_SAM3D, ENV_SIM),
# so the same overrides as for the pipeline apply. Uses the first visible GPU (set CUDA_VISIBLE_DEVICES).
set -o pipefail
INSTALL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${INSTALL_DIR}/.." && pwd)"
ONLY="depth,seg,sam3d,sim"; EXTRA=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --only) ONLY="$2"; shift 2 ;;
        --no-ckpt|--no-cuda) EXTRA+=("$1"); shift ;;
        -h|--help) sed -n '2,7p' "$0"; exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done
export REPO_ROOT
source "${REPO_ROOT}/configs/preprocess.env"
source "${REPO_ROOT}/configs/ours_genwild.env"
source "${CONDA_SH}"
declare -A TARGET=([depth]="${ENV_DEPTH}" [seg]="${ENV_SEG}" [sam3d]="${ENV_SAM3D}" [sim]="${ENV_SIM}")

rc=0; SUMMARY=()
IFS=',' read -r -a KEYS <<< "${ONLY}"
for key in "${KEYS[@]}"; do
    env="${TARGET[$key]}"
    echo "############ ${key}  (conda env: ${env})"
    if ! conda activate "${env}" 2>/dev/null; then
        echo "  [FAIL] cannot activate conda env '${env}'"; SUMMARY+=("${key}=MISSING"); rc=1; continue
    fi
    if LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}" python "${INSTALL_DIR}/verify_install.py" --env "${key}" "${EXTRA[@]}"; then
        SUMMARY+=("${key}=OK")
    else
        SUMMARY+=("${key}=FAIL"); rc=1
    fi
    conda deactivate
done
echo "verify_all: ${SUMMARY[*]}"
exit ${rc}
