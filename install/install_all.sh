#!/bin/bash
# Create all four SimuScene conda envs (simuscene-depth, simuscene-seg, simuscene-sam3d, simuscene-sim).
#
#   bash install/install_all.sh [--prefix-root DIR] [--only ENV[,ENV...]] [--cuda 12.8] [--force] [--skip-verify]
#
#   --prefix-root DIR   create prefix envs DIR/{simuscene-depth,simuscene-seg,simuscene-sam3d,simuscene-sim} instead of named envs;
#                       then run the pipeline with   export SIMUSCENE_ENV_ROOT=DIR
#   --only LIST         subset of: depth,seg,sam3d,sim   (default: all)
#   --cuda VER          CUDA toolkit version (default 12.8; the only tested one)
#   --force             recreate envs that already exist
# Logs: <log dir>/install_<env>.log (default: DIR/_logs with --prefix-root, else install/_logs).
set -eo pipefail
INSTALL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PREFIX_ROOT=""; ONLY="depth,seg,sam3d,sim"; PASS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --prefix-root) PREFIX_ROOT="$2"; shift 2 ;;
        --only) ONLY="$2"; shift 2 ;;
        --cuda) PASS+=(--cuda "$2"); shift 2 ;;
        --force|--skip-verify) PASS+=("$1"); shift ;;
        -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

declare -A ENV_NAMES=([depth]=simuscene-depth [seg]=simuscene-seg [sam3d]=simuscene-sam3d [sim]=simuscene-sim)
if [[ -n "${PREFIX_ROOT}" ]]; then
    mkdir -p "${PREFIX_ROOT}"; PREFIX_ROOT="$(cd "${PREFIX_ROOT}" && pwd)"
    LOG_DIR="${LOG_DIR:-${PREFIX_ROOT}/_logs}"
else
    LOG_DIR="${LOG_DIR:-${INSTALL_DIR}/_logs}"
fi
mkdir -p "${LOG_DIR}"

T_ALL=$(date +%s); SUMMARY=()
IFS=',' read -r -a KEYS <<< "${ONLY}"
for key in "${KEYS[@]}"; do
    [[ -n "${ENV_NAMES[$key]:-}" ]] || { echo "unknown env '${key}' (depth|seg|sam3d|sim)" >&2; exit 1; }
    where=(--name "${ENV_NAMES[$key]}")
    [[ -n "${PREFIX_ROOT}" ]] && where=(--prefix "${PREFIX_ROOT}/${ENV_NAMES[$key]}")
    log="${LOG_DIR}/install_${key}.log"
    echo "[$(date +%T)] installing ${key} -> ${where[*]}  (log: ${log})"
    t0=$(date +%s)
    if ! bash "${INSTALL_DIR}/env_${key}.sh" "${where[@]}" "${PASS[@]}" > "${log}" 2>&1; then
        echo "ERROR: ${key} failed after $(( $(date +%s) - t0 ))s; last lines of ${log}:" >&2
        tail -n 30 "${log}" >&2; exit 1
    fi
    SUMMARY+=("${key}: $(( $(date +%s) - t0 ))s")
    echo "[$(date +%T)]   ${key} OK in $(( $(date +%s) - t0 ))s"
done
echo "All done in $(( $(date +%s) - T_ALL ))s: ${SUMMARY[*]}"
[[ -n "${PREFIX_ROOT}" ]] && echo "Use the envs with:  export SIMUSCENE_ENV_ROOT=${PREFIX_ROOT}"
exit 0
