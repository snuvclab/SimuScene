# Shared helpers for install/env_*.sh (sourced, not executed).
#
# Every env script accepts:
#   --name NAME       create a named conda env (default: the canonical name, e.g. simuscene-sim)
#   --prefix DIR      create the env at DIR instead (conda create -p DIR)
#   --cuda 12.8       CUDA toolkit version (selects /usr/local/cuda-<ver> + the cu<ver> torch index)
#   --force           remove an existing env at the same name/prefix first
#   --skip-verify     do not run install/verify_install.py at the end
# Environment knobs: CONDA_SH, CUDA_HOME, MAX_JOBS, TORCH_CUDA_ARCH_LIST, PIP_CACHE_DIR, CONDA_PKGS_DIRS.

set -eo pipefail

INSTALL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${INSTALL_DIR}/.." && pwd)"

ENV_NAME=""
ENV_PREFIX=""
CUDA_VER="12.8"
FORCE=0
SKIP_VERIFY=0

parse_env_args() {
    ENV_NAME="$1"; shift
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --name) ENV_NAME="$2"; shift 2 ;;
            --prefix) ENV_PREFIX="$2"; shift 2 ;;
            --cuda) CUDA_VER="$2"; shift 2 ;;
            --force) FORCE=1; shift ;;
            --skip-verify) SKIP_VERIFY=1; shift ;;
            -h|--help) sed -n '3,10p' "${INSTALL_DIR}/_common.sh"; exit 0 ;;
            *) echo "Unknown option: $1" >&2; exit 1 ;;
        esac
    done
}

log() { echo "[$(date +%T)] $*"; }

setup_cuda() {
    if [[ "${CUDA_VER}" != "12.8" ]]; then
        echo "WARNING: only --cuda 12.8 is tested (Blackwell sm_120); trying ${CUDA_VER} anyway." >&2
    fi
    CUDA_TAG="cu${CUDA_VER//./}"
    TORCH_INDEX="https://download.pytorch.org/whl/${CUDA_TAG}"
    if [[ -z "${CUDA_HOME:-}" ]]; then
        if [[ -d "/usr/local/cuda-${CUDA_VER}" ]]; then CUDA_HOME="/usr/local/cuda-${CUDA_VER}"; else CUDA_HOME=/usr/local/cuda; fi
    fi
    export CUDA_HOME
    export PATH="${CUDA_HOME}/bin:${PATH}"
    export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
    # Source builds (nvdiffrast, gsplat): Blackwell sm_120 by default; add e.g. "8.6;8.9;9.0;12.0" for other GPUs.
    export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}"
    export MAX_JOBS="${MAX_JOBS:-8}"
    command -v nvcc >/dev/null || { echo "ERROR: nvcc not found (CUDA_HOME=${CUDA_HOME}); install the CUDA ${CUDA_VER} toolkit." >&2; exit 1; }
    local nv; nv="$(nvcc --version | sed -n 's/.*release \([0-9.]*\),.*/\1/p')"
    [[ "${nv}" == "${CUDA_VER}" ]] || echo "WARNING: nvcc reports CUDA ${nv}, requested ${CUDA_VER}" >&2
    log "CUDA_HOME=${CUDA_HOME} nvcc=${nv} TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} torch index=${TORCH_INDEX}"
}

# create_env <python_version>  -> sets ENV_TARGET (name or prefix) and PY (env python)
create_env() {
    local pyver="$1"
    CONDA_SH="${CONDA_SH:-$(conda info --base 2>/dev/null)/etc/profile.d/conda.sh}"
    # shellcheck disable=SC1090
    source "${CONDA_SH}"
    local where=()
    if [[ -n "${ENV_PREFIX}" ]]; then
        mkdir -p "$(dirname "${ENV_PREFIX}")"
        ENV_PREFIX="$(cd "$(dirname "${ENV_PREFIX}")" && pwd)/$(basename "${ENV_PREFIX}")"
        where=(-p "${ENV_PREFIX}"); ENV_TARGET="${ENV_PREFIX}"
        local exists=0; [[ -x "${ENV_PREFIX}/bin/python" ]] && exists=1
    else
        where=(-n "${ENV_NAME}"); ENV_TARGET="${ENV_NAME}"
        local exists=0; conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}" && exists=1
    fi
    if [[ ${exists} == 1 ]]; then
        if [[ ${FORCE} == 1 ]]; then
            log "Removing existing env ${ENV_TARGET}"
            conda env remove -y "${where[@]}"
        else
            echo "ERROR: env ${ENV_TARGET} already exists (use --force to recreate)." >&2; exit 1
        fi
    fi
    log "Creating conda env ${ENV_TARGET} (python ${pyver}, conda-forge)"
    conda create -y "${where[@]}" --override-channels -c conda-forge "python=${pyver}" pip
    conda activate "${ENV_TARGET}"
    PY="${CONDA_PREFIX}/bin/python"
    export PIP_DISABLE_PIP_VERSION_CHECK=1
    "${PY}" -m pip install -q "pip==25.2" "setuptools==80.9.0" wheel ninja
}

# pip install with retries (GitHub-release wheel hosts occasionally return truncated/empty files).
pipi() {
    local i extra=()
    for i in 1 2 3; do
        log "pip install $* (attempt ${i})"
        "${PY}" -m pip install --retries 5 --timeout 60 "${extra[@]}" "$@" && return 0
        extra=(--no-cache-dir)   # a truncated download can poison pip's HTTP cache: bypass it on retry
        sleep 10
    done
    echo "ERROR: pip install $* failed 3 times" >&2; return 1
}

# Build-from-git helpers (need torch present; no build isolation).
pip_git_build() { pipi --no-build-isolation "$@"; }

finish_env() {
    local key="$1"
    if [[ ${SKIP_VERIFY} == 0 ]]; then
        log "Verifying ${ENV_TARGET}"
        "${PY}" "${INSTALL_DIR}/verify_install.py" --env "${key}" --no-ckpt || {
            echo "ERROR: verification of ${ENV_TARGET} failed" >&2; exit 1; }
    fi
    log "Done: ${ENV_TARGET} ($(du -sh "${CONDA_PREFIX}" 2>/dev/null | cut -f1))"
}
