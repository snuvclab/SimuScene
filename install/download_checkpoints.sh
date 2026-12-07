#!/bin/bash
# Download all SimuScene model weights into the layout expected by simuscene/common/paths.py and
# simuscene/sam3d/paths.py:
#
#   $SIMUSCENE_CKPT_ROOT/                                   (default: <repo>/checkpoints)
#     sam-3d-objects/checkpoints/pipeline.yaml, *.ckpt ...  SAM 3D Objects       HF facebook/sam-3d-objects   (GATED)
#     moge-2-vitl-normal/model.pt                           MoGe-2 ViT-L normal  HF Ruicheng/moge-2-vitl-normal
#     sam3/sam3.pt                                          SAM 3                HF facebook/sam3             (GATED)
#     recognize-anything-plus-model/ram_plus_swin_large_14m.pth   RAM++          HF xinyu1205/recognize-anything-plus-model
#     dinov3-vitl16-pretrain-lvd1689m/model.safetensors     DINOv3 ViT-L/16      HF facebook/dinov3-vitl16-pretrain-lvd1689m (GATED)
#     foundationpose_refiner/{model_best.pth,config.yml}    FoundationPose refiner run 2023-10-28-18-33-37 (Google Drive)
#     dro/simuscene_dro_lora_ckpt1500.pt                    SimuScene DRO LoRA overlay (ours)
#     hf_cache/hub/models--Ruicheng--moge-vitl              SAM3D's depth model (loaded by name, HF_HUB_OFFLINE=1)
#     hf_cache/hub/models--bert-base-uncased                RAM++ text encoder tokenizer/config
#   ${TORCH_HOME:-<ckpt root>/torch_home}/hub/facebookresearch_dinov2_main + checkpoints/dinov2_vitl14_reg4_pretrain.pth
#                                                         SAM3D condition encoder (torch.hub, github source)
#
#   bash install/download_checkpoints.sh [--root DIR] [--only LIST] [--dry-run]
#   (optional extra: --only dro_further = further-trained LoRA)
#     LIST: comma-separated subset of  sam3d,moge2,sam3,ram,dinov3,fdp,dro,hf_cache,dinov2_hub  (default: all)
#
# Gated HF repos: request access on the model page, then `hf auth login` (or export HF_TOKEN) first.
# Needs a python with huggingface_hub (any SimuScene env, e.g. `conda activate simuscene-seg`; or DL_PYTHON=...),
# and gdown for the FoundationPose weights (`pip install gdown`).
set -eo pipefail
INSTALL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${INSTALL_DIR}/.." && pwd)"

ROOT="${SIMUSCENE_CKPT_ROOT:-${REPO_ROOT}/checkpoints}"
ONLY="sam3d,moge2,sam3,ram,dinov3,fdp,dro,hf_cache,dinov2_hub"
DRY=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --root) ROOT="$2"; shift 2 ;;
        --only) ONLY="$2"; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done
[[ "${DRY:-0}" == 1 ]] || mkdir -p "${ROOT}"; [[ -d "${ROOT}" ]] && ROOT="$(cd "${ROOT}" && pwd)"
PY="${DL_PYTHON:-python}"
TORCH_HUB="${TORCH_HOME:-${ROOT}/torch_home}/hub"   # configs pin TORCH_HOME to <ckpt root>/torch_home

# DRO LoRA overlay checkpoint (SimuScene release asset on the Hugging Face Hub).
DRO_REPO="${DRO_REPO:-Sulwon/SimuScene-DRO-LoRA}"
DRO_URL="${DRO_URL:-https://huggingface.co/${DRO_REPO}/resolve/main/simuscene_dro_lora_ckpt1500.pt}"
# FoundationPose network weights (official Google Drive folder from the FoundationPose README).
FDP_DRIVE_FOLDER="https://drive.google.com/drive/folders/1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i"
FDP_RUN="2023-10-28-18-33-37"

want() { [[ ",${ONLY}," == *",$1,"* ]]; }
run() { echo "+ $*"; [[ ${DRY} == 1 ]] || "$@"; }

# hf_get <repo> <local_dir|-> [allow_patterns...]   ('-' = into the HF cache under $ROOT/hf_cache)
hf_get() {
    local repo="$1" dst="$2"; shift 2
    local pats="${*:-}"
    echo "+ snapshot_download ${repo} -> ${dst} ${pats:+(files: ${pats})}"
    [[ ${DRY} == 1 ]] && return 0
    # HF_HOME points at the checkpoint cache; keep reading the user's login token from its usual place.
    HF_HUB_OFFLINE=0 HF_TOKEN_PATH="${HF_TOKEN_PATH:-${HF_HOME:-${HOME}/.cache/huggingface}/token}" \
        HF_HOME="${ROOT}/hf_cache" "${PY}" - "${repo}" "${dst}" "$@" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, dst, pats = sys.argv[1], sys.argv[2], sys.argv[3:] or None
kw = {} if dst == "-" else {"local_dir": dst}
try:
    p = snapshot_download(repo, allow_patterns=pats, max_workers=4, **kw)
except Exception as e:  # gated / auth errors
    sys.exit(f"ERROR downloading {repo}: {type(e).__name__}: {e}\n"
             f"  If the repo is gated: accept the license on https://huggingface.co/{repo} and run `hf auth login`.")
print("   ->", p)
PY
}

need() { [[ -e "$1" ]] && echo "  ok: $1" || { [[ ${DRY} == 1 ]] || { echo "  MISSING after download: $1" >&2; exit 1; }; }; }

echo "Checkpoint root: ${ROOT}"
[[ ${DRY} == 1 ]] || "${PY}" -c "import huggingface_hub" 2>/dev/null || {
    echo "ERROR: '${PY}' has no huggingface_hub; activate a SimuScene env or set DL_PYTHON." >&2; exit 1; }

if want sam3d; then
    hf_get facebook/sam-3d-objects "${ROOT}/sam-3d-objects"
    need "${ROOT}/sam-3d-objects/checkpoints/pipeline.yaml"
fi
if want moge2; then
    hf_get Ruicheng/moge-2-vitl-normal "${ROOT}/moge-2-vitl-normal" model.pt
    need "${ROOT}/moge-2-vitl-normal/model.pt"
fi
if want sam3; then
    hf_get facebook/sam3 "${ROOT}/sam3" sam3.pt "*.json" "*.txt"
    need "${ROOT}/sam3/sam3.pt"
fi
if want ram; then
    hf_get xinyu1205/recognize-anything-plus-model "${ROOT}/recognize-anything-plus-model" ram_plus_swin_large_14m.pth
    need "${ROOT}/recognize-anything-plus-model/ram_plus_swin_large_14m.pth"
fi
if want dinov3; then
    hf_get facebook/dinov3-vitl16-pretrain-lvd1689m "${ROOT}/dinov3-vitl16-pretrain-lvd1689m"
    need "${ROOT}/dinov3-vitl16-pretrain-lvd1689m/model.safetensors"
fi
if want hf_cache; then
    hf_get Ruicheng/moge-vitl - model.pt
    hf_get bert-base-uncased - config.json vocab.txt tokenizer.json tokenizer_config.json model.safetensors
    need "${ROOT}/hf_cache/hub/models--Ruicheng--moge-vitl"
    need "${ROOT}/hf_cache/hub/models--bert-base-uncased"
fi
if want fdp; then
    dst="${ROOT}/foundationpose_refiner"
    if [[ -f "${dst}/model_best.pth" ]]; then echo "  ok: ${dst}/model_best.pth (exists)"; else
        tmp="${ROOT}/.fdp_download"
        echo "+ gdown --folder ${FDP_DRIVE_FOLDER} -> ${tmp}  (keeps only ${FDP_RUN})"
        if [[ ${DRY} == 0 ]]; then
            "${PY}" -m gdown --version >/dev/null 2>&1 || { echo "ERROR: gdown missing: ${PY} -m pip install gdown" >&2; exit 1; }
            "${PY}" -m gdown --folder "${FDP_DRIVE_FOLDER}" -O "${tmp}" --remaining-ok || {
                echo "ERROR: Google Drive download failed (quota?). Manually download folder ${FDP_RUN} from" >&2
                echo "  ${FDP_DRIVE_FOLDER}  and place model_best.pth + config.yml in ${dst}/" >&2; exit 1; }
            src="$(find "${tmp}" -type d -name "${FDP_RUN}" | head -1)"
            [[ -n "${src}" ]] || { echo "ERROR: ${FDP_RUN} not found in ${tmp}" >&2; exit 1; }
            mkdir -p "${dst}"; mv "${src}"/model_best.pth "${src}"/config.yml "${dst}/"; rm -rf "${tmp}"
        fi
    fi
    need "${dst}/model_best.pth"; need "${dst}/config.yml"
fi
if want dro; then
    dst="${ROOT}/dro/simuscene_dro_lora_ckpt1500.pt"
    if [[ -f "${dst}" ]]; then echo "  ok: ${dst} (exists)"
    elif command -v hf >/dev/null 2>&1; then
        run hf download "${DRO_REPO}" simuscene_dro_lora_ckpt1500.pt --local-dir "${ROOT}/dro"; need "${dst}"
    else
        run mkdir -p "${ROOT}/dro"; run curl -L --fail -o "${dst}" "${DRO_URL}"; need "${dst}"
    fi
fi
if want dro_further; then
    # Optional: further-trained LoRA (SFT weight 300, step 5000).
    # Use it with DRO_CKPT=${ROOT}/dro/further_training/simuscene_dro_lora_sft_step5000.pt
    dst="${ROOT}/dro/further_training/simuscene_dro_lora_sft_step5000.pt"
    if [[ -f "${dst}" ]]; then echo "  ok: ${dst} (exists)"
    elif command -v hf >/dev/null 2>&1; then
        run hf download "${DRO_REPO}" further_training/simuscene_dro_lora_sft_step5000.pt --local-dir "${ROOT}/dro"; need "${dst}"
    else
        run mkdir -p "${ROOT}/dro/further_training"
        run curl -L --fail -o "${dst}" "https://huggingface.co/${DRO_REPO}/resolve/main/further_training/simuscene_dro_lora_sft_step5000.pt"; need "${dst}"
    fi
fi
if want dinov2_hub; then
    # torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14_reg') -> pre-populate the hub cache (offline use).
    if [[ -d "${TORCH_HUB}/facebookresearch_dinov2_main" ]]; then echo "  ok: ${TORCH_HUB}/facebookresearch_dinov2_main (exists)"; else
        run mkdir -p "${TORCH_HUB}/checkpoints"
        run curl -L --fail -o "${TORCH_HUB}/dinov2_main.zip" https://github.com/facebookresearch/dinov2/archive/refs/heads/main.zip
        run "${PY}" -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "${TORCH_HUB}/dinov2_main.zip" "${TORCH_HUB}"
        run mv "${TORCH_HUB}/dinov2-main" "${TORCH_HUB}/facebookresearch_dinov2_main"
        run rm -f "${TORCH_HUB}/dinov2_main.zip"
        [[ ${DRY} == 1 ]] || { grep -qx facebookresearch_dinov2 "${TORCH_HUB}/trusted_list" 2>/dev/null || echo facebookresearch_dinov2 >> "${TORCH_HUB}/trusted_list"; }
    fi
    w="${TORCH_HUB}/checkpoints/dinov2_vitl14_reg4_pretrain.pth"
    [[ -f "${w}" ]] || run curl -L --fail -o "${w}" https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth
    need "${w}"
fi
echo "Done. Export SIMUSCENE_CKPT_ROOT=${ROOT} (and TORCH_HOME if you changed it) before running the pipeline."
