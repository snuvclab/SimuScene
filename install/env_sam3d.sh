#!/bin/bash
# env `simuscene-sam3d`: SAM3D (steps 17/18/21, --from-masks) + inline DRO resample worker (stage 2).
#   bash install/env_sam3d.sh [--name simuscene-sam3d | --prefix DIR] [--cuda 12.8] [--force] [--skip-verify]
# Set WITH_FLASH_ATTN=1 to also build flash-attn (~20 min); not needed: SAM3D defaults to the sdpa backend.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
parse_env_args simuscene-sam3d "$@"
setup_cuda
create_env 3.11

TORCH=2.7.1
P3D_INDEX="https://miropsota.github.io/torch_packages_builder"
KAOLIN_LINKS="https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-${TORCH}_${CUDA_TAG}.html"
NVDIFFRAST_COMMIT=253ac4fcea7de5f396371124af597e6cc957bfae
GSPLAT_COMMIT=2323de5905d5e90e035f792fe65bad0fedd413e7   # later main has an absolute-path setup.py bug

# No xformers on purpose: its FA3 kernels crash on sm_120 inside DINOv2 (torch.hub), so DINOv2 uses plain attention.
pipi torch==${TORCH} torchvision==0.22.1 --index-url "${TORCH_INDEX}"
CONSTRAINTS="$(mktemp)"; "${PY}" -m pip freeze | grep -E '^(torch|torchvision)==' > "${CONSTRAINTS}"
pipi "pytorch3d==0.7.9+pt${TORCH}${CUDA_TAG}" --extra-index-url "${P3D_INDEX}" -c "${CONSTRAINTS}"
pipi kaolin==0.18.0 -f "${KAOLIN_LINKS}" -c "${CONSTRAINTS}"
pipi -r "${INSTALL_DIR}/requirements_sam3d.txt" -c "${CONSTRAINTS}"

pip_git_build "nvdiffrast @ git+https://github.com/NVlabs/nvdiffrast.git@${NVDIFFRAST_COMMIT}" -c "${CONSTRAINTS}"
# gsplat: needs its glm submodule and imports itself from setup.py -> build from a recursive clone.
BUILD_TMP="$(mktemp -d)"
git clone -q https://github.com/nerfstudio-project/gsplat.git "${BUILD_TMP}/gsplat"
git -C "${BUILD_TMP}/gsplat" checkout -q "${GSPLAT_COMMIT}"
git -C "${BUILD_TMP}/gsplat" submodule update -q --init --recursive
( cd "${BUILD_TMP}/gsplat" && PYTHONPATH="${BUILD_TMP}/gsplat:${PYTHONPATH:-}" \
    "${PY}" -m pip install --no-build-isolation . -c "${CONSTRAINTS}" )
rm -rf "${BUILD_TMP}"

if [[ "${WITH_FLASH_ATTN:-0}" == 1 ]]; then
    pip_git_build flash-attn==2.8.3 -c "${CONSTRAINTS}"
fi

# sam-3d-objects needs hydra's instantiate fix (upstream patching/hydra; replaces hydra/core/utils.py).
( cd "${REPO_ROOT}/third_party/sam-3d-objects" && "${PY}" ./patching/hydra )
rm -f "${CONSTRAINTS}"
finish_env sam3d
