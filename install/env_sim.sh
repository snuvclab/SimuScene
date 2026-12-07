#!/bin/bash
# env `simuscene-sim`: stage 2 (FDP fitter + FoundationPose refiner, MuJoCo sim, physics eval, VHACD).
#   bash install/env_sim.sh [--name simuscene-sim | --prefix DIR] [--cuda 12.8] [--force] [--skip-verify]
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
parse_env_args simuscene-sim "$@"
setup_cuda
create_env 3.10

TORCH=2.7.1
P3D_INDEX="https://miropsota.github.io/torch_packages_builder"
NVDIFFRAST_COMMIT=253ac4fcea7de5f396371124af597e6cc957bfae

pipi torch==${TORCH} torchvision==0.22.1 --index-url "${TORCH_INDEX}"
CONSTRAINTS="$(mktemp)"; "${PY}" -m pip freeze | grep -E '^(torch|torchvision)==' > "${CONSTRAINTS}"
pipi "pytorch3d==0.7.9+pt${TORCH}${CUDA_TAG}" --extra-index-url "${P3D_INDEX}" -c "${CONSTRAINTS}"
pipi -r "${INSTALL_DIR}/requirements_sim.txt" -c "${CONSTRAINTS}"
pip_git_build "nvdiffrast @ git+https://github.com/NVlabs/nvdiffrast.git@${NVDIFFRAST_COMMIT}" -c "${CONSTRAINTS}"
rm -f "${CONSTRAINTS}"
finish_env sim
