#!/bin/bash
# env `simuscene-depth`: MoGe-2 depth (step 10) + empty-image depth with DINOv3 validity (step 13).
#   bash install/env_depth.sh [--name simuscene-depth | --prefix DIR] [--cuda 12.8] [--force] [--skip-verify]
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
parse_env_args simuscene-depth "$@"
setup_cuda
create_env 3.12

pipi torch==2.7.1 torchvision==0.22.1 --index-url "${TORCH_INDEX}"
CONSTRAINTS="$(mktemp)"; "${PY}" -m pip freeze | grep -E '^(torch|torchvision)==' > "${CONSTRAINTS}"
pipi -r "${INSTALL_DIR}/requirements_depth.txt" -c "${CONSTRAINTS}"
rm -f "${CONSTRAINTS}"
finish_env depth
