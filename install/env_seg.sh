#!/bin/bash
# env `simuscene-seg`: RAM++ / SAM3 / VLM steps (11, 12, 14, 15, 16), floor/wall planes (26), wall-hang (28).
#   bash install/env_seg.sh [--name simuscene-seg | --prefix DIR] [--cuda 12.8] [--force] [--skip-verify]
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
parse_env_args simuscene-seg "$@"
setup_cuda
create_env 3.10

SAM3_COMMIT=b26a5f330e05d321afb39d01d3d4881f258f65ff      # facebookresearch/sam3
RAM_COMMIT=7cb804a8609e9f4b1a50b7f31436d2df40bb9481       # xinyu1205/recognize-anything (RAM++)

pipi torch==2.10.0 torchvision==0.25.0 --index-url "${TORCH_INDEX}"
CONSTRAINTS="$(mktemp)"; "${PY}" -m pip freeze | grep -E '^(torch|torchvision)==' > "${CONSTRAINTS}"
pipi -r "${INSTALL_DIR}/requirements_seg.txt" -c "${CONSTRAINTS}"
# --no-deps: SAM3 pins numpy==1.26, RAM++ pins timm==0.4.12/transformers==4.25.1 (both work with the pins above).
pipi --no-deps "sam3 @ git+https://github.com/facebookresearch/sam3.git@${SAM3_COMMIT}"
pipi --no-deps "ram @ git+https://github.com/xinyu1205/recognize-anything.git@${RAM_COMMIT}"
pipi --no-deps python-pycg==0.9.2
rm -f "${CONSTRAINTS}"
finish_env seg
