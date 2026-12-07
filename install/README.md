# Installation

Tested on Ubuntu 22.04, CUDA 12.8 toolkit (`nvcc` 12.8), driver 580, RTX PRO 6000 Blackwell (sm_120), conda 26.
System requirements: CUDA 12.8 toolkit (devel, for the nvdiffrast/gsplat builds), gcc 11, git, curl, libEGL
(pyrender / nvdiffrast run headless via EGL).

## 1. Conda envs

The pipeline uses four envs (one per dependency stack):

| env | python / torch | used by | script / pins |
|---|---|---|---|
| `simuscene-depth` | 3.12 / 2.7.1+cu128 | step 10 (MoGe-2 depth), 13 (empty-image depth + DINOv3) | `env_depth.sh`, `requirements_depth.txt` |
| `simuscene-seg` | 3.10 / 2.10.0+cu128 | steps 11, 12, 14, 15, 16 (RAM++, SAM3, VLM), 26 (planes), 28 (wall-hang) | `env_seg.sh`, `requirements_seg.txt` |
| `simuscene-sam3d` | 3.11 / 2.7.1+cu128 | steps 17, 18, 21, `--from-masks`; stage-2 inline DRO resample worker | `env_sam3d.sh`, `requirements_sam3d.txt` |
| `simuscene-sim` | 3.10 / 2.7.1+cu128 | stage 2: FDP fitter (nvdiffrast + FoundationPose refiner), MuJoCo sim, eval, VHACD | `env_sim.sh`, `requirements_sim.txt` |

```bash
bash install/install_all.sh                                   # named envs simuscene-depth, simuscene-seg, simuscene-sam3d, simuscene-sim
bash install/install_all.sh --prefix-root /path/to/envs       # or prefix envs /path/to/envs/<name>
bash install/install_all.sh --only sam3d,sim --force          # subset / recreate
export SIMUSCENE_ENV_ROOT=/path/to/envs                       # make configs/*.env use the prefix envs
```

Options: `--cuda 12.8` (only tested version), `--force`, `--skip-verify`. Source builds (nvdiffrast, gsplat)
use `TORCH_CUDA_ARCH_LIST=12.0` by default; set e.g. `TORCH_CUDA_ARCH_LIST="8.6;8.9;9.0;12.0"` for other GPUs.
Individual env names/paths can also be overridden with `ENV_DEPTH`, `ENV_SEG`, `ENV_SAM3D`, `ENV_SIM`
(an env name or an env path).

Vendored code is **not** pip-installed; it is put on `sys.path` by the pipeline:
`third_party/sam-3d-objects` (+ `notebook/`) by `simuscene/sam3d/paths.py`, `third_party/FoundationPose` by
`simuscene/fitter/fdp/*`, `third_party/dinov3` by `simuscene/preprocess/dino_validity_mask.py`.
`env_sam3d.sh` applies sam-3d-objects' hydra patch (`patching/hydra`). flash-attn is optional
(`WITH_FLASH_ATTN=1 bash install/env_sam3d.sh`); SAM3D uses the PyTorch SDPA backend by default.
xformers is deliberately **not** installed in `simuscene-sam3d`: its FA3 kernels crash on sm_120 inside DINOv2,
so DINOv2 uses plain attention.

## 2. Checkpoints

```bash
conda activate simuscene-seg   # any env with huggingface_hub (+ `pip install gdown` for FoundationPose)
hf auth login                  # gated: facebook/sam-3d-objects, facebook/sam3, facebook/dinov3-vitl16-pretrain-lvd1689m
export SIMUSCENE_CKPT_ROOT=/path/to/checkpoints     # default <repo>/checkpoints
bash install/download_checkpoints.sh [--only sam3d,moge2,sam3,ram,dinov3,fdp,dro,hf_cache,dinov2_hub] [--dry-run]
```

Layout (see the header of `download_checkpoints.sh`): `sam-3d-objects/checkpoints/`, `moge-2-vitl-normal/`,
`sam3/`, `recognize-anything-plus-model/`, `dinov3-vitl16-pretrain-lvd1689m/`, `foundationpose_refiner/`,
`dro/simuscene_dro_lora_ckpt1500.pt`, `hf_cache/` (used with `HF_HUB_OFFLINE=1`). SAM3D additionally loads
DINOv2 via `torch.hub` (cached under `$TORCH_HOME`, default `~/.cache/torch`; `--only dinov2_hub`).
**Manual steps:** accept the licenses of the three gated HF repos; the FoundationPose Google-Drive folder may
hit download quotas (then download `2023-10-28-18-33-37/` by hand); the DRO checkpoint is
downloaded from the Hugging Face Hub (`Sulwon/SimuScene-DRO-LoRA`).

## 3. Verify

```bash
CUDA_VISIBLE_DEVICES=0 bash install/verify_all.sh [--only depth,seg,sam3d,sim] [--no-ckpt]
```

Per env: imports, a tiny CUDA op (nvdiffrast rasterize, pytorch3d knn/so3, spconv, gsplat, MuJoCo step, VHACD/CoACD,
pyrender EGL, FoundationPose RefineNet forward, DINOv3 forward), `--help` of every pipeline entry point
of that env (catches module-level import errors), and checkpoint presence.
