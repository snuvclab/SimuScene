# [NeurIPS 2026] SimuScene

**SimuScene: Simulation-Ready Compositional 3D Scene Reconstruction from a Single Image**

[Project page](https://snuvclab.github.io/SimuScene/) · [Paper](https://arxiv.org/abs/2606.03994) · [Data (GenWild-50)](https://huggingface.co/datasets/Sulwon/SimuScene-GenWild50) · [LoRA checkpoint](https://huggingface.co/Sulwon/SimuScene-DRO-LoRA)

SimuScene reconstructs a single RGB image into a set of object meshes placed on the floor and walls so that the
scene is stable in a physics simulator (MuJoCo).

## Installation

Tested on Ubuntu 22.04, CUDA 12.8, NVIDIA Blackwell GPUs. The pipeline uses four conda environments
(`simuscene-depth`, `simuscene-seg`, `simuscene-sam3d`, `simuscene-sim`).

```bash
CUDA_VISIBLE_DEVICES=0 bash install/install_all.sh
conda activate simuscene-seg && hf auth login       # gated models: SAM3D, SAM3, DINOv3
bash install/download_checkpoints.sh       # into ./checkpoints (or set SIMUSCENE_CKPT_ROOT)
CUDA_VISIBLE_DEVICES=0 bash install/verify_all.sh
```

See [install/README.md](install/README.md) for options and other GPUs.

## Data

```bash
hf download Sulwon/SimuScene-GenWild50 --repo-type dataset --local-dir data/genwild50
```

## Usage

```bash
# Stage 2 (simulation + evaluation) on the released GenWild-50 meshes
bash scripts/run_all.sh --mode stage2-only --input data/genwild50 --out runs/genwild50 --gpus 0,1,2,3

# Regenerate meshes from the released masks, then simulate
bash scripts/run_all.sh --mode from-masks --input data/genwild50 --out runs/genwild50_masks --gpus 0,1,2,3

# Your own images (full preprocessing; needs GEMINI_API_KEY for the decluttered image)
bash scripts/run_all.sh --mode raw --input path/to/images --out runs/mine --gpus 0
```

`--gpus` takes physical GPU ids. Results are written to `<out>/stage2/`, with the metrics in
`<out>/stage2/metrics_ours.json`.

Steps that query a vision-language model accept `--vlm-backend claude | codex | qwen | openai | auto`
(see [AGENTS.md](AGENTS.md) for the setup of each backend). [docs/STAGE2.md](docs/STAGE2.md) and
[simuscene/preprocess/README.md](simuscene/preprocess/README.md) describe the individual steps.

## Citation

```bibtex
@article{lee2026simuscene,
  title   = {SimuScene: Simulation-Ready Compositional 3D Scene Reconstruction from a Single Image},
  author  = {Lee, Inhee and Baik, Sangwon and Kim, Sungjoo and Kim, Hyeonwoo and Cha, Hyunsoo and Joo, Hanbyul},
  journal = {arXiv preprint arXiv:2606.03994},
  year    = {2026}
}
```

## License

The code and the GenWild-50 data are released under [CC BY-NC 4.0](LICENSE) for non-commercial research use.
Code under `third_party/` keeps its original license, and the LoRA checkpoint is distributed under the SAM License.

## Acknowledgements

This code builds on [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects),
[FoundationPose](https://github.com/NVlabs/FoundationPose), [DINOv3](https://github.com/facebookresearch/dinov3),
SAM 3, RAM++, MoGe-2 and MuJoCo.
