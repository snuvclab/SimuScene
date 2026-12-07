# AGENTS.md — first-use guide for coding agents

SimuScene turns **one RGB image** into a **simulation-ready 3D scene**: per-object meshes (SAM3D) are
fitted into the image (FoundationPose refiner, "FDP"), placed on the detected floor and walls, and settled
in MuJoCo with physics-guided shape correction (gravity-axis **stretch** and **DRO resampling** of objects
whose hidden support is missing). The output is evaluated with physics metrics.

## 1. Repository map
```
scripts/run_all.sh          one-shot launcher: preprocessing -> stage 2 -> metrics (start here)
scripts/run_preprocess.sh   preprocessing only (from raw images, or --from-masks)
scripts/run_stage2.sh       stage 2 only (fitter -> sequential sim + DRO resample -> eval)
scripts/launch_qwen_vllm.sh optional local VLM server for the `qwen` backend (vLLM)
configs/preprocess.env      preprocessing env names and defaults
configs/ours_genwild.env    all stage-2 constants
install/                    conda env installers, checkpoint downloader, verify_all.sh (see install/README.md)
simuscene/preprocess/       preprocessing steps 10-28 (see simuscene/preprocess/README.md)
simuscene/sam3d/            SAM3D wrapper (steps 17/18), DRO LoRA overlay
simuscene/fitter/           FDP fitter, floor/wall planes from meshes, table/desk top-plane rectification
simuscene/sim/sequential/   per-object sequential MuJoCo sim + stretch + inline DRO resample
simuscene/sim/eval_sim/     MuJoCo simulator used by the evaluation, post-sim materialisation
simuscene/eval/             physics/alignment evaluation, aggregate_metrics.py
simuscene/common/           vlm_client.py, path resolution, scene distribution
third_party/                vendored sam-3d-objects, FoundationPose (refiner subset), dinov3
docs/STAGE2.md              stage-2 inputs, steps and outputs
```

## 2. Environments
Four conda envs (details and pins in `install/README.md`):

| env | used for |
|---|---|
| `simuscene-depth` | steps 10, 13 (MoGe-2 depth, DINOv3 validity mask) |
| `simuscene-seg` | steps 11, 12, 14, 15, 16, 26, 28 (RAM++, SAM3, VLM queries, planes, wall-hang) |
| `simuscene-sam3d` | steps 17, 18, 21, `--from-masks`; inline DRO resample worker in stage 2 |
| `simuscene-sim` | stage 2: FDP fitter, MuJoCo sim, evaluation, VHACD |

Paths come from environment variables: `SIMUSCENE_CKPT_ROOT` (checkpoints, default `<repo>/checkpoints`),
`SIMUSCENE_ENV_ROOT` (only for prefix envs), `ENV_DEPTH/ENV_SEG/ENV_SAM3D/ENV_SIM` (per-env override).

## 3. Setup (in order; stop at the first failure)
```bash
CUDA_VISIBLE_DEVICES=0 bash install/install_all.sh       # or --prefix-root DIR, then export SIMUSCENE_ENV_ROOT=DIR
conda activate simuscene-seg && hf auth login             # gated: facebook/sam-3d-objects, facebook/sam3, facebook/dinov3-vitl16-pretrain-lvd1689m
bash install/download_checkpoints.sh                      # into $SIMUSCENE_CKPT_ROOT
CUDA_VISIBLE_DEVICES=0 bash install/verify_all.sh         # all checks must pass
hf download Sulwon/SimuScene-GenWild50 --repo-type dataset --local-dir data/genwild50
```
Source builds use `TORCH_CUDA_ARCH_LIST=12.0` by default; set it before installing on other GPU architectures.

## 4. Smoke test (one scene)
```bash
mkdir -p /tmp/ss_one && ln -s "$PWD/data/genwild50/48" /tmp/ss_one/
SIMUSCENE_SEED=0 bash scripts/run_all.sh --mode stage2-only --input /tmp/ss_one --out /tmp/ss_one_out --gpus 0
cat /tmp/ss_one_out/stage2/metrics_ours.json
```
Expected: ABO 0.473, D_mean 0.247, E_pk 0.820, Penetr 0, and
`<scene>/stage2_input_v3/post_mesh_fitting/ours_fdp_seq_postsim/physics_eval/eval_result.json` exists.
Results vary slightly with `SIMUSCENE_SEED` (default 0).

## 5. Run modes (`scripts/run_all.sh --mode ...`)
```bash
# stage2-only: stage 2 on a dataset that already has SAM3D meshes (e.g. the released data)
bash scripts/run_all.sh --mode stage2-only --input data/genwild50 --out OUT --gpus 0,1,2,3
# from-masks: regenerate SAM3D meshes, planes and wall-hang labels from the released masks, then stage 2
bash scripts/run_all.sh --mode from-masks  --input data/genwild50 --out OUT --gpus 0,1,2,3 --vlm-backend BACKEND
# raw: full preprocessing from a flat image directory (GEMINI_API_KEY for step 12, or --empty-image-root DIR)
bash scripts/run_all.sh --mode raw --input IMAGE_DIR --out OUT --gpus 0,1,2,3 --vlm-backend BACKEND
```
`--pipelines FILE` (raw mode) assigns per-scene routes: `standard`, `input_only`, `empty_as_regular`.

## 6. VLM backends
Select with `--vlm-backend NAME` or `VLM_BACKEND`; all calls go through `simuscene/common/vlm_client.py`.
- `claude`: Claude Code CLI (`claude -p`, logged in). Optional `VLM_CLAUDE_MODEL`.
- `codex`: Codex CLI (`codex exec`, logged in). Optional `VLM_CODEX_MODEL`.
- `qwen`: local vLLM server (`scripts/launch_qwen_vllm.sh`, needs `QWEN_WEIGHTS_PARENT`); `VLM_QWEN_BASE_URL`.
- `openai`: OpenAI API, `OPENAI_API_KEY`.
- `auto`: tries `qwen`, falls back to `openai` unless `VLM_NO_FALLBACK=1`.

Step 12 (empty-scene image) uses Gemini image generation (`GEMINI_API_KEY`) independently of the backend.

## 7. Outputs and metrics
- Per scene: `OUT/stage2/<scene>/stage2_input_v3/post_mesh_fitting/ours_{fdp_only,fdp_seq,fdp_seq_postsim}/`.
- Metrics: `OUT/stage2/metrics_ours.json` (dataset means; `per_scene` lists the scenes averaged).
- Logs: `OUT/_logs/`, `OUT/stage2/_logs/worker_gpu*.log`, `OUT/preprocess/_logs/`.
- Metrics: `ABO_fh/fo` and `ABO` (input-view alignment after simulation), `D_mean` (mean displacement),
  `E_pk` (peak displacement/rotation energy), `Penetr` (penetration rate). Re-aggregate with
  `python -m simuscene.eval.aggregate_metrics --help` (env `simuscene-sim`, repo root on `PYTHONPATH`).

## 8. Pitfalls
- `--gpus` / `GPU_LIST` are physical GPU ids; the runners set `CUDA_VISIBLE_DEVICES` per worker
  (one worker per GPU, scenes split by stride over sorted scene names).
- Run one stage-2 job per GPU set at a time: the FDP step of each scene launches parallel refiner
  subprocesses. On busy GPUs raise `SIMUSCENE_FDP_TIMEOUT_PER_OBJECT_SEC` (default 240).
- A failed scene does not stop the others. Failures are reported in the worker logs
  (`grep -n "step failed" OUT/stage2/_logs/worker_gpu*.log`); re-run those scenes from a new data root.
- The configs set `HF_HUB_OFFLINE=1` and `TORCH_HOME=$SIMUSCENE_CKPT_ROOT/torch_home`: run
  `download_checkpoints.sh` before the pipeline.
- Input data roots are never modified; every runner copies or links its inputs into the output root.
