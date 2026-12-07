# Stage 2: SAM3D meshes -> simulation-ready scene (+ physics metrics)

```
bash scripts/run_stage2.sh <DATA_ROOT> <GPU_LIST> [EXP_NAME]
# e.g. RUN_ROOT=/path/to/runs/genwild50 bash scripts/run_stage2.sh data/genwild50 4,5,6,7 ours
```

* `DATA_ROOT` is read-only. Per scene the runner copies only what stage 2 reads into
  `RUN_ROOT/<scene>/` (`simuscene/common/mirror_inputs.py`):
  `images/0/input.png`, `depths/0/depth.npz`, `planes/{floor,wall}_plane_params_cv.npy` (optional),
  `gemini_empty_img/0/filled.png` + `gemini_empty_img/0_depths/scaled_depth.npz` (optional),
  `<STAGE_DIR>/meshes/` (per-object `sam3d.glb`, `transforms.pkl`, `raw_mask.jpg`,
  `original_raw_mask.jpg`, `phrase_*.txt`; `mesh_mapping.json`, `fixed_on_wall.txt`).
* One worker per GPU; scenes are split by stride (`simuscene/common/scene_distributor.py`).
* All stage-2 constants live in `configs/ours_genwild.env`.
* Checkpoints are resolved from `$SIMUSCENE_CKPT_ROOT` (default `<repo>/checkpoints`):
  `foundationpose_refiner/` (FoundationPose refiner `2023-10-28-18-33-37`),
  `sam-3d-objects/checkpoints/pipeline.yaml`, `dro/simuscene_dro_lora_ckpt1500.pt`, `hf_cache/`.
* Conda envs: `simuscene-sim` (fitter, MuJoCo, eval) and `simuscene-sam3d` (inline DRO worker, launched via `conda run`).

Steps (outputs under `RUN_ROOT/<scene>/<STAGE_DIR>/post_mesh_fitting/`):

| step | code | output |
|---|---|---|
| S1a FDP fitter (initial multistart alignment + FoundationPose refiner, pose selection, scale retry) | `simuscene/fitter/main.py` | `<EXP>_fdp_only/final/<id>/optimized_{mesh.glb,transform.pkl}` |
| S1b floor/wall planes from fitted meshes | `simuscene/fitter/extract_floor_wall_planes_from_mesh.py` | `<EXP>_fdp_only/planes/` |
| S1c table/desk top-plane rectification | `simuscene/fitter/refine_table_plane.py` | updates `<EXP>_fdp_only/final/` |
| S1d planes again | (S1b) | |
| S2 sequential MuJoCo sim + stretch + inline DRO resample | `simuscene/sim/sequential/main.py` (+ `sequential/sam3d_inline_worker.py`) | `<EXP>_fdp_seq/{final,physics_output,sam3d_dro_resample}` |
| S3a physics eval | `simuscene/eval/eval_physics_plausibility.py` (sim: `simuscene/sim/eval_sim/main.py`) | `<EXP>_fdp_seq/physics_eval/eval_result.json` |
| S3b materialise settled scene | `simuscene/sim/eval_sim/materialize_postsim_final.py` | `<EXP>_fdp_seq_postsim/final` |
| S3c physics eval (reported metrics) | (S3a) | `<EXP>_fdp_seq_postsim/physics_eval/eval_result.json` |
| aggregate | `python -m simuscene.eval.aggregate_metrics RUN_ROOT --exp <EXP>_fdp_seq_postsim` | ABO_fh/fo, ABO, D_mean, E_pk, Penetr |

The FDP initial-alignment subsample is seeded with `SIMUSCENE_SEED` (default 0); results vary
slightly with the seed.

`simuscene/sim/sequential` (simulation with stretch and resampling) and `simuscene/sim/eval_sim`
(simulator used by the evaluation) are two related MuJoCo trees, kept separate so that the
evaluation simulator stays fixed.
