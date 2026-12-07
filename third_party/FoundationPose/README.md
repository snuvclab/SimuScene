# FoundationPose (minimal vendored subset)

Subset of NVIDIA FoundationPose (via the "EnhancedFoundationPose" fork) needed by
SimuScene's FDP initialiser: only the pose **refiner** inference path
(`PoseRefinePredictor`, `FoundationPose.track_one` helpers, `Utils`).
The scorer, TensorRT, mycpp and bundlesdf extensions are not needed
(`tensorrt` / `bop_toolkit_lib` are mocked by `simuscene/fitter/fdp/fdp_runner.py`).

Weights: refiner run `2023-10-28-18-33-37` (`model_best.pth`, `config.yml`),
loaded from `$FOUNDATIONPOSE_REFINER_DIR` (set automatically to
`$SIMUSCENE_CKPT_ROOT/foundationpose_refiner`).

Only change vs. upstream: `learning/training/predict_pose_refine.py` reads the
weights directory from `FOUNDATIONPOSE_REFINER_DIR`.

License: NVIDIA Source Code License (see LICENSE).
