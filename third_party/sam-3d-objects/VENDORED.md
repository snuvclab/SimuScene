# Vendored: sam-3d-objects (SimuScene fork)

Fork of facebookresearch/sam-3d-objects used by SimuScene (adds e.g. `use_zooming_stage2`,
pointmap/intrinsics conditioning hooks). Original LICENSE retained (see LICENSE).
Removed from the vendored copy: `doc/` media, demo notebooks, local test scripts, caches.

Weights are NOT included. Point `SIMUSCENE_CKPT_ROOT` at a directory containing
`sam-3d-objects/checkpoints/pipeline.yaml` (see repository README).
