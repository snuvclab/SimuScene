"""SAM3D (sam-3d-objects) wrappers used by SimuScene.

Run in conda env `simuscene-sam3d` with:
  export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH   # conda OpenSSL for _ssl
  export HF_HOME=$SIMUSCENE_CKPT_ROOT/hf_cache                # Ruicheng/moge-vitl for SAM3D's depth model
Modules:
  resampler        load_sam3d_model / load_depth_and_pointmap / run_single_inference_and_save; CLI for steps 17/18
  dro_overlay      apply_ss_generator_overlay (DRO LoRA merge into the SS generator)
  decoupled_crop   install_patch / register_decoupled / clear_decoupled
  canonical_render 5-view canonical renders
  vlm_mesh_check   VLM mesh-quality check (any vlm_client backend)
"""
