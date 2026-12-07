"""MuJoCo Sequential Simulation — object-by-object placement with inline stretch.

Simulates the scene object by object (instead of all at once) and applies the
penetration-resolve + stretch logic inline after each placement.

Usage (batch):
    python main.py --batch \\
        --parent-dir /path/to/scenes \\
        --input-exp-subdir  stage2_input_v2/post_mesh_fitting/<stem>_fdp_only \\
        --output-exp-subdir stage2_input_v2/post_mesh_fitting/<stem>_fdp_seq \\
        --mesh-subdir final \\
        --mesh-filename optimized_mesh.glb \\
        --plane-subdir   stage2_input_v2/post_mesh_fitting/<stem>_fdp_only/planes \\
        --mask-source-subdir stage2_input_v2/meshes \\
        --n-gpu 4 --cur-idx 0 \\
        --pose-record-every 5 \\
        --coacd-require-cache --coacd-threshold 0.10 --gemini-coacd-threshold 0.05 \\
        --cache-dir-name coacd_cache \\
        --freeze-grace-period 3.0 --freeze-grace-from-contact \\
        --rotation-threshold 45 --stretch-rotation-accept-threshold 30 \\
        --lateral-displacement-threshold 0.3 --gravity-alignment-for-scale 0.5

Adding ``--disable-stretch`` runs the sequential loop without the stretch
step (no ``physics_initialization.json``, no ``final/`` overwrites).
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path
from typing import Optional

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))
# Repo root on sys.path for shared modules (scene_distributor)
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repo root

from sim_config.physics_config import (
    PhysicsConfig,
    create_default_physics_config,
    create_gravity_alignment_physics_config,
)
from sim_config.scene_config import SceneSpec, MeshLoadingConfig


def parse_args():
    parser = argparse.ArgumentParser(description="MuJoCo Sequential Sim + Stretch")

    # Mode
    parser.add_argument("--batch", action="store_true", help="Batch processing mode")
    parser.add_argument("--data-dir", type=str, help="Single scene data directory")
    parser.add_argument("--parent-dir", type=str, help="Batch: parent directory")

    # --- Sequential-specific paths (all relative to scene_dir) ---
    parser.add_argument(
        "--input-exp-subdir", type=str, required=True,
        help="Relative to scene_dir: where source meshes live (e.g. "
             "stage2_input_v2/post_mesh_fitting/<exp>_fdp_only)",
    )
    parser.add_argument(
        "--output-exp-subdir", type=str, required=True,
        help="Relative to scene_dir: where stretched meshes + init.json + sim outputs go.",
    )
    parser.add_argument(
        "--mesh-subdir", type=str, default="final",
        help="Subdir under --input-exp-subdir holding {obj_id}/optimized_mesh.glb.",
    )
    parser.add_argument(
        "--mesh-filename", type=str, default="optimized_mesh.glb",
    )
    parser.add_argument(
        "--output-subdir", type=str, default="physics_output",
        help="Subdir under --output-exp-subdir for sim output files.",
    )
    parser.add_argument(
        "--mask-source-subdir", type=str, default=None,
        help="Relative to scene_dir: directory with {obj_id}/raw_mask.jpg. "
             "Used by --order-strategy mask_lift. If omitted, falls back to bbox_bottom.",
    )

    # Plane / walls (paths are relative to scene_dir).
    parser.add_argument("--plane-subdir", type=str, required=True)
    parser.add_argument("--wall-subdir", type=str, default=None)
    parser.add_argument("--extra-wall-glb", type=str, default=None)
    parser.add_argument("--transform-filename", type=str, default="optimized_transform.pkl")

    # --- Physics config ---
    parser.add_argument("--physics-mode", type=str, default="gravity-alignment",
                        choices=["default", "gravity-alignment"])
    parser.add_argument("--damping", type=float, default=None)
    parser.add_argument("--dt", type=float, default=None)
    parser.add_argument("--max-time", type=float, default=None)

    # --- Penetration / freeze / sim options ---
    parser.add_argument("--resolver-mode", type=str, default="enhanced",
                        choices=["legacy", "enhanced"])
    parser.add_argument("--disable-penetration-resolve", action="store_true",
                        help="Ablation-only: skip per-object penetration resolving. "
                             "Defaults off to preserve existing pipeline behavior.")
    parser.add_argument("--env-priority-adjustment", action="store_true")
    parser.add_argument("--freeze-grace-period", type=float, default=3.0)
    parser.add_argument("--freeze-grace-from-contact", action="store_true", default=True)
    parser.add_argument("--no-freeze-grace-from-contact", dest="freeze_grace_from_contact",
                        action="store_false")
    parser.add_argument("--rotation-threshold", type=float, default=45.0,
                        help="Validity-filter rotation threshold (and stretch reject threshold).")

    # --- Stretch options (integrated) ---
    parser.add_argument("--disable-stretch", action="store_true",
                        help="Skip the stretch step. Outputs mirror current mujoco main.py contract.")
    parser.add_argument("--freeze-after-penetration", action="store_true",
                        help="Ablation-only: after the first penetration resolve, "
                             "materialize and freeze the object immediately. This "
                             "skips sim-1 and stretch, so downstream sequential "
                             "objects see the post-penetration pose as static.")
    parser.add_argument("--save-stage-finals", action="store_true",
                        help="Ablation-only: write sibling exp dirs with downstream-readable "
                             "final/ snapshots for presim, postsim1, stretch, and postsim2.")
    parser.add_argument("--order-strategy", type=str, default="bbox_bottom",
                        choices=["mask_lift", "bbox_bottom"],
                        help="bbox_bottom (default, reliable): sort dynamic meshes by "
                             "min(bbox @ up_dir). mask_lift: "
                             "sort by lifted mask-PCD lowest point — noisy due to mask-boundary "
                             "leakage and partial occlusions.")
    parser.add_argument("--mask-lift-depth-percentile-clip", type=float, default=10.0,
                        help="Drop bottom/top N%% of depth values within each mask before "
                             "lifting. Guards against mask-boundary leakage. 0.0 disables.")
    parser.add_argument("--prepend-wall-touching", dest="prepend_wall_touching",
                        action="store_true", default=True,
                        help="Prepend objects that touch any wall (pre-flight MuJoCo contact "
                             "check) to the ordering, sorted far-first by input-camera Z. "
                             "Orthogonal to --order-strategy. Default: ON.")
    parser.add_argument("--no-prepend-wall-touching", dest="prepend_wall_touching",
                        action="store_false",
                        help="Disable wall-touching pre-prepending; use --order-strategy alone.")
    parser.add_argument("--wall-touching-margin", type=float, default=0.01,
                        help="MJCF contact margin (m) used for wall-touching detection. "
                             "Default 0.01 (matches enhanced resolver).")
    parser.add_argument("--stretch-rotation-accept-threshold", type=float, default=30.0,
                        help="<= angle: accept R_sim directly without SLERP.")
    parser.add_argument("--lateral-displacement-threshold", type=float, default=0.3)
    parser.add_argument("--gravity-alignment-for-scale", type=float, default=0.5)
    parser.add_argument("--min-stretch-displacement", type=float, default=0.005)
    parser.add_argument("--contact-rotation-reject-threshold", type=float, default=45.0,
                        help="Abort a sim stint when SO(3) rotation from the "
                             "stint start exceeds this angle, then roll back "
                             "to the latest contact snapshot. Default 45.")
    parser.add_argument("--contact-velocity-reset-grace", type=float, default=0.1,
                        help="Seconds after a contact during which object "
                             "velocity is zeroed each sim step. Default 0.1.")
    parser.add_argument("--contact-snapshot-interval", type=float, default=0.0,
                        help="Minimum seconds between saved contact snapshots "
                             "per object. Default 0 records every contact step.")
    parser.add_argument("--no-rollback-to-contact-on-reject",
                        dest="rollback_to_contact_on_reject",
                        action="store_false", default=True,
                        help="Disable direct rotation/timeout rollback to the "
                             "latest contact snapshot.")

    # --- Inline SAM3D resampling after sim-1 stretch decision ---
    parser.add_argument("--resample-integration", action="store_true",
                        help="Replace stretch materialization with inline SAM3D "
                             "resampling for stretch-candidate objects.")
    parser.add_argument("--resample-mode", choices=["dro"], default="dro",
                        help="Inline resampling backend (contact-augmented SV SAM3D + DRO overlay).")
    parser.add_argument("--resample-sam3d-env", type=str, default="simuscene-sam3d",
                        help="Conda env used by the long-lived SAM3D worker.")
    parser.add_argument("--resample-seed", type=int, default=42)
    parser.add_argument("--resample-hint-radius", type=int, default=8)
    parser.add_argument("--resample-height-pct", type=float, default=0.5)
    parser.add_argument("--resample-min-stretch-ratio", type=float, default=0.15,
                        help="Minimum relative scale stretch required before "
                             "inline resampling. Default 0.15 keeps the "
                             "historical 15%% stretch threshold.")
    parser.add_argument("--no-resample-oobb-align", dest="resample_oobb_align",
                        action="store_false", default=True,
                        help="Disable translation-only OOBB alignment between "
                             "the SAM3D resampled mesh and the pre-resample "
                             "stretched mesh. Default ON.")
    parser.add_argument("--resample-ss-generator-overlay-ckpt", type=str,
                        default=None,
                        help="DRO/LoRA SS generator checkpoint overlaid onto "
                             "the SAM3D worker model (e.g. $SIMUSCENE_CKPT_ROOT/dro/"
                             "simuscene_dro_lora_ckpt1500.pt). Empty/None disables.")
    parser.add_argument("--resample-debug-dumps", action="store_true",
                        help="Write per-object mask debug PNGs for resampled objects.")
    parser.add_argument("--no-resample-simplify-mesh", dest="resample_simplify_mesh",
                        action="store_false", default=True,
                        help="Disable texture-aware pymeshlab simplification on "
                             "inline SAM3D results.")
    # --- Pose recording (concatenated timeline) ---
    parser.add_argument("--record-poses", action="store_true", default=True)
    parser.add_argument("--no-record-poses", dest="record_poses", action="store_false")
    parser.add_argument("--pose-record-every", type=int, default=5)

    # --- Gemini / CoACD ---
    parser.add_argument("--coacd-threshold", type=float, default=0.05)
    parser.add_argument("--gemini-coacd-threshold", type=float, default=None)
    parser.add_argument("--include-gemini-in-simulation", action="store_true")
    parser.add_argument("--coacd-precompute-dir", type=str, default=None)
    parser.add_argument("--coacd-require-cache", action="store_true")
    parser.add_argument("--cache-dir-name", type=str, default="coacd_cache")
    parser.add_argument("--no-gemini-classification", action="store_true")
    parser.add_argument("--no-wall-hang", action="store_true",
                        help="Ablation-only: ignore fixed_on_wall.txt during sequential generation. "
                             "Defaults off to preserve existing behavior.")

    # --- VLM physical properties (see mjcf_builder module docstring) ---
    parser.add_argument("--no-vlm-physics", action="store_true",
                        help="Kill switch: ignore physical_properties.json and use config defaults.")
    parser.add_argument("--require-vlm-physics", action="store_true",
                        help="Hard-fail if any loaded mesh is missing physical_properties.json.")
    parser.add_argument("--no-vlm-friction-priority", action="store_true",
                        help="Disable priority=1 on VLM-friction geoms (pair-max fallback).")

    # --- Multi-process ---
    parser.add_argument("--n-gpu", type=int, default=1)
    parser.add_argument("--cur-idx", type=int, default=0)
    parser.add_argument("--pattern", type=str, default="*")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--quiet", action="store_true")

    return parser.parse_args()


def create_physics_config(args) -> PhysicsConfig:
    if args.physics_mode == "gravity-alignment":
        config = create_gravity_alignment_physics_config()
    else:
        config = create_default_physics_config()

    if args.damping is not None:
        config.linear_damping = args.damping
        config.angular_damping = args.damping
    if args.dt is not None:
        if args.dt <= 0:
            raise ValueError("--dt must be > 0")
        config.dt = args.dt
    if args.max_time is not None:
        config.max_simulation_time = args.max_time

    # Sequential always uses freeze-on-first-contact with the configured grace.
    config.freeze_on_first_contact = True
    config.rollback_on_first_contact = False
    config.freeze_grace_period = args.freeze_grace_period
    config.freeze_grace_from_contact = args.freeze_grace_from_contact
    config.rollback_to_contact_on_reject = args.rollback_to_contact_on_reject
    config.contact_rotation_reject_deg = args.contact_rotation_reject_threshold
    config.contact_velocity_reset_grace = args.contact_velocity_reset_grace
    config.contact_snapshot_interval = args.contact_snapshot_interval
    return config


def _build_scene_spec(
    scene_dir: Path,
    args,
    input_exp_subdir: str,
    output_exp_subdir: str,
) -> SceneSpec:
    """Construct a SceneSpec whose mesh_subdir / output_subdir are resolved
    relative to the scene root, using the sequential's input/output exp dirs."""
    full_mesh_subdir = str(Path(input_exp_subdir) / args.mesh_subdir)
    full_output_subdir = str(Path(output_exp_subdir) / args.output_subdir)
    return SceneSpec(
        scene_id=scene_dir.name,
        data_dir=scene_dir,
        mesh_subdir=full_mesh_subdir,
        mesh_filename=args.mesh_filename,
        plane_subdir=args.plane_subdir,
        wall_subdir=args.wall_subdir,
        output_subdir=full_output_subdir,
        skip_if_exists=args.skip_existing,
        extra_wall_glb_path=Path(args.extra_wall_glb) if args.extra_wall_glb else None,
    )


def _process_one_scene(
    scene_dir: Path,
    args,
    physics_config: PhysicsConfig,
    mesh_config: MeshLoadingConfig,
    verbose: bool,
) -> dict:
    from sim_data.scene_loader import SceneLoader
    from sequential.runner import SequentialRunner, SequentialOptions
    from sequential.stretcher import StretchConfig

    spec = _build_scene_spec(scene_dir, args, args.input_exp_subdir, args.output_exp_subdir)
    output_exp_dir = scene_dir / args.output_exp_subdir

    gemini_thr = args.gemini_coacd_threshold
    if gemini_thr is None:
        gemini_thr = args.coacd_threshold * 2

    loader = SceneLoader(
        mesh_config=mesh_config,
        coacd_threshold=args.coacd_threshold,
        gemini_coacd_threshold=gemini_thr,
        coacd_precompute_dir=Path(args.coacd_precompute_dir) if args.coacd_precompute_dir else None,
        verbose=verbose,
        cache_dir_name=args.cache_dir_name,
        no_gemini_classification=args.no_gemini_classification,
        use_vlm_physics=not args.no_vlm_physics,
        require_vlm_physics=args.require_vlm_physics,
    )
    try:
        scene_data = loader.load_scene(spec)
    except Exception:
        loader.cleanup()
        raise

    mesh_loader = loader._get_mesh_loader()
    mask_source_dir = scene_dir / args.mask_source_subdir if args.mask_source_subdir else None

    resample_cfg = None
    if args.resample_integration:
        from sequential.resample_integration import ResampleIntegrationConfig

        resample_cfg = ResampleIntegrationConfig(
            enabled=True,
            mode=args.resample_mode,
            sam3d_env=args.resample_sam3d_env,
            seed=args.resample_seed,
            hint_radius=args.resample_hint_radius,
            height_pct=args.resample_height_pct,
            min_stretch_ratio=args.resample_min_stretch_ratio,
            align_oobb_translation=args.resample_oobb_align,
            simplify_mesh=args.resample_simplify_mesh,
            ss_generator_overlay_ckpt=args.resample_ss_generator_overlay_ckpt or None,
            debug_dumps=args.resample_debug_dumps,
        )

    options = SequentialOptions(
        disable_stretch=args.disable_stretch,
        order_strategy=args.order_strategy,
        mask_source_dir=mask_source_dir,
        mask_lift_depth_percentile_clip=args.mask_lift_depth_percentile_clip,
        prepend_wall_touching=args.prepend_wall_touching,
        wall_touching_margin=args.wall_touching_margin,
        resolver_mode=args.resolver_mode,
        disable_penetration_resolve=args.disable_penetration_resolve,
        env_priority_adjustment=args.env_priority_adjustment,
        rotation_threshold=args.rotation_threshold,
        record_poses=args.record_poses,
        pose_record_every=args.pose_record_every,
        include_gemini_in_simulation=args.include_gemini_in_simulation,
        coacd_threshold=args.coacd_threshold,
        gemini_coacd_threshold=gemini_thr,
        cache_dir_name=args.cache_dir_name,
        coacd_precompute_dir=Path(args.coacd_precompute_dir) if args.coacd_precompute_dir else None,
        coacd_require_cache=args.coacd_require_cache,
        view_aligned_config=None,
        no_wall_hang=args.no_wall_hang,
        save_stage_finals=args.save_stage_finals,
        freeze_after_penetration=args.freeze_after_penetration,
        plane_subdir=args.plane_subdir,
        resample_config=resample_cfg,
    )
    stretch_cfg = StretchConfig(
        rotation_accept_deg=args.stretch_rotation_accept_threshold,
        rotation_reject_deg=args.rotation_threshold,
        lateral_displacement_threshold=args.lateral_displacement_threshold,
        gravity_alignment_for_scale=args.gravity_alignment_for_scale,
        min_displacement=args.min_stretch_displacement,
    )

    runner = SequentialRunner(
        physics_config=physics_config,
        stretch_config=stretch_cfg,
        options=options,
        verbose=verbose,
        vlm_friction_priority=not args.no_vlm_friction_priority,
    )

    result = runner.process_scene(
        scene_data=scene_data,
        mesh_loader=mesh_loader,
        output_exp_dir=output_exp_dir,
        output_sim_subdir=args.output_subdir,
    )
    loader.cleanup()
    return result


def main():
    args = parse_args()
    verbose = not args.quiet

    physics_config = create_physics_config(args)
    mesh_config = MeshLoadingConfig(
        transform_filename=args.transform_filename,
        coacd_require_cache=args.coacd_require_cache,
    )

    if args.batch:
        assert args.parent_dir, "--parent-dir required for batch mode"
        parent_dir = Path(args.parent_dir)
        from simuscene.common.scene_distributor import get_scene_dirs
        scene_dirs = get_scene_dirs(parent_dir, n_gpu=args.n_gpu, cur_idx=args.cur_idx)
        if args.pattern != "*":
            import fnmatch
            scene_dirs = [d for d in scene_dirs if fnmatch.fnmatch(d.name, args.pattern)]

        print(f"Sequential MuJoCo: {len(scene_dirs)} scene(s) on GPU {args.cur_idx}/{args.n_gpu}")
        print(f"  input_exp_subdir:  {args.input_exp_subdir}")
        print(f"  output_exp_subdir: {args.output_exp_subdir}")
        print(f"  disable_stretch:   {args.disable_stretch}")
        print(f"  disable_pen_res:   {args.disable_penetration_resolve}")
        print(f"  freeze_after_pen:  {args.freeze_after_penetration}")
        print(f"  save_stage_finals: {args.save_stage_finals}")
        print(f"  order_strategy:    {args.order_strategy}")
        print(f"  contact_reject:    {args.rollback_to_contact_on_reject} "
              f"(rot>{args.contact_rotation_reject_threshold}°, "
              f"vel_grace={args.contact_velocity_reset_grace}s)")
        print(f"  resample_inline:   {args.resample_integration}")
        if args.resample_integration:
            print(f"  resample_mode:     {args.resample_mode}")
            print(f"  resample_oobb_align: {args.resample_oobb_align}")

        summary = {"ok": 0, "failed": 0, "results": []}
        for i, scene_dir in enumerate(scene_dirs):
            print(f"\n{'=' * 60}\nScene {i + 1}/{len(scene_dirs)}: {scene_dir.name}\n{'=' * 60}")
            try:
                r = _process_one_scene(scene_dir, args, physics_config, mesh_config, verbose)
                summary["ok"] += 1
                summary["results"].append(r)
            except Exception as e:
                print(f"  ERROR: {e}")
                traceback.print_exc()
                summary["failed"] += 1
        print(f"\nBatch complete: {summary['ok']} ok, {summary['failed']} failed")
        if summary["failed"] > 0:
            sys.exit(1)
    else:
        assert args.data_dir, "--data-dir required for single scene mode"
        scene_dir = Path(args.data_dir)
        _process_one_scene(scene_dir, args, physics_config, mesh_config, verbose)


if __name__ == "__main__":
    main()
