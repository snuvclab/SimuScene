"""
MuJoCo Physics Simulation — Main Entry Point

No Omniverse/USD dependency required.

Usage (single scene):
    python main.py --data-dir /path/to/scene --physics-mode gravity-alignment

Usage (batch):
    python main.py --batch --parent-dir /path/to/scenes \
        --mesh-subdir "final" --mesh-filename "optimized_mesh.glb" \
        --physics-mode gravity-alignment --pre-adjust-position

Usage (batch with GPU splitting):
    python main.py --batch --parent-dir /path/to/scenes \
        --n-gpu 4 --cur-idx 0
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

# Repo root on sys.path for shared modules (scene_distributor)
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repo root

from sim_config.physics_config import (
    PhysicsConfig,
    create_default_physics_config,
    create_gravity_alignment_physics_config,
)
from sim_config.scene_config import SceneSpec, BatchConfig, MeshLoadingConfig


def parse_args():
    parser = argparse.ArgumentParser(description="MuJoCo Physics Simulation")

    # Mode
    parser.add_argument("--batch", action="store_true", help="Batch processing mode")
    parser.add_argument("--data-dir", type=str, help="Single scene data directory")
    parser.add_argument("--parent-dir", type=str, help="Batch: parent directory")

    # Paths
    parser.add_argument("--output-subdir", type=str, default="physics_output")
    parser.add_argument("--mesh-subdir", type=str, default="meshes/0/sam3d_prefiltered")
    parser.add_argument("--mesh-static-subdir", type=str, default=None)
    parser.add_argument("--mesh-filename", type=str, default="sam3d.glb")
    parser.add_argument("--plane-subdir", type=str, default="planes")
    parser.add_argument("--extra-wall-glb", type=str, default=None,
                        help="Absolute path to an extra static-collision mesh loaded "
                             "alongside the wall_*.glb files (e.g. a pre-baked "
                             "background mesh such as ground_aligned_p3d.glb). Already in P3D "
                             "frame — no vertex transform at load time.")
    parser.add_argument("--wall-subdir", type=str, default=None,
                        help="Subdir for wall meshes (wall_*.glb). Defaults to --plane-subdir.")
    parser.add_argument("--post-filter-json", type=str, default=None)
    parser.add_argument("--transform-filename", type=str, default="optimized_transform.pkl")

    # Physics mode
    parser.add_argument("--physics-mode", type=str, default="default",
                        choices=["default", "gravity-alignment"])
    parser.add_argument("--damping", type=float, default=None)
    parser.add_argument("--dt", type=float, default=None,
                        help="Override physics timestep (seconds). If unset, use mode default.")
    parser.add_argument("--max-time", type=float, default=None)
    parser.add_argument("--no-directional-damping", action="store_true",
                        help="Disable flying_damping, lateral_damping, lateral_velocity_cap (pure naive sim)")

    # Penetration resolution
    parser.add_argument("--pre-adjust-position", action="store_true")
    parser.add_argument("--resolver-mode", type=str, default="legacy",
                        choices=["legacy", "enhanced"],
                        help="Penetration resolver mode. 'legacy'=original (default), "
                             "'enhanced'=support propagation + bbox containment + child-only disabling")
    parser.add_argument("--env-priority-adjustment", action="store_true",
                        help="Opt-in pre-adjustment mode where floor/walls are always resolved before static/object contacts.")

    # Selective physics
    parser.add_argument("--selective-physics", type=str, default="all",
                        choices=["all", "auto", "manual"])
    parser.add_argument("--sim-targets", type=str, default=None,
                        help="JSON file for manual selective physics")
    parser.add_argument("--proximity-threshold", type=float, default=0.05)
    parser.add_argument("--ground-proximity-threshold", type=float, default=0.30)

    # Freeze / rollback
    parser.add_argument("--freeze-on-first-contact", action="store_true")
    parser.add_argument("--rollback-on-first-contact", action="store_true")
    parser.add_argument("--freeze-grace-period", type=float, default=0.0)
    parser.add_argument("--freeze-grace-from-contact", action="store_true",
                        help="Measure freeze grace period from per-object first contact (not sim start)")

    # Validity filter
    parser.add_argument("--filter-excessive-motion", action="store_true")
    parser.add_argument("--rotation-threshold", type=float, default=30.0)

    # Pose recording
    parser.add_argument("--record-poses", action="store_true")
    parser.add_argument("--pose-record-every", type=int, default=10)

    # CoACD / VHACD decomposition
    parser.add_argument("--coacd-threshold", type=float, default=0.05)
    parser.add_argument("--gemini-coacd-threshold", type=float, default=None,
                        help="Threshold for Gemini (adjusted) objects. Defaults to coacd-threshold * 2 for CoACD, or 200000 for VHACD.")
    parser.add_argument("--include-gemini-in-simulation", action="store_true",
                        help="Allow Gemini (adjusted) objects to remain dynamic simulation targets instead of force-static colliders.")
    parser.add_argument("--coacd-precompute-dir", type=str, default=None)
    parser.add_argument("--coacd-require-cache", action="store_true",
                        help="Error if CoACD cache miss (requires precompute_coacd.py to have run first)")
    parser.add_argument("--cache-dir-name", type=str, default="coacd_cache",
                        help="CoACD cache directory name under stage2_input/ (use coacd_cache_mv for meshes_mv)")
    parser.add_argument("--no-gemini-classification", action="store_true",
                        help="Force the Gemini-adjusted set to be empty so every object uses "
                             "the main coacd_threshold. Use it for meshes that have no "
                             "empty-image objects.")

    # VLM physical properties (see the mjcf_builder.py module docstring)
    parser.add_argument("--no-vlm-physics", action="store_true",
                        help="Kill switch: ignore physical_properties.json entirely and use "
                             "config defaults. Soft default is to load JSON if present.")
    parser.add_argument("--require-vlm-physics", action="store_true",
                        help="Hard-fail if any loaded mesh is missing physical_properties.json. "
                             "Used by stage2_input_v3 experiments that must run with VLM physics.")
    parser.add_argument("--no-vlm-friction-priority", action="store_true",
                        help="Disable priority=1 on VLM-friction geoms. With this off, MuJoCo "
                             "pair-contact friction falls back to elementwise-max, which means "
                             "floor/wall friction may dominate. Intended for alignment-phase "
                             "(gravity-alignment) experiments that need mode-consistent contact.")

    # One-by-one mode
    parser.add_argument("--one-by-one", action="store_true",
                        help="Simulate objects one at a time (largest first)")

    # Wall-hang
    parser.add_argument("--no-wall-hang", action="store_true",
                        help="Disable wall-hang constraints even if fixed_on_wall.txt exists")

    # Multi-process
    parser.add_argument("--n-gpu", type=int, default=1)
    parser.add_argument("--cur-idx", type=int, default=0)

    # Misc
    parser.add_argument("--pattern", type=str, default="*")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--quiet", action="store_true")

    return parser.parse_args()


def create_physics_config(args) -> PhysicsConfig:
    """Create physics config from CLI args."""
    if args.physics_mode == "gravity-alignment":
        config = create_gravity_alignment_physics_config()
    else:
        config = create_default_physics_config()

    # Override settings
    if args.damping is not None:
        config.linear_damping = args.damping
        config.angular_damping = args.damping
    if args.dt is not None:
        config.dt = args.dt
    if args.max_time is not None:
        config.max_simulation_time = args.max_time

    if args.no_directional_damping:
        config.flying_damping = 0.0
        config.lateral_damping = 0.0
        config.lateral_velocity_cap = 0.0

    config.rollback_on_first_contact = args.rollback_on_first_contact
    config.freeze_on_first_contact = args.freeze_on_first_contact
    config.freeze_grace_period = args.freeze_grace_period
    config.freeze_grace_from_contact = args.freeze_grace_from_contact

    return config


def main():
    args = parse_args()
    if args.dt is not None and args.dt <= 0:
        raise ValueError("--dt must be > 0")
    verbose = not args.quiet

    physics_config = create_physics_config(args)

    mesh_config = MeshLoadingConfig(
        transform_filename=args.transform_filename,
        coacd_require_cache=args.coacd_require_cache,
    )

    # Common scene kwargs
    scene_kwargs = dict(
        mesh_subdir=args.mesh_subdir,
        mesh_static_subdir=args.mesh_static_subdir,
        mesh_filename=args.mesh_filename,
        plane_subdir=args.plane_subdir,
        wall_subdir=args.wall_subdir,
        post_filter_json=args.post_filter_json,
        output_subdir=args.output_subdir,
        skip_if_exists=args.skip_existing,
        extra_wall_glb_path=Path(args.extra_wall_glb) if args.extra_wall_glb else None,
    )

    # Common process kwargs
    process_kwargs = dict(
        pre_adjust=args.pre_adjust_position,
        resolver_mode=args.resolver_mode,
        env_priority_adjustment=args.env_priority_adjustment,
        selective_physics_mode=args.selective_physics,
        sim_targets_json=Path(args.sim_targets) if args.sim_targets else None,
        filter_excessive_motion=args.filter_excessive_motion,
        rotation_threshold=args.rotation_threshold,
        record_poses=args.record_poses,
        pose_record_every=args.pose_record_every,
        one_by_one=args.one_by_one,
        include_gemini_in_simulation=args.include_gemini_in_simulation,
        no_wall_hang=args.no_wall_hang,
        verbose=verbose,
    )

    if args.batch:
        # Batch mode
        assert args.parent_dir, "--parent-dir required for batch mode"
        parent_dir = Path(args.parent_dir)

        # Use shared scene distributor for discovery + GPU slicing
        from simuscene.common.scene_distributor import get_scene_dirs
        scene_dirs = get_scene_dirs(parent_dir, n_gpu=args.n_gpu, cur_idx=args.cur_idx)

        # Apply any additional filtering (e.g. pattern matching)
        if args.pattern != "*":
            import fnmatch
            scene_dirs = [d for d in scene_dirs if fnmatch.fnmatch(d.name, args.pattern)]

        batch_config = BatchConfig.from_data_dirs(
            scene_dirs,
            **scene_kwargs,
        )
        batch_config.mesh_loading = mesh_config

        # Derive gemini threshold if not explicitly set
        gemini_threshold = args.gemini_coacd_threshold
        if gemini_threshold is None:
            gemini_threshold = args.coacd_threshold * 2  # default heuristic

        print(f"Batch mode: {len(batch_config.scenes)} scenes")
        print(f"Physics mode: {args.physics_mode}")
        print(
            f"Physics config: dt={physics_config.dt:.6f}s, "
            f"max_time={physics_config.max_simulation_time:.2f}s"
        )
        print(
            f"Pose record every: {args.pose_record_every} steps "
            f"(~{physics_config.dt * args.pose_record_every:.4f}s per record)"
        )
        print(f"Decomp threshold: {args.coacd_threshold} (gemini: {gemini_threshold})")

        from batch_runner import run_batch
        results = run_batch(
            batch_config=batch_config,
            physics_config=physics_config,
            coacd_threshold=args.coacd_threshold,
            gemini_coacd_threshold=gemini_threshold,
            cache_dir_name=args.cache_dir_name,
            no_gemini_classification=args.no_gemini_classification,
            use_vlm_physics=not args.no_vlm_physics,
            require_vlm_physics=args.require_vlm_physics,
            vlm_friction_priority=not args.no_vlm_friction_priority,
            **process_kwargs,
        )

        # Summary
        n_success = sum(1 for r in results.values() if r.success)
        n_settled = sum(1 for r in results.values() if r.settled)
        n_expected = len(batch_config.scenes)
        n_failed = n_expected - len(results)
        print(f"\nBatch complete: {n_success}/{len(results)} success, {n_settled} settled")
        if n_failed > 0:
            print(f"  ERROR: {n_failed}/{n_expected} scene(s) failed to process")
            sys.exit(1)

    else:
        # Single scene mode
        assert args.data_dir, "--data-dir required for single scene mode"
        data_dir = Path(args.data_dir)

        spec = SceneSpec(
            scene_id=data_dir.name,
            data_dir=data_dir,
            **scene_kwargs,
        )

        from sim_data.scene_loader import SceneLoader
        from batch_runner import process_scene
        from output.output_writer import OutputWriter

        gemini_threshold = args.gemini_coacd_threshold
        if gemini_threshold is None:
            gemini_threshold = args.coacd_threshold * 2

        loader = SceneLoader(
            mesh_config=mesh_config,
            coacd_threshold=args.coacd_threshold,
            gemini_coacd_threshold=gemini_threshold,
            coacd_precompute_dir=Path(args.coacd_precompute_dir) if args.coacd_precompute_dir else None,
            verbose=verbose,
            cache_dir_name=args.cache_dir_name,
            no_gemini_classification=args.no_gemini_classification,
            use_vlm_physics=not args.no_vlm_physics,
            require_vlm_physics=args.require_vlm_physics,
        )

        scene_data = loader.load_scene(spec)
        print(
            f"Physics config: mode={args.physics_mode}, dt={physics_config.dt:.6f}s, "
            f"max_time={physics_config.max_simulation_time:.2f}s, "
            f"pose_every={args.pose_record_every}"
        )
        process_kwargs.setdefault("vlm_friction_priority", not args.no_vlm_friction_priority)
        result = process_scene(scene_data, physics_config, **process_kwargs)

        # Save
        writer = OutputWriter(scene_data.output_dir)
        writer.save_result(result, spec.scene_id)

        print(f"\nDone: {'settled' if result.settled else 'timeout'}, "
              f"valid={result.is_valid}")


if __name__ == "__main__":
    main()
