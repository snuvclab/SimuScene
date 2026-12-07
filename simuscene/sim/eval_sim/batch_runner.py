"""
Batch runner — orchestrates the simulation pipeline for single/multiple scenes.

Pipeline:
  1. Load scene (meshes + plane + filters)
  2. Penetration resolution (geometry-based)
  3. Proximity filtering (selective physics)
  4. Physics simulation (MuJoCo)
  5. Validity filtering (optional)
  6. Output results
"""

from pathlib import Path
from typing import Dict, List, Optional, Set
import traceback
import numpy as np

from sim_config.physics_config import PhysicsConfig
from sim_config.scene_config import SceneSpec, PlaneParams, MeshLoadingConfig, BatchConfig
from sim_data.scene_loader import SceneLoader, SceneData
from sim_data.mesh_loader import LoadedMesh
from core.penetration_resolver import PenetrationResolver
from core.proximity_filter import ProximityFilter
from core.simulator import PhysicsSimulator, SimulationResult
from core.validity_filter import ValidityFilter
from core.pose_recorder import PoseRecorder
from core.wall_hang_utils import compute_wall_hang_constraints, save_wall_hang_debug
from output.output_writer import OutputWriter


def process_scene(
    scene_data: SceneData,
    physics_config: PhysicsConfig,
    pre_adjust: bool = True,
    resolver_mode: str = "legacy",
    env_priority_adjustment: bool = False,
    selective_physics_mode: str = "auto",
    sim_targets_json: Optional[Path] = None,
    filter_excessive_motion: bool = False,
    rotation_threshold: float = 30.0,
    record_poses: bool = False,
    pose_record_every: int = 10,
    one_by_one: bool = False,
    include_gemini_in_simulation: bool = False,
    no_wall_hang: bool = False,
    verbose: bool = True,
    debug_video: bool = False,
    video_fps: int = 30,
    video_resolution: tuple = (1280, 720),
    camera_intrinsics: Optional[np.ndarray] = None,
    camera_image_size: Optional[tuple] = None,
    vlm_friction_priority: bool = True,
) -> SimulationResult:
    """
    Process a single scene through the full pipeline.

    Args:
        scene_data: Loaded scene data
        physics_config: MuJoCo physics configuration
        pre_adjust: If True, resolve initial penetrations
        selective_physics_mode: 'all', 'auto', or 'manual'
        sim_targets_json: Path to JSON for manual mode
        filter_excessive_motion: Apply validity filter
        rotation_threshold: Max rotation for validity
        record_poses: Record intermediate poses
        pose_record_every: Record every N steps
        one_by_one: Simulate objects one at a time
        verbose: Print progress
        debug_video: If True, render simulation to mp4
        video_fps: Video framerate
        video_resolution: (width, height) for video

    Returns:
        SimulationResult
    """
    meshes = scene_data.meshes
    plane = scene_data.plane
    static_meshes = scene_data.static_meshes
    wall_meshes = scene_data.wall_meshes if hasattr(scene_data, 'wall_meshes') else []
    wall_collision_part_paths = getattr(scene_data, 'wall_collision_part_paths', [])
    gemini_force_static_names = None if include_gemini_in_simulation else (scene_data.gemini_mesh_names or None)

    # Wall-hang: compute connect constraints
    wall_hang_specs = getattr(scene_data, 'wall_hang_specs', []) if not no_wall_hang else []
    wall_hang_constraints = []
    wall_hung_names = set()
    if wall_hang_specs and wall_meshes:
        wall_hang_constraints = compute_wall_hang_constraints(
            specs=wall_hang_specs,
            meshes=meshes,
            wall_meshes=wall_meshes,
            gravity_direction=plane.gravity_direction,
            verbose=verbose,
        )
        wall_hung_names = {c.mesh_name for c in wall_hang_constraints}
        # Save debug info for visualization
        save_wall_hang_debug(wall_hang_constraints, scene_data.output_dir, scene_data.scene_id)

    def log(msg):
        if verbose:
            print(msg)

    if include_gemini_in_simulation and scene_data.gemini_mesh_names:
        log(f"  Gemini simulation enabled: keeping {len(scene_data.gemini_mesh_names)} Gemini object(s) dynamic")

    # ─── Stage 1: Penetration Resolution ───
    adjustment_results = None
    adjustment_order = None
    initial_positions = None
    resolution_diagnostic = None

    if pre_adjust:
        log("\n=== Stage 1: Penetration Resolution ===")
        resolver = PenetrationResolver(verbose=verbose, resolver_mode=resolver_mode)
        adjustment_results, adjustment_order, resolution_diagnostic = resolver.resolve(
            meshes, plane, physics_config, static_meshes,
            force_static_names=gemini_force_static_names,
            wall_meshes=wall_meshes,
            wall_collision_part_paths=wall_collision_part_paths,
            env_priority_adjustment=env_priority_adjustment,
        )

        # Apply adjusted positions; exclude objects with unresolved penetrations
        initial_positions = {}
        physics_disabled_names = set()
        for name, adj in adjustment_results.items():
            if adj.was_adjusted:
                initial_positions[name] = adj.adjusted_position.copy()
            if adj.physics_disabled:
                physics_disabled_names.add(name)
                log(f"  ⚠️  {name}: excluded from simulation (physics_disabled)")

        # === Propagate pen-resolver delta to in-memory l2c ONLY ===
        # Intent: pen-resolver delta must reach physics_initialization.json
        # (so iter00 starts from the pen-adjusted pose) without mutating the
        # source final/ on disk. The source exp (e.g. fdp_only) must stay at
        # the raw fitter output so:
        #   - eval sees what the fitter actually produced
        #   - re-running the same exp is idempotent at the file level
        #   - {src}_postsim/final/ (written by materialize_postsim_final.py)
        #     is the only place that reflects pen+physics motion
        #
        # The update to mesh.l2c_initial here is load-bearing: simulator's
        # _compute_canonical_transforms uses it as the base for
        # compose_l2c_after_physics, so physics_output/{scene}_transforms.npy
        # must reflect the pen-adjusted starting pose. Since l2c_initial in
        # physics_regularize_filter.py is reloaded from disk (pre-pen), the
        # displacement it computes = (pen_delta + physics_delta), which is
        # exactly what target_translation = T1 + displacement needs.
        for _mesh in meshes:
            _adj = adjustment_results.get(_mesh.name)
            if _adj is None or not getattr(_adj, "was_adjusted", False):
                continue
            _delta = np.asarray(_adj.adjusted_position, dtype=np.float64) - \
                     np.asarray(_adj.original_position, dtype=np.float64)
            if float(np.linalg.norm(_delta)) < 1e-9:
                continue
            if _mesh.l2c_initial is not None:
                _T = np.eye(4, dtype=np.float64)
                _T[:3, 3] = _delta
                _mesh.l2c_initial = _T @ _mesh.l2c_initial
            log(f"  ✓ {_mesh.name}: pen-resolver delta={_delta} (in-memory only)")
    else:
        log("\n=== Stage 1: Penetration Resolution (SKIPPED) ===")

    # ─── Stage 2: Proximity Filtering ───
    log(f"\n=== Stage 2: Proximity Filtering (mode={selective_physics_mode}) ===")

    prox_filter = ProximityFilter(
        mode=selective_physics_mode,
        sim_targets_json=sim_targets_json,
        verbose=verbose,
    )

    proximity_result = prox_filter.filter(
        meshes=meshes,
        adjustment_results=adjustment_results,
        plane_normal=plane.normal,
        plane_point=plane.point,
        static_meshes=static_meshes,
        force_static_names=gemini_force_static_names,
    )

    dynamic_names = proximity_result.simulation_targets
    excluded_names = proximity_result.excluded_float_objects

    # Exclude objects with unresolved penetrations from simulation
    if pre_adjust and physics_disabled_names:
        dynamic_names = dynamic_names - physics_disabled_names
        excluded_names = excluded_names | physics_disabled_names
        log(f"  Excluded {len(physics_disabled_names)} physics-disabled objects: {physics_disabled_names}")

    # Force wall-hung objects into dynamic (override proximity filter / exclusion)
    if wall_hung_names:
        dynamic_names = dynamic_names | wall_hung_names
        excluded_names = excluded_names - wall_hung_names

    # ─── Stage 3: Physics Simulation ───
    if one_by_one:
        result = _process_one_by_one(
            meshes, plane, physics_config, dynamic_names, excluded_names,
            static_meshes, initial_positions, record_poses, pose_record_every, verbose,
            wall_meshes=wall_meshes,
            wall_collision_part_paths=wall_collision_part_paths,
            wall_hang_constraints=wall_hang_constraints,
        )
    else:
        log("\n=== Stage 3: Physics Simulation ===")
        simulator = PhysicsSimulator(physics_config, verbose=verbose, vlm_friction_priority=vlm_friction_priority)
        simulator.initialize(
            meshes=meshes,
            plane=plane,
            dynamic_names=dynamic_names,
            excluded_names=excluded_names,
            static_meshes=static_meshes,
            initial_positions=initial_positions,
            wall_meshes=wall_meshes,
            wall_collision_part_paths=wall_collision_part_paths,
            wall_hang_constraints=wall_hang_constraints or None,
        )

        recorder = None
        render_cb = None
        if record_poses:
            recorder = PoseRecorder(record_every=pose_record_every)
            render_cb = recorder.record

        # Video recorder
        vid_recorder = None
        if debug_video:
            try:
                from core.video_recorder import VideoRecorder
                w, h = video_resolution
                vid_recorder = VideoRecorder(
                    simulator.model, width=w, height=h, fps=video_fps,
                )
                if camera_intrinsics is not None and camera_image_size is not None:
                    vid_recorder.setup_camera_from_intrinsics(
                        simulator.data, camera_intrinsics,
                        camera_image_size[0], camera_image_size[1],
                        meshes=meshes,
                    )
                else:
                    vid_recorder.setup_camera_from_scene(simulator.data)
                # Capture initial frame
                vid_recorder.capture_frame(simulator.data)
            except Exception as e:
                log(f"  Warning: Video recorder init failed ({e}), continuing without video")
                vid_recorder = None

        # Compute video_every: target ~video_fps real-time playback
        video_every = max(1, int(1.0 / (physics_config.dt * video_fps)))

        result = simulator.run(
            render_callback=render_cb,
            record_every=pose_record_every,
            video_recorder=vid_recorder,
            video_every=video_every,
        )

        if recorder and recorder.num_frames > 0:
            poses_path = scene_data.output_dir / f"{scene_data.scene_id}_sim_poses.npz"
            recorder.save(poses_path, dt=physics_config.dt)

        if vid_recorder:
            video_path = scene_data.output_dir / f"{scene_data.scene_id}_mujoco_sim.mp4"
            vid_recorder.save(video_path)
            vid_recorder.close()

    # Attach metadata
    result.pre_adjustment_results = adjustment_results
    result.adjustment_order = adjustment_order
    result.proximity_result = proximity_result
    result.resolution_diagnostic = resolution_diagnostic

    # ─── Stage 4: Validity Filtering ───
    log(f"\n=== Stage 4: Validity Filter (apply={filter_excessive_motion}) ===")

    validity_filter = ValidityFilter(
        rotation_threshold_deg=rotation_threshold,
        apply_filter=filter_excessive_motion,
        verbose=verbose,
    )

    # Need initial poses for comparison (exclude wall-hung — they swing by design)
    initial_poses = {}
    for mesh in meshes:
        if mesh.name in dynamic_names and mesh.name not in wall_hung_names:
            from core.simulator import ObjectPose
            pos = initial_positions.get(mesh.name, mesh.initial_position.copy()) if initial_positions else mesh.initial_position.copy()
            rot = mesh.initial_rotation.copy()
            initial_poses[mesh.name] = ObjectPose(position=pos, rotation=rot)

    validity_result, final_poses = validity_filter.filter(
        meshes=meshes,
        initial_poses=initial_poses,
        final_poses=result.final_poses,
        adjusted_initial_poses=adjustment_results,
        transforms=result.transforms,
    )
    result.validity_filter_result = validity_result
    result.final_poses = final_poses

    return result


def _process_one_by_one(
    meshes, plane, physics_config, dynamic_names, excluded_names,
    static_meshes, initial_positions, record_poses, pose_record_every, verbose,
    wall_meshes=None,
    wall_collision_part_paths=None,
    wall_hang_constraints=None,
) -> SimulationResult:
    """
    Simulate objects one at a time (largest to smallest).
    Each settled object becomes a static collider for the next.
    """
    if verbose:
        print("\n=== Stage 3: Physics Simulation (One-by-One) ===")

    # Sort by bounding box volume (largest first)
    dynamic_meshes = [m for m in meshes if m.name in dynamic_names]
    dynamic_meshes.sort(key=lambda m: np.prod(m.bounding_box_size), reverse=True)

    settled_meshes = list(static_meshes)  # Start with static meshes
    all_final_poses = {}
    all_transforms = {}
    all_contacts = {}

    from core.simulator import PhysicsSimulator, ObjectPose
    from core.com_tracker import CoMTracker, CoMTrackingResult

    for i, mesh in enumerate(dynamic_meshes):
        if verbose:
            print(f"\n  --- Object {i+1}/{len(dynamic_meshes)}: {mesh.name} ---")

        # Build scene: current object dynamic, all settled objects static
        if initial_positions and mesh.name in initial_positions:
            mesh.initial_position = initial_positions[mesh.name].copy()

        # Filter wall-hang constraints for this specific object
        obj_whc = [c for c in (wall_hang_constraints or []) if c.mesh_name == mesh.name] or None

        simulator = PhysicsSimulator(physics_config, verbose=verbose, vlm_friction_priority=vlm_friction_priority)
        simulator.initialize(
            meshes=[mesh],
            plane=plane,
            dynamic_names={mesh.name},
            static_meshes=settled_meshes,
            initial_positions=initial_positions,
            wall_meshes=wall_meshes,
            wall_collision_part_paths=wall_collision_part_paths,
            wall_hang_constraints=obj_whc,
        )

        result = simulator.run()

        # Store results
        all_final_poses.update(result.final_poses)
        all_transforms.update(result.transforms)
        all_contacts.update(result.contacts)

        # This mesh becomes static for next iteration
        # Update its initial_position to settled position
        if mesh.name in result.final_poses:
            mesh.initial_position = result.final_poses[mesh.name].position.copy()
            mesh.initial_rotation = result.final_poses[mesh.name].rotation.copy()
        settled_meshes.append(mesh)

    # Build combined result
    com_result = CoMTrackingResult(
        trajectories={}, deltas={}, failures=[],
        is_valid=True, max_delta=0.0, max_displacement=0.0,
    )

    return SimulationResult(
        success=True,
        settled=True,
        is_valid=True,
        simulation_time=0.0,
        num_steps=0,
        error_message=None,
        transforms=all_transforms,
        final_poses=all_final_poses,
        contacts=all_contacts,
        com_tracking=com_result,
    )


def run_batch(
    batch_config: BatchConfig,
    physics_config: PhysicsConfig,
    coacd_threshold: float = 0.05,
    gemini_coacd_threshold: float = None,
    cache_dir_name: str = "coacd_cache",
    no_gemini_classification: bool = False,
    use_vlm_physics: bool = True,
    require_vlm_physics: bool = False,
    vlm_friction_priority: bool = True,
    **kwargs,
) -> Dict[str, SimulationResult]:
    """
    Run batch processing on multiple scenes.

    Scene discovery and GPU distribution should be handled upstream
    (via scene_distributor.get_scene_dirs) before constructing batch_config.

    Args:
        batch_config: Batch configuration with scene specs (already GPU-sliced)
        physics_config: Physics config
        coacd_threshold: CoACD decomposition threshold
        no_gemini_classification: when True, force the Gemini-adjusted set
            to be empty so every object uses the main coacd_threshold and
            remains a normal dynamic body. Used by external baselines.
        **kwargs: Additional args passed to process_scene

    Returns:
        Dict[scene_id, SimulationResult]
    """
    scenes = batch_config.scenes

    loader = SceneLoader(
        mesh_config=batch_config.mesh_loading,
        coacd_threshold=coacd_threshold,
        gemini_coacd_threshold=gemini_coacd_threshold if gemini_coacd_threshold is not None else coacd_threshold * 2,
        verbose=kwargs.get("verbose", True),
        cache_dir_name=cache_dir_name,
        no_gemini_classification=no_gemini_classification,
        use_vlm_physics=use_vlm_physics,
        require_vlm_physics=require_vlm_physics,
    )
    # `vlm_friction_priority` is forwarded into kwargs so process_scene can
    # hand it to MJCFBuilder. process_scene pops it defensively.
    kwargs.setdefault("vlm_friction_priority", vlm_friction_priority)

    results = {}

    for i, spec in enumerate(scenes):
        print(f"\n{'='*60}")
        print(f"Scene {i+1}/{len(scenes)}: {spec.scene_id}")
        print(f"{'='*60}")

        # Skip existing
        if spec.skip_if_exists:
            result_json = spec.output_dir / "contact_result.json"
            if result_json.exists():
                print(f"  Skipping (result exists): {result_json}")
                continue

        try:
            scene_data = loader.load_scene(spec)
            result = process_scene(scene_data, physics_config, **kwargs)
            results[spec.scene_id] = result

            # Save
            writer = OutputWriter(scene_data.output_dir)
            writer.save_result(result, spec.scene_id)

        except Exception as e:
            print(f"  ERROR: {e}")
            traceback.print_exc()
            if not batch_config.continue_on_error:
                raise

        finally:
            loader.cleanup()

    return results
