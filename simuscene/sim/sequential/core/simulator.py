"""
MuJoCo physics simulator for object settling.
Uses the MuJoCo API.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple
import time
import numpy as np
import mujoco

from sim_data.mesh_loader import LoadedMesh
from sim_config.physics_config import PhysicsConfig
from sim_config.scene_config import PlaneParams
from core.com_tracker import CoMTracker, CoMTrackingResult
from core.contact_extractor import ContactExtractor, ObjectContacts
from mesh.mjcf_builder import MJCFBuilder


@dataclass
class ObjectPose:
    """Object pose (position + rotation)."""
    position: np.ndarray  # (3,)
    rotation: np.ndarray  # (4,) wxyz quaternion

    def to_transform_matrix(self) -> np.ndarray:
        """Convert to 4x4 transform matrix."""
        mat = np.eye(4)
        # Convert wxyz quaternion to rotation matrix
        w, x, y, z = self.rotation
        mat[0, 0] = 1 - 2*(y*y + z*z)
        mat[0, 1] = 2*(x*y - w*z)
        mat[0, 2] = 2*(x*z + w*y)
        mat[1, 0] = 2*(x*y + w*z)
        mat[1, 1] = 1 - 2*(x*x + z*z)
        mat[1, 2] = 2*(y*z - w*x)
        mat[2, 0] = 2*(x*z - w*y)
        mat[2, 1] = 2*(y*z + w*x)
        mat[2, 2] = 1 - 2*(x*x + y*y)
        mat[:3, 3] = self.position
        return mat


@dataclass
class FirstContactRecord:
    """Record of an object's first contact."""
    step: int
    sim_time: float
    pose: ObjectPose
    contact_points: List[np.ndarray]
    contact_normals: List[np.ndarray]
    contact_objects: List[str]


@dataclass
class ContactRollbackRecord:
    """Most recent contact-stabilized pose for reject/timeout rollback."""
    step: int
    sim_time: float
    pose: ObjectPose
    contact_points: List[np.ndarray]
    contact_normals: List[np.ndarray]
    contact_objects: List[str]
    reason: str = "contact_snapshot"


@dataclass
class SimulationResult:
    """Complete simulation result."""
    success: bool
    settled: bool
    is_valid: bool
    simulation_time: float
    num_steps: int
    error_message: Optional[str]

    # Per-object transforms (4x4 relative transform from initial to final)
    transforms: Dict[str, np.ndarray]

    # Per-object final poses
    final_poses: Dict[str, ObjectPose]

    # Per-object contacts
    contacts: Dict[str, ObjectContacts]

    # CoM tracking
    com_tracking: CoMTrackingResult

    # Optional: canonical transforms
    canonical_transforms: Optional[Dict[str, np.ndarray]] = None

    # Pre-adjustment results (passed through)
    pre_adjustment_results: Optional[Dict] = None
    adjustment_order: Optional[List[str]] = None

    # Validity filter results (passed through)
    validity_filter_result: Optional[object] = None

    # Proximity filter results
    proximity_result: Optional[object] = None

    # Static collider name
    static_collider_name: Optional[str] = None

    # First contact records (freeze mode)
    first_contact_records: Dict[str, FirstContactRecord] = field(default_factory=dict)

    # Contact-snapshot rollback records (rotation reject / timeout fallback)
    reject_rollback_records: Dict[str, ContactRollbackRecord] = field(default_factory=dict)

    # Penetration resolution diagnostic
    resolution_diagnostic: Optional[object] = None


class PhysicsSimulator:
    """
    MuJoCo-based physics simulator for object settling.

    Supports:
    - Gravity-alignment mode (lateral velocity capping + flying damping)
    - Rollback-on-first-contact
    - Freeze-on-first-contact
    - Settling detection
    - CoM tracking for failure detection
    - Pose recording callbacks
    """

    def __init__(
        self,
        physics_config: PhysicsConfig,
        verbose: bool = True,
        vlm_friction_priority: bool = True,
    ):
        self.config = physics_config
        self.verbose = verbose
        # Forwarded to MJCFBuilder — see mjcf_builder module docstring.
        self.vlm_friction_priority = vlm_friction_priority

        # State
        self.model: Optional[mujoco.MjModel] = None
        self.data: Optional[mujoco.MjData] = None
        self.mapping: Optional[Dict] = None
        self.meshes: Optional[List[LoadedMesh]] = None
        self.plane: Optional[PlaneParams] = None
        self.dynamic_names: Set[str] = set()
        self.frozen_names: Set[str] = set()

        # Tracking
        self.com_tracker = CoMTracker(
            delta_threshold=physics_config.com_delta_threshold,
            max_displacement_threshold=physics_config.max_com_displacement,
            verbose=verbose,
        )

        # Rollback state
        self._first_contact_detected: Dict[str, bool] = {}
        self._rollback_cooldown: Dict[tuple, int] = {}  # (nameA, nameB) sorted pair → cooldown
        self._pre_step_qpos: Optional[np.ndarray] = None
        self.first_contact_records: Dict[str, FirstContactRecord] = {}
        self._first_contact_time: Dict[str, float] = {}  # per-object first contact sim_time
        self._sanitize_counts: Dict[str, int] = {}
        self._last_stable_state: Optional[Dict[str, np.ndarray]] = None
        self._last_stable_contacts: Dict[str, ObjectContacts] = {}
        self._last_contact_time: Dict[str, float] = {}
        self._last_contact_snapshot: Dict[str, ContactRollbackRecord] = {}
        self._last_contact_snapshot_time: Dict[str, float] = {}
        self.reject_rollback_records: Dict[str, ContactRollbackRecord] = {}

    def _log(self, msg: str):
        if self.verbose:
            print(msg)

    def initialize(
        self,
        meshes: List[LoadedMesh],
        plane: PlaneParams,
        dynamic_names: Optional[Set[str]] = None,
        excluded_names: Optional[Set[str]] = None,
        static_meshes: Optional[List[LoadedMesh]] = None,
        initial_positions: Optional[Dict[str, np.ndarray]] = None,
        wall_meshes: Optional[list] = None,
        wall_collision_part_paths: Optional[list] = None,
        wall_hang_constraints: Optional[list] = None,
    ):
        """
        Build MuJoCo scene and initialize simulation.

        Args:
            meshes: List of LoadedMesh objects
            plane: Ground plane parameters
            dynamic_names: Set of names for dynamic objects. None = all dynamic.
            excluded_names: Set of names to exclude from scene entirely.
            static_meshes: Additional static meshes.
            initial_positions: Optional dict of adjusted positions (from penetration resolver)
            wall_meshes: List of trimesh.Trimesh wall meshes (geometry queries / wall-hang)
            wall_collision_part_paths: List of per-wall collision proxy OBJ part paths
            wall_hang_constraints: List of WallHangConstraint for connect constraints
        """
        self.meshes = meshes
        self.plane = plane
        self.dynamic_names = dynamic_names or {m.name for m in meshes}
        excluded = excluded_names or set()

        # Apply adjusted positions to meshes before building scene
        if initial_positions:
            for mesh in meshes:
                if mesh.name in initial_positions:
                    mesh.initial_position = initial_positions[mesh.name].copy()

        builder = MJCFBuilder(self.config, plane, vlm_friction_priority=self.vlm_friction_priority)
        static_names = {m.name for m in meshes} - self.dynamic_names - excluded
        self.model, self.data, self.mapping = builder.build(
            meshes,
            dynamic_names=self.dynamic_names,
            static_names=static_names,
            excluded_names=excluded,
            static_meshes=static_meshes,
            wall_collision_part_paths=wall_collision_part_paths,
            wall_hang_constraints=wall_hang_constraints,
        )

        # Wall-hung objects: excluded from freeze/rollback (always in wall contact)
        self.wall_hung_names: Set[str] = self.mapping.get("wall_hung_names", set())

        # Reset tracking
        self.com_tracker.reset()
        self._first_contact_detected = {}
        self._rollback_cooldown = {}
        self.first_contact_records = {}
        self.frozen_names = set()
        self._first_contact_time = {}
        self._pending_freeze: Dict[str, dict] = {}  # name -> {step, sim_time, contact_info}
        self._sanitize_counts = {}
        self._last_contact_time = {}
        self._last_contact_snapshot = {}
        self._last_contact_snapshot_time = {}
        self.reject_rollback_records = {}
        self._last_stable_state = self._capture_sim_state()
        self._last_stable_contacts = ContactExtractor().extract_raw_summary(
            self.model, self.data, self.mapping, self.meshes
        )

        self._log(f"Initialized MuJoCo simulation: "
                  f"{len(self.dynamic_names)} dynamic, "
                  f"{len(static_names)} static, "
                  f"{len(excluded)} excluded"
                  + (f", {len(self.wall_hung_names)} wall-hung" if self.wall_hung_names else ""))

    def run(
        self,
        render_callback: Optional[Callable] = None,
        record_every: int = 1,
        video_recorder=None,
        video_every: int = 1,
    ) -> SimulationResult:
        """
        Run the physics simulation until settling or timeout.

        Args:
            render_callback: Optional callback(step, meshes, poses) for pose recording
            record_every: Call render_callback every N steps
            video_recorder: Optional VideoRecorder for debug video
            video_every: Capture video frame every N steps

        Returns:
            SimulationResult
        """
        config = self.config
        model = self.model
        data = self.data
        mapping = self.mapping

        max_steps = int(config.max_simulation_time / config.dt)
        settle_counter = 0
        step = 0
        settled = False
        error_message = None
        graceful_termination = False
        termination_reason = None
        progress_log_every = 10
        progress_log_limit = 5
        progress_log_count = 0

        gravity_dir = self.plane.gravity_direction
        up_dir = -gravity_dir

        # Store initial poses
        initial_poses = self._get_all_poses()

        start_time = time.time()
        last_progress_wall_time = start_time
        last_progress_step = 0
        contact_extractor = ContactExtractor()

        try:
            for step in range(max_steps):
                sim_time = step * config.dt

                if progress_log_count < progress_log_limit and step % progress_log_every == 0:
                    now = time.time()
                    wall_total = now - start_time
                    step_delta = max(step - last_progress_step, 1)
                    wall_delta = now - last_progress_wall_time
                    ms_per_step = (wall_delta / step_delta) * 1000.0
                    self._log(
                        f"  Progress: step {step}/{max_steps} "
                        f"(t={sim_time:.3f}s, wall_total={wall_total:.1f}s, "
                        f"last_{step_delta}_steps={wall_delta:.2f}s, "
                        f"avg={ms_per_step:.1f}ms/step)"
                    )
                    progress_log_count += 1
                    last_progress_wall_time = now
                    last_progress_step = step

                # Save pre-step state for rollback (needed for rollback mode + freeze grace windows)
                if config.rollback_on_first_contact or config.freeze_on_first_contact:
                    self._pre_step_qpos = data.qpos.copy()

                # Step physics
                try:
                    mujoco.mj_step(model, data)
                except Exception as step_error:
                    termination_reason = f"solver failure at step {step}: {step_error}"
                    graceful_termination = self._gracefully_terminate_unstable_run(termination_reason)
                    if not graceful_termination:
                        raise
                    error_message = termination_reason
                    self._log(f"  [WARN] {termination_reason}")
                    break

                sanitized_names = self._sanitize_unstable_objects(step, sim_time)
                if sanitized_names:
                    self._log(
                        f"  [WARN] Sanitized unstable object(s) after step {step}: "
                        f"{', '.join(sorted(sanitized_names))}"
                    )

                instability_reason = self._state_instability_reason()
                if instability_reason is not None:
                    termination_reason = f"unstable state at step {step}: {instability_reason}"
                    graceful_termination = self._gracefully_terminate_unstable_run(termination_reason)
                    if not graceful_termination:
                        raise RuntimeError(termination_reason)
                    error_message = termination_reason
                    self._log(f"  [WARN] {termination_reason}")
                    break

                # Post-step processing
                # 0. Decrement pair-wise rollback cooldowns
                if self._rollback_cooldown:
                    self._decrement_all_cooldowns()

                # 1. Rollback on first contact
                if config.rollback_on_first_contact:
                    self._handle_rollback(step, sim_time)

                # 2. Freeze on first contact
                if config.freeze_on_first_contact:
                    self._handle_freeze(step, sim_time)

                # 3. Apply velocity modifications for frozen objects
                self._zero_frozen_velocities()

                # 4. Contact-stabilized snapshots and short velocity-reset grace.
                if config.rollback_to_contact_on_reject:
                    self._record_contact_snapshots_and_reset_velocities(step, sim_time)

                    rejected_name = self._first_rotation_reject_name(initial_poses)
                    if rejected_name is not None:
                        termination_reason = (
                            f"rotation reject {rejected_name}: "
                            f">{config.contact_rotation_reject_deg:.1f}deg"
                        )
                        self._restore_contact_snapshot_or_initial(rejected_name, initial_poses, termination_reason)
                        graceful_termination = True
                        error_message = termination_reason
                        settled = True
                        self._log(f"  Step {step}: {termination_reason}; restored contact snapshot")
                        break

                # 5. Directional damping (gravity-alignment mode)
                if config.lateral_velocity_cap > 0 or config.lateral_damping > 0 or config.flying_damping > 0:
                    self._apply_directional_damping(gravity_dir, up_dir)

                # 6. CoM tracking
                positions = {}
                for name in self.dynamic_names:
                    if name in mapping["body_ids"]:
                        body_id = mapping["body_ids"][name]
                        positions[name] = data.xpos[body_id].copy()

                failures = self.com_tracker.record(positions, sim_time)
                if failures:
                    self._log(f"  Step {step}: CoM failure detected!")
                    qpos_was_reset = False
                    # Soft-reset unstable objects to last good pose, but keep them dynamic.
                    for fail in failures:
                        obj_name = fail.object_name
                        if obj_name in self.wall_hung_names:
                            continue  # Wall-hung objects are constraint-controlled
                        self._log(f"  ⚠️  Resetting unstable object: {obj_name} ({fail.reason})")
                        self._zero_object_velocity(obj_name)
                        # Reset to last known good position (pre-failure)
                        if obj_name in self.com_tracker.last_good_positions:
                            good_pos = self.com_tracker.last_good_positions[obj_name]
                            pose = self._get_object_pose(obj_name)
                            if pose is not None:
                                self._set_object_qpos(obj_name, good_pos, pose.rotation)
                                qpos_was_reset = True
                    if qpos_was_reset:
                        self._sync_after_manual_state_change()
                        sanitized_names = self._sanitize_unstable_objects(step, sim_time)
                        if sanitized_names:
                            self._log(
                                f"  [WARN] Sanitized unstable object(s) after CoM rollback at step {step}: "
                                f"{', '.join(sorted(sanitized_names))}"
                            )
                        instability_reason = self._state_instability_reason()
                        if instability_reason is not None:
                            termination_reason = (
                                f"unstable state after CoM rollback at step {step}: {instability_reason}"
                            )
                            graceful_termination = self._gracefully_terminate_unstable_run(termination_reason)
                            error_message = termination_reason
                            self._log(f"  [WARN] {termination_reason}")
                            break

                # 7. Settling detection
                if self._check_settled():
                    settle_counter += 1
                    if settle_counter >= config.settle_frames:
                        settled = True
                        self._log(f"  Settled at step {step} (t={sim_time:.3f}s)")
                        break
                else:
                    settle_counter = 0

                # 8. Render callback
                if render_callback and step % record_every == 0:
                    poses = self._get_all_poses()
                    render_callback(step, self.meshes, poses)

                # 9. Video capture
                if video_recorder and step % video_every == 0:
                    video_recorder.capture_frame(data)

                # Snapshot the last known-good state so fatal solver failures can
                # fall back to a stable pose / contact set instead of crashing.
                self._last_stable_state = self._capture_sim_state()
                self._last_stable_contacts = contact_extractor.extract_raw_summary(
                    model, data, mapping, self.meshes
                )

        except Exception as e:
            error_message = str(e)
            self._log(f"  Simulation error at step {step}: {e}")
            if self._last_stable_state is not None:
                try:
                    self._restore_sim_state(self._last_stable_state)
                    self._log("  Restored last stable state after simulation error")
                except Exception as restore_e:
                    self._log(f"  [WARN] Failed to restore stable state: {restore_e}")

        wall_time = time.time() - start_time
        sim_time = step * config.dt

        if (
            config.rollback_to_contact_on_reject
            and not settled
            and error_message is None
            and step >= max_steps - 1
        ):
            timeout_names = [n for n in sorted(self.dynamic_names) if n not in self.wall_hung_names]
            for name in timeout_names or sorted(self.dynamic_names):
                self._restore_contact_snapshot_or_initial(name, initial_poses, "timeout")
            graceful_termination = True
            error_message = "timeout_rollback_to_contact_snapshot"
            settled = True
            self._log("  Timeout: restored most recent contact snapshot(s)")

        # Get final poses
        final_poses = self._get_all_poses()

        # Compute relative transforms
        transforms = {}
        for name in self.dynamic_names:
            if name in initial_poses and name in final_poses:
                initial_mat = initial_poses[name].to_transform_matrix()
                final_mat = final_poses[name].to_transform_matrix()
                transforms[name] = final_mat @ np.linalg.inv(initial_mat)
            else:
                transforms[name] = np.eye(4)

        # Extract contacts. If the run became unstable, prefer a graceful raw
        # summary fallback over failing the whole scene.
        try:
            contacts = contact_extractor.extract(
                model, data, mapping, self.meshes, run_forward=(error_message is None)
            )
        except Exception as contact_error:
            self._log(f"  [WARN] Final contact extraction failed: {contact_error}")
            if self._last_stable_contacts:
                contacts = self._last_stable_contacts
                self._log("  Falling back to last stable raw contact summary")
            else:
                contacts = contact_extractor.extract_raw_summary(model, data, mapping, self.meshes)
                self._log("  Falling back to current raw contact summary")

        # Compute canonical transforms
        canonical_transforms = self._compute_canonical_transforms(
            transforms, initial_poses
        )

        # Build result
        com_result = self.com_tracker.get_result()

        result = SimulationResult(
            success=(error_message is None) or graceful_termination,
            settled=settled,
            is_valid=com_result.is_valid,
            simulation_time=sim_time,
            num_steps=step,
            error_message=error_message,
            transforms=transforms,
            final_poses=final_poses,
            contacts=contacts,
            com_tracking=com_result,
            canonical_transforms=canonical_transforms,
            first_contact_records=self.first_contact_records,
            reject_rollback_records=self.reject_rollback_records,
        )

        self._log(f"\nSimulation complete: "
                  f"{'settled' if settled else 'timeout'} at t={sim_time:.3f}s "
                  f"({step} steps, {wall_time:.1f}s wall time)")

        return result

    def _state_instability_reason(self) -> Optional[str]:
        """Return a human-readable reason if the MuJoCo state is clearly unstable."""
        arrays = {
            "qpos": self.data.qpos,
            "qvel": self.data.qvel,
            "qacc": self.data.qacc,
        }
        for name, arr in arrays.items():
            if arr.size > 0 and not np.isfinite(arr).all():
                return f"{name} contains NaN/Inf"

        if self.data.qvel.size > 0:
            max_qvel = float(np.max(np.abs(self.data.qvel)))
            if max_qvel > 1e4:
                return f"qvel too large ({max_qvel:.3e})"

        if self.data.qacc.size > 0:
            max_qacc = float(np.max(np.abs(self.data.qacc)))
            if max_qacc > 1e6:
                return f"qacc too large ({max_qacc:.3e})"

        if self.data.xpos.size > 0 and not np.isfinite(self.data.xpos).all():
            return "xpos contains NaN/Inf"

        return None

    def _sanitize_unstable_objects(self, step: int, sim_time: float) -> List[str]:
        """Restore obviously broken objects to the last stable pose and keep them dynamic."""
        if self._last_stable_state is None:
            return []

        unstable_names = self._identify_unstable_objects()
        if not unstable_names:
            return []

        restored = []
        for name in unstable_names:
            restored_pose = self._restore_object_from_stable_state(name)
            if restored_pose is None:
                continue
            self._zero_object_velocity(name)
            self._sanitize_counts[name] = self._sanitize_counts.get(name, 0) + 1
            restored.append(name)
            self._log(
                f"  [WARN] Reset unstable object {name} at t={sim_time:.3f}s "
                f"(restored to last stable pose, remains dynamic, count={self._sanitize_counts[name]})"
            )

        if restored:
            self._sync_after_manual_state_change()
            # If sync itself leaves the model invalid, the caller will escalate.
            self.data.qvel[:] = np.nan_to_num(self.data.qvel, nan=0.0, posinf=0.0, neginf=0.0)

        return restored

    def _identify_unstable_objects(self) -> List[str]:
        """Find dynamic objects whose state is invalid or implausibly large."""
        unstable = []
        qvel_limit = 1e4
        qacc_limit = 1e6

        for name in self.dynamic_names:
            qpos_addr = self.mapping["joint_qposadr"].get(name)
            dof_addr = self.mapping["joint_dofadr"].get(name)
            body_id = self.mapping["body_ids"].get(name)
            if qpos_addr is None or dof_addr is None or body_id is None:
                continue

            qpos_slice = self.data.qpos[qpos_addr:qpos_addr + 7]
            qvel_slice = self.data.qvel[dof_addr:dof_addr + 6]
            qacc_slice = self.data.qacc[dof_addr:dof_addr + 6]
            xpos = self.data.xpos[body_id]
            xquat = self.data.xquat[body_id]

            if not np.isfinite(qpos_slice).all():
                unstable.append(name)
                continue
            if not np.isfinite(qvel_slice).all():
                unstable.append(name)
                continue
            if qacc_slice.size > 0 and not np.isfinite(qacc_slice).all():
                unstable.append(name)
                continue
            if not np.isfinite(xpos).all() or not np.isfinite(xquat).all():
                unstable.append(name)
                continue
            if float(np.max(np.abs(qvel_slice))) > qvel_limit:
                unstable.append(name)
                continue
            if qacc_slice.size > 0 and float(np.max(np.abs(qacc_slice))) > qacc_limit:
                unstable.append(name)
                continue

        return unstable

    def _restore_object_from_stable_state(self, name: str) -> Optional[ObjectPose]:
        """Restore a single object's qpos/qvel from the last stable global snapshot."""
        if self._last_stable_state is None:
            return None

        qpos_addr = self.mapping["joint_qposadr"].get(name)
        dof_addr = self.mapping["joint_dofadr"].get(name)
        if qpos_addr is None or dof_addr is None:
            return None

        stable_qpos = self._last_stable_state["qpos"][qpos_addr:qpos_addr + 7]
        if stable_qpos.shape[0] != 7 or not np.isfinite(stable_qpos).all():
            return None

        self.data.qpos[qpos_addr:qpos_addr + 7] = stable_qpos
        self.data.qvel[dof_addr:dof_addr + 6] = 0.0

        return ObjectPose(
            position=stable_qpos[:3].copy(),
            rotation=stable_qpos[3:7].copy(),
        )

    def _gracefully_terminate_unstable_run(self, reason: str) -> bool:
        """Restore the last stable state and stop stepping without failing the scene."""
        if self._last_stable_state is None:
            self._log(f"  [WARN] No stable snapshot available for graceful termination: {reason}")
            return False
        try:
            self._restore_sim_state(self._last_stable_state)
            self._log(f"  Restored last stable state and terminated early: {reason}")
            return True
        except Exception as restore_e:
            self._log(f"  [WARN] Failed to restore stable state during graceful termination: {restore_e}")
            return False

    def _capture_sim_state(self) -> Dict[str, np.ndarray]:
        """Capture the minimal mutable MuJoCo state needed for a safe restore."""
        state = {
            "qpos": self.data.qpos.copy(),
            "qvel": self.data.qvel.copy(),
            "time": np.array([self.data.time], dtype=np.float64),
        }
        if self.data.act.size > 0:
            state["act"] = self.data.act.copy()
        return state

    def _restore_sim_state(self, state: Dict[str, np.ndarray]):
        """Restore a previously captured stable state and recompute kinematics."""
        self.data.qpos[:] = state["qpos"]
        self.data.qvel[:] = state["qvel"]
        if "act" in state and self.data.act.size > 0:
            self.data.act[:] = state["act"]
        self.data.time = float(state["time"][0])
        self._sync_after_manual_state_change()

    def _get_all_poses(self) -> Dict[str, ObjectPose]:
        """Get current poses for all dynamic objects."""
        poses = {}
        for name in self.dynamic_names:
            if name in self.mapping["body_ids"]:
                body_id = self.mapping["body_ids"][name]
                pos = self.data.xpos[body_id].copy()
                quat = self.data.xquat[body_id].copy()
                poses[name] = ObjectPose(position=pos, rotation=quat)
        return poses

    def _get_object_pose(self, name: str) -> Optional[ObjectPose]:
        """Get pose for a single object."""
        if name not in self.mapping["body_ids"]:
            return None
        body_id = self.mapping["body_ids"][name]
        return ObjectPose(
            position=self.data.xpos[body_id].copy(),
            rotation=self.data.xquat[body_id].copy(),
        )

    def _set_object_qpos(self, name: str, pos: np.ndarray, quat: np.ndarray):
        """Set object position via free joint qpos."""
        if name not in self.mapping["joint_qposadr"]:
            return
        addr = self.mapping["joint_qposadr"][name]
        self.data.qpos[addr:addr + 3] = pos
        self.data.qpos[addr + 3:addr + 7] = quat

    def _zero_object_velocity(self, name: str):
        """Zero velocity for an object."""
        if name not in self.mapping["joint_dofadr"]:
            return
        dof_addr = self.mapping["joint_dofadr"][name]
        self.data.qvel[dof_addr:dof_addr + 6] = 0

    def _sync_after_manual_state_change(self):
        """Recompute derived quantities after direct qpos edits and clear warm-start."""
        mujoco.mj_forward(self.model, self.data)
        self.data.qacc[:] = 0
        self.data.qacc_warmstart[:] = 0

    def _pair_key(self, name1: str, name2: str) -> tuple:
        """Canonical contact pair key (sorted for symmetry)."""
        return (min(name1, name2), max(name1, name2))

    def _has_pair_cooldown(self, name: str, others: set) -> bool:
        """Check if ALL contact pairs for this object are on cooldown."""
        if not others:
            return False
        return all(
            self._rollback_cooldown.get(self._pair_key(name, o), 0) > 0
            for o in others
        )

    def _set_pair_cooldowns(self, name: str, others: set, value: int):
        """Set cooldown for all contact pairs involving this object."""
        for o in others:
            self._rollback_cooldown[self._pair_key(name, o)] = value

    def _decrement_all_cooldowns(self):
        """Decrement all pair cooldowns by 1, remove expired ones."""
        expired = []
        for k in self._rollback_cooldown:
            self._rollback_cooldown[k] -= 1
            if self._rollback_cooldown[k] <= 0:
                expired.append(k)
        for k in expired:
            del self._rollback_cooldown[k]

    def _compute_effective_speed(self, name: str) -> float:
        """Compute effective speed (linear + angular * bbox_radius) for an object."""
        dof_addr = self.mapping["joint_dofadr"].get(name)
        if dof_addr is None:
            return 0.0
        lin_vel = self.data.qvel[dof_addr:dof_addr + 3]
        ang_vel = self.data.qvel[dof_addr + 3:dof_addr + 6]
        mesh = next((m for m in self.meshes if m.name == name), None)
        bbox_radius = 0.1
        if mesh is not None:
            bbox_radius = np.linalg.norm(mesh.bounding_box_size) / 2
        return float(np.linalg.norm(lin_vel) + np.linalg.norm(ang_vel) * bbox_radius)

    def _collect_dynamic_contact_info(self) -> Dict[str, List[Tuple[np.ndarray, np.ndarray, str]]]:
        """Collect current contacts for active dynamic objects."""
        out: Dict[str, List[Tuple[np.ndarray, np.ndarray, str]]] = {}
        data = self.data
        mapping = self.mapping
        for i in range(data.ncon):
            contact = data.contact[i]
            g1, g2 = contact.geom1, contact.geom2
            name1 = mapping["geom_body_map"].get(g1)
            name2 = mapping["geom_body_map"].get(g2)
            point = contact.pos.copy()
            normal = contact.frame[:3].copy()

            for name, other in ((name1, name2), (name2, name1)):
                if not name or name not in self.dynamic_names or name in self.frozen_names:
                    continue
                other_name = other if other else "ground"
                out.setdefault(name, []).append((point, normal, other_name))

        # Wall-hung objects are continuously in wall contact. Keep snapshots
        # only for non-wall contacts so a wall pin does not become a fallback
        # pose for unrelated rotation rejection.
        for name in list(out.keys()):
            if name not in self.wall_hung_names:
                continue
            non_wall = [x for x in out[name] if not (x[2] and x[2].startswith("wall_"))]
            if non_wall:
                out[name] = non_wall
            else:
                out.pop(name, None)
        return out

    def _record_contact_snapshots_and_reset_velocities(self, step: int, sim_time: float):
        """Record latest contact pose and zero velocity during a short grace.

        This is deliberately contact-scoped: free-fall dynamics remain intact,
        while post-contact bounce/spin is damped for a short window. The latest
        snapshot is later used as the rollback target for large-rotation aborts
        and timeouts.
        """
        contacts = self._collect_dynamic_contact_info()
        interval = max(float(self.config.contact_snapshot_interval), 0.0)

        for name, info in contacts.items():
            pose = self._get_object_pose(name)
            if pose is None:
                continue
            last_t = self._last_contact_snapshot_time.get(name, -np.inf)
            if sim_time - last_t >= interval:
                self._last_contact_snapshot[name] = ContactRollbackRecord(
                    step=step,
                    sim_time=sim_time,
                    pose=pose,
                    contact_points=[p for p, n, o in info],
                    contact_normals=[n for p, n, o in info],
                    contact_objects=[o for p, n, o in info],
                )
                self._last_contact_snapshot_time[name] = sim_time
            self._last_contact_time[name] = sim_time
            self._zero_object_velocity(name)

        grace = max(float(self.config.contact_velocity_reset_grace), 0.0)
        if grace <= 0.0:
            return
        for name, last_t in list(self._last_contact_time.items()):
            if name in self.frozen_names:
                continue
            if sim_time - last_t <= grace:
                self._zero_object_velocity(name)

    @staticmethod
    def _quat_angle_deg(q0: np.ndarray, q1: np.ndarray) -> float:
        """SO(3) geodesic angle between two wxyz quaternions."""
        a = np.asarray(q0, dtype=np.float64).reshape(4)
        b = np.asarray(q1, dtype=np.float64).reshape(4)
        a = a / (np.linalg.norm(a) + 1e-12)
        b = b / (np.linalg.norm(b) + 1e-12)
        dot = float(np.clip(abs(np.dot(a, b)), -1.0, 1.0))
        return float(np.degrees(2.0 * np.arccos(dot)))

    def _first_rotation_reject_name(self, initial_poses: Dict[str, ObjectPose]) -> Optional[str]:
        threshold = float(self.config.contact_rotation_reject_deg)
        if threshold <= 0.0:
            return None
        current = self._get_all_poses()
        for name in sorted(self.dynamic_names):
            if name in self.frozen_names or name in self.wall_hung_names:
                continue
            if name not in initial_poses or name not in current:
                continue
            angle = self._quat_angle_deg(initial_poses[name].rotation, current[name].rotation)
            if angle > threshold:
                return name
        return None

    def _restore_contact_snapshot_or_initial(
        self,
        name: str,
        initial_poses: Dict[str, ObjectPose],
        reason: str,
    ):
        record = self._last_contact_snapshot.get(name)
        if record is None:
            pose = initial_poses.get(name)
            if pose is None:
                return
            record = ContactRollbackRecord(
                step=-1,
                sim_time=float(self.data.time),
                pose=pose,
                contact_points=[],
                contact_normals=[],
                contact_objects=[],
                reason=f"{reason}:fallback_initial_pose",
            )
        else:
            record = ContactRollbackRecord(
                step=record.step,
                sim_time=record.sim_time,
                pose=record.pose,
                contact_points=record.contact_points,
                contact_normals=record.contact_normals,
                contact_objects=record.contact_objects,
                reason=reason,
            )
        self._set_object_qpos(name, record.pose.position, record.pose.rotation)
        self._zero_object_velocity(name)
        self.reject_rollback_records[name] = record
        self._sync_after_manual_state_change()

    def _check_settled(self) -> bool:
        """Check if all active dynamic objects have settled."""
        threshold = self.config.settle_velocity_threshold
        # Wall-hung objects may oscillate longer — use 10x relaxed threshold
        wall_hung_threshold = threshold * 10.0
        for name in self.dynamic_names:
            if name in self.frozen_names:
                continue
            # Objects in grace-from-contact window are being rolled back each step
            # (velocity forced to 0) — don't count them as settled
            if name in self._first_contact_time and name not in self.first_contact_records:
                return False
            if name not in self.mapping["joint_dofadr"]:
                continue
            dof_addr = self.mapping["joint_dofadr"][name]
            lin_vel = self.data.qvel[dof_addr:dof_addr + 3]
            ang_vel = self.data.qvel[dof_addr + 3:dof_addr + 6]
            speed = np.linalg.norm(lin_vel) + np.linalg.norm(ang_vel)
            effective_threshold = wall_hung_threshold if name in self.wall_hung_names else threshold
            if speed > effective_threshold:
                return False
        return True

    def _handle_rollback(self, step: int, sim_time: float):
        """Handle rollback-on-first-contact logic.

        Rollback is repeatable: any time an object contacts something at high speed,
        restore its pre-step position and zero velocity.
        Cooldown is per contact pair to allow independent pair interactions.
        """
        data = self.data
        mapping = self.mapping
        config = self.config

        # Find contact pairs: name → set of other names it contacted this step
        contact_partners: Dict[str, set] = {}
        for i in range(data.ncon):
            contact = data.contact[i]
            g1, g2 = contact.geom1, contact.geom2
            name1 = mapping["geom_body_map"].get(g1)
            name2 = mapping["geom_body_map"].get(g2)

            for name, other in [(name1, name2), (name2, name1)]:
                if name and name in self.dynamic_names and name not in self.frozen_names:
                    if name not in contact_partners:
                        contact_partners[name] = set()
                    contact_partners[name].add(other or "__ground__")

        for name, others in contact_partners.items():
            # Wall-hung objects: skip rollback only for wall contacts, not object contacts
            if name in self.wall_hung_names:
                non_wall_others = {o for o in others if not (o and o.startswith("wall_"))}
                if not non_wall_others:
                    continue  # Only wall contacts — skip
                others = non_wall_others  # Rollback only for non-wall contacts
            # Check pair-wise cooldown: skip only if ALL pairs are on cooldown
            if self._has_pair_cooldown(name, others):
                continue

            effective_speed = self._compute_effective_speed(name)

            if effective_speed > config.rollback_speed_threshold:
                if self._pre_step_qpos is not None and name in mapping["joint_qposadr"]:
                    addr = mapping["joint_qposadr"][name]
                    data.qpos[addr:addr + 7] = self._pre_step_qpos[addr:addr + 7]
                    self._zero_object_velocity(name)
                    self._set_pair_cooldowns(name, others, config.rollback_cooldown_steps)
                    if step < 5 or step % 100 == 0:
                        self._log(f"  Step {step}: Rollback {name} (speed={effective_speed:.3f} m/s)")

    def _handle_freeze(self, step: int, sim_time: float):
        """Handle freeze-on-first-contact logic.

        Two modes controlled by config.freeze_grace_from_contact:
          False (default): Global grace period from sim start. After grace, freeze on any contact.
          True: Per-object grace period from each object's first contact time.
                During grace window, rollback to pre-step for stability.
                After grace window expires, freeze on next contact.
        """
        data = self.data
        mapping = self.mapping
        config = self.config

        # --- Global grace period mode ---
        if not config.freeze_grace_from_contact:
            if sim_time < config.freeze_grace_period:
                # During global grace: apply rollback with cooldown for stability
                self._rollback_during_grace(step, data, mapping, config)
                return

        # Find objects with contacts this step
        contacted_objects = set()
        contact_info = {}  # name -> [(point, normal, other_name)]

        for i in range(data.ncon):
            contact = data.contact[i]
            g1, g2 = contact.geom1, contact.geom2
            name1 = mapping["geom_body_map"].get(g1)
            name2 = mapping["geom_body_map"].get(g2)

            point = contact.pos.copy()
            normal = contact.frame[:3].copy()

            for name, other in [(name1, name2), (name2, name1)]:
                if name and name in self.dynamic_names and name not in self.frozen_names:
                    contacted_objects.add(name)
                    if name not in contact_info:
                        contact_info[name] = []
                    other_name = other if other else "ground"
                    contact_info[name].append((point, normal, other_name))

        # Step A: Freeze pending objects that have contact again (clean landing)
        for name in list(self._pending_freeze):
            if name in contacted_objects:
                pending = self._pending_freeze.pop(name)
                pose = self._get_object_pose(name)
                if pose is None:
                    continue
                info = contact_info.get(name, [])
                record = FirstContactRecord(
                    step=step,
                    sim_time=sim_time,
                    pose=pose,
                    contact_points=[p for p, n, o in info],
                    contact_normals=[n for p, n, o in info],
                    contact_objects=[o for p, n, o in info],
                )
                self.first_contact_records[name] = record
                self.frozen_names.add(name)
                self._zero_object_velocity(name)
                self._log(f"  Step {step}: Freeze {name} (t={sim_time:.3f}s, "
                          f"after rollback+restep)")

        # Step B: Process new contacts
        for name in contacted_objects:
            if name in self.wall_hung_names:
                continue  # Wall-hung: always in contact, never freeze
            if name in self.first_contact_records or name in self._pending_freeze:
                continue  # Already frozen or pending freeze

            if config.freeze_grace_from_contact:
                # --- Per-object grace period mode ---
                if name not in self._first_contact_time:
                    self._first_contact_time[name] = sim_time
                    self._log(f"  Step {step}: First contact {name} (t={sim_time:.3f}s)")

                time_since_first = sim_time - self._first_contact_time[name]

                if time_since_first < config.freeze_grace_period:
                    # Grace window: rollback with pair-wise cooldown
                    others = {o for _, _, o in contact_info.get(name, [])}
                    if not self._has_pair_cooldown(name, others):
                        if self._pre_step_qpos is not None and name in mapping["joint_qposadr"]:
                            speed = self._compute_effective_speed(name)
                            if speed > config.rollback_speed_threshold:
                                addr = mapping["joint_qposadr"][name]
                                data.qpos[addr:addr + 7] = self._pre_step_qpos[addr:addr + 7]
                                self._zero_object_velocity(name)
                                self._set_pair_cooldowns(name, others, config.rollback_cooldown_steps)
                    continue  # Don't freeze yet

            # Rollback to pre-step state and zero velocity, then let next step
            # run cleanly before freezing (avoids penetration at freeze point)
            info = contact_info.get(name, [])
            if self._pre_step_qpos is not None and name in mapping["joint_qposadr"]:
                addr = mapping["joint_qposadr"][name]
                data.qpos[addr:addr + 7] = self._pre_step_qpos[addr:addr + 7]
                self._zero_object_velocity(name)
            self._pending_freeze[name] = {
                "contact_points": [p for p, n, o in info],
                "contact_normals": [n for p, n, o in info],
                "contact_objects": [o for p, n, o in info],
            }
            self._log(f"  Step {step}: Rollback+pending freeze {name} (t={sim_time:.3f}s)")

    def _rollback_during_grace(self, step, data, mapping, config):
        """Apply rollback with pair-wise cooldown during grace period."""
        if self._pre_step_qpos is None:
            return

        # Collect contact pairs: name → set of others
        contact_partners: Dict[str, set] = {}
        for i in range(data.ncon):
            contact = data.contact[i]
            g1, g2 = contact.geom1, contact.geom2
            name1 = mapping["geom_body_map"].get(g1)
            name2 = mapping["geom_body_map"].get(g2)
            for name, other in [(name1, name2), (name2, name1)]:
                if not name or name not in self.dynamic_names or name in self.frozen_names:
                    continue
                if name not in contact_partners:
                    contact_partners[name] = set()
                contact_partners[name].add(other or "__ground__")

        for name, others in contact_partners.items():
            if name in self.wall_hung_names:
                non_wall_others = {o for o in others if not (o and o.startswith("wall_"))}
                if not non_wall_others:
                    continue  # Only wall contacts — skip
                others = non_wall_others
            if self._has_pair_cooldown(name, others):
                continue
            speed = self._compute_effective_speed(name)
            if speed > config.rollback_speed_threshold:
                addr = mapping["joint_qposadr"].get(name)
                if addr is not None:
                    data.qpos[addr:addr + 7] = self._pre_step_qpos[addr:addr + 7]
                    self._zero_object_velocity(name)
                    self._set_pair_cooldowns(name, others, config.rollback_cooldown_steps)

    def _zero_frozen_velocities(self):
        """Zero velocities and restore freeze-moment position for all frozen objects each step.

        After restoring qpos, calls mj_forward() to update derived quantities
        (xpos, xquat, etc.) so that subsequent reads and video captures are consistent.
        """
        if not self.frozen_names:
            return
        for name in self.frozen_names:
            self._zero_object_velocity(name)
            # Rollback position to freeze-moment pose (prevents drift from external forces)
            if name in self.first_contact_records:
                record = self.first_contact_records[name]
                self._set_object_qpos(name, record.pose.position, record.pose.rotation)
        # Update derived quantities (xpos, xquat) to match rolled-back qpos.
        # Without this, _get_all_poses() and video_recorder see stale xpos from mj_step().
        self._sync_after_manual_state_change()

    def _apply_directional_damping(self, gravity_dir: np.ndarray, up_dir: np.ndarray):
        """Apply lateral velocity capping and flying damping."""
        config = self.config
        g_hat = gravity_dir / np.linalg.norm(gravity_dir)

        for name in self.dynamic_names:
            if name in self.frozen_names:
                continue
            if name not in self.mapping["joint_dofadr"]:
                continue

            dof_addr = self.mapping["joint_dofadr"][name]
            v = self.data.qvel[dof_addr:dof_addr + 3].copy()

            # Decompose velocity into gravity-aligned and lateral
            v_grav_component = np.dot(v, g_hat)  # scalar projection onto gravity
            v_grav = v_grav_component * g_hat
            v_lat = v - v_grav

            # Lateral damping
            if config.lateral_damping > 0:
                v_lat *= (1.0 - config.lateral_damping)

            # Lateral velocity cap
            if config.lateral_velocity_cap > 0:
                lat_speed = np.linalg.norm(v_lat)
                if lat_speed > config.lateral_velocity_cap:
                    v_lat = v_lat * (config.lateral_velocity_cap / lat_speed)

            # Flying damping (damp velocity opposite to gravity = upward)
            if config.flying_damping > 0 and v_grav_component < 0:
                # v_grav_component < 0 means moving opposite to gravity (upward)
                v_grav *= (1.0 - config.flying_damping)

            self.data.qvel[dof_addr:dof_addr + 3] = v_grav + v_lat

            # Wall-hung objects: strong angular damping to prevent wild spinning.
            # No other angular damping exists (physics_config.angular_damping is unused).
            # 0.9 = 10% loss/step. At dt=1/480, ~0 after 1s, but gravity torque
            # continuously drives settle-direction rotation so the object still moves.
            if name in self.wall_hung_names:
                ang_vel = self.data.qvel[dof_addr + 3:dof_addr + 6]
                self.data.qvel[dof_addr + 3:dof_addr + 6] = ang_vel * 0.9

    def _compute_canonical_transforms(
        self,
        transforms: Dict[str, np.ndarray],
        initial_poses: Dict[str, ObjectPose],
    ) -> Optional[Dict[str, np.ndarray]]:
        """Compute canonical->world transforms for objects with l2c_initial."""
        from core.transform_utils import compose_l2c_after_physics

        canonical_transforms = {}
        for mesh in self.meshes:
            if mesh.l2c_initial is None:
                continue
            if mesh.name not in transforms:
                continue

            l2c_final = compose_l2c_after_physics(
                mesh.l2c_initial,
                transforms[mesh.name],
            )
            canonical_transforms[mesh.name] = l2c_final

        return canonical_transforms if canonical_transforms else None
