"""
Simulation Validity Filter.
Filters objects with excessive motion/rotation.

Pluggable design:
  - Always saves pose comparison data
  - Filter application is optional (--filter-excessive-motion / --no-filter)
  - Interface supports external filter functions
"""

from typing import Dict, Set, Optional, Callable, TYPE_CHECKING
from dataclasses import dataclass, field
import numpy as np

if TYPE_CHECKING:
    from sim_data.mesh_loader import LoadedMesh
    from core.simulator import ObjectPose


def quaternion_angle_difference(q1: np.ndarray, q2: np.ndarray) -> float:
    """Compute rotation angle (degrees) between two wxyz quaternions."""
    q1 = q1 / np.linalg.norm(q1)
    q2 = q2 / np.linalg.norm(q2)
    dot = np.abs(np.dot(q1, q2))
    dot = np.clip(dot, -1.0, 1.0)
    return np.degrees(2.0 * np.arccos(dot))


@dataclass
class ObjectValidityResult:
    """Validity result for a single object."""
    name: str
    is_valid: bool
    com_displacement: float
    rotation_angle: float
    displacement_threshold: float
    rotation_threshold: float
    invalid_reason: Optional[str] = None


@dataclass
class PoseComparison:
    """Pre/post simulation pose comparison for a single object."""
    initial_position: np.ndarray
    final_position: np.ndarray
    initial_rotation: np.ndarray
    final_rotation: np.ndarray
    displacement: float
    rotation_deg: float

    def to_dict(self) -> dict:
        return {
            "initial_position": self.initial_position.tolist(),
            "final_position": self.final_position.tolist(),
            "displacement": float(self.displacement),
            "rotation_deg": float(self.rotation_deg),
        }


@dataclass
class ValidityFilterResult:
    """Result of validity filtering."""
    object_results: Dict[str, ObjectValidityResult] = field(default_factory=dict)
    valid_objects: Set[str] = field(default_factory=set)
    invalid_objects: Set[str] = field(default_factory=set)
    replaced_objects: Set[str] = field(default_factory=set)
    inverse_adjustment_transforms: Dict[str, np.ndarray] = field(default_factory=dict)
    pose_comparisons: Dict[str, PoseComparison] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "valid_objects": list(self.valid_objects),
            "invalid_objects": list(self.invalid_objects),
            "replaced_objects": list(self.replaced_objects),
            "num_valid": len(self.valid_objects),
            "num_invalid": len(self.invalid_objects),
            "object_details": {
                name: {
                    "is_valid": bool(r.is_valid),
                    "com_displacement": float(r.com_displacement),
                    "rotation_angle": float(r.rotation_angle),
                    "invalid_reason": r.invalid_reason,
                }
                for name, r in self.object_results.items()
            },
            "pose_comparisons": {
                name: pc.to_dict()
                for name, pc in self.pose_comparisons.items()
            },
        }


# Type for pluggable filter functions
# Signature: (pose_comparisons: Dict[str, PoseComparison]) -> Dict[str, bool]
FilterFunction = Callable[[Dict[str, PoseComparison]], Dict[str, bool]]


class ValidityFilter:
    """
    Filters simulation results based on movement/rotation thresholds.

    Pluggable design:
    - Always computes and stores pose comparison data
    - apply_filter=False: no filtering, all results kept
    - apply_filter=True: uses built-in thresholds or custom filter_fn
    """

    def __init__(
        self,
        rotation_threshold_deg: float = 60.0,
        displacement_threshold: float = 1.5,
        replace_invalid: bool = True,
        apply_filter: bool = True,
        filter_fn: Optional[FilterFunction] = None,
        verbose: bool = True,
    ):
        self.rotation_threshold_deg = rotation_threshold_deg
        self.displacement_threshold = displacement_threshold
        self.replace_invalid = replace_invalid
        self.apply_filter = apply_filter
        self.filter_fn = filter_fn
        self.verbose = verbose

    def _log(self, msg: str):
        if self.verbose:
            print(msg)

    def filter(
        self,
        meshes: list,
        initial_poses: Dict[str, 'ObjectPose'],
        final_poses: Dict[str, 'ObjectPose'],
        adjusted_initial_poses: Optional[Dict] = None,
        transforms: Optional[Dict[str, np.ndarray]] = None,
    ) -> tuple:
        """
        Check validity and optionally filter results.

        Always computes pose_comparisons.
        If apply_filter=False, all objects marked as valid.

        Returns:
            (ValidityFilterResult, final_poses)
        """
        result = ValidityFilterResult()

        # Always compute pose comparisons
        for name, final_pose in final_poses.items():
            initial_pose = initial_poses.get(name)
            if initial_pose is None:
                continue

            displacement = float(np.linalg.norm(final_pose.position - initial_pose.position))
            rotation_angle = quaternion_angle_difference(initial_pose.rotation, final_pose.rotation)

            # Also check displacement from original (pre-adjustment) position
            disp_from_original = displacement
            if adjusted_initial_poses is not None:
                adj = adjusted_initial_poses.get(name)
                if adj is not None:
                    original_pos = np.array(adj.original_position)
                    disp_from_original = float(np.linalg.norm(final_pose.position - original_pos))

            com_displacement = min(displacement, disp_from_original)

            result.pose_comparisons[name] = PoseComparison(
                initial_position=initial_pose.position.copy(),
                final_position=final_pose.position.copy(),
                initial_rotation=initial_pose.rotation.copy(),
                final_rotation=final_pose.rotation.copy(),
                displacement=com_displacement,
                rotation_deg=rotation_angle,
            )

            # Determine validity
            if not self.apply_filter:
                is_valid = True
                invalid_reason = None
            elif self.filter_fn is not None:
                # Will be resolved after loop
                is_valid = True
                invalid_reason = None
            else:
                is_valid = True
                invalid_reason = None
                if com_displacement > self.displacement_threshold:
                    is_valid = False
                    invalid_reason = f"Excessive displacement: {com_displacement:.3f}m > {self.displacement_threshold:.3f}m"
                elif rotation_angle > self.rotation_threshold_deg:
                    is_valid = False
                    invalid_reason = f"Excessive rotation: {rotation_angle:.1f}° > {self.rotation_threshold_deg}°"

            obj_result = ObjectValidityResult(
                name=name,
                is_valid=is_valid,
                com_displacement=com_displacement,
                rotation_angle=rotation_angle,
                displacement_threshold=self.displacement_threshold,
                rotation_threshold=self.rotation_threshold_deg,
                invalid_reason=invalid_reason,
            )
            result.object_results[name] = obj_result

            if is_valid:
                result.valid_objects.add(name)
            else:
                result.invalid_objects.add(name)

        # Apply custom filter function if provided
        if self.apply_filter and self.filter_fn is not None:
            validity_map = self.filter_fn(result.pose_comparisons)
            for name, is_valid in validity_map.items():
                if name in result.object_results:
                    result.object_results[name].is_valid = is_valid
                    if is_valid:
                        result.valid_objects.add(name)
                        result.invalid_objects.discard(name)
                    else:
                        result.invalid_objects.add(name)
                        result.valid_objects.discard(name)

        # Replace invalid poses
        if self.apply_filter and self.replace_invalid:
            for name in result.invalid_objects:
                if name in initial_poses:
                    final_poses[name] = initial_poses[name]
                    result.replaced_objects.add(name)

                    if adjusted_initial_poses is not None:
                        adj = adjusted_initial_poses.get(name)
                        if adj is not None:
                            inverse_adj = -np.array(adj.adjustment_vector)
                            inv_transform = np.eye(4)
                            inv_transform[:3, 3] = inverse_adj
                            result.inverse_adjustment_transforms[name] = inv_transform
                            if transforms is not None:
                                transforms[name] = inv_transform

        self._log(f"Validity filter: {len(result.valid_objects)}/{len(final_poses)} valid"
                  + (f", {len(result.replaced_objects)} replaced" if result.replaced_objects else ""))

        return result, final_poses
