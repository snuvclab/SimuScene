"""
Proximity Filter module.
Determines which objects should be simulation targets based on proximity.

Supports 3 modes:
  - 'all': All objects are dynamic
  - 'auto': Proximity-based automatic selection
  - 'manual': External JSON specifies dynamic/static objects
"""

import json
from pathlib import Path
from typing import Dict, List, Set, Optional, TYPE_CHECKING
from dataclasses import dataclass, field
import numpy as np

if TYPE_CHECKING:
    from sim_data.mesh_loader import LoadedMesh
    from core.penetration_resolver import AdjustmentResult

GROUND_PROXIMITY_THRESHOLD = 0.30  # 30cm default


@dataclass
class ProximityResult:
    """Result of proximity filtering."""
    iteration_results: List[Set[str]] = field(default_factory=list)
    simulation_targets: Set[str] = field(default_factory=set)
    validly_adjusted: Set[str] = field(default_factory=set)
    near_ground: Set[str] = field(default_factory=set)
    excluded_float_objects: Set[str] = field(default_factory=set)

    def to_dict(self) -> dict:
        return {
            "simulation_targets": list(self.simulation_targets),
            "validly_adjusted": list(self.validly_adjusted),
            "near_ground": list(self.near_ground),
            "excluded_float_objects": list(self.excluded_float_objects),
            "iteration_results": [list(s) for s in self.iteration_results],
            "num_targets": len(self.simulation_targets),
        }


def compute_bbox_corners(bbox_min, bbox_max):
    return np.array([
        [bbox_min[0], bbox_min[1], bbox_min[2]],
        [bbox_min[0], bbox_min[1], bbox_max[2]],
        [bbox_min[0], bbox_max[1], bbox_min[2]],
        [bbox_min[0], bbox_max[1], bbox_max[2]],
        [bbox_max[0], bbox_min[1], bbox_min[2]],
        [bbox_max[0], bbox_min[1], bbox_max[2]],
        [bbox_max[0], bbox_max[1], bbox_min[2]],
        [bbox_max[0], bbox_max[1], bbox_max[2]],
    ])


def compute_bbox_to_plane_distance(bbox_min, bbox_max, plane_normal, plane_point):
    corners = compute_bbox_corners(bbox_min, bbox_max)
    distances = np.dot(corners - plane_point, plane_normal)
    return np.min(distances)


def compute_bbox_to_bbox_distance(bbox1_min, bbox1_max, bbox2_min, bbox2_max):
    gaps = np.zeros(3)
    for i in range(3):
        gap = max(bbox1_min[i] - bbox2_max[i], bbox2_min[i] - bbox1_max[i], 0.0)
        gaps[i] = gap
    return np.linalg.norm(gaps)


class ProximityFilter:
    """
    Filters objects to determine simulation targets.

    Modes:
        'all': All objects are dynamic
        'auto': Proximity-based selection
        'manual': External specification via JSON
    """

    def __init__(
        self,
        mode: str = "auto",
        threshold: float = 0.05,
        max_iterations: int = 3,
        ground_proximity_threshold: float = None,
        sim_targets_json: Optional[Path] = None,
        verbose: bool = True,
    ):
        self.mode = mode
        self.threshold = threshold
        self.max_iterations = max_iterations
        self.ground_proximity_threshold = ground_proximity_threshold or GROUND_PROXIMITY_THRESHOLD
        self.sim_targets_json = sim_targets_json
        self.verbose = verbose

    def _log(self, msg: str):
        if self.verbose:
            print(msg)

    def filter(
        self,
        meshes: List['LoadedMesh'],
        adjustment_results: Optional[Dict[str, 'AdjustmentResult']] = None,
        plane_normal: Optional[np.ndarray] = None,
        plane_point: Optional[np.ndarray] = None,
        static_meshes: Optional[List['LoadedMesh']] = None,
        force_static_names: Optional[Set[str]] = None,
    ) -> ProximityResult:
        """Determine simulation targets.

        Args:
            force_static_names: Set of mesh names that must remain static colliders
                (e.g., Gemini objects). These are never added to simulation_targets.
        """
        if self.mode == "all":
            result = self._filter_all(meshes)
        elif self.mode == "manual":
            result = self._filter_manual(meshes)
        else:  # auto
            assert adjustment_results is not None, "auto mode requires adjustment_results"
            assert plane_normal is not None, "auto mode requires plane_normal"
            assert plane_point is not None, "auto mode requires plane_point"
            result = self._filter_auto(meshes, adjustment_results, plane_normal, plane_point, static_meshes)

        # Remove force-static names from simulation targets (applies to all modes)
        if force_static_names:
            removed = result.simulation_targets & force_static_names
            if removed:
                result.simulation_targets -= removed
                self._log(f"  Force-static (Gemini): removed {sorted(removed)} from dynamic targets")

        return result

    def _filter_all(self, meshes) -> ProximityResult:
        """All objects are dynamic."""
        result = ProximityResult()
        result.simulation_targets = {m.name for m in meshes}
        self._log(f"Selective physics mode: ALL — {len(meshes)} objects dynamic")
        return result

    def _filter_manual(self, meshes) -> ProximityResult:
        """Load simulation targets from external JSON."""
        result = ProximityResult()

        if self.sim_targets_json is None or not Path(self.sim_targets_json).exists():
            self._log("Warning: sim_targets_json not found, falling back to 'all' mode")
            result.simulation_targets = {m.name for m in meshes}
            return result

        with open(self.sim_targets_json, 'r') as f:
            spec = json.load(f)

        all_names = {m.name for m in meshes}
        dynamic = set(spec.get("dynamic", []))
        excluded = set(spec.get("excluded", []))

        result.simulation_targets = dynamic & all_names
        result.excluded_float_objects = excluded & all_names

        self._log(f"Selective physics mode: MANUAL — "
                  f"{len(result.simulation_targets)} dynamic, "
                  f"{len(result.excluded_float_objects)} excluded")
        return result

    def _filter_auto(
        self,
        meshes,
        adjustment_results,
        plane_normal,
        plane_point,
        static_meshes=None,
    ) -> ProximityResult:
        """Proximity-based automatic selection """
        static_meshes = static_meshes or []
        self._log("\n=== Proximity Filtering (Auto) ===")

        result = ProximityResult()
        mesh_by_name = {mesh.name: mesh for mesh in meshes}

        # Classify based on adjustment results
        # All adjusted objects are treated as valid targets
        for name, adj in adjustment_results.items():
            if adj.was_adjusted:
                result.validly_adjusted.add(name)

        simulation_targets = result.validly_adjusted.copy()
        iteration_results = []

        # Iteration 1: Near ground
        near_ground = set()
        for mesh in meshes:
            if mesh.name in simulation_targets or mesh.name in result.excluded_float_objects:
                continue
            bbox_min, bbox_max = self._get_world_bbox(mesh)
            distance = compute_bbox_to_plane_distance(bbox_min, bbox_max, plane_normal, plane_point)
            if distance < self.ground_proximity_threshold:
                near_ground.add(mesh.name)
                continue
            for static_mesh in static_meshes:
                s_min, s_max = self._get_world_bbox(static_mesh)
                if compute_bbox_to_bbox_distance(bbox_min, bbox_max, s_min, s_max) < self.ground_proximity_threshold:
                    near_ground.add(mesh.name)
                    break

        result.near_ground = near_ground.copy()
        simulation_targets |= near_ground
        iteration_results.append(near_ground.copy())

        # Iterations 2-N: Proximity expansion
        for i in range(1, self.max_iterations):
            new_objects = set()
            for mesh in meshes:
                if mesh.name in simulation_targets or mesh.name in result.excluded_float_objects:
                    continue
                bbox_min, bbox_max = self._get_world_bbox(mesh)
                for target_name in simulation_targets:
                    target_mesh = mesh_by_name.get(target_name)
                    if target_mesh is None:
                        continue
                    t_min, t_max = self._get_world_bbox(target_mesh)
                    if compute_bbox_to_bbox_distance(bbox_min, bbox_max, t_min, t_max) < self.threshold:
                        new_objects.add(mesh.name)
                        break
            if not new_objects:
                break
            simulation_targets |= new_objects
            iteration_results.append(new_objects.copy())

        result.simulation_targets = simulation_targets
        result.iteration_results = iteration_results

        self._log(f"Proximity filter: {len(simulation_targets)}/{len(meshes)} targets, "
                  f"{len(result.excluded_float_objects)} excluded")
        return result

    def _get_world_bbox(self, mesh):
        pos = mesh.initial_position
        return mesh.bounding_box_min + pos, mesh.bounding_box_max + pos
