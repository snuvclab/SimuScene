"""
Geometry-based penetration resolution using MuJoCo's contact detection.

Uses mj_forward() (collision detection only, NO physics step) to detect
penetrations and pushes objects apart along contact normals.

This is purely geometric — no forces, no velocities, no simulation.

When force_static_names is provided (e.g., Gemini objects):
  Static objects are never adjusted — they remain at their original positions.
  Only movable (non-static) objects are resolved for penetrations.
"""

import copy
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import numpy as np
import mujoco

from sim_data.mesh_loader import LoadedMesh
from sim_config.physics_config import PhysicsConfig
from sim_config.scene_config import PlaneParams
from mesh.mjcf_builder import MJCFBuilder
from core.proximity_filter import compute_bbox_to_bbox_distance


class CollisionType(Enum):
    NONE = "none"
    GROUND = "ground"
    OBJECT = "object"
    BOTH = "both"


@dataclass
class IterationDiagnostic:
    """Diagnostic info for a single penetration resolution iteration."""
    iteration: int
    num_penetrating_objects: int
    num_adjusted: int
    penetrating_pairs: List[Tuple[str, str, float]]  # (name1, name2, depth)

    def to_dict(self) -> dict:
        return {
            "iteration": self.iteration,
            "num_penetrating_objects": self.num_penetrating_objects,
            "num_adjusted": self.num_adjusted,
            "penetrating_pairs": [
                {"obj1": p[0], "obj2": p[1], "depth": float(p[2])}
                for p in self.penetrating_pairs
            ],
        }


@dataclass
class ResolutionDiagnostic:
    """Full diagnostic of the penetration resolution process."""
    total_iterations_run: int
    converged: bool  # True if all penetrations resolved
    iteration_diagnostics: List[IterationDiagnostic]
    still_penetrating_names: List[str]
    excessive_adjustment_names: List[str]
    physics_disabled_names: List[str]  # union of above two
    all_disabled_reasons: Dict[str, str]  # name -> reason string
    # Post-hoc verification
    verification_contacts: List[Tuple[str, str, float]] = field(default_factory=list)
    verification_max_depth: float = 0.0
    env_priority_adjustment: bool = False

    def to_dict(self) -> dict:
        result = {
            "total_iterations_run": self.total_iterations_run,
            "converged": self.converged,
            "still_penetrating": self.still_penetrating_names,
            "excessive_adjustment": self.excessive_adjustment_names,
            "physics_disabled": self.physics_disabled_names,
            "disabled_reasons": self.all_disabled_reasons,
            "per_iteration": [d.to_dict() for d in self.iteration_diagnostics],
            "verification_contacts": [
                {"obj1": c[0], "obj2": c[1], "depth": float(c[2])}
                for c in self.verification_contacts
            ],
            "verification_max_depth": float(self.verification_max_depth),
        }
        if self.env_priority_adjustment:
            result["env_priority_adjustment"] = True
        return result


@dataclass
class PenetrationContact:
    """Per-object penetration record used during resolution."""

    depth: float
    normal: np.ndarray
    group: str  # env | static | object
    label: str
    is_ground_like: bool
    counts_as_obj_like: bool


@dataclass
class AdjustmentResult:
    """Result of penetration resolution for a single object.

    Consumed downstream by ProximityFilter and ValidityFilter.
    """
    name: str
    was_adjusted: bool
    aligned_with_gravity: bool  # True if adjustment is mostly vertical
    excessive_adjustment: bool  # True if adjustment > threshold
    should_float_but_collided: bool  # Adjusted but not aligned

    # Adjustment details
    adjustment_vector: np.ndarray  # (3,) total displacement
    original_position: np.ndarray  # (3,) position before adjustment
    adjusted_position: np.ndarray  # (3,) position after adjustment
    collision_type: CollisionType
    object_object_adjustment_magnitude: float  # magnitude of object-object part

    # Physics control
    physics_disabled: bool = False  # If True, object is excluded from simulation
    selected_contact_group: Optional[str] = None
    selected_contact_labels: Optional[List[str]] = None

    def to_dict(self) -> dict:
        result = {
            "name": self.name,
            "was_adjusted": self.was_adjusted,
            "aligned_with_gravity": self.aligned_with_gravity,
            "excessive_adjustment": self.excessive_adjustment,
            "should_float_but_collided": self.should_float_but_collided,
            "adjustment_vector": self.adjustment_vector.tolist(),
            "original_position": self.original_position.tolist(),
            "adjusted_position": self.adjusted_position.tolist(),
            "collision_type": self.collision_type.value,
            "object_object_adjustment_magnitude": float(self.object_object_adjustment_magnitude),
            "physics_disabled": self.physics_disabled,
        }
        if self.selected_contact_group is not None:
            result["selected_contact_group"] = self.selected_contact_group
        if self.selected_contact_labels is not None:
            result["selected_contact_labels"] = self.selected_contact_labels
        return result


class PenetrationResolver:
    """
    Resolves initial penetrations between objects using MuJoCo contact detection.

    Algorithm:
    1. Build MuJoCo scene with all objects at initial positions
    2. Call mj_forward() — collision detection without physics
    3. Read data.contact[] for penetrating pairs
    4. Push objects along contact normals
    5. Repeat until no penetrations

    Ground collisions: push along plane normal (up)
    Object-object: push along contact normal (weighted average)

    When force_static_names is provided (e.g., Gemini objects):
      Static objects are never adjusted — they stay at their original positions.
      Only movable objects are resolved for penetrations (static objects act as fixed colliders).
    """

    def __init__(
        self,
        max_iterations: int = 200,
        max_adjustment: float = 0.3,  # meters — mark as excessive above this
        gravity_alignment_threshold_deg: float = 10.0,
        verbose: bool = True,
        resolver_mode: str = "legacy",  # "legacy" or "enhanced"
        resolver_margin: float = 0.01,  # 10mm — only used in enhanced mode
        support_propagation_threshold: float = 0.02,  # 20mm — only used in enhanced mode
        # View-aligned candidate selection; all three default OFF/None.
        # See `core/view_aligned_selection.py`.
        view_aligned: bool = False,
        view_aligned_config: Optional[object] = None,  # ViewAlignedConfig, lazy
        render_ctx: Optional[object] = None,           # RenderContext, lazy
    ):
        self.max_iterations = max_iterations
        self.max_adjustment = max_adjustment
        self.gravity_alignment_threshold_deg = gravity_alignment_threshold_deg
        self.verbose = verbose
        self.resolver_mode = resolver_mode
        self.resolver_margin = resolver_margin
        self.support_propagation_threshold = support_propagation_threshold
        self.view_aligned = view_aligned
        self.view_aligned_config = view_aligned_config
        self.render_ctx = render_ctx

    def _log(self, msg: str):
        if self.verbose:
            print(msg)

    def _get_current_bbox(
        self, mesh: LoadedMesh, mapping: dict, data
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Get world-space AABB for a mesh using its current qpos offset."""
        offset = np.zeros(3)
        if mesh.name in mapping["joint_qposadr"]:
            addr = mapping["joint_qposadr"][mesh.name]
            offset = data.qpos[addr:addr + 3].copy()
        return mesh.bounding_box_min + offset, mesh.bounding_box_max + offset

    def _build_support_graph(
        self,
        meshes: List[LoadedMesh],
        mapping: dict,
        data,
        model,
        up_dir: np.ndarray,
        movable_names: Set[str],
        ground_geom_ids: Set[int],
    ) -> Dict[str, Set[str]]:
        """
        Build support DAG: support_children[A] = {B, C} means A supports B and C.

        Two sources of dependency:
          1. Penetration containment: A and B are penetrating, A is lower (by bbox
             bottom) → B depends on A. When A is pushed, B follows.
          2. Surface support: B's bbox bottom is near A's bbox top, with horizontal
             overlap, and they are NOT penetrating.
        """
        threshold = self.support_propagation_threshold
        support_children: Dict[str, Set[str]] = defaultdict(set)

        # Precompute current bboxes and vertical extents
        bbox_data = {}
        for mesh in meshes:
            if mesh.name not in movable_names:
                continue
            bmin, bmax = self._get_current_bbox(mesh, mapping, data)
            corners = np.array([
                [bmin[0], bmin[1], bmin[2]], [bmin[0], bmin[1], bmax[2]],
                [bmin[0], bmax[1], bmin[2]], [bmin[0], bmax[1], bmax[2]],
                [bmax[0], bmin[1], bmin[2]], [bmax[0], bmin[1], bmax[2]],
                [bmax[0], bmax[1], bmin[2]], [bmax[0], bmax[1], bmax[2]],
            ])
            heights = corners @ up_dir
            bbox_data[mesh.name] = {
                "bmin": bmin, "bmax": bmax,
                "height_min": float(np.min(heights)),  # bottom along up_dir
                "height_max": float(np.max(heights)),  # top along up_dir
            }

        # --- Type 1: Penetration containment ---
        # For penetrating pairs, the lower object (by bbox bottom) is the "base".
        # The higher object follows the base's adjustments.
        penetrating_pairs: Set[frozenset] = set()
        for i in range(data.ncon):
            contact = data.contact[i]
            if contact.dist >= 0:
                continue
            g1, g2 = contact.geom1, contact.geom2
            if g1 in ground_geom_ids or g2 in ground_geom_ids:
                continue
            n1 = mapping["geom_body_map"].get(g1)
            n2 = mapping["geom_body_map"].get(g2)
            if n1 and n2 and n1 in bbox_data and n2 in bbox_data:
                pair = frozenset((n1, n2))
                if pair not in penetrating_pairs:
                    penetrating_pairs.add(pair)
                    # Lower bbox bottom = base, higher = dependent
                    h1 = bbox_data[n1]["height_min"]
                    h2 = bbox_data[n2]["height_min"]
                    if h1 <= h2:
                        support_children[n1].add(n2)
                    else:
                        support_children[n2].add(n1)

        # --- Type 2: Bbox containment ---
        # If B's bbox is inside A's bbox (all axes) and A is lower, B depends on A.
        # Catches objects sitting inside hollow containers (e.g., objects on a table
        # that don't penetrate the table's CoACD hulls).
        contained_pairs: Set[frozenset] = set()
        names = list(bbox_data.keys())
        for i, name_a in enumerate(names):
            da = bbox_data[name_a]
            for j, name_b in enumerate(names):
                if i == j:
                    continue
                pair = frozenset((name_a, name_b))
                if pair in penetrating_pairs or pair in contained_pairs:
                    continue
                db = bbox_data[name_b]

                # Check if B's bbox is inside A's bbox (all 3 axes)
                b_inside_a = np.all(db["bmin"] >= da["bmin"]) and np.all(db["bmax"] <= da["bmax"])
                if not b_inside_a:
                    continue

                # A contains B — A is the base (lower), B is dependent
                contained_pairs.add(pair)
                if da["height_min"] <= db["height_min"]:
                    support_children[name_a].add(name_b)
                else:
                    support_children[name_b].add(name_a)

        # --- Type 3: Surface support ---
        # For remaining pairs: B rests on A if B's bottom is near A's top
        handled_pairs = penetrating_pairs | contained_pairs
        for i, name_a in enumerate(names):
            da = bbox_data[name_a]
            for j, name_b in enumerate(names):
                if i == j:
                    continue

                if frozenset((name_a, name_b)) in handled_pairs:
                    continue

                db = bbox_data[name_b]

                # Check: is B's bottom near A's top? (B rests on A)
                vertical_gap = db["height_min"] - da["height_max"]
                if not (-threshold <= vertical_gap <= threshold):
                    continue

                # Check horizontal overlap (bbox overlap ignoring up_dir component)
                dist = compute_bbox_to_bbox_distance(
                    da["bmin"], da["bmax"], db["bmin"], db["bmax"]
                )
                if dist > threshold:
                    continue

                # B is supported by A (A is below, B's bottom touches A's top)
                support_children[name_a].add(name_b)

        return support_children

    def _propagate_support_delta(
        self,
        name: str,
        delta: np.ndarray,
        support_children: Dict[str, Set[str]],
        mapping: dict,
        data,
        total_adjustments: Dict[str, np.ndarray],
        visited: Optional[Set[str]] = None,
    ):
        """Propagate adjustment delta from a parent to all supported children (recursive)."""
        if visited is None:
            visited = {name}

        for child in support_children.get(name, set()):
            if child in visited:
                continue  # avoid cycles
            visited.add(child)

            if child in mapping["joint_qposadr"]:
                addr = mapping["joint_qposadr"][child]
                data.qpos[addr:addr + 3] += delta
                total_adjustments[child] += delta

            # Recursively propagate to children of children
            self._propagate_support_delta(
                child, delta, support_children, mapping, data,
                total_adjustments, visited,
            )

    def _build_resolver_contact_info(
        self,
        model,
        static_meshes: List[LoadedMesh],
        wall_meshes: Optional[list],
    ) -> Dict[str, object]:
        """Build pre-adjustment-only contact labels without changing runtime mappings."""
        ground_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ground_plane")
        ground_geom_ids = set()
        for gid in range(model.ngeom):
            if model.geom_bodyid[gid] == ground_body_id:
                ground_geom_ids.add(gid)

        wall_body_ids: Dict[int, str] = {}
        for i in range(len(wall_meshes or [])):
            wall_name = f"wall_{i}"
            wall_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, wall_name)
            if wall_body_id >= 0:
                wall_body_ids[wall_body_id] = wall_name

        static_body_ids: Dict[int, str] = {}
        for mesh in static_meshes:
            safe_name = MJCFBuilder._safe_name(mesh.name)
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, safe_name)
            if body_id >= 0:
                static_body_ids[body_id] = mesh.name

        wall_geom_labels: Dict[int, str] = {}
        static_geom_labels: Dict[int, str] = {}
        for gid in range(model.ngeom):
            body_id = model.geom_bodyid[gid]
            if body_id in wall_body_ids:
                wall_geom_labels[gid] = wall_body_ids[body_id]
            elif body_id in static_body_ids:
                static_geom_labels[gid] = static_body_ids[body_id]

        return {
            "ground_geom_ids": ground_geom_ids,
            "wall_geom_labels": wall_geom_labels,
            "static_geom_labels": static_geom_labels,
        }

    def _get_contact_label(
        self,
        geom_id: int,
        mapping: dict,
        resolver_contact_info: Dict[str, object],
    ) -> str:
        """Resolve a human-readable contact label for diagnostics."""
        if geom_id in resolver_contact_info["ground_geom_ids"]:
            return "ground"
        if geom_id in resolver_contact_info["wall_geom_labels"]:
            return resolver_contact_info["wall_geom_labels"][geom_id]
        if geom_id in resolver_contact_info["static_geom_labels"]:
            return resolver_contact_info["static_geom_labels"][geom_id]
        return mapping["geom_body_map"].get(geom_id, "unknown")

    def _append_penetration_contact(
        self,
        penetrations: Dict[str, List[PenetrationContact]],
        target_name: str,
        depth: float,
        normal: np.ndarray,
        group: str,
        label: str,
        is_ground_like: bool,
        counts_as_obj_like: bool,
    ):
        penetrations.setdefault(target_name, []).append(
            PenetrationContact(
                depth=depth,
                normal=normal,
                group=group,
                label=label,
                is_ground_like=is_ground_like,
                counts_as_obj_like=counts_as_obj_like,
            )
        )

    def _select_contacts_for_adjustment(
        self,
        pen_list: List[PenetrationContact],
    ) -> Tuple[str, List[PenetrationContact]]:
        """Pick the highest-priority contact group for this adjustment step."""
        for group in ("env", "static", "object"):
            selected = [pen for pen in pen_list if pen.group == group]
            if selected:
                return group, selected
        return "none", []

    def _collect_penetrations_env_priority(
        self,
        data,
        mapping: dict,
        resolver_contact_info: Dict[str, object],
        movable_names: Set[str],
        force_static_names: Set[str],
        adjustment_order: List[str],
        up_dir: np.ndarray,
    ) -> Dict[str, List[PenetrationContact]]:
        """Collect penetrations using floor/wall/static/object priority."""
        penetrations: Dict[str, List[PenetrationContact]] = {}
        static_geom_labels = resolver_contact_info["static_geom_labels"]
        wall_geom_labels = resolver_contact_info["wall_geom_labels"]
        ground_geom_ids = resolver_contact_info["ground_geom_ids"]

        for i in range(data.ncon):
            contact = data.contact[i]
            if contact.dist >= 0:
                continue

            depth = -contact.dist
            normal = contact.frame[:3].copy()
            g1, g2 = contact.geom1, contact.geom2
            name1 = mapping["geom_body_map"].get(g1)
            name2 = mapping["geom_body_map"].get(g2)

            is_ground1 = g1 in ground_geom_ids
            is_ground2 = g2 in ground_geom_ids
            is_wall1 = g1 in wall_geom_labels
            is_wall2 = g2 in wall_geom_labels
            is_static1 = g1 in static_geom_labels or (name1 in force_static_names if name1 else False)
            is_static2 = g2 in static_geom_labels or (name2 in force_static_names if name2 else False)

            if is_ground1 and name2 and name2 in movable_names:
                self._append_penetration_contact(
                    penetrations, name2, depth, up_dir.copy(),
                    group="env", label="ground",
                    is_ground_like=True, counts_as_obj_like=False,
                )
                continue
            if is_ground2 and name1 and name1 in movable_names:
                self._append_penetration_contact(
                    penetrations, name1, depth, up_dir.copy(),
                    group="env", label="ground",
                    is_ground_like=True, counts_as_obj_like=False,
                )
                continue

            if is_wall1 and name2 and name2 in movable_names:
                self._append_penetration_contact(
                    penetrations, name2, depth, normal.copy(),
                    group="env", label=wall_geom_labels[g1],
                    is_ground_like=True, counts_as_obj_like=False,
                )
                continue
            if is_wall2 and name1 and name1 in movable_names:
                self._append_penetration_contact(
                    penetrations, name1, depth, -normal,
                    group="env", label=wall_geom_labels[g2],
                    is_ground_like=True, counts_as_obj_like=False,
                )
                continue

            if is_static1 and name2 and name2 in movable_names:
                label = static_geom_labels.get(g1, name1 or "static")
                self._append_penetration_contact(
                    penetrations, name2, depth, normal.copy(),
                    group="static", label=label,
                    is_ground_like=False, counts_as_obj_like=True,
                )
                continue
            if is_static2 and name1 and name1 in movable_names:
                label = static_geom_labels.get(g2, name2 or "static")
                self._append_penetration_contact(
                    penetrations, name1, depth, -normal,
                    group="static", label=label,
                    is_ground_like=False, counts_as_obj_like=True,
                )
                continue

            if not name1 or not name2:
                continue

            order1 = adjustment_order.index(name1) if name1 in adjustment_order else -1
            order2 = adjustment_order.index(name2) if name2 in adjustment_order else -1
            if order1 >= order2 and name1 in movable_names:
                self._append_penetration_contact(
                    penetrations, name1, depth, -normal,
                    group="object", label=name2,
                    is_ground_like=False, counts_as_obj_like=True,
                )
            elif name2 in movable_names:
                self._append_penetration_contact(
                    penetrations, name2, depth, normal.copy(),
                    group="object", label=name1,
                    is_ground_like=False, counts_as_obj_like=True,
                )

        return penetrations

    def resolve(
        self,
        meshes: List[LoadedMesh],
        plane: PlaneParams,
        physics_config: PhysicsConfig,
        static_meshes: Optional[List[LoadedMesh]] = None,
        force_static_names: Optional[Set[str]] = None,
        wall_meshes: Optional[list] = None,
        wall_collision_part_paths: Optional[List[List[Path]]] = None,
        env_priority_adjustment: bool = False,
    ) -> Tuple[Dict[str, AdjustmentResult], List[str], ResolutionDiagnostic]:
        """
        Resolve all penetrations in the scene.

        Args:
            meshes: List of LoadedMesh objects
            plane: Ground plane parameters
            physics_config: Physics config (for MuJoCo model building)
            static_meshes: Additional static meshes
            force_static_names: Names of objects that should be treated as static
                colliders (e.g., Gemini objects). These are only adjusted for
                ground penetration, never pushed by other objects.
            env_priority_adjustment: If True, floor/wall contacts are always
                resolved before static/object contacts.

        Returns:
            (adjustment_results, adjustment_order, diagnostic):
                adjustment_results: Dict[name, AdjustmentResult]
                adjustment_order: List of mesh names in processing order
                diagnostic: ResolutionDiagnostic with per-iteration details
        """
        static_meshes = static_meshes or []
        force_static_names = force_static_names or set()
        self._log("\n=== Penetration Resolution (MuJoCo Contact-Based) ===")
        if env_priority_adjustment:
            self._log("  Env-priority adjustment: ON")

        # All meshes are dynamic for resolution (we need to move them)
        all_names = {m.name for m in meshes}
        movable_names = all_names - force_static_names

        if force_static_names:
            self._log(f"  Static (Gemini) objects: {sorted(force_static_names)}")
            self._log(f"  Movable objects: {sorted(movable_names)}")

        # Build scene with all meshes as dynamic (need joints to move them)
        if self.resolver_mode == "enhanced":
            # Use a larger contact margin for the resolver to catch near-penetrations
            # from tight CoACD convex hulls (separate from simulation's margin)
            resolver_config = copy.copy(physics_config)
            resolver_config.margin = max(physics_config.margin, self.resolver_margin)
            self._log(f"  Resolver contact margin: {resolver_config.margin*1000:.0f}mm "
                      f"(sim margin: {physics_config.margin*1000:.0f}mm)")
        else:
            resolver_config = physics_config

        builder = MJCFBuilder(resolver_config, plane)
        model, data, mapping = builder.build(
            meshes,
            dynamic_names=all_names,
            static_meshes=static_meshes,
            wall_collision_part_paths=wall_collision_part_paths,
        )
        resolver_contact_info = self._build_resolver_contact_info(model, static_meshes, wall_meshes)

        # Sort meshes by distance to ground (process bottom-up)
        # Static objects first, then by height
        mesh_by_name = {m.name: m for m in meshes}
        gravity_dir = plane.gravity_direction
        up_dir = -gravity_dir  # opposite of gravity = up

        if self.resolver_mode == "enhanced":
            sort_key_fn = lambda m: np.dot(m.bounding_box_min, up_dir)  # bbox bottom
        else:
            sort_key_fn = lambda m: np.dot(m.center_of_mass, up_dir)  # CoM (original)

        sorted_meshes = sorted(
            meshes,
            key=lambda m: (
                0 if m.name in force_static_names else 1,
                sort_key_fn(m),
            ),
        )
        adjustment_order = [m.name for m in sorted_meshes]

        # Track original positions
        original_positions = {}
        for name in all_names:
            if name in mapping["joint_qposadr"]:
                addr = mapping["joint_qposadr"][name]
                original_positions[name] = data.qpos[addr:addr + 3].copy()

        # Iterative resolution
        total_adjustments = {name: np.zeros(3) for name in all_names}
        obj_obj_adjustments = {name: np.zeros(3) for name in all_names}
        iteration_diagnostics: List[IterationDiagnostic] = []
        ground_geom_ids = resolver_contact_info["ground_geom_ids"]
        selected_contact_groups = {}
        selected_contact_labels = defaultdict(set)
        # Per-object var-pen trigger counter. Used to enforce the "max iter
        # per obj" cap → after N var-pen-triggered iters on the same obj
        # without resolution, we disable var-pen for that obj's remaining
        # iterations and use the weighted-mean path. This bounds the iteration
        # count on heavily occluded objects.
        var_pen_iter_count: Dict[str, int] = defaultdict(int)
        var_pen_capped_logged: Set[str] = set()

        # ── Full resolution for movable objects (static objects are never adjusted) ──
        self._log(f"\n  Full resolution for {'movable' if force_static_names else 'all'} objects")

        iterations_run = 0
        converged = False
        for iteration in range(self.max_iterations):
            iterations_run = iteration + 1
            mujoco.mj_forward(model, data)

            # Build support graph (enhanced mode only)
            if self.resolver_mode == "enhanced":
                support_children = self._build_support_graph(
                    meshes, mapping, data, model, up_dir, movable_names, ground_geom_ids,
                )
                if iteration == 0 and support_children:
                    self._log(f"  Support graph: {dict(support_children)}")
            else:
                support_children = {}

            # Collect penetrations per object (only movable objects)
            if env_priority_adjustment:
                penetrations = self._collect_penetrations_env_priority(
                    data=data,
                    mapping=mapping,
                    resolver_contact_info=resolver_contact_info,
                    movable_names=movable_names,
                    force_static_names=force_static_names,
                    adjustment_order=adjustment_order,
                    up_dir=up_dir,
                )
            else:
                penetrations = {}  # name -> list of (depth, normal, is_ground)

                for i in range(data.ncon):
                    contact = data.contact[i]
                    if contact.dist >= 0:
                        continue  # No penetration (dist<0 = overlap)

                    depth = -contact.dist  # positive value = overlap amount
                    normal = contact.frame[:3].copy()
                    g1, g2 = contact.geom1, contact.geom2

                    name1 = mapping["geom_body_map"].get(g1)
                    name2 = mapping["geom_body_map"].get(g2)

                    is_ground1 = g1 in ground_geom_ids
                    is_ground2 = g2 in ground_geom_ids

                    if is_ground1 and name2 and name2 in movable_names:
                        penetrations.setdefault(name2, []).append((depth, up_dir.copy(), True))
                    elif is_ground2 and name1 and name1 in movable_names:
                        penetrations.setdefault(name1, []).append((depth, up_dir.copy(), True))
                    elif name1 and name2:
                        # Object-object collision
                        n1_static = name1 in force_static_names
                        n2_static = name2 in force_static_names

                        if n1_static and n2_static:
                            continue  # both static, skip
                        elif n1_static:
                            # name1 is static — push name2 away
                            penetrations.setdefault(name2, []).append((depth, normal.copy(), False))
                        elif n2_static:
                            # name2 is static — push name1 away
                            penetrations.setdefault(name1, []).append((depth, -normal, False))
                        else:
                            # Both dynamic — push the one with higher sort order
                            order1 = adjustment_order.index(name1) if name1 in adjustment_order else -1
                            order2 = adjustment_order.index(name2) if name2 in adjustment_order else -1

                            if order1 >= order2 and name1 in movable_names:
                                penetrations.setdefault(name1, []).append((depth, -normal, False))
                            elif name2 in movable_names:
                                penetrations.setdefault(name2, []).append((depth, normal.copy(), False))

            # Collect per-iteration diagnostic: penetrating pairs
            iter_pairs: List[Tuple[str, str, float]] = []
            for i in range(data.ncon):
                contact = data.contact[i]
                if contact.dist >= 0:
                    continue
                g1, g2 = contact.geom1, contact.geom2
                if env_priority_adjustment:
                    n1 = self._get_contact_label(g1, mapping, resolver_contact_info)
                    n2 = self._get_contact_label(g2, mapping, resolver_contact_info)
                else:
                    n1 = mapping["geom_body_map"].get(g1, "ground")
                    n2 = mapping["geom_body_map"].get(g2, "ground")
                iter_pairs.append((n1, n2, -contact.dist))

            if not penetrations:
                iteration_diagnostics.append(IterationDiagnostic(
                    iteration=iteration,
                    num_penetrating_objects=0,
                    num_adjusted=0,
                    penetrating_pairs=[],
                ))
                self._log(f"  Iteration {iteration}: No penetrations — done!")
                converged = True
                break

            # Apply adjustments — process in bottom-up order for correct support propagation
            n_adjusted = 0
            n_propagated = 0
            for name in adjustment_order:
                if name not in penetrations:
                    continue
                pen_list = penetrations[name]
                if name not in mapping["joint_qposadr"]:
                    continue

                # ── View-aligned candidate selection ─────────────────────
                # Gated by `self.view_aligned`. When ≥2 directional clusters
                # are present in pen_list, use silhouette recall in the input
                # + NVS views to pick the cluster whose push direction is most
                # consistent with observed masks. Single-cluster falls through
                # to the existing weighted-mean path with zero added cost.
                used_view_aligned = False
                # Per-obj iter cap: after `max_iter_per_obj` triggers on the
                # same obj, disable var-pen for that obj for the remainder of
                # this resolve() call (fall through to legacy weighted-mean).
                _max_var_pen = (
                    self.view_aligned_config.max_iter_per_obj
                    if (self.view_aligned and self.view_aligned_config is not None)
                    else 0
                )
                _capped = (
                    _max_var_pen > 0
                    and var_pen_iter_count[name] >= _max_var_pen
                )
                if self.view_aligned and _capped:
                    if name not in var_pen_capped_logged:
                        self._log(
                            f"  [var-pen] obj_{name} iter={iteration}: "
                            f"hit max_iter cap ({_max_var_pen}), disabling "
                            f"var-pen for this obj's remaining iters → "
                            f"legacy weighted-mean."
                        )
                        var_pen_capped_logged.add(name)
                if self.view_aligned and not _capped:
                    from core.view_aligned_selection import (   # lazy
                        select_candidate_view_aligned,
                        _cluster_pen_list,
                    )
                    _va_clusters = _cluster_pen_list(
                        pen_list, self.view_aligned_config.cluster_angle_deg
                    )
                    if len(_va_clusters) >= 2:
                        _addr = mapping["joint_qposadr"][name]
                        _addr_xyz = data.qpos[_addr:_addr + 3].copy()
                        try:
                            push_dir, push_amount, has_ground, has_object = \
                                select_candidate_view_aligned(
                                    pen_list=pen_list,
                                    mesh=mesh_by_name[name],
                                    current_qpos_xyz=_addr_xyz,
                                    render_ctx=self.render_ctx,
                                    cfg=self.view_aligned_config,
                                    iteration=iteration,
                                    log_fn=self._log if self.verbose else None,
                                )
                            # env_priority_adjustment debug fields are not
                            # populated by the view-aligned path; as in the
                            # weighted-mean path, leave
                            # selected_contact_groups/labels untouched.
                            used_view_aligned = True
                            var_pen_iter_count[name] += 1
                        except RuntimeError as _e:
                            # Graceful fallback for the "all candidates broken"
                            # case (every candidate's silhouette missed GT mask
                            # → can't pick a meaningful winner). This happens
                            # when penetration depth × push magnitude exceeds
                            # the GT mask extent in every view (e.g., heavily
                            # occluded objects with tiny visible region). Drop
                            # to legacy weighted-mean for this iteration only;
                            # other hard-fail conditions (mask missing,
                            # nvdiffrast crash) propagate as FileNotFoundError
                            # which we do NOT catch here.
                            if "all candidates broken" in str(_e):
                                self._log(
                                    f"  [var-pen] obj_{name} iter={iteration}: "
                                    f"fallback to weighted-mean ({_e})"
                                )
                            else:
                                raise

                if not used_view_aligned:
                    # Compute weighted average push direction
                    total_weight = 0
                    push_vec = np.zeros(3)
                    max_depth = 0
                    has_ground = False
                    has_object = False

                    if env_priority_adjustment:
                        selected_group, selected_pen_list = self._select_contacts_for_adjustment(pen_list)
                        if not selected_pen_list:
                            continue
                        selected_contact_groups[name] = selected_group
                        selected_contact_labels[name].update(pen.label for pen in selected_pen_list)

                        deepest_pen = None
                        for pen in selected_pen_list:
                            weight = pen.depth
                            push_vec += pen.normal * weight
                            total_weight += weight
                            max_depth = max(max_depth, pen.depth)
                            has_ground = has_ground or pen.is_ground_like
                            has_object = has_object or pen.counts_as_obj_like
                            if deepest_pen is None or pen.depth > deepest_pen.depth:
                                deepest_pen = pen

                        if total_weight < 1e-10:
                            continue
                        push_norm = np.linalg.norm(push_vec)
                        if push_norm < 1e-10:
                            push_dir = deepest_pen.normal / np.linalg.norm(deepest_pen.normal)
                        else:
                            push_dir = push_vec / push_norm
                    else:
                        for depth, normal, is_ground in pen_list:
                            weight = depth
                            push_vec += normal * weight
                            total_weight += weight
                            max_depth = max(max_depth, depth)
                            if is_ground:
                                has_ground = True
                            else:
                                has_object = True

                        if total_weight < 1e-10:
                            continue

                        push_dir = push_vec / np.linalg.norm(push_vec)
                    # Push by max_depth + small margin
                    push_amount = max_depth + 0.007  # 7mm margin (2mm + 5mm extra)
                adjustment = push_dir * push_amount

                # Apply
                addr = mapping["joint_qposadr"][name]
                data.qpos[addr:addr + 3] += adjustment
                total_adjustments[name] += adjustment
                if has_object:
                    obj_obj_adjustments[name] += adjustment
                n_adjusted += 1

                # Propagate to supported objects (e.g., book on table moves with table)
                if name in support_children and support_children[name]:
                    children_before = set()
                    for child in support_children[name]:
                        children_before.add(child)
                    self._propagate_support_delta(
                        name, adjustment, support_children, mapping, data,
                        total_adjustments,
                    )
                    n_propagated += len(children_before)

            iteration_diagnostics.append(IterationDiagnostic(
                iteration=iteration,
                num_penetrating_objects=len(penetrations),
                num_adjusted=n_adjusted,
                penetrating_pairs=iter_pairs,
            ))

            if self.verbose and (iteration % 10 == 0 or iteration < 5):
                prop_msg = f", {n_propagated} propagated" if n_propagated > 0 else ""
                self._log(f"  Iteration {iteration}: {len(penetrations)} objects penetrating, "
                          f"{n_adjusted} adjusted{prop_msg}")

        # ── Post-hoc verification: check ALL remaining penetrations ──
        mujoco.mj_forward(model, data)

        # In enhanced mode, build final support graph for child-only disabling
        if self.resolver_mode == "enhanced":
            final_support = self._build_support_graph(
                meshes, mapping, data, model, up_dir, movable_names, ground_geom_ids,
            )
        else:
            final_support = {}

        still_penetrating = set()
        verification_contacts: List[Tuple[str, str, float]] = []
        verification_max_depth = 0.0

        for i in range(data.ncon):
            contact = data.contact[i]
            if contact.dist >= 0:
                continue
            depth = -contact.dist
            g1, g2 = contact.geom1, contact.geom2
            name1 = mapping["geom_body_map"].get(g1)
            name2 = mapping["geom_body_map"].get(g2)
            is_ground1 = g1 in ground_geom_ids
            is_ground2 = g2 in ground_geom_ids

            if env_priority_adjustment:
                label1 = self._get_contact_label(g1, mapping, resolver_contact_info)
                label2 = self._get_contact_label(g2, mapping, resolver_contact_info)
            else:
                label1 = name1 or "ground"
                label2 = name2 or "ground"
            verification_contacts.append((label1, label2, depth))
            verification_max_depth = max(verification_max_depth, depth)

            # Flag object-object penetrations for movable objects
            if not is_ground1 and not is_ground2:
                if self.resolver_mode == "enhanced":
                    # Only disable the child (dependent), not the parent (base).
                    # Disabling a parent would break all its children.
                    if name1 and name2 and name1 in movable_names and name2 in movable_names:
                        n1_is_child_of_n2 = name1 in final_support.get(name2, set())
                        n2_is_child_of_n1 = name2 in final_support.get(name1, set())
                        if n1_is_child_of_n2:
                            still_penetrating.add(name1)
                        elif n2_is_child_of_n1:
                            still_penetrating.add(name2)
                        else:
                            still_penetrating.add(name1)
                            still_penetrating.add(name2)
                else:
                    # Disable both objects in the pair
                    if name1 and name1 in movable_names:
                        still_penetrating.add(name1)
                    if name2 and name2 in movable_names:
                        still_penetrating.add(name2)

        # Log verification summary
        if self.resolver_mode == "enhanced":
            if verification_contacts:
                self._log(f"\n  ── Post-hoc verification ──")
                self._log(f"  Remaining contacts: {len(verification_contacts)}, "
                          f"max depth: {verification_max_depth*1000:.1f}mm")
                for c1, c2, d in verification_contacts:
                    self._log(f"    ⚠️  {c1} ↔ {c2}: {d*1000:.1f}mm")
            else:
                self._log(f"\n  ✓ Post-hoc verification: no remaining penetrations")

        if still_penetrating:
            self._log(f"\n  ⚠️  Unresolved object-object penetrations: {still_penetrating}")
            self._log(f"  These objects will be excluded from simulation.")

        if self.resolver_mode == "enhanced":
            # Verify qpos matches expected adjusted positions
            for name in all_names:
                if name in mapping["joint_qposadr"]:
                    addr = mapping["joint_qposadr"][name]
                    qpos_pos = data.qpos[addr:addr + 3]
                    expected = original_positions.get(name, np.zeros(3)) + total_adjustments.get(name, np.zeros(3))
                    pos_err = np.linalg.norm(qpos_pos - expected)
                    if pos_err > 1e-6:
                        self._log(f"  ⚠️  Position mismatch for {name}: "
                                  f"qpos={qpos_pos}, expected={expected}, err={pos_err:.6f}m")

        # Build results
        results = {}
        for mesh in meshes:
            name = mesh.name
            adj_vec = total_adjustments.get(name, np.zeros(3))
            adj_magnitude = np.linalg.norm(adj_vec)
            obj_obj_mag = np.linalg.norm(obj_obj_adjustments.get(name, np.zeros(3)))

            was_adjusted = adj_magnitude > 1e-6
            excessive = obj_obj_mag > self.max_adjustment

            # Check gravity alignment
            aligned_with_gravity = True
            if was_adjusted and adj_magnitude > 1e-6:
                angle_to_up = np.degrees(np.arccos(
                    np.clip(np.dot(adj_vec / adj_magnitude, up_dir), -1, 1)
                ))
                aligned_with_gravity = angle_to_up < self.gravity_alignment_threshold_deg

            should_float = was_adjusted and not aligned_with_gravity and not excessive

            # Determine collision type
            collision_type = CollisionType.NONE
            if name in total_adjustments:
                has_ground_adj = np.linalg.norm(total_adjustments[name] - obj_obj_adjustments.get(name, np.zeros(3))) > 1e-6
                has_obj_adj = obj_obj_mag > 1e-6
                if has_ground_adj and has_obj_adj:
                    collision_type = CollisionType.BOTH
                elif has_ground_adj:
                    collision_type = CollisionType.GROUND
                elif has_obj_adj:
                    collision_type = CollisionType.OBJECT

            orig_pos = original_positions.get(name, mesh.initial_position.copy())
            adj_pos = orig_pos + adj_vec

            # Static objects are never disabled by penetration resolution
            is_disabled = False
            if name in movable_names:
                is_disabled = excessive or (name in still_penetrating)

            results[name] = AdjustmentResult(
                name=name,
                was_adjusted=was_adjusted,
                aligned_with_gravity=aligned_with_gravity,
                excessive_adjustment=excessive,
                should_float_but_collided=should_float,
                adjustment_vector=adj_vec,
                original_position=orig_pos,
                adjusted_position=adj_pos,
                collision_type=collision_type,
                object_object_adjustment_magnitude=obj_obj_mag,
                physics_disabled=is_disabled,
                selected_contact_group=selected_contact_groups.get(name) if env_priority_adjustment else None,
                selected_contact_labels=sorted(selected_contact_labels[name]) if env_priority_adjustment and selected_contact_labels.get(name) else None,
            )

            if was_adjusted:
                disabled_reason = ""
                if name in still_penetrating:
                    disabled_reason = " [DISABLED: unresolved penetration]"
                elif excessive:
                    disabled_reason = " [DISABLED: excessive adjustment]"
                static_label = " [STATIC]" if name in force_static_names else ""
                self._log(f"  {name}{static_label}: adjusted {adj_magnitude:.4f}m "
                          f"(obj-obj: {obj_obj_mag:.4f}m, "
                          f"aligned: {aligned_with_gravity}, "
                          f"excessive: {excessive}, "
                          f"type: {collision_type.value}){disabled_reason}")

        self._log(f"\nPenetration resolution complete: "
                  f"{sum(1 for r in results.values() if r.was_adjusted)}/{len(results)} objects adjusted")

        # Build diagnostic
        excessive_names = [n for n, r in results.items() if r.excessive_adjustment and n in movable_names]
        disabled_names = [n for n, r in results.items() if r.physics_disabled]
        disabled_reasons = {}
        for name in disabled_names:
            if name in still_penetrating and results[name].excessive_adjustment:
                disabled_reasons[name] = "unresolved_penetration + excessive_adjustment"
            elif name in still_penetrating:
                disabled_reasons[name] = "unresolved_penetration"
            else:
                disabled_reasons[name] = f"excessive_adjustment (obj-obj: {results[name].object_object_adjustment_magnitude:.4f}m > {self.max_adjustment}m)"

        diagnostic = ResolutionDiagnostic(
            total_iterations_run=iterations_run,
            converged=converged,
            iteration_diagnostics=iteration_diagnostics,
            physics_disabled_names=sorted(disabled_names),
            still_penetrating_names=sorted(still_penetrating),
            excessive_adjustment_names=sorted(excessive_names),
            all_disabled_reasons=disabled_reasons,
            verification_contacts=verification_contacts,
            verification_max_depth=verification_max_depth,
            env_priority_adjustment=env_priority_adjustment,
        )

        # Stitch per-object var-pen iter grids into a 2fps video for trend
        # inspection. Skipped silently if no grids exist (e.g., flag OFF or
        # no multi-cluster trigger occurred for any object).
        if (
            self.view_aligned
            and self.view_aligned_config is not None
            and getattr(self.view_aligned_config, "debug_dir", None) is not None
        ):
            from core.view_aligned_selection import stitch_object_iter_video  # lazy
            base_dir = Path(self.view_aligned_config.debug_dir)
            if base_dir.exists():
                for mesh in meshes:
                    obj_dir = base_dir / mesh.name
                    if not obj_dir.exists():
                        continue
                    try:
                        out_mp4 = stitch_object_iter_video(obj_dir, fps=2)
                        if out_mp4 is not None:
                            self._log(f"  [var-pen] stitched {out_mp4}")
                    except Exception as e:
                        self._log(
                            f"  [var-pen] stitching failed for {mesh.name}: {e}"
                        )

        return results, adjustment_order, diagnostic
