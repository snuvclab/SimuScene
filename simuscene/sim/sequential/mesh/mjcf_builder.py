"""
Programmatic MJCF scene builder using MuJoCo's MjSpec API.
Builds MuJoCo models from LoadedMesh objects and physics config.

VLM physics integration (optional, off with --no-vlm-physics):
- When a LoadedMesh carries `physical_properties` (from the optional VLM physical-properties step),
  we override mass (dynamic only) and per-geom friction at body-build time.
- MuJoCo computes pair-contact friction as the elementwise MAX of the two
  geoms' friction vectors, UNLESS one geom has a higher `priority` attribute
  (in which case that geom's friction wins outright). To make VLM friction
  actually take effect against floor/wall, VLM-override geoms get priority=1
  by default; this can be toggled off via `vlm_friction_priority=False` so
  pair-max is preserved (useful when preserving mode-specific floor/wall
  friction is more important, e.g. gravity-alignment phase).
- Ref: https://mujoco.readthedocs.io/en/stable/computation/index.html and
       https://mujoco.readthedocs.io/en/latest/XMLreference.html#geom-priority
"""

from pathlib import Path
import re
from typing import Dict, List, Optional, Set, Tuple
import numpy as np
import mujoco
import trimesh

from sim_data.mesh_loader import LoadedMesh
from sim_config.physics_config import PhysicsConfig
from sim_config.scene_config import PlaneParams
from core.wall_hang_utils import WallHangConstraint


# Hard clamp range for VLM-estimated mass_kg. Floor prevents degenerate inertia;
# ceiling is generous enough for heavy furniture (stone/concrete/steel).
VLM_MASS_MIN_KG = 0.1
VLM_MASS_MAX_KG = 500.0


def _vlm_friction_5vec_from_props(props: dict) -> Optional[List[float]]:
    """Read VLM friction and pad to MuJoCo 5-vec [slide1, slide2, spin, roll1, roll2].

    Uses `mujoco_material.condim3_contact_friction = [mu, mu]` as the canonical
    slide coefficients and fills spin/roll from condim6 if present — else from
    `mujoco_material.geom_friction = [mu, spin, roll]`. MuJoCo reads only the
    prefix relevant to the scene's condim, so a length-5 is always safe.
    """
    try:
        mat = props.get("mujoco_material") or {}
        # Prefer condim3 pair for tangent (isotropic slide).
        slide = mat.get("condim3_contact_friction")
        if isinstance(slide, (list, tuple)) and len(slide) >= 2:
            slide1, slide2 = float(slide[0]), float(slide[1])
        else:
            # Fallback to geom_friction[0] as isotropic slide.
            gf = mat.get("geom_friction")
            if not (isinstance(gf, (list, tuple)) and len(gf) >= 1):
                return None
            slide1 = slide2 = float(gf[0])

        # Spin + roll from condim6 (preferred) or geom_friction tail.
        spin = 0.005
        roll1 = roll2 = 0.0001
        c6 = mat.get("condim6_contact_friction")
        if isinstance(c6, (list, tuple)) and len(c6) >= 5:
            spin = float(c6[2])
            roll1, roll2 = float(c6[3]), float(c6[4])
        else:
            gf = mat.get("geom_friction")
            if isinstance(gf, (list, tuple)) and len(gf) >= 3:
                spin = float(gf[1])
                roll1 = roll2 = float(gf[2])
        return [slide1, slide2, spin, roll1, roll2]
    except Exception:
        return None


def _apply_vlm_geom_overrides(geom, friction_5vec: Optional[List[float]], priority: Optional[int]) -> None:
    """Set friction + priority on a newly added MjSpec geom if overrides given.

    NOTE: `_vlm_friction_5vec_from_props` returns 5 elements
    [slide1, slide2, spin, roll1, roll2], but the MjsGeom.friction binding
    requires `[3, 1]`
    (slide, torsional, rolling). Truncate accordingly. `slide2` (anisotropic
    second tangent) is dropped — VLM-derived friction is isotropic
    (slide1==slide2 by construction), so this is lossless. roll2 is also
    dropped — MuJoCo treats the single rolling coefficient isotropically.
    """
    if friction_5vec is not None:
        try:
            friction_3vec = [float(friction_5vec[0]),
                             float(friction_5vec[2]),
                             float(friction_5vec[3])]
            geom.friction = friction_3vec
        except Exception as e:
            print(f"  [vlm_phys] WARN: failed to set geom.friction={friction_5vec}: {e}")
    if priority is not None:
        try:
            geom.priority = int(priority)
        except Exception as e:
            print(f"  [vlm_phys] WARN: failed to set geom.priority={priority}: {e}")


class MJCFBuilder:
    """
    Builds MuJoCo models programmatically from mesh data.

    Usage:
        builder = MJCFBuilder(physics_config, plane)
        model, data, mapping = builder.build(meshes, dynamic_names, static_names)
    """

    def __init__(
        self,
        physics_config: PhysicsConfig,
        plane: PlaneParams,
        vlm_friction_priority: bool = True,
    ):
        self.config = physics_config
        self.plane = plane
        # When True (default), VLM-friction geoms are emitted with priority=1
        # so their friction dominates pair-max with floor/wall. Disable for
        # mode-preserving experiments (see module docstring).
        self.vlm_friction_priority = vlm_friction_priority
        self._collision_mesh_info_cache: Dict[Path, Dict[str, np.ndarray | float | int | str | bool]] = {}
        # Per-run VLM physics summary (populated during build()).
        self._vlm_phys_stats: Dict[str, object] = {
            "total_dynamic": 0,
            "loaded_dynamic": 0,
            "mass_values": [],
            "tangent_mu_values": [],
            "clamped_count": 0,
            "static_with_json": 0,
        }

    def build(
        self,
        meshes: List[LoadedMesh],
        dynamic_names: Optional[Set[str]] = None,
        static_names: Optional[Set[str]] = None,
        excluded_names: Optional[Set[str]] = None,
        static_meshes: Optional[List[LoadedMesh]] = None,
        wall_collision_part_paths: Optional[List[List[Path]]] = None,
        wall_hang_constraints: Optional[List[WallHangConstraint]] = None,
    ) -> Tuple[mujoco.MjModel, mujoco.MjData, Dict]:
        """
        Build a complete MuJoCo scene.

        Args:
            meshes: List of LoadedMesh objects to include
            dynamic_names: Set of object names that should have free joints (dynamic)
                          If None, all meshes are dynamic.
            static_names: Set of object names that should be static (no joint)
            excluded_names: Set of object names to completely exclude
            static_meshes: Additional static meshes (e.g., background objects)
            wall_collision_part_paths: Per-wall collision proxy OBJ parts

        Returns:
            (model, data, mapping) where mapping contains:
                - body_ids: Dict[name, int]
                - joint_ids: Dict[name, int]
                - joint_qposadr: Dict[name, int]
                - joint_dofadr: Dict[name, int]
                - geom_body_map: Dict[geom_id, body_name]
        """
        static_meshes = static_meshes or []
        excluded_names = excluded_names or set()

        # If dynamic_names is None, all are dynamic
        if dynamic_names is None:
            dynamic_names = {m.name for m in meshes} - excluded_names

        if static_names is None:
            static_names = {m.name for m in meshes} - dynamic_names - excluded_names
        force_shell_inertia = False
        force_primitive_asset_names: Set[str] = set()
        disabled_asset_names: Set[str] = set()
        last_error: Optional[Exception] = None
        wall_hung_names = set()

        while True:
            spec, wall_hung_names = self._build_spec(
                meshes=meshes,
                dynamic_names=dynamic_names,
                excluded_names=excluded_names,
                static_meshes=static_meshes,
                wall_collision_part_paths=wall_collision_part_paths,
                wall_hang_constraints=wall_hang_constraints,
                force_shell_inertia=force_shell_inertia,
                force_primitive_asset_names=force_primitive_asset_names,
                disabled_asset_names=disabled_asset_names,
            )
            try:
                model = spec.compile()
                break
            except ValueError as e:
                last_error = e
                err = str(e)
                if "mesh volume is too small" in err and not force_shell_inertia:
                    print(f"  [WARN] {e}")
                    print("  [WARN] Retrying with shell inertia for thin mesh parts")
                    force_shell_inertia = True
                    continue
                problematic_asset = self._parse_problem_mesh_name(err)
                if "qhull error" in err and problematic_asset and problematic_asset not in disabled_asset_names:
                    print(f"  [WARN] {e}")
                    print(f"  [WARN] Retrying with collision disabled for problematic part: {problematic_asset}")
                    disabled_asset_names.add(problematic_asset)
                    continue
                raise
        data = mujoco.MjData(model)

        # Set initial positions for dynamic bodies via qpos
        for mesh in meshes:
            if mesh.name in excluded_names:
                continue
            if mesh.name not in dynamic_names:
                continue
            self._set_initial_pose(model, data, mesh)

        # Forward kinematics to compute initial state
        mujoco.mj_forward(model, data)

        # Zero all velocities and accelerations after mj_forward().
        # mj_forward() computes constraint forces from any residual penetrations;
        # without this reset, the first mj_step() applies those forces and can
        # launch objects in non-gravity directions.
        data.qvel[:] = 0
        data.qacc[:] = 0
        data.qacc_warmstart[:] = 0

        # Build mapping
        mapping = self._build_mapping(model, meshes, static_meshes, dynamic_names, excluded_names)
        mapping["wall_hung_names"] = wall_hung_names

        self._emit_vlm_physics_summary()

        return model, data, mapping

    def _emit_vlm_physics_summary(self) -> None:
        """Print a single-line per-run summary of VLM physics application."""
        s = self._vlm_phys_stats
        total = int(s.get("total_dynamic", 0))
        loaded = int(s.get("loaded_dynamic", 0))
        masses = s.get("mass_values") or []
        mus = s.get("tangent_mu_values") or []
        clamped = int(s.get("clamped_count", 0))
        static_with_json = int(s.get("static_with_json", 0))

        if total == 0 and loaded == 0 and not mus:
            print(f"  [vlm_phys] summary: no dynamic bodies built (mode=build)")
            return

        mass_part = "n/a"
        if masses:
            mass_part = f"{min(masses):.2f}-{max(masses):.2f}kg"
        mu_part = "n/a"
        if mus:
            mu_part = f"{min(mus):.2f}-{max(mus):.2f}"
        print(
            f"  [vlm_phys] summary: loaded {loaded}/{total} dynamic "
            f"(mass {mass_part}, tangent μ {mu_part}), "
            f"clamped={clamped}, static+JSON={static_with_json}, "
            f"priority={'on' if self.vlm_friction_priority else 'off'}"
        )

    def _build_spec(
        self,
        meshes: List[LoadedMesh],
        dynamic_names: Set[str],
        excluded_names: Set[str],
        static_meshes: List[LoadedMesh],
        wall_collision_part_paths: Optional[List[List[Path]]],
        wall_hang_constraints: Optional[List[WallHangConstraint]],
        force_shell_inertia: bool,
        force_primitive_asset_names: Set[str],
        disabled_asset_names: Set[str],
    ) -> Tuple[mujoco.MjSpec, Set[str]]:
        spec = mujoco.MjSpec()

        total_geoms = sum(
            len(m.convex_part_paths) if m.convex_part_paths else 1
            for m in meshes if m.name not in excluded_names
        )
        total_geoms += sum(
            len(m.convex_part_paths) if m.convex_part_paths else 1
            for m in static_meshes
        )
        total_geoms += sum(len(parts) for parts in (wall_collision_part_paths or []))
        est_contacts = max(10000, total_geoms * 50)
        spec.nconmax = est_contacts
        spec.njmax = est_contacts * 4
        spec.memory = max(100_000_000, total_geoms * 500_000)

        spec.visual.global_.offwidth = 1920
        spec.visual.global_.offheight = 1080

        spec.option.timestep = self.config.dt
        spec.option.solver = self.config.solver
        spec.option.iterations = self.config.solver_iterations
        spec.option.tolerance = self.config.solver_tolerance
        spec.option.integrator = self.config.integrator
        spec.option.cone = self.config.cone
        spec.option.noslip_iterations = self.config.noslip_iterations

        gravity_dir = self.plane.gravity_direction
        gravity_vec = gravity_dir * self.config.gravity_magnitude
        spec.option.gravity = gravity_vec.tolist()

        default = spec.default
        default.geom.solref = self.config.solref
        default.geom.solimp = self.config.solimp
        default.geom.friction = self.config.friction
        default.geom.condim = self.config.condim
        default.geom.margin = self.config.margin

        self._add_ground_plane(spec)

        wall_collision_part_paths = wall_collision_part_paths or []
        for i, part_paths in enumerate(wall_collision_part_paths):
            self._add_wall_body(
                spec,
                wall_index=i,
                part_paths=part_paths,
                force_primitive_asset_names=force_primitive_asset_names,
                disabled_asset_names=disabled_asset_names,
            )

        wall_hung_names_set = {c.mesh_name for c in wall_hang_constraints} if wall_hang_constraints else set()
        for mesh in meshes:
            if mesh.name in excluded_names:
                continue
            is_dynamic = mesh.name in dynamic_names
            is_wall_hung = mesh.name in wall_hung_names_set
            self._add_mesh_body(
                spec,
                mesh,
                is_dynamic,
                is_wall_hung=is_wall_hung,
                force_primitive_asset_names=force_primitive_asset_names,
                disabled_asset_names=disabled_asset_names,
            )

        for mesh in static_meshes:
            self._add_mesh_body(
                spec,
                mesh,
                is_dynamic=False,
                force_primitive_asset_names=force_primitive_asset_names,
                disabled_asset_names=disabled_asset_names,
            )

        wall_hung_names = set()
        if wall_hang_constraints:
            for i, whc in enumerate(wall_hang_constraints):
                safe_name = self._safe_name(whc.mesh_name)
                eq = spec.add_equality()
                eq.type = mujoco.mjtEq.mjEQ_CONNECT
                eq.name = f"hang_{safe_name}_{i}"
                eq.name1 = safe_name
                eq.name2 = whc.wall_body_name
                eq.objtype = mujoco.mjtObj.mjOBJ_BODY
                eq.data = [
                    *whc.anchor_body1.tolist(),
                    *whc.anchor_body2.tolist(),
                    0, 0, 0, 0, 0,
                ]
                eq.solref = [0.002, 1.0]
                wall_hung_names.add(whc.mesh_name)

        if force_shell_inertia:
            for mesh_spec in spec.meshes:
                mesh_spec.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL

        return spec, wall_hung_names

    def _add_ground_plane(self, spec: mujoco.MjSpec):
        """Add ground plane to scene."""
        normal = self.plane.normal
        point = self.plane.point

        # Compute orientation quaternion for the plane
        # MuJoCo plane geom has normal along +Z by default
        # We need to rotate it to match our plane normal
        z_axis = np.array([0.0, 0.0, 1.0])
        quat = self._rotation_between_vectors(z_axis, normal)

        ground_body = spec.worldbody.add_body(name="ground_plane")
        ground_body.pos = point.tolist()
        ground_body.quat = quat.tolist()
        ground_body.add_geom(
            name="ground_geom",
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=[50.0, 50.0, 0.01],  # half-sizes
            contype=1,
            conaffinity=1,
        )

    def _add_wall_body(
        self,
        spec: mujoco.MjSpec,
        wall_index: int,
        part_paths: List[Path],
        force_primitive_asset_names: Optional[Set[str]] = None,
        disabled_asset_names: Optional[Set[str]] = None,
    ):
        """Add a wall as a static collision body.

        Wall collision is represented as one or more static convex proxy parts.
        """
        name = f"wall_{wall_index}"

        # Static body (no freejoint, no mass)
        body = spec.worldbody.add_body(name=name)
        body.pos = [0, 0, 0]
        body.quat = [1, 0, 0, 0]
        for i, part_path in enumerate(part_paths):
            mesh_asset_name = f"{name}_part{i}"
            self._add_collision_part_geom(
                spec=spec,
                body=body,
                geom_name=f"{name}_geom{i}",
                mesh_asset_name=mesh_asset_name,
                mesh_path=part_path,
                force_primitive=mesh_asset_name in (force_primitive_asset_names or set()),
                disabled_asset=mesh_asset_name in (disabled_asset_names or set()),
                owner_name=name,
            )

    def _add_mesh_body(
        self,
        spec: mujoco.MjSpec,
        mesh: LoadedMesh,
        is_dynamic: bool,
        is_wall_hung: bool = False,
        force_primitive_asset_names: Optional[Set[str]] = None,
        disabled_asset_names: Optional[Set[str]] = None,
    ) -> List[str]:
        """
        Add a mesh body with convex decomposition geoms.

        Returns:
            List of geom names added
        """
        geom_names = []
        safe_name = self._safe_name(mesh.name)

        if is_dynamic:
            body = spec.worldbody.add_body(name=safe_name)
            # Initial pose set via qpos after compilation
            body.pos = [0, 0, 0]
            body.quat = [1, 0, 0, 0]
            body.add_freejoint(name=f"{safe_name}_joint")
        else:
            # Static body: attach directly to worldbody
            # Use mesh.initial_position (not hardcoded origin) so that any
            # adjustment from the penetration resolver is preserved.
            body = spec.worldbody.add_body(name=safe_name)
            body.pos = mesh.initial_position.tolist()
            body.quat = mesh.initial_rotation.tolist()

        # Resolve VLM friction override (applies to dynamic AND static geoms).
        vlm_friction_5vec: Optional[List[float]] = None
        if mesh.physical_properties is not None:
            vlm_friction_5vec = _vlm_friction_5vec_from_props(mesh.physical_properties)
            # Track tangent μ for per-run summary (float or NaN).
            if vlm_friction_5vec is not None:
                self._vlm_phys_stats["tangent_mu_values"].append(float(vlm_friction_5vec[0]))
            if not is_dynamic:
                # Static body carries JSON too (it may later flip to dynamic
                # across experiment iterations). Friction override still meaningful.
                self._vlm_phys_stats["static_with_json"] += 1

        # Add mass/inertia for dynamic bodies
        if is_dynamic:
            self._vlm_phys_stats["total_dynamic"] += 1

            # Compute realistic mass from bounding box volume (density ~500 kg/m³)
            bbox_size = mesh.bounding_box_size
            volume = float(np.prod(bbox_size))
            density = 500.0  # kg/m³ (wood-like)
            mass = max(0.5, min(50.0, density * volume))

            # Wall-hung objects: 5x heavier for stronger gravity torque → faster settle
            if is_wall_hung:
                mass = mass * 5.0

            # VLM mass override (mass_kg). Clamp + warn so a wild VLM value
            # does not silently overwrite the simulation mass scale.
            if mesh.physical_properties is not None:
                raw_mass = mesh.physical_properties.get("mass_kg", None)
                if isinstance(raw_mass, (int, float)) and raw_mass > 0:
                    clamped = max(VLM_MASS_MIN_KG, min(VLM_MASS_MAX_KG, float(raw_mass)))
                    if abs(clamped - float(raw_mass)) > 1e-9:
                        print(
                            f"  [vlm_phys] {mesh.name}: clamped VLM mass "
                            f"{float(raw_mass):.2f}kg → {clamped:.2f}kg "
                            f"(range [{VLM_MASS_MIN_KG},{VLM_MASS_MAX_KG}])"
                        )
                        self._vlm_phys_stats["clamped_count"] += 1
                    mass = clamped
                    self._vlm_phys_stats["loaded_dynamic"] += 1
                    self._vlm_phys_stats["mass_values"].append(mass)

            # Compute inertia from bounding box (solid cuboid approximation)
            # I_xx = m/12 * (h² + d²), etc.
            sx, sy, sz = float(bbox_size[0]), float(bbox_size[1]), float(bbox_size[2])
            ixx = mass / 12.0 * (sy**2 + sz**2)
            iyy = mass / 12.0 * (sx**2 + sz**2)
            izz = mass / 12.0 * (sx**2 + sy**2)
            # Clamp to avoid near-zero inertia
            min_inertia = mass * 0.001
            ixx = max(ixx, min_inertia)
            iyy = max(iyy, min_inertia)
            izz = max(izz, min_inertia)

            body.mass = mass
            body.inertia = [ixx, iyy, izz]
            body.ipos = mesh.center_of_mass.tolist()

        # Add convex decomposition geoms
        if mesh.convex_part_paths and len(mesh.convex_part_paths) > 0:
            for i, part_path in enumerate(mesh.convex_part_paths):
                part_mesh_name = f"{safe_name}_part{i}"
                geom_name = f"{safe_name}_geom{i}"
                self._add_collision_part_geom(
                    spec=spec,
                    body=body,
                    geom_name=geom_name,
                    mesh_asset_name=part_mesh_name,
                    mesh_path=part_path,
                    force_primitive=part_mesh_name in (force_primitive_asset_names or set()),
                    disabled_asset=part_mesh_name in (disabled_asset_names or set()),
                    owner_name=mesh.name,
                    friction_override=vlm_friction_5vec,
                    priority_override=1 if (vlm_friction_5vec is not None and self.vlm_friction_priority) else None,
                )
                if part_mesh_name not in (disabled_asset_names or set()):
                    geom_names.append(geom_name)
        else:
            # Fallback: use single OBJ (MuJoCo will compute convex hull)
            obj_path = mesh.obj_path
            if obj_path is None:
                from mesh.converter import convert_glb_to_obj
                obj_path = convert_glb_to_obj(mesh.glb_path)

            mesh_asset_name = f"{safe_name}_mesh"
            geom_name = f"{safe_name}_geom0"
            self._add_collision_part_geom(
                spec=spec,
                body=body,
                geom_name=geom_name,
                mesh_asset_name=mesh_asset_name,
                mesh_path=obj_path,
                force_primitive=mesh_asset_name in (force_primitive_asset_names or set()),
                disabled_asset=mesh_asset_name in (disabled_asset_names or set()),
                owner_name=mesh.name,
                friction_override=vlm_friction_5vec,
                priority_override=1 if (vlm_friction_5vec is not None and self.vlm_friction_priority) else None,
            )
            if mesh_asset_name not in (disabled_asset_names or set()):
                geom_names.append(geom_name)

        return geom_names

    def _set_initial_pose(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        mesh: LoadedMesh,
    ):
        """Set initial pose for a dynamic body via its free joint qpos."""
        safe_name = self._safe_name(mesh.name)
        joint_name = f"{safe_name}_joint"

        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            return

        addr = model.jnt_qposadr[joint_id]
        # Position (GLB vertices are in world space, initial_position is [0,0,0])
        data.qpos[addr:addr + 3] = mesh.initial_position
        # Quaternion wxyz
        data.qpos[addr + 3:addr + 7] = mesh.initial_rotation

    def _build_mapping(
        self,
        model: mujoco.MjModel,
        meshes: List[LoadedMesh],
        static_meshes: List[LoadedMesh],
        dynamic_names: Set[str],
        excluded_names: Set[str],
    ) -> Dict:
        """Build name-to-ID mappings for the compiled model."""
        body_ids = {}
        joint_ids = {}
        joint_qposadr = {}
        joint_dofadr = {}
        geom_body_map = {}

        all_meshes = list(meshes) + list(static_meshes)

        for mesh in all_meshes:
            if mesh.name in excluded_names:
                continue

            safe_name = self._safe_name(mesh.name)
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, safe_name)
            if body_id >= 0:
                body_ids[mesh.name] = body_id

            if mesh.name in dynamic_names:
                joint_name = f"{safe_name}_joint"
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
                if jid >= 0:
                    joint_ids[mesh.name] = jid
                    joint_qposadr[mesh.name] = model.jnt_qposadr[jid]
                    joint_dofadr[mesh.name] = model.jnt_dofadr[jid]

        # Build geom -> body name mapping
        for geom_id in range(model.ngeom):
            body_id = model.geom_bodyid[geom_id]
            for name, bid in body_ids.items():
                if bid == body_id:
                    geom_body_map[geom_id] = name
                    break

        return {
            "body_ids": body_ids,
            "joint_ids": joint_ids,
            "joint_qposadr": joint_qposadr,
            "joint_dofadr": joint_dofadr,
            "geom_body_map": geom_body_map,
        }

    def _add_collision_part_geom(
        self,
        spec: mujoco.MjSpec,
        body,
        geom_name: str,
        mesh_asset_name: str,
        mesh_path: Path,
        force_primitive: bool,
        disabled_asset: bool,
        owner_name: str,
        friction_override: Optional[List[float]] = None,
        priority_override: Optional[int] = None,
    ):
        if disabled_asset:
            print(f"  [WARN] {owner_name}: disabling collision for {mesh_asset_name} after qhull failure")
            return
        mesh_info = self._get_collision_mesh_info(mesh_path)
        use_primitive = force_primitive or not mesh_info["is_mujoco_mesh_safe"]
        if use_primitive:
            size = np.maximum(
                np.asarray(mesh_info["half_extents"], dtype=np.float64),
                self._minimum_box_half_extents(),
            )
            reason = "forced retry" if force_primitive else str(mesh_info["reason"])
            print(
                f"  [WARN] {owner_name}: using box collider for {mesh_asset_name} "
                f"({reason}, extents={np.asarray(mesh_info['extents']).round(5).tolist()})"
            )
            added = body.add_geom(
                name=geom_name,
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=np.asarray(mesh_info["center"], dtype=np.float64).tolist(),
                quat=[1.0, 0.0, 0.0, 0.0],
                size=size.tolist(),
                contype=1,
                conaffinity=1,
            )
            _apply_vlm_geom_overrides(added, friction_override, priority_override)
            return

        spec.add_mesh(name=mesh_asset_name, file=str(mesh_path))
        added = body.add_geom(
            name=geom_name,
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=mesh_asset_name,
            contype=1,
            conaffinity=1,
        )
        _apply_vlm_geom_overrides(added, friction_override, priority_override)

    def _get_collision_mesh_info(self, mesh_path: Path) -> Dict[str, object]:
        mesh_path = Path(mesh_path)
        cached = self._collision_mesh_info_cache.get(mesh_path)
        if cached is not None:
            return cached

        info: Dict[str, object] = {
            "center": np.zeros(3, dtype=np.float64),
            "extents": np.full(3, 1e-4, dtype=np.float64),
            "half_extents": np.full(3, 5e-5, dtype=np.float64),
            "is_mujoco_mesh_safe": False,
            "reason": "mesh load failed",
        }
        try:
            mesh = trimesh.load(str(mesh_path), force="mesh", process=False)
            verts = np.asarray(mesh.vertices, dtype=np.float64)
            faces = np.asarray(mesh.faces, dtype=np.int64)
            if len(verts) < 4 or len(faces) < 4:
                info["reason"] = "too few vertices/faces"
            elif not np.isfinite(verts).all():
                info["reason"] = "non-finite vertices"
            else:
                bounds = np.asarray(mesh.bounds, dtype=np.float64)
                center = bounds.mean(axis=0)
                extents = np.maximum(bounds[1] - bounds[0], 0.0)
                max_extent = float(np.max(extents))
                tol = max(1e-8, max_extent * 1e-7)
                rank = int(np.linalg.matrix_rank(verts - verts.mean(axis=0), tol=tol)) if max_extent > 0 else 0
                min_extent = float(np.min(extents)) if len(extents) > 0 else 0.0
                thin_ratio = float(min_extent / max_extent) if max_extent > 0 else 0.0
                info.update({
                    "center": center,
                    "extents": extents,
                    "half_extents": np.maximum(extents * 0.5, self._minimum_box_half_extents()),
                    "rank": rank,
                    "thin_ratio": thin_ratio,
                })
                if max_extent <= 1e-8:
                    info["reason"] = "zero extent"
                elif rank < 3:
                    info["reason"] = f"rank-{rank} mesh"
                elif min_extent <= tol or thin_ratio <= 1e-5:
                    info["reason"] = "near-planar mesh"
                else:
                    info["is_mujoco_mesh_safe"] = True
                    info["reason"] = "ok"
        except Exception as exc:
            info["reason"] = f"mesh load failed: {exc}"

        self._collision_mesh_info_cache[mesh_path] = info
        return info

    def _minimum_box_half_extents(self) -> np.ndarray:
        min_half_extent = max(float(self.config.margin), 5e-4)
        return np.full(3, min_half_extent, dtype=np.float64)

    @staticmethod
    def _parse_problem_mesh_name(error_message: str) -> Optional[str]:
        match = re.search(r"Element name '([^']+)'", error_message)
        return match.group(1) if match else None

    @staticmethod
    def _safe_name(name: str) -> str:
        """Make a name safe for MuJoCo (alphanumeric + underscore)."""
        return "".join(c if c.isalnum() or c == "_" else "_" for c in name)

    @staticmethod
    def _rotation_between_vectors(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
        """Compute quaternion (wxyz) rotating v1 to v2."""
        v1 = v1 / np.linalg.norm(v1)
        v2 = v2 / np.linalg.norm(v2)
        dot = np.dot(v1, v2)

        if dot > 0.9999:
            return np.array([1.0, 0.0, 0.0, 0.0])
        if dot < -0.9999:
            # 180 degree rotation around any perpendicular axis
            perp = np.cross(v1, np.array([1, 0, 0]))
            if np.linalg.norm(perp) < 1e-6:
                perp = np.cross(v1, np.array([0, 1, 0]))
            perp = perp / np.linalg.norm(perp)
            return np.array([0.0, perp[0], perp[1], perp[2]])

        axis = np.cross(v1, v2)
        axis = axis / np.linalg.norm(axis)
        angle = np.arccos(np.clip(dot, -1, 1))
        w = np.cos(angle / 2)
        xyz = axis * np.sin(angle / 2)
        return np.array([w, xyz[0], xyz[1], xyz[2]])
