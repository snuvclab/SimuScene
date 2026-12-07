"""Detect which dynamic meshes collide with any wall at their initial pose.

Used by the sequential runner to prepend wall-touching objects to the
ordering, far-first (descending input-camera Z). Rationale: wall-touching
objects have the most constrained placement — the wall is an absolute static
and cannot be moved. If a foreground object is placed first and becomes a
frozen static next to where the wall-touching object needs to settle, the
resolver has no clear escape path and ends up pushing the wall-touching
object up along the contact-normal sum, leaving it stuck above its expected
location. Seeding wall-touching objects first (while foreground space is
clear) removes that failure mode.

Detection: per-object pre-flight MuJoCo ``mj_forward`` using the enhanced
resolver margin. We count an object as wall-touching if ``data.contact``
contains at least one pair (wall_* geom, object geom). Floor-only contacts
do NOT qualify — per design, almost every object sits on the floor so that
set would be meaningless.

Cost: one MJCF build + mj_forward per dynamic mesh; ~100-500 ms each, well
below 10 s for normal scene sizes.
"""

from __future__ import annotations

import copy
from typing import List, Optional, Set

import mujoco

from mesh.mjcf_builder import MJCFBuilder
from sim_config.physics_config import PhysicsConfig
from sim_config.scene_config import PlaneParams
from sim_data.mesh_loader import LoadedMesh


def find_wall_touching(
    dynamic_meshes: List[LoadedMesh],
    plane: PlaneParams,
    physics_config: PhysicsConfig,
    wall_meshes: Optional[list] = None,
    wall_collision_part_paths: Optional[list] = None,
    contact_margin: float = 0.01,
    verbose: bool = True,
) -> Set[str]:
    """Return mesh names that are currently in contact with any wall.

    Args:
        dynamic_meshes: objects to test, each at its ``initial_position``.
        plane: ground plane (unused for detection, required for MJCF build).
        physics_config: simulator config; we copy-and-bump the margin to
            ``contact_margin`` to match the enhanced resolver's near-contact
            detection so "almost touching" counts.
        wall_meshes / wall_collision_part_paths: walls passed through to
            MJCFBuilder. When absent, the result is trivially empty.
        contact_margin: MJCF contact margin in meters (default 10 mm —
            matches :class:`PenetrationResolver` enhanced mode).
    """
    if not wall_meshes:
        if verbose:
            print("  [wall_check] no walls provided → wall-touching set is empty")
        return set()

    cfg = copy.copy(physics_config)
    cfg.margin = max(cfg.margin, contact_margin)

    wall_touching: Set[str] = set()
    for mesh in dynamic_meshes:
        try:
            builder = MJCFBuilder(cfg, plane)
            model, data, _mapping = builder.build(
                meshes=[mesh],
                dynamic_names={mesh.name},
                static_meshes=None,  # ignore gemini/frozen — we only care about walls
                wall_collision_part_paths=wall_collision_part_paths,
            )
        except Exception as e:
            if verbose:
                print(f"  [wall_check] {mesh.name}: MJCF build failed ({e}); "
                      f"treating as NOT wall-touching")
            continue

        # Identify wall geom ids by body name prefix "wall_" (set by
        # mjcf_builder when wall_collision_part_paths are passed).
        wall_geom_ids: Set[int] = set()
        for gid in range(model.ngeom):
            body_id = int(model.geom_bodyid[gid])
            body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
            if body_name.startswith("wall_"):
                wall_geom_ids.add(gid)

        if not wall_geom_ids:
            if verbose:
                print(f"  [wall_check] {mesh.name}: no wall geoms found in model; skipping")
            continue

        mujoco.mj_forward(model, data)

        touched = False
        min_dist = float("inf")
        for i in range(data.ncon):
            c = data.contact[i]
            if c.geom1 in wall_geom_ids or c.geom2 in wall_geom_ids:
                touched = True
                min_dist = min(min_dist, float(c.dist))

        if touched:
            wall_touching.add(mesh.name)
            if verbose:
                print(f"  [wall_check] {mesh.name}: TOUCHING  min_dist={min_dist:+.4f}m")
        elif verbose:
            print(f"  [wall_check] {mesh.name}: clear")

    return wall_touching
