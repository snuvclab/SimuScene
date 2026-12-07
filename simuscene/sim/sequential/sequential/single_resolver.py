"""Per-object penetration resolver for the sequential pipeline.

Delegates to `PenetrationResolver.resolve()` with a single dynamic mesh +
a pool of statics (floor, walls, gemini, already-frozen objects).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from core.penetration_resolver import PenetrationResolver
from sim_config.scene_config import PlaneParams
from sim_config.physics_config import PhysicsConfig
from sim_data.mesh_loader import LoadedMesh


@dataclass
class SingleResolveResult:
    obj_name: str
    was_adjusted: bool
    physics_disabled: bool
    adjustment_vector: np.ndarray        # (3,) world delta applied
    adjusted_position: np.ndarray        # (3,) world position after adjust
    original_position: np.ndarray        # (3,) world position before adjust
    diagnostic: Optional[object] = None  # ResolutionDiagnostic from underlying resolver


class SingleObjectPenetrationResolver:
    """Resolve penetrations for a single dynamic object vs. a set of statics.

    Thin wrapper over :class:`PenetrationResolver`.
    """

    def __init__(
        self,
        resolver_mode: str = "enhanced",
        verbose: bool = True,
        # View-aligned candidate selection; all default OFF/None.
        # See `core/view_aligned_selection.py`.
        view_aligned: bool = False,
        view_aligned_config: Optional[object] = None,  # ViewAlignedConfig
        render_ctx: Optional[object] = None,           # RenderContext
    ):
        self.resolver_mode = resolver_mode
        self.verbose = verbose
        self.view_aligned = view_aligned
        self.view_aligned_config = view_aligned_config
        self.render_ctx = render_ctx

    def resolve(
        self,
        dynamic_mesh: LoadedMesh,
        plane: PlaneParams,
        physics_config: PhysicsConfig,
        statics: List[LoadedMesh],
        wall_meshes: Optional[list] = None,
        wall_collision_part_paths: Optional[list] = None,
        env_priority_adjustment: bool = False,
        force_legacy: bool = False,
    ) -> SingleResolveResult:
        """Return the adjustment result for `dynamic_mesh`.

        Args:
            dynamic_mesh: the single movable object.
            plane: ground plane (drives gravity direction).
            physics_config: shared physics settings.
            statics: every other object (env + frozen placed). Appears as
                static geoms in the MJCF.
            wall_meshes / wall_collision_part_paths: optional wall colliders
                (bypass the usual `static_meshes` path since the underlying
                resolver treats them specially).
            env_priority_adjustment: opt-in floor/wall-first ordering.
        """
        # Per-call override: wall-hung objects must NOT use var-pen because the
        # `mjEQ_CONNECT` anchor for wall-hang was computed at the obj's FDP
        # initial pose. var-pen can apply larger pen-resolve displacements
        # than the weighted-mean ("legacy" mode) path, which would offset the
        # anchor at sim start and make the connect constraint snap the object
        # back. Wall-hung objects therefore use the weighted-mean path.
        use_va = self.view_aligned and not force_legacy
        resolver = PenetrationResolver(
            verbose=self.verbose,
            resolver_mode=self.resolver_mode,
            view_aligned=use_va,
            view_aligned_config=self.view_aligned_config if use_va else None,
            render_ctx=self.render_ctx if use_va else None,
        )

        # 1 dynamic mesh, 0 force_static names. All other geometry lands in
        # `static_meshes` / `wall_meshes` so the base resolver treats them as
        # immovable colliders.
        adjustment_results, adjustment_order, diagnostic = resolver.resolve(
            meshes=[dynamic_mesh],
            plane=plane,
            physics_config=physics_config,
            static_meshes=statics or None,
            force_static_names=None,
            wall_meshes=wall_meshes,
            wall_collision_part_paths=wall_collision_part_paths,
            env_priority_adjustment=env_priority_adjustment,
        )

        adj = adjustment_results.get(dynamic_mesh.name)
        if adj is None:
            # Defensive: shouldn't happen — the dynamic mesh is always the
            # single entry in `meshes`.
            return SingleResolveResult(
                obj_name=dynamic_mesh.name,
                was_adjusted=False,
                physics_disabled=False,
                adjustment_vector=np.zeros(3, dtype=np.float64),
                adjusted_position=np.asarray(dynamic_mesh.initial_position, dtype=np.float64),
                original_position=np.asarray(dynamic_mesh.initial_position, dtype=np.float64),
                diagnostic=diagnostic,
            )

        return SingleResolveResult(
            obj_name=dynamic_mesh.name,
            was_adjusted=bool(adj.was_adjusted),
            physics_disabled=bool(adj.physics_disabled),
            adjustment_vector=np.asarray(adj.adjustment_vector, dtype=np.float64),
            adjusted_position=np.asarray(adj.adjusted_position, dtype=np.float64),
            original_position=np.asarray(adj.original_position, dtype=np.float64),
            diagnostic=diagnostic,
        )
