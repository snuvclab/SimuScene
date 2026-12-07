"""Write ``physics_initialization.json`` in the exact schema of
:mod:`physics_regularize_filter`.

Consumed downstream by the fitter's iter-stretch refit pass via
``--physics_init_path``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from sequential.stretcher import StretchResult


class _NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, Path):
            return str(obj)
        return super().default(obj)


def write_physics_initialization(
    out_path: Path,
    scene_id: str,
    gravity_p3d: np.ndarray,
    stretch_results: List[StretchResult],
    cfg: Dict,
    rotation_threshold_deg: float,
    frozen_obj_names: Optional[List[str]] = None,
) -> Dict:
    """Serialize stretch results as physics_initialization.json.

    Schema mirrors :mod:`physics_regularize_filter` default-mode output:
        {
          "target_translations": {obj_id: [x,y,z]},
          "target_rotations":    {obj_id: [[3x3]]},
          "target_log_scales":   {obj_id: [log(sx), log(sy), log(sz)]},
          "physics_metadata": {
            "gravity_direction_p3d": [...],
            "scene_id": ...,
            "per_object": {obj_id: {...}},
            "stretch_mode": "sequential",
            "rotation_accept_deg": ...,
            "rotation_reject_deg": ...,
            "rotation_threshold_deg": ...,
            "lateral_displacement_threshold": ...,
            "gravity_alignment_for_scale": ...,
            "min_displacement": ...,
            "freeze_mode": true,
            "num_frozen_objects": ...,
          }
        }

    Note: the sequential flow conceptually always "freezes" each placed
    object, so ``freeze_mode`` is always True in the metadata. All
    objects are marked valid (the rotation rule falls back to R1
    rather than rejecting).
    """
    target_translations: Dict[str, List[float]] = {}
    target_rotations: Dict[str, List[List[float]]] = {}
    target_log_scales: Dict[str, List[float]] = {}
    per_object: Dict[str, Dict] = {}

    for r in stretch_results:
        obj_id_str = str(r.obj_id)
        target_translations[obj_id_str] = r.T_new.astype(float).tolist()
        target_rotations[obj_id_str] = r.R_new.astype(float).tolist()
        log_scales = np.log(np.maximum(r.s_new.astype(float), 1e-12))
        target_log_scales[obj_id_str] = log_scales.tolist()

        meta = {
            "obj_name": r.obj_name,
            "rotation_angle": float(r.rotation_angle_deg),
            "rotation_bucket": r.rotation_bucket,
            "lateral_displacement": float(r.lateral_displacement),
            "D_gravity": float(r.D_gravity),
            "gravity_ratio": float(r.gravity_ratio),
            "is_valid": True,
            "reject_reason": None,
            "scale_adjusted": bool(r.scale_adjusted),
            "adjusted_axis": r.adjusted_axis,
            "scale_direction": r.scale_direction,
            "delta_s": r.delta_s,
            "did_stretch": bool(r.did_stretch),
            "target_translation": r.T_new.astype(float).tolist(),
            "target_rotation": r.R_new.astype(float).tolist(),
            "new_log_scale": log_scales.tolist(),
            "freeze_mode": True,
        }
        if r.extra:
            meta.update(r.extra)
        per_object[obj_id_str] = meta

    frozen_names = list(frozen_obj_names or [])
    payload = {
        "target_translations": target_translations,
        "target_rotations": target_rotations,
        "target_log_scales": target_log_scales,
        "physics_metadata": {
            "gravity_direction_p3d": np.asarray(gravity_p3d, dtype=float).tolist(),
            "scene_id": scene_id,
            "stretch_mode": "sequential",
            "rotation_accept_deg": cfg.get("rotation_accept_deg"),
            "rotation_reject_deg": cfg.get("rotation_reject_deg"),
            "rotation_threshold_deg": float(rotation_threshold_deg),
            "lateral_displacement_threshold": cfg.get("lateral_displacement_threshold"),
            "gravity_alignment_for_scale": cfg.get("gravity_alignment_for_scale"),
            "min_displacement": cfg.get("min_displacement"),
            "freeze_mode": True,
            "num_frozen_objects": len(frozen_names),
            "frozen_object_names": frozen_names,
            "per_object": per_object,
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2, cls=_NumpyEncoder)
    return payload
