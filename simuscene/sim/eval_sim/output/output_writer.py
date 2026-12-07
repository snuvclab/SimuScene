"""
Output writer for saving simulation results.
Output files follow the Isaac Sim output format.
"""

from pathlib import Path
from typing import Dict, Any, Optional
import json
import numpy as np

from core.simulator import SimulationResult, ObjectPose, FirstContactRecord
from core.contact_extractor import ObjectContacts
from core.com_tracker import CoMTrackingResult, FailureEvent


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy types."""
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        return super().default(obj)


def simulation_result_to_dict(result: SimulationResult) -> Dict[str, Any]:
    """Convert SimulationResult to serializable dictionary."""
    result_dict = {
        "success": result.success,
        "settled": result.settled,
        "is_valid": result.is_valid,
        "simulation_time": result.simulation_time,
        "num_steps": result.num_steps,
        "error_message": result.error_message,
        "engine": "mujoco",

        "transforms": {
            name: transform.tolist()
            for name, transform in result.transforms.items()
        },

        "final_poses": {
            name: {
                "position": pose.position.tolist(),
                "rotation": pose.rotation.tolist(),
            }
            for name, pose in result.final_poses.items()
        },

        "contacts": {
            name: contacts.to_dict()
            for name, contacts in result.contacts.items()
        },

        "com_tracking": {
            "is_valid": result.com_tracking.is_valid,
            "max_delta": result.com_tracking.max_delta,
            "max_displacement": result.com_tracking.max_displacement,
            "num_failures": len(result.com_tracking.failures),
            "failures": [
                {
                    "object_name": f.object_name,
                    "timestep": f.timestep,
                    "time": f.time,
                    "delta": f.delta,
                    "reason": f.reason,
                }
                for f in result.com_tracking.failures
            ],
        },
    }

    if result.pre_adjustment_results is not None:
        result_dict["pre_adjustment"] = {
            name: adj.to_dict()
            for name, adj in result.pre_adjustment_results.items()
        }
        if result.adjustment_order is not None:
            result_dict["adjustment_order"] = result.adjustment_order

    if result.validity_filter_result is not None:
        result_dict["validity_filter"] = result.validity_filter_result.to_dict()

    if result.proximity_result is not None:
        result_dict["proximity_result"] = result.proximity_result.to_dict()

    if result.resolution_diagnostic is not None:
        result_dict["resolution_diagnostic"] = result.resolution_diagnostic.to_dict()

    if result.static_collider_name is not None:
        result_dict["static_collider_name"] = result.static_collider_name

    if result.first_contact_records:
        result_dict["first_contact_records"] = {
            name: {
                "step": rec.step,
                "sim_time": rec.sim_time,
                "position": rec.pose.position.tolist(),
                "rotation": rec.pose.rotation.tolist(),
                "contact_points": [p.tolist() for p in rec.contact_points],
                "contact_normals": [n.tolist() for n in rec.contact_normals],
                "contact_objects": rec.contact_objects,
            }
            for name, rec in result.first_contact_records.items()
        }

    # Pose comparisons (always saved)
    if result.validity_filter_result is not None and hasattr(result.validity_filter_result, 'pose_comparisons'):
        result_dict["pose_comparison"] = {
            name: pc.to_dict()
            for name, pc in result.validity_filter_result.pose_comparisons.items()
        }

    return result_dict


class OutputWriter:
    """Writes simulation results to disk."""

    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save_result(
        self,
        result: SimulationResult,
        scene_id: str,
        save_trajectories: bool = False,
    ) -> Dict[str, Path]:
        """Save simulation result to disk."""
        saved_files = {}

        # 1. Transforms as npy
        transforms_path = self.output_dir / f"{scene_id}_transforms.npy"
        if result.canonical_transforms is not None:
            from core.transform_utils import save_transforms
            save_transforms(transforms_path, result.canonical_transforms)
        else:
            np.save(transforms_path, result.transforms, allow_pickle=True)
        saved_files["transforms"] = transforms_path

        # 2. Contacts as npy
        contacts_path = self.output_dir / f"{scene_id}_contacts.npy"
        contacts_dict = {}
        for name, contacts in result.contacts.items():
            contacts_dict[name] = {
                "vertex_ids": contacts.contact_vertex_ids,
                "points": contacts.contact_points,
                "normals": contacts.contact_normals,
                "objects": contacts.contact_objects,
                "penetration_depths": contacts.penetration_depths,
            }
        np.save(contacts_path, contacts_dict, allow_pickle=True)
        saved_files["contacts"] = contacts_path

        # 3. Full result as JSON
        json_path = self.output_dir / "contact_result.json"
        result_dict = simulation_result_to_dict(result)
        with open(json_path, 'w') as f:
            json.dump(result_dict, f, indent=2, cls=NumpyEncoder)
        saved_files["result_json"] = json_path

        # 4. First contact data as separate JSON (per-object first-contact records)
        if result.first_contact_records:
            fc_data = {"objects": {
                name: {
                    "step": rec.step,
                    "sim_time": rec.sim_time,
                    "position": rec.pose.position.tolist(),
                    "rotation": rec.pose.rotation.tolist(),
                    "contact_points": [p.tolist() for p in rec.contact_points],
                    "contact_normals": [n.tolist() for n in rec.contact_normals],
                    "contact_objects": rec.contact_objects,
                }
                for name, rec in result.first_contact_records.items()
            }}
            fc_path = self.output_dir / f"{scene_id}_first_contact_data.json"
            with open(fc_path, 'w') as f:
                json.dump(fc_data, f, indent=2, cls=NumpyEncoder)
            saved_files["first_contact_data"] = fc_path

        # 5. Trajectories (optional)
        if save_trajectories and result.com_tracking.trajectories:
            traj_path = self.output_dir / f"{scene_id}_trajectories.npy"
            np.save(traj_path, result.com_tracking.trajectories, allow_pickle=True)
            saved_files["trajectories"] = traj_path

        # 6. Physics diagnostic summary JSON
        diag_path = self.output_dir / "physics_diagnostic.json"
        diag_dict = self._build_diagnostic(result)
        with open(diag_path, 'w') as f:
            json.dump(diag_dict, f, indent=2, cls=NumpyEncoder)
        saved_files["physics_diagnostic"] = diag_path

        print(f"Saved results to {self.output_dir}:")
        for name, path in saved_files.items():
            print(f"  {name}: {path.name}")

        return saved_files

    def _build_diagnostic(self, result: SimulationResult) -> dict:
        """Build a human-readable diagnostic summary of the full pipeline."""
        diag: dict = {
            "simulation_summary": {
                "success": result.success,
                "settled": result.settled,
                "simulation_time": result.simulation_time,
                "num_steps": result.num_steps,
                "error_message": result.error_message,
            },
        }

        # --- Penetration resolution ---
        if result.resolution_diagnostic is not None:
            diag["penetration_resolution"] = result.resolution_diagnostic.to_dict()
        elif result.pre_adjustment_results is not None:
            # Fallback: build summary from adjustment results alone
            disabled = {n: r for n, r in result.pre_adjustment_results.items() if r.physics_disabled}
            diag["penetration_resolution"] = {
                "converged": len(disabled) == 0,
                "physics_disabled": sorted(disabled.keys()),
                "per_object": {
                    n: {
                        "was_adjusted": r.was_adjusted,
                        "adjustment_magnitude": float(np.linalg.norm(r.adjustment_vector)),
                        "obj_obj_magnitude": float(r.object_object_adjustment_magnitude),
                        "collision_type": r.collision_type.value,
                        "physics_disabled": r.physics_disabled,
                        "excessive_adjustment": r.excessive_adjustment,
                    }
                    for n, r in result.pre_adjustment_results.items()
                    if r.was_adjusted
                },
            }

        # --- Selective physics ---
        if result.proximity_result is not None:
            prox = result.proximity_result.to_dict()
            all_mesh_names = set()
            if result.pre_adjustment_results:
                all_mesh_names = set(result.pre_adjustment_results.keys())
            elif result.transforms:
                all_mesh_names = set(result.transforms.keys())

            sim_targets = set(prox.get("simulation_targets", []))
            excluded = set(prox.get("excluded_float_objects", []))
            # Objects not in sim_targets and not excluded = static in scene
            static_in_scene = all_mesh_names - sim_targets - excluded

            diag["selective_physics"] = {
                "simulation_targets": sorted(sim_targets),
                "excluded_from_scene": sorted(excluded),
                "static_in_scene": sorted(static_in_scene),
                "total_meshes": len(all_mesh_names),
                "num_dynamic": len(sim_targets),
                "num_excluded": len(excluded),
                "num_static": len(static_in_scene),
            }

        # --- Validity filter ---
        if result.validity_filter_result is not None:
            vf = result.validity_filter_result
            diag["validity_filter"] = {
                "num_valid": len(vf.valid_objects),
                "num_invalid": len(vf.invalid_objects),
                "num_replaced": len(vf.replaced_objects),
                "invalid_objects": {
                    name: {
                        "reason": vf.object_results[name].invalid_reason,
                        "displacement": float(vf.object_results[name].com_displacement),
                        "rotation_deg": float(vf.object_results[name].rotation_angle),
                    }
                    for name in sorted(vf.invalid_objects)
                    if name in vf.object_results
                },
                "replaced_objects": sorted(vf.replaced_objects),
            }

        # --- Freeze-on-first-contact ---
        if result.first_contact_records:
            diag["freeze_on_first_contact"] = {
                name: {
                    "frozen_at_step": rec.step,
                    "frozen_at_time": rec.sim_time,
                    "contact_objects": rec.contact_objects,
                }
                for name, rec in sorted(result.first_contact_records.items())
            }

        # --- CoM tracking failures ---
        if result.com_tracking.failures:
            diag["com_failures"] = [
                {
                    "object": f.object_name,
                    "step": f.timestep,
                    "time": f.time,
                    "delta": f.delta,
                    "reason": f.reason,
                }
                for f in result.com_tracking.failures
            ]

        return diag
