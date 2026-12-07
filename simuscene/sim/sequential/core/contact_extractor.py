"""
Contact extraction from MuJoCo simulation.
Maps MuJoCo contacts to mesh vertex IDs for downstream use.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import mujoco
import trimesh
from scipy.spatial import cKDTree

from sim_data.mesh_loader import LoadedMesh


@dataclass
class VertexContact:
    """Contact information mapped to a mesh vertex."""
    vertex_id: int
    contact_point: np.ndarray  # (3,) world-space
    contact_normal: np.ndarray  # (3,)
    other_object: str  # Name of contacted object or "ground"
    penetration_depth: float  # Positive if penetrating


@dataclass
class ObjectContacts:
    """All contacts for a single object."""
    object_name: str
    vertex_contacts: List[VertexContact] = field(default_factory=list)

    @property
    def contact_vertex_ids(self) -> np.ndarray:
        if not self.vertex_contacts:
            return np.array([], dtype=np.int32)
        return np.array([vc.vertex_id for vc in self.vertex_contacts], dtype=np.int32)

    @property
    def contact_points(self) -> np.ndarray:
        if not self.vertex_contacts:
            return np.zeros((0, 3))
        return np.array([vc.contact_point for vc in self.vertex_contacts])

    @property
    def contact_normals(self) -> np.ndarray:
        if not self.vertex_contacts:
            return np.zeros((0, 3))
        return np.array([vc.contact_normal for vc in self.vertex_contacts])

    @property
    def contact_objects(self) -> List[str]:
        return [vc.other_object for vc in self.vertex_contacts]

    @property
    def penetration_depths(self) -> np.ndarray:
        if not self.vertex_contacts:
            return np.zeros((0,), dtype=np.float64)
        return np.array([vc.penetration_depth for vc in self.vertex_contacts], dtype=np.float64)

    def to_dict(self) -> dict:
        penetration_depths = self.penetration_depths
        return {
            "object_name": self.object_name,
            "num_contacts": len(self.vertex_contacts),
            "vertex_ids": self.contact_vertex_ids.tolist(),
            "contact_points": self.contact_points.tolist(),
            "contact_normals": self.contact_normals.tolist(),
            "contact_objects": self.contact_objects,
            "penetration_depths": penetration_depths.tolist(),
            "num_penetrating_contacts": int((penetration_depths > 0).sum()),
            "max_penetration_depth": float(penetration_depths.max()) if penetration_depths.size > 0 else 0.0,
        }


class ContactExtractor:
    """
    Extracts contact information from MuJoCo and maps to mesh vertices.
    """

    def __init__(self, verbose: bool = False):
        self.verbose = verbose

    def extract(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        mapping: Dict,
        meshes: List[LoadedMesh],
        run_forward: bool = True,
    ) -> Dict[str, ObjectContacts]:
        """
        Extract contacts from current MuJoCo state.

        Args:
            model: MuJoCo model
            data: MuJoCo data (after stepping)
            mapping: Name-to-ID mapping from MJCFBuilder
            meshes: List of LoadedMesh objects

        Returns:
            Dict[name, ObjectContacts]
        """
        # Run forward to ensure contacts are up to date.
        # Callers can disable this when they already restored a known-good state.
        if run_forward:
            mujoco.mj_forward(model, data)

        # Build vertex KD-trees for each mesh
        mesh_kdtrees = {}
        mesh_trimeshes = {}
        for mesh in meshes:
            try:
                tm = trimesh.load(str(mesh.glb_path), force="mesh")
                # Transform vertices to world space
                body_id = mapping["body_ids"].get(mesh.name)
                if body_id is not None:
                    world_verts = self._transform_vertices(
                        tm.vertices, data.xpos[body_id], data.xmat[body_id].reshape(3, 3)
                    )
                else:
                    world_verts = tm.vertices + mesh.initial_position
                mesh_kdtrees[mesh.name] = cKDTree(world_verts)
                mesh_trimeshes[mesh.name] = world_verts
            except Exception as e:
                if self.verbose:
                    print(f"  Warning: Could not build KD-tree for {mesh.name}: {e}")

        # Identify ground geom IDs
        ground_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ground_plane")
        ground_geom_ids = set()
        for gid in range(model.ngeom):
            if model.geom_bodyid[gid] == ground_body_id:
                ground_geom_ids.add(gid)

        # Extract contacts
        raw_contacts = {}  # name -> list of (point, normal, other_name, depth)

        for i in range(data.ncon):
            contact = data.contact[i]
            point = contact.pos.copy()
            normal = contact.frame[:3].copy()
            depth = max(0.0, -contact.dist)

            g1, g2 = contact.geom1, contact.geom2
            name1 = mapping["geom_body_map"].get(g1)
            name2 = mapping["geom_body_map"].get(g2)

            is_ground1 = g1 in ground_geom_ids
            is_ground2 = g2 in ground_geom_ids

            # Record contact for both objects
            if name1 and name1 in mesh_kdtrees:
                other = name2 if name2 else ("ground" if is_ground2 else "unknown")
                if name1 not in raw_contacts:
                    raw_contacts[name1] = []
                raw_contacts[name1].append((point, normal, other, depth))

            if name2 and name2 in mesh_kdtrees:
                other = name1 if name1 else ("ground" if is_ground1 else "unknown")
                if name2 not in raw_contacts:
                    raw_contacts[name2] = []
                raw_contacts[name2].append((point, -normal, other, depth))

        # Map contacts to nearest vertices
        result = {}
        for mesh in meshes:
            name = mesh.name
            contacts_obj = ObjectContacts(object_name=name)

            if name in raw_contacts and name in mesh_kdtrees:
                kdtree = mesh_kdtrees[name]
                for point, normal, other, depth in raw_contacts[name]:
                    dist, idx = kdtree.query(point)
                    contacts_obj.vertex_contacts.append(VertexContact(
                        vertex_id=int(idx),
                        contact_point=point,
                        contact_normal=normal,
                        other_object=other,
                        penetration_depth=depth,
                    ))

            result[name] = contacts_obj

        return result

    def extract_raw_summary(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        mapping: Dict,
        meshes: List[LoadedMesh],
    ) -> Dict[str, ObjectContacts]:
        """Extract object-level contact summary without mj_forward or KD-tree mapping.

        This is the fallback path for unstable simulations: support / penetration
        metrics only need contact_objects + penetration_depths, so we can still
        write useful contacts even when a full vertex-mapped extraction is unsafe.
        """
        result = {mesh.name: ObjectContacts(object_name=mesh.name) for mesh in meshes}
        raw_contacts = self._collect_raw_contacts(model, data, mapping)

        for name, entries in raw_contacts.items():
            contacts_obj = result.get(name)
            if contacts_obj is None:
                continue
            for point, normal, other, depth in entries:
                contacts_obj.vertex_contacts.append(VertexContact(
                    vertex_id=-1,
                    contact_point=point,
                    contact_normal=normal,
                    other_object=other,
                    penetration_depth=depth,
                ))

        return result

    def _collect_raw_contacts(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        mapping: Dict,
    ) -> Dict[str, List[Tuple[np.ndarray, np.ndarray, str, float]]]:
        """Collect raw per-object contact tuples from current MuJoCo data."""
        ground_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ground_plane")
        ground_geom_ids = set()
        for gid in range(model.ngeom):
            if model.geom_bodyid[gid] == ground_body_id:
                ground_geom_ids.add(gid)

        raw_contacts: Dict[str, List[Tuple[np.ndarray, np.ndarray, str, float]]] = {}
        for i in range(data.ncon):
            contact = data.contact[i]
            point = contact.pos.copy()
            normal = contact.frame[:3].copy()
            depth = max(0.0, -contact.dist)

            g1, g2 = contact.geom1, contact.geom2
            name1 = mapping["geom_body_map"].get(g1)
            name2 = mapping["geom_body_map"].get(g2)
            is_ground1 = g1 in ground_geom_ids
            is_ground2 = g2 in ground_geom_ids

            if name1:
                other = name2 if name2 else ("ground" if is_ground2 else "unknown")
                raw_contacts.setdefault(name1, []).append((point, normal, other, depth))
            if name2:
                other = name1 if name1 else ("ground" if is_ground1 else "unknown")
                raw_contacts.setdefault(name2, []).append((point, -normal, other, depth))

        return raw_contacts

    @staticmethod
    def _transform_vertices(
        vertices: np.ndarray,
        pos: np.ndarray,
        rotmat: np.ndarray,
    ) -> np.ndarray:
        """Transform vertices from local to world space."""
        return (rotmat @ vertices.T).T + pos
