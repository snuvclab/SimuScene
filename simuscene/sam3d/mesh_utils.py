"""Shared mesh utilities for SAM3D pipelines."""
import numpy as np


def barycentric_color_transfer(V_src: np.ndarray,
                               F_src: np.ndarray,
                               C_src: np.ndarray,
                               V_new: np.ndarray) -> np.ndarray:
    """Transfer per-vertex colors from a source mesh to target vertices by
    projecting each target vertex onto the nearest source triangle and
    barycentric-interpolating the triangle's three corner colors.

    Why: pymeshlab's ``transfer_attributes_per_vertex`` copies the color of the
    single nearest source *vertex*, which on thin shells can grab a vertex from
    the far side of the surface and introduces nearest-neighbor aliasing.
    Projecting to the source *surface* and interpolating respects topology and
    samples the color field continuously.

    Args:
        V_src: (Ns, 3) source vertices
        F_src: (Ms, 3) source faces
        C_src: (Ns, K) source vertex colors — any channel count, any dtype
        V_new: (Nn, 3) target vertices

    Returns:
        (Nn, K) interpolated colors in float, same channel count as C_src.
    """
    import trimesh

    src_mesh = trimesh.Trimesh(vertices=np.asarray(V_src, dtype=np.float64),
                               faces=np.asarray(F_src, dtype=np.int64),
                               process=False)
    closest_pts, _, face_ids = trimesh.proximity.closest_point(
        src_mesh, np.asarray(V_new, dtype=np.float64)
    )
    tri_verts = V_src[F_src[face_ids]]               # (N, 3, 3)
    bary = trimesh.triangles.points_to_barycentric(tri_verts, closest_pts)  # (N, 3)
    bary = np.clip(bary, 0.0, 1.0)
    bary = bary / np.maximum(bary.sum(axis=1, keepdims=True), 1e-12)
    tri_colors = C_src[F_src[face_ids]].astype(np.float32)                   # (N, 3, K)
    return np.einsum('nk,nkc->nc', bary.astype(np.float32), tri_colors)


def simplify_with_pymeshlab(vertices: np.ndarray,
                            faces: np.ndarray,
                            vcolors_rgba_u8: np.ndarray,
                            target_faces: int,
                            preserve_boundary: bool = True,
                            optimal_placement: bool = True,
                            do_color_transfer: bool = True):
    """Decimate mesh to ``target_faces`` and transfer vertex colors.

    Color transfer uses ``barycentric_color_transfer`` (surface projection +
    barycentric interpolation) rather than pymeshlab's nearest-vertex
    ``transfer_attributes_per_vertex`` filter, to avoid nearest-neighbor
    aliasing on thin shells and fine-detail regions.
    """
    import re
    import pymeshlab as ml

    def apply_filter_robust(ms: ml.MeshSet, fname: str, kwargs: dict):
        while True:
            try:
                ms.apply_filter(fname, **kwargs)
                return
            except ml.PyMeshLabException as e:
                msg = str(e)
                m = re.search(r"Parameter\s+([A-Za-z0-9_]+)\s+not found", msg)
                if m:
                    bad = m.group(1)
                    if bad in kwargs:
                        kwargs.pop(bad)
                        continue
                raise

    V = np.asarray(vertices, dtype=np.float32)
    F = np.asarray(faces, dtype=np.int32)

    C = np.asarray(vcolors_rgba_u8)
    if C.ndim != 2:
        raise ValueError(f"vcolors must be (V,4) or (V,3), got {C.shape}")
    if C.shape[1] == 3:
        C = np.concatenate([C, 255 * np.ones((C.shape[0], 1), dtype=C.dtype)], axis=1)

    # Normalize to float [0, 1] for pymeshlab's v_color_matrix
    C_float = C.astype(np.float32)
    if C_float.max() > 1.0:
        C_float = C_float / 255.0

    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(vertex_matrix=V, face_matrix=F, v_color_matrix=C_float), "src")

    # Decimate on a copy (mesh index 1); original stays at index 0 for reference
    ms.generate_copy_of_current_mesh()
    ms.set_current_mesh(1)

    decim_kwargs = {
        "targetfacenum": int(target_faces),
        "preservenormal": True,
        "preserveboundary": bool(preserve_boundary),
        "optimalplacement": bool(optimal_placement),
        "preservecolor": True,
    }
    apply_filter_robust(ms, "meshing_decimation_quadric_edge_collapse", decim_kwargs)

    mout = ms.current_mesh()
    V2 = mout.vertex_matrix().astype(np.float32, copy=False)
    F2 = mout.face_matrix().astype(np.int32, copy=False)

    if do_color_transfer and V2.shape[0] > 0 and F2.shape[0] > 0:
        # Barycentric surface projection from original mesh (index 0)
        C2_float = barycentric_color_transfer(V, F, C_float, V2)
    else:
        # Fall back to pymeshlab's post-decimation colors (edge-collapse weighted avg)
        C2_raw = mout.vertex_color_matrix()
        if C2_raw is None or len(C2_raw) == 0:
            C2_float = np.full((V2.shape[0], 4), 1.0, dtype=np.float32)
        else:
            C2_float = np.asarray(C2_raw, dtype=np.float32)
            if C2_float.shape[1] == 3:
                C2_float = np.concatenate(
                    [C2_float, np.ones((C2_float.shape[0], 1), dtype=np.float32)], axis=1
                )

    C2_u8 = np.clip(C2_float * 255.0, 0, 255).astype(np.uint8)
    return V2, F2, C2_u8
