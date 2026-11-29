# SPDX-License-Identifier: GPL-3.0-or-later
"""Read meshes and armature into plain arrays (world space, rest pose). Uses bpy."""
import numpy as np
from mathutils.bvhtree import BVHTree


def read_mesh(obj):
    """Base mesh coordinates in world space (no modifiers, no shape keys applied), loop
    triangles and edges. Returns the dict form solver.solve() takes."""
    me = obj.data
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", co)
    mw = np.array(obj.matrix_world, np.float64)
    # Written out per column on purpose, not as a matmul: the BLAS matmul of the numpy in Blender 4.2
    # and 4.5 on Apple Silicon raises false "divide by zero / overflow" RuntimeWarnings on clean data.
    co = co.reshape(-1, 3).astype(np.float64)
    verts = co[:, 0:1] * mw[:3, 0] + co[:, 1:2] * mw[:3, 1] + co[:, 2:3] * mw[:3, 2] + mw[:3, 3]
    me.calc_loop_triangles()
    tris = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", tris)
    edges = np.empty(len(me.edges) * 2, np.int32)
    me.edges.foreach_get("vertices", edges)
    iso = getattr(obj, "skinready_isolation", "INHERIT")
    return {"name": obj.name, "verts": verts, "tris": tris.reshape(-1, 3).astype(np.int64),
            "edges": edges.reshape(-1, 2).astype(np.int64),
            "isolation": None if iso == "INHERIT" else iso == "ON"}


def read_bones(arm):
    """Rest-pose bone segments in world space."""
    mw = arm.matrix_world
    bones = list(arm.data.bones)
    names = [b.name for b in bones]
    index = {n: i for i, n in enumerate(names)}
    return {"names": names,
            "heads": np.array([mw @ b.head_local for b in bones], np.float64).reshape(-1, 3),
            "tails": np.array([mw @ b.tail_local for b in bones], np.float64).reshape(-1, 3),
            "parents": np.array([index[b.parent.name] if b.parent else -1 for b in bones], np.int64),
            "deform": np.array([b.use_deform for b in bones], bool)}


def closest_point_fn(mesh):
    """Closest point on a mesh (dict from read_mesh) through mathutils BVHTree.
    Returns fn(points) -> (distance (n,), triangle index (n,), barycentric (n, 3))."""
    verts, tris = mesh["verts"], mesh["tris"]
    tree = BVHTree.FromPolygons(verts.tolist(), tris.tolist(), all_triangles=True)

    def fn(points):
        n = len(points)
        loc = np.zeros((n, 3))
        tri = np.zeros(n, np.int64)
        dist = np.full(n, np.inf)
        find = tree.find_nearest
        for i, p in enumerate(points.tolist()):
            hit = find(p)
            if hit[0] is not None:
                loc[i] = hit[0]
                tri[i] = hit[2]
                dist[i] = hit[3]
        a, b, c = verts[tris[tri, 0]], verts[tris[tri, 1]], verts[tris[tri, 2]]
        v0, v1, v2 = b - a, c - a, loc - a
        d00 = (v0 * v0).sum(1)
        d01 = (v0 * v1).sum(1)
        d11 = (v1 * v1).sum(1)
        d20 = (v2 * v0).sum(1)
        d21 = (v2 * v1).sum(1)
        den = d00 * d11 - d01 * d01
        ok = np.abs(den) > 1e-20
        den = np.where(ok, den, 1.0)
        v = np.where(ok, (d11 * d20 - d01 * d21) / den, 0.0)
        w = np.where(ok, (d00 * d21 - d01 * d20) / den, 0.0)
        bary = np.clip(np.stack([1.0 - v - w, v, w], 1), 0.0, 1.0)
        bary /= bary.sum(1, keepdims=True)
        return dist, tri, bary
    return fn
