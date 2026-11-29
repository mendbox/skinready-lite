# SPDX-License-Identifier: GPL-3.0-or-later
"""Body parts that touch (a character made of closed pieces: torso, arms, legs, head). Pure numpy, no bpy.

The voxel solid fuses two pieces wherever their surfaces touch, so the weight field runs straight
across the contact: an arm that hangs against the ribs hands its bone to the side of the torso, and
the torso follows the arm when it is raised. A piece is told from its neighbour by the bones that
run inside it. A bone that lies inside one piece only is foreign to the other pieces and keeps its
weight on them only near the joint where the skeleton passes from one piece to the other."""
import numpy as np

from . import voxel

SAMPLES = 9                  # points along a bone for the inside test


def bone_inside(pos, tri_nodes, tri_island, islands, heads, tails, h, gap_close=1, tick=None):
    """Which points of each bone lie inside each given island: (len(islands), B, SAMPLES) bool, and
    the points (B, SAMPLES, 3). Each island is voxelized on its own (its bounding box, cell size h)
    and filled like the solid. A thick-walled open piece (trousers with an inner side) holds
    nothing: its hollow is open to the outside."""
    t = np.linspace(0.0, 1.0, SAMPLES)[None, :, None]
    pts = (heads[:, None, :] * (1.0 - t) + tails[:, None, :] * t).reshape(-1, 3)
    out = np.zeros((len(islands), len(heads), SAMPLES), bool)
    for i, isl in enumerate(islands):
        tri = tri_nodes[tri_island == isl]
        if len(tri) == 0:
            continue
        used, local = np.unique(tri, return_inverse=True)
        v = pos[used]
        origin, dims = voxel.make_grid(v.min(0), v.max(0), h)
        shell = voxel.surface_shell(v, local.reshape(-1, 3), origin, h, dims)
        solid, _ = voxel.solidify(shell, gap_close, 0)
        ijk = voxel.cells_of(pts, origin, h)
        ok = ((ijk >= 0) & (ijk < np.array(dims))).all(1)
        ins = np.zeros(len(pts), bool)
        ins[ok] = solid[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
        out[i] = ins.reshape(-1, SAMPLES)
        if tick is not None:
            tick()
    return out, pts.reshape(-1, SAMPLES, 3)


def entry_joints(foreign, heads, dparents, deform):
    """For each foreign bone the joint where the skeleton leaves the other bones towards it:
    (B, 3) points, NaN for the bones that are not foreign or have no way to the others.
    Walks the deform tree outwards from the bones that are not foreign."""
    n = len(heads)
    joint = np.full((n, 3), np.nan)
    kids = [[] for _ in range(n)]
    for b in range(n):
        if deform[b] and dparents[b] >= 0:
            kids[dparents[b]].append(b)
    seen = deform & ~foreign
    front = list(np.flatnonzero(seen))
    while front:
        nxt = []
        for u in front:
            near = list(kids[u]) + ([int(dparents[u])] if dparents[u] >= 0 else [])
            for v in near:
                if seen[v]:
                    continue
                seen[v] = True
                if foreign[u]:
                    joint[v] = joint[u]
                else:                       # the joint between a parent and its child is the child's head
                    joint[v] = heads[v] if dparents[v] == u else heads[u]
                nxt.append(v)
        front = nxt
    return joint


def isolation(pos, inv, counts, diag, closed, exposed, tri_nodes, heads, tails, dparents, deform, h, height,
              gap_close=1, own_share=0.5, min_nodes=0.02, min_size=0.1, max_parts=12,
              reach=1.0, fade=2.0, tick=None):
    """Factor (V, B) in [0, 1] for the weights, or None when the character is not made of parts
    that hold bones of their own. Second value: a report dict.
    Parts: closed islands with at least min_nodes of all nodes and min_size * height across, the
    max_parts largest. A part owns a bone when own_share of the bone is inside it. A bone that
    other parts own is foreign to every part that does not own it and owns some bone alone (a
    part with no bone of its own, such as hair over the head, is left as it is). On such a part the
    bone keeps its weight within reach * r of its entry joint and of the piece of the bone that is
    inside the part (a shoulder that sits in the torso), and has none beyond fade * r. r = the
    distance from the joint to the outside of the character (the thickness of the limb there),
    at least 2 cells."""
    n_nodes = len(pos)
    info = {"parts": 0, "foreign_pairs": 0}
    cand = np.flatnonzero(closed & (counts >= min_nodes * n_nodes) & (diag >= min_size * height))
    if cand.size < 2:
        return None, info
    cand = cand[np.argsort(-counts[cand], kind="stable")][:max_parts]
    tri_nodes = np.asarray(tri_nodes, np.int64).reshape(-1, 3)
    inside, pts = bone_inside(pos, tri_nodes, inv[tri_nodes[:, 0]], cand, heads, tails, h, gap_close, tick)
    inside[:, ~deform] = False
    share = inside.mean(2)
    own = share >= own_share
    alone = own & (own.sum(0) == 1)[None, :]            # the only part that holds this bone
    active = alone.any(1)
    info["parts"] = int(active.sum())
    if active.sum() < 2:
        return None, info
    owned_elsewhere = own.any(0)[None, :] & ~own
    foreign = owned_elsewhere & active[:, None]
    if not foreign.any():
        return None, info
    out_pos = pos[exposed] if exposed.any() else pos
    mask = np.ones((n_nodes, len(heads)), np.float32)
    radius = {}
    for i in np.flatnonzero(foreign.any(1)):
        rows = np.flatnonzero(inv == cand[i])
        joint = entry_joints(foreign[i], heads, dparents, deform)
        for b in np.flatnonzero(foreign[i]):
            if not np.isfinite(joint[b]).all():
                continue
            key = tuple(np.round(joint[b], 6))
            if key not in radius:
                radius[key] = max(float(np.sqrt(((out_pos - joint[b]) ** 2).sum(1).min())), 2.0 * h)
            r = radius[key]
            d = np.sqrt(((pos[rows] - joint[b]) ** 2).sum(1))
            for q in pts[b][inside[i, b]]:
                d = np.minimum(d, np.sqrt(((pos[rows] - q) ** 2).sum(1)))
            x = np.clip((d - reach * r) / max((fade - reach) * r, 1e-9), 0.0, 1.0)
            mask[rows, b] = 1.0 - x * x * (3.0 - 2.0 * x)
            info["foreign_pairs"] += 1
        if tick is not None:
            tick()
    info["radius_cells"] = [round(v / h, 2) for v in radius.values()]
    info["part_nodes"] = [int(counts[c]) for c in cand[active]]
    return (mask if info["foreign_pairs"] else None), info
