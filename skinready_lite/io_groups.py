# SPDX-License-Identifier: GPL-3.0-or-later
"""Fast vertex group read/write. Uses bpy."""
import numpy as np

QUANT = 4096


def write_weights(obj, bone_names, w, columns=None, batched=True):
    """Write a dense (V, B) weight matrix as vertex groups named after the bones.
    Replace semantics per vertex for the listed columns (deform bones): old weights of those
    groups are removed first. Groups of other names are untouched. Returns groups written."""
    n = len(obj.data.vertices)
    cols = range(w.shape[1]) if columns is None else columns
    all_idx = list(range(n))
    written = 0
    for b in cols:
        name = bone_names[b]
        col = w[:, b]
        nz = np.flatnonzero(col > 0)
        vg = obj.vertex_groups.get(name)
        if vg is None:
            if nz.size == 0:
                continue
            vg = obj.vertex_groups.new(name=name)
        else:
            if vg.lock_weight:
                continue
            vg.remove(all_idx)
        if nz.size == 0:
            continue
        written += 1
        if batched:
            q = np.rint(col[nz] * QUANT).astype(np.int64)
            q[q < 1] = 1
            order = np.argsort(q, kind="stable")
            qs, nzs = q[order], nz[order]
            cut = np.flatnonzero(np.diff(qs)) + 1
            starts = np.concatenate([[0], cut])
            ends = np.concatenate([cut, [len(qs)]])
            idx = nzs.tolist()
            add = vg.add
            for s, e in zip(starts.tolist(), ends.tolist()):
                add(idx[s:e], qs[s] / QUANT, 'REPLACE')
        else:
            add = vg.add
            for i, x in zip(nz.tolist(), col[nz].tolist()):
                add((i,), x, 'REPLACE')
    return written


def read_weights(obj, bone_names):
    """Dense (V, B) float32 matrix of the groups named after the bones (missing = 0)."""
    col = {n: i for i, n in enumerate(bone_names)}
    gmap = {g.index: col[g.name] for g in obj.vertex_groups if g.name in col}
    w = np.zeros((len(obj.data.vertices), len(bone_names)), np.float32)
    for v in obj.data.vertices:
        for g in v.groups:
            c = gmap.get(g.group)
            if c is not None:
                w[v.index, c] = g.weight
    return w
