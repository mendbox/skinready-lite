# SPDX-License-Identifier: GPL-3.0-or-later
"""Rough-mesh voxelization (spec 5.2, 5.3). Pure numpy, no bpy.

Grid convention: cell (i, j, k) has its centre at origin + (i + 0.5, j + 0.5, k + 0.5) * h.
Flat index = (i * ny + j) * nz + k (numpy C order). The grid always has a 3-cell empty margin,
so flat-index arithmetic with the 26 neighbour offsets never leaves the grid for a solid cell.
"""
import numpy as np

MARGIN = 3
MAX_GRID_CELLS = 24_000_000
MAX_SOLID_CELLS = 1_500_000


def auto_voxel_size(longest, l_min, lo_div=384, hi_div=96):
    """AUTO rule: h = clamp(L_min / 3, longest / 384, longest / 96)."""
    return float(min(max(l_min / 3.0, longest / lo_div), longest / hi_div))


def make_grid(bbmin, bbmax, h):
    """Origin and dimensions of a grid around a bounding box, with the margin."""
    bbmin = np.asarray(bbmin, np.float64)
    bbmax = np.asarray(bbmax, np.float64)
    origin = bbmin - MARGIN * h
    dims = np.ceil((bbmax - bbmin) / h).astype(np.int64) + 2 * MARGIN + 1
    return origin, (int(dims[0]), int(dims[1]), int(dims[2]))


def limit_voxel_size(bbmin, bbmax, h, max_cells=MAX_GRID_CELLS):
    """Grow h until the grid has at most max_cells cells. Returns (h, limited)."""
    limited = False
    for _ in range(64):
        _, dims = make_grid(bbmin, bbmax, h)
        if dims[0] * dims[1] * dims[2] <= max_cells:
            break
        h *= 1.05
        limited = True
    return h, limited


def cells_of(points, origin, h):
    """Integer cell coordinates of points, shape (n, 3) int64."""
    return np.floor((np.asarray(points, np.float64) - origin) / h).astype(np.int64)


def flat_of(ijk, dims):
    return (ijk[..., 0] * dims[1] + ijk[..., 1]) * dims[2] + ijk[..., 2]


def surface_shell(verts, tris, origin, h, dims, batch_points=1_500_000):
    """Mark every cell touched by a triangle. Samples each triangle on a barycentric grid with
    spacing <= 0.5 h. Ignores normals, manifoldness, self-intersection and duplicates by design."""
    n_cells = dims[0] * dims[1] * dims[2]
    mark = np.zeros(n_cells, np.bool_)
    verts = np.asarray(verts, np.float64)
    hi = np.array(dims, np.int64) - 1

    def put(points):
        ijk = cells_of(points, origin, h)
        np.clip(ijk, 0, hi, out=ijk)
        mark[flat_of(ijk, dims)] = True

    if len(verts):
        put(verts)                      # also covers degenerate triangles and loose vertices
    if len(tris):
        a = verts[tris[:, 0]]
        b = verts[tris[:, 1]]
        c = verts[tris[:, 2]]
        longest = np.sqrt(np.maximum(np.maximum(((b - a) ** 2).sum(1), ((c - b) ** 2).sum(1)),
                                     ((a - c) ** 2).sum(1)))
        m = np.maximum(1, np.ceil(longest / (0.5 * h))).astype(np.int64)
        m[~np.isfinite(longest)] = 1
        for mm in np.unique(m):
            sel = np.flatnonzero(m == mm)
            if mm == 1:
                continue                # corners only: already marked through the vertices
            i, j = np.meshgrid(np.arange(mm + 1), np.arange(mm + 1), indexing="ij")
            keep = (i + j) <= mm
            u = (i[keep] / mm)[None, :, None]
            v = (j[keep] / mm)[None, :, None]
            w = 1.0 - u - v
            chunk = max(1, batch_points // u.shape[1])
            for s in range(0, len(sel), chunk):
                t = sel[s:s + chunk]
                pts = a[t][:, None, :] * w + b[t][:, None, :] * u + c[t][:, None, :] * v
                put(pts.reshape(-1, 3))
    return mark.reshape(dims)


def segment_shell(verts, edges, origin, h, dims):
    """Cells touched by loose edges (meshes with no faces)."""
    mark = np.zeros(dims[0] * dims[1] * dims[2], np.bool_)
    verts = np.asarray(verts, np.float64)
    hi = np.array(dims, np.int64) - 1
    for e0, e1 in np.asarray(edges).reshape(-1, 2):
        a, b = verts[e0], verts[e1]
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / (0.5 * h))))
        t = np.linspace(0.0, 1.0, n + 1)[:, None]
        ijk = np.clip(cells_of(a + (b - a) * t, origin, h), 0, hi)
        mark[flat_of(ijk, dims)] = True
    return mark.reshape(dims)


def _dilate1(g):
    """One step of 26-neighbourhood dilation (separable: three axis passes)."""
    out = g.copy()
    out[1:] |= g[:-1]
    out[:-1] |= g[1:]
    t = out.copy()
    out[:, 1:] |= t[:, :-1]
    out[:, :-1] |= t[:, 1:]
    t = out.copy()
    out[:, :, 1:] |= t[:, :, :-1]
    out[:, :, :-1] |= t[:, :, 1:]
    return out


def dilate(g, r):
    for _ in range(int(r)):
        g = _dilate1(g)
    return g


def erode(g, r):
    if r <= 0:
        return g
    return ~dilate(~g, r)


def exterior_flood(blocked):
    """Cells reachable from the grid border through non-blocked cells (6-neighbourhood).
    Six cumulative-OR axis passes mark everything visible from a grid face; a frontier flood on
    flat indices finishes the pockets. Returns (exterior mask, number of frontier steps)."""
    ext = np.zeros(blocked.shape, np.bool_)
    for axis in range(3):
        ext |= ~np.logical_or.accumulate(blocked, axis=axis)
        rev = np.flip(blocked, axis=axis)
        ext |= ~np.flip(np.logical_or.accumulate(rev, axis=axis), axis=axis)
    rem = ~blocked & ~ext                          # free cells not yet known to be outside
    steps = 0
    if not rem.any():
        return ext, steps
    nx, ny, nz = blocked.shape
    # first frontier: remaining cells that touch an exterior cell
    touch = np.zeros(blocked.shape, np.bool_)
    touch[1:] |= ext[:-1]
    touch[:-1] |= ext[1:]
    touch[:, 1:] |= ext[:, :-1]
    touch[:, :-1] |= ext[:, 1:]
    touch[:, :, 1:] |= ext[:, :, :-1]
    touch[:, :, :-1] |= ext[:, :, 1:]
    front = np.flatnonzero(touch & rem)
    del touch
    remf = rem.reshape(-1)
    extf = ext.reshape(-1)
    offs = np.array([ny * nz, -ny * nz, nz, -nz, 1, -1], np.int64)
    while front.size:
        steps += 1
        remf[front] = False
        extf[front] = True
        nb = (front[:, None] + offs[None, :]).reshape(-1)   # rem cells are never on the border
        nb = nb[remf[nb]]
        if nb.size == 0:
            break
        remf[nb] = False                                    # dedupe through the mask
        extf[nb] = True
        front = nb if nb.size < 64 else np.unique(nb)
    return ext, steps


def solidify(shell, gap_close=1, open_dilate=0):
    """Shell -> solid (closing, flood, erode back). Returns (solid, info dict)."""
    shell_d = dilate(shell, gap_close) if gap_close > 0 else shell
    ext, steps = exterior_flood(shell_d)
    closed = ~ext                                   # interior plus dilated shell
    interior = closed & ~shell_d
    solid = erode(closed, gap_close) | shell
    n_thin = 0
    if open_dilate > 0:
        # shell cells with no enclosed volume near them: open sheets (single-sided clothing)
        thin = shell & ~dilate(interior, gap_close + 1)
        n_thin = int(thin.sum())
        if n_thin:
            solid |= dilate(thin, open_dilate)
    info = {"interior_cells": int(interior.sum()), "flood_steps": steps, "thin_cells": n_thin}
    return solid, info


def voxelize(meshes, h, gap_close=1, open_dilate=0, loose_edges=None):
    """meshes: list of (verts float (n,3), tris int (m,3)) in world space, voxelized together.
    Returns dict(solid, origin, h, dims, info). h is taken as given (caps are applied by the caller)."""
    allv = np.concatenate([np.asarray(v, np.float64).reshape(-1, 3) for v, _ in meshes])
    bbmin, bbmax = allv.min(0), allv.max(0)
    origin, dims = make_grid(bbmin, bbmax, h)
    shell = np.zeros(dims, np.bool_)
    for i, (v, t) in enumerate(meshes):
        shell |= surface_shell(v, np.asarray(t, np.int64).reshape(-1, 3), origin, h, dims)
        if loose_edges is not None and loose_edges[i] is not None and len(loose_edges[i]):
            shell |= segment_shell(v, loose_edges[i], origin, h, dims)
    solid, info = solidify(shell, gap_close, open_dilate)
    info["shell_cells"] = int(shell.sum())
    info["solid_cells"] = int(solid.sum())
    info["grid_cells"] = int(dims[0] * dims[1] * dims[2])
    return {"solid": solid, "origin": origin, "h": float(h), "dims": dims, "info": info}
