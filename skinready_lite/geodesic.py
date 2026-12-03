# SPDX-License-Identifier: GPL-3.0-or-later
"""Solid-cell voxel graph and through-the-solid distances from bone segments (spec 5.4).
Pure numpy, no bpy. Every array here is flat over the N solid cells; no dense per-bone cubes."""
import numpy as np

from .voxel import cells_of, flat_of

OFFS = np.array([(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                 if (dx, dy, dz) != (0, 0, 0)], np.int64)
STEP = np.sqrt((OFFS ** 2).sum(1)).astype(np.float32)        # 1, sqrt 2, sqrt 3 (times h)


class Graph:
    """Numbered solid cells with a 26-neighbour index table (-1 = not solid)."""

    def __init__(self, solid, origin, h):
        self.dims = solid.shape
        self.origin = np.asarray(origin, np.float64)
        self.h = float(h)
        nx, ny, nz = solid.shape
        self.flat = np.flatnonzero(solid)                    # sorted flat grid index per solid cell
        self.n = int(self.flat.size)
        self.index = np.full(solid.size, -1, np.int32)       # grid cell -> solid number
        self.index[self.flat] = np.arange(self.n, dtype=np.int32)
        self.nbr = np.empty((self.n, 26), np.int32)
        for d in range(26):
            off = (OFFS[d, 0] * ny + OFFS[d, 1]) * nz + OFFS[d, 2]
            self.nbr[:, d] = self.index[self.flat + off]     # the margin keeps this in range
        ijk = np.empty((self.n, 3), np.int32)
        ijk[:, 0] = self.flat // (ny * nz)
        ijk[:, 1] = (self.flat // nz) % ny
        ijk[:, 2] = self.flat % nz
        self.ijk = ijk
        # Halo: the non-solid cells that touch the solid. They never carry the wavefront (so they
        # cannot bridge an air gap); they only receive a value from their solid neighbours, so
        # the trilinear stencil of a surface vertex always has 8 valid corners. Without the halo
        # the stencil loses corners along the surface and the distance jumps by up to one cell.
        from .voxel import dilate
        halo = dilate(solid, 1) & ~solid
        self.halo_flat = np.flatnonzero(halo)
        self.n_halo = int(self.halo_flat.size)
        self.halo_nbr = np.empty((self.n_halo, 26), np.int32)
        for d in range(26):
            off = (OFFS[d, 0] * ny + OFFS[d, 1]) * nz + OFFS[d, 2]
            self.halo_nbr[:, d] = self.index[self.halo_flat + off]
        self.index[self.halo_flat] = self.n + np.arange(self.n_halo, dtype=np.int32)

    def with_halo(self, dist, smooth=0):
        """Per-cell distances extended to the halo cells. A halo cell takes the mean of its solid
        neighbours (weights 1 / step^2): no systematic offset, so a thin sheet crossing the
        lattice does not get banded distances. `smooth` runs that many Jacobi passes on the solid
        cells first (each cell <- half itself, half the mean of its finite neighbours)."""
        wts = (1.0 / (STEP * STEP)).astype(np.float32)
        for _ in range(int(smooth)):
            dist = 0.5 * dist + 0.5 * self._mean(self.nbr, dist, wts, dist)
        return np.concatenate([dist, self._mean(self.halo_nbr, dist, wts, None)])

    @staticmethod
    def _mean(table, dist, wts, fallback):
        ext = np.append(dist, np.float32(np.inf))
        vals = ext[table]
        ok = np.isfinite(vals)
        w = wts[None, :] * ok
        sw = w.sum(1)
        acc = (np.where(ok, vals, 0.0) * w).sum(1)
        out = np.full(len(table), np.inf, np.float32) if fallback is None else fallback.copy()
        good = sw > 0
        if fallback is not None:
            good &= np.isfinite(fallback)
        out[good] = acc[good] / sw[good]
        return out

    def centres(self, cells=None):
        ijk = self.ijk if cells is None else self.ijk[cells]
        return self.origin + (ijk + 0.5) * self.h

    def lookup(self, ijk):
        """Solid numbers of integer cell coordinates (..., 3); -1 outside the grid or not solid."""
        dims = np.array(self.dims, np.int64)
        ok = ((ijk >= 0) & (ijk < dims)).all(-1)
        safe = np.where(ok[..., None], ijk, 0)
        return np.where(ok, self.index[flat_of(safe, self.dims)], -1)


def point_segment_distance(p, a, b):
    """Distance from points p (n, 3) to the segment a-b."""
    ab = b - a
    den = float(ab @ ab)
    if den < 1e-20:
        return np.linalg.norm(p - a, axis=-1)
    t = np.clip(((p - a) @ ab) / den, 0.0, 1.0)
    return np.linalg.norm(p - (a + t[..., None] * ab), axis=-1)


def inside_run(graph, head, tail):
    """How a bone segment lies in the solid, sampled every half cell: the share of the samples in a
    solid cell, and the place (0..1 along the bone) of the last sample of the first run of solid
    samples (a break of one cell does not end the run); None when no sample is in the solid."""
    h = graph.h
    head = np.asarray(head, np.float64)
    tail = np.asarray(tail, np.float64)
    n = max(1, int(np.ceil(float(np.linalg.norm(tail - head)) / (0.5 * h))))
    t = np.linspace(0.0, 1.0, n + 1)
    idx = graph.lookup(cells_of(head + (tail - head) * t[:, None], graph.origin, h))
    ins = (idx >= 0) & (idx < graph.n)
    if not ins.any():
        return 0.0, None
    last = first = int(np.argmax(ins))
    for i in range(first + 1, n + 1):
        if ins[i]:
            last = i
        elif i - last > 2:
            break
    return float(ins.mean()), float(t[last])


def bone_seeds(graph, head, tail, r_snap=None):
    """Seed cells of one bone: solid cells on the segment; samples outside the solid snap to the
    nearest solid cell within r_snap. Returns (cells, start distances, number of snapped samples)."""
    h = graph.h
    head = np.asarray(head, np.float64)
    tail = np.asarray(tail, np.float64)
    length = float(np.linalg.norm(tail - head))
    if r_snap is None:
        r_snap = max(2.0 * h, 0.15 * length)
    n = max(1, int(np.ceil(length / (0.5 * h))))
    pts = head + (tail - head) * np.linspace(0.0, 1.0, n + 1)[:, None]
    ijk = cells_of(pts, graph.origin, h)
    idx = graph.lookup(ijk)
    idx = np.where(idx < graph.n, idx, -1)             # halo cells are not solid
    cells = [idx[idx >= 0]]
    out = np.flatnonzero(idx < 0)
    snapped = 0
    if out.size:
        r = int(np.ceil(r_snap / h))
        r = min(r, 12)
        rng = np.arange(-r, r + 1)
        cube = np.stack(np.meshgrid(rng, rng, rng, indexing="ij"), -1).reshape(-1, 3)
        cube = cube[(cube ** 2).sum(1) <= r * r]
        # unique outside cells only: many samples share a cell
        ucell = np.unique(ijk[out], axis=0)
        for s in range(0, len(ucell), 64):
            part = ucell[s:s + 64]
            cand = part[:, None, :] + cube[None, :, :]
            cidx = graph.lookup(cand)
            cidx = np.where(cidx < graph.n, cidx, -1)
            d2 = ((cube ** 2).sum(1)[None, :]).astype(np.float64).repeat(len(part), 0)
            d2[cidx < 0] = np.inf
            best = d2.argmin(1)
            ok = np.isfinite(d2[np.arange(len(part)), best])
            got = cidx[np.arange(len(part)), best][ok]
            snapped += int(ok.sum())
            cells.append(got)
    cells = np.unique(np.concatenate(cells)) if cells else np.empty(0, np.int64)
    if cells.size == 0:
        return cells.astype(np.int64), np.empty(0, np.float32), 0
    d0 = point_segment_distance(graph.centres(cells), head, tail).astype(np.float32)
    return cells.astype(np.int64), d0, snapped


def wavefront(nbr, h, seeds, seed_d, reach):
    """Bucketed wavefront (Dial's variant of Dijkstra) with chamfer steps h, h*sqrt2, h*sqrt3.
    Buckets are h wide and every edge is >= h, so the cells of the current bucket are final and
    each cell is expanded once. Returns float32 distances, inf beyond `reach` or unreachable."""
    n = nbr.shape[0]
    dist = np.full(n, np.inf, np.float32)
    if seeds.size == 0:
        return dist
    order = np.argsort(-seed_d, kind="stable")
    dist[seeds[order]] = seed_d[order]                # the smallest start value wins on repeats
    cand = np.unique(seeds)
    w = STEP * np.float32(h)
    t = np.float32(h)
    limit = np.float32(reach)
    while cand.size:
        d = dist[cand]
        m = d < t
        if m.any():
            cur = cand[m]
            dc = d[m]
            fresh = [cand[~m]]
            nb = nbr[cur]
            for j in range(26):
                tgt = nb[:, j]
                v = tgt >= 0
                tg = tgt[v]
                nd = dc[v] + w[j]
                old = dist[tg]
                better = nd < old
                tg = tg[better]
                dist[tg] = nd[better]
                fresh.append(tg[np.isinf(old[better])])
            cand = np.concatenate(fresh)
        if t > limit:
            break
        t += np.float32(h)
    dist[dist > limit] = np.inf
    return dist


def vertex_corners(graph, points):
    """Trilinear sampling stencil: for each point the 8 surrounding cell centres as solid numbers
    (V, 8) and their weights (V, 8). Points with no solid corner fall back to the nearest solid
    cell within 2 cells (weight 1, plus an offset distance); if none, the row stays all -1."""
    g = (np.asarray(points, np.float64) - graph.origin) / graph.h - 0.5
    i0 = np.floor(g).astype(np.int64)
    f = (g - i0).astype(np.float32)
    v = len(g)
    cidx = np.empty((v, 8), np.int32)
    cw = np.empty((v, 8), np.float32)
    k = 0
    for dx in (0, 1):
        wx = f[:, 0] if dx else 1.0 - f[:, 0]
        for dy in (0, 1):
            wy = f[:, 1] if dy else 1.0 - f[:, 1]
            for dz in (0, 1):
                wz = f[:, 2] if dz else 1.0 - f[:, 2]
                cidx[:, k] = graph.lookup(i0 + np.array([dx, dy, dz]))
                cw[:, k] = wx * wy * wz
                k += 1
    extra = np.zeros(v, np.float32)
    lost = np.flatnonzero((cidx < 0).all(1))
    n_far = 0
    if lost.size:
        rng = np.arange(-2, 3)
        cube = np.stack(np.meshgrid(rng, rng, rng, indexing="ij"), -1).reshape(-1, 3)
        home = cells_of(np.asarray(points, np.float64)[lost], graph.origin, graph.h)
        for s in range(0, len(lost), 4096):
            part = home[s:s + 4096]
            cand = graph.lookup(part[:, None, :] + cube[None, :, :])
            ctr = graph.origin + (part[:, None, :] + cube[None, :, :] + 0.5) * graph.h
            d = np.linalg.norm(ctr - np.asarray(points, np.float64)[lost[s:s + 4096]][:, None, :], axis=-1)
            d[cand < 0] = np.inf
            best = d.argmin(1)
            rows = np.arange(len(part))
            ok = np.isfinite(d[rows, best])
            li = lost[s:s + 4096][ok]
            cidx[li, 0] = cand[rows, best][ok]
            cw[li, 0] = 1.0
            extra[li] = d[rows, best][ok]
            n_far += int((~ok).sum())
    return cidx, cw, extra, n_far


def sample_vertices(dist, cidx, cw, extra):
    """Distance at the vertices from per-cell distances: trilinear over the solid, finite corners."""
    d = dist[np.maximum(cidx, 0)]
    ok = (cidx >= 0) & np.isfinite(d)
    w = cw * ok
    s = w.sum(1)
    val = (w * np.where(ok, d, 0.0)).sum(1)
    out = np.full(len(cidx), np.inf, np.float32)
    good = s > 1e-9
    out[good] = val[good] / s[good] + extra[good]
    # corners exist but all trilinear weights are ~0 (point exactly on a cell centre plane)
    edge = ~good & ok.any(1)
    if edge.any():
        dd = np.where(ok[edge], d[edge], np.inf)
        out[edge] = dd.min(1) + extra[edge]
    return out


def bone_reach(lengths, parents, factor=2.5):
    """R_b = factor * max(own length, parent length, longest child length)."""
    lengths = np.asarray(lengths, np.float64)
    r = lengths.copy()
    for b, p in enumerate(parents):
        if p >= 0:
            r[b] = max(r[b], lengths[p])
            r[p] = max(r[p], lengths[b])
    return factor * r
