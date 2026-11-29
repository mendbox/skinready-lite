# SPDX-License-Identifier: GPL-3.0-or-later
"""Harmonic skin weights on the solid voxel graph (BEAT-B-PLAN section 10). Pure numpy, no bpy.

One column per bone. The seed cells of a bone are fixed at 1 for it and 0 for the others; every
other solid cell takes the weighted mean of its solid neighbours (zero flux through the surface
of the solid). Source term of bone heat: a free cell is also pulled to its nearest bone with
strength c * h^2 / d_min^2 (in units of one face link)."""
import time

import numpy as np

from .geodesic import OFFS, STEP


def stencil(kind=6):
    """Columns of the 26-neighbour table and their link weights. 6: face neighbours, weight 1.
    26: all neighbours, weight 1 / step^2 (1, 1/2, 1/3)."""
    if int(kind) == 26:
        return np.arange(26), (1.0 / (STEP * STEP)).astype(np.float32)
    cols = np.flatnonzero(np.abs(OFFS).sum(1) == 1)
    return cols, np.ones(len(cols), np.float32)


def reachable(nbr, cols, start):
    """Cells linked to a start cell through the stencil (flood fill)."""
    seen = np.zeros(nbr.shape[0], bool)
    front = np.unique(np.asarray(start, np.int64))
    seen[front] = True
    while front.size:
        nb = nbr[front][:, cols].ravel()
        nb = nb[nb >= 0]
        nb = np.unique(nb[~seen[nb]])
        seen[nb] = True
        front = nb
    return seen


def _dots(a, b):
    return np.einsum("ij,ij->j", a, b, dtype=np.float64)


def solve(nbr, seeds, kind=6, x0=None, source=None, tol=1e-3, check_every=50, max_iter=6000, tick=None,
          max_seconds=0.0, pulse=None):
    """nbr: (n, 26) solid neighbour table (-1 = not solid). seeds: one int array of fixed cells per
    bone (K arrays). x0: optional (n, K) start values. source: optional (H (n,), P (n, K)) with
    H >= 0 the pull strength and P the target row of each cell.
    Returns (W (n, K) float32, info). Cells with no link to any fixed cell get a zero row and
    info["unreached"] counts them. Preconditioned conjugate gradient, one independent system per
    column: a column stops when none of its values moved more than `tol` over `check_every`
    iterations, or when it breaks down (it then keeps its last good values, info["diverged"]).
    max_seconds > 0 stops the columns still running after that time (info["timeout"]). Rows that
    are not finite come back as zero rows (info["nonfinite"]).
    tick(iteration, change) is called at every such check (progress; it may raise to cancel).
    pulse() is called after every iteration and between the set-up steps: a point where the caller
    may pause or cancel (by raising). It gets no values and changes nothing in the solve."""
    if pulse is None:
        def pulse():
            return None
    n, k = nbr.shape[0], len(seeds)
    cols, wts = stencil(kind)
    fixed_val = np.zeros((n, k), np.float32)
    for j, s in enumerate(seeds):
        if len(s):
            fixed_val[np.asarray(s, np.int64), j] += 1.0
    tot = fixed_val.sum(1)
    is_fixed = tot > 0
    fixed_val[is_fixed] /= tot[is_fixed, None]            # a cell seeded by several bones splits
    info = {"cells": int(n), "bones": int(k), "fixed": int(is_fixed.sum()), "stencil": int(len(cols)),
            "iterations": 0, "converged": True, "change": 0.0, "unreached": 0, "diverged": 0,
            "unfinished": 0, "timeout": False, "nonfinite": 0, "residual": 0.0, "noise_stops": 0}
    out = fixed_val.copy()
    if not is_fixed.any():
        info["unreached"] = int(n)
        return out, info
    reach = reachable(nbr, cols, np.flatnonzero(is_fixed))
    free = np.flatnonzero(reach & ~is_fixed)
    info["unreached"] = int(n - reach.sum())
    pulse()
    nf = int(free.size)
    if nf == 0:
        return out, info
    to_free = np.full(n + 1, nf, np.int64)                # nf = the zero row appended below
    to_free[free] = np.arange(nf)
    sub = nbr[free][:, cols]                              # (nf, c) solid numbers or -1
    solid_nb = sub >= 0
    fnb = to_free[np.where(solid_nb, sub, n)]             # free neighbour number, or nf
    diag = (solid_nb * wts[None, :]).sum(1).astype(np.float32)
    rhs = np.zeros((nf, k), np.float32)
    ext_fixed = np.concatenate([fixed_val, np.zeros((1, k), np.float32)])
    for c in range(len(cols)):
        rhs += wts[c] * ext_fixed[np.where(solid_nb[:, c], sub[:, c], n)]   # free cells have a 0 row
    if source is not None:
        hs = np.asarray(source[0], np.float32)[free]
        diag = diag + hs
        rhs += hs[:, None] * np.asarray(source[1], np.float32)[free]
    diag = np.maximum(diag, 1e-12)[:, None]
    pulse()

    def apply(x):
        ext = np.concatenate([x, np.zeros((1, x.shape[1]), np.float32)])
        y = diag * x
        for c in range(len(cols)):
            y -= wts[c] * ext[fnb[:, c]]
        return y

    # Every column is its own system. A column leaves the iteration as soon as it has settled
    # (or broken down): iterating a settled column in float32 only feeds rounding noise back in,
    # and that noise can grow without bound.
    x = np.zeros((nf, k), np.float32) if x0 is None else np.clip(np.nan_to_num(np.asarray(x0, np.float32)[free]), 0.0, 1.0)
    done = x.copy()
    act = np.arange(k)                                    # columns still iterating
    b = rhs
    r = b - apply(x)
    z = r / diag
    p = z.copy()
    rz = _dots(r, z)
    ref = np.maximum(np.maximum(rz, _dots(b, b / diag)), 1e-30)
    snap = x.copy()
    best, best_rz = x.copy(), rz.copy()                   # per column: the values with the smallest residual
    it = 0
    t_start = time.perf_counter()
    info.update({"converged": False, "diverged": 0, "unfinished": 0, "timeout": False, "noise_stops": 0})
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        while it < max_iter and act.size:
            ap = apply(p)
            pap = _dots(p, ap)
            live = np.isfinite(pap) & (pap > 1e-30) & np.isfinite(rz)
            alpha = np.where(live, rz / np.where(live, pap, 1.0), 0.0)
            alpha = np.where(np.isfinite(alpha), alpha, 0.0).astype(np.float32)
            x += alpha[None, :] * p
            r -= alpha[None, :] * ap
            z = r / diag
            rz_new = _dots(r, z)
            ok = live & (rz > 1e-30)
            beta = np.where(ok, rz_new / np.where(ok, rz, 1.0), 0.0)
            beta = np.where(np.isfinite(beta), beta, 0.0).astype(np.float32)
            p = z + beta[None, :] * p
            rz = rz_new
            it += 1
            pulse()
            if it % check_every:
                continue
            ch = np.abs(x - snap).max(0)
            # Harmonic values stay within 0..1; a column outside that, or with a residual far above
            # its start, has broken down and goes back to its best values.
            bad = ~np.isfinite(ch) | ~np.isfinite(rz) | (rz > 100.0 * ref) | ~(np.abs(x).max(0) < 1.5)
            better = ~bad & (rz < best_rz)
            best[:, better] = x[:, better]
            best_rz[better] = rz[better]
            if bad.any():
                # Breaking down after the residual fell by 1e3 is rounding noise at the solution:
                # the best values are the answer. Only a column that never got there counts.
                x[:, bad] = best[:, bad]
                info["diverged"] += int((bad & (best_rz > 1e-6 * ref)).sum())
                info["noise_stops"] += int((bad & (best_rz <= 1e-6 * ref)).sum())
            settled = ~bad & ((ch < tol) | (rz <= 1e-12 * ref))   # 1e-12: the float32 floor
            going = ~bad & ~settled
            info["change"] = float(ch[going].max()) if going.any() else float(ch[settled].max()) if settled.any() else 0.0
            if tick is not None:
                tick(it, info["change"])
            if max_seconds and time.perf_counter() - t_start > max_seconds and going.any():
                info["timeout"] = True
                info["unfinished"] = int(going.sum())
                x[:, going] = best[:, going]
                going[:] = False
            if not going.all():
                stop = ~going
                done[:, act[stop]] = x[:, stop]
                act = act[going]
                x, r, p, b, best = x[:, going], r[:, going], p[:, going], b[:, going], best[:, going]
                rz, ref, best_rz = rz[going], ref[going], best_rz[going]
            if act.size and it % (4 * check_every) == 0:  # float32: refresh the true residual
                r = b - apply(x)
                rz = _dots(r, r / diag)
                best_rz = np.minimum(best_rz, np.where(np.isfinite(rz), rz, best_rz))
            snap = x.copy()
        if act.size:                                      # max_iter reached
            done[:, act] = best
            info["unfinished"] = int(act.size)
        info["iterations"] = it
        info["converged"] = info["unfinished"] == 0 and info["diverged"] == 0
        rr = rhs - apply(done)
        res = np.sqrt(_dots(rr, rr).max() / max(float(_dots(rhs, rhs).max()), 1e-30))
        info["residual"] = float(res) if np.isfinite(res) else float("inf")
    out[free] = np.clip(done, 0.0, 1.0)
    nonfinite = ~np.isfinite(out).all(1)
    out[nonfinite] = 0.0                                  # a zero row = no value: the caller falls back
    info["nonfinite"] = int(nonfinite.sum())
    if not np.isfinite(info["change"]):
        info["change"] = float("inf")
    return out, info


def nearest_source(cell_dist, h, strength):
    """Bone heat's source term on the grid. cell_dist (n, K) through-the-solid distances.
    H = strength * h^2 / max(d_min, h / 2)^2; P = 1 on the nearest bone (ties within 1 % share).
    strength: one number, or one per bone (K,): a cell takes the strength of its nearest bone."""
    d = np.where(np.isfinite(cell_dist), cell_dist, np.inf)
    d_min = d.min(1)
    ok = np.isfinite(d_min)
    st = np.broadcast_to(np.asarray(strength, np.float32), (d.shape[1],))[d.argmin(1)]
    hs = np.zeros(len(d), np.float32)
    hs[ok] = st[ok] * h * h / np.maximum(d_min[ok], 0.5 * h) ** 2
    near = (d <= (1.01 * d_min + 1e-6 * h)[:, None]) & ok[:, None]
    p = near.astype(np.float32)
    p /= np.maximum(p.sum(1, keepdims=True), 1.0)
    return hs, p


def sample(graph, cell_w, cidx, cw):
    """Per-cell weights (n, K) at the vertices: trilinear over the solid and its halo. A halo cell
    takes the mean of its solid neighbours that carry a value. Returns (V, K) float32, rows that
    sum to 1, or a zero row where no corner has a value."""
    k = cell_w.shape[1]
    has = cell_w.sum(1) > 1e-6
    ext = np.concatenate([np.where(has[:, None], cell_w, 0.0).astype(np.float32), np.zeros((1, k), np.float32)])
    ext_has = np.append(has, False)
    wts = (1.0 / (STEP * STEP)).astype(np.float32)
    halo = np.zeros((graph.n_halo, k), np.float32)
    hsum = np.zeros(graph.n_halo, np.float32)
    for c in range(26):
        t = graph.halo_nbr[:, c]
        t = np.where(t >= 0, t, graph.n)
        halo += wts[c] * ext[t]
        hsum += wts[c] * ext_has[t]
    halo /= np.maximum(hsum, 1e-12)[:, None]
    full = np.concatenate([ext[:-1], halo, np.zeros((1, k), np.float32)])
    full_has = np.concatenate([has, hsum > 0, [False]])
    last = len(full) - 1
    out = np.zeros((len(cidx), k), np.float32)
    best = np.zeros((len(cidx), k), np.float32)           # for rows whose trilinear weights are all 0
    for c in range(8):
        t = np.where(cidx[:, c] >= 0, cidx[:, c], last)
        ok = full_has[t]
        out += (cw[:, c] * ok)[:, None] * full[t]
        need = ok & (best.sum(1) <= 0)
        best[need] = full[t[need]]
    s = out.sum(1)
    flat = s <= 1e-9
    out[flat] = best[flat]
    s = out.sum(1, keepdims=True)
    return np.where(s > 1e-9, np.clip(out, 0.0, None) / np.maximum(s, 1e-9), 0.0).astype(np.float32)
