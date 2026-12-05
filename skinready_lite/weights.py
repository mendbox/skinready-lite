# SPDX-License-Identifier: GPL-3.0-or-later
"""Distances to weights, limb isolation, top-k, smoothing, layer snap math, rigid parts
(spec 5.5-5.8, 6.1). Pure numpy, no bpy. Weights are dense float32 (V, B) in the prototype."""
import numpy as np


# ----------------------------------------------------------------------------- formula (5.5)
def raw_weights(dist, height, h, alpha=0.5, gamma=2.0):
    """Distance kernel: w = ((1 - a) / (x + e) + a / (x + e)^2)^gamma, x = D / H, e = 0.5 h / H.
    inf -> 0. Since BEAT-B-PLAN section 10 this is the fallback field and the start value of the
    harmonic solve, not the main field."""
    eps = 0.5 * h / height
    x = dist / np.float32(height) + np.float32(eps)
    inv = np.where(np.isfinite(x), 1.0 / x, 0.0).astype(np.float32)
    w = (1.0 - alpha) * inv + alpha * inv * inv
    return (w ** gamma).astype(np.float32)


# ----------------------------------------------------------------------- hierarchy (5.6)
def deform_parents(parents, deform):
    """Parent of every deform bone in the deform-only hierarchy (non-deform bones skipped).
    Returns an array over ALL bones; -1 = child of the virtual root (or a non-deform bone)."""
    parents = list(parents)
    out = np.full(len(parents), -1, np.int64)
    for b in range(len(parents)):
        if not deform[b]:
            continue
        p = parents[b]
        while p >= 0 and not deform[p]:
            p = parents[p]
        out[b] = p
    return out


def allowed_matrix(dparents, deform, hops=2):
    """allowed[a, b]: bone b may weight a vertex whose nearest bone is a. Ancestors and
    descendants within `hops`; bones directly under the virtual root never isolate each other.
    Returns (matrix, flat) where flat=True means the hierarchy is flat and isolation is off."""
    n = len(dparents)
    deform = np.asarray(deform, bool)
    allowed = np.eye(n, dtype=bool)
    for a in range(n):
        if not deform[a]:
            continue
        p = a
        for _ in range(hops):
            p = dparents[p]
            if p < 0:
                break
            allowed[a, p] = True
            allowed[p, a] = True          # a is a descendant of p within the same hop count
    roots = np.flatnonzero(deform & (np.asarray(dparents) < 0))
    allowed[np.ix_(roots, roots)] = True
    n_def = int(deform.sum())
    flat = n_def > 0 and len(roots) > 0.5 * n_def
    return allowed, bool(flat)


def bone_hops(dparents, deform):
    """Joints between every two deform bones along the deform hierarchy, (B, B) int32. Bones with
    no parent hang on one virtual root, so two of them are 2 apart. Other bones: a large number."""
    n = len(dparents)
    deform = np.asarray(deform, bool)
    big = np.int32(1 << 20)
    hops = np.full((n + 1, n + 1), big, np.int32)          # index n = the virtual root
    up = [int(dparents[b]) if dparents[b] >= 0 else n for b in range(n)]
    for a in np.flatnonzero(deform):
        d, p = 0, int(a)
        while True:                                        # a and its ancestors, with their depth below a
            hops[a, p] = d
            if p == n or d > n:
                break
            d, p = d + 1, up[p]
    for a in np.flatnonzero(deform):
        anc = np.flatnonzero(hops[a] < big)                # through every common ancestor
        via = hops[a, anc][:, None] + hops[:n, anc].T      # (ancestors of a, B)
        hops[a, :n] = np.minimum(hops[a, :n], via.min(0))
    out = hops[:n, :n]
    out[~deform] = big
    out[:, ~deform] = big
    return out


def far_side(w, dist, hops, far_hops=3, island=None, pieces=None, edges=None, pos=None, patch=0.0):
    """Entries of w (V, B) that lie more than far_hops joints from the bone the row belongs to:
    (V, B) bool; the islands that were given one bone as a whole; the rows of the patches that
    were given the bone of the surface around them. A row belongs to its strongest bone, except:
    Patches (edges (E, 2) between rows, pos (V, 3), patch = the largest size): rows joined by edges
    whose bones are within far_hops of each other form regions. A region up to patch across that
    borders a larger one belongs to the bone met most often across that border: thin parts fused
    in the solid (finger tips side by side) share the field at their contact, and a few vertices
    at a nail tip fall to the next finger and pull out into a spike when the fingers part.
    Pieces (ids in island (V,) of the small loose parts): a piece whose rows belong to bones more
    than far_hops apart (a loose nail that lies on one finger and reaches the next) goes as a
    whole to the one of those bones that is nearest (dist, V x B, through the solid) to all its
    rows."""
    n = len(w)
    top = np.argmax(w, axis=1)
    moved = np.zeros(n, bool)
    if edges is not None and pos is not None and patch > 0 and len(edges):
        e = np.asarray(edges, np.int64)
        same = hops[top[e[:, 0]], top[e[:, 1]]] <= far_hops
        if not same.all():
            reg = np.unique(islands(n, e[same]), return_inverse=True)[1]
            n_reg = int(reg.max()) + 1
            lo = np.full((n_reg, 3), np.inf)
            hi = np.full((n_reg, 3), -np.inf)
            np.minimum.at(lo, reg, pos)
            np.maximum.at(hi, reg, pos)
            small = np.linalg.norm(hi - lo, axis=1) <= patch
            cross = e[~same]
            cross = np.concatenate([cross, cross[:, ::-1]])          # (row of a patch, row of a larger region)
            cross = cross[small[reg[cross[:, 0]]] & ~small[reg[cross[:, 1]]]]
            if len(cross):
                n_b = w.shape[1]
                key, cnt = np.unique(reg[cross[:, 0]] * n_b + top[cross[:, 1]], return_counts=True)
                order = np.lexsort((-cnt, key // n_b))               # per patch: the bone met most often first
                first = np.unique(key[order] // n_b, return_index=True)[1]
                bone = np.full(n_reg, -1, np.int64)
                bone[key[order][first] // n_b] = key[order][first] % n_b
                moved = bone[reg] >= 0
                top[moved] = bone[reg[moved]]
    whole = []
    if island is not None and pieces is not None and len(pieces):
        n_isl = int(island.max()) + 1
        lo = np.full(n_isl, w.shape[1], np.int64)
        hi = np.full(n_isl, -1, np.int64)
        np.minimum.at(lo, island, top)
        np.maximum.at(hi, island, top)
        mixed = np.asarray(pieces, np.int64)
        mixed = mixed[lo[mixed] != hi[mixed]]            # rows of the piece name more than one bone
        if mixed.size:
            order = np.argsort(island, kind="stable")
            start = np.searchsorted(island[order], np.arange(n_isl + 1))
            for i in mixed:
                rows = order[start[i]:start[i + 1]]
                cand = np.unique(top[rows])
                if int(hops[np.ix_(cand, cand)].max()) <= far_hops:
                    continue                              # neighbours in the skeleton: an ordinary blend
                d = dist[np.ix_(rows, cand)].astype(np.float64)
                d[~np.isfinite(d)] = 1e30
                top[rows] = int(cand[np.argmin(d.mean(0))])
                whole.append(int(i))
    far = (hops[top] > far_hops) & (w > 0)
    return far, np.array(whole, np.int64), np.flatnonzero(moved)


def far_cut(w, dist, hops, far_hops=3, island=None, pieces=None, edges=None, pos=None, patch=0.0):
    """Zero the far entries of w in place, see far_side(). A row of a patch or of a piece that is
    left with nothing takes the mean of the rows next to it (patch) or of its piece that kept
    something. Returns (rows that lost an entry, pieces given one bone, rows of patches)."""
    far, whole, moved = far_side(w, dist, hops, far_hops, island, pieces, edges, pos, patch)
    w[far] = 0.0
    if moved.size:
        for _ in range(8):                                # inwards from the border of the patch
            empty = np.zeros(len(w), bool)
            empty[moved] = w[moved].sum(1) <= 1e-12
            if not empty.any():
                break
            e = np.asarray(edges, np.int64)
            e = np.concatenate([e, e[:, ::-1]])
            e = e[empty[e[:, 0]] & ~empty[e[:, 1]]]
            if not len(e):
                break
            rows, at = np.unique(e[:, 0], return_inverse=True)
            acc = np.zeros((len(rows), w.shape[1]), np.float64)
            np.add.at(acc, at, w[e[:, 1]])
            w[rows] = acc / np.maximum(np.bincount(at, minlength=len(rows)), 1)[:, None]
    for i in whole:
        rows = np.flatnonzero(island == i)
        left = w[rows].sum(1)
        empty = left <= 1e-6 * max(float(left.max()), 1e-30)
        if empty.any() and not empty.all():
            w[rows[empty]] = w[rows[~empty]].mean(0)
    return int(far.any(1).sum()), int(len(whole)), int(moved.size)


def bone_lineal(dparents, deform):
    """(B, B) bool: the two deform bones are the same or one is an ancestor of the other in the
    deform hierarchy. Bones on different branches (the two thighs, two fingers) are not."""
    n = len(dparents)
    out = np.zeros((n, n), bool)
    for a in np.flatnonzero(np.asarray(deform, bool)):
        p, d = int(a), 0
        while p >= 0 and d <= n:
            out[a, p] = out[p, a] = True
            p, d = int(dparents[p]), d + 1
    return out


def _group_max(vals, group, n):
    """Largest value per group (n groups, 0 where a group is empty). No ufunc.at: slow before NumPy 1.25."""
    out = np.zeros(n, np.float64)
    if len(vals):
        order = np.argsort(group, kind="stable")
        g = group[order]
        first = np.flatnonzero(np.concatenate([[True], g[1:] != g[:-1]]))
        out[g[first]] = np.maximum.reduceat(np.asarray(vals, np.float64)[order], first)
    return out


def leak_cut(w, edges, lineal=None, levels=(0.04, 0.08, 0.16), peak=4.0, home_share=0.25, tick=None):
    """Weight that reached a place through a contact in the solid and not along the surface, cut in
    place. Two limbs that touch in the rest pose (inner thighs) are one piece in the voxel solid,
    and the field of one runs across the contact into the skin of the other: an island of that
    bone's weight in the middle of the other limb, which pulls out into a bulge when the limbs
    part. On the surface such an island is cut off from the rest of the bone's weight: every way
    there over the mesh edges goes through far lower weights. Rule, per bone and level: the rows
    where the bone's share is at least the level, joined by edges, form groups. A group is an
    island when it holds less than home_share of the weight of the largest group in the same piece
    of the mesh (rows joined by edges at all) and its largest share is at least peak times the
    level; its rows are limited to the level below (to nothing under the lowest level). A loose
    part whose only group is its own is left alone: it has its weights from the body next to it.
    lineal (B, B) bool, see bone_lineal(): only rows whose strongest bone is on another branch of
    the skeleton than the bone lose weight (a thigh on the other thigh, a finger on the next
    finger); a bone and its parents or children meet at a joint and blend there in any shape.
    Returns the number of rows that lost weight."""
    n = len(w)
    e = np.asarray(edges, np.int64) if edges is not None else np.empty((0, 2), np.int64)
    if n == 0 or len(e) == 0:
        return 0
    total = w.sum(1)
    scale = np.where(total > 1e-12, 1.0 / np.maximum(total, 1e-12), 0.0).astype(np.float32)
    top = np.argmax(w, axis=1)
    piece = np.unique(islands(n, e), return_inverse=True)[1]
    n_piece = int(piece.max()) + 1
    levels = sorted(float(x) for x in levels)
    changed = np.zeros(n, bool)
    for b in np.flatnonzero((w * scale[:, None] >= peak * levels[0]).any(0)):
        col = w[:, b] * scale
        rows = np.flatnonzero(col >= levels[0])
        judged = top[rows] != b
        if lineal is not None:
            judged &= ~lineal[top[rows], b]
        if not judged.any():
            continue
        m = rows.size
        slot = np.full(n, -1, np.int64)
        slot[rows] = np.arange(m)
        se = slot[e]
        se = se[(se >= 0).all(1)]
        c = col[rows].astype(np.float64)
        pc = piece[rows]
        cap = np.full(m, np.inf)
        below = 0.0
        for lv in levels:
            on = c >= lv
            if not on.any():
                break
            grp = np.unique(islands(m, se[on[se].all(1)]), return_inverse=True)[1]
            n_grp = int(grp.max()) + 1
            mass = np.bincount(grp[on], weights=c[on], minlength=n_grp)
            high = _group_max(c[on], grp[on], n_grp)
            largest = _group_max(mass[grp[on]], pc[on], n_piece)           # per piece of the mesh
            leak = on & judged & (mass[grp] < home_share * largest[pc]) & (high[grp] >= peak * lv)
            cap[leak] = np.minimum(cap[leak], below)
            below = lv
        cut = c > cap
        if cut.any():
            r = rows[cut]
            w[r, b] = cap[cut] * total[r]
            changed[r] = True
        if tick is not None:
            tick()
    return int(changed.sum())


def surface_samples(pos, tris, spacing, max_div=48):
    """Points on triangles (T, 3 node numbers) on a barycentric grid no wider than spacing:
    (points (S, 3), triangle per point (S,), barycentric weights (S, 3)). A triangle no longer
    than spacing gives its centre only."""
    a, b, c = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    longest = np.sqrt(np.maximum(np.maximum(((b - a) ** 2).sum(1), ((c - b) ** 2).sum(1)), ((a - c) ** 2).sum(1)))
    longest[~np.isfinite(longest)] = 0.0
    m = np.clip(np.ceil(longest / max(spacing, 1e-12)), 1, max_div).astype(np.int64)
    pts, tri, bary = [], [], []
    for mm in np.unique(m):
        sel = np.flatnonzero(m == mm)
        if mm == 1:
            bw = np.full((1, 3), 1.0 / 3.0)
        else:
            i, j = np.meshgrid(np.arange(mm + 1), np.arange(mm + 1), indexing="ij")
            keep = (i + j) <= mm
            u, v = i[keep] / mm, j[keep] / mm
            bw = np.stack([1.0 - u - v, u, v], 1)                          # (P, 3)
        pts.append((a[sel][:, None, :] * bw[None, :, 0:1] + b[sel][:, None, :] * bw[None, :, 1:2]
                    + c[sel][:, None, :] * bw[None, :, 2:3]).reshape(-1, 3))
        tri.append(np.repeat(sel, len(bw)))
        bary.append(np.tile(bw, (len(sel), 1)))
    if not pts:
        return np.empty((0, 3)), np.empty(0, np.int64), np.empty((0, 3))
    return np.concatenate(pts), np.concatenate(tri), np.concatenate(bary)


def nearest_samples(points, samples, cell, tick=None):
    """For every point the nearest sample within one cell in each direction (so every sample
    within `cell` is seen): (index (n,), -1 = none; squared distance (n,)). Samples are binned on
    a grid of that cell size and the 27 cells around a point are searched; no tree, no point x
    sample table."""
    n = len(points)
    best = np.full(n, -1, np.int64)
    best_d = np.full(n, np.inf)
    if n == 0 or len(samples) == 0:
        return best, best_d
    lo = np.minimum(points.min(0), samples.min(0)) - cell
    pi = np.floor((points - lo) / cell).astype(np.int64)
    si = np.floor((samples - lo) / cell).astype(np.int64)
    dims = np.maximum(pi.max(0), si.max(0)) + 2
    skey = (si[:, 0] * dims[1] + si[:, 1]) * dims[2] + si[:, 2]
    order = np.argsort(skey, kind="stable")
    skey = skey[order]
    done = 0
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                key = ((pi[:, 0] + dx) * dims[1] + (pi[:, 1] + dy)) * dims[2] + (pi[:, 2] + dz)
                a = np.searchsorted(skey, key, side="left")
                cnt = np.searchsorted(skey, key, side="right") - a
                act = np.flatnonzero(cnt > 0)
                j = 0
                while act.size:
                    idx = order[a[act] + j]
                    d = ((points[act] - samples[idx]) ** 2).sum(1)
                    better = d < best_d[act]
                    best[act[better]] = idx[better]
                    best_d[act[better]] = d[better]
                    j += 1
                    act = act[cnt[act] > j]
                    done += 1
                    if tick is not None and done % 32 == 0:
                        tick()
    return best, best_d


def closest_on_triangles(p, a, b, c):
    """Closest point of triangle a-b-c to p, row by row: (barycentric weights (n, 3), distance (n,),
    share of the offset that is along the triangle normal (n,), 0 for a point on the triangle)."""
    ab, ac, ap = b - a, c - a, p - a
    d00, d01, d11 = (ab * ab).sum(1), (ab * ac).sum(1), (ac * ac).sum(1)
    d20, d21 = (ap * ab).sum(1), (ap * ac).sum(1)
    den = d00 * d11 - d01 * d01
    ok = den > 1e-30
    v = np.where(ok, (d11 * d20 - d01 * d21) / np.where(ok, den, 1.0), -1.0)
    wv = np.where(ok, (d00 * d21 - d01 * d20) / np.where(ok, den, 1.0), -1.0)
    bary = np.stack([1.0 - v - wv, v, wv], 1)
    out = (bary < 0).any(1)
    if out.any():                                        # outside: the nearest point of the three edges
        po = p[out]
        cand = []
        for i, (q0, q1) in enumerate(((a, b), (b, c), (c, a))):
            e = q1[out] - q0[out]
            t = np.clip(((po - q0[out]) * e).sum(1) / np.maximum((e * e).sum(1), 1e-30), 0.0, 1.0)
            bw = np.zeros((len(po), 3))
            bw[:, i], bw[:, (i + 1) % 3] = 1.0 - t, t
            cand.append((((po - (q0[out] + e * t[:, None])) ** 2).sum(1), bw))
        d3 = np.stack([x[0] for x in cand], 1)
        pick = d3.argmin(1)
        bary[out] = np.stack([x[1] for x in cand], 1)[np.arange(len(po)), pick]
    off = p - (a * bary[:, 0:1] + b * bary[:, 1:2] + c * bary[:, 2:3])
    dist = np.sqrt((off * off).sum(1))
    nrm = np.cross(ab, ac)
    nrm /= np.maximum(np.sqrt((nrm * nrm).sum(1, keepdims=True)), 1e-30)
    up = np.abs((off * nrm).sum(1)) / np.maximum(dist, 1e-30)
    return bary, dist, np.where(dist > 1e-30, up, 0.0)


def piece_snap(w, pos, island, counts, diag, tri_nodes, h, snap, max_nodes, max_size, min_share=0.5,
               max_diff=0.5, tick=None):
    """A small loose piece of a mesh that lies on a larger surface of the same mesh (an armband on
    the arm, the trim of a waistband, a strap, a patch) takes the weights of the surface under it,
    in place: the two move together, and the skin no longer comes through the piece (or the piece
    sinks into it) where the field gave them slightly different weights. The clothing-layer rule,
    for the pieces of one mesh.
    Pieces: islands of at most max_nodes nodes and max_size across; the surface: the triangles of
    all the other islands. A piece is snapped when at least min_share of its nodes lie over that
    surface: within 2 * snap of it and off it along its normal (more than 0.1 h away, and at least
    half of the offset along the normal of the triangle under the node). A scrap of a cut-up skin
    lies beside its neighbours, not over them, and keeps the field. And its own weights must
    already be close to those under it (median L1 difference at most max_diff): an eye in its
    socket or a tooth has a bone of its own, differs from the skin next to it and keeps its
    weights. Within snap the weights are those of the closest point of the surface, up to
    2 * snap they blend into the piece's own.
    Returns (rows changed (n,), number of pieces snapped)."""
    tri_nodes = np.asarray(tri_nodes, np.int64).reshape(-1, 3)
    piece = (counts <= max_nodes) & (diag <= max_size)
    none = np.empty(0, np.int64)
    if not piece.any() or piece.all() or len(tri_nodes) == 0:
        return none, 0
    rows = np.flatnonzero(piece[island])
    tris = tri_nodes[~piece[island[tri_nodes[:, 0]]]]
    if len(tris) == 0 or rows.size == 0:
        return none, 0
    reach = 2.0 * snap
    tp = pos[tris]                                                         # (T, 3, 3)
    p_lo, p_hi = pos[rows].min(0) - reach, pos[rows].max(0) + reach
    tris = tris[((tp.max(1) >= p_lo) & (tp.min(1) <= p_hi)).all(1)]
    del tp
    if len(tris) == 0:
        return none, 0
    sp, st, _ = surface_samples(pos, tris, h)
    # one sample per cell of size h is enough to find the triangle under a node
    fine = np.floor((sp - sp.min(0)) / h).astype(np.int64)
    fd = fine.max(0) + 1
    first = np.unique((fine[:, 0] * fd[1] + fine[:, 1]) * fd[2] + fine[:, 2], return_index=True)[1]
    sp, st = sp[first], st[first]
    if tick is not None:
        tick()
    best, best_d = nearest_samples(pos[rows], sp, reach, tick)
    got = np.flatnonzero((best >= 0) & (best_d <= (reach + h) ** 2))
    if got.size == 0:
        return none, 0
    r = rows[got]
    corners = tris[st[best[got]]]
    bary, d, up = closest_on_triangles(pos[r], pos[corners[:, 0]], pos[corners[:, 1]], pos[corners[:, 2]])
    near = d <= reach
    over = near & (d > 0.1 * h) & (up >= 0.5)
    n_isl = len(counts)
    pid = island[r]
    lying = np.bincount(pid[over], minlength=n_isl) >= min_share * np.maximum(counts, 1)
    keep = near & lying[pid]
    r, corners, bary, d, pid = r[keep], corners[keep], bary[keep].astype(np.float32), d[keep], pid[keep]
    if r.size == 0:
        return none, 0
    under = np.empty((r.size, w.shape[1]), np.float32)
    for s0 in range(0, r.size, 20000):
        sl = slice(s0, s0 + 20000)
        under[sl] = normalize((w[corners[sl]] * bary[sl][:, :, None]).sum(1))
        if tick is not None:
            tick()
    own = normalize(w[r])
    diff = np.abs(own - under).sum(1)
    # median difference per piece: rows sorted by piece, then by difference
    order = np.lexsort((diff, pid))
    sp_id = pid[order]
    start = np.flatnonzero(np.concatenate([[True], sp_id[1:] != sp_id[:-1]]))
    size = np.diff(np.concatenate([start, [len(order)]]))
    close = np.zeros(n_isl, bool)
    close[sp_id[start]] = diff[order][start + size // 2] <= max_diff
    use = close[pid]
    if not use.any():
        return none, 0
    r = r[use]
    w[r] = layer_blend(own[use], under[use], d[use], snap)
    return r, int(close.sum())


def isolation_mask(dist, allowed, k_near=8, pairwise=True):
    """Limb isolation on the k_near nearest bones of each vertex. Bones are taken in order of
    distance; a bone is kept only if it is allowed for the nearest bone and (pairwise=True) for
    every bone kept before it. The pairwise part is stricter than spec 5.6: it also drops the
    opposite thigh on a pelvis vertex whose nearest bone is the hip (both thighs are within the
    hop limit of the hip, but they are siblings of each other). Returns a bool (V, B) mask of
    the bones a vertex may use; it is applied again after smoothing so smoothing cannot leak."""
    nb = dist.shape[1]
    k = min(k_near, nb)
    part = np.argpartition(dist, k - 1, axis=1)[:, :k] if k < nb else \
        np.tile(np.arange(nb), (len(dist), 1))
    rows = np.arange(len(dist))[:, None]
    order = np.argsort(dist[rows, part], axis=1, kind="stable")
    idx = part[rows, order]                                   # (V, k) bones, nearest first
    keep = np.ones(idx.shape, bool)
    for j in range(1, k):
        ok = allowed[idx[:, 0], idx[:, j]]
        if pairwise:
            for i in range(1, j):
                ok &= ~keep[:, i] | allowed[idx[:, i], idx[:, j]]
        keep[:, j] = ok
    mask = np.zeros(dist.shape, bool)
    mask[rows, idx] = keep
    return mask


def skeleton_metric(heads, tails, dparents, deform):
    """Path lengths along the deform skeleton. Nodes are bone heads and tails; a child's head
    links to its deform parent's tail (and head) by the straight gap between them; bones under
    the virtual root link head to head. Returns (gh, gt): gh[a, b] = path from the head of a to
    the nearest end of b, gt[a, b] the same from the tail of a. Non-deform rows/columns are inf."""
    heads = np.asarray(heads, np.float64)
    tails = np.asarray(tails, np.float64)
    n = len(heads)
    g = np.full((2 * n, 2 * n), np.inf)
    idx = np.arange(2 * n)
    g[idx, idx] = 0.0
    length = np.linalg.norm(tails - heads, axis=1)

    def link(i, j, d):
        g[i, j] = min(g[i, j], d)
        g[j, i] = g[i, j]

    roots = []
    for b in range(n):
        if not deform[b]:
            continue
        link(2 * b, 2 * b + 1, length[b])
        p = dparents[b]
        if p >= 0:
            link(2 * b, 2 * p + 1, float(np.linalg.norm(heads[b] - tails[p])))
            link(2 * b, 2 * p, float(np.linalg.norm(heads[b] - heads[p])) )
        else:
            roots.append(b)
    for i, a in enumerate(roots):
        for b in roots[i + 1:]:
            link(2 * a, 2 * b, float(np.linalg.norm(heads[a] - heads[b])))
    for k in range(2 * n):                               # Floyd-Warshall, vectorized per pivot
        if np.isfinite(g[k]).sum() > 1:
            np.minimum(g, g[:, k:k + 1] + g[k:k + 1, :], out=g)
    gh = np.minimum(g[0::2, 0::2], g[0::2, 1::2])
    gt = np.minimum(g[1::2, 0::2], g[1::2, 1::2])
    return gh, gt


def soft_isolation(dist, pos, heads, tails, gh, gt, raw, lo=0.3, hi=0.5, k_ref=4, ref_power=2.0):
    """Soft limb isolation factor (V, B) in [0, 1]. Seen from a reference bone a near the vertex,
    the way to bone b along the skeleton is T = D[v, a] + path(closest point on a -> b). A bone
    whose distance through the solid is much shorter than T (ratio under `lo`) is reached through
    fused flesh (legs fused at the thighs, an arm lying on the hip, a cape touching a hand) and
    gets factor 0; ratio over `hi` gets 1; smoothstep between. The reference is not the single
    nearest bone: the factors of the k_ref strongest bones are blended with their raw weights,
    so the result is continuous where the nearest bone changes and the mesh does not tear."""
    heads = np.asarray(heads, np.float64)
    tails = np.asarray(tails, np.float64)
    nv, nb = dist.shape
    k = min(k_ref, nb)
    rows = np.arange(nv)
    ref = np.argpartition(-raw, k - 1, axis=1)[:, :k] if k < nb else np.tile(np.arange(nb), (nv, 1))
    u = raw[rows[:, None], ref].astype(np.float64)
    u = (u / np.maximum(u.max(1, keepdims=True), 1e-30)) ** ref_power
    u /= np.maximum(u.sum(1, keepdims=True), 1e-30)
    out = np.zeros((nv, nb), np.float32)
    span = max(hi - lo, 1e-9)
    for j in range(k):
        near = ref[:, j]
        dn = dist[rows, near].astype(np.float64)
        a, ab = heads[near], tails[near] - heads[near]
        den = np.maximum((ab * ab).sum(1), 1e-20)
        t = np.clip(((pos - a) * ab).sum(1) / den, 0.0, 1.0)
        length = np.sqrt(den)
        via = np.minimum((t * length)[:, None] + gh[near], ((1.0 - t) * length)[:, None] + gt[near])
        total = dn[:, None] + via
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = np.where(np.isfinite(total) & (total > 1e-12), dist / total, 1.0)
        x = np.clip((ratio - lo) / span, 0.0, 1.0)
        f = x * x * (3.0 - 2.0 * x)
        f[rows, near] = 1.0
        f[~np.isfinite(dn)] = 1.0
        out += (u[:, j:j + 1] * f).astype(np.float32)
    out[~np.isfinite(dist)] = 0.0
    return out


# ------------------------------------------------------------------- limit and normalize
def top_k(w, k):
    """Keep the k largest weights per row (ties: lower bone index wins)."""
    if k >= w.shape[1]:
        return w
    # stable order by (-weight, bone index)
    order = np.argsort(-w, axis=1, kind="stable")[:, :k]
    out = np.zeros_like(w)
    rows = np.arange(len(w))[:, None]
    out[rows, order] = w[rows, order]
    return out


def normalize(w, locked_sum=None):
    s = w.sum(1, keepdims=True)
    avail = 1.0 if locked_sum is None else np.clip(1.0 - locked_sum, 0.0, 1.0)[:, None]
    return np.where(s > 1e-12, w / np.maximum(s, 1e-12) * avail, 0.0).astype(np.float32)


def soft_top_k(w, k):
    """Continuous limit to k influences: subtract the (k+1)-th largest weight of the row from
    every weight and clamp at 0. When two bones swap places around rank k both are near 0, so
    neighbouring vertices never differ by a whole influence (the hard top-k tears flat areas
    such as capes, where five or more bones have similar weights).
    A row whose k + 1 largest weights are equal (bones that share one position, such as eyelid
    bones on one pivot) would come out all zero: such rows take the hard top-k instead."""
    if k >= w.shape[1]:
        return w
    kth = -np.partition(-w, k, axis=1)[:, k:k + 1]
    out = np.maximum(w - kth, 0.0)
    big = w.max(1)
    dead = np.flatnonzero((out.sum(1) <= 1e-6 * big) & (big > 0))
    if dead.size:
        out[dead] = top_k(w[dead], k)
    return out


def finish(w, k=4, min_weight=0.01, soft=True):
    """Normalize, limit to k (soft or hard), drop tiny, normalize. The largest weight stays.
    k >= the number of bones means no limit."""
    w = normalize(w)
    if soft:
        w = normalize(soft_top_k(w, k))
    big = w.max(1, keepdims=True)
    w = np.where((w >= min_weight) | (w >= big), w, 0.0)
    return normalize(top_k(w, k))


# ------------------------------------------------------------------ weld and graph (6.1, 5.8)
def weld_map(verts, tol):
    """Vertices closer than tol become one node (hash grid on quantized positions).
    Returns node id per vertex (int64) and the node count."""
    q = np.round(np.asarray(verts, np.float64) / max(tol, 1e-12)).astype(np.int64)
    _, node = np.unique(q, axis=0, return_inverse=True)
    node = np.asarray(node).reshape(-1)
    return node.astype(np.int64), int(node.max()) + 1 if len(node) else 0


def node_edges(edges, node):
    """Unique undirected edges between nodes (no self loops), shape (E, 2)."""
    e = node[np.asarray(edges, np.int64).reshape(-1, 2)]
    e = e[e[:, 0] != e[:, 1]]
    e = np.sort(e, axis=1)
    return np.unique(e, axis=0) if len(e) else e


def islands(n, edges):
    """Connected component label per node: the smallest node index of its component. Trees are
    joined root to root (the larger root under the smaller) and flattened by pointer jumping, so
    the number of rounds grows with the logarithm of the size, not with the width of the mesh.
    No ufunc.at: before NumPy 1.25 (Blender 4.2) it is some hundred times slower than indexing."""
    label = np.arange(n, dtype=np.int64)
    if len(edges) == 0:
        return label
    a, b = np.asarray(edges[:, 0], np.int64), np.asarray(edges[:, 1], np.int64)
    while True:
        ra, rb = label[a], label[b]                 # roots: label is flat at this point
        open_ = ra != rb
        if not open_.any():
            return label
        a, b, ra, rb = a[open_], b[open_], ra[open_], rb[open_]
        label[np.maximum(ra, rb)] = np.minimum(ra, rb)   # any one of the smaller roots will do
        while True:                                 # pointer jumping
            nn = label[label]
            if np.array_equal(nn, label):
                break
            label = nn


def smooth(w, edges, iterations=2, factor=0.5, fixed=None, cols=16, keep_support=False, tick=None):
    """Laplacian smoothing on the node graph: w <- (1 - f) w + f mean(neighbours).
    keep_support=True: a vertex keeps only the bones it had before smoothing (no new influences,
    so no second limit pass is needed; a second limit pass amplifies noise in flat areas)."""
    if iterations <= 0 or len(edges) == 0:
        return w
    n = len(w)
    src = np.concatenate([edges[:, 0], edges[:, 1]])
    dst = np.concatenate([edges[:, 1], edges[:, 0]])
    order = np.argsort(src, kind="stable")
    src, dst = src[order], dst[order]
    deg = np.bincount(src, minlength=n)
    has = deg > 0
    starts = np.concatenate([[0], np.cumsum(deg)[:-1]])[has]
    w = w.astype(np.float32, copy=True)
    used = np.flatnonzero(w.any(0))
    support = (w > 0) if keep_support else None
    for _ in range(iterations):
        new = w.copy()
        for s in range(0, len(used), cols):
            c = used[s:s + cols]
            acc = np.add.reduceat(w[np.ix_(dst, c)], starts, axis=0)
            mean = acc / deg[has][:, None]
            blk = w[np.ix_(np.flatnonzero(has), c)]
            new[np.ix_(np.flatnonzero(has), c)] = (1.0 - factor) * blk + factor * mean
        if support is not None:
            new *= support
            ssum = new.sum(1, keepdims=True)
            new = np.where(ssum > 1e-12, new / np.maximum(ssum, 1e-12), w)
        if fixed is not None:
            new[fixed] = w[fixed]
        w = new
        used = np.flatnonzero(w.any(0))
        if tick is not None:
            tick()                                     # a pause point for the caller, nothing else
    return w


# ----------------------------------------------------------------------- rigid parts (5.8)
def closed_islands(n_islands, island, tri_nodes, n_nodes):
    """bool per island: it has triangles and no boundary edge (every edge of every triangle is
    shared by two or more triangles). island: island index per node; tri_nodes: (T, 3) nodes.
    Triangles that collapsed in the weld are skipped."""
    closed = np.zeros(n_islands, bool)
    t = np.asarray(tri_nodes, np.int64).reshape(-1, 3)
    if len(t):
        t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])]
    if len(t) == 0:
        return closed
    a = np.concatenate([t[:, 0], t[:, 1], t[:, 2]])
    b = np.concatenate([t[:, 1], t[:, 2], t[:, 0]])
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    key, cnt = np.unique(lo * np.int64(n_nodes) + hi, return_counts=True)
    isl = island[key // np.int64(n_nodes)]
    closed[isl] = True
    closed[isl[cnt == 1]] = False
    return closed


def island_spread(w, island, cand):
    """Largest L1 distance between a node's weights and the mean weights of its island, for the
    islands listed in cand (island indices, each with at least one node). float32 per cand."""
    cand = np.asarray(cand, np.int64)
    if cand.size == 0:
        return np.zeros(0, np.float32)
    slot = np.full(int(island.max()) + 1, -1, np.int64)
    slot[cand] = np.arange(cand.size)
    rows = np.flatnonzero(slot[island] >= 0)
    s = slot[island[rows]]
    order = np.argsort(s, kind="stable")
    rows, s = rows[order], s[order]
    cnt = np.bincount(s, minlength=cand.size)
    starts = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    sub = w[rows]
    sub = sub[:, np.flatnonzero(sub.any(0))].astype(np.float32)
    if sub.shape[1] == 0:
        return np.zeros(cand.size, np.float32)
    mean = np.add.reduceat(sub, starts, axis=0) / cnt[:, None].astype(np.float32)
    l1 = np.abs(sub - mean[s]).sum(1)
    return np.maximum.reduceat(l1, starts).astype(np.float32)


def rigid_islands(label, size_ok):
    """Island ids (labels) that count as small. size_ok: bool per island label index."""
    return np.flatnonzero(size_ok)


def average_islands(w, label, small_labels, k=4):
    """Every small island gets one weight set: the mean of its nodes, top k, normalized.
    All nodes of an island end with the same row, so the island moves as one piece."""
    if len(small_labels) == 0:
        return w, 0
    w = w.copy()
    uniq, inv = np.unique(label, return_inverse=True)
    is_small = np.isin(uniq, small_labels)
    rows = np.flatnonzero(is_small[inv])
    if rows.size == 0:
        return w, 0
    comp = inv[rows]
    cu, ci = np.unique(comp, return_inverse=True)
    acc = np.zeros((len(cu), w.shape[1]), np.float64)
    np.add.at(acc, ci, w[rows])
    acc = acc.astype(np.float32)
    acc = normalize(top_k(acc, k))
    w[rows] = acc[ci]
    return w, len(cu)


# ------------------------------------------------------------------- chains of loose parts
def _group_sum(vals, group, n):
    """Sum of the rows of vals per group id, (n, ...) float32. Groups with no row stay zero."""
    out = np.zeros((n,) + vals.shape[1:], np.float32)
    if len(group):
        order = np.argsort(group, kind="stable")
        ug, starts = np.unique(group[order], return_index=True)
        out[ug] = np.add.reduceat(vals[order], starts, axis=0)
    return out


def _hops(adj, start):
    """Breadth-first search: (the node farthest from start, its distance in steps)."""
    seen, front, far, d = {start}, [start], start, 0
    while front:
        nxt = []
        for x in front:
            for y in adj[x]:
                if y not in seen:
                    seen.add(y)
                    nxt.append(y)
        if nxt:
            far, d = nxt[0], d + 1
        front = nxt
    return far, d


def chain_shaped(ids, edges, size, nodes, similar=0.8, repeat=0.5, path=0.2):
    """Is this group of touching small parts a real chain (ammo belt, chain, bead string)? ids:
    the islands of the group, edges: (E, 2) touching pairs inside it, size / nodes: the diagonal
    and node count per island. A chain is made of repeated links laid out in a line:
    - similar: this share of the links is within 0.5 to 2 times the median size and node count
      (scraps of a broken mesh come in every size),
    - repeat: this share of the links has one of the three most common node counts (links are
      copies of one or two parts; teeth and scraps are each their own shape),
    - path: the longest shortest route through the group is at least this share of the link
      count (a patch of scraps on a surface is wide, not long)."""
    ids = np.asarray(ids, np.int64)
    n = len(ids)
    sz, nd = np.asarray(size, np.float64)[ids], np.asarray(nodes, np.float64)[ids]
    ms, mn = float(np.median(sz)), float(np.median(nd))
    alike = (sz >= 0.5 * ms) & (sz <= 2.0 * ms) & (nd >= 0.5 * mn) & (nd <= 2.0 * mn)
    if alike.mean() < similar:
        return False
    if repeat > 0:
        cnt = np.sort(np.unique(nd, return_counts=True)[1])[::-1]
        if cnt[:3].sum() < repeat * n:
            return False
    if path > 0:
        adj = {int(i): [] for i in ids}
        for x, y in np.asarray(edges, np.int64).tolist():
            adj[x].append(y)
            adj[y].append(x)
        end, _ = _hops(adj, int(ids[0]))
        _, longest = _hops(adj, end)
        if longest < max(path * n, 3.0):
            return False
    return True


def chain_links(pos, island, cand, cell, min_links=6, size=None, nodes=None, similar=0.8, repeat=0.5,
                path=0.2, loose=None, centre=None, grow=3.0):
    """Chains of small loose parts that touch each other (ammo belts, chains, bead strings).
    pos (N, 3) node positions, island: island index per node, cand: bool per island (small parts
    that may be links), cell: the touch distance. Two islands touch when they have nodes in the
    same or in neighbouring cells of that size whose centres are within 1.5 cells.
    loose (bool per island, with size and centre): the small parts that may ride on a chain. Once
    a chain is found, every such part that touches it, or touches a part that already rides on
    it, joins the chain (the bullets in an ammo belt, pins, caps), as long as it is no larger
    than `grow` times the median link. It becomes one piece with the link it touches most when
    its centre is within 1.5 link sizes of that link, else a piece of its own in the chain.
    Returns (chain, contacts, piece); piece: per island the island that leads its rigid piece.
    chain is bool per island, True for the candidates that sit in a
    group of min_links or more candidates joined by touch which, when size (diagonal per island)
    and nodes (node count per island) are given, also passes chain_shaped(); contacts = (a, b, node), one row per
    touching cell pair: chain island a, the island b it touches, one node of b in that cell."""
    n_isl = len(cand)
    none = np.zeros(n_isl, bool), (np.empty(0, np.int64),) * 3, np.arange(n_isl)
    riders = loose is not None and centre is not None and size is not None and nodes is not None
    reach = (cand | np.asarray(loose, bool)) if riders else cand
    if n_isl < min_links or int(cand.sum()) < min_links or len(pos) == 0:
        return none
    c = np.floor(np.asarray(pos, np.float64) / max(float(cell), 1e-12)).astype(np.int64)
    c -= c.min(0) - 1                                   # one empty cell on every side: shifts never wrap
    dy, dz = int(c[:, 1].max()) + 2, int(c[:, 2].max()) + 2
    key = (c[:, 0] * dy + c[:, 1]) * dz + c[:, 2]
    uk, first, pinv, cnt = np.unique(key * np.int64(n_isl) + island, return_index=True, return_inverse=True,
                                     return_counts=True)
    pinv = np.asarray(pinv).reshape(-1)
    pk, pisl = uk // np.int64(n_isl), uk % np.int64(n_isl)       # cell and island of every (cell, island) pair
    mean = np.stack([np.bincount(pinv, weights=pos[:, i], minlength=len(uk)) for i in range(3)], 1) / cnt[:, None]
    ck, cstart, ccount = np.unique(pk, return_index=True, return_counts=True)
    src = np.flatnonzero(reach[pisl])
    sa, sb, sn = [], [], []
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            for oz in (-1, 0, 1):
                tk = pk[src] + ((ox * dy + oy) * dz + oz)
                j = np.minimum(np.searchsorted(ck, tk), len(ck) - 1)
                ok = ck[j] == tk
                if not ok.any():
                    continue
                s, j = src[ok], j[ok]
                n = ccount[j]
                rs = np.repeat(s, n)
                rt = np.repeat(cstart[j], n) + np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)
                keep = (pisl[rs] != pisl[rt]) & (np.linalg.norm(mean[rs] - mean[rt], axis=1) <= 1.5 * cell)
                sa.append(pisl[rs[keep]])
                sb.append(pisl[rt[keep]])
                sn.append(first[rt[keep]])
    if not sa:
        return none
    a, b, node = np.concatenate(sa), np.concatenate(sb), np.concatenate(sn)
    both = cand[a] & cand[b]
    if not both.any():
        return none
    e = np.unique(np.stack([np.minimum(a[both], b[both]), np.maximum(a[both], b[both])], 1), axis=0)
    comp = islands(n_isl, e)
    chain = cand & (np.bincount(comp[cand], minlength=n_isl)[comp] >= min_links)
    ref = np.zeros(n_isl, np.float64)                    # the link size of the chain an island is in
    if size is not None and nodes is not None and chain.any():
        # group by group: the islands and the touching pairs of each
        members = np.flatnonzero(chain)
        order = members[np.argsort(comp[members], kind="stable")]
        _, gstart = np.unique(comp[order], return_index=True)
        e = e[chain[e[:, 0]]]
        e = e[np.argsort(comp[e[:, 0]], kind="stable")]
        eg, estart, ecount = np.unique(comp[e[:, 0]], return_index=True, return_counts=True)
        where = dict(zip(eg.tolist(), zip(estart.tolist(), ecount.tolist())))
        for ids in np.split(order, gstart[1:]):
            s0, n0 = where.get(int(comp[ids[0]]), (0, 0))
            if not chain_shaped(ids, e[s0:s0 + n0], size, nodes, similar, repeat, path):
                chain[ids] = False
            else:
                ref[ids] = float(np.median(np.asarray(size, np.float64)[ids]))
        if not chain.any():
            return none
    piece = np.arange(n_isl)
    if riders and chain.any():
        size = np.asarray(size, np.float64)
        centre = np.asarray(centre, np.float64)
        pair, c = np.unique(a * np.int64(n_isl) + b, return_counts=True)
        pa, pb = pair // np.int64(n_isl), pair % np.int64(n_isl)
        ok = reach[pb]
        pa, pb, c = pa[ok], pb[ok], c[ok]
        chain = chain.copy()
        while True:
            r = np.flatnonzero(chain[pb] & ~chain[pa])
            r = r[size[pa[r]] <= grow * ref[pb[r]]]
            if r.size == 0:
                break
            o = r[np.lexsort((-c[r], pa[r]))]            # per new part: the member it touches most first
            new, at = np.unique(pa[o], return_index=True)
            best = pb[o[at]]
            lead = piece[best]
            near = np.linalg.norm(centre[new] - centre[lead], axis=1) <= 1.5 * ref[best]
            piece[new] = np.where(near, lead, new)
            ref[new] = ref[best]
            chain[new] = True
    keep = chain[a]
    return chain, (a[keep], b[keep], node[keep]), piece


def chain_blend(w, island, chain, contacts, k=4, iterations=6, factor=0.5, cut=1.0, piece=None):
    """Weights for the chains found by chain_links. Every link gets one weight set (the mean of
    its nodes), so it moves as one solid piece; then the sets are averaged along the chain, each
    link with the links and the other parts it touches (by the size of the contact), so that
    neighbours end close to each other and the chain does not come apart at a bone border.
    Parts outside the chains are read, never changed. Two links that both rest on another part
    and differ by more than `cut` (L1) are not averaged with each other: each follows the part it
    rests on (upper and lower teeth). piece (from chain_links): islands with the same value are
    one rigid piece, a link with the parts that ride on it. Returns (w, number of pieces)."""
    if not chain.any():
        return w, 0
    pid = np.arange(len(chain)) if piece is None else np.asarray(piece, np.int64)
    ids = np.unique(pid[chain])
    m = ids.size
    slot = np.full(len(chain), -1, np.int64)
    slot[ids] = np.arange(m)
    slot = slot[pid]                                     # island -> its piece
    rows = np.flatnonzero(chain[island])
    rslot = slot[island[rows]]
    val = normalize(_group_sum(w[rows].astype(np.float32), rslot, m))
    a, b, node = contacts
    dyn = chain[b]
    fa = slot[a[~dyn]]
    fixed = _group_sum(w[node[~dyn]].astype(np.float32), fa, m)        # the parts a link rests on
    n_fixed = np.bincount(fa, minlength=m).astype(np.float32)
    if dyn.any():
        qa, qb = slot[a[dyn]], slot[b[dyn]]
        apart = qa != qb                                 # contacts inside one piece do not count
        pair, c = np.unique(qa[apart] * np.int64(m) + qb[apart], return_counts=True)
        da, db, c = pair // m, pair % m, c.astype(np.float32)
        apart = np.abs(val[da] - val[db]).sum(1) > cut
        free = ~((n_fixed[da] > 0) & (n_fixed[db] > 0) & apart)
        da, db, c = da[free], db[free], c[free]
    else:
        da = db = np.empty(0, np.int64)
        c = np.empty(0, np.float32)
    den = np.bincount(da, weights=c, minlength=m).astype(np.float32) + n_fixed
    upd = den > 0
    for _ in range(int(iterations)):
        if not upd.any():
            break
        acc = _group_sum(val[db] * c[:, None], da, m) + fixed
        val[upd] = (1.0 - factor) * val[upd] + factor * acc[upd] / den[upd][:, None]
    val = normalize(top_k(normalize(val), k))
    w = w.copy()
    w[rows] = val[rslot]
    return w, m


# ------------------------------------------------------------------------ layer snap (5.7)
def layer_blend(own, body_at_closest, dist, snap):
    """Clothing weights: body weights within `snap`, linear blend to own up to 2 * snap."""
    t = np.clip((dist - snap) / max(snap, 1e-12), 0.0, 1.0).astype(np.float32)[:, None]
    return ((1.0 - t) * body_at_closest + t * own).astype(np.float32)


def stray_end_bones(heads, tails, parents, deform, height, far=0.1, same=1e-3):
    """Joints that an importer left away from their chain, stacked in one place. A glTF rig whose
    finger tip, toe tip and head top joints carry no usable position comes in with all of them at
    one point inside the body (or at the origin of the armature), far from the hands and feet they
    belong to. Such bones hold no part of the character, and as weight sources they take the body
    around them away from the spine.
    A bone counts when it is a deform bone with a parent, its head is farther than far * height
    from its parent's segment, and its head lies within same * height of the head of another such
    bone that has a different parent. A bone with children (a thumb root that lost its position
    while the rest of the thumb kept theirs) counts only when its head is as far from the head of
    its parent and from the head of every child: it is tied to nothing on either side.
    Returns a bool array over all bones."""
    heads = np.asarray(heads, np.float64)
    tails = np.asarray(tails, np.float64)
    parents = np.asarray(parents, np.int64)
    n = len(heads)
    out = np.zeros(n, bool)
    kids = [[] for _ in range(n)]
    for b in range(n):
        if parents[b] >= 0:
            kids[parents[b]].append(b)
    lim = far * height
    cand = [b for b in range(n) if deform[b] and parents[b] >= 0]
    cand = [b for b in cand if float(euclid_bone_distances(heads[b:b + 1], heads[parents[b]:parents[b] + 1],
                                                           tails[parents[b]:parents[b] + 1])[0, 0]) > lim]
    cand = [b for b in cand if not kids[b] or (
        np.linalg.norm(heads[b] - heads[parents[b]]) > lim
        and min(np.linalg.norm(heads[b] - heads[c]) for c in kids[b]) > lim)]
    for i, a in enumerate(cand):
        for b in cand[i + 1:]:
            if parents[a] != parents[b] and np.linalg.norm(heads[a] - heads[b]) <= same * height:
                out[a] = out[b] = True
    return out


def made_up_tails(parents, deform, stray):
    """Bones whose end the importer had to make up because every child joint is a stray one (see
    stray_end_bones): the last finger bone before a lost tip joint, the head under a lost head-top
    joint. Such a bone points the right way but its length is the distance to the stray joint, or
    any other number. deform: the deform bones that are left; stray: bool per bone.
    Returns a bool array over all bones."""
    parents = np.asarray(parents, np.int64)
    n = len(parents)
    n_kids = np.bincount(parents[parents >= 0], minlength=n)
    n_stray = np.bincount(parents[(parents >= 0) & stray], minlength=n)
    return np.asarray(deform, bool) & ~stray & (n_kids > 0) & (n_kids == n_stray)


def pass_through_bones(heads, parents, deform, height, same=1e-3):
    """Joints that only pass a transform on to the real bone under them. Some exporters put a helper
    node at every joint and the bone itself under it at the same point (glTF: X_scaleCompensation
    with X as its only child). The helper has no length of its own, so the importer gives it a
    made-up tail, often the direction of its parent: a thigh helper then stands up inside the belly
    and takes the belly with the leg. Such a bone gets no weights; the bone under it moves the same
    way and holds the limb. A bone counts when it is a deform bone with exactly one child, the child
    is a deform bone that starts within same * height of its head, and the child has children of
    its own. Returns a bool array over all bones."""
    heads = np.asarray(heads, np.float64)
    parents = np.asarray(parents, np.int64)
    n = len(heads)
    n_kids = np.bincount(parents[parents >= 0], minlength=n)
    out = np.zeros(n, bool)
    for c in range(n):
        b = parents[c]
        if b < 0 or n_kids[b] != 1 or n_kids[c] == 0 or not (deform[b] and deform[c]):
            continue
        out[b] = np.linalg.norm(heads[c] - heads[b]) <= same * height
    return out


def euclid_bone_distances(points, heads, tails):
    """Straight-line distance from points (V, 3) to every bone segment, (V, B) float32."""
    points = np.asarray(points, np.float64)
    out = np.empty((len(points), len(heads)), np.float32)
    for b in range(len(heads)):
        a = np.asarray(heads[b], np.float64)
        ab = np.asarray(tails[b], np.float64) - a
        den = float(ab @ ab)
        if den < 1e-20:
            out[:, b] = np.linalg.norm(points - a, axis=1)
        else:
            t = np.clip(((points - a) @ ab) / den, 0.0, 1.0)
            out[:, b] = np.linalg.norm(points - (a + t[:, None] * ab), axis=1)
    return out
