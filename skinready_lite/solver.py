# SPDX-License-Identifier: GPL-3.0-or-later
"""Auto Skin pipeline on plain arrays (spec 5.1-5.8). Pure numpy, no bpy.

Input meshes: list of dicts {name, verts (V,3) world float, tris (T,3) int, edges (E,2) int,
optional isolation (None/True/False)}. Bones: dict {names, heads (B,3), tails (B,3),
parents (B,) int (-1 = none), deform (B,) bool}. Output: per mesh a dense (V, B) float32 weight
matrix over ALL bones (non-deform columns are zero), a report dict and per-stage timings."""
import time

import numpy as np

from . import geodesic, harmonic, parts, voxel, weights

DEFAULTS = {
    "resolution_mode": "AUTO", "resolution": 160, "gap_close": 1, "open_dilate": 0,
    "falloff": 0.5, "gamma": 2.0, "pairwise": True, "max_influences": 4, "min_weight": 0.01, "smooth_iter": 2,
    # "4": at most max_influences bones per vertex (game engines). "UNLIMITED": every bone with a
    # weight of 0.001 or more stays (Blender only; smoother on capes and long cloth).
    "influence_limit": "4",
    # Off by default: every measured configuration of the harmonic field is without it, and on
    # the girl it made the result worse (BEAT-B-PLAN 10.11). An option for limbs that touch.
    "limb_isolation": False, "isolation_hops": 2, "isolation_mode": "SOFT",
    "isolation_lo": 0.3, "isolation_hi": 0.5, "layer_snap": True, "snap_distance": 2.0,
    "rigid_parts": True, "rigid_all": False, "rigid_max_ratio": 0.02, "deform_only": True,
    "dist_smooth": 0, "smooth_world": True, "smooth_radius": 1.5, "smooth_max": 12, "soft_limit": True, "reach_factor": 0.0, "reach_floor": 0.0, "max_solid": voxel.MAX_SOLID_CELLS,
    "max_grid": voxel.MAX_GRID_CELLS, "res_lo": 384, "res_hi": 160,
    "rigid_mode": "LOOSE",       # LOOSE: closed or tiny islands with a low weight spread. SIZE: small islands
    "rigid_spread": 0.25,        # LOOSE: largest L1 distance of a node to its island mean
    "rigid_tiny": 3.0,           # LOOSE: an island up to this many cells across needs no closed shell
    "snap_min_share": 0.5,       # layer snap only for objects with at least this share of nodes near the body
    # HARMONIC: Laplace solve per bone on the solid cells (harmonic.py); nodes it cannot reach keep
    # the distance kernel. KERNEL: the distance kernel everywhere (the solver before section 10).
    "field": "HARMONIC",
    # Bone heat's pull to the nearest bone, strength x h^2 / d_min^2; 0 = off. "AUTO": 1 on a single
    # shell (one island holds SHELL_SHARE of the nodes: AI figures, scans), 0 on a model made of
    # parts, where "nearest through the solid" crosses contacts between parts (BEAT-B-PLAN 10.10).
    "harmonic_source": "AUTO",
    # A bone holds fixed cells (weight 1) only where it runs through the solid or within this many
    # cells of it. Seeds snapped from farther away sit on some other part (a root bone between the
    # legs lands on both calves) and are not fixed. A bone with no fixed cell claims its region
    # through the pull to the nearest bone, at strength >= 1 whatever harmonic_source says.
    # 0 = every seed is a fixed cell (the behaviour up to 051c24a).
    "harmonic_seed_reach": 2.5,
    "harmonic_tol": 1e-3,        # stop when no value moved more than this in 50 iterations
    "harmonic_max_iter": 6000,
    "harmonic_max_seconds": 120.0,   # columns still running then stop with the values they have
    "harmonic_budget": 16_000_000,   # solid cells x deform bones: the grid coarsens to stay under it
    "harmonic_min_cells": 20_000,    # the budget never coarsens the grid below this many solid cells
    # Chains of small loose parts that touch each other (ammo belts, chains, bead strings): every
    # link is one solid piece and neighbouring links get close weights, so the chain bends and
    # does not come apart where one bone hands over to the next. Needs rigid_parts.
    "chain_links": True,
    # Only real chains: links are closed shells on the outside of the solid (teeth in a closed
    # mouth are inside it), and a group must look like a chain, see weights.chain_shaped().
    "chain_min": 6,              # touching small parts in a group before it counts as a chain
    "chain_size": 0.08,          # a link is at most this share of the character height across
    "chain_nodes": 0.05,         # a link holds at most this share of all nodes
    "chain_exposed": 0.1,        # share of a link's nodes that lie at the outside of the solid, at least
    "chain_similar": 0.8,        # share of the links within 0.5 to 2 times the median size and node count
    "chain_repeat": 0.5,         # share of the links with one of the 3 most common node counts; 0 = off
    "chain_path": 0.2,           # longest route through the group / links, at least; 0 = off
    # Small parts that touch a chain found this way ride on it whatever their shape (the bullets
    # of an ammo belt, pins, caps): up to this many times the median link across.
    "chain_grow": 3.0,
    "chain_gap": 2.0,            # links touch within about this many cells
    "chain_iter": 6,             # averaging passes along the chain
    "chain_cut": 1.0,            # two links that each rest on another part and differ by more: not averaged
    # End bones that an importer stacked in one place away from their chains (glTF finger tips, toe
    # tips and head top with no position of their own) get no weights, see weights.stray_end_bones().
    "stray_end_bones": True,
    # Helper joints with the real bone under them at the same point (glTF X_scaleCompensation) get
    # no weights, see weights.pass_through_bones().
    "pass_through_bones": True,
    # A character made of closed pieces that touch (torso, arms, legs as separate shells): a bone
    # that runs inside one piece only keeps its weight on the other pieces near the joint between
    # them and nowhere else, see parts.isolation(). An arm that hangs against the ribs no longer
    # pulls the side of the torso along.
    "part_isolation": True,
    "part_reach": 1.0,           # full weight within this many limb radii of the joint
    "part_fade": 2.0,            # no weight beyond this many
    "part_fill": 0.2,            # a row left with less than this takes the distance kernel of its own bones
    # A root joint that carries the whole rig from the ground (no parent, one child, and that child
    # branches: the hips) and lies mostly outside the mesh, between the legs, gets no weights. Its
    # made-up length reaches into the pelvis, and the crotch would stay behind when the hips move.
    "root_joint": True,
    "root_inside": 0.5,          # share of the bone inside the solid from which it is a real bone
    # Two limbs that touch in the rest pose (ankles, shoe collars, knees, a hand on the hip) are one
    # piece in the voxel solid, and each takes a few percent of the other limb's bones: the inner
    # side of an ankle stays behind with the other foot when the feet part. A vertex keeps only
    # the bones within far_hops joints of its strongest bone in the deform hierarchy (thigh to
    # thigh over the hips is 2, foot to foot is 6).
    "far_bones": True,
    "far_hops": 3,
    # A patch of surface up to this share of the character height across whose vertices fall to a
    # bone far from the bones all around it takes the bone of the surface around it, see
    # weights.far_side(): finger tips side by side are one piece in the solid, and a few vertices
    # of a nail tip went with the next finger and pulled out into a spike. 0 = off.
    "far_patch": 0.015,
    # A closed loose part up to this share of the character height across (a nail, a ring, a stud) whose
    # vertices fall to bones more than far_hops apart goes as a whole to the one nearest to all of
    # it, see weights.far_side(): a nail that reaches the next finger no longer splits. 0 = off.
    "far_piece": 0.03,
    # Weight of a bone that sits as an island in the skin of another limb, cut off on the surface
    # from the bone's own skin (inner thighs that touch in the rest pose: 10 to 25 % of the other
    # leg at mid thigh, a bulge when the legs part), is cut, see weights.leak_cut().
    "leak_cut": True,
    # A small loose piece of a mesh that lies on a larger surface of the same mesh (an armband, the
    # trim of a waistband) takes the weights of the surface under it, see weights.piece_snap().
    "piece_snap": True,
    "piece_nodes": 0.05,         # a piece holds at most this share of all nodes
    "piece_size": 0.25,          # and is at most this share of the character height across
    "piece_diff": 0.5,           # and its own weights differ from those under it by at most this (L1)
}
# The solver before BEAT-B-PLAN section 10 (reference runs and the pure tests of the kernel path).
LEGACY = {"field": "KERNEL", "limb_isolation": True, "rigid_mode": "SIZE", "snap_min_share": 0.0,
          "chain_links": False, "stray_end_bones": False, "pass_through_bones": False,
          "part_isolation": False, "root_joint": False, "far_bones": False, "leak_cut": False, "piece_snap": False}
STEP1 = dict(LEGACY, rigid_mode="LOOSE", snap_min_share=0.5)
UNLIMITED = {"influence_limit": "UNLIMITED"}
UNLIMITED_K, UNLIMITED_MIN_WEIGHT = 255, 0.001
SHELL_SHARE = 0.8            # harmonic_source AUTO: share of the nodes in the largest island
POOR_FIT_SHARE = 0.25        # share of the deform bones without a fixed cell: the armature is outside the mesh
PRESETS = {
    "BALANCED": {"falloff": 0.5, "smooth_iter": 2},            # Lite: the other presets are in the full version
}


class Cancelled(Exception):
    pass


def character_height(bbmin, bbmax):
    ext = np.asarray(bbmax) - np.asarray(bbmin)
    return float(ext[2] if ext[2] >= 0.5 * ext.max() else ext.max())


def solve(meshes, bones, settings=None, body=None, closest_fn=None, progress=None):
    cfg = dict(DEFAULTS)
    cfg.update(settings or {})
    tm = {}
    rep = {"warnings": [], "bones_no_weight": [], "rigid": [], "snap_objects": []}
    t_all = time.perf_counter()

    def tick(name, t0):
        tm[name] = tm.get(name, 0.0) + time.perf_counter() - t0

    now = [0.0, ""]

    def step(frac, label):
        now[0], now[1] = frac, label
        if progress is not None and progress(frac, label) is False:
            raise Cancelled()

    def pulse():
        """Same stage, no news: a point where the caller may pause the solve or cancel it. Called
        between the parts of the long stages so that no stretch without such a point is long."""
        step(now[0], now[1])

    heads = np.asarray(bones["heads"], np.float64)
    tails = np.array(bones["tails"], np.float64)           # a copy: made-up tails are cut below
    parents = np.asarray(bones["parents"], np.int64)
    deform = np.asarray(bones["deform"], bool) if cfg["deform_only"] else np.ones(len(heads), bool)
    n_bones = len(heads)
    dbones = np.flatnonzero(deform)
    if dbones.size == 0:
        raise ValueError("The armature has no deform bones.")
    if not meshes:
        raise ValueError("Select the character meshes.")
    stray = np.zeros(n_bones, bool)
    if cfg["stray_end_bones"]:
        allv0 = np.concatenate([np.asarray(m["verts"], np.float64).reshape(-1, 3) for m in meshes])
        stray = weights.stray_end_bones(heads, tails, parents, deform,
                                        character_height(allv0.min(0), allv0.max(0)))
        del allv0
        if stray.any() and (deform & ~stray).any():
            deform = deform & ~stray
            dbones = np.flatnonzero(deform)
            rep["stray_end_bones"] = [bones["names"][b] for b in np.flatnonzero(stray)]
        else:
            stray[:] = False
    passing = np.zeros(n_bones, bool)
    if cfg["pass_through_bones"]:
        allv0 = np.concatenate([np.asarray(m["verts"], np.float64).reshape(-1, 3) for m in meshes])
        passing = weights.pass_through_bones(heads, parents, deform, character_height(allv0.min(0), allv0.max(0)))
        del allv0
        if passing.any() and (deform & ~passing).any():
            deform = deform & ~passing
            dbones = np.flatnonzero(deform)
            rep["pass_through_bones"] = [bones["names"][b] for b in np.flatnonzero(passing)]
        else:
            passing[:] = False

    # ---------------------------------------------------------------- weld (per mesh nodes)
    t0 = time.perf_counter()
    allv = np.concatenate([np.asarray(m["verts"], np.float64).reshape(-1, 3) for m in meshes])
    bbmin, bbmax = allv.min(0), allv.max(0)
    longest = float((bbmax - bbmin).max())
    height = character_height(bbmin, bbmax)
    node_of, node_pos, node_mesh, mesh_edges, mesh_slice = [], [], [], [], []
    base = 0
    for mi, m in enumerate(meshes):
        v = np.asarray(m["verts"], np.float64).reshape(-1, 3)
        node, n = weights.weld_map(v, 1e-5 * height)
        first = np.full(n, -1, np.int64)
        first[node[::-1]] = np.arange(len(v))[::-1]
        node_of.append(node + base)
        node_pos.append(v[first])
        node_mesh.append(np.full(n, mi, np.int64))
        mesh_edges.append(weights.node_edges(m["edges"], node) + base if len(m["edges"])
                          else np.empty((0, 2), np.int64))
        mesh_slice.append(slice(base, base + n))
        base += n
    pos = np.concatenate(node_pos)
    n_nodes = len(pos)
    edges = np.concatenate(mesh_edges) if mesh_edges else np.empty((0, 2), np.int64)
    if body is None:
        body = int(np.argmax([len(m["verts"]) for m in meshes]))
    tick("weld", t0)

    # ------------------------------------------------------------------- resolution (5.2)
    lengths = np.linalg.norm(tails - heads, axis=1)
    dl = lengths[dbones]
    usable = dl[dl >= 0.005 * height]
    l_min = float(usable.min()) if usable.size else longest / 96
    tiny = [bones["names"][b] for b in dbones if lengths[b] < 0.005 * height]
    if tiny:
        rep["warnings"].append({"id": "TINY_BONES", "bones": tiny})
    if cfg["resolution_mode"] == "MANUAL":
        h = longest / float(cfg["resolution"])
    else:
        h = voxel.auto_voxel_size(longest, l_min, cfg["res_lo"], cfg["res_hi"])
    h, limited = voxel.limit_voxel_size(bbmin, bbmax, h, cfg["max_grid"])
    h_first = h
    # The harmonic solve costs solid cells x bones per iteration: many-bone rigs get a coarser grid.
    use_harmonic = cfg["field"] == "HARMONIC"
    cap, by_budget, budget_hit = int(cfg["max_solid"]), False, False
    if use_harmonic:
        hb = max(int(float(cfg["harmonic_budget"]) / len(dbones)), int(cfg["harmonic_min_cells"]))
        if hb < cap:
            cap, by_budget = hb, True

    # ------------------------------------------------------------------ voxelize (5.3)
    step(0.02, "Voxelizing")
    tri_list = [(np.asarray(m["verts"], np.float64), np.asarray(m["tris"], np.int64).reshape(-1, 3))
                for m in meshes]
    loose = [np.asarray(m["edges"]) if len(m["tris"]) == 0 else None for m in meshes]
    for _ in range(8):
        t0 = time.perf_counter()
        origin, dims = voxel.make_grid(bbmin, bbmax, h)
        shell = np.zeros(dims, np.bool_)
        for i, (v, t) in enumerate(tri_list):
            shell |= voxel.surface_shell(v, t, origin, h, dims)
            if loose[i] is not None and len(loose[i]):
                shell |= voxel.segment_shell(v, loose[i], origin, h, dims)
            pulse()
        tick("voxel_shell", t0)
        t0 = time.perf_counter()
        solid, vinfo = voxel.solidify(shell, cfg["gap_close"], cfg["open_dilate"])
        tick("voxel_flood", t0)
        pulse()
        n_solid = int(solid.sum())
        if n_solid > cap:
            h *= (n_solid / cap) ** (1.0 / 3.0) * 1.03
            if by_budget:
                budget_hit = True
            else:
                limited = True
            continue
        break
    del shell
    iso_on = bool(cfg["limb_isolation"])
    label = weights.islands(n_nodes, edges)
    shell_share = float(np.bincount(np.unique(label, return_inverse=True)[1]).max()) / max(n_nodes, 1)
    if cfg["harmonic_source"] == "AUTO":
        source = 1.0 if shell_share >= SHELL_SHARE else 0.0
    else:
        source = float(cfg["harmonic_source"])
    if limited:
        rep["warnings"].append({"id": "RESOLUTION_LIMITED"})

    # --------------------------------------------------------------------- graph (5.4.2)
    step(0.10, "Building the solid")
    t0 = time.perf_counter()
    graph = geodesic.Graph(solid, origin, h)
    del solid
    tick("graph", t0)
    pulse()
    t0 = time.perf_counter()
    cidx, cw, extra, n_far = geodesic.vertex_corners(graph, pos)
    tick("vertex_stencil", t0)
    pulse()

    # ------------------------------------------------- bones that need the solid to be judged
    if stray.any():
        # The end of a bone whose child joints are all stray is made up (often the distance to the
        # stray joint): it ends where it leaves the solid, the finger tip or the top of the head.
        cut = []
        for b in np.flatnonzero(weights.made_up_tails(parents, deform, stray)):
            if lengths[b] <= 2.0 * h:
                continue
            _, t_end = geodesic.inside_run(graph, heads[b], tails[b])
            if t_end is None:
                keep = min(lengths[b], lengths[parents[b]]) if parents[b] >= 0 else lengths[b]
            else:
                keep = t_end * lengths[b]
            keep = max(float(keep), 2.0 * h)
            if keep < lengths[b]:
                tails[b] = heads[b] + (tails[b] - heads[b]) * (keep / lengths[b])
                lengths[b] = keep
                cut.append(bones["names"][b])
        if cut:
            rep["made_up_tails"] = cut
    rooted = np.zeros(n_bones, bool)
    if cfg["root_joint"]:
        n_kids = np.bincount(parents[parents >= 0], minlength=n_bones)
        for b in dbones:
            if parents[b] >= 0 or n_kids[b] != 1:
                continue
            c = int(np.flatnonzero(parents == b)[0])
            if not deform[c] or n_kids[c] < 2:
                continue
            rooted[b] = geodesic.inside_run(graph, heads[b], tails[b])[0] < float(cfg["root_inside"])
        if rooted.any() and (deform & ~rooted).any():
            deform = deform & ~rooted
            dbones = np.flatnonzero(deform)
            rep["root_joints"] = [bones["names"][b] for b in np.flatnonzero(rooted)]
        else:
            rooted[:] = False

    # ------------------------------------------------------ distances per bone (5.4.1-5.4.3)
    dparents = weights.deform_parents(parents, deform)
    if cfg["reach_factor"] > 0:                      # 0 = no limit (prototype default, see notes)
        reach = geodesic.bone_reach(lengths, dparents, cfg["reach_factor"])
        reach = np.maximum(reach, cfg["reach_floor"] * height)
    else:
        reach = np.full(n_bones, np.inf)
    dist = np.full((n_nodes, n_bones), np.inf, np.float32)
    seedless = []
    t_seed = t_wave = t_samp = 0.0
    h_cols, h_seeds, h_dist = [], [], []            # live bones: column, fixed cells, cell distances
    for k, b in enumerate(dbones):
        step(0.12 + 0.68 * k / len(dbones), "Bone %d / %d" % (k + 1, len(dbones)))
        t0 = time.perf_counter()
        seeds, d0, _ = geodesic.bone_seeds(graph, heads[b], tails[b])
        t1 = time.perf_counter()
        t_seed += t1 - t0
        if seeds.size == 0:
            seedless.append(int(b))
            continue
        d = geodesic.wavefront(graph.nbr, h, seeds, d0, reach[b])
        t2 = time.perf_counter()
        t_wave += t2 - t1
        dist[:, b] = geodesic.sample_vertices(graph.with_halo(d, cfg["dist_smooth"]), cidx, cw, extra)
        if use_harmonic:
            h_cols.append(int(b))
            reach_cells = float(cfg["harmonic_seed_reach"])
            h_seeds.append(seeds[d0 <= reach_cells * h] if reach_cells > 0 else seeds)
            h_dist.append(d)
        t_samp += time.perf_counter() - t2
    tm["seeds"], tm["wavefront"], tm["sample"] = t_seed, t_wave, t_samp
    # An armature that does not sit inside the mesh: a quarter or more of the bones hold no fixed
    # cell. Fixed cells cannot anchor such a rig, so it is solved the way bone heat works: every
    # bone pulls its nearest region (source >= 1), and a bone that found no cell at all looks for
    # one up to 12 cells away so that it has distances to pull with.
    poor_fit = False
    if use_harmonic:
        no_cell = len(seedless) + sum(1 for sd in h_seeds if len(sd) == 0)
        poor_fit = no_cell >= POOR_FIT_SHARE * len(dbones)
    if poor_fit:
        for b in list(seedless):
            seeds, d0, _ = geodesic.bone_seeds(graph, heads[b], tails[b], r_snap=12.0 * h)
            if seeds.size == 0:
                continue
            d = geodesic.wavefront(graph.nbr, h, seeds, d0, reach[b])
            dist[:, b] = geodesic.sample_vertices(graph.with_halo(d, cfg["dist_smooth"]), cidx, cw, extra)
            h_cols.append(int(b))
            h_seeds.append(seeds[d0 <= float(cfg["harmonic_seed_reach"]) * h])
            h_dist.append(d)
            seedless.remove(b)
        source = max(source, 1.0)
        rep["warnings"].append({"id": "ARMATURE_OUTSIDE_MESH", "bones_without_cells": int(no_cell)})
    if len(seedless) > 0.5 * len(dbones):
        raise ValueError("Most bones are outside the mesh. Check that the armature fits the character.")
    rep["bones_no_weight"] = [{"bone": bones["names"][b], "reason": "outside mesh"} for b in seedless]
    rep["bones_no_weight"] += [{"bone": bones["names"][b], "reason": "stray end bone"} for b in np.flatnonzero(stray)]
    rep["bones_no_weight"] += [{"bone": bones["names"][b], "reason": "helper joint"} for b in np.flatnonzero(passing)]
    rep["bones_no_weight"] += [{"bone": bones["names"][b], "reason": "root joint"} for b in np.flatnonzero(rooted)]

    # -------------------------------------------------------------- fallback (5.4.4) + weights
    step(0.82, "Weights")
    t0 = time.perf_counter()
    lost = np.flatnonzero(~np.isfinite(dist).any(1))
    live = np.setdiff1d(dbones, np.array(seedless, np.int64))
    if lost.size:
        e = weights.euclid_bone_distances(pos[lost], heads[live], tails[live]) * 3.0
        sub = np.full((lost.size, n_bones), np.inf, np.float32)
        sub[:, live] = e
        dist[lost] = sub
    w = weights.raw_weights(dist, height, h, cfg["falloff"], cfg["gamma"])
    pulse()
    if use_harmonic and h_cols:
        th = time.perf_counter()
        step(0.83, "Harmonic solve")
        cell_d = np.stack(h_dist, 1)
        del h_dist
        x0 = weights.normalize(weights.raw_weights(cell_d, height, h, cfg["falloff"], cfg["gamma"]))
        pulse()
        seeded = np.array([len(sd) > 0 for sd in h_seeds], bool)
        strength = np.where(seeded, source, max(source, 1.0)).astype(np.float32)
        src = harmonic.nearest_source(cell_d, h, strength) if float(strength.max()) > 0 else None
        del cell_d
        pulse()
        h_tol, first = float(cfg["harmonic_tol"]), []

        def solving(_it, change):
            """Progress of the solve from how far the largest change has fallen towards the stop value."""
            if not first:
                first.append(float(change) if np.isfinite(change) and change > 2.0 * h_tol else 2.0 * h_tol)
            part = 0.0
            if np.isfinite(change) and change > 0:
                part = float(np.clip(np.log(first[0] / change) / np.log(first[0] / h_tol), 0.0, 1.0))
            step(max(now[0], 0.83 + 0.04 * part), "Solving weights")

        cell_w, hinfo = harmonic.solve(graph.nbr, h_seeds, 6, x0, src, h_tol,
                                       max_iter=int(cfg["harmonic_max_iter"]),
                                       max_seconds=float(cfg["harmonic_max_seconds"]),
                                       tick=solving, pulse=pulse)
        del x0, src
        step(0.875, "Sampling weights")
        wn = harmonic.sample(graph, cell_w, cidx, cw)
        del cell_w
        pulse()
        with np.errstate(invalid="ignore"):
            got = np.isfinite(wn).all(1) & (wn.sum(1) > 0.5)     # the other nodes keep the kernel weights
        w[got] = 0.0
        w[np.ix_(got, np.array(h_cols, np.int64))] = wn[got]
        hinfo["kernel_nodes"] = int((~got).sum())
        hinfo["source"] = source
        hinfo["poor_fit"] = bool(poor_fit)
        hinfo["unseeded_bones"] = int((~seeded).sum())
        hinfo["seconds"] = time.perf_counter() - th
        rep["harmonic"] = hinfo
        if not hinfo["converged"]:
            rep["warnings"].append({"id": "HARMONIC_NOT_CONVERGED", "change": hinfo["change"]})
        del wn
        t0 += time.perf_counter() - th              # booked as its own stage, not as "weights"
        tm["harmonic"] = hinfo["seconds"]
    # ------------------------------------------------- islands: size, closed or open (5.8 prep)
    ti = time.perf_counter()
    uniq, inv, counts = np.unique(label, return_inverse=True, return_counts=True)
    lo = np.full((len(uniq), 3), np.inf)
    hi = np.full((len(uniq), 3), -np.inf)
    np.minimum.at(lo, inv, pos)
    np.maximum.at(hi, inv, pos)
    diag = np.linalg.norm(hi - lo, axis=1)
    loose_mode = cfg["rigid_mode"] == "LOOSE"
    chain_on = bool(cfg["rigid_parts"]) and bool(cfg["chain_links"]) and len(uniq) >= int(cfg["chain_min"])
    part_on = bool(cfg["part_isolation"]) and len(uniq) >= 2
    if loose_mode or chain_on or part_on:
        tri_nodes = [node_of[mi][np.asarray(m["tris"], np.int64).reshape(-1, 3)]
                     for mi, m in enumerate(meshes) if len(m["tris"])]
        tri_nodes = np.concatenate(tri_nodes) if tri_nodes else np.empty((0, 3), np.int64)
        closed = weights.closed_islands(len(uniq), inv, tri_nodes, n_nodes)
    tm["islands"] = time.perf_counter() - ti
    t0 += time.perf_counter() - ti
    part_mask = None
    if part_on:
        tp = time.perf_counter()
        exposed_node = ((cidx < 0) | (cidx >= graph.n)).any(1)   # a corner of the node's stencil is not solid
        part_mask, pinfo = parts.isolation(pos, inv, counts, diag, closed, exposed_node, tri_nodes, heads, tails,
                                           dparents, deform, h, height, int(cfg["gap_close"]),
                                           reach=float(cfg["part_reach"]), fade=float(cfg["part_fade"]), tick=pulse)
        rep["parts"] = pinfo
        if part_mask is not None:
            # Rows that lose nearly all they had take the distance kernel of the bones they may use.
            w *= part_mask
            left = w.sum(1)
            need = np.flatnonzero(left < float(cfg["part_fill"]))
            if need.size:
                kern = weights.normalize(weights.raw_weights(dist[need], height, h, cfg["falloff"], cfg["gamma"])
                                         * part_mask[need])
                w[need] += (float(cfg["part_fill"]) - left[need])[:, None] * kern
            pinfo["filled_nodes"] = int(need.size)
        tm["parts"] = time.perf_counter() - tp
        t0 += time.perf_counter() - tp
    allowed, flat = weights.allowed_matrix(dparents, deform, cfg["isolation_hops"])
    iso_global = iso_on and not flat
    if iso_on and flat:
        rep["warnings"].append({"id": "ISOLATION_OFF_FLAT_HIERARCHY"})
    iso_rows = np.zeros(n_nodes, bool)
    for mi, m in enumerate(meshes):
        ov = m.get("isolation")
        iso_rows[mesh_slice[mi]] = iso_global if ov is None else (bool(ov) and not flat)
    mask = None                                  # float (V, B) factor or bool mask, or None
    if iso_rows.any():
        if cfg["isolation_mode"] == "SOFT":
            gh, gt = weights.skeleton_metric(heads, tails, dparents, deform)
            mask = np.ones(w.shape, np.float32)
            mask[iso_rows] = weights.soft_isolation(dist[iso_rows], pos[iso_rows], heads, tails,
                                                    gh, gt, w[iso_rows], cfg["isolation_lo"],
                                                    cfg["isolation_hi"])
        else:
            mask = np.ones(w.shape, bool)
            mask[iso_rows] = weights.isolation_mask(dist[iso_rows], allowed, pairwise=cfg["pairwise"])
        w *= mask
    if part_mask is not None:
        mask = part_mask if mask is None else (mask * part_mask if mask.dtype != bool else mask & (part_mask > 0))
    k_inf, w_min = int(cfg["max_influences"]), float(cfg["min_weight"])
    if str(cfg["influence_limit"]) == "UNLIMITED":
        k_inf, w_min = UNLIMITED_K, min(w_min, UNLIMITED_MIN_WEIGHT)
    pulse()
    if cfg["far_bones"]:
        pieces = None                  # closed shells only: the open scraps of a cut-up scan keep the field
        if len(uniq) > 1 and float(cfg["far_piece"]) > 0 and (loose_mode or chain_on or part_on):
            pieces = np.flatnonzero(closed & (diag <= float(cfg["far_piece"]) * height))
        rep["far_weight_nodes"], rep["far_pieces"], rep["far_patch_nodes"] = weights.far_cut(
            w, dist, weights.bone_hops(dparents, deform), int(cfg["far_hops"]), inv, pieces,
            np.concatenate(mesh_edges) if mesh_edges else None, pos, float(cfg["far_patch"]) * height)
    if cfg["leak_cut"]:
        rep["leak_nodes"] = weights.leak_cut(w, np.concatenate(mesh_edges) if mesh_edges else None,
                                             weights.bone_lineal(dparents, deform), tick=pulse)
    w = weights.finish(w, k_inf, w_min, cfg["soft_limit"])
    del dist
    tick("weights", t0)
    pulse()

    w_first = w.copy()                 # safety copy: a vertex may never end with no weight

    # ----------------------------------------------------------------- islands (5.8 prep)
    t0 = time.perf_counter()
    lost_mask = np.zeros(n_nodes, bool)
    lost_mask[lost] = True
    lost_per = np.bincount(inv, weights=lost_mask, minlength=len(uniq))
    unreachable = lost_per >= counts                      # every node of the island fell back
    if loose_mode:
        # Real loose parts (buttons, buckles, eyes) are closed shells or a few cells across.
        # Fragments of one skin (scans, re-exports cut into pieces) are open and keep the field.
        # The weight spread is tested at the rigid step, on the weights the island then has.
        small = closed | (diag <= float(cfg["rigid_tiny"]) * h)
    else:
        small = (counts <= cfg["rigid_max_ratio"] * n_nodes) & (diag <= 0.25 * height)
    if len(uniq) == 1:
        small[:] = False                                  # a single shell is never a loose part
    # Chain links: small closed shells (open scraps of a broken or cut-up skin stay out) at the
    # outside of the solid, with no bone running through them (the segments of a robot finger each
    # have their own bone and keep it). Which of them form chains is found at the rigid step.
    link = np.zeros(len(uniq), bool)
    rider = np.zeros(len(uniq), bool)
    if chain_on and live.size:
        outside = ((cidx < 0) | (cidx >= graph.n)).any(1)       # a corner of the node's stencil is not solid
        exposed = np.bincount(inv, weights=outside, minlength=len(uniq)) / counts
        rider = (diag <= float(cfg["chain_size"]) * height) & (counts <= float(cfg["chain_nodes"]) * n_nodes)
        li = np.flatnonzero(rider)
        if li.size:
            to_bone = weights.euclid_bone_distances(0.5 * (lo[li] + hi[li]), heads[live], tails[live]).min(1)
            rider[li[to_bone <= 0.5 * diag[li]]] = False
        link = rider & closed & (exposed >= float(cfg["chain_exposed"]))
    tick("islands", t0)
    pulse()

    # ------------------------------------------------------- smoothing + layer snap (5.5, 5.7)
    step(0.88, "Smoothing")
    t0 = time.perf_counter()
    sm_it = int(cfg["smooth_iter"])
    bs = mesh_slice[body]
    body_edges = mesh_edges[body]
    def iters(sl, e):
        """Smoothing radius in world units: on a dense mesh 2 edge rings are far under a voxel."""
        if sm_it <= 0 or len(e) == 0 or not cfg["smooth_world"]:
            return sm_it
        ln = np.linalg.norm(pos[e[:, 0]] - pos[e[:, 1]], axis=1)
        med = float(np.median(ln))
        return int(np.clip(np.ceil((cfg["smooth_radius"] * h / max(med, 1e-9)) ** 2), sm_it, cfg["smooth_max"]))

    if sm_it > 0:
        sm = weights.smooth(w[bs], body_edges - bs.start, iters(bs, body_edges), keep_support=True, tick=pulse)
        if mask is not None:
            sm *= mask[bs]
        w[bs] = weights.finish(sm, k_inf, w_min, False)
    tick("smooth", t0)
    if cfg["layer_snap"] and closest_fn is not None and len(meshes) > 1:
        step(0.93, "Clothing layers")
    else:
        pulse()
    t0 = time.perf_counter()
    snapped_total = 0
    fixed = np.zeros(n_nodes, bool)
    blended = np.zeros(n_nodes, bool)
    if cfg["layer_snap"] and closest_fn is not None and len(meshes) > 1:
        snap = float(cfg["snap_distance"]) * h
        btris = np.asarray(meshes[body]["tris"], np.int64).reshape(-1, 3)
        bnode = node_of[body]
        for mi in range(len(meshes)):
            if mi == body or len(btris) == 0:
                continue
            sl = mesh_slice[mi]
            # in parts: the closest-point search is a Python loop over the points
            got = []
            for s0 in range(sl.start, sl.stop, 20000):
                got.append(closest_fn(pos[s0:min(s0 + 20000, sl.stop)]))
                pulse()
            if got:
                d, tri, bary = (np.concatenate([g[i] for g in got]) for i in range(3))
            else:
                d, tri, bary = closest_fn(pos[sl])
            near_body = np.flatnonzero(d <= 2.0 * snap)
            share = near_body.size / max(len(d), 1)
            # A real layer (clothing) lies near the body over most of its surface; a neighbouring
            # chunk of a cut-up export touches it along a border only and keeps its own weights.
            use = near_body.size > 0 and share >= float(cfg["snap_min_share"])
            rep["snap_objects"].append({"mesh": meshes[mi].get("name", str(mi)), "share": round(share, 3), "snapped": bool(use)})
            if not use:
                continue
            corners = bnode[btris[tri[near_body]]]                       # (n, 3) body nodes
            wb = (w[corners] * bary[near_body][:, :, None].astype(np.float32)).sum(1)
            rows = sl.start + near_body
            w[rows] = weights.layer_blend(w[rows], wb, d[near_body], snap)
            if sm_it <= 0:                     # no smoothing pass follows: limit the blend here
                w[rows] = weights.finish(w[rows], k_inf, w_min, False)
            fixed[rows[d[near_body] <= snap]] = True
            blended[rows] = True
            snapped_total += int((d[near_body] <= snap).sum())
    tick("layer_snap", t0)
    t0 = time.perf_counter()
    for mi in range(len(meshes)):
        if mi == body or sm_it <= 0:
            continue
        sl = mesh_slice[mi]
        sm = weights.smooth(w[sl], mesh_edges[mi] - sl.start, iters(sl, mesh_edges[mi]), fixed=fixed[sl],
                            keep_support=True, tick=pulse)
        if mask is not None:
            own = ~blended[sl]                 # rows that carry body weights keep them as they are
            sm[own] *= mask[sl][own]
        w[sl] = weights.finish(sm, k_inf, w_min, False)
    tick("smooth", t0)

    # --------------------------------------------------------------------- rigid parts (5.8)
    step(0.96, "Loose parts")
    t0 = time.perf_counter()
    n_rigid = n_links = n_chains = 0
    if cfg["rigid_parts"]:
        chain, contacts, piece = weights.chain_links(
            pos, inv, link, float(cfg["chain_gap"]) * h, int(cfg["chain_min"]), diag, counts,
            float(cfg["chain_similar"]), float(cfg["chain_repeat"]), float(cfg["chain_path"]),
            rider, 0.5 * (lo + hi), float(cfg["chain_grow"]))
        pulse()
        # Hard Surface (rigid_all) gives every part one bone of its own: nothing is snapped there.
        if cfg["piece_snap"] and len(uniq) > 1 and loose_mode and not cfg["rigid_all"]:
            tp = time.perf_counter()
            ok = (counts <= float(cfg["piece_nodes"]) * n_nodes) & ~chain & ~unreachable
            rows, rep["snapped_pieces"] = weights.piece_snap(
                w, pos, inv, np.where(ok, counts, n_nodes + 1), diag, tri_nodes, h, float(cfg["snap_distance"]) * h,
                n_nodes, float(cfg["piece_size"]) * height, float(cfg["snap_min_share"]), float(cfg["piece_diff"]),
                tick=pulse)
            if rows.size:
                w[rows] = weights.finish(w[rows], k_inf, w_min, False)
            rep["snapped_piece_nodes"] = int(rows.size)
            tm["piece_snap"] = time.perf_counter() - tp
            t0 += time.perf_counter() - tp
        for li in np.flatnonzero(unreachable & ~chain):
            rows = np.flatnonzero(inv == li)
            c = pos[rows].mean(0, keepdims=True)
            b = live[int(np.argmin(weights.euclid_bone_distances(c, heads[live], tails[live])[0]))]
            w[rows] = 0.0
            w[rows, b] = 1.0
            rep["rigid"].append({"bone": bones["names"][b], "vertices": int(rows.size),
                                 "mesh": meshes[int(node_mesh_at(node_mesh, rows[0]))]["name"]})
        pick = ~unreachable if cfg["rigid_all"] else (small & ~unreachable)
        pick &= ~chain
        if loose_mode and not cfg["rigid_all"]:
            ci = np.flatnonzero(pick)
            spread = weights.island_spread(w, inv, ci)
            pick = np.zeros(len(uniq), bool)
            pick[ci[spread <= float(cfg["rigid_spread"])]] = True
        w, n_rigid = weights.average_islands(w, inv, np.flatnonzero(pick), 1 if cfg["rigid_all"] else k_inf)
        if chain.any():
            # after the other parts have their final weights: the links read them where they touch.
            # A chain blends between bones under every preset, Hard Surface too (one bone per link
            # is what pulls a belt apart).
            w, n_links = weights.chain_blend(w, inv, chain, contacts, k_inf, int(cfg["chain_iter"]),
                                             0.5, float(cfg["chain_cut"]), piece)
            rep["chain_parts"] = int(chain.sum())
            joined = np.stack([contacts[0], contacts[1]], 1)[chain[contacts[1]]]
            n_chains = int(len(np.unique(weights.islands(len(uniq), joined)[chain])))
    # No vertex may end without weights: a row that is empty or not finite takes its weights from
    # before smoothing; if those are bad too, the nearest bone by straight distance.
    def bad_rows(a):
        with np.errstate(invalid="ignore"):
            t = a.sum(1)
            return ~((t >= 1e-6) & np.isfinite(t))         # empty rows, NaN rows, inf rows
    empty = np.flatnonzero(bad_rows(w))
    n_nearest = 0
    if empty.size:
        w[empty] = w_first[empty]
        still = empty[bad_rows(w[empty])]
        if still.size:
            e = weights.euclid_bone_distances(pos[still], heads[live], tails[live])
            w[still] = 0.0
            w[still, live[np.argmin(e, axis=1)]] = 1.0
            n_nearest = int(still.size)
    rep["rescued_nodes"] = int(empty.size)
    rep["rescued_nearest_bone"] = n_nearest
    del w_first
    tick("rigid", t0)

    # ------------------------------------------------------------------ expand to vertices
    t0 = time.perf_counter()
    out = [w[node_of[mi]] for mi in range(len(meshes))]
    tick("expand", t0)
    used = np.zeros(n_bones, bool)
    for o in out:
        used |= o.any(0)
    for b in dbones:
        if not used[b] and b not in seedless:
            rep["bones_no_weight"].append({"bone": bones["names"][b], "reason": "no vertex is closest"})
    tm["total"] = time.perf_counter() - t_all
    rep.update({
        "vertices": int(sum(len(m["verts"]) for m in meshes)), "nodes": n_nodes,
        "bones": int(len(dbones)), "h": float(h), "height": height, "dims": list(graph.dims),
        "grid_cells": int(np.prod(graph.dims)), "solid_cells": graph.n,
        "interior_cells": vinfo["interior_cells"], "flood_steps": vinfo["flood_steps"],
        "far_vertices": int(n_far), "fallback_nodes": int(lost.size),
        "islands": int(len(uniq)), "rigid_islands": int(n_rigid),
        "chain_links": int(n_links), "chains": int(n_chains),
        "unreachable_islands": int(unreachable.sum()), "snapped": snapped_total,
        "isolation": iso_global, "body": meshes[body]["name"], "timings": tm,
        "resolution_mode": cfg["resolution_mode"], "h_first": float(h_first),
        "rigid_mode": cfg["rigid_mode"], "max_influences": k_inf, "field": cfg["field"],
        "influence_limit": str(cfg["influence_limit"]), "grid_by_budget": bool(budget_hit),
        "shell_share": shell_share,
    })
    step(1.0, "Done")
    return out, rep


def node_mesh_at(node_mesh, row):
    base = 0
    for mi, arr in enumerate(node_mesh):
        if row < base + len(arr):
            return mi
        base += len(arr)
    return len(node_mesh) - 1
