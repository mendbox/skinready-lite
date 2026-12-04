# SPDX-License-Identifier: GPL-3.0-or-later
"""Test fixtures (spec 9.2) as plain numpy data, 1 unit = 1 m, Z up. No bpy here: the same data
feeds tests/test_pure.py (system Python) and the Blender tests (tests/bl_fixture.py builds objects).

A fixture is {"meshes": [{"name", "verts", "tris"}], "bones": [(name, head, tail, parent, deform)],
"body": index}. Use arrays(fx) to get the solver input."""
import numpy as np


# ------------------------------------------------------------------------------ primitives
def _frame(d):
    d = d / np.linalg.norm(d)
    a = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(d, a)
    u /= np.linalg.norm(u)
    return d, u, np.cross(d, u)


def capsule(p0, p1, r, seg=16, rings=None, hemi=4, r1=None):
    """Capsule (or cone-capsule with r1) from p0 to p1. Returns verts (n,3), tris (m,3)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    r1 = r if r1 is None else r1
    length = np.linalg.norm(p1 - p0)
    d, u, v = _frame(p1 - p0)
    if rings is None:
        rings = max(1, int(round(length / (2 * np.pi * max(r, r1) / seg))))
    hemi = max(2, hemi, seg // 4)
    prof = []                                        # (offset along axis, radius)
    for i in range(hemi - 1, 0, -1):
        a = 0.5 * np.pi * i / hemi
        prof.append((-r * np.sin(a), r * np.cos(a)))
    for i in range(rings + 1):
        t = i / rings
        prof.append((t * length, r + (r1 - r) * t))
    for i in range(1, hemi):
        a = 0.5 * np.pi * i / hemi
        prof.append((length + r1 * np.sin(a), r1 * np.cos(a)))
    ang = 2 * np.pi * np.arange(seg) / seg
    circ = np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v
    verts = [p0 - d * r]                             # bottom pole
    ring_start = []
    for k, (off, rad) in enumerate(prof):
        ring_start.append(1 + k * seg)
        verts.append(p0 + d * off + circ * rad)
    verts.append(p1 + d * r1)                        # top pole
    verts = np.vstack([np.atleast_2d(x) for x in verts])
    top = len(verts) - 1
    tris = []
    j = np.arange(seg)
    jn = (j + 1) % seg
    s0 = ring_start[0]
    tris.append(np.stack([np.zeros(seg, int), s0 + jn, s0 + j], 1))
    for a, b in zip(ring_start[:-1], ring_start[1:]):
        tris.append(np.stack([a + j, a + jn, b + jn], 1))
        tris.append(np.stack([a + j, b + jn, b + j], 1))
    sl = ring_start[-1]
    tris.append(np.stack([sl + j, sl + jn, np.full(seg, top)], 1))
    return verts, np.vstack(tris)


def tube(path, r, seg=16, caps=True):
    """Tube swept along a polyline (one ring per path point). Open ends if caps=False."""
    path = np.asarray(path, float)
    n = len(path)
    tang = np.gradient(path, axis=0)
    _, u, _ = _frame(tang[0])
    rings = []
    ang = 2 * np.pi * np.arange(seg) / seg
    for i in range(n):
        d = tang[i] / np.linalg.norm(tang[i])
        u = u - d * (u @ d)
        u /= np.linalg.norm(u)
        v = np.cross(d, u)
        rr = r[i] if np.ndim(r) else r
        rings.append(path[i] + (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v) * rr)
    verts = np.vstack(rings)
    j = np.arange(seg)
    jn = (j + 1) % seg
    tris = []
    for i in range(n - 1):
        a, b = i * seg, (i + 1) * seg
        tris.append(np.stack([a + j, a + jn, b + jn], 1))
        tris.append(np.stack([a + j, b + jn, b + j], 1))
    if caps:
        c0, c1 = len(verts), len(verts) + 1
        verts = np.vstack([verts, path[0], path[-1]])
        tris.append(np.stack([np.full(seg, c0), jn, j], 1))
        e = (n - 1) * seg
        tris.append(np.stack([e + j, e + jn, np.full(seg, c1)], 1))
    return verts, np.vstack(tris)


def sphere(c, r, seg=8):
    c = np.asarray(c, float)
    return capsule(c - [0, 0, 1e-4], c + [0, 0, 1e-4], r, seg=seg, rings=1, hemi=max(2, seg // 4))


def join(parts):
    """Join (verts, tris) parts into one mesh (shells stay separate, like a kitbash)."""
    vs, ts, base = [], [], 0
    for v, t in parts:
        vs.append(v)
        ts.append(t + base)
        base += len(v)
    return np.vstack(vs), np.vstack(ts)


def edges_of(tris):
    e = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    return np.unique(np.sort(e, 1), axis=0)


def _mesh(name, vt):
    return {"name": name, "verts": np.asarray(vt[0], float), "tris": np.asarray(vt[1], np.int64)}


def _bone(name, head, tail, parent=None, deform=True):
    return (name, np.asarray(head, float), np.asarray(tail, float), parent, deform)


def arrays(fx):
    """Fixture -> (meshes, bones, body) in the form solver.solve() takes."""
    names = [b[0] for b in fx["bones"]]
    meshes = [dict(m, edges=edges_of(m["tris"])) for m in fx["meshes"]]
    bones = {"names": names,
             "heads": np.array([b[1] for b in fx["bones"]]),
             "tails": np.array([b[2] for b in fx["bones"]]),
             "parents": np.array([names.index(b[3]) if b[3] else -1 for b in fx["bones"]]),
             "deform": np.array([b[4] for b in fx["bones"]], bool)}
    return meshes, bones, fx.get("body", 0)


# -------------------------------------------------------------------------------- fixtures
def capsule_chain(seg=24):
    v, t = capsule([0, 0, 0.15], [0, 0, 1.85], 0.15, seg=seg)
    z = [0.15, 0.72, 1.28, 1.85]
    bones = [_bone("b%d" % i, [0, 0, z[i]], [0, 0, z[i + 1]], "b%d" % (i - 1) if i else None)
             for i in range(3)]
    return {"meshes": [_mesh("capsule", (v, t))], "bones": bones}


def _arm_path(n=40):
    up = np.linspace([0, 0, 0], [0, 0, 0.42], n // 2, endpoint=False)
    a = np.linspace(0, np.pi / 2, 9)
    bend = np.stack([0.08 * (1 - np.cos(a)), np.zeros_like(a), 0.42 + 0.08 * np.sin(a)], 1)
    out = np.linspace([0.08, 0, 0.5], [0.5, 0, 0.5], n // 2 + 1)[1:]
    return np.vstack([up, bend, out])


def bent_arm(seg=20):
    v, t = tube(_arm_path(), 0.06, seg=seg)
    bones = [_bone("upper", [0, 0, 0.0], [0, 0, 0.5]), _bone("lower", [0, 0, 0.5], [0.5, 0, 0.5], "upper")]
    return {"meshes": [_mesh("arm", (v, t))], "bones": bones}


def _legs(seg=20):
    parts = [capsule([0, 0, 0.92], [0, 0, 1.1], 0.17, seg=seg + 4)]
    bones = [_bone("hip", [0, 0, 0.92], [0, 0, 1.1])]
    for side, x in (("L", 0.08), ("R", -0.08)):
        parts.append(capsule([x, 0, 0.9], [x, 0, 0.5], 0.09, seg=seg))        # thighs overlap by 2 cm
        parts.append(capsule([x, 0, 0.5], [x, 0, 0.08], 0.085, seg=seg, r1=0.06))
        bones.append(_bone("thigh." + side, [x, 0, 0.92], [x, 0, 0.5], "hip"))
        bones.append(_bone("shin." + side, [x, 0, 0.5], [x, 0, 0.08], "thigh." + side))
    return join(parts), bones


def fused_legs():
    vt, bones = _legs()
    return {"meshes": [_mesh("legs", vt)], "bones": bones}


def arm_touch_hip(seg=20):
    parts = [capsule([0, 0, 0.2], [0, 0, 1.3], 0.15, seg=seg + 8),
             capsule([0.1, 0, 1.3], [0.2, 0, 1.3], 0.06, seg=seg),          # shoulder piece
             capsule([0.205, 0, 1.28], [0.205, 0, 0.3], 0.055, seg=seg)]     # arm lies on the body
    bones = [_bone("hips", [0, 0, 0.2], [0, 0, 0.7]), _bone("spine", [0, 0, 0.7], [0, 0, 1.3], "hips"),
             _bone("shoulder", [0.05, 0, 1.3], [0.205, 0, 1.3], "spine"),
             _bone("upperarm", [0.205, 0, 1.3], [0.205, 0, 0.8], "shoulder"),
             _bone("forearm", [0.205, 0, 0.8], [0.205, 0, 0.3], "upperarm")]
    return {"meshes": [_mesh("body", join(parts))], "bones": bones}


def holey(seed=3):
    fx = bent_arm()
    v, t = fx["meshes"][0]["verts"], fx["meshes"][0]["tris"]
    rng = np.random.default_rng(seed)
    t = t[np.sort(rng.permutation(len(t))[30:])]            # 30 faces deleted
    flip = rng.permutation(len(t))[:10]
    t[flip] = t[flip][:, ::-1]                               # 10 flipped normals
    vi, ti = tube(_arm_path(), 0.03, seg=10)                 # duplicate shell inside
    fx["meshes"] = [_mesh("arm_holey", join([(v, t), (vi, ti)]))]
    return fx


def open_sheet():
    vt, bones = _legs()
    z = np.linspace(1.0, 0.35, 14)
    path = np.stack([np.zeros_like(z), np.zeros_like(z), z], 1)
    skirt = tube(path, np.linspace(0.19, 0.42, 14), seg=40, caps=False)
    return {"meshes": [_mesh("legs", vt), _mesh("skirt", skirt)], "bones": bones, "body": 0}


def layers(seg=40):
    body = capsule([0, 0, 0.1], [0, 0, 1.5], 0.15, seg=seg)
    z = np.linspace(0.5, 1.45, 30)
    path = np.stack([np.zeros_like(z), np.zeros_like(z), z], 1)
    jacket = tube(path, 0.16, seg=seg, caps=False)
    coat = tube(path, 0.23, seg=seg, caps=False)
    zs = [0.1, 0.55, 1.0, 1.5]
    bones = [_bone("spine%d" % i, [0, 0, zs[i]], [0, 0, zs[i + 1]], "spine%d" % (i - 1) if i else None)
             for i in range(3)]
    return {"meshes": [_mesh("body", body), _mesh("jacket", jacket), _mesh("coat", coat)],
            "bones": bones, "body": 0}


def loose_parts(seg=40):
    parts = [capsule([0, 0, 0.1], [0, 0, 1.5], 0.15, seg=seg)]
    for i in range(6):
        parts.append(sphere([0.155, 0, 0.4 + 0.18 * i], 0.015))
    parts.append(capsule([0, 0, 1.85], [0, 0, 1.87], 0.1, seg=16))      # hat 0.1 m above the head
    zs = [0.1, 0.55, 1.0, 1.5]
    bones = [_bone("spine%d" % i, [0, 0, zs[i]], [0, 0, zs[i + 1]], "spine%d" % (i - 1) if i else None)
             for i in range(2)] + [_bone("head", [0, 0, 1.0], [0, 0, 1.5], "spine1")]
    return {"meshes": [_mesh("body_parts", join(parts))], "bones": bones}


def split_seams(seg=24):
    fx = capsule_chain(seg)
    m = fx["meshes"][0]
    v, t = m["verts"], m["tris"].copy()
    seam = np.flatnonzero((np.abs(v[:, 1]) < 1e-9) & (v[:, 0] > 1e-6))     # the +X meridian
    dup = {int(s): len(v) + i for i, s in enumerate(seam)}
    cen = v[t].mean(1)
    for fi in np.flatnonzero(cen[:, 1] < 0):                               # faces on the -Y side
        t[fi] = [dup.get(int(x), int(x)) for x in t[fi]]
    fx["meshes"] = [_mesh("capsule_split", (np.vstack([v, v[seam]]), t))]
    return fx


def bone_outside():
    fx = capsule_chain()
    fx["bones"].append(_bone("b_near", [0.19, 0, 1.0], [0.19, 0, 1.4], "b1"))       # 4 cm off: snaps
    fx["bones"].append(_bone("b_far", [0, 0, 2.2], [0, 0, 2.6], "b2"))             # 0.2 m off: reported
    return fx


_FINGERS = ["Thumb", "Index", "Middle", "Ring", "Pinky"]


def _humanoid(seg=12, prefix="mixamorig:", fat=1.0):
    """65-bone T-pose humanoid 1.75 m built from capsules (overlapping shells, like a kitbash)."""
    P = prefix
    parts, bones = [], []

    def add(name, head, tail, parent, r=None, r1=None, mesh=True, s=None):
        bones.append(_bone(P + name, head, tail, P + parent if parent else None))
        if mesh and r:
            parts.append(capsule(head, tail, r * fat, seg=s or seg, r1=(r1 * fat) if r1 else None))

    add("Hips", [0, 0, 0.95], [0, 0, 1.05], None, 0.15, s=seg * 2)
    add("Spine", [0, 0, 1.05], [0, 0, 1.17], "Hips", 0.14, s=seg * 2)
    add("Spine1", [0, 0, 1.17], [0, 0, 1.29], "Spine", 0.145, s=seg * 2)
    add("Spine2", [0, 0, 1.29], [0, 0, 1.42], "Spine1", 0.15, s=seg * 2)
    add("Neck", [0, 0, 1.42], [0, 0, 1.52], "Spine2", 0.055)
    add("Head", [0, 0, 1.52], [0, 0, 1.68], "Neck", 0.09, s=seg * 2)
    add("HeadTop_End", [0, 0, 1.68], [0, 0, 1.75], "Head", mesh=False)
    for side, sx in (("Left", 1.0), ("Right", -1.0)):
        add(side + "Shoulder", [0.03 * sx, 0, 1.42], [0.17 * sx, 0, 1.42], "Spine2", 0.06)
        add(side + "Arm", [0.17 * sx, 0, 1.42], [0.45 * sx, 0, 1.42], side + "Shoulder", 0.05, 0.042)
        add(side + "ForeArm", [0.45 * sx, 0, 1.42], [0.71 * sx, 0, 1.42], side + "Arm", 0.042, 0.032)
        add(side + "Hand", [0.71 * sx, 0, 1.42], [0.79 * sx, 0, 1.42], side + "ForeArm", 0.032)
        for fi, fn in enumerate(_FINGERS):
            y = 0.04 - 0.02 * fi
            x0 = 0.80 if fi else 0.75
            parent = side + "Hand"
            for k in range(4):
                a, b = x0 + 0.025 * k, x0 + 0.025 * (k + 1)
                add("%sHand%s%d" % (side, fn, k + 1), [a * sx, y, 1.42], [b * sx, y, 1.42], parent,
                    0.008 if k < 3 else None, s=max(6, seg // 2))
                parent = "%sHand%s%d" % (side, fn, k + 1)
        lx = 0.09 * sx
        add(side + "UpLeg", [lx, 0, 0.95], [lx, 0, 0.52], "Hips", 0.085, 0.06)
        add(side + "Leg", [lx, 0, 0.52], [lx, 0, 0.09], side + "UpLeg", 0.06, 0.04)
        add(side + "Foot", [lx, 0, 0.09], [lx, -0.13, 0.03], side + "Leg", 0.04, 0.035)
        add(side + "ToeBase", [lx, -0.13, 0.03], [lx, -0.2, 0.03], side + "Foot", 0.03)
        add(side + "Toe_End", [lx, -0.2, 0.03], [lx, -0.24, 0.03], side + "ToeBase", mesh=False)
    return join(parts), bones


def mixamo_like(seg=12):
    vt, bones = _humanoid(seg)
    return {"meshes": [_mesh("body", vt)], "bones": bones}


def rigify_like(seg=12):
    vt, src = _humanoid(seg, prefix="")
    bones = []
    for name, head, tail, parent, _ in src:
        bones.append(_bone("ORG-" + name, head, tail, "DEF-" + parent if parent else None, False))
        bones.append(_bone("MCH-" + name, head, tail, "ORG-" + name, False))
        bones.append(_bone("DEF-" + name, head, tail, "MCH-" + name, True))
    return {"meshes": [_mesh("body", vt)], "bones": bones}


def finger_nails(seg=12):
    """mixamo_like with a nail on every finger but the thumbs: a small flat closed shell that lies on
    the finger tip and reaches sideways to the next finger (0.1.1: half of it went with that
    finger). "nails": (first vertex, count, prefix of the bone names of its finger) per nail."""
    vt, bones = _humanoid(seg)
    parts, nails, at = [vt], [], len(vt[0])
    for side, sx in (("Left", 1.0), ("Right", -1.0)):
        for fi in range(1, 5):
            sv, st = sphere([0, 0, 0], 0.006, seg=8)
            sv = sv * [1.6, 1.0, 0.35] + [0.879 * sx, 0.04 - 0.02 * fi + 0.006, 1.426]
            parts.append((sv, st))
            nails.append((at, len(sv), "mixamorig:%sHand%s" % (side, _FINGERS[fi])))
            at += len(sv)
    return {"meshes": [_mesh("body", join(parts))], "bones": bones, "nails": nails}


def humanoid_sized(target_verts):
    """mixamo_like with the segment count chosen to land near target_verts (speed cases)."""
    seg = 12
    for _ in range(12):
        fx = mixamo_like(seg)
        n = len(fx["meshes"][0]["verts"])
        if n >= target_verts:
            break
        seg = max(seg + 2, int(seg * (target_verts / n) ** 0.5))
    return fx


def big_200k():
    return humanoid_sized(200_000)


ALL = {"capsule_chain": capsule_chain, "bent_arm": bent_arm, "fused_legs": fused_legs,
       "arm_touch_hip": arm_touch_hip, "holey": holey, "open_sheet": open_sheet, "layers": layers,
       "loose_parts": loose_parts, "split_seams": split_seams, "bone_outside": bone_outside,
       "mixamo_like": mixamo_like, "rigify_like": rigify_like}
