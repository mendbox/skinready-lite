# SPDX-License-Identifier: GPL-3.0-or-later
"""Auto Skin on Blender objects: read, solve, write groups, modifier and parenting (5.9).
Uses bpy. Three steps, so that the operator (ops_skin.py) can run the solve in a worker thread:
prepare() and write() touch Blender data and belong to the main thread, solve() is pure numpy."""
import json
import time

import numpy as np

from . import cleanup, const, io_groups, io_mesh, solver


def ensure_armature_modifier(obj, arm):
    """Armature modifier pointing at arm. A new one goes to the top of the stack, so that it deforms
    before Subdivision and the like. Returns (modifier or None, warning or None)."""
    for m in obj.modifiers:
        if m.type == 'ARMATURE':
            if m.object is None:
                m.object = arm
            if m.object != arm:
                return None, "Armature modifier points to another object: %s" % m.object.name
            return m, None
    m = obj.modifiers.new("Armature", 'ARMATURE')
    m.object = arm
    n = len(obj.modifiers)
    if n > 1:
        try:
            obj.modifiers.move(n - 1, 0)
        except Exception:
            pass
    return m, None


def parent_keep_transform(obj, arm):
    if obj.parent != arm:
        mw = obj.matrix_world.copy()
        obj.parent = arm
        obj.parent_type = 'OBJECT'
        obj.matrix_parent_inverse = arm.matrix_world.inverted()
        obj.matrix_world = mw


def prepare(objs, arm, settings=None, body=None):
    """Read everything the solve needs into plain arrays. Main thread.
    Lite: a selection over 15,000 vertices is refused (ValueError) before anything is read."""
    total = sum(len(o.data.vertices) for o in objs)
    if total > 15000:
        raise ValueError(const.LITE_OVER.format(total))
    t0 = time.perf_counter()
    meshes = [io_mesh.read_mesh(o) for o in objs]
    bones = io_mesh.read_bones(arm)
    bi = objs.index(body) if body is not None else int(np.argmax([len(m["verts"]) for m in meshes]))
    fn = io_mesh.closest_point_fn(meshes[bi]) if len(meshes) > 1 else None
    return {"meshes": meshes, "bones": bones, "body": bi, "closest_fn": fn,
            "settings": dict(settings or {}), "t_read": time.perf_counter() - t0}


def solve(job, progress=None):
    """The solve on the arrays of prepare(). No bpy: safe in a worker thread.
    Raises solver.Cancelled when progress() returns False, ValueError on input it cannot solve."""
    t0 = time.perf_counter()
    out, rep = solver.solve(job["meshes"], job["bones"], job["settings"], body=job["body"],
                            closest_fn=job["closest_fn"], progress=progress)
    job["t_solve"] = time.perf_counter() - t0
    return out, rep


def write(job, objs, arm, out, rep, batched=True):
    """Write groups, modifier, parenting and the meta record. Main thread, only after a full solve."""
    t0 = time.perf_counter()
    bones, cfg = job["bones"], job["settings"]
    cols = np.flatnonzero(bones["deform"]) if cfg.get("deform_only", True) \
        else np.arange(len(bones["names"]))
    meta = json.dumps({"version": const.VERSION, "solver": rep.get("field", ""), "h": rep["h"],
                       "influence_limit": rep.get("influence_limit", ""), "time": int(time.time()),
                       "settings": {k: v for k, v in cfg.items() if isinstance(v, (bool, int, float, str))}})
    for o, w in zip(objs, out):
        io_groups.write_weights(o, bones["names"], cleanup.quantize(w), cols, batched=batched)
        _, warn = ensure_armature_modifier(o, arm)
        if warn:
            rep["warnings"].append({"id": "ARMATURE_MODIFIER", "object": o.name, "text": warn})
        parent_keep_transform(o, arm)
        try:
            setattr(o, const.META, meta)          # the registered property (add-on enabled)
        except Exception:
            try:
                o[const.META] = meta              # scripts that use the package without registering it
            except Exception:
                pass
        o.data.update()
    rep["timings"]["read"] = job.get("t_read", 0.0)
    rep["timings"]["write"] = time.perf_counter() - t0
    rep["timings"]["total"] = job.get("t_read", 0.0) + job.get("t_solve", 0.0) + rep["timings"]["write"]
    return rep


def auto_skin(objs, arm, settings=None, body=None, progress=None, batched=True):
    """Solve and write. Mesh data changes only after the full solve succeeded.
    Returns the report dict (timings include read and write)."""
    job = prepare(objs, arm, settings, body)
    out, rep = solve(job, progress)
    return write(job, objs, arm, out, rep, batched=batched)
