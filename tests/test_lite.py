"""Headless test of SkinReady Lite, through its real operator and its real solver.

  blender -b --python tests/test_lite.py           (tests/run_all_versions.sh runs it on 4.2, 4.5, 5.3)

The installed extension is tested (bl_ext.user_default.skinready_lite). When the paid SkinReady is installed in the
same user folder, the coexistence checks run too (both add-ons on at once).
SMOKE=1 in the environment: the package is taken from the source folder (no install) and the slow cases are skipped.
Prints one CHECK line per check and a final line `CASE lite <blender> PASS|FAIL n/m`.
"""
import importlib
import json
import os
import sys
import traceback
import types

import bpy
import numpy as np
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fixtures  # noqa: E402

LITE_ID = "skinready_lite"
SMOKE = bool(os.environ.get("SMOKE"))
MOD = LITE_ID if SMOKE else "bl_ext.user_default." + LITE_ID
PAID = "bl_ext.user_default.skinready"
FULL_URL = "https://mendbox.gumroad.com/l/skinready"
LIMIT = 15000
VERSION = "%d.%d.%d" % bpy.app.version
PAID_OPS = ("test_pose", "smooth", "limit", "clean_tiny", "normalize", "fill_unweighted", "select_problems",
            "cloth_blend", "engine_check", "engine_fix")
results = []


def check(name, ok, note=""):
    results.append(bool(ok))
    print("CHECK %02d %-70s %s %s" % (len(results), name, "OK" if ok else "FAIL", note), flush=True)


def finish():
    print("CASE lite %s %s %d/%d" % (VERSION, "PASS" if all(results) else "FAIL", sum(results), len(results)), flush=True)
    sys.stdout.flush()
    os._exit(0 if all(results) else 1)


def sub(name):
    return sys.modules[MOD + "." + name]


def enable(module):
    if SMOKE:
        sys.path.insert(0, os.path.dirname(HERE))
        importlib.import_module(module).register()
    else:
        bpy.ops.preferences.addon_enable(module=module)


def reset():
    if bpy.context.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    for block in (bpy.data.meshes, bpy.data.armatures):
        for item in list(block):
            block.remove(item)
    s = bpy.context.scene.skinready_lite
    s.property_unset("armature")
    s.property_unset("body")
    bpy.context.scene.skinready_lite_report = ""


def make_mesh(m):
    me = bpy.data.meshes.new(m["name"])
    me.from_pydata(np.asarray(m["verts"]).tolist(), [], np.asarray(m["tris"]).tolist())
    me.update()
    ob = bpy.data.objects.new(m["name"], me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def make_grid(name, nx, ny, z=3.0):
    """A flat sheet of exactly nx * ny vertices (padding for the limit cases; never solved)."""
    verts = [(0.01 * i, 0.01 * j, z) for j in range(ny) for i in range(nx)]
    faces = [(j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i)
             for j in range(ny - 1) for i in range(nx - 1)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def make_armature(name, bones):
    data = bpy.data.armatures.new(name)
    arm = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode='EDIT')
    for n, head, tail, _parent, _deform in bones:
        eb = data.edit_bones.new(n)
        eb.head, eb.tail = Vector(head), Vector(tail)
        if (eb.tail - eb.head).length < 1e-4:
            eb.tail = eb.head + Vector((0, 0, 0.01))
    for n, _head, _tail, parent, _deform in bones:
        if parent:
            data.edit_bones[n].parent = data.edit_bones[parent]
    bpy.ops.object.mode_set(mode='OBJECT')
    for n, _head, _tail, _parent, deform in bones:
        data.bones[n].use_deform = bool(deform)
    return arm


def select(objs, active=None):
    bpy.context.view_layer.update()
    for o in bpy.context.view_layer.objects:
        if o is not None:
            o.select_set(False)
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = active or (objs[0] if objs else None)


def build(fx):
    reset()
    objs = [make_mesh(m) for m in fx["meshes"]]
    arm = make_armature("Rig", fx["bones"])
    select(objs)
    bpy.context.scene.skinready_lite.armature = arm
    if hasattr(bpy.context.scene, "skinready"):          # the paid add-on, when on: its own Armature field
        bpy.context.scene.skinready.armature = arm
    bpy.context.view_layer.update()
    return objs, arm


def run(op, *args, **kw):
    """(result set, error text). An operator that reports an error raises RuntimeError in Python."""
    try:
        return op(*args, **kw), ""
    except RuntimeError as err:
        return {'CANCELLED'}, str(err)


def weights_of(obj, arm):
    names = [b.name for b in arm.data.bones if b.use_deform]
    return sub("io_groups").read_weights(obj, names)


def bare(objs):
    return all(len(o.vertex_groups) == 0 and o.parent is None and len(o.modifiers) == 0 for o in objs)


def last_report():
    text = bpy.context.scene.skinready_lite_report
    return json.loads(text) if text else None


class FakeLayout:
    """Records what a panel draws. Every layout call returns a layout; operator() returns a property holder."""

    def __init__(self, log=None):
        self.log = [] if log is None else log

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)

        def call(*args, **kw):
            self.log.append((name, args, kw))
            if name == "operator":
                holder = types.SimpleNamespace(idname=args[0] if args else kw.get("operator", ""))
                self.log.append(("op_holder", holder, {}))
                return holder
            return FakeLayout(self.log)
        return call

    def __setattr__(self, name, value):
        object.__setattr__(self, name, value)

    def texts(self):
        return " | ".join(str(kw.get("text", "")) for name, _a, kw in self.log if name in ("label", "operator", "progress"))

    def operators(self):
        return [a for name, a, _kw in self.log if name == "op_holder"]


def draw(panel_cls):
    lay = FakeLayout()
    panel_cls.draw(types.SimpleNamespace(layout=lay), bpy.context)
    return lay


def main():
    enable(MOD)
    const, ops_skin, bind, props, ui, solver = (sub(n) for n in ("const", "ops_skin", "bind", "props", "ui", "solver"))
    pkg_dir = os.path.dirname(const.__file__)
    scene = bpy.context.scene

    # ------------------------------------------------------------------------------------------ what Lite is
    check("id, name and version", const.ADDON_ID == LITE_ID and const.ADDON_NAME == "SkinReady Lite"
          and const.STORE_NAME == "SkinReady Lite - Auto Skinning for Blender" and const.VERSION == "1.0.5",
          "%s %s %s" % (const.ADDON_ID, const.STORE_NAME, const.VERSION))
    check("operators: Auto Skin and Copy Report", hasattr(bpy.types, "SKINREADY_LITE_OT_auto_skin")
          and hasattr(bpy.types, "SKINREADY_LITE_OT_report_copy"))
    lite_ops = sorted(n for n in dir(bpy.types) if n.startswith("SKINREADY_LITE_OT_"))
    check("no paid operator", lite_ops == ["SKINREADY_LITE_OT_auto_skin", "SKINREADY_LITE_OT_report_copy"]
          and not any(hasattr(bpy.types, "SKINREADY_LITE_OT_" + n) for n in PAID_OPS), str(lite_ops))
    fields = sorted(p.identifier for p in scene.skinready_lite.bl_rna.properties if p.identifier not in ("rna_type", "name"))
    check("settings: Armature and Body only", fields == ["armature", "body"], str(fields))
    check("no Engine Check and Test Pose records", not hasattr(bpy.types.Scene, "skinready_lite_issues")
          and not hasattr(bpy.types.Object, "skinready_lite_pose") and hasattr(bpy.types.Scene, "skinready_lite_report")
          and hasattr(bpy.types.Object, "skinready_lite_meta"))
    files = sorted(os.listdir(pkg_dir))
    check("no paid module in the package", not any(f in files for f in (
        "cloth.py", "enginecheck.py", "rigdetect.py", "ops_cleanup.py", "ops_engine.py", "ops_pose.py")), str(files))
    cleanup_names = [n for n in dir(sub("cleanup")) if not n.startswith("_") and n != "np"]
    check("cleanup module holds the rounding only", cleanup_names == ["quantize"], str(cleanup_names))
    check("solver: the Balanced preset only", list(solver.PRESETS) == ["BALANCED"], str(list(solver.PRESETS)))
    panels = sorted(n for n in dir(bpy.types) if n.startswith("SKINREADY_LITE_PT_"))
    check("panels: main and Report, tab SkinReady Lite", panels == ["SKINREADY_LITE_PT_main", "SKINREADY_LITE_PT_report"]
          and bpy.types.SKINREADY_LITE_PT_main.bl_category == "SkinReady Lite", str(panels))
    want = {"falloff": 0.5, "smooth_iter": 2, "min_weight": 0.01, "influence_limit": "4", "resolution_mode": "AUTO",
            "resolution": 160, "gap_close": 1, "limb_isolation": False, "layer_snap": True, "snap_distance": 2.0,
            "rigid_parts": True, "chain_links": True, "deform_only": True}
    check("solver settings are the full version's defaults", scene.skinready_lite.solver_settings() == want)
    check("limit constant and link", const.LITE_MAX_VERTS == LIMIT and const.FULL_URL == FULL_URL)

    # ------------------------------------------------------------------------------------------ Auto Skin, small
    objs, arm = build(fixtures.capsule_chain())
    lay = draw(ui.SKINREADY_LITE_PT_main)
    check("panel: vertex count of the limit, full-version button", "1,298 of 15,000 vertices" in lay.texts()
          and "Full version: 50% off" in lay.texts() and not any(getattr(h, "url", "") == FULL_URL for h in lay.operators())
          and any(h.idname == "skinready_lite.auto_skin" for h in lay.operators()), lay.texts())
    check("panel: no setting but Armature", [a[1] for n, a, _k in lay.log if n == "prop"] == ["armature"]
          and "Pick or select" not in lay.texts(),
          str([a[1] for n, a, _k in lay.log if n == "prop"]))
    lay = draw(ui.SKINREADY_LITE_PT_report)
    check("report panel before a run", "Nothing yet" in lay.texts(), lay.texts())
    res, err = run(bpy.ops.skinready_lite.auto_skin)
    w = weights_of(objs[0], arm)
    total = w.sum(1)
    rep = last_report()
    check("Auto Skin on a 3-bone capsule: finished", res == {'FINISHED'} and rep is not None and rep["ok"], err)
    check("every vertex weighted, totals 1, at most 4 bones", bool((total > 0.999).all() and (total < 1.001).all()
          and int((w > 0).sum(1).max()) <= 4), "min %.4f max %.4f" % (total.min(), total.max()))
    check("armature modifier and parent set", any(m.type == 'ARMATURE' and m.object == arm for m in objs[0].modifiers)
          and objs[0].parent == arm)
    meta = json.loads(objs[0].skinready_lite_meta or "{}")
    check("meta record: Lite version, limit 4", meta.get("version") == "1.0.5" and str(meta.get("influence_limit")) == "4"
          and meta.get("settings", {}).get("falloff") == 0.5, str(meta)[:120])
    check("summary names vertices and bones", "Weighted 1,298 vertices" in rep["summary"], rep["summary"])
    lay = draw(ui.SKINREADY_LITE_PT_report)
    check("report panel after a run", "Weighted 1,298" in lay.texts()
          and any(h.idname == "skinready_lite.report_copy" for h in lay.operators()), lay.texts())
    run(bpy.ops.skinready_lite.report_copy)
    check("Copy Report text", ops_skin.LAST.get("text", "").startswith("SkinReady Lite 1.0.5"), ops_skin.LAST.get("text", "")[:60])
    w_exec = w.copy()

    # the worker-thread path of the panel, driven by hand
    objs, arm = build(fixtures.capsule_chain())
    job = ops_skin.Job()
    text = job.begin(bpy.context)
    job.start()
    steps = 0
    while not job.step():
        steps += 1
    level, msg = job.finish(bpy.context)
    w = weights_of(objs[0], arm)
    check("worker thread in slices: same weights as the direct run", text is None and level in ("INFO", "WARNING")
          and w.shape == w_exec.shape and float(np.abs(w - w_exec).max()) < 1e-6, "%s %s steps %d" % (level, msg, steps))
    objs, arm = build(fixtures.capsule_chain())
    job = ops_skin.Job()
    job.begin(bpy.context)
    job.start()
    job.stop()
    level, msg = job.finish(bpy.context)
    check("cancelled solve writes nothing", level == 'CANCELLED' and bare(objs), "%s %s" % (level, msg))

    # ------------------------------------------------------------------------------------------ the limit
    fx = fixtures.mixamo_like()
    n_body = len(fx["meshes"][0]["verts"])
    objs, arm = build(fx)
    pad = make_grid("pad", 8, (LIMIT - n_body) // 8)
    exact = n_body + len(pad.data.vertices)
    select(objs + [pad])
    scene.skinready_lite.body = objs[0]
    text = ops_skin.Job().begin(bpy.context)
    check("exactly 15,000 vertices in two meshes: accepted", exact == LIMIT and text is None, "%d %s" % (exact, text))
    bpy.data.objects.remove(pad, do_unlink=True)
    pad = make_grid("pad", 73, 113)                             # 8,249 vertices: 6,752 + 8,249 = 15,001
    over = n_body + len(pad.data.vertices)
    select(objs + [pad])
    text = ops_skin.Job().begin(bpy.context)
    check("one vertex over the limit (sum of the selection): refused", over == LIMIT + 1 and bool(text) and "15,000" in text
          and "see the panel" in text and "{:,}".format(over) in text, "%d %s" % (over, text))
    res, err = run(bpy.ops.skinready_lite.auto_skin)
    rep = last_report()
    check("operator over the limit: cancelled, message with the link, nothing changed", res == {'CANCELLED'}
          and "15,000" in err and "see the panel" in err and bare(objs + [pad]) and rep is not None and not rep["ok"], err)
    lay = draw(ui.SKINREADY_LITE_PT_main)
    check("panel over the limit says so", "over the Lite limit" in lay.texts().replace(" | ", " ")
          or "over the Lite" in lay.texts(), lay.texts())
    lay = draw(ui.SKINREADY_LITE_PT_report)
    check("report panel shows the limit message", "15,000" in lay.texts().replace(" | ", " "), lay.texts())
    try:
        bind.auto_skin(objs + [pad], arm, scene.skinready_lite.solver_settings())
        raised = ""
    except ValueError as e:
        raised = str(e)
    check("script path (bind.auto_skin) over the limit: ValueError, nothing changed", "15,000" in raised
          and bare(objs + [pad]), raised)

    if not SMOKE:
        # -------------------------------------------------------------------------------------- a game character
        objs, arm = build(fixtures.mixamo_like())
        res, err = run(bpy.ops.skinready_lite.auto_skin)
        w = weights_of(objs[0], arm)
        total = w.sum(1)
        check("65-bone humanoid, 6,752 vertices: skinned, all weighted, at most 4 bones", res == {'FINISHED'}
              and bool((total > 0.999).all() and (total < 1.001).all()) and int((w > 0).sum(1).max()) <= 4, err)
        fx = fixtures.layers()
        objs, arm = build(fx)
        scene.skinready_lite.body = objs[0]
        res, err = run(bpy.ops.skinready_lite.auto_skin)
        check("body with two clothing layers: every mesh skinned", res == {'FINISHED'}
              and all(float(weights_of(o, arm).sum(1).min()) > 0.999 for o in objs), err)
        objs, arm = build(fixtures.humanoid_sized(16000))
        res, err = run(bpy.ops.skinready_lite.auto_skin)
        check("16,324-vertex humanoid: refused, untouched", res == {'CANCELLED'} and "16,324" in err and bare(objs), err)

        # -------------------------------------------------------------------------------------- coexistence
        paid_installed = os.path.isdir(os.path.join(bpy.utils.user_resource("EXTENSIONS"), "user_default", "skinready"))
        if paid_installed:
            bpy.ops.preferences.addon_enable(module=PAID)
            check("both on: each has its own settings, operators and tab", hasattr(scene, "skinready")
                  and hasattr(scene.skinready, "preset") and not hasattr(scene.skinready_lite, "preset")
                  and hasattr(bpy.types, "SKINREADY_OT_auto_skin") and hasattr(bpy.types, "SKINREADY_LITE_OT_auto_skin")
                  and bpy.types.SKINREADY_PT_main.bl_category == "SkinReady"
                  and bpy.types.SKINREADY_LITE_PT_main.bl_category == "SkinReady Lite")
            objs, arm = build(fixtures.humanoid_sized(16000))
            scene.skinready_report = ""
            res, err = run(bpy.ops.skinready_lite.auto_skin)
            check("both on: Lite still refuses 16,324 vertices", res == {'CANCELLED'} and bare(objs)
                  and scene.skinready_report == "", err)
            res, err = run(bpy.ops.skinready.auto_skin)
            check("both on: the paid add-on skins the same mesh", res == {'FINISHED'}
                  and float(weights_of(objs[0], arm).sum(1).min()) > 0.999 and bool(objs[0].skinready_meta)
                  and not objs[0].skinready_lite_meta, err)
            objs, arm = build(fixtures.capsule_chain())
            lite_report = scene.skinready_lite_report
            res, err = run(bpy.ops.skinready_lite.auto_skin)
            check("both on: Lite works, its report separate from the paid one", res == {'FINISHED'}
                  and scene.skinready_lite_report != lite_report and "16,324" in scene.skinready_report, err)
            bpy.ops.preferences.addon_disable(module=MOD)
            check("Lite switched off: the paid add-on untouched", not hasattr(bpy.types.Scene, "skinready_lite")
                  and hasattr(bpy.types.Scene, "skinready") and hasattr(bpy.types, "SKINREADY_OT_auto_skin")
                  and hasattr(bpy.types, "SKINREADY_PT_cleanup"))
            bpy.ops.preferences.addon_enable(module=MOD)
        else:
            print("NOTE paid SkinReady not installed: coexistence checks skipped", flush=True)

    # ------------------------------------------------------------------------------------------ off and on again
    if SMOKE:
        sys.modules[MOD].unregister()
    else:
        bpy.ops.preferences.addon_disable(module=MOD)
    check("unregister removes classes and properties", not hasattr(bpy.types, "SKINREADY_LITE_OT_auto_skin")
          and not hasattr(bpy.types.Scene, "skinready_lite") and not hasattr(bpy.types.Scene, "skinready_lite_report")
          and not hasattr(bpy.types.Object, "skinready_lite_meta"))
    if SMOKE:
        sys.modules[MOD].register()
    else:
        bpy.ops.preferences.addon_enable(module=MOD)
    check("register again", hasattr(bpy.types, "SKINREADY_LITE_OT_auto_skin") and hasattr(bpy.types.Scene, "skinready_lite"))


try:
    main()
except Exception:
    traceback.print_exc()
    check("no exception in the test", False)
finish()
