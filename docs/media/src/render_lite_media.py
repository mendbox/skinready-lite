# SPDX-License-Identifier: GPL-3.0-or-later
"""SkinReady Lite media: "Dancer girl" by vaess (CC-BY-4.0, Sketchfab, https://skfb.ly/6Rs7C), shipped weights removed,
skinned by SkinReady Lite (bind.auto_skin default settings), its Mixamo dance action then played driven by OUR weights.
The raw action is never shipped, only rendered frames.
  blender -b --factory-startup --python docs/media/src/render_lite_media.py -- <out dir> survey|final|hero [start end step]
Media: "final 72 192 1" then "hero 84 84 1" into the same out dir"""
import math
import re
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, REPO)
from skinready_lite import bind, io_groups  # noqa: E402

MODEL = os.path.join(os.path.dirname(REPO), "skinready", "corpus-extra", "dancer_girl", "dancer_girl.glb")
args = sys.argv[sys.argv.index("--") + 1:]
OUT, MODE = args[0], args[1]
F0, F1, STEP = (int(x) for x in args[2:5]) if len(args) >= 5 else (0, 383, 8)
os.makedirs(OUT, exist_ok=True)
RES = {"final": (720, 900), "hero": (1800, 2250)}.get(MODE, (360, 450))
PAL = np.array([[0.95, 0.35, 0.25], [0.25, 0.6, 0.95], [0.98, 0.75, 0.2], [0.35, 0.85, 0.45], [0.75, 0.4, 0.9],
                [0.2, 0.85, 0.85], [0.95, 0.5, 0.75], [0.6, 0.75, 0.25], [0.95, 0.6, 0.3], [0.45, 0.45, 0.95]])

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=MODEL)
sc = bpy.context.scene
sc.render.fps = 24
for o in list(sc.objects):
    if o.type == 'MESH' and o.name.startswith('Icosphere'):
        bpy.data.objects.remove(o)
arm = next(o for o in sc.objects if o.type == 'ARMATURE')
objs = [o for o in sc.objects if o.type == 'MESH']

# The glb import leaves junk leaf joints (HeadTop_End, finger tips, Thumb1 at the world origin, leaf bones 100+ long):
# tidy the rig itself, keeping every bone's orientation so the shipped dance still drives it correctly.
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode='EDIT')
EB = arm.data.edit_bones
for eb in list(EB):
    n = eb.name
    if n == "_rootJoint" or "HeadTop_End" in n or re.search(r"4_\d+$", n):
        eb.use_deform = False
for eb in list(EB):
    n = eb.name
    if "Thumb1" in n:
        t2 = next(c for c in eb.children if "Thumb2" in c.name)
        hand = eb.parent
        eb.head = hand.head + (t2.head - hand.head) * 0.35
        eb.tail = t2.head
    elif "Head_05" in n:
        eb.length = 23.0
for eb in list(EB):
    n = eb.name
    if re.search(r"(Thumb3|Index3|Middle3|Ring3|Pinky3)_", n) and eb.length > 12:
        eb.length = max(1.5, eb.parent.length * 0.9)
bpy.ops.object.mode_set(mode='OBJECT')
action = arm.animation_data.action
arm.animation_data.action = None
for pb in arm.pose.bones:
    pb.location = (0, 0, 0); pb.rotation_quaternion = (1, 0, 0, 0); pb.rotation_euler = (0, 0, 0); pb.scale = (1, 1, 1)
for o in objs:                                    # remove the shipped weights: Lite makes new ones
    for m in list(o.modifiers):
        if m.type == 'ARMATURE':
            o.modifiers.remove(m)
    o.vertex_groups.clear()
    if o.parent is not None:
        mw = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mw
bpy.context.view_layer.update()
print("NUM vertices", sum(len(o.data.vertices) for o in objs), "bones", len(arm.data.bones))
rep = bind.auto_skin(objs, arm, None)
print("NUM report", rep.get("summary"), [w.get("id") if isinstance(w, dict) else w for w in rep.get("warnings", [])],
      "time", rep["timings"]["total"])
names = [b.name for b in arm.data.bones if b.use_deform]
unw = 0
for o in objs:
    w = io_groups.read_weights(o, names)
    unw += int((w.sum(1) < 0.999).sum())
print("NUM unweighted", unw)
arm.animation_data.action = action
# the broken thumb root joint cannot take the dance's thumb curves: the thumbs ride rigidly with the hands
for layer in action.layers:
    for strip in layer.strips:
        for bag in strip.channelbags:
            for fc in [f for f in bag.fcurves if "HandThumb" in f.data_path]:
                bag.fcurves.remove(fc)

# EEVEE, soft key + fill + rim, transparent film (navy gradient is composited by make_lite_media.py)
sc.render.engine = 'BLENDER_EEVEE'
sc.render.film_transparent = True
sc.render.resolution_x, sc.render.resolution_y = RES
sc.view_settings.view_transform = 'Standard'
sc.eevee.taa_render_samples = 32 if MODE in ("final", "hero") else 8
w = bpy.data.worlds.new("W"); sc.world = w; w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.55, 0.65, 0.8, 1)
w.node_tree.nodes["Background"].inputs[1].default_value = 1.4


def light(kind, loc, energy, size, col=(1, 1, 1)):
    d = bpy.data.lights.new(kind, kind)
    d.energy = energy; d.color = col
    if kind == 'AREA':
        d.size = size
    ob = bpy.data.objects.new(kind, d)
    sc.collection.objects.link(ob)
    ob.location = loc
    ob.rotation_euler = (Vector((0, 0, 90)) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()


light('AREA', (90, -220, 260), 180000, 160)
light('AREA', (-200, -120, 120), 70000, 200, (0.8, 0.9, 1))
light('AREA', (60, 200, 220), 80000, 160, (1, 0.85, 0.7))
sc.frame_start, sc.frame_end = 0, 383

frames = list(range(F0, F1 + 1, STEP))
# camera: fixed, framing the union of the character over the chosen frames
co = []
for fr in frames:
    sc.frame_set(fr)
    dg = bpy.context.evaluated_depsgraph_get()
    for o in objs:
        e = o.evaluated_get(dg)
        co.append(np.array([(o.matrix_world @ v.co)[:] for v in e.to_mesh().vertices]))
        e.to_mesh_clear()
co = np.concatenate(co)
lo, hi = Vector(co.min(0)), Vector(co.max(0))
print("NUM bbox", lo, hi)
h = hi.z - lo.z
c = (lo + hi) / 2
cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
sc.collection.objects.link(cam)
sc.camera = cam
cam.data.lens = 60
cam.data.clip_start, cam.data.clip_end = 1, 5000
az, el = math.radians(8), math.radians(4)
dist = max(h, (hi.x - lo.x) * 1.25) * 2.45
tgt = Vector((c.x, c.y, lo.z + h * 0.5))
cam.location = tgt + Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el))) * dist
cam.rotation_euler = (tgt - cam.location).to_track_quat('-Z', 'Y').to_euler()
arm.hide_render = True
for fr in frames:
    sc.frame_set(fr)
    sc.render.filepath = os.path.join(OUT, ("hero_%03d.png" if MODE == "hero" else "d_%03d.png") % fr)
    bpy.ops.render.render(write_still=True)
# weights-colour still at rest pose
if MODE == "final":
    arm.animation_data.action = None
    for pb in arm.pose.bones:
        pb.location = (0, 0, 0); pb.rotation_quaternion = (1, 0, 0, 0)
    bpy.context.view_layer.update()
    for o in objs:
        me = o.data
        wt = io_groups.read_weights(o, names)
        cc = np.clip(wt @ PAL[np.arange(len(names)) % len(PAL)], 0, 1)
        a = me.color_attributes.new("SRW", 'FLOAT_COLOR', 'POINT')
        a.data.foreach_set("color", np.concatenate([cc, np.ones((len(cc), 1))], 1).astype(np.float32).ravel())
        me.color_attributes.active_color = a
    sc.render.engine = 'BLENDER_WORKBENCH'
    sc.display.shading.light = 'STUDIO'; sc.display.shading.color_type = 'VERTEX'
    sc.display.render_aa = '16'
    sc.render.filepath = os.path.join(OUT, "w_00.png")
    bpy.ops.render.render(write_still=True)
print("DONE")
