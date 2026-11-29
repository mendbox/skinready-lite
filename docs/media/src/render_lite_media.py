# SPDX-License-Identifier: GPL-3.0-or-later
"""Genuine frames for the SkinReady Lite media: "Peter a stylized character" by nitul656 (CC-BY-4.0, Sketchfab,
10,729 vertices, its own Mixamo-style rig, its weights removed), skinned by SkinReady Lite (bind.auto_skin, the add-on's own Balanced settings), then a natural wave.
  blender -b --factory-startup --python docs/media/src/render_lite_media.py -- <out dir> [test]"""
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, REPO)
import skinready_lite  # noqa: E402
from skinready_lite import bind, io_groups  # noqa: E402

MODEL = os.path.join(os.path.dirname(REPO), "skinready", "corpus-extra", "sf_peter", "model.glb")
OUT = sys.argv[sys.argv.index("--") + 1]
TEST = "test" in sys.argv
os.makedirs(OUT, exist_ok=True)
RES = (720, 900)
PAL = np.array([[0.95, 0.35, 0.25], [0.25, 0.6, 0.95], [0.98, 0.75, 0.2], [0.35, 0.85, 0.45], [0.75, 0.4, 0.9],
                [0.2, 0.85, 0.85], [0.95, 0.5, 0.75], [0.6, 0.75, 0.25], [0.95, 0.6, 0.3], [0.45, 0.45, 0.95]])

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=MODEL)
sc = bpy.context.scene
for o in list(sc.objects):                        # stray helper sphere, not part of the character
    if o.type == 'MESH' and o.name.startswith('Icosphere'):
        bpy.data.objects.remove(o)
arm = next(o for o in sc.objects if o.type == 'ARMATURE')
objs = [o for o in sc.objects if o.type == 'MESH']
for pb in arm.pose.bones:
    pb.matrix_basis = Matrix.Identity(4)
if arm.animation_data:
    arm.animation_data.action = None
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
print("NUM bones", names)
unw = 0
for o in objs:
    w = io_groups.read_weights(o, names)
    unw += int((w.sum(1) < 0.999).sum())
print("NUM unweighted", unw)


def world_dir(name):
    pb = arm.pose.bones[name]
    m = arm.matrix_world @ pb.matrix
    return m.translation.copy(), (m.to_3x3() @ Vector((0, 1, 0))).normalized()


def rotate_world(name, q):
    pb = arm.pose.bones[name]
    m = arm.matrix_world @ pb.matrix
    head = m.translation.copy()
    r = q.to_matrix().to_4x4()
    pb.matrix = arm.matrix_world.inverted() @ (Matrix.Translation(head) @ r @ Matrix.Translation(-head) @ m)
    bpy.context.view_layer.update()


def find(*keys):
    for b in arm.data.bones:
        n = b.name.lower()
        if all(k in n for k in keys):
            return b.name
    raise KeyError(keys)


# the character's left arm (+X), the side nearer the camera
UP, LO, HAND = find("leftarm"), find("leftforearm"), find("lefthand_")
print("NUM arm bones", UP, LO, HAND)
UP_T = Vector((0.93, -0.30, 0.10)).normalized()      # out to the side, a little forward, just above shoulder height
LO_T = Vector((0.12, -0.18, 1.0)).normalized()       # forearm up: elbow ~80 degrees
UP_R, LO_R = find("rightarm"), find("rightforearm")
DOWN_R = Vector((-0.22, 0.02, -1.0)).normalized()
DOWN_L = Vector((0.22, 0.02, -1.0)).normalized()
print("NUM elbow angle", round(math.degrees(UP_T.angle(LO_T)), 1))


def wave_pose(t, swing):
    """t 0..1 blend from rest to the wave; swing in degrees: forearm side-to-side about the forward axis at the elbow"""
    for pb in arm.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()
    for b, tg in ((UP_R, DOWN_R), (LO_R, DOWN_R)):          # the other arm relaxed at the side
        _h, d = world_dir(b)
        rotate_world(b, d.rotation_difference(tg))
    for b, tg in ((UP, DOWN_L), (LO, DOWN_L)):              # the waving arm starts at the side too
        _h, d = world_dir(b)
        rotate_world(b, d.rotation_difference(tg))
    _h, d = world_dir(UP)
    q = d.rotation_difference(UP_T)
    rotate_world(UP, Quaternion().slerp(q, t))
    _h, d = world_dir(LO)
    q = d.rotation_difference(LO_T)
    rotate_world(LO, Quaternion().slerp(q, t))
    if swing:
        rotate_world(LO, Quaternion(Vector((0, -1, 0)), math.radians(swing) * t))


def colours(on):
    for o in objs:
        me = o.data
        if on:
            w = io_groups.read_weights(o, names)
            c = np.clip(w @ PAL[np.arange(len(names)) % len(PAL)], 0, 1)
            a = me.color_attributes.get("SRW") or me.color_attributes.new("SRW", 'FLOAT_COLOR', 'POINT')
            a.data.foreach_set("color", np.concatenate([c, np.ones((len(c), 1))], 1).astype(np.float32).ravel())
            me.color_attributes.active_color = a
    sc.display.shading.color_type = 'VERTEX' if on else 'TEXTURE'


# render setup: Workbench, studio light, the model's own colours, navy background like the covers
sc.render.engine = 'BLENDER_WORKBENCH'
sh = sc.display.shading
sh.light = 'STUDIO'
sh.color_type = 'TEXTURE'
sh.show_cavity = True
sh.cavity_type = 'BOTH'
sh.show_shadows = True
sh.shadow_intensity = 0.35
sh.show_object_outline = False
sc.display.render_aa = '16'
sc.render.resolution_x, sc.render.resolution_y = RES
sc.render.film_transparent = True
sc.view_settings.view_transform = 'Standard'
co = np.concatenate([[(o.matrix_world @ v.co)[:] for v in o.data.vertices] for o in objs])
lo, hi = Vector(co.min(0)), Vector(co.max(0))
c = (lo + hi) / 2
h = hi.z - lo.z
cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
sc.collection.objects.link(cam)
sc.camera = cam
cam.data.lens = 70
az, el = math.radians(18), math.radians(6)
dist = h * 2.55
tgt = Vector((c.x + h * 0.06, c.y, lo.z + h * 0.55))
cam.location = tgt + Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el))) * dist
cam.rotation_euler = (tgt - cam.location).to_track_quat('-Z', 'Y').to_euler()
arm.hide_render = True


def shot(path):
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)


frames = []
if TEST:
    wave_pose(1.0, 0)
    shot(os.path.join(OUT, "test_wave.png"))
    wave_pose(1.0, 22)
    shot(os.path.join(OUT, "test_wave_r.png"))
    wave_pose(1.0, -22)
    shot(os.path.join(OUT, "test_wave_l.png"))
    colours(True)
    wave_pose(0.0, 0)
    shot(os.path.join(OUT, "test_weights.png"))
else:
    i = 0
    colours(True)
    wave_pose(0.0, 0)
    shot(os.path.join(OUT, "w_00.png"))                      # weights still (held in the GIF)
    colours(False)
    for k in range(12):                                     # raise
        t = k / 11
        wave_pose(t * t * (3 - 2 * t), 0)
        shot(os.path.join(OUT, "f_%03d.png" % i)); i += 1
    for k in range(32):                                     # two waves
        wave_pose(1.0, 22 * math.sin(2 * math.pi * k / 16))
        shot(os.path.join(OUT, "f_%03d.png" % i)); i += 1
    for k in range(10):                                     # lower
        t = 1 - k / 9
        wave_pose(t * t * (3 - 2 * t), 0)
        shot(os.path.join(OUT, "f_%03d.png" % i)); i += 1
    colours(False)
    wave_pose(1.0, 0)
    shot(os.path.join(OUT, "hero_wave.png"))
    sc.render.resolution_percentage = 250
    shot(os.path.join(OUT, "hero_wave_big.png"))
print("DONE")
