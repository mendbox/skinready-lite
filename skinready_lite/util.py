# SPDX-License-Identifier: GPL-3.0-or-later
"""What the operator and the panels share: which armature and meshes are meant,
the stored report. Uses bpy."""
from . import const, report


def settings(context):
    return getattr(context.scene, const.SETTINGS)


# ------------------------------------------------------------------------ armature and meshes
def armature_of(obj):
    """The armature a mesh is bound to: its Armature modifier, else its parent."""
    for m in obj.modifiers:
        if m.type == 'ARMATURE' and m.object is not None and m.object.type == 'ARMATURE':
            return m.object
    if obj.parent is not None and obj.parent.type == 'ARMATURE':
        return obj.parent
    return None


def target_meshes(context):
    """The meshes an operator works on: the ones in Edit Mode, else the selected ones (and the active
    one in Weight Paint mode)."""
    if context.mode == 'EDIT_MESH':
        return [o for o in context.objects_in_mode if o.type == 'MESH']
    objs = [o for o in context.selected_objects if o.type == 'MESH']
    act = context.active_object
    if context.mode == 'PAINT_WEIGHT' and act is not None and act.type == 'MESH' and act not in objs:
        objs.append(act)
    return objs


def find_armature(context, meshes=None):
    """The armature of the panel field; else a selected armature; else the one the meshes use."""
    arm = settings(context).armature
    if arm is not None and arm.type == 'ARMATURE' and arm.name in context.view_layer.objects:
        return arm
    for o in context.selected_objects:
        if o.type == 'ARMATURE':
            return o
    for o in (target_meshes(context) if meshes is None else meshes):
        arm = armature_of(o)
        if arm is not None:
            return arm
    act = context.active_object
    if act is not None and act.type == 'ARMATURE':
        return act
    return None


def body_of(context, meshes):
    """The body mesh: the panel field when it is among the meshes, else the one with most vertices."""
    body = settings(context).body
    if body is not None and body in meshes:
        return body
    return max(meshes, key=lambda o: len(o.data.vertices)) if meshes else None


def not_editable(obj):
    return obj.library is not None or obj.override_library is not None or obj.data.library is not None


# ------------------------------------------------------------------------------------ report
def store_report(context, rep):
    setattr(context.scene, const.REPORT, report.dumps(rep))
    return rep


_PARSED = {}


def cached_json(text, loader):
    """Parsed form of a stored JSON string; the panels ask for it on every redraw."""
    hit = _PARSED.get(loader)
    if hit is None or hit[0] != text:
        hit = (text, loader(text))
        _PARSED[loader] = hit
    return hit[1]


def last_report(context):
    return cached_json(getattr(context.scene, const.REPORT, ""), report.loads)


def redraw(context):
    wm = context.window_manager
    for win in wm.windows:
        for area in win.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()
