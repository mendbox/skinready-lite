# SPDX-License-Identifier: GPL-3.0-or-later
"""Sidebar panels (3D View > N > SkinReady Lite). Every action is a button: no hotkey, wheel or right
button is needed. Uses bpy."""
import textwrap
import time

from bpy.types import Panel

from . import feedback, upsell
from . import const, ops_skin, util

OP = const.OPERATOR + "."
ICONS = {"ERROR": "CANCEL", "WARNING": "ERROR", "WARN": "ERROR", "INFO": "INFO"}


def _column(layout):
    col = layout.column()
    col.use_property_split = True
    col.use_property_decorate = False
    return col


def wrapped(layout, context, text, icon="NONE"):
    """A label that wraps to the width of the sidebar (Blender labels do not wrap)."""
    region = context.region
    scale = context.preferences.system.ui_scale or 1.0
    chars = max(24, int(((region.width if region else 300) / scale - 60) / 6.2))
    col = layout.column(align=True)
    col.scale_y = 0.85
    for i, part in enumerate(textwrap.wrap(text, chars) or [""]):
        col.label(text=part, icon=icon if i == 0 else ("BLANK1" if icon != "NONE" else "NONE"))
    return col


class _SkinreadyLitePanel:
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = const.TAB


class SKINREADY_LITE_PT_main(_SkinreadyLitePanel, Panel):
    bl_label = "%s v%s" % (const.ADDON_NAME, const.VERSION)
    bl_idname = const.CLASS_PREFIX + "_PT_main"

    @feedback.below
    def draw(self, context):
        layout = self.layout
        s = util.settings(context)
        meshes = [o for o in context.selected_objects if o.type == 'MESH']
        arm = util.find_armature(context, meshes)

        col = _column(layout)
        col.prop(s, "armature")
        if s.armature is None:
            if arm is not None:
                col.label(text="Using: %s" % arm.name, icon="ARMATURE_DATA")
            else:
                col.label(text="Pick or select an armature", icon="INFO")
        if context.mode != 'OBJECT':
            layout.label(text="Auto Skin works in Object Mode", icon="INFO")
        elif not meshes:
            layout.label(text="Select the character meshes", icon="INFO")
        else:
            verts = sum(len(o.data.vertices) for o in meshes)
            if verts > const.LITE_MAX_VERTS:
                wrapped(layout, context, "{:,} vertices: over the Lite limit of {:,}".format(verts, const.LITE_MAX_VERTS),
                        "ERROR")
            else:
                layout.label(text="{:,} mesh{}, {:,} of {:,} vertices".format(
                    len(meshes), "" if len(meshes) == 1 else "es", verts, const.LITE_MAX_VERTS), icon="MESH_DATA")
            if len(meshes) > 1:
                col = _column(layout)
                col.prop(s, "body")
                body = util.body_of(context, meshes)
                if s.body is None or s.body not in meshes:
                    col.label(text="Using: %s" % body.name, icon="OUTLINER_OB_MESH")

        run = ops_skin.RUN
        if run["active"]:
            box = layout.box()
            box.progress(factor=min(max(run["frac"], 0.0), 1.0),
                         text="%s, %d s" % (run["label"], time.perf_counter() - run["t0"]))
            box.label(text="Press Esc to cancel", icon="CANCEL")
        else:
            row = layout.row()
            row.scale_y = 1.6
            row.operator(OP + "auto_skin", icon="MOD_ARMATURE")
        box = layout.box()
        wrapped(box, context, const.LITE_LINE, "INFO")
        upsell.draw_locked(layout, "Locked", "LOCKED",
                           ("No Vertex Limit", "Presets", "Test Pose", "Weight Cleanup", "Engine Check"))
        upsell.draw_full(layout)


class SKINREADY_LITE_PT_report(_SkinreadyLitePanel, Panel):
    bl_label = "Report"
    bl_idname = const.CLASS_PREFIX + "_PT_report"
    bl_parent_id = const.CLASS_PREFIX + "_PT_main"
    bl_order = 1

    def draw(self, context):
        layout = self.layout
        rep = util.last_report(context)
        if rep is None:
            layout.label(text="Nothing yet. Run Auto Skin", icon="INFO")
            return
        box = layout.box()
        wrapped(box, context, rep.get("summary", ""), "CHECKMARK" if rep.get("ok", True) else "CANCEL")
        for item in rep.get("lines", []):
            if item.get("level") == "ERROR" and item.get("text") == rep.get("summary"):
                continue
            wrapped(box, context, item.get("text", ""), ICONS.get(item.get("level"), "INFO"))
        layout.operator(OP + "report_copy", icon="COPYDOWN")


classes = (SKINREADY_LITE_PT_main, SKINREADY_LITE_PT_report)
classes = upsell.classes + classes

