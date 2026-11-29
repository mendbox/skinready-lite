# SPDX-License-Identifier: GPL-3.0-or-later
"""Settings (Scene.skinready_lite) and the stored report. Uses bpy.
Lite: Armature and Body only. The solver settings are the full version's defaults, written in below; the presets,
Influence Limit and the Advanced settings are in the full version."""
import bpy
from bpy.props import PointerProperty, StringProperty

from . import const


def _is_armature(_self, obj):
    return obj.type == 'ARMATURE'


def _is_mesh(_self, obj):
    return obj.type == 'MESH'


class SkinreadyLiteSettings(bpy.types.PropertyGroup):
    __annotations__ = {
        "armature": PointerProperty(
            name="Armature", type=bpy.types.Object, poll=_is_armature,
            description="The armature to skin to. Empty: the selected armature, or the one the mesh "
                        "already uses"),
        "body": PointerProperty(
            name="Body", type=bpy.types.Object, poll=_is_mesh,
            description="The body mesh. Clothing that lies close to it follows its weights. Empty: the "
                        "selected mesh with the most vertices"),
    }

    def solver_settings(self):
        """The settings dict for solver.solve(): Balanced, at most 4 bones per vertex."""
        return {"falloff": 0.5, "smooth_iter": 2, "min_weight": 0.01, "influence_limit": "4",
                "resolution_mode": "AUTO", "resolution": 160, "gap_close": 1, "limb_isolation": False,
                "layer_snap": True, "snap_distance": 2.0, "rigid_parts": True, "chain_links": True, "deform_only": True}


classes = (SkinreadyLiteSettings,)


def register_props():
    setattr(bpy.types.Scene, const.SETTINGS, PointerProperty(type=SkinreadyLiteSettings))
    setattr(bpy.types.Scene, const.REPORT, StringProperty(options={'HIDDEN'}))
    setattr(bpy.types.Object, const.META, StringProperty(options={'HIDDEN'}))


def unregister_props():
    for owner, key in ((bpy.types.Object, const.META), (bpy.types.Scene, const.REPORT),
                       (bpy.types.Scene, const.SETTINGS)):
        if hasattr(owner, key):
            delattr(owner, key)
