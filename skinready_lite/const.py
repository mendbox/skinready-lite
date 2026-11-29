# SPDX-License-Identifier: GPL-3.0-or-later
"""Names in one place. Product name and id come from blender_manifest.toml."""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))


def _manifest():
    try:
        import tomllib
        with open(os.path.join(HERE, "blender_manifest.toml"), "rb") as fh:
            return tomllib.load(fh)
    except Exception:
        return {}


_M = _manifest()
ADDON_ID = _M.get("id", "skinready_lite")
STORE_NAME = _M.get("name", "SkinReady Lite - Auto Skinning for Blender")   # long keyword name; never shown in the UI
ADDON_NAME = "SkinReady Lite"                              # short name: sidebar tab, panel title, messages
VERSION = _M.get("version", "?")
_KEY = re.sub(r"[^a-z0-9_]", "_", ADDON_ID.lower())
TAB = ADDON_NAME
OPERATOR = _KEY                 # bpy.ops.skinready_lite.*
CLASS_PREFIX = _KEY.upper()     # SKINREADY_LITE_OT_*, SKINREADY_LITE_PT_*
SETTINGS = _KEY                 # bpy.types.Scene.skinready_lite
REPORT = _KEY + "_report"       # bpy.types.Scene.skinready_lite_report (JSON of the last run)
META = _KEY + "_meta"           # bpy.types.Object.skinready_lite_meta (JSON)

# Lite (set by tools/build_lite.py of the full version). Shown in the panel; ops_skin.Job.begin and bind.prepare have
# the same number written in.
LITE_MAX_VERTS = 15000
FULL_URL = "https://mendbox.gumroad.com/l/skinready"
LITE_LINE = ("Lite skins up to {:,} vertices per run with the Balanced settings. The full version has no limit "
             "(AI meshes, scans), presets, Test Pose, weight Cleanup and Engine Check.".format(LITE_MAX_VERTS))
LITE_OVER = ("The selection has {:,} vertices. SkinReady Lite skins up to 15,000 per run. "
             "The full version has no limit: mendbox.gumroad.com/l/skinready")
