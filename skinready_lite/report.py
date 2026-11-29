# SPDX-License-Identifier: GPL-3.0-or-later
"""The report shown in the panel and copied for support mails. Pure: dicts in, dicts and text out.

Report: {"op": str, "ok": bool, "summary": str, "lines": [{"level": "INFO" | "WARNING" | "ERROR",
"id": str, "text": str}], "details": {...}}. Stored as JSON in Scene.skinready_lite_report."""
import json

from . import const

MAX_NAMES = 6


def names(items, limit=MAX_NAMES):
    items = [str(x) for x in items]
    return ", ".join(items[:limit]) + (" and %d more" % (len(items) - limit) if len(items) > limit else "")


def _plain(x):
    """Anything JSON cannot take (numpy numbers and arrays) as plain Python."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, (str, bool, int, float)) or x is None:
        return x
    for cast in (float, str):
        try:
            v = x.tolist() if hasattr(x, "tolist") else cast(x)
            return _plain(v) if isinstance(v, list) else v
        except Exception:
            continue
    return repr(x)


def line(level, cid, text):
    return {"level": level, "id": cid, "text": text}


def make(op, summary, lines=(), details=None, ok=True):
    return {"op": op, "ok": bool(ok), "summary": summary, "lines": list(lines), "details": _plain(details or {})}


def error(op, text, details=None):
    return make(op, text, [line("ERROR", "ERROR", text)], details, ok=False)


def solver_lines(rep):
    """Solver report -> lines for the panel, warnings first."""
    warn, info = [], []
    for w in rep.get("warnings", []):
        cid = w.get("id", "")
        if cid == "ARMATURE_OUTSIDE_MESH":
            warn.append(line("WARNING", cid, "The armature does not sit inside the mesh (%d bones are outside). "
                             "Weights follow the nearest bone. Fit the bones into the character and run "
                             "Auto Skin again for a better result" % int(w.get("bones_without_cells", 0))))
        elif cid == "TINY_BONES":
            warn.append(line("WARNING", cid, "Very short bones, their weights may be rough: " + names(w.get("bones", []))))
        elif cid == "RESOLUTION_LIMITED":
            warn.append(line("WARNING", cid, "Large model: the grid was made coarser to fit the memory. "
                             "Small parts may get rougher weights"))
        elif cid == "HARMONIC_NOT_CONVERGED":
            warn.append(line("WARNING", cid, "The solve stopped at its time limit. Weights may be a little rough"))
        elif cid == "ISOLATION_OFF_FLAT_HIERARCHY":
            warn.append(line("WARNING", cid, "Limb Isolation was skipped: the bones have no parents"))
        elif cid == "ARMATURE_MODIFIER":
            warn.append(line("WARNING", cid, "%s: %s. Not changed" % (w.get("object", ""), w.get("text", ""))))
        else:
            warn.append(line("WARNING", cid, str(w.get("text", cid))))
    gone = rep.get("bones_no_weight", [])
    outside = [g["bone"] for g in gone if g.get("reason") == "outside mesh"]
    unused = [g["bone"] for g in gone if g.get("reason") != "outside mesh"]
    if outside:
        warn.append(line("WARNING", "BONES_OUTSIDE", "Bones outside the mesh got no weights: " + names(outside)))
    if unused:
        info.append(line("INFO", "BONES_UNUSED", "Bones with no vertex of their own (end bones are normal here): "
                         + names(unused)))
    if rep.get("rigid"):
        info.append(line("INFO", "UNREACHABLE", "%d loose parts outside the body follow the nearest bone"
                         % len(rep["rigid"])))
    if rep.get("rigid_islands", 0):
        info.append(line("INFO", "RIGID", "%d loose parts move as one piece" % int(rep["rigid_islands"])))
    if rep.get("chain_links", 0):
        info.append(line("INFO", "CHAINS", "%d links in %d chains move as solid pieces that stay together"
                         % (int(rep["chain_links"]), int(rep.get("chains", 0)))))
    snapped = [o["mesh"] for o in rep.get("snap_objects", []) if o.get("snapped")]
    if snapped:
        info.append(line("INFO", "LAYER_SNAP", "Follows the body where it lies close to it: " + names(snapped)))
    return warn + info


def from_solver(rep, extra=()):
    """Auto Skin report. extra: lines the operator adds (scale, locked groups)."""
    lines = solver_lines(rep)
    lines = [x for x in extra if x["level"] != "INFO"] + lines + [x for x in extra if x["level"] == "INFO"]
    seconds = float(rep.get("timings", {}).get("total", 0.0))
    summary = "Weighted {:,} vertices, {:,} bones, {:.1f} s".format(
        int(rep.get("vertices", 0)), int(rep.get("bones", 0)), seconds)
    details = dict(rep)
    details["rigid"] = list(rep.get("rigid", []))[:50]         # a kitbash can have thousands
    return make("Auto Skin", summary, lines, details)


def warnings(report):
    return [x for x in report.get("lines", []) if x.get("level") in ("WARNING", "ERROR")]


def dumps(report):
    return json.dumps(_plain(report), separators=(",", ":"))


def loads(text):
    try:
        rep = json.loads(text) if text else None
    except ValueError:
        return None
    return rep if isinstance(rep, dict) and "summary" in rep else None


def to_text(report, blender=""):
    """The text of Copy Report."""
    out = ["%s %s%s" % (const.ADDON_NAME, const.VERSION, ", Blender " + blender if blender else ""),
           "%s: %s" % (report.get("op", ""), report.get("summary", ""))]
    out += ["[%s] %s" % (x.get("level", ""), x.get("text", "")) for x in report.get("lines", [])]
    if report.get("details"):
        out += ["", json.dumps(report["details"], indent=1, sort_keys=True)]
    return "\n".join(out)
