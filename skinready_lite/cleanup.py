# SPDX-License-Identifier: GPL-3.0-or-later
"""The rounding Auto Skin writes its weights with. Pure numpy, no bpy.
Lite: the cleanup tools (Smooth, Limit, Clean Tiny, Normalize, Fill Unweighted, Select Problems) are in the full
version."""
import numpy as np


def quantize(w, steps=4096, chunk=65536):
    """Weights rounded to 1/steps (the precision io_groups writes) so that the total of every vertex
    survives the rounding exactly: what rounding adds or loses goes to the largest weight of the
    vertex. Without it a vertex with many bones can read back up to 0.001 off 1."""
    w = np.asarray(w)
    out = np.empty(w.shape, np.float32)
    for s in range(0, len(w), chunk):
        x = w[s:s + chunk].astype(np.float64) * steps
        q = np.rint(x)
        if q.shape[1]:
            rows = np.arange(len(q))
            big = q.argmax(1)
            q[rows, big] = np.maximum(q[rows, big] + np.rint(x.sum(1)) - q.sum(1), 0.0)
        out[s:s + chunk] = q / steps
    return out
