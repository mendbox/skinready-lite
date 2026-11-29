# SPDX-License-Identifier: GPL-3.0-or-later
"""Auto Skin and Copy Report. Uses bpy.

Auto Skin from the panel is a modal operator: the meshes are read into numpy arrays on the main
thread, the solve (pure numpy, no bpy, no context) runs on a worker thread, the result is written on
the main thread. The panel shows the stage, Esc cancels. Mesh data changes only after a full solve,
in one undo step. Called from a script (or in background mode) the same job runs without the thread.

The two threads never run at the same time. The worker runs only while the main thread waits inside
Job.step() (called from the modal timer), and parks at its next progress call once its time slice
is used up; only then does the main thread go back to Blender. Reason: on Python 3.11 (Blender 4.2
and 4.5) Blender's own C code can read a Python dict without taking the GIL when another Python
thread holds it at that moment (BPY_context_member_get during a redraw inside a bpy.ops call of some
timer or add-on), and that crashes Blender. A parked worker holds nothing."""
import threading
import time
import traceback

import bpy
from bpy.types import Operator

from . import bind, const, report, solver, util

# The running solve, read by the panel: active, fraction 0..1, stage label, start time.
RUN = {"active": False, "frac": 0.0, "label": "", "t0": 0.0}
SLICE = 0.12            # seconds the worker runs before it parks at its next progress call
TIMER = 0.02            # seconds Blender gets between two slices (events, redraw)
GRACE = 0.002           # see Job.step()
# What the last run did, for scripts and tests: the stored report dict.
LAST = {}


def _fail(context, text, details=None):
    LAST.clear()
    LAST.update(util.store_report(context, report.error("Auto Skin", text, details)))
    return None


class Job:
    """One Auto Skin run: begin() on the main thread, run() anywhere, finish() on the main thread."""

    def __init__(self):
        self.mesh_names, self.arm_name, self.counts = [], "", []
        self.data = None                 # arrays from bind.prepare()
        self.extra = []                  # report lines the operator adds
        self.out = self.rep = None
        self.error = self.trace = None
        self.cancelled = False
        self.cancel = False              # set by Esc, read by the solver between stages
        self.thread = None
        self.done = False                # the worker has finished (result, error or cancelled)
        self._worker_go = threading.Event()
        self._main_go = threading.Event()
        self._slice_t0 = 0.0

    # ---------------------------------------------------------------------------- main thread
    def begin(self, context):
        """Check the input and read it. Returns None, or the error text (nothing was changed)."""
        if context.mode != 'OBJECT':
            return "Auto Skin works in Object Mode."
        objs = [o for o in context.selected_objects if o.type == 'MESH']
        if not objs:
            return "Select the character meshes."
        total = sum(len(o.data.vertices) for o in objs)
        if total > 15000:                               # Lite; bind.prepare refuses the same on the script path
            return const.LITE_OVER.format(total)
        arm = util.find_armature(context, objs)
        if arm is None:
            return "Pick an armature in the panel."
        cfg = util.settings(context).solver_settings()
        if not any(b.use_deform or not cfg["deform_only"] for b in arm.data.bones):
            return "The armature has no deform bones."
        for o in objs:
            if util.not_editable(o):
                return "Make the mesh local first: %s." % o.name
            if len(o.data.vertices) == 0 or (len(o.data.polygons) == 0 and len(o.data.edges) == 0):
                return "Mesh has no faces or edges: %s." % o.name
        scaled = [o.name for o in objs if max(abs(s) for s in o.scale) > 1.001 * min(abs(s) for s in o.scale)]
        if scaled:
            self.extra.append(report.line("WARNING", "NON_UNIFORM_SCALE",
                                          "Non-uniform scale (the result is still correct): " + report.names(scaled)))
        deform = {b.name for b in arm.data.bones if b.use_deform}
        locked = sorted({g.name for o in objs for g in o.vertex_groups if g.lock_weight and g.name in deform})
        if locked:
            self.extra.append(report.line("INFO", "LOCKED_GROUPS", "Locked groups were kept: " + report.names(locked)))
        body = util.body_of(context, objs)
        self.data = bind.prepare(objs, arm, cfg, body)
        self.mesh_names = [o.name for o in objs]
        self.counts = [len(o.data.vertices) for o in objs]
        self.arm_name = arm.name
        return None

    def finish(self, context):
        """Write the result. Returns (level, text) for the operator report; level 'ERROR' = nothing written."""
        if self.cancelled:
            return 'CANCELLED', "Auto Skin cancelled. Nothing was changed."
        if self.error is not None:
            _fail(context, self.error, {"traceback": self.trace} if self.trace else None)
            return 'ERROR', self.error
        objs = [bpy.data.objects.get(n) for n in self.mesh_names]
        arm = bpy.data.objects.get(self.arm_name)
        same = (context.mode == 'OBJECT' and arm is not None and arm.type == 'ARMATURE'
                and all(o is not None and o.type == 'MESH' and len(o.data.vertices) == n
                        for o, n in zip(objs, self.counts)))
        if not same:
            text = "The scene changed during the solve. Nothing was written."
            _fail(context, text)
            return 'ERROR', text
        try:
            rep = bind.write(self.data, objs, arm, self.out, self.rep)
        except Exception as err:                       # pragma: no cover (Blender refused a write)
            text = "Writing the weights failed: %s" % err
            _fail(context, text, {"traceback": traceback.format_exc()})
            return 'ERROR', text
        ui_rep = util.store_report(context, report.from_solver(rep, self.extra))
        LAST.clear()
        LAST.update(ui_rep)
        self.data = self.out = self.rep = None         # free the arrays
        n_warn = len(report.warnings(ui_rep))
        if n_warn:
            return 'WARNING', "%s. %d warning%s: see the Report in the SkinReady Lite tab" % (
                ui_rep["summary"], n_warn, "" if n_warn == 1 else "s")
        return 'INFO', ui_rep["summary"]

    # ------------------------------------------------- worker thread (or main, without a thread)
    def progress(self, frac, label):
        RUN["frac"], RUN["label"] = float(frac), str(label)
        if (self.thread is not None and threading.current_thread() is self.thread
                and time.perf_counter() - self._slice_t0 >= SLICE):
            self._worker_go.clear()                    # park: hand the turn to the main thread
            self._main_go.set()
            self._worker_go.wait()
        return not self.cancel

    def run(self, progress=None):
        try:
            self.out, self.rep = bind.solve(self.data, progress or self.progress)
        except solver.Cancelled:
            self.cancelled = True
        except ValueError as err:                      # input the solver cannot work with
            self.error = str(err)
        except MemoryError:
            self.error = "Not enough memory for this model."
        except Exception as err:
            self.error = "Auto Skin failed: %s. Nothing was changed. Use Copy Report for support." % err
            self.trace = traceback.format_exc()

    def _work(self):
        self._worker_go.wait()                         # nothing runs before the first step()
        try:
            self.run()
        finally:
            self.done = True
            self._main_go.set()

    # ---------------------------------------------------------------------------- main thread
    def start(self):
        """Create the worker. It waits; it runs only inside step()."""
        self.thread = threading.Thread(target=self._work, name="skinready-lite-solve", daemon=True)
        self.thread.start()

    def step(self):
        """Let the worker run one time slice while this (the main) thread waits. Returns True when
        the solve has ended. On return the worker is parked or gone: nothing of ours runs while
        Blender draws and handles events."""
        if self.thread is None:
            return True
        if not self.done:
            self._main_go.clear()
            self._slice_t0 = time.perf_counter()
            self._worker_go.set()
            self._main_go.wait()
        if self.done:
            self.thread.join()
            return True
        # The worker has given the turn back and is a few instructions away from its wait. This
        # sleep hands it the GIL so that it is parked before the main thread returns to Blender.
        time.sleep(GRACE)
        return False

    def stop(self):
        """Cancel and wait for the worker to end (it stops at its next progress call)."""
        self.cancel = True
        while not self.step():
            pass


def _run_state(active, label=""):
    RUN.update(active=active, frac=0.0, label=label, t0=time.perf_counter())


class SKINREADY_LITE_OT_auto_skin(Operator):
    bl_idname = const.OPERATOR + ".auto_skin"
    bl_label = "Auto Skin"
    bl_description = ("Solve skin weights for the selected meshes and bind them to the armature. "
                      "Existing weights of the deform bones are replaced; locked groups are kept")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        if RUN["active"]:
            cls.poll_message_set("A solve is running. Press Esc to cancel it")
            return False
        if context.mode != 'OBJECT':
            cls.poll_message_set("Auto Skin works in Object Mode")
            return False
        if not any(o.type == 'MESH' for o in context.selected_objects):
            cls.poll_message_set("Select the character meshes")
            return False
        return True

    def _done(self, context, job):
        level, text = job.finish(context)
        if level == 'CANCELLED':
            self.report({'INFO'}, text)
            return {'CANCELLED'}
        self.report({level}, text)
        return {'CANCELLED'} if level == 'ERROR' else {'FINISHED'}

    # ------------------------------------------------- scripts and background mode: no thread
    def execute(self, context):
        job = Job()
        text = job.begin(context)
        if text:
            _fail(context, text)
            self.report({'ERROR'}, text)
            return {'CANCELLED'}
        wm = context.window_manager
        wm.progress_begin(0, 100)
        try:
            job.run(lambda frac, _label: wm.progress_update(int(frac * 100)))
        finally:
            wm.progress_end()
        return self._done(context, job)

    # --------------------------------------------------------- panel: worker thread and Esc
    def invoke(self, context, _event):
        if bpy.app.background or context.window is None:
            return self.execute(context)
        job = Job()
        text = job.begin(context)
        if text:
            _fail(context, text)
            self.report({'ERROR'}, text)
            return {'CANCELLED'}
        self._job = job
        _run_state(True, "Starting")
        wm = context.window_manager
        wm.progress_begin(0, 100)
        self._timer = wm.event_timer_add(TIMER, window=context.window)
        wm.modal_handler_add(self)
        job.start()
        self._status(context)
        return {'RUNNING_MODAL'}

    def _status(self, context):
        try:
            context.workspace.status_text_set(
                "%s: %s, %d s. Esc cancels" % (const.ADDON_NAME, RUN["label"], time.perf_counter() - RUN["t0"]))
        except Exception:
            pass

    def _stop(self, context):
        wm = context.window_manager
        timer = getattr(self, "_timer", None)
        if timer is not None:
            wm.event_timer_remove(timer)
            self._timer = None
        wm.progress_end()
        try:
            context.workspace.status_text_set(None)
        except Exception:
            pass
        _run_state(False)
        util.redraw(context)

    def modal(self, context, event):
        job = self._job
        if event.type == 'ESC' and event.value == 'PRESS':
            job.cancel = True
            RUN["label"] = "Cancelling"
        elif event.type == 'TIMER':
            if job.step():                             # the worker runs here and nowhere else
                self._stop(context)
                return self._done(context, job)
            context.window_manager.progress_update(int(RUN["frac"] * 100))
            self._status(context)
            util.redraw(context)
        # Every other event is swallowed: the scene must not change under a running solve.
        return {'RUNNING_MODAL'}

    def cancel(self, context):
        """Blender ends the operator (file load, quit): stop the solve, write nothing."""
        job = getattr(self, "_job", None)
        if job is not None:
            job.stop()
        self._stop(context)


class SKINREADY_LITE_OT_report_copy(Operator):
    bl_idname = const.OPERATOR + ".report_copy"
    bl_label = "Copy Report"
    bl_description = "Copy the last report as text, with the details support needs"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        if util.last_report(context) is None:
            cls.poll_message_set("No report yet")
            return False
        return True

    def execute(self, context):
        text = report.to_text(util.last_report(context), bpy.app.version_string)
        LAST["text"] = text
        try:
            context.window_manager.clipboard = text
        except Exception:
            self.report({'WARNING'}, "The clipboard is not available")
            return {'CANCELLED'}
        self.report({'INFO'}, "Report copied")
        return {'FINISHED'}


classes = (SKINREADY_LITE_OT_auto_skin, SKINREADY_LITE_OT_report_copy)
