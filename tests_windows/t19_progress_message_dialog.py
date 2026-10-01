"""T19 - W-015 (progress line), W-009 (the message for a solver ended from outside) and W-002 (the STEP file picker's logic).

  W-015  solving.solve_runner._stdout_is_console decides between the carriage-return ticker (a console) and one plain
         start line and one plain end line (a pipe or a file). Checked with fake stdout objects, and end to end in a child
         process whose output is a PIPE (as on every CI runner): no carriage return, exactly one 'Solving...' line and
         one 'Solved in' line. CONTROL: with the console switch forced on, the ticker's carriage returns do appear.
  W-009  solving.solve_runner._external_stop_message: status 1 on win32 gives the 'stopped before it finished' text that
         names status 201 and the solver log; any other status or platform gives None.
  W-002  cli.pick_and_copy_step_file, with the dialog replaced by a stub: Cancel copies nothing; a file that is not STEP is
         skipped; a STEP file is copied into the geometry folder; a second STEP file is refused. On Windows only, RECORDED
         (not asserted): a hidden Tk root can be created, updated and destroyed in this session. The dialog itself needs
         a person (checklist item D4).
"""

import contextlib
import io
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import IS_WINDOWS, ROOT, Recorder  # noqa: E402

import cli  # noqa: E402
from solving import solve_runner as sr  # noqa: E402

rec = Recorder("t19_progress_message_dialog", ["W-015", "W-009", "W-002"])

# ------------------------------------------------------------------ W-015: the console switch
class FakeOut:
    def __init__(self, value):
        self.value = value

    def isatty(self):
        if isinstance(self.value, Exception):
            raise self.value
        return self.value


def console_with(stdout) -> bool:
    saved = sys.stdout
    sys.stdout = stdout
    try:
        return sr._stdout_is_console()
    finally:
        sys.stdout = saved


rec.check("W-015: a stdout that reports isatty() True is a console", console_with(FakeOut(True)) is True, "")
rec.check("W-015: a stdout that reports isatty() False is not", console_with(FakeOut(False)) is False, "")
rec.check("W-015: a closed stdout (isatty raises ValueError) is not a console and raises nothing", console_with(FakeOut(ValueError("closed"))) is False, "")
rec.check("W-015: no stdout at all (None) is not a console", console_with(None) is False, "")
rec.control("W-015: a switch that always said 'console' would be caught by the False rows", console_with(FakeOut(False)) is not True)

# ------------------------------------------------------------------ W-015: end to end in a child whose stdout is a pipe
CHILD = (
    "import os, sys; sys.path.insert(0, r'%s'); from solving import solve_runner as sr; %s"
    "r = sr._run_with_elapsed_indicator([sys.executable, '-c', 'import time; time.sleep(2.6)'], cwd='.', env=dict(os.environ)); "
    "sys.stdout.flush(); sys.exit(r.returncode)"
)


def run_child(force_console: bool) -> bytes:
    switch = "sr._stdout_is_console = lambda: True; " if force_console else ""
    r = subprocess.run([sys.executable, "-c", CHILD % (str(ROOT), switch)], capture_output=True, cwd=str(ROOT), timeout=120)
    return r.stdout


piped = run_child(False)
rec.check("W-015: with output piped there is no carriage return", b"\r" not in piped.replace(b"\r\n", b"\n"), repr(piped[:200]))
lines = [l for l in piped.decode("utf-8", errors="replace").splitlines() if l.strip()]
rec.check("W-015: with output piped there is exactly one 'Solving...' line and one 'Solved in' line", sum("Solving..." in l for l in lines) == 1 and sum("Solved in" in l for l in lines) == 1 and len(lines) == 2, str(lines))
forced = run_child(True)
rec.control("W-015: with the console switch forced on, the ticker's carriage returns DO appear (the test can see them)", b"\r" in forced.replace(b"\r\n", b"\n"))

# ------------------------------------------------------------------ W-009: the message function
log = Path("C:/x/job_solver.log") if IS_WINDOWS else Path("/x/job_solver.log")
msg = sr._external_stop_message(1, "win32", log)
rec.check("W-009: status 1 on win32 gives the 'stopped before it finished' message", msg is not None and "was stopped before it finished" in msg, str(msg)[:120])
rec.check("W-009: the message names status 201 (CalculiX's own errors) and the solver log", msg is not None and "201" in msg and "job_solver.log" in msg, "")
rec.check("W-009: the message mentions Task Manager, antivirus and memory as the usual causes", msg is not None and all(w in msg for w in ("Task Manager", "antivirus", "memory")), "")
rec.check("W-009: status 201 on win32 (CalculiX's own error) gives no such message", sr._external_stop_message(201, "win32", log) is None, "")
rec.check("W-009: status 1 on darwin or linux gives no such message", sr._external_stop_message(1, "darwin", log) is None and sr._external_stop_message(1, "linux", log) is None, "")
rec.check("W-009: status 0 and other statuses on win32 give none", sr._external_stop_message(0, "win32", log) is None and sr._external_stop_message(2, "win32", log) is None, "")
rec.control("W-009: a function that always returned the message would be caught by the 201 row", sr._external_stop_message(201, "win32", log) is None)

# ------------------------------------------------------------------ W-002: the picker's logic around the dialog
tmp = Path(tempfile.mkdtemp(prefix="pick_"))
step_src = ROOT / "projects" / "beam_cantilever" / "geometry" / "beam_400x20x20.step"
text_src = tmp / "notes.txt"
text_src.write_text("not a step file", encoding="utf-8")


def pick(answer, geometry_dir: Path):
    original = cli._ask_for_step_file
    cli._ask_for_step_file = lambda: answer
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            cli.pick_and_copy_step_file(geometry_dir)
    finally:
        cli._ask_for_step_file = original
    return buf.getvalue()


def names(folder: Path) -> list:
    return sorted(p.name for p in folder.iterdir())


g1 = tmp / "g1"
g1.mkdir()
pick(None, g1)
rec.check("W-002: Cancel (no path) copies nothing", names(g1) == [], str(names(g1)))
out2 = pick(str(text_src), g1)
rec.check("W-002: a file that is not .step or .stp is skipped with an explanation", names(g1) == [] and "is not a .step or .stp file" in out2, out2.strip()[:120])
out3 = pick(str(step_src), g1)
rec.check("W-002: a STEP file is copied into the geometry folder", names(g1) == [step_src.name] and (g1 / step_src.name).stat().st_size == step_src.stat().st_size, out3.strip()[:120])
other = tmp / "second.stp"
shutil.copyfile(step_src, other)
out4 = pick(str(other), g1)
rec.check("W-002: a second STEP file is refused (the pipeline expects exactly one)", names(g1) == [step_src.name] and "NOT copied" in out4, out4.strip()[:140])
rec.control("W-002: a picker that always copied would be caught by the 'not a STEP file' row", names(g1) == [step_src.name])

if IS_WINDOWS:
    r = subprocess.run([sys.executable, "-c", "from tkinter import Tk, filedialog; root = Tk(); root.withdraw(); root.update(); root.destroy(); print('TK_OK')"], capture_output=True, text=True, timeout=90, errors="replace")
    rec.info("W-002 RECORDED (not an assertion): a hidden Tk root can be created, updated and destroyed in this session", "rc=%s ; TK_OK=%s ; stderr tail=%r" % (r.returncode, "TK_OK" in r.stdout, r.stderr[-200:]))
else:
    rec.info("W-002 Tk root diagnostic [skipped: not Windows]")

shutil.rmtree(tmp, ignore_errors=True)
sys.exit(rec.finish())
