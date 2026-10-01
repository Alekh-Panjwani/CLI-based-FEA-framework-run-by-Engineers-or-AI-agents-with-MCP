"""T17 - W-009: what the pipeline does when the solver is killed from outside, on the real Windows CalculiX.

A copy of the tracked files is set up as in T10 (folder with a space). A tet mesh of 3 mm (about 48000 nodes, a solve of
tens of seconds) is built with the pipeline's own function, then the real launcher starts the run in the background.
As soon as the solver process appears BELOW THE LAUNCHER THE TEST STARTED (never any other ccx on the machine) the test ENDS IT FROM OUTSIDE (Windows: taskkill /F, the same call Task Manager's
End task makes; elsewhere: kill -9) and watches what the pipeline does:
  * it must stop with a non-zero exit code and a message that names CalculiX and the status (no traceback); on Windows the
    message is the 'stopped before it finished' text (Prompt 21) that names status 201 and shows no start-up banner;
  * it must not present results: no summary.txt and no parsed_results.npz are written;
  * RECORDED, not asserted: the exit status the solver log holds for the killed process on this OS (Windows: expected 1,
    the 'terminated child' code of T09) and the first lines of the message, so the wording can be judged from the evidence.
Every helper is shown able to fail (CONTROL rows).
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import IS_WINDOWS, Recorder  # noqa: E402

import _e2e  # noqa: E402

rec = Recorder("t17_solver_killed", ["W-009"])

ccx, ccx_source = _e2e.ccx_executable()
if not ccx:
    rec.info("solver-killed run [skipped: no CalculiX available]", "REAL_CCX_EXE=%r (the download step failed or was skipped)" % os.environ.get("REAL_CCX_EXE"))
    sys.exit(rec.finish())
rec.info("executable", ccx + "  [" + ccx_source + "]")
PROCESS_NAME = Path(ccx).name  # ccx_static.exe on Windows, ccx elsewhere


def parse_process_table(text: str) -> list:
    """[(pid, ppid, name)] from lines 'pid,ppid,name' (Windows, via PowerShell) or 'pid ppid name' (ps)."""
    rows = []
    for line in text.splitlines():
        parts = [p for p in re.split(r"[,\s]+", line.strip(), maxsplit=2) if p]
        if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
            rows.append((int(parts[0]), int(parts[1]), os.path.basename(parts[2].strip())))
    return rows


def process_table() -> list:
    if IS_WINDOWS:
        ps = "Get-CimInstance Win32_Process | ForEach-Object { '{0},{1},{2}' -f $_.ProcessId, $_.ParentProcessId, $_.Name }"
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, errors="replace")
    else:
        r = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,comm="], capture_output=True, text=True, errors="replace")
    return parse_process_table(r.stdout)


def descendants_named(table: list, root_pid: int, name: str) -> list:
    """PIDs of processes called `name` that descend from root_pid (children, grandchildren ...). Only OUR solver is ever chosen."""
    children = {}
    for pid, ppid, _ in table:
        children.setdefault(ppid, []).append(pid)
    names = {pid: n for pid, _, n in table}
    found, stack = [], [root_pid]
    while stack:
        current = stack.pop()
        for child in children.get(current, []):
            if names.get(child, "").lower() == name.lower():
                found.append(child)
            stack.append(child)
    return sorted(found)


def kill_pid(pid: int) -> bool:
    if IS_WINDOWS:
        r = subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True, text=True, errors="replace")
        return r.returncode == 0
    os.kill(pid, 9)
    return True


SAMPLE = [(100, 1, "launcher"), (200, 100, "cli"), (300, 200, "run"), (400, 300, "ccx_static.exe"), (900, 1, "ccx_static.exe"), (901, 900, "other")]
rec.control("descendants_named finds the solver below the launcher (a grandchild chain)", descendants_named(SAMPLE, 100, "ccx_static.exe") == [400])
rec.control("descendants_named does NOT pick a solver that belongs to someone else (not a descendant)", 900 not in descendants_named(SAMPLE, 100, "ccx_static.exe"))
rec.control("descendants_named finds nothing when the launcher has no solver below it", descendants_named(SAMPLE, 200 + 700, "ccx_static.exe") == [])
rec.control("parse_process_table reads PowerShell CSV lines and ps lines", parse_process_table("12,3,ccx_static.exe\r\n 45 12 /usr/bin/ccx\r\nnot a row") == [(12, 3, "ccx_static.exe"), (45, 12, "ccx")])

tmp = Path(tempfile.mkdtemp(prefix="kill_"))
elsewhere = tmp / "started elsewhere"
elsewhere.mkdir()
copy, problems = _e2e.make_copy(tmp)
rec.check("set-up: a copy in a folder with a space, with its own venv that sees the CI packages", not problems, "; ".join(problems))
if problems:
    shutil.rmtree(tmp, ignore_errors=True)
    sys.exit(rec.finish())
run_dir = copy / "projects" / _e2e.PROJECT / "runs" / _e2e.RUN
results_dir = run_dir / "results"
jobname = _e2e.PROJECT + "_" + _e2e.RUN

code = (
    "import json; from pathlib import Path; from tools import mesh_menu; "
    "s = mesh_menu.build_run_mesh(Path('projects/beam_cantilever'), 'my_first_run', 'tet', 3.0); "
    "print('NODES=%d' % s['nodes'])"
)
rc, out, err, secs = _e2e.run_python(copy, ["-c", code], _e2e.make_env(ccx, utf8=True))
m = re.search(r"NODES=(\d+)", _e2e.text(out))
rec.check("set-up: the pipeline's own tet mesh build at 3 mm ran (a model large enough to interrupt)", rc == 0 and m is not None and int(m.group(1)) > 20000, "rc=%s out=%r err=%r" % (rc, _e2e.text(out)[-150:], _e2e.text(err)[-300:]))

# ------------------------------------------------------------------ start the run in the background
env = _e2e.make_env(ccx, utf8=True)
log_out = tmp / "pipeline_stdout.txt"
log_err = tmp / "pipeline_stderr.txt"
args = ["run", _e2e.PROJECT, _e2e.RUN, "--no-vtu"]
if IS_WINDOWS:
    wrapper = elsewhere / "launch_kill.bat"
    wrapper.write_bytes(('@echo off\r\ncall "%s" %s\r\nexit /b %%errorlevel%%\r\n' % (copy / "fea.bat", " ".join(args))).encode("ascii"))
    command = ["cmd.exe", "/d", "/c", str(wrapper)]
else:
    command = ["bash", str(copy / "fea"), *args]
started = time.monotonic()
with open(log_out, "wb") as fo, open(log_err, "wb") as fe:
    proc = subprocess.Popen(command, stdout=fo, stderr=fe, stdin=subprocess.DEVNULL, cwd=str(elsewhere), env=env)
    victim = None
    while time.monotonic() - started < 180 and victim is None and proc.poll() is None:
        mine = descendants_named(process_table(), proc.pid, PROCESS_NAME)
        if mine:
            victim = mine[0]
            break
        time.sleep(0.2)
    rec.check("the solver process (%s) appeared below the pipeline's own launcher process" % PROCESS_NAME, victim is not None, "waited %.1f s ; pipeline still running=%s" % (time.monotonic() - started, proc.poll() is None))
    killed = False
    if victim is not None:
        time.sleep(2.0)  # let the solve get properly under way
        killed = kill_pid(victim)
        rec.check("the solver was ended from outside (%s)" % ("taskkill /F" if IS_WINDOWS else "kill -9"), killed, "pid=%s" % victim)
    try:
        proc.wait(timeout=180)
        finished = True
    except subprocess.TimeoutExpired:
        proc.kill()
        finished = False
rec.check("the pipeline stopped within 180 s after the solver was ended (it did not hang)", finished, "")

stdout = _e2e.text(log_out.read_bytes())
stderr = _e2e.text(log_err.read_bytes())
both = stdout + stderr
rec.check("the pipeline exited with a non-zero code", finished and proc.returncode not in (0, None), "rc=%s" % proc.returncode)
rec.check("the pipeline printed a clear message that names CalculiX (no traceback)", "CalculiX" in both and "Traceback" not in both and ("exited with status" in both or "killed by the operating system" in both or "was stopped before it finished" in both), both[-500:])
if IS_WINDOWS:
    rec.check("W-009 (Windows): the message says the solver was stopped from outside, names CalculiX's own status 201 and does not dump the start-up banner", "was stopped before it finished" in both and "201" in both and "Last lines" not in both, both[-600:])
rec.check("no results were presented as valid: no summary.txt and no parsed_results.npz", not (results_dir / "summary.txt").exists() and not (results_dir / "parsed_results.npz").exists(), "found: %s" % (sorted(p.name for p in results_dir.iterdir()) if results_dir.is_dir() else "no results folder"))
solver_log = results_dir / (jobname + "_solver.log")
status_line = next((l for l in solver_log.read_text(encoding="utf-8", errors="replace").splitlines() if l.startswith("exit status:")), "no solver log") if solver_log.is_file() else "no solver log"
rec.check("the pipeline's solver log records a non-zero exit status for the killed solver", status_line.startswith("exit status:") and status_line.split(":", 1)[1].strip() not in ("0", ""), status_line)
rec.info("RECORDED (not asserted): the exit status of the killed solver and the pipeline's message", "%s ; pipeline rc=%s ; message=%r" % (status_line, proc.returncode, " | ".join(l.strip() for l in both.splitlines() if "CalculiX" in l or "status" in l.lower())[:400]))

shutil.rmtree(tmp, ignore_errors=True)
sys.exit(rec.finish())
