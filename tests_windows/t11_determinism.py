"""T11 - W-019 (SPOOLES thread race) and W-025 (the determinism tool's own CalculiX lookup), on the REAL Windows CalculiX.

A copy of the tracked files is set up as in T10 (folder with a space). The Mac's mesh is solved once through the
launcher to obtain a real CalculiX input deck. Then the pipeline's own tool
    python -m tools.check_solver_determinism projects/beam_cantilever my_first_run --sweep --trials 6
is run with CCX_PATH set to the full path of the downloaded ccx_static.exe. The claim W-019 asks for is that the
results reproduce exactly at 1, 2, 4 and 8 threads with the equation solver pinned as the pipeline pins it.

Also recorded (INFO only, nothing asserted): the same tool with the equation solver UNPINNED at 4 threads (is the raw
defect present in this Windows build?). Asserted for W-025 (fixed in Prompt 17): the tool started with only the ccx
folder on PATH and no CCX_PATH finds the same executable as the main solve, and with no CalculiX anywhere it stops
with the clear not-found message.

CONTROLS: the tool's comparison is shown able to report NON-DETERMINISTIC (results differing in the ninth digit), and the
output parser is shown able to see a failure.
"""

import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import ROOT, Recorder  # noqa: E402

import _e2e  # noqa: E402

rec = Recorder("t11_determinism", ["W-019", "W-025"])

ccx, ccx_source = _e2e.ccx_executable()
if not ccx:
    rec.info("determinism sweep [skipped: no CalculiX available]", "REAL_CCX_EXE=%r (the download step failed or was skipped)" % os.environ.get("REAL_CCX_EXE"))
    sys.exit(rec.finish())
rec.info("executable", ccx + "  [" + ccx_source + "]")

LINE = re.compile(r"(\d+) thread\(s\), (\d+) trials\S*\s+(reproducible|NON-DETERMINISTIC)")


def sweep_lines(output: str) -> list:
    """[(threads, trials, verdict)] parsed from the tool's output."""
    return [(int(a), int(b), c) for a, b, c in LINE.findall(output)]


def sweep_is_clean(output: str, wanted=(1, 2, 4, 8)) -> bool:
    lines = sweep_lines(output)
    return [t for t, _, _ in lines] == list(wanted) and all(v == "reproducible" for _, _, v in lines)


# ------------------------------------------------------------------ CONTROLS
sample_ok = "\n  1 thread(s), 6 trials......  reproducible\n  2 thread(s), 6 trials......  reproducible\n  4 thread(s), 6 trials......  reproducible\n  8 thread(s), 6 trials......  reproducible\n"
sample_bad = sample_ok.replace("4 thread(s), 6 trials......  reproducible", "4 thread(s), 6 trials..XXX.  NON-DETERMINISTIC")
rec.control("sweep_is_clean accepts four reproducible lines", sweep_is_clean(sample_ok) is True)
rec.control("sweep_is_clean rejects a NON-DETERMINISTIC line", sweep_is_clean(sample_bad) is False)
rec.control("sweep_is_clean rejects output with a thread count missing", sweep_is_clean(sample_ok.replace("  8 thread(s), 6 trials......  reproducible\n", "")) is False)

from tools import check_solver_determinism as csd  # noqa: E402

_original_solve_once = csd._solve_once


def _fake(perturbation: float):
    base = np.linspace(0.0, 1.0, 300).reshape(100, 3)

    def fake(inp_path, threads, trial, pin_solver=True):
        d = base + perturbation * trial
        return {"displacement": d, "max_magnitude": float(np.abs(d).max())}

    return fake


try:
    csd._solve_once = _fake(0.0)
    same = csd.check_determinism(Path("x.inp"), 2, 3)
    csd._solve_once = _fake(1e-9)
    differ = csd.check_determinism(Path("x.inp"), 2, 3)
finally:
    csd._solve_once = _original_solve_once
print()
rec.control("the tool's own comparison reports DETERMINISTIC for identical results", same["deterministic"] is True)
rec.control("the tool's own comparison reports NON-DETERMINISTIC for results that differ by 1e-9", differ["deterministic"] is False)

# ------------------------------------------------------------------ set-up: a real .inp from the real pipeline
tmp = Path(tempfile.mkdtemp(prefix="det_"))
elsewhere = tmp / "started elsewhere"
elsewhere.mkdir()
copy, problems = _e2e.make_copy(tmp)
rec.check("set-up: a copy in a folder with a space, with its own venv that sees the CI packages", not problems, "; ".join(problems))
if problems:
    shutil.rmtree(tmp, ignore_errors=True)
    sys.exit(rec.finish())
run_dir = copy / "projects" / _e2e.PROJECT / "runs" / _e2e.RUN
shutil.copyfile(copy / "fixtures" / "mac_reference" / "mesh.msh", run_dir / "mesh.msh")
shutil.copyfile(copy / "fixtures" / "mac_reference" / "mesh_state.json", run_dir / "mesh_state.json")
# Same reasoning as t10_end_to_end.py's PART 4: the fixture predates the
# stale-mesh check and carries no mesh.mesh_inputs.json, so without this
# the launcher run below would be correctly-but-wrongly refused - this
# mesh genuinely matches the current geometry/manifest/tags (see
# fixtures/mac_reference/README.txt: hex, 4 mm, FIXED_END + LOAD_FACE).
fp_code = (
    "from pathlib import Path; from meshing import mesh_state; "
    "fp = mesh_state.compute_fingerprint("
    "step_path=Path('projects/beam_cantilever/geometry/beam_400x20x20.step'), "
    "manifest_path=Path('projects/beam_cantilever/tagging/tag_manifest.json'), "
    "element_size=4.0, curvature_elements=0, "
    "required_tags={'FIXED_END', 'LOAD_FACE'}); "
    "mesh_state.save_fingerprint(Path('projects/beam_cantilever/runs/my_first_run/mesh.msh'), fp)"
)
rc_fp, out_fp, err_fp, _ = _e2e.run_python(copy, ["-c", fp_code], _e2e.make_env(ccx, utf8=True))
rec.check("set-up: the Mac mesh's stale-mesh fingerprint was computed and written", rc_fp == 0, "rc=%s err=%r" % (rc_fp, _e2e.text(err_fp)[-300:]))
rc, out, err, secs = _e2e.launch(copy, ["run", _e2e.PROJECT, _e2e.RUN, "--no-vtu"], _e2e.make_env(ccx), elsewhere)
inp = run_dir / "results" / (_e2e.PROJECT + "_" + _e2e.RUN + ".inp")
rec.check("set-up: the launcher run on the Mac's mesh exits with code 0 and leaves the .inp the tool needs", rc == 0 and inp.is_file(), "rc=%s stderr=%r stdout tail=%r" % (rc, _e2e.text(err)[-300:], _e2e.text(out)[-300:]))
if not inp.is_file():
    shutil.rmtree(tmp, ignore_errors=True)
    sys.exit(rec.finish())

# ------------------------------------------------------------------ the sweep (pinned, as the pipeline solves)
tool = ["-m", "tools.check_solver_determinism", "projects/" + _e2e.PROJECT, _e2e.RUN]
rc, out, err, secs = _e2e.run_python(copy, tool + ["--sweep", "--trials", "6"], _e2e.make_env(ccx), timeout=1800)
output = _e2e.text(out)
rec.info("sweep: verdict lines", "; ".join("%d thread(s): %s" % (t, v) for t, _, v in sweep_lines(output)) + " ; %.0f s" % secs)
rec.check("W-019: the tool exits 0 and every thread count (1, 2, 4, 8) reproduces exactly with the equation solver pinned", rc == 0 and sweep_is_clean(output), "rc=%s tail=%r stderr=%r" % (rc, output[-400:], _e2e.text(err)[-300:]))
m = re.search(r"Solver\s*:\s*(.+)", output)
printed = m.group(1).strip() if m else ""


def same_file(a: str, b: str) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


rec.control("same_file rejects two different files", same_file(str(inp), ccx) is False)
rec.check("W-025: with CCX_PATH set to the full path, the tool prints and uses the same executable as the main solve", same_file(printed, ccx), "printed=%r wanted=%r" % (printed, ccx))

# ------------------------------------------------------------------ recorded only
rc, out, err, secs = _e2e.run_python(copy, tool + ["--threads", "4", "--trials", "6", "--unpinned"], _e2e.make_env(ccx), timeout=1800)
output = _e2e.text(out)
rec.info("DIAGNOSTIC (not an assertion): equation solver UNPINNED at 4 threads, 6 trials", "rc=%s ; lines=%s ; tail=%r" % (rc, sweep_lines(output), output[-300:].replace("\n", " | ")))

# ------------------------------------------------------------------ W-025: the tool uses the shared discovery
env = _e2e.make_env(None)
env["PATH"] = str(Path(ccx).parent) + os.pathsep + env.get("PATH", "")
rc, out, err, secs = _e2e.run_python(copy, tool + ["--threads", "1", "--trials", "1"], env, timeout=600)
output = _e2e.text(out)
m = re.search(r"Solver\s*:\s*(.+)", output)
printed_path = m.group(1).strip() if m else ""
rec.check("W-025: started with only the ccx folder on PATH and no CCX_PATH, the tool runs (exit 0) and prints the same executable as the main solve", rc == 0 and same_file(printed_path, ccx), "rc=%s printed=%r wanted=%r stderr=%r" % (rc, printed_path, ccx, _e2e.text(err)[-300:]))

empty_dir = tmp / "no ccx here"
empty_dir.mkdir()
env = _e2e.make_env(None)
env["PATH"] = str(empty_dir)
rc, out, err, secs = _e2e.run_python(copy, tool + ["--threads", "1", "--trials", "1"], env, timeout=600)
both = _e2e.text(out) + _e2e.text(err)
rec.check("W-025: with no CalculiX anywhere and no CCX_PATH the tool stops with exit 1 and the clear not-found message (no silent fallback)", rc == 1 and "No CalculiX executable was found" in both and "Traceback" not in both, "rc=%s tail=%r" % (rc, both[-300:]))

shutil.rmtree(tmp, ignore_errors=True)
sys.exit(rec.finish())
