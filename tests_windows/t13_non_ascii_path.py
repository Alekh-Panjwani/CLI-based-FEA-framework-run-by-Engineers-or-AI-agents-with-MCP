"""T13 - a project folder whose path contains NON-ASCII characters: W-027, W-028, W-029, W-013 (and W-001 as a diagnostic).

A copy of the tracked files is placed in a folder named "Path Unicode <U-umlaut><n-tilde><i-diaeresis> <two CJK characters>" (the
characters are written as escapes in this file so that the file stays ASCII). On a real Windows machine the user profile
folder often contains such characters, so every file the pipeline writes and every path it hands to Gmsh, pygccx and
CalculiX can contain them. Stages, each its own CHECK so a failure shows WHICH stage breaks:
  1 the copy's own Python starts in that folder and imports the packages;
  2 the pipeline's own tet mesh build (Gmsh importShapes for the STEP file and gmsh.write for the mesh);
  3 the run itself, started as `python cli.py run ...` from the copy's own interpreter (gmsh.merge, pygccx writing the
    .inp, CalculiX started with a working folder that contains the characters, the .frd read back);
  4 the result against the closed-form beam value and the equilibrium verdict, and the proof that the folder name really
    appears in the solver log (so the path was in use).
All stages run the children in UTF-8 mode (PYTHONUTF8=1), which is how a Unicode-capable console behaves; the first
version of this test (Prompt 17, run 7) stopped at its own set-up because a child printed the folder name to a PIPE, where
Python on Windows uses the cp1252 code page that cannot encode the Japanese characters. Two DIAGNOSTICS follow (INFO only,
not asserted): the same run with output piped in the default Windows encoding, and the launcher fea.bat from the same
folder (cmd.exe reads a batch file under a code page, so the wrapper is written in UTF-8 after `chcp 65001`).
"""

import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import IS_WINDOWS, ROOT, Recorder  # noqa: E402

import _e2e  # noqa: E402

rec = Recorder("t13_non_ascii_path", ["W-027", "W-028", "W-029", "W-013", "W-001"])

ccx, ccx_source = _e2e.ccx_executable()
if not ccx:
    rec.info("non-ASCII path run [skipped: no CalculiX available]", "REAL_CCX_EXE=%r (the download step failed or was skipped)" % os.environ.get("REAL_CCX_EXE"))
    sys.exit(rec.finish())
rec.info("executable", ccx + "  [" + ccx_source + "]")

PARENT = "Path Unicode \u00dc\u00f1\u00ef \u65e5\u672c"
MATERIAL = json.loads((ROOT / "core" / "materials" / "library" / "ss304.json").read_text(encoding="utf-8"))


def has_non_ascii(text: str) -> bool:
    return any(ord(c) > 127 for c in text)


rec.control("has_non_ascii rejects a plain ASCII path", has_non_ascii("C:/Path With Space/fea copy") is False)
rec.control("has_non_ascii accepts the test folder name", has_non_ascii(PARENT) is True)
rec.control("the closed-form value with DOUBLE the modulus is rejected by the 2 percent comparison", _e2e.rel_close(_e2e.analytical_tip(2.0 * MATERIAL["youngs_modulus"]), _e2e.analytical_tip(MATERIAL["youngs_modulus"]), 0.02) is False)

tmp = Path(tempfile.mkdtemp(prefix="uni_"))
elsewhere = tmp / "started elsewhere"
elsewhere.mkdir()
copy, problems = _e2e.make_copy(tmp, parent_name=PARENT)
rec.check("set-up: the copy sits in a folder whose name contains non-ASCII characters, with its own venv", not problems and has_non_ascii(str(copy)), "; ".join(problems) + " path=" + str(copy))
if problems:
    shutil.rmtree(tmp, ignore_errors=True)
    sys.exit(rec.finish())
rc, out, err, secs = _e2e.run_python(copy, ["-c", "import gmsh, numpy, scipy, pygccx; print('packages ok', gmsh.__version__)"], _e2e.make_env(ccx, utf8=True))
rec.check("STAGE 1: the copy's Python starts in that folder and imports gmsh, numpy, scipy and pygccx", rc == 0 and "packages ok" in _e2e.text(out), "rc=%s out=%r err=%r" % (rc, _e2e.text(out)[-200:], _e2e.text(err)[-300:]))

run_dir = copy / "projects" / _e2e.PROJECT / "runs" / _e2e.RUN
results_dir = run_dir / "results"
jobname = _e2e.PROJECT + "_" + _e2e.RUN

code = (
    "import json; from pathlib import Path; from tools import mesh_menu; "
    "s = mesh_menu.build_run_mesh(Path('projects/beam_cantilever'), 'my_first_run', 'tet', 5.0); "
    "print('STATS_JSON=' + json.dumps({k: s[k] for k in ('nodes', 'tet10_elements', 'mesher_type', 'element_size')}))"
)
rc, out, err, secs = _e2e.run_python(copy, ["-c", code], _e2e.make_env(ccx, utf8=True))
m = re.search(r"STATS_JSON=(\{.*\})", _e2e.text(out))
stats = json.loads(m.group(1)) if m else None
rec.check("STAGE 2: the pipeline's own tet mesh build (STEP import and mesh writing) works in that folder", rc == 0 and stats is not None and stats["nodes"] > 0 and (run_dir / "mesh.msh").is_file() and (run_dir / "mesh.msh").stat().st_size > 10000, "rc=%s stats=%s err=%r" % (rc, stats, _e2e.text(err)[-500:]))

rc, out, err, secs = _e2e.run_python(copy, ["cli.py", "run", _e2e.PROJECT, _e2e.RUN, "--no-vtu"], _e2e.make_env(ccx, utf8=True))
stdout, stderr = _e2e.text(out), _e2e.text(err)
rec.check("STAGE 3: the run (mesh merge, pygccx .inp, CalculiX, .frd read-back) exits with code 0 and shows no failure text", rc == 0 and not _e2e.has_failure_text(stdout + stderr), "rc=%s stderr=%r stdout tail=%r" % (rc, stderr[-400:], stdout[-400:]))
res = _e2e.load_results(run_dir)
rec.check("STAGE 3: parsed results exist for every node of the mesh", res is not None and stats is not None and res["nodes"] == stats["nodes"], "%s stats=%s" % (res, stats))
ana = _e2e.analytical_tip(MATERIAL["youngs_modulus"])
if res:
    rec.info("STAGE 4: numbers", "max displacement=%.9g mm ; closed form=%.9g mm" % (res["max_disp"], ana))
    rec.check("STAGE 4: max displacement is within 2 percent of the closed-form beam value", _e2e.rel_close(res["max_disp"], ana, 0.02), "got %.9g want %.9g" % (res["max_disp"], ana))
eq = _e2e.read_text_or_empty(results_dir / "equilibrium.txt")
rec.check("STAGE 4: equilibrium is BALANCED", "BALANCED" in eq, eq[:200])
log = _e2e.read_text_or_empty(results_dir / (jobname + "_solver.log"))
cwd_line = next((l for l in log.splitlines() if l.startswith("cwd:")), "")
rec.check("STAGE 4: the pipeline's solver log shows exit status 0 and a working folder that contains the non-ASCII characters", "exit status: 0" in log and has_non_ascii(cwd_line), cwd_line)

# ------------------------------------------------------------------ diagnostic: the same run with piped output in the default encoding
rc, out, err, secs = _e2e.run_python(copy, ["cli.py", "run", _e2e.PROJECT, _e2e.RUN, "--no-vtu"], _e2e.make_env(ccx, utf8=False))
both = _e2e.text(out) + _e2e.text(err)
rec.info("DIAGNOSTIC (not an assertion): the same run with output piped in the default Windows encoding (no UTF-8 mode)", "rc=%s ; UnicodeEncodeError in output=%s ; Traceback in output=%s ; tail=%r" % (rc, "UnicodeEncodeError" in both, "Traceback" in both, both[-250:].replace("\n", " | ")))

# ------------------------------------------------------------------ diagnostic: the launcher from the same folder
if IS_WINDOWS:
    try:
        wrapper = elsewhere / "launch_unicode.bat"
        body = '@echo off\r\nchcp 65001 >nul\r\ncall "%s" list\r\nexit /b %%errorlevel%%\r\n' % (copy / "fea.bat")
        wrapper.write_bytes(body.encode("utf-8"))
        import subprocess

        r = subprocess.run(["cmd.exe", "/d", "/c", str(wrapper)], capture_output=True, cwd=str(elsewhere), env=_e2e.make_env(ccx), stdin=subprocess.DEVNULL, timeout=300)
        rec.info("DIAGNOSTIC (not an assertion): fea.bat list from the non-ASCII folder", "rc=%s ; beam_cantilever listed=%s ; stdout tail=%r ; stderr tail=%r" % (r.returncode, b"beam_cantilever" in r.stdout, _e2e.text(r.stdout)[-200:], _e2e.text(r.stderr)[-300:]))
    except Exception as exc:  # noqa: BLE001
        rec.info("DIAGNOSTIC (not an assertion): fea.bat list from the non-ASCII folder", "could not run: %r" % (exc,))
else:
    rec.info("DIAGNOSTIC fea.bat [skipped: not Windows]")

shutil.rmtree(tmp, ignore_errors=True)
sys.exit(rec.finish())
