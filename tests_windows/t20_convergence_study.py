"""T20 - a REAL convergence study on Windows: W-018, W-012 and (partly) W-024.

A copy of the tracked files is set up as in T10 (folder with a space). Through the real launcher the pipeline runs
`fea converge beam_cantilever my_first_run --sizes 8,6,5`: three tet meshes, three real CalculiX solves, the matplotlib plots
and the study manifest. Then, from the copy's own Python, the study is deleted again. Asserted:
  * the study ends with exit 0, a table of three sizes with growing node counts, each displacement within 2 percent of the
    closed-form beam value, and the verdict that displacement has converged;
  * the three persisted run folders have results; both plots exist and are valid PNG files;
  * W-018: the manifest stores the plots as paths RELATIVE to the run folder (no drive letter, no backslash), and the real
    viewing.report_writer.resolve_manifest_plot resolves every entry to an existing file;
  * W-012: delete_convergence_study removes the persisted folders and the manifest; a second delete refuses with a clear message.
Recorded, not asserted (W-024): how long the study took, how many files it created, and whether Microsoft Defender's real-time
protection was on in this session. The report's render step is not used (it needs OpenGL, see W-022).
Every helper is shown able to fail (CONTROL rows).
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import IS_WINDOWS, ROOT, Recorder  # noqa: E402

import _e2e  # noqa: E402

rec = Recorder("t20_convergence_study", ["W-018", "W-012", "W-024"])

ccx, ccx_source = _e2e.ccx_executable()
if not ccx:
    rec.info("convergence study [skipped: no CalculiX available]", "REAL_CCX_EXE=%r (the download step failed or was skipped)" % os.environ.get("REAL_CCX_EXE"))
    sys.exit(rec.finish())
rec.info("executable", ccx + "  [" + ccx_source + "]")

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
SIZES = (8.0, 6.0, 5.0)
ROW = re.compile(r"^\s+(\d+(?:\.\d+)?)\s+mm\s+(\d+)\s+([0-9]+(?:\.[0-9]+)?(?:e[+-]?\d+)?)\s+mm", re.M)
MATERIAL = json.loads((ROOT / "core" / "materials" / "library" / "ss304.json").read_text(encoding="utf-8"))


def parse_rows(text: str) -> list:
    """[(size, nodes, max displacement)] from the first result table of the study output."""
    return [(float(a), int(b), float(c)) for a, b, c in ROW.findall(text)][: len(SIZES)]


def is_png(p: Path) -> bool:
    return p.is_file() and p.read_bytes()[:8] == PNG_MAGIC and p.stat().st_size > 1000


def relative_ok(entry: str) -> bool:
    return bool(entry) and "\\" not in entry and ":" not in entry and not entry.startswith("/")


def all_gone(paths) -> bool:
    return not any(Path(p).exists() for p in paths)


def count_files(folder: Path) -> int:
    return sum(1 for p in folder.rglob("*") if p.is_file())


sample = "   8 mm   3811   4.13929 mm   -\n   6 mm   8295   4.14067 mm   +0.03%\n   5 mm  13213   4.14064 mm   -0.00%\n"
rec.control("parse_rows reads the three rows of a study table", parse_rows(sample) == [(8.0, 3811, 4.13929), (6.0, 8295, 4.14067), (5.0, 13213, 4.14064)])
rec.control("parse_rows finds nothing in text without a table", parse_rows("CalculiX failed") == [])
rec.control("relative_ok rejects a drive letter and a backslash", relative_ok("C:/x/results/a.png") is False and relative_ok("results\\a.png") is False)
rec.control("relative_ok accepts results/convergence_displacement.png", relative_ok("results/convergence_displacement.png") is True)
_t = Path(tempfile.mkdtemp(prefix="t20c_"))
(_t / "bad.png").write_bytes(b"not a png" * 300)
rec.control("is_png rejects a text file named .png", is_png(_t / "bad.png") is False)
shutil.rmtree(_t, ignore_errors=True)

tmp = Path(tempfile.mkdtemp(prefix="conv_"))
elsewhere = tmp / "started elsewhere"
elsewhere.mkdir()
copy, problems = _e2e.make_copy(tmp)
rec.check("set-up: a copy in a folder with a space, with its own venv that sees the CI packages", not problems, "; ".join(problems))
if problems:
    shutil.rmtree(tmp, ignore_errors=True)
    sys.exit(rec.finish())
project_dir = copy / "projects" / _e2e.PROJECT
run_dir = project_dir / "runs" / _e2e.RUN
before_files = count_files(project_dir)

if IS_WINDOWS:
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-MpComputerStatus).RealTimeProtectionEnabled"], capture_output=True, text=True, timeout=60, errors="replace")
        rec.info("W-024 RECORDED: Microsoft Defender real-time protection in this session", "rc=%s ; RealTimeProtectionEnabled=%s ; stderr=%r" % (r.returncode, r.stdout.strip(), r.stderr.strip()[:160]))
    except Exception as exc:  # noqa: BLE001
        rec.info("W-024 RECORDED: Microsoft Defender real-time protection in this session", "could not ask: %r" % (exc,))

started = time.monotonic()
rc, out, err, secs = _e2e.launch(copy, ["converge", _e2e.PROJECT, _e2e.RUN, "--sizes", ",".join("%g" % s for s in SIZES)], _e2e.make_env(ccx, utf8=True), elsewhere, timeout=1500)
stdout, stderr = _e2e.text(out), _e2e.text(err)
rec.check("the convergence study exits with code 0 and shows no failure text", rc == 0 and not _e2e.has_failure_text(stdout + stderr), "rc=%s stderr=%r tail=%r" % (rc, stderr[-300:], stdout[-300:]))
rows = parse_rows(stdout)
rec.info("W-024 RECORDED: duration and file churn of the study", "%.1f s ; project folder files before=%d after=%d" % (secs, before_files, count_files(project_dir)))
rec.check("the study table has three sizes (8, 6, 5 mm) with growing node counts", [r[0] for r in rows] == list(SIZES) and rows[0][1] < rows[1][1] < rows[2][1], str(rows))
ana = _e2e.analytical_tip(MATERIAL["youngs_modulus"])
rec.check("each displacement is within 2 percent of the closed-form beam value", len(rows) == 3 and all(_e2e.rel_close(r[2], ana, 0.02) for r in rows), "rows=%s closed form=%.6f" % (rows, ana))
rec.check("the last refinement moved the displacement by less than 2 percent and the study says it has converged", len(rows) == 3 and abs(rows[2][2] - rows[1][2]) / rows[1][2] < 0.02 and "DISPLACEMENT HAS CONVERGED" in stdout, stdout[-400:])

persisted = ["%s_converge_%gmm" % (_e2e.RUN, s) for s in SIZES]
rec.check("the three persisted run folders exist and each has results (summary.txt)", all((project_dir / "runs" / n / "results" / "summary.txt").is_file() for n in persisted), str([(n, (project_dir / "runs" / n).is_dir()) for n in persisted]))
plots = [run_dir / "results" / "convergence_displacement.png", run_dir / "results" / "convergence_stress.png"]
rec.check("both convergence plots exist and are valid PNG files", all(is_png(p) for p in plots), str([(p.name, p.is_file()) for p in plots]))

manifest_path = run_dir / "convergence_study.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
entries = manifest.get("plots", {})
rec.check("W-018: every plot entry of the real manifest is relative to the run folder (no drive letter, no backslash)", bool(entries) and all(relative_ok(v) for v in entries.values()), str(entries))
sys.path.insert(0, str(ROOT))
from viewing import report_writer  # noqa: E402

resolved = {k: report_writer.resolve_manifest_plot(v, run_dir) for k, v in entries.items()}
rec.check("W-018: the real resolver turns each entry into a path that exists inside the run folder", bool(resolved) and all(r is not None and (run_dir / r).is_file() for r in resolved.values()), str(resolved))
rec.control("W-018: an entry that points outside the run folder is refused by the same resolver", report_writer.resolve_manifest_plot(str(tmp / "elsewhere.png"), run_dir) is None)

delete_code = "from pathlib import Path; from tools import convergence; convergence.delete_convergence_study(Path('projects/beam_cantilever'), 'my_first_run'); print('DELETED')"
rc, out, err, secs = _e2e.run_python(copy, ["-c", delete_code], _e2e.make_env(ccx, utf8=True))
rec.check("W-012: delete_convergence_study removes the persisted folders and the manifest", rc == 0 and "DELETED" in _e2e.text(out) and all_gone([manifest_path] + [project_dir / "runs" / n for n in persisted]), "rc=%s err=%r left=%s" % (rc, _e2e.text(err)[-300:], [n for n in persisted if (project_dir / "runs" / n).exists()]))
rc, out, err, secs = _e2e.run_python(copy, ["-c", delete_code], _e2e.make_env(ccx, utf8=True))
both = _e2e.text(out) + _e2e.text(err)
rec.check("W-012: a second delete refuses with a clear message (nothing to delete)", rc != 0 and "nothing to delete" in both, both[-300:])


_left = tmp / "left.json"
_left.write_text("{}", encoding="utf-8")
rec.control("W-012: the 'everything gone' test would notice a leftover manifest", all_gone([_left]) is False)
rec.control("W-012: ... and accepts paths that really are gone", all_gone([tmp / "never_existed.json"]) is True)

shutil.rmtree(tmp, ignore_errors=True)
sys.exit(rec.finish())
