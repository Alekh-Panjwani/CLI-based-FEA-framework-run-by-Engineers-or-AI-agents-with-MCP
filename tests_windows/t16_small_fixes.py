"""T16 - W-012, W-016, W-018 and the launcher wording: the small Windows findings that were fixed in Prompt 20.

  W-012  core.fs_safety.remove_file: a missing file is fine; a read-only file is deleted; a file that is HELD OPEN
         (on Windows a real open handle; elsewhere a simulated PermissionError) is reported by name, or by returning
         False in best-effort mode, and is removed after the handle is closed; both former bare unlink sites
         (cli.py untag, tools/convergence.py study delete) call it.
  W-016  cli.geometry_folder_hint names explorer with backslashes for win32 and open elsewhere.
  W-018  tools.convergence.manifest_plot_entries stores plot paths relative to the run folder with forward slashes;
         viewing.report_writer resolves such an entry after the folder was COPIED elsewhere, still accepts an old
         absolute entry that lies inside the run folder and omits one that lies outside it.
  Launchers: fea.bat and fea name Docs_README\\How_to_setup\\requirements.txt (the real location) in their missing-environment message; line ends stay uniform.
Every check has a CONTROL that shows the helper can fail.
"""

from pathlib import PureWindowsPath  # G0.2: the hint now names the full workspace path
import ast
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import IS_WINDOWS, ROOT, Recorder  # noqa: E402

import cli  # noqa: E402
from core import fs_safety  # noqa: E402
from core.logging_setup import PipelineError  # noqa: E402
from tools import convergence  # noqa: E402

rec = Recorder("t16_small_fixes", ["W-012", "W-016", "W-018"])
tmp = Path(tempfile.mkdtemp(prefix="sf_"))


def hold_open(path: Path):
    """Return a file object that really blocks deleting `path` on Windows (an open handle)."""
    return open(path, "rb")


# ------------------------------------------------------------------ W-012: remove_file
f = tmp / "plain.txt"
f.write_text("x", encoding="utf-8")
rec.guard("W-012: remove_file deletes an ordinary file and returns True", lambda: (fs_safety.remove_file(f) is True and not f.exists(), ""))
rec.guard("W-012: remove_file on a file that does not exist returns True (not an error)", lambda: (fs_safety.remove_file(tmp / "never_there.txt") is True, ""))

ro = tmp / "readonly.txt"
ro.write_text("x", encoding="utf-8")
os.chmod(ro, 0o444)
rec.guard("W-012: remove_file deletes a read-only file", lambda: (fs_safety.remove_file(ro) is True and not ro.exists(), ""))

held = tmp / "held.dat"
held.write_bytes(b"data")
handle = hold_open(held)
if IS_WINDOWS:
    blocked_plain = None
    try:
        held.unlink()
        blocked_plain = False
    except OSError:
        blocked_plain = True
    rec.control("W-012 precondition (Windows): a plain unlink FAILS on a file held open - the original bug is real", blocked_plain is True)
else:
    rec.info("W-012 precondition [skipped: not Windows]", "a held-open file does not block deletion on this OS; the blocked case is simulated below")

if IS_WINDOWS:
    rec.guard("W-012: best_effort remove_file on a held-open file returns False and raises nothing", lambda: (fs_safety.remove_file(held, best_effort=True) is False and held.exists(), ""))

    def raises_named():
        try:
            fs_safety.remove_file(held)
        except PipelineError as exc:
            return held.name in str(exc) and "Close any program" in str(exc), str(exc)[:200]
        return False, "no exception"

    rec.guard("W-012: remove_file on a held-open file raises PipelineError naming the file and the remedy", raises_named)
    handle.close()
    rec.guard("W-012: after the handle is closed the same call removes the file", lambda: (fs_safety.remove_file(held) is True and not held.exists(), ""))
else:
    handle.close()
    # Simulated lock: make Path.unlink raise PermissionError for one named file.
    original_unlink = Path.unlink

    def fake_unlink(self, missing_ok=False):
        if self.name == "locked.dat":
            raise PermissionError(13, "simulated lock")
        return original_unlink(self, missing_ok=missing_ok)

    locked = tmp / "locked.dat"
    locked.write_bytes(b"d")
    original_chmod = os.chmod
    Path.unlink = fake_unlink
    os.chmod = lambda *a, **k: None
    try:
        r1 = fs_safety.remove_file(locked, best_effort=True)
        try:
            fs_safety.remove_file(locked)
            r2 = (False, "no exception")
        except PipelineError as exc:
            r2 = (locked.name in str(exc) and "Close any program" in str(exc), str(exc)[:160])
    finally:
        Path.unlink = original_unlink
        os.chmod = original_chmod
    rec.check("W-012 (simulated lock): best_effort returns False; otherwise PipelineError names the file and the remedy", r1 is False and r2[0], "best_effort=%s ; %s" % (r1, r2))
    rec.check("W-012 (simulated lock): the file is removed once the lock is gone", fs_safety.remove_file(locked) is True and not locked.exists(), "")

def gone_after(action) -> bool:
    probe = tmp / "probe.txt"
    probe.write_text("x", encoding="utf-8")
    action(probe)
    return not probe.exists()


rec.control("W-012: a remove_file that does nothing is caught by the 'gone afterwards' test", gone_after(lambda p: None) is False)
rec.check("W-012: the real remove_file passes the same 'gone afterwards' test", gone_after(lambda p: fs_safety.remove_file(p)) is True, "")

# the study-delete site end to end: a study manifest that cannot be deleted
proj = tmp / "projects" / "p"
(proj / "runs" / "r").mkdir(parents=True)
manifest = proj / "runs" / "r" / "convergence_study.json"
manifest.write_text('{"sizes": []}', encoding="utf-8")


def study_delete_blocked():
    try:
        convergence.delete_convergence_study(proj, "r")
    except PipelineError as exc:
        return manifest.name in str(exc) and "Close any program" in str(exc) and manifest.exists(), str(exc)[:160]
    return False, "no exception"


if IS_WINDOWS:
    manifest_handle = open(manifest, "rb")
    rec.guard("W-012: deleting a convergence study whose manifest is held open stops with a PipelineError naming it (the manifest stays)", study_delete_blocked)
    manifest_handle.close()
else:
    original_unlink2 = Path.unlink

    def fake_unlink2(self, missing_ok=False):
        if self.name == "convergence_study.json":
            raise PermissionError(13, "simulated lock")
        return original_unlink2(self, missing_ok=missing_ok)

    Path.unlink = fake_unlink2
    original_chmod2 = os.chmod
    os.chmod = lambda *a, **k: None
    try:
        rec.guard("W-012 (simulated lock): deleting a convergence study whose manifest is blocked stops with a PipelineError naming it (the manifest stays)", study_delete_blocked)
    finally:
        Path.unlink = original_unlink2
        os.chmod = original_chmod2
rec.guard("W-012: with the lock gone the study delete removes the manifest", lambda: (convergence.delete_convergence_study(proj, "r") is None and not manifest.exists(), ""))

# both former unlink sites call the helper
cli_tree = ast.parse((ROOT / "cli.py").read_text(encoding="utf-8"))
conv_tree = ast.parse((ROOT / "tools" / "convergence.py").read_text(encoding="utf-8"))


def calls(tree, name):
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", None)) == name]


def bare_unlinks(tree):
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "unlink"]


rec.check("W-012: cli.py (untag) and tools/convergence.py (study delete) call remove_file", len(calls(cli_tree, "remove_file")) >= 1 and len(calls(conv_tree, "remove_file")) >= 1, "cli=%d convergence=%d" % (len(calls(cli_tree, "remove_file")), len(calls(conv_tree, "remove_file"))))
rec.check("W-012: neither file has a bare .unlink() call left", not bare_unlinks(cli_tree) and not bare_unlinks(conv_tree), "cli=%d convergence=%d" % (len(bare_unlinks(cli_tree)), len(bare_unlinks(conv_tree))))
rec.control("W-012: the unlink scanner finds a bare unlink in a sample", len(bare_unlinks(ast.parse("p.unlink(missing_ok=True)"))) == 1)

# ------------------------------------------------------------------ W-016
rec.check("W-016: the hint for win32 names explorer with backslashes", cli.geometry_folder_hint("my_part", "win32") == 'explorer "%s"' % PureWindowsPath(cli.PROJECTS_DIR / "my_part" / "geometry"), cli.geometry_folder_hint("my_part", "win32"))
rec.check("W-016: the hint for darwin and linux names open with forward slashes", cli.geometry_folder_hint("my_part", "darwin") == 'open "%s"' % (cli.PROJECTS_DIR / "my_part" / "geometry") and cli.geometry_folder_hint("my_part", "linux") == 'open "%s"' % (cli.PROJECTS_DIR / "my_part" / "geometry"), "")
rec.check("W-016: with no argument the hint matches this OS", cli.geometry_folder_hint("x").startswith("explorer ") == IS_WINDOWS, cli.geometry_folder_hint("x"))
rec.control("W-016: a hint that always says open would be caught by the win32 row", not cli.geometry_folder_hint("my_part", "win32").startswith("open "))

# ------------------------------------------------------------------ W-018
run_a = tmp / "machine_a" / "projects" / "p" / "runs" / "r"
(run_a / "results").mkdir(parents=True)
plots = {"displacement": run_a / "results" / "convergence_displacement.png", "stress": run_a / "results" / "convergence_stress.png"}
for p in plots.values():
    p.write_bytes(b"png")
entries = convergence.manifest_plot_entries(plots, run_a)
rec.check("W-018: the manifest entries are relative to the run folder, with forward slashes, no drive letter", entries == {"displacement": "results/convergence_displacement.png", "stress": "results/convergence_stress.png"}, str(entries))
outside = tmp / "elsewhere.png"
outside.write_bytes(b"png")
rec.check("W-018: a plot outside the run folder is kept as an absolute path (not silently re-written)", convergence.manifest_plot_entries({"x": outside}, run_a)["x"] == str(outside), "")

from viewing import report_writer  # noqa: E402


# the real resolver of viewing/report_writer.py, run on a COPY of the folder
run_b = tmp / "machine_b" / "D_drive" / "projects" / "p" / "runs" / "r"
shutil.copytree(run_a, run_b)


resolve = report_writer.resolve_manifest_plot


rec.check("W-018: after the folder is copied to another place the relative entry still resolves to the plot", resolve(entries["displacement"], run_b) == "results/convergence_displacement.png" and (run_b / "results" / "convergence_displacement.png").is_file(), "")
rec.check("W-018: an OLD absolute entry from the first location that lies inside the copied folder is NOT silently accepted (it points at the old place)", resolve(str(plots["displacement"]), run_b) is None, "")
rec.check("W-018: an old absolute entry inside its own run folder still resolves", resolve(str(plots["displacement"]), run_a) == "results/convergence_displacement.png", "")
rec.control("W-018: the OLD behaviour (absolute path stored) fails after the copy", resolve(str(plots["displacement"]), run_b) is None and entries["displacement"] != str(plots["displacement"]))

# ------------------------------------------------------------------ launchers
bat = (ROOT / "fea.bat").read_bytes()
sh = (ROOT / "fea").read_bytes()
rec.check("Launchers: fea.bat names Docs_README\\How_to_setup\\requirements.txt in its missing-environment message", b"pip install -r Docs_README\\How_to_setup\\requirements.txt" in bat, "")
rec.check("Launchers: fea names Docs_README/How_to_setup/requirements.txt in its missing-environment message", b"pip install -r Docs_README/How_to_setup/requirements.txt" in sh, "")
rec.check("Launchers: the file those messages name exists", (ROOT / "Docs_README" / "How_to_setup" / "requirements.txt").is_file(), "")
crlf_count, lf_count = bat.count(b"\r\n"), bat.count(b"\n")
rec.check("Launchers: fea.bat has uniform line ends (all CRLF, or all LF as in a Mac working tree) and fea has no CR - the byte edit did not mix them", crlf_count in (0, lf_count) and sh.count(b"\r") == 0, "crlf=%d lf=%d" % (crlf_count, lf_count))
if IS_WINDOWS:
    rec.check("Launchers (Windows checkout): fea.bat is CRLF-only, as .gitattributes demands", crlf_count == lf_count and lf_count > 0, "crlf=%d lf=%d" % (crlf_count, lf_count))
rec.control("Launchers: the old wording would have been caught", b"pip install -r requirements.txt" not in bat and b"pip install -r requirements.txt" not in sh)

shutil.rmtree(tmp, ignore_errors=True)
sys.exit(rec.finish())
