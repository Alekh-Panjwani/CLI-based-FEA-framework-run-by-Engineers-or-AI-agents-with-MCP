"""GM.20.2.c1: result pictures without a window. The door
`fea view-picture <project> <run> --field F --json` and the MCP tool render_picture.

Fixture: the suite's own solved runs (tests/_gm22b_fixture.build: project mbeam, rt = tet solved,
rh = hex solved, rm = meshed and never solved), built ONCE for this module by REAL meshes and REAL
solves. The door rows are REAL processes of cli.py under FEA_NO_GUI=1; the rows of E7 (b) (the
words --picture is refused with) call view.json_picture_body in process with every Gmsh, PyVista
and ParaView call replaced by a function that fails the test. A row that changes results (no VTU
file, the marker, a run start) works on a copy of the workspace of its own.

What no test here reaches: a real `python -m mcp_server` session (the tool rows go through
mcp_server.tools.call, one real door process per call); the door on a run with several increments;
a call ended by its time limit; the files of an ended background job (run_job.clear_ended).

Scratch: the folder named by FEA_TEST_SCRATCH when it is set, else the system's temporary folder.

Run with:
    python -m unittest tests.test_picture_door_gm202c1 -v
"""

import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import view
from core import picture_json, run_layout, run_lock, view_json
from mcp_server import coverage, runner, tools
from tests import _gm12d_cases
from tests import _gm22b_fixture as fixture

ROOT = Path(__file__).resolve().parent.parent
PROJECT = "mbeam"
TOOL = "render_picture"
LIMIT = 600.0       # PROVISIONAL (no measured basis; generous on purpose): seconds one door may take
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
KEYS = ["command", "status", "exit_code", "project", "run", "field", "picture_path", "peak",
        "peak_unit", "scale", "scale_mode", "increment", "show_undeformed", "used_saved_view",
        "also_written", "message"]
STATUS_CODES = {"ok": 0, "no_results": 1, "solve_failed": 1, "unknown_field": 1, "no_picture_route": 1,
                "locked": 1, "unknown_project": 1, "unknown_run": 1, "usage_error": 2, "error": 1,
                "not_static": 1,        # G5.1.2.d: a run whose ANALYSIS is not static (also at view_json)
                "load_history": 1}      # G8.2.2.c: a run with a load history (also at view_json)
HOLDER = ("import sys\n"
          "sys.path.insert(0, {root!r})\n"
          "from core import run_lock\n"
          "hold = run_lock.take({run!r}, run_lock.WHAT_RUN)\n"
          "print('held', flush=True)\n"
          "sys.stdin.read()\n"
          "run_lock.release(hold)\n")

W = {}      # the fixture of this module: {"tmp", "workspace", "projects", "mbeam"}


def setUpModule():
    scratch = os.environ.get("FEA_TEST_SCRATCH")
    if scratch:
        os.makedirs(scratch, exist_ok=True)
    holder = tempfile.TemporaryDirectory(prefix="gm202c1_", dir=scratch or None)
    unittest.addModuleCleanup(holder.cleanup)
    tmp = Path(os.path.realpath(holder.name))
    W.update(fixture.build(tmp), tmp=tmp)


def sha_of(folder: Path) -> dict:
    """{relative path: sha256} of every file below a folder ({} when the folder does not stand)."""
    folder = Path(folder)
    if not folder.is_dir():
        return {}
    return {str(path.relative_to(folder)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(folder.rglob("*")) if path.is_file()}


def png_size(path: Path) -> tuple:
    data = Path(path).read_bytes()
    assert data[:8] == PNG_MAGIC, f"{path} is no PNG file"
    return struct.unpack(">II", data[16:24])


class _Door(unittest.TestCase):
    maxDiff = None

    def setUp(self):
        self.workspace, self.mbeam = W["workspace"], W["mbeam"]

    def run_dir(self, run: str, mbeam: Path | None = None) -> Path:
        return run_layout.run_root(mbeam or self.mbeam, run)

    def door(self, words: list, workspace: Path | None = None):
        """(exit code, body, stderr text) of ONE real `fea view-picture <words>`: stdout must be exactly
        ONE JSON object and a newline, with the sixteen keys and the code of its status word."""
        done = _gm12d_cases.start(workspace or self.workspace, _gm12d_cases.FEA, ["view-picture", *words],
                                  timeout=LIMIT)
        text = done.stdout.decode("utf-8")
        err = done.stderr.decode("utf-8", "replace")
        try:
            body = json.loads(text)
        except ValueError:
            self.fail(f"stdout is not one JSON object (exit {done.returncode}):\n{text[-1500:]}\n{err[-1500:]}")
        self.assertEqual(text, picture_json.dumps(body), "stdout is the ONE object and ONE newline")
        self.assertEqual(list(body), KEYS)
        self.assertEqual(body["command"], "view-picture")
        self.assertEqual(body["exit_code"], STATUS_CODES[body["status"]], body)
        self.assertEqual(done.returncode, body["exit_code"], err[-1500:])
        self.assertIsInstance(body["also_written"], list)
        return done.returncode, body, err

    def picture(self, run: str, field: str, *more, workspace: Path | None = None):
        return self.door([PROJECT, run, "--results", "--field", field, *more, "--picture", "--json"],
                         workspace=workspace)

    def assert_no_lock(self, run: str, mbeam: Path | None = None):
        folder = self.run_dir(run, mbeam)
        self.assertFalse(run_layout.lock_file(folder).exists(), "a lock stays after the door")
        self.assertFalse(run_layout.job_dir(folder).exists(), "the lock folder stays after the door")

    def copy_of_workspace(self, name: str) -> tuple:
        """(workspace, project folder) of a copy of the fixture workspace: for a row that changes
        the results of a run."""
        target = W["tmp"] / name / "ws"
        shutil.copytree(self.workspace, target)
        return target, target / "projects" / PROJECT

    def drop_vtu(self, mbeam: Path, run: str) -> list:
        results = run_layout.results_dir(self.run_dir(run, mbeam))
        files = run_layout.vtu_files(results)
        self.assertTrue(files, "the fixture run has a .vtu file to take away")
        for path in files:
            path.unlink()
        return sorted(str(path) for path in files)


# --------------------------------------------------------------------------- the door, ok
class OkTetAndHex(_Door):
    def one_run(self, run: str):
        folder = self.run_dir(run)
        report_before = sha_of(run_layout.report_dir(folder))
        raw_before = sha_of(run_layout.raw_dir(folder))
        seen = {}
        for field, unit in (("U", "mm"), ("S_Mises", "MPa")):
            code, body, _ = self.picture(run, field)
            self.assertEqual((code, body["status"]), (0, "ok"), body)
            expected = run_layout.picture_file(folder, field)
            self.assertEqual(expected, run_layout.results_dir(folder) / "pictures" / f"{field}.png")
            self.assertEqual(body["picture_path"], os.path.realpath(expected))
            self.assertTrue(Path(body["picture_path"]).is_relative_to(os.path.realpath(folder)))
            width, height = png_size(expected)
            self.assertGreater(width, 0)
            self.assertGreater(height, 0)
            self.assertEqual((body["project"], body["run"], body["field"]), (PROJECT, run, field))
            self.assertEqual(body["peak_unit"], unit)
            self.assertIsInstance(body["peak"], float)
            self.assertIsInstance(body["scale"], float)
            self.assertGreater(body["scale"], 0.0)
            self.assertIsInstance(body["scale_mode"], str)
            self.assertIs(type(body["increment"]), int)
            self.assertIs(body["show_undeformed"], True)
            self.assertIs(body["used_saved_view"], False)
            self.assertEqual(body["also_written"], [])
            self.assertIn(body["picture_path"], body["message"])
            self.assert_no_lock(run)
            seen[field] = body
        # The peak of U is the largest displacement magnitude of the result file, read here by hand.
        import numpy as np
        import pyvista as pv
        from viewing import vtu_export
        mesh = pv.read(str(vtu_export.find_vtu(run_layout.results_dir(folder),
                                               jobname=run_layout.jobname(self.mbeam, run))))
        largest = float(np.linalg.norm(np.asarray(mesh.point_data["U"]), axis=1).max())
        self.assertGreater(largest, 0.0)
        self.assertAlmostEqual(seen["U"]["peak"], largest, delta=1e-9 * largest)
        self.assertNotEqual(Path(seen["U"]["picture_path"]).read_bytes(),
                            Path(seen["S_Mises"]["picture_path"]).read_bytes())
        self.assertEqual(sha_of(run_layout.report_dir(folder)), report_before, "report/ was changed")
        self.assertEqual(sha_of(run_layout.raw_dir(folder)), raw_before, "results/raw/ was changed")
        names = sorted(path.name for path in (run_layout.results_dir(folder) / "pictures").iterdir())
        self.assertTrue({"S_Mises.png", "U.png"} <= set(names), names)

    def test_tet(self):
        self.one_run("rt")

    def test_hex(self):
        self.one_run("rh")

    def test_the_short_form_without_results_and_picture_words_writes_the_picture(self):
        code, body, _ = self.door([PROJECT, "rt", "--field", "U", "--json"])
        self.assertEqual((code, body["status"]), (0, "ok"), body)
        self.assertEqual(Path(body["picture_path"]).read_bytes()[:8], PNG_MAGIC)

    def test_fea_view_with_the_picture_word_is_refused_and_names_the_door(self):
        done = _gm12d_cases.start(self.workspace, _gm12d_cases.FEA,
                                  ["view", PROJECT, "rt", "--results", "--field", "U", "--picture", "--json"],
                                  timeout=LIMIT)
        body = json.loads(done.stdout.decode("utf-8"))
        self.assertEqual((done.returncode, body["status"]), (2, "usage_error"), body)
        self.assertIn("fea view-picture", body["message"])

    def test_a_second_call_replaces_the_picture_and_an_increment_named_has_its_own_file(self):
        folder = self.run_dir("rt")
        target = run_layout.picture_file(folder, "U_y")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"an earlier picture")
        code, body, _ = self.picture("rt", "U_y", "--no-undeformed", "--scale", "true")
        self.assertEqual((code, body["status"]), (0, "ok"), body)
        self.assertEqual(body["picture_path"], os.path.realpath(target))
        self.assertEqual(target.read_bytes()[:8], PNG_MAGIC, "the first file was not replaced")
        self.assertIs(body["show_undeformed"], False)
        self.assertEqual(body["scale"], 1.0)
        self.assertEqual(body["peak_unit"], "mm")
        code, named, _ = self.picture("rt", "U_y", "--increment", "1")
        self.assertEqual((code, named["status"]), (0, "ok"), named)
        with_increment = run_layout.picture_file(folder, "U_y", 1)
        self.assertEqual(with_increment.name, "U_y_inc1.png")
        self.assertEqual(named["picture_path"], os.path.realpath(with_increment))
        self.assertEqual(named["increment"], 1)
        self.assertEqual(with_increment.read_bytes()[:8], PNG_MAGIC)
        self.assert_no_lock("rt")


# --------------------------------------------------------------------------- the door, refusals
class Refusals(_Door):
    def test_unknown_field_is_named_lists_the_fields_and_writes_nothing(self):
        code, first, _ = self.picture("rt", "U_z")
        self.assertEqual(first["status"], "ok", first)
        folder = self.run_dir("rt")
        before = fixture.manifest(folder)
        code, body, _ = self.picture("rt", "NOPE")
        self.assertEqual((code, body["status"]), (1, "unknown_field"), body)
        self.assertIn("NOPE", body["message"])
        listed = body["message"].split("can be shown for this run:")[1].split(". No picture")[0]
        self.assertIn("U", [key.strip() for key in listed.split(",")])
        self.assertIn("S_Mises", [key.strip() for key in listed.split(",")])
        self.assertNotIn("PEEQ", listed, "an elastic run holds no PEEQ: it is not offered")
        self.assertIsNone(body["picture_path"])
        self.assertEqual(body["field"], "NOPE")
        self.assertEqual(body["also_written"], [])
        self.assertEqual(fixture.manifest(folder), before, "the refusal changed the run folder")
        self.assert_no_lock("rt")
        # A catalogue key this result file does not hold is the same word.
        code, body, _ = self.picture("rt", "PEEQ")
        self.assertEqual((code, body["status"]), (1, "unknown_field"), body)
        self.assertIn("PEEQ", body["message"])
        self.assertEqual(fixture.manifest(folder), before)

    def test_a_run_never_solved_is_no_results(self):
        for run in ("rm", "r0"):
            with self.subTest(run=run):
                folder = self.run_dir(run)
                before = fixture.manifest(folder)
                code, body, _ = self.picture(run, "U")
                self.assertEqual((code, body["status"]), (1, "no_results"), body)
                self.assertIsNone(body["picture_path"])
                self.assertEqual(body["also_written"], [])
                self.assertEqual(fixture.manifest(folder), before)
                self.assertEqual(list(folder.rglob("*.png")), [])
                self.assert_no_lock(run)

    def test_unknown_run_and_unknown_project(self):
        code, body, _ = self.picture("nope_run", "U")
        self.assertEqual((code, body["status"]), (1, "unknown_run"), body)
        code, body, _ = self.door(["nope_project", "rt", "--results", "--field", "U", "--picture", "--json"])
        self.assertEqual((code, body["status"]), (1, "unknown_project"), body)
        code, body, _ = self.door(["--picture", "--json"])
        self.assertEqual((code, body["status"]), (1, "unknown_project"), body)

    def test_the_marker_of_a_run_not_completed_is_solve_failed(self):
        workspace, mbeam = self.copy_of_workspace("marker")
        folder = self.run_dir("rt", mbeam)
        run_layout.solve_failed_file(run_layout.results_dir(folder)).write_text("ended by a test\n", encoding="utf-8")
        before = fixture.manifest(folder)
        code, body, _ = self.picture("rt", "U", workspace=workspace)
        self.assertEqual((code, body["status"]), (1, "solve_failed"), body)
        self.assertIn("ended by a test", body["message"])
        self.assertEqual(fixture.manifest(folder), before)
        self.assert_no_lock("rt", mbeam)

    def test_a_run_locked_by_another_process_is_locked_and_nothing_is_written(self):
        folder = self.run_dir("rh")
        holder = subprocess.Popen([sys.executable, "-c", HOLDER.format(root=str(ROOT), run=str(folder))],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=str(ROOT))
        try:
            self.assertEqual(holder.stdout.readline().strip(), b"held")
            before = fixture.manifest(folder)
            code, body, _ = self.picture("rh", "U_x")
            self.assertEqual((code, body["status"]), (1, "locked"), body)
            self.assertIsNone(body["picture_path"])
            self.assertEqual(body["also_written"], [])
            self.assertEqual(fixture.manifest(folder), before, "a locked run was written into")
            self.assertFalse(run_layout.picture_file(folder, "U_x").exists())
        finally:
            holder.stdin.close()
            holder.wait(60)
            holder.stdout.close()
        self.assert_no_lock("rh")
        code, body, _ = self.picture("rh", "U_x")
        self.assertEqual((code, body["status"]), (0, "ok"), body)
        self.assert_no_lock("rh")

    def test_an_increment_the_run_does_not_hold_is_error(self):
        code, body, _ = self.picture("rt", "U", "--increment", "99")
        self.assertEqual((code, body["status"]), (1, "error"), body)
        self.assertIn("99", body["message"])
        self.assertFalse(run_layout.picture_file(self.run_dir("rt"), "U", 99).exists())
        self.assert_no_lock("rt")


# --------------------------------------------------------------------------- the command line
class CommandLine(_Door):
    def test_picture_without_json_is_a_usage_error_that_names_the_screenshot_route(self):
        folder = self.run_dir("rt")
        before = fixture.manifest(folder)
        done = _gm12d_cases.start(self.workspace, _gm12d_cases.FEA,
                                  ["view-picture", PROJECT, "rt", "--results", "--field", "U", "--picture"],
                                  timeout=LIMIT)
        self.assertEqual(done.returncode, 2, done.stderr.decode("utf-8", "replace")[-1500:])
        self.assertIn("--screenshot FILE", " ".join(done.stderr.decode("utf-8").split()))
        self.assertNotIn(b'"status"', done.stdout)
        self.assertEqual(fixture.manifest(folder), before)

    def test_picture_with_screenshot_is_a_usage_error_and_no_file_is_written(self):
        stray = W["tmp"] / "never_written.png"
        folder = self.run_dir("rt")
        before = fixture.manifest(folder)
        code, body, _ = self.picture("rt", "U", "--screenshot", str(stray))
        self.assertEqual((code, body["status"]), (2, "usage_error"), body)
        self.assertIn("--screenshot FILE", body["message"])
        self.assertFalse(stray.exists())
        self.assertEqual(fixture.manifest(folder), before)

    def test_a_shortened_picture_word_does_not_select_the_door(self):
        done = _gm12d_cases.start(self.workspace, _gm12d_cases.FEA,
                                  ["view", PROJECT, "rt", "--results", "--field", "U", "--pict", "--json"],
                                  timeout=LIMIT)
        body = json.loads(done.stdout.decode("utf-8"))
        self.assertEqual((done.returncode, body["status"]), (2, "usage_error"), body)
        self.assertEqual(list(body), list(view_json.KEYS), "the report body answers: --picture was not written")

    def test_json_with_results_alone_is_still_the_usage_error_of_the_report_body(self):
        done = _gm12d_cases.start(self.workspace, _gm12d_cases.FEA,
                                  ["view", PROJECT, "rt", "--results", "--json"], timeout=LIMIT)
        body = json.loads(done.stdout.decode("utf-8"))
        self.assertEqual((done.returncode, body["status"]), (2, "usage_error"), body)
        self.assertEqual(list(body), list(view_json.KEYS))

    def test_the_human_route_is_as_it_was(self):
        """--results --field F --screenshot FILE: exit 0, the PNG at FILE, no JSON on stdout, no
        lock taken, nothing written at the place of the picture door."""
        shot = W["tmp"] / "human" / "shot.png"
        folder = self.run_dir("rh")
        pictures_before = sha_of(run_layout.results_dir(folder) / "pictures")
        done = _gm12d_cases.start(self.workspace, _gm12d_cases.FEA,
                                  ["view", PROJECT, "rh", "--results", "--field", "U", "--screenshot", str(shot)],
                                  timeout=LIMIT)
        self.assertEqual(done.returncode, 0, done.stderr.decode("utf-8", "replace")[-1500:])
        self.assertEqual(shot.read_bytes()[:8], PNG_MAGIC)
        self.assertNotIn(b'"status"', done.stdout)
        self.assertEqual(sha_of(run_layout.results_dir(folder) / "pictures"), pictures_before)
        code, body, _ = self.picture("rh", "U")
        self.assertEqual(body["status"], "ok", body)
        self.assertEqual(png_size(shot), png_size(Path(body["picture_path"])))


class WordsThatNeverReachAWindow(_Door):
    """E7 (b): one row per word. Every Gmsh, PyVista and ParaView call, the conversion and the web
    browser are replaced by a function that fails the test; none may be called."""

    def refused(self, word: str, more=()):
        from viewing import gmsh_viewer, paraview_launcher, quick_view, vtu_export

        def forbidden(*args, **kwargs):
            raise AssertionError("window or writer code was reached")

        import pyvista
        import webbrowser
        targets = [(gmsh_viewer, "view_geometry"), (gmsh_viewer, "view_mesh"), (quick_view, "quick_view"),
                   (quick_view, "render_isometric_png"), (pyvista, "Plotter"), (pyvista, "read"),
                   (paraview_launcher, "launch"), (vtu_export, "frd_to_vtu"), (webbrowser, "open"),
                   (view, "show_geometry")]
        folder = self.run_dir("rt")
        before = fixture.manifest(folder)
        patches = [mock.patch.object(owner, name, side_effect=forbidden) for owner, name in targets]
        mocks = [patch.start() for patch in patches]
        try:
            body = view.json_picture_body([str(self.mbeam), "rt", word, *more, "--field", "U", "--picture"])
        finally:
            for patch in patches:
                patch.stop()
        self.assertEqual([item.call_count for item in mocks], [0] * len(mocks),
                         f"reached: {[name for (_, name), item in zip(targets, mocks) if item.call_count]}")
        self.assertEqual(list(body), KEYS)
        self.assertIsNone(body["picture_path"])
        self.assertEqual(body["also_written"], [])
        self.assertEqual(fixture.manifest(folder), before)
        self.assert_no_lock("rt")
        return body

    def test_geometry(self):
        body = self.refused("--geometry")
        self.assertEqual((body["status"], body["exit_code"]), ("no_picture_route", 1))
        self.assertIn("--geometry", body["message"])
        self.assertIn("the geometry", body["message"])

    def test_tags(self):
        body = self.refused("--tags")
        self.assertEqual((body["status"], body["exit_code"]), ("no_picture_route", 1))
        self.assertIn("--tags", body["message"])
        self.assertIn("the tags", body["message"])

    def test_mesh(self):
        body = self.refused("--mesh")
        self.assertEqual((body["status"], body["exit_code"]), ("no_picture_route", 1))
        self.assertIn("--mesh", body["message"])
        self.assertIn("the mesh", body["message"])

    def test_report(self):
        body = self.refused("--report")
        self.assertEqual((body["status"], body["exit_code"]), ("usage_error", 2))
        self.assertIn("--report", body["message"])

    def test_paraview(self):
        body = self.refused("--paraview")
        self.assertEqual((body["status"], body["exit_code"]), ("usage_error", 2))
        self.assertIn("--paraview", body["message"])

    def test_export_vtu(self):
        body = self.refused("--export-vtu")
        self.assertEqual((body["status"], body["exit_code"]), ("usage_error", 2))
        self.assertIn("--export-vtu", body["message"])

    def test_screenshot(self):
        stray = W["tmp"] / "never_written_in_process.png"
        body = self.refused("--results", more=("--screenshot", str(stray)))
        self.assertEqual((body["status"], body["exit_code"]), ("usage_error", 2))
        self.assertIn("--screenshot", body["message"])
        self.assertFalse(stray.exists())

    def test_the_no_route_word_as_a_real_process(self):
        code, body, _ = self.door([PROJECT, "rt", "--mesh", "--picture", "--json"])
        self.assertEqual((code, body["status"]), (1, "no_picture_route"), body)


# --------------------------------------------------------------------------- a run with no VTU file
class NoVtuFile(_Door):
    def test_a_word_that_is_no_field_key_is_refused_before_any_conversion(self):
        workspace, mbeam = self.copy_of_workspace("novtu_nope")
        self.drop_vtu(mbeam, "rt")
        folder = self.run_dir("rt", mbeam)
        before = fixture.manifest(folder)
        code, body, _ = self.picture("rt", "NOPE", workspace=workspace)
        self.assertEqual((code, body["status"]), (1, "unknown_field"), body)
        self.assertIn("NOPE", body["message"])
        self.assertEqual(body["also_written"], [])
        self.assertEqual(run_layout.vtu_files(run_layout.results_dir(folder)), [], "a .vtu file was converted")
        self.assertEqual(fixture.manifest(folder), before)
        self.assert_no_lock("rt", mbeam)

    def test_the_door_converts_and_names_every_file_it_added(self):
        workspace, mbeam = self.copy_of_workspace("novtu_ok")
        dropped = self.drop_vtu(mbeam, "rh")
        folder = self.run_dir("rh", mbeam)
        code, body, _ = self.picture("rh", "U", workspace=workspace)
        self.assertEqual((code, body["status"]), (0, "ok"), body)
        added = sorted(str(path) for path in run_layout.vtu_files(run_layout.results_dir(folder)))
        self.assertTrue(added)
        self.assertEqual(body["also_written"], added)
        self.assertEqual(added, dropped, "the conversion gives the file names the solve gave")
        for path in added:
            self.assertIn(path, body["message"])
        self.assertEqual(Path(body["picture_path"]).read_bytes()[:8], PNG_MAGIC)
        self.assert_no_lock("rh", mbeam)
        # A second call finds the file: nothing more is written beside the picture.
        code, again, _ = self.picture("rh", "U", workspace=workspace)
        self.assertEqual((again["status"], again["also_written"]), ("ok", []))

    def test_a_refusal_after_the_conversion_names_the_file_too(self):
        workspace, mbeam = self.copy_of_workspace("novtu_refused")
        self.drop_vtu(mbeam, "rt")
        folder = self.run_dir("rt", mbeam)
        code, body, _ = self.picture("rt", "PEEQ", workspace=workspace)
        self.assertEqual((code, body["status"]), (1, "unknown_field"), body)
        added = sorted(str(path) for path in run_layout.vtu_files(run_layout.results_dir(folder)))
        self.assertTrue(added, "PEEQ is a field key: the door converts before it can read the fields")
        self.assertEqual(body["also_written"], added)
        self.assertIsNone(body["picture_path"])
        self.assertFalse(run_layout.picture_file(folder, "PEEQ").exists())
        self.assert_no_lock("rt", mbeam)


class RunStartRemovesThePictures(_Door):
    def test_the_pictures_are_among_the_files_a_run_start_removes(self):
        import run as run_module
        workspace, mbeam = self.copy_of_workspace("run_start")
        code, body, _ = self.picture("rt", "U", workspace=workspace)
        self.assertEqual(body["status"], "ok", body)
        folder = self.run_dir("rt", mbeam)
        picture = run_layout.picture_file(folder, "U")
        self.assertTrue(picture.is_file())
        self.assertIn(picture, run_module._earlier_solve_files(folder))
        run_module._remove_earlier_solve(mbeam, "rt", {})
        self.assertFalse(picture.exists(), "the picture of the earlier solve outlived a run start")
        self.assertEqual(list(run_layout.results_dir(folder).rglob("*.png")), [])


# --------------------------------------------------------------------------- the body and the layout
class BodyAndLayout(unittest.TestCase):
    def test_the_status_words_and_their_codes(self):
        self.assertEqual(picture_json.EXIT_CODES, STATUS_CODES)
        for word, code in view_json.EXIT_CODES.items():
            self.assertEqual(picture_json.EXIT_CODES[word], code, word)
        self.assertEqual(sorted(set(picture_json.EXIT_CODES) - set(view_json.EXIT_CODES)),
                         ["no_picture_route", "unknown_field"])
        self.assertEqual(list(picture_json.KEYS), KEYS)
        self.assertEqual(picture_json.COMMAND, "view-picture")
        self.assertEqual(picture_json.OPTION, "--picture")

    def test_every_status_has_the_same_keys_and_also_written_is_a_list(self):
        for word in STATUS_CODES:
            if word == "ok":
                continue
            body = picture_json.build_body(word, "why", also_written=["/x/a.vtu"] if word == "error" else None)
            self.assertEqual(list(body), KEYS)
            self.assertEqual(body["also_written"], ["/x/a.vtu"] if word == "error" else [])
            self.assertEqual(json.loads(picture_json.dumps(body)), body)
        ok = picture_json.build_body("ok", "done", project="p", run="r", field="U", picture_path="/x/U.png",
                                     peak=1.5, peak_unit="mm", scale=10, scale_mode="auto", increment=1,
                                     show_undeformed=True, used_saved_view=False)
        self.assertEqual(list(ok), KEYS)
        self.assertEqual((ok["peak"], ok["scale"], ok["also_written"]), (1.5, 10.0, []))

    def test_a_body_that_does_not_fit_is_not_built(self):
        with self.assertRaises(ValueError):
            picture_json.build_body("fine", "x")
        with self.assertRaises(ValueError):
            picture_json.build_body("ok", "no path")
        with self.assertRaises(ValueError):
            picture_json.build_body("no_results", "x", picture_path="/x/U.png")
        with self.assertRaises(ValueError):
            picture_json.build_body("error", "   ")
        with self.assertRaises(ValueError):
            picture_json.build_body("ok", "done", field="U", picture_path="/x/U.png", peak=float("nan"),
                                    peak_unit="mm", scale=1.0, scale_mode="true", increment=1,
                                    show_undeformed=True, used_saved_view=False)

    def test_the_place_of_the_picture(self):
        folder = Path("/w/projects/p/runs/r")
        self.assertEqual(run_layout.picture_file(folder, "S_Mises"), folder / "results" / "pictures" / "S_Mises.png")
        self.assertEqual(run_layout.picture_file(folder, "U", 3), folder / "results" / "pictures" / "U_inc3.png")
        self.assertNotEqual(run_layout.picture_file(folder, "U").parent, run_layout.report_dir(folder))
        self.assertNotEqual(run_layout.picture_file(folder, "U"), run_layout.render_file(folder, "U", "r"))

    def test_the_cli_door_answers_its_own_refusal_in_the_picture_body(self):
        import contextlib
        import io

        import cli
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.view_json_command(["--results", "--picture"])
        body = json.loads(out.getvalue())
        self.assertEqual((code, body["status"], list(body)), (1, "unknown_project", KEYS))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.view_json_command(["--report"])
        self.assertEqual(list(json.loads(out.getvalue())), list(view_json.KEYS))


# --------------------------------------------------------------------------- the tool
class TheTool(_Door):
    def call(self, arguments: dict, started=None):
        with mock.patch.dict(os.environ, {"FEA_WORKSPACE": str(self.workspace), "FEA_NO_GUI": "1"}):
            if started is None:
                return tools.call(TOOL, arguments)
            with mock.patch.object(runner, "_start_and_wait", side_effect=AssertionError("a process was started")) as wait:
                answer = tools.call(TOOL, arguments)
            started.append(wait.call_count)
            return answer

    def test_the_table_and_the_schema_hold_no_file_or_folder_parameter(self):
        entry = coverage.load()["view-picture"]
        self.assertEqual(entry["tool"], TOOL)
        self.assertIn(TOOL, tools.WRITING_TOOLS)
        self.assertIs(entry["writes"], True)
        self.assertEqual(entry["path_keys"], ["picture_path"])
        self.assertEqual({word: spec["exit_code"] for word, spec in entry["statuses"].items()}, STATUS_CODES)
        self.assertEqual({name: spec["type"] for name, spec in entry["parameters"].items()},
                         {"project": "project", "run": "run", "field": "field_key", "increment": "positive_int",
                          "scale": "report_scale", "no_undeformed": "flag"})
        report = coverage.load()["view"]["parameters"]
        for name in ("increment", "scale", "no_undeformed"):
            self.assertEqual(entry["parameters"][name], report[name], name)
        schema = tools.input_schema(entry)
        self.assertEqual(sorted(schema["properties"]), ["field", "increment", "no_undeformed", "project", "run", "scale"])
        self.assertEqual(schema["required"], ["project", "run", "field"])
        self.assertIs(schema["additionalProperties"], False)
        words = [item for item in entry["argv"] if type(item) is str]
        self.assertEqual(words, ["view-picture", "--results", "--picture", "--json"])
        self.assertNotIn("--screenshot", json.dumps(entry["argv"]))

    def test_a_call_that_gives_a_file_or_a_folder_is_refused_and_no_process_is_started(self):
        for name in ("path", "file", "screenshot", "folder", "output", "picture_path"):
            with self.subTest(name=name):
                started = []
                answer = self.call({"project": PROJECT, "run": "rt", "field": "U",
                                    name: str(W["tmp"] / "x.png")}, started)
                self.assertEqual((answer["status"], answer["exit_code"], started), ("refused", None, [0]), answer)
        self.assertFalse((W["tmp"] / "x.png").exists())

    def test_a_field_that_has_not_the_form_of_a_field_key_starts_no_process(self):
        for field in ("U,S_Mises", "../../x", "/x/y.png", "U y", "", "--screenshot", 5, None, ["U"], True):
            with self.subTest(field=field):
                started = []
                answer = self.call({"project": PROJECT, "run": "rt", "field": field}, started)
                self.assertEqual((answer["status"], started), ("refused", [0]), answer)
        started = []
        answer = self.call({"project": PROJECT, "run": "rt"}, started)
        self.assertEqual((answer["status"], started), ("refused", [0]), answer)

    def test_the_path_of_the_picture_stands_in_the_answer(self):
        for run in ("rt", "rh"):
            with self.subTest(run=run):
                answer = self.call({"project": PROJECT, "run": run, "field": "S_max", "no_undeformed": True})
                self.assertEqual((answer["status"], answer["exit_code"]), ("ok", 0), answer)
                data = answer["data"]
                self.assertEqual(list(data), KEYS)
                expected = os.path.realpath(run_layout.picture_file(self.run_dir(run), "S_max"))
                self.assertEqual(data["picture_path"], expected)
                self.assertEqual(answer["paths"], {"picture_path": expected})
                self.assertEqual(Path(expected).read_bytes()[:8], PNG_MAGIC)
                self.assertEqual((data["field"], data["peak_unit"], data["show_undeformed"]), ("S_max", "MPa", False))
                self.assert_no_lock(run)

    def test_an_unknown_field_through_the_tool_is_the_doors_word(self):
        folder = self.run_dir("rt")
        before = fixture.manifest(folder)
        answer = self.call({"project": PROJECT, "run": "rt", "field": "NOPE"})
        self.assertEqual((answer["status"], answer["exit_code"]), ("error", 1), answer)
        self.assertEqual(answer["data"]["status"], "unknown_field")
        self.assertIn("NOPE", answer["data"]["message"])
        self.assertIn("NOPE", answer["summary"])
        self.assertEqual(answer["paths"], {})
        self.assertEqual(fixture.manifest(folder), before)

    def test_the_description_names_what_has_no_picture_without_a_window(self):
        text = tools.DESCRIPTIONS[TOOL]
        self.assertTrue(text.startswith("WRITES."))
        self.assertIn("NO picture without a window exists for the mesh, the tags or the geometry", text)
        for word in ("results/pictures/<field>.png", "data.picture_path", "data.also_written", "unknown_field",
                     "'locked'", "No argument names a file or a folder"):
            self.assertIn(word, text)
        self.assertEqual(tools.TOOL_ORDER[-2], TOOL)     # [-1] before GM.20.2.c: start_determinism_check


if __name__ == "__main__":
    unittest.main()
