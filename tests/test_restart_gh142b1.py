"""
G-H.14.2.b1: after a run is started again, nothing of the EARLIER solve reads as this run's.

run.run has ONE start order: (0) a run that can never be started is refused with nothing changed;
(1) the earlier run_summary.txt is removed; (2) the marker of a run not completed is written
(results/SOLVE_FAILED.txt, first line "RUN NOT COMPLETED: ..."); (3) the stop record is removed;
(4) every file under results/ and report/ is removed, but the marker and view_settings.json. The
marker is removed only after the results of a completed solve were saved. The marks "solved" and
"report" need that no marker stands; `fea view`, `fea open-report`, the menu's View results and the
reaction probe read the marker first.

Cases T1 to T9, T11 and T12 of the leaf's plan. NO solver and NO mesher is started. The "solved"
run is hand-made (invented files under the layout's names). Where the core of a run must reach the
solve call, stand_in_core runs the REAL run._run_core with the mesh state, the resource check, the
model build and the reading of results replaced; the solver is then a small shell script (it
sleeps, or it ends with status 7) or solve_runner.solve itself is replaced (a solve that completes).
What no test here reaches: a real solve on a real mesh (the Tester's owed rows).

Run with:
    python -m unittest tests.test_restart_gh142b1 -v
"""

import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import cli
import run as run_module
import view
from core import resource_policy, run_layout
from core.logging_setup import PipelineError
from postprocessing import run_summary
from solving import solve_runner
from tagging import run_record
from tools import reaction_probe

from tests import _project_builder as beam

PIPELINE = Path(__file__).resolve().parents[1]
L = "RUN NOT COMPLETED:"
SECOND_LINE = "Result and report files of an earlier solve, if any, are removed at that start."
FIXED_LINE = ("Nothing of this run is shown or converted until a solve completes. If the run is "
              "still solving, wait for it; otherwise run the analysis again.")
EARLIER_SUMMARY = "RUN SUMMARY\nStatus      : COMPLETED - result trusted\nExit code   : 0\n"
EARLIER_LOG = ("solver: /earlier/ccx\nexit status: 0\nelapsed seconds: 2.0\npeak memory MB: 11.0\n"
               "memory figure: earlier\nmemory passes: 1\n")
END = "stand-in: the core of the run ends here, after the results were saved"

SLEEPER = '#!/bin/sh\necho $$ > "$0.pid"\nexec sleep 600\n'
STATUS_7 = '#!/bin/sh\necho partial > "$2.frd"\nexit 7\n'


def earlier_solve(project: Path, run: str) -> dict:
    """Hand-make what a solved run with a report holds. Returns {path: text} of the files a new
    start must remove; the mesh, the saved view and the earlier summary are written too."""
    run_dir = run_layout.run_root(project, run)
    res = run_layout.results_dir(run_dir)
    job = run_layout.jobname(project, run)
    frd = run_layout.frd_file(res, job)
    files = {
        run_layout.inp_file(res, job): "*NODE\n", frd: "earlier frd\n",
        run_layout.sta_file(res, job): "sta\n", run_layout.cvg_file(res, job): "cvg\n",
        run_layout.solver_log_file(res, job): EARLIER_LOG,
        run_layout.parsed_results_file(res): "earlier npz\n",
        run_layout.pipeline_log_file(run_dir, run): "earlier pipeline log\n",
        run_layout.vtu_for_frd(frd): "<VTKFile/>\n",
        run_layout.results_summary_file(res): "earlier summary.txt\n",
        run_layout.equilibrium_file(res): "earlier equilibrium\n",
        run_layout.validation_file(res): "earlier validation\n",
        run_layout.report_file(run_dir, run): "<html>EARLIER REPORT</html>\n",
        run_layout.report_data_file(run_dir, run): "{}\n",
        run_layout.render_whole_file(run_dir, run): "png\n",
    }
    others = {
        run_layout.mesh_file(run_dir): "hand-made mesh\n",
        run_layout.mesh_state_file(run_dir): "{}\n",
        run_layout.view_settings_file(run_dir): '{"saved": "view"}\n',
        run_layout.summary_file(run_dir): EARLIER_SUMMARY,
    }
    for path, text in {**files, **others}.items():
        run_layout.ensure_parent(path).write_text(text, encoding="utf-8")
    return files


def all_bytes(folder: Path) -> dict:
    return {str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def untouched(run_dir: Path) -> dict:
    """The bytes of what a run start never touches: mesh/, setup/, run_config.py, the saved view."""
    kept = {}
    for folder in (run_layout.mesh_dir(run_dir), run_layout.setup_dir(run_dir)):
        kept.update({str(folder / k): v for k, v in all_bytes(folder).items()})
    for path in (run_layout.config_file(run_dir), run_layout.view_settings_file(run_dir)):
        kept[str(path)] = path.read_bytes()
    return kept


@contextlib.contextmanager
def stand_in_core(project: Path, run: str, solver: Path | None = None, solve=None):
    """The REAL run._run_core up to and past the solve call, with no mesher and no CalculiX: the
    mesh state, the mesh check, the resource check, the model and the reading of results are
    stand-ins; the core ends with PipelineError(END) at the equilibrium check, AFTER
    frd_parser.save_results returned. solver: a script in the solver's place (solve_runner.solve is
    real). solve: a function in the place of solve_runner.solve."""
    from meshing import mesh_run_state, mesh_state
    from postprocessing import clean_stress, equilibrium, frd_parser
    from solving import pygccx_builder

    res = run_layout.results_dir(run_layout.run_root(project, run))
    job = run_layout.jobname(project, run)
    model = mock.MagicMock()
    model.ccx_path = str(solver) if solver is not None else "/no/solver"
    model.write_ccx_input_file.side_effect = lambda: run_layout.ensure_parent(
        run_layout.inp_file(res, job)).write_text("*NODE\n", encoding="utf-8")
    model.mesh.get_node_set_by_name.return_value.ids = [1, 2]

    @contextlib.contextmanager
    def create_model(**kwargs):
        yield model

    preflight = mock.Mock(nodes=10, overrides=[], time_limit_s=None, budget_bytes=None)
    preflight.summary.return_value = "Resource check: stand-in"

    def save_results(parsed, results_dir, **kwargs):
        run_layout.ensure_parent(run_layout.parsed_results_file(results_dir)).write_text(
            "new npz\n", encoding="utf-8")

    patches = [
        mock.patch.object(mesh_run_state, "load_state",
                          return_value={"element_size": 5.0, "mesher_type": "tet"}),
        mock.patch.object(mesh_state, "check_mesh_current", return_value=(True, "")),
        mock.patch.object(resource_policy, "preflight_for_run", return_value=preflight),
        mock.patch.object(pygccx_builder, "create_model", side_effect=create_model),
        mock.patch.object(pygccx_builder, "load_mesh_into_model"),
        mock.patch.object(pygccx_builder, "build_model", return_value=mock.MagicMock()),
        mock.patch.object(frd_parser, "parse_frd", return_value={}),
        mock.patch.object(clean_stress, "compute_clean_stress", return_value=None),
        mock.patch.object(clean_stress, "clean_stress_report", return_value="clean stress: stand-in"),
        mock.patch.object(run_module, "_result_facts", return_value=None),
        mock.patch.object(frd_parser, "save_results", side_effect=save_results),
        mock.patch.object(equilibrium, "check_equilibrium", side_effect=PipelineError(END)),
    ]
    if solve is not None:
        patches.append(mock.patch.object(solve_runner, "solve", side_effect=solve))
    with contextlib.ExitStack() as stack:
        for patch in patches:
            stack.enter_context(patch)
        yield


def child_main(project: str, run: str, solver: str) -> None:
    """The child of T1: a run whose solver is the sleeping stand-in."""
    with stand_in_core(Path(project), run, solver=Path(solver)):
        run_module.run(Path(project), run, export_vtu=False, quiet=True)


class _Base(unittest.TestCase):
    material = "ss304"

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.projects = Path(self._tmp.name).resolve()
        self.project = beam.make_project(self.projects)                 # "beamcopy"
        self.run_dir = beam.write_run(self.project, "r1", material=self.material)
        self.res = run_layout.results_dir(self.run_dir)
        self.job = run_layout.jobname(self.project, "r1")
        self.marker = run_layout.solve_failed_file(self.res)
        self.earlier = earlier_solve(self.project, "r1")
        self.kept = untouched(self.run_dir)

    def script(self, text: str) -> Path:
        path = self.projects / "stand_in_solver.sh"
        path.write_text(text, encoding="utf-8")
        path.chmod(0o755)
        return path

    def start(self, record=None, run="r1", quiet=True):
        """run.run with its human text caught. Returns (the exception or None, stdout, stderr)."""
        out, err, caught = io.StringIO(), io.StringIO(), None
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                run_module.run(self.project, run, export_vtu=False, quiet=quiet, record=record)
            except Exception as exc:  # noqa: BLE001 - the test looks at it
                caught = exc
        return caught, out.getvalue(), err.getvalue()

    def fea(self, argv):
        raw = io.BytesIO()
        out = io.TextIOWrapper(raw, encoding="utf-8")
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), contextlib.redirect_stdout(out):
            code = cli.main(argv)
            out.flush()
        return code, raw.getvalue().decode("utf-8")

    def marks(self, run="r1"):
        code, out = self.fea(["list", "--json"])
        self.assertEqual(code, 0, out)
        runs = [r for p in json.loads(out)["projects"] for r in p["runs"] if r["name"] == run]
        self.assertEqual(len(runs), 1, out)
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects):
            self.assertEqual(cli.run_marks("beamcopy", run), runs[0]["marks"])
        return runs[0]["marks"]

    def assert_marker_L(self):
        lines = self.marker.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 2, lines)
        self.assertRegex(lines[0], r"^RUN NOT COMPLETED: this run was started at \d{4}-\d\d-\d\d "
                                   r"\d\d:\d\d:\d\d and has not completed a solve since\.$")
        self.assertEqual(lines[1], SECOND_LINE)

    def assert_earlier_gone(self, but=()):
        left = [str(p) for p in self.earlier if p.exists() and p not in but]
        self.assertEqual(left, [])

    def assert_untouched(self):
        self.assertEqual(untouched(self.run_dir), self.kept)


class FixtureTests(_Base):
    def test_the_hand_made_solved_run_carries_the_four_marks(self):
        self.assertEqual(self.marks(), ["meshed", "solved", "summary", "report"])
        self.assertFalse(self.marker.exists())


class KilledTests(_Base):
    def test_t1_a_start_killed_while_the_stand_in_solver_sleeps(self):
        solver = self.script(SLEEPER)
        pid_file = Path(str(solver) + ".pid")
        code = ("import sys; from tests import test_restart_gh142b1 as t; "
                "t.child_main(sys.argv[1], sys.argv[2], sys.argv[3])")
        child = subprocess.Popen(
            [sys.executable, "-c", code, str(self.project), "r1", str(solver)], cwd=str(PIPELINE),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            env={**os.environ, "FEA_NO_GUI": "1"})
        guard = threading.Timer(120, child.kill)         # never a child left behind
        guard.start()
        try:
            deadline = time.monotonic() + 90
            while not pid_file.is_file() or not pid_file.read_text().strip():
                if child.poll() is not None or time.monotonic() > deadline:
                    child.kill()
                    self.fail(f"the stand-in solver was never started:\n{child.communicate()[1]}")
                time.sleep(0.05)
            child.kill()                                 # SIGKILL on POSIX: no finally runs
            child.wait(timeout=30)
        finally:
            guard.cancel()
            if child.poll() is None:
                child.kill()
                child.wait(timeout=30)
            child.stdout.close()
            child.stderr.close()
            if pid_file.is_file() and pid_file.read_text().strip():
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.kill(int(pid_file.read_text().strip()), signal.SIGKILL)   # the sleeping stand-in
        self.assertNotEqual(child.returncode, 0)
        self.assert_marker_L()
        self.assertEqual(self.marks(), ["meshed"])
        self.assert_earlier_gone(but=(run_layout.inp_file(self.res, self.job),
                                      run_layout.pipeline_log_file(self.run_dir, "r1")))
        # the two names this run wrote anew are not the earlier files
        self.assertNotEqual(run_layout.pipeline_log_file(self.run_dir, "r1").read_text(encoding="utf-8"),
                            "earlier pipeline log\n")
        self.assertFalse(run_layout.report_file(self.run_dir, "r1").exists())
        self.assertEqual(run_layout.frd_files(self.res), [])
        self.assert_untouched()


class RefusedBeforeTheSolveTests(_Base):
    material = "no_such_material"

    def test_t2_a_start_refused_before_the_solve_leaves_the_marker(self):
        caught, out, _ = self.start(quiet=False)      # --quiet keeps the line on screen; its log takes errors only
        self.assertIsInstance(caught, PipelineError)
        self.assertIn("no_such_material", str(caught))
        self.assert_marker_L()
        self.assertEqual(self.marks(), ["meshed", "summary"])
        self.assert_earlier_gone(but=(run_layout.pipeline_log_file(self.run_dir, "r1"),))
        self.assert_untouched()
        # 14 files stood; the run's own pipeline log is removed too and is not counted (every start writes it anew)
        said = "13 files of the earlier solve were removed; to keep results, copy the run and solve the copy"
        self.assertEqual(len(self.earlier), 14)
        self.assertIn(said, out)
        self.assertIn(said, run_layout.pipeline_log_file(self.run_dir, "r1").read_text(encoding="utf-8"))

    def test_a_second_refused_start_says_nothing_of_removed_files(self):
        self.start(quiet=False)
        caught, out, _ = self.start(quiet=False)      # only the marker and the pipeline log stood
        self.assertIsInstance(caught, PipelineError)
        self.assertNotIn("of the earlier solve", out)
        self.assert_marker_L()

    def test_t3_a_second_run_that_was_not_started_keeps_its_four_marks(self):
        beam.write_run(self.project, "r2")
        earlier_solve(self.project, "r2")
        before = all_bytes(run_layout.run_root(self.project, "r2"))
        self.start()
        self.assertEqual(self.marks("r2"), ["meshed", "solved", "summary", "report"])
        self.assertEqual(all_bytes(run_layout.run_root(self.project, "r2")), before)

    def test_t8_an_earlier_failed_solve_then_a_refused_start(self):
        self.marker.write_text("CalculiX exited with status 7 (the earlier failure)\n", encoding="utf-8")
        self.assertEqual(self.marks(), ["meshed", "summary"])          # a failed solve is not "solved"
        self.start()
        self.assert_marker_L()
        self.assertNotIn("status 7", self.marker.read_text(encoding="utf-8"))
        self.assert_earlier_gone(but=(run_layout.pipeline_log_file(self.run_dir, "r1"),))
        self.assertEqual(run_layout.frd_files(self.res), [])

    def test_t9_delete_run_shows_the_same_marks_as_fea_list(self):
        beam.write_run(self.project, "r2")
        earlier_solve(self.project, "r2")
        self.start()
        seen = {}

        def choose(title, options, *args, **kwargs):
            seen.update(dict(options))
            return None

        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), \
                mock.patch.object(cli, "choose", side_effect=choose), \
                contextlib.redirect_stdout(io.StringIO()):
            cli.delete_run_menu("beamcopy")
        self.assertEqual(seen["r1"], "r1   (" + ", ".join(self.marks("r1")) + ")")
        self.assertEqual(seen["r2"], "r2   (" + ", ".join(self.marks("r2")) + ")")
        self.assertEqual(seen["r2"], "r2   (meshed, solved, summary, report)")


class DoorTests(_Base):
    """T6: after a start that reached no solve the marker stands; files are put back by hand beside
    it (what a deletion that failed would leave) and every door still reads the marker first."""
    material = "no_such_material"

    def setUp(self):
        super().setUp()
        self.start()
        frd = run_layout.frd_file(self.res, self.job)
        for path, text in ((frd, "left frd\n"), (run_layout.vtu_for_frd(frd), "<VTKFile/>\n"),
                           (run_layout.report_file(self.run_dir, "r1"), "<html>LEFT</html>\n")):
            run_layout.ensure_parent(path).write_text(text, encoding="utf-8")
        self.first = self.marker.read_text(encoding="utf-8").splitlines()[0]
        self.before = all_bytes(self.run_dir)

    def test_t6_the_marks_stay_off_beside_files_that_stand(self):
        self.assertEqual(self.marks(), ["meshed", "summary"])

    def test_t6_fea_view_refuses_on_every_route_that_reads_results(self):
        for words in (["--results"], ["--report", "--no-open"], ["--export-vtu"]):
            with self.subTest(words), contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(view.SolveFailed) as ctx:
                    view.main([str(self.project), "r1", *words])
                text = str(ctx.exception)
                self.assertTrue(text.startswith(self.first), text)
                self.assertTrue(text.startswith(L))
                self.assertTrue(text.endswith(FIXED_LINE), text)
                self.assertNotIn(str(self.run_dir), text)            # the marker's text, no path before it
        self.assertEqual(all_bytes(self.run_dir), self.before)

    def test_t6_fea_view_as_a_process_ends_non_zero_with_the_marker_text(self):
        done = subprocess.run(
            [sys.executable, "view.py", str(self.project), "r1", "--export-vtu"], cwd=str(PIPELINE),
            capture_output=True, text=True, timeout=120, env={**os.environ, "FEA_NO_GUI": "1"})
        self.assertNotEqual(done.returncode, 0)
        shown = done.stdout + done.stderr
        self.assertIn(self.first, shown)
        self.assertIn(FIXED_LINE, shown)
        self.assertNotIn(".vtu", shown)
        self.assertEqual(all_bytes(self.run_dir), self.before)

    def test_t6_the_json_report_route_answers_solve_failed_with_the_marker_text(self):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            body = view.json_body([str(self.project), "r1", "--report"])
        self.assertEqual((body["status"], body["exit_code"]), ("solve_failed", 1))
        self.assertTrue(body["message"].startswith(self.first), body["message"])
        self.assertEqual(all_bytes(self.run_dir), self.before)

    def test_t6_open_report_refuses_beside_a_report_that_stands(self):
        opened = []
        with mock.patch.dict(os.environ, {"FEA_NO_GUI": ""}), \
                mock.patch("webbrowser.open", side_effect=lambda uri: opened.append(uri) or True):
            code, out = self.fea(["open-report", "beamcopy", "r1"])
        self.assertEqual(code, 1)
        self.assertEqual(opened, [])
        self.assertIn(self.first, out)
        self.assertIn(FIXED_LINE, out)
        self.assertNotIn("Opened", out)
        self.assertEqual(all_bytes(self.run_dir), self.before)

    def test_t6_the_menu_view_results_reads_the_marker_before_a_vtu_that_stands(self):
        from viewing import vtu_export
        self.assertTrue(vtu_export.list_increments(self.res, self.job))    # a .vtu of this run stands
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), contextlib.redirect_stdout(out):
            self.assertIsNone(cli._ensure_vtu("beamcopy", "r1"))
        self.assertIn(self.first, out.getvalue())
        self.assertIn(FIXED_LINE, out.getvalue())
        self.assertEqual(all_bytes(self.run_dir), self.before)

    def test_the_tags_of_a_run_not_completed_may_be_edited(self):
        run_record.refuse_tag_edit_if_results(self.run_dir)                # no raise: one rule
        self.marker.unlink()
        with self.assertRaises(PipelineError):
            run_record.refuse_tag_edit_if_results(self.run_dir)


class StartRefusedTests(_Base):
    def test_t7_a_marker_that_cannot_be_written_refuses_the_start(self):
        before = all_bytes(self.run_dir)
        real = Path.write_text

        def write_text(path, *args, **kwargs):
            if path == self.marker:
                raise PermissionError(13, "Permission denied", str(path))
            return real(path, *args, **kwargs)

        with mock.patch.object(run_module, "_run_core") as core, \
                mock.patch.object(Path, "write_text", autospec=True, side_effect=write_text):
            caught, _, err = self.start(record := {})
        self.assertIsInstance(caught, PipelineError)
        self.assertIn(str(self.marker), str(caught))
        self.assertIn("could not be written", str(caught))
        self.assertIn("The run_summary.txt of the earlier run was removed; nothing else of the run "
                      "was changed.", str(caught))
        core.assert_not_called()
        before.pop(str(run_layout.summary_file(self.run_dir).relative_to(self.run_dir)))
        self.assertEqual(all_bytes(self.run_dir), before)        # nothing but the earlier summary
        self.assertNotIn("_summary_path", record)
        self.assertEqual(self.marks(), ["meshed", "solved", "report"])

    def test_t7_files_that_cannot_be_deleted_refuse_the_start_and_are_named(self):
        npz = run_layout.parsed_results_file(self.res)
        inp = run_layout.inp_file(self.res, self.job)
        real = Path.unlink

        def unlink(path, *args, **kwargs):
            if path in (npz, inp):
                raise PermissionError(13, "Permission denied", str(path))
            return real(path, *args, **kwargs)

        with mock.patch.object(run_module, "_run_core") as core, \
                mock.patch.object(Path, "unlink", autospec=True, side_effect=unlink):
            caught, _, _ = self.start()
        self.assertIsInstance(caught, PipelineError)
        core.assert_not_called()
        text = str(caught)
        self.assertEqual(len(text.splitlines()), 1)                      # ONE line
        self.assertIn("This run was not started: 2 files of the earlier solve could not be removed", text)
        self.assertIn(str(npz), text)
        self.assertIn(str(inp), text)
        self.assert_marker_L()
        self.assert_earlier_gone(but=(npz, inp))                         # it went on past them
        self.assertEqual(self.marks(), ["meshed"])
        self.assert_untouched()
        # the reaction probe: the .npz and the ONE .inp are left, the marker stands
        answer = reaction_probe.probe(self.project, "r1", "FIXED_END")
        self.assertEqual((answer["status"], answer["reason"]), ("refused", "no_results"))
        self.assertIn(self.marker.read_text(encoding="utf-8").splitlines()[0], answer["message"])

    def test_the_control_run_read_of_the_validator_refuses_on_the_marker(self):
        import numpy as np
        from postprocessing import validation
        npz = run_layout.parsed_results_file(self.res)
        np.savez(npz, node_ids=np.array([1, 2]))
        self.assertIsNotNone(validation._load_control_run_results(self.project, "r1"))
        self.marker.write_text(f"{L} hand-made\n", encoding="utf-8")
        self.assertIsNone(validation._load_control_run_results(self.project, "r1"))


class NeverStartedTests(_Base):
    def test_t11_a_run_of_the_old_layout_holds_every_byte(self):
        (self.run_dir / "mesh.msh").write_text("old layout\n", encoding="utf-8")
        before = all_bytes(self.run_dir)
        with mock.patch.object(run_module, "_run_core") as core:
            caught, _, _ = self.start(record := {})
        self.assertIsInstance(caught, PipelineError)
        self.assertEqual(str(caught), run_layout.old_layout_message(self.run_dir))
        core.assert_not_called()
        self.assertEqual(all_bytes(self.run_dir), before)
        self.assertFalse(self.marker.exists())
        self.assertNotIn("_summary_path", record)

    def test_t11_a_run_without_its_manifest_holds_every_byte(self):
        run_layout.manifest_file(self.run_dir).unlink()
        before = all_bytes(self.run_dir)
        with mock.patch.object(run_module, "_run_core") as core:
            caught, _, _ = self.start(record := {})
        self.assertIsInstance(caught, PipelineError)
        self.assertIn("no tag manifest", str(caught))
        core.assert_not_called()
        self.assertEqual(all_bytes(self.run_dir), before)
        self.assertFalse(self.marker.exists())
        self.assertNotIn("_summary_path", record)


    def test_c1_a_results_or_report_folder_that_is_a_link_is_refused_and_the_outside_file_stands(self):
        for what, folder in (("results", self.res), ("report", run_layout.report_dir(self.run_dir))):
            with self.subTest(folder=what):
                outside = self.projects / f"outside_{what}"
                folder.rename(outside)                       # the earlier files now live OUTSIDE the run
                (outside / "deep").mkdir()
                (outside / "deep" / "X.txt").write_text("a file outside the run folder\n", encoding="utf-8")
                folder.symlink_to(outside, target_is_directory=True)
                before_run = all_bytes(self.run_dir)
                before_outside = all_bytes(outside)
                listing = sorted(str(p) for p in self.run_dir.rglob("*"))
                with mock.patch.object(run_module, "_run_core") as core:
                    caught, _, _ = self.start(record := {})
                self.assertIsInstance(caught, PipelineError)
                self.assertEqual(str(caught), run_module.LINKED_FOLDER_LINE.format(what=what, path=folder))
                core.assert_not_called()
                self.assertEqual(all_bytes(outside), before_outside)        # the outside files stand
                self.assertEqual(all_bytes(self.run_dir), before_run)       # nothing of the run changed
                self.assertEqual(sorted(str(p) for p in self.run_dir.rglob("*")), listing)
                self.assertTrue(folder.is_symlink())
                self.assertTrue(run_layout.summary_file(self.run_dir).is_file())   # step (1) was not reached
                self.assertNotIn("_summary_path", record)
                folder.unlink()                              # back to a real folder for the next subtest
                outside.rename(folder)


class SolveTests(_Base):
    def test_t4_t12_a_solve_that_completes_removes_the_marker_and_gets_the_earlier_time(self):
        seen = {}

        def solve(model, results_dir, jobname, **kwargs):
            seen["kwargs"] = kwargs
            seen["marker"] = self.marker.read_text(encoding="utf-8")
            seen["earlier_log"] = run_layout.solver_log_file(self.res, self.job).exists()
            seen["earlier_frd"] = run_layout.frd_files(self.res)
            frd = run_layout.frd_file(results_dir, jobname)
            run_layout.ensure_parent(frd).write_text("new frd\n", encoding="utf-8")
            return frd

        with stand_in_core(self.project, "r1", solve=solve):
            caught, _, _ = self.start()
        self.assertEqual(str(caught), END)                     # the stand-in's end, after the save
        self.assertTrue(seen["marker"].startswith(L))          # the marker stood while the run solved
        self.assertEqual((seen["earlier_log"], seen["earlier_frd"]), (False, []))
        self.assertEqual(seen["kwargs"]["previous_elapsed_s"], 2.0)        # T12: read before the deletion
        self.assertFalse(self.marker.exists())                 # T4: removed after the results were saved
        self.assertEqual(self.marks(), ["meshed", "solved", "summary"])
        self.assertEqual(run_layout.frd_file(self.res, self.job).read_text(encoding="utf-8"), "new frd\n")
        self.assert_untouched()

    def test_t4_a_solve_whose_results_cannot_be_saved_leaves_the_marker(self):
        from postprocessing import frd_parser

        def solve(model, results_dir, jobname, **kwargs):
            frd = run_layout.frd_file(results_dir, jobname)
            run_layout.ensure_parent(frd).write_text("new frd\n", encoding="utf-8")
            return frd

        with stand_in_core(self.project, "r1", solve=solve), \
                mock.patch.object(frd_parser, "save_results", side_effect=PipelineError("no save")):
            caught, _, _ = self.start()
        self.assertEqual(str(caught), "no save")
        self.assert_marker_L()
        self.assertEqual(self.marks(), ["meshed", "summary"])

    def test_t12_the_time_handed_in_reaches_the_progress_line(self):
        model = mock.MagicMock()
        model.ccx_path = "/stand-in/ccx"
        inp = run_layout.inp_file(self.res, self.job)
        model.write_ccx_input_file.side_effect = lambda: inp.write_text("*NODE\n", encoding="utf-8")
        log = run_layout.solver_log_file(self.res, self.job)
        for handed, on_disk, expected in ((2.0, None, 2.0), (None, "elapsed seconds: 3.0\n", 3.0),
                                          (2.0, "elapsed seconds: 3.0\n", 2.0), (None, None, None)):
            log.unlink(missing_ok=True)
            if on_disk:
                log.write_text(on_disk, encoding="utf-8")
            with self.subTest(handed=handed, on_disk=on_disk), \
                    mock.patch.object(solve_runner, "check_solver_available", return_value="/stand-in/ccx"), \
                    mock.patch.object(solve_runner, "_run_with_elapsed_indicator",
                                      side_effect=RuntimeError("stand-in: not run")) as runner:
                extra = {} if handed is None else {"previous_elapsed_s": handed}
                with self.assertRaises(RuntimeError):
                    solve_runner.solve(model, self.res, self.job, quiet=True, **extra)
                self.assertEqual(runner.call_args.kwargs["reference_seconds"], expected)

    def test_t5_a_stand_in_solver_that_ends_with_status_7(self):
        solver = self.script(STATUS_7)
        with stand_in_core(self.project, "r1", solver=solver):
            caught, _, _ = self.start()
        self.assertIsInstance(caught, PipelineError)
        self.assertIn("7", str(caught))
        self.assertEqual(self.marker.read_text(encoding="utf-8"), str(caught) + "\n")   # as before
        self.assertNotIn(L, self.marker.read_text(encoding="utf-8"))
        self.assertTrue(run_layout.frd_file(self.res, self.job).is_file())   # a partial result file
        self.assertEqual(self.marks(), ["meshed", "summary"])               # and the run is not "solved"
        self.assertIn("exit status: 7", run_layout.solver_log_file(self.res, self.job).read_text(encoding="utf-8"))


class TextTests(unittest.TestCase):
    def test_the_fixed_texts(self):
        self.assertEqual(run_record.RUN_NOT_COMPLETED_PREFIX, L)
        self.assertEqual(run_record.NOT_SHOWN_LINE, FIXED_LINE)
        self.assertEqual(run_module.removed_line(1), "1 file of the earlier solve was removed; to keep "
                                                     "results, copy the run and solve the copy")

    def test_the_summary_words_still_hold(self):
        self.assertEqual(run_summary.STATUS_ERROR, "ERROR - run NOT completed")


if __name__ == "__main__":
    unittest.main()
