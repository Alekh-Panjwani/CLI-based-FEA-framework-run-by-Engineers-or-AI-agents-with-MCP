"""G8.2.2.c: every command that reads ONE final state meets a run with a load history (HISTORY or
CURVES in its run_config.py) and refuses it with the one line of
solving.analysis_options.history_line (PLAN.md rows 1-16 and Amendment A).

Driven in process; nothing is meshed or solved and no Gmsh mesh is built: the project is a skeleton
(core.project_files) whose runs carry a hand-made tag manifest (the fixture of
tests/test_history_settings_g822b.py). Runs:
  hu  a run of H1 (pulse and wave curves, a history), no results
  hf  a "finished" stand-in of H1: results/ with a placeholder .frd and parsed_results.npz, a saved
      report and a run_summary.txt that holds the trap number TRAP (a static result, never shown)
  hr  H1 after ONE refused `fea run` (run.run in process, the K-6 stop of G8.2.2.b): what that stop
      leaves (the marker results/SOLVE_FAILED.txt and run_summary.txt)
  s   a static run (no history), the control
  vp  a plastic run whose VALIDATION cantilever_plastic_increment names hf as its control run
Every result reader a door could reach after its guard is a stand-in that fails the test
(trap_readers), and every door is asked whether it wrote a file (listing).

Rows:
  R   run_has_history (CURVES alone, HISTORY alone, an annotated CURVES, none, an unreadable file),
      history_line, HistoryRun is no NotStaticRun, the order inside refuse_unless_static (result
      files first, then the history, then the type word: A2)
  D1  view routes (results, screenshot, report-only, report, ParaView, VTU export) on hu, hf, hr
  D2  view --report --json body: load_history, every key, increment null (except site view.py)
  D3  view-picture --json body: load_history, peak null (except site view.py)
  D4  open-report: the line before the saved-report test; the opener never called
  D5  reaction: refused, reason load_history (except site reaction_probe.py); hc and hh too
  D6  converge: StudyRefused before any mesh (except site convergence.py); start-study refused at
      once, no job record
  D7  check: load_history (except site check_solver_determinism.py), human form raises the line;
      start-check refused at once, no job record
  D8  VALIDATION_CONTROL_RUN_HAS_HISTORY at `fea presolve-check` and at `fea run` (before the mesh);
      the validators' defences (cantilever_plastic_increment and plastic_ld_validation._sibling_config)
  D9  summary: hf refused with the line (status error), hr shown as built (the marker stands), hu
      no_summary; the K-6 stop leaves the marker (PLAN A8)
  D11 the menu entries View results, Generate report, Open a saved report, Reaction, Run Summary
  C   menu Copy a run on hf: force, axis, material and large deflection each refused with
      history_options.EDIT_REFUSAL_MENU (G8.2.3.b1 A6: the menu's own line, naming Edit this run's
      values) before their own question, "Done" copies byte for byte (A3); copy-run
      --validation-force as at the parent
  MCP render_report, render_picture, reaction and run_summary through mcp_server.runner (real
      children of cli.py, no solve)

Run with:
    FEA_NO_GUI=1 python -m unittest tests.test_history_doors_g822c -v
"""

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cli
import run as run_module
import view
from core import picture_json, project_files, run_job, run_layout, run_lock, view_json
from core.logging_setup import PipelineError
from solving import analysis_options as ao
from solving import history_options as ho
from solving import presolve_checks as pc
from tests._scripted import typed
from tests.test_history_settings_g822b import BASE_TEXT, h1, listing, source_of, write_hand_run

PROJECT = "g822c"
TRAP = "12345.6789"
"""A number of the stand-in static result of hf (run_summary.txt, report): never printed by a door."""
FORBIDDEN = ("Run the analysis first", "Solve the run first", "Run the analysis once first",
             "solve it first", "No results directory", "has no solver input", "No CalculiX input file",
             "has no saved report", "not static", "modal", "buckling", "Traceback", "UNEXPECTED ERROR")
H_TEXT = source_of(h1())
VP_TEXT = ('MATERIAL = "benchmark_plastic"\n'
           'CONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]\n'
           'LOADS = [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -104.0, 0.0]}]\n'
           'ANALYSIS = {"plasticity": True}\n'
           'VALIDATION = {"case": "cantilever_plastic_increment", "role": "plastic", "target": "LOAD_FACE", '
           '"length": 400.0, "width": 20.0, "height": 20.0, "station": 20.0, "slab_half_width": 3.5, '
           '"control_run": "hf"}\n')
HUMAN_ROUTES = (
    (("--results",), view.DOOR_RESULTS),
    (("--results", "--screenshot", "SHOT"), view.DOOR_SCREENSHOT),
    (("--results", "--report-only"), view.DOOR_REPORT),
    (("--report",), view.DOOR_REPORT),
    (("--report", "--fields", "U", "--no-open"), view.DOOR_REPORT),
    (("--paraview",), view.DOOR_PARAVIEW),
    (("--export-vtu",), view.DOOR_EXPORT_VTU),
)

F = {}      # the fixture of this module


def _finished_stand_in(project: Path, run: str) -> None:
    """The files of a solved static run, by hand: placeholders only (a door that reads one fails)."""
    run_dir = run_layout.run_root(project, run)
    results = run_layout.results_dir(run_dir)
    jobname = run_layout.jobname(project, run)
    run_layout.ensure_parent(run_layout.frd_file(results, jobname)).write_text("placeholder\n", encoding="utf-8")
    run_layout.ensure_parent(run_layout.parsed_results_file(results)).write_bytes(b"placeholder")
    run_layout.ensure_parent(run_layout.report_file(run_dir, run)).write_text(
        f"<html><body>Max displacement {TRAP} mm</body></html>\n", encoding="utf-8")
    run_layout.ensure_parent(run_layout.summary_file(run_dir)).write_text(
        f"Status : COMPLETED - result trusted\nMax displacement : {TRAP} mm\n", encoding="utf-8")


def _refused_run(project: Path, run: str) -> None:
    """ONE `fea run` of a history run, in process (the K-6 stop of G8.2.2.b): no mesh is looked at."""
    from meshing import mesh_run_state

    def no_mesh_read(*args, **kwargs):
        raise AssertionError("mesh state read")

    with mock.patch.object(run_module, "find_step_file", return_value=Path("x.step")), \
            mock.patch.object(run_module, "setup_logging"), \
            mock.patch.object(mesh_run_state, "load_state", no_mesh_read), \
            contextlib.redirect_stdout(io.StringIO()):
        try:
            run_module.run(project, run, record={})
        except PipelineError as fault:
            F["hr_fault"] = fault


def setUpModule():
    holder = tempfile.TemporaryDirectory(prefix="g822c_")
    unittest.addModuleCleanup(holder.cleanup)
    tmp = Path(os.path.realpath(holder.name))
    workspace = tmp / "ws"
    projects = workspace / "projects"
    project = projects / PROJECT
    project_files.ensure_project_files(project)
    write_hand_run(project, "s", BASE_TEXT)
    for run in ("hu", "hf", "hr"):
        write_hand_run(project, run, H_TEXT)
    _finished_stand_in(project, "hf")
    _refused_run(project, "hr")
    write_hand_run(project, "vp", VP_TEXT)
    F.update(tmp=tmp, workspace=workspace, projects=projects, project=project)


def run_dir(run: str) -> Path:
    return run_layout.run_root(F["project"], run)


def line(run: str, door: str) -> str:
    return ao.history_line(f"{PROJECT}/{run}", door)


@contextlib.contextmanager
def trap_readers():
    """Every reader or writer a door reaches after its guard, replaced by a function that fails the
    test; yields the list of the calls made (none is due)."""
    import webbrowser

    import numpy
    from postprocessing import frd_parser
    from tools import convergence
    from viewing import report_writer, vtu_export
    calls = []

    def fail(name):
        def stand_in(*args, **kwargs):
            calls.append(name)
            raise AssertionError(f"{name} was reached")
        return stand_in

    targets = ((vtu_export, "find_vtu"), (vtu_export, "frd_to_vtu"), (view, "find_frd"),
               (frd_parser, "parse_frd"), (report_writer, "build_report"), (report_writer, "write_report"),
               (run_lock, "held"), (run_lock, "take"), (run_job, "clear_ended"), (run_job, "start"),
               (numpy, "load"), (webbrowser, "open"), (convergence, "_study"),
               (cli, "_vtu_field_choices"), (cli, "_ensure_vtu"), (cli, "_increment_choices"))
    with contextlib.ExitStack() as stack:
        for owner, name in targets:
            stack.enter_context(mock.patch.object(owner, name, fail(f"{owner.__name__}.{name}")))
        yield calls


class _Doors(unittest.TestCase):
    maxDiff = None

    def door(self, run: str, call):
        """call() with the readers trapped and cli.PROJECTS_DIR on the fixture; the run folder
        byte-identical after; returns (value or the PipelineError raised, stdout)."""
        before = listing(run_dir(run))
        out = io.StringIO()
        with trap_readers() as calls, contextlib.redirect_stdout(out), \
                mock.patch.object(cli, "PROJECTS_DIR", F["projects"]):
            try:
                value = call()
            except PipelineError as fault:
                value = fault
        self.assertEqual(calls, [], "a result reader was reached")
        self.assertEqual(listing(run_dir(run)), before, "a file of the run folder was written")
        return value, out.getvalue()

    def assert_clean(self, text: str) -> None:
        """No number of the stand-in result, no advice to solve, no type word (F1)."""
        self.assertNotIn(TRAP, text)
        for word in FORBIDDEN:
            self.assertNotIn(word, text)


# --------------------------------------------------------------------------- R the rule
class RuleTests(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.folder = Path(holder.name) / "r"
        self.folder.mkdir()

    def write(self, text: str) -> None:
        run_layout.config_file(self.folder).write_text(text, encoding="utf-8")

    def test_curves_alone_history_alone_and_an_annotated_curves_count(self):
        for text in (BASE_TEXT + 'CURVES = {"r": {"shape": "ramp", "end": 1}}\n',
                     BASE_TEXT + 'HISTORY = {"duration": 1, "output_count": 4}\n',
                     BASE_TEXT + 'CURVES: dict = {"r": {"shape": "ramp", "end": 1}}\n'):
            with self.subTest(text=text):
                self.write(text)
                self.assertTrue(ao.run_has_history(self.folder))

    def test_no_history_and_an_unreadable_file_give_no_verdict(self):
        for text in (BASE_TEXT, BASE_TEXT + "CURVES = None\n", "ANALYSIS = (\n", "CURVES = 1 / 0\n"):
            with self.subTest(text=text):
                self.write(text)
                self.assertFalse(ao.run_has_history(self.folder))
        run_layout.config_file(self.folder).unlink()
        self.assertFalse(ao.run_has_history(self.folder))

    def test_the_line(self):
        text = ao.history_line("p/r", "the door")
        self.assertEqual(text, "p/r has a load history: the door reads one final state and does not read "
                               "a load history in this version. Nothing was changed.")
        self.assertEqual(len(text.splitlines()), 1)
        for word in ("not static", "modal", "buckling", "fea run", "solve", "Solve"):
            self.assertNotIn(word, text)

    def test_the_guard_refuses_with_history_run_which_is_no_not_static_run(self):
        self.write(H_TEXT)
        with self.assertRaises(ao.HistoryRun) as caught:
            ao.refuse_unless_static(self.folder, "the door", "p/r")
        self.assertEqual(str(caught.exception), ao.history_line("p/r", "the door"))
        self.assertNotIsInstance(caught.exception, ao.NotStaticRun)
        self.assertFalse(issubclass(ao.HistoryRun, ao.NotStaticRun))
        self.assertTrue(issubclass(ao.HistoryRun, PipelineError))
        self.assertEqual(ao.run_analysis_type(self.folder), "static")
        self.assertEqual(ao.history_refusal(self.folder, "the door", "p/r"), ao.history_line("p/r", "the door"))

    def test_an_annotated_curves_is_refused_by_the_guard(self):
        self.write(BASE_TEXT + 'CURVES: dict = {"r": {"shape": "ramp", "end": 1}}\n')
        with self.assertRaises(ao.HistoryRun):
            ao.refuse_unless_static(self.folder, "the door", "p/r")

    def test_the_result_files_come_first_then_the_history_then_the_type(self):
        results = run_layout.results_dir(self.folder)
        results.mkdir(parents=True)
        for marker, text in ((run_layout.mode_table_file(results), "results are modal"),
                             (run_layout.buckling_factors_file(results), "results are a buckling result")):
            for config in ("ANALYSIS = (\n", H_TEXT):
                with self.subTest(marker=marker.name, config=config[:12]):
                    self.write(config)
                    marker.write_text("{}", encoding="utf-8")
                    try:
                        with self.assertRaises(ao.NotStaticRun) as caught:
                            ao.refuse_unless_static(self.folder, "the door", "p/r")
                        self.assertIn(text, str(caught.exception))
                    finally:
                        marker.unlink()
        # hm: a history beside ANALYSIS modal: the history line, ONE line (the history before the type)
        self.write(H_TEXT + 'ANALYSIS = {"type": "modal", "modes": 3}\n')
        with self.assertRaises(ao.HistoryRun) as caught:
            ao.refuse_unless_static(self.folder, "the door", "p/r")
        self.assertEqual(str(caught.exception), ao.history_line("p/r", "the door"))
        # an unreadable file with no result file: the type reader's error, as before
        self.write("ANALYSIS = (\n")
        with self.assertRaises(PipelineError) as caught:
            ao.refuse_unless_static(self.folder, "the door", "p/r")
        self.assertNotIsInstance(caught.exception, ao.HistoryRun)
        self.assertIn("SyntaxError", str(caught.exception))

    def test_refuse_history_run_does_nothing_on_a_run_without_history(self):
        self.write(BASE_TEXT)
        self.assertIsNone(ao.refuse_history_run(self.folder, "the door", "p/r"))
        self.write(H_TEXT)
        with self.assertRaises(ao.HistoryRun):
            ao.refuse_history_run(self.folder, "the door", "p/r")


# --------------------------------------------------------------------------- D1-D3 view
class ViewTests(_Doors):
    def test_d1_every_view_route_before_the_results_folder(self):
        for run in ("hu", "hf", "hr"):
            for words, door_words in HUMAN_ROUTES:
                with self.subTest(run=run, words=words):
                    shot = F["tmp"] / f"shot_{run}.png"
                    argv = [str(F["project"]), run, *[str(shot) if w == "SHOT" else w for w in words]]
                    fault, out = self.door(run, lambda: view.main(argv))
                    self.assertIsInstance(fault, ao.HistoryRun, fault)
                    self.assertEqual(str(fault), line(run, door_words))
                    self.assertFalse(shot.exists())
                    self.assert_clean(out)

    def test_d2_the_report_body_is_load_history_with_every_key(self):
        """The except site of view.json_body: load_history, exit 1, every key, increment null."""
        for run in ("hu", "hf", "hr"):
            with self.subTest(run=run):
                body, out = self.door(run, lambda: view.json_body([str(F["project"]), run, "--report", "--no-open"]))
                self.assertEqual(list(body), list(view_json.KEYS))
                self.assertEqual((body["status"], body["exit_code"]), (view_json.LOAD_HISTORY, 1))
                self.assertEqual((body["report_path"], body["images"], body["increment"]), (None, [], None))
                self.assertEqual(body["message"], line(run, view.DOOR_REPORT))
                self.assert_clean(json.dumps(body))

    def test_d3_the_picture_body_is_load_history_with_peak_null(self):
        """The except site of view.json_picture_body: load_history, every key, peak null."""
        for run in ("hu", "hf", "hr"):
            for extra in ((), ("--increment", "1")):
                with self.subTest(run=run, extra=extra):
                    body, out = self.door(run, lambda: view.json_picture_body(
                        [str(F["project"]), run, "--results", "--field", "U", *extra, "--picture"]))
                    self.assertEqual(list(body), list(picture_json.KEYS))
                    self.assertEqual((body["status"], body["exit_code"]), (picture_json.LOAD_HISTORY, 1))
                    self.assertEqual((body["peak"], body["picture_path"], body["also_written"]), (None, None, []))
                    self.assertEqual(body["message"], line(run, view.DOOR_PICTURE))
                    self.assertFalse(run_layout.picture_file(run_dir(run), "U", None).exists())

    def test_the_word_and_its_code(self):
        self.assertEqual((view_json.LOAD_HISTORY, view_json.EXIT_CODES["load_history"]), ("load_history", 1))
        self.assertEqual((picture_json.LOAD_HISTORY, picture_json.EXIT_CODES["load_history"]), ("load_history", 1))
        self.assertIn('"load_history"', view_json.build_body.__doc__)
        self.assertIn('"load_history"', picture_json.build_body.__doc__)

    def test_a_static_run_still_reaches_its_reader(self):
        from viewing import vtu_export

        class Sentinel(Exception):
            pass

        with mock.patch.object(vtu_export, "find_vtu", side_effect=Sentinel("reached")), \
                mock.patch.object(run_lock, "held", return_value=contextlib.nullcontext()):
            results = run_layout.results_dir(run_dir("s"))
            results.mkdir(parents=True, exist_ok=True)
            try:
                with self.assertRaises(Sentinel):
                    view.main([str(F["project"]), "s", "--results"])
            finally:
                results.rmdir()


# --------------------------------------------------------------------------- D4 open-report
class OpenReportTests(_Doors):
    def test_d4_the_line_before_the_saved_report(self):
        opened = []
        for run in ("hu", "hf", "hr"):
            with self.subTest(run=run):
                value, out = self.door(run, lambda: cli.open_saved_report(PROJECT, run, opener=opened.append))
                self.assertIsNone(value)
                self.assertIn(line(run, cli.DOOR_OPEN_REPORT), out)
                self.assert_clean(out)
                code, out = self.door(run, lambda: cli.open_report_command(PROJECT, run, []))
                self.assertEqual(code, 1)
                self.assertIn(line(run, cli.DOOR_OPEN_REPORT), out)
        self.assertEqual(opened, [])


# --------------------------------------------------------------------------- D5 reaction
class ReactionTests(_Doors):
    def test_d5_refused_with_the_reason_load_history(self):
        """The except site of reaction_probe.probe: status refused, reason load_history."""
        from tools import reaction_probe
        for run in ("hu", "hf", "hr"):
            with self.subTest(run=run):
                result, out = self.door(run, lambda: reaction_probe.probe(F["project"], run, "FIXED_END"))
                self.assertEqual((result["status"], result["reason"]), ("refused", "load_history"))
                self.assertEqual(result["message"], line(run, reaction_probe.DOOR_REACTION))
                self.assert_clean(json.dumps(result))

    def test_curves_alone_and_history_alone_are_refused_too(self):
        from tools import reaction_probe
        texts = {"hc": BASE_TEXT + 'CURVES = {"r": {"shape": "ramp", "end": 1}}\n',
                 "hh": BASE_TEXT + 'HISTORY = {"duration": 1, "output_count": 4}\n'}
        for run, text in texts.items():
            with self.subTest(run=run):
                if not run_dir(run).exists():
                    write_hand_run(F["project"], run, text)
                result, _ = self.door(run, lambda: reaction_probe.probe(F["project"], run, "FIXED_END"))
                self.assertEqual((result["status"], result["reason"]), ("refused", "load_history"))
                fault, _ = self.door(run, lambda: view.main([str(F["project"]), run, "--results"]))
                self.assertIsInstance(fault, ao.HistoryRun)


# --------------------------------------------------------------------------- D6 converge
class ConvergeTests(_Doors):
    def test_d6_the_study_is_refused_before_any_mesh(self):
        """The except site of convergence._refuse_unless_static: StudyRefused with the line."""
        from tools import convergence
        for run in ("hu", "hf", "hr"):
            with self.subTest(run=run):
                fault, _ = self.door(run, lambda: convergence.run_convergence_study(
                    project_dir=F["project"], run_name=run, sizes=[10.0, 8.0]))
                self.assertIsInstance(fault, convergence.StudyRefused, fault)
                self.assertEqual(str(fault), line(run, convergence.DOOR_CONVERGE))
                self.assertFalse((run_dir(run) / "studies").exists())

    def test_d6_start_study_is_refused_at_once_with_no_job(self):
        from tools import convergence
        for run in ("hu", "hf"):
            with self.subTest(run=run):
                body, _ = self.door(run, lambda: cli.job_body("start-study", PROJECT, run, "--sizes=10,8"))
                self.assertEqual((body["status"], body["exit_code"]), ("error", 1))
                self.assertEqual(body["message"], line(run, convergence.DOOR_CONVERGE))
                self.assertFalse(run_layout.job_dir(run_dir(run)).exists())


# --------------------------------------------------------------------------- D7 check
class CheckTests(_Doors):
    def test_d7_the_json_body_is_load_history(self):
        """The except site of check_solver_determinism._main_json: load_history, no solve."""
        from core import check_json
        from tools import check_solver_determinism as tool
        for run in ("hu", "hf", "hr"):
            with self.subTest(run=run):
                code, out = self.door(run, lambda: tool.main([str(F["project"]), run, "--json"]))
                body = json.loads(out)
                self.assertEqual((code, body["status"], body["exit_code"]), (1, check_json.LOAD_HISTORY, 1))
                self.assertEqual((body["solves_run"], body["results"], body["input"]), (0, [], None))
                self.assertEqual(body["message"], line(run, tool.DOOR_CHECK))
                self.assertEqual(check_json.read_child_body(out.encode("utf-8"), code), body)

    def test_d7_the_human_check_raises_the_line(self):
        from tools import check_solver_determinism as tool
        fault, _ = self.door("hf", lambda: tool.main([str(F["project"]), "hf"]))
        self.assertIsInstance(fault, ao.HistoryRun)
        self.assertEqual(str(fault), line("hf", tool.DOOR_CHECK))

    def test_d7_start_check_is_refused_at_once_with_no_job(self):
        from tools import check_solver_determinism as tool
        for run in ("hu", "hf", "hr"):
            with self.subTest(run=run):
                body, _ = self.door(run, lambda: cli.job_body("start-check", PROJECT, run))
                self.assertEqual((body["status"], body["exit_code"]), ("error", 1))
                self.assertEqual(body["message"], line(run, tool.DOOR_CHECK))
                self.assertFalse(run_layout.job_dir(run_dir(run)).exists())
                self.assert_clean(body["message"])


# --------------------------------------------------------------------------- D8 validation
class ValidationTests(unittest.TestCase):
    def expected(self, key: str = "control_run", case: str = "cantilever_plastic_increment") -> str:
        return ao.sibling_history_line(F["project"], case, key, "hf")

    def test_the_lines_of_the_runs_a_validation_reads(self):
        increment = {"case": "cantilever_plastic_increment", "role": "plastic", "control_run": "hf"}
        self.assertEqual(ao.validation_sibling_history(F["project"], increment), [self.expected()])
        self.assertIn(f"{PROJECT}/hf has a load history: the validation case 'cantilever_plastic_increment'",
                      self.expected())
        self.assertEqual(ao.validation_sibling_history(F["project"], dict(increment, control_run="s")), [])
        self.assertEqual(ao.validation_sibling_history(F["project"], dict(increment, role="control")), [])
        ld = {"case": "cantilever_plastic_large_deflection", "role": "plastic_nlgeom", "twin_run": "hf",
              "control_run": "hu"}
        self.assertEqual(ao.validation_sibling_history(F["project"], ld),
                         [self.expected("twin_run", ld["case"]),
                          ao.sibling_history_line(F["project"], ld["case"], "control_run", "hu")])
        for spec in (None, "x", {"case": "nafems_le10", "control_run": "hf"}):
            self.assertEqual(ao.validation_sibling_history(F["project"], spec), [])

    def test_d8_presolve_check_refuses_with_its_own_id(self):
        from tools import presolve_check
        result = presolve_check.check_run(F["project"], "vp")
        self.assertEqual(result["status"], "PRESOLVE_CHECKS_FAILED", result)
        self.assertEqual([c["id"] for c in result["failed_checks"]], ["VALIDATION_CONTROL_RUN_HAS_HISTORY"])
        self.assertEqual(result["failed_checks"][0]["message"], self.expected())
        self.assertEqual(result["failed_checks"][0]["owner_feature"], pc.EARLIER)

    def test_d8_run_refuses_before_the_mesh(self):
        from meshing import mesh_run_state

        def no_mesh_read(*args, **kwargs):
            raise AssertionError("mesh state read")

        with mock.patch.object(run_module, "find_step_file", return_value=Path("x.step")), \
                mock.patch.object(run_module, "setup_logging"), \
                mock.patch.object(mesh_run_state, "load_state", no_mesh_read), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(pc.PresolveRefusal) as raised:
                run_module.run(F["project"], "vp")
        self.assertEqual(raised.exception.check_id, "VALIDATION_CONTROL_RUN_HAS_HISTORY")
        self.assertEqual(str(raised.exception), self.expected())

    def test_the_loader_and_the_increment_validator_never_read_the_control(self):
        import numpy
        from postprocessing import validation
        from tests.test_cantilever_plastic_increment_validation import _dense_slab_parsed, _spec, material
        parsed, face_ids = _dense_slab_parsed(20.0, -104.0)
        spec = _spec("plastic", control_force_n=-40.0, plastic_force_n=-104.0, control_run="hf")
        with mock.patch.object(numpy, "load", side_effect=AssertionError("the control's results were read")):
            self.assertIsNone(validation._load_control_run_results(F["project"], "hf"))
            result = validation.validate_cantilever_plastic_increment(
                parsed, {"LOAD_FACE": face_ids}, spec, material(), project_dir=F["project"])
        self.assertEqual((result.state, result.passed), ("inconclusive", False))
        self.assertEqual(result.reason, self.expected())

    def test_the_large_deflection_sibling_read_gives_the_line(self):
        from postprocessing import plastic_ld_validation as pv
        twin = pv._sibling_config(F["project"], "hf", "LOAD_FACE", "twin_run")
        self.assertEqual(twin, {"history": self.expected("twin_run", pv.CASE)})
        self.assertIsNotNone(pv._sibling_config(F["project"], "s", "LOAD_FACE", "twin_run").get("force_n"))
        seen = []
        out = pv._read_sibling("twin", "hf", twin, F["project"], 3.5, lambda *a: seen.append(a), "ss304",
                               -1.0, -104.0, None, None, want_nlgeom=False)
        self.assertEqual(out, {})
        self.assertEqual(seen, [("C0.twin_history", False, self.expected("twin_run", pv.CASE))])


# --------------------------------------------------------------------------- D9 summary
class SummaryTests(_Doors):
    def test_a8_the_refused_start_left_the_marker_and_a_summary(self):
        self.assertEqual(str(F["hr_fault"]), ho.NOT_BUILT_TEXT)
        self.assertTrue(run_layout.solve_failed_file(run_layout.results_dir(run_dir("hr"))).is_file())
        self.assertTrue(run_layout.summary_file(run_dir("hr")).is_file())

    def json_of(self, run: str) -> tuple:
        code, out = self.door(run, lambda: cli.summary_json(PROJECT, run, []))
        return code, json.loads(out)

    def test_d9_a_finished_history_run_is_refused(self):
        value, out = self.door("hf", lambda: cli.show_run_summary(PROJECT, "hf"))
        self.assertIs(value, False)
        self.assertIn(line("hf", cli.DOOR_SUMMARY), out)
        self.assert_clean(out)
        code, body = self.json_of("hf")
        self.assertEqual((code, body["status"], body["exit_code"]), (1, "error", 1))
        self.assertEqual((body["message"], body["summary_text"]), (line("hf", cli.DOOR_SUMMARY), None))

    def test_d9_the_record_of_a_refused_start_is_shown_as_built(self):
        value, out = self.door("hr", lambda: cli.show_run_summary(PROJECT, "hr"))
        self.assertIs(value, True)
        self.assertNotIn("has a load history:", out)
        code, body = self.json_of("hr")
        self.assertEqual((code, body["status"]), (0, "ok"))
        self.assertEqual(body["summary_text"],
                         run_layout.summary_file(run_dir("hr")).read_bytes().decode("utf-8"))

    def test_d9_no_summary_stays_no_summary(self):
        value, out = self.door("hu", lambda: cli.show_run_summary(PROJECT, "hu"))
        self.assertIs(value, False)
        self.assertIn(cli.NO_SUMMARY_TEXT, out)
        code, body = self.json_of("hu")
        self.assertEqual((code, body["status"]), (1, "no_summary"))

    def test_a_static_run_is_shown_as_before(self):
        with mock.patch.object(cli, "PROJECTS_DIR", F["projects"]):
            self.assertIsNone(cli.history_summary_refusal(PROJECT, "s"))


# --------------------------------------------------------------------------- D11 menu entries
class MenuTests(_Doors):
    def test_d11_each_results_entry_prints_its_doors_line(self):
        from tools import reaction_probe
        for action, door_words in (("results", view.DOOR_RESULTS), ("report", view.DOOR_REPORT),
                                   ("open_report", cli.DOOR_OPEN_REPORT),
                                   ("reaction", reaction_probe.DOOR_REACTION),
                                   ("summary", cli.DOOR_SUMMARY)):
            with self.subTest(action=action):
                value, out = self.door("hf", lambda: cli._run_action(PROJECT, "hf", action))
                self.assertIsNone(value)
                self.assertIn(line("hf", door_words), out)
                self.assert_clean(out)

    def test_refused_not_static_says_the_line(self):
        value, out = self.door("hu", lambda: cli.refused_not_static(PROJECT, "hu", "the door"))
        self.assertIs(value, True)
        self.assertIn(line("hu", "the door"), out)


# --------------------------------------------------------------------------- C copy a run
class CopyTests(unittest.TestCase):
    """The menu Copy a run on a project whose one run has a load history (A3). Edit list: 1 force,
    2 axis, 3 material, 4 large deflection, 5 done."""

    def setUp(self):
        holder = tempfile.TemporaryDirectory(prefix="g822c_copy_")
        self.addCleanup(holder.cleanup)
        self.projects = Path(os.path.realpath(holder.name)) / "projects"
        self.project = self.projects / PROJECT
        project_files.ensure_project_files(self.project)
        write_hand_run(self.project, "hf", H_TEXT)
        for patcher in (mock.patch.object(cli, "PROJECTS_DIR", self.projects),
                        mock.patch.object(cli, "mesh_menu_run", lambda *a, **k: None)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def config(self, run: str) -> bytes:
        return run_layout.config_file(run_layout.run_root(self.project, run)).read_bytes()

    def test_c1_done_copies_byte_for_byte(self):
        with typed("my_copy", "5", "1") as (_scripted, out):
            cli.copy_run_menu(PROJECT)
        self.assertEqual(self.config("my_copy"), self.config("hf"))
        self.assertNotIn(ho.EDIT_REFUSAL_MENU, out.getvalue())

    def test_c2_each_edit_is_refused_before_its_question(self):
        before = self.config("hf")
        with typed("my_copy", "1", "2", "3", "4", "5", "1") as (scripted, out):
            cli.copy_run_menu(PROJECT)
        self.assertEqual(out.getvalue().count(ho.EDIT_REFUSAL_MENU), 4)
        for prompt in scripted.prompts:
            for question in ("New value", "New axis", "Which material", "Large deflection?", "Max increments"):
                self.assertNotIn(question, prompt)
        self.assertEqual(scripted.remaining, [])
        self.assertEqual(self.config("my_copy"), before)
        self.assertEqual(self.config("hf"), before)

    def test_c2_the_validation_force_of_copy_run_as_at_the_parent(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.main(["copy-run", PROJECT, "hf", "c9", "--validation-force", "5"])
        self.assertEqual(code, 1, out.getvalue())
        self.assertIn("This run has no VALIDATION force to change", out.getvalue())
        self.assertFalse(os.path.lexists(run_layout.run_root(self.project, "c9")))


# --------------------------------------------------------------------------- MCP
class McpTests(unittest.TestCase):
    """Through mcp_server.runner: real children of cli.py on the fixture workspace (no solve)."""

    def call(self, command: str, params: dict) -> dict:
        from mcp_server import runner
        env = {k: v for k, v in os.environ.items() if k != "FEA_WORKSPACE"}
        env.update(FEA_WORKSPACE=str(F["workspace"]), FEA_NO_GUI="1")
        before = listing(run_dir("hf"))
        result = runner.run_command(command, params, environ=env)
        self.assertEqual(listing(run_dir("hf")), before)
        return result

    def test_render_report_render_picture_reaction_and_run_summary(self):
        from tools import reaction_probe
        rows = (("view", {"project": PROJECT, "run": "hf"}, "load_history", view.DOOR_REPORT),
                ("view-picture", {"project": PROJECT, "run": "hf", "field": "U"}, "load_history", view.DOOR_PICTURE),
                ("reaction", {"project": PROJECT, "run": "hf", "tag": "FIXED_END"}, "refused",
                 reaction_probe.DOOR_REACTION),
                ("summary", {"project": PROJECT, "run": "hf"}, "error", cli.DOOR_SUMMARY))
        for command, params, word, door_words in rows:
            with self.subTest(command=command):
                result = self.call(command, params)
                self.assertEqual((result["status"], result["exit_code"]), ("error", 1), result["summary"])
                self.assertEqual(result["data"]["status"], word)
                self.assertEqual(result["data"]["message"], line("hf", door_words))
                self.assertNotIn(TRAP, json.dumps(result))
        self.assertEqual(self.call("reaction", rows[2][1])["data"]["reason"], "load_history")


if __name__ == "__main__":
    unittest.main()
