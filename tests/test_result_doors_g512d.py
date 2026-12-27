"""G5.1.2.d: the result doors refuse a run whose ANALYSIS is not static; ONE reader of a run's
analysis type (solving.analysis_options.run_analysis_type) and ONE guard (refuse_unless_static).

Fixture (setUpModule): project beamcopy with runs made from a configuration (fea setup --config's
own writer, tagging.setup_config.write_run_from_config): m_tet and m_hex (modal, ANALYSIS
{"type": "modal", "modes": 10}), s_tet and s_hex (static), each with a hand-made mesh RECORD
(mesh state "tet" or "hex"); m_buckle is a hand-written run_config.py whose ANALYSIS type is a
word no door knows. Every run holds the same stand-in result files: a hand-made .frd with three
displacement sets whose LAST set holds the largest displacement (PEAK mm), and a saved report.html.

    T1  run_analysis_type: static for no ANALYSIS, None, no type key and "static"; the word itself
        for modal and an unknown word; a PipelineError naming the file for a file that cannot be
        read, a block that is not a dictionary and a type that is not a text.
    T2  on m_tet and m_hex each door ends with the one line (run, type word, door), exit 1 or the
        status word not_static, no file written (sha256 of every file of the run folder) and no
        result file opened: in process with failing stand-ins of every result reader; as a process
        on a copy whose result files have mode 000 (terminal --json, the human terminal, open-report
        and the MCP tools render_report and render_picture). The four menu entries print the line
        and return.
    T3  the automatic report after a run: the note "HTML report NOT written: <the line>", the run's
        exit code and status unchanged, no report written.
    T4  no output holds PEAK or an `increment N of M` caption; m_buckle is refused the same way.
    T5  the static runs pass the guard (the door goes on to its own next step).
    D1  the status word not_static: view_json and picture_json (the built pin of
        tests/test_picture_door_gm202c1.py:511-516, kept here as it stands there).

Nothing is meshed or solved. Run with (a window is never opened):
    FEA_NO_GUI=1 python -m unittest tests.test_result_doors_g512d -v
"""

import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cli
import run as run_module
import view
from core import picture_json, run_job, run_layout, run_lock, view_json
from core.logging_setup import PipelineError
from solving import analysis_options as ao
from tagging import setup_config
from tests import _gm12d_cases as processes
from tests import _project_builder as beam

PROJECT = "beamcopy"
FIXED = {"target": "FIXED_END", "dof": [1, 2, 3]}
FORCE = {"target": "LOAD_FACE", "type": "force", "vector": [0, -500, 0]}
MODAL_CONFIG = {"material": "ss304", "constraints": [FIXED], "analysis": {"type": "modal", "modes": 10}}
STATIC_CONFIG = {"material": "ss304", "constraints": [FIXED], "loads": [FORCE]}
BUCKLE_TEXT = ('MATERIAL = "ss304"\nCONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]\n'
               'LOADS = []\nANALYSIS = {"type": "buckle", "modes": 4}\n')
MODAL_RUNS = {"m_tet": "tet", "m_hex": "hex"}
STATIC_RUNS = {"s_tet": "tet", "s_hex": "hex"}
PEAK = 8.76543                     # mm: the largest displacement magnitude, in the LAST set only
PEAK_WORDS = ("8.76543", "8.7654", "8.765", "8.77")
CAPTION = re.compile(r"increment \d+ of \d+", re.IGNORECASE)
FIXTURES = Path(__file__).resolve().parent / "fixtures"
SKIP_MODE = sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0)

F = {}      # the fixture of this module


# --------------------------------------------------------------------------- the fixture
def _geometry_lines(fixture: Path) -> list:
    """The node and element blocks of a fixture .frd: its lines up to the end of the 3C block."""
    lines = fixture.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("    3C"))
    end = next(i for i in range(start, len(lines)) if lines[i].startswith(" -3"))
    return lines[:end + 1]


def standin_frd(fixture: Path) -> str:
    """A hand-made .frd on the fixture's nodes: three static displacement sets (step times 1/3,
    2/3, 1), D = (0, 0, -s * k / n) at the k-th of n nodes, s = 0.5, 1.5, PEAK: the LAST set holds
    the largest magnitude, PEAK, at the last node."""
    head = _geometry_lines(fixture)
    node_block = head[next(i for i, x in enumerate(head) if x.startswith("    2C")):
                      next(i for i, x in enumerate(head) if x.startswith("    3C"))]
    nodes = [int(line[3:13]) for line in node_block if line.startswith(" -1")]
    out = list(head)
    for step, scale in enumerate((0.5, 1.5, PEAK), start=1):
        out += [f"    1PSTEP{step:26d}{1:12d}{1:12d}",
                f"  100CL  {100 + step:3d}{step / 3:12.9f}{len(nodes):12d}{'':20}{0:2d}{step:5d}"
                f"{'':10}{1:2d}",
                " -4  DISP        4    1"]
        out += [f" -5  D{i}          1    2    {i}    0" for i in (1, 2, 3)]
        out.append(" -5  ALL         1    2    0    0    1ALL")
        for k, node in enumerate(nodes, start=1):
            value = -scale * k / len(nodes)
            out.append(f" -1{node:10d}" + "".join(f"{v:12.5E}" for v in (0.0, 0.0, value)))
        out.append(" -3")
    out.append(" 9999")
    return "\n".join(out) + "\n"


def _mesh_record(run_dir: Path, mesher: str) -> None:
    run_layout.mesh_dir(run_dir).mkdir(parents=True, exist_ok=True)
    run_layout.mesh_state_file(run_dir).write_text(json.dumps({"mesher": mesher, "hand_made": True}) + "\n",
                                                   encoding="utf-8")


def _results(project: Path, run: str, mesher: str) -> None:
    """The stand-in result files of a run: the .frd and a saved report that holds PEAK."""
    run_dir = run_layout.run_root(project, run)
    frd = run_layout.frd_file(run_layout.results_dir(run_dir), run_layout.jobname(project, run))
    fixture = FIXTURES / ("hex_modal.frd" if mesher == "hex" else "tet_modal.frd")
    run_layout.ensure_parent(frd).write_text(standin_frd(fixture), encoding="utf-8")
    report = run_layout.report_file(run_dir, run)
    run_layout.ensure_parent(report).write_text(
        f"<html><body>Max displacement {PEAK} mm, increment 3 of 3</body></html>\n", encoding="utf-8")


def setUpModule():
    holder = tempfile.TemporaryDirectory(prefix="g512d_")
    unittest.addModuleCleanup(holder.cleanup)
    tmp = Path(os.path.realpath(holder.name))
    workspace = processes.new_workspace(tmp)
    projects = workspace / "projects"
    project = beam.make_project(projects, PROJECT, previous_run="base")
    with contextlib.redirect_stdout(io.StringIO()):
        for run, mesher in MODAL_RUNS.items():
            setup_config.write_run_from_config(project, run, MODAL_CONFIG, physical_defaults=False, notes=[])
        for run, mesher in STATIC_RUNS.items():
            setup_config.write_run_from_config(project, run, STATIC_CONFIG, physical_defaults=False, notes=[])
    beam.write_run_text(project, "m_buckle", BUCKLE_TEXT)
    for run, mesher in {**MODAL_RUNS, **STATIC_RUNS, "m_buckle": "tet"}.items():
        _mesh_record(run_layout.run_root(project, run), mesher)
        _results(project, run, mesher)
    F.update(tmp=tmp, workspace=workspace, projects=projects, project=project)


def run_dir(run: str, project: Path | None = None) -> Path:
    return run_layout.run_root(project or F["project"], run)


def listing(folder: Path) -> dict:
    """{relative path: sha256} of every file under the folder (None for a folder)."""
    found = {}
    for path in sorted(Path(folder).rglob("*")):
        if path.is_file():
            found[str(path.relative_to(folder))] = hashlib.sha256(path.read_bytes()).hexdigest()
        else:
            found[str(path.relative_to(folder))] = None
    return found


@contextlib.contextmanager
def failing_readers():
    """Every reader and writer of a result that a door reaches after the guard, replaced by a
    function that fails the test (CRITIC_PLAN C-4). Yields the list of the calls made (none due)."""
    from postprocessing import frd_parser
    from viewing import report_writer, vtu_export
    calls = []

    def fail(name):
        def stand_in(*args, **kwargs):
            calls.append(name)
            raise AssertionError(f"{name} was reached: a result file would have been read")
        return stand_in

    targets = ((vtu_export, "find_vtu"), (vtu_export, "frd_to_vtu"), (view, "find_frd"),
               (frd_parser, "parse_frd"), (report_writer, "build_report"),
               (report_writer, "write_report"), (run_job, "clear_ended"), (run_lock, "held"),
               (cli, "_vtu_field_choices"), (cli, "_ensure_vtu"), (cli, "_increment_choices"))
    with contextlib.ExitStack() as stack:
        for owner, name in targets:
            stack.enter_context(mock.patch.object(owner, name, fail(f"{owner.__name__}.{name}")))
        yield calls


class _Doors(unittest.TestCase):
    def assert_line(self, text: str, run: str, door: str, word: str = "modal") -> None:
        """The one line of the guard: the run, its type word, the door; nothing shown (T4)."""
        flat = " ".join(text.split())
        self.assertIn(f"Run {PROJECT}/{run} ", flat)
        if word == "modal":
            self.assertIn('is a modal analysis (ANALYSIS "type": "modal")', flat)
            self.assertIn("not built yet", flat)
        else:
            self.assertIn(f"has the analysis type {word!r}", flat)
        self.assertIn(" ".join(door.split()), flat)
        self.assertIn("Nothing was read, opened or written.", flat)
        self.assert_nothing_shown(text)

    def assert_nothing_shown(self, text: str) -> None:
        for word in PEAK_WORDS:
            self.assertNotIn(word, text, "the largest displacement of the last set was shown")
        self.assertIsNone(CAPTION.search(text), "a load-step caption was shown")


# --------------------------------------------------------------------------- T1 the reader
class ReaderTests(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.folder = Path(holder.name) / "r"
        self.folder.mkdir()

    def type_of(self, text: str):
        run_layout.config_file(self.folder).write_text(text, encoding="utf-8")
        return ao.run_analysis_type(self.folder)

    def refused(self, text: str, *words) -> str:
        with self.assertRaises(PipelineError) as caught:
            self.type_of(text)
        self.assertNotIsInstance(caught.exception, ao.NotStaticRun)
        message = str(caught.exception)
        self.assertIn(str(run_layout.config_file(self.folder)), message)
        for word in words:
            self.assertIn(word, message)
        return message

    def test_static_when_the_file_says_nothing_else(self):
        for text in ('MATERIAL = "ss304"\n', 'ANALYSIS = None\n', 'ANALYSIS = {}\n',
                     'ANALYSIS = {"nlgeom": True, "max_increments": 20}\n', 'ANALYSIS = {"type": "static"}\n'):
            with self.subTest(text=text):
                self.assertEqual(self.type_of(text), "static")

    def test_the_word_the_file_holds(self):
        self.assertEqual(self.type_of('ANALYSIS = {"type": "modal", "modes": 10}\n'), "modal")
        self.assertEqual(self.type_of('ANALYSIS = {"type": "buckle"}\n'), "buckle")
        self.assertEqual(self.type_of('ANALYSIS = {"type": "Static"}\n'), "Static")     # never mapped

    def test_a_file_that_cannot_be_read_is_an_error_naming_it(self):
        self.refused("ANALYSIS = (\n", "SyntaxError")
        self.refused("ANALYSIS = 1 / 0\n", "ZeroDivisionError")
        self.refused('ANALYSIS = ["modal"]\n', "not a dictionary")
        self.refused('ANALYSIS = {"type": 2}\n', "not a text")
        self.refused('ANALYSIS = {"type": None}\n', "not a text")

    def test_a_missing_file_is_an_error_naming_it(self):
        with self.assertRaises(PipelineError) as caught:
            ao.run_analysis_type(self.folder)
        self.assertIn(str(run_layout.config_file(self.folder)), str(caught.exception))

    def test_the_file_is_read_through_the_one_loader(self):
        from core import config_loader
        run_layout.config_file(self.folder).write_text('ANALYSIS = {"type": "modal"}\n', encoding="utf-8")
        with mock.patch.object(config_loader, "load_config_module",
                               wraps=config_loader.load_config_module) as loader:
            self.assertEqual(ao.run_analysis_type(self.folder), "modal")
        self.assertEqual(loader.call_count, 1)
        self.assertFalse((self.folder / "__pycache__").exists())

    def test_the_guard(self):
        run_layout.config_file(self.folder).write_text('ANALYSIS = {"type": "static"}\n', encoding="utf-8")
        self.assertIsNone(ao.refuse_unless_static(self.folder, "the door", "p/r"))
        run_layout.config_file(self.folder).write_text('ANALYSIS = {"type": "modal", "modes": 3}\n',
                                                       encoding="utf-8")
        with self.assertRaises(ao.NotStaticRun) as caught:
            ao.refuse_unless_static(self.folder, "the door", "p/r")
        self.assertEqual(str(caught.exception), ao.not_static_line("p/r", "modal", "the door"))
        self.assertTrue(issubclass(ao.NotStaticRun, PipelineError))
        run_layout.config_file(self.folder).write_text('ANALYSIS = {"type": "buckle"}\n', encoding="utf-8")
        with self.assertRaises(ao.NotStaticRun) as caught:
            ao.refuse_unless_static(self.folder, "the door")
        self.assertIn("'buckle'", str(caught.exception))
        self.assertIn(str(self.folder), str(caught.exception))


# --------------------------------------------------------------------------- D1 the status word
class StatusWordTests(unittest.TestCase):
    def test_both_bodies_have_not_static_with_exit_1(self):
        self.assertEqual((view_json.NOT_STATIC, view_json.EXIT_CODES["not_static"]), ("not_static", 1))
        self.assertEqual((picture_json.NOT_STATIC, picture_json.EXIT_CODES["not_static"]), ("not_static", 1))
        self.assertIn('"not_static"', view_json.build_body.__doc__)
        self.assertIn('"not_static"', picture_json.build_body.__doc__)

    def test_the_pin_of_the_picture_door_as_it_stands_there(self):
        """What tests/test_picture_door_gm202c1.py:511-516 asserts (that file meshes and solves in
        its fixture and is OWED while the machine bars it)."""
        status_codes = {"ok": 0, "no_results": 1, "solve_failed": 1, "unknown_field": 1, "no_picture_route": 1,
                        "locked": 1, "unknown_project": 1, "unknown_run": 1, "usage_error": 2, "error": 1,
                        "not_static": 1, "load_history": 1}      # G8.2.2.c: load_history (PLAN A1)
        self.assertEqual(picture_json.EXIT_CODES, status_codes)
        for word, code in view_json.EXIT_CODES.items():
            self.assertEqual(picture_json.EXIT_CODES[word], code, word)
        self.assertEqual(sorted(set(picture_json.EXIT_CODES) - set(view_json.EXIT_CODES)),
                         ["no_picture_route", "unknown_field"])

    def test_a_body_of_the_word_has_no_result_keys(self):
        body = view_json.build_body("not_static", "x", project="p", run="r")
        self.assertEqual((body["exit_code"], body["report_path"], body["images"]), (1, None, []))
        body = picture_json.build_body("not_static", "x", project="p", run="r", field="U")
        self.assertEqual((body["exit_code"], body["picture_path"], body["also_written"]), (1, None, []))


# --------------------------------------------------------------------------- T2 in process
HUMAN_ROUTES = (
    (("--results",), view.DOOR_RESULTS),
    (("--results", "--screenshot", "SHOT"), view.DOOR_SCREENSHOT),
    (("--results", "--report-only"), view.DOOR_REPORT),
    (("--results", "--field", "U", "--increment", "2", "--scale", "true"), view.DOOR_RESULTS),
    (("--report",), view.DOOR_REPORT),
    (("--report", "--fields", "U", "--no-open"), view.DOOR_REPORT),
    (("--paraview",), view.DOOR_PARAVIEW),
    (("--export-vtu",), view.DOOR_EXPORT_VTU),
)


class InProcessTests(_Doors):
    def door(self, run: str, call):
        """call() under the failing stand-ins; the run folder byte-identical; returns (value or the
        exception, stdout)."""
        before = listing(run_dir(run))
        out = io.StringIO()
        with failing_readers() as calls, contextlib.redirect_stdout(out), \
                mock.patch.object(cli, "PROJECTS_DIR", F["projects"]):
            try:
                value = call()
            except PipelineError as fault:
                value = fault
        self.assertEqual(calls, [], "a result reader was reached")
        self.assertEqual(listing(run_dir(run)), before, "a file of the run folder was written")
        return value, out.getvalue()

    def human(self, run: str, words: tuple):
        shot = str(F["tmp"] / f"shot_{run}.png")
        argv = [str(F["project"]), run, *[shot if w == "SHOT" else w for w in words]]
        value, out = self.door(run, lambda: view.main(argv))
        self.assertFalse(Path(shot).exists())
        return value, out

    def test_every_view_route_is_refused_with_the_line(self):
        for run in (*MODAL_RUNS, "m_buckle"):
            word = "buckle" if run == "m_buckle" else "modal"
            for words, door in HUMAN_ROUTES:
                with self.subTest(run=run, words=words):
                    fault, out = self.human(run, words)
                    self.assertIsInstance(fault, ao.NotStaticRun, fault)
                    self.assert_line(str(fault), run, door, word)
                    self.assert_nothing_shown(out)

    def test_the_report_json_body_is_not_static(self):
        for run in (*MODAL_RUNS, "m_buckle"):
            with self.subTest(run=run):
                body, out = self.door(run, lambda: view.json_body([str(F["project"]), run, "--report"]))
                self.assertEqual((body["status"], body["exit_code"]), ("not_static", 1))
                self.assertEqual((body["project"], body["run"], body["report_path"]), (PROJECT, run, None))
                self.assert_line(body["message"], run, view.DOOR_REPORT,
                                 "buckle" if run == "m_buckle" else "modal")

    def test_the_picture_door_body_is_not_static(self):
        for run in (*MODAL_RUNS, "m_buckle"):
            with self.subTest(run=run):
                body, out = self.door(run, lambda: view.json_picture_body(
                    [str(F["project"]), run, "--results", "--field", "U", "--picture"]))
                self.assertEqual((body["status"], body["exit_code"]), ("not_static", 1))
                self.assertEqual((body["picture_path"], body["peak"], body["also_written"]), (None, None, []))
                self.assert_line(body["message"], run, view.DOOR_PICTURE,
                                 "buckle" if run == "m_buckle" else "modal")
                self.assertFalse(run_layout.picture_file(run_dir(run), "U", None).exists())

    def test_open_report_is_refused_before_the_saved_page(self):
        opened = []
        for run in MODAL_RUNS:
            with self.subTest(run=run):
                value, out = self.door(run, lambda: cli.open_saved_report(PROJECT, run, opener=opened.append))
                self.assertIsNone(value)
                self.assert_line(out, run, cli.DOOR_OPEN_REPORT)
                code, out = self.door(run, lambda: cli.open_report_command(PROJECT, run, []))
                self.assertEqual(code, 1)
                self.assert_line(out, run, cli.DOOR_OPEN_REPORT)
        self.assertEqual(opened, [])

    def test_the_four_menu_entries_print_the_line_and_return(self):
        """View results, Generate report, Open a saved report (in process) and Open results in
        ParaView (its view.py child, output captured): each prints the line, writes nothing and
        returns to the run screen (no exception leaves _run_action)."""
        import subprocess
        real_run = subprocess.run
        children = []

        def captured(command, **kwargs):
            kwargs.update(capture_output=True, text=True)
            done = real_run(command, **kwargs)
            children.append(done)
            return done

        for run in MODAL_RUNS:
            for action, door in (("results", view.DOOR_RESULTS), ("report", view.DOOR_REPORT),
                                 ("open_report", cli.DOOR_OPEN_REPORT)):
                with self.subTest(run=run, action=action):
                    value, out = self.door(run, lambda: cli._run_action(PROJECT, run, action))
                    self.assertIsNone(value)
                    self.assert_line(out, run, door)
            with self.subTest(run=run, action="paraview"):
                before = listing(run_dir(run))
                with mock.patch.object(cli, "PROJECTS_DIR", F["projects"]), \
                        mock.patch.object(cli.subprocess, "run", captured), \
                        contextlib.redirect_stdout(io.StringIO()):
                    self.assertIsNone(cli._run_action(PROJECT, run, "paraview"))
                done = children[-1]
                self.assertEqual(done.returncode, 1)
                self.assert_line(done.stderr, run, view.DOOR_PARAVIEW)
                self.assert_nothing_shown(done.stdout)
                self.assertEqual(listing(run_dir(run)), before)

    def test_a_route_word_alone_is_a_usage_error_before_any_result(self):
        """`fea view <p> <r> --field U` reaches view.py without a route word: the parser refuses it
        (exit 2) before any run is read, as at the parent commit (measured for CRITIC_PLAN C-2)."""
        for run in MODAL_RUNS:
            with self.subTest(run=run):
                with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as caught:
                    self.door(run, lambda: view.main([str(F["project"]), run, "--field", "U"]))
                self.assertEqual(caught.exception.code, 2)
                self.assertIn("required", err.getvalue())

    def test_geometry_tags_and_mesh_are_not_guarded(self):
        """The guard stands in the results section only: --mesh reaches its viewer."""
        with mock.patch("viewing.gmsh_viewer.view_mesh", return_value=None) as viewer, \
                mock.patch.object(ao, "refuse_unless_static", side_effect=AssertionError("guarded")):
            self.assertEqual(view.main([str(F["project"]), "m_tet", "--mesh"]), 0)
        viewer.assert_called_once()


# --------------------------------------------------------------------------- T3 the automatic report
class AutomaticReportTests(_Doors):
    def test_the_refusal_is_a_note_of_the_run(self):
        for run in MODAL_RUNS:
            with self.subTest(run=run):
                before = listing(run_dir(run))
                rec = {"exit_code": 0, "status": "COMPLETED - result trusted"}
                with failing_readers() as calls, contextlib.redirect_stdout(io.StringIO()):
                    run_module._report_after_run(F["project"], run, run_dir(run), rec, True)
                self.assertEqual(calls, [])
                self.assertTrue(rec["report_note"].startswith("HTML report NOT written: "), rec)
                self.assert_line(rec["report_note"], run, view.DOOR_REPORT)
                self.assertEqual((rec["exit_code"], rec["status"]), (0, "COMPLETED - result trusted"))
                self.assertEqual(listing(run_dir(run)), before)


# --------------------------------------------------------------------------- T5 static runs pass
class StaticRunsPassTests(unittest.TestCase):
    def test_the_guard_lets_a_static_run_through_to_the_next_step(self):
        """With the next reader replaced by a sentinel, a static run reaches it: the guard says
        nothing about a static run."""
        from viewing import vtu_export

        class Sentinel(Exception):
            pass

        for run in STATIC_RUNS:
            with self.subTest(run=run):
                self.assertEqual(ao.run_analysis_type(run_dir(run)), "static")
                with mock.patch.object(vtu_export, "find_vtu", side_effect=Sentinel("reached")), \
                        mock.patch.object(run_lock, "held", return_value=contextlib.nullcontext()):
                    for words in (("--results",), ("--export-vtu",), ("--report",)):
                        with self.assertRaises(Sentinel):
                            view.main([str(F["project"]), run, *words])
                out = io.StringIO()
                with contextlib.redirect_stdout(out), mock.patch.object(cli, "PROJECTS_DIR", F["projects"]), \
                        mock.patch.dict(os.environ, {"FEA_NO_GUI": "1"}):
                    self.assertIsNone(cli.open_saved_report(PROJECT, run, opener=lambda uri: None))
                self.assertIn("Report not opened", out.getvalue())
                self.assertFalse(cli.refused_not_static(PROJECT, run, "x"))

    def test_the_stand_in_holds_the_peak_in_its_last_set(self):
        """The stand-in is a readable result: the parser (which reads the LAST set) gives PEAK."""
        from postprocessing import frd_parser
        for run in (*MODAL_RUNS, *STATIC_RUNS):
            with self.subTest(run=run):
                frd = run_layout.frd_file(run_layout.results_dir(run_dir(run)),
                                          run_layout.jobname(F["project"], run))
                with contextlib.redirect_stderr(io.StringIO()):
                    parsed = frd_parser.parse_frd(frd)
                self.assertAlmostEqual(float(parsed["disp_magnitude"].max()), PEAK, places=5)
                self.assertAlmostEqual(parsed["step_time"], 1.0, places=6)


# --------------------------------------------------------------------------- T2 as processes
@unittest.skipIf(SKIP_MODE, "mode 000 files are readable on Windows and for root")
class ProcessTests(_Doors):
    @classmethod
    def setUpClass(cls):
        holder = tempfile.TemporaryDirectory(prefix="g512d_proc_")
        cls.addClassCleanup(holder.cleanup)
        cls.workspace = processes.new_workspace(holder.name)
        cls.project = cls.workspace / "projects" / PROJECT
        shutil.copytree(F["project"], cls.project, symlinks=True)
        cls.locked = []
        for run in (*MODAL_RUNS, *STATIC_RUNS, "m_buckle"):
            folder = run_layout.run_root(cls.project, run)
            for path in (*run_layout.frd_files(run_layout.results_dir(folder)),
                         *run_layout.vtu_files(run_layout.results_dir(folder)),
                         run_layout.report_file(folder, run)):
                cls.locked.append((path, stat.S_IMODE(path.stat().st_mode)))

    def setUp(self):
        self.before = {run: listing(run_layout.run_root(self.project, run)) for run in MODAL_RUNS}
        for path, _ in self.locked:
            path.chmod(0)
        self.addCleanup(self.restore)

    def restore(self):
        for path, mode in self.locked:
            path.chmod(mode)
        for run in MODAL_RUNS:
            self.assertEqual(listing(run_layout.run_root(self.project, run)), self.before[run])

    def fea(self, *words):
        done = processes.start(self.workspace, processes.FEA, list(words))
        return done.returncode, done.stdout.decode("utf-8"), done.stderr.decode("utf-8")

    def test_the_terminal_doors(self):
        for run in MODAL_RUNS:
            with self.subTest(run=run, door="view --report --json"):
                code, out, err = self.fea("view", PROJECT, run, "--report", "--json")
                body = json.loads(out)
                self.assertEqual((code, body["status"], body["exit_code"]), (1, "not_static", 1))
                self.assert_line(body["message"], run, view.DOOR_REPORT)
                self.assert_nothing_shown(err)
            with self.subTest(run=run, door="view-picture --json"):
                code, out, err = self.fea("view-picture", PROJECT, run, "--field", "U", "--json")
                body = json.loads(out)
                self.assertEqual((code, body["status"], body["exit_code"]), (1, "not_static", 1))
                self.assert_line(body["message"], run, view.DOOR_PICTURE)
            for words, door in ((("--results",), view.DOOR_RESULTS), ((), view.DOOR_RESULTS),
                                (("--paraview",), view.DOOR_PARAVIEW)):
                with self.subTest(run=run, door=("view", *words)):
                    code, out, err = self.fea("view", PROJECT, run, *words)
                    self.assertEqual(code, 1)
                    self.assert_line(err, run, door)
                    self.assert_nothing_shown(out)
            with self.subTest(run=run, door="open-report"):
                code, out, err = self.fea("open-report", PROJECT, run)
                self.assertEqual(code, 1)
                self.assert_line(out, run, cli.DOOR_OPEN_REPORT)

    def test_the_mcp_tools_answer_error_with_not_static(self):
        from mcp_server import runner
        env = dict(os.environ, FEA_WORKSPACE=str(self.workspace), FEA_NO_GUI="1")
        for run in MODAL_RUNS:
            for command, params, door in (
                    ("view", {"project": PROJECT, "run": run}, view.DOOR_REPORT),
                    ("view-picture", {"project": PROJECT, "run": run, "field": "U"}, view.DOOR_PICTURE)):
                with self.subTest(run=run, command=command):
                    answer = runner.run_command(command, params, environ=env)
                    self.assertEqual((answer["status"], answer["exit_code"]), ("error", 1), answer)
                    self.assertEqual(answer["data"]["status"], "not_static")
                    self.assert_line(answer["data"]["message"], run, door)
                    self.assert_nothing_shown(json.dumps(answer))


if __name__ == "__main__":
    unittest.main()
