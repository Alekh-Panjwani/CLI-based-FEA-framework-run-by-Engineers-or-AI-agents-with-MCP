"""G5.1.2.d1: the reaction probe, the convergence study and the determinism check refuse a run whose
ANALYSIS is not static, before any work, through the ONE guard of G5.1.2.d
(solving.analysis_options.refuse_unless_static).

Fixture (setUpModule): project beamcopy (the beam 400 x 20 x 20 mm, a rectangular prism) with runs
written by `fea setup --config`'s own writer: m_tet and m_hex (modal, ANALYSIS {"type": "modal",
"modes": 10}) and their static twins s_tet and s_hex; m_buckle is a hand-written run_config.py whose
type word no door knows. Each run holds a BUILT mesh record (meshing.mesh_run_state.save_state, with
an element size; mesher "tet" or "hex"), a stand-in solver input with a frequency step and the node
set FIXED_END, a stand-in parsed_results.npz whose reaction at FIXED_END is REACTION newtons, and a
placeholder .frd (so the run screen offers its RESULTS and CHECKS entries).

    K1   in process, on m_tet, m_hex and m_buckle: reaction ends with reason not_static before the
         marker, the .npz and the config read (hooks that fail when reached); converge before any
         mesh build, solve or geometry read and with no folder under studies/ (recorders); check
         before any solver start (check_solver_available and _solve_once replaced). The run folder
         is byte-identical (sha256 of every file).
    K1   as processes on a workspace copy: `fea reaction` (text and --json), `fea converge` (text and
         --json), `fea check` (text and --json); CCX_PATH names a stand-in that writes a marker.
    K1b  the run screen driven headless by scripted answers (cli.run_menu): Reaction at a tagged face,
         Check mesh convergence > Add mesh sizes to study, Check solver determinism (its child).
    K2   start-study and start-check through the MCP runner on a workspace copy, the REAL job command;
         run-status after the job has ended.
    K3   the MCP tools: reaction envelope error; the two start tools envelope ok, "started"; run_status
         envelope error with the line in data.result.message.
    K4   no output holds the stand-in's reaction, a convergence point or a verdict word; the unknown
         word is refused the same way.
    K5   the static twins pass the guard and reach the next step (the stand-in reaction; the first
         mesh build; the first trial solve).

Nothing is meshed or solved. Run with:
    FEA_NO_GUI=1 python -m unittest tests.test_modal_doors_g512d1 -v
"""

import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import cli
from core import check_json, run_job, run_layout
from core import resource_policy as policy
from core.logging_setup import PipelineError
from meshing import mesh_run_state
from solving import analysis_options as ao
from tagging import run_record, setup_config
from tests import _gm12d_cases as processes
from tests import _project_builder as beam
from tools import check_solver_determinism as tool     # initialises Gmsh (LESSONS): imported once, here
from tools import convergence, reaction_probe

PROJECT = "beamcopy"
FIXED = {"target": "FIXED_END", "dof": [1, 2, 3]}
FORCE = {"target": "LOAD_FACE", "type": "force", "vector": [0, -500, 0]}
MODAL_CONFIG = {"material": "ss304", "constraints": [FIXED], "analysis": {"type": "modal", "modes": 10}}
STATIC_CONFIG = {"material": "ss304", "constraints": [FIXED], "loads": [FORCE]}
BUCKLE_TEXT = ('MATERIAL = "ss304"\nCONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]\n'
               'LOADS = []\nANALYSIS = {"type": "buckle", "modes": 4}\n')
MODAL_RUNS = {"m_tet": "tet", "m_hex": "hex"}
STATIC_RUNS = {"s_tet": "tet", "s_hex": "hex"}
REFUSED_RUNS = {**MODAL_RUNS, "m_buckle": "tet"}
SIZE = {"tet": 5.0, "hex": 20.0 / 3.0}          # the element size of the mesh record
STUDY_SIZES = {"tet": [6.0, 5.0], "hex": [10.0, 5.0]}   # sizes the static twin reaches a build with
FAR_SIZES = [0.02, 0.01]       # sizes the node check refuses before any mesh (process and job rows)
BEAM = {"axial_length": 400.0, "side_a_length": 20.0, "side_b_length": 20.0,
        "side_a_tag": 1, "side_b_tag": 2}
GRID = [(y, z) for y in (0.0, 10.0, 20.0) for z in (0.0, 10.0, 20.0)]
REACTION = 4567.891            # N: the stand-in's reaction at FIXED_END (in y)
REACTION_WORDS = ("4567.8", "4567.9")
VERDICT_WORDS = ("deterministic", "non_deterministic", "not_compared", "reproducible",
                 "NON-DETERMINISTIC", "converged", "not_settled", "not_established")
POINT = re.compile(r"\d+(\.\d+)?\s*mm\b.*(displacement|Mises)", re.IGNORECASE)
GIB = 1024 ** 3
SKIP_JOBS = sys.platform == "win32" or not hasattr(os, "killpg")
RUN_HEAD = "What would you like to do?"

F = {}      # the fixture of this module


# --------------------------------------------------------------------------- the fixture
def _stand_in_results(project: Path, run: str, mesher: str) -> None:
    folder = run_layout.run_root(project, run)
    mesh_run_state.save_state(folder, mesher, SIZE[mesher], {"nodes": len(GRID)})
    results = run_layout.results_dir(folder)
    job = run_layout.jobname(project, run)
    nodes = "".join(f"{i}, 0.0, {y}, {z}\n" for i, (y, z) in enumerate(GRID, start=1))
    run_layout.ensure_parent(run_layout.inp_file(results, job)).write_text(
        "*NODE\n" + nodes + "*NSET,NSET=FIXED_END\n" + ",".join(str(i) for i in range(1, 10)) + "\n"
        "*STEP\n*FREQUENCY\n10\n*NODE FILE\nU\n*END STEP\n", encoding="utf-8")
    run_layout.frd_file(results, job).write_text("stand-in: never read\n", encoding="utf-8")
    force = np.zeros((len(GRID), 3))
    force[:, 1] = REACTION / len(GRID)
    np.savez(run_layout.parsed_results_file(results), node_ids=np.arange(1, len(GRID) + 1),
             coordinates=np.array([[0.0, y, z] for y, z in GRID]), nodal_force=force,
             disp_magnitude=np.full(len(GRID), 0.25))


def setUpModule():
    holder = tempfile.TemporaryDirectory(prefix="g512d1_")
    unittest.addModuleCleanup(holder.cleanup)
    tmp = Path(os.path.realpath(holder.name))
    workspace = processes.new_workspace(tmp)
    projects = workspace / "projects"
    project = beam.make_project(projects, PROJECT, previous_run="base")
    with contextlib.redirect_stdout(io.StringIO()):
        for run in MODAL_RUNS:
            setup_config.write_run_from_config(project, run, MODAL_CONFIG, physical_defaults=False, notes=[])
        for run in STATIC_RUNS:
            setup_config.write_run_from_config(project, run, STATIC_CONFIG, physical_defaults=False, notes=[])
    beam.write_run_text(project, "m_buckle", BUCKLE_TEXT)
    for run, mesher in {**REFUSED_RUNS, **STATIC_RUNS}.items():
        _stand_in_results(project, run, mesher)
    F.update(tmp=tmp, workspace=workspace, projects=projects, project=project)


def run_dir(run: str, project: Path | None = None) -> Path:
    return run_layout.run_root(project or F["project"], run)


def listing(folder: Path) -> dict:
    """{relative path: sha256} of every file under the folder (None for a folder)."""
    return {str(p.relative_to(folder)): (hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None)
            for p in sorted(Path(folder).rglob("*"))}


def copy_workspace(prefix: str) -> tuple[Path, Path]:
    """A workspace copy of the fixture project (for the rows that start processes)."""
    holder = tempfile.TemporaryDirectory(prefix=prefix)
    unittest.addModuleCleanup(holder.cleanup)
    workspace = processes.new_workspace(holder.name)
    project = workspace / "projects" / PROJECT
    shutil.copytree(F["project"], project, symlinks=True)
    return workspace, project


def standin_ccx(folder: Path) -> tuple[Path, Path]:
    """A stand-in for ccx that writes a marker file and exits 1: never a real solve."""
    marker = folder / "ccx_started"
    script = folder / "standin_ccx"
    script.write_text(f"#!/bin/sh\necho started > '{marker}'\nexit 1\n", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script, marker


class Reached(Exception):
    """A recorder of a step that must not be reached was reached."""


@contextlib.contextmanager
def recorders(calls: list):
    """The work of the three doors after the guard, replaced by recorders: the reaction's marker,
    .npz and config reads; converge's geometry read, mesh builds and solve; check's solver lookup
    and trial solve. The geometry and solver lookups give a stand-in answer (so a static run goes
    on to the next recorder); the others raise Reached."""
    def stop(name):
        def recorder(*args, **kwargs):
            calls.append(name)
            raise Reached(name)
        return recorder

    def answer(name, value):
        def recorder(*args, **kwargs):
            calls.append(name)
            return value
        return recorder

    with mock.patch("tools.mesh_menu.build_run_mesh", stop("build_run_mesh")), \
            mock.patch("tools.mesh_menu.build_run_hex_mesh", stop("build_run_hex_mesh")), \
            mock.patch("run.run", stop("run.run")), \
            mock.patch("meshing.mesh_sizing.hex_geometry", answer("hex_geometry", dict(BEAM))), \
            mock.patch("meshing.mesh_state.current_fingerprint_for_run",
                       answer("current_fingerprint_for_run", {"step_path": Path("beam.step")})), \
            mock.patch.object(policy, "installed_ram_bytes", return_value=16 * GIB), \
            mock.patch.object(tool, "check_solver_available", answer("check_solver_available", "/stand-in/ccx")), \
            mock.patch.object(tool, "_solve_once", stop("_solve_once")):
        yield


@contextlib.contextmanager
def reaction_hooks(calls: list, config: bool = True):
    """The reads of the reaction probe after the guard: each fails the row when reached. The menu
    entry lists the run's tags from run_config.py (held_tags) before the guard, so its rows pass
    config=False: the marker and the .npz stay hooked."""
    def stop(name):
        def hook(*args, **kwargs):
            calls.append(name)
            raise Reached(name)
        return hook

    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(np, "load", stop("np.load")))
        stack.enter_context(mock.patch.object(run_record, "not_completed_first_line",
                                              stop("not_completed_first_line")))
        if config:
            stack.enter_context(mock.patch.object(reaction_probe, "load_config_module",
                                                  stop("load_config_module")))
        yield


class _Doors(unittest.TestCase):
    def assert_line(self, text: str, run: str, door: str, word: str = "modal") -> None:
        """The one line of the guard: the run, its type word, the door; nothing shown (K4)."""
        flat = " ".join(str(text).split())
        self.assertIn(f"Run {PROJECT}/{run} ", flat)
        if word == "modal":
            self.assertIn('is a modal analysis (ANALYSIS "type": "modal")', flat)
        else:
            self.assertIn(f"has the analysis type {word!r}", flat)
        self.assertIn(" ".join(door.split()), flat)
        self.assertIn("Nothing was read, opened or written.", flat)
        self.assert_nothing_shown(text)

    def assert_nothing_shown(self, text: str) -> None:
        text = str(text)
        for word in REACTION_WORDS:
            self.assertNotIn(word, text, "the stand-in's reaction was shown")
        for word in VERDICT_WORDS:
            self.assertNotIn(word, text, "a verdict word was shown")
        self.assertIsNone(POINT.search(text), "a convergence point was shown")


def word_of(run: str) -> str:
    return "buckle" if run == "m_buckle" else "modal"


# --------------------------------------------------------------------------- K1 in process
class ReactionTests(_Doors):
    def probe(self, run: str, *words):
        calls, out = [], io.StringIO()
        before = listing(run_dir(run))
        with reaction_hooks(calls), contextlib.redirect_stdout(out):
            code = reaction_probe.main([str(F["project"]), run, "FIXED_END", *words])
        self.assertEqual(calls, [], "a result or the config was read after the guard")
        self.assertEqual(listing(run_dir(run)), before)
        return code, out.getvalue()

    def test_the_probe_refuses_before_any_read(self):
        for run in REFUSED_RUNS:
            with self.subTest(run=run):
                code, out = self.probe(run, "--json")
                body = json.loads(out)
                self.assertEqual((code, body["status"], body["reason"]), (1, "refused", "not_static"))
                self.assertNotIn("force", body)
                self.assertEqual((body["run"], body["tag"]), (f"{PROJECT}/{run}", "FIXED_END"))
                self.assert_line(body["message"], run, reaction_probe.DOOR_REACTION, word_of(run))
                code, text = self.probe(run)
                self.assertEqual(code, 1)
                self.assertIn("REACTION PROBE REFUSED  [not_static]", text)
                self.assert_line(text, run, reaction_probe.DOOR_REACTION, word_of(run))

    def test_a_type_that_cannot_be_read_is_no_config(self):
        with tempfile.TemporaryDirectory() as holder:
            project = Path(holder) / PROJECT
            shutil.copytree(F["project"] / run_layout.RUNS_FOLDER / "m_tet",
                            run_layout.run_root(project, "m_tet"))
            run_layout.config_file(run_layout.run_root(project, "m_tet")).write_text(
                'ANALYSIS = {"type": 3}\n', encoding="utf-8")
            calls = []
            with reaction_hooks(calls):
                result = reaction_probe.probe(project, "m_tet", "FIXED_END")
        self.assertEqual((result["status"], result["reason"]), ("refused", "no_config"))
        self.assertIn("could not be read", result["message"])
        self.assertEqual(calls, [])

    def test_the_static_twins_read_the_stand_in_reaction(self):
        for run in STATIC_RUNS:
            with self.subTest(run=run):
                result = reaction_probe.probe(F["project"], run, "FIXED_END")
                self.assertEqual(result["status"], "ok", result)
                self.assertAlmostEqual(result["force_magnitude"], REACTION, places=6)


class ConvergeTests(_Doors):
    def study(self, run: str, sizes, json_body: bool = False):
        calls = []
        before = listing(run_dir(run))
        with recorders(calls), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            if json_body:
                value = convergence._study_body(
                    [str(F["project"]), run, "--sizes", ",".join(f"{s:g}" for s in sizes), "--json"])
            else:
                try:
                    value = convergence.run_convergence_study(F["project"], run, sizes)
                except PipelineError as fault:
                    value = fault
        self.assertEqual(calls, [], "a geometry read, mesh build or solve was reached")
        self.assertFalse(run_layout.studies_dir(run_dir(run)).exists(), "a study folder was made")
        self.assertEqual(listing(run_dir(run)), before)
        return value

    def test_the_study_refuses_before_its_first_mesh(self):
        for run, mesher in REFUSED_RUNS.items():
            with self.subTest(run=run):
                fault = self.study(run, STUDY_SIZES[mesher])
                self.assertIsInstance(fault, convergence.StudyRefused, fault)
                self.assert_line(str(fault), run, convergence.DOOR_CONVERGE, word_of(run))
                body = self.study(run, STUDY_SIZES[mesher], json_body=True)
                self.assertEqual((body["status"], body["exit_code"]), ("refused", 1))
                self.assertEqual(sorted(body), ["command", "exit_code", "message", "project", "run", "status"])
                self.assert_line(body["message"], run, convergence.DOOR_CONVERGE, word_of(run))

    def test_the_human_command_raises_the_refusal(self):
        for run, mesher in MODAL_RUNS.items():
            with self.subTest(run=run), recorders([]), contextlib.redirect_stdout(io.StringIO()), \
                    self.assertRaises(convergence.StudyRefused) as caught:
                convergence.main([str(F["project"]), run, "--sizes", "6,5"])
            self.assert_line(str(caught.exception), run, convergence.DOOR_CONVERGE)

    def test_a_type_that_cannot_be_read_is_an_error_not_a_refusal(self):
        with tempfile.TemporaryDirectory() as holder:
            project = Path(holder) / PROJECT
            shutil.copytree(F["project"] / run_layout.RUNS_FOLDER / "m_tet",
                            run_layout.run_root(project, "m_tet"))
            run_layout.config_file(run_layout.run_root(project, "m_tet")).write_text(
                'ANALYSIS = ["modal"]\n', encoding="utf-8")
            calls = []
            with recorders(calls), contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                body = convergence._study_body([str(project), "m_tet", "--sizes", "6,5", "--json"])
        self.assertEqual((body["status"], body["exit_code"]), ("error", 1))
        self.assertIn("not a dictionary", body["message"])
        self.assertEqual(calls, [])

    def test_the_static_twins_reach_their_tet_and_hex_build(self):
        with tempfile.TemporaryDirectory() as holder:
            project = Path(holder).resolve() / PROJECT
            shutil.copytree(F["project"], project, symlinks=True)
            for run, mesher in STATIC_RUNS.items():
                with self.subTest(run=run):
                    calls = []
                    with recorders(calls), contextlib.redirect_stdout(io.StringIO()), \
                            self.assertRaises(Reached):
                        convergence.run_convergence_study(project, run, STUDY_SIZES[mesher])
                    self.assertEqual(calls[-1], "build_run_hex_mesh" if mesher == "hex" else "build_run_mesh")
                    self.assertFalse(run_layout.lock_file(run_layout.run_root(project, run)).exists())


class CheckTests(_Doors):
    def check(self, run: str, *words):
        calls, out, err = [], io.StringIO(), io.StringIO()
        before = listing(run_dir(run))
        with recorders(calls), mock.patch.object(sys, "stdout", out), mock.patch.object(sys, "stderr", err):
            try:
                value = tool.main([str(F["project"]), run, "--trials", "2", *words])
            except PipelineError as fault:
                value = fault
        self.assertEqual(calls, [], "the solver was looked up or started")
        self.assertEqual(listing(run_dir(run)), before)
        self.assertEqual(list(run_layout.raw_dir(run_dir(run)).glob(run_layout.DETERMINISM_TRIAL_PREFIX + "*")), [])
        return value, out.getvalue(), err.getvalue()

    def test_the_check_refuses_before_any_solver_start(self):
        for run in REFUSED_RUNS:
            with self.subTest(run=run, form="human"):
                fault, out, _ = self.check(run)
                self.assertIsInstance(fault, ao.NotStaticRun, fault)
                self.assert_line(str(fault), run, tool.DOOR_CHECK, word_of(run))
                self.assert_nothing_shown(out)
            with self.subTest(run=run, form="json"):
                code, out, err = self.check(run, "--json")
                body = json.loads(out)
                self.assertEqual((code, body["status"], body["exit_code"]), (1, "not_static", 1))
                self.assertEqual((body["solves_run"], body["trial_folders_left"], body["results"],
                                  body["solver"], body["input"]), (0, [], [], None, None))
                self.assertEqual(check_json.read_child_body(out.encode("utf-8"), code), body)
                self.assert_line(body["message"], run, tool.DOOR_CHECK, word_of(run))

    def test_the_status_word_of_the_body(self):
        self.assertEqual((check_json.NOT_STATIC, check_json.STATUS_CODES["not_static"]), ("not_static", 1))
        self.assertIn("not_static 1", " ".join(check_json.__doc__.split()))

    def test_the_static_twins_reach_their_first_trial_solve(self):
        for run in STATIC_RUNS:
            with self.subTest(run=run):
                calls = []
                with recorders(calls), contextlib.redirect_stdout(io.StringIO()), self.assertRaises(Reached):
                    tool.main([str(F["project"]), run, "--trials", "2"])
                self.assertEqual(calls, ["check_solver_available", "_solve_once"])
                self.assertFalse(run_layout.lock_file(run_dir(run)).exists())


# --------------------------------------------------------------------------- K1b the run screen
def entries(text: str, head: str) -> dict:
    """{title: number} of the LAST numbered screen under `head` in a captured text."""
    found = {}
    for line in text.rsplit(head, 1)[-1].splitlines():
        if match := re.match(r"\s+(\d+)\. (.*)$", line):
            found.setdefault(match.group(2), int(match.group(1)))
    return found


class Typed:
    """Scripted answers for input(): a text as it stands, or (head, title): the number the title
    has on the LAST screen printed under head (an entry is picked by its number)."""

    def __init__(self, out: io.StringIO, answers: list):
        self.out, self.answers = out, list(answers)

    def __call__(self, prompt: str = "") -> str:
        if not self.answers:
            raise AssertionError("the menu asked more than the script holds")
        answer = self.answers.pop(0)
        if isinstance(answer, tuple):
            head, title = answer
            numbers = entries(self.out.getvalue(), head)
            if title not in numbers:
                raise AssertionError(f"{title!r} is not on the screen {head!r}: {numbers}")
            return str(numbers[title])
        return answer


class RunScreenTests(_Doors):
    def test_the_three_entries_print_the_line_and_come_back(self):
        holder = tempfile.TemporaryDirectory(prefix="g512d1_menu_")
        self.addCleanup(holder.cleanup)
        ccx, marker = standin_ccx(Path(holder.name).resolve())
        real_run = subprocess.run
        children = []

        def captured(command, **kwargs):
            kwargs.update(capture_output=True, text=True)
            done = real_run(command, **kwargs)
            children.append(done)
            return done

        for run in MODAL_RUNS:
            with self.subTest(run=run):
                head = f"Mesh Convergence  -  {PROJECT} / {run}"
                out = io.StringIO()
                script = Typed(out, [(RUN_HEAD, "Reaction at a tagged face"),
                                     (RUN_HEAD, "Check mesh convergence"),
                                     (head, "Add mesh sizes to study"), "/b",
                                     (RUN_HEAD, "Check solver determinism"), "/b"])
                calls, hooks = [], []
                before = listing(run_dir(run))
                with mock.patch.object(cli, "PROJECTS_DIR", F["projects"]), \
                        mock.patch.dict(os.environ, {"CCX_PATH": str(ccx), "FEA_NO_GUI": "1"}), \
                        mock.patch.object(cli.subprocess, "run", captured), \
                        mock.patch("builtins.input", script), recorders(calls), \
                        reaction_hooks(hooks, config=False), \
                        contextlib.redirect_stdout(out):
                    cli.run_menu(PROJECT, run)
                text = out.getvalue()
                self.assertEqual(script.answers, [])
                self.assertEqual((calls, hooks), ([], []))
                reaction_part, rest = text.split("Mesh Convergence", 1)
                self.assert_line(reaction_part.rsplit(RUN_HEAD, 1)[0], run, reaction_probe.DOOR_REACTION)
                self.assertNotIn("Reaction at which tagged face?", text)
                self.assertGreaterEqual(text.count(head), 2, "the convergence screen did not come back")
                self.assertNotIn("Enter mesh sizes to test", text)
                self.assert_line(text.split(head)[1], run, convergence.DOOR_CONVERGE)
                done = children[-1]
                self.assertIn("tools.check_solver_determinism", " ".join(done.args))
                self.assertEqual(done.returncode, 1)
                self.assert_line(done.stderr, run, tool.DOOR_CHECK)
                self.assert_nothing_shown(done.stdout)
                self.assert_nothing_shown(text)
                self.assertFalse(marker.exists(), "the stand-in solver was started")
                self.assertFalse(run_layout.studies_dir(run_dir(run)).exists())
                self.assertEqual(listing(run_dir(run)), before)


# --------------------------------------------------------------------------- K1 and K3 as processes
@unittest.skipIf(sys.platform == "win32", "the stand-in solver is a shell script")
class ProcessTests(_Doors):
    @classmethod
    def setUpClass(cls):
        cls.workspace, cls.project = copy_workspace("g512d1_proc_")
        cls.ccx, cls.marker = standin_ccx(cls.workspace.parent)

    def setUp(self):
        self.before = {run: listing(run_layout.run_root(self.project, run)) for run in MODAL_RUNS}
        patcher = mock.patch.dict(os.environ, {"CCX_PATH": str(self.ccx)})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.unchanged)

    def unchanged(self):
        for run in MODAL_RUNS:
            folder = run_layout.run_root(self.project, run)
            self.assertEqual(listing(folder), self.before[run])
            self.assertFalse(run_layout.studies_dir(folder).exists())
        self.assertFalse(self.marker.exists(), "the stand-in solver was started")

    def fea(self, *words):
        done = processes.start(self.workspace, processes.FEA, list(words), timeout=300)
        return done.returncode, done.stdout.decode("utf-8"), done.stderr.decode("utf-8")

    def test_reaction(self):
        from mcp_server import runner
        env = dict(os.environ, FEA_WORKSPACE=str(self.workspace), FEA_NO_GUI="1")
        for run in MODAL_RUNS:
            with self.subTest(run=run, door="fea reaction --json"):
                code, out, err = self.fea("reaction", PROJECT, run, "FIXED_END", "--json")
                body = json.loads(out)
                self.assertEqual((code, body["status"], body["reason"]), (1, "refused", "not_static"))
                self.assert_line(body["message"], run, reaction_probe.DOOR_REACTION)
            with self.subTest(run=run, door="fea reaction"):
                code, out, err = self.fea("reaction", PROJECT, run, "FIXED_END")
                self.assertEqual(code, 1)
                self.assert_line(out, run, reaction_probe.DOOR_REACTION)
            with self.subTest(run=run, door="MCP reaction"):
                answer = runner.run_command("reaction", {"project": PROJECT, "run": run, "tag": "FIXED_END"},
                                            environ=env)
                self.assertEqual((answer["status"], answer["exit_code"]), ("error", 1), answer)
                self.assertEqual((answer["data"]["status"], answer["data"]["reason"]), ("refused", "not_static"))
                self.assert_line(answer["data"]["message"], run, reaction_probe.DOOR_REACTION)
                self.assert_nothing_shown(json.dumps(answer))

    def test_converge(self):
        sizes = ",".join(f"{s:g}" for s in FAR_SIZES)
        for run in MODAL_RUNS:
            with self.subTest(run=run, door="fea converge --json"):
                code, out, err = self.fea("converge", PROJECT, run, "--sizes", sizes, "--json")
                body = json.loads(out)
                self.assertEqual((code, body["status"], body["exit_code"]), (1, "refused", 1))
                self.assert_line(body["message"], run, convergence.DOOR_CONVERGE)
            with self.subTest(run=run, door="fea converge"):
                code, out, err = self.fea("converge", PROJECT, run, "--sizes", sizes)
                self.assertEqual(code, 1)
                self.assert_line(err, run, convergence.DOOR_CONVERGE)
                self.assert_nothing_shown(out)

    def test_check(self):
        for run in MODAL_RUNS:
            with self.subTest(run=run, door="fea check --json"):
                code, out, err = self.fea("check", PROJECT, run, "--trials", "2", "--json")
                body = json.loads(out)
                self.assertEqual((code, body["status"], body["exit_code"], body["solves_run"]),
                                 (1, "not_static", 1, 0))
                self.assert_line(body["message"], run, tool.DOOR_CHECK)
            with self.subTest(run=run, door="fea check"):
                code, out, err = self.fea("check", PROJECT, run, "--trials", "2")
                self.assertEqual(code, 1)
                self.assert_line(err, run, tool.DOOR_CHECK)
                self.assert_nothing_shown(out)


# --------------------------------------------------------------------------- K2 and K3 the jobs
@unittest.skipIf(SKIP_JOBS, "a background job needs a POSIX process group")
class JobTests(_Doors):
    LIMIT = 120     # seconds a job is given to end (CRITIC_PLAN C-2)

    @classmethod
    def setUpClass(cls):
        cls.workspace, cls.project = copy_workspace("g512d1_job_")
        cls.ccx, cls.marker = standin_ccx(cls.workspace.parent)

    def status(self, run: str) -> dict:
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", self.workspace / "projects"), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            cli.main(["run-status", PROJECT, run, "--json"])
        return json.loads(out.getvalue())

    def ended(self, run: str) -> dict:
        deadline = time.monotonic() + self.LIMIT
        while True:
            body = self.status(run)
            if body["status"] != "running":
                return body
            if time.monotonic() > deadline:
                record = run_job.read_record(run_layout.run_root(self.project, run))
                with contextlib.suppress(OSError):
                    os.killpg(record["pid"], signal.SIGKILL)
                self.fail(f"the job of {run} did not end in {self.LIMIT} s")
            time.sleep(0.5)

    def test_the_jobs_end_with_the_line(self):
        from mcp_server import runner
        # The in-process rows first (CRITIC_PLAN C-2): the guard refuses both runs.
        for run in MODAL_RUNS:
            with self.assertRaises(ao.NotStaticRun):
                ao.refuse_unless_static(run_layout.run_root(self.project, run), "a door")
        env = dict(os.environ, FEA_WORKSPACE=str(self.workspace), FEA_NO_GUI="1", CCX_PATH=str(self.ccx))
        rows = (("start-study", {"sizes": FAR_SIZES}, convergence.DOOR_CONVERGE, "refused", "refused"),
                ("start-check", {"trials": 2}, tool.DOOR_CHECK, "error", "not_static"))
        for run in MODAL_RUNS:
            folder = run_layout.run_root(self.project, run)
            for command, extra, door, status, inner in rows:
                with self.subTest(run=run, command=command):
                    started = runner.run_command(command, {"project": PROJECT, "run": run, **extra}, environ=env)
                    self.assertEqual((started["status"], started["data"]["status"]), ("ok", "started"), started)
                    body = self.ended(run)
                    self.assertEqual((body["status"], body["result"]["status"]), (status, inner), body)
                    self.assert_line(body["result"]["message"], run, door)
                    answer = runner.run_command("run-status", {"project": PROJECT, "run": run}, environ=env)
                    self.assertEqual((answer["status"], answer["data"]["status"]), ("error", status), answer)
                    self.assertEqual(answer["data"]["result"]["status"], inner)
                    self.assert_line(answer["data"]["result"]["message"], run, door)
                    self.assert_line(answer["data"]["message"], run, door)
                    self.assertFalse(self.marker.exists(), "the stand-in solver was started")
                    self.assertFalse(run_layout.studies_dir(folder).exists(), "a study folder was made")
                    self.assertEqual(list(run_layout.raw_dir(folder).glob(
                        run_layout.DETERMINISM_TRIAL_PREFIX + "*")), [])
                    self.assertFalse(run_layout.lock_file(folder).exists(), "a lock of the run stands")


if __name__ == "__main__":
    unittest.main()
