"""G5.1.2.d3: the mesh node target of a modal run, its analysis type in `fea status` and `fea list`
(and the MCP tools project_status and list_projects), summary, start-run and run-status on a modal
run, and the RESULTS and CHECKS entries of its run screen (part 4 of 4 of the doors of G5.1.2.d).

Fixture (setUpModule), nothing meshed or solved: project beamcopy (the beam 400 x 20 x 20 mm) with
runs written by `fea setup --config`'s own writer (tagging.setup_config.write_run_from_config):
m_tet and m_hex (modal, ANALYSIS {"type": "modal", "modes": 10}), their static twins s_tet and
s_hex; hand-written n_tet and n_hex: a modal block with "nlgeom": true written into it by hand.
Each run holds a mesh RECORD (meshing.mesh_run_state.save_state; mesher "tet" or "hex", no mesh
file) and the stand-in results of G5.1.2.d (a .frd whose LAST set holds PEAK mm, a saved report
that holds PEAK and an `increment N of M` caption) and of G5.1.2.d1 (a parsed_results.npz whose
reaction at FIXED_END is REACTION N, a solver input with a frequency step). Project kinds, for the
listings: s_tet/s_hex static, m_tet/m_hex modal, b_tet/b_hex with the type word "buckling",
u_tet (ANALYSIS is no dictionary) and u_hex (the file raises), p_tet (modal, the file PRINTS a
line) and x_hex (the file calls sys.exit(3)).

    Q1  the sizing reads the ONE named value core.resource_policy.TARGET_NODES_MODAL through
        target_nodes("modal") on the tet loop (size_tet_mesh, injected build: no mesh) and the hex
        target (hex_target_plan, given geometry: nothing built); the detail line of `fea mesh` and
        the menu's node-limit line say "modal".
    Q5a a modal block with nlgeom written by hand gets no target: the sizing ends with the text of
        G5.1.2.a's rule modal_with_nlgeom before any build (a guard kept, not the case that must
        fail).
    Q2  `fea list` (text and --json), `fea status --json` and the MCP tools give analysis_type
        static, modal, buckling, and null with analysis_type_error for the unreadable runs (never
        static); a print and a sys.exit of one run_config.py leave ONE JSON object, status ok.
    Q5b the must-fail case: the run whose type word is "buckling" is shown with that word (at the
        parent commit the key is absent).
    Q3  `fea summary` prints the stored summary as it is; `fea start-run` and `fea run-status` show
        the job's end on this fixture (since G5.1.2.e the modal path's mesh test: the record says a
        mesh was built, the file is missing): a real job on a workspace copy, the solver a stand-in
        that leaves a marker, the run without a mesh file.
    Q4  the run screen (cli.run_menu) driven headless by scripted answers: View results, Generate
        report, Open a saved report, Open results in ParaView, Reaction at a tagged face, Check mesh
        convergence (Add mesh sizes to study), Check solver determinism each print the line of its
        door and the screen comes back; no text holds PEAK, the stand-in's reaction or an
        `increment N of M` caption.

Run with (no window is opened):
    FEA_NO_GUI=1 python -m unittest tests.test_modal_doors_g512d3 -v
"""

import contextlib
import hashlib
import io
import json
import os
import re
import shutil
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
import run as run_module
import view
from core import resource_policy as policy
from core import run_layout
from core.logging_setup import PipelineError
from meshing import mesh_run_state, mesh_sizing
from tagging import setup_config
from tests import _gm12d_cases as processes
from tests import _project_builder as beam
from tests.test_result_doors_g512d import CAPTION, FIXTURES, PEAK_WORDS, standin_frd
from tools import check_solver_determinism as check_tool     # initialises Gmsh (LESSONS): imported once
from tools import convergence, mesh_cli, reaction_probe

PROJECT = "beamcopy"
KINDS = "kinds"
FIXED = {"target": "FIXED_END", "dof": [1, 2, 3]}
FORCE = {"target": "LOAD_FACE", "type": "force", "vector": [0, -500, 0]}
MODAL_CONFIG = {"material": "ss304", "constraints": [FIXED], "analysis": {"type": "modal", "modes": 10}}
STATIC_CONFIG = {"material": "ss304", "constraints": [FIXED], "loads": [FORCE]}
HEAD_TEXT = 'MATERIAL = "ss304"\nCONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]\nLOADS = []\n'
NLGEOM_TEXT = HEAD_TEXT + 'ANALYSIS = {"type": "modal", "modes": 10, "nlgeom": True}\n'
MODAL_RUNS = {"m_tet": "tet", "m_hex": "hex"}
STATIC_RUNS = {"s_tet": "tet", "s_hex": "hex"}
NLGEOM_RUNS = {"n_tet": "tet", "n_hex": "hex"}
SIZE = {"tet": 5.0, "hex": 20.0 / 3.0}
BEAM = {"axial_length": 400.0, "side_a_length": 20.0, "side_b_length": 20.0,
        "side_a_tag": 1, "side_b_tag": 2}
MEASURE = mesh_sizing.PartMeasure(volume=400.0 * 20.0 * 20.0, area=2 * 400 * 20 * 2 + 2 * 20 * 20,
                                  spans=[20.0, 20.0, 400.0], thinnest=20.0, sweepable=True, axis_index=0)
GRID = [(y, z) for y in (0.0, 10.0, 20.0) for z in (0.0, 10.0, 20.0)]
REACTION = 4567.891
REACTION_WORDS = ("4567.8", "4567.9")
GIB = 1024 ** 3
RUN_HEAD = "What would you like to do?"
NOISE = "NOISE_G512D3"
# Project kinds: run -> (its run_config.py text or the config dict, its mesher, the analysis_type
# expected, a text the analysis_type_error must hold, or None for null). Written before the build.
KIND_RUNS = {
    "s_tet": (STATIC_CONFIG, "tet", "static", None),
    "s_hex": (STATIC_CONFIG, "hex", "static", None),
    "m_tet": (MODAL_CONFIG, "tet", "modal", None),
    "m_hex": (MODAL_CONFIG, "hex", "modal", None),
    "b_tet": (HEAD_TEXT + 'ANALYSIS = {"type": "buckling", "modes": 4}\n', "tet", "buckling", None),
    "b_hex": (HEAD_TEXT + 'ANALYSIS = {"type": "buckling", "modes": 4}\n', "hex", "buckling", None),
    "u_tet": (HEAD_TEXT + 'ANALYSIS = ["modal"]\n', "tet", None, "not a dictionary"),
    "u_hex": (HEAD_TEXT + 'ANALYSIS = 1 / 0\n', "hex", None, "ZeroDivisionError"),
    "p_tet": (HEAD_TEXT + f'print("{NOISE}")\nANALYSIS = {{"type": "modal", "modes": 10}}\n', "tet", "modal", None),
    "x_hex": (HEAD_TEXT + 'import sys\nsys.exit(3)\n', "hex", None, "SystemExit: 3"),
}

F = {}      # the fixture of this module


# --------------------------------------------------------------------------- the fixture
def _mesh_record(folder: Path, mesher: str) -> None:
    mesh_run_state.save_state(folder, mesher, SIZE[mesher], {"nodes": len(GRID)})


def _stand_in_results(project: Path, run: str, mesher: str) -> None:
    """G5.1.2.d's .frd (PEAK in its last set) and saved report; G5.1.2.d1's .npz and solver input."""
    folder = run_layout.run_root(project, run)
    results = run_layout.results_dir(folder)
    job = run_layout.jobname(project, run)
    frd = run_layout.frd_file(results, job)
    fixture = FIXTURES / ("hex_modal.frd" if mesher == "hex" else "tet_modal.frd")
    run_layout.ensure_parent(frd).write_text(standin_frd(fixture), encoding="utf-8")
    report = run_layout.report_file(folder, run)
    run_layout.ensure_parent(report).write_text(
        f"<html><body>Max displacement {PEAK_WORDS[0]} mm, increment 3 of 3</body></html>\n", encoding="utf-8")
    nodes = "".join(f"{i}, 0.0, {y}, {z}\n" for i, (y, z) in enumerate(GRID, start=1))
    run_layout.inp_file(results, job).write_text(
        "*NODE\n" + nodes + "*NSET,NSET=FIXED_END\n" + ",".join(str(i) for i in range(1, 10)) + "\n"
        "*STEP\n*FREQUENCY\n10\n*NODE FILE\nU\n*END STEP\n", encoding="utf-8")
    force = np.zeros((len(GRID), 3))
    force[:, 1] = REACTION / len(GRID)
    np.savez(run_layout.parsed_results_file(results), node_ids=np.arange(1, len(GRID) + 1),
             coordinates=np.array([[0.0, y, z] for y, z in GRID]), nodal_force=force,
             disp_magnitude=np.full(len(GRID), 0.25))


def _write(project: Path, run: str, source) -> None:
    if isinstance(source, dict):
        setup_config.write_run_from_config(project, run, source, physical_defaults=False, notes=[])
    else:
        beam.write_run_text(project, run, source)


def setUpModule():
    holder = tempfile.TemporaryDirectory(prefix="g512d3_")
    unittest.addModuleCleanup(holder.cleanup)
    tmp = Path(os.path.realpath(holder.name))
    workspace = processes.new_workspace(tmp)
    projects = workspace / "projects"
    project = beam.make_project(projects, PROJECT, previous_run="base")
    kinds = beam.make_project(projects, KINDS, previous_run="base")
    with contextlib.redirect_stdout(io.StringIO()):
        for run in MODAL_RUNS:
            _write(project, run, MODAL_CONFIG)
        for run in STATIC_RUNS:
            _write(project, run, STATIC_CONFIG)
        for run, (source, mesher, _, _) in KIND_RUNS.items():
            _write(kinds, run, source)
            _mesh_record(run_layout.run_root(kinds, run), mesher)
    for run in NLGEOM_RUNS:
        beam.write_run_text(project, run, NLGEOM_TEXT)
    for run, mesher in {**MODAL_RUNS, **STATIC_RUNS, **NLGEOM_RUNS}.items():
        _mesh_record(run_layout.run_root(project, run), mesher)
    for run, mesher in {**MODAL_RUNS, **STATIC_RUNS}.items():
        _stand_in_results(project, run, mesher)
    F.update(tmp=tmp, workspace=workspace, projects=projects, project=project, kinds=kinds)


def run_dir(run: str, project: Path | None = None) -> Path:
    return run_layout.run_root(project or F["project"], run)


def listing(folder: Path) -> dict:
    """{relative path: sha256} of every file under the folder (None for a folder)."""
    return {str(p.relative_to(folder)): (hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None)
            for p in sorted(Path(folder).rglob("*"))}


def copy_workspace(prefix: str) -> tuple[Path, Path]:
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
    """A step that must not be reached was reached."""


def stop(calls: list, name: str):
    def recorder(*args, **kwargs):
        calls.append(name)
        raise Reached(name)
    return recorder


# --------------------------------------------------------------------------- Q1 and Q5a: the sizing
class SizingTests(unittest.TestCase):
    def tet(self, run: str, project: Path | None = None) -> tuple:
        """size_tet_mesh with an injected build (no mesh): (the target the loop was given, the
        result). The build answers the target itself, so the loop accepts its first size."""
        seen = []

        def build(h: float) -> int:
            return seen[-1]

        real_loop = mesh_sizing.sizing_loop

        def loop(build_fn, target, *args, **kwargs):
            seen.append(target)
            return real_loop(build_fn, target, *args, **kwargs)

        with mock.patch.object(mesh_sizing, "sizing_loop", loop):
            result = mesh_sizing.size_tet_mesh(project or F["project"], run, build=build, measure=MEASURE,
                                               ram_bytes=16 * GIB)
        return seen[0], result

    def hex_target(self, run: str) -> tuple:
        try:
            plan = mesh_sizing.hex_target_plan(F["project"], run, geometry=dict(BEAM), measure=MEASURE)
        except mesh_sizing.TargetUndecided as undecided:
            return undecided.target, None
        return plan.target, plan

    def test_the_one_named_value(self):
        self.assertEqual((policy.TARGET_NODES_MODAL, policy.TARGET_NODES_LINEAR), (20_000, 20_000))
        self.assertEqual(policy.target_nodes(policy.KIND_MODAL), policy.TARGET_NODES_MODAL)
        text = (Path(policy.__file__)).read_text(encoding="utf-8")
        start = text.index("\nTARGET_NODES_MODAL = ")
        self.assertIn("PROVISIONAL", text[start:start + 400])
        with mock.patch.object(policy, "TARGET_NODES_MODAL", 12_345):
            self.assertEqual((policy.target_nodes("modal"), policy.target_nodes("linear"),
                              policy.target_nodes("nonlinear")), (12_345, 20_000, 10_000))
        for source in ("meshing/mesh_sizing.py", "cli.py", "tools/mesh_cli.py"):
            with self.subTest(source=source):
                code = (Path(cli.__file__).parent / source).read_text(encoding="utf-8")
                self.assertNotIn("20_000", code)
                self.assertNotIn("TARGET_NODES_MODAL", code)

    def test_the_tet_loop_takes_it(self):
        for run in MODAL_RUNS:          # the tet loop on the run of either mesh record
            with self.subTest(run=run):
                target, result = self.tet(run)
                self.assertEqual((target, result.kind, result.nodes), (policy.TARGET_NODES_MODAL, "modal", 20_000))
                with mock.patch.object(policy, "TARGET_NODES_MODAL", 12_345):
                    self.assertEqual(self.tet(run)[0], 12_345)
        for run in STATIC_RUNS:
            with self.subTest(run=run):
                target, result = self.tet(run)
                self.assertEqual((target, result.kind), (policy.TARGET_NODES_LINEAR, "linear"))
                with mock.patch.object(policy, "TARGET_NODES_MODAL", 12_345):
                    self.assertEqual(self.tet(run)[0], 20_000)

    def test_the_hex_target_takes_it(self):
        for run in MODAL_RUNS:
            with self.subTest(run=run):
                target, plan = self.hex_target(run)
                self.assertIsNotNone(plan)
                self.assertEqual((target, plan.kind), (policy.TARGET_NODES_MODAL, "modal"))
                with mock.patch.object(policy, "TARGET_NODES_MODAL", 12_345):
                    self.assertEqual(self.hex_target(run)[0], 12_345)
        for run in STATIC_RUNS:
            with self.subTest(run=run):
                target, plan = self.hex_target(run)
                self.assertEqual((target, plan.kind), (policy.TARGET_NODES_LINEAR, "linear"))

    def test_the_detail_line_and_the_node_limit_line_say_modal(self):
        for run in MODAL_RUNS:
            with self.subTest(run=run):
                _, result = self.tet(run)
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    mesh_cli.print_report(result)
                self.assertIn("tet mesh for a modal run;", out.getvalue())
                line = cli._node_limit_line(F["project"], run, 150_000)
                self.assertEqual(line, "Over the solver node limit: 150,000 nodes, limit 100,000 (modal run). "
                                       "The solve stops at this limit unless the risk is accepted.")
                self.assertEqual(cli._node_limit_line(F["project"], run, 20_000), "")

    def test_q5a_a_modal_block_with_nlgeom_gets_no_target(self):
        """Guard kept (CRITIC_PLAN C-5 (a)): G5.1.2.a's refusal, no target, no build, tet and hex."""
        for run, mesher in NLGEOM_RUNS.items():
            with self.subTest(run=run):
                calls = []
                with mock.patch.object(mesh_sizing, "sizing_loop", stop(calls, "sizing_loop")), \
                        self.assertRaises(PipelineError) as tet_fault:
                    mesh_sizing.size_tet_mesh(F["project"], run, build=stop(calls, "build"), measure=MEASURE,
                                              ram_bytes=16 * GIB)
                with self.assertRaises(PipelineError) as hex_fault:
                    mesh_sizing.hex_target_plan(F["project"], run, geometry=dict(BEAM), measure=MEASURE)
                self.assertEqual(calls, [])
                for fault in (tet_fault.exception, hex_fault.exception):
                    self.assertNotIsInstance(fault, mesh_sizing.TargetUndecided)
                    self.assertIn("a modal analysis together with large deflection (nlgeom)", str(fault))
                    self.assertIn("Remove 'nlgeom' from this modal ANALYSIS.", str(fault))
                line = cli._node_limit_line(F["project"], run, 150_000)
                self.assertTrue(line.startswith("Solver node limit not checked: "), line)
                self.assertNotIn("nonlinear", line.replace("large deflection (nlgeom)", ""))


# --------------------------------------------------------------------------- Q2 and Q5b: status and list
def expected_keys(run: str) -> tuple:
    return KIND_RUNS[run][2], KIND_RUNS[run][3]


class ListingTests(unittest.TestCase):
    maxDiff = None

    def in_process(self, argv: list) -> tuple:
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", F["projects"]), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(argv)
        return code, out.getvalue(), err.getvalue()

    def assert_runs(self, runs: list) -> None:
        """Every run of project kinds carries the two keys right after marks, as written above."""
        by_name = {run["name"]: run for run in runs}
        self.assertEqual(sorted(by_name), sorted(["base", *KIND_RUNS]))
        self.assertEqual((by_name["base"]["analysis_type"], by_name["base"]["analysis_type_error"]), ("static", None))
        for name, run in by_name.items():
            self.assertEqual(list(run)[:4], ["name", "marks", "analysis_type", "analysis_type_error"], name)
            if name == "base":
                continue
            word, error = expected_keys(name)
            with self.subTest(run=name):
                self.assertEqual(run["analysis_type"], word)
                if error is None:
                    self.assertIsNone(run["analysis_type_error"])
                else:
                    self.assertIn(error, run["analysis_type_error"])
                    self.assertNotEqual(run["analysis_type"], "static")

    def kinds_entry(self, body: dict) -> dict:
        return next(entry for entry in body["projects"] if entry["name"] == KINDS)

    def test_list_json_in_process(self):
        code, out, err = self.in_process(["list", "--json"])
        body = json.loads(out)         # the WHOLE stdout is one object: the print went elsewhere
        self.assertEqual((code, body["status"]), (0, "ok"))
        self.assertNotIn(NOISE, out)
        self.assertIn(NOISE, err)      # the file WAS run (the row can fail)
        self.assert_runs(self.kinds_entry(body)["runs"])
        project = next(entry for entry in body["projects"] if entry["name"] == PROJECT)
        types = {run["name"]: run["analysis_type"] for run in project["runs"]}
        self.assertEqual({name: types[name] for name in (*MODAL_RUNS, *STATIC_RUNS)},
                         {"m_tet": "modal", "m_hex": "modal", "s_tet": "static", "s_hex": "static"})

    def test_status_json_in_process(self):
        code, out, _ = self.in_process(["status", KINDS, "--json"])
        body = json.loads(out)
        self.assertEqual((code, body["status"], body["message"]), (0, "ok", None))
        runs = body["project"]["runs"]
        self.assert_runs(runs)
        for run in runs:
            self.assertEqual(list(run), ["name", "marks", "analysis_type", "analysis_type_error", "mesh_state",
                                         "mesh_reason", "mesh_previous", "mesh_before_build", "mesh_error"])

    def test_list_text(self):
        code, out, _ = self.in_process(["list"])
        self.assertEqual(code, 0)
        runs_of, project = {}, None
        for line in out.splitlines():
            if re.match(r"^  \S", line):
                project = line.split()[0]
            elif line.startswith("      "):
                runs_of.setdefault(project, {})[line.split()[0]] = line
        got = runs_of[KINDS]
        expected = {"static": "", "modal": "   [modal]", "buckling": "   [buckling]", None: "   [analysis type unreadable]"}
        for name in KIND_RUNS:
            with self.subTest(run=name):
                self.assertEqual(got[name], f"      {name:<16} not run" + expected[expected_keys(name)[0]])
        self.assertEqual(got["base"], f"      {'base':<16} not run")
        mine = runs_of[PROJECT]
        for name in STATIC_RUNS:        # a static run's line as before: the marks only
            self.assertEqual(mine[name], f"      {name:<16} solved, report")
        for name in MODAL_RUNS:
            self.assertEqual(mine[name], f"      {name:<16} solved, report   [modal]")
        self.assertNotIn("static", out)

    def test_the_two_helpers(self):
        for word, suffix in (("static", ""), ("modal", "   [modal]"), ("unreadable", "   [unreadable]"),
                             (None, "   [analysis type unreadable]")):
            with self.subTest(word=word):
                self.assertEqual(cli.run_type_suffix({"analysis_type": word, "analysis_type_error": None}), suffix)
        with mock.patch.object(cli, "PROJECTS_DIR", F["projects"]), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.run_type_keys(KINDS, "x_hex"), {"analysis_type": None,
                                                                 "analysis_type_error": "SystemExit: 3"})
            missing = cli.run_type_keys(KINDS, "no_such_run")
        self.assertIsNone(missing["analysis_type"])
        self.assertTrue(missing["analysis_type_error"].startswith("PipelineError: "), missing)

    def test_as_processes_and_through_the_mcp_tools(self):
        """The real commands as child processes, and the two MCP tools through the runner: ONE JSON
        object each, status ok, the same type keys (the print and the sys.exit of two files too)."""
        from mcp_server import runner
        for words in (["list", "--json"], ["status", KINDS, "--json"]):
            with self.subTest(words=words):
                done = processes.start(F["workspace"], processes.FEA, words, timeout=300)
                out = done.stdout.decode("utf-8")
                self.assertEqual(done.returncode, 0, done.stderr[-800:])
                body = json.loads(out)
                self.assertEqual(body["status"], "ok")
                self.assertNotIn(NOISE, out)
                runs = body["project"]["runs"] if words[0] == "status" else self.kinds_entry(body)["runs"]
                self.assert_runs(runs)
        env = dict(os.environ, FEA_WORKSPACE=str(F["workspace"]), FEA_NO_GUI="1")
        for command, params in (("list", {}), ("status", {"project": KINDS})):
            with self.subTest(tool=command):
                answer = runner.run_command(command, params, environ=env)
                self.assertEqual((answer["status"], answer["exit_code"]), ("ok", 0), answer)
                data = answer["data"]
                runs = data["project"]["runs"] if command == "status" else self.kinds_entry(data)["runs"]
                self.assert_runs(runs)

    def test_q5b_the_unknown_word_is_shown_as_it_stands(self):
        """The case that must fail at the parent commit (no analysis_type key there)."""
        _, out, _ = self.in_process(["status", KINDS, "--json"])
        runs = {run["name"]: run for run in json.loads(out)["project"]["runs"]}
        for name in ("b_tet", "b_hex"):
            with self.subTest(run=name):
                self.assertEqual((runs[name]["analysis_type"], runs[name]["analysis_type_error"]), ("buckling", None))
        _, out, _ = self.in_process(["list", "--json"])
        runs = {run["name"]: run for run in self.kinds_entry(json.loads(out))["runs"]}
        self.assertEqual((runs["b_tet"]["analysis_type"], runs["b_hex"]["analysis_type"]), ("buckling", "buckling"))


# --------------------------------------------------------------------------- Q3: summary, start-run, run-status
@unittest.skipIf(sys.platform == "win32" or not hasattr(os, "killpg"), "a background job needs a POSIX process group")
class JobAndSummaryTests(unittest.TestCase):
    LIMIT = 120         # seconds a job is given to end

    @classmethod
    def setUpClass(cls):
        cls.workspace, cls.project = copy_workspace("g512d3_job_")
        cls.ccx, cls.marker = standin_ccx(cls.workspace.parent)

    def fea(self, *words):
        with mock.patch.dict(os.environ, {"CCX_PATH": str(self.ccx)}):
            done = processes.start(self.workspace, processes.FEA, list(words), timeout=300)
        return done.returncode, done.stdout.decode("utf-8"), done.stderr.decode("utf-8")

    def ended(self, run: str) -> dict:
        deadline = time.monotonic() + self.LIMIT
        while True:
            code, out, err = self.fea("run-status", PROJECT, run, "--json")
            body = json.loads(out)
            if body["status"] != "running":
                return body
            if time.monotonic() > deadline:
                self.fail(f"the job of {run} did not end in {self.LIMIT} s: {body}")
            time.sleep(0.5)

    def test_start_run_run_status_and_summary(self):
        # G5.1.2.e took out the stop line of G5.1.2.a: the job now takes the modal path to the shared
        # mesh test, which ends it on this fixture (a mesh RECORD, no mesh file) before any solver work.
        for run in MODAL_RUNS:
            with self.subTest(run=run):
                folder = run_layout.run_root(self.project, run)
                head = f"Mesh state for {PROJECT}/{run} says a mesh was built, but"
                line = (f"{head} {os.path.realpath(run_layout.mesh_file(folder))} is missing. "
                        f"Rebuild it via 'Mesh (Create/Edit)'.")
                code, out, err = self.fea("start-run", PROJECT, run, "--json")
                started = json.loads(out)
                self.assertEqual((code, started["status"]), (0, "started"), started)
                body = self.ended(run)
                self.assertEqual((body["result"]["command"], body["result"]["exit_code"],
                                  body["result"]["message"]), ("run", 1, line), body)
                self.assertIn(line, " ".join(str(body["message"]).split()), body)
                code, out, _ = self.fea("run-status", PROJECT, run)
                self.assertIn(head, " ".join(out.split()))
                self.assertIn("Rebuild it via 'Mesh (Create/Edit)'.", " ".join(out.split()))
                # nothing meshed, nothing solved
                self.assertFalse(self.marker.exists(), "the stand-in solver was started")
                self.assertFalse(run_layout.mesh_file(folder).exists(), "a mesh was built")
                self.assertEqual(list(run_layout.results_dir(folder).glob("*.inp")), [])
                # fea summary: the stored summary as it is
                summary = run_layout.summary_file(folder)
                self.assertTrue(summary.is_file())
                stored = summary.read_bytes().decode("utf-8")
                code, out, _ = self.fea("summary", PROJECT, run, "--json")
                body = json.loads(out)
                self.assertEqual((code, body["status"], body["summary_text"]), (0, "ok", stored))
                code, out, _ = self.fea("summary", PROJECT, run)
                self.assertEqual(code, 0)
                self.assertIn(stored.rstrip(), out)


# --------------------------------------------------------------------------- Q4: the run screen
def entries(text: str, head: str) -> dict:
    """{title: number} of the LAST numbered screen under `head` in a captured text."""
    found = {}
    for line in text.rsplit(head, 1)[-1].splitlines():
        if match := re.match(r"\s+(\d+)\. (.*)$", line):
            found.setdefault(match.group(2), int(match.group(1)))
    return found


class Typed:
    """Scripted answers for input(): a text as it stands, or (head, title): the number the title
    has on the LAST screen printed under head."""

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


ENTRIES = ("View results", "Generate report", "Open a saved report", "Open results in ParaView",
           "Reaction at a tagged face", "Check mesh convergence", "Check solver determinism")


class RunScreenTests(unittest.TestCase):
    def assert_line(self, text: str, run: str, door: str) -> None:
        flat = " ".join(str(text).split())
        self.assertIn(f"Run {PROJECT}/{run} ", flat)
        self.assertIn('is a modal analysis (ANALYSIS "type": "modal")', flat)
        self.assertIn(" ".join(door.split()), flat)
        self.assertIn("Nothing was read, opened or written.", flat)

    def assert_nothing_shown(self, text: str) -> None:
        for word in (*PEAK_WORDS, *REACTION_WORDS):
            self.assertNotIn(word, text, "a number of a result was shown")
        self.assertIsNone(CAPTION.search(text), "a load-step caption was shown")

    def test_every_results_and_checks_entry_gives_its_line_and_comes_back(self):
        from postprocessing import frd_parser
        from viewing import report_writer, vtu_export
        holder = tempfile.TemporaryDirectory(prefix="g512d3_menu_")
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
                conv = f"Mesh Convergence  -  {PROJECT} / {run}"
                screen = f"  {PROJECT} / {run}  -  mesh state:"
                out = io.StringIO()
                script = Typed(out, [*((RUN_HEAD, title) for title in ENTRIES[:6]),
                                     (conv, "Add mesh sizes to study"), "/b",
                                     (RUN_HEAD, ENTRIES[6]), "/b"])
                calls = []
                children.clear()
                before = listing(run_dir(run))
                with contextlib.ExitStack() as stack:
                    stack.enter_context(mock.patch.object(cli, "PROJECTS_DIR", F["projects"]))
                    stack.enter_context(mock.patch.dict(os.environ, {"CCX_PATH": str(ccx), "FEA_NO_GUI": "1"}))
                    stack.enter_context(mock.patch.object(cli.subprocess, "run", captured))
                    stack.enter_context(mock.patch("builtins.input", script))
                    for owner, name in ((vtu_export, "find_vtu"), (vtu_export, "frd_to_vtu"), (view, "find_frd"),
                                        (frd_parser, "parse_frd"), (report_writer, "build_report"),
                                        (report_writer, "write_report"), (cli, "_vtu_field_choices"),
                                        (cli, "_ensure_vtu"), (cli, "_increment_choices"), (np, "load"),
                                        (check_tool, "_solve_once")):
                        stack.enter_context(mock.patch.object(owner, name, stop(calls, f"{owner.__name__}.{name}")))
                    stack.enter_context(mock.patch("tools.mesh_menu.build_run_mesh", stop(calls, "build_run_mesh")))
                    stack.enter_context(mock.patch("tools.mesh_menu.build_run_hex_mesh", stop(calls, "build_run_hex_mesh")))
                    stack.enter_context(mock.patch("run.run", stop(calls, "run.run")))
                    stack.enter_context(contextlib.redirect_stdout(out))
                    cli.run_menu(PROJECT, run)
                text = out.getvalue()
                self.assertEqual(script.answers, [])
                self.assertEqual(calls, [])
                # the screen came back after each of the seven entries (and was shown first)
                self.assertEqual(text.count(screen), 1 + len(ENTRIES))
                parts = text.split(screen)[1:]          # parts[i] = the screen i and what entry i printed
                self.assert_line(parts[0], run, view.DOOR_RESULTS)
                self.assert_line(parts[1], run, view.DOOR_REPORT)
                self.assert_line(parts[2], run, cli.DOOR_OPEN_REPORT)
                self.assert_line(parts[4], run, reaction_probe.DOOR_REACTION)
                self.assertNotIn("Reaction at which tagged face?", text)
                self.assert_line(parts[5].split(conv, 1)[1], run, convergence.DOOR_CONVERGE)
                self.assertNotIn("Enter mesh sizes to test", text)
                paraview, check = children[0], children[-1]
                self.assertEqual(len(children), 2)
                self.assertIn("--paraview", paraview.args)
                self.assertEqual(paraview.returncode, 1)
                self.assert_line(paraview.stderr, run, view.DOOR_PARAVIEW)
                self.assertIn("tools.check_solver_determinism", " ".join(check.args))
                self.assertEqual(check.returncode, 1)
                self.assert_line(check.stderr, run, check_tool.DOOR_CHECK)
                for captured_text in (text, paraview.stdout, paraview.stderr, check.stdout, check.stderr):
                    self.assert_nothing_shown(captured_text)
                self.assertFalse(marker.exists(), "the stand-in solver was started")
                self.assertFalse(run_layout.studies_dir(run_dir(run)).exists())
                self.assertEqual(listing(run_dir(run)), before)


if __name__ == "__main__":
    unittest.main()
