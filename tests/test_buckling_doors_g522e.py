"""G5.2.2.e: every other command meets a BUCKLING run with the right answer or one clear refusal
(no solver, nothing meshed; PLAN.md of the leaf with amendment A = CRITIC_PLAN C-1 to C-6).

Fixture (setUpModule): project beamcopy (the beam 400 x 20 x 20 mm) with runs written by `fea setup
--config`'s own writer (tagging.setup_config.write_run_from_config) from B1 (ss304, FIXED_END dof 1-3,
force [-1000, 0, 0] N on LOAD_FACE, ANALYSIS {"type": "buckling", "modes": 3}):
  b_tet, b_hex   a BUILT mesh record (mesher tet / hex), the stand-in result files of G5.2.2.d
                 (tests/fixtures/tet_buckle.* / hex_buckle.* as the run's .frd and .dat) and static
                 TRAPS: a parsed_results.npz whose reaction at FIXED_END is REACTION N and a saved
                 report page that holds TRAP_PEAK mm and an `increment N of M` caption;
  z_tet, z_hex   a built mesh record only (the sizing rows write their mesh state there);
  b_unk          b_tet's text with the type word "buckle" (a word no door knows).
The copy and edit rows (C-5: b0_tet, b0_hex, NO file under results/ and no report/) get a fresh
project per test, with a hand-made mesh record (mesher tet / hex).

    E1-E4  reaction, converge, check, view (every route, --report --json, view-picture --json),
           open-report and the run screen's entries: the ONE buckling line of
           analysis_options.not_static_line, asserted by equality, exit 1 / not_static; the result
           readers, the report writer and webbrowser.open are stand-ins that fail if called.
    E5     the automatic report after a run (run._report_after_run, called directly: N-2).
    E6-E10 copy-run, edit-run, the menu Copy a run and MCP edit_run: keys kept, a changed force
           accepted, a zero force refused with the buckling no-load words (C-1), --nlgeom on with
           the buckling_with_nlgeom words, --nlgeom off with analysis_type_refusal's line, a plastic
           material with the buckling_material_plastic words (C-2), --validation-force, a material
           without density accepted.
    E13    setup --config and presolve-check with a zero force or a zero pressure (C-1).
    E14    the node target TARGET_NODES_BUCKLING (PROVISIONAL), the tet loop, the hex target, the
           detail line and the node-limit line (C-4).
    F2     b_unk keeps the generic line.
    G5.2.1.b2 (RULING.md of that leaf): the --json bodies of view --report and view-picture (and so
           the MCP data of render_report and render_picture) leave out the key "increment" with
           status not_static on a run whose type word is neither static nor modal (b_tet, b_hex,
           b_unk, n_tet, n_hex); a modal run keeps it (null), and so does a run whose type cannot
           be read; on modal result files the run's type word decides (IncrementKeyTests).

Run with (no window is opened):
    FEA_NO_GUI=1 python -m unittest tests.test_buckling_doors_g522e -v
"""

import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
import webbrowser
from pathlib import Path
from unittest import mock

import numpy as np

import cli
import run as run_module
import view
from core import resource_policy as policy
from core import picture_json, run_layout, view_json
from core.logging_setup import PipelineError
from core.materials import material_loader
from meshing import mesh_run_state, mesh_sizing
from mcp_server import tools
from solving import analysis_options as ao
from tagging import config_patch, copy_run, setup_config
from tests import _gm12d_cases as processes
from tests import _project_builder as beam
from tests._scripted import typed
from tests.test_modal_doors_g512d1 import reaction_hooks, recorders
from tools import check_solver_determinism as check_tool     # initialises Gmsh (LESSONS): imported once
from tools import convergence, mesh_cli, presolve_check, reaction_probe

PROJECT = "beamcopy"
FIXED = {"target": "FIXED_END", "dof": [1, 2, 3]}
AXIAL = {"target": "LOAD_FACE", "type": "force", "vector": [-1000, 0, 0]}
B1 = {"material": "ss304", "constraints": [FIXED], "loads": [AXIAL],
      "analysis": {"type": "buckling", "modes": 3}}
RUNS = {"b_tet": "tet", "b_hex": "hex"}
SIZING_RUNS = {"z_tet": "tet", "z_hex": "hex"}
EDIT_RUNS = {"b0_tet": "tet", "b0_hex": "hex"}
# Round 2 (R2-2): the state a buckling run is in this version: a mesh record, NO results/, no
# report/, no solver input (.inp): every door of manual row 78 gives the buckling line first.
BARE_RUNS = {"n_tet": "tet", "n_hex": "hex"}
FIXTURES = Path(__file__).resolve().parent / "fixtures"
SIZE = {"tet": 5.0, "hex": 20.0 / 3.0}
GRID = [(y, z) for y in (0.0, 10.0, 20.0) for z in (0.0, 10.0, 20.0)]
REACTION = 4567.891
TRAP_PEAK = 8.76543
TRAP_WORDS = ("4567.8", "4567.9", "8.76543", "8.7654", "1.20599", "2.41197")
CAPTION = re.compile(r"increment \d+ of \d+", re.IGNORECASE)
NEVER = ("Hz", "frequency", "natural", "is a modal", "S_Mises", "von Mises", "Traceback",
         "UNEXPECTED ERROR", "does not know")
NOTHING = "Nothing was written."
GIB = 1024 ** 3
# G5.2.1.b2: the keys of a not_static body of a run whose type is neither static nor modal
REPORT_KEYS_NO_INCREMENT = [key for key in view_json.KEYS if key != "increment"]
PICTURE_KEYS_NO_INCREMENT = [key for key in picture_json.KEYS if key != "increment"]
BEAM = {"axial_length": 400.0, "side_a_length": 20.0, "side_b_length": 20.0,
        "side_a_tag": 1, "side_b_tag": 2}
MEASURE = mesh_sizing.PartMeasure(volume=400.0 * 20.0 * 20.0, area=2 * 400 * 20 * 2 + 2 * 20 * 20,
                                  spans=[20.0, 20.0, 400.0], thinnest=20.0, sweepable=True, axis_index=0)
RUN_HEAD = "What would you like to do?"
# the edit list of Copy a run without a validation force: 1 force, 2 axis, 3 material, 4 nlgeom, 5 done
FORCE_ENTRY, AXIS_ENTRY, MATERIAL_ENTRY, NLGEOM_ENTRY, DONE = "1", "2", "3", "4", "5"
YES, NO = "1", "2"

F = {}      # the fixture of this module


def buckling_line(run: str, door: str) -> str:
    """CRITIC_PLAN C-3: the exact line, written out here (not built by the function under test).
    G5.2.2.g: it names where the factor table of a solved buckling run is shown."""
    return (f"Run {PROJECT}/{run} has the analysis type 'buckling' (a buckling analysis), and {door} "
            f"shows the result of a static analysis only: a buckling run has no static result to show. "
            f"The buckling factor table of a solved buckling run is shown in its run summary (fea "
            f"summary) and under the key 'buckling' of fea summary --json and fea run --json; no door "
            f"of this version shows its buckled shapes yet. Nothing was read, opened or written.")


def flat(text) -> str:
    return " ".join(str(text).split())


def branch_text(found, branch: str) -> str:
    texts = [message for name, message in found if name == branch]
    assert len(texts) == 1, (branch, found)
    return texts[0]


NO_LOAD = branch_text(ao.buckling_problems(constraints=[FIXED], loads=[], symmetry_plane=None,
                                           gravity_present=False, validation=None), "buckling_without_load")
NLGEOM_WORDS = branch_text(ao._buckling_block_problems({"type": "buckling", "modes": 3, "nlgeom": True}),
                           "buckling_with_nlgeom")
PLASTIC_WORDS = branch_text(ao.buckling_problems(constraints=[FIXED], loads=[AXIAL], symmetry_plane=None,
                                                 gravity_present=False, validation=None,
                                                 material_name="benchmark_plastic", is_plastic=True),
                            "buckling_material_plastic")


# --------------------------------------------------------------------------- the fixture
def _traps(project: Path, run: str, mesher: str) -> None:
    folder = run_layout.run_root(project, run)
    mesh_run_state.save_state(folder, mesher, SIZE[mesher], {"nodes": len(GRID)})
    results = run_layout.results_dir(folder)
    job = run_layout.jobname(project, run)
    stem = "hex_buckle" if mesher == "hex" else "tet_buckle"
    run_layout.ensure_parent(run_layout.frd_file(results, job))
    shutil.copyfile(FIXTURES / f"{stem}.frd", run_layout.frd_file(results, job))
    shutil.copyfile(FIXTURES / f"{stem}.dat", run_layout.frd_file(results, job).with_suffix(".dat"))
    force = np.zeros((len(GRID), 3))
    force[:, 1] = REACTION / len(GRID)
    np.savez(run_layout.parsed_results_file(results), node_ids=np.arange(1, len(GRID) + 1),
             coordinates=np.array([[0.0, y, z] for y, z in GRID]), nodal_force=force,
             disp_magnitude=np.full(len(GRID), 0.25))
    report = run_layout.report_file(folder, run)
    run_layout.ensure_parent(report).write_text(
        f"<html><body>Max displacement {TRAP_PEAK} mm, increment 3 of 3</body></html>\n", encoding="utf-8")


def setUpModule():
    holder = tempfile.TemporaryDirectory(prefix="g522e_")
    unittest.addModuleCleanup(holder.cleanup)
    tmp = Path(os.path.realpath(holder.name))
    workspace = processes.new_workspace(tmp)
    projects = workspace / "projects"
    project = beam.make_project(projects, PROJECT, previous_run="base")
    with contextlib.redirect_stdout(io.StringIO()):
        for run in (*RUNS, *SIZING_RUNS, *BARE_RUNS):
            setup_config.write_run_from_config(project, run, B1, physical_defaults=False, notes=[])
    for run, mesher in RUNS.items():
        _traps(project, run, mesher)
    for run, mesher in {**SIZING_RUNS, **BARE_RUNS}.items():
        mesh_run_state.save_state(run_layout.run_root(project, run), mesher, SIZE[mesher], {"nodes": len(GRID)})
    text = run_layout.config_file(run_layout.run_root(project, "b_tet")).read_text(encoding="utf-8")
    beam.write_run_text(project, "b_unk", text.replace('"type": "buckling"', '"type": "buckle"'))
    _traps(project, "b_unk", "tet")
    F.update(tmp=tmp, workspace=workspace, projects=projects, project=project)


def run_dir(run: str, project: Path | None = None) -> Path:
    return run_layout.run_root(project or F["project"], run)


def listing(folder: Path) -> dict:
    """{relative path: sha256} of every file under the folder (None for a folder)."""
    return {str(p.relative_to(folder)): (hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None)
            for p in sorted(Path(folder).rglob("*"))}


@contextlib.contextmanager
def fail_if_called():
    """CRITIC_PLAN C-5: the readers and writers a static or modal door reaches after the guard,
    each a stand-in that fails the test when called. Yields the list of the calls made (none due)."""
    from postprocessing import frd_parser
    from viewing import report_writer, vtu_export
    calls = []

    def fail(name):
        def stand_in(*args, **kwargs):
            calls.append(name)
            raise AssertionError(f"{name} was called on a buckling run")
        return stand_in

    with contextlib.ExitStack() as stack:
        for owner, name in ((view, "find_frd"), (vtu_export, "find_vtu"), (vtu_export, "frd_to_vtu"),
                            (frd_parser, "parse_frd"), (report_writer, "build_report"),
                            (report_writer, "write_report"), (webbrowser, "open"),
                            (cli, "_vtu_field_choices"), (cli, "_ensure_vtu"), (cli, "_increment_choices")):
            stack.enter_context(mock.patch.object(owner, name, fail(f"{owner.__name__}.{name}")))
        yield calls


class _Lines(unittest.TestCase):
    def assert_clean(self, text) -> None:
        """F1 (in part): no trap number, no load-step caption, no static or modal word."""
        text = str(text)
        for word in (*TRAP_WORDS, *NEVER):
            self.assertNotIn(word, text)
        self.assertIsNone(CAPTION.search(text))


# --------------------------------------------------------------------------- the line (C-3)
class LineTests(unittest.TestCase):
    def test_the_buckling_line_by_equality(self):
        self.assertEqual(ao.not_static_line(f"{PROJECT}/b_tet", "buckling", "the door"),
                         buckling_line("b_tet", "the door"))

    def test_another_word_keeps_the_generic_line_and_modal_its_own(self):
        generic = ao.not_static_line("p/r", "buckle", "the door")
        self.assertIn("has the analysis type 'buckle'", generic)
        self.assertIn("which the door does not know", generic)
        self.assertIn('Use "static" or "modal"', generic)
        self.assertIn('is a modal analysis (ANALYSIS "type": "modal")', ao.not_static_line("p/r", "modal", "x"))


# --------------------------------------------------------------------------- E1-E5, F2
HUMAN_ROUTES = (
    (("--results",), view.DOOR_RESULTS),
    (("--results", "--screenshot", "SHOT"), view.DOOR_SCREENSHOT),
    (("--results", "--report-only"), view.DOOR_REPORT),
    (("--report",), view.DOOR_REPORT),
    (("--report", "--no-open"), view.DOOR_REPORT),
    (("--paraview",), view.DOOR_PARAVIEW),
    (("--export-vtu",), view.DOOR_EXPORT_VTU),
)


class DoorTests(_Lines):
    def door(self, run: str, call):
        """call() under the fail-if-called stand-ins and the recorders of the reaction, converge and
        check work; the run folder byte-identical; returns (value or the PipelineError, stdout)."""
        before = listing(run_dir(run))
        out, calls, work = io.StringIO(), [], []
        with fail_if_called() as calls, recorders(work), reaction_hooks(work), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()), \
                mock.patch.object(cli, "PROJECTS_DIR", F["projects"]):
            try:
                value = call()
            except PipelineError as fault:
                value = fault
        self.assertEqual((calls, work), ([], []), "a result reader or the work of the door was reached")
        self.assertEqual(listing(run_dir(run)), before, "a file of the run folder was written")
        self.assertFalse(run_layout.studies_dir(run_dir(run)).exists())
        return value, out.getvalue()

    def test_e4_every_view_route(self):
        for run in RUNS:
            for words, door in HUMAN_ROUTES:
                with self.subTest(run=run, words=words):
                    shot = str(F["tmp"] / f"shot_{run}.png")
                    argv = [str(F["project"]), run, *[shot if w == "SHOT" else w for w in words]]
                    fault, out = self.door(run, lambda: view.main(argv))
                    self.assertIsInstance(fault, ao.NotStaticRun, fault)
                    self.assertEqual(str(fault), buckling_line(run, door))
                    self.assertFalse(Path(shot).exists())
                    self.assert_clean(out)

    def test_e4_the_json_bodies(self):
        for run in RUNS:
            with self.subTest(run=run, door="report"):
                body, _ = self.door(run, lambda: view.json_body([str(F["project"]), run, "--report"]))
                self.assertEqual((body["status"], body["exit_code"], body["report_path"]), ("not_static", 1, None))
                self.assertEqual(body["message"], buckling_line(run, view.DOOR_REPORT))
                self.assertEqual(list(body), REPORT_KEYS_NO_INCREMENT)          # G5.2.1.b2
            with self.subTest(run=run, door="picture"):
                body, _ = self.door(run, lambda: view.json_picture_body(
                    [str(F["project"]), run, "--results", "--field", "U", "--picture"]))
                self.assertEqual((body["status"], body["exit_code"], body["picture_path"]), ("not_static", 1, None))
                self.assertEqual(body["message"], buckling_line(run, view.DOOR_PICTURE))
                self.assertEqual(list(body), PICTURE_KEYS_NO_INCREMENT)         # G5.2.1.b2

    def test_e4_open_report(self):
        opened = []
        for run in RUNS:
            with self.subTest(run=run):
                code, out = self.door(run, lambda: cli.open_report_command(PROJECT, run, []))
                self.assertEqual(code, 1)
                self.assertIn(buckling_line(run, cli.DOOR_OPEN_REPORT), flat(out))
                value, out = self.door(run, lambda: cli.open_saved_report(PROJECT, run, opener=opened.append))
                self.assertIsNone(value)
                self.assertIn(buckling_line(run, cli.DOOR_OPEN_REPORT), flat(out))
                self.assert_clean(out)
        self.assertEqual(opened, [])

    def test_e1_reaction(self):
        for run in RUNS:
            with self.subTest(run=run):
                code, out = self.door(run, lambda: reaction_probe.main(
                    [str(F["project"]), run, "FIXED_END", "--json"]))
                body = json.loads(out)
                self.assertEqual((code, body["status"], body["reason"]), (1, "refused", "not_static"))
                self.assertEqual(body["message"], buckling_line(run, reaction_probe.DOOR_REACTION))
                self.assert_clean(out)

    def test_e2_converge(self):
        for run in RUNS:
            with self.subTest(run=run):
                fault, _ = self.door(run, lambda: convergence.run_convergence_study(F["project"], run, [6.0, 5.0]))
                self.assertIsInstance(fault, convergence.StudyRefused, fault)
                self.assertEqual(str(fault), buckling_line(run, convergence.DOOR_CONVERGE))
                body, _ = self.door(run, lambda: convergence._study_body(
                    [str(F["project"]), run, "--sizes", "6,5", "--json"]))
                self.assertEqual((body["status"], body["exit_code"]), ("refused", 1))
                self.assertEqual(body["message"], buckling_line(run, convergence.DOOR_CONVERGE))

    def test_e3_check(self):
        for run in RUNS:
            with self.subTest(run=run):
                code, out = self.door(run, lambda: check_tool.main(
                    [str(F["project"]), run, "--trials", "2", "--json"]))
                body = json.loads(out)
                self.assertEqual((code, body["status"], body["solves_run"]), (1, "not_static", 0))
                self.assertEqual(body["message"], buckling_line(run, check_tool.DOOR_CHECK))
                fault, _ = self.door(run, lambda: check_tool.main([str(F["project"]), run, "--trials", "2"]))
                self.assertEqual(str(fault), buckling_line(run, check_tool.DOOR_CHECK))

    def test_e5_the_automatic_report_note(self):
        for run in RUNS:
            with self.subTest(run=run):
                rec = {"exit_code": 0, "status": "COMPLETED - result trusted"}
                self.door(run, lambda: run_module._report_after_run(F["project"], run, run_dir(run), rec, True))
                self.assertEqual(rec["report_note"],
                                 f"HTML report NOT written: {buckling_line(run, view.DOOR_REPORT)}")
                self.assertEqual((rec["exit_code"], rec["status"]), (0, "COMPLETED - result trusted"))

    def test_f2_an_unknown_word_keeps_the_generic_line(self):
        fault, _ = self.door("b_unk", lambda: view.main([str(F["project"]), "b_unk", "--results"]))
        self.assertIsInstance(fault, ao.NotStaticRun)
        self.assertEqual(str(fault), ao.not_static_line(f"{PROJECT}/b_unk", "buckle", view.DOOR_RESULTS))
        self.assertIn("does not know", str(fault))
        self.assertNotIn("a buckling analysis", str(fault))

    def test_f2_the_json_bodies_of_an_unknown_word_have_no_increment(self):
        """G5.2.1.b2: b_unk ("buckle") is neither static nor modal: no key increment (red at
        8efad65, where both bodies held "increment": null)."""
        body, _ = self.door("b_unk", lambda: view.json_body([str(F["project"]), "b_unk", "--report"]))
        self.assertEqual((body["status"], body["exit_code"]), ("not_static", 1))
        self.assertEqual(body["message"], ao.not_static_line(f"{PROJECT}/b_unk", "buckle", view.DOOR_REPORT))
        self.assertEqual(list(body), REPORT_KEYS_NO_INCREMENT)
        body, _ = self.door("b_unk", lambda: view.json_picture_body(
            [str(F["project"]), "b_unk", "--results", "--field", "U", "--picture"]))
        self.assertEqual((body["status"], body["exit_code"]), ("not_static", 1))
        self.assertEqual(list(body), PICTURE_KEYS_NO_INCREMENT)


# --------------------------------------------------------------------------- round 2: R2-2, R2-3
class BareRunDoorTests(_Lines):
    """R2-2: on a buckling run with NO results/, no report/ and no solver input (n_tet, n_hex), every
    door of manual row 78 gives the ONE buckling line, BEFORE any check of the results folder, the
    result files or the solver input (never "No results directory ... Run the analysis first" nor
    "has no solver input yet ... `fea run` ...": `fea run` stops a buckling run)."""

    door = DoorTests.door

    def bare(self, run: str) -> None:
        folder = run_dir(run)
        self.assertFalse(run_layout.results_dir(folder).exists())
        self.assertFalse(run_layout.report_file(folder, run).exists())
        self.assertEqual(list(folder.rglob("*.inp")), [])

    def test_r2_every_view_route(self):
        """Red at 0d3b722 (NoResults: "No results directory ... Run the analysis first.")."""
        for run in BARE_RUNS:
            self.bare(run)
            for words, door in HUMAN_ROUTES:
                with self.subTest(run=run, words=words):
                    shot = str(F["tmp"] / f"shot_{run}.png")
                    argv = [str(F["project"]), run, *[shot if w == "SHOT" else w for w in words]]
                    fault, out = self.door(run, lambda: view.main(argv))
                    self.assertIsInstance(fault, ao.NotStaticRun, fault)
                    self.assertEqual(str(fault), buckling_line(run, door))
                    self.assertFalse(Path(shot).exists())
                    self.assert_clean(out)
            self.bare(run)

    def test_r2_the_json_bodies_have_no_increment(self):
        """Red at 0d3b722 (status no_results). G5.2.1.b2 (it replaces R2-3, which kept the key
        null): the key "increment" is left out of both bodies (red at 8efad65)."""
        for run in BARE_RUNS:
            with self.subTest(run=run, door="report"):
                body, _ = self.door(run, lambda: view.json_body([str(F["project"]), run, "--report"]))
                self.assertEqual((body["status"], body["exit_code"], body["report_path"]), ("not_static", 1, None))
                self.assertEqual(body["message"], buckling_line(run, view.DOOR_REPORT))
                self.assertNotIn("increment", body)
                self.assertEqual(list(body), REPORT_KEYS_NO_INCREMENT)
            with self.subTest(run=run, door="picture"):
                body, _ = self.door(run, lambda: view.json_picture_body(
                    [str(F["project"]), run, "--results", "--field", "U", "--picture"]))
                self.assertEqual((body["status"], body["exit_code"], body["picture_path"]), ("not_static", 1, None))
                self.assertEqual(body["message"], buckling_line(run, view.DOOR_PICTURE))
                self.assertNotIn("increment", body)
                self.assertEqual(list(body), PICTURE_KEYS_NO_INCREMENT)
            self.bare(run)

    def test_r2_open_report(self):
        """Green at 0d3b722 already (the guard stands before the report file is looked for)."""
        for run in BARE_RUNS:
            with self.subTest(run=run):
                code, out = self.door(run, lambda: cli.open_report_command(PROJECT, run, []))
                self.assertEqual(code, 1)
                self.assertIn(buckling_line(run, cli.DOOR_OPEN_REPORT), flat(out))
                self.assertNotIn("has no saved report", out)

    def test_r2_reaction(self):
        """Green at 0d3b722 already (the guard stands before the marker and the .npz)."""
        for run in BARE_RUNS:
            with self.subTest(run=run):
                code, out = self.door(run, lambda: reaction_probe.main(
                    [str(F["project"]), run, "FIXED_END", "--json"]))
                body = json.loads(out)
                self.assertEqual((code, body["status"], body["reason"]), (1, "refused", "not_static"))
                self.assertEqual(body["message"], buckling_line(run, reaction_probe.DOOR_REACTION))

    def test_r2_converge_and_the_study_job_words(self):
        """Green at 0d3b722 already (the guard stands before the mesh record and studies/)."""
        for run in BARE_RUNS:
            with self.subTest(run=run):
                fault, _ = self.door(run, lambda: convergence.run_convergence_study(F["project"], run, [6.0, 5.0]))
                self.assertIsInstance(fault, convergence.StudyRefused, fault)
                self.assertEqual(str(fault), buckling_line(run, convergence.DOOR_CONVERGE))
                body, _ = self.door(run, lambda: convergence._study_body(
                    [str(F["project"]), run, "--sizes=6,5", "--json"]))
                self.assertEqual((body["status"], body["exit_code"]), ("refused", 1))
                self.assertEqual(body["message"], buckling_line(run, convergence.DOOR_CONVERGE))

    def test_r2_start_study_hands_the_study_to_its_job(self):
        """Green at 0d3b722 already: the door checks no result file and no solver input; its job is
        `fea converge ... --json` (the row above), whose refusal run-status gives."""
        from core import job_json, run_job
        for run in BARE_RUNS:
            with self.subTest(run=run):
                seen = []

                def start(project_dir, name, words, **kwargs):
                    seen.append((name, words, kwargs.get("kind")))
                    return job_json.build_body(job_json.START_STUDY, job_json.STARTED, "recorded")

                with mock.patch.object(run_job, "start", start):
                    self.door(run, lambda: cli.job_command("start-study", [PROJECT, run, "--sizes", "6,5"],
                                                           give_body=True))
                self.assertEqual(seen, [(run, ["converge", PROJECT, run, "--sizes=6,5", "--json"],
                                         run_job.KIND_STUDY)])

    def test_r2_check(self):
        """Green at 0d3b722 already (the guard stands before the lock and the solver input)."""
        for run in BARE_RUNS:
            with self.subTest(run=run):
                code, out = self.door(run, lambda: check_tool.main(
                    [str(F["project"]), run, "--trials", "2", "--json"]))
                body = json.loads(out)
                self.assertEqual((code, body["status"], body["solves_run"]), (1, "not_static", 0))
                self.assertEqual(body["message"], buckling_line(run, check_tool.DOOR_CHECK))

    def test_r2_start_check(self):
        """Red at 0d3b722 ("has no solver input yet: it must be solved first (`fea run ...`)")."""
        for run in BARE_RUNS:
            with self.subTest(run=run):
                body, _ = self.door(run, lambda: cli.job_command("start-check", [PROJECT, run], give_body=True))
                self.assertEqual((body["status"], body["exit_code"], body["job"]), ("error", 1, None))
                self.assertEqual(body["message"], buckling_line(run, check_tool.DOOR_CHECK))
                self.assertFalse(run_layout.job_record_file(run_dir(run)).exists())

    def test_r2_mcp_render_report_render_picture_start_determinism_check(self):
        """The tools through the REAL cli.py as a child process. render_report and render_picture red
        at 0d3b722 (no_results), start_determinism_check red there (no solver input)."""
        env = {"FEA_WORKSPACE": str(F["workspace"]), "FEA_NO_GUI": "1"}
        for run in BARE_RUNS:
            for tool, extra, status, door in (
                    ("render_report", {}, "not_static", view.DOOR_REPORT),
                    ("render_picture", {"field": "U"}, "not_static", view.DOOR_PICTURE),
                    ("start_determinism_check", {}, "error", check_tool.DOOR_CHECK)):
                with self.subTest(run=run, tool=tool):
                    before = listing(run_dir(run))
                    with mock.patch.dict(os.environ, env):
                        answer = tools.call(tool, {"project": PROJECT, "run": run, **extra})
                    self.assertEqual((answer["status"], answer["data"]["status"]), ("error", status), answer)
                    self.assertEqual(answer["data"]["message"], buckling_line(run, door))
                    if tool in ("render_report", "render_picture"):
                        self.assertNotIn("increment", answer["data"])           # G5.2.1.b2
                    self.assertEqual(listing(run_dir(run)), before)


# --------------------------------------------------------------------------- G5.2.1.b2 the key increment
class IncrementKeyTests(unittest.TestCase):
    """G5.2.1.b2: which not_static body leaves out the key increment. A project of its own (the
    module's project is not touched): runs written as hand-made run_config.py texts, each with its
    (empty) results folder; nothing meshed or solved, no result file but a stand-in mode table."""

    HEAD = ('MATERIAL = "ss304"\nCONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]\n'
            'LOADS = [{"target": "LOAD_FACE", "type": "force", "vector": [-1000, 0, 0]}]\n')
    ANALYSES = {"m_modal": 'ANALYSIS = {"type": "modal", "modes": 10}\n',
                "t_buck": 'ANALYSIS = {"type": "buckling", "modes": 3}\n',
                "t_static": 'ANALYSIS = {"type": "static"}\n',
                "t_unread": 'ANALYSIS = {"type": 3}\n'}
    MODAL_FILES = ("t_buck", "t_static", "t_unread")      # each holds results/mode_table.json

    @classmethod
    def setUpClass(cls):
        holder = tempfile.TemporaryDirectory(prefix="g521b2_")
        cls.addClassCleanup(holder.cleanup)
        cls.project = beam.make_project(Path(os.path.realpath(holder.name)) / "projects", PROJECT,
                                        previous_run="base")
        for run, analysis in cls.ANALYSES.items():
            folder = beam.write_run_text(cls.project, run, cls.HEAD + analysis)
            if run in cls.MODAL_FILES:
                run_layout.mode_table_file(run_layout.results_dir(folder)).write_text("{}\n", encoding="utf-8")

    def bodies(self, run: str) -> tuple:
        """(report body, picture body) of the run, the human text caught."""
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            report = view.json_body([str(self.project), run, "--report"])
            picture = view.json_picture_body([str(self.project), run, "--results", "--field", "U", "--picture"])
        return report, picture

    def test_build_body_leaves_out_the_key_only_on_not_static(self):
        report = view_json.build_body("not_static", "why", static_or_modal=False)
        picture = picture_json.build_body("not_static", "why", static_or_modal=False)
        self.assertEqual((list(report), len(report)), (REPORT_KEYS_NO_INCREMENT, 10))
        self.assertEqual((list(picture), len(picture)), (PICTURE_KEYS_NO_INCREMENT, 15))
        self.assertEqual(list(view_json.build_body("not_static", "why")), list(view_json.KEYS))
        self.assertEqual(list(picture_json.build_body("not_static", "why")), list(picture_json.KEYS))
        for module in (view_json, picture_json):
            for word in module.EXIT_CODES:
                if word == "not_static":
                    continue
                with self.subTest(module=module.COMMAND, status=word), self.assertRaises(ValueError):
                    module.build_body(word, "why", static_or_modal=False)
            with self.subTest(module=module.COMMAND, value="not a bool"), self.assertRaises(ValueError):
                module.build_body("not_static", "why", static_or_modal=0)

    def test_a_modal_run_keeps_increment_null(self):
        report, picture = self.bodies("m_modal")
        self.assertEqual((report["status"], picture["status"]), ("not_static", "not_static"))
        self.assertIn("is a modal analysis", report["message"])
        self.assertEqual(list(report), list(view_json.KEYS))
        self.assertEqual(list(picture), list(picture_json.KEYS))
        self.assertIsNone(report["increment"])
        self.assertIsNone(picture["increment"])

    def test_on_modal_result_files_the_type_word_decides(self):
        """The guard refuses on results/mode_table.json before it reads the type; the body asks
        the type afterwards: buckling -> no key; static -> the key (null); a type that cannot be
        read -> the key (null), never guessed."""
        for run, keys in (("t_buck", (REPORT_KEYS_NO_INCREMENT, PICTURE_KEYS_NO_INCREMENT)),
                          ("t_static", (list(view_json.KEYS), list(picture_json.KEYS))),
                          ("t_unread", (list(view_json.KEYS), list(picture_json.KEYS)))):
            with self.subTest(run=run):
                report, picture = self.bodies(run)
                self.assertEqual((report["status"], picture["status"]), ("not_static", "not_static"))
                self.assertIn("its results are modal", report["message"])
                self.assertEqual((list(report), list(picture)), keys)

    def test_refused_type_word(self):
        self.assertEqual(ao.refused_type_word(ao.NotStaticRun("x", type_word="buckle")), "buckle")
        self.assertIsNone(ao.refused_type_word(ao.NotStaticRun("x")))
        folder = run_layout.run_root(self.project, "t_buck")
        with self.assertRaises(ao.NotStaticRun) as caught:
            ao.refuse_unless_static(folder, "the door")
        self.assertEqual((caught.exception.type_word, caught.exception.run_dir), (None, folder))
        self.assertEqual(ao.refused_type_word(caught.exception), "buckling")
        with self.assertRaises(ao.NotStaticRun) as caught:
            ao.refuse_unless_static(run_layout.run_root(self.project, "m_modal"), "the door")
        self.assertEqual(caught.exception.type_word, "modal")


# --------------------------------------------------------------------------- E4 the run screen
def entries(text: str, head: str) -> dict:
    """{title: number} of the LAST numbered screen under `head` in a captured text."""
    found = {}
    for line in text.rsplit(head, 1)[-1].splitlines():
        if match := re.match(r"\s+(\d+)\. (.*)$", line):
            found.setdefault(match.group(2), int(match.group(1)))
    return found


class Typed:
    """Scripted answers for input(): a text as it stands, or (head, title): the number the title has
    on the LAST screen printed under head (C-5: picked by their printed numbers)."""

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


class RunScreenTests(_Lines):
    def test_every_results_and_checks_entry_prints_the_line_and_comes_back(self):
        holder = tempfile.TemporaryDirectory(prefix="g522e_menu_")
        self.addCleanup(holder.cleanup)
        real_run = subprocess.run
        children = []

        def captured(command, **kwargs):
            kwargs.update(capture_output=True, text=True)
            done = real_run(command, **kwargs)
            children.append(done)
            return done

        for run in RUNS:
            with self.subTest(run=run):
                conv = f"Mesh Convergence  -  {PROJECT} / {run}"
                screen = f"  {PROJECT} / {run}  -  mesh state:"
                out = io.StringIO()
                script = Typed(out, [*((RUN_HEAD, title) for title in ENTRIES[:6]),
                                     (conv, "Add mesh sizes to study"), "/b",
                                     (RUN_HEAD, ENTRIES[6]), "/b"])
                children.clear()
                before = listing(run_dir(run))
                work = []
                with contextlib.ExitStack() as stack:
                    calls = stack.enter_context(fail_if_called())
                    stack.enter_context(mock.patch.object(cli, "PROJECTS_DIR", F["projects"]))
                    stack.enter_context(mock.patch.dict(os.environ, {"FEA_NO_GUI": "1"}))
                    stack.enter_context(mock.patch.object(cli.subprocess, "run", captured))
                    stack.enter_context(mock.patch("builtins.input", script))
                    stack.enter_context(recorders(work))
                    stack.enter_context(reaction_hooks(work, config=False))
                    stack.enter_context(contextlib.redirect_stdout(out))
                    cli.run_menu(PROJECT, run)
                text = out.getvalue()
                self.assertEqual((script.answers, calls, work), ([], [], []))
                self.assertEqual(text.count(screen), 1 + len(ENTRIES))
                parts = text.split(screen)[1:]
                self.assertIn(buckling_line(run, view.DOOR_RESULTS), flat(parts[0]))
                self.assertIn(buckling_line(run, view.DOOR_REPORT), flat(parts[1]))
                self.assertIn(buckling_line(run, cli.DOOR_OPEN_REPORT), flat(parts[2]))
                self.assertIn(buckling_line(run, reaction_probe.DOOR_REACTION), flat(parts[4]))
                self.assertIn(buckling_line(run, convergence.DOOR_CONVERGE), flat(parts[5].split(conv, 1)[1]))
                self.assertEqual(len(children), 2)
                paraview, check = children
                self.assertEqual((paraview.returncode, check.returncode), (1, 1))
                self.assertIn(buckling_line(run, view.DOOR_PARAVIEW), flat(paraview.stderr))
                self.assertIn(buckling_line(run, check_tool.DOOR_CHECK), flat(check.stderr))
                for captured_text in (text, paraview.stdout, paraview.stderr, check.stdout, check.stderr):
                    for word in TRAP_WORDS:
                        self.assertNotIn(word, captured_text)
                    self.assertIsNone(CAPTION.search(captured_text))
                    self.assertNotIn("does not know", captured_text)
                self.assertEqual(listing(run_dir(run)), before)


# --------------------------------------------------------------------------- E14 the sizing (C-4)
class SizingTests(unittest.TestCase):
    def tet(self, run: str) -> tuple:
        seen = []

        def build(h: float) -> int:
            return seen[-1]

        real_loop = mesh_sizing.sizing_loop

        def loop(build_fn, target, *args, **kwargs):
            seen.append(target)
            return real_loop(build_fn, target, *args, **kwargs)

        with mock.patch.object(mesh_sizing, "sizing_loop", loop):
            result = mesh_sizing.size_tet_mesh(F["project"], run, build=build, measure=MEASURE,
                                               ram_bytes=16 * GIB)
        return seen[0], result

    def test_the_one_named_value(self):
        self.assertEqual((policy.TARGET_NODES_BUCKLING, policy.TARGET_NODES_LINEAR), (20_000, 20_000))
        self.assertEqual(policy.target_nodes(policy.KIND_BUCKLING), policy.TARGET_NODES_BUCKLING)
        text = Path(policy.__file__).read_text(encoding="utf-8")
        start = text.index("\nTARGET_NODES_BUCKLING = TARGET_NODES_LINEAR\n")
        self.assertIn("PROVISIONAL until G5.2.2.k", text[start:start + 300])
        with mock.patch.object(policy, "TARGET_NODES_BUCKLING", 12_345):
            self.assertEqual((policy.target_nodes("buckling"), policy.target_nodes("linear"),
                              policy.target_nodes("modal")), (12_345, 20_000, 20_000))
        for source in ("meshing/mesh_sizing.py", "cli.py", "tools/mesh_cli.py"):
            with self.subTest(source=source):
                self.assertNotIn("TARGET_NODES_BUCKLING", (Path(cli.__file__).parent / source).read_text(encoding="utf-8"))

    def test_the_tet_loop_and_the_hex_target_take_it(self):
        for run in SIZING_RUNS:
            with self.subTest(run=run):
                self.assertEqual(mesh_sizing.run_kind(F["project"], run), "buckling")
                target, result = self.tet(run)
                self.assertEqual((target, result.kind), (policy.TARGET_NODES_BUCKLING, "buckling"))
                with mock.patch.object(policy, "TARGET_NODES_BUCKLING", 12_345):
                    self.assertEqual(self.tet(run)[0], 12_345)
                plan = mesh_sizing.hex_target_plan(F["project"], run, geometry=dict(BEAM), measure=MEASURE)
                self.assertEqual((plan.target, plan.kind), (policy.TARGET_NODES_BUCKLING, "buckling"))
                with mock.patch.object(policy, "TARGET_NODES_BUCKLING", 12_345):
                    try:
                        moved = mesh_sizing.hex_target_plan(F["project"], run, geometry=dict(BEAM),
                                                            measure=MEASURE).target
                    except mesh_sizing.TargetUndecided as undecided:
                        moved = undecided.target
                    self.assertEqual(moved, 12_345)

    def test_the_detail_line_and_the_node_limit_line_say_buckling(self):
        for run in SIZING_RUNS:
            with self.subTest(run=run):
                _, result = self.tet(run)
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    mesh_cli.print_report(result)
                self.assertIn("tet mesh for a buckling run;", out.getvalue())
                self.assertNotIn("linear run", out.getvalue())
                self.assertEqual(cli._node_limit_line(F["project"], run, 150_000),
                                 "Over the solver node limit: 150,000 nodes, limit 100,000 (buckling run). "
                                 "The solve stops at this limit unless the risk is accepted.")


# --------------------------------------------------------------------------- E13 set-up and presolve (C-1)
class ZeroLoadTests(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory(prefix="g522e_zero_")
        self.addCleanup(holder.cleanup)
        self.project = beam.make_project(Path(holder.name) / "projects", PROJECT, previous_run="base")

    def test_the_rule_counts_only_a_finite_non_zero_load(self):
        def counts(loads):
            return "buckling_without_load" not in [b for b, _ in ao.buckling_problems(
                constraints=[FIXED], loads=loads, symmetry_plane=None, gravity_present=False, validation=None)]
        force = lambda v: {"target": "LOAD_FACE", "type": "force", "vector": v}       # noqa: E731
        pressure = lambda m: {"target": "LOAD_FACE", "type": "pressure", "magnitude": m}   # noqa: E731
        for loads in ([force([0, 0, 0])], [force([0.0, -0.0, 0])], [force([float("nan"), 0, 0])],
                      [force([float("inf"), 0, 0])], [force([True, 0, 0])], [force("x")], [{"type": "force"}],
                      [pressure(0)], [pressure(0.0)], [pressure(float("nan"))], [pressure(None)],
                      [force([0, 0, 0]), pressure(0)]):
            with self.subTest(loads=loads):
                self.assertFalse(counts(loads))
        for loads in ([force([-1000, 0, 0])], [force([0, 0, 1e-9])], [pressure(2.5)], [pressure(-1)],
                      [force([0, 0, 0]), pressure(2.5)]):
            with self.subTest(loads=loads):
                self.assertTrue(counts(loads))

    def test_setup_config_refuses_a_zero_force_and_a_zero_pressure(self):
        for name, loads in (("zf", [{"target": "LOAD_FACE", "type": "force", "vector": [0, 0, 0]}]),
                            ("zp", [{"target": "LOAD_FACE", "type": "pressure", "magnitude": 0}])):
            with self.subTest(load=name):
                before = listing(self.project)
                with self.assertRaises(setup_config.ConfigRefused) as caught, \
                        contextlib.redirect_stdout(io.StringIO()):
                    setup_config.write_run_from_config(self.project, name, {**B1, "loads": loads},
                                                       physical_defaults=False, notes=[])
                self.assertTrue(any(NO_LOAD in problem for problem in caught.exception.problems),
                                caught.exception.problems)
                self.assertEqual(listing(self.project), before)
                self.assertFalse(run_dir(name, self.project).exists())

    def test_presolve_check_gives_the_id(self):
        head = 'MATERIAL = "ss304"\nCONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]\n'
        tail = 'ANALYSIS = {"type": "buckling", "modes": 3}\n'
        for name, loads, refused in (
                ("zf", '[{"target": "LOAD_FACE", "type": "force", "vector": [0, 0, 0]}]', True),
                ("zp", '[{"target": "LOAD_FACE", "type": "pressure", "magnitude": 0}]', True),
                ("ok", '[{"target": "LOAD_FACE", "type": "force", "vector": [-1000, 0, 0]}]', False)):
            with self.subTest(run=name):
                beam.write_run_text(self.project, name, head + f"LOADS = {loads}\n" + tail)
                checked = presolve_check.check_run(self.project, name)
                by_id = {c["id"]: c["message"] for c in checked["failed_checks"]}
                self.assertEqual("BUCKLING_WITHOUT_LOAD" in by_id, refused, checked["failed_checks"])
                if refused:
                    self.assertEqual(by_id["BUCKLING_WITHOUT_LOAD"], NO_LOAD)
                else:
                    self.assertEqual(checked["status"], "PRESOLVE_CHECKS_PASSED")


# --------------------------------------------------------------------------- E6-E10 copy and edit (C-1, C-2)
def block(text: bytes, name: bytes) -> bytes:
    start = text.index(name + b" = ")
    return text[start:text.index(b"\n", start)]


class _EditFixture(unittest.TestCase):
    """C-5: b0_tet and b0_hex, made as b_tet / b_hex but with NO file under results/ and no report/;
    a scratch material library with `nodens` (ss304 without density)."""

    def setUp(self):
        holder = tempfile.TemporaryDirectory(prefix="g522e_edit_")
        self.addCleanup(holder.cleanup)
        self.tmp = Path(os.path.realpath(holder.name))
        self.ws = processes.new_workspace(self.tmp)
        self.projects = self.ws / "projects"
        self.project = beam.make_project(self.projects, PROJECT, previous_run="base")
        with contextlib.redirect_stdout(io.StringIO()):
            for run, mesher in EDIT_RUNS.items():
                setup_config.write_run_from_config(self.project, run, B1, physical_defaults=False, notes=[])
                folder = run_layout.run_root(self.project, run)
                run_layout.mesh_dir(folder).mkdir(parents=True, exist_ok=True)
                run_layout.mesh_state_file(folder).write_text(
                    json.dumps({"mesher": mesher, "hand_made": True}) + "\n", encoding="utf-8")
                results = run_layout.results_dir(folder)
                assert not (results.is_dir() and any(p.is_file() for p in results.rglob("*"))), run
                assert not run_layout.report_file(folder, run).exists(), run
        lib = self.tmp / "library"
        shutil.copytree(material_loader.LIBRARY_DIR, lib)
        data = json.loads((lib / "ss304.json").read_text(encoding="utf-8"))
        data.pop(material_loader.DENSITY_KEY)
        data["name"] = "nodens"
        (lib / "nodens.json").write_text(json.dumps(data), encoding="utf-8")
        for patcher in (mock.patch.object(material_loader, "LIBRARY_DIR", lib),
                        mock.patch.object(cli, "PROJECTS_DIR", self.projects)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def config(self, run: str) -> Path:
        return run_layout.config_file(run_layout.run_root(self.project, run))

    def fea(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.main(list(argv))
        return code, out.getvalue()

    def body(self, *argv) -> dict:
        code, out = self.fea(*argv, "--json")
        body = json.loads(out)
        self.assertEqual(body["exit_code"], code)
        return body

    def menu(self, run: str, *answers: str) -> str:
        with mock.patch.object(cli, "mesh_menu_run", lambda *a, **k: None), \
                mock.patch.object(cli, "choose_run_from", lambda project, runs: run):
            with typed(*answers) as (scripted, out):
                cli.copy_run_menu(PROJECT)
        self.assertEqual(scripted.remaining, [], "the script was not fully consumed")
        return out.getvalue()

    def read_back(self, run: str):
        snapshot = copy_run.read_snapshot(self.config(run))
        return snapshot.analysis, snapshot.loads, snapshot.constraints

    def refused_everywhere(self, run: str, option: list, wanted: str) -> None:
        """copy-run and edit-run, text and --json: refused with `wanted`, the project unchanged."""
        for argv in (["copy-run", PROJECT, run, "new1", *option], ["edit-run", PROJECT, run, *option]):
            with self.subTest(run=run, argv=argv[:1] + option):
                before = listing(self.project)
                code, out = self.fea(*argv)
                self.assertEqual(code, 1, out)
                self.assertIn(f"\n  {wanted}\n  {NOTHING}\n", out)
                for word in ("Traceback", 'Add "plasticity": True', "Changing between", "increments",
                             "No editable force loads", "modal"):
                    self.assertNotIn(word, out)
                body = self.body(*argv)
                self.assertEqual((body["status"], body["exit_code"], body["message"]),
                                 ("refused", 1, f"{wanted} {NOTHING}"))
                self.assertEqual(listing(self.project), before)


class CopyEditTests(_EditFixture):
    def test_e6_plain_copy_and_same_material_edit_keep_the_keys(self):
        for run in EDIT_RUNS:
            with self.subTest(run=run):
                source = self.config(run).read_bytes()
                self.assertIn(b'ANALYSIS = {"type": "buckling", "modes": 3}', source)
                code, out = self.fea("copy-run", PROJECT, run, f"{run}_c")
                self.assertEqual(code, 0, out)
                self.assertEqual(self.config(f"{run}_c").read_bytes(), source)
                self.assertEqual(self.read_back(f"{run}_c")[0], {"type": "buckling", "modes": 3})
                self.assertNotIn("Large deflection", out)
                body = self.body("edit-run", PROJECT, run, "--material", "ss304")
                self.assertEqual((body["status"], body["exit_code"]), ("unchanged", 0), body)
                self.assertEqual(self.config(run).read_bytes(), source)

    def test_e7_a_changed_force_and_axis_are_accepted(self):
        for run in EDIT_RUNS:
            with self.subTest(run=run):
                source = self.config(run).read_bytes()
                code, out = self.fea("copy-run", PROJECT, run, f"{run}_f", "--force", "LOAD_FACE=-2000")
                self.assertEqual(code, 0, out)
                for name in (f"{run}_f", run):
                    if name == run:
                        body = self.body("edit-run", PROJECT, run, "--force", "LOAD_FACE=-2000")
                        self.assertEqual((body["status"], body["exit_code"]), ("edited", 0), body)
                    analysis, loads, constraints = self.read_back(name)
                    self.assertEqual(analysis, {"type": "buckling", "modes": 3})
                    self.assertEqual([(e["target"], e["type"], [float(v) for v in e["vector"]]) for e in loads],
                                     [("LOAD_FACE", "force", [-2000.0, 0.0, 0.0])])
                    self.assertEqual(constraints, [FIXED])
                    self.assertEqual(block(self.config(name).read_bytes(), b"ANALYSIS"), block(source, b"ANALYSIS"))
                body = self.body("edit-run", PROJECT, run, "--axis", "LOAD_FACE=y")
                self.assertEqual((body["status"], body["exit_code"]), ("edited", 0), body)
                self.assertEqual([float(v) for v in self.read_back(run)[1][0]["vector"]], [0.0, -2000.0, 0.0])

    def test_e7_a_zero_force_is_refused_with_the_no_load_words(self):
        self.assertIn("A buckling analysis needs at least one load, a force or a pressure", NO_LOAD)
        for run in EDIT_RUNS:
            self.refused_everywhere(run, ["--force", "LOAD_FACE=0"], NO_LOAD)

    def test_e8_nlgeom_on_and_off(self):
        self.assertIn("a buckling analysis together with large deflection (nlgeom)", NLGEOM_WORDS)
        for run in EDIT_RUNS:
            self.refused_everywhere(run, ["--nlgeom", "on"], NLGEOM_WORDS)
            off = config_patch.analysis_type_refusal({"type": "buckling", "modes": 3})
            self.refused_everywhere(run, ["--nlgeom", "off"], off)

    def test_e8_a_plastic_material(self):
        self.assertIn("A buckling analysis in this version is linear and elastic", PLASTIC_WORDS)
        for run in EDIT_RUNS:
            self.refused_everywhere(run, ["--material", "benchmark_plastic"], PLASTIC_WORDS)

    def test_e8_validation_force(self):
        for run in EDIT_RUNS:
            self.refused_everywhere(run, ["--validation-force", "5"], "This run has no VALIDATION force to change.")
        # a hand-edited buckling run WITH a validation block: the recheck gives the buckling words
        text = self.config("b0_tet").read_text(encoding="utf-8")
        beam.write_run_text(self.project, "bv",
                            text + 'VALIDATION = {"case": "cantilever", "force": -1000, "direction": 0}\n')
        snapshot = copy_run.read_snapshot(self.config("bv"))
        wanted = branch_text(ao.buckling_problems(
            constraints=snapshot.constraints, loads=snapshot.loads, symmetry_plane=None, gravity_present=False,
            validation=snapshot.validation), "buckling_with_validation")
        before = listing(self.project)
        code, out = self.fea("edit-run", PROJECT, "bv", "--validation-force", "-2000")
        self.assertEqual(code, 1, out)
        self.assertIn(f"\n  {wanted}\n  {NOTHING}\n", out)
        self.assertEqual(listing(self.project), before)

    def test_e10_a_material_without_density_is_accepted(self):
        for run in EDIT_RUNS:
            with self.subTest(run=run):
                body = self.body("edit-run", PROJECT, run, "--material", "nodens")
                self.assertEqual((body["status"], body["exit_code"]), ("edited", 0), body)
                self.assertIn(b'MATERIAL = "nodens"', self.config(run).read_bytes())
                self.assertEqual(self.read_back(run)[0], {"type": "buckling", "modes": 3})

    def test_the_helpers(self):
        self.assertIsNone(copy_run.load_edit_refusal("buckling"))
        snapshot = copy_run.read_snapshot(self.config("b0_tet"))
        self.assertIsNone(copy_run.modal_material_refusal(snapshot, "le10_steel", "buckling"))
        self.assertEqual(copy_run.modal_material_refusal(snapshot, "benchmark_plastic", "buckling"), PLASTIC_WORDS)
        self.assertIsNone(copy_run.buckling_edit_refusal(self.config("b0_tet").read_text(encoding="utf-8")))
        zero = config_patch.patch_load_force(self.config("b0_tet").read_text(encoding="utf-8"), "LOAD_FACE", 0.0, 0)
        self.assertEqual(copy_run.buckling_edit_refusal(zero.new_text), NO_LOAD)
        self.assertEqual(copy_run.describe_analysis_type({"type": "buckling", "modes": 3}),
                         "Analysis: buckling, 3 buckling factors")
        lines = copy_run.summarize(snapshot)
        self.assertEqual([x for x in lines if x.startswith("Analysis:")], ["Analysis: buckling, 3 buckling factors"])
        self.assertFalse(any("Large deflection" in x for x in lines), lines)


class MenuTests(_EditFixture):
    def test_menu_force_zero_refused_and_undone_then_a_good_force_written(self):
        for run in EDIT_RUNS:
            with self.subTest(run=run):
                before = listing(run_layout.runs_dir(self.project))
                printed = self.menu(run, "new1", FORCE_ENTRY, "0", DONE, NO)
                self.assertIn(f"\n  {NO_LOAD}\n", printed)
                self.assertIn("No setting changes.", printed)
                self.assertIn("    Analysis: buckling, 3 buckling factors\n", printed)
                self.assertNotIn("Large deflection: ", printed)
                self.assertEqual(listing(run_layout.runs_dir(self.project)), before)
                printed = self.menu(run, "new1", FORCE_ENTRY, "-2000", DONE, YES)
                self.assertNotIn(NO_LOAD, printed)
                analysis, loads, _ = self.read_back("new1")
                self.assertEqual(analysis, {"type": "buckling", "modes": 3})
                self.assertEqual([float(v) for v in loads[0]["vector"]], [-2000.0, 0.0, 0.0])
                shutil.rmtree(run_layout.run_root(self.project, "new1"))

    def test_menu_material_and_large_deflection_entries(self):
        index = str(material_loader.available_materials().index("benchmark_plastic") + 1)
        off = config_patch.analysis_type_refusal({"type": "buckling", "modes": 3})
        for run in EDIT_RUNS:
            with self.subTest(run=run):
                before = listing(run_layout.runs_dir(self.project))
                printed = self.menu(run, "new1", MATERIAL_ENTRY, index, NLGEOM_ENTRY, DONE, NO)
                self.assertIn(f"\n  {PLASTIC_WORDS}\n", printed)
                self.assertNotIn('Add "plasticity": True', printed)
                self.assertIn(f"\n  {off}\n", printed)
                self.assertEqual(listing(run_layout.runs_dir(self.project)), before)


class McpEditRunTests(_EditFixture):
    def tool(self, name: str, arguments: dict) -> dict:
        """The MCP tool through the REAL cli.py as a child process (the real library)."""
        with mock.patch.dict(os.environ, {"FEA_WORKSPACE": str(self.ws)}):
            return tools.call(name, arguments)

    def test_mcp_edit_run_force(self):
        for run in EDIT_RUNS:
            with self.subTest(run=run):
                before = listing(self.project)
                answer = self.tool("edit_run", {"project": PROJECT, "run": run,
                                                "force": {"tag": "LOAD_FACE", "value": 0}})
                self.assertEqual((answer["status"], answer["data"]["status"]), ("error", "refused"), answer)
                self.assertEqual(answer["data"]["message"], f"{NO_LOAD} {NOTHING}")
                self.assertEqual(listing(self.project), before)
                answer = self.tool("edit_run", {"project": PROJECT, "run": run,
                                                "force": {"tag": "LOAD_FACE", "value": -2000}})
                self.assertEqual((answer["status"], answer["data"]["status"]), ("ok", "edited"), answer)
                analysis, loads, _ = self.read_back(run)
                self.assertEqual(analysis, {"type": "buckling", "modes": 3})
                self.assertEqual([float(v) for v in loads[0]["vector"]], [-2000.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
