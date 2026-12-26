"""G5.1.2.d2: copy-run and edit-run on a modal run (terminal, menu `Copy a run`, MCP).

Fixture (per test, CRITIC_PLAN A1): project beamcopy in a temporary workspace, runs written by
`fea setup --config`'s own writer (tagging.setup_config.write_run_from_config), each with a hand-made
mesh RECORD (mesh state "tet" or "hex") and NO file under results/ and no report/:
    m_tet, m_hex   ANALYSIS {"type": "modal", "modes": 10}
    f_tet, f_hex   ANALYSIS {"type": "modal", "modes": 10, "frequency_range": [0.0, 500.0]}
A material without density exists only in a scratch library (mock.patch.object(material_loader,
"LIBRARY_DIR", ...)): the six library files plus `nodens` (ss304 without density) and
`plastic_nodens` (benchmark_plastic without density). Never in fea_pipeline/core/materials/library.

    K  a plain copy and an edit-run that changes only the material keep ANALYSIS (read back with
       solving.analysis_options.parse_analysis: same type, modes and frequency_range); the MCP tool
       copy_run (the real cli.py as a child) gives ok / created and ANALYSIS kept.
    M  --material nodens / benchmark_plastic / plastic_nodens: refused at copy-run, edit-run (also
       --json: status refused, never has_results) and at the menu's material question with the
       messages of analysis_options.modal_problems (wrapped, asserted called with the snapshot's
       values) joined by one space, nothing added; validate_new_material is never reached; nothing
       written (sha256 of every file). Menu: the line, no change line, Create No leaves the runs
       listing unchanged; Create Yes copies MATERIAL and ANALYSIS as the source has them. MCP
       edit_run with benchmark_plastic: envelope error, data.status refused, the line.
    F  --force, --axis, --validation-force: copy_run.MODAL_NO_LOAD_REFUSAL, never "No editable force
       loads" (terminal, --json, MCP edit_run, the menu entries Change a force and Change the load
       direction (axis)); another type word gets config_patch.analysis_type_refusal.
    S  copy_run.summarize: "Analysis: modal, 10 modes" / "..., frequency range 0 to 500 Hz", no
       "Large deflection", no " -> "; the menu prints it, the terminal prints none.
    T  a static run: summary, refusal helpers and the density-less accept without gravity as before.
    H  (round 2, CRITIC_WORK C-1) hand-written ANALYSIS forms on the tet and hex records: annotated
       (`ANALYSIS: dict = {...}`), computed (`ANALYSIS = dict(type="modal", ...)`) and the type set on
       a later line (`ANALYSIS["type"] = "modal"`): the type comes from
       analysis_options.run_analysis_type (the ONE type reader), so --material nodens /
       benchmark_plastic and --force / --axis / --validation-force are refused as on a plain modal
       file, nothing written; a run_config.py that cannot be imported is refused with the reader's
       "could not be read" line, never taken as static.

Nothing is meshed or solved. Run with:
    FEA_NO_GUI=1 python -m unittest tests.test_copy_edit_modal_g512d2 -v
"""

import contextlib
import hashlib
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cli
from core import run_layout
from core.materials import material_loader
from mcp_server import tools
from solving import analysis_options as ao
from tagging import config_patch, copy_run, setup_config
from tests import _gm12d_cases as processes
from tests import _project_builder as beam
from tests._scripted import typed

PROJECT = "beamcopy"
FIXED = {"target": "FIXED_END", "dof": [1, 2, 3]}
FORCE = {"target": "LOAD_FACE", "type": "force", "vector": [0, -500, 0]}
MODAL = {"type": "modal", "modes": 10}
RANGED = {"type": "modal", "modes": 10, "frequency_range": [0.0, 500.0]}
FIXTURES = {"m_tet": ("tet", MODAL), "m_hex": ("hex", MODAL),
            "f_tet": ("tet", RANGED), "f_hex": ("hex", RANGED)}
SUMMARY = {"m_tet": "Analysis: modal, 10 modes", "m_hex": "Analysis: modal, 10 modes",
           "f_tet": "Analysis: modal, 10 modes, frequency range 0 to 500 Hz",
           "f_hex": "Analysis: modal, 10 modes, frequency range 0 to 500 Hz"}
NO_FORCE = "No editable force loads"
NOTHING = "Nothing was written."
# the edit list of Copy a run without a validation force: 1 force, 2 axis, 3 material, 4 nlgeom, 5 done
FORCE_ENTRY, AXIS_ENTRY, MATERIAL_ENTRY, DONE = "1", "2", "3", "5"
YES, NO = "1", "2"
LOAD_OPTIONS = (["--force", "LOAD_FACE=5"], ["--axis", "LOAD_FACE=z"], ["--validation-force", "5"])


def tree(folder: Path) -> dict:
    """Every entry under a folder: a file by the sha256 of its bytes, a folder by its kind."""
    return {str(p.relative_to(folder)): ("dir" if p.is_dir() else hashlib.sha256(p.read_bytes()).hexdigest())
            for p in sorted(Path(folder).rglob("*"))}


def analysis_read_back(config_path: Path):
    """ANALYSIS of a run_config.py read back with G5.1.2.a's parser: (type, modes, frequency_range)."""
    options = ao.parse_analysis(copy_run.read_snapshot(config_path).analysis)
    return options.type, options.modes, options.frequency_range


def block(text: bytes, name: bytes) -> bytes:
    """The line of a top-level assignment `NAME = ...` (the fixtures write each on one line)."""
    start = text.index(name + b" = ")
    return text[start:text.index(b"\n", start)]


class _Fixture(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory(prefix="g512d2_")
        self.addCleanup(holder.cleanup)
        self.tmp = Path(os.path.realpath(holder.name))
        self.ws = processes.new_workspace(self.tmp)
        self.projects = self.ws / "projects"
        self.project = beam.make_project(self.projects, PROJECT, previous_run="base")
        with contextlib.redirect_stdout(io.StringIO()):
            for run, (mesher, analysis) in FIXTURES.items():
                config = {"material": "ss304", "constraints": [FIXED], "analysis": dict(analysis)}
                setup_config.write_run_from_config(self.project, run, config, physical_defaults=False,
                                                   notes=[])
                run_dir = run_layout.run_root(self.project, run)
                run_layout.mesh_dir(run_dir).mkdir(parents=True, exist_ok=True)
                run_layout.mesh_state_file(run_dir).write_text(
                    json.dumps({"mesher": mesher, "hand_made": True}) + "\n", encoding="utf-8")
                results = run_layout.results_dir(run_dir)
                assert not (results.is_dir() and any(p.is_file() for p in results.rglob("*"))), run
        self.patch_projects = mock.patch.object(cli, "PROJECTS_DIR", self.projects)
        self.patch_projects.start()
        self.addCleanup(self.patch_projects.stop)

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

    def tool(self, name: str, arguments: dict) -> dict:
        """The MCP tool through the REAL cli.py as a child process."""
        with mock.patch.dict(os.environ, {"FEA_WORKSPACE": str(self.ws)}):
            return tools.call(name, arguments)

    def menu(self, run: str, *answers: str) -> str:
        with mock.patch.object(cli, "mesh_menu_run", lambda *a, **k: None), \
                mock.patch.object(cli, "choose_run_from", lambda project, runs: run):
            with typed(*answers) as (scripted, out):
                cli.copy_run_menu(PROJECT)
        self.assertEqual(scripted.remaining, [], "the script was not fully consumed")
        return out.getvalue()


class _Library(_Fixture):
    """The scratch library: the six library files plus nodens and plastic_nodens."""

    def setUp(self):
        super().setUp()
        lib = self.tmp / "library"
        shutil.copytree(material_loader.LIBRARY_DIR, lib)
        for stem, base in (("nodens", "ss304"), ("plastic_nodens", "benchmark_plastic")):
            data = json.loads((lib / f"{base}.json").read_text(encoding="utf-8"))
            data.pop(material_loader.DENSITY_KEY)
            data["name"] = stem
            (lib / f"{stem}.json").write_text(json.dumps(data), encoding="utf-8")
        patcher = mock.patch.object(material_loader, "LIBRARY_DIR", lib)
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def expected(material_name: str) -> str:
        """The messages of the two material branches of G5.1.2.a's rule, in its order, one space."""
        material = material_loader.load_material(material_name)
        found = ao.modal_problems(constraints=[FIXED], loads=[], symmetry_plane=None, gravity_present=False,
                                  validation=None, material_name=material_name,
                                  has_density=material_loader.DENSITY_KEY in material,
                                  is_plastic=material_loader.has_plasticity(material))
        return " ".join(m for b, m in found
                        if b in ("modal_material_no_density", "modal_material_plastic"))


# --------------------------------------------------------------------------- K: the modal keys kept
class KeepTests(_Fixture):
    def test_k_plain_copy_and_material_only_edit_keep_analysis(self):
        for run, (_, analysis) in FIXTURES.items():
            with self.subTest(run=run):
                wanted = analysis_read_back(self.config(run))
                self.assertEqual(wanted, ("modal", 10, (0.0, 500.0) if run.startswith("f_") else None))
                source = self.config(run).read_bytes()
                code, out = self.fea("copy-run", PROJECT, run, f"{run}_c")
                self.assertEqual(code, 0, out)
                copied = self.config(f"{run}_c")
                self.assertEqual(copied.read_bytes(), source)
                self.assertEqual(analysis_read_back(copied), wanted)
                self.assertNotIn("Large deflection", out)
                self.assertNotIn("Analysis:", out)        # the terminal prints no summary
                body = self.body("edit-run", PROJECT, run, "--material", "le10_steel")
                self.assertEqual((body["status"], body["exit_code"]), ("edited", 0), body)
                edited = self.config(run).read_bytes()
                self.assertIn(b'MATERIAL = "le10_steel"', edited)
                self.assertEqual(block(edited, b"ANALYSIS"), block(source, b"ANALYSIS"))
                self.assertEqual(analysis_read_back(self.config(run)), wanted)

    def test_k_mcp_copy_run_keeps_analysis(self):
        for run in FIXTURES:
            with self.subTest(run=run):
                wanted = analysis_read_back(self.config(run))
                answer = self.tool("copy_run", {"project": PROJECT, "run": run, "new_run": f"{run}_m"})
                self.assertEqual((answer["status"], answer["data"]["status"]), ("ok", "created"), answer)
                self.assertEqual(self.config(f"{run}_m").read_bytes(), self.config(run).read_bytes())
                self.assertEqual(analysis_read_back(self.config(f"{run}_m")), wanted)


# --------------------------------------------------------------------------- M: the material refusal
class MaterialTests(_Library):
    ROWS = ("nodens", "benchmark_plastic", "plastic_nodens")

    def test_m_the_expected_texts(self):
        self.assertIn("has no density", self.expected("nodens"))
        self.assertNotIn("plasticity curve", self.expected("nodens"))
        self.assertIn("has a plasticity curve", self.expected("benchmark_plastic"))
        self.assertNotIn("density", self.expected("benchmark_plastic"))
        both = self.expected("plastic_nodens")
        self.assertLess(both.index("has no density"), both.index("has a plasticity curve"))

    def assert_refused_text(self, text: str, wanted: str):
        self.assertIn(wanted, text)
        self.assertNotIn('Add "plasticity": True', text)
        self.assertNotIn("Changing between", text)
        self.assertNotIn("Traceback", text)

    def test_m_terminal_copy_run_and_edit_run(self):
        for run in FIXTURES:
            for name in self.ROWS:
                for argv in (["copy-run", PROJECT, run, "new1", "--material", name],
                             ["edit-run", PROJECT, run, "--material", name]):
                    with self.subTest(run=run, name=name, argv=argv[0]):
                        wanted = self.expected(name)
                        before = tree(self.project)
                        snapshot = copy_run.read_snapshot(self.config(run))
                        with mock.patch.object(ao, "modal_problems", wraps=ao.modal_problems) as spy, \
                                mock.patch.object(copy_run, "validate_new_material") as later, \
                                mock.patch.object(copy_run, "validate_material_analysis") as pair:
                            code, out = self.fea(*argv)
                        self.assertEqual(code, 1, out)
                        self.assertIn(f"\n  {wanted}\n  {NOTHING}\n", out)
                        self.assert_refused_text(out, wanted)
                        material = material_loader.load_material(name)
                        spy.assert_called_once_with(
                            constraints=snapshot.constraints, loads=snapshot.loads,
                            symmetry_plane=snapshot.symmetry_plane, gravity_present=False,
                            validation=snapshot.validation, material_name=name,
                            has_density=material_loader.DENSITY_KEY in material,
                            is_plastic=material_loader.has_plasticity(material))
                        later.assert_not_called()
                        pair.assert_not_called()
                        self.assertEqual(tree(self.project), before)

    def test_m_json_status_refused(self):
        for run in FIXTURES:
            for name in self.ROWS:
                for argv in (["copy-run", PROJECT, run, "new1", "--material", name],
                             ["edit-run", PROJECT, run, "--material", name]):
                    with self.subTest(run=run, name=name, argv=argv[0]):
                        before = tree(self.project)
                        body = self.body(*argv)
                        self.assertEqual((body["status"], body["exit_code"]), ("refused", 1), body)
                        self.assertEqual(body["message"], f"{self.expected(name)} {NOTHING}")
                        self.assertEqual(tree(self.project), before)

    def test_m_menu_material_question_in_parity_with_the_terminal(self):
        index = {name: str(material_loader.available_materials().index(name) + 1) for name in self.ROWS}
        for run in FIXTURES:
            for name in self.ROWS:
                with self.subTest(run=run, name=name):
                    wanted = self.expected(name)
                    code, terminal = self.fea("copy-run", PROJECT, run, "new1", "--material", name)
                    self.assertEqual(code, 1, terminal)
                    source = self.config(run).read_bytes()
                    before = tree(run_layout.runs_dir(self.project))
                    with mock.patch.object(ao, "modal_problems", wraps=ao.modal_problems) as spy:
                        printed = self.menu(run, "new1", MATERIAL_ENTRY, index[name], DONE, NO)
                    self.assertEqual(spy.call_count, 1)
                    self.assertEqual(spy.call_args.kwargs["material_name"], name)
                    self.assertIn(f"\n  {wanted}\n", printed)
                    self.assertIn(f"\n  {wanted}\n", terminal)          # the same words at both doors
                    self.assert_refused_text(printed, wanted)
                    self.assertNotIn(" -> ", printed)
                    self.assertIn("No setting changes.", printed)
                    self.assertIn("Cancelled. Nothing was written.", printed)
                    self.assertEqual(tree(run_layout.runs_dir(self.project)), before)
                    printed = self.menu(run, "new1", MATERIAL_ENTRY, index[name], DONE, YES)
                    self.assertIn(f"\n  {wanted}\n", printed)
                    made = self.config("new1").read_bytes()
                    for key in (b"MATERIAL", b"ANALYSIS"):
                        self.assertEqual(block(made, key), block(source, key))
                    shutil.rmtree(run_layout.run_root(self.project, "new1"))

    def test_m_n5_density_less_material_without_gravity_run_folder_byte_identical(self):
        for run in FIXTURES:
            with self.subTest(run=run):
                self.assertIsNone(copy_run.read_snapshot(self.config(run)).gravity)
                folder = run_layout.run_root(self.project, run)
                before = tree(folder)
                code, out = self.fea("edit-run", PROJECT, run, "--material", "nodens")
                self.assertEqual(code, 1, out)
                self.assertIn(self.expected("nodens"), out)
                self.assertEqual(tree(folder), before)

    def test_m_a_good_material_passes_the_modal_rule(self):
        snapshot = copy_run.read_snapshot(self.config("m_tet"))
        self.assertIsNone(copy_run.modal_material_refusal(snapshot, "le10_steel", "modal"))
        # a material that cannot be loaded is left to validate_new_material, which names it
        self.assertIsNone(copy_run.modal_material_refusal(snapshot, "unobtainium", "modal"))
        self.assertIsNotNone(copy_run.validate_new_material("unobtainium"))


class MaterialToolTests(_Fixture):
    def test_m_mcp_edit_run_with_a_plastic_material(self):
        for run in ("m_tet", "m_hex"):
            with self.subTest(run=run):
                wanted = _Library.expected("benchmark_plastic")
                before = tree(self.project)
                answer = self.tool("edit_run", {"project": PROJECT, "run": run, "material": "benchmark_plastic"})
                self.assertEqual((answer["status"], answer["data"]["status"]), ("error", "refused"), answer)
                self.assertEqual(answer["data"]["message"], f"{wanted} {NOTHING}")
                self.assertEqual(tree(self.project), before)


# --------------------------------------------------------------------------- F: the force options
class ForceTests(_Fixture):
    def test_f_terminal_and_json(self):
        for run in FIXTURES:
            for option in LOAD_OPTIONS:
                for argv in (["copy-run", PROJECT, run, "new1", *option], ["edit-run", PROJECT, run, *option]):
                    with self.subTest(run=run, argv=argv):
                        before = tree(self.project)
                        code, out = self.fea(*argv)
                        self.assertEqual(code, 1, out)
                        self.assertIn(f"\n  {copy_run.MODAL_NO_LOAD_REFUSAL}\n  {NOTHING}\n", out)
                        self.assertNotIn(NO_FORCE, out)
                        self.assertNotIn("no VALIDATION force", out)
                        body = self.body(*argv)
                        self.assertEqual((body["status"], body["exit_code"]), ("refused", 1), body)
                        self.assertEqual(body["message"], f"{copy_run.MODAL_NO_LOAD_REFUSAL} {NOTHING}")
                        self.assertEqual(tree(self.project), before)

    def test_f_the_words(self):
        self.assertEqual(copy_run.MODAL_NO_LOAD_REFUSAL,
                         'This run is a modal analysis (ANALYSIS "type": "modal"): a modal run has no '
                         'load, so it has no force, load direction or validation force to change.')

    def test_f_mcp_edit_run(self):
        for run in ("m_tet", "m_hex"):
            for extra in ({"force": {"tag": "LOAD_FACE", "value": 5}}, {"axis": {"tag": "LOAD_FACE", "axis": "z"}},
                          {"validation_force": 5}):
                with self.subTest(run=run, extra=extra):
                    before = tree(self.project)
                    answer = self.tool("edit_run", {"project": PROJECT, "run": run, **extra})
                    self.assertEqual((answer["status"], answer["data"]["status"]), ("error", "refused"), answer)
                    self.assertEqual(answer["data"]["message"], f"{copy_run.MODAL_NO_LOAD_REFUSAL} {NOTHING}")
                    self.assertEqual(tree(self.project), before)

    def test_f_menu_force_and_axis_entries(self):
        for run in FIXTURES:
            for entry in (FORCE_ENTRY, AXIS_ENTRY):
                with self.subTest(run=run, entry=entry):
                    before = tree(run_layout.runs_dir(self.project))
                    printed = self.menu(run, "new1", entry, DONE, NO)
                    self.assertIn(f"\n  {copy_run.MODAL_NO_LOAD_REFUSAL}\n", printed)
                    self.assertNotIn(NO_FORCE, printed)
                    self.assertEqual(tree(run_layout.runs_dir(self.project)), before)

    def test_f_another_type_word_gets_the_type_refusal(self):
        text = ('MATERIAL = "ss304"\nCONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]\n'
                'LOADS = []\nANALYSIS = {"type": "buckle", "modes": 4}\n')
        beam.write_run_text(self.project, "b1", text)
        wanted = config_patch.analysis_type_refusal({"type": "buckle", "modes": 4})
        self.assertIn("'buckle'", wanted)
        self.assertEqual(copy_run.load_edit_refusal("buckle"),
                         config_patch.analysis_type_refusal({"type": "buckle"}))
        for option in LOAD_OPTIONS:
            with self.subTest(option=option):
                code, out = self.fea("edit-run", PROJECT, "b1", *option)
                self.assertEqual(code, 1, out)
                self.assertIn(wanted, out)
                self.assertNotIn(NO_FORCE, out)
        self.assertEqual(copy_run.summarize(copy_run.read_snapshot(self.config("b1")))[-1],
                         "Analysis: type 'buckle' (not shown here)")


# --------------------------------------------------------------------------- S: the summary
class SummaryTests(_Fixture):
    def test_s_summarize(self):
        for run, line in SUMMARY.items():
            with self.subTest(run=run):
                lines = copy_run.summarize(copy_run.read_snapshot(self.config(run)))
                self.assertIn(line, lines)
                self.assertEqual([x for x in lines if x.startswith("Analysis:")], [line])
                self.assertFalse(any("Large deflection" in x for x in lines), lines)
                self.assertFalse(any(" -> " in x for x in lines), lines)

    def test_s_the_menu_prints_it(self):
        for run, line in SUMMARY.items():
            with self.subTest(run=run):
                printed = self.menu(run, "new1", DONE, NO)
                self.assertIn(f"    {line}\n", printed)
                self.assertNotIn("Large deflection: off", printed)


# --------------------------------------------------------------------------- T: a static run as before
class StaticTests(unittest.TestCase):
    def test_t_static_snapshots(self):
        for analysis in (None, {"type": "static"}, {"nlgeom": True, "max_increments": 50}):
            with self.subTest(analysis=analysis):
                snapshot = copy_run.RunSnapshot(material="ss304", loads=[FORCE], analysis=analysis,
                                                validation=None, symmetry_plane=None, constraints=[FIXED])
                self.assertIsNone(copy_run.load_edit_refusal("static"))
                self.assertIsNone(copy_run.modal_material_refusal(snapshot, "benchmark_plastic", "static"))
                lines = copy_run.summarize(snapshot)
                self.assertFalse(any(x.startswith("Analysis:") for x in lines), lines)
                self.assertTrue(any(x.startswith("Large deflection: ") for x in lines), lines)


# --------------------------------------------------------------------------- H: hand-written forms
PLAIN_LINE = 'ANALYSIS = {"type": "modal", "modes": 10}'
FORMS = {
    "annotated": 'ANALYSIS: dict = {"type": "modal", "modes": 10}',
    "computed": 'ANALYSIS = dict(type="modal", modes=10)',
    "later_line": 'ANALYSIS = {"modes": 10}\nANALYSIS["type"] = "modal"',
}


class HandWrittenFormTests(_Library):
    RUNS = ("m_tet", "m_hex")

    def write_form(self, run: str, form: str):
        """The run's plain file as written by the fixture, with its ANALYSIS line in this form."""
        plain = self.__dict__.setdefault("plain", {})
        path = self.config(run)
        text = plain.setdefault(run, path.read_text(encoding="utf-8"))
        self.assertEqual(text.count(PLAIN_LINE + "\n"), 1, text)
        path.write_text(text.replace(PLAIN_LINE + "\n", FORMS[form] + "\n"), encoding="utf-8")
        self.assertEqual(ao.run_analysis_type(run_layout.run_root(self.project, run)), "modal")

    def test_h_the_raw_text_reads_these_forms_as_static(self):
        # the premise of C-1: the plain ast read of the snapshot does not see "modal" in any form
        for form in FORMS:
            with self.subTest(form=form):
                self.write_form("m_tet", form)
                self.assertFalse(ao.is_modal(copy_run.read_snapshot(self.config("m_tet")).analysis))

    def test_h_material_and_load_options_refused_on_every_form(self):
        for form in FORMS:
            for run in self.RUNS:
                self.write_form(run, form)
                for name in ("nodens", "benchmark_plastic"):
                    wanted = self.expected(name)
                    for argv in (["copy-run", PROJECT, run, "new1", "--material", name],
                                 ["edit-run", PROJECT, run, "--material", name]):
                        with self.subTest(form=form, run=run, argv=argv):
                            before = tree(self.project)
                            code, out = self.fea(*argv)
                            self.assertEqual(code, 1, out)
                            self.assertIn(f"\n  {wanted}\n  {NOTHING}\n", out)
                            self.assertNotIn("Changing between", out)
                            self.assertNotIn('Add "plasticity": True', out)
                            self.assertNotIn('Add "type": "modal"', out)
                            body = self.body(*argv)
                            self.assertEqual((body["status"], body["message"]), ("refused", f"{wanted} {NOTHING}"))
                            self.assertEqual(tree(self.project), before)
                for option in LOAD_OPTIONS:
                    for argv in (["copy-run", PROJECT, run, "new1", *option], ["edit-run", PROJECT, run, *option]):
                        with self.subTest(form=form, run=run, argv=argv):
                            before = tree(self.project)
                            code, out = self.fea(*argv)
                            self.assertEqual(code, 1, out)
                            self.assertIn(f"\n  {copy_run.MODAL_NO_LOAD_REFUSAL}\n  {NOTHING}\n", out)
                            self.assertNotIn(NO_FORCE, out)
                            self.assertEqual(tree(self.project), before)

    def test_h_menu_entries_on_the_forms_the_summary_can_show(self):
        # the computed form is left out here: the menu's summary cannot show a computed ANALYSIS
        # (as at the parent; BUILD.md round 1)
        index = str(material_loader.available_materials().index("nodens") + 1)
        for form in ("annotated", "later_line"):
            for run in self.RUNS:
                self.write_form(run, form)
                with self.subTest(form=form, run=run):
                    before = tree(run_layout.runs_dir(self.project))
                    printed = self.menu(run, "new1", MATERIAL_ENTRY, index, FORCE_ENTRY, DONE, NO)
                    self.assertIn(f"\n  {self.expected('nodens')}\n", printed)
                    self.assertIn(f"\n  {copy_run.MODAL_NO_LOAD_REFUSAL}\n", printed)
                    self.assertNotIn(NO_FORCE, printed)
                    self.assertNotIn(" -> ", printed)
                    self.assertEqual(tree(run_layout.runs_dir(self.project)), before)

    def test_h_a_file_the_reader_cannot_read_is_refused_never_static(self):
        for run in self.RUNS:
            path = self.config(run)
            path.write_text(path.read_text(encoding="utf-8") + 'raise RuntimeError("hand edit")\n',
                            encoding="utf-8")
            for argv in (["edit-run", PROJECT, run, "--material", "nodens"],
                         ["edit-run", PROJECT, run, "--force", "LOAD_FACE=5"],
                         ["copy-run", PROJECT, run, "new1", "--validation-force", "5"]):
                with self.subTest(run=run, argv=argv):
                    before = tree(self.project)
                    code, out = self.fea(*argv)
                    self.assertEqual(code, 1, out)
                    self.assertIn("The analysis type of this run could not be read:", out)
                    self.assertNotIn(NO_FORCE, out)
                    body = self.body(*argv)
                    self.assertEqual(body["status"], "refused", body)
                    self.assertIn("The analysis type of this run could not be read:", body["message"])
                    self.assertEqual(tree(self.project), before)
            printed = self.menu(run, "new1", FORCE_ENTRY, DONE, NO)
            self.assertIn("\n  The analysis type of this run could not be read:", printed)


if __name__ == "__main__":
    unittest.main()
