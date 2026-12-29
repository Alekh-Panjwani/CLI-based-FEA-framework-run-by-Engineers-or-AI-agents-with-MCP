"""G7.1.2.f: the other commands with a centrifugal run (copy-run, edit-run, the menu's Copy a run,
`fea reaction`, the convergence study, `fea check`, the report's run summary).

Driven in process on made-up run folders; nothing is meshed or solved. The projects are those of
tests/test_centrifugal_settings_g712a.py (a skeleton with the beam STEP file, one run r0 whose tag
manifest is hand-made); each run is written by `fea setup --config` (tagging.setup_config) or by hand,
and gets a stand-in mesh record of type "tet" or "hex" (meshing.mesh_run_state.save_state; no mesh
file). Every door is driven on the TET and on the HEX project. A run "with results/" holds a stand-in
parsed_results.npz (the reaction probe's results file); a run "without" holds none. A temporary
material library (ss304, steel_good2 with a density, steel_kg with its density in kg/m^3,
steel_nodens without density) stands in for the real one. Wherever a door could reach a mesh, the
mesh record reader and the mesh builders are patched to raise (no_mesh); the determinism check's
solve functions are patched to raise.

Rows (PLAN.md R1-R10 with Amendment A1-A6; criteria C1-C5):
  C1  copy-run and each edit (force, axis, material, --nlgeom off, validation force; terminal and menu)
      keep the CENTRIFUGAL block byte-equal; a patch that changes it is refused by centrifugal_kept
  C2  must fail, each its own words: a material without density (R3, A4), --nlgeom on and the
      modal/buckling rules (R4, A3), `fea reaction` (R7: centrifugal_run with results/, no_results
      first without), the study (R8: --sizes, --auto, the --watch add form, the reaction watch)
  A2  the edit words --centrifugal-speed/-unit/-point/-direction: each changes its value only, by
      copy-run, edit-run and the --json door; the same messages as `fea setup --config` for a bad value;
      refused on a run without the block, on a modal run, on a block that is refused as it stands
  C3  the menu's copy summary (R6) and the report's run summary (R10): the centrifugal load shown with
      omega and the unit direction of G7.1.2.a (A1: 3000 rpm and 50 Hz give 314.159265358979 rad/s,
      100 rad/s gives 100, (0, 3, 4) gives (0, 0.6, 0.8)), never "gravity", never "Loads: none";
      force + spin and gravity + spin (A5)
  C4  a run without the block: the same answers as at the parent (the report data of a force-only run
      by a literal golden; the menu line; the reaction answer)
  R9  `fea check` on a stopped centrifugal run: its existing no-input line, nothing solved

Run with:
    python -m unittest tests.test_centrifugal_doors_g712f -v
"""

import ast
import contextlib
import io
import json
import runpy
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import cli
from core import run_layout
from core.logging_setup import PipelineError
from core.materials import material_loader
from meshing import mesh_run_state
from solving import analysis_options as ao
from solving import centrifugal_options as co
from tagging import config_patch, copy_run, setup_config
from tests import test_centrifugal_settings_g712a as g712a
from tests._scripted import typed
from tools import convergence, reaction_probe
from viewing import report_writer

PROJECT = g712a.PROJECT
FIX = g712a.FIX
FORCE = g712a.FORCE
CENT = g712a.CENT
GRAVITY = {"direction": [0, -1, 0], "g": 9810}
MESHERS = ("tet", "hex")
OMEGA_3000_RPM = 314.159265358979        # 100 pi, written out (PLAN Amendment A1), never computed here


def config(*, loads=(FORCE,), centrifugal=CENT, gravity=None, material="ss304") -> dict:
    found = {"material": material, "constraints": [FIX], "loads": list(loads)}
    if centrifugal is not None:
        found["centrifugal"] = dict(centrifugal)
    if gravity is not None:
        found["gravity"] = dict(gravity)
    return found


def block_source(text: str) -> str | None:
    """The source text of the CENTRIFUGAL assignment, or None."""
    tree = ast.parse(text)
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "CENTRIFUGAL":
            return ast.get_source_segment(text, node)
    return None


def problems_of(spec) -> str:
    """The refusal text of the block's one rule (centrifugal_options), every problem joined by a space."""
    return " ".join(message for _, message in co.centrifugal_problems(spec))


class _Base(g712a._Fixture):
    """Two projects (TET, HEX), a temporary material library, and the doors as functions."""

    def setUp(self):
        super().setUp()
        library = Path(tempfile.mkdtemp(prefix="g712f_lib_", dir=self.tmp))
        base = json.loads((material_loader.LIBRARY_DIR / "ss304.json").read_text(encoding="utf-8"))
        for stem, density in (("ss304", base.get("density")), ("steel_good2", 7.9e-9),
                              ("steel_kg", 7850), ("steel_nodens", None)):
            data = dict(base, name=stem)
            data.pop("density", None)
            if density is not None:
                data["density"] = density
            (library / f"{stem}.json").write_text(json.dumps(data), encoding="utf-8")
        patcher = mock.patch.object(material_loader, "LIBRARY_DIR", library)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.projects = {"tet": self.project, "hex": self.make_project(self.tmp / "hex", "hex")}

    # ---- making runs
    def setup_run(self, mesher: str, run: str, cfg: dict) -> Path:
        project = self.projects[mesher]
        path = self.write(run, cfg, project)
        mesh_run_state.save_state(path.parent, mesher, 10.0, {"stand_in": True})
        return path.parent

    def hand_run(self, mesher: str, run: str, text: str) -> Path:
        return g712a.write_hand_run(self.projects[mesher], run, text, mesher=mesher)

    @staticmethod
    def add_results(run_dir: Path) -> None:
        npz = run_layout.parsed_results_file(run_layout.results_dir(run_dir))
        npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez(npz, node_ids=np.array([1, 2, 3]))

    def text(self, mesher: str, run: str) -> str:
        return run_layout.config_file(run_layout.run_root(self.projects[mesher], run)).read_text(encoding="utf-8")

    # ---- the doors
    def cli(self, mesher: str, *argv: str) -> tuple[int, str]:
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects[mesher].parent), \
                contextlib.redirect_stdout(out), g712a.no_mesh():
            code = cli.main([argv[0], PROJECT, *argv[1:]])
        return code, out.getvalue()

    def refused(self, mesher: str, *argv: str, expect: int = 1) -> str:
        """A door call that must write nothing: the project listing is the same after it."""
        before = g712a.listing(self.projects[mesher])
        code, out = self.cli(mesher, *argv)
        self.assertEqual(code, expect, out)
        self.assertEqual(g712a.listing(self.projects[mesher]), before, out)
        return out

    def json_door(self, mesher: str, *argv: str) -> dict:
        code, out = self.cli(mesher, *argv, "--json")
        body = json.loads(out)
        self.assertEqual(code, body["exit_code"])
        return body

    # ---- the menu's Copy a run, through its own code path (scripted answers, no window)
    def menu_project(self, mesher: str, cfg: dict | None = None) -> Path:
        """A project of its own whose ONE run r1 is written by `fea setup --config` (the menu then asks
        no run question)."""
        project = self.make_project(self.tmp / f"menu_{len(list(self.tmp.glob('menu_*')))}", mesher)
        path = self.write("r1", cfg or config(), project)
        shutil.rmtree(run_layout.run_root(project, "r0"))
        mesh_run_state.save_state(path.parent, mesher, 10.0, {"stand_in": True})
        return project

    def menu(self, project: Path, *answers: str) -> str:
        with mock.patch.object(cli, "PROJECTS_DIR", project.parent), \
                mock.patch.object(cli, "mesh_menu_run", lambda *a, **k: None), g712a.no_mesh(), \
                typed(*answers) as (_, out):
            cli.copy_run_menu(PROJECT)
        return out.getvalue()

    @staticmethod
    def menu_text(project: Path, run: str) -> str:
        return run_layout.config_file(run_layout.run_root(project, run)).read_text(encoding="utf-8")


# ------------------------------------------------------------------------------- C1 (R1, R2)
class KeepTests(_Base):
    def test_c1_a_plain_copy_keeps_the_file_byte_for_byte_with_and_without_results(self):
        for mesher in MESHERS:
            for results in (False, True):
                with self.subTest(mesher=mesher, results=results):
                    run = f"s_{int(results)}"
                    run_dir = self.setup_run(mesher, run, config())
                    if results:
                        self.add_results(run_dir)
                    code, out = self.cli(mesher, "copy-run", run, f"{run}_copy")
                    self.assertEqual(code, 0, out)
                    self.assertEqual(self.text(mesher, f"{run}_copy"), self.text(mesher, run))
                    copy_dir = run_layout.run_root(self.projects[mesher], f"{run}_copy")
                    self.assertEqual([p for p in run_layout.results_dir(copy_dir).rglob("*") if p.is_file()], [])

    def test_c1_each_edit_keeps_the_block_byte_equal_on_tet_and_hex(self):
        edits = (("force", ("--force", "LOAD_FACE=-700")), ("axis", ("--axis", "LOAD_FACE=z")),
                 ("material", ("--material", "steel_good2")), ("nlgeom off", ("--nlgeom", "off")),
                 ("validation force", ("--validation-force", "-700")))
        validation = '\nVALIDATION = {"case": "cantilever_tip_deflection", "force": -500, "direction": 1}\n'
        for mesher in MESHERS:
            run_dir = self.setup_run(mesher, "src", config())
            source = run_layout.config_file(run_dir)
            source.write_text(source.read_text(encoding="utf-8") + validation, encoding="utf-8")
            original = source.read_text(encoding="utf-8")
            for label, words in edits:
                with self.subTest(mesher=mesher, edit=label, door="copy-run"):
                    new = f"c_{label.replace(' ', '_')}"
                    code, out = self.cli(mesher, "copy-run", "src", new, *words)
                    self.assertEqual(code, 0, out)
                    self.assertEqual(block_source(self.text(mesher, new)), block_source(original))
                    if label != "nlgeom off":
                        self.assertNotEqual(self.text(mesher, new), original)
                with self.subTest(mesher=mesher, edit=label, door="edit-run"):
                    run = f"e_{label.replace(' ', '_')}"
                    shutil.copytree(run_dir, run_layout.run_root(self.projects[mesher], run))
                    code, out = self.cli(mesher, "edit-run", run, *words)
                    self.assertEqual(code, 0, out)
                    self.assertEqual(block_source(self.text(mesher, run)), block_source(original))

    def test_c1_a_patch_that_changes_the_block_is_refused_by_the_guard(self):
        real = config_patch.patch_material

        def changing(text, name):
            result = real(text, name)
            result.new_text = result.new_text.replace('"speed": 3000', '"speed": 3001')
            return result

        for mesher in MESHERS:
            self.setup_run(mesher, "src", config())
            for door, words in (("copy-run", ("src", "new1")), ("edit-run", ("src",))):
                with self.subTest(mesher=mesher, door=door):
                    with mock.patch.object(config_patch, "patch_material", changing):
                        out = self.refused(mesher, door, *words, "--material", "steel_good2")
                    self.assertIn("would not carry the source run's CENTRIFUGAL unchanged", out)

    def test_c1_the_menu_copies_the_block_byte_for_byte_and_its_guard_holds(self):
        """Menu: name, Done (5), Create (1); the mesh question is skipped (no mesh file)."""
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                project = self.menu_project(mesher)
                self.assertIn("Centrifugal load: 3000 rpm", self.menu(project, "my_copy", "5", "1"))
                self.assertEqual(self.menu_text(project, "my_copy"), self.menu_text(project, "r1"))
                project = self.menu_project(mesher)
                with mock.patch.object(copy_run, "centrifugal_kept", return_value="spin changed"):
                    out = self.menu(project, "my_copy", "5", "1")
                self.assertIn("spin changed", out)
                self.assertFalse(run_layout.run_root(project, "my_copy").exists())

    def test_c1_centrifugal_kept_by_itself(self):
        text = g712a.hand_text(CENT)
        self.assertIsNone(copy_run.centrifugal_kept(text, text))
        self.assertIsNone(copy_run.centrifugal_kept(g712a.BASE_TEXT, g712a.BASE_TEXT))
        moved = g712a.hand_text(g712a.block(speed=4000))
        self.assertIn("unchanged", copy_run.centrifugal_kept(text, moved))
        self.assertIsNone(copy_run.centrifugal_kept(text, moved, {"speed": 4000}))
        self.assertIn("asked change", copy_run.centrifugal_kept(text, moved, {"unit": "Hz"}))
        self.assertIn("unchanged", copy_run.centrifugal_kept(text, g712a.BASE_TEXT))
        self.assertIn("unchanged", copy_run.centrifugal_kept(g712a.BASE_TEXT, text))
        odd = g712a.hand_text(g712a.block(unit="RPM"))        # hand-written: kept as written, never normalised
        self.assertIsNone(copy_run.centrifugal_kept(odd, odd))
        self.assertIsNotNone(copy_run.centrifugal_kept(odd, text))


# ------------------------------------------------------------------------------- C2: R3, R4
class RefusalTests(_Base):
    def test_c2_r3_a_material_without_density_is_refused_naming_the_centrifugal_load(self):
        for mesher in MESHERS:
            self.setup_run(mesher, "src", config())
            for door, words in (("copy-run", ("src", "new1")), ("edit-run", ("src",))):
                with self.subTest(mesher=mesher, door=door):
                    out = self.refused(mesher, door, *words, "--material", "steel_nodens")
                    self.assertIn("The centrifugal load needs the material's density: ", out)
                    self.assertIn("has no density", out)
                    out = self.refused(mesher, door, *words, "--material", "steel_kg")
                    self.assertIn("kg/m^3", out)
            with self.subTest(mesher=mesher, twin="no block"):
                self.setup_run(mesher, "plain", config(centrifugal=None))
                code, out = self.cli(mesher, "copy-run", "plain", "plain2", "--material", "steel_nodens")
                self.assertEqual(code, 0, out)

    def test_c2_r3_the_validator_reuses_the_one_density_rule(self):
        problem = copy_run.validate_new_material("steel_nodens", centrifugal=CENT)
        with self.assertRaises(PipelineError) as raised:
            co.require_material_density(material_loader.load_material("steel_nodens"))
        self.assertEqual(problem, str(raised.exception))
        self.assertIsNone(copy_run.validate_new_material("steel_good2", centrifugal=CENT))
        self.assertIsNone(copy_run.validate_new_material("steel_nodens"))
        # a block its parser refuses refuses the change with the parser's words
        self.assertEqual(copy_run.validate_new_material("steel_good2", centrifugal=g712a.block(unit="rps")),
                         problems_of(g712a.block(unit="rps")))
        # gravity + spin: the gravity check is asked first (require_density's own text)
        with self.assertRaises(PipelineError) as raised:
            material_loader.require_density(material_loader.load_material("steel_nodens"))
        self.assertEqual(copy_run.validate_new_material("steel_nodens", GRAVITY, CENT), str(raised.exception))

    def test_c2_r4_nlgeom_on_is_refused_with_the_combination_rule_words(self):
        nlgeom_words = dict(ao._centrifugal_combination_problems(
            ao.parse_analysis({"nlgeom": True, "max_increments": 100}), [], None, []))["centrifugal_with_nlgeom"]
        for mesher in MESHERS:
            self.setup_run(mesher, "src", config())
            for door, words in (("copy-run", ("src", "new1")), ("edit-run", ("src",))):
                with self.subTest(mesher=mesher, door=door):
                    out = self.refused(mesher, door, *words, "--nlgeom", "on")
                    self.assertIn(" ".join(nlgeom_words.split()), " ".join(out.split()))
            with self.subTest(mesher=mesher, case="gravity + spin: the gravity rule first"):
                self.setup_run(mesher, "gs", config(gravity=GRAVITY))
                out = self.refused(mesher, "copy-run", "gs", "new1", "--nlgeom", "on")
                self.assertIn("gravity", out.lower())
                self.assertNotIn("spin softening", out)
            with self.subTest(mesher=mesher, twin="no block"):
                self.setup_run(mesher, "plain", config(centrifugal=None))
                code, out = self.cli(mesher, "copy-run", "plain", "plain2", "--nlgeom", "on")
                self.assertEqual(code, 0, out)

    def test_c2_r4_a3_modal_and_buckling_runs_with_the_block_keep_g712b_words(self):
        modal_text = ('MATERIAL = "ss304"\nCONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]\nLOADS = []\n'
                      'ANALYSIS = {"type": "modal", "modes": 10}\n')
        buckling_text = g712a.BASE_TEXT + 'ANALYSIS = {"type": "buckling", "modes": 3}\n'
        spin = f"CENTRIFUGAL = {g712a.source(CENT)}\n"
        modal_words = dict(ao.modal_problems(constraints=[FIX], loads=[], symmetry_plane=None,
                                             gravity_present=False, validation=None,
                                             centrifugal_present=True))["modal_with_centrifugal"]
        buckling_words = dict(ao.buckling_problems(constraints=[FIX], loads=[FORCE], symmetry_plane=None,
                                                   gravity_present=False, validation=None,
                                                   centrifugal_present=True))["buckling_with_centrifugal"]
        for mesher in MESHERS:
            self.hand_run(mesher, "modal", modal_text + spin)
            self.hand_run(mesher, "buck", buckling_text + spin)
            self.hand_run(mesher, "modal0", modal_text)
            for run, words, expected in (("modal", ("--material", "steel_good2"), modal_words),
                                         ("buck", ("--material", "steel_good2"), buckling_words),
                                         ("buck", ("--force", "LOAD_FACE=-700"), buckling_words),
                                         ("modal", ("--centrifugal-speed", "4000"), modal_words)):
                with self.subTest(mesher=mesher, run=run, words=words):
                    out = self.refused(mesher, "copy-run", run, "new1", *words)
                    self.assertIn(" ".join(expected.split()), " ".join(out.split()))
            with self.subTest(mesher=mesher, twin="modal run without the block"):
                code, out = self.cli(mesher, "copy-run", "modal0", "new1", "--material", "steel_good2")
                self.assertEqual(code, 0, out)

    def test_c2_r3_r4_the_menu_refuses_in_place(self):
        """The menu's Copy a run (scripted): edit menu 1 force, 2 axis, 3 material, 4 large deflection,
        5 done; library 1 ss304, 2 steel_good2, 3 steel_kg, 4 steel_nodens; create 1 = yes."""
        for mesher in MESHERS:
            with self.subTest(mesher=mesher, edit="material without density"):
                project = self.menu_project(mesher)
                out = self.menu(project, "my_copy", "3", "4", "5", "1")
                self.assertIn("The centrifugal load needs the material's density: ", out)
                self.assertEqual(self.menu_text(project, "my_copy"), self.menu_text(project, "r1"))
            with self.subTest(mesher=mesher, edit="large deflection on"):
                project = self.menu_project(mesher)
                out = self.menu(project, "my_copy", "4", "2", "", "5", "1")
                self.assertIn("spin softening", out)
                self.assertEqual(self.menu_text(project, "my_copy"), self.menu_text(project, "r1"))
            with self.subTest(mesher=mesher, edit="no force: the line names the centrifugal load"):
                project = self.menu_project(mesher, config(loads=()))
                out = self.menu(project, "my_copy", "1", "5", "1")
                self.assertIn("Pressure loads, offsets, gravity, the centrifugal load, constraints, tags", out)


# ------------------------------------------------------------------------------- A2: the edit words
class EditWordTests(_Base):
    def test_a2_each_word_changes_its_value_only(self):
        source_line = '"speed": 3000, "unit": "rpm", "axis_point": [0, 10, 10], "axis_direction": [0, 0, 1]'
        cases = (
            (("--centrifugal-speed", "4000"), '"speed": 4000, "unit": "rpm"',
             ["Centrifugal speed: 3000 -> 4000", "Centrifugal omega: 314.159265359 -> 418.879020479 rad/s"]),
            (("--centrifugal-unit", "HZ"), '"speed": 3000, "unit": "Hz"',
             ["Centrifugal unit: rpm -> Hz", "Centrifugal omega: 314.159265359 -> 18849.5559215 rad/s"]),
            (("--centrifugal-point=-5,2.5,1000",), '"axis_point": [-5, 2.5, 1000]',
             ["Centrifugal axis point: (0, 10, 10) -> (-5, 2.5, 1000) mm"]),
            (("--centrifugal-direction", "[0, 3, 4]"), '"axis_direction": [0, 3, 4]',
             ["Centrifugal axis direction: (0, 0, 1) -> (0, 3, 4)"]),
        )
        for mesher in MESHERS:
            self.setup_run(mesher, "src", config())
            original = self.text(mesher, "src")
            self.assertIn(source_line, original)
            for words, piece, lines in cases:
                with self.subTest(mesher=mesher, words=words, door="copy-run --json"):
                    new = f"c{len(list(run_layout.runs_dir(self.projects[mesher]).iterdir()))}"
                    body = self.json_door(mesher, "copy-run", "src", new, *words)
                    self.assertEqual(body["status"], "created", body)
                    self.assertEqual(body["changes"], lines)
                    text = self.text(mesher, new)
                    self.assertIn(piece, text)
                    self.assertEqual(len(text.splitlines()), len(original.splitlines()))
                    differing = [(a, b) for a, b in zip(original.splitlines(), text.splitlines()) if a != b]
                    self.assertEqual(len(differing), 1)             # the CENTRIFUGAL line alone
                    self.assertTrue(differing[0][0].startswith("CENTRIFUGAL = "), differing)
                    options = co.parse_centrifugal(runpy.run_path(
                        str(run_layout.config_file(run_layout.run_root(self.projects[mesher], new))))["CENTRIFUGAL"])
                    self.assertIsNotNone(options)
                with self.subTest(mesher=mesher, words=words, door="edit-run"):
                    run = f"e{len(list(run_layout.runs_dir(self.projects[mesher]).iterdir()))}"
                    shutil.copytree(run_layout.run_root(self.projects[mesher], "src"),
                                    run_layout.run_root(self.projects[mesher], run))
                    code, out = self.cli(mesher, "edit-run", run, *words)
                    self.assertEqual(code, 0, out)
                    self.assertIn(piece, self.text(mesher, run))
                    for line in lines:
                        self.assertIn(line, out)

    def test_a2_all_four_at_once_and_the_omega_values(self):
        for mesher in MESHERS:
            self.setup_run(mesher, "src", config())
            with self.subTest(mesher=mesher):
                body = self.json_door(mesher, "edit-run", "src", "--centrifugal-speed", "50",
                                      "--centrifugal-unit", "hz", "--centrifugal-point", "0,0,0",
                                      "--centrifugal-direction", "0,3,4")
                self.assertEqual(body["status"], "edited", body)
                self.assertEqual(body["changes"][-1], "Centrifugal omega: 314.159265359 -> 314.159265359 rad/s")
                options = co.parse_centrifugal(runpy.run_path(body["config_path"])["CENTRIFUGAL"])
                self.assertTrue(g712a.close(options.omega, OMEGA_3000_RPM))
                self.assertEqual(options.unit_direction, (0.0, 0.6, 0.8))

    def test_a2_the_value_it_has_writes_nothing(self):
        for mesher in MESHERS:
            run_dir = self.setup_run(mesher, "src", config())
            before = run_layout.config_file(run_dir).read_bytes()
            with self.subTest(mesher=mesher):
                body = self.json_door(mesher, "edit-run", "src", "--centrifugal-speed", "3000.0",
                                      "--centrifugal-unit", "RPM", "--centrifugal-point", "0,10.0,10",
                                      "--centrifugal-direction", "0,0,1")
                self.assertEqual((body["status"], body["changes"], body["written"]), ("unchanged", [], False))
                self.assertEqual(run_layout.config_file(run_dir).read_bytes(), before)

    def test_a2_must_fail_a_bad_value_gives_the_setup_words(self):
        bad = (("--centrifugal-speed", "abc", {"speed": "abc"}),
               ("--centrifugal-speed", "0", {"speed": 0}),
               ("--centrifugal-speed", "-5", {"speed": -5}),
               ("--centrifugal-unit", "rps", {"unit": "rps"}),
               ("--centrifugal-point", "1,2", {"axis_point": [1, 2]}),
               ("--centrifugal-direction", "0,0,0", {"axis_direction": [0, 0, 0]}),
               ("--centrifugal-speed", "1e200", {"speed": 1e200, "unit": "rad/s"}))
        for mesher in MESHERS:
            self.setup_run(mesher, "src", config())
            for word, value, change in bad:
                with self.subTest(mesher=mesher, word=word, value=value):
                    argv = [word, value] + (["--centrifugal-unit", "rad/s"] if "unit" in change and
                                            word != "--centrifugal-unit" else [])
                    out = self.refused(mesher, "edit-run", "src", *argv)
                    words = problems_of(g712a.block(**change))
                    self.assertIn(words, " ".join(out.split()))
                    # the same words as `fea setup --config` gives for that block
                    problems = self.refused_at_setup(g712a.block(**change))
                    self.assertEqual(problems, [f"centrifugal: {m}" for _, m in co.centrifugal_problems(
                        g712a.block(**change))])

    def refused_at_setup(self, spec) -> list:
        with self.assertRaises(setup_config.ConfigRefused) as raised:
            self.write("bad_setup", config(centrifugal=spec))
        return [p for p in raised.exception.problems if p.startswith("centrifugal: ")]

    def test_a2_must_fail_a_run_without_the_block_and_a_refused_block(self):
        for mesher in MESHERS:
            self.setup_run(mesher, "plain", config(centrifugal=None))
            self.hand_run(mesher, "odd", g712a.hand_text(g712a.block(unit="rps")))
            self.hand_run(mesher, "hist", g712a.hand_text(CENT).replace(
                'LOADS = [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -500.0, 0.0]}]',
                'LOADS = [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -500.0, 0.0], "curve": "r"}]')
                + 'CURVES = {"r": {"shape": "ramp", "end": 1}}\nHISTORY = {"duration": 1, "output_count": 4}\n')
            for door, words in (("copy-run", ("new1",)), ("edit-run", ())):
                with self.subTest(mesher=mesher, door=door, run="no block"):
                    out = self.refused(mesher, door, "plain", *words, "--centrifugal-speed", "4000")
                    self.assertIn(" ".join(copy_run.NO_CENTRIFUGAL_TO_EDIT.split()), " ".join(out.split()))
                with self.subTest(mesher=mesher, door=door, run="block refused as it stands"):
                    out = self.refused(mesher, door, "odd", *words, "--centrifugal-speed", "4000")
                    self.assertIn("refused as it stands", out)
                with self.subTest(mesher=mesher, door=door, run="load history"):
                    from solving import history_options
                    out = self.refused(mesher, door, "hist", *words, "--centrifugal-speed", "4000")
                    self.assertIn(" ".join(history_options.EDIT_REFUSAL.split()), " ".join(out.split()))
            with self.subTest(mesher=mesher, case="usage: a word given twice"):
                self.refused(mesher, "edit-run", "plain", "--centrifugal-unit", "rpm", "--centrifugal-unit",
                             "Hz", expect=2)

    def test_a2_a_computed_block_is_copied_as_written_and_not_edited(self):
        computed = g712a.BASE_TEXT + ('CENTRIFUGAL = dict(speed=3000, unit="rpm", axis_point=[0, 10, 10], '
                                      'axis_direction=[0, 0, 1])\n')
        for mesher in MESHERS:
            self.hand_run(mesher, "calc", computed)
            with self.subTest(mesher=mesher):
                code, out = self.cli(mesher, "copy-run", "calc", "calc2")
                self.assertEqual(code, 0, out)
                self.assertEqual(self.text(mesher, "calc2"), computed)
                out = self.refused(mesher, "edit-run", "calc", "--centrifugal-speed", "4000")
                self.assertIn("is not a plain literal (a computed value)", out)

    def test_a2_edit_run_on_a_run_with_results(self):
        for mesher in MESHERS:
            run_dir = self.setup_run(mesher, "src", config())
            self.add_results(run_dir)
            with self.subTest(mesher=mesher):
                body = self.json_door(mesher, "edit-run", "src", "--centrifugal-speed", "4000")
                self.assertEqual(body["status"], "has_results")
                code, out = self.cli(mesher, "edit-run", "src", "--centrifugal-speed", "4000",
                                     "--allow-stale-results")
                self.assertEqual(code, 0, out)
                self.assertIn('"speed": 4000', self.text(mesher, "src"))

    def test_a2_the_force_line_names_the_words_on_a_spin_only_run(self):
        for mesher in MESHERS:
            self.setup_run(mesher, "spin", config(loads=()))
            with self.subTest(mesher=mesher):
                out = self.refused(mesher, "edit-run", "spin", "--force", "LOAD_FACE=5")
                self.assertIn("The centrifugal load is changed with the words --centrifugal-speed", out)
                self.setup_run(mesher, "plain", config(centrifugal=None, loads=(), gravity=GRAVITY))
                out = self.refused(mesher, "edit-run", "plain", "--force", "LOAD_FACE=5")
                self.assertNotIn("centrifugal", out)

    def test_a2_patch_centrifugal_by_itself(self):
        text = ('MATERIAL = "ss304"\nCENTRIFUGAL = {"speed": 3000,   # keep this comment\n'
                '               "unit": "RPM", "axis_point": [0, 10, 10],\n'
                '               "axis_direction": [0, 0, 1]}  # and this one\nLOADS = []\n')
        result = config_patch.patch_centrifugal(text, {"speed": 4000.5, "axis_direction": [0, 1, 0]})
        self.assertTrue(result.ok, result.reason)
        self.assertEqual(result.new_text, text.replace("3000", "4000.5").replace("[0, 0, 1]", "[0, 1, 0]"))
        self.assertFalse(config_patch.patch_centrifugal("CENTRIFUGAL = dict(speed=1)\n", {"speed": 2}).ok)
        self.assertFalse(config_patch.patch_centrifugal('MATERIAL = "x"\n', {"speed": 2}).ok)
        twice = 'CENTRIFUGAL = {"speed": 1, "speed": 2, "unit": "rpm"}\n'
        self.assertIn("more than once", config_patch.patch_centrifugal(twice, {"speed": 3}).reason)

    def test_a2_centrifugal_change_by_itself(self):
        changes, lines = copy_run.centrifugal_change(dict(CENT), {"unit": "rad/s", "speed": 3000.0})
        self.assertEqual(changes, {"unit": "rad/s"})
        self.assertEqual(lines, ["Centrifugal unit: rpm -> rad/s",
                                 "Centrifugal omega: 314.159265359 -> 3000 rad/s"])
        self.assertEqual(copy_run.centrifugal_change(dict(CENT), {"axis_point": [0.0, 10, 10]}), ({}, []))
        with self.assertRaises(PipelineError) as raised:
            copy_run.centrifugal_change(dict(CENT), {"speed": "fast", "unit": "x"})
        self.assertEqual(str(raised.exception), problems_of(g712a.block(speed="fast", unit="x")))
        self.assertEqual(copy_run.centrifugal_typed_value("axis_point", " [1, 2.5,-3] "), [1, 2.5, -3])
        self.assertEqual(copy_run.centrifugal_typed_value("speed", "1e3"), 1000.0)
        self.assertEqual(copy_run.centrifugal_typed_value("unit", "Hz"), "Hz")


# ------------------------------------------------------------------------------- C2: R7, R8; R9
class ReactionStudyCheckTests(_Base):
    def probe(self, mesher: str, run: str) -> tuple[int, dict]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = reaction_probe.main([str(self.projects[mesher]), run, "FIXED_END", "--json"])
        return code, json.loads(out.getvalue())

    def test_c2_r7_the_probe_refuses_a_spinning_run_with_results(self):
        for mesher in MESHERS:
            for label, cfg, reason in (("spin only", config(loads=()), "centrifugal_run"),
                                       ("force + spin", config(), "centrifugal_run"),
                                       ("gravity + spin", config(loads=(), gravity=GRAVITY), "gravity_run")):
                with self.subTest(mesher=mesher, run=label):
                    run = label.replace(" ", "").replace("+", "_")
                    run_dir = self.setup_run(mesher, run, cfg)
                    code, body = self.probe(mesher, run)
                    self.assertEqual((code, body["reason"]), (1, "no_results"))       # no results/: first
                    self.add_results(run_dir)
                    code, body = self.probe(mesher, run)
                    self.assertEqual((code, body["status"], body["reason"]), (1, "refused", reason))
                    if reason == "centrifugal_run":
                        self.assertEqual(body["message"], reaction_probe.CENTRIFUGAL_RUN_TEXT)
                        self.assertNotIn("gravity", body["message"].lower())

    def test_c4_r7_a_run_without_the_block_is_answered_as_before(self):
        for mesher in MESHERS:
            run_dir = self.setup_run(mesher, "plain", config(centrifugal=None))
            self.add_results(run_dir)
            with self.subTest(mesher=mesher):
                code, body = self.probe(mesher, "plain")
                self.assertEqual((code, body["reason"]), (1, "no_input"))
        terms = {"constraints": [], "loads": [], "gravity": None, "analysis": ao.parse_analysis(None)}
        self.assertIsNone(reaction_probe.run_refusal(terms))             # a reading without the key

    def test_c2_r7_r8_the_reaction_watch_and_config_refusal(self):
        for mesher in MESHERS:
            run_dir = self.setup_run(mesher, "base", config())
            with self.subTest(mesher=mesher):
                reason, message = reaction_probe.config_refusal(run_layout.config_file(run_dir), "FIXED_END")
                self.assertEqual((reason, message), ("centrifugal_run", reaction_probe.CENTRIFUGAL_RUN_TEXT))
                items = convergence.parse_watch(["reaction:FIXED_END"])
                with self.assertRaises(convergence.StudyRefused) as raised:
                    convergence.watch_plan(run_dir, f"{PROJECT}/base", items)
                self.assertIn("centrifugal_run", str(raised.exception))

    def test_c2_r8_every_study_door_is_refused_before_any_mesh(self):
        auto = convergence.parse_auto(True, False, False, None, None)
        watch = convergence.parse_watch(["reaction:FIXED_END"])
        for mesher in MESHERS:
            project = self.projects[mesher]
            self.setup_run(mesher, "base", config())
            doors = (("--sizes --watch", lambda: convergence.run_convergence_study(project, "base", [10.0, 8.0],
                                                                                 watch=watch)),
                     ("--auto", lambda: convergence.run_convergence_study(project, "base", [], auto=auto)),
                     ("--watch add form", lambda: convergence.add_watched_quantities(project, "base", watch)))
            for label, door in doors:
                with self.subTest(mesher=mesher, door=label):
                    before = g712a.listing(project)
                    with g712a.no_mesh(), self.assertRaises(convergence.StudyRefused) as raised:
                        door()
                    self.assertEqual(str(raised.exception), co.study_line(f"{PROJECT}/base"))
                    self.assertEqual(g712a.listing(project), before)

    def test_r9_fea_check_keeps_its_no_input_line_and_solves_nothing(self):
        from core import check_json
        from tools import check_solver_determinism as tool
        for mesher in MESHERS:
            run_dir = self.setup_run(mesher, "base", config())
            with self.subTest(mesher=mesher):
                out = io.StringIO()
                with mock.patch.object(tool, "check_determinism", g712a._raise), \
                        mock.patch.object(tool, "check_solver_available", g712a._raise), \
                        mock.patch.object(tool.sys, "stdout", out):
                    code = tool.main([str(self.projects[mesher]), "base", "--json"])
                body = json.loads(out.getvalue())
                self.assertEqual((code, body["status"], body["solves_run"]), (1, "error", 0))
                self.assertEqual(body["message"], f"No CalculiX input file in {run_layout.results_dir(run_dir)}. "
                                                  f"Run the analysis once first.")
                self.assertEqual(check_json.read_child_body(out.getvalue().encode("utf-8"), code), body)


# ------------------------------------------------------------------------------- C3, C4: R6, R10
class ShownTests(_Base):
    SPIN_LINE = ("Centrifugal load: 3000 rpm (omega 314.159 rad/s) about the axis through (0, 10, 10) mm "
                 "along (0, 0, 1) (whole part)")

    def summary(self, cfg: dict) -> list[str]:
        return copy_run.summarize(copy_run.read_snapshot_from_text(self.write(
            f"s{len(list(run_layout.runs_dir(self.project).iterdir()))}", cfg).read_text(encoding="utf-8")))

    def test_c3_r6_the_copy_summary_shows_the_load(self):
        spin = self.summary(config(loads=()))
        self.assertIn(self.SPIN_LINE, spin)
        self.assertFalse(any(line.startswith("Loads: none") for line in spin), spin)
        self.assertFalse(any("ravity" in line for line in spin), spin)
        both = self.summary(config(loads=(), gravity=GRAVITY))
        self.assertTrue(any(line.startswith("Gravity: ") for line in both), both)
        self.assertIn(self.SPIN_LINE, both)
        self.assertIn(self.SPIN_LINE, self.summary(config()))
        for spec, omega in ((g712a.block(speed=50, unit="Hz"), "omega 314.159 rad/s"),
                            (g712a.block(speed=100, unit="rad/s"), "omega 100 rad/s")):
            line = copy_run.describe_centrifugal(spec)
            self.assertIn(omega, line)
        self.assertIn("along (0, 0.6, 0.8)", copy_run.describe_centrifugal(g712a.block(axis_direction=[0, 3, 4])))
        self.assertIn("not readable here", copy_run.describe_centrifugal(g712a.block(unit="rps")))

    def test_c4_r6_a_run_without_the_block_has_the_same_lines(self):
        self.assertEqual(self.summary(config(centrifugal=None)),
                         ["Material: ss304", "Load - LOAD_FACE: 500 N along -y", "Large deflection: off"])
        self.assertEqual(self.summary({"material": "ss304", "constraints": [FIX], "gravity": GRAVITY}),
                         ["Material: ss304", "Gravity: direction (0, -1, 0), g = 9810 mm/s^2 (self-weight, whole body)",
                          "Large deflection: off"])

    def report(self, mesher: str, run: str, cfg: dict) -> dict:
        run_dir = self.setup_run(mesher, run, cfg)
        return report_writer._data_run_summary(PROJECT, run, run_dir, None)

    def test_c3_r10_the_report_data_and_page_show_the_load(self):
        for mesher in MESHERS:
            for index, (label, spec, omega, direction) in enumerate((
                    ("3000 rpm", CENT, OMEGA_3000_RPM, [0.0, 0.0, 1.0]),
                    ("50 Hz", g712a.block(speed=50, unit="Hz"), OMEGA_3000_RPM, [0.0, 0.0, 1.0]),
                    ("100 rad/s", g712a.block(speed=100, unit="rad/s"), 100.0, [0.0, 0.0, 1.0]),
                    ("(0, 3, 4)", g712a.block(axis_direction=[0, 3, 4]), OMEGA_3000_RPM, [0.0, 0.6, 0.8]))):
                with self.subTest(mesher=mesher, case=label):
                    section = self.report(mesher, f"rep{index}", config(loads=(), centrifugal=spec))
                    data = section["data"]["centrifugal"]
                    self.assertTrue(g712a.close(data["omega"], omega), data)
                    for got, want in zip(data["unit_direction"], direction):
                        self.assertLessEqual(abs(got - want), 1e-15)
                    self.assertEqual(data["axis_point"], [float(c) for c in spec["axis_point"]])
                    self.assertIn(f"omega {omega:.12g} rad/s", data["description"])
                    self.assertTrue(data["description"].endswith("(whole part)"), data)
                    self.assertNotIn("gravity", json.dumps(section).lower())
                    self.assertTrue(section["narrative"]["headline"].endswith("1 constraint(s), centrifugal load"),
                                    section["narrative"])
                    page = report_writer._html_run_summary(section)
                    self.assertIn("<tr><th>Centrifugal</th><td>", page)
                    self.assertNotIn("Gravity", page)
            with self.subTest(mesher=mesher, case="force + spin, gravity + spin (A5)"):
                self.assertTrue(self.report(mesher, "fs", config())["narrative"]["headline"].endswith(
                    "1 constraint(s), 1 load(s) + centrifugal load"))
                both = self.report(mesher, "gs", config(loads=(), gravity=GRAVITY))
                self.assertTrue(both["narrative"]["headline"].endswith("1 constraint(s), gravity + centrifugal load"))
                self.assertIn("gravity", both["data"])

    def test_c4_r10_the_report_data_of_a_force_only_run_is_as_before(self):
        """A literal golden of the run summary of a force-only run (no block): every key but the clock."""
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                section = self.report(mesher, "plain", config(centrifugal=None))
                data = dict(section["data"])
                data.pop("generated_at")
                self.assertEqual(data, {
                    "project": PROJECT, "run_name": "plain", "material": None, "element_size_mm": 10.0,
                    "constraints": [{"target": "FIXED_END", "dof": [1, 2, 3], "description": "fully fixed"}],
                    "loads": [{"target": "LOAD_FACE", "type": "force", "description": "500 N along -y"}],
                    "eccentric_loads": []})
                self.assertEqual(section["narrative"]["headline"], "plain - 1 constraint(s), 1 load(s)")
                self.assertNotIn("Centrifugal", report_writer._html_run_summary(section))


if __name__ == "__main__":
    unittest.main()
