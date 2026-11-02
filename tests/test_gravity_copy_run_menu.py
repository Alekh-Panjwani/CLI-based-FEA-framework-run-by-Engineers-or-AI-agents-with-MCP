"""
Copy-a-run and gravity (L1.2 Session B, chunk B2b; BC-5, BN-7).

Real functions: copy_run.validate_new_material / validate_new_analysis / gravity_kept.
Real closure: cli.copy_run_menu (the nested edit loop at cli.py ~1061, call sites of the two
validators) driven with scripted typed answers, a temporary project and a temporary material
library. Every refusal has its allowed twin. Not driven here (owner visual check): how the
prompts and the summary look in a real terminal.

Run with:
    python -m unittest tests.test_gravity_copy_run_menu -v
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cli
from core import run_layout
from core.logging_setup import PipelineError
from core.materials import material_loader
from tagging import copy_run
from tests import _project_builder as builder
from tests._scripted import typed

CONFIG = '''"""r1"""

MATERIAL = "steel_good"

CONSTRAINTS = [
    {"target": "FIXED_END", "dof": [1, 2, 3]},
]

LOADS = []

%s

# VALIDATION is optional.
'''

AXIS = 'GRAVITY = {"direction": [0.0, -1.0, 0.0], "g": 9810.0}'
OBLIQUE = 'GRAVITY = {"direction": [0.1, -0.3, 0.7], "g": 9810.5}  # hand-edited'
ZERO = 'GRAVITY = {"direction": [0, 0, 0]}'

# library order (sorted): steel_good 1, steel_good2 2, steel_kg 3, steel_nodens 4
GOOD2, KG, NODENS = "2", "3", "4"


class _Library(unittest.TestCase):
    def setUp(self):
        lib = tempfile.TemporaryDirectory()
        self.addCleanup(lib.cleanup)
        base = json.loads((material_loader.LIBRARY_DIR / "ss304.json").read_text(encoding="utf-8"))
        for stem, density in (("steel_good", 7.85e-9), ("steel_good2", 7.9e-9),
                              ("steel_kg", 7850), ("steel_nodens", None)):
            data = dict(base, name=stem)
            data.pop("density", None)
            if density is not None:
                data["density"] = density
            (Path(lib.name) / f"{stem}.json").write_text(json.dumps(data), encoding="utf-8")
        patcher = mock.patch.object(material_loader, "LIBRARY_DIR", Path(lib.name))
        patcher.start()
        self.addCleanup(patcher.stop)


class ValidatorTests(_Library):
    GRAV = {"direction": [0, -1, 0], "g": 9810.0}

    def test_material_without_density_refused_with_gravity(self):
        problem = copy_run.validate_new_material("steel_nodens", self.GRAV)
        self.assertIn("has no density", problem)
        # the same message as the shared function gives elsewhere
        with self.assertRaises(PipelineError) as ctx:
            material_loader.require_density(material_loader.load_material("steel_nodens"))
        self.assertEqual(problem, str(ctx.exception))

    def test_twin_without_gravity_accepted(self):
        self.assertIsNone(copy_run.validate_new_material("steel_nodens"))
        self.assertIsNone(copy_run.validate_new_material("steel_nodens", None))

    def test_out_of_range_density_refused_always(self):
        # load_material's own range check: refused with and without gravity, same text
        with_g = copy_run.validate_new_material("steel_kg", self.GRAV)
        without = copy_run.validate_new_material("steel_kg")
        self.assertIn("kg/m^3", with_g)
        self.assertEqual(with_g, without)

    def test_good_density_accepted_with_gravity(self):
        self.assertIsNone(copy_run.validate_new_material("steel_good2", self.GRAV))

    def test_unreadable_gravity_refuses_a_material_change(self):
        self.assertIsNotNone(copy_run.validate_new_material("steel_good2", {"direction": [0, 0, 0]}))
        self.assertIsNotNone(copy_run.validate_new_material("steel_good2", "garbage"))

    def test_large_deflection_refused_with_gravity(self):
        problem = copy_run.validate_new_analysis([], None, {"nlgeom": True, "max_increments": 100},
                                                 self.GRAV)
        self.assertIsNotNone(problem)
        self.assertIn("gravity", problem.lower())

    def test_plasticity_refused_with_gravity(self):
        problem = copy_run.validate_new_analysis([], None, {"plasticity": True}, self.GRAV)
        self.assertIsNotNone(problem)
        self.assertIn("gravity", problem.lower())

    def test_analysis_twins_accepted_without_gravity(self):
        self.assertIsNone(copy_run.validate_new_analysis([], None, {"nlgeom": True, "max_increments": 100}))
        self.assertIsNone(copy_run.validate_new_analysis([], None, {"plasticity": True}))
        self.assertIsNone(copy_run.validate_new_analysis([], None, None, self.GRAV))

    def test_gravity_kept_equal_and_changed(self):
        a = CONFIG % OBLIQUE
        self.assertIsNone(copy_run.gravity_kept(a, a))
        self.assertIsNone(copy_run.gravity_kept(a, a.replace("steel_good", "steel_good2")))
        self.assertIn("would not carry", copy_run.gravity_kept(a, CONFIG % AXIS))
        self.assertIn("would not carry", copy_run.gravity_kept(a, CONFIG % ""))
        self.assertIn("would not carry", copy_run.gravity_kept(CONFIG % "", a))
        self.assertIsNone(copy_run.gravity_kept(CONFIG % "", CONFIG % ""))


class CopyMenuTests(_Library):
    """The real cli.copy_run_menu closure. Edit menu without a validation: 1 force, 2 axis,
    3 material, 4 large deflection, 5 done; create: 1 = yes."""

    def make(self, gravity_line, *, patch_material=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.projects = Path(tmp.name) / "projects"
        self.project_dir = self.projects / "proj"
        root = run_layout.run_root(self.project_dir, "r1")
        root.mkdir(parents=True)
        (self.project_dir / "project_config.py").write_text("PROJECT_NAME='proj'\n")
        self.source = run_layout.config_file(root)
        self.text = CONFIG % gravity_line
        self.source.write_text(self.text, encoding="utf-8")
        builder.install_tags(root)
        for patcher in (mock.patch.object(cli, "PROJECTS_DIR", self.projects),
                        mock.patch.object(cli, "mesh_menu_run", lambda *a, **k: None)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def copy(self, *answers):
        with typed(*answers) as (scripted, out):
            cli.copy_run_menu("proj")
        return scripted, out.getvalue()

    def new_text(self):
        return run_layout.config_file(run_layout.run_root(self.project_dir, "my_copy")).read_text(
            encoding="utf-8")

    def made(self):
        return run_layout.run_root(self.project_dir, "my_copy").exists()

    # --- BC-5: material change
    def test_density_less_material_refused_at_copy_time_with_gravity(self):
        self.make(AXIS)
        _, out = self.copy("my_copy", "3", NODENS, "5", "1")
        self.assertIn("has no density", out)
        self.assertNotIn("steel_nodens", self.new_text())
        self.assertIn('MATERIAL = "steel_good"', self.new_text())

    def test_the_same_material_change_is_accepted_without_gravity(self):
        self.make("")
        _, out = self.copy("my_copy", "3", NODENS, "5", "1")
        self.assertNotIn("has no density", out)
        self.assertIn('MATERIAL = "steel_nodens"', self.new_text())

    def test_wrong_unit_density_refused_with_gravity(self):
        self.make(AXIS)
        _, out = self.copy("my_copy", "3", KG, "5", "1")
        self.assertIn("kg/m^3", out)
        self.assertIn('MATERIAL = "steel_good"', self.new_text())

    def test_good_density_material_change_accepted_with_gravity_and_gravity_kept(self):
        self.make(AXIS)
        self.copy("my_copy", "3", GOOD2, "5", "1")
        self.assertIn('MATERIAL = "steel_good2"', self.new_text())
        self.assertIn(AXIS, self.new_text())

    # --- BC-5: large deflection
    def test_large_deflection_refused_at_copy_time_with_gravity(self):
        self.make(AXIS)
        _, out = self.copy("my_copy", "4", "2", "", "5", "1")
        self.assertIn("gravity", out.lower())
        self.assertNotIn("nlgeom", self.new_text())
        self.assertEqual(self.new_text(), self.text)

    def test_large_deflection_accepted_without_gravity(self):
        self.make("")
        self.copy("my_copy", "4", "2", "", "5", "1")
        self.assertIn("nlgeom", self.new_text())

    def test_gravity_only_run_says_gravity_is_not_editable_in_copy(self):
        self.make(AXIS)
        _, out = self.copy("my_copy", "1", "5", "1")
        self.assertIn("No editable force loads in this run. Pressure loads, offsets, gravity,", out)
        self.assertEqual(self.new_text(), self.text)

    # --- BN-7: no silent drop
    def test_oblique_gravity_is_shown_and_copied_byte_for_byte(self):
        self.make(OBLIQUE)
        _, out = self.copy("my_copy", "5", "1")
        self.assertIn("0.1, -0.3, 0.7", out)
        self.assertIn("9810.5", out)
        self.assertEqual(self.new_text(), self.text)

    def test_oblique_gravity_survives_a_material_edit(self):
        self.make(OBLIQUE)
        self.copy("my_copy", "3", GOOD2, "5", "1")
        self.assertIn(OBLIQUE, self.new_text())
        self.assertIn('MATERIAL = "steel_good2"', self.new_text())

    def test_a_patch_that_drops_gravity_is_caught_and_nothing_is_created(self):
        self.make(OBLIQUE)
        real = copy_run.config_patch.patch_material

        def dropping(text, name):
            result = real(text, name)
            result.new_text = "\n".join(l for l in result.new_text.splitlines()
                                        if not l.startswith("GRAVITY")) + "\n"
            return result

        with mock.patch.object(copy_run.config_patch, "patch_material", dropping):
            _, out = self.copy("my_copy", "3", GOOD2, "5", "1")
        self.assertIn("would not carry", out)
        self.assertFalse(self.made())

    def test_an_unreadable_gravity_block_blocks_the_edits_but_copies_as_written(self):
        self.make(ZERO)
        _, out = self.copy("my_copy", "3", GOOD2, "5", "1")
        self.assertFalse("steel_good2" in self.new_text())
        self.assertIn(ZERO, self.new_text())
        self.assertEqual(self.new_text(), self.text)


if __name__ == "__main__":
    unittest.main()
