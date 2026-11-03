"""The guided "Edit this run's values" patches run_config.py in place (08 item 24): everything the
questions did not change - the hand-written docstring and comments, ELEMENT_SIZE, the VALIDATION
block - stays byte for byte, and Enter on every question leaves the file byte-identical.

Run with:
    python -m unittest tests.test_edit_run_patches_in_place -v
"""

import difflib
import importlib.util
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from core import run_layout
from core.logging_setup import PipelineError
from tagging import config_patch, setup_run
from tests import _project_builder as builder

HAND_WRITTEN = '''"""
proj - r1  (hand-written docstring: the lock-key bracket, load case 3)
"""

# Hand-written note: the material is the datasheet one.
MATERIAL = "ss304"

ELEMENT_SIZE = 3.5   # retired line, still in this file

CONSTRAINTS = [
    {"target": "FIXED_END", "dof": [1, 2, 3]},  # fully fixed
]

LOADS = [
    {"target": "LOAD_FACE", "type": "force", "vector": [0, -112.0, 0]},  # 112 N along -y
]

# A hand-written note between blocks that no question touches.
VALIDATION = {
    "case": "cantilever_tip_deflection",  # inline note that must survive
    "target": "LOAD_FACE",
    "direction": 1,
    "force": -112.0,
}
'''


def _load(path):
    spec = importlib.util.spec_from_file_location("_t", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class EditPatchesInPlaceTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project = Path(self._tmp.name) / "proj"
        self.run_dir = run_layout.run_root(self.project, "r1")
        self.run_dir.mkdir(parents=True)
        builder.install_tags(self.run_dir)
        self.config = run_layout.config_file(self.run_dir)

    def write(self, text=HAND_WRITTEN):
        self.config.write_bytes(text.encode("utf-8"))
        return text

    def edit(self, answers=None):
        """The real guided edit. Every answer is Enter, except where a prompt text contains a key
        of `answers`."""
        answers = answers or {}
        out = io.StringIO()

        def fake_input(prompt):
            asked = prompt + out.getvalue()[-600:]      # a choice question is printed, not passed
            for key, value in answers.items():
                if key in asked:
                    return value
            if "Overwrite it?" in out.getvalue().rsplit("\n\n", 1)[-1]:
                return "2"
            return ""

        with mock.patch.object(setup_run, "_input", fake_input), redirect_stdout(out):
            setup_run.setup_run(self.project, "r1", edit=True)
        return out.getvalue()

    def changed_lines(self, old, new):
        return [line for line in difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=0)
                if line[:1] in "+-" and line[:3] not in ("+++", "---")]

    def test_enter_on_every_question_leaves_the_file_byte_identical(self):
        original = self.write()
        self.edit()
        self.assertEqual(self.config.read_bytes(), original.encode("utf-8"))

    def test_a_force_change_replaces_only_the_loads_line(self):
        original = self.write()
        self.edit({"Total force in newtons": "-50.123456789"})
        written = self.config.read_text(encoding="utf-8")
        self.assertEqual(
            self.changed_lines(original, written),
            ['-    {"target": "LOAD_FACE", "type": "force", "vector": [0, -112.0, 0]},  # 112 N along -y',
             '+    {"target": "LOAD_FACE", "type": "force", "vector": [0, -50.123456789, 0]},  # 50.1235 N along -y'])
        for kept in ("hand-written docstring", "# Hand-written note: the material", "ELEMENT_SIZE = 3.5",
                     "# A hand-written note between blocks", "# inline note that must survive"):
            self.assertIn(kept, written)
        self.assertEqual(_load(self.config).LOADS[0]["vector"], [0.0, -50.123456789, 0.0])

    def test_declaring_and_removing_a_symmetry_plane_round_trips(self):
        original = self.write()
        self.edit({"symmetric about a plane": "2"})
        declared = self.config.read_text(encoding="utf-8")
        self.assertEqual(_load(self.config).SYMMETRY_PLANE, "XY")
        self.assertTrue(all(line.startswith("+") for line in self.changed_lines(original, declared)))
        self.edit({"symmetric about a plane": "1"})
        self.assertEqual(self.config.read_text(encoding="utf-8"), original)

    def test_turning_large_deflection_on_and_off_round_trips_and_keeps_max_increments(self):
        original = self.write()
        # (the strain question of D2 prints after the large-deflection question, so its own key comes first)
        self.edit({"Should the results also include the strain?": "1", "large deflection": "2"})
        self.assertEqual(_load(self.config).ANALYSIS, {"nlgeom": True, "max_increments": 100})
        with_analysis = self.config.read_text(encoding="utf-8")
        edited = with_analysis.replace('"max_increments": 100', '"max_increments": 50')
        self.write(edited)
        self.edit()                                   # Enter on everything: the 50 stays
        self.assertEqual(self.config.read_text(encoding="utf-8"), edited)
        self.write(with_analysis)
        self.edit({"large deflection": "1"})
        self.assertEqual(self.config.read_text(encoding="utf-8"), original)

    def test_a_shape_the_patcher_does_not_know_is_refused_with_the_file_untouched(self):
        original = self.write(HAND_WRITTEN.replace('"vector": [0, -112.0, 0]}', '"vector": [0, -112.0 * 1, 0]}'))
        with self.assertRaises(PipelineError) as raised:
            self.edit({"Total force in newtons": "-50"})
        self.assertIn("Nothing was written", str(raised.exception))
        self.assertEqual(self.config.read_bytes(), original.encode("utf-8"))

    def test_the_patch_function_changes_the_material_line_only(self):
        source = self.write()
        result = config_patch.patch_setup_values(
            source, "le10_steel", [{"target": "FIXED_END", "dof": [1, 2, 3]}],
            [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -112.0, 0.0]}], None, None)
        self.assertTrue(result.ok, result.reason)
        self.assertEqual(self.changed_lines(source, result.new_text),
                         ['-MATERIAL = "ss304"', '+MATERIAL = "le10_steel"'])


if __name__ == "__main__":
    unittest.main()
