"""
Copy a run / Edit values on a run_config.py that carries a GRAVITY block (L1.2 Session A).

Shows: the copy-a-run summary carries a one-line gravity line (and never "Loads: none" for a
gravity-only run); every text patch the Copy-a-run edit loop and the guided edit use leaves the
GRAVITY block byte-identical (so the run's gravity is never silently dropped). The menu
questions for gravity are Session B.

Run with:
    python -m unittest tests.test_gravity_copy_run -v
"""

import unittest

from tagging import config_patch, copy_run
from tests import _project_builder as beam

GRAVITY_LINE = 'GRAVITY = {"direction": [0.0, -1.0, 0.0], "g": 9810.0}'

BASE = '''"""run"""

MATERIAL = "ss304"

CONSTRAINTS = [
    {"target": "FIXED_END", "dof": [1, 2, 3]},
]

LOADS = [
    {"target": "LOAD_FACE", "type": "force", "vector": [0, -500, 0]},  # N
]

%s
"""Self-weight."""

# VALIDATION is optional.
'''

GRAVITY_ONLY = BASE.replace(
    '    {"target": "LOAD_FACE", "type": "force", "vector": [0, -500, 0]},  # N\n', "")


def with_gravity(text=BASE):
    return text % GRAVITY_LINE


def gravity_block(text):
    start = text.index("GRAVITY = ")
    return text[start:text.index('"""\n', text.index('"""', start) + 3) + 4]


class GravitySummaryTests(unittest.TestCase):
    def test_snapshot_reads_gravity(self):
        snap = copy_run.read_snapshot_from_text(with_gravity())
        self.assertEqual(snap.gravity, {"direction": [0.0, -1.0, 0.0], "g": 9810.0})

    def test_no_gravity_snapshot_is_none(self):
        self.assertIsNone(copy_run.read_snapshot_from_text(BASE.replace("%s", "")).gravity)

    def test_gravity_line_in_summary(self):
        lines = copy_run.summarize(copy_run.read_snapshot_from_text(with_gravity()))
        self.assertIn("Gravity: direction (0, -1, 0), g = 9810 mm/s^2 (self-weight, whole body)",
                      lines)
        self.assertTrue(any(l.startswith("Load - LOAD_FACE") for l in lines))

    def test_gravity_only_never_reads_loads_none(self):
        lines = copy_run.summarize(copy_run.read_snapshot_from_text(with_gravity(GRAVITY_ONLY)))
        self.assertFalse(any(l.startswith("Loads: none") for l in lines))
        self.assertTrue(any(l.startswith("Gravity:") for l in lines))

    def test_non_gravity_summary_unchanged(self):
        no_gravity = BASE.replace("%s", "")
        lines = copy_run.summarize(copy_run.read_snapshot_from_text(no_gravity))
        self.assertFalse(any("Gravity" in l for l in lines))
        only = GRAVITY_ONLY.replace("%s", "")
        self.assertIn("Loads: none (or none editable here)",
                      copy_run.summarize(copy_run.read_snapshot_from_text(only)))

    def test_unreadable_gravity_is_said_so(self):
        text = BASE % "GRAVITY = make_gravity()"
        lines = copy_run.summarize(copy_run.read_snapshot_from_text(text))
        self.assertTrue(any("not readable" in l for l in lines))


class GravityPreservedByPatchesTests(unittest.TestCase):
    """The Copy-a-run edit loop and the guided Edit write only through these patches."""

    def setUp(self):
        self.source = with_gravity()

    def assertPreserved(self, result):
        self.assertTrue(result.ok, getattr(result, "reason", ""))
        self.assertIn(GRAVITY_LINE, result.new_text)
        self.assertEqual(gravity_block(result.new_text), gravity_block(self.source))

    def test_force_value_patch_keeps_gravity(self):
        result = config_patch.patch_load_force(self.source, "LOAD_FACE", -900.0, 1)
        self.assertPreserved(result)
        self.assertNotEqual(result.new_text, self.source)

    def test_material_patch_keeps_gravity(self):
        result = config_patch.patch_material(self.source, "al6061")
        self.assertPreserved(result)
        self.assertIn('MATERIAL = "al6061"', result.new_text)

    def test_analysis_patch_keeps_gravity(self):
        self.assertPreserved(config_patch.patch_analysis(self.source, {"nlgeom": True, "max_increments": 50}))

    def test_setup_values_patch_keeps_gravity(self):
        loads = [{"target": "LOAD_FACE", "type": "force", "vector": [0, -900.0, 0]}]
        fixed = [{"target": "FIXED_END", "dof": [1, 2, 3]}]
        self.assertPreserved(config_patch.patch_setup_values(
            self.source, "al6061", fixed, loads, "XY", None))

    def test_setup_values_unchanged_is_byte_identical(self):
        loads = [{"target": "LOAD_FACE", "type": "force", "vector": [0, -500, 0]}]
        fixed = [{"target": "FIXED_END", "dof": [1, 2, 3]}]
        result = config_patch.patch_setup_values(self.source, "ss304", fixed, loads, None, None)
        self.assertTrue(result.ok)
        self.assertEqual(result.new_text, self.source)


if __name__ == "__main__":
    unittest.main()
