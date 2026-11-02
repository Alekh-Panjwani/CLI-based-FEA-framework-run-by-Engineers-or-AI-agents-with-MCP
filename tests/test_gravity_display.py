"""
Minimal gravity display (L1.2 Session A, Critic P2): run_summary.txt and the report's run-summary
section show the gravity, a gravity-only run never reads "none read" / "0 load(s)", and a run
without GRAVITY gets exactly the lines it always had (golden).

Run with:
    python -m unittest tests.test_gravity_display -v
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import run as run_module
from core import run_layout
from postprocessing import run_summary
from tagging.setup_run import render_config
from tests import _project_builder as beam
from tools import mesh_menu
from viewing import report_writer

GRAVITY = {"direction": [0, -1, 0], "g": 9810.0}
FORCE = [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -200.0, 0.0]}]

# golden: the SETUP block of a non-gravity record, as written before this change
GOLDEN_SETUP = """SETUP
----------------------------------------------------------------------
Analysis type : linear static
Material      : ss304
Loads (as applied):
  LOAD_FACE: force [0.0, -200.0, 0.0] N
Constraints (as applied):
  FIXED_END: dof [1, 2, 3]
"""


def record(**extra):
    rec = {"status": "COMPLETED", "exit_code": 0, "analysis": "linear static", "material": "ss304",
           "loads": list(FORCE), "constraints": [{"target": "FIXED_END", "dof": [1, 2, 3]}]}
    rec.update(extra)
    return rec


def setup_block(text):
    start = text.index("SETUP\n")
    return text[start:text.index("\nMESH\n", start) + 1].rstrip("\n") + "\n"


class RunSummaryTextTests(unittest.TestCase):
    def build(self, rec):
        with tempfile.TemporaryDirectory() as tmp:
            return run_summary.build_text(rec, Path(tmp))

    def test_non_gravity_setup_block_is_golden(self):
        self.assertEqual(setup_block(self.build(record())), GOLDEN_SETUP)

    def test_gravity_with_a_force_shows_both(self):
        text = setup_block(self.build(record(gravity={"direction": [0.0, -1.0, 0.0], "g": 9810.0})))
        self.assertIn("  LOAD_FACE: force [0.0, -200.0, 0.0] N", text)
        self.assertIn("Gravity        : direction (0, -1, 0), g = 9810 mm/s^2 (self-weight, whole body)", text)

    def test_gravity_only_never_reads_none_read_for_loads(self):
        text = setup_block(self.build(record(loads=[], gravity={"direction": [0.0, -1.0, 0.0], "g": 9810.0})))
        loads_part = text.split("Constraints (as applied):")[0]
        self.assertNotIn("none read", loads_part)
        self.assertIn("Gravity        : direction (0, -1, 0)", text)

    def test_no_loads_no_gravity_still_none_read(self):
        text = setup_block(self.build(record(loads=[])))
        self.assertIn("Loads (as applied):\n  none read\n", text)


class ReportSectionTests(unittest.TestCase):
    def _section(self, gravity, loads):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            text = render_config(material="ss304", constraints=beam.FIXED, loads=loads,
                                 project="p", run_name="r1", gravity=gravity)
            run_dir = beam.write_run_text(project, "r1", text)
            return report_writer._data_run_summary("p", "r1", run_dir, {"name": "ss304"})

    def test_gravity_only_headline_has_no_zero_loads(self):
        section = self._section(GRAVITY, [])
        headline = section["narrative"]["headline"]
        self.assertEqual(headline, "r1 - 1 constraint(s), gravity (self-weight)")
        self.assertNotIn("0 load(s)", headline)
        self.assertIn("direction (0, -1, 0), g = 9810 mm/s^2", section["data"]["gravity"])
        self.assertIn("Gravity", report_writer._html_run_summary(section))

    def test_gravity_plus_force_headline(self):
        section = self._section(GRAVITY, FORCE)
        self.assertEqual(section["narrative"]["headline"], "r1 - 1 constraint(s), 1 load(s) + gravity")

    def test_non_gravity_section_is_unchanged(self):
        section = self._section(None, FORCE)
        self.assertEqual(section["narrative"]["headline"], "r1 - 1 constraint(s), 1 load(s)")
        self.assertNotIn("gravity", section["data"])
        self.assertNotIn("Gravity", report_writer._html_run_summary(section))


class RealRunTests(unittest.TestCase):
    """Through run.run: the record carries GRAVITY and run_summary.txt shows it."""

    def _summary(self, gravity):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            text = render_config(material="ss304", constraints=beam.FIXED, loads=[], project="p",
                                 run_name="r1", gravity=gravity)
            beam.write_run_text(project, "r1", text)
            mesh_menu.build_run_mesh(project, "r1", "tet", 10.0)
            with mock.patch("sys.stdout"):
                code = run_module.run(project, "r1", export_vtu=False, quiet=True)
            path = run_layout.summary_file(run_layout.run_root(project, "r1"))
            return code, path.read_text(encoding="utf-8")

    def test_gravity_only_run_summary(self):
        code, text = self._summary({"direction": [0, -1, 0], "g": 9810.0})
        self.assertEqual(code, 0)
        self.assertIn("Gravity        : direction (0, -1, 0), g = 9810 mm/s^2", text)
        self.assertNotIn("none read", setup_block(text).split("Constraints (as applied):")[0])


if __name__ == "__main__":
    unittest.main()
