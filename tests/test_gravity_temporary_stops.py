"""
Deliberate-failure tests for the TEMPORARY stops of L1.2 Session A that are still in place, and
their non-gravity twins. Each test names the session that removes the stop; when that session
removes it, the test must be changed or deleted on purpose.

  T-c  GRAVITY + VALIDATION refused (run.py, setup_config)  ...... removed in Session B
       (tests and their no-GRAVITY twins: test_gravity_run, test_gravity_setup_config)
  T-d  guided setup / Edit values on a run that has GRAVITY .... removed in Session B
  (T-a build_model stop: removed in C3.  T-b headless write stop: removed in C5.)

Run with:
    python -m unittest tests.test_gravity_temporary_stops -v
"""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from core import run_layout
from core.logging_setup import PipelineError
from tagging import setup_run
from tests import _project_builder as builder

TEMP_MESSAGE = ("TEMPORARY (L1.2 Session A): runs with GRAVITY cannot be edited through guided "
                "setup yet; menu path pending Session B")

BASE = '''"""
proj - r1
"""

MATERIAL = "ss304"

CONSTRAINTS = [
    {"target": "FIXED_END", "dof": [1, 2, 3]},
]

LOADS = [
    {"target": "LOAD_FACE", "type": "force", "vector": [0, -112.0, 0]},
]
'''
GRAVITY = '\nGRAVITY = {"direction": [0, -1, 0], "g": 9810.0}\n'


class GuidedEditStopTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project = Path(self._tmp.name) / "proj"
        self.run_dir = run_layout.run_root(self.project, "r1")
        self.run_dir.mkdir(parents=True)
        builder.install_tags(self.run_dir)
        self.config = run_layout.config_file(self.run_dir)

    def _edit(self):
        out = io.StringIO()

        def fake_input(prompt):
            if "Overwrite it?" in out.getvalue().rsplit("\n\n", 1)[-1]:
                return "2"      # the overwrite question defaults to "No, cancel"
            return ""
        with mock.patch.object(setup_run, "_input", fake_input), redirect_stdout(out):
            setup_run.setup_run(self.project, "r1", edit=True)

    def test_edit_of_a_gravity_run_hits_the_labelled_stop_before_any_question(self):
        original = BASE + GRAVITY
        self.config.write_text(original, encoding="utf-8")
        asked = []
        with mock.patch.object(setup_run, "_input", lambda p: asked.append(p) or ""), \
                redirect_stdout(io.StringIO()), self.assertRaises(PipelineError) as ctx:
            setup_run.setup_run(self.project, "r1", edit=True)
        self.assertIn(TEMP_MESSAGE, str(ctx.exception))
        self.assertEqual(asked, [])
        self.assertEqual(self.config.read_text(encoding="utf-8"), original)   # untouched

    def test_gravity_only_run_is_stopped_too_not_told_no_loads(self):
        original = BASE.split("LOADS = [")[0] + "LOADS = [\n]\n" + GRAVITY
        self.config.write_text(original, encoding="utf-8")
        with redirect_stdout(io.StringIO()), self.assertRaises(PipelineError) as ctx:
            setup_run.setup_run(self.project, "r1", edit=True)
        self.assertIn("TEMPORARY (L1.2 Session A)", str(ctx.exception))
        self.assertNotIn("No loads were set", str(ctx.exception))

    def test_twin_edit_without_gravity_is_not_stopped(self):
        # defaults keep the file byte-identical, as before
        self.config.write_text(BASE, encoding="utf-8")
        self._edit()
        self.assertEqual(self.config.read_text(encoding="utf-8"), BASE)


if __name__ == "__main__":
    unittest.main()
