"""After a run is created through "Set up a new run" or "Copy a run" on the project screen, the new
run's screen opens next (no "which run?" step in between). /b from it returns to the project screen.
A cancelled or failed chain creates no run and returns to the project screen as before.

Run with:
    python -m unittest tests.test_new_run_opens_screen -v
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cli
from tests import _project_builder as builder
from tests._scripted import typed

PROJECT_SCREEN = "proj  -  which run?"
RUN_SCREEN = "proj / {run}  -  mesh state:"
# project screen with one run: 1 r1, 2 set up, 3 geometry, 4 copy, 5 delete run, 6 delete project


class NewRunScreenTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project = builder.make_project(Path(self._tmp.name), "proj", previous_run="r1")
        patcher = mock.patch.object(cli, "PROJECTS_DIR", self.project.parent)
        patcher.start()
        self.addCleanup(patcher.stop)

    def drive(self, *answers, creates=None):
        def fake_setup(module, args):
            if creates:
                builder.write_run(self.project, creates)
            return 0
        with mock.patch.object(cli, "execute_module", fake_setup), \
                mock.patch.object(cli, "execute", lambda *a: 0), typed(*answers) as (scripted, out):
            cli.project_menu("proj")
        return out.getvalue(), scripted

    def test_a_created_run_opens_its_screen_next(self):
        text, scripted = self.drive("2", "/b", "/b", creates="new1")
        first_project = text.index(PROJECT_SCREEN)
        run_screen = text.index(RUN_SCREEN.format(run="new1"))
        self.assertLess(first_project, run_screen)
        self.assertEqual(text.count(PROJECT_SCREEN), 2)        # before the setup, and after /b from the run screen
        self.assertEqual(text[first_project:run_screen].count(PROJECT_SCREEN), 1)   # none between setup and run screen
        self.assertEqual(scripted.remaining, [])

    def test_b_from_the_run_screen_returns_to_the_project_screen_listing_the_run(self):
        text, _ = self.drive("2", "/b", "/b", creates="new1")
        self.assertRegex(text.rsplit(PROJECT_SCREEN, 1)[1], r"new1 +NOT BUILT")

    def test_a_cancelled_chain_returns_to_the_project_screen(self):
        text, _ = self.drive("2", "/b", creates=None)
        self.assertNotIn("mesh state:", text)
        self.assertEqual(text.count(PROJECT_SCREEN), 2)
        self.assertNotIn("new1", text)

    def test_copy_a_run_opens_the_copy_screen(self):
        # 4 = copy (the only run is the source), name, changes, create; r1 has no mesh, so the copy
        # flow itself offers the mesh screen (as before) - /b leaves it; then the new run's screen
        text, scripted = self.drive("4", "r1_copy", "", "", "/b", "/b", "/b")
        self.assertIn("Created 'r1_copy'", text)
        after_created = text.split("Created 'r1_copy'", 1)[1]
        self.assertIn("Edit setup", after_created)
        self.assertLess(after_created.index("What would you like to do?"), after_created.rindex(PROJECT_SCREEN))
        self.assertEqual(after_created.count(PROJECT_SCREEN), 1)   # only after /b from the run screen
        self.assertEqual(scripted.remaining, [])


if __name__ == "__main__":
    unittest.main()
