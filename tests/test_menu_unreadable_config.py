"""
Menu behaviour when project_config.py cannot be read.

Commit 9900459 made the stale-mesh check read CURVATURE_ELEMENTS from
project_config.py and raise PipelineError when it is unreadable. The two menu
callers of check_mesh_current (the run picker and the Mesh (Create/Edit) status
line) did not catch it, so a broken file ended the session with a traceback.
These tests drive those two code paths with a deliberately broken file and
check that the message is shown, the run is never reported current, and the
menu keeps running; and that run.py's own refusal and other error types are
not affected.

Run with:
    python -m unittest tests.test_menu_unreadable_config -v
"""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import cli
import run as run_module
from core import run_layout
from core.logging_setup import PipelineError
from meshing import mesh_run_state, mesh_state
from tests.test_stale_mesh import _SyntheticProject

BROKEN = "CURVATURE_ELEMENTS = (\n"


def _two_run_project(root: Path) -> _SyntheticProject:
    """A built project with two meshed runs, run1 and run2."""
    proj = _SyntheticProject(root)
    proj.build()
    proj.copy_run_to("run2")
    return proj


class _MenuTestBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.proj = _two_run_project(Path(self._tmp.name))
        patcher = mock.patch.object(cli, "PROJECTS_DIR", self.proj.root)
        patcher.start()
        self.addCleanup(patcher.stop)


class StatusLineTests(_MenuTestBase):
    def _status(self):
        out = io.StringIO()
        with redirect_stdout(out), mock.patch.object(cli, "choose", return_value=None):
            cli.mesh_menu_run("proj", "run1", mesh_run_state)
        return out.getvalue()

    def test_unreadable_project_config_is_reported_and_the_menu_returns(self):
        self.proj.project_config_path.write_text(BROKEN)
        text = self._status()
        self.assertIn("CANNOT CHECK (", text)
        self.assertIn("project_config.py", text)
        self.assertIn("CURVATURE_ELEMENTS", text)
        self.assertNotIn("Traceback", text)
        self.assertNotIn("the mesh is current", text)

    def test_missing_project_config_is_reported_too(self):
        self.proj.project_config_path.unlink()
        text = self._status()
        self.assertIn("CANNOT CHECK (", text)
        self.assertIn("project_config.py", text)

    def test_readable_config_prints_no_new_text(self):
        text = self._status()
        self.assertNotIn("CANNOT CHECK", text)
        self.assertNotIn("OUT OF DATE", text)

    def test_stale_mesh_still_reports_out_of_date(self):
        self.proj.write_project_config(30)
        text = self._status()
        self.assertIn("OUT OF DATE (curvature refinement changed from 12", text)
        self.assertNotIn("CANNOT CHECK", text)

    def test_corrupt_run_config_is_not_swallowed(self):
        run_layout.config_file(self.proj.run_dir).write_text("MATERIAL = (\n")
        with redirect_stdout(io.StringIO()), mock.patch.object(cli, "choose", return_value=None):
            with self.assertRaises(SyntaxError):
                cli.mesh_menu_run("proj", "run1", mesh_run_state)

    def test_other_error_types_are_not_swallowed(self):
        with redirect_stdout(io.StringIO()), mock.patch.object(cli, "choose", return_value=None), \
             mock.patch.object(mesh_state, "check_mesh_current", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                cli.mesh_menu_run("proj", "run1", mesh_run_state)


class RunPickerTests(_MenuTestBase):
    """The project screen's run lines (they replaced the "Run an analysis" picker: each run
    carries its whole mesh status, the reason of a CANNOT CHECK included)."""

    def _screen(self):
        """Draw the project screen once and capture its run lines; answered 'back'."""
        seen = []

        def fake_choose(prompt, options, **kwargs):
            seen.append((prompt, list(options)))
            return None

        out = io.StringIO()
        with redirect_stdout(out), mock.patch.object(cli, "choose", side_effect=fake_choose), \
             mock.patch.object(cli, "execute") as execute:
            cli.project_menu("proj")
        runs = [(key, label) for key, label in seen[0][1] if key.startswith("run:")]
        return seen[0][0], runs, out.getvalue(), execute

    def test_unreadable_project_config_labels_every_run_and_nothing_crashes(self):
        self.proj.project_config_path.write_text(BROKEN)
        prompt, labels, text, execute = self._screen()
        self.assertIn("which run?", prompt)
        self.assertEqual([key for key, _ in labels], ["run:run1", "run:run2"])
        for _, label in labels:
            self.assertIn("CANNOT CHECK", label)
            self.assertNotIn("OUT OF DATE", label)
            self.assertIn("Could not read CURVATURE_ELEMENTS", label)
            self.assertIn("project_config.py", label)
        self.assertNotIn("Traceback", text)
        execute.assert_not_called()

    def test_readable_config_screen_is_unchanged(self):
        prompt, labels, text, execute = self._screen()
        self.assertNotIn("CANNOT CHECK", text)
        self.assertNotIn("OUT OF DATE", "".join(label for _, label in labels))

    def test_stale_run_keeps_its_out_of_date_label(self):
        self.proj.write_project_config(30)
        prompt, labels, text, execute = self._screen()
        for _, label in labels:
            self.assertIn("OUT OF DATE", label)
            self.assertNotIn("CANNOT CHECK", label)


class RunPyIsUnchangedTests(_MenuTestBase):
    def test_run_py_still_raises_a_pipeline_error_naming_the_file(self):
        self.proj.project_config_path.write_text(BROKEN)
        with self.assertRaises(PipelineError) as ctx, redirect_stdout(io.StringIO()):
            run_module.run(project_dir=self.proj.project_dir, run_name="run1",
                           export_vtu=False, quiet=True)
        self.assertIn("CURVATURE_ELEMENTS", str(ctx.exception))
        self.assertIn("project_config.py", str(ctx.exception))
        self.assertFalse(run_layout.parsed_results_file(run_layout.results_dir(self.proj.run_dir)).exists())


if __name__ == "__main__":
    unittest.main()
