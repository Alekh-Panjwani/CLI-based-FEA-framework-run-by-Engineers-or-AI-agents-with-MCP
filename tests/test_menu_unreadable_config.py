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
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import cli
import run as run_module
from core.logging_setup import PipelineError
from meshing import mesh_run_state, mesh_state
from tests.test_stale_mesh import _SyntheticProject

BROKEN = "CURVATURE_ELEMENTS = (\n"


def _two_run_project(root: Path) -> _SyntheticProject:
    """A built project with two meshed runs, run1 and run2."""
    proj = _SyntheticProject(root)
    proj.build()
    src = proj.run_dir
    dst = proj.project_dir / "runs" / "run2"
    dst.mkdir(parents=True)
    for name in ("run_config.py", "mesh.msh", "mesh.mesh_inputs.json", "mesh_state.json"):
        shutil.copy2(src / name, dst / name)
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
        self.assertIn("CANNOT CHECK THE MESH", text)
        self.assertIn("project_config.py", text)
        self.assertIn("CURVATURE_ELEMENTS", text)
        self.assertNotIn("Traceback", text)
        self.assertNotIn("the mesh is current", text)

    def test_missing_project_config_is_reported_too(self):
        self.proj.project_config_path.unlink()
        text = self._status()
        self.assertIn("CANNOT CHECK THE MESH", text)
        self.assertIn("project_config.py", text)

    def test_readable_config_prints_no_new_text(self):
        text = self._status()
        self.assertNotIn("CANNOT CHECK", text)
        self.assertNotIn("OUT OF DATE", text)

    def test_stale_mesh_still_reports_out_of_date(self):
        self.proj.write_project_config(30)
        text = self._status()
        self.assertIn("OUT OF DATE: curvature refinement changed from 12", text)
        self.assertNotIn("CANNOT CHECK", text)

    def test_corrupt_run_config_is_not_swallowed(self):
        (self.proj.run_dir / "run_config.py").write_text("MATERIAL = (\n")
        with redirect_stdout(io.StringIO()), mock.patch.object(cli, "choose", return_value=None):
            with self.assertRaises(SyntaxError):
                cli.mesh_menu_run("proj", "run1", mesh_run_state)

    def test_other_error_types_are_not_swallowed(self):
        with redirect_stdout(io.StringIO()), mock.patch.object(cli, "choose", return_value=None), \
             mock.patch.object(mesh_state, "check_mesh_current", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                cli.mesh_menu_run("proj", "run1", mesh_run_state)


class RunPickerTests(_MenuTestBase):
    def _pick(self):
        """Run 'Run an analysis' and capture the picker's labels. The picker
        is answered 'back', then the project menu is answered 'back'."""
        seen = []

        def fake_choose(prompt, options):
            seen.append((prompt, list(options)))
            if len(seen) == 1:
                return "run"
            return None

        out = io.StringIO()
        with redirect_stdout(out), mock.patch.object(cli, "choose", side_effect=fake_choose), \
             mock.patch.object(cli, "execute") as execute:
            cli.project_menu("proj")
        return seen, out.getvalue(), execute

    def test_unreadable_project_config_labels_every_run_and_nothing_crashes(self):
        self.proj.project_config_path.write_text(BROKEN)
        seen, text, execute = self._pick()
        picker_prompt, labels = seen[1]
        self.assertIn("Which run of proj?", picker_prompt)
        self.assertEqual([key for key, _ in labels], ["run1", "run2"])
        for _, label in labels:
            self.assertIn("CANNOT CHECK", label)
            self.assertNotIn("OUT OF DATE", label)
        self.assertEqual(text.count("Could not read CURVATURE_ELEMENTS"), 1)
        self.assertIn("project_config.py", text)
        self.assertNotIn("Traceback", text)
        execute.assert_not_called()

    def test_readable_config_picker_is_unchanged(self):
        seen, text, execute = self._pick()
        self.assertNotIn("CANNOT CHECK", text)
        # no stale run: the plain picker is used, not the labelled one
        self.assertNotIn("(OUT OF DATE)", "".join(label for _, label in seen[1][1]))

    def test_stale_run_keeps_its_out_of_date_label(self):
        self.proj.write_project_config(30)
        seen, text, execute = self._pick()
        for _, label in seen[1][1]:
            self.assertIn("(OUT OF DATE)", label)
            self.assertNotIn("CANNOT CHECK", label)


class RunPyIsUnchangedTests(_MenuTestBase):
    def test_run_py_still_raises_a_pipeline_error_naming_the_file(self):
        self.proj.project_config_path.write_text(BROKEN)
        with self.assertRaises(PipelineError) as ctx, redirect_stdout(io.StringIO()):
            run_module.run(project_dir=self.proj.project_dir, run_name="run1",
                           export_vtu=False, quiet=True)
        self.assertIn("CURVATURE_ELEMENTS", str(ctx.exception))
        self.assertIn("project_config.py", str(ctx.exception))
        self.assertFalse((self.proj.run_dir / "results" / "parsed_results.npz").exists())


if __name__ == "__main__":
    unittest.main()
