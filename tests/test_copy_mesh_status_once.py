"""Copy a run with a source that has no mesh: the mesh-state line is printed once (by the run screen).

The in-flow mesh screen skips its header status line (mesh_menu_run(show_status=False)); every other
caller keeps it.

Run with:
    python -m unittest tests.test_copy_mesh_status_once -v
"""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import cli
from core import prompts
from meshing import mesh_run_state
from tests import _project_builder as builder
from tests._scripted import ScriptedInput

LINE = "beam / my_copy  -  mesh state: NOT BUILT"


class CopyStatusOnceTests(unittest.TestCase):
    def run_copy(self, answers):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        builder.make_project(Path(tmp.name), "beam", previous_run="r1")
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", Path(tmp.name)), \
                mock.patch.object(prompts, "stdin_is_terminal", lambda: False), \
                mock.patch("builtins.input", ScriptedInput(*answers)), redirect_stdout(out):
            try:
                cli.project_menu("beam")
            except (SystemExit, EOFError):
                pass
        return out.getvalue()

    def test_cancelling_the_in_flow_mesh_screen_prints_the_status_once(self):
        # Copy a run (4: single-run project skips the source picker), name, Enter (edit), Enter (create),
        # /b out of the mesh screen -> the run screen -> /b -> project screen -> /q
        text = self.run_copy(["4", "my_copy", "", "", "/b", "/b", "/q"])
        self.assertEqual(text.count(LINE), 1, text)

    def test_the_mesh_screen_keeps_its_header_for_every_other_caller(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        builder.make_project(Path(tmp.name), "beam", previous_run="r1")
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", Path(tmp.name)), \
                mock.patch("builtins.input", ScriptedInput("/b")), redirect_stdout(out):
            cli.mesh_menu_run("beam", "r1", mesh_run_state)
        self.assertIn("beam / r1  -  mesh state: NOT BUILT", out.getvalue())


if __name__ == "__main__":
    unittest.main()
