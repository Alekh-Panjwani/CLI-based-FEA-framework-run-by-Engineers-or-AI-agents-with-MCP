"""After the mesh viewer ("View the mesh") closes, the run screen prints the mesh-state line once;
the viewer entry does not print a second status line before it.

Run with:
    python -m unittest tests.test_view_mesh_status_once -v
"""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import cli
from core import run_layout
from meshing import mesh_run_state as state_module
from tests import _project_builder as builder
from tests._scripted import ScriptedInput


class ViewMeshStatusOnceTests(unittest.TestCase):
    def test_the_status_is_printed_once_per_screen_when_the_viewer_closes(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        project = builder.make_project(Path(tmp.name), "beam", previous_run="r1")
        mesh_file = run_layout.mesh_file(project / "runs" / "r1")
        mesh_file.parent.mkdir(parents=True, exist_ok=True)
        mesh_file.write_text("x")
        current = state_module.MeshStatus(state_module.CURRENT, "", "tet, 5 mm")
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", Path(tmp.name)), \
                mock.patch.object(cli, "mesh_status", lambda p, r: current), \
                mock.patch("viewing.gmsh_viewer.view_mesh", lambda path: None), \
                mock.patch("builtins.input", ScriptedInput("1", "3", "/b", "/b", "/q")), \
                redirect_stdout(out):
            try:
                cli.project_menu("beam")
            except (SystemExit, EOFError):
                pass
        text = out.getvalue()
        after_viewer = text.split("View the mesh", 1)[1]
        # the run screen printed when the viewer closed: the status appears once, in its one wording
        self.assertEqual(after_viewer.count("BUILT (tet, 5 mm)"), 2, after_viewer)   # run screen + project list
        self.assertEqual(after_viewer.count("beam / r1  -  mesh state:"), 1, after_viewer)
        self.assertNotIn("beam/r1: BUILT", text)


if __name__ == "__main__":
    unittest.main()
