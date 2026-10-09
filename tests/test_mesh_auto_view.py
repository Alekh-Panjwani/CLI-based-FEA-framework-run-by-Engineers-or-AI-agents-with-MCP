"""The mesh viewer opens by itself after an interactive mesh build.

After a successful build from "Mesh (Create/Edit)" (tet or hex, first build or "Edit and
regenerate") at a terminal, the menu prints "Mesh built: ...", opens the
mesh viewer (the function "View the mesh" uses) once, and when its window is closed returns to the
run screen, which prints the mesh status once - no "Edit and regenerate" screen in between. A failed or cancelled build opens
nothing. A viewer that cannot be opened costs one line. Without a terminal no viewer is launched
and the old flow runs (the status screen comes back). "fea mesh" never opens a viewer.

The build is stubbed (it writes the files a build leaves) and the viewer is a recorder: no Gmsh
window is ever opened.

Run with:
    python -m unittest tests.test_mesh_auto_view -v
"""

import contextlib
import io
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cli
from core import prompts, run_layout
from core.logging_setup import PipelineError
from tests import _project_builder as builder
from tests._scripted import typed

STATE = ('{"state_version": 1, "built": true, "mesher_type": "%s", '
         '"element_size": 10.0, "stats": {}}')
BUILT_LINE = "proj / r1  -  mesh state: BUILT (tet, 10 mm)"


class Viewer:
    """Stands in for viewing.gmsh_viewer.view_mesh."""

    def __init__(self, fail=None):
        self.calls = []
        self.fail = fail

    def __call__(self, mesh_path, show_quality=False):
        self.calls.append(Path(mesh_path))
        if self.fail is not None:
            raise self.fail


class _Menu(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.project = builder.make_project(self.root, "proj", previous_run="r1")
        self.run_dir = run_layout.run_root(self.project, "r1")
        self.built = []

    def leave_mesh_files(self, mesher="tet"):
        run_layout.ensure_parent(run_layout.mesh_file(self.run_dir)).write_text("mesh")
        run_layout.ensure_parent(run_layout.mesh_state_file(self.run_dir)).write_text(STATE % mesher, encoding="utf-8")

    def build_stub(self, fail=None):
        def build(project_dir, run, mesher, size):
            self.built.append((run, mesher, size))
            if fail is not None:
                raise fail
            self.leave_mesh_files(mesher)
            return {"nodes": 1, "tet10_elements": 1, "mesher_type": mesher,
                    "element_size": size}
        return build

    def drive(self, *answers, terminal=True, viewer=None, build=None, extra=()):
        """The run screen of r1 with typed answers. Returns (printed text, viewer recorder,
        scripted input)."""
        viewer = viewer if viewer is not None else Viewer()
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(cli, "PROJECTS_DIR", self.root))
            stack.enter_context(mock.patch("viewing.gmsh_viewer.view_mesh", viewer))
            stack.enter_context(mock.patch("tools.mesh_menu.build_run_mesh",
                                           build if build is not None else self.build_stub()))
            stack.enter_context(mock.patch("meshing.mesh_state.check_mesh_current",
                                           lambda *a: (True, "the mesh is current")))
            stack.enter_context(mock.patch.object(prompts, "stdin_is_terminal",
                                                  lambda: terminal))
            for patcher in extra:
                stack.enter_context(patcher)
            scripted, out = stack.enter_context(typed(*answers))
            cli.run_menu("proj", "r1")
        return out.getvalue(), viewer, scripted

    @staticmethod
    def after(text, marker):
        return text[text.index(marker):]


class TetBuildTests(_Menu):
    # run screen: 1 Edit setup, 2 Mesh (Create/Edit); mesh screen: 1 Build the mesh; mesher type
    # Enter = tet; element size 10; then the run screen again, "/b" leaves it.
    ANSWERS = ("2", "1", "", "10", "/b")

    def test_the_viewer_opens_once_and_the_run_screen_is_next(self):
        text, viewer, scripted = self.drive(*self.ANSWERS)
        self.assertEqual(scripted.remaining, [])
        self.assertEqual(self.built, [("r1", "tet", 10.0)])
        self.assertEqual(viewer.calls, [run_layout.mesh_file(self.run_dir)])
        after = self.after(text, "Mesh built:")
        self.assertIn(BUILT_LINE, after)                  # the mesh status line, as today
        self.assertNotIn("Edit and regenerate", text)
        self.assertNotIn("Build the mesh\n", self.after(text, "Mesh built:"))
        # the next screen after the build is the run screen: its heading and entries follow
        run_screen = after.index("What would you like to do?")
        self.assertIn("SETUP", after[run_screen:])
        self.assertIn("1. Edit setup", after[run_screen:])
        self.assertIn("3. View the mesh", after[run_screen:])        # the mesh now exists

    def test_the_order_is_built_line_viewer_status_line_once(self):
        class Marking(Viewer):
            def __call__(self, mesh_path, show_quality=False):
                print("[VIEWER OPENED]")
                return super().__call__(mesh_path, show_quality)

        text, viewer, _ = self.drive(*self.ANSWERS, viewer=Marking())
        built_at = text.index("Mesh built:")
        viewer_at = text.index("[VIEWER OPENED]", built_at)
        status_at = text.index(BUILT_LINE, viewer_at)
        self.assertLess(built_at, viewer_at)
        self.assertLess(viewer_at, status_at)
        # the status line is printed once after the build: not before the viewer, once after it
        self.assertEqual(text[built_at:].count(BUILT_LINE), 1)
        self.assertNotIn(BUILT_LINE, text[built_at:viewer_at])
        self.assertEqual(text.count("[VIEWER OPENED]"), 1)

    def test_edit_and_regenerate_opens_it_too(self):
        self.leave_mesh_files()
        # mesh screen: 1 Edit and regenerate
        text, viewer, scripted = self.drive("2", "1", "", "10", "/b")
        self.assertEqual(scripted.remaining, [])
        self.assertEqual(len(viewer.calls), 1)
        self.assertEqual(text.count("Edit and regenerate"), 1)     # only the screen shown on entry
        self.assertNotIn("Edit and regenerate", self.after(text, "Mesh built:"))

    def test_it_is_the_function_the_view_the_mesh_entry_uses(self):
        text, viewer, _ = self.drive(*self.ANSWERS)
        entry = Viewer()
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(cli, "PROJECTS_DIR", self.root))
            stack.enter_context(mock.patch("viewing.gmsh_viewer.view_mesh", entry))
            stack.enter_context(typed())
            cli.view_run_mesh("proj", "r1")
        self.assertEqual(entry.calls, viewer.calls)

    def test_a_failed_build_opens_nothing_and_the_old_screen_comes_back(self):
        text, viewer, scripted = self.drive(
            "2", "1", "", "10", "/b", "/b", build=self.build_stub(fail=PipelineError("Boom.")))
        self.assertEqual(viewer.calls, [])
        self.assertEqual(scripted.remaining, [])
        self.assertIn("Boom.", text)
        self.assertEqual(text.count("Build the mesh"), 2)     # offered again after the failure

    def test_a_cancelled_build_opens_nothing(self):
        # mesher type: /b -> the mesh screen; /b -> the run screen; /b -> out
        text, viewer, scripted = self.drive("2", "1", "/b", "/b", "/b")
        self.assertEqual(viewer.calls, [])
        self.assertEqual(self.built, [])
        self.assertEqual(scripted.remaining, [])

    def test_a_viewer_that_cannot_be_opened_costs_one_line_and_the_run_screen_follows(self):
        viewer = Viewer(fail=PipelineError("No display is available.\nUse another route."))
        text, viewer, scripted = self.drive(*self.ANSWERS, viewer=viewer)
        self.assertEqual(len(viewer.calls), 1)
        self.assertEqual(
            text.count("The mesh was built, but the viewer could not be opened: "
                       "No display is available."), 1)
        self.assertNotIn("Use another route.", text)
        self.assertEqual(scripted.remaining, [])
        self.assertNotIn("Edit and regenerate", text)
        self.assertIn("1. Edit setup", self.after(text, "The mesh was built, but"))

    def test_without_a_terminal_no_viewer_opens_and_the_status_screen_comes_back(self):
        # build, then the status screen ("Edit and regenerate"), "/b" out of it, "/b" out of the run screen
        text, viewer, scripted = self.drive(*self.ANSWERS, "/b", terminal=False)
        self.assertEqual(viewer.calls, [])
        self.assertEqual(scripted.remaining, [])
        self.assertEqual(text.count("Edit and regenerate"), 1)
        self.assertIn("Edit and regenerate", self.after(text, "Mesh built:"))

    def test_opening_the_mesh_entry_on_a_built_run_shows_the_status_screen_and_opens_nothing(self):
        self.leave_mesh_files()
        text, viewer, scripted = self.drive("2", "/b", "/b")
        self.assertEqual(viewer.calls, [])
        self.assertEqual(scripted.remaining, [])
        self.assertIn("Edit and regenerate (change type/size)", text)
        self.assertIn(BUILT_LINE, text)


class HexBuildTests(_Menu):
    """The real hex flow (cross-section checks, tagging and the sweep stubbed) up to the build."""

    def hex_stubs(self):
        verdict = SimpleNamespace(status="SWEEPABLE", cap_faces=[1, 2], axis=[1, 0, 0], reason="")
        rect = SimpleNamespace(side_a_tags=[1], side_a_length=20.0, side_b_length=20.0)
        self.hex_built = []

        def build_hex(*args):
            self.hex_built.append(args)
            self.leave_mesh_files("hex")
            return {"nodes": 1, "hex20_elements": 1, "divisions_axial": 10,
                    "divisions_cross_a": 4, "divisions_cross_b": 4}

        return [
            mock.patch("tools.sweep_classifier.classify_sweepability", lambda p: verdict),
            mock.patch("meshing.gmsh_import.import_step", lambda p: None),
            mock.patch("meshing.gmsh_import.finalize_gmsh", lambda: None),
            mock.patch("meshing.rectangular_cross_section.detect_rectangle", lambda f: rect),
            mock.patch("meshing.rectangular_cross_section.axial_length_of", lambda f: 400.0),
            mock.patch("meshing.hex_edge_tagging.tag_cross_sections", lambda *a: (1, 2)),
            mock.patch("tools.mesh_menu.build_run_hex_mesh", build_hex),
            mock.patch("time.sleep", lambda s: None),
        ]

    # run screen "2" Mesh; "1" build; mesher type "2" hex; input mode "2" divisions; 10, 4, 4
    ANSWERS = ("2", "1", "2", "2", "10", "4", "4", "/b")

    def test_the_viewer_opens_once_and_the_run_screen_is_next(self):
        text, viewer, scripted = self.drive(*self.ANSWERS, extra=self.hex_stubs())
        self.assertEqual(scripted.remaining, [])
        self.assertEqual(len(self.hex_built), 1)
        self.assertEqual(viewer.calls, [run_layout.mesh_file(self.run_dir)])     # once, not twice
        self.assertIn("Hex mesh built:", text)
        self.assertNotIn("Edit and regenerate", text)
        after = self.after(text, "Hex mesh built:")
        self.assertIn("proj / r1  -  mesh state: BUILT (hex)", after)
        self.assertIn("1. Edit setup", after)

    def test_without_a_terminal_the_hex_flow_opens_no_viewer_either(self):
        text, viewer, scripted = self.drive(*self.ANSWERS, "/b", terminal=False,
                                            extra=self.hex_stubs())
        self.assertEqual(viewer.calls, [])
        self.assertEqual(scripted.remaining, [])
        self.assertIn("Edit and regenerate", self.after(text, "Hex mesh built:"))

    def test_a_failed_hex_build_opens_nothing(self):
        def broken(*args):
            raise PipelineError("The sweep failed.")
        stubs = self.hex_stubs()[:-2] + [
            mock.patch("tools.mesh_menu.build_run_hex_mesh", broken),
            mock.patch("time.sleep", lambda s: None)]
        text, viewer, scripted = self.drive("2", "1", "2", "2", "10", "4", "4", "/b", "/b",
                                            extra=stubs)
        self.assertEqual(viewer.calls, [])
        self.assertIn("The sweep failed.", text)
        self.assertNotIn("Hex mesh built:", text)

    def test_a_viewer_that_cannot_be_opened_costs_one_line(self):
        viewer = Viewer(fail=PipelineError("No display."))
        text, viewer, _ = self.drive(*self.ANSWERS, viewer=viewer, extra=self.hex_stubs())
        self.assertEqual(text.count("The mesh was built, but the viewer could not be opened:"), 1)


class CommandLineTests(_Menu):
    def test_fea_mesh_never_opens_a_viewer(self):
        from tools import mesh_cli
        viewer = Viewer()
        launches = []
        with ExitStack() as stack:
            stack.enter_context(mock.patch("viewing.gmsh_viewer.view_mesh", viewer))
            stack.enter_context(mock.patch("viewing.native_gmsh.launch",
                                           lambda *a: launches.append(a)))
            stack.enter_context(mock.patch.object(prompts, "stdin_is_terminal", lambda: True))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            code = mesh_cli.main([str(self.project), "r1", "--size", "10"])
        self.assertEqual(code, 0)
        self.assertTrue(run_layout.mesh_file(self.run_dir).is_file())
        self.assertEqual(viewer.calls, [])
        self.assertEqual(launches, [])


if __name__ == "__main__":
    unittest.main()
