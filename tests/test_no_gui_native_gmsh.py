"""
FEA_NO_GUI is honoured by every Gmsh launch path (G2.36.2.a). With it set and non-empty no
subprocess.Popen and no in-process gmsh.fltk.run() is ever called; unset or empty, launch and
launch_background behave as before. Popen, fltk.run and sleep are mocked: no window is opened.

Run with:
    python -m unittest tests.test_no_gui_native_gmsh -v
"""

import contextlib
import io
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cli
from core.logging_setup import PipelineError
from meshing import hex_edge_tagging
from tagging import interactive
from viewing import gmsh_viewer, native_gmsh

FAKE_EXE = Path("/fake/Gmsh.app/Contents/MacOS/gmsh")


class _Proc:
    stdout = None
    stderr = None
    returncode = 0

    def __init__(self, *a, **k):
        self.stdout = io.StringIO("")
        self.stderr = io.StringIO("")

    def wait(self, *a, **k):
        return 0

    def poll(self):
        return 0


class _Base(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ, {"FEA_NO_GUI": "1"})
        env.start()
        self.addCleanup(env.stop)
        self.popen = mock.Mock(side_effect=_Proc)
        self.fltk = mock.Mock()
        for p in (
            mock.patch.object(subprocess, "Popen", self.popen),
            mock.patch.object(subprocess, "run"),
            mock.patch("time.sleep"),
            mock.patch.object(gmsh_viewer._gmsh.fltk, "run", self.fltk),
        ):
            p.start()
            self.addCleanup(p.stop)

    def run_captured(self, fn, *a, **k):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            result = fn(*a, **k)
        return result, out.getvalue()


class SkipTests(_Base):
    def assertOneFlagLine(self, text):
        lines = [x for x in text.splitlines() if x.strip()]
        self.assertEqual(len(lines), 1, text)
        self.assertIn("FEA_NO_GUI", lines[0])
        self.assertNotIn("Opened alongside", text)
        self.assertNotIn(native_gmsh.INSTALL_HINT.strip().splitlines()[0], text)

    def test_launch_skips(self):
        result, out = self.run_captured(native_gmsh.launch, FAKE_EXE, Path("m.geo"))
        self.assertEqual(result, native_gmsh.LAUNCH_SKIPPED)
        self.assertNotEqual(result, 0)
        self.popen.assert_not_called()
        self.assertOneFlagLine(out)

    def test_launch_background_skips(self):
        result, out = self.run_captured(native_gmsh.launch_background, FAKE_EXE, Path("m.geo"))
        self.assertIsNone(result)
        self.popen.assert_not_called()
        self.assertOneFlagLine(out)

    def test_view_mesh_native_found_and_none(self):
        for native in (FAKE_EXE, None):
            with self.subTest(native=native), \
                    mock.patch.object(native_gmsh, "find_native_gmsh", return_value=native):
                _, out = self.run_captured(gmsh_viewer.view_mesh, Path("nope.msh"))
                self.assertOneFlagLine(out)
        self.popen.assert_not_called()
        self.fltk.assert_not_called()

    def test_view_geometry_all_modes(self):
        for native in (FAKE_EXE, None):
            for background in (False, True):
                with self.subTest(native=native, background=background), \
                        mock.patch.object(native_gmsh, "find_native_gmsh", return_value=native):
                    result, out = self.run_captured(
                        gmsh_viewer.view_geometry, Path("nope.step"), background=background)
                    self.assertIsNone(result)
                    self.assertOneFlagLine(out)
        self.popen.assert_not_called()
        self.fltk.assert_not_called()

    def test_open_built_mesh_tet_and_hex(self):
        with tempfile.TemporaryDirectory() as tmp:
            mesh = Path(tmp) / "mesh.msh"
            mesh.write_text("")
            for settle in (False, True):  # tet, hex
                with self.subTest(settle=settle), \
                        mock.patch.object(native_gmsh, "find_native_gmsh", return_value=FAKE_EXE), \
                        mock.patch.object(cli.run_layout, "mesh_file", return_value=mesh), \
                        mock.patch.object(cli, "run_dir_of", return_value=Path(tmp)):
                    _, out = self.run_captured(cli._open_built_mesh, "p", "r", None, settle=settle)
                    self.assertIn("FEA_NO_GUI", out)
                    self.assertNotIn("could not be opened", out)
        self.popen.assert_not_called()
        self.fltk.assert_not_called()


class TaggingTests(_Base):
    def test_hex_edge_tagging_raises_distinct_error(self):
        for native in (FAKE_EXE, None):
            with self.subTest(native=native), \
                    mock.patch.object(native_gmsh, "find_native_gmsh", return_value=native), \
                    self.assertRaises(PipelineError) as cm:
                hex_edge_tagging.tag_cross_sections(Path("."), Path("x.step"), [], [0.0, 0.0, 1.0])
            text = str(cm.exception)
            self.assertIn("FEA_NO_GUI", text)
            for bad in ("Missing CROSS", "No physical groups", "was not found"):
                self.assertNotIn(bad, text)
        self.popen.assert_not_called()

    def test_interactive_tagging_raises_distinct_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            geometry = Path(tmp) / "geometry"
            geometry.mkdir()
            (geometry / "a.step").write_text("")
            for native in (FAKE_EXE, None):
                with self.subTest(native=native), \
                        mock.patch.object(interactive.run_record, "refuse_tag_edit_if_results"), \
                        mock.patch.object(native_gmsh, "find_native_gmsh", return_value=native), \
                        self.assertRaises(PipelineError) as cm:
                    interactive.tag_interactively(Path(tmp), Path(tmp) / "run")
                text = str(cm.exception)
                self.assertIn("FEA_NO_GUI", text)
                for bad in ("No physical groups", "was not found"):
                    self.assertNotIn(bad, text)
        self.popen.assert_not_called()


class FlagOffTests(_Base):
    def test_unset_and_empty_flag_launch_once(self):
        for value in (None, ""):
            env = dict(os.environ)
            env.pop("FEA_NO_GUI", None)
            if value is not None:
                env["FEA_NO_GUI"] = value
            for fn in (native_gmsh.launch, native_gmsh.launch_background):
                with self.subTest(value=value, fn=fn.__name__), \
                        mock.patch.dict(os.environ, env, clear=True):
                    self.popen.reset_mock()
                    self.run_captured(fn, FAKE_EXE, Path("m.geo"))
                    self.assertEqual(self.popen.call_count, 1)

    def test_fltk_fallback_runs_when_flag_off(self):
        with mock.patch.dict(os.environ, {"FEA_NO_GUI": ""}), \
                mock.patch.object(native_gmsh, "find_native_gmsh", return_value=None), \
                mock.patch.object(gmsh_viewer, "_require_display"), \
                mock.patch.object(gmsh_viewer, "_has_hex_elements", return_value=False), \
                mock.patch.object(gmsh_viewer.geo_writer, "apply_mesh_display_options"), \
                mock.patch.object(gmsh_viewer._gmsh, "merge"), \
                tempfile.TemporaryDirectory() as tmp:
            mesh = Path(tmp) / "m.msh"
            mesh.write_text("")
            self.run_captured(gmsh_viewer.view_mesh, mesh)
        self.assertEqual(self.fltk.call_count, 1)


if __name__ == "__main__":
    unittest.main()
