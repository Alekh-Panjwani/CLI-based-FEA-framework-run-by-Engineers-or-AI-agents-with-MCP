"""
What the Gmsh mesh viewer prints: only the close line, none of the removed text, and
none of the graphics layer's FALLBACK lines - while a real error line is still shown.

Run with:
    python -m unittest tests.test_mesh_viewer_console -v
"""

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import gmsh

from viewing import gmsh_viewer, native_gmsh

NOISE = ("FALLBACK (log once): Fallback to SW vertex processing because of a missing feature",
         "FALLBACK (log once): Fallback to SW vertex setup because of a missing feature")
REAL_ERROR = "Error   : Something real went wrong in Gmsh"
CLOSE_LINE = "Close the Gmsh window to return to the terminal."
REMOVED = ("MESH:", "Toggle groups individually", "Tools > Visibility", "FIXED_END", "BODY",
           "FALLBACK", "Fallback to SW")


def _mesh_with_groups(path: Path) -> None:
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("console_test")
        gmsh.model.occ.addBox(0, 0, 0, 10, 2, 2)
        gmsh.model.occ.synchronize()
        gmsh.model.addPhysicalGroup(3, [1], name="BODY")
        gmsh.model.addPhysicalGroup(2, [1], name="FIXED_END")
        gmsh.option.setNumber("Mesh.MeshSizeMax", 3.0)
        gmsh.model.mesh.generate(3)
        gmsh.model.mesh.setOrder(2)
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


class _FakeProcess:
    """Stands in for the native Gmsh process: prints noise and one real error, then exits."""
    def __init__(self, *args, **kwargs):
        self.stdout = io.StringIO("\n".join(NOISE[:1] + ("a normal stdout line",)) + "\n")
        self.stderr = io.StringIO("\n".join(NOISE + (REAL_ERROR,)) + "\n")

    def wait(self, timeout=None):
        return 0

    def poll(self):
        return 0


class MeshViewerConsoleTests(unittest.TestCase):
    def test_native_path_prints_the_close_line_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            mesh = Path(tmp) / "mesh.msh"
            _mesh_with_groups(mesh)
            out, err = io.StringIO(), io.StringIO()
            with mock.patch.dict(os.environ, {"FEA_NO_GUI": ""}), \
                    mock.patch.object(native_gmsh, "find_native_gmsh", return_value=Path("/fake/Gmsh.app/Contents/MacOS/gmsh")), \
                    mock.patch.object(native_gmsh.subprocess, "Popen", _FakeProcess), \
                    mock.patch.object(native_gmsh.subprocess, "run"), \
                    mock.patch.object(native_gmsh.time if hasattr(native_gmsh, "time") else __import__("time"), "sleep"), \
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                gmsh_viewer.view_mesh(mesh)
        shown = out.getvalue() + err.getvalue()
        self.assertIn(CLOSE_LINE, out.getvalue())
        for text in REMOVED:
            self.assertNotIn(text, shown)
        self.assertIn(REAL_ERROR, err.getvalue(), "a real Gmsh error must still reach the terminal")
        self.assertIn("a normal stdout line", out.getvalue())

    def test_only_the_fallback_lines_are_noise(self):
        for line in NOISE:
            self.assertTrue(native_gmsh.is_graphics_noise(line))
            self.assertTrue(native_gmsh.is_graphics_noise(line.encode()))
        for line in (REAL_ERROR, "Error: Fallback to SW failed", "Warning : FALLBACK is mentioned here", ""):
            self.assertFalse(native_gmsh.is_graphics_noise(line))

    def test_in_process_filter_hides_noise_and_keeps_real_output(self):
        code = (
            "import os, sys\n"
            "sys.path.insert(0, %r)\n"
            "from viewing import native_gmsh\n"
            "with native_gmsh.hide_graphics_noise():\n"
            "    os.write(2, %r)\n"
            "    os.write(2, %r)\n"
            "    os.write(1, b'plain stdout\\n')\n"
            "print('after')\n"
        ) % (str(Path(__file__).resolve().parent.parent),
             (NOISE[0] + "\n").encode() + (REAL_ERROR + "\n").encode(), (NOISE[1] + "\n").encode())
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertNotIn("FALLBACK", done.stdout + done.stderr)
        self.assertIn(REAL_ERROR, done.stderr)
        self.assertIn("plain stdout", done.stdout)
        self.assertIn("after", done.stdout)


if __name__ == "__main__":
    unittest.main()
