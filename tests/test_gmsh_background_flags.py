"""
launch_background starts the native Gmsh window; on Windows only it passes
creationflags=CREATE_NEW_PROCESS_GROUP (0x200, written as a literal: the
subprocess constant does not exist on macOS or Linux). Elsewhere the Popen call
has no creationflags argument at all (a nonzero value raises ValueError on POSIX).
Popen, the platform and the sleep are mocked; nothing is started. These are
sandbox exercises of the branch (W-047), not Windows evidence.

Run with:
    python -m unittest tests.test_gmsh_background_flags -v
"""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

from viewing import native_gmsh


class LaunchBackgroundFlagTests(unittest.TestCase):
    def _launch(self, platform):
        popen = mock.Mock(return_value=mock.Mock())
        with mock.patch.dict(os.environ, {"FEA_NO_GUI": ""}), \
                mock.patch.object(sys, "platform", platform), \
                mock.patch.object(subprocess, "Popen", popen), \
                mock.patch.object(subprocess, "run"), \
                mock.patch("time.sleep"):
            result = native_gmsh.launch_background(Path("/opt/gmsh"), Path("model.geo"))
        return popen, result

    def test_windows_passes_new_process_group(self):
        popen, result = self._launch("win32")
        self.assertEqual(popen.call_args.kwargs["creationflags"], 0x00000200)
        self.assertIs(result, popen.return_value)

    def test_linux_has_no_creationflags(self):
        popen, _ = self._launch("linux")
        self.assertNotIn("creationflags", popen.call_args.kwargs)
        self.assertEqual(popen.call_args.kwargs["stdout"], subprocess.DEVNULL)

    def test_macos_has_no_creationflags(self):
        popen, _ = self._launch("darwin")
        self.assertNotIn("creationflags", popen.call_args.kwargs)
        self.assertEqual(popen.call_args.args[0], ["/opt/gmsh", "model.geo"])


if __name__ == "__main__":
    unittest.main()
