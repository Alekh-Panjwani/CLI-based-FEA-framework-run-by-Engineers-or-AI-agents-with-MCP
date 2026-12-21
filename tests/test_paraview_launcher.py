"""
viewing/paraview_launcher: search order, command per platform, success and failure messages.
Everything outside is mocked; nothing here starts ParaView.

Run with:
    python -m unittest tests.test_paraview_launcher -v
"""

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from viewing import paraview_launcher as pl

VTU = Path("/runs/r/results/raw/p_r.vtu")
APP = Path("/Applications/ParaView-6.1.1.app")
BINARY = APP / "Contents/MacOS/paraview"


def _find(platform="darwin", environ=None, on_path=None, real=None, apps=(), windows=()):
    return pl.find_paraview(
        platform=platform, environ=environ or {}, which=lambda name: on_path,
        realpath=lambda p: real if real is not None else p, home=Path("/home/u"),
        glob_applications=lambda: list(apps), glob_windows=lambda: list(windows),
    )


class SearchOrderTests(unittest.TestCase):
    def test_environment_variable_comes_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            custom = Path(tmp) / "Custom.app"
            custom.mkdir()
            got = _find(environ={pl.ENV_VARIABLE: str(custom)}, on_path="/opt/homebrew/bin/paraview",
                        real=str(BINARY), apps=[APP])
        self.assertEqual(got, (custom, "bundle"))

    def test_environment_variable_pointing_nowhere_is_an_error_not_a_fallthrough(self):
        with self.assertRaises(pl.ParaViewNotFound) as ctx:
            _find(environ={pl.ENV_VARIABLE: "/no/such/thing"}, on_path="/x/paraview", apps=[APP])
        self.assertIn("/no/such/thing", str(ctx.exception))

    def test_environment_variable_naming_the_binary_inside_a_bundle_gives_the_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "PV.app/Contents/MacOS/paraview"
            binary.parent.mkdir(parents=True)
            binary.write_text("")
            self.assertEqual(_find(environ={pl.ENV_VARIABLE: str(binary)}),
                             (Path(tmp) / "PV.app", "bundle"))

    def test_path_command_resolved_through_realpath_to_its_bundle(self):
        got = _find(on_path="/opt/homebrew/bin/paraview", real=str(BINARY), apps=[Path("/Applications/ParaView-5.0.app")])
        self.assertEqual(got, (APP, "bundle"))

    def test_path_command_outside_a_bundle_is_an_executable(self):
        self.assertEqual(_find(platform="linux", on_path="/usr/bin/paraview", real="/opt/pv/bin/paraview"),
                         (Path("/opt/pv/bin/paraview"), "exe"))

    def test_mac_applications_folder_newest_version_wins(self):
        apps = [Path("/Applications/ParaView-5.12.0.app"), Path("/Applications/ParaView-6.1.1.app"),
                Path("/Applications/ParaView-6.0.9.app")]
        self.assertEqual(_find(apps=apps), (Path("/Applications/ParaView-6.1.1.app"), "bundle"))

    def test_windows_program_files_newest_version_wins(self):
        found = [Path(r"C:\Program Files\ParaView 5.11.0\bin\paraview.exe"),
                 Path(r"C:\Program Files\ParaView 5.13.2\bin\paraview.exe")]
        self.assertEqual(_find(platform="win32", windows=found), (found[1], "exe"))

    def test_nothing_found_says_where_it_looked(self):
        for platform, expected in (("darwin", "/Applications/ParaView*.app"),
                                   ("win32", "Program Files"), ("linux", "PATH")):
            with self.subTest(platform=platform), self.assertRaises(pl.ParaViewNotFound) as ctx:
                _find(platform=platform)
            self.assertIn(expected, str(ctx.exception))
            self.assertIn(pl.ENV_VARIABLE, str(ctx.exception))


class CommandTests(unittest.TestCase):
    def test_macos_bundle_uses_open_a(self):
        self.assertEqual(pl.build_command(APP, "bundle", VTU, "darwin"), ["open", "-a", str(APP), str(VTU)])

    def test_other_platforms_start_the_executable_with_the_file(self):
        self.assertEqual(pl.build_command(Path("/usr/bin/paraview"), "exe", VTU, "linux"),
                         ["/usr/bin/paraview", str(VTU)])
        self.assertEqual(pl.build_command(Path("/Applications/PV"), "exe", VTU, "darwin"),
                         ["/Applications/PV", str(VTU)])


class LaunchTests(unittest.TestCase):
    def setUp(self):
        super().setUp()
        # tests/__init__.py sets FEA_NO_GUI=1 suite-wide; this class exercises an opener path
        # (opener mocked), which FEA_NO_GUI now refuses (G2.38.2.a).
        import os
        _patch = mock.patch.dict(os.environ, {"FEA_NO_GUI": ""})
        _patch.start()
        self.addCleanup(_patch.stop)

    def _launch(self, platform, found, runner=None, popen=None):
        sleeps = []
        with mock.patch.object(pl, "find_paraview", return_value=found):
            result = pl.launch(VTU, platform=platform, runner=runner or mock.Mock(),
                               popen=popen or mock.Mock(), sleep=sleeps.append)
        return result, sleeps

    def test_macos_success_runs_open_with_a_timeout_and_says_sent(self):
        runner = mock.Mock(return_value=subprocess.CompletedProcess([], 0, "", ""))
        (ok, message), _ = self._launch("darwin", (APP, "bundle"), runner=runner)
        self.assertTrue(ok)
        self.assertIn("Sent to ParaView", message)
        self.assertNotIn("opened", message.lower())
        runner.assert_called_once()
        self.assertEqual(runner.call_args.args[0], ["open", "-a", str(APP), str(VTU)])
        self.assertEqual(runner.call_args.kwargs["timeout"], pl.OPEN_TIMEOUT_SECONDS)

    def test_macos_failure_prints_the_real_error_and_the_path(self):
        runner = mock.Mock(return_value=subprocess.CompletedProcess([], 1, "", "The application cannot be opened"))
        (ok, message), _ = self._launch("darwin", (APP, "bundle"), runner=runner)
        self.assertFalse(ok)
        self.assertNotIn("Sent to ParaView", message)
        self.assertIn("returned 1", message)
        self.assertIn("The application cannot be opened", message)
        self.assertIn(str(VTU), message)

    def test_macos_timeout_is_a_failure(self):
        runner = mock.Mock(side_effect=subprocess.TimeoutExpired("open", 20))
        (ok, message), _ = self._launch("darwin", (APP, "bundle"), runner=runner)
        self.assertFalse(ok)
        self.assertIn("did not return", message)
        self.assertIn(str(VTU), message)

    def test_linux_uses_a_new_session_waits_and_polls(self):
        popen = mock.Mock(return_value=mock.Mock(poll=mock.Mock(return_value=None)))
        (ok, message), sleeps = self._launch("linux", (Path("/usr/bin/paraview"), "exe"), popen=popen)
        self.assertTrue(ok)
        self.assertIn("Sent to ParaView", message)
        kwargs = popen.call_args.kwargs
        self.assertTrue(kwargs["start_new_session"])
        self.assertEqual(kwargs["stdout"], subprocess.DEVNULL)
        self.assertEqual(kwargs["stderr"], subprocess.DEVNULL)
        self.assertNotIn("creationflags", kwargs)
        self.assertEqual(popen.call_args.args[0], ["/usr/bin/paraview", str(VTU)])
        self.assertEqual(sleeps, [pl.EARLY_EXIT_WAIT_SECONDS])

    def test_windows_uses_detached_flags(self):
        popen = mock.Mock(return_value=mock.Mock(poll=mock.Mock(return_value=None)))
        exe = Path(r"C:\Program Files\ParaView 5.13\bin\paraview.exe")
        (ok, _message), _ = self._launch("win32", (exe, "exe"), popen=popen)
        self.assertTrue(ok)
        kwargs = popen.call_args.kwargs
        self.assertEqual(kwargs["creationflags"], 0x00000008 | 0x00000200)
        self.assertNotIn("start_new_session", kwargs)

    def test_an_early_exit_is_a_failure(self):
        popen = mock.Mock(return_value=mock.Mock(poll=mock.Mock(return_value=3)))
        (ok, message), _ = self._launch("linux", (Path("/usr/bin/paraview"), "exe"), popen=popen)
        self.assertFalse(ok)
        self.assertIn("code 3", message)
        self.assertIn(str(VTU), message)
        self.assertNotIn("Sent to ParaView", message)

    def test_a_missing_executable_is_a_failure_with_the_path(self):
        popen = mock.Mock(side_effect=FileNotFoundError("no such file"))
        (ok, message), _ = self._launch("linux", (Path("/usr/bin/paraview"), "exe"), popen=popen)
        self.assertFalse(ok)
        self.assertIn("no such file", message)
        self.assertIn(str(VTU), message)

    def test_paraview_not_found_is_a_failure_with_the_path(self):
        with mock.patch.object(pl, "find_paraview", side_effect=pl.ParaViewNotFound("ParaView was not found.")):
            ok, message = pl.launch(VTU, platform="linux")
        self.assertFalse(ok)
        self.assertIn("ParaView was not found.", message)
        self.assertIn(str(VTU), message)


if __name__ == "__main__":
    unittest.main()
