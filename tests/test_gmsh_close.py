"""
The Gmsh reference window opened by the guided setup closes when the setup
ends, by any route, and only that window.

Real child processes (a sleeping Python) stand in for Gmsh in the process
tests; the setup tests replace gmsh_viewer.view_geometry with a stub that
hands back such a process.

Run with:
    python -m unittest tests.test_gmsh_close -v
"""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core import prompts, run_layout
from core.logging_setup import PipelineError
from tagging import setup_run
from tests._scripted import typed
from tests import _project_builder as builder
from tests.test_setup_step_back import PRELUDE, STRAIGHT
from viewing import native_gmsh

SLEEPER = [sys.executable, "-c", "import time; time.sleep(120)"]


def spawn() -> subprocess.Popen:
    return subprocess.Popen(SLEEPER, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


class CloseLaunchedTests(unittest.TestCase):
    def tearDown(self):
        for process in getattr(self, "spawned", []):
            if process.poll() is None:
                process.kill()
                process.wait()

    def spawn(self):
        process = spawn()
        self.spawned = getattr(self, "spawned", []) + [process]
        return process

    def test_a_running_process_is_ended(self):
        process = self.spawn()
        self.assertTrue(native_gmsh.close_launched(process))
        self.assertIsNotNone(process.poll())

    def test_only_the_given_process_is_touched(self):
        ours, other = self.spawn(), self.spawn()
        native_gmsh.close_launched(ours)
        self.assertIsNotNone(ours.poll())
        self.assertIsNone(other.poll())      # a window that was already open

    def test_a_process_that_already_exited_is_not_an_error(self):
        process = self.spawn()
        process.kill()
        process.wait()
        self.assertFalse(native_gmsh.close_launched(process))

    def test_no_handle_is_not_an_error(self):
        self.assertFalse(native_gmsh.close_launched(None))

    def test_a_process_that_ignores_terminate_is_killed(self):
        fake = mock.Mock()
        fake.poll.return_value = None
        fake.pid = 1
        fake.wait.side_effect = [subprocess.TimeoutExpired("x", 1), 0]
        self.assertTrue(native_gmsh.close_launched(fake, timeout=0.01))
        fake.terminate.assert_called_once()
        fake.kill.assert_called_once()

    def test_a_process_that_vanishes_between_poll_and_signal(self):
        fake = mock.Mock()
        fake.poll.return_value = None
        fake.pid = 1
        fake.terminate.side_effect = ProcessLookupError("gone")
        self.assertFalse(native_gmsh.close_launched(fake))


class SetupClosesGmshTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.project = Path(tmp.name) / "proj"
        (self.project / "geometry").mkdir(parents=True)
        (self.project / "geometry" / "p.step").write_text("x")
        builder.write_run(self.project, "prev")     # the earlier run a new run replicates
        self.processes = []
        self.addCleanup(self.kill_leftovers)
        # The reference window opens only at a terminal (setup_run), so these tests run as one.
        patcher = mock.patch.object(prompts, "stdin_is_terminal", lambda: True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def kill_leftovers(self):
        for process in self.processes:
            if process.poll() is None:
                process.kill()
                process.wait()

    def stub_viewer(self, *args, **kwargs):
        process = spawn()
        self.processes.append(process)
        return process

    def setup(self, *answers, **kwargs):
        with mock.patch("viewing.gmsh_viewer.view_geometry", self.stub_viewer), \
                typed(*answers):
            return setup_run.setup_run(self.project, **kwargs)

    def assert_closed(self):
        self.assertEqual(len(self.processes), 1)
        self.assertIsNotNone(self.processes[0].poll(), "the Gmsh window is still open")

    def test_closes_after_a_completed_setup(self):
        self.setup(*STRAIGHT)
        self.assert_closed()

    def test_closes_when_backing_out_with_slash_b(self):
        with self.assertRaises(prompts.ChainCancelled):
            self.setup(*PRELUDE, "/b")      # back out at the first role question
        self.assert_closed()

    def test_closes_when_quitting_with_slash_q(self):
        with self.assertRaises(prompts.ChainCancelled):
            self.setup(*STRAIGHT[:4], "/q")
        self.assert_closed()

    def test_closes_on_an_error(self):
        # Nothing is held -> "No constraints were set"
        with self.assertRaises(PipelineError):
            self.setup(*PRELUDE, "5", "3", "2", "-300", "1")
        self.assert_closed()

    def test_closes_on_end_of_input_and_on_ctrl_c(self):
        with self.assertRaises(PipelineError):
            self.setup(*STRAIGHT[:3])
        self.assert_closed()
        self.processes.clear()
        with mock.patch("viewing.gmsh_viewer.view_geometry", self.stub_viewer), \
                mock.patch("builtins.input", side_effect=[*PRELUDE, KeyboardInterrupt]), \
                mock.patch("sys.stdout"):
            with self.assertRaises(PipelineError):
                setup_run.setup_run(self.project)
        self.assert_closed()

    def test_closes_after_an_edit(self):
        from tests.test_edit_run_validation import BASE_CONFIG
        run_dir = run_layout.run_root(self.project, "r1")
        run_dir.mkdir(parents=True)
        builder.install_tags(run_dir)
        run_layout.config_file(run_dir).write_text(BASE_CONFIG, encoding="utf-8")
        self.setup("", "", "", "", "", "", "", "", "", "2", "", run_name="r1", edit=True)
        self.assert_closed()

    def test_a_window_that_was_already_open_is_left_alone(self):
        already_open = spawn()
        self.addCleanup(lambda: (already_open.kill(), already_open.wait()))
        self.setup(*STRAIGHT)
        self.assertIsNone(already_open.poll())

    def test_the_person_closing_it_first_is_fine(self):
        def viewer(*args, **kwargs):
            process = spawn()
            self.processes.append(process)
            process.kill()
            process.wait()
            return process

        with mock.patch("viewing.gmsh_viewer.view_geometry", viewer), typed(*STRAIGHT):
            setup_run.setup_run(self.project)

    def test_no_window_opened_is_fine(self):
        with mock.patch("viewing.gmsh_viewer.view_geometry", lambda *a, **k: None), \
                typed(*STRAIGHT):
            setup_run.setup_run(self.project)

    def test_a_viewer_that_fails_to_open_does_not_stop_the_setup(self):
        def broken(*args, **kwargs):
            raise PipelineError("no display")

        with mock.patch("viewing.gmsh_viewer.view_geometry", broken), typed(*STRAIGHT):
            setup_run.setup_run(self.project)


class ViewGeometryReturnsTheHandleTests(unittest.TestCase):
    def setUp(self):
        super().setUp()
        # tests/__init__.py sets FEA_NO_GUI=1 suite-wide; this class exercises the launch path
        # (Gmsh itself is stubbed), which FEA_NO_GUI now skips (G2.36.2.a).
        import os
        from unittest import mock as _mock
        _patch = _mock.patch.dict(os.environ, {"FEA_NO_GUI": ""})
        _patch.start()
        self.addCleanup(_patch.stop)

    def test_background_view_returns_the_popen_that_launch_background_made(self):
        from viewing import gmsh_viewer
        sentinel = object()
        with tempfile.TemporaryDirectory() as tmp:
            step = Path(tmp) / "p.step"
            step.write_text("x")
            fake_gmsh = mock.MagicMock()
            fake_gmsh.model.getEntities.return_value = []
            with mock.patch.object(native_gmsh, "find_native_gmsh", lambda: Path("/x/gmsh")), \
                    mock.patch.object(gmsh_viewer.gmsh_import, "import_step",
                                      lambda p: fake_gmsh), \
                    mock.patch.object(gmsh_viewer.gmsh_import, "finalize_gmsh", lambda: None), \
                    mock.patch.object(gmsh_viewer.geo_writer, "write_geometry_geo", lambda **k: None), \
                    mock.patch.object(native_gmsh, "launch_background", lambda *a: sentinel), \
                    mock.patch("sys.stdout"):
                result = gmsh_viewer.view_geometry(step, show_tags=False, background=True)
        self.assertIs(result, sentinel)

    def test_without_native_gmsh_nothing_is_returned_and_nothing_blocks(self):
        from viewing import gmsh_viewer
        with mock.patch.object(native_gmsh, "find_native_gmsh", lambda: None), \
                mock.patch("sys.stdout"):
            self.assertIsNone(gmsh_viewer.view_geometry(Path("p.step"), background=True))


if __name__ == "__main__":
    unittest.main()
