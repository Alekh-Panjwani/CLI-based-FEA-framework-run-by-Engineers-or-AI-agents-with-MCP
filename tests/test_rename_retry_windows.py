"""W-043: the run-folder rename in setup_config._create_run is retried on Windows only.

These tests mock sys.platform and the rename; they run on any machine. They exercise the logic
(SANDBOX-EXERCISED at most); they are not Windows verification.

Run with:
    python -m unittest tests.test_rename_retry_windows -v
"""

import copy
import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from tagging import setup_config
from tests import _project_builder as builder

BASE = {"material": "ss304",
        "constraints": [{"target": "FIXED_END", "dof": [1, 2, 3]}],
        "loads": [{"target": "LOAD_FACE", "type": "force", "vector": [0, -200, 0]}],
        "tags": {"new": {"faces": {"FIXED_END": [1], "LOAD_FACE": [2]}}}}


class _Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.project = builder.geometry_only(self.root, "g")

    def create(self):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return setup_config.write_run_from_config(self.project, "first", copy.deepcopy(BASE))

    def staging_left(self):
        return [p.name for p in self.project.iterdir() if p.name.startswith(".creating")]


class NotWindows(_Base):
    def test_one_rename_call_and_no_sleep_on_darwin(self):
        real = Path.rename
        calls = []

        def spy(self_path, target):
            calls.append(1)
            return real(self_path, target)

        with mock.patch("sys.platform", "darwin"), mock.patch.object(Path, "rename", spy), \
                mock.patch("time.sleep") as sleep:
            path = self.create()
        self.assertTrue(path.is_file())
        self.assertEqual(len(calls), 1)
        sleep.assert_not_called()

    def test_permission_error_propagates_unchanged_with_no_retry_on_darwin(self):
        original = PermissionError(13, "Permission denied")
        with mock.patch("sys.platform", "darwin"), \
                mock.patch.object(Path, "rename", side_effect=original) as rename, \
                mock.patch("time.sleep") as sleep:
            with self.assertRaises(PermissionError) as ctx:
                self.create()
        self.assertIs(ctx.exception, original)
        self.assertEqual(rename.call_count, 1)
        sleep.assert_not_called()
        self.assertEqual(self.staging_left(), [])


class OnWindowsMocked(_Base):
    def test_a_transient_lock_is_retried_then_the_run_is_created(self):
        real = Path.rename
        state = {"n": 0}

        def flaky(self_path, target):
            state["n"] += 1
            if state["n"] < 3:
                raise PermissionError(5, "Access is denied")
            return real(self_path, target)

        with mock.patch("sys.platform", "win32"), mock.patch.object(Path, "rename", flaky), \
                mock.patch("time.sleep") as sleep:
            path = self.create()
        self.assertTrue(path.is_file())
        self.assertEqual(state["n"], 3)
        self.assertEqual(sleep.call_count, 2)
        self.assertEqual(self.staging_left(), [])

    def test_a_lock_that_stays_re_raises_with_the_original_text_and_a_hint(self):
        with mock.patch("sys.platform", "win32"), \
                mock.patch.object(Path, "rename", side_effect=PermissionError(5, "Access is denied")) as rename, \
                mock.patch("time.sleep") as sleep:
            with self.assertRaises(PermissionError) as ctx:
                self.create()
        text = str(ctx.exception)
        self.assertIn("Access is denied", text)
        self.assertIn("Another program may hold the new folder", text)
        self.assertIsInstance(ctx.exception.__cause__, PermissionError)
        self.assertEqual(rename.call_count, setup_config._RENAME_ATTEMPTS)
        self.assertEqual(sleep.call_count, setup_config._RENAME_ATTEMPTS - 1)
        self.assertEqual(self.staging_left(), [])
        self.assertFalse((self.project / "runs" / "first").exists() or
                         any(p.name == "first" for p in self.project.rglob("first")))

    def test_another_error_is_not_retried(self):
        with mock.patch("sys.platform", "win32"), \
                mock.patch.object(Path, "rename", side_effect=OSError(28, "No space left")) as rename, \
                mock.patch("time.sleep") as sleep:
            with self.assertRaises(OSError):
                self.create()
        self.assertEqual(rename.call_count, 1)
        sleep.assert_not_called()

    def test_the_helper_takes_an_injected_sleep(self):
        pauses = []
        with mock.patch("sys.platform", "win32"), \
                mock.patch.object(Path, "rename", side_effect=PermissionError(5, "x")):
            with self.assertRaises(PermissionError):
                setup_config._rename_into_place(Path("a"), Path("b"), sleep=pauses.append)
        self.assertEqual(pauses, [setup_config._RENAME_PAUSE_SECONDS] * (setup_config._RENAME_ATTEMPTS - 1))


if __name__ == "__main__":
    unittest.main()
