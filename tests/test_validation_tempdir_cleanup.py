"""
The three validation-only temporary folders (config_patch._verify_and_wrap, the loader inside
config_patch.patch_setup_values, setup_run._verify_rendered) ignore a failed cleanup (W-052):
the validation result is what matters, so a folder that cannot be removed stays silently
instead of raising after the check passed. shutil.rmtree is replaced by a function that
reports a locked file through the onexc handler, as a Windows scanner hold would. Sandbox
exercises, not Windows evidence.

Run with:
    python -m unittest tests.test_validation_tempdir_cleanup -v
"""

import os
import shutil
import tempfile
import unittest
from unittest import mock

from tagging import config_patch, setup_run
from tests.test_gravity_copy_run import BASE

SOURCE = BASE.replace("%s", "")
FIXED = [{"target": "FIXED_END", "dof": [1, 2, 3]}]
LOADS = [{"target": "LOAD_FACE", "type": "force", "vector": [0, -500, 0]}]


def locked_rmtree(path, ignore_errors=False, onerror=None, *, onexc=None, **kwargs):
    onexc(os.rmdir, path, OSError("locked by another program"))


class CleanupTests(unittest.TestCase):
    def setUp(self):
        self.created = []
        real = tempfile.TemporaryDirectory

        def spy(*args, **kwargs):
            folder = real(*args, **kwargs)
            self.created.append(folder.name)
            return folder

        patcher = mock.patch.object(tempfile, "TemporaryDirectory", spy)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        for name in self.created:
            shutil.rmtree(name, ignore_errors=True)

    def test_verify_and_wrap_still_returns_its_result(self):
        with mock.patch.object(shutil, "rmtree", locked_rmtree):
            result = config_patch._verify_and_wrap(SOURCE, SOURCE, {})
        self.assertTrue(result.ok)
        self.assertTrue(self.created)

    def test_setup_values_patch_still_returns_its_result(self):
        with mock.patch.object(shutil, "rmtree", locked_rmtree):
            result = config_patch.patch_setup_values(SOURCE, "ss304", FIXED, LOADS, None, None)
        self.assertTrue(result.ok)
        self.assertEqual(result.new_text, SOURCE)

    def test_verify_rendered_still_passes(self):
        with mock.patch.object(shutil, "rmtree", locked_rmtree):
            setup_run._verify_rendered("VALIDATION = 1\nX = 2\n", {"X": 2}, 1)

    def test_a_failing_validation_still_fails_loudly(self):
        with mock.patch.object(shutil, "rmtree", locked_rmtree):
            with self.assertRaises(Exception):
                setup_run._verify_rendered("VALIDATION = 1\nX = 3\n", {"X": 2}, 1)

    def test_normal_cleanup_removes_the_folder(self):
        config_patch._verify_and_wrap(SOURCE, SOURCE, {})
        self.assertFalse(os.path.exists(self.created[0]))


if __name__ == "__main__":
    unittest.main()
