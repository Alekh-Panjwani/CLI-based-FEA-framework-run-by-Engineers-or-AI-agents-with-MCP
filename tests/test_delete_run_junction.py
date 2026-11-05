"""
delete-run counts and refusals with a directory junction (W-049). A junction is simulated by
patching os.path.isjunction to say True for one folder; nothing Windows-specific is created.
Off Windows os.path.isjunction is always False, so counts for plain and symlinked run folders
are what they were. Sandbox exercises, not Windows evidence.

Run with:
    python -m unittest tests.test_delete_run_junction -v
"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cli


def build(root: Path) -> Path:
    run = root / "run"
    (run / "sub").mkdir(parents=True)
    (run / "a.txt").write_bytes(b"12345")
    (run / "sub" / "b.txt").write_bytes(b"123")
    return run


class CountTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.run = build(self.root)
        self.target = self.root / "target"
        self.target.mkdir()
        (self.target / "x.txt").write_bytes(b"1234567890")
        (self.target / "deep").mkdir()
        (self.target / "deep" / "y.txt").write_bytes(b"1")

    def test_a_plain_run_folder_is_counted_as_before(self):
        self.assertEqual(cli._delete_run_counts(self.run), (2, 0, 1, 8))

    def test_a_symlinked_folder_is_one_link_and_not_walked(self):
        (self.run / "lnk").symlink_to(self.target, target_is_directory=True)
        self.assertEqual(cli._delete_run_counts(self.run), (2, 1, 1, 8))

    def test_a_junction_is_one_link_and_not_walked(self):
        junction = self.run / "junc"
        junction.mkdir()
        (junction / "inside.txt").write_bytes(b"zzzzzzzzzz")  # stands for the target's files

        def fake(path):
            return os.path.normpath(path) == os.path.normpath(junction)

        with mock.patch.object(os.path, "isjunction", fake, create=True):
            self.assertEqual(cli._delete_run_counts(self.run), (2, 1, 1, 8))
        # without the junction answer the folder is an ordinary folder and is walked
        self.assertEqual(cli._delete_run_counts(self.run), (3, 0, 2, 18))

    def test_missing_isjunction_means_not_a_junction(self):
        with mock.patch.object(os.path, "isjunction", None, create=True):
            self.assertFalse(cli._is_junction(self.run))

    def test_helper_is_false_for_plain_and_true_for_symlink_or_junction(self):
        link = self.root / "lnk2"
        link.symlink_to(self.target, target_is_directory=True)
        self.assertFalse(cli._is_link_or_junction(self.run))
        self.assertTrue(cli._is_link_or_junction(link))
        with mock.patch.object(os.path, "isjunction", lambda p: True, create=True):
            self.assertTrue(cli._is_link_or_junction(self.run))


if __name__ == "__main__":
    unittest.main()
