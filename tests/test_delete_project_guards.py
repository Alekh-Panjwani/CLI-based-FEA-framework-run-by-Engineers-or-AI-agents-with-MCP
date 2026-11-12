"""
Chunk 8c: the three guards of `fea delete-project` that the other tests never exercise alone,
because a later check refuses the same input (TEST_5 F2: M09, M13, M14 survived):

  1. the empty-word guard in cli._check_delete_project_name,
  2. the path-separator guard in cli._check_delete_project_name,
  3. the exception-flag handling in delete_project_command (the `problem = "the delete reported an
     error"` line in the except branch).

1 and 2 call the name-check function directly: it is a pure function of the word that raises
cli._DeleteRunRefused, no refactor was needed. For 3 the delete is simulated so that the error is
the ONLY sign of failure: remove_tree removes the project completely and then raises, so the
"still there" and "siblings changed" checks both see a clean end state. Only the flag from the
except branch can then stop the command from printing "Deleted".

Every test builds its own temporary projects folder; the real projects folder is never touched.
No behaviour is changed by this file.

Run with:
    python -m unittest tests.test_delete_project_guards -v
"""

import shutil
import unittest
from pathlib import Path
from unittest import mock

import cli
from core.logging_setup import PipelineError

from tests.test_terminal_delete_project import PROJECT, _Base, listing


class NameCheckGuards(unittest.TestCase):
    def refusal(self, word):
        with self.assertRaises(cli._DeleteRunRefused) as caught:
            cli._check_delete_project_name(word)
        return str(caught.exception)

    def test_empty_word_guard_alone(self):
        # nothing else in the function refuses "" or blanks: only the empty-word guard does
        for word in ("", " ", "   ", "\t", " \t "):
            with self.subTest(word=word):
                message = self.refusal(word)
                self.assertIn("the project name is empty", message)
                self.assertIn("is not a valid project name", message)

    def test_path_separator_guard_alone(self):
        # relative forms: not absolute, no drive, no leading "~", so only the separator guard refuses
        for word in ("a/b", "name/", "a\\b", "name\\", "x/../y", "a/b/c"):
            with self.subTest(word=word):
                message = self.refusal(word)
                self.assertIn("contains a path separator", message)
                self.assertNotIn("absolute", message)

    def test_a_plain_name_passes_the_name_check(self):
        for word in ("beam", "beam_2", "a.b", "..x", "x.."):
            with self.subTest(word=word):
                self.assertIsNone(cli._check_delete_project_name(word))

    def test_the_other_name_guards_still_say_their_own_reason(self):
        self.assertIn("is not a project name", self.refusal("."))
        self.assertIn("is not a project name", self.refusal(".."))
        self.assertIn("absolute path", self.refusal("C:x"))  # a drive, no separator
        self.assertIn("starts with '~'", self.refusal("~x"))
        self.assertIn("NUL character", self.refusal("a\x00b"))


class NameCheckIsWiredIntoTheCommand(_Base):
    def test_empty_and_separator_words_are_refused_by_the_command_with_the_guard_text(self):
        for word, text in (("", "the project name is empty"), ("  ", "the project name is empty"),
                           ("a/b", "contains a path separator"), ("a\\b", "contains a path separator")):
            with self.subTest(word=word):
                out = self.assertRefused(word, "--yes", "--confirm-name", word, text=text)
                self.assertIn("is not a valid project name", out)
        self.assertTrue(self.project.is_dir())
        self.assertTrue(self.other.is_dir())


class ExceptionFlagHandling(_Base):
    """The delete raises AFTER removing exactly the project folder: the end-state checks pass, so
    only the flag set in the except branch can refuse "Deleted"."""

    def run_with_raise_after_full_delete(self, error):
        other = listing(self.other)
        outside = listing(self.outside)

        def full_delete_then_raise(path, **kwargs):
            shutil.rmtree(path)
            raise error

        with mock.patch.object(cli, "remove_tree", full_delete_then_raise):
            code, out = self.run_cli(*self.yes())
        self.assertFalse(self.project.exists())          # the end state alone looks clean
        self.assertEqual(listing(self.other), other)
        self.assertEqual(listing(self.outside), outside)
        return code, out

    def check(self, error, message):
        code, out = self.run_with_raise_after_full_delete(error)
        self.assertEqual(code, 1, out)
        self.assertNotIn("Deleted project", out)
        self.assertIn(message, out)
        self.assertIn("The delete reported an error.", out)
        self.assertIn("FAILED: project", out)
        self.assertIn("NOT fully deleted", out)
        self.assertTrue(out.rstrip().splitlines()[-1].startswith("  FAILED"))

    def test_pipeline_error_after_a_full_delete_is_not_reported_as_deleted(self):
        self.check(PipelineError("Simulated error after the folder was gone."),
                   "Simulated error after the folder was gone.")

    def test_os_error_after_a_full_delete_is_not_reported_as_deleted(self):
        self.check(OSError("simulated os error after the folder was gone"),
                   "simulated os error after the folder was gone")

    def test_a_clean_delete_still_reports_deleted(self):
        # control: the same simulation without the raise ends in "Deleted", exit 0
        def full_delete(path, **kwargs):
            shutil.rmtree(path)
            return []

        with mock.patch.object(cli, "remove_tree", full_delete):
            code, out = self.run_cli(*self.yes())
        self.assertEqual(code, 0, out)
        self.assertIn(f"Deleted project '{PROJECT}'", out)
        self.assertNotIn("FAILED", out)


if __name__ == "__main__":
    unittest.main()
