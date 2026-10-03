"""
Unit tests for core.names.ask_valid_name()'s rejection/re-ask behaviour - the
fix for run 0_1_2 being created silently (typing "01 copy run tes", a name
with spaces, resulted in no visible rejection and the default name being
used instead).

Run with:
    python -m unittest tests.test_name_prompt -v
"""

import unittest
from io import StringIO
from unittest import mock

from core.logging_setup import PipelineError
from core.names import ask_valid_name
from tagging.setup_run import ask_text


def _driven(*answers):
    """A real ask_text, fed scripted stdin answers one at a time - exercises
    ask_text's own empty-means-default substitution exactly as a real
    terminal session would, not a reimplementation of it."""
    answer_iter = iter(answers)

    def fake_input(prompt):
        return next(answer_iter)

    return fake_input


class SpaceNameRejectionTests(unittest.TestCase):
    def test_name_with_spaces_rejected_with_reason_and_reasked(self):
        out = StringIO()
        with mock.patch("builtins.input", side_effect=_driven("01 copy run tes", "")), \
             mock.patch("sys.stdout", out):
            result = ask_valid_name(
                ask_text, "Name for the new run", default="0_1_2", existing=["0_1"],
            )
        printed = out.getvalue()
        self.assertIn("cannot be used", printed)
        self.assertIn("not allowed", printed)
        self.assertIn("ASCII letters, digits, underscore and hyphen", printed)
        # The offered cleaned name, not the original unrelated default.
        self.assertEqual(result, "01_copy_run_tes")

    def test_cleaned_name_offer_exact_wording(self):
        out = StringIO()
        with mock.patch("builtins.input", side_effect=_driven("01 copy run tes", "")), \
             mock.patch("sys.stdout", out):
            ask_valid_name(ask_text, "Name for the new run", default="0_1_2", existing=[])
        self.assertIn(
            "Names cannot contain spaces. Use '01_copy_run_tes'? "
            "Press Enter to accept, or type another name.",
            out.getvalue(),
        )

    def test_accepted_cleaned_name_used_exactly(self):
        with mock.patch("builtins.input", side_effect=_driven("my new run", "")):
            result = ask_valid_name(ask_text, "Name for the new run", default="run_2", existing=[])
        self.assertEqual(result, "my_new_run")

    def test_typing_a_different_valid_name_after_rejection_is_used(self):
        with mock.patch("builtins.input", side_effect=_driven("bad name", "typed_instead")):
            result = ask_valid_name(ask_text, "Name for the new run", default="run_2", existing=[])
        self.assertEqual(result, "typed_instead")


class NonSpaceRejectionNeverSilentlyDefaultsTests(unittest.TestCase):
    def test_bad_character_rejection_does_not_offer_unrelated_default(self):
        """After a non-space rejection, the default is cleared - pressing
        Enter asks again rather than silently accepting the ORIGINAL,
        unrelated default (the exact failure mode that created 0_1_2)."""
        with mock.patch("builtins.input", side_effect=_driven("bad!name", "")):
            with self.assertRaises(PipelineError):
                ask_valid_name(ask_text, "Name for the new run", default="0_1_2",
                               existing=[], max_attempts=2)

    def test_duplicate_name_rejection_keeps_reasking(self):
        with mock.patch("builtins.input", side_effect=_driven("existing_run", "", "new_unique")):
            result = ask_valid_name(
                ask_text, "Name for the new run", default="run_2",
                existing=["existing_run"], max_attempts=5,
            )
        self.assertEqual(result, "new_unique")

    def test_reserved_name_rejection_keeps_reasking(self):
        with mock.patch("builtins.input", side_effect=_driven("CON", "", "ok_name")):
            result = ask_valid_name(
                ask_text, "Name for the new run", default="run_2", existing=[], max_attempts=5,
            )
        self.assertEqual(result, "ok_name")


class FreshAskDefaultTests(unittest.TestCase):
    def test_empty_input_on_fresh_ask_gives_default(self):
        """Pressing Enter on the FIRST ask (nothing invalid typed yet) still
        correctly accepts the original default - only a REJECTED attempt's
        re-ask changes this."""
        with mock.patch("builtins.input", side_effect=_driven("")):
            result = ask_valid_name(ask_text, "Name for the new run", default="run_2", existing=[])
        self.assertEqual(result, "run_2")

    def test_valid_name_first_try_used_exactly(self):
        with mock.patch("builtins.input", side_effect=_driven("clean_name")):
            result = ask_valid_name(ask_text, "Name for the new run", default="run_2", existing=[])
        self.assertEqual(result, "clean_name")


class RepeatedInvalidEntryTests(unittest.TestCase):
    def test_repeated_invalid_entries_keep_reasking_until_valid(self):
        with mock.patch("builtins.input", side_effect=_driven("bad one", "bad two!", "", "finally_ok")):
            result = ask_valid_name(
                ask_text, "Name for the new run", default="run_2", existing=[], max_attempts=10,
            )
        self.assertEqual(result, "finally_ok")

    def test_exhausting_max_attempts_raises_pipeline_error(self):
        with mock.patch("builtins.input", side_effect=_driven("bad!", "bad!!", "bad!!!")):
            with self.assertRaises(PipelineError):
                ask_valid_name(
                    ask_text, "Name for the new run", default="run_2", existing=[], max_attempts=3,
                )


class ScriptedStdinNoReadlineTests(unittest.TestCase):
    """The guarded readline import must never break non-interactive/scripted
    stdin - confirms ask_valid_name and ask_text work identically whether or
    not readline happened to be imported in this test process."""

    def test_scripted_stdin_without_readline_still_works(self):
        import sys
        had_readline = "readline" in sys.modules
        try:
            if had_readline:
                del sys.modules["readline"]
            with mock.patch("builtins.input", side_effect=_driven("clean_name_2")):
                result = ask_valid_name(ask_text, "Name for the new run", default="run_2", existing=[])
            self.assertEqual(result, "clean_name_2")
        finally:
            if had_readline:
                import readline  # noqa: F401,F811


if __name__ == "__main__":
    unittest.main()
