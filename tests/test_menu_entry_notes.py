"""
Chunk 7 menu follow-ups.

7a: the main menu's "Create a new project" applies the same guard as `fea new`
(cli.step_picker_refusal: FEA_NO_GUI set, or stdin not a terminal) BEFORE asking for a name or
creating anything, prints the same message, and returns to the project list. With the flag unset
on a (mocked) terminal the creation path is unchanged.

7b/7c: short text notes on entries 7-11 of the guided known-answer step, each present for its own
entry only. They are text: the bytes written to run_config.py are the headless bytes, as before.

No real picker or dialog is ever opened: the picker function is a stub and stdin is mocked.

Run with:
    python -m unittest tests.test_menu_entry_notes -v
"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cli
from core import run_layout
from tests._scripted import typed
from tests.test_known_answer_force_cases import (
    BILINEAR, FINITE, LD, NUMBERS, PLASTIC, Force, bar_block, ld_block)
from tests.test_known_answer_validation_block_cases import (
    LE10, Slice, increment_block, le10_block)
from tests.test_known_answer_guided import _load
from tests.test_step_picker_guard import _Stdin, _env_without_flag
from tests.test_known_answer_validation_block_cases import PLASTIC_NAME


class MenuCreateGuard(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.projects = Path(tmp.name) / "projects"
        self.picker = mock.Mock(return_value=None)
        for patcher in (mock.patch.object(cli, "PROJECTS_DIR", self.projects),
                        mock.patch.object(cli, "_ask_for_step_file", self.picker)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def snapshot(self):
        if not self.projects.exists():
            return None
        return sorted(str(p.relative_to(self.projects)) for p in self.projects.rglob("*"))

    def test_flag_set_refuses_before_asking_a_name_or_creating_anything(self):
        self.projects.mkdir()
        before = self.snapshot()
        with mock.patch.dict(os.environ, {"FEA_NO_GUI": "1"}), \
                mock.patch.object(cli.sys, "stdin", _Stdin(True)):
            with mock.patch.object(cli, "new_project") as creator, \
                    typed("1", "first", "/q") as (scripted, out), self.assertRaises(SystemExit) as caught:
                cli.interactive()
        creator.assert_not_called()
        self.assertEqual(caught.exception.code, 0)
        # the menu asked only "Which project?" twice ("1", then "first" is an unknown answer or
        # is left to the project list): no name prompt was issued.
        self.assertFalse(any("Name for the new project" in p for p in scripted.prompts), scripted.prompts)
        self.assertEqual(self.snapshot(), before)
        self.assertFalse((self.projects / "first").exists())
        text = out.getvalue()
        self.assertIn("A file picker is needed to choose the STEP file", text)
        self.assertIn("FEA_NO_GUI is set", text)
        self.assertNotIn("Name for the new project", text)
        self.assertNotIn("Traceback", text)
        self.picker.assert_not_called()

    def test_the_message_equals_the_one_fea_new_prints(self):
        with mock.patch.dict(os.environ, {"FEA_NO_GUI": "1"}), \
                mock.patch.object(cli.sys, "stdin", _Stdin(True)):
            expected = cli.step_picker_refusal()
            with typed("1", "/q") as (_, menu_out), self.assertRaises(SystemExit):
                cli.interactive()
            with typed() as (_, new_out):
                code = cli.main(["new", "x"]) if hasattr(cli, "main") else None
        self.assertIn(expected, menu_out.getvalue())
        if code is not None:
            self.assertEqual(code, 2)
            self.assertIn(expected, new_out.getvalue())
        self.assertFalse((self.projects / "x").exists())

    def test_stdin_not_a_terminal_refuses_with_the_flag_unset(self):
        with _env_without_flag(), mock.patch.object(cli.sys, "stdin", _Stdin(False)):
            with typed("1", "/q") as (_, out), self.assertRaises(SystemExit):
                cli.interactive()
        self.assertIn("standard input is not a terminal", out.getvalue())
        self.assertFalse(self.projects.exists())

    def test_flag_unset_on_a_mocked_terminal_creates_the_project_as_before(self):
        with _env_without_flag(), mock.patch.object(cli.sys, "stdin", _Stdin(True)):
            self.assertIsNone(cli.step_picker_refusal())
            with typed("1", "first", "/q") as (scripted, out), self.assertRaises(SystemExit):
                cli.interactive()
        self.assertTrue(any("Name for the new project" in p for p in scripted.prompts), scripted.prompts)
        project = self.projects / "first"
        self.assertTrue((project / "project_config.py").is_file())
        self.assertTrue((project / "geometry").is_dir())
        self.assertTrue(run_layout.runs_dir(project).is_dir())
        text = out.getvalue()
        self.assertIn("Created projects/first", text)
        self.assertNotIn("A file picker is needed", text)
        self.picker.assert_called_once()


NOTE_LD = "ended NOT TRUSTED"
NOTE_BAR = "fully clamped end"
NOTE_LE10 = "0.4 mm offset passed"
NOTE_INC = "6 mm failed"
ALL_NOTES = (NOTE_LD, NOTE_BAR, NOTE_LE10, NOTE_INC)


class NotesOnForceEntries(Force):
    def check(self, answers, own):
        path, text = self.run_setup(answers)
        after = text.split("Which known-answer check?", 1)[1]
        for note in ALL_NOTES:
            if note in own:
                self.assertEqual(after.count(note), 1, note)
            else:
                self.assertNotIn(note, text, note)
        return path

    def test_entry_7_carries_the_yield_gate_note_only(self):
        path = self.check(self.ld_answers(), (NOTE_LD,))
        config = self.headless_config(ld_block(), {"nlgeom": True})
        self.assertEqual(path.read_bytes(), self.headless_bytes(config))

    def test_entry_8_carries_the_clamp_note_only(self):
        path = self.check(self.bar_answers("x", selection="plastic bar, small"), (NOTE_BAR,))
        config = self.headless_config(bar_block("bar_bilinear_plastic"), {"plasticity": True}, PLASTIC_NAME)
        self.assertEqual(path.read_bytes(), self.headless_bytes(config))

    def test_entry_9_carries_the_clamp_note_only(self):
        path = self.check(self.bar_answers("x", nlgeom="2", selection="plastic bar, finite"), (NOTE_BAR,))
        config = self.headless_config(bar_block("bar_plastic_finite_strain"),
                                      {"plasticity": True, "nlgeom": True}, PLASTIC_NAME)
        self.assertEqual(path.read_bytes(), self.headless_bytes(config))


class NotesOnSliceCEntries(Slice):
    def check(self, answers, own):
        path, text = self.run_setup(answers)
        for note in ALL_NOTES:
            if note in own:
                self.assertEqual(text.count(note), 1, note)
            else:
                self.assertNotIn(note, text, note)
        return path

    def test_entry_10_carries_the_one_millimetre_note_only(self):
        path = self.check(self.le10_answers(), (NOTE_LE10,))
        config = self.headless_config(le10_block(), None)
        self.assertEqual(path.read_bytes(), self.headless_bytes(config))

    def test_entry_11_carries_the_mesh_note_only(self):
        path = self.check(self.inc_answers(), (NOTE_INC,))
        config = self.headless_config(increment_block("control"), {"plasticity": True}, PLASTIC_NAME)
        self.assertEqual(path.read_bytes(), self.headless_bytes(config))


class NoNoteOnOlderEntries(Force):
    def test_entries_1_to_6_show_none_of_the_new_notes(self):
        from tests.test_known_answer_guided import BarPrescribedDisplacement
        _, text = self.run_setup(BarPrescribedDisplacement().answers())
        for note in ALL_NOTES:
            self.assertNotIn(note, text)


if __name__ == "__main__":
    unittest.main()
