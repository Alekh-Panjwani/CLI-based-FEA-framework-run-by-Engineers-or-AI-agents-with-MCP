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
        self.assertIn(f"Created {cli.PROJECTS_DIR / 'first'}", text)
        self.assertNotIn("A file picker is needed", text)
        self.picker.assert_called_once()


# Chunk 8b: each note is pinned WHOLE (every line, every figure), written out here by hand from the
# measured facts of TEST_3 / TEST_4 / TEST_7, not built from the code's strings. A changed figure,
# word or line break inside a note turns the entry's test red. The first line of each note is its marker
# (it must appear in its own entry only).
def _note(*lines):
    return "".join("      " + line + "\n" for line in lines)


NOTE_LD = _note(
    "Note (measured in one coarse Smoke test, ss304 beam, 8000 N, direction only):",
    "the validator said PASS, but the run itself ended with exit 2 on the separate",
    "yield gate, which applies to an elastic material: the elastic peak stress",
    "there (2426 MPa) was above the yield (215 MPa). The words 'Result NOT TRUSTED'",
    "are read from run.py; the test did not capture them.")
NOTE_BAR = _note(
    "Note (measured in coarse Smoke tests, 10 mm tet mesh, one bar, direction only):",
    "with the guided tag constraint, a fully clamped end, the validator FAILED a",
    "block that was judged correct (bilinear: -0.595% against the provisional 0.10%;",
    "finite strain: uniformity identity 0.67 against 1e-5). The cause is believed",
    "to be the clamp (inferred, not proven); a finer mesh was not tried.")
NOTE_LE10 = _note(
    "Note, qualifying 'fails loudly' above: it fails loudly only for a point farther",
    "than 1 mm from a node (the 1 mm limit is read from validation.py, not measured);",
    "a point within 1 mm is accepted silently as the nearest node. Measured in one",
    "Smoke test on a stand-in beam run (a corner node; not the LE10 plate, which was",
    "not run): a point 0.4 mm off the node passed. Exactly 1 mm was not tried.")
NOTE_INC = _note(
    "Note (measured on one mesh pair, direction only): the result depends on the",
    "mesh. A coarse mesh can FAIL this provisional check: 4 mm passed (+1.6% against",
    "the provisional 5%), 6 mm failed (-11.1%).")
ALL_NOTES = (NOTE_LD, NOTE_BAR, NOTE_LE10, NOTE_INC)


def _marker(note):
    return note.splitlines()[0]


class NotesOnForceEntries(Force):
    def check(self, answers, own):
        path, text = self.run_setup(answers)
        after = text.split("Which known-answer check?", 1)[1]
        for note in ALL_NOTES:
            if note in own:
                self.assertEqual(after.count(note), 1, note)
            else:
                self.assertNotIn(_marker(note), text, note)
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
                self.assertNotIn(_marker(note), text, note)
        return path

    def test_entry_10_carries_the_one_millimetre_note_only(self):
        path = self.check(self.le10_answers(), (NOTE_LE10,))
        config = self.headless_config(le10_block(), None)
        self.assertEqual(path.read_bytes(), self.headless_bytes(config))

    def test_entry_11_carries_the_mesh_note_only(self):
        path = self.check(self.inc_answers(), (NOTE_INC,))
        config = self.headless_config(increment_block("control"), {"plasticity": True}, PLASTIC_NAME)
        self.assertEqual(path.read_bytes(), self.headless_bytes(config))


HEAD_2F4BC58_BYTES = {
    # SHA-256 of the menu-written run_config.py for the scripted answers below, measured at commit
    # 2f4bc58 (the state before chunk 8) in a git archive. Chunk 8a changes note text only.
    "entry 7": "119f0fd8131fe5a110abccc0615474a4f5ff58dc7d94b8c11e692b2c3e666428",
    "entry 8": "63d2b48a7c26afd9620b71ff74b77b36d6af1cccaa6dc30827ee4d24d7411aa1",
    "entry 9": "aa09453e0671e34251505eeafac49aadb82687180a3c8c91c141186dd79c0aab",
    "entry 10": "46526b9a4a4afc364bdbde6ce61c1eff7d31209e0ad336b4c0177a170aa4d41d",
    "entry 11 control": "9f25e7ae25749eae1dae08c6b3798cb185f3432cbed9eb4e9e94692968a819fb",
    "entry 11 plastic": "e243e7bfdd2c897c89c0644d93fd059c5d403e15ab3deae440f0eee96edc97bb",
}


class BytesWrittenUnchangedSince2f4bc58(Force, Slice):
    def test_menu_written_run_config_bytes_equal_the_ones_measured_at_2f4bc58(self):
        import hashlib
        cases = {
            "entry 7": self.ld_answers(),
            "entry 8": self.bar_answers("x", selection="plastic bar, small"),
            "entry 9": self.bar_answers("x", nlgeom="2", selection="plastic bar, finite"),
            "entry 10": self.le10_answers(),
            "entry 11 control": self.inc_answers(),
            "entry 11 plastic": self.inc_answers(role="2"),
        }
        self.assertEqual(set(cases), set(HEAD_2F4BC58_BYTES))
        for name, answers in cases.items():
            with self.subTest(entry=name):
                path, _ = self.run_setup(answers)
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), HEAD_2F4BC58_BYTES[name])


class NoNoteOnOlderEntries(Force):
    def test_entries_1_to_6_show_none_of_the_new_notes(self):
        from tests.test_known_answer_guided import BarPrescribedDisplacement
        _, text = self.run_setup(BarPrescribedDisplacement().answers())
        for note in ALL_NOTES:
            self.assertNotIn(_marker(note), text)


if __name__ == "__main__":
    unittest.main()
