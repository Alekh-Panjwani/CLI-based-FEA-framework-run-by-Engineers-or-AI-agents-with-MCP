"""
Menu batch "VALIDATION cases", chunks C2a (self-weight cases) and C2b (bar_prescribed_displacement):
the guided "Set up a run" can add a known-answer block to a FRESH run.

The trigger is the THIRD option of the existing last question, "Write this configuration?"; an old
answer sequence never reaches it. The block is checked by setup_config.validate_config and its text
comes from setup_config.validation_block_source, the same function the headless route uses, so the
guided run_config.py must equal the headless one byte for byte. The menu adds no rule: every refusal
here is a headless one.

Not driven here (owner visual check, PENDING): the look and wording of the new questions.

Run with:
    python -m unittest tests.test_known_answer_guided -v
"""

import importlib.util
import unittest

from core import prompts
from core.logging_setup import PipelineError
from tagging import setup_config, setup_run
from tests._scripted import typed
from tests.fixtures import specs
from tests.test_gravity_guided_setup import (
    FIXED_END, FORCE_Y, GRAVITY_MINUS_Y, GRAVITY_NO, NO_LOAD, SS304, TAIL, TAIL_NO_GRAVITY,
    new_run_answers)
from tests.test_setup_step_back import PRELUDE, SetupFixture

WRITE_WITH_CHECK = "3"          # the new third option of "Write this configuration?"
G_MINUS_Y = {"direction": [0, -1, 0], "g": 9810.0}
CANTILEVER = {"case": "cantilever_self_weight", "target": "LOAD_FACE"}
HANGING = {"case": "hanging_bar_self_weight"}


def _load(path):
    spec = importlib.util.spec_from_file_location("_t_known_answer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gravity_tail(*after_write_choice):
    """symmetry none, large deflection no, then the answers from the write question on."""
    return ["1", "1", *after_write_choice]


class GuidedKnownAnswerFixture(SetupFixture):
    def run_setup(self, answers, project=None):
        project = project or self.make_project()
        with typed(*answers) as (scripted, out):
            path = setup_run.setup_run(project)
        self.prompts = scripted.prompts
        self.assertEqual(scripted.remaining, [])
        return path, out.getvalue()

    def refused(self, answers):
        project = self.make_project()
        with typed(*answers) as (_, out), self.assertRaises(PipelineError) as raised:
            setup_run.setup_run(project)
        return str(raised.exception), out.getvalue(), project

    def headless_bytes(self, config):
        project = self.make_project()
        path = setup_config.write_run_from_config(project, "my_run", config)
        return path.read_bytes()

    def headless_problems(self, config):
        project = self.make_project()
        return setup_config.validate_config(project, "my_run", config)


class OldSequencesStayValid(GuidedKnownAnswerFixture):
    """The trigger consumes no input for an old sequence."""

    def test_the_new_option_is_last_and_nothing_else_moved(self):
        _, text = self.run_setup(new_run_answers(FORCE_Y, GRAVITY_NO, tail=TAIL_NO_GRAVITY))
        block = text.split("Write this configuration?", 1)[1]
        self.assertIn("1. Yes (default)", block)
        self.assertIn("2. No, cancel", block)
        self.assertIn("3. Add a known-answer check (VALIDATION case) first, then write", block)

    def test_default_and_typed_yes_write_the_same_bytes_with_no_validation_block(self):
        answers = new_run_answers(FORCE_Y, GRAVITY_NO, tail=TAIL_NO_GRAVITY[:-1])
        written = []
        for write in ("1", "", "yes", "Yes", "y"):
            with self.subTest(write=write):
                path, text = self.run_setup(answers + [write])
                written.append(path.read_bytes())
                self.assertNotIn("known-answer check?", text)
                self.assertNotIn("VALIDATION = ", path.read_text(encoding="utf-8"))
        self.assertEqual(len(set(written)), 1)

    def test_typed_no_and_n_still_cancel(self):
        answers = new_run_answers(FORCE_Y, GRAVITY_NO, tail=TAIL_NO_GRAVITY[:-1])
        for no in ("2", "no", "n"):
            with self.subTest(no=no):
                message, _, project = self.refused(answers + [no])
                self.assertIn("Cancelled. Nothing was written.", message)
                self.assert_nothing_written(project)

    def test_an_edit_does_not_offer_the_new_option(self):
        project = self.make_project()
        from tests import _project_builder as builder
        builder.write_run(project, "second")
        # edit: ten questions answered with Enter, then "Overwrite it?" 2 (yes), then the last
        # question, "Write this configuration?", with Enter
        with typed(*([""] * 10), "2", "") as (scripted, out):
            setup_run.setup_run(project, "second", edit=True)
        self.assertEqual(scripted.remaining, [])
        self.assertIn("Write this configuration?", out.getvalue())      # the edit reached the last question
        self.assertNotIn("known-answer check", out.getvalue())


class SelfWeightCases(GuidedKnownAnswerFixture):
    def answers(self, case, target_choices, *, load=NO_LOAD, gravity=GRAVITY_MINUS_Y, final="1"):
        return (PRELUDE + FIXED_END + load + gravity + [SS304] + gravity_tail(WRITE_WITH_CHECK)
                + [case] + target_choices + [final])

    def headless_config(self, block, loads=None):
        config = {"material": "ss304", "constraints": [{"target": "FIXED_END", "dof": [1, 2, 3]}],
                  "gravity": dict(G_MINUS_Y), "validation": block}
        if loads:
            config["loads"] = loads
        return config

    def test_cantilever_self_weight_equals_the_headless_file_byte_for_byte(self):
        # case 2; the free tip is the 2nd tag of the run (FIXED_END, LOAD_FACE)
        path, text = self.run_setup(self.answers("2", ["2"]))
        self.assertEqual(path.read_bytes(), self.headless_bytes(self.headless_config(CANTILEVER)))
        self.assertEqual(_load(path).VALIDATION, CANTILEVER)
        self.assertIn("This block will be written into run_config.py", text)

    def test_hanging_bar_with_and_without_a_target(self):
        path, _ = self.run_setup(self.answers("1", ["2"]))      # 1 = FIXED_END, 2 = LOAD_FACE
        block = {"case": "hanging_bar_self_weight", "target": "LOAD_FACE"}
        self.assertEqual(path.read_bytes(), self.headless_bytes(self.headless_config(block)))
        path, _ = self.run_setup(self.answers("1", ["3"]))      # 3 = None, leave it out
        self.assertEqual(path.read_bytes(), self.headless_bytes(self.headless_config(HANGING)))
        self.assertEqual(_load(path).VALIDATION, HANGING)

    def test_no_default_for_the_case_and_back_returns_to_the_write_question(self):
        # Enter on the case question is refused; /b from the case question reaches the write question
        # again, where "1" writes with no block.
        answers = (PRELUDE + FIXED_END + NO_LOAD + GRAVITY_MINUS_Y + [SS304]
                   + gravity_tail(WRITE_WITH_CHECK) + ["", "/b", "1"])
        path, text = self.run_setup(answers)
        self.assertIn("there is no default", text)
        self.assertNotIn("VALIDATION = ", path.read_text(encoding="utf-8"))

    def test_the_final_no_cancels_and_nothing_is_written(self):
        message, _, project = self.refused(self.answers("2", ["2"], final="2"))
        self.assertIn("Cancelled. Nothing was written.", message)
        self.assert_nothing_written(project)

    def test_a_self_weight_case_without_gravity_gives_the_headless_refusal(self):
        answers = (PRELUDE + FIXED_END + FORCE_Y + GRAVITY_NO + [SS304]
                   + ["1", "1", "1", WRITE_WITH_CHECK] + ["2", "2"])
        message, _, project = self.refused(answers)
        config = {"material": "ss304", "constraints": [{"target": "FIXED_END", "dof": [1, 2, 3]}],
                  "loads": [{"target": "LOAD_FACE", "type": "force", "vector": [0, -300, 0]}],
                  "validation": CANTILEVER}
        headless = self.headless_problems(config)
        self.assertTrue(headless)
        for problem in headless:
            self.assertIn(problem, message)
        self.assertIn("Nothing was written.", message)
        self.assert_nothing_written(project)

    def test_a_self_weight_case_with_a_force_load_gives_the_headless_refusal(self):
        answers = (PRELUDE + FIXED_END + FORCE_Y + GRAVITY_MINUS_Y + [SS304]
                   + gravity_tail(WRITE_WITH_CHECK) + ["2", "2"])
        message, _, project = self.refused(answers)
        config = self.headless_config(CANTILEVER, loads=[
            {"target": "LOAD_FACE", "type": "force", "vector": [0, -300, 0]}])
        headless = self.headless_problems(config)
        self.assertTrue(headless)
        for problem in headless:
            self.assertIn(problem, message)
        self.assert_nothing_written(project)

    def test_the_menu_cases_are_cases_the_headless_route_lists(self):
        for key, _ in [("hanging_bar_self_weight", 0), ("cantilever_self_weight", 0)]:
            self.assertIn(key, setup_config.VALIDATION_CASES)

    def test_the_wording_never_says_validated(self):
        _, text = self.run_setup(self.answers("2", ["2"]))
        self.assertNotIn("validated", text.lower())


class BarPrescribedDisplacement(GuidedKnownAnswerFixture):
    DISP = "6"                  # the "Prescribed displacement" role of a face
    BLOCK = {"case": "bar_prescribed_displacement", "delta": 0.1, "length": 400.0,
             "width": 20.0, "height": 20.0, "youngs_modulus": 193000.0}

    def answers(self, numbers=("0.1", "400", "20", "20", "193000"), *, final="1"):
        # FIXED_END fully fixed, LOAD_FACE driven +x by 0.1 mm, no gravity, ss304,
        # symmetry none, large deflection no, strain no, then the third write option
        return (PRELUDE + FIXED_END + [self.DISP, "1", "0.1"] + GRAVITY_NO + [SS304]
                + ["1", "1", "1", WRITE_WITH_CHECK] + ["3", *numbers, final])

    def headless_config(self, block):
        return {"material": "ss304",
                "constraints": [{"target": "FIXED_END", "dof": [1, 2, 3]},
                                {"target": "LOAD_FACE", "dof": [1], "value": 0.1}],
                "loads": [], "validation": block}

    def test_equals_the_headless_file_byte_for_byte(self):
        path, text = self.run_setup(self.answers())
        self.assertEqual(path.read_bytes(), self.headless_bytes(self.headless_config(self.BLOCK)))
        module = _load(path)
        self.assertEqual(module.VALIDATION, self.BLOCK)
        self.assertEqual(list(module.VALIDATION), list(self.BLOCK))      # key order is the headless one
        # (the strain question printed before this step says "not validated" of itself: not ours)
        self.assertNotIn("validated", text.lower().split("which known-answer check?", 1)[1])

    def test_the_numbers_are_written_as_typed_as_floats(self):
        # the menu returns floats, so "400" is written 400.0; a headless file that says 400 differs
        # in text only, which is why the byte comparison above uses the float form
        path, _ = self.run_setup(self.answers(("0.1", "400", "20", "20", "193000")))
        self.assertIn("'length': 400.0", path.read_text(encoding="utf-8"))

    def test_a_zero_delta_gives_the_headless_refusal(self):
        message, _, project = self.refused(self.answers(("0", "400", "20", "20", "193000")))
        headless = self.headless_problems(self.headless_config({**self.BLOCK, "delta": 0.0}))
        self.assertTrue(headless)
        for problem in headless:
            self.assertIn(problem, message)
        self.assertIn("Nothing was written.", message)
        self.assert_nothing_written(project)

    def test_a_not_a_number_width_gives_the_headless_refusal(self):
        message, _, project = self.refused(self.answers(("0.1", "400", "nan", "20", "193000")))
        headless = self.headless_problems(self.headless_config({**self.BLOCK, "width": float("nan")}))
        self.assertTrue(headless)
        for problem in headless:
            self.assertIn(problem, message)
        self.assert_nothing_written(project)

    def test_a_zero_modulus_is_asked_again_by_the_existing_number_prompt(self):
        path, text = self.run_setup(self.answers(("0.1", "400", "20", "20", "0", "193000")))
        self.assertEqual(_load(path).VALIDATION, self.BLOCK)
        self.assertIn("Must be greater than zero.", text)

    def test_the_case_without_a_prescribed_displacement_gives_the_headless_refusal(self):
        answers = (PRELUDE + FIXED_END + FORCE_Y + GRAVITY_NO + [SS304]
                   + ["1", "1", "1", WRITE_WITH_CHECK] + ["3", "0.1", "400", "20", "20", "193000"])
        message, _, project = self.refused(answers)
        config = {"material": "ss304", "constraints": [{"target": "FIXED_END", "dof": [1, 2, 3]}],
                  "loads": [{"target": "LOAD_FACE", "type": "force", "vector": [0, -300, 0]}],
                  "validation": self.BLOCK}
        headless = self.headless_problems(config)
        self.assertTrue(headless)
        for problem in headless:
            self.assertIn(problem, message)
        self.assert_nothing_written(project)

    def test_back_during_the_numbers_returns_to_the_write_question_and_the_final_no_cancels(self):
        # the numbers are ONE chain step: /b during them returns to "Write this configuration?"
        answers = self.answers(("0.1", "/b"))[:-1]            # drop the final answer, then go on
        answers += [WRITE_WITH_CHECK, "3", "0.1", "400", "20", "20", "193000", "1"]
        path, text = self.run_setup(answers)
        self.assertEqual(_load(path).VALIDATION, self.BLOCK)
        self.assertEqual(text.count("Write this configuration?\n"), 2)
        message, _, project = self.refused(self.answers(final="2"))
        self.assertIn("Cancelled. Nothing was written.", message)
        self.assert_nothing_written(project)

    def test_the_bar_case_is_a_case_the_headless_route_lists(self):
        self.assertIn("bar_prescribed_displacement", setup_config.VALIDATION_CASES)


if __name__ == "__main__":
    unittest.main()
