"""
Menu batch M-2 slice A: the guided known-answer step gains cantilever_end_load (5th entry) and
cantilever_udl (6th entry), appended after the plastic large-deflection entry.

Same contract as the earlier entries: the block is checked by setup_config.validate_config and written by
setup_config.validation_block_source, so the guided run_config.py equals the headless one byte for byte.
The menu has no rule of its own. direction is an int from a choice question (never a float, or the headless
force-vs-load check is silently skipped); the udl case asks expected_sign.
Key order of both blocks: case, target, direction, force|pressure, length, width, height, then
expected_sign (udl only). tolerance is not asked.

Not driven here (owner visual check, PENDING): the look and wording of the new questions.

Run with:
    python -m unittest tests.test_known_answer_beam_cases -v
"""

import ast
import inspect
import unittest

from core.logging_setup import PipelineError
from tagging import setup_config, setup_run
from tests.test_gravity_guided_setup import FIXED_END, FORCE_Y, GRAVITY_NO, GRAVITY_MINUS_Y, NO_LOAD, SS304
from tests.test_known_answer_guided import GuidedKnownAnswerFixture, WRITE_WITH_CHECK, _load
from tests.test_setup_step_back import PRELUDE

END_LOAD, UDL = "5", "6"
TIP, AXIS_Y, AXIS_X = "2", "2", "1"            # tags sorted: FIXED_END, LOAD_FACE; axis choices x, y, z
PRESSURE_LOAD = ["4", ""]                      # pressure, default 0.1 MPa
SIGN_PLUS, SIGN_MINUS = "1", "2"
TAIL = ["1", "1", "1"]                         # symmetry none, large deflection no, strain no


def end_block(**changes):
    block = {"case": "cantilever_end_load", "target": "LOAD_FACE", "direction": 1, "force": -300.0,
             "length": 400.0, "width": 20.0, "height": 20.0}
    block.update(changes)
    return block


def udl_block(**changes):
    block = {"case": "cantilever_udl", "target": "LOAD_FACE", "direction": 1, "pressure": 0.1,
             "length": 400.0, "width": 20.0, "height": 20.0, "expected_sign": -1}
    block.update(changes)
    return block


class Beam(GuidedKnownAnswerFixture):
    def end_answers(self, case=END_LOAD, tip=TIP, axis=AXIS_Y, numbers=("-300", "400", "20", "20"),
                    final="1", load=FORCE_Y):
        return (PRELUDE + FIXED_END + load + GRAVITY_NO + [SS304] + TAIL + [WRITE_WITH_CHECK]
                + [case, tip, axis, *numbers, final])

    def udl_answers(self, tip=TIP, axis=AXIS_Y, numbers=("0.1", "400", "20", "20"), sign=SIGN_MINUS,
                    final="1", load=PRESSURE_LOAD, gravity=GRAVITY_NO, tail=("1", "1")):
        return (PRELUDE + FIXED_END + load + gravity + [SS304] + list(tail) + [WRITE_WITH_CHECK]
                + [UDL, tip, axis, *numbers, sign, final])

    def headless_config(self, block, load=None, **extra):
        load = load or {"target": "LOAD_FACE", "type": "force", "vector": [0.0, -300.0, 0.0]}
        return {"material": "ss304", "constraints": [{"target": "FIXED_END", "dof": [1, 2, 3]}],
                "loads": [load], "validation": block, **extra}

    PRESSURE = {"target": "LOAD_FACE", "type": "pressure", "magnitude": 0.1}


def listed_entries(text):
    """(label, case key) of every line of the printed "Which known-answer check?" list. The label is what
    a typed prefix is matched against (ask_choice); the key is the VALIDATION case the line stands for:
    the label itself for entries 1-7, the case name inside the label for the two bar entries (M-2 slice B)."""
    listing = text.split("Which known-answer check?", 1)[1].split("Which tag", 1)[0]
    found = []
    for line in listing.splitlines():
        if ". " not in line or "  -  " not in line:
            continue
        label = line.split(". ", 1)[1].replace(" (default)", "").strip()
        key = next(case for case in sorted(setup_config.VALIDATION_CASES, key=len, reverse=True)
                   if case in label)
        found.append((label, key))
    return found


class Entries(Beam):
    def cases(self):
        _, text = self.run_setup(self.end_answers())
        return [key for _, key in listed_entries(text)]

    def test_entries_1_to_4_are_the_same_and_5_6_are_the_new_ones(self):
        # CHANGED ON PURPOSE (M-2 slice B): the list now has nine entries; entries 1-6 are asserted
        # exactly as before (same cases, same order), 7-9 are the slice B cases appended after them.
        self.assertEqual(self.cases()[:6], [
            "hanging_bar_self_weight", "cantilever_self_weight", "bar_prescribed_displacement",
            "cantilever_plastic_large_deflection", "cantilever_end_load", "cantilever_udl"])
        self.assertEqual(self.cases()[6:9], [
            "cantilever_large_deflection", "bar_bilinear_plastic", "bar_plastic_finite_strain"])
        # CHANGED ON PURPOSE (M-2 slice C): entries 10 and 11 are appended after the nine.
        self.assertEqual(self.cases()[9:], ["nafems_le10", "cantilever_plastic_increment"])
        for case in self.cases():
            self.assertIn(case, setup_config.VALIDATION_CASES)

    def test_typed_prefixes_of_the_older_cases_still_resolve(self):
        # CHANGED ON PURPOSE (M-2 slice B): the same six prefixes and expected cases as before, but now
        # matched the way ask_choice does (against the printed LABEL, over all nine entries). "bar_"
        # still picks bar_prescribed_displacement only because the labels of the two new bar entries
        # do not start with "bar_". "cantilever_" alone was ambiguous before and stays so.
        entries = listed_entries(setup_run_text(self))
        self.assertEqual(len(entries), 11)   # CHANGED ON PURPOSE (M-2 slice C): nine became eleven
        for prefix, expected in (("hanging", "hanging_bar_self_weight"),
                                 ("cantilever_self", "cantilever_self_weight"),
                                 ("bar_", "bar_prescribed_displacement"),
                                 ("cantilever_plastic", "cantilever_plastic_large_deflection"),
                                 ("cantilever_e", "cantilever_end_load"),
                                 ("cantilever_u", "cantilever_udl")):
            matches = [key for label, key in entries if label.lower().startswith(prefix)]
            self.assertEqual(matches, [expected], prefix)

    def test_typed_case_names_pick_the_new_entries(self):
        path, _ = self.run_setup(self.end_answers(case="cantilever_end_load"))
        self.assertEqual(_load(path).VALIDATION["case"], "cantilever_end_load")
        path, _ = self.run_setup(self.udl_answers())
        self.assertEqual(_load(path).VALIDATION["case"], "cantilever_udl")


def setup_run_text(test):
    _, text = test.run_setup(test.end_answers())
    return text


class EndLoad(Beam):
    def test_equals_the_headless_file_byte_for_byte_with_the_key_order(self):
        path, text = self.run_setup(self.end_answers())
        self.assertEqual(path.read_bytes(), self.headless_bytes(self.headless_config(end_block())))
        module = _load(path)
        self.assertEqual(list(module.VALIDATION), ["case", "target", "direction", "force", "length",
                                                   "width", "height"])
        self.assertIs(type(module.VALIDATION["direction"]), int)
        self.assertNotIn("expected_sign", module.VALIDATION)
        self.assertIn("This block will be written into run_config.py", text)

    def test_the_axis_is_an_int_for_every_choice(self):
        for choice, value in (("1", 0), ("2", 1), ("3", 2)):
            with self.subTest(choice=choice):
                load = ["3", choice, "-300", "1"]
                path, _ = self.run_setup(self.end_answers(axis=choice, load=load))
                direction = _load(path).VALIDATION["direction"]
                self.assertIs(type(direction), int)
                self.assertEqual(direction, value)

    def test_a_wrong_force_is_refused_with_the_headless_text(self):
        message, _, project = self.refused(self.end_answers(numbers=("-250", "400", "20", "20")))
        headless = self.headless_problems(self.headless_config(end_block(force=-250.0)))
        self.assertTrue(headless)
        for problem in headless:
            if problem in message:
                break
        else:
            self.fail(f"no headless problem in the menu refusal: {message!r} vs {headless!r}")
        self.assertIn("REFUSED", message)
        self.assertIn("Nothing was written.", message)
        self.assert_nothing_written(project)

    def test_a_force_on_the_wrong_axis_is_refused(self):
        message, _, _ = self.refused(self.end_answers(axis=AXIS_X))
        self.assertIn("REFUSED", message)

    def test_back_step_and_final_no(self):
        message, _, project = self.refused(self.end_answers(final="2"))
        self.assertIn("Cancelled. Nothing was written.", message)
        self.assert_nothing_written(project)

    def test_gravity_with_the_block_gets_the_headless_text(self):
        # N4: gravity run + end_load block -> the shared pairing rule's exact text
        answers = (PRELUDE + FIXED_END + NO_LOAD + GRAVITY_MINUS_Y + [SS304] + ["1", "1", WRITE_WITH_CHECK]
                   + [END_LOAD, TIP, AXIS_Y, "-300", "400", "20", "20", "1"])
        message, _, _ = self.refused(answers)
        config = {"material": "ss304", "constraints": [{"target": "FIXED_END", "dof": [1, 2, 3]}],
                  "gravity": {"direction": [0, -1, 0], "g": 9810.0}, "validation": end_block()}
        added = [p for p in self.headless_problems(config)
                 if "cantilever_end_load" in p or "VALIDATION" in p or "GRAVITY" in p]
        self.assertTrue(added)
        self.assertTrue(any(p in message for p in added), (message, added))


class Udl(Beam):
    def test_equals_the_headless_file_byte_for_byte_with_the_key_order(self):
        path, _ = self.run_setup(self.udl_answers())
        config = self.headless_config(udl_block(), load=self.PRESSURE)
        self.assertEqual(path.read_bytes(), self.headless_bytes(config))
        module = _load(path)
        self.assertEqual(list(module.VALIDATION), ["case", "target", "direction", "pressure", "length",
                                                   "width", "height", "expected_sign"])
        self.assertIs(type(module.VALIDATION["direction"]), int)
        self.assertIs(type(module.VALIDATION["expected_sign"]), int)
        self.assertEqual(module.VALIDATION["expected_sign"], -1)
        self.assertNotIn("tolerance", module.VALIDATION)

    def test_expected_sign_is_asked_and_has_no_default(self):
        # Enter is refused and asked again; only a real answer writes the block
        answers = self.udl_answers()
        index = len(answers) - 2                  # the sign answer
        answers = answers[:index] + ["", answers[index], answers[index + 1]]
        path, text = self.run_setup(answers)
        self.assertIn("Enter 1 to 2", text)
        self.assertEqual(_load(path).VALIDATION["expected_sign"], -1)

    def test_the_two_signs_are_written(self):
        path, _ = self.run_setup(self.udl_answers(sign=SIGN_PLUS))
        self.assertEqual(_load(path).VALIDATION["expected_sign"], 1)

    def test_a_wrong_pressure_is_refused_with_the_headless_text(self):
        message, _, project = self.refused(self.udl_answers(numbers=("0.2", "400", "20", "20")))
        headless = self.headless_problems(
            self.headless_config(udl_block(pressure=0.2), load=self.PRESSURE))
        self.assertTrue(headless)
        self.assertTrue(any(p in message for p in headless), (message, headless))
        self.assert_nothing_written(project)

    def test_a_force_load_with_the_udl_block_is_refused_like_headless(self):
        # D16 closed in part (loop 2026-11-05_headless-udl-refusal, D2): menu = headless. A udl block on a run
        # with a FORCE load and no pressure load is refused, with the headless text (absent load, not a
        # magnitude disagreement); the menu inherits it from setup_config.validate_config.
        headless = self.headless_problems(self.headless_config(udl_block()))
        self.assertTrue(headless)
        message, _, project = self.refused(self.udl_answers(load=FORCE_Y, tail=TAIL))
        self.assertTrue(any(p in message for p in headless), (message, headless))
        self.assertIn("has no pressure load to check against", message)
        self.assertIn("load type(s) present: force", message)
        self.assertIn("0.1 MPa", message)
        self.assertNotIn("disagrees with the load actually applied", message)
        self.assert_nothing_written(project)

    def test_gravity_with_the_block_gets_the_headless_text(self):
        answers = self.udl_answers(load=NO_LOAD, gravity=GRAVITY_MINUS_Y, tail=["1", "1"])
        message, _, _ = self.refused(answers)
        self.assertIn("REFUSED", message)

    def test_back_step_and_final_no(self):
        message, _, project = self.refused(self.udl_answers(final="2"))
        self.assertIn("Cancelled. Nothing was written.", message)
        self.assert_nothing_written(project)


class Source(unittest.TestCase):
    def test_direction_is_never_asked_with_ask_number(self):
        tree = ast.parse(inspect.getsource(setup_run))
        beam = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_beam_block")
        text = ast.unparse(beam)
        self.assertIn("int(axis)", text)
        self.assertNotIn("float(axis)", text)
        for call in (n for n in ast.walk(beam) if isinstance(n, ast.Call)):
            if getattr(call.func, "id", "") == "ask_number":
                self.assertNotIn("direction", ast.unparse(call))


if __name__ == "__main__":
    unittest.main()
