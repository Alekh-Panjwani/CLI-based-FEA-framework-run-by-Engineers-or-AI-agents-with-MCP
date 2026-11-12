"""
Menu batch M-2 slice B: the guided known-answer step gains cantilever_large_deflection (7th entry),
bar_bilinear_plastic (8th) and bar_plastic_finite_strain (9th), appended after cantilever_udl.

Same contract as the earlier entries: the block is checked by setup_config.validate_config and written by
setup_config.validation_block_source, so the guided run_config.py equals the headless one byte for byte.
The menu has no rule of its own: the ANALYSIS requirement of each case (large deflection / plasticity) and
the force-vs-load check are the headless ones, with the headless text. bar_bilinear_plastic with large
deflection on is NOT refused headless (its validator ends INCONCLUSIVE), so the menu writes it like headless
and prints that warning. Key order: case, target, direction, force, length, width, height, then axis
(cantilever_large_deflection only). tolerance and body_target are not asked.

The labels of entries 8 and 9 start "plastic bar, ..." (not "bar_...") so that no typed prefix of an older
entry changes meaning; a test compares every prefix of every old label before and after.

Not driven here (owner visual check, PENDING): the look and wording of the new questions.

Run with:
    python -m unittest tests.test_known_answer_force_cases -v
"""

import unittest

from core.materials import material_loader
from tagging import setup_config
from tests.test_gravity_guided_setup import FIXED_END, FORCE_Y, GRAVITY_NO, SS304
from tests.test_known_answer_beam_cases import listed_entries
from tests.test_known_answer_guided import (
    BarPrescribedDisplacement, GuidedKnownAnswerFixture, WRITE_WITH_CHECK, _load)
from tests.test_setup_step_back import PRELUDE

PLASTIC_NAME = "benchmark_plastic_finite_strain"
PLASTIC = str(material_loader.available_materials().index(PLASTIC_NAME) + 1)
LD, BILINEAR, FINITE = "7", "8", "9"
TIP, AXIS_Y, AXIS_X = "2", "2", "1"     # tags sorted FIXED_END, LOAD_FACE; axis choices x, y, z
NUMBERS = ("-300", "400", "20", "20")


def ld_block(**changes):
    block = {"case": "cantilever_large_deflection", "target": "LOAD_FACE", "direction": 1,
             "force": -300.0, "length": 400.0, "width": 20.0, "height": 20.0, "axis": 0}
    block.update(changes)
    return block


def bar_block(case, **changes):
    block = {"case": case, "target": "LOAD_FACE", "direction": 1, "force": -300.0,
             "length": 400.0, "width": 20.0, "height": 20.0}
    block.update(changes)
    return block


class Force(GuidedKnownAnswerFixture):
    def ld_answers(self, nlgeom="2", numbers=NUMBERS, case=LD, tip=TIP, axis=AXIS_Y, length_axis="1",
                   final="1", material=SS304):
        # elastic material: symmetry none, large deflection yes/no (2/1), strain no, then the third option
        return (PRELUDE + FIXED_END + FORCE_Y + GRAVITY_NO + [material] + ["1", nlgeom, "1", WRITE_WITH_CHECK]
                + [case, tip, axis, *numbers, length_axis, final])

    def bar_answers(self, case, nlgeom="1", numbers=NUMBERS, tip=TIP, axis=AXIS_Y, final="1",
                    material=PLASTIC, selection=None):
        # plastic material: symmetry none, large deflection (1 = no, 2 = yes); no strain question
        tail = ["1", nlgeom, WRITE_WITH_CHECK] if material == PLASTIC else ["1", nlgeom, "1", WRITE_WITH_CHECK]
        return (PRELUDE + FIXED_END + FORCE_Y + GRAVITY_NO + [material] + tail
                + [selection or case, tip, axis, *numbers, final])

    def headless_config(self, block, analysis, material="ss304"):
        config = {"material": material,
                  "constraints": [{"target": "FIXED_END", "dof": [1, 2, 3]}],
                  "loads": [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -300.0, 0.0]}],
                  "validation": block}
        if analysis:
            config["analysis"] = analysis
        return config

    def assert_headless_text_in(self, message, config):
        headless = self.headless_problems(config)
        self.assertTrue(headless)
        self.assertTrue(any(problem in message for problem in headless), (message, headless))
        self.assertIn("REFUSED", message)
        self.assertIn("Nothing was written.", message)


class Entries(Force):
    def test_the_three_entries_are_appended_in_this_order_after_the_six(self):
        _, text = self.run_setup(self.ld_answers())
        keys = [key for _, key in listed_entries(text)]
        # CHANGED ON PURPOSE (M-2 slice C): entries 7-9 asserted as before, but as keys[6:9]; 10 and 11
        # (asserted in tests/test_known_answer_validation_block_cases.py) follow them.
        self.assertEqual(keys[6:9], ["cantilever_large_deflection", "bar_bilinear_plastic",
                                     "bar_plastic_finite_strain"])
        self.assertEqual(len(keys), 11)
        for case in keys[6:]:
            self.assertIn(case, setup_config.VALIDATION_CASES)

    def test_every_typed_prefix_of_every_old_label_resolves_as_it_did_with_six_entries(self):
        # ask_choice: an exact label or a label prefix; one match picks, several are ambiguous. For each
        # prefix of each of the six old labels the a prefix that picked one of the six entries must pick the
        # same one among the nine; one that was already ambiguous (for example "c") stays ambiguous.
        _, text = self.run_setup(self.ld_answers())
        labels = [label.lower() for label, _ in listed_entries(text)]
        self.assertEqual(len(labels), 11)   # CHANGED ON PURPOSE (M-2 slice C): nine became eleven
        old = labels[:6]
        checked = 0
        for label in old:
            for end in range(1, len(label) + 1):
                prefix = label[:end]
                before = [i for i, other in enumerate(old) if other == prefix or other.startswith(prefix)]
                after = [i for i, other in enumerate(labels) if other == prefix or other.startswith(prefix)]
                if len(before) == 1:
                    self.assertEqual(after, before, prefix)       # a prefix that picked an entry still does
                else:
                    self.assertGreater(len(after), 1, prefix)     # one that was ambiguous still is
                checked += 1
        self.assertGreater(checked, 200)

    def test_typed_names_pick_the_new_entries_and_bar_still_picks_the_old_one(self):
        path, _ = self.run_setup(self.bar_answers("x", selection="plastic bar, small"))
        self.assertEqual(_load(path).VALIDATION["case"], "bar_bilinear_plastic")
        path, _ = self.run_setup(self.bar_answers("x", nlgeom="2", selection="plastic bar, finite"))
        self.assertEqual(_load(path).VALIDATION["case"], "bar_plastic_finite_strain")
        path, _ = self.run_setup(self.ld_answers(case="cantilever_large"))
        self.assertEqual(_load(path).VALIDATION["case"], "cantilever_large_deflection")
        # the old typed prefixes still reach bar_prescribed_displacement (not ambiguous), and the old
        # scripted answer sequence with the digit 3 is untouched
        old = BarPrescribedDisplacement()
        for typed_case in ("bar_", "bar", "b", "bar_p", "3"):
            with self.subTest(typed=typed_case):
                answers = old.answers()
                answers[answers.index("3", len(answers) - 7)] = typed_case
                path, _ = self.run_setup(answers)
                self.assertEqual(_load(path).VALIDATION["case"], "bar_prescribed_displacement")


class LargeDeflection(Force):
    def test_equals_the_headless_file_byte_for_byte_with_the_key_order(self):
        path, text = self.run_setup(self.ld_answers())
        config = self.headless_config(ld_block(), {"nlgeom": True})
        self.assertEqual(path.read_bytes(), self.headless_bytes(config))
        module = _load(path)
        self.assertEqual(module.VALIDATION, ld_block())
        self.assertEqual(list(module.VALIDATION), ["case", "target", "direction", "force", "length",
                                                   "width", "height", "axis"])
        self.assertIs(type(module.VALIDATION["direction"]), int)
        self.assertIs(type(module.VALIDATION["axis"]), int)
        self.assertNotIn("tolerance", module.VALIDATION)
        self.assertIn("This block will be written into run_config.py", text)

    def test_the_two_axes_are_asked_and_written_as_ints(self):
        for direction_choice, length_choice, direction, axis in (("1", "3", 0, 2), ("3", "2", 2, 1)):
            with self.subTest(direction=direction, axis=axis):
                load = ["3", direction_choice, "-300", "1"]
                answers = (PRELUDE + FIXED_END + load + GRAVITY_NO + [SS304] + ["1", "2", "1", WRITE_WITH_CHECK]
                           + [LD, TIP, direction_choice, *NUMBERS, length_choice, "1"])
                path, _ = self.run_setup(answers)
                block = _load(path).VALIDATION
                self.assertEqual((block["direction"], block["axis"]), (direction, axis))
                self.assertIs(type(block["direction"]), int)
                self.assertIs(type(block["axis"]), int)

    def test_a_run_without_large_deflection_is_refused_with_the_headless_text(self):
        message, _, project = self.refused(self.ld_answers(nlgeom="1"))
        self.assert_headless_text_in(message, self.headless_config(ld_block(), None))
        self.assertIn("only meaningful with large deflection switched on", message)
        self.assert_nothing_written(project)

    def test_a_wrong_force_is_refused_with_the_headless_text(self):
        message, _, project = self.refused(self.ld_answers(numbers=("-250", "400", "20", "20")))
        self.assert_headless_text_in(message, self.headless_config(ld_block(force=-250.0), {"nlgeom": True}))
        self.assertIn("disagrees with the load actually applied", message)
        self.assert_nothing_written(project)

    def test_a_force_on_the_wrong_axis_is_refused(self):
        message, _, project = self.refused(self.ld_answers(axis=AXIS_X))
        self.assertIn("REFUSED", message)
        self.assert_nothing_written(project)

    def test_the_wording_never_says_validated_and_names_the_requirement(self):
        _, text = self.run_setup(self.ld_answers())
        after = text.split("Which known-answer check?", 1)[1]
        self.assertNotIn("validated", after.lower())
        self.assertIn("Needs large deflection switched on", after)
        self.assertIn("shortening", after)

    def test_back_step_and_final_no(self):
        message, _, project = self.refused(self.ld_answers(final="2"))
        self.assertIn("Cancelled. Nothing was written.", message)
        self.assert_nothing_written(project)


class BilinearPlastic(Force):
    def test_equals_the_headless_file_byte_for_byte_with_the_key_order(self):
        path, text = self.run_setup(self.bar_answers("bar_bilinear_plastic", selection=BILINEAR))
        config = self.headless_config(bar_block("bar_bilinear_plastic"), {"plasticity": True}, PLASTIC_NAME)
        self.assertEqual(path.read_bytes(), self.headless_bytes(config))
        module = _load(path)
        self.assertEqual(list(module.VALIDATION), ["case", "target", "direction", "force", "length",
                                                   "width", "height"])
        self.assertIs(type(module.VALIDATION["direction"]), int)
        self.assertNotIn("body_target", module.VALIDATION)
        self.assertIn("This block will be written into run_config.py", text)

    def test_large_deflection_on_is_written_like_headless_and_the_warning_is_printed(self):
        # headless does NOT refuse bar_bilinear_plastic with nlgeom on (the validator ends INCONCLUSIVE),
        # so the menu adds no refusal; it prints the warning
        path, text = self.run_setup(self.bar_answers("bar_bilinear_plastic", nlgeom="2", selection=BILINEAR))
        config = self.headless_config(bar_block("bar_bilinear_plastic"),
                                      {"plasticity": True, "nlgeom": True}, PLASTIC_NAME)
        self.assertEqual(self.headless_problems(config), [])
        self.assertEqual(path.read_bytes(), self.headless_bytes(config))
        after = text.split("Which known-answer check?", 1)[1]
        self.assertIn("is NOT refused when large deflection is also on", after)
        self.assertIn("INCONCLUSIVE, never PASS", after)
        self.assertIn("Large deflection IS on for this run: the check will end INCONCLUSIVE.", after)

    def test_the_extra_warning_line_is_not_printed_when_large_deflection_is_off(self):
        _, text = self.run_setup(self.bar_answers("bar_bilinear_plastic", selection=BILINEAR))
        self.assertIn("INCONCLUSIVE, never PASS", text)      # the general note is always there
        self.assertNotIn("Large deflection IS on for this run", text)

    def test_an_elastic_material_run_is_refused_with_the_headless_text(self):
        message, _, project = self.refused(self.bar_answers("bar_bilinear_plastic", material=SS304,
                                                            selection=BILINEAR))
        self.assert_headless_text_in(message, self.headless_config(bar_block("bar_bilinear_plastic"), None))
        self.assertIn("only meaningful with plasticity switched on", message)
        self.assert_nothing_written(project)

    def test_a_wrong_force_is_refused_with_the_headless_text(self):
        message, _, project = self.refused(self.bar_answers(
            "bar_bilinear_plastic", numbers=("-250", "400", "20", "20"), selection=BILINEAR))
        self.assert_headless_text_in(message, self.headless_config(
            bar_block("bar_bilinear_plastic", force=-250.0), {"plasticity": True}, PLASTIC_NAME))
        self.assertIn("disagrees with the load actually applied", message)
        self.assert_nothing_written(project)

    def test_the_text_names_the_control_run_note_and_no_sibling_is_written(self):
        path, text = self.run_setup(self.bar_answers("bar_bilinear_plastic", selection=BILINEAR))
        after = text.split("Which known-answer check?", 1)[1]
        self.assertIn("each set up by its own guided setup", after)
        self.assertNotIn("control_run", path.read_text(encoding="utf-8"))
        self.assertNotIn("validated", after.lower())

    def test_back_step_and_final_no(self):
        message, _, project = self.refused(self.bar_answers("x", final="2", selection=BILINEAR))
        self.assertIn("Cancelled. Nothing was written.", message)
        self.assert_nothing_written(project)


class FiniteStrain(Force):
    def test_equals_the_headless_file_byte_for_byte_and_body_target_is_not_written(self):
        path, text = self.run_setup(self.bar_answers("bar_plastic_finite_strain", nlgeom="2", selection=FINITE))
        config = self.headless_config(bar_block("bar_plastic_finite_strain"),
                                      {"plasticity": True, "nlgeom": True}, PLASTIC_NAME)
        self.assertEqual(path.read_bytes(), self.headless_bytes(config))
        module = _load(path)
        self.assertEqual(list(module.VALIDATION), ["case", "target", "direction", "force", "length",
                                                   "width", "height"])
        self.assertNotIn("body_target", module.VALIDATION)
        self.assertIs(type(module.VALIDATION["direction"]), int)

    def test_the_body_target_tag_is_explained_in_the_entry_text(self):
        _, text = self.run_setup(self.bar_answers("bar_plastic_finite_strain", nlgeom="2", selection=FINITE))
        after = text.split("Which known-answer check?", 1)[1]
        self.assertIn("body_target", after)
        self.assertIn("default BODY", after)
        self.assertIn("otherwise it uses every", after)
        self.assertIn("each set up by its own guided setup", after)
        self.assertNotIn("INCONCLUSIVE, never PASS", after)    # the small-strain warning is not for this entry

    def test_plasticity_without_large_deflection_is_refused_with_the_headless_text(self):
        message, _, project = self.refused(self.bar_answers("bar_plastic_finite_strain", nlgeom="1",
                                                            selection=FINITE))
        self.assert_headless_text_in(message, self.headless_config(
            bar_block("bar_plastic_finite_strain"), {"plasticity": True}, PLASTIC_NAME))
        self.assertIn("BOTH plasticity and large deflection switched on", message)
        self.assert_nothing_written(project)

    def test_an_elastic_material_run_with_large_deflection_is_refused_with_the_headless_text(self):
        message, _, project = self.refused(self.ld_answers(case=FINITE))
        self.assert_headless_text_in(message, self.headless_config(
            bar_block("bar_plastic_finite_strain"), {"nlgeom": True}))
        self.assert_nothing_written(project)

    def test_a_wrong_force_is_refused_with_the_headless_text(self):
        message, _, project = self.refused(self.bar_answers(
            "bar_plastic_finite_strain", nlgeom="2", numbers=("-250", "400", "20", "20"), selection=FINITE))
        self.assert_headless_text_in(message, self.headless_config(
            bar_block("bar_plastic_finite_strain", force=-250.0),
            {"plasticity": True, "nlgeom": True}, PLASTIC_NAME))
        self.assert_nothing_written(project)

    def test_back_step_and_final_no(self):
        message, _, project = self.refused(self.bar_answers("x", nlgeom="2", final="2", selection=FINITE))
        self.assertIn("Cancelled. Nothing was written.", message)
        self.assert_nothing_written(project)


if __name__ == "__main__":
    unittest.main()
