"""
Menu batch M-2 slice C: the guided known-answer step gains nafems_le10 (10th entry) and
cantilever_plastic_increment (11th entry), appended after bar_plastic_finite_strain.

Same contract as the earlier entries: the block is checked by setup_config.validate_config (which calls the
shared rule solving.validation_block_options, id VALIDATION_BLOCK_INVALID, and the ANALYSIS requirement) and
written by setup_config.validation_block_source, so the guided run_config.py equals the headless one byte for
byte, and every refusal carries the headless text. The menu has no rule of its own. Only the keys the
validators read are asked (tolerance is not asked); no geometry, mesh or sibling-run check exists at setup and
the entry text says so.

The label of entry 11 starts "plastic cantilever, ..." (not "cantilever_plastic_...") so the typed prefix
"cantilever_plastic" keeps picking entry 4; a test compares every prefix of every older label before and after.

Not driven here (owner visual check, PENDING): the look and wording of the new questions.

Run with:
    python -m unittest tests.test_known_answer_validation_block_cases -v
"""

import unittest

from core.materials import material_loader
from solving import validation_block_options
from tagging import setup_config
from tests.test_gravity_guided_setup import FIXED_END, FORCE_Y, GRAVITY_NO, SS304
from tests.test_known_answer_beam_cases import listed_entries
from tests.test_known_answer_guided import GuidedKnownAnswerFixture, WRITE_WITH_CHECK, _load
from tests.test_setup_step_back import PRELUDE

PLASTIC_NAME = "benchmark_plastic_finite_strain"
PLASTIC = str(material_loader.available_materials().index(PLASTIC_NAME) + 1)
LE10, INCREMENT = "10", "11"
TIP = "2"                                  # tags sorted FIXED_END, LOAD_FACE
CONTROL, PLASTIC_ROLE = "1", "2"
COMPONENTS = ("xx", "yy", "zz", "xy", "yz", "zx")
POINT = ("2000", "0", "300")
DIMENSIONS = ("400", "20", "20")


def le10_block(**changes):
    block = {"case": "nafems_le10", "point": [2000.0, 0.0, 300.0], "component": "yy", "reference": -5.38}
    block.update(changes)
    return block


def increment_block(role="control", **changes):
    block = {"case": "cantilever_plastic_increment", "role": role, "target": "LOAD_FACE", "length": 400.0,
             "width": 20.0, "height": 20.0, "station": 20.0, "slab_half_width": 3.5}
    if role == "plastic":
        block["control_run"] = "control_run_1"
    block.update(changes)
    return block


class Slice(GuidedKnownAnswerFixture):
    def le10_answers(self, point=POINT, component="2", reference="-5.38", final="1", selection=LE10):
        # elastic material: symmetry none, large deflection no, strain no, then the third option
        return (PRELUDE + FIXED_END + FORCE_Y + GRAVITY_NO + [SS304] + ["1", "1", "1", WRITE_WITH_CHECK]
                + [selection, *point, component, reference, final])

    def inc_answers(self, role=CONTROL, numbers=("400", "20", "20", "20", "3.5"), control="control_run_1",
                    nlgeom="1", material=PLASTIC, final="1", selection=INCREMENT):
        tail = ["1", nlgeom, WRITE_WITH_CHECK] if material == PLASTIC else ["1", nlgeom, "1", WRITE_WITH_CHECK]
        answers = (PRELUDE + FIXED_END + FORCE_Y + GRAVITY_NO + [material] + tail
                   + [selection, role, TIP, *numbers])
        if role == PLASTIC_ROLE:
            answers.append(control)
        return answers + [final]

    def headless_config(self, block, analysis=None, material="ss304"):
        config = {"material": material,
                  "constraints": [{"target": "FIXED_END", "dof": [1, 2, 3]}],
                  "loads": [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -300.0, 0.0]}],
                  "validation": block}
        if analysis:
            config["analysis"] = analysis
        return config

    def assert_shared_text_in(self, message, config):
        """The refusal is the headless one: the shared rule's own text is inside the menu message."""
        shared = validation_block_options.validation_block_problems(config["validation"])
        self.assertTrue(shared)
        for sentence in shared:
            self.assertIn(sentence, message)
        headless = self.headless_problems(config)
        self.assertTrue(any(problem in message for problem in headless), (message, headless))
        self.assertIn("REFUSED", message)
        self.assertIn("Nothing was written.", message)


class Entries(Slice):
    def test_the_two_entries_are_appended_in_this_order_after_the_nine(self):
        _, text = self.run_setup(self.le10_answers())
        keys = [key for _, key in listed_entries(text)]
        self.assertEqual(len(keys), 11)
        self.assertEqual(keys[9:], ["nafems_le10", "cantilever_plastic_increment"])
        for case in keys[9:]:
            self.assertIn(case, setup_config.VALIDATION_CASES)

    def test_every_typed_prefix_of_every_old_label_resolves_as_it_did_with_nine_entries(self):
        # ask_choice: an exact label or a label prefix; one match picks, several are ambiguous. For each
        # prefix of each of the nine old labels, a prefix that picked one entry must pick the same one
        # among the eleven (so "cantilever_plastic" still picks entry 4); one that was ambiguous stays so.
        _, text = self.run_setup(self.le10_answers())
        labels = [label.lower() for label, _ in listed_entries(text)]
        self.assertEqual(len(labels), 11)
        old = labels[:9]
        checked = 0
        for label in old:
            for end in range(1, len(label) + 1):
                prefix = label[:end]
                before = [i for i, other in enumerate(old) if other == prefix or other.startswith(prefix)]
                after = [i for i, other in enumerate(labels) if other == prefix or other.startswith(prefix)]
                if len(before) == 1:
                    self.assertEqual(after, before, prefix)
                else:
                    self.assertGreater(len(after), 1, prefix)
                checked += 1
        self.assertGreater(checked, 400)
        # the one that matters most: the old unique prefix of the plastic large deflection entry
        self.assertEqual([i for i, other in enumerate(labels) if other.startswith("cantilever_plastic")], [3])

    def test_typed_names_pick_the_new_entries(self):
        path, _ = self.run_setup(self.le10_answers(selection="nafems"))
        self.assertEqual(_load(path).VALIDATION["case"], "nafems_le10")
        path, _ = self.run_setup(self.inc_answers(selection="plastic cantilever"))
        self.assertEqual(_load(path).VALIDATION["case"], "cantilever_plastic_increment")

    def test_a_typed_plastic_alone_is_ambiguous_and_nothing_is_picked_silently(self):
        # three labels start "plastic ..." (8, 9, 11): the question is asked again, never a silent pick
        answers = self.le10_answers(selection="plastic")
        at = answers.index("plastic")
        answers[at:at + 1] = ["plastic", LE10]          # the first answer is re-asked, the second picks 10
        path, text = self.run_setup(answers)
        self.assertIn("'plastic' matches more than one option", text)
        self.assertEqual(_load(path).VALIDATION["case"], "nafems_le10")


class Le10(Slice):
    def test_equals_the_headless_file_byte_for_byte_with_the_key_order_and_types(self):
        path, text = self.run_setup(self.le10_answers())
        self.assertEqual(path.read_bytes(), self.headless_bytes(self.headless_config(le10_block())))
        module = _load(path)
        self.assertEqual(module.VALIDATION, le10_block())
        self.assertEqual(list(module.VALIDATION), ["case", "point", "component", "reference"])
        self.assertIs(type(module.VALIDATION["point"]), list)
        self.assertTrue(all(type(v) is float for v in module.VALIDATION["point"]))
        self.assertIs(type(module.VALIDATION["reference"]), float)
        self.assertIs(type(module.VALIDATION["component"]), str)
        self.assertNotIn("tolerance", module.VALIDATION)
        self.assertIn("This block will be written into run_config.py", text)

    def test_every_component_is_written_as_chosen_and_equals_headless(self):
        for number, component in enumerate(COMPONENTS, start=1):
            with self.subTest(component=component):
                path, _ = self.run_setup(self.le10_answers(component=str(number)))
                self.assertEqual(_load(path).VALIDATION["component"], component)
                config = self.headless_config(le10_block(component=component))
                self.assertEqual(path.read_bytes(), self.headless_bytes(config))

    def test_a_zero_reference_is_refused_with_the_shared_text_and_nothing_is_written(self):
        message, _, project = self.refused(self.le10_answers(reference="0"))
        self.assert_shared_text_in(message, self.headless_config(le10_block(reference=0.0)))
        self.assertIn("must not be 0", message)
        self.assert_nothing_written(project)

    def test_a_non_finite_reference_is_refused_with_the_shared_text(self):
        for typed_value, value in (("nan", float("nan")), ("inf", float("inf"))):
            with self.subTest(reference=typed_value):
                message, _, project = self.refused(self.le10_answers(reference=typed_value))
                self.assert_shared_text_in(message, self.headless_config(le10_block(reference=value)))
                self.assertIn('"reference" must be a finite number', message)
                self.assert_nothing_written(project)

    def test_a_non_finite_point_is_refused_with_the_shared_text(self):
        for index in range(3):
            with self.subTest(coordinate=index):
                point = list(POINT)
                point[index] = "nan"
                message, _, project = self.refused(self.le10_answers(point=point))
                shared_point = [2000.0, 0.0, 300.0]
                shared_point[index] = float("nan")
                self.assert_shared_text_in(message, self.headless_config(le10_block(point=shared_point)))
                self.assertIn('"point" must be three finite numbers', message)
                self.assert_nothing_written(project)

    def test_the_text_says_no_geometry_check_exists_and_a_bad_point_fails_at_the_solve(self):
        _, text = self.run_setup(self.le10_answers())
        after = text.split("Which known-answer check?", 1)[1]
        self.assertIn("No geometry check exists at setup", after)
        self.assertIn("fixtures/make_le10_plate.py", after)
        self.assertIn("not on a mesh node is found", after)
        self.assertIn("fails loudly", after)
        self.assertNotIn("validated", after.lower())

    def test_final_no_cancels_and_writes_nothing(self):
        message, _, project = self.refused(self.le10_answers(final="2"))
        self.assertIn("Cancelled. Nothing was written.", message)
        self.assert_nothing_written(project)


class PlasticIncrement(Slice):
    def test_control_equals_the_headless_file_byte_for_byte_with_the_key_order(self):
        path, text = self.run_setup(self.inc_answers())
        config = self.headless_config(increment_block("control"), {"plasticity": True}, PLASTIC_NAME)
        self.assertEqual(self.headless_problems(config), [])
        self.assertEqual(path.read_bytes(), self.headless_bytes(config))
        module = _load(path)
        self.assertEqual(list(module.VALIDATION), ["case", "role", "target", "length", "width", "height",
                                                   "station", "slab_half_width"])
        self.assertNotIn("control_run", module.VALIDATION)
        self.assertNotIn("tolerance", module.VALIDATION)
        self.assertTrue(all(type(module.VALIDATION[k]) is float
                            for k in ("length", "width", "height", "station", "slab_half_width")))
        self.assertIn("This block will be written into run_config.py", text)

    def test_plastic_equals_the_headless_file_and_names_the_control_run(self):
        path, _ = self.run_setup(self.inc_answers(role=PLASTIC_ROLE))
        config = self.headless_config(increment_block("plastic"), {"plasticity": True}, PLASTIC_NAME)
        self.assertEqual(path.read_bytes(), self.headless_bytes(config))
        module = _load(path)
        self.assertEqual(list(module.VALIDATION)[-1], "control_run")
        self.assertEqual(module.VALIDATION["control_run"], "control_run_1")

    def test_station_zero_is_allowed_like_headless(self):
        path, _ = self.run_setup(self.inc_answers(numbers=("400", "20", "20", "0", "3.5")))
        self.assertEqual(_load(path).VALIDATION["station"], 0.0)

    def test_large_deflection_on_is_written_like_headless_and_the_inconclusive_note_is_printed(self):
        path, text = self.run_setup(self.inc_answers(nlgeom="2"))
        config = self.headless_config(increment_block("control"), {"plasticity": True, "nlgeom": True},
                                      PLASTIC_NAME)
        self.assertEqual(self.headless_problems(config), [])
        self.assertEqual(path.read_bytes(), self.headless_bytes(config))
        after = text.split("Which known-answer check?", 1)[1]
        self.assertIn("Large deflection IS on for this run: the check will end INCONCLUSIVE.", after)

    def test_the_inconclusive_line_is_not_printed_when_large_deflection_is_off(self):
        _, text = self.run_setup(self.inc_answers())
        self.assertIn("setup does NOT refuse it", text)         # the general note is always there
        self.assertNotIn("Large deflection IS on for this run", text)

    def test_an_elastic_material_run_is_refused_with_the_headless_text(self):
        message, _, project = self.refused(self.inc_answers(material=SS304))
        self.assertIn("REFUSED", message)
        self.assertIn("only meaningful with plasticity switched on", message)
        headless = self.headless_problems(self.headless_config(increment_block("control")))
        self.assertTrue(any(problem in message for problem in headless))
        self.assert_nothing_written(project)

    def test_a_negative_station_is_refused_with_the_shared_text(self):
        message, _, project = self.refused(self.inc_answers(numbers=("400", "20", "20", "-5", "3.5")))
        config = self.headless_config(increment_block(station=-5.0), {"plasticity": True}, PLASTIC_NAME)
        self.assert_shared_text_in(message, config)
        self.assertIn('"station" must not be negative', message)
        self.assert_nothing_written(project)

    def test_a_station_at_or_beyond_the_length_is_refused_with_the_shared_text(self):
        message, _, project = self.refused(self.inc_answers(numbers=("400", "20", "20", "400", "3.5")))
        config = self.headless_config(increment_block(station=400.0), {"plasticity": True}, PLASTIC_NAME)
        self.assert_shared_text_in(message, config)
        self.assertIn("must be less than", message)
        self.assert_nothing_written(project)

    def test_a_non_finite_number_is_refused_with_the_shared_text(self):
        message, _, project = self.refused(self.inc_answers(numbers=("400", "20", "20", "20", "inf")))
        config = self.headless_config(increment_block(slab_half_width=float("inf")), {"plasticity": True},
                                      PLASTIC_NAME)
        self.assert_shared_text_in(message, config)
        self.assertIn('"slab_half_width" must be a finite number', message)
        self.assert_nothing_written(project)

    def test_the_plastic_role_without_a_control_run_name_is_refused_with_the_shared_text(self):
        for typed_name in ("", "   "):
            with self.subTest(control=repr(typed_name)):
                message, _, project = self.refused(self.inc_answers(role=PLASTIC_ROLE, control=typed_name))
                config = self.headless_config(increment_block("plastic", control_run=typed_name.strip()),
                                              {"plasticity": True}, PLASTIC_NAME)
                self.assert_shared_text_in(message, config)
                self.assertIn('needs "control_run"', message)
                self.assert_nothing_written(project)

    def test_the_text_carries_the_mesh_the_control_run_and_the_not_checked_notes(self):
        _, text = self.run_setup(self.inc_answers(role=PLASTIC_ROLE))
        after = text.split("Which known-answer check?", 1)[1]
        self.assertIn("slab_half_width must equal the mesh element size", after)
        self.assertIn("checked only after the Mesh step", " ".join(after.split()))
        self.assertIn("The control run is a SEPARATE guided run", " ".join(after.split()))
        self.assertIn("results of the", after)
        self.assertIn("control run and of any sibling run are not checked at setup", " ".join(after.split()))
        self.assertIn("Needs a material with a plasticity curve and plasticity switched on", after)
        self.assertNotIn("validated", after.lower())

    def test_final_no_cancels_and_writes_nothing(self):
        message, _, project = self.refused(self.inc_answers(final="2"))
        self.assertIn("Cancelled. Nothing was written.", message)
        self.assert_nothing_written(project)


if __name__ == "__main__":
    unittest.main()
