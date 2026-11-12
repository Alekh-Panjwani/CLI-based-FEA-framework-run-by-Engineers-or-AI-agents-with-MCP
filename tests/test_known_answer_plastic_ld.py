"""
Menu batch "plastic LD" (chunk C2): the guided known-answer step gains cantilever_plastic_large_deflection
as its 4th entry (the beam cases appended later as 5 and 6) (roles plastic_nlgeom and control). PROVISIONAL, tetrahedral meshes only.

The block is written through setup_config.validation_block_source after setup_config.validate_config,
exactly like the headless route, so the guided run_config.py must equal the headless one byte for byte.
The menu has no rule of its own and no early refusal: role, ANALYSIS, clamp and sibling problems are
found by the presolve check / the solve, as for a headless file (decisions D2, D3, D13, D14).

Not driven here (owner visual check, PENDING): the look and wording of the new questions.

Run with:
    python -m unittest tests.test_known_answer_plastic_ld -v
"""

import ast
import importlib.util
import unittest
from pathlib import Path

from core import pipeline_config, prompts
from core.materials import material_loader
from tagging import setup_config, setup_run
from tests.test_gravity_guided_setup import FIXED_END, FORCE_Y, GRAVITY_NO
from tests.test_known_answer_guided import (
    GuidedKnownAnswerFixture, WRITE_WITH_CHECK, _load)
from tests.test_setup_step_back import PRELUDE
from tools import make_plastic_ld_benchmark as generator

CASE = "cantilever_plastic_large_deflection"
PLASTIC = str(material_loader.available_materials().index("benchmark_plastic_finite_strain") + 1)
PLASTIC_NAME = "benchmark_plastic_finite_strain"
PLASTIC_CASE = "4"       # the 4th entry of the case list
ROLE_NL, ROLE_CONTROL = "1", "2"
LOAD_TAG, CLAMP_TAG = "2", "1"      # tags of the test run, sorted: FIXED_END, LOAD_FACE
NUMBERS = ("-300", "400", "20", "20", "3")


def nl_block(**changes):
    block = {"case": CASE, "role": "plastic_nlgeom", "target": "LOAD_FACE", "clamp_target": "FIXED_END",
             "direction": 1, "force": -300.0, "length": 400.0, "width": 20.0, "height": 20.0,
             "station": 20.0, "slab_half_width": 3.0, "control_run": "ctl", "twin_run": "lin"}
    block.update(changes)
    return block


def control_block():
    block = nl_block(role="control")
    del block["control_run"], block["twin_run"]
    return block


class PlasticLd(GuidedKnownAnswerFixture):
    def answers(self, role=ROLE_NL, numbers=NUMBERS, siblings=("ctl", "lin"), *,
                nlgeom="2", final="1", tags=(LOAD_TAG, CLAMP_TAG)):
        # FIXED_END fixed, LOAD_FACE force -300 N along y, no gravity, the plastic material (no strain
        # question), symmetry none, large deflection (2 = yes), then the third write option
        return (PRELUDE + FIXED_END + FORCE_Y + GRAVITY_NO + [PLASTIC] + ["1", nlgeom, WRITE_WITH_CHECK]
                + [PLASTIC_CASE, role, *tags, *numbers, *(siblings if role == ROLE_NL else ()), final])

    def headless_config(self, block, nlgeom=True):
        return {"material": PLASTIC_NAME,
                "constraints": [{"target": "FIXED_END", "dof": [1, 2, 3]}],
                "loads": [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -300.0, 0.0]}],
                "analysis": {"plasticity": True, "nlgeom": nlgeom}, "validation": block}


class Entry(PlasticLd):
    def test_it_is_the_fourth_entry_and_the_old_numbers_keep_their_meaning(self):
        # CHANGED ON PURPOSE (M-2 slice A, D17): the plastic LD entry is no longer the last one; entries
        # 1-4 are the same four cases in the same order, 5 and 6 are the two new beam cases.
        keys = [key for key, _ in self.known_answer_cases()]
        self.assertEqual(keys[:4], ["hanging_bar_self_weight", "cantilever_self_weight",
                                    "bar_prescribed_displacement", CASE])
        # CHANGED ON PURPOSE (M-2 slice B): 5 and 6 as before, then the three slice B cases appended
        self.assertEqual(keys[4:6], ["cantilever_end_load", "cantilever_udl"])
        self.assertEqual(keys[6:9], ["cantilever_large_deflection", "bar_bilinear_plastic",
                                     "bar_plastic_finite_strain"])
        # CHANGED ON PURPOSE (M-2 slice C): entries 10 and 11 follow
        self.assertEqual(keys[9:], ["nafems_le10", "cantilever_plastic_increment"])
        self.assertIn(CASE, setup_config.VALIDATION_CASES)

    def known_answer_cases(self):
        # read the case list from the printed question (the menu itself is the source)
        _, text = self.run_setup(self.answers())
        listing = text.split("Which known-answer check?", 1)[1].split("Which role", 1)[0]
        names = [line.split(". ", 1)[1].replace(" (default)", "").strip()
                 for line in listing.splitlines() if ". " in line and "  -  " in line]
        # the case key of a line: its own label, or (the two bar entries) the case name inside the label
        keys = [next(case for case in sorted(setup_config.VALIDATION_CASES, key=len, reverse=True)
                     if case in name) for name in names]
        return [(key, None) for key in keys]

    def test_the_wording_says_provisional_and_tet_only_and_never_validated(self):
        _, text = self.run_setup(self.answers())
        after = text.split("Which known-answer check?", 1)[1]
        self.assertNotIn("validated", after.lower())
        self.assertIn("PROVISIONAL", after)
        self.assertIn("tetrahedral meshes only", after)
        self.assertIn("slab_half_width must equal the mesh element size you will use", after)
        self.assertIn("INCONCLUSIVE after the solve", after)
        self.assertIn("each by its own", after)


class Bytes(PlasticLd):
    def test_the_nl_run_equals_the_headless_file_byte_for_byte(self):
        path, _ = self.run_setup(self.answers())
        self.assertEqual(path.read_bytes(), self.headless_bytes(self.headless_config(nl_block())))
        module = _load(path)
        self.assertEqual(module.VALIDATION, nl_block())
        self.assertEqual(list(module.VALIDATION), list(nl_block()))        # the generator's key order
        self.assertIs(type(module.VALIDATION["direction"]), int)
        self.assertIs(type(module.VALIDATION["station"]), float)

    def test_the_control_run_equals_the_headless_file_byte_for_byte(self):
        path, _ = self.run_setup(self.answers(role=ROLE_CONTROL, nlgeom="1"))
        self.assertEqual(path.read_bytes(),
                         self.headless_bytes(self.headless_config(control_block(), nlgeom=False)))
        self.assertNotIn("control_run", _load(path).VALIDATION)

    def test_the_block_text_is_the_generators_text(self):
        # the saved benchmark text and the menu text come from the same function; check it on the
        # generator's own block for the nl role
        block = generator._validation("plastic_nlgeom", 300.0, 3.0, control_run="ctl", twin_run="lin")
        path, _ = self.run_setup(self.answers())
        self.assertIn(setup_config.validation_block_source(block), path.read_text(encoding="utf-8"))

    def test_the_station_is_the_public_constant_and_not_asked(self):
        path, text = self.run_setup(self.answers())
        self.assertEqual(_load(path).VALIDATION["station"], pipeline_config.VALIDATION_PLASTIC_LD_STATION_MM)
        self.assertNotIn("station", text.split("Which role", 1)[1].split("This block will be written", 1)[0]
                         .replace("slab_half_width", ""))

    def test_the_sibling_names_are_typed_text_not_looked_up(self):
        path, _ = self.run_setup(self.answers(siblings=("no_such_run", "also_missing")))
        block = _load(path).VALIDATION
        self.assertEqual((block["control_run"], block["twin_run"]), ("no_such_run", "also_missing"))


class KeysAndTypes(unittest.TestCase):
    """The menu-written key set is the key set the generator and the validator use."""

    def test_menu_key_set_equals_the_generator_key_set_per_role(self):
        gen_nl = generator._validation("plastic_nlgeom", 300.0, 3.0, control_run="c", twin_run="t")
        gen_ctl = generator._validation("control", 40.0, 3.0)
        self.assertEqual(list(nl_block()), list(gen_nl))
        self.assertEqual(list(control_block()), list(gen_ctl))

    def test_the_keys_the_menu_writes_are_the_keys_the_validator_reads(self):
        source = (Path(setup_run.__file__).parent.parent / "postprocessing"
                  / "plastic_ld_validation.py").read_text(encoding="utf-8")
        for key in ("role", "target", "clamp_target", "direction", "length", "width", "height",
                    "station", "slab_half_width", "twin_run", "control_run"):
            self.assertIn(f'"{key}"', source)
        # and the menu writes no key the generator does not
        gen_nl = generator._validation("plastic_nlgeom", 300.0, 3.0, control_run="c", twin_run="t")
        self.assertEqual(set(nl_block()), set(gen_nl))

    def test_the_menu_source_writes_direction_as_the_int_one(self):
        tree = ast.parse(Path(setup_run.__file__).read_text(encoding="utf-8"))
        found = [node for node in ast.walk(tree)
                 if isinstance(node, ast.Dict)
                 and any(isinstance(k, ast.Constant) and k.value == "clamp_target" for k in node.keys)]
        self.assertTrue(found)
        for node in found:
            keys = [k.value for k in node.keys]
            value = node.values[keys.index("direction")]
            self.assertIsInstance(value, ast.Constant)
            self.assertIs(type(value.value), int)
            self.assertEqual(value.value, 1)


class DirectionAndForce(PlasticLd):
    def test_direction_is_an_int_so_the_headless_force_check_runs(self):
        # a force that disagrees with the load (-300) is refused at setup with the headless text;
        # this only works while direction is an int (config_patch skips the check for a float)
        message, _, project = self.refused(self.answers(numbers=("-250", "400", "20", "20", "3")))
        headless = self.headless_problems(self.headless_config(nl_block(force=-250.0)))
        self.assertTrue(headless)
        for problem in headless:
            self.assertIn(problem, message)
        self.assertIn("Nothing was written.", message)
        self.assert_nothing_written(project)


class NoEarlyRefusal(PlasticLd):
    """What headless writes, the menu writes; presolve and the solve refuse the rest (D2)."""

    def test_a_wrong_clamp_tag_is_written_not_refused_at_setup(self):
        # clamp tag = the load tag: not a setup refusal in headless either
        path, _ = self.run_setup(self.answers(tags=(LOAD_TAG, LOAD_TAG)))
        self.assertEqual(_load(path).VALIDATION["clamp_target"], "LOAD_FACE")
        self.assertEqual(self.headless_problems(self.headless_config(nl_block(clamp_target="LOAD_FACE"))), [])

    def test_the_nl_role_without_large_deflection_is_written_as_headless_would(self):
        path, _ = self.run_setup(self.answers(nlgeom="1"))
        self.assertEqual(path.read_bytes(), self.headless_bytes(self.headless_config(nl_block(), nlgeom=False)))

    def test_empty_sibling_names_are_written_as_typed(self):
        path, _ = self.run_setup(self.answers(siblings=("", "")))
        block = _load(path).VALIDATION
        self.assertEqual((block["control_run"], block["twin_run"]), ("", ""))


class FlowAndOldSequences(PlasticLd):
    def test_back_from_the_role_returns_to_the_write_question_and_a_plain_yes_writes_no_block(self):
        answers = (PRELUDE + FIXED_END + FORCE_Y + GRAVITY_NO + [PLASTIC] + ["1", "2", WRITE_WITH_CHECK]
                   + [PLASTIC_CASE, "/b", "1"])
        path, text = self.run_setup(answers)
        self.assertNotIn("VALIDATION = ", path.read_text(encoding="utf-8"))
        self.assertEqual(text.count("Write this configuration?\n"), 2)

    def test_the_final_no_cancels_and_nothing_is_written(self):
        message, _, project = self.refused(self.answers(final="2"))
        self.assertIn("Cancelled. Nothing was written.", message)
        self.assert_nothing_written(project)

    def test_no_trigger_means_the_plastic_questions_are_never_asked(self):
        answers = PRELUDE + FIXED_END + FORCE_Y + GRAVITY_NO + [PLASTIC] + ["1", "2", "1"]
        path, text = self.run_setup(answers)
        self.assertNotIn("Which role", text)
        self.assertNotIn("VALIDATION = ", path.read_text(encoding="utf-8"))

    def test_a_not_a_number_is_asked_again_by_the_existing_prompt(self):
        path, text = self.run_setup(self.answers(numbers=("-300", "400", "abc", "20", "20", "3")))
        self.assertEqual(_load(path).VALIDATION, nl_block())
        self.assertIn("That is not a number.", text)


if __name__ == "__main__":
    unittest.main()
