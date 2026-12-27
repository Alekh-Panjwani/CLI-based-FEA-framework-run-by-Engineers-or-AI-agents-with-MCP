"""
G5.2.3.c: the guided set-up of a NEW buckling run offers the buckling known-answer check
(buckling_euler_column, the case of G5.2.2.j) as the third option of "Write this configuration?".

Driven headless by scripted answers against temporary projects (no mesh, no solver, no Gmsh: the tags
of a new pick are a manifest written by a stand-in, as the earlier menu tests do; the route of
tests._scripted.typed):

  * the third option is offered on a new buckling run (PLAN C3: G5.2.3.a's R-6 reversed; the pin it
    replaces is tests/test_new_run_buckling_g523a.py SummaryAndConfirmTests.test_the_confirmation_
    offers_the_buckling_known_answer_case); its list holds buckling_euler_column only, with no
    default, under the note of PLAN_AMENDMENT_A A1 (the case's own E 210 000 MPa and nu 0.3) and A2
    (what the case needs), and A1's one warning line when the run's material differs;
  * the block {"case": "buckling_euler_column"} is judged by setup_config.validate_config like every
    case, on the run's own tags (replicated, or picked anew: validate_config's run_tags), and the
    file written equals the one `fea setup --config` writes for the same answers, on a tet and a hex
    mesh record (the project-name line the only line that differs between two project names);
  * C4 (deliberate failure): on a run the case's rule refuses (a side face held, a pressure, 3
    factors: the rule gives 2 problems, A4) the case is refused IN PLACE with the rule's words, A3's
    line "Not written yet: choose again." in place of "Nothing was written.", and the set-up is back
    at "Write this configuration?"; nothing is written (No there cancels; Yes writes the run without
    the check; /b goes back to the factor count);
  * the static and modal case lists, their numbers and their words are unchanged.

Run with:
    FEA_NO_GUI=1 python -m unittest tests.test_new_run_buckling_case_g523c -v
"""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core import prompts, run_layout
from core.logging_setup import PipelineError
from meshing import mesh_run_state
from postprocessing import buckling_validation, run_summary
from solving import analysis_options
from tagging import fingerprint, interactive, setup_config, setup_run
from tests import _project_builder as builder
from tests._scripted import typed
from tests.test_new_run_buckling_g523a import B_PRELUDE, _Fixture, _load, add_tags
from tests.test_setup_step_back import STRAIGHT

CASE = analysis_options.BUCKLING_CASE
BLOCK = {"case": CASE}
MATERIALS = setup_run.buckling_materials()[0]
SS304 = str(MATERIALS.index("ss304") + 1)
LE10 = str(MATERIALS.index("le10_steel") + 1)
SOFT = str(MATERIALS.index("benchmark_soft") + 1)
FIXED = ["1"]
FORCE_1000 = ["3", "1", "-1000"]          # a force along x, -1000 N: toward FIXED_END at x = 0
NOTHING = [""]
TAKE_CASE = ["3", "1", "1"]                # the third option, the case, Yes
OPTION_3 = "3. Add a known-answer check (VALIDATION case) first, then write"
WHICH = "Which known-answer check?"
CONFIRM = "Write this configuration?"
NOT_YET = "  Not written yet: choose again.\n"
A2_WORDS = ("Euler column on the 400 x 20 x 20 mm beam: one end face fully fixed, one 1000 N force "
            "along the beam pushing toward the fixed end, no other load, 4 to 8 factors.")
A1_SS304 = ("This run's material is ss304 (E 193 000 MPa, nu 0.29); the check compares with "
            "E 210 000 MPa, nu 0.3, so it would end FAIL.")
FIXED_JSON = {"target": "FIXED_END", "dof": [1, 2, 3]}
FORCE_JSON = {"target": "LOAD_FACE", "type": "force", "vector": [-1000.0, 0.0, 0.0]}
SIDE_HELD = {"target": "TOP_FACE", "dof": [1, 2, 3]}
PRESSURE = {"target": "LOAD_FACE", "type": "pressure", "magnitude": 0.5}


def answers(roles=FIXED + FORCE_1000, material=SS304, factors=("",), tail=TAKE_CASE,
            prelude=B_PRELUDE):
    return list(prelude) + list(roles) + [material] + list(factors) + list(tail)


def note_block(text):
    """The note printed above the list of cases (the typed answers are not echoed to stdout here)."""
    start = "      A known-answer check compares"
    return start + text.split(start, 1)[1].split(f"  {WHICH}", 1)[0]


def list_block(text):
    return text.split(f"  {WHICH}\n", 1)[1].split("  /b back", 1)[0]


def json_config(material="ss304", constraints=(FIXED_JSON,), loads=(FORCE_JSON,), modes=5,
                validation=BLOCK):
    config = {"material": material, "constraints": list(constraints), "loads": list(loads),
              "analysis": {"type": "buckling", "modes": modes}}
    if validation is not None:
        config["validation"] = dict(validation)
    return config


class _CaseFixture(_Fixture):
    def project_with_mesh_record(self, mesher, name="proj", four_tags=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        project = builder.bare_project(Path(tmp.name), name)
        builder.write_run(project, "prev")
        if four_tags:
            add_tags(project)
        mesh_run_state.save_state(run_layout.run_root(project, "prev"), mesher, 5.0, {"nodes": 1})
        self._before = self.tree(project)
        return project

    def headless(self, project, config):
        with contextlib.redirect_stdout(io.StringIO()):
            return setup_config.write_run_from_config(project, "my_run", config)

    def refused_then(self, roles, factors, tail, four_tags=True, material=SS304):
        """A set-up whose case is refused; returns (text, project) after the tail ran."""
        project = self.project(four_tags)
        with typed(*answers(roles=roles, material=material, factors=factors, tail=tail)) \
                as (scripted, out):
            try:
                setup_run.setup_run(project)
            except PipelineError as exc:
                print(f"PIPELINE ERROR: {exc}")
        self.assertEqual(scripted.remaining, [])
        return out.getvalue(), project


# --------------------------------------------------------------------------- the offer (C1, C3)
class OfferTests(_CaseFixture):
    def test_the_third_option_is_offered_on_a_new_buckling_run(self):
        _, text = self.run_setup(answers())
        block = text.split(f"  {CONFIRM}\n", 1)[1].split("  /b back", 1)[0]
        self.assertEqual(block, "      1. Yes (default)\n      2. No, cancel\n      " + OPTION_3 + "\n")

    def test_the_list_holds_the_buckling_case_only_with_no_default(self):
        _, text = self.run_setup(answers(tail=["3", "", "1", "1"]))
        self.assertEqual(list_block(text), f"      1. {setup_run.BUCKLING_CASE_LABEL}\n")
        self.assertTrue(setup_run.BUCKLING_CASE_LABEL.startswith(f"{CASE}  -  "))
        self.assertIn("Enter 1 to 1, or the name of an option (there is no default).", text)
        self.assertNotIn("(default)", list_block(text))
        for other in ("modal_cantilever", "hanging_bar_self_weight", "nafems_le10"):
            self.assertNotIn(other, text)

    def test_the_note_names_the_cases_material_set_up_and_end_words_within_80_columns(self):
        _, text = self.run_setup(answers(material=LE10))
        note = note_block(text)
        lines = [line for line in note.splitlines() if line.strip()]
        self.assertTrue(all(line.startswith("      ") and len(line) <= 80 for line in lines), lines)
        joined = " ".join(line.strip() for line in lines)
        self.assertIn(A2_WORDS, joined)
        self.assertIn("It assumes its own material, E 210 000 MPa, nu 0.3 (never read from the run's); "
                      "with another material the check ends FAIL.", joined)
        self.assertIn(f"\"{run_summary.STATUS_TRUSTED}\"", joined)
        self.assertIn(f"\"{run_summary.STATUS_BUCKLING}\"", joined)
        self.assertIn("      E 210 000 MPa, nu 0.3", note)        # never broken inside a number
        self.assertIn("      4 to 8 factors.", note)
        # the numbers are the case's own constants and its rule's
        self.assertEqual((buckling_validation.YOUNGS_MODULUS_MPA, buckling_validation.POISSON_RATIO),
                         (210000.0, 0.3))
        self.assertNotIn("This run's material is", note)       # le10_steel: E and nu equal

    def test_a1_warns_in_one_line_when_the_material_differs_and_the_case_stays_selectable(self):
        path, text = self.run_setup(answers(material=SS304))
        note = note_block(text)
        self.assertIn(f"      {A1_SS304}\n", note)
        self.assertEqual(note.count("This run's material is"), 1)
        self.assertEqual(_load(path).VALIDATION, BLOCK)
        _, text = self.run_setup(answers(material=SOFT))
        self.assertIn("      This run's material is benchmark_soft (E 1 000 MPa, nu 0); the check "
                      "compares with E 210 000 MPa, nu 0.3, so it would end FAIL.\n", note_block(text))

    def test_the_block_is_shown_then_written_with_the_buckling_block(self):
        path, text = self.run_setup(answers())
        self.assertIn("  This block will be written into run_config.py:\n"
                      "      VALIDATION = {'case': 'buckling_euler_column'}\n", text)
        self.assertIn("Write this configuration with this known-answer check?", text)
        module = _load(path)
        self.assertEqual(module.VALIDATION, BLOCK)
        self.assertEqual(module.ANALYSIS, {"type": "buckling", "modes": 5})
        self.assertEqual(text.count("Written: "), 1)

    def test_no_at_the_last_question_cancels_and_writes_nothing(self):
        message, _, project = self.refused(answers(tail=["3", "1", "2"]))
        self.assertEqual(message, "Cancelled. Nothing was written.")
        self.assert_nothing_written(project)

    def test_slash_b_at_the_list_goes_back_to_the_confirmation(self):
        path, text = self.run_setup(answers(tail=["3", "/b", "1"]))
        self.assertEqual(text.count(f"  {CONFIRM}\n"), 2)
        self.assertFalse(hasattr(_load(path), "VALIDATION"))


# --------------------------------------------------------------------------- parity (C2)
class ParityTests(_CaseFixture):
    CASES = {
        "ss304, 5 factors": (SS304, [""], "ss304", 5),
        "le10_steel, 8 factors": (LE10, ["8"], "le10_steel", 8),
    }

    def test_byte_for_byte_with_fea_setup_config_on_a_tet_and_a_hex_mesh_record(self):
        for mesher in ("tet", "hex"):
            for label, (material, factors, name, modes) in self.CASES.items():
                with self.subTest(mesher=mesher, case=label):
                    guided, _ = self.run_setup(answers(material=material, factors=factors),
                                               project=self.project_with_mesh_record(mesher))
                    guided_project = self.project_dir
                    headless_project = self.project_with_mesh_record(mesher)
                    headless = self.headless(headless_project, json_config(material=name, modes=modes))
                    self.assertEqual(guided_project.name, headless_project.name)    # "proj"
                    for project in (guided_project, headless_project):
                        self.assertEqual(mesh_run_state.load_state(
                            run_layout.run_root(project, "prev"))["mesher_type"], mesher)
                    self.assertEqual(guided.read_bytes(), headless.read_bytes())
                    self.assertIn(b"VALIDATION = {'case': 'buckling_euler_column'}\n", guided.read_bytes())

    def test_the_project_name_line_is_the_only_line_that_differs_between_two_names(self):
        guided, _ = self.run_setup(answers(), project=self.project_with_mesh_record("hex"))
        other = self.headless(self.project_with_mesh_record("hex", name="other"), json_config())
        self.assertNotEqual(guided.read_bytes(), other.read_bytes())
        self.assertEqual(guided.read_text(encoding="utf-8"),
                         other.read_text(encoding="utf-8").replace("other - my_run", "proj - my_run", 1))

    def test_without_the_case_the_file_differs_only_by_the_block(self):
        # the comparison can fail: the file without the check is not the file with it
        with_case, _ = self.run_setup(answers(), project=self.project_with_mesh_record("tet"))
        without = self.headless(self.project_with_mesh_record("tet"), json_config(validation=None))
        self.assertNotEqual(with_case.read_bytes(), without.read_bytes())


# --------------------------------------------------------------------------- refusals (C2, C4, A3, A4)
class RefusedInPlaceTests(_CaseFixture):
    # four tags, sorted: FIXED_END, LOAD_FACE, TIP_EDGE, TOP_FACE
    C4_ROLES = NOTHING + ["4", "0.5"] + NOTHING + FIXED        # TOP_FACE (a side face) held, a pressure
    SIDE_ROLES = NOTHING + FORCE_1000 + NOTHING + FIXED        # TOP_FACE held, the force of 1000 N

    def refusal_block(self, text):
        start = "\n  The known-answer check was REFUSED"
        return start + text.split(start, 1)[1].split(f"  {CONFIRM}", 1)[0]

    def rule_messages(self, project, constraints, loads, modes):
        entries = fingerprint.load_manifest(run_layout.manifest_file(
            run_layout.run_root(project, "prev")))["tags"]
        return [message for _, message in analysis_options.buckling_case_problems(
            BLOCK, analysis_spec={"type": "buckling", "modes": modes}, constraints=constraints,
            loads=loads, geometry=entries)]

    def test_c4_a_side_face_a_pressure_and_3_factors_are_refused_in_place_nothing_written(self):
        text, project = self.refused_then(self.C4_ROLES, ["3"], ["3", "1", "2"])
        rule = self.rule_messages(project, [SIDE_HELD], [PRESSURE], 3)
        self.assertEqual(len(rule), 2)                             # A4: what the rule really gives
        block = self.refusal_block(text)
        expected = ("\n  The known-answer check was REFUSED (2 problems):\n"
                    + "".join(f"  {i}. {m}\n" for i, m in enumerate(rule, 1)) + NOT_YET + "\n")
        self.assertEqual(block, expected)
        self.assertNotIn("Nothing was written.", block)
        self.assertEqual(text.count(f"  {CONFIRM}\n"), 2)          # back at the confirmation
        self.assertIn("PIPELINE ERROR: Cancelled. Nothing was written.", text)
        self.assert_nothing_written(project)

    def test_the_refusal_is_the_judgement_of_validate_config_on_the_runs_tags(self):
        text, project = self.refused_then(self.C4_ROLES, ["3"], ["3", "1", "2"])
        entries = fingerprint.load_manifest(run_layout.manifest_file(
            run_layout.run_root(project, "prev")))["tags"]
        config = json_config(constraints=[SIDE_HELD], loads=[PRESSURE], modes=3, validation=None)
        without = setup_config.validate_config(project, "my_run", config, run_tags=entries)
        with_block = setup_config.validate_config(project, "my_run", {**config, "validation": BLOCK},
                                                  run_tags=entries)
        added = [p for p in with_block if p not in without]
        self.assertEqual(len(added), 2)
        for i, problem in enumerate(added, 1):
            self.assertIn(f"  {i}. {problem}\n", self.refusal_block(text))

    def test_a_side_face_held_with_the_1000_n_force_is_refused_then_yes_writes_without_the_check(self):
        text, project = self.refused_then(self.SIDE_ROLES, [""], ["3", "1", "1"])
        rule = self.rule_messages(project, [SIDE_HELD], [FORCE_JSON], 5)
        block = self.refusal_block(text)
        self.assertIn(f"REFUSED ({len(rule)} problems):", block)
        for i, message in enumerate(rule, 1):
            self.assertIn(f"  {i}. {message}\n", block)
        self.assertTrue(block.endswith(NOT_YET + "\n"))
        path = run_layout.config_file(run_layout.run_root(project, "my_run"))
        self.assertFalse(hasattr(_load(path), "VALIDATION"))
        self.assertEqual(text.count("Written: "), 1)

    def test_after_a_refusal_slash_b_reaches_the_factor_count_and_the_case_is_then_taken(self):
        roles = FIXED + FORCE_1000 + NOTHING + NOTHING
        text, project = self.refused_then(roles, ["3"], ["3", "1", "/b", "5", "3", "1", "1"],
                                          material=LE10)
        self.assertEqual(text.count("REFUSED (1 problem):"), 1)
        path = run_layout.config_file(run_layout.run_root(project, "my_run"))
        module = _load(path)
        self.assertEqual((module.ANALYSIS, module.VALIDATION), ({"type": "buckling", "modes": 5}, BLOCK))

    def test_the_write_guard_judges_the_block_on_the_runs_tags(self):
        problems = setup_run.buckling_write_problems(
            {"type": "buckling", "modes": 3}, [SIDE_HELD], [PRESSURE], None, False, "ss304",
            validation=BLOCK, geometry={})
        self.assertTrue(any("needs 4 to 8 buckling factors" in p for p in problems))


# --------------------------------------------------------------------------- the run's own tags
class RunTagsTests(_CaseFixture):
    """The case is judged on the tags of the run being set up, also when they are not the previous
    run's (a new pick; the first run of a project): validate_config's run_tags."""

    BEAM_ENDS = {
        "BASE": fingerprint.make_entry(fingerprint.DIM_FACE, [
            {"centroid": [0.0, 10.0, 10.0], "size": 400.0, "direction": [1.0, 0.0, 0.0]}]),
        "TIP": fingerprint.make_entry(fingerprint.DIM_FACE, [
            {"centroid": [400.0, 10.0, 10.0], "size": 400.0, "direction": [1.0, 0.0, 0.0]}]),
    }

    def stand_in(self, project_dir, run_dir):
        """The Gmsh pick of a new run: the run's own manifest, BASE and TIP on the beam's ends."""
        with contextlib.redirect_stdout(io.StringIO()):
            fingerprint.save_manifest(run_layout.manifest_file(run_dir), self.BEAM_ENDS,
                                      "beam_400x20x20.step")

    ROLES = FIXED + FORCE_1000                                 # BASE fixed, TIP -1000 N along x

    def test_new_tags_picked_for_the_run_are_the_ones_judged(self):
        project = self.project()                                # prev: FIXED_END and LOAD_FACE only
        # the test can fail: judged on the previous run's tags (validate_config without run_tags,
        # before the new run exists), the case would be refused
        config = json_config(constraints=[{"target": "BASE", "dof": [1, 2, 3]}],
                             loads=[{"target": "TIP", "type": "force", "vector": [-1000.0, 0, 0]}])
        problems = setup_config.validate_config(project, "my_run", config)
        self.assertTrue(any("holds no entry for that tag" in p for p in problems), problems)
        self.assertFalse(any(CASE in p for p in setup_config.validate_config(
            project, "my_run", config, run_tags=self.BEAM_ENDS)))
        with mock.patch.object(interactive, "tag_interactively", self.stand_in):
            path, _ = self.run_setup(answers(roles=self.ROLES, prelude=["my_run", "3", "2"]),
                                     project=project)
        self.assertEqual(_load(path).VALIDATION, BLOCK)
        self.assertEqual(_load(path).CONSTRAINTS, [{"target": "BASE", "dof": [1, 2, 3]}])

    def test_the_first_run_of_a_project_takes_the_case(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        project = builder.bare_project(Path(tmp.name), "first")
        with mock.patch.object(interactive, "tag_interactively", self.stand_in), \
                mock.patch.object(interactive, "_stdin_is_terminal", lambda: False):
            path, _ = self.run_setup(answers(roles=self.ROLES, prelude=["my_run", "3"]),
                                     project=project)
        self.assertEqual(_load(path).VALIDATION, BLOCK)

    def test_run_tags_change_only_the_buckling_cases_face_tests(self):
        project = self.project()
        side = {"FIXED_END": self.BEAM_ENDS["BASE"], "LOAD_FACE": fingerprint.make_entry(
            fingerprint.DIM_FACE, [{"centroid": [200.0, 20.0, 10.0], "size": 8000.0,
                                    "direction": [0.0, 1.0, 0.0]}])}
        config = json_config()
        self.assertEqual(setup_config.validate_config(project, "r", config), [])
        refused = setup_config.validate_config(project, "r", config, run_tags=side)
        self.assertTrue(refused and all(CASE in p for p in refused), refused)
        without_case = json_config(validation=None)
        self.assertEqual(setup_config.validate_config(project, "r", without_case, run_tags=side), [])


# --------------------------------------------------------------------------- the parent lists (C1)
class ParentListsTests(_CaseFixture):
    STATIC_CASES = ("hanging_bar_self_weight  -  ", "cantilever_self_weight  -  ",
                    "bar_prescribed_displacement  -  ", "cantilever_plastic_large_deflection  -  ",
                    "cantilever_end_load  -  ", "cantilever_udl  -  ", "cantilever_large_deflection  -  ",
                    "plastic bar, small strain  -  ", "plastic bar, finite strain  -  ",
                    "nafems_le10  -  ", "plastic cantilever, load increment  -  ")

    def listed(self, answers_to_list):
        project = self.project()
        with typed(*answers_to_list, "/q") as (_, out), self.assertRaises(prompts.ChainCancelled):
            setup_run.setup_run(project)
        text = out.getvalue()
        return [line.strip() for line in list_block(text).splitlines()], text

    def test_the_static_list_its_numbers_and_its_note_are_unchanged(self):
        lines, text = self.listed(STRAIGHT[:-1] + ["3"])
        self.assertEqual(len(lines), len(self.STATIC_CASES))
        for number, (line, start) in enumerate(zip(lines, self.STATIC_CASES), 1):
            self.assertTrue(line.startswith(f"{number}. {start}"), line)
        self.assertIn("      its own; the numbers asked here are written into run_config.py as typed.\n",
                      text)
        self.assertNotIn(CASE, text)

    def test_the_modal_list_and_its_note_are_unchanged(self):
        modal_ss304 = str(setup_run.modal_materials()[0].index("ss304") + 1)
        lines, text = self.listed(["my_run", "2", "", "1", "", modal_ss304, "", "", "3"])
        self.assertEqual(lines, ["1. modal_cantilever  -  a beam clamped at one end face: its lowest "
                                 "natural frequencies named by their mode shapes (needs one fully fixed "
                                 "face, at least 10 modes and no range)"])
        self.assertIn("      its own. This case asks for no numbers: its reference values are its own.\n",
                      text)
        self.assertNotIn(CASE, text)
        self.assertNotIn("Euler column", text)


if __name__ == "__main__":
    unittest.main()
