"""
G5.2.3.a: the guided set-up of a NEW run offers buckling as the third analysis type.

Driven headless by scripted answers against temporary projects (no mesh, no solver, no Gmsh; the
route the existing menu tests use, tests._scripted.typed):

  * "Analysis type" offers static (the default), modal and buckling (PLAN_AMENDMENT_A A1 words);
  * a buckling run is offered, per tag, the supports, a force, a pressure (a face only; an edge
    carries no load: `fea setup --config` refuses one) and nothing, in A2's words, never a
    prescribed displacement; no gravity, symmetry-plane, large-deflection, strain, offset or
    known-answer question is asked; the force direction, the force size and the pressure have no
    default, and the size and the pressure refuse 0 and a number that is not finite in place;
  * right after the last role, a missing load or support is named in A4's words and the roles are
    asked again in place (the summary is not reached; /q or the end of the answers writes nothing);
    a configuration with no load that reaches the write step anyway is refused by
    analysis_options.buckling_problems (the guard), nothing written;
  * then the material (the materials buckling_problems accepts, no default on a new run), the
    number of buckling factors (5 shown, an int stored, analysis_problems' refusals in place), the
    summary ("analysis  buckling, 5 factors") and "Write this configuration?" (Yes / No only);
  * run_config.py is byte for byte the one `fea setup --config` writes from a JSON with the same
    answers, with one load and with two (a force and a pressure), in a project whose earlier run
    carries a tet and a hex mesh record; both projects are named "proj" (the project-name line
    set aside is shown to be the only difference between two project names);
  * static and modal set-ups ask and write what they did at the parent commit (their own tests,
    and the pins below). G5.2.3.a2 (the moved pin of its E5): the test of R-7 (the edit of a
    buckling run refused before its first question) is replaced by a test of G5.2.3.a2's row (1):
    the edit changes the factor count and a load size and the run stays buckling (the edit's own
    tests: tests/test_edit_buckling_g523a2.py).
  * G5.2.3.c (PLAN C3, the moved pin): R-6 is reversed. "Write this configuration?" of a new
    buckling run now offers the known-answer check as its third option (the case
    buckling_euler_column): test_the_confirmation_offers_yes_and_no_only is replaced by
    test_the_confirmation_offers_the_buckling_known_answer_case, and the role test no longer counts
    the option's words as a question asked (the list "Which known-answer check?" is still not shown
    when Yes is answered). The offer's own tests: tests/test_new_run_buckling_case_g523c.py.

Run with:
    python -m unittest tests.test_new_run_buckling_g523a -v
"""

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core import prompts, run_layout
from core.logging_setup import PipelineError
from core.materials import material_loader
from meshing import mesh_run_state
from solving import analysis_options
from tagging import config_patch, fingerprint, setup_config, setup_run
from tests._scripted import typed
from tests.test_setup_step_back import PRELUDE, STRAIGHT, SetupFixture

BUCKLING = "3"                  # the third answer of "Analysis type"
B_PRELUDE = ["my_run", BUCKLING, ""]
B_SS304 = str(setup_run.buckling_materials()[0].index("ss304") + 1)
FIXED = ["1"]
FORCE_MINUS_X = ["3", "1", "-300"]      # a force, along x, -300 N (toward the fixed end)
NOTHING = [""]
FACTORS_ENTER = [""]
WRITE = ["1"]
ROLES_2 = FIXED + FORCE_MINUS_X         # FIXED_END fixed, LOAD_FACE the force

STATIC_ONLY_QUESTIONS = ("Include the part's own weight (gravity)?",
                         "Is this run symmetric about a plane?",
                         "allow for large deflection",
                         "Should the results also include the strain?",
                         "Through the centroid, or offset?")
NO_DEFAULT = "(there is no default)."
FACTOR_WORDS = (f"ANALYSIS 'modes' must be a whole number from 1 to {analysis_options.MODES_LIMIT} "
                f"(the number of buckling factors to find)")
NO_LOAD_WORDS = "A buckling analysis needs at least one load, a force or a pressure"
NO_SUPPORT_WORDS = "A buckling analysis needs at least one support"
SAY_AGAIN = "Say again what each tagged entity does."


def note(lines) -> str:
    """Lines of a note as printed (6-space indent after the first line's own indent)."""
    return "\n      ".join(lines)


def buckling_answers(roles=ROLES_2, material=B_SS304, factors=FACTORS_ENTER, tail=WRITE,
                     prelude=B_PRELUDE):
    return list(prelude) + list(roles) + [material] + list(factors) + list(tail)


def _load(path):
    spec = importlib.util.spec_from_file_location("_t_g523a", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def add_tags(project, run="prev"):
    """Two more tags in the earlier run's manifest: TOP_FACE (a face) and TIP_EDGE (an edge). The
    questions then run FIXED_END, LOAD_FACE, TIP_EDGE, TOP_FACE (sorted)."""
    path = run_layout.manifest_file(run_layout.run_root(project, run))
    data = json.loads(path.read_text(encoding="utf-8"))
    entries = dict(data["tags"])
    entries["TOP_FACE"] = fingerprint.make_entry(fingerprint.DIM_FACE, [
        {"centroid": [200.0, 20.0, 10.0], "size": 8000.0, "direction": [0.0, 1.0, 0.0]}])
    entries["TIP_EDGE"] = fingerprint.make_entry(fingerprint.DIM_EDGE, [
        {"centroid": [400.0, 20.0, 10.0], "size": 20.0, "direction": [0.0, 0.0, 1.0]}])
    with contextlib.redirect_stdout(io.StringIO()):
        fingerprint.save_manifest(path, entries, data["geometry_file"])


def _json_config(constraints_json: str, loads_json: str, modes: int) -> dict:
    """The JSON of `fea setup --config`, spelled as text (the numbers as typed in the answers)."""
    return json.loads('{"material": "ss304", "constraints": [' + constraints_json + '], "loads": ['
                      + loads_json + '], "analysis": {"type": "buckling", "modes": ' + str(modes)
                      + '}}')


class _Fixture(SetupFixture):
    def project(self, four_tags=False):
        project = self.make_project()
        if four_tags:
            add_tags(project)
            self._before = self.tree(project)
        return project

    def run_setup(self, answers, project=None, run_name=None, four_tags=False):
        project = project or self.project(four_tags)
        self.project_dir = project
        with typed(*answers) as (scripted, out):
            path = setup_run.setup_run(project, run_name)
        self.prompts = scripted.prompts
        self.assertEqual(scripted.remaining, [])
        return path, out.getvalue()

    def refused(self, answers, four_tags=False, error=PipelineError):
        project = self.project(four_tags)
        with typed(*answers) as (_, out), self.assertRaises(error) as raised:
            setup_run.setup_run(project)
        return str(raised.exception), out.getvalue(), project


# --------------------------------------------------------------------------- clause (1): the type
class TypeQuestionTests(_Fixture):
    def test_three_types_static_the_default_buckling_in_a1_words(self):
        _, text = self.run_setup(buckling_answers())
        block = text.split(setup_run.ANALYSIS_TYPE_QUESTION, 1)[1].split("Where do this run's", 1)[0]
        self.assertIn("1. static  -  supports and loads: displacements and stresses (the standard "
                      "analysis) (default)", block)
        self.assertIn("2. modal  -  ", block)
        self.assertIn("3. buckling  -  supports and loads: the load at which the part buckles "
                      "(critical load) and its buckled shapes\n", block)
        # G8.2.3.a (the moved pin, named in its MENU.md): a fourth type, the load history, after
        # the three that stand; nothing after it
        self.assertIn(f"4. {setup_run.HISTORY_TYPE_LABEL}\n", block)
        self.assertNotIn("5.", block)
        self.assertIn("  > [1] ", self.prompts[1])

    def test_the_number_the_word_and_a_prefix_write_the_same_buckling_file(self):
        written = []
        for answer in ("3", "buckling", "b", "Buckling"):
            with self.subTest(answer=answer):
                path, _ = self.run_setup(buckling_answers(prelude=["my_run", answer, ""]))
                written.append(path.read_bytes())
        self.assertEqual(len(set(written)), 1)
        self.assertIn(b'ANALYSIS = {"type": "buckling", "modes": 5}\n', written[0])

    def test_a_named_buckling_run_asks_the_type_first(self):
        path, text = self.run_setup(buckling_answers()[1:], run_name="named")
        self.assertEqual(path.parent.name, "named")
        self.assertNotIn("Name for this run", "".join(self.prompts))
        self.assertEqual(_load(path).ANALYSIS, {"type": "buckling", "modes": 5})

    def test_slash_b_at_the_type_question_goes_back_to_the_name(self):
        path, _ = self.run_setup(["first_try", "/b", "second", BUCKLING, ""] + ROLES_2
                                 + [B_SS304] + FACTORS_ENTER + WRITE)
        self.assertEqual(path.parent.name, "second")
        self.assertFalse(run_layout.run_root(self.project_dir, "first_try").exists())


# --------------------------------------------------------------------------- clause (1): the roles
class RoleTests(_Fixture):
    def test_a_face_is_offered_the_supports_a_force_a_pressure_and_nothing(self):
        _, text = self.run_setup(buckling_answers())
        for tag in ("FIXED_END", "LOAD_FACE"):
            block = text.split(f"What is {tag} for?", 1)[1].split("/b back", 1)[0]
            self.assertIn("1. Fully fixed - clamped, cannot move at all\n", block)
            self.assertIn("2. Held in one direction only - a support, not a symmetry plane\n", block)
            self.assertIn("3. Carries a force\n", block)
            self.assertIn("4. Carries a pressure\n", block)
            self.assertIn("5. Nothing - not used in this run (default)\n", block)
            self.assertNotIn("6.", block)
            self.assertNotIn("Prescribed displacement", block)
            self.assertNotIn("symmetry plane or a support", block)

    def test_an_edge_is_offered_the_supports_and_nothing_only(self):
        roles = ROLES_2 + ["4", "force", "pressure", ""] + NOTHING
        path, text = self.run_setup(buckling_answers(roles=roles), four_tags=True)
        block = text.split("What is TIP_EDGE for?", 1)[1].split("/b back", 1)[0]
        self.assertIn("1. Fully fixed - clamped, cannot move at all\n", block)
        self.assertIn("2. Held in one direction only - a support, not a symmetry plane\n", block)
        self.assertIn("3. Nothing - not used in this run (default)\n", block)
        self.assertNotIn("4.", block)
        self.assertNotIn("Carries", block)
        self.assertEqual(text.count("Enter 1 to 3, or the name of an option."), 3)
        self.assertEqual(_load(path).CONSTRAINTS, [{"target": "FIXED_END", "dof": [1, 2, 3]}])

    def test_a_prescribed_displacement_or_a_sixth_answer_is_refused_and_asked_again(self):
        roles = FIXED + ["6", "displacement", "prescribed"] + FORCE_MINUS_X
        path, text = self.run_setup(buckling_answers(roles=roles))
        self.assertEqual(text.count("Enter 1 to 5, or the name of an option."), 3)
        source = path.read_text(encoding="utf-8")
        self.assertNotIn('"value"', source)

    def test_no_static_only_offset_modal_or_known_answer_question_is_asked(self):
        _, text = self.run_setup(buckling_answers())
        asked = text + "".join(self.prompts)        # a typed-value prompt is not printed to stdout
        for question in STATIC_ONLY_QUESTIONS + ("Offset from the centroid", "Offset distance",
                                                 "Lowest frequency", "Number of modes",
                                                 "Gravity g", "Displacement in mm",
                                                 "Which known-answer check?"):
            self.assertNotIn(question, asked)

    def test_the_file_holds_no_gravity_symmetry_plane_validation_or_offset(self):
        path, _ = self.run_setup(buckling_answers())
        module = _load(path)
        self.assertEqual(module.CONSTRAINTS, [{"target": "FIXED_END", "dof": [1, 2, 3]}])
        self.assertEqual(module.LOADS, [{"target": "LOAD_FACE", "type": "force",
                                         "vector": [-300.0, 0.0, 0.0]}])
        self.assertEqual(module.ANALYSIS, {"type": "buckling", "modes": 5})
        for name in ("GRAVITY", "SYMMETRY_PLANE", "VALIDATION"):
            self.assertFalse(hasattr(module, name), name)
        self.assertNotIn('"offset"', path.read_text(encoding="utf-8"))

    def test_the_a5_lines_stand_under_the_tag_count_on_a_buckling_run_only(self):
        _, text = self.run_setup(buckling_answers())
        first = text.index("  " + setup_run.BUCKLING_RULE[0] + "\n")
        second = text.index("  " + setup_run.BUCKLING_RULE[1] + "\n")
        self.assertLess(text.index("2 tagged entities. For each one, say what it does."), first)
        self.assertLess(first, second)
        self.assertLess(second, text.index("Press Enter to take the default shown in brackets."))
        self.assertLess(second, text.index("What is FIXED_END for?"))
        self.assertEqual(setup_run.BUCKLING_RULE, (
            "A buckling run needs at least one face or edge that is fully fixed or held in one "
            "direction, and at least one force or pressure.",
            "Every force and pressure is multiplied by the same buckling factor: critical load = "
            "factor x applied load. Give each load at its working size."))
        _, static = self.run_setup(STRAIGHT)
        self.assertNotIn(setup_run.BUCKLING_RULE[0], static)

    def test_the_a2_note_follows_role_2_on_a_buckling_run(self):
        path, text = self.run_setup(buckling_answers(roles=["2", "1"] + FORCE_MINUS_X))
        self.assertEqual(text.count(note(setup_run.BUCKLING_SYMMETRY_NOTE)), 1)
        self.assertEqual(" ".join(setup_run.BUCKLING_SYMMETRY_NOTE),
                         "Note: use this for a real support only. A buckled shape that is not "
                         "symmetric about this face can have the lowest critical load, and it would "
                         "be missed.")
        self.assertLess(text.index("What is FIXED_END for?"),
                        text.index(setup_run.BUCKLING_SYMMETRY_NOTE[0]))
        self.assertLess(text.index(setup_run.BUCKLING_SYMMETRY_NOTE[0]),
                        text.index("Held in which direction?"))
        self.assertNotIn(setup_run.MODAL_SYMMETRY_NOTE[0], text)
        self.assertEqual(_load(path).CONSTRAINTS, [{"target": "FIXED_END", "dof": [1]}])


class LoadQuestionTests(_Fixture):
    def test_the_force_direction_has_no_default(self):
        path, text = self.run_setup(buckling_answers(roles=FIXED + ["3", "", "1", "-300"]))
        self.assertEqual(text.count("Enter 1 to 3, or the name of an option " + NO_DEFAULT), 1)
        block = text.split("Which direction does the force act along?", 1)[1].split("/b back", 1)[0]
        self.assertNotIn("(default)", block)
        # the direction asked twice with no default, and the material (no default on a new run)
        self.assertEqual(self.prompts.count("  > "), 3)
        self.assertEqual(_load(path).LOADS[0]["vector"], [-300.0, 0.0, 0.0])

    def test_a_signed_axis_is_taken_with_no_default(self):
        path, _ = self.run_setup(buckling_answers(roles=FIXED + ["3", "-x", "-300"]))
        self.assertEqual(_load(path).LOADS[0]["vector"], [-300.0, 0.0, 0.0])

    def test_the_force_size_has_no_default_and_refuses_zero_and_non_finite_numbers(self):
        roles = FIXED + ["3", "1", "", "0", "nan", "inf", "-inf", "-300"]
        path, text = self.run_setup(buckling_answers(roles=roles))
        size_prompt = "  Total force in newtons (negative acts the other way) > "
        self.assertEqual(self.prompts.count(size_prompt), 6)
        self.assertEqual(text.count("That is not a number."), 1)
        self.assertEqual(text.count(setup_run.BUCKLING_ZERO_LOAD), 1)
        self.assertEqual(text.count(setup_run.BUCKLING_NOT_FINITE), 3)
        self.assertEqual(_load(path).LOADS[0]["vector"], [-300.0, 0.0, 0.0])

    def test_the_pressure_has_no_default_and_refuses_zero_and_non_finite_numbers(self):
        roles = FIXED + ["4", "", "0", "nan", "2.5"]
        path, text = self.run_setup(buckling_answers(roles=roles))
        self.assertEqual(self.prompts.count("  Pressure in MPa > "), 4)
        self.assertEqual(text.count(setup_run.BUCKLING_ZERO_LOAD), 1)
        self.assertEqual(text.count(setup_run.BUCKLING_NOT_FINITE), 1)
        self.assertEqual(_load(path).LOADS, [{"target": "LOAD_FACE", "type": "pressure",
                                              "magnitude": 2.5}])

    def test_slash_b_at_the_size_shows_the_earlier_direction_as_the_default(self):
        path, text = self.run_setup(buckling_answers(roles=FIXED + ["3", "2", "/b", "", "-300"]))
        second = text.split("Which direction does the force act along?")[2].split("/b back", 1)[0]
        self.assertIn("2. y (default)", second)
        self.assertEqual(_load(path).LOADS[0]["vector"], [0.0, -300.0, 0.0])


# --------------------------------------------------------------------------- clause (5): must fail
class MissingLoadOrSupportTests(_Fixture):
    def test_no_load_is_named_in_place_and_the_roles_are_asked_again(self):
        path, text = self.run_setup(buckling_answers(roles=FIXED + NOTHING + [""] + FORCE_MINUS_X))
        self.assertEqual(text.count(setup_run.BUCKLING_NO_LOAD_LINE), 1)
        self.assertNotIn(setup_run.BUCKLING_NO_SUPPORT_LINE, text)
        self.assertEqual(text.count(SAY_AGAIN), 1)
        self.assertEqual(text.count("What is FIXED_END for?"), 2)
        self.assertEqual(text.count("What is LOAD_FACE for?"), 2)
        self.assertLess(text.index(setup_run.BUCKLING_NO_LOAD_LINE), text.index(SAY_AGAIN))
        self.assertLess(text.index(SAY_AGAIN), text.index("Which material?"))
        self.assertEqual(text.count("SUMMARY"), 1)
        module = _load(path)
        self.assertEqual(module.CONSTRAINTS, [{"target": "FIXED_END", "dof": [1, 2, 3]}])
        self.assertEqual(len(module.LOADS), 1)

    def test_no_support_is_named_in_place_and_the_roles_are_asked_again(self):
        roles = [""] + FORCE_MINUS_X + ["1", "", "", ""]     # again: fixed, the force kept
        path, text = self.run_setup(buckling_answers(roles=roles))
        self.assertEqual(text.count(setup_run.BUCKLING_NO_SUPPORT_LINE), 1)
        self.assertNotIn(setup_run.BUCKLING_NO_LOAD_LINE, text)
        self.assertEqual(text.count(SAY_AGAIN), 1)
        module = _load(path)
        self.assertEqual(module.CONSTRAINTS, [{"target": "FIXED_END", "dof": [1, 2, 3]}])
        self.assertEqual(module.LOADS[0]["vector"], [-300.0, 0.0, 0.0])

    def test_neither_names_both_and_the_a4_words_are_kept(self):
        path, text = self.run_setup(buckling_answers(roles=["", ""] + ROLES_2))
        self.assertEqual(text.count(setup_run.BUCKLING_NO_LOAD_LINE), 1)
        self.assertEqual(text.count(setup_run.BUCKLING_NO_SUPPORT_LINE), 1)
        self.assertEqual(setup_run.BUCKLING_NO_LOAD_LINE,
                         "No tag carries a force or a pressure; a buckling run needs at least one.")
        self.assertEqual(setup_run.BUCKLING_NO_SUPPORT_LINE,
                         "No tag is fully fixed or held in one direction; a buckling run needs at "
                         "least one support.")
        self.assertTrue(path.is_file())

    def test_the_roles_are_asked_again_until_both_are_there(self):
        roles = FIXED + NOTHING + ["", ""] + [""] + FORCE_MINUS_X
        _, text = self.run_setup(buckling_answers(roles=roles))
        self.assertEqual(text.count(setup_run.BUCKLING_NO_LOAD_LINE), 2)
        self.assertEqual(text.count("What is LOAD_FACE for?"), 3)

    def test_slash_b_at_the_first_role_asked_again_steps_back_to_the_last_role(self):
        path, text = self.run_setup(buckling_answers(roles=FIXED + NOTHING + ["/b"] + FORCE_MINUS_X))
        self.assertEqual(text.count("What is FIXED_END for?"), 2)
        self.assertEqual(text.count("What is LOAD_FACE for?"), 2)
        self.assertEqual(len(_load(path).LOADS), 1)

    def test_slash_q_while_the_roles_are_asked_again_writes_nothing(self):
        project = self.project()
        with typed(*(B_PRELUDE + FIXED + NOTHING + ["/q"])) as (_, out), \
                self.assertRaises(prompts.ChainCancelled):
            setup_run.setup_run(project)
        self.assertIn(setup_run.BUCKLING_NO_LOAD_LINE, out.getvalue())
        self.assertNotIn("SUMMARY", out.getvalue())
        self.assertNotIn("Which material?", out.getvalue())
        self.assert_nothing_written(project)

    def test_the_end_of_the_answers_writes_nothing(self):
        message, text, project = self.refused(B_PRELUDE + FIXED + NOTHING)
        self.assertEqual(message, "Cancelled. Nothing was written.")
        self.assertIn(setup_run.BUCKLING_NO_LOAD_LINE, text)
        self.assertNotIn("SUMMARY", text)
        self.assert_nothing_written(project)

    def test_another_problem_after_the_roles_is_refused_and_nothing_is_written(self):
        # a fault of the questions (here forced: LOAD_FACE answers as an offset force)
        real = setup_run._entity_role_from_state

        def faulty(state, name):
            if name == "LOAD_FACE":
                return {"kind": "load", "type": "force", "vector": [-300.0, 0.0, 0.0],
                        "offset": [0.0, 5.0, 0.0]}
            return real(state, name)

        with mock.patch.object(setup_run, "_entity_role_from_state", faulty):
            message, text, project = self.refused(buckling_answers())
        self.assertIn("an offset force cannot be part of a buckling run", message)
        self.assertTrue(message.endswith("Nothing was written."))
        self.assertNotIn("Which material?", text)
        self.assert_nothing_written(project)


class WriteGuardTests(_Fixture):
    """R-1 last sentence, R-2 (c): a configuration with no load (or no support) that reaches the
    write step anyway is refused by analysis_options.buckling_problems, nothing written."""
    BLOCK = {"type": "buckling", "modes": 5}

    def test_the_guard_refuses_no_load_and_no_support_in_buckling_problems_words(self):
        fixed = [{"target": "FIXED_END", "dof": [1, 2, 3]}]
        force = [{"target": "LOAD_FACE", "type": "force", "vector": [-300.0, 0.0, 0.0]}]
        no_load = setup_run.buckling_write_problems(self.BLOCK, fixed, [], None, False, "ss304")
        self.assertEqual(len(no_load), 1)
        self.assertTrue(no_load[0].startswith(NO_LOAD_WORDS))
        no_support = setup_run.buckling_write_problems(self.BLOCK, [], force, None, False, "ss304")
        self.assertTrue(no_support[0].startswith(NO_SUPPORT_WORDS))
        self.assertEqual(setup_run.buckling_write_problems(self.BLOCK, fixed, force, None, False,
                                                           "ss304"), [])
        plastic = setup_run.buckling_write_problems(self.BLOCK, fixed, force, None, False,
                                                    "benchmark_plastic")
        self.assertIn("has a plasticity curve", plastic[0])
        self.assertEqual(setup_run.buckling_write_problems(None, fixed, force, None, False, "ss304"),
                         ["ANALYSIS in run_config.py must be a dictionary."])

    def test_a_driven_set_up_with_no_load_that_reaches_the_write_step_is_refused(self):
        with mock.patch.object(setup_run, "_buckling_role_problems", lambda c, l: []):
            message, text, project = self.refused(buckling_answers(roles=FIXED + NOTHING))
        self.assertIn("SUMMARY", text)                  # it reached the write step
        self.assertTrue(message.startswith(NO_LOAD_WORDS))
        self.assertTrue(message.endswith("Nothing was written."))
        self.assert_nothing_written(project)

    def test_a_driven_set_up_with_no_support_that_reaches_the_write_step_is_refused(self):
        with mock.patch.object(setup_run, "_buckling_role_problems", lambda c, l: []):
            message, _, project = self.refused(buckling_answers(roles=NOTHING + FORCE_MINUS_X))
        self.assertTrue(message.startswith(NO_SUPPORT_WORDS))
        self.assert_nothing_written(project)


# --------------------------------------------------------------------------- material and factors
class MaterialTests(_Fixture):
    def setUp(self):
        self._lib = tempfile.TemporaryDirectory()
        self.addCleanup(self._lib.cleanup)
        library = Path(self._lib.name)
        base = json.loads((material_loader.LIBRARY_DIR / "ss304.json").read_text(encoding="utf-8"))
        plastic = json.loads((material_loader.LIBRARY_DIR / "benchmark_plastic.json")
                             .read_text(encoding="utf-8"))
        (library / "a_plastic.json").write_text(json.dumps(dict(plastic, name="a_plastic")),
                                                encoding="utf-8")
        (library / "steel_good.json").write_text(json.dumps(dict(base, name="steel_good")),
                                                 encoding="utf-8")
        nodens = {k: v for k, v in base.items() if k != "density"}
        (library / "steel_nodens.json").write_text(json.dumps(dict(nodens, name="steel_nodens")),
                                                   encoding="utf-8")
        patcher = mock.patch.object(material_loader, "LIBRARY_DIR", library)
        patcher.start()
        self.addCleanup(patcher.stop)
        # the library is now [a_plastic, steel_good, steel_nodens]; a buckling run lists 1, 2

    def answers(self, material):
        return B_PRELUDE + ROLES_2 + list(material) + FACTORS_ENTER + WRITE

    def test_the_materials_without_a_plasticity_curve_are_listed_with_no_default(self):
        path, text = self.run_setup(self.answers(["", "2"]))
        self.assertEqual(_load(path).MATERIAL, "steel_nodens")      # no density is accepted
        block = text.split("Which material?", 1)[1].split("/b back", 1)[0]
        self.assertIn("1. steel_good\n", block)
        self.assertIn("2. steel_nodens\n", block)
        self.assertNotIn("(default)", block)
        self.assertNotIn("a_plastic", text)
        self.assertEqual(text.count("Enter 1 to 2, or the name of an option " + NO_DEFAULT), 1)
        self.assertEqual(text.count(note(setup_run.BUCKLING_MATERIAL_NOTE)), 1)
        self.assertEqual(" ".join(setup_run.BUCKLING_MATERIAL_NOTE),
                         "A buckling run needs the material's elastic constants; materials with a "
                         "plasticity curve are not listed.")
        self.assertLess(text.index(setup_run.BUCKLING_MATERIAL_NOTE[0]), text.index("Which material?"))

    def test_the_list_is_the_materials_fea_setup_config_accepts_on_a_buckling_run(self):
        project = self.project()
        config = _json_config('{"target": "FIXED_END", "dof": [1, 2, 3]}',
                              '{"target": "LOAD_FACE", "type": "force", "vector": [-300.0, 0.0, 0.0]}',
                              5)
        accepted = [name for name in material_loader.available_materials()
                    if not setup_config.validate_config(project, "x", dict(config, material=name))]
        self.assertEqual(setup_run.buckling_materials(), (accepted, []))
        self.assertEqual(accepted, ["steel_good", "steel_nodens"])

    def test_a_material_that_cannot_be_read_is_named_and_not_listed(self):
        (material_loader.LIBRARY_DIR / "broken.json").write_text("{", encoding="utf-8")
        path, text = self.run_setup(self.answers(["1"]))
        self.assertEqual(_load(path).MATERIAL, "steel_good")
        self.assertIn("Not listed: Material file", text)
        self.assertIn("broken.json is not valid JSON", text)

    def test_no_usable_material_is_refused_and_nothing_is_written(self):
        (material_loader.LIBRARY_DIR / "steel_good.json").unlink()
        (material_loader.LIBRARY_DIR / "steel_nodens.json").unlink()
        message, text, project = self.refused(B_PRELUDE + ROLES_2)
        self.assertIn("No material of the library can be used for a buckling run", message)
        self.assertTrue(message.endswith("Nothing was written."))
        self.assertNotIn("Which material?", text)
        self.assert_nothing_written(project)

    def test_the_real_library_lists_the_materials_without_a_plasticity_curve(self):
        with mock.patch.object(material_loader, "LIBRARY_DIR",
                               Path(material_loader.__file__).parent / "library"):
            expected = [name for name in material_loader.available_materials()
                        if not material_loader.has_plasticity(material_loader.load_material(name))]
            self.assertEqual(setup_run.buckling_materials(), (expected, []))
            self.assertIn("ss304", expected)


class FactorTests(_Fixture):
    def test_enter_takes_five_stored_as_an_int_under_the_a6_words(self):
        path, text = self.run_setup(buckling_answers())
        analysis = _load(path).ANALYSIS
        self.assertEqual(analysis, {"type": "buckling", "modes": 5})
        self.assertIs(type(analysis["modes"]), int)
        self.assertIn("  Number of buckling factors to find, 1 to 200 [5] > ", self.prompts)
        self.assertEqual(text.count(note(setup_run.BUCKLING_FACTORS_NOTE)), 1)
        self.assertEqual(" ".join(setup_run.BUCKLING_FACTORS_NOTE),
                         "The run finds the lowest factors; a negative one means the part buckles "
                         "only under the reversed loads, so ask for a few.")
        self.assertEqual(setup_run.BUCKLING_FACTORS_OFFERED, 5)

    def test_bad_counts_are_refused_in_place(self):
        limit = analysis_options.MODES_LIMIT
        path, text = self.run_setup(buckling_answers(
            factors=["0", str(limit + 1), "-1", "10.5", "nan", "8"]))
        self.assertEqual(_load(path).ANALYSIS, {"type": "buckling", "modes": 8})
        self.assertEqual(text.count(FACTOR_WORDS), 3)
        self.assertEqual(text.count("That is not a whole number."), 2)
        self.assertEqual(len([p for p in self.prompts if "Number of buckling factors" in p]), 6)

    def test_the_limit_and_one_are_accepted(self):
        for count in (analysis_options.MODES_LIMIT, 1):
            with self.subTest(count=count):
                path, _ = self.run_setup(buckling_answers(factors=[str(count)]))
                self.assertEqual(_load(path).ANALYSIS["modes"], count)

    def test_slash_b_at_the_count_goes_back_to_the_material(self):
        path, text = self.run_setup(buckling_answers(factors=["/b", "", "7"]))
        self.assertEqual(text.count("Which material?"), 2)
        again = text.split("Which material?")[2].split("/b back", 1)[0]
        self.assertIn(f"{B_SS304}. ss304 (default)", again)    # the earlier answer, the default
        self.assertEqual(_load(path).ANALYSIS["modes"], 7)


# --------------------------------------------------------------------------- summary, confirmation
class SummaryAndConfirmTests(_Fixture):
    ROLES_4 = ROLES_2 + ["2", "2"] + ["4", "0.5"]   # TIP_EDGE held in y, TOP_FACE 0.5 MPa

    def test_the_summary_lists_every_support_load_the_material_and_the_factor_count(self):
        _, text = self.run_setup(buckling_answers(roles=self.ROLES_4, factors=["8"]), four_tags=True)
        summary = text.split("SUMMARY", 1)[1].split("Write this configuration?", 1)[0]
        for line in (f"  {'FIXED_END':<20} fully fixed\n", f"  {'TIP_EDGE':<20} held in y\n",
                     f"  {'LOAD_FACE':<20} 300 N along -x\n", f"  {'TOP_FACE':<20} 0.5 MPa pressure\n",
                     f"  {'material':<20} ss304\n", f"  {'analysis':<20} buckling, 8 factors\n"):
            self.assertIn(line, summary)
        self.assertNotIn("modes", summary)
        _, text = self.run_setup(buckling_answers(factors=["1"]))
        self.assertIn(f"  {'analysis':<20} buckling, 1 factor\n", text.split("SUMMARY", 1)[1])

    def test_the_confirmation_offers_the_buckling_known_answer_case(self):
        # G5.2.3.c (C3): the moved pin of R-6; the third option leads to the buckling case
        path, text = self.run_setup(buckling_answers(roles=FIXED + ["3", "1", "-1000"],
                                                     tail=["3", "1", "1"]))
        block = text.split("Write this configuration?", 1)[1].split("/b back", 1)[0]
        self.assertIn("1. Yes (default)", block)
        self.assertIn("2. No, cancel", block)
        self.assertIn("3. Add a known-answer check (VALIDATION case) first, then write", block)
        self.assertIn(f"1. {setup_run.BUCKLING_CASE_LABEL}", text)
        self.assertEqual(_load(path).VALIDATION, {"case": analysis_options.BUCKLING_CASE})
        self.assertEqual(text.count("Write this configuration?"), 1)
        self.assertNotIn("Overwrite it?", text)

    def test_no_cancels_and_writes_nothing(self):
        message, _, project = self.refused(buckling_answers(tail=["2"]))
        self.assertEqual(message, "Cancelled. Nothing was written.")
        self.assert_nothing_written(project)

    def test_the_closing_lines_carry_the_words_of_fea_setup_config(self):
        path, text = self.run_setup(buckling_answers())
        written = "\n".join(f"  {line}" for line in setup_config.written_message(path).splitlines())
        self.assertIn(written + "\n", text)
        self.assertIn(analysis_options.BUCKLING_LOADS_SCALED, written)


# --------------------------------------------------------------------------- clause (2): parity
class ParityTests(_Fixture):
    FIXED_JSON = '{"target": "FIXED_END", "dof": [1, 2, 3]}'
    FORCE_JSON = '{"target": "LOAD_FACE", "type": "force", "vector": [-300.0, 0.0, 0.0]}'
    CASES = {
        "one force": (ROLES_2 + NOTHING + NOTHING, FACTORS_ENTER, FIXED_JSON, FORCE_JSON, 5),
        "a force and a pressure": (ROLES_2 + NOTHING + ["4", "0.5"], FACTORS_ENTER, FIXED_JSON,
                                   FORCE_JSON + ', {"target": "TOP_FACE", "type": "pressure", '
                                                '"magnitude": 0.5}', 5),
        "edge held in y, a pressure, 8 factors": (
            FIXED + ["4", "-1.5"] + ["2", "2"] + NOTHING, ["8"],
            FIXED_JSON + ', {"target": "TIP_EDGE", "dof": [2]}',
            '{"target": "LOAD_FACE", "type": "pressure", "magnitude": -1.5}', 8),
    }

    def project_with_mesh_record(self, mesher, name="proj"):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        from tests import _project_builder as builder
        project = builder.bare_project(Path(tmp.name), name)
        builder.write_run(project, "prev")
        add_tags(project)
        mesh_run_state.save_state(run_layout.run_root(project, "prev"), mesher, 5.0, {"nodes": 1})
        self._before = self.tree(project)
        return project

    def headless(self, project, constraints_json, loads_json, modes):
        with contextlib.redirect_stdout(io.StringIO()):
            return setup_config.write_run_from_config(
                project, "my_run", _json_config(constraints_json, loads_json, modes))

    def test_byte_for_byte_on_a_tet_and_a_hex_mesh_record(self):
        for mesher in ("tet", "hex"):
            for label, (roles, factors, constraints_json, loads_json, modes) in self.CASES.items():
                with self.subTest(mesher=mesher, case=label):
                    guided, _ = self.run_setup(buckling_answers(roles=roles, factors=factors),
                                               project=self.project_with_mesh_record(mesher))
                    guided_project = self.project_dir
                    headless_project = self.project_with_mesh_record(mesher)
                    headless = self.headless(headless_project, constraints_json, loads_json, modes)
                    self.assertEqual(guided_project.name, headless_project.name)    # "proj"
                    self.assertNotEqual(guided_project, headless_project)
                    for project in (guided_project, headless_project):
                        self.assertEqual(mesh_run_state.load_state(
                            run_layout.run_root(project, "prev"))["mesher_type"], mesher)
                    self.assertEqual(guided.read_bytes(), headless.read_bytes())

    def test_the_project_name_line_is_the_only_line_that_differs_between_two_names(self):
        # the comparison can fail: another project name gives other bytes; set aside, equal
        guided, _ = self.run_setup(buckling_answers(roles=ROLES_2 + NOTHING + NOTHING),
                                   project=self.project_with_mesh_record("tet"))
        other = self.headless(self.project_with_mesh_record("tet", name="other"),
                              self.FIXED_JSON, self.FORCE_JSON, 5)
        self.assertNotEqual(guided.read_bytes(), other.read_bytes())
        self.assertEqual(guided.read_text(encoding="utf-8"),
                         other.read_text(encoding="utf-8").replace("other - my_run", "proj - my_run", 1))

    def test_another_answer_gives_other_bytes(self):
        guided, _ = self.run_setup(buckling_answers(roles=ROLES_2 + NOTHING + NOTHING, factors=["6"]),
                                   project=self.project_with_mesh_record("hex"))
        headless = self.headless(self.project_with_mesh_record("hex"), self.FIXED_JSON,
                                 self.FORCE_JSON, 5)
        self.assertNotEqual(guided.read_bytes(), headless.read_bytes())


# --------------------------------------------------------------------------- clause (3): the parent
class ParentBehaviourTests(_Fixture):
    def test_the_static_roles_defaults_and_offset_question_are_unchanged(self):
        _, text = self.run_setup(STRAIGHT)
        block = text.split("What is LOAD_FACE for?", 1)[1].split("/b back", 1)[0]
        for line in ("2. Held in one direction only - a symmetry plane or a support\n",
                     "3. Carries a force\n", "4. Carries a pressure\n",
                     "5. Nothing - only used for measuring results (default)\n",
                     "6. Prescribed displacement - moved a set distance in one direction\n"):
            self.assertIn(line, block)
        axis = text.split("Which direction does the force act along?", 1)[1].split("/b back", 1)[0]
        self.assertIn("2. y (default)", axis)
        self.assertIn("  Total force in newtons (negative acts the other way) [-500] > ", self.prompts)
        self.assertIn("Through the centroid, or offset?", text)
        self.assertIn("Include the part's own weight (gravity)?", text)
        self.assertIn("3. Add a known-answer check (VALIDATION case) first, then write", text)
        self.assertNotIn("Every force and pressure is multiplied", text)

    def test_the_static_pressure_default_is_unchanged(self):
        project = self.project()
        with typed(*(PRELUDE + ["1", "4", "/q"])) as (scripted, _), \
                self.assertRaises(prompts.ChainCancelled):
            setup_run.setup_run(project)
        self.assertIn("  Pressure in MPa [0.1] > ", scripted.prompts)

    def test_the_modal_roles_and_confirmation_are_unchanged(self):
        modal_ss304 = str(setup_run.modal_materials()[0].index("ss304") + 1)
        _, text = self.run_setup(["my_run", "2", "", "1", "", modal_ss304, "", "", "1"])
        block = text.split("What is LOAD_FACE for?", 1)[1].split("/b back", 1)[0]
        self.assertIn("2. Held in one direction only - a symmetry plane or a support\n", block)
        self.assertIn("3. Nothing - only used for measuring results (default)\n", block)
        self.assertIn("3. Add a known-answer check (VALIDATION case) first, then write", text)
        self.assertNotIn("buckling", text.split(setup_run.ANALYSIS_TYPE_QUESTION, 1)[1]
                         .split("Where do this run's", 1)[1])


# --------------------------------------------------------------------------- the edit (G5.2.3.a2)
class EditTests(_Fixture):
    """G5.2.3.a2 E5, the moved pin: R-7's refusal is gone; this is row (1) of G5.2.3.a2."""

    def test_editing_a_buckling_run_changes_the_factor_count_and_a_load_size(self):
        project = self.project()
        config = _json_config(ParityTests.FIXED_JSON, ParityTests.FORCE_JSON, 5)
        with contextlib.redirect_stdout(io.StringIO()):
            path = setup_config.write_run_from_config(project, "buck", config)
        # roles: Enter, Enter, direction Enter, size -1500; material Enter; factors 8; overwrite
        # yes; write Enter
        with typed("", "", "", "-1500", "", "8", "2", "") as (scripted, out):
            setup_run.setup_run(project, "buck", edit=True)
        self.assertEqual(scripted.remaining, [])
        module = _load(path)
        parsed = analysis_options.parse_analysis(module.ANALYSIS)
        self.assertEqual((parsed.type, parsed.modes), (analysis_options.BUCKLING, 8))
        self.assertEqual(module.LOADS, [{"target": "LOAD_FACE", "type": "force",
                                         "vector": [-1500.0, 0.0, 0.0]}])
        self.assertIn("  buckling factors      5 -> 8\n", out.getvalue())
        self.assertNotIn(config_patch.analysis_type_refusal({"type": "buckling", "modes": 5}),
                         out.getvalue())


# --------------------------------------------------------------------------- A9 and helpers
class BlockDocstringTests(unittest.TestCase):
    def test_the_buckling_docstring_no_longer_says_not_solved(self):
        lines = setup_run.buckling_block_lines({"type": "buckling", "modes": 5})
        text = "\n".join(lines)
        self.assertEqual(len(lines), 7)
        self.assertNotIn("Not solved in this version", " ".join(text.split()))
        self.assertIn("solved by fea run as one *BUCKLE step", text)
        self.assertTrue(lines[0] == 'ANALYSIS = {"type": "buckling", "modes": 5}')


class AskAxisTests(unittest.TestCase):
    def test_no_default_refuses_enter_with_the_words_of_ask_choice(self):
        with typed("", "-y") as (scripted, out):
            key = setup_run.ask_axis("Which way?", [("1", "x"), ("2", "y"), ("3", "z")], default=None)
        self.assertEqual(key, "2")
        self.assertEqual(scripted.prompts, ["  > ", "  > "])
        self.assertIn("Enter 1 to 3, or the name of an option (there is no default).", out.getvalue())
        self.assertNotIn("(default)", out.getvalue())

    def test_the_default_is_unchanged_for_the_other_callers(self):
        with typed("") as (scripted, _):
            key = setup_run.ask_axis("Which way?", [("1", "x"), ("2", "y"), ("3", "z")], default=2)
        self.assertEqual((key, scripted.prompts), ("2", ["  > [2] "]))


if __name__ == "__main__":
    unittest.main()
