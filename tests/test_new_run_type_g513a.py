"""
G5.1.3.a: the guided set-up of a NEW run asks the analysis type right after the run name.

Driven headless by scripted answers against temporary projects (no mesh, no solver, no Gmsh):

  * the type question stands between `Name for this run` and the tags question; Enter = static,
    and a static run asks and writes what it asked and wrote before (the moved built tests);
  * a modal run is offered the support roles only (fully fixed, held in one direction, nothing),
    asks no gravity, symmetry-plane, large-deflection or strain question, then the material, the
    number of modes and the optional frequency range; every refusal is one of
    solving.analysis_options, asked again in place;
  * its run_config.py is byte for byte the one `fea setup --config` writes from a JSON with the same
    answers and number types (modes an int, the range two floats), with and without a range, in a
    project whose earlier run carries a tet and a hex mesh record. Both projects are named "proj",
    so the docstring line with the project name is the same line in both files.

Run with:
    python -m unittest tests.test_new_run_type_g513a -v
"""

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core import prompts, run_layout
from core.logging_setup import PipelineError
from core.materials import material_loader
from meshing import mesh_run_state
from solving import analysis_options
from tagging import interactive, setup_config, setup_run
from tests import _project_builder as builder
from tests._scripted import typed
from tests.test_setup_step_back import PRELUDE, STRAIGHT, SetupFixture

SS304 = "6"                     # position in the real material library (the static list)
# position on the material list of a MODAL run (E-1: only the materials a modal run accepts)
MODAL_SS304 = str(setup_run.modal_materials()[0].index("ss304") + 1)
MODAL = "2"                     # the second answer of "Analysis type"
# name, modal, Enter at "Where do this run's tags come from?" (replicate the tags of "prev")
MODAL_PRELUDE = ["my_run", MODAL, ""]
FIXED_END_FIXED = ["1"]
LOAD_FACE_NONE = [""]           # Enter = "Nothing" (number 3 on the modal list)
LOAD_FACE_HELD_Y = ["2", "2"]   # held in one direction only, y
MODES_ENTER = [""]              # 10, the number shown
NO_RANGE = [""]
RANGE_0_500 = ["0", "500"]
WRITE = ["1"]

MODES_WORDS = f"ANALYSIS 'modes' must be a whole number from 1 to {analysis_options.MODES_LIMIT}"
RANGE_WORDS = "ANALYSIS 'frequency_range' must be two finite numbers [low, high] in Hz"
STATIC_ONLY_QUESTIONS = ("Include the part's own weight (gravity)?",
                         "Is this run symmetric about a plane?",
                         "allow for large deflection",
                         "Should the results also include the strain?")
# The words of the Owner's Eye (EYE.md E-1 to E-4), as the screen shows them
MATERIAL_NOTE = ("A modal run needs the material's elastic constants and density; materials\n"
                 "      without a density, or with a plasticity curve, are not listed.")
RANGE_NOTE = ("Optional: search only between two frequencies, in Hz. The run finds up to the\n"
              "      number of modes above, inside this range; it may find fewer. Press Enter to\n"
              "      search without a range.")
SYMMETRY_NOTE = ("Note: with a symmetry plane, the run finds only the modes that are\n"
                 "      symmetric about it. Modes that are not symmetric are left out.")
SUPPORT_RULE = ("A modal run needs at least one face or edge that is fully fixed or held in one "
                "direction.")
NO_SUPPORT_WORDS = "A modal analysis needs at least one support"


def modal_answers(roles=FIXED_END_FIXED + LOAD_FACE_NONE, material=MODAL_SS304, modes=MODES_ENTER,
                  span=NO_RANGE, tail=WRITE):
    return MODAL_PRELUDE + list(roles) + [material] + list(modes) + list(span) + list(tail)


def _load(path):
    spec = importlib.util.spec_from_file_location("_t_g513a", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _json_config(roles_json: str, analysis_json: str) -> dict:
    """The JSON of `fea setup --config`, spelled as text: modes an int, the range two floats."""
    return json.loads('{"material": "ss304", "constraints": [' + roles_json + '], "loads": [], '
                      '"analysis": ' + analysis_json + '}')


class _Fixture(SetupFixture):
    def run_setup(self, answers, project=None, run_name=None):
        project = project or self.make_project()
        self.project = project
        with typed(*answers) as (scripted, out):
            path = setup_run.setup_run(project, run_name)
        self.prompts = scripted.prompts
        self.assertEqual(scripted.remaining, [])
        return path, out.getvalue()

    def refused(self, answers):
        project = self.make_project()
        with typed(*answers) as (_, out), self.assertRaises(PipelineError) as raised:
            setup_run.setup_run(project)
        return str(raised.exception), out.getvalue(), project


class TypeQuestionTests(_Fixture):
    def test_the_type_question_comes_after_the_name_and_before_the_tags_question(self):
        _, text = self.run_setup(STRAIGHT)
        # the scripted input does not print its prompt: the first prompt read is the name's
        self.assertIn("Name for this run", self.prompts[0])
        self.assertEqual(text.count(setup_run.ANALYSIS_TYPE_QUESTION), 1)
        self.assertLess(text.index(setup_run.ANALYSIS_TYPE_QUESTION),
                        text.index("Where do this run's tags come from?"))
        block = text.split(setup_run.ANALYSIS_TYPE_QUESTION, 1)[1].split("Where do this run's", 1)[0]
        self.assertIn("1. static  -  ", block)
        self.assertIn("(the standard analysis) (default)", block)
        self.assertIn("2. modal  -  ", block)
        self.assertIn("  > [1] ", self.prompts[1])

    def test_enter_the_number_and_the_word_static_write_the_same_bytes(self):
        written = []
        for answer in ("", "1", "static", "s"):
            with self.subTest(answer=answer):
                path, text = self.run_setup(["my_run", answer] + STRAIGHT[2:])
                written.append(path.read_bytes())
                self.assertIn("Include the part's own weight (gravity)?", text)
        self.assertEqual(len(set(written)), 1)
        self.assertNotIn(b"ANALYSIS =", written[0])

    def test_slash_b_at_the_type_question_goes_back_to_the_name(self):
        path, _ = self.run_setup(["first_try", "/b", "second", MODAL, ""]
                                 + FIXED_END_FIXED + LOAD_FACE_NONE + [MODAL_SS304] + MODES_ENTER
                                 + NO_RANGE + WRITE)
        self.assertEqual(path.parent.name, "second")
        self.assertIn("Name for this run", self.prompts[2])
        self.assertIn("[first_try]", self.prompts[2])      # the earlier name is the default
        self.assertFalse(run_layout.run_root(self.project, "first_try").exists())

    def test_a_named_run_asks_the_type_first_and_slash_b_there_cancels(self):
        project = self.make_project()
        with typed("/b") as (_, out), self.assertRaises(prompts.ChainCancelled):
            setup_run.setup_run(project, "named")
        self.assertIn(setup_run.ANALYSIS_TYPE_QUESTION, out.getvalue())
        self.assertNotIn("Name for this run", out.getvalue())
        self.assert_nothing_written(project)

    def test_a_named_modal_run_is_written(self):
        path, _ = self.run_setup(modal_answers()[1:], run_name="named")
        self.assertEqual(path.parent.name, "named")
        self.assertEqual(_load(path).ANALYSIS, {"type": "modal", "modes": 10})

    def test_the_edit_asks_no_type_question(self):
        project = self.make_project()
        builder.write_run(project, "second")
        with typed(*([""] * 10), "2", "") as (scripted, out):
            setup_run.setup_run(project, "second", edit=True)
        self.assertEqual(scripted.remaining, [])
        self.assertNotIn(setup_run.ANALYSIS_TYPE_QUESTION, out.getvalue())


class NoTerminalTests(unittest.TestCase):
    """A first run (no earlier run, so new tags) without a terminal is refused with the words of
    interactive.tag_interactively BEFORE the type question; nothing is launched or made."""

    def test_the_refusal_comes_before_the_type_question(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        project = builder.geometry_only(Path(tmp.name), "empty")
        from core import project_files
        project_files.ensure_project_files(project)
        launched = []
        with mock.patch.dict(os.environ, {"FEA_NO_GUI": ""}), \
                mock.patch.object(interactive, "_stdin_is_terminal", lambda: False), \
                mock.patch("viewing.native_gmsh.find_native_gmsh", lambda: Path("/x/gmsh")), \
                mock.patch("viewing.native_gmsh.launch", lambda *a: launched.append(a)), \
                typed("first", "2", "", "") as (scripted, out), \
                self.assertRaises(PipelineError) as ctx:
            setup_run.setup_run(project)
        self.assertIn("needs a terminal", str(ctx.exception))
        self.assertNotIn(setup_run.ANALYSIS_TYPE_QUESTION, out.getvalue())
        self.assertEqual(scripted.remaining, ["2", "", ""])
        self.assertEqual(launched, [])
        self.assertEqual(os.listdir(run_layout.runs_dir(project)), [])


class ModalRolesTests(_Fixture):
    def test_only_the_support_roles_and_nothing_are_offered(self):
        _, text = self.run_setup(modal_answers())
        for tag in ("FIXED_END", "LOAD_FACE"):
            block = text.split(f"What is {tag} for?", 1)[1].split("/b back", 1)[0]
            self.assertIn("1. Fully fixed - clamped, cannot move at all", block)
            self.assertIn("2. Held in one direction only - a symmetry plane or a support", block)
            self.assertIn("3. Nothing - only used for measuring results (default)", block)
            self.assertNotIn("4.", block)
            for word in ("Carries a force", "Carries a pressure", "Prescribed displacement"):
                self.assertNotIn(word, block)

    def test_an_answer_outside_the_list_is_refused_and_asked_again(self):
        # 4 (past the end), the words force, pressure and displacement: refused; then Enter = nothing
        roles = FIXED_END_FIXED + ["4", "force", "pressure", "displacement", "5", ""]
        path, text = self.run_setup(modal_answers(roles=roles))
        self.assertEqual(text.count("Enter 1 to 3, or the name of an option."), 5)
        module = _load(path)
        self.assertEqual(module.CONSTRAINTS, [{"target": "FIXED_END", "dof": [1, 2, 3]}])
        self.assertEqual(module.LOADS, [])

    def test_no_static_only_question_is_asked(self):
        _, text = self.run_setup(modal_answers(roles=FIXED_END_FIXED + LOAD_FACE_HELD_Y))
        for question in STATIC_ONLY_QUESTIONS:
            self.assertNotIn(question, text)
        self.assertIn("Held in which direction?", text)

    def test_no_load_gravity_or_prescribed_displacement_reaches_the_file(self):
        path, _ = self.run_setup(modal_answers(roles=FIXED_END_FIXED + LOAD_FACE_HELD_Y))
        source = path.read_text(encoding="utf-8")
        module = _load(path)
        self.assertEqual(module.LOADS, [])
        self.assertEqual(module.CONSTRAINTS, [{"target": "FIXED_END", "dof": [1, 2, 3]},
                                              {"target": "LOAD_FACE", "dof": [2]}])
        for name in ("GRAVITY", "SYMMETRY_PLANE", "VALIDATION"):
            self.assertFalse(hasattr(module, name), name)
        self.assertNotIn('"value"', source)

    def test_a_load_that_slipped_into_the_answers_is_refused_and_nothing_is_written(self):
        # A fault of the questions (here forced: LOAD_FACE answers as a force) never reaches the
        # file: the support check refuses it with the words of modal_problems.
        real = setup_run._entity_role_from_state

        def faulty(state, name):
            if name == "LOAD_FACE":
                return {"kind": "load", "type": "force", "vector": [0.0, -300.0, 0.0]}
            return real(state, name)

        with mock.patch.object(setup_run, "_entity_role_from_state", faulty):
            message, _, project = self.refused(modal_answers())
        self.assertIn("A modal analysis (a frequency step) ignores loads", message)
        self.assertIn("Nothing was written.", message)
        self.assert_nothing_written(project)


class ModalSupportRuleTests(_Fixture):
    """E-4 of the Owner's Eye: the support rule above the tag questions; with no support the
    roles are asked again in place instead of ending."""

    def test_the_rule_stands_above_the_first_tag_question(self):
        _, text = self.run_setup(modal_answers())
        rule = text.index("  " + SUPPORT_RULE)
        self.assertLess(text.index("2 tagged entities. For each one, say what it does."), rule)
        self.assertLess(rule, text.index("What is FIXED_END for?"))
        _, static = self.run_setup(STRAIGHT)
        self.assertNotIn(SUPPORT_RULE, static)

    def test_no_support_asks_the_roles_again_in_place(self):
        roles = ["", ""] + FIXED_END_FIXED + LOAD_FACE_NONE
        path, text = self.run_setup(modal_answers(roles=roles))
        self.assertIn(NO_SUPPORT_WORDS, text)
        self.assertIn("Say again what each tagged entity does.", text)
        self.assertEqual(text.count("What is FIXED_END for?"), 2)
        self.assertEqual(text.count("What is LOAD_FACE for?"), 2)
        self.assertLess(text.index(NO_SUPPORT_WORDS), text.index("Which material?"))
        self.assertEqual(_load(path).CONSTRAINTS, [{"target": "FIXED_END", "dof": [1, 2, 3]}])

    def test_the_roles_are_asked_again_until_one_is_a_support(self):
        roles = ["", "", "", "", "", "2", "3"]       # twice no support, then LOAD_FACE held in z
        path, text = self.run_setup(modal_answers(roles=roles))
        self.assertEqual(text.count(NO_SUPPORT_WORDS), 2)
        self.assertEqual(_load(path).CONSTRAINTS, [{"target": "LOAD_FACE", "dof": [3]}])

    def test_slash_b_at_the_first_role_asked_again_steps_back_to_the_last_role(self):
        path, text = self.run_setup(modal_answers(roles=["", "", "/b", "1"]))
        self.assertEqual(text.count("What is FIXED_END for?"), 2)
        self.assertEqual(text.count("What is LOAD_FACE for?"), 2)
        self.assertEqual(_load(path).CONSTRAINTS, [{"target": "LOAD_FACE", "dof": [1, 2, 3]}])

    def test_slash_q_while_the_roles_are_asked_again_writes_nothing(self):
        project = self.make_project()
        with typed(*(MODAL_PRELUDE + ["", "", "/q"])), \
                self.assertRaises(prompts.ChainCancelled):
            setup_run.setup_run(project)
        self.assert_nothing_written(project)

    def test_the_symmetry_note_follows_option_2_on_a_modal_run_only(self):
        # E-3 of the Owner's Eye
        _, text = self.run_setup(modal_answers(roles=FIXED_END_FIXED + LOAD_FACE_HELD_Y))
        self.assertEqual(text.count(SYMMETRY_NOTE), 1)
        self.assertLess(text.index("What is LOAD_FACE for?"), text.index(SYMMETRY_NOTE))
        self.assertLess(text.index(SYMMETRY_NOTE), text.index("Held in which direction?"))
        _, text = self.run_setup(modal_answers())
        self.assertNotIn(SYMMETRY_NOTE, text)
        # static: option 2 is held in one direction too, and no note is printed
        project = self.make_project()
        with typed(*(PRELUDE + ["1", "2", "/q"])) as (_, out), \
                self.assertRaises(prompts.ChainCancelled):
            setup_run.setup_run(project)
        self.assertIn("Held in which direction?", out.getvalue())
        self.assertNotIn("symmetric about it", out.getvalue())


class ModalNumbersTests(_Fixture):
    def test_enter_takes_ten_modes_stored_as_an_int_and_no_range(self):
        path, text = self.run_setup(modal_answers())
        analysis = _load(path).ANALYSIS
        self.assertEqual(analysis, {"type": "modal", "modes": 10})
        self.assertIs(type(analysis["modes"]), int)
        self.assertTrue(any("Number of modes to find [10]" in p for p in self.prompts))
        self.assertIn('ANALYSIS = {"type": "modal", "modes": 10}\n', path.read_text(encoding="utf-8"))

    def test_bad_mode_counts_are_refused_in_place(self):
        limit = analysis_options.MODES_LIMIT
        modes = ["0", str(limit + 1), "10.5", "-1", "nan", "12"]
        path, text = self.run_setup(modal_answers(modes=modes))
        self.assertEqual(_load(path).ANALYSIS, {"type": "modal", "modes": 12})
        self.assertEqual(text.count(MODES_WORDS), 3)                  # 0, limit + 1, -1
        self.assertEqual(text.count("That is not a whole number."), 2)  # 10.5, nan
        mode_prompts = [p for p in self.prompts if "Number of modes to find" in p]
        self.assertEqual(len(mode_prompts), 6)

    def test_the_limit_itself_is_accepted(self):
        limit = analysis_options.MODES_LIMIT
        path, _ = self.run_setup(modal_answers(modes=[str(limit)]))
        self.assertEqual(_load(path).ANALYSIS["modes"], limit)

    def test_a_range_is_stored_as_two_floats_and_zero_is_accepted(self):
        path, text = self.run_setup(modal_answers(span=RANGE_0_500))
        analysis = _load(path).ANALYSIS
        self.assertEqual(analysis, {"type": "modal", "modes": 10, "frequency_range": [0.0, 500.0]})
        self.assertEqual([type(v) for v in analysis["frequency_range"]], [float, float])
        self.assertIn('"frequency_range": [0.0, 500.0]}', path.read_text(encoding="utf-8"))

    def test_bad_ranges_are_refused_in_place(self):
        span = ["500", "100",        # low > high
                "100", "100",        # low == high
                "-1", "5",           # negative low
                "nan", "1",          # not finite
                "0", "inf",          # not finite (C-2 of the plan review)
                "inf", "1e9",        # not finite
                "abc",               # not a number at all
                "0", "500"]
        path, text = self.run_setup(modal_answers(span=span))
        self.assertEqual(_load(path).ANALYSIS["frequency_range"], [0.0, 500.0])
        self.assertEqual(text.count(RANGE_WORDS), 6)
        self.assertEqual(text.count("That is not a number."), 1)
        self.assertIn('ANALYSIS = {"type": "modal", "modes": 10, "frequency_range": [0.0, 500.0]}\n',
                      path.read_text(encoding="utf-8"))

    def test_slash_b_at_the_high_end_asks_the_low_end_again(self):
        path, _ = self.run_setup(modal_answers(span=["100", "/b", ""]))
        self.assertEqual(_load(path).ANALYSIS, {"type": "modal", "modes": 10})
        low_prompts = [p for p in self.prompts if "Lowest frequency in Hz" in p]
        self.assertEqual(len(low_prompts), 2)

    def test_the_range_text_and_prompts_are_the_owners_eye_words(self):
        # E-2 of the Owner's Eye
        _, text = self.run_setup(modal_answers(span=RANGE_0_500))
        self.assertEqual(text.count(RANGE_NOTE), 1)
        # (the scripted input does not print the prompts: the line above the modes question)
        self.assertLess(text.index("A modal analysis finds the natural frequencies"),
                        text.index(RANGE_NOTE))
        self.assertNotIn("*FREQUENCY", text)
        self.assertIn("  Lowest frequency in Hz (Enter = no range) > ", self.prompts)
        self.assertIn("  Highest frequency in Hz > ", self.prompts)

    def test_slash_b_at_the_low_end_goes_back_to_the_modes(self):
        path, _ = self.run_setup(modal_answers(modes=["7"], span=["/b", "8", ""]))
        self.assertEqual(_load(path).ANALYSIS, {"type": "modal", "modes": 8})
        self.assertTrue(any("Number of modes to find [7]" in p for p in self.prompts))


class ModalMaterialTests(_Fixture):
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
        # the library is now [a_plastic, steel_good, steel_nodens]: 1, 2, 3

    def answers(self, material):
        return MODAL_PRELUDE + FIXED_END_FIXED + LOAD_FACE_NONE + list(material) + MODES_ENTER \
            + NO_RANGE + WRITE

    def test_only_the_materials_a_modal_run_accepts_are_listed_with_no_default(self):
        # E-1 of the Owner's Eye; G5.1.3.c (work review C-1 of G5.1.3.a): no default on a new run,
        # so Enter is refused and asked again (it never picks a benchmark-only material)
        path, text = self.run_setup(self.answers(["", "1"]))
        self.assertEqual(_load(path).MATERIAL, "steel_good")
        block = text.split("Which material?", 1)[1].split("/b back", 1)[0]
        self.assertIn("1. steel_good\n", block)
        self.assertNotIn("(default)", block)
        self.assertNotIn("2.", block)
        self.assertEqual(text.count("Enter 1 to 1, or the name of an option (there is no default)."), 1)
        for name in ("a_plastic", "steel_nodens"):
            self.assertNotIn(name, text)
        self.assertEqual(text.count(MATERIAL_NOTE), 1)
        self.assertLess(text.index(MATERIAL_NOTE), text.index("Which material?"))

    def test_an_unlisted_material_cannot_be_chosen(self):
        path, text = self.run_setup(self.answers(["2", "3", "steel_nodens", "1"]))
        self.assertEqual(_load(path).MATERIAL, "steel_good")
        self.assertEqual(text.count("Enter 1 to 1, or the name of an option."), 3)

    def test_the_list_is_the_materials_fea_setup_config_accepts_on_a_modal_run(self):
        # every library material: listed exactly when `fea setup --config` writes a modal run with it
        project = self.make_project()
        config = _json_config('{"target": "FIXED_END", "dof": [1, 2, 3]}',
                              '{"type": "modal", "modes": 10}')
        accepted = [name for name in material_loader.available_materials()
                    if not setup_config.validate_config(project, "x", dict(config, material=name))]
        self.assertEqual(setup_run.modal_materials(), (accepted, []))
        self.assertEqual(accepted, ["steel_good"])

    def test_a_material_that_cannot_be_read_is_named_and_not_listed(self):
        (material_loader.LIBRARY_DIR / "broken.json").write_text("{", encoding="utf-8")
        path, text = self.run_setup(self.answers(["1"]))
        self.assertEqual(_load(path).MATERIAL, "steel_good")
        self.assertIn("Not listed: Material file", text)
        self.assertIn("broken.json is not valid JSON", text)

    def test_no_usable_material_is_refused_and_nothing_is_written(self):
        (material_loader.LIBRARY_DIR / "steel_good.json").unlink()
        message, text, project = self.refused(MODAL_PRELUDE + FIXED_END_FIXED + LOAD_FACE_NONE)
        self.assertIn("No material of the library can be used for a modal run", message)
        self.assertIn("Nothing was written.", message)
        self.assertNotIn("Which material?", text)
        self.assert_nothing_written(project)

    def test_the_real_library_lists_the_materials_with_a_density_and_no_plasticity_curve(self):
        with mock.patch.object(material_loader, "LIBRARY_DIR",
                               Path(material_loader.__file__).parent / "library"):
            expected = []
            for name in material_loader.available_materials():
                data = json.loads((material_loader.LIBRARY_DIR / f"{name}.json")
                                  .read_text(encoding="utf-8"))
                if "density" in data and not material_loader.has_plasticity(data):
                    expected.append(name)
            self.assertEqual(setup_run.modal_materials(), (expected, []))
            self.assertIn("ss304", expected)


class ModalSummaryAndConfirmTests(_Fixture):
    def test_the_summary_says_modal_the_mode_count_and_the_range(self):
        _, text = self.run_setup(modal_answers(span=RANGE_0_500))
        summary = text.split("SUMMARY", 1)[1]
        self.assertIn(f"  {'analysis':<20} modal, 10 modes", summary)
        self.assertIn(f"  {'frequency range':<20} 0 to 500 Hz", summary)
        _, text = self.run_setup(modal_answers())
        self.assertIn(f"  {'frequency range':<20} none", text.split("SUMMARY", 1)[1])

    def test_a_static_summary_has_no_modal_line(self):
        _, text = self.run_setup(STRAIGHT)
        summary = text.split("SUMMARY", 1)[1]
        self.assertNotIn("modal", summary)
        self.assertNotIn("frequency range", summary)

    def test_the_confirmation_offers_the_modal_known_answer_case(self):
        # G5.1.3.c clause (8) replaces the G5.1.3.a pin "no known-answer option on a modal run":
        # the third option offers the one modal case (tests/test_edit_modal_g513c.py holds the rest)
        path, text = self.run_setup(modal_answers(tail=["3", "1", "1"]))
        block = text.split("Write this configuration?", 1)[1]
        self.assertIn("1. Yes (default)", block)
        self.assertIn("2. No, cancel", block)
        self.assertIn("3. Add a known-answer check (VALIDATION case) first, then write", block)
        self.assertEqual(_load(path).VALIDATION, {"case": "modal_cantilever"})

    def test_no_new_confirmation_prompt(self):
        _, text = self.run_setup(modal_answers())
        self.assertEqual(text.count("Write this configuration?"), 1)
        self.assertNotIn("Overwrite it?", text)


class ParityTests(_Fixture):
    """The guided run_config.py against the one `fea setup --config` writes (C-2 / K-b types)."""

    CASES = {
        "fixed, no range": (FIXED_END_FIXED + LOAD_FACE_NONE, NO_RANGE,
                            '{"target": "FIXED_END", "dof": [1, 2, 3]}',
                            '{"type": "modal", "modes": 10}'),
        "fixed, range 0.0 to 500.0": (FIXED_END_FIXED + LOAD_FACE_NONE, RANGE_0_500,
                                      '{"target": "FIXED_END", "dof": [1, 2, 3]}',
                                      '{"type": "modal", "modes": 10, "frequency_range": [0.0, 500.0]}'),
        "fixed and held in y, range": (FIXED_END_FIXED + LOAD_FACE_HELD_Y, ["12.5", "2000"],
                                       '{"target": "FIXED_END", "dof": [1, 2, 3]}, '
                                       '{"target": "LOAD_FACE", "dof": [2]}',
                                       '{"type": "modal", "modes": 10, "frequency_range": [12.5, 2000.0]}'),
    }

    def project_with_mesh_record(self, mesher):
        project = self.make_project()
        mesh_run_state.save_state(run_layout.run_root(project, "prev"), mesher, 5.0, {"nodes": 1})
        self._before = self.tree(project)
        return project

    def test_byte_for_byte_on_a_tet_and_a_hex_mesh_record(self):
        for mesher in ("tet", "hex"):
            for label, (roles, span, roles_json, analysis_json) in self.CASES.items():
                with self.subTest(mesher=mesher, case=label):
                    guided, _ = self.run_setup(modal_answers(roles=roles, span=span),
                                               project=self.project_with_mesh_record(mesher))
                    guided_project = self.project
                    headless_project = self.project_with_mesh_record(mesher)
                    headless = setup_config.write_run_from_config(
                        headless_project, "my_run", _json_config(roles_json, analysis_json))
                    self.assertEqual(guided_project.name, headless_project.name)    # "proj"
                    self.assertNotEqual(guided_project, headless_project)
                    self.assertEqual(mesh_run_state.load_state(
                        run_layout.run_root(headless_project, "prev"))["mesher_type"], mesher)
                    self.assertEqual(guided.read_bytes(), headless.read_bytes())

    def test_the_parity_fails_on_other_number_types(self):
        # the deliberate failure of the parity: JSON [0, 500] (ints) writes other bytes
        guided, _ = self.run_setup(modal_answers(span=RANGE_0_500))
        headless = setup_config.write_run_from_config(
            self.make_project(), "my_run",
            _json_config('{"target": "FIXED_END", "dof": [1, 2, 3]}',
                         '{"type": "modal", "modes": 10, "frequency_range": [0, 500]}'))
        self.assertNotEqual(guided.read_bytes(), headless.read_bytes())

    def test_the_static_run_is_the_parent_file(self):
        # Enter at the type question: no ANALYSIS block, the bytes of a run written with no analysis
        guided, _ = self.run_setup(PRELUDE + ["1", "3", "2", "-300", "1", "1", SS304, "1", "1", "1", "1"])
        expected = setup_run.render_config(
            "ss304", [{"target": "FIXED_END", "dof": [1, 2, 3]}],
            [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -300.0, 0.0]}],
            "proj", "my_run")
        self.assertEqual(guided.read_text(encoding="utf-8"), expected)


class AskNumberWrapperTests(unittest.TestCase):
    def test_integer_is_passed_on(self):
        with typed("") as (_, out):
            value = setup_run.ask_number("How many", default=10, integer=True)
        self.assertEqual((value, type(value)), (10, int))
        with typed("10.5", "7") as (_, out):
            value = setup_run.ask_number("How many", default=10, integer=True)
        self.assertEqual((value, type(value)), (7, int))
        self.assertIn("That is not a whole number.", out.getvalue())

    def test_the_default_is_a_float_as_before(self):
        with typed("3") as _:
            value = setup_run.ask_number("How much", default=1.0)
        self.assertEqual((value, type(value)), (3.0, float))


if __name__ == "__main__":
    unittest.main()
