"""
G5.1.3.c: the guided "Edit this run's values" of a MODAL run, and the known-answer option of a new
modal run.

Driven headless by scripted answers against temporary projects (no mesh, no solver, no Gmsh). The
modal runs are written by `fea setup --config` (setup_config.write_run_from_config) and carry a tet
or a hex mesh record (meshing.mesh_run_state), one with a frequency range and one without:

  * the edit asks each tag's role (the support roles and "Nothing" only), the material, the number
    of modes and the frequency range, each with the run's current answer as the default, then the
    change summary and the confirmation; no static-only question is asked (clause (1));
  * Enter at every question writes nothing new (byte-identical); a change of modes or range is named
    with its old and new value (clause (2));
  * the file written stays modal and equals, byte for byte, the file the guided new-run set-up of
    G5.1.3.a writes with the same final answers, the line with the run name set aside (clause (3));
  * config_patch keeps and compares a modal ANALYSIS, writes it in place with modal_block_lines,
    and refuses a modal block on a run that is not modal (clause (4));
  * the cases that must fail: modes 0, MODES_LIMIT + 1 and 10.5 and a range with low >= high are
    refused in place and nothing is written; another type word is refused before any question with
    the line of config_patch.analysis_type_refusal (clause (5));
  * on a NEW modal run the third option of "Write this configuration?" offers modal_cantilever
    (clause (8)).

Run with:
    python -m unittest tests.test_edit_modal_g513c -v
"""

import io
import unittest
from contextlib import redirect_stdout
from unittest import mock

from core import prompts, run_layout
from core.config_loader import load_config_module
from core.logging_setup import PipelineError
from meshing import mesh_run_state
from solving import analysis_options
from tagging import config_patch, setup_config, setup_run
from tests.test_new_run_type_g513a import (
    MODAL_SS304, RANGE_0_500, STATIC_ONLY_QUESTIONS, _Fixture, _json_config, _load, modal_answers)

FIXED_JSON = '{"target": "FIXED_END", "dof": [1, 2, 3]}'
HELD_Y_JSON = '{"target": "LOAD_FACE", "dof": [2]}'
NO_RANGE_JSON = '{"type": "modal", "modes": 10}'
RANGE_JSON = '{"type": "modal", "modes": 10, "frequency_range": [50.0, 2000.0]}'
INT_RANGE_JSON = '{"type": "modal", "modes": 10, "frequency_range": [50, 2000]}'
KEEP_PROMPT = "Lowest frequency of the range in Hz [50 to 2000] (Enter = keep, none = no range)"
NEW_PROMPT = "Lowest frequency in Hz (Enter = no range)"
MESHERS = ("tet", "hex")


def guided_edit(project, run, answers=None):
    """The real guided edit. Every answer is Enter, except "Overwrite it?" (2, yes) and the
    questions whose text holds a key of `answers` (its answers are given in order). Returns the
    printed text and the list of questions asked (the prompt of a typed value, else the question
    line printed above the numbered options)."""
    queues = {key: list(values) for key, values in (answers or {}).items()}
    out = io.StringIO()
    asked: list[str] = []

    def question_of(prompt: str) -> str:
        if not prompt.strip().startswith(">"):
            return prompt.strip()
        for line in reversed(out.getvalue().splitlines()):
            text = line.strip()
            if not text or line.startswith("      ") or text.startswith("/"):
                continue
            return text
        return ""

    def fake_input(prompt: str) -> str:
        question = question_of(prompt)
        asked.append(question)
        if len(asked) > 100:
            raise AssertionError(f"the edit keeps asking: {asked[-5:]}")
        for key, queue in queues.items():
            if key in question and queue:
                return queue.pop(0)
        if question == "Overwrite it?":
            return "2"
        return ""

    with mock.patch.object(setup_run, "_input", fake_input), redirect_stdout(out):
        setup_run.setup_run(project, run, edit=True)
    return out.getvalue(), asked


def body(path) -> list[bytes]:
    """The file's lines with the second line (the docstring line "<project> - <run>") set aside."""
    lines = path.read_bytes().splitlines(keepends=True)
    return lines[:1] + lines[2:]


class _ModalRun(_Fixture):
    def modal_run(self, mesher="tet", roles_json=FIXED_JSON, analysis_json=NO_RANGE_JSON,
                  validation=None):
        """A project with the modal run "m" written by `fea setup --config`, with a mesh record."""
        project = self.make_project()
        config = _json_config(roles_json, analysis_json)
        if validation is not None:
            config["validation"] = validation
        with redirect_stdout(io.StringIO()):
            path = setup_config.write_run_from_config(project, "m", config)
        mesh_run_state.save_state(run_layout.run_root(project, "m"), mesher, 5.0, {"nodes": 1})
        self.assertEqual(mesh_run_state.load_state(run_layout.run_root(project, "m"))["mesher_type"],
                         mesher)
        self.project = project
        return project, path

    def new_modal_file(self, roles, modes, span, material=MODAL_SS304):
        """The run_config.py the guided NEW modal set-up writes with these answers."""
        path, _ = self.run_setup(modal_answers(roles=roles, material=material, modes=modes,
                                               span=span))
        return path


class EditAsksTests(_ModalRun):
    """Clause (1): the questions, their defaults and the questions that are not asked."""

    def test_the_questions_and_their_defaults_with_and_without_a_range(self):
        for mesher in MESHERS:
            for analysis_json, low_prompt in ((NO_RANGE_JSON, NEW_PROMPT), (RANGE_JSON, KEEP_PROMPT)):
                with self.subTest(mesher=mesher, analysis=analysis_json):
                    project, path = self.modal_run(mesher, FIXED_JSON + ", " + HELD_Y_JSON,
                                                   analysis_json)
                    text, asked = guided_edit(project, "m")
                    self.assertEqual(asked[:2], ["What is FIXED_END for?", "What is LOAD_FACE for?"])
                    held = asked.index("What is LOAD_FACE for?") + 1
                    self.assertEqual(asked[held], "Held in which direction?")
                    self.assertEqual(asked[held + 1], "Which material?")
                    self.assertEqual(asked[held + 2], "Number of modes to find [10] >")
                    self.assertEqual(asked[held + 3], low_prompt + " >")
                    self.assertEqual(asked[held + 4:], ["Overwrite it?", "Write this configuration?"])
                    # the run's own answers are the defaults
                    fixed = text.split("What is FIXED_END for?", 1)[1].split("/b back", 1)[0]
                    self.assertIn("1. Fully fixed - clamped, cannot move at all (default)", fixed)
                    face = text.split("What is LOAD_FACE for?", 1)[1].split("/b back", 1)[0]
                    self.assertIn("2. Held in one direction only - a symmetry plane or a support "
                                  "(default)", face)
                    axis = text.split("Held in which direction?", 1)[1].split("/b back", 1)[0]
                    self.assertIn("2. y (default)", axis)
                    material = text.split("Which material?", 1)[1].split("/b back", 1)[0]
                    self.assertIn(f"{MODAL_SS304}. ss304 (default)", material)
                    self.assertIn("No values were actually changed from the current run.", text)

    def test_the_roles_are_the_modal_ones_and_no_static_only_question_is_asked(self):
        project, _ = self.modal_run()
        text, asked = guided_edit(project, "m")
        for tag in ("FIXED_END", "LOAD_FACE"):
            block = text.split(f"What is {tag} for?", 1)[1].split("/b back", 1)[0]
            self.assertNotIn("4.", block)
            for word in ("Carries a force", "Carries a pressure", "Prescribed displacement"):
                self.assertNotIn(word, block)
        for question in STATIC_ONLY_QUESTIONS:
            self.assertNotIn(question, text)
        self.assertNotIn(setup_run.ANALYSIS_TYPE_QUESTION, text)
        self.assertNotIn(config_patch.MODAL_EDIT_REFUSAL, text)
        self.assertNotIn("known-answer", text)
        self.assertIn(setup_run.MODAL_SUPPORT_RULE, text)
        self.assertLess(text.index("EDIT RUN"), text.index("What is FIXED_END for?"))

    def test_the_range_note_says_enter_keeps_it(self):
        project, _ = self.modal_run(analysis_json=RANGE_JSON)
        text, _ = guided_edit(project, "m")
        self.assertIn("keep the current range, or type none to search without a range.", text)
        self.assertNotIn("search without a range.\n", text.replace(
            "type none to search without a range.\n", ""))

    def test_a_material_the_modal_run_refuses_is_named_and_not_the_default(self):
        project, path = self.modal_run()
        source = path.read_text(encoding="utf-8")
        path.write_text(source.replace('MATERIAL = "ss304"', 'MATERIAL = "benchmark_plastic"'),
                        encoding="utf-8")
        text, asked = guided_edit(project, "m", {"Which material?": ["", "ss304"]})
        self.assertIn("Material 'benchmark_plastic' has a plasticity curve", text)
        self.assertLess(text.index("Material 'benchmark_plastic' has a plasticity curve"),
                        text.index("Which material?"))
        material = text.split("Which material?", 1)[1].split("/b back", 1)[0]
        self.assertNotIn("(default)", material)
        self.assertEqual(asked.count("Which material?"), 2)      # Enter refused, asked again
        self.assertIn(f"  {'material':<22}benchmark_plastic -> ss304", text)
        self.assertEqual(_load(path).MATERIAL, "ss304")


class EditWritesTests(_ModalRun):
    """Clauses (2) and (3): Enter keeps the bytes; changes are named and written as the new-run
    set-up writes them."""

    def test_enter_at_every_question_leaves_the_file_byte_identical(self):
        for mesher in MESHERS:
            for analysis_json in (NO_RANGE_JSON, RANGE_JSON, INT_RANGE_JSON):
                with self.subTest(mesher=mesher, analysis=analysis_json):
                    project, path = self.modal_run(mesher, analysis_json=analysis_json)
                    before = path.read_bytes()
                    text, _ = guided_edit(project, "m")
                    self.assertEqual(path.read_bytes(), before)
                    self.assertNotIn("  CHANGES", text)

    def test_modes_and_a_new_range_are_named_and_written_as_a_new_run_writes_them(self):
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                project, path = self.modal_run(mesher)
                text, _ = guided_edit(project, "m", {"Number of modes": ["12"],
                                                     "Lowest frequency": ["0"],
                                                     "Highest frequency": ["500"]})
                changes = text.split("  CHANGES", 1)[1]
                self.assertIn(f"  {'modes':<22}10 -> 12\n", changes)
                self.assertIn(f"  {'frequency range':<22}none -> 0 to 500 Hz\n", changes)
                options = analysis_options.parse_analysis(_load(path).ANALYSIS)
                self.assertEqual((options.type, options.modes, options.frequency_range),
                                 ("modal", 12, (0.0, 500.0)))
                fresh = self.new_modal_file(["1", ""], ["12"], RANGE_0_500)
                self.assertEqual(body(path), body(fresh))

    def test_the_range_is_kept_changed_or_removed(self):
        cases = {
            "kept, modes changed": ({"Number of modes": ["11"]}, ["11"], ["50", "2000"],
                                    None, (50.0, 2000.0)),
            "changed": ({"Lowest frequency": ["100"], "Highest frequency": ["900"]}, [""],
                        ["100", "900"], "50 to 2000 Hz -> 100 to 900 Hz", (100.0, 900.0)),
            "removed": ({"Lowest frequency": ["none"]}, [""], [""], "50 to 2000 Hz -> none", None),
            "removed, any case": ({"Lowest frequency": ["NONE"]}, [""], [""],
                                  "50 to 2000 Hz -> none", None),
        }
        for mesher in MESHERS:
            for label, (answers, modes, span, line, expected) in cases.items():
                with self.subTest(mesher=mesher, case=label):
                    project, path = self.modal_run(mesher, analysis_json=RANGE_JSON)
                    text, _ = guided_edit(project, "m", answers)
                    if line is None:
                        self.assertNotIn("frequency range       ", text.split("  CHANGES", 1)[1])
                    else:
                        self.assertIn(f"  {'frequency range':<22}{line}\n", text)
                    self.assertEqual(analysis_options.parse_analysis(_load(path).ANALYSIS)
                                     .frequency_range, expected)
                    fresh = self.new_modal_file(["1", ""], modes, span)
                    self.assertEqual(body(path), body(fresh))

    def test_supports_and_material_change_and_the_run_stays_modal(self):
        project, path = self.modal_run("hex")
        text, _ = guided_edit(project, "m", {"What is LOAD_FACE for?": ["2"],
                                             "Held in which direction?": ["3"],
                                             "Which material?": ["le10_steel"]})
        self.assertIn(f"  {'material':<22}ss304 -> le10_steel", text)
        self.assertIn(f"  {'LOAD_FACE':<20} (none) -> held in z only", text)
        module = _load(path)
        self.assertEqual(module.ANALYSIS, {"type": "modal", "modes": 10})
        self.assertEqual(module.LOADS, [])
        self.assertEqual(module.CONSTRAINTS, [{"target": "FIXED_END", "dof": [1, 2, 3]},
                                              {"target": "LOAD_FACE", "dof": [3]}])
        le10 = str(setup_run.modal_materials()[0].index("le10_steel") + 1)
        fresh = self.new_modal_file(["1", "2", "3"], [""], [""], material=le10)
        self.assertEqual(body(path), body(fresh))

    def test_a_cancel_writes_nothing(self):
        project, path = self.modal_run(analysis_json=RANGE_JSON)
        before = path.read_bytes()
        with self.assertRaises(prompts.ChainCancelled):
            guided_edit(project, "m", {"Number of modes": ["12"], "Lowest frequency": ["/q"]})
        self.assertEqual(path.read_bytes(), before)


class EditRefusalTests(_ModalRun):
    """Clause (5): the cases that must fail."""

    def test_bad_mode_counts_are_refused_in_place_and_nothing_is_written(self):
        limit = analysis_options.MODES_LIMIT
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                project, path = self.modal_run(mesher)
                before = path.read_bytes()
                with self.assertRaises(prompts.ChainCancelled):
                    guided_edit(project, "m", {"Number of modes": ["0", str(limit + 1), "10.5", "/q"]})
                self.assertEqual(path.read_bytes(), before)
                text, asked = guided_edit(project, "m",
                                          {"Number of modes": ["0", str(limit + 1), "10.5", ""]})
                self.assertEqual(text.count(f"ANALYSIS 'modes' must be a whole number from 1 to {limit}"), 2)
                self.assertEqual(text.count("That is not a whole number."), 1)
                self.assertEqual(sum("Number of modes to find [10]" in q for q in asked), 4)
                self.assertEqual(path.read_bytes(), before)

    def test_a_range_with_low_not_below_high_is_refused_in_place(self):
        for mesher in MESHERS:
            for analysis_json in (NO_RANGE_JSON, RANGE_JSON):
                with self.subTest(mesher=mesher, analysis=analysis_json):
                    project, path = self.modal_run(mesher, analysis_json=analysis_json)
                    before = path.read_bytes()
                    with self.assertRaises(prompts.ChainCancelled):
                        guided_edit(project, "m", {"Lowest frequency": ["500", "/q"],
                                                   "Highest frequency": ["100"]})
                    self.assertEqual(path.read_bytes(), before)
                    text, asked = guided_edit(project, "m", {"Lowest frequency": ["500", "100", ""],
                                                             "Highest frequency": ["100", "100"]})
                    self.assertEqual(text.count("ANALYSIS 'frequency_range' must be two finite "
                                                "numbers [low, high] in Hz"), 2)
                    self.assertEqual(sum("Lowest frequency" in q for q in asked), 3)
                    self.assertEqual(path.read_bytes(), before)

    def test_another_type_word_is_refused_before_any_question(self):
        project, path = self.modal_run()
        path.write_text(path.read_text(encoding="utf-8").replace('"type": "modal"', '"type": "buckle"'),
                        encoding="utf-8")
        before = path.read_bytes()

        def no_question(prompt):
            raise AssertionError(f"a question was asked: {prompt}")
        with mock.patch.object(setup_run, "_input", no_question), redirect_stdout(io.StringIO()):
            with self.assertRaises(PipelineError) as caught:
                setup_run.setup_run(project, "m", edit=True)
        self.assertEqual(str(caught.exception),
                         config_patch.analysis_type_refusal({"type": "buckle", "modes": 10}))
        self.assertIn("'buckle'", str(caught.exception))
        self.assertEqual(path.read_bytes(), before)

    def test_a_modal_block_the_rules_refuse_stops_the_edit_before_any_question(self):
        project, path = self.modal_run()
        path.write_text(path.read_text(encoding="utf-8").replace('"modes": 10', '"modes": 0'),
                        encoding="utf-8")
        before = path.read_bytes()

        def no_question(prompt):
            raise AssertionError(f"a question was asked: {prompt}")
        with mock.patch.object(setup_run, "_input", no_question), redirect_stdout(io.StringIO()):
            with self.assertRaises(PipelineError) as caught:
                setup_run.setup_run(project, "m", edit=True)
        self.assertIn("ANALYSIS 'modes' must be a whole number", str(caught.exception))
        self.assertIn("Nothing was written.", str(caught.exception))
        self.assertEqual(path.read_bytes(), before)

    def test_a_modal_cantilever_run_refuses_its_case_rules_in_place(self):
        # CRITIC_PLAN N-2: the run's own VALIDATION is judged by modal_case_problems in place
        project, path = self.modal_run(validation={"case": "modal_cantilever"})
        before = path.read_bytes()
        text, asked = guided_edit(project, "m", {"Number of modes": ["5", ""],
                                                 "Lowest frequency": ["0", ""],
                                                 "Highest frequency": ["500"],
                                                 "What is LOAD_FACE for?": ["2", "3"],
                                                 "Held in which direction?": ["2"]})
        self.assertIn("Validation case 'modal_cantilever' needs at least 10 modes", text)
        self.assertIn("Validation case 'modal_cantilever' compares the lowest modes", text)
        self.assertIn("Validation case 'modal_cantilever' is the beam clamped at ONE end face", text)
        self.assertEqual(asked.count("What is LOAD_FACE for?"), 2)
        self.assertEqual(path.read_bytes(), before)


class ConfigPatchModalTests(_ModalRun):
    """Clause (4): config_patch keeps, writes and compares a modal ANALYSIS."""

    FIXED = [{"target": "FIXED_END", "dof": [1, 2, 3]}]

    def test_modes_only_edit_is_render_config_of_the_new_block(self):
        for analysis_json, new in ((NO_RANGE_JSON, {"type": "modal", "modes": 12}),
                                   (RANGE_JSON, {"type": "modal", "modes": 12,
                                                 "frequency_range": [50.0, 2000.0]})):
            with self.subTest(analysis=analysis_json):
                _, path = self.modal_run(analysis_json=analysis_json)
                source = path.read_text(encoding="utf-8")
                result = config_patch.patch_setup_values(source, "ss304", self.FIXED, [], None, new)
                self.assertTrue(result.ok, result.reason)
                expected = setup_run.render_config("ss304", self.FIXED, [], "proj", "m", analysis=new)
                self.assertEqual(result.new_text, expected)
                self.assertNotIn("switches on", result.new_text)
                self.assertNotIn('"strain"', result.new_text)
                again = config_patch.patch_setup_values(result.new_text, "ss304", self.FIXED, [], None,
                                                        new)
                self.assertEqual(again.new_text, result.new_text)

    def test_patch_analysis_writes_a_modal_block_only_over_a_modal_one(self):
        _, path = self.modal_run()
        source = path.read_text(encoding="utf-8")
        result = config_patch.patch_analysis(source, {"type": "modal", "modes": 7})
        self.assertTrue(result.ok, result.reason)
        self.assertIn('ANALYSIS = {"type": "modal", "modes": 7}\n', result.new_text)
        static = setup_run.render_config(
            "ss304", self.FIXED, [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -1.0, 0.0]}],
            "proj", "s")
        for text in (static, setup_run.render_config(
                "ss304", self.FIXED, [{"target": "LOAD_FACE", "type": "force",
                                       "vector": [0.0, -1.0, 0.0]}], "proj", "s",
                analysis={"nlgeom": True, "max_increments": 100})):
            refused = config_patch.patch_analysis(text, {"type": "modal", "modes": 7})
            self.assertEqual((refused.ok, refused.new_text), (False, None))
            self.assertEqual(refused.reason, config_patch.MODAL_BLOCK_ON_STATIC_RUN)
        bad = config_patch.patch_analysis(source, {"type": "modal", "modes": 0})
        self.assertFalse(bad.ok)
        self.assertIn("ANALYSIS 'modes' must be a whole number", bad.reason)

    def test_a_modal_run_still_refuses_none_nlgeom_and_strain(self):
        _, path = self.modal_run()
        source = path.read_text(encoding="utf-8")
        for wanted in (None, {"nlgeom": True, "max_increments": 100}, {"strain": True},
                       {"plasticity": True}):
            with self.subTest(wanted=wanted):
                result = config_patch.patch_setup_values(source, "ss304", self.FIXED, [], None, wanted)
                self.assertFalse(result.ok)
                self.assertEqual(result.reason, config_patch.MODAL_EDIT_REFUSAL)

    def test_the_write_check_compares_the_modal_block(self):
        _, path = self.modal_run()
        source = path.read_text(encoding="utf-8")
        wanted = {"type": "modal", "modes": 12}
        real = setup_run.modal_block_lines
        with mock.patch.object(setup_run, "modal_block_lines",
                               lambda analysis: real({"type": "modal", "modes": 13})):
            result = config_patch.patch_setup_values(source, "ss304", self.FIXED, [], None, wanted)
        self.assertFalse(result.ok)
        self.assertIn("Internal error", result.reason)


class ChangeSummaryTests(unittest.TestCase):
    def test_the_modal_lines_only_for_a_value_that_changed(self):
        def lines(old, new):
            return setup_run._build_change_summary("ss304", [], [], "ss304", [], [],
                                                   old_analysis=old, new_analysis=new)
        ten = {"type": "modal", "modes": 10}
        self.assertEqual(lines(ten, dict(ten)), [])
        self.assertEqual(lines(dict(ten, frequency_range=[0, 500]),
                               dict(ten, frequency_range=[0.0, 500.0])), [])
        self.assertEqual(lines(ten, dict(ten, modes=12)), ["  modes                 10 -> 12"])
        self.assertEqual(lines(ten, dict(ten, frequency_range=[0.0, 500.0])),
                         ["  frequency range       none -> 0 to 500 Hz"])
        self.assertEqual(lines(dict(ten, frequency_range=[0.0, 500.0]), ten),
                         ["  frequency range       0 to 500 Hz -> none"])
        self.assertEqual(lines(None, None), [])
        self.assertEqual(lines({"nlgeom": True}, None), [])


class NewModalKnownAnswerTests(_Fixture):
    """Clause (8): the third option of "Write this configuration?" on a NEW modal run."""

    def test_modal_cantilever_is_offered_and_written_as_fea_setup_config_writes_it(self):
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                project = self.make_project()
                mesh_run_state.save_state(run_layout.run_root(project, "prev"), mesher, 5.0,
                                          {"nodes": 1})
                path, text = self.run_setup(modal_answers(tail=["3", "1", "1"]), project=project)
                block = text.split("Which known-answer check?", 1)[1].split("/b back", 1)[0]
                self.assertIn("1. modal_cantilever  -  a beam clamped at one end face", block)
                self.assertNotIn("2.", block)
                self.assertNotIn("hanging_bar_self_weight", text)
                module = _load(path)
                self.assertEqual(module.VALIDATION, {"case": "modal_cantilever"})
                self.assertEqual(module.ANALYSIS, {"type": "modal", "modes": 10})
                headless_project = self.make_project()
                config = _json_config(FIXED_JSON, NO_RANGE_JSON)
                config["validation"] = {"case": "modal_cantilever"}
                with redirect_stdout(io.StringIO()):
                    headless = setup_config.write_run_from_config(headless_project, "my_run", config)
                self.assertEqual(path.read_bytes(), headless.read_bytes())

    def test_a_refusal_of_the_case_is_shown_with_its_words_and_nothing_is_written(self):
        cases = {
            "modes 5": (modal_answers(modes=["5"], tail=["3", "1"]),
                        "Validation case 'modal_cantilever' needs at least 10 modes"),
            "a range": (modal_answers(span=RANGE_0_500, tail=["3", "1"]),
                        "Validation case 'modal_cantilever' compares the lowest modes"),
            "two supports": (modal_answers(roles=["1", "2", "2"], tail=["3", "1"]),
                             "Validation case 'modal_cantilever' is the beam clamped at ONE end face"),
        }
        for label, (answers, words) in cases.items():
            with self.subTest(case=label):
                message, _, project = self.refused(answers)
                self.assertIn("The known-answer check was REFUSED", message)
                self.assertIn(words, message)
                self.assertIn("Nothing was written.", message)
                self.assert_nothing_written(project)

    def test_enter_at_the_case_question_has_no_default(self):
        path, text = self.run_setup(modal_answers(tail=["3", "", "1", "1"]))
        self.assertIn("(there is no default)", text)
        self.assertEqual(_load(path).VALIDATION, {"case": "modal_cantilever"})

    def test_the_static_list_is_unchanged(self):
        from tests.test_setup_step_back import STRAIGHT
        project = self.make_project()
        with mock.patch("builtins.input", side_effect=STRAIGHT[:-1] + ["3", "/q"]), \
                redirect_stdout(io.StringIO()) as out, self.assertRaises(prompts.ChainCancelled):
            setup_run.setup_run(project)
        self.assertIn("hanging_bar_self_weight", out.getvalue())
        self.assertNotIn("modal_cantilever  -  ", out.getvalue())


if __name__ == "__main__":
    unittest.main()
