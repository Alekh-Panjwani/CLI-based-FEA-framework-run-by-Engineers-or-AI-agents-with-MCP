"""
L2.2 / O2.1 menu integration (chunk C5): a prescribed displacement through the guided setup, Edit values,
and the RESULTS-menu reaction probe.

tagging.setup_run.setup_run is driven for real (the real chain, the real prompts, the real config_patch)
with scripted answers in place of the keyboard, in the pattern of tests/test_gravity_guided_setup.py.
This file REPLACES the chunk-C2a1 tests of the temporary stop T-c (class EditValuesStopTests of
tests/test_displacement_entry.py, three tests: the refusal of Edit values on a valued run, its plain
twin, and the source-text pin of collect()), on purpose: the stop is gone.

DELIBERATE FAILURES (the mutants are patched in and the same expectation must then NOT hold): a reader that
shows a valued entry as a symmetry plane, a renderer that drops the value, a probe list that offers loaded tags.

Not driven here (owner visual check): how the new role line and the new RESULTS entry look on screen.

Run with:
    python -m unittest tests.test_displacement_guided -v
"""

import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

import cli
from core import prompts, run_layout
from core.logging_setup import PipelineError
from solving import displacement_options as dopt
from tagging import setup_run
from tests import _project_builder as builder
from tests._scripted import typed
from tests.test_reaction_probe import (CANTILEVER, L, P, cantilever_parsed, make_run)
from tests.test_setup_step_back import PRELUDE, SetupFixture

SS304 = "6"
FIXED_END = ["1"]                  # fully fixed
DISP = "6"                         # the new role is LAST in the role menu of a face
FORCE_Y = ["3", "2", "-300", "1"]  # force, y, -300 N, through the centroid
NO_LOAD = ["5"]                    # "Nothing"
GRAVITY_NO = ["1"]
GRAVITY_MINUS_Y = ["2", "4", ""]
TAIL = ["1", "1", "1", "1"]        # symmetry none, large deflection no, strain no (D2), write


def _load(path):
    spec = importlib.util.spec_from_file_location("_t_guided_disp", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def new_run(fixed_end, load_face, gravity=GRAVITY_NO, tail=TAIL):
    """Answers of a new run on the beam: FIXED_END's role answers, LOAD_FACE's, gravity, material, tail."""
    return PRELUDE + fixed_end + load_face + gravity + [SS304] + tail


def displaced(axis="1", value="0.1"):
    return [DISP, axis, value]


class GuidedRoleTests(SetupFixture):
    def run_setup(self, answers):
        project = self.make_project()
        with typed(*answers) as (scripted, out):
            path = setup_run.setup_run(project)
        self.assertEqual(scripted.remaining, [])
        self.prompts = scripted.prompts
        return path, out.getvalue()

    def refused(self, answers):
        project = self.make_project()
        with typed(*answers) as (_, out), self.assertRaises(PipelineError) as raised:
            setup_run.setup_run(project)
        self.assert_nothing_written(project)
        return str(raised.exception), out.getvalue()

    # ------------------------------------------------------------------ the role
    def test_role_direction_and_value_are_written(self):
        path, text = self.run_setup(new_run(FIXED_END, displaced("1", "0.1")))
        module = _load(path)
        self.assertEqual(module.CONSTRAINTS, [{"target": "FIXED_END", "dof": [1, 2, 3]},
                                              {"target": "LOAD_FACE", "dof": [1], "value": 0.1}])
        self.assertEqual(module.LOADS, [])
        self.assertIn('"value": 0.1}', path.read_text(encoding="utf-8"))
        summary = text.split("SUMMARY", 1)[1]
        self.assertIn("prescribed 0.1 mm in x", summary)

    def test_each_direction_and_a_negative_value(self):
        for number, dof in (("1", 1), ("2", 2), ("3", 3)):
            for typed_axis in (number, "xyz"[dof - 1], "-" + "xyz"[dof - 1]):
                with self.subTest(axis=typed_axis):
                    path, _ = self.run_setup(new_run(FIXED_END, displaced(typed_axis, "-0.05")))
                    entry = _load(path).CONSTRAINTS[1]
                    self.assertEqual((entry["dof"], entry["value"]), ([dof], -0.05))

    def test_the_new_role_is_last_and_enter_still_means_nothing(self):
        _, text = self.run_setup(new_run(FIXED_END, displaced()))
        block = text.split("What is LOAD_FACE for?", 1)[1].split("Moved in which direction?", 1)[0]
        self.assertIn("5. Nothing - only used for measuring results (default)", block)
        self.assertIn("6. Prescribed displacement - moved a set distance in one direction", block)
        self.assertIn("1. Fully fixed - clamped, cannot move at all", block)

    def test_the_questions_carry_the_hint_line_and_a_new_run_has_no_default_value(self):
        _, text = self.run_setup(new_run(FIXED_END, displaced()))
        block = text.split("Moved in which direction?", 1)[1].split("Include the part's", 1)[0]
        self.assertGreaterEqual(block.count("/b back      /q quit"), 2)
        value_prompts = [p for p in self.prompts if "Displacement in mm" in p]
        self.assertEqual(value_prompts, ["  Displacement in mm (negative moves it the other way) > "])  # no [default]

    def test_a_plain_run_is_written_exactly_as_before(self):
        path, _ = self.run_setup(new_run(FIXED_END, FORCE_Y))
        self.assertNotIn("value", path.read_text(encoding="utf-8"))
        self.assertEqual(_load(path).LOADS[0]["vector"], [0.0, -300.0, 0.0])

    # ------------------------------------------------------------------ the value question
    def test_zero_is_refused_with_the_plain_support_text_and_asked_again(self):
        path, text = self.run_setup(new_run(FIXED_END, [DISP, "1", "0", "0.1"]))
        self.assertEqual(_load(path).CONSTRAINTS[1]["value"], 0.1)
        self.assertIn(dopt.value_problem(0), text)
        self.assertIn("a plain support", dopt.value_problem(0))

    def test_a_non_numeric_value_is_asked_again(self):
        path, text = self.run_setup(new_run(FIXED_END, [DISP, "1", "abc", "", "0.1"]))
        self.assertEqual(_load(path).CONSTRAINTS[1]["value"], 0.1)
        self.assertGreaterEqual(text.count("That is not a number."), 2)    # "abc", then the empty answer

    def test_nan_and_infinity_are_refused_and_asked_again(self):
        path, text = self.run_setup(new_run(FIXED_END, [DISP, "1", "nan", "inf", "-inf", "0.1"]))
        self.assertEqual(_load(path).CONSTRAINTS[1]["value"], 0.1)
        self.assertGreaterEqual(text.count("must be a finite number"), 3)

    # ------------------------------------------------------------------ /b and /q
    def test_back_from_the_value_goes_to_the_direction_and_keeps_the_answer(self):
        # value question -> /b -> direction question again; Enter keeps y (the earlier answer)
        path, text = self.run_setup(new_run(FIXED_END, [DISP, "2", "/b", "", "0.3"]))
        entry = _load(path).CONSTRAINTS[1]
        self.assertEqual((entry["dof"], entry["value"]), ([2], 0.3))
        self.assertEqual(text.count("Moved in which direction?"), 2)

    def test_back_twice_returns_to_the_role_and_another_role_leaves_no_stale_value(self):
        path, _ = self.run_setup(PRELUDE + FIXED_END + [DISP, "1", "0.3", "/b", "/b", "/b"] + FORCE_Y
                                 + GRAVITY_NO + [SS304] + TAIL)
        module = _load(path)
        self.assertEqual(module.CONSTRAINTS, [{"target": "FIXED_END", "dof": [1, 2, 3]}])
        self.assertNotIn("value", path.read_text(encoding="utf-8"))

    def test_back_at_the_first_question_and_quit_leave_nothing(self):
        project = self.make_project()
        with typed("/b"), self.assertRaises(prompts.ChainCancelled):
            setup_run.setup_run(project)
        self.assert_nothing_written(project)
        project = self.make_project()
        with typed(*PRELUDE, *FIXED_END, DISP, "/q"), self.assertRaises(prompts.ChainCancelled):
            setup_run.setup_run(project)
        self.assert_nothing_written(project)

    def test_quit_at_the_value_question_leaves_nothing(self):
        project = self.make_project()
        with typed(*PRELUDE, *FIXED_END, DISP, "1", "/q"), self.assertRaises(prompts.ChainCancelled):
            setup_run.setup_run(project)
        self.assert_nothing_written(project)

    # ------------------------------------------------------------------ D4 refusals, in the guided flow
    def test_role_with_a_force_load_is_refused_with_the_existing_message(self):
        # FIXED_END is the displacement, LOAD_FACE carries a force
        message, _ = self.refused(PRELUDE + displaced() + FORCE_Y + GRAVITY_NO + [SS304])
        self.assertIn("not supported together with a load", message)
        self.assertIn("Nothing was written", message)
        expected = dopt.combination_problems(
            [{"target": "FIXED_END", "dof": [1], "value": 0.1}], None,
            [{"target": "LOAD_FACE"}], None, None)[0]
        self.assertIn(expected, message)

    def test_role_with_gravity_is_refused_with_the_existing_message(self):
        message, _ = self.refused(PRELUDE + displaced() + NO_LOAD + GRAVITY_MINUS_Y + [SS304])
        self.assertIn("not supported together with GRAVITY", message)
        self.assertIn("Nothing was written", message)

    def test_role_with_a_symmetry_plane_is_refused(self):
        message, _ = self.refused(new_run(FIXED_END, displaced(), tail=["2"]))     # symmetry: XY
        self.assertIn("not supported together with a symmetry plane (XY)", message)

    def test_role_with_large_deflection_is_asked_again_not_crashed(self):
        # "yes" to large deflection is refused with the existing text and the question comes back
        answers = new_run(FIXED_END, displaced(), tail=["1", "2", "1", "1", "1"])
        path, text = self.run_setup(answers)
        self.assertIn("not supported together with large deflection", text)
        self.assertEqual(text.count("Should this analysis allow for large deflection?"), 2)
        self.assertNotIn("ANALYSIS", path.read_text(encoding="utf-8"))

    def test_displacement_only_run_passes_the_role_check_and_no_load_run_is_still_refused(self):
        self.run_setup(new_run(FIXED_END, displaced()))               # accepted: no loads, no gravity
        message, _ = self.refused(PRELUDE + FIXED_END + NO_LOAD + GRAVITY_NO + [SS304])
        self.assertIn("No loads were set", message)                  # the twin without the role

    def test_the_same_tag_overlap_rule_is_not_reachable_from_the_questions_but_still_refuses(self):
        entries = [{"target": "LOAD_FACE", "dof": [1], "value": 0.1},
                   {"target": "LOAD_FACE", "dof": [1, 2], "value": 0.2}]
        problems = dopt.same_tag_overlap_problems(entries)
        self.assertTrue(problems)


# --------------------------------------------------------------------------- Edit values
VALUED = [{"target": "FIXED_END", "dof": [1, 2, 3]},
          {"target": "LOAD_FACE", "dof": [1], "value": 0.1}]


class EditValuesTests(unittest.TestCase):
    """Edit values on a run with a prescribed displacement: no longer refused (T-c is gone)."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project = builder.make_project(Path(self._tmp.name))

    def make(self, constraints=VALUED, loads=None):
        text = setup_run.render_config("ss304", constraints, loads or [], "beamcopy", "r1")
        builder.write_run_text(self.project, "r1", text)
        self.config = run_layout.config_file(builder.run_dir_of(self.project, "r1"))
        return text

    def edit(self, answers=None):
        """The real guided edit; every answer is Enter except where the current question contains a key of
        `answers` (a string, or a list used up one answer per asking)."""
        answers = {k: ([v] if isinstance(v, str) else list(v)) for k, v in (answers or {}).items()}
        out = io.StringIO()

        self.prompts = []

        def fake_input(prompt):
            self.prompts.append(prompt)
            block = out.getvalue().rsplit("\n\n", 1)[-1]
            context = block if prompt.strip().startswith(">") else prompt
            if "Overwrite it?" in context:
                return "2"
            for key, queue in answers.items():
                if key in context:
                    return queue.pop(0) if queue else ""
            return ""

        with mock.patch.object(setup_run, "_input", fake_input), redirect_stdout(out):
            setup_run.setup_run(self.project, "r1", edit=True)
        return out.getvalue()

    def read(self):
        return self.config.read_bytes()

    def test_T_c_is_gone_an_edit_of_a_valued_run_asks_its_questions(self):
        self.make()
        text = self.edit()
        self.assertIn("What is LOAD_FACE for?", text)
        self.assertIn("Moved in which direction?", text)

    def test_all_enter_edit_leaves_the_file_byte_identical(self):
        original = self.make().encode("utf-8")
        text = self.edit()
        self.assertEqual(self.read(), original)
        self.assertIn("No values were actually changed", text)

    def test_the_old_direction_and_value_are_the_defaults(self):
        self.make([{"target": "FIXED_END", "dof": [1, 2, 3]},
                   {"target": "LOAD_FACE", "dof": [2], "value": -0.25}])
        text = self.edit()
        block = text.split("What is LOAD_FACE for?", 1)[1]
        self.assertIn("6. Prescribed displacement - moved a set distance in one direction (default)", block)
        self.assertIn("2. y (default)", block)                           # direction y
        self.assertIn("  Displacement in mm (negative moves it the other way) [-0.25] > ", self.prompts)

    def test_the_reader_shows_a_valued_entry_as_a_displacement_not_a_symmetry_plane_or_fixed(self):
        self.make()
        module = _load(self.config)
        self.assertEqual(setup_run._existing_defaults_for_tag(module, "LOAD_FACE"),
                         {"role": "displacement", "dof": [1], "value": 0.1})
        self.assertEqual(setup_run._existing_defaults_for_tag(module, "FIXED_END"), {"role": "fixed"})

    def test_the_value_survives_an_edit_of_the_other_tag(self):
        self.make()
        self.edit({"What is FIXED_END for?": "2", "Held in which direction?": "3"})   # FIXED_END -> held in z
        module = _load(self.config)
        self.assertEqual(module.CONSTRAINTS, [{"target": "FIXED_END", "dof": [3]},
                                              {"target": "LOAD_FACE", "dof": [1], "value": 0.1}])

    def test_the_value_can_be_changed_and_the_change_text_names_the_displacement(self):
        self.make()
        text = self.edit({"Displacement in mm": "0.25"})
        module = _load(self.config)
        self.assertEqual(module.CONSTRAINTS[1], {"target": "LOAD_FACE", "dof": [1], "value": 0.25})
        changes = text.split("CHANGES", 1)[1]
        self.assertIn("prescribed 0.1 mm in x -> prescribed 0.25 mm in x", changes)

    def test_the_direction_can_be_changed_and_the_value_is_kept(self):
        self.make()
        self.edit({"Moved in which direction?": "2"})
        self.assertEqual(_load(self.config).CONSTRAINTS[1], {"target": "LOAD_FACE", "dof": [2], "value": 0.1})

    def test_a_zero_value_in_an_edit_is_refused_and_asked_again(self):
        self.make()
        text = self.edit({"Displacement in mm": ["0", "0.4"]})
        self.assertIn(dopt.value_problem(0), text)
        self.assertEqual(_load(self.config).CONSTRAINTS[1]["value"], 0.4)

    def test_changing_the_role_away_from_a_displacement_writes_a_plain_entry(self):
        self.make()
        # FIXED_END becomes a force (so the run still has a load), LOAD_FACE is held in x only
        self.edit({"What is FIXED_END for?": "3", "What is LOAD_FACE for?": "2",
                   "Held in which direction?": "1"})
        module = _load(self.config)
        self.assertEqual(module.CONSTRAINTS, [{"target": "LOAD_FACE", "dof": [1]}])
        self.assertNotIn("value", self.read().decode("utf-8"))

    def test_a_valued_entry_with_several_dofs_is_refused_before_any_question(self):
        original = self.make([{"target": "FIXED_END", "dof": [1, 2, 3]},
                              {"target": "LOAD_FACE", "dof": [1, 2], "value": 0.1}]).encode("utf-8")
        asked = []
        with mock.patch.object(setup_run, "_input", side_effect=lambda p: asked.append(p) or ""), \
                mock.patch("sys.stdout"), self.assertRaises(PipelineError) as raised:
            setup_run.setup_run(self.project, "r1", edit=True)
        self.assertIn("Nothing was written", str(raised.exception))
        self.assertIn("dof [1, 2]", str(raised.exception))
        self.assertEqual(asked, [])
        self.assertEqual(self.read(), original)

    def test_a_tag_with_two_constraint_entries_one_valued_is_refused_before_any_question(self):
        original = self.make([{"target": "FIXED_END", "dof": [1, 2, 3]},
                              {"target": "LOAD_FACE", "dof": [2]},
                              {"target": "LOAD_FACE", "dof": [1], "value": 0.1}]).encode("utf-8")
        asked = []
        with mock.patch.object(setup_run, "_input", side_effect=lambda p: asked.append(p) or ""), \
                mock.patch("sys.stdout"), self.assertRaises(PipelineError) as raised:
            setup_run.setup_run(self.project, "r1", edit=True)
        self.assertIn("more than one constraint entry", str(raised.exception))
        self.assertEqual((asked, self.read()), ([], original))

    def test_a_plain_run_is_still_edited_and_unchanged_by_enter(self):
        original = self.make([{"target": "FIXED_END", "dof": [1, 2, 3]}],
                             [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -500.0, 0.0]}]).encode()
        self.edit()
        self.assertEqual(self.read(), original)

    def test_edit_adding_a_load_to_a_valued_run_is_refused_in_the_flow(self):
        self.make()
        with self.assertRaises(PipelineError) as raised:
            self.edit({"What is FIXED_END for?": "3", "Total force": "-300"})
        self.assertIn("not supported together with a load", str(raised.exception))
        self.assertEqual(_load(self.config).CONSTRAINTS, VALUED)          # nothing was written

    # ------------------------------------------------------------------ DELIBERATE FAILURES
    def test_DELIBERATE_FAILURE_a_reader_that_shows_the_entry_as_symmetry_changes_the_file(self):
        original = self.make().encode("utf-8")
        real = setup_run._existing_defaults_for_tag

        def old_reader(run_config, tag):          # the behaviour before this chunk
            for entry in run_config.CONSTRAINTS:
                if entry["target"] == tag:
                    return {"role": "fixed"} if entry["dof"] == [1, 2, 3] else \
                        {"role": "symmetry", "dof": entry["dof"]}
            return None

        failed = False
        with mock.patch.object(setup_run, "_existing_defaults_for_tag", old_reader):
            try:
                self.edit()
            except PipelineError:           # the lost value leaves a run with no driver: refused
                failed = True
        self.assertTrue(failed or self.read() != original,
                        "the old reader loses the value: this test has teeth")
        self.assertNotIn("value", [k for e in _load(self.config).CONSTRAINTS for k in e] if not failed else [])

    def test_DELIBERATE_FAILURE_a_renderer_that_drops_the_value_is_refused_not_written(self):
        original = self.make().encode("utf-8")
        real = setup_run._constraint_lines

        def dropping(constraints):
            return real([{k: v for k, v in e.items() if k != "value"} for e in constraints])

        with mock.patch.object(setup_run, "_constraint_lines", dropping), \
                self.assertRaises(PipelineError):
            self.edit({"Displacement in mm": "0.25"})
        self.assertEqual(self.read(), original)

    def test_DELIBERATE_FAILURE_a_collect_that_drops_the_value_fails_the_written_value(self):
        self.make()
        real_role = setup_run._entity_role_from_state

        def no_value(state, name):
            role = real_role(state, name)
            return {k: v for k, v in role.items() if k != "value"} if role else role

        with mock.patch.object(setup_run, "_entity_role_from_state", no_value):
            try:
                self.edit({"Displacement in mm": "0.25"})
            except PipelineError:
                pass
        entry = _load(self.config).CONSTRAINTS[1]
        self.assertNotEqual(entry.get("value"), 0.25)       # the real code writes 0.25 (test above)


# --------------------------------------------------------------------------- the RESULTS-menu entry
class ReactionMenuTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = self._tmp.name

    def menu(self, answers, project):
        patcher = mock.patch.object(cli, "PROJECTS_DIR", Path(self.tmp) / "projects")
        patcher.start()
        self.addCleanup(patcher.stop)
        with typed(*answers) as (scripted, out):
            try:
                cli.reaction_probe_menu(project.name, "r1")
            except (prompts.GoBack, prompts.ChainCancelled) as exc:
                out.write(f"\n<{type(exc).__name__}>")
        return out.getvalue(), scripted

    def test_the_tags_offered_are_those_holding_a_dof_and_not_the_loaded_one(self):
        project = make_run(self.tmp, **CANTILEVER)
        text, _ = self.menu(["", ""], project)
        block = text.split("Reaction at which tagged face?", 1)[1].split("Reference point", 1)[0]
        self.assertIn("1. FIXED_END", block)
        self.assertNotIn("LOAD_FACE", block)

    def test_a_valued_run_offers_the_driven_tag_too(self):
        project = make_run(self.tmp, constraints=VALUED, loads=[])
        text, _ = self.menu(["/q"], project)
        block = text.split("Reaction at which tagged face?", 1)[1]
        self.assertIn("1. FIXED_END", block)
        self.assertIn("2. LOAD_FACE", block)

    def test_a_probe_through_the_menu_prints_the_probes_text(self):
        project = make_run(self.tmp, **CANTILEVER)
        text, scripted = self.menu(["1", ""], project)
        self.assertEqual(scripted.remaining, [])
        self.assertIn("REACTION PROBE - run p/r1, tag FIXED_END   status: ok", text)
        self.assertRegex(text, rf"Force  \(N\):    \([-0-9.e]+, {P:g}, 0\)   magnitude {P:g}")
        self.assertIn(f"Moment (N*mm): (0, 0, {P * L:g})", text)
        self.assertIn("method: bounding_box_centre", text)
        self.assertGreaterEqual(text.count("/b back      /q quit"), 2)       # the hint line, as elsewhere

    def test_a_reference_point_with_negative_numbers_is_taken_as_typed(self):
        project = make_run(self.tmp, **CANTILEVER)
        text, _ = self.menu(["1", "0,-0,0"], project)
        self.assertIn("method: user_supplied", text)
        text, _ = self.menu(["1", "-50, 10 ,10"], project)
        self.assertIn("About: (-50, 10, 10) mm   method: user_supplied", text)
        self.assertIn("Moment (N*mm): (0, 0, 225000)", text)      # 200000 + 500 * 50: moved with r x F

    def test_a_bad_reference_point_is_asked_again(self):
        project = make_run(self.tmp, **CANTILEVER)
        text, scripted = self.menu(["1", "1,2", "a,b,c", "nan,0,0", "0,10,10"], project)
        self.assertEqual(scripted.remaining, [])
        self.assertEqual(text.count("a reference point needs three numbers"), 3)
        self.assertIn("method: user_supplied", text)

    def test_back_from_the_reference_point_returns_to_the_tag_and_quit_cancels(self):
        project = make_run(self.tmp, **CANTILEVER)
        text, scripted = self.menu(["1", "/b", "1", ""], project)
        self.assertEqual(text.count("Reaction at which tagged face?"), 2)
        self.assertIn("status: ok", text)
        text, _ = self.menu(["1", "/q"], project)
        self.assertIn("<ChainCancelled>", text)
        self.assertNotIn("REACTION PROBE", text)

    def test_a_refusal_is_shown_as_the_probes_message_not_a_traceback(self):
        gravity = 'GRAVITY = {"direction": [0, -1, 0], "g": 9810.0}\n'
        project = make_run(self.tmp, extra=gravity, **CANTILEVER)
        text, _ = self.menu(["1", ""], project)
        self.assertIn("REACTION PROBE REFUSED  [gravity_run]", text)
        self.assertNotIn("Traceback", text)

    def test_dof_held_twice_is_shown_as_the_probes_message(self):
        twice = dict(constraints=[{"target": "FIXED_END", "dof": [1, 2, 3]},
                                  {"target": "YMIN", "dof": [2]}],
                     loads=[{"target": "LOAD_FACE", "type": "force", "vector": [0, -P, 0]}])
        project = make_run(self.tmp, **twice)
        text, _ = self.menu(["1", ""], project)
        self.assertIn("REACTION PROBE REFUSED  [dof_held_twice]", text)

    def test_nonlinear_and_no_results_refusals_are_messages_too(self):
        project = make_run(self.tmp, extra='ANALYSIS = {"nlgeom": True, "max_increments": 100}\n', **CANTILEVER)
        text, _ = self.menu(["1", ""], project)
        self.assertIn("[nonlinear_run]", text)
        other = tempfile.TemporaryDirectory()
        self.addCleanup(other.cleanup)
        self.tmp = other.name
        project = make_run(other.name, results=False, **CANTILEVER)
        text, _ = self.menu(["1", ""], project)
        self.assertIn("[no_results]", text)

    def test_a_run_with_no_held_tag_says_so_and_asks_nothing(self):
        project = make_run(self.tmp, constraints=[], loads=CANTILEVER["loads"])
        text, scripted = self.menu([], project)
        self.assertIn("No tag of this run holds a degree of freedom", text)
        self.assertEqual(scripted.prompts, [])

    def test_an_unreadable_config_is_a_message(self):
        project = make_run(self.tmp, **CANTILEVER)
        run_layout.config_file(run_layout.run_root(project, "r1")).write_text("CONSTRAINTS = [", encoding="utf-8")
        text, scripted = self.menu([], project)
        self.assertIn("cannot be read", text)
        self.assertEqual(scripted.prompts, [])

    def test_the_entry_is_wired_to_the_menu_action(self):
        with mock.patch.object(cli, "reaction_probe_menu") as called:
            cli._run_action("p", "r1", "reaction")
        called.assert_called_once_with("p", "r1")

    def test_DELIBERATE_FAILURE_a_list_that_offers_the_loaded_tag_fails_the_same_expectation(self):
        project = make_run(self.tmp, **CANTILEVER)
        from tools import reaction_probe
        with mock.patch.object(reaction_probe, "held_tags", lambda *a: (["FIXED_END", "LOAD_FACE"], None)):
            text, _ = self.menu(["/q"], project)
        block = text.split("Reaction at which tagged face?", 1)[1]
        self.assertIn("LOAD_FACE", block, "the mutant offers the loaded tag: the real-code test has teeth")

    def test_held_tags_and_parse_about(self):
        from tools import reaction_probe
        project = make_run(self.tmp, **CANTILEVER)
        self.assertEqual(reaction_probe.held_tags(project, "r1"), (["FIXED_END"], None))
        self.assertEqual(reaction_probe.parse_about("1, -2 ,3"), [1.0, -2.0, 3.0])
        for bad in ("1,2", "x", "1,2,inf", ""):
            with self.assertRaises(ValueError):
                reaction_probe.parse_about(bad)


if __name__ == "__main__":
    unittest.main()
