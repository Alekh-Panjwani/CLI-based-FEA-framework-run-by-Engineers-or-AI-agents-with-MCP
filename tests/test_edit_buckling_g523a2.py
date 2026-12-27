"""
G5.2.3.a2: the guided "Edit this run's values" of a BUCKLING run (`fea setup <project> <run> --edit`,
the menu's Edit setup > Edit this run's values).

Driven headless by scripted answers (no mesh, no solver, no Gmsh; the route the menu tests use) on
buckling runs written by `fea setup --config` (setup_config.write_run_from_config), each with a tet
and with a hex mesh record (meshing.mesh_run_state):

  (1) the edit keeps the buckling keys and lets the factor count (5 -> 8) and a load size be changed;
      the file is read back with analysis_options.parse_analysis as buckling with 8 factors, and the
      load holds its new size; the questions are those of G5.2.3.a's new buckling run with the run's
      answers as the defaults, and no question a buckling run refuses is asked;
  (2) the edit entry parses a buckling ANALYSIS (an invalid block refused before the first question);
      config_patch.patch_setup_values keeps a buckling block and its write check compares it;
      patch_analysis replaces a buckling block over a buckling block in place with
      setup_run.buckling_block_lines (analysis_problems first, the span and docstring check, no
      trailer) and refuses a buckling block over any other type and any other block over a buckling
      run;
  (3) _build_change_summary says "  buckling factors      5 -> 8" (never "modes");
  (4) Enter at every question leaves the file byte-identical;
  (5) must fail before the first question, one line, nothing written: a force with an offset (the
      words of G5.2.2.b2), a block the rules refuse, a type word that is not static, modal or buckling
      (config_patch.analysis_type_refusal); and (E3, the Owner's Eye E-3) gravity, a symmetry plane, a
      prescribed displacement, a validation block the rule refuses, a key beside "case", and what the
      questions cannot keep (two entries on a tag, a support in two directions, a force along two axes,
      an "offset" entry of zeros; these end in the static edit's words, "Edit values would lose part
      of it ...", the Owner's Eye E-10);
  A1  the edit runs the steps of the new buckling run: the only load or the only support set to
      Nothing is named in place (A4's words) and the roles are asked again; a size or a pressure of 0
      is refused in place;
  A2  on a run that names buckling_euler_column the case's rule is applied in place (after the roles,
      at the factor count) with the rule's own words, and again at the write step (second guard).

Static and modal edits are held by their own test files (row (6)), run beside this one.

Run with:
    FEA_NO_GUI=1 python -m unittest tests.test_edit_buckling_g523a2 -v
"""

import io
import types
import unittest
from contextlib import redirect_stdout
from unittest import mock

from core import prompts, run_layout
from core.logging_setup import PipelineError
from meshing import mesh_run_state
from solving import analysis_options
from tagging import config_patch, fingerprint, setup_config, setup_run
from tests._scripted import typed
from tests.test_edit_modal_g513c import guided_edit
from tests.test_new_run_buckling_g523a import (
    B_SS304, STATIC_ONLY_QUESTIONS, _Fixture, _load, add_tags)

MESHERS = ("tet", "hex")
FIXED = {"target": "FIXED_END", "dof": [1, 2, 3]}
FORCE_300 = {"target": "LOAD_FACE", "type": "force", "vector": [-300.0, 0.0, 0.0]}
CASE_FORCE = {"target": "LOAD_FACE", "type": "force", "vector": [-1000.0, 0.0, 0.0]}
EDGE_HELD_Y = {"target": "TIP_EDGE", "dof": [2]}
TOP_PRESSURE = {"target": "TOP_FACE", "type": "pressure", "magnitude": 0.5}
CASE = {"case": "buckling_euler_column"}
SAY_AGAIN = "Say again what each tagged entity does."
SIZE = "Total force in newtons"
SIZE_PROMPT = "Total force in newtons (negative acts the other way)"
FACTORS = "Number of buckling factors"
NOTHING_WRITTEN = "Nothing was written."
HAND = "Edit run_config.py by hand, then edit again. Nothing was written."
LOSE = ("Edit values would lose part of it, so nothing was changed. Edit run_config.py by hand. "
        "Nothing was written.")
BLOCK_5 = {"type": "buckling", "modes": 5}
BLOCK_8 = {"type": "buckling", "modes": 8}


def config(constraints=(FIXED,), loads=(FORCE_300,), modes=5, **extra):
    """The JSON of `fea setup --config` for a buckling run (ss304)."""
    return {"material": "ss304", "constraints": list(constraints), "loads": list(loads),
            "analysis": {"type": "buckling", "modes": modes}, **extra}


def changes_block(text):
    return text.split("  CHANGES", 1)[1].split("Overwrite it?", 1)[0]


class _BucklingRun(_Fixture):
    def buckling_run(self, mesher="tet", cfg=None, four_tags=False, run="b"):
        """A project ("proj", its earlier run "prev" with the beam's tags) with the buckling run `run`
        written by `fea setup --config`, and a mesh record of `mesher`."""
        project = self.make_project()
        if four_tags:
            add_tags(project)
        with redirect_stdout(io.StringIO()):
            path = setup_config.write_run_from_config(project, run, cfg or config())
        run_dir = run_layout.run_root(project, run)
        mesh_run_state.save_state(run_dir, mesher, 5.0, {"nodes": 1})
        self.assertEqual(mesh_run_state.load_state(run_dir)["mesher_type"], mesher)
        self.assertTrue(analysis_options.is_buckling(_load(path).ANALYSIS))
        self.project_dir = project
        self._before = self.tree(project)
        return project, path

    def headless_file(self, cfg, four_tags=False, run="b"):
        """The bytes `fea setup --config` writes for `cfg` in another project of the same name."""
        _, path = self.buckling_run(cfg=cfg, four_tags=four_tags, run=run)
        return path.read_bytes()

    def hand_edit(self, path, old, new):
        """A hand edit of run_config.py (the file is then no longer what --config wrote)."""
        text = path.read_text(encoding="utf-8")
        self.assertEqual(text.count(old), 1, old)
        path.write_text(text.replace(old, new), encoding="utf-8")
        self._before = self.tree(self.project_dir)

    def refused_before_any_question(self, project, path, run="b"):
        """The edit is refused before its first question: no prompt, nothing printed, the file and
        the project tree unchanged; the message is ONE line ending "Nothing was written."."""
        before_bytes, before_tree = path.read_bytes(), self.tree(project)
        with typed() as (scripted, out), self.assertRaises(PipelineError) as raised:
            setup_run.setup_run(project, run, edit=True)
        self.assertEqual(scripted.prompts, [])
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(path.read_bytes(), before_bytes)
        self.assertEqual(self.tree(project), before_tree)
        message = str(raised.exception)
        self.assertNotIn("\n", message)
        self.assertTrue(message.endswith(NOTHING_WRITTEN), message)
        return message


# --------------------------------------------------------------------------- row (1) and E1
class EditAsksTests(_BucklingRun):
    def test_the_buckling_questions_with_the_runs_answers_as_defaults(self):
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                project, _ = self.buckling_run(mesher)
                text, asked = guided_edit(project, "b")
                self.assertEqual(asked, [
                    "What is FIXED_END for?", "What is LOAD_FACE for?",
                    "Which direction does the force act along?", f"{SIZE_PROMPT} [-300] >",
                    "Which material?", f"{setup_run.BUCKLING_FACTORS_QUESTION} [5] >",
                    "Overwrite it?", "Write this configuration?"])
                fixed = text.split("What is FIXED_END for?", 1)[1].split("/b back", 1)[0]
                self.assertIn("1. Fully fixed - clamped, cannot move at all (default)\n", fixed)
                face = text.split("What is LOAD_FACE for?", 1)[1].split("/b back", 1)[0]
                for line in ("2. Held in one direction only - a support, not a symmetry plane\n",
                             "3. Carries a force (default)\n", "4. Carries a pressure\n",
                             "5. Nothing - not used in this run\n"):
                    self.assertIn(line, face)
                self.assertNotIn("6.", face)
                axis = text.split("Which direction does the force act along?", 1)[1].split("/b back", 1)[0]
                self.assertIn("1. x (default)", axis)
                material = text.split("Which material?", 1)[1].split("/b back", 1)[0]
                self.assertIn(f"{B_SS304}. ss304 (default)", material)
                self.assertIn("No values were actually changed from the current run.", text)

    def test_the_rule_lines_stand_under_the_edit_header(self):
        project, _ = self.buckling_run()
        text, _ = guided_edit(project, "b")
        self.assertLess(text.index("EDIT RUN  -  proj / b"), text.index(setup_run.BUCKLING_RULE[0]))
        self.assertLess(text.index("defaults - press Enter to keep them"),
                        text.index(setup_run.BUCKLING_RULE[0]))
        self.assertLess(text.index(setup_run.BUCKLING_RULE[1]), text.index("What is FIXED_END for?"))
        self.assertNotIn(setup_run.BUCKLING_CASE_LINE[0], text)       # the run names no case
        self.assertIn(setup_run.BUCKLING_FACTORS_NOTE[0], text)
        self.assertIn(setup_run.BUCKLING_MATERIAL_NOTE[0], text)

    def test_no_question_a_buckling_run_refuses_is_asked(self):
        project, _ = self.buckling_run()
        text, asked = guided_edit(project, "b")
        seen = text + "\n".join(asked)
        for question in STATIC_ONLY_QUESTIONS + ("Offset", "Prescribed displacement",
                                                 "Lowest frequency", "Number of modes",
                                                 "Gravity g", "Add a known-answer check",
                                                 setup_run.ANALYSIS_TYPE_QUESTION):
            self.assertNotIn(question, seen)
        confirm = text.split("Write this configuration?", 1)[1].split("/b back", 1)[0]
        self.assertIn("1. Yes (default)", confirm)
        self.assertIn("2. No, cancel", confirm)
        self.assertNotIn("3.", confirm)

    def test_a_material_the_buckling_run_refuses_is_named_and_not_the_default(self):
        project, path = self.buckling_run()
        self.hand_edit(path, 'MATERIAL = "ss304"', 'MATERIAL = "benchmark_plastic"')
        text, asked = guided_edit(project, "b", {"Which material?": ["", "ss304"]})
        words = "Material 'benchmark_plastic' has a plasticity curve. A buckling analysis"
        self.assertIn(words, text)
        self.assertLess(text.index(words), text.index("Which material?"))
        material = text.split("Which material?", 1)[1].split("/b back", 1)[0]
        self.assertNotIn("(default)", material)
        self.assertNotIn("benchmark_plastic", material)
        self.assertEqual(asked.count("Which material?"), 2)          # Enter refused, asked again
        self.assertIn(f"  {'material':<22}benchmark_plastic -> ss304", text)
        self.assertEqual(_load(path).MATERIAL, "ss304")


class RowOneTests(_BucklingRun):
    """Row (1) measured: 5 -> 8 factors and one load size changed, read back with parse_analysis."""

    def test_factors_5_to_8_and_a_force_size_read_back_as_buckling_with_8_factors(self):
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                project, path = self.buckling_run(mesher)
                text, _ = guided_edit(project, "b", {FACTORS: ["8"], SIZE: ["-1500"]})
                module = _load(path)
                parsed = analysis_options.parse_analysis(module.ANALYSIS)
                self.assertEqual((parsed.type, parsed.modes), (analysis_options.BUCKLING, 8))
                self.assertIs(type(module.ANALYSIS["modes"]), int)
                self.assertEqual(module.LOADS, [{"target": "LOAD_FACE", "type": "force",
                                                 "vector": [-1500.0, 0.0, 0.0]}])
                self.assertEqual(module.CONSTRAINTS, [FIXED])
                self.assertEqual(mesh_run_state.load_state(path.parent)["mesher_type"], mesher)
                changes = changes_block(text)
                self.assertIn("  buckling factors      5 -> 8\n", changes)
                self.assertIn(f"  {'LOAD_FACE':<20} 300 N along -x -> 1500 N along -x\n", changes)
                self.assertNotIn("modes", changes)
                self.assertIn(f"  {'analysis':<20} buckling, 8 factors\n", text)
                # the run stays buckling and equals, byte for byte, the --config file of the new values
                self.assertEqual(path.read_bytes(), self.headless_file(config(
                    loads=[dict(FORCE_300, vector=[-1500.0, 0.0, 0.0])], modes=8)))

    def test_a_direction_and_a_pressure_changed_on_four_tags(self):
        cfg = config(constraints=[FIXED, EDGE_HELD_Y], loads=[FORCE_300, TOP_PRESSURE], modes=8)
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                project, path = self.buckling_run(mesher, cfg, four_tags=True)
                text, asked = guided_edit(project, "b", {
                    "Which direction does the force act along?": ["2"], "Pressure in MPa": ["1.5"]})
                self.assertIn("Held in which direction?", asked)
                held = text.split("Held in which direction?", 1)[1].split("/b back", 1)[0]
                self.assertIn("2. y (default)", held)
                self.assertIn("Pressure in MPa [0.5] >", asked)      # the run's own pressure
                changes = changes_block(text)
                self.assertIn(f"  {'LOAD_FACE':<20} 300 N along -x -> 300 N along -y\n", changes)
                self.assertIn(f"  {'TOP_FACE':<20} 0.5 MPa pressure -> 1.5 MPa pressure\n", changes)
                self.assertNotIn("buckling factors", changes)
                module = _load(path)
                self.assertEqual(module.ANALYSIS, BLOCK_8)
                self.assertEqual(path.read_bytes(), self.headless_file(config(
                    constraints=[FIXED, EDGE_HELD_Y],
                    loads=[dict(FORCE_300, vector=[0.0, -300.0, 0.0]),
                           dict(TOP_PRESSURE, magnitude=1.5)], modes=8), four_tags=True))


# --------------------------------------------------------------------------- row (4)
class EnterEverywhereTests(_BucklingRun):
    CASES = {
        "one force": (config(), False),
        "edge held in y, a pressure, 8 factors": (
            config(constraints=[FIXED, EDGE_HELD_Y], loads=[FORCE_300, TOP_PRESSURE], modes=8), True),
        "whole numbers in the JSON": (
            config(loads=[{"target": "LOAD_FACE", "type": "force", "vector": [-300, 0, 0]},
                          {"target": "TOP_FACE", "type": "pressure", "magnitude": 2}], modes=1),
            True),
        "the known-answer case": (config(loads=[CASE_FORCE], validation=CASE), False),
    }

    def test_enter_at_every_question_leaves_the_file_byte_identical(self):
        for mesher in MESHERS:
            for label, (cfg, four) in self.CASES.items():
                with self.subTest(mesher=mesher, case=label):
                    project, path = self.buckling_run(mesher, cfg, four_tags=four)
                    before = path.read_bytes()
                    text, asked = guided_edit(project, "b")
                    self.assertEqual(path.read_bytes(), before)
                    self.assertNotIn("  CHANGES", text)
                    self.assertIn("No values were actually changed from the current run.", text)
                    self.assertEqual(asked[-2:], ["Overwrite it?", "Write this configuration?"])
                    self.assertTrue(analysis_options.is_buckling(_load(path).ANALYSIS))


# --------------------------------------------------------------------------- row (3)
class ChangeSummaryTests(unittest.TestCase):
    def summary(self, old, new):
        return setup_run._build_change_summary("ss304", [FIXED], [FORCE_300], "ss304", [FIXED],
                                               [FORCE_300], old_analysis=old, new_analysis=new)

    def test_the_buckling_factors_line(self):
        self.assertEqual(self.summary(BLOCK_5, BLOCK_8), ["  buckling factors      5 -> 8"])
        self.assertEqual(self.summary(BLOCK_5, dict(BLOCK_5)), [])
        self.assertNotIn("modes", self.summary(BLOCK_5, BLOCK_8)[0])

    def test_the_modal_and_static_lines_are_unchanged(self):
        self.assertEqual(self.summary({"type": "modal", "modes": 10}, {"type": "modal", "modes": 12}),
                         ["  modes                 10 -> 12"])
        self.assertEqual(self.summary(None, None), [])
        self.assertEqual(self.summary(BLOCK_5, {"type": "modal", "modes": 8}), [])


# --------------------------------------------------------------------------- row (2): config_patch
class PatchTests(_BucklingRun):
    def setUp(self):
        _, self.path = self.buckling_run()
        self.text = self.path.read_text(encoding="utf-8")

    def assertRefused(self, result, reason=None):
        self.assertEqual((result.ok, result.new_text), (False, None))
        if reason is not None:
            self.assertEqual(result.reason, reason)
        return result.reason

    def test_patch_setup_values_keeps_the_block_and_writes_a_new_count_in_place(self):
        same = config_patch.patch_setup_values(self.text, "ss304", [FIXED], [FORCE_300], None,
                                               dict(BLOCK_5))
        self.assertTrue(same.ok)
        self.assertEqual(same.new_text, self.text)
        eight = config_patch.patch_setup_values(self.text, "ss304", [FIXED], [FORCE_300], None, BLOCK_8)
        self.assertTrue(eight.ok)
        old_lines, new_lines = self.text.splitlines(), eight.new_text.splitlines()
        self.assertEqual(len(old_lines), len(new_lines))
        differ = [(a, b) for a, b in zip(old_lines, new_lines) if a != b]
        self.assertEqual(differ, [('ANALYSIS = {"type": "buckling", "modes": 5}',
                                   'ANALYSIS = {"type": "buckling", "modes": 8}')])
        self.assertIn("\n".join(setup_run.buckling_block_lines(BLOCK_8)) + "\n", eight.new_text)
        self.assertNotIn("# ANALYSIS (above)", eight.new_text)          # no trailer

    def test_the_write_check_compares_the_buckling_block(self):
        # the block is part of `intended`: a patch that would leave it unequal is refused
        with mock.patch.object(setup_run, "buckling_block_lines",
                               lambda analysis: setup_run.modal_block_lines(
                                   {"type": "modal", "modes": analysis["modes"]})):
            reason = self.assertRefused(config_patch.patch_setup_values(
                self.text, "ss304", [FIXED], [FORCE_300], None, BLOCK_8))
        self.assertIn("ANALYSIS", reason)

    def test_patch_analysis_replaces_a_buckling_block_over_a_buckling_block_in_place(self):
        result = config_patch.patch_analysis(self.text, BLOCK_8)
        self.assertTrue(result.ok)
        self.assertEqual(result.new_text, self.text.replace('"modes": 5}', '"modes": 8}', 1))

    def test_analysis_problems_come_first(self):
        for block, words in (({"type": "buckling", "modes": 0},
                              "ANALYSIS 'modes' must be a whole number from 1 to 200 (the number of "
                              "buckling factors to find); 0 was given."),
                             ({"type": "buckling", "modes": 5, "frequency_range": [0, 1]},
                              "ANALYSIS 'frequency_range' belongs to a modal analysis")):
            with self.subTest(block=block):
                self.assertIn(words, self.assertRefused(config_patch.patch_analysis(self.text, block)))

    def test_the_span_and_docstring_check(self):
        docstring = "\n".join(setup_run.buckling_block_lines(BLOCK_5)[1:]) + "\n"
        bare = self.text.replace(docstring, "", 1)
        self.assertNotEqual(bare, self.text)
        self.assertRefused(config_patch.patch_analysis(bare, BLOCK_8),
                           "ANALYSIS is not followed by its own usual docstring comment - edit it "
                           "by hand.")
        computed = self.text.replace('ANALYSIS = {"type": "buckling", "modes": 5}',
                                     'ANALYSIS = dict(type="buckling", modes=5)', 1)
        self.assertRefused(config_patch.patch_analysis(computed, BLOCK_8),
                           "ANALYSIS is not a plain dict literal - edit it by hand.")

    def test_a_buckling_block_over_any_other_type_is_refused(self):
        static = self.text.split("\nANALYSIS = ", 1)[0] + "\n"
        modal = static + "\n" + "\n".join(setup_run.modal_block_lines(
            {"type": "modal", "modes": 10})) + "\n"
        large = static + "\n" + "\n".join(setup_run.analysis_block_lines(
            {"nlgeom": True, "max_increments": 100})) + "\n"
        other = self.text.replace('"type": "buckling"', '"type": "dynamic"', 1)
        for label, source in (("static", static), ("modal", modal), ("large deflection", large),
                              ("another word", other)):
            with self.subTest(over=label):
                self.assertRefused(config_patch.patch_analysis(source, BLOCK_8),
                                   config_patch.BUCKLING_BLOCK_ON_OTHER_RUN)
        self.assertRefused(config_patch.patch_setup_values(static, "ss304", [FIXED], [FORCE_300],
                                                           None, BLOCK_8),
                           config_patch.BUCKLING_BLOCK_ON_OTHER_RUN)
        self.assertEqual(config_patch.BUCKLING_BLOCK_ON_OTHER_RUN,
                         "A buckling ANALYSIS is written here only over the buckling ANALYSIS of a "
                         "buckling run, and this run's ANALYSIS is not buckling. Write a new run with "
                         "the buckling analysis type instead. Nothing was written.")

    def test_any_other_block_over_a_buckling_run_is_refused(self):
        refusal = config_patch.analysis_type_refusal(BLOCK_5)
        self.assertIn("'buckling'", refusal)
        for wanted in (None, {"nlgeom": True, "max_increments": 100}, {"strain": True},
                       {"type": "modal", "modes": 10}):
            with self.subTest(wanted=wanted):
                self.assertRefused(config_patch.patch_analysis(self.text, wanted), refusal)
        self.assertRefused(config_patch.patch_setup_values(self.text, "ss304", [FIXED], [FORCE_300],
                                                           None, None), refusal)


# --------------------------------------------------------------------------- row (5) and E3
class BeforeTheFirstQuestionTests(_BucklingRun):
    def test_a_force_with_an_offset_is_refused_in_the_words_of_g5_2_2_b2(self):
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                project, path = self.buckling_run(mesher)
                self.hand_edit(path, '"vector": [-300, 0, 0]}',
                               '"vector": [-300, 0, 0], "offset": [0, 5, 0]}')
                message = self.refused_before_any_question(project, path)
                rule = [m for b, m in analysis_options.buckling_problems(
                    constraints=[FIXED], loads=[dict(FORCE_300, offset=[0, 5, 0])],
                    symmetry_plane=None, gravity_present=False, validation=None)
                    if b == "buckling_with_offset_force"]
                self.assertEqual(message, f"Run 'b': {rule[0]} {HAND}")
                self.assertIn("an offset force cannot be part of a buckling run", message)

    def test_a_block_the_rules_refuse_is_refused(self):
        for old, new, words in (
                ('"modes": 5}', '"modes": 0}', "ANALYSIS 'modes' must be a whole number from 1 to 200"),
                ('"modes": 5}', '"modes": 5, "frequency_range": [0, 9]}',
                 "ANALYSIS 'frequency_range' belongs to a modal analysis")):
            with self.subTest(new=new):
                project, path = self.buckling_run()
                self.hand_edit(path, old, new)
                message = self.refused_before_any_question(project, path)
                self.assertTrue(message.startswith(f"ANALYSIS in {path} is not valid ({words}"))
                self.assertTrue(message.endswith(") - fix it by hand before editing this run. "
                                                 "Nothing was written."))

    def test_a_type_word_that_is_not_static_modal_or_buckling_keeps_its_line(self):
        for word in ("Buckling", "dynamic"):
            with self.subTest(word=word):
                project, path = self.buckling_run()
                self.hand_edit(path, '"type": "buckling"', f'"type": "{word}"')
                message = self.refused_before_any_question(project, path)
                self.assertEqual(message, config_patch.analysis_type_refusal(
                    {"type": word, "modes": 5}))

    def test_what_no_question_can_change_is_refused_in_the_rules_words(self):
        rows = (
            ("buckling_with_gravity", None,
             '\nGRAVITY = {"direction": [0, 0, -1], "g": 9810.0}\n'),
            ("buckling_with_symmetry_plane", None, '\nSYMMETRY_PLANE = "XY"\n'),
            ("buckling_with_prescribed_displacement",
             ('{"target": "FIXED_END", "dof": [1, 2, 3]}',
              '{"target": "FIXED_END", "dof": [1], "value": 0.1}'), None),
            ("buckling_with_validation", None,
             '\nVALIDATION = {"case": "cantilever_end_load"}\n'),
            ("buckling_case_keys", None,
             '\nVALIDATION = {"case": "buckling_euler_column", "tolerance": 0.1}\n'),
        )
        for branch, replace, append in rows:
            with self.subTest(branch=branch):
                project, path = self.buckling_run()
                if replace:
                    self.hand_edit(path, *replace)
                else:
                    path.write_text(path.read_text(encoding="utf-8") + append, encoding="utf-8")
                    self._before = self.tree(project)
                module = _load(path)
                validation = getattr(module, "VALIDATION", None)
                found = analysis_options.buckling_problems(
                    constraints=module.CONSTRAINTS, loads=module.LOADS,
                    symmetry_plane=getattr(module, "SYMMETRY_PLANE", None),
                    gravity_present=hasattr(module, "GRAVITY"), validation=validation)
                found += analysis_options.buckling_case_problems(
                    validation, analysis_spec=module.ANALYSIS, constraints=module.CONSTRAINTS,
                    loads=module.LOADS, geometry=None)
                words = [m for b, m in found if b == branch]
                self.assertEqual(len(words), 1)
                message = self.refused_before_any_question(project, path)
                self.assertEqual(message, f"Run 'b': {words[0]} {HAND}")

    def test_what_the_questions_cannot_keep_is_refused(self):
        rows = (
            ("two entries on a tag", config(loads=[
                {"target": "LOAD_FACE", "type": "pressure", "magnitude": 2.5}, FORCE_300]), None,
             "LOAD_FACE carries 2 loads (a pressure and a force), and the questions give each tag "
             "one role."),
            ("a support in two directions", None,
             ('"dof": [1, 2, 3]}', '"dof": [1, 2]}'),
             "the support on FIXED_END holds dof [1, 2], and the questions hold a tag in all three "
             "directions or in one."),
            ("a force along two axes", None,
             ('"vector": [-300, 0, 0]}', '"vector": [-300, 100, 0]}'),
             "the force on LOAD_FACE has the vector [-300, 100, 0], with a part along more than one "
             "axis, and the questions give a force one direction."),
            ("an offset of zeros", None,
             ('"vector": [-300, 0, 0]}', '"vector": [-300, 0, 0], "offset": [0, 0, 0]}'),
             "the force on LOAD_FACE carries an \"offset\" entry, and the questions write a force "
             "through the centroid without one."),
        )
        for label, cfg, replace, words in rows:
            with self.subTest(label):
                project, path = self.buckling_run(cfg=cfg)
                if replace:
                    self.hand_edit(path, *replace)
                message = self.refused_before_any_question(project, path)
                self.assertEqual(message, f"Run 'b': {words} {LOSE}")

    def test_the_entries_of_a_tag_are_named(self):
        rows = (
            ([FIXED, {"target": "FIXED_END", "dof": [1]}], [FORCE_300],
             "FIXED_END carries 2 supports, and the questions give each tag one role."),
            ([FIXED], [FORCE_300, {"target": "FIXED_END", "type": "force", "vector": [0, 5, 0]}],
             "FIXED_END carries a support and a force, and the questions give each tag one role."),
        )
        for constraints, loads, words in rows:
            with self.subTest(words):
                module = types.SimpleNamespace(CONSTRAINTS=constraints, LOADS=loads,
                                               ANALYSIS=BLOCK_5)
                self.assertEqual(setup_run._buckling_edit_problem(module, None),
                                 f"{words} {LOSE}")
        self.assertEqual(setup_run.EDIT_WOULD_LOSE, LOSE)

    def test_a_plain_buckling_run_is_not_refused(self):
        project, path = self.buckling_run()
        before = path.read_bytes()
        guided_edit(project, "b")
        self.assertEqual(path.read_bytes(), before)
        self.assertIsNone(setup_run._buckling_edit_problem(_load(path), None))


# --------------------------------------------------------------------------- A1: in place
class InPlaceTests(_BucklingRun):
    def test_the_only_load_set_to_nothing_is_named_and_the_roles_asked_again(self):
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                project, path = self.buckling_run(mesher)
                before = path.read_bytes()
                text, asked = guided_edit(project, "b", {"What is LOAD_FACE for?": ["5", "3"]})
                self.assertEqual(text.count(setup_run.BUCKLING_NO_LOAD_LINE), 1)
                self.assertNotIn(setup_run.BUCKLING_NO_SUPPORT_LINE, text)
                self.assertEqual(text.count(SAY_AGAIN), 1)
                self.assertEqual(asked.count("What is FIXED_END for?"), 2)
                self.assertEqual(asked.count("What is LOAD_FACE for?"), 2)
                self.assertLess(text.index(SAY_AGAIN), text.index("Which material?"))
                self.assertNotIn("Add a force or a pressure to loads.", text)   # no config-key words
                self.assertEqual(text.count("SUMMARY"), 1)
                self.assertEqual(path.read_bytes(), before)

    def test_the_only_support_set_to_nothing_is_named_and_the_roles_asked_again(self):
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                project, path = self.buckling_run(mesher)
                before = path.read_bytes()
                text, asked = guided_edit(project, "b", {"What is FIXED_END for?": ["5", "1"]})
                self.assertEqual(text.count(setup_run.BUCKLING_NO_SUPPORT_LINE), 1)
                self.assertNotIn(setup_run.BUCKLING_NO_LOAD_LINE, text)
                self.assertEqual(text.count(SAY_AGAIN), 1)
                self.assertNotIn('a constraint without a "value"', text)
                self.assertEqual(path.read_bytes(), before)

    def test_a_size_of_zero_or_not_finite_is_refused_in_place(self):
        project, path = self.buckling_run("hex")
        text, asked = guided_edit(project, "b", {SIZE: ["0", "nan", "-1500"]})
        self.assertEqual(asked.count(f"{SIZE_PROMPT} [-300] >"), 3)
        self.assertEqual(text.count(setup_run.BUCKLING_ZERO_LOAD), 1)
        self.assertEqual(text.count(setup_run.BUCKLING_NOT_FINITE), 1)
        self.assertEqual(_load(path).LOADS[0]["vector"], [-1500.0, 0.0, 0.0])

    def test_a_pressure_of_zero_is_refused_in_place(self):
        cfg = config(constraints=[FIXED, EDGE_HELD_Y], loads=[FORCE_300, TOP_PRESSURE])
        project, path = self.buckling_run("tet", cfg, four_tags=True)
        text, asked = guided_edit(project, "b", {"Pressure in MPa": ["0", "2"]})
        self.assertEqual(asked.count("Pressure in MPa [0.5] >"), 2)
        self.assertEqual(text.count(setup_run.BUCKLING_ZERO_LOAD), 1)
        self.assertEqual(_load(path).LOADS[1], dict(TOP_PRESSURE, magnitude=2.0))

    def test_slash_q_while_the_roles_are_asked_again_writes_nothing(self):
        project, path = self.buckling_run()
        before = path.read_bytes()
        with self.assertRaises(prompts.ChainCancelled):
            guided_edit(project, "b", {"What is LOAD_FACE for?": ["5", "/q"]})
        self.assertEqual(path.read_bytes(), before)
        self.assert_nothing_written(project)

    def test_no_at_the_confirmation_writes_nothing(self):
        project, path = self.buckling_run()
        with self.assertRaises(PipelineError) as raised:
            guided_edit(project, "b", {FACTORS: ["8"], "Write this configuration?": ["2"]})
        self.assertEqual(str(raised.exception), "Cancelled. Nothing was written.")
        self.assert_nothing_written(project)
        self.assertEqual(_load(path).ANALYSIS, BLOCK_5)


# --------------------------------------------------------------------------- A2: the case in place
class CaseInPlaceTests(_BucklingRun):
    CASE_CFG = config(loads=[CASE_FORCE], validation=CASE)

    def case_run(self, mesher="tet", four_tags=False):
        return self.buckling_run(mesher, self.CASE_CFG, four_tags=four_tags)

    @staticmethod
    def words(branch, **change):
        """The words of one branch of buckling_case_problems for the case run with `change`."""
        kwargs = dict(analysis_spec=BLOCK_5, constraints=[FIXED], loads=[CASE_FORCE], geometry=None)
        kwargs.update(change)
        found = [m for b, m in analysis_options.buckling_case_problems(CASE, **kwargs) if b == branch]
        assert len(found) == 1, (branch, found)
        return found[0]

    def test_the_case_line_stands_under_the_rule_lines(self):
        project, _ = self.case_run()
        text, _ = guided_edit(project, "b")
        lines = "\n".join(f"  {line}" for line in setup_run.BUCKLING_CASE_LINE)
        self.assertIn(lines + "\n", text)
        self.assertEqual(" ".join(setup_run.BUCKLING_CASE_LINE),
                         "This run carries the known-answer check buckling_euler_column: one end face "
                         "fully fixed, one force of 1000 N pressing the other end face along the "
                         "beam, 4 to 8 factors.")
        self.assertLess(text.index(setup_run.BUCKLING_RULE[1]), text.index(setup_run.BUCKLING_CASE_LINE[0]))
        self.assertLess(text.index(setup_run.BUCKLING_CASE_LINE[2]), text.index("What is FIXED_END for?"))

    def test_a_factor_count_outside_4_to_8_is_refused_at_its_question(self):
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                project, path = self.case_run(mesher)
                before = path.read_bytes()
                text, asked = guided_edit(project, "b", {FACTORS: ["9", "3"]})
                self.assertEqual(asked.count(f"{setup_run.BUCKLING_FACTORS_QUESTION} [5] >"), 3)
                self.assertEqual(text.count(self.words("buckling_case_many_factors",
                                                       analysis_spec={"type": "buckling", "modes": 9})), 1)
                self.assertEqual(text.count(self.words("buckling_case_few_factors",
                                                       analysis_spec={"type": "buckling", "modes": 3})), 1)
                self.assertNotIn(SAY_AGAIN, text)
                self.assertEqual(text.count("SUMMARY"), 1)
                self.assertEqual(path.read_bytes(), before)       # Enter at the end keeps 5

    def test_8_factors_are_taken(self):
        project, path = self.case_run("hex")
        text, _ = guided_edit(project, "b", {FACTORS: ["8"]})
        self.assertIn("  buckling factors      5 -> 8\n", changes_block(text))
        self.assertEqual(_load(path).ANALYSIS, BLOCK_8)
        self.assertEqual(_load(path).VALIDATION, CASE)

    def test_a_force_size_the_case_refuses_is_named_after_the_roles_and_asked_again(self):
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                project, path = self.case_run(mesher)
                before = path.read_bytes()
                text, asked = guided_edit(project, "b", {SIZE: ["-1500", "-1000"]})
                words = self.words("buckling_case_force_size",
                                   loads=[dict(CASE_FORCE, vector=[-1500.0, 0.0, 0.0])])
                self.assertEqual(text.count(words), 1)
                self.assertLess(text.index(words), text.index(SAY_AGAIN))
                self.assertLess(text.index(SAY_AGAIN), text.index("Which material?"))
                self.assertEqual(asked.count("What is LOAD_FACE for?"), 2)
                self.assertEqual(text.count("SUMMARY"), 1)
                self.assertEqual(path.read_bytes(), before)

    def test_a_second_load_a_pressure_and_a_held_direction_are_named_in_place(self):
        rows = (
            ("buckling_case_load_count", True,
             {"What is TOP_FACE for?": ["4", "5"], "Pressure in MPa": ["0.5"]},
             dict(loads=[CASE_FORCE, TOP_PRESSURE])),
            ("buckling_case_load_type", False,
             {"What is LOAD_FACE for?": ["4", "3"], "Pressure in MPa": ["1"]},
             dict(loads=[{"target": "LOAD_FACE", "type": "pressure", "magnitude": 1.0}])),
            ("buckling_case_support", False,
             {"What is FIXED_END for?": ["2", "1"]},
             dict(constraints=[{"target": "FIXED_END", "dof": [1]}])),
        )
        for branch, four, answers, change in rows:
            with self.subTest(branch=branch):
                project, path = self.case_run(four_tags=four)
                before = path.read_bytes()
                text, _ = guided_edit(project, "b", answers)
                words = self.words(branch, **change)
                self.assertEqual(text.count(words), 1)
                self.assertEqual(text.count(SAY_AGAIN), 1)
                self.assertEqual(path.read_bytes(), before)

    def test_a_run_without_the_case_takes_9_factors_and_1500_n(self):
        project, path = self.buckling_run()
        guided_edit(project, "b", {FACTORS: ["9"], SIZE: ["-1500"]})
        self.assertEqual(_load(path).ANALYSIS, {"type": "buckling", "modes": 9})

    def test_the_write_step_refuses_what_the_case_refuses_second_guard(self):
        project, path = self.case_run()
        geometry = fingerprint.load_manifest(run_layout.manifest_file(path.parent))["tags"]
        problems = setup_run.buckling_write_problems(
            {"type": "buckling", "modes": 9}, [FIXED], [dict(CASE_FORCE, vector=[-1500.0, 0, 0])],
            None, False, "ss304", validation=CASE, geometry=geometry)
        self.assertEqual(len(problems), 2)
        self.assertIn("takes 4 to 8 buckling factors", problems[0])
        self.assertIn("the force of this run has the size 1500 N", problems[1])
        self.assertEqual(setup_run.buckling_write_problems(
            BLOCK_5, [FIXED], [CASE_FORCE], None, False, "ss304", validation=CASE,
            geometry=geometry), [])
        no_geometry = setup_run.buckling_write_problems(
            BLOCK_5, [FIXED], [CASE_FORCE], None, False, "ss304", validation=CASE)
        self.assertIn("no tag geometry was given to this check", no_geometry[0])
        self.assertEqual(setup_run.buckling_write_problems(
            {"type": "buckling", "modes": 9}, [FIXED], [FORCE_300], None, False, "ss304"), [])

    def test_a_driven_edit_whose_count_slips_past_its_question_is_refused_at_the_write_step(self):
        project, path = self.case_run()
        with mock.patch.object(setup_run, "BUCKLING_CASE_FACTOR_BRANCHES", ()), \
                self.assertRaises(PipelineError) as raised:
            guided_edit(project, "b", {FACTORS: ["9"]})
        message = str(raised.exception)
        self.assertIn(self.words("buckling_case_many_factors",
                                 analysis_spec={"type": "buckling", "modes": 9}), message)
        self.assertTrue(message.endswith(NOTHING_WRITTEN))
        self.assert_nothing_written(project)


if __name__ == "__main__":
    unittest.main()
