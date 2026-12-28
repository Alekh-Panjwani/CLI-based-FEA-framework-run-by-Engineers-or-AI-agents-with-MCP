"""
G8.2.3.b1: the guided edit ("Edit this run's values", `fea setup <project> <run> --edit`) of a run
that holds a LOAD HISTORY (AGENTS/runs/designer-20261228-1534/G8.2.3.b1/PLAN.md, Amendment A wins).

Driven headless against temporary projects (no mesh, no solver, no Gmsh): the earlier run "prev"
carries the tags FIXED_END, LOAD_FACE and SIDES and a tet or a hex mesh RECORD (no mesh is built);
the run edited is written by the guided type-4 set-up of G8.2.3.a or by `fea setup --config`. The
answers come from Responder: Enter at every question but those named, so a test names only what
it changes (and "Overwrite it?" answered 2, A9).

  P1  Enter everywhere: run_config.py byte-identical and "No values were actually changed", on a tet
      and a hex mesh record, for (a) the guided type-4 run of G8.2.3.a (floats, every parameter),
      (b) a --config run with ints, a left-out curve parameter, a CSV table curve and gravity on a
      curve, (b2) a --config run with a driven displacement on a curve (the rules refuse it beside a
      load or gravity, so it stands in its own run), (c) one curve shared by two loads.
  P2  (i) pulse value 3 -> 4 on (a) and (b); (ii) the force held, pulse then removed (A1); (iii)
      duration and output times; (iv) response -> none; (v) gravity onto another curve (A4); (vi) a
      held load given a new curve: each file byte-equal to `fea setup --config` of the run's own JSON
      with only the changed entries replaced (A9), history_problems finds nothing, the closing
      lines are written_message, the CHANGES lines of E6/A7; (b)'s CSV comment line the same bytes.
  P3  must-fail, nothing written: a new curve named like a run curve (refused in place, E-9), a
      sine frequency 0 (refused in place), /q at the duration, end of input inside the curve
      questions, No at Write after a removal; refused before the first question, input never read:
      a validation block, plasticity, nlgeom, a symmetry plane, a modal type, a curve on a support
      (A5), two entries on one tag.
  P5  the menu's Run screen > Edit setup > Edit this run's values starts `tagging.setup_run
      <project> <run> --edit` (cli._run_action); that child, given the same answers on stdin,
      writes the same file as the in-process edit for P2 (i).
  R2  round 2 (ROUND2.md), on a tet and a hex mesh record: R2-1 a static run whose GRAVITY, LOADS
      or CONSTRAINTS name a curve with no CURVES and no HISTORY is refused before the first
      question (input never read, nothing written); R2-2 (b) a run curve left unused on the
      re-ask path of the history check is said in place; R2-3 EDIT_REFUSAL word for word, as
      edit-run prints it.

Run with:
    python -m unittest tests.test_history_edit_g823b1 -v
"""

import contextlib
import copy
import io
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import cli
from core import prompts, run_layout
from core.logging_setup import PipelineError
from solving import history_options
from tagging import copy_run, setup_config, setup_run
from tests.test_history_guided_g823a import P1_JSON, WAVE_JSON, _Fixture, answers

ROOT = Path(__file__).resolve().parent.parent
OVERWRITE = ("Overwrite it?", "2")
UNCHANGED = "No values were actually changed from the current run."


class Responder:
    """An input() stand-in: Enter at every question, except where the text printed since the last
    question, or the prompt itself, holds the first needle left: then that needle's answer (the
    answer EOFError ends the input there). More than 400 questions end the input too."""

    def __init__(self, out: io.StringIO, needles):
        self.out, self.needles = out, list(needles)
        self.prompts: list[str] = []
        self.given: list[str] = []
        self.mark = 0

    def __call__(self, prompt: str = "") -> str:
        self.prompts.append(prompt)
        text = self.out.getvalue()
        screen, self.mark = text[self.mark:] + prompt, len(text)
        if len(self.prompts) > 400:
            raise EOFError
        answer = ""
        if self.needles and self.needles[0][0] in screen:
            answer = self.needles.pop(0)[1]
        if answer is EOFError:
            raise EOFError
        self.given.append(answer)
        return answer


def config_a() -> dict:
    return json.loads(P1_JSON % ("wave", WAVE_JSON))


def config_b(csv) -> dict:
    return {"material": "ss304",
            "constraints": [{"target": "FIXED_END", "dof": [1, 2, 3]}],
            "loads": [{"target": "LOAD_FACE", "type": "force", "vector": [0, -500, 0], "curve": "pulse"}],
            "gravity": {"direction": [0, -1, 0], "g": 9810, "curve": "tab"},
            "curves": {"pulse": {"shape": "half_sine", "duration": 1, "value": 3},
                       "tab": {"shape": "table", "csv": str(csv)}},
            "history": {"duration": 2, "output_count": 4, "response": "LOAD_FACE"}}


def config_b2() -> dict:
    return {"material": "ss304",
            "constraints": [{"target": "FIXED_END", "dof": [1, 2, 3]},
                            {"target": "SIDES", "dof": [2], "value": 0.1, "curve": "step1"}],
            "loads": [], "curves": {"step1": {"shape": "step", "at": 1}},
            "history": {"duration": 2, "output_count": 4}}


def config_c() -> dict:
    return json.loads(P1_JSON % ("pulse", ""))


def config_d() -> dict:
    """(a) with the pressure on SIDES held at full value (for P2 vi)."""
    config = config_a()
    del config["loads"][1]["curve"]
    del config["curves"]["wave"]
    return config


class _EditFixture(_Fixture):
    def made(self, kind: str, mesher=None):
        """(project, run_config.py) of the run (a) to (d) on a fresh project."""
        project = self.project(mesher)
        if kind == "a":
            path, _ = self.run_setup(answers(), project=project)
        else:
            config = self.config(kind)
            path = self.headless(project, config)
        return project, path

    def config(self, kind: str) -> dict:
        return {"a": config_a, "b": lambda: config_b(self.csv), "b2": config_b2, "c": config_c,
                "d": config_d}[kind]()

    def setUp(self):
        super().setUp()
        self.csv = self.csv_file()

    def edit(self, project, needles, overwrite=True, run="my_run"):
        out = io.StringIO()
        responder = Responder(out, list(needles) + ([OVERWRITE] if overwrite else []))
        with mock.patch("builtins.input", responder), contextlib.redirect_stdout(out):
            path = setup_run.setup_run(project, run, edit=True)
        self.assertEqual(responder.needles, [], "a named question was never asked")
        self.responder = responder
        return path, out.getvalue()

    def edit_refused(self, project, needles, error=PipelineError):
        out = io.StringIO()
        responder = Responder(out, needles)
        with mock.patch("builtins.input", responder), contextlib.redirect_stdout(out), \
                self.assertRaises(error) as raised:
            setup_run.setup_run(project, "my_run", edit=True)
        return str(raised.exception), out.getvalue()

    def reference(self, config: dict, mesher=None) -> bytes:
        """`fea setup --config` of `config` on another project of the same name."""
        return self.headless(self.project(mesher), config).read_bytes()

    def assert_written_well(self, path, text):
        written = "\n".join(f"  {line}" for line in setup_config.written_message(path).splitlines())
        self.assertIn(written + "\n", text)
        self.assertNotIn("Cancelled", text)
        snapshot = copy_run.read_snapshot(path)
        self.assertEqual(history_options.history_problems(
            curves=snapshot.curves, history=snapshot.history, loads=snapshot.loads,
            constraints=snapshot.constraints, gravity=snapshot.gravity, analysis=snapshot.analysis,
            validation=snapshot.validation, symmetry_plane=snapshot.symmetry_plane,
            tag_names=["FIXED_END", "LOAD_FACE", "SIDES"]), [])

    def changes(self, text: str) -> str:
        return text.split("  CHANGES\n", 1)[1].split("Overwrite it?", 1)[0]


# ------------------------------------------------------------------------- P1: Enter everywhere
class EnterEverywhereTests(_EditFixture):
    def test_p1_byte_identical_on_runs_a_b_b2_c_on_a_tet_and_a_hex_mesh_record(self):
        for mesher in ("tet", "hex"):
            for kind in ("a", "b", "b2", "c"):
                with self.subTest(mesher=mesher, run=kind):
                    project, path = self.made(kind, mesher)
                    before = path.read_bytes()
                    edited, text = self.edit(project, [])
                    self.assertEqual(edited, path)
                    self.assertEqual(path.read_bytes(), before)
                    self.assertIn(UNCHANGED, text)
                    self.assertNotIn("is now used by no load", text)
                    self.assert_written_well(path, text)

    def test_the_edit_asks_the_type_4_questions_with_the_run_answers_as_defaults(self):
        project, _ = self.made("a")
        _, text = self.edit(project, [])
        self.assertNotIn(setup_run.ANALYSIS_TYPE_QUESTION, text)
        self.assertIn(f"  {setup_run.HISTORY_EDIT_LINE}\n", text)
        prompts_seen = self.responder.prompts
        self.assertIn(f"  {setup_run.HISTORY_DURATION_QUESTION} [1] > ", prompts_seen)
        self.assertIn(f"  {setup_run.HISTORY_COUNT_QUESTION} [4] > ", prompts_seen)
        force = text.split("Curve for the force on LOAD_FACE (500 N along -y)?", 1)[1].split("/b back", 1)[0]
        self.assertIn("1. Held at full value (no curve)\n", force)
        self.assertIn("2. A new curve\n", force)
        self.assertIn("3. Use curve pulse (half-sine pulse) (default)\n", force)
        self.assertIn("4. Use curve wave (sine)\n", force)
        self.assertIn("5. Change curve pulse\n", force)
        self.assertNotIn("6.", force)
        response = text.split(setup_run.HISTORY_RESPONSE_QUESTION, 1)[1].split("/b back", 1)[0]
        self.assertIn("3. LOAD_FACE (default)", response)

    def test_a_shared_curve_says_which_loads_a_change_reaches(self):
        project, _ = self.made("c")
        _, text = self.edit(project, [])
        self.assertIn("4. Change curve pulse (also used by: pressure SIDES)", text)
        self.assertIn("4. Change curve pulse (also used by: force LOAD_FACE)", text)

    def test_a_csv_table_is_listed_by_its_file_name(self):
        project, _ = self.made("b")
        _, text = self.edit(project, [])
        self.assertIn("Use curve tab (table, 5 points from tab.csv)", text)
        self.assertIn(f"read from {self.csv}", text.split("SUMMARY", 1)[1])


# ------------------------------------------------------------------------- P2: changes
class ChangeTests(_EditFixture):
    def check(self, kind, needles, change, expected_changes, mesher=None):
        project, path = self.made(kind, mesher)
        before = path.read_text(encoding="utf-8")
        edited, text = self.edit(project, needles)
        config = self.config(kind)
        change(config)
        self.assertEqual(edited.read_bytes(), self.reference(config, mesher))
        self.assert_written_well(edited, text)
        self.assertNotIn(UNCHANGED, text)
        shown = self.changes(text)
        for line in expected_changes:
            self.assertIn(line + "\n", shown)
        return before, edited.read_text(encoding="utf-8"), text

    def comment(self, text):
        return next(line for line in text.splitlines() if line.startswith("# curve tab: "))

    def test_p2_i_pulse_value_3_to_4_on_run_a_tet_and_hex(self):
        for mesher in ("tet", "hex"):
            with self.subTest(mesher=mesher):
                self.check("a", [("Curve for the force on LOAD_FACE", "change"),
                                 ("value (the factor at the peak)", "4")],
                           lambda c: c["curves"]["pulse"].update(value=4.0),
                           ["  curve pulse          value 3 -> 4 (force LOAD_FACE)"], mesher)

    def test_p2_i_on_run_b_curves_rewritten_the_csv_comment_line_the_same_bytes(self):
        for mesher in ("tet", "hex"):
            with self.subTest(mesher=mesher):
                def change(c):
                    c["curves"]["pulse"] = {"shape": "half_sine", "start": 0.0, "duration": 1.0,
                                            "value": 4.0}       # start was left out
                before, after, _ = self.check(
                    "b", [("Curve for the force on LOAD_FACE", "change"),
                          ("value (the factor at the peak)", "4")], change,
                    ["  curve pulse          value 3 -> 4 (force LOAD_FACE)"], mesher)
                self.assertEqual(self.comment(after), self.comment(before))
                self.assertIn('"pulse": {"shape": "half_sine", "start": 0.0, "duration": 1.0, "value": 4.0},',
                              after)

    def test_p2_ii_the_force_held_and_pulse_removed_with_one_line(self):
        for mesher in ("tet", "hex"):
            with self.subTest(mesher=mesher):
                def change(c):
                    del c["loads"][0]["curve"]
                    del c["curves"]["pulse"]
                _, after, text = self.check(
                    "a", [("Curve for the force on LOAD_FACE", "held")], change,
                    ["  force LOAD_FACE      curve pulse -> held at full value (no curve)",
                     "  curve pulse          removed (no load uses it)"], mesher)
                self.assertIn("      Curve pulse is now used by no load; it is removed from the run.\n", text)
                self.assertNotIn('"pulse"', after)

    def test_p2_iii_duration_and_output_times_on_runs_a_and_b(self):
        for mesher in ("tet", "hex"):
            with self.subTest(mesher=mesher, run="a"):
                self.check("a", [(setup_run.HISTORY_DURATION_QUESTION, "2"),
                                 (setup_run.HISTORY_COUNT_QUESTION, "8")],
                           lambda c: c["history"].update(duration=2.0, output_count=8),
                           ["  duration             1 -> 2", "  output times         4 -> 8"], mesher)
            with self.subTest(mesher=mesher, run="b"):
                before, after, _ = self.check(
                    "b", [(setup_run.HISTORY_DURATION_QUESTION, "3"), (setup_run.HISTORY_COUNT_QUESTION, "8")],
                    lambda c: c["history"].update(duration=3.0, output_count=8),
                    ["  duration             2 -> 3", "  output times         4 -> 8"], mesher)
                self.assertEqual(self.comment(after), self.comment(before))

    def test_p2_iv_response_to_none_keeps_the_csv_comment_line(self):
        for mesher in ("tet", "hex"):
            with self.subTest(mesher=mesher):
                before, after, _ = self.check(
                    "b", [(setup_run.HISTORY_RESPONSE_QUESTION, "1")],
                    lambda c: c["history"].pop("response"),
                    ["  response place       LOAD_FACE -> none"], mesher)
                self.assertEqual(self.comment(after), self.comment(before))

    def test_p2_v_gravity_onto_pulse_and_its_csv_curve_removed_with_its_comment_line(self):
        for mesher in ("tet", "hex"):
            with self.subTest(mesher=mesher):
                def change(c):
                    c["gravity"]["curve"] = "pulse"
                    del c["curves"]["tab"]
                _, after, text = self.check(
                    "b", [("Curve for gravity", "use curve pulse")], change,
                    ["  gravity              curve tab -> curve pulse",
                     "  curve tab            removed (no load uses it)"], mesher)
                self.assertIn('GRAVITY = {"direction": [0, -1, 0], "g": 9810, "curve": "pulse"}\n', after)
                self.assertIn("Curve tab is now used by no load; it is removed from the run.", text)
                self.assertNotIn("# curve tab", after)

    def test_p2_vi_a_held_load_given_a_new_curve(self):
        for mesher in ("tet", "hex"):
            with self.subTest(mesher=mesher):
                self.check("d", [("Curve for the pressure on SIDES", "2"), ("Name of the new curve", "wave"),
                                 ("Shape of curve wave", "5"), ("amplitude (", "0.8"), ("frequency (", "2"),
                                 ("start (the time the sine", "0.25"), ("mean (the factor", "0.1")],
                           lambda c: c.update(config_a()),
                           ["  pressure SIDES       held at full value (no curve) -> curve wave",
                            "  curve wave           new: sine: amplitude 0.8, frequency 2, start 0.25, "
                            "mean 0.1"], mesher)

    def test_change_with_enter_everywhere_is_no_change(self):
        for kind, needles in (("b", [("Curve for the force on LOAD_FACE", "change"),
                                     ("Curve for gravity", "change")]),
                              ("b2", [("Curve for the prescribed", "change")])):
            with self.subTest(run=kind):
                project, path = self.made(kind)
                before = path.read_bytes()
                _, text = self.edit(project, needles)
                self.assertEqual(path.read_bytes(), before)
                self.assertIn(UNCHANGED, text)
                if kind == "b":
                    self.assertIn(f"  {setup_run.HISTORY_CSV_QUESTION} [{self.csv}] > ", self.responder.prompts)
                    self.assertFalse(any(p.startswith("  Point 1 (t, f)") for p in self.responder.prompts))
                else:
                    self.assertIn("  value (the factor from that time on) [1] > ", self.responder.prompts)

    def test_a_csv_curve_read_again_from_another_file_gets_its_own_comment_line(self):
        other = self.csv_file("time,factor\n0,0\n1,1\n", folder="other")
        project, path = self.made("b")
        _, text = self.edit(project, [("Curve for gravity", "change"),
                                      ("Full path of the CSV file", str(other))])
        after = path.read_text(encoding="utf-8")
        self.assertIn(f"# curve tab: points read at setup from {other} (sha256 ", after)
        self.assertNotIn(str(self.csv), after)
        config = config_b(other)
        self.assertEqual(path.read_bytes(), self.reference(config))
        self.assertIn("  curve tab            table, 5 points -> table, 2 points (gravity)",
                      self.changes(text))


    def test_a_load_naming_a_curve_the_run_does_not_define_is_asked_with_no_default(self):
        project, path = self.made("a")
        original = path.read_bytes()
        broken = original.decode("utf-8").replace('"curve": "pulse"},', '"curve": "nosuch"},', 1)
        self.assertNotEqual(broken.encode("utf-8"), original)
        path.write_text(broken, encoding="utf-8")
        _, text = self.edit(project, [("Curve for the force on LOAD_FACE", "use curve pulse")])
        self.assertIn("      This load names the curve 'nosuch', which the run does not define: choose its "
                      "curve.\n", text)
        self.assertIn("  > ", self.responder.prompts)
        self.assertEqual(path.read_bytes(), original)

    def test_a_plastic_material_alone_is_asked_again_with_no_default(self):
        """E-8 (A5): a run whose MATERIAL alone has a plasticity curve is not refused before the
        first question; the material question names it, lists no plastic material, has no default."""
        from core.materials import material_loader
        plastic = next(name for name in material_loader.available_materials()
                       if material_loader.has_plasticity(material_loader.load_material(name)))
        project, path = self.made("a")
        original = path.read_bytes()
        path.write_text(original.decode("utf-8").replace('MATERIAL = "ss304"', f'MATERIAL = "{plastic}"'),
                        encoding="utf-8")
        _, text = self.edit(project, [("Which material?", "ss304")])
        self.assertIn(f"      This run's material {plastic} is not listed: a load history needs an elastic "
                      f"material.\n", text)
        listed = text.split("Which material?", 1)[1].split("/b back", 1)[0]
        self.assertNotIn(f". {plastic}\n", listed)
        self.assertNotIn("(default)", listed)
        self.assertIn(f"  material              {plastic} -> ss304\n", self.changes(text))
        self.assertEqual(path.read_bytes(), original)

    def test_a_strain_answer_places_analysis_where_render_config_does(self):
        """A8: the strain question of the history route (asked on a run without a pressure or
        gravity) puts ANALYSIS after HISTORY, as `fea setup --config` writes it."""
        project, path = self.made("b2")
        self.edit(project, [("Should the results also include the strain?", "2")])
        config = config_b2()
        config["analysis"] = {"strain": True}
        self.assertEqual(path.read_bytes(), self.reference(config))


# ------------------------------------------------------------------------- P3: must-fail
class MustFailTests(_EditFixture):
    def unchanged(self, kind, needles, error=PipelineError):
        project, path = self.made(kind)
        before = path.read_bytes()
        message, text = self.edit_refused(project, needles, error)
        self.assertEqual(path.read_bytes(), before)
        return message, text

    def test_a_new_curve_named_like_a_run_curve_is_refused_in_place(self):
        _, text = self.unchanged("a", [("Curve for the force on LOAD_FACE", "2"),
                                       ("Name of the new curve", "pulse"), ("Name of the new curve", "/q")],
                                 prompts.ChainCancelled)
        self.assertIn("      A curve named pulse is already in this run: choose another name, or use "
                      "that curve.\n", text)

    def test_a_sine_frequency_of_0_is_refused_in_place(self):
        _, text = self.unchanged("a", [("Curve for the pressure on SIDES", "change"),
                                       ("frequency (cycles per time unit)", "0"),
                                       ("frequency (cycles per time unit)", "/q")], prompts.ChainCancelled)
        self.assertIn("The parameter 'frequency' of the sine load curve (cycles per time unit) must be "
                      "above 0, but it is 0.0.", text)

    def test_slash_q_at_the_duration(self):
        self.unchanged("b", [(setup_run.HISTORY_DURATION_QUESTION, "/q")], prompts.ChainCancelled)

    def test_the_end_of_input_inside_the_curve_questions(self):
        message, _ = self.unchanged("a", [("Curve for the force on LOAD_FACE", "change"),
                                          ("Shape of curve pulse", EOFError)])
        self.assertEqual(message, "Cancelled. Nothing was written.")

    def test_no_at_write_after_a_removal_writes_nothing(self):
        message, text = self.unchanged("a", [("Curve for the force on LOAD_FACE", "held"), OVERWRITE,
                                             ("Write this configuration?", "2")])
        self.assertEqual(message, "Cancelled. Nothing was written.")
        self.assertIn("Curve pulse is now used by no load; it is removed from the run.", text)

    def test_every_load_held_names_the_way_to_constant_loads(self):
        project, _ = self.made("a")
        _, text = self.edit(project, [("Curve for the force on LOAD_FACE", "held"),
                                      ("Curve for the pressure on SIDES", "held"),
                                      ("Curve for the force on LOAD_FACE", "use curve pulse")])
        self.assertIn(f"      {setup_run.HISTORY_NO_CURVE_LINE}\n      {setup_run.HISTORY_EDIT_CONSTANT}\n", text)

    BEFORE = (("validation", 'VALIDATION = {"case": "hanging_bar_self_weight"}', "validation case"),
              ("plasticity", 'ANALYSIS = {"plasticity": True, "max_increments": 100}', "plasticity"),
              ("nlgeom", 'ANALYSIS = {"nlgeom": True, "max_increments": 100}', "nlgeom"),
              ("symmetry", 'SYMMETRY_PLANE = "XY"', "symmetry plane"),
              ("modal", 'ANALYSIS = {"type": "modal", "modes": 5}', "static analysis only"),
              ("support", 'CONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3], "curve": "pulse"}]',
               "a support holds its faces at zero"),
              ("two on one tag",
               'LOADS = [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -500.0, 0.0], '
               '"curve": "pulse"}, {"target": "LOAD_FACE", "type": "pressure", "magnitude": 0.1, '
               '"curve": "wave"}]', setup_run.EDIT_WOULD_LOSE))

    def test_refused_before_the_first_question_in_one_line(self):
        def no_question(*args, **kwargs):
            raise AssertionError("a question was asked")

        for name, line, words in self.BEFORE:
            with self.subTest(case=name):
                project, path = self.made("a")
                path.write_text(path.read_text(encoding="utf-8") + line + "\n", encoding="utf-8")
                before = path.read_bytes()
                with mock.patch("builtins.input", no_question), contextlib.redirect_stdout(io.StringIO()), \
                        self.assertRaises(PipelineError) as raised:
                    setup_run.setup_run(project, "my_run", edit=True)
                message = str(raised.exception)
                self.assertIn(words, message)
                self.assertNotIn("\n", message)
                self.assertTrue(message.endswith("Nothing was written."), message)
                if name != "two on one tag":
                    self.assertIn("fix it by hand before editing this run", message)
                self.assertEqual(path.read_bytes(), before)


# ------------------------------------------------------------------------- R2: round 2
class Round2Tests(_EditFixture):
    STATIC_WITH_CURVE = (
        ("gravity", 'GRAVITY = {"direction": [0, -1, 0], "g": 9810.0, "curve": "x"}'),
        ("load", 'LOADS = [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -500.0, 0.0], '
                 '"curve": "pulse"}]'),
        ("support", 'CONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3], "curve": "pulse"}]'))
    WORDS = ("This run has a load history; copy-run and edit-run cannot change its values, so nothing "
             "was changed. Change them with fea setup <project> <run> --edit in a terminal, or write a "
             "new run with fea setup <project> <new run> --config FILE.json (MCP: setup_run).")

    def test_r2_1_a_curve_key_without_curves_or_history_is_refused_before_any_question(self):
        def no_question(*args, **kwargs):
            raise AssertionError("a question was asked")

        static = config_a()
        del static["curves"], static["history"]
        for load in static["loads"]:
            del load["curve"]
        for mesher in ("tet", "hex"):
            for name, line in self.STATIC_WITH_CURVE:
                with self.subTest(mesher=mesher, case=name):
                    project = self.project(mesher)
                    path = self.headless(project, copy.deepcopy(static))
                    path.write_text(path.read_text(encoding="utf-8") + line + "\n", encoding="utf-8")
                    before = path.read_bytes()
                    with mock.patch("builtins.input", no_question), \
                            contextlib.redirect_stdout(io.StringIO()), \
                            self.assertRaises(PipelineError) as raised:
                        setup_run.setup_run(project, "my_run", edit=True)
                    message = str(raised.exception)
                    self.assertTrue(message.startswith(f"The load history in {path} is not valid ("),
                                    message)
                    self.assertIn("a curve needs a history with its duration and output_count", message)
                    self.assertTrue(message.endswith(
                        ") - fix it by hand before editing this run. Nothing was written."), message)
                    self.assertNotIn("\n", message)
                    self.assertEqual(path.read_bytes(), before)

    def test_r2_2_b_a_curve_left_unused_on_the_re_ask_path_is_said_in_place(self):
        fake = "FAKE R2-2: a load names a curve that is not defined."
        removed = "      Curve pulse is now used by no load; it is removed from the run.\n"
        real = history_options.history_problems
        faked = []

        def once(**kwargs):
            found = real(**kwargs)
            if not faked and sys._getframe(1).f_code.co_name == "history_problems_now":
                faked.append(True)
                return [("unknown_curve", fake)]
            return found

        for mesher in ("tet", "hex"):
            with self.subTest(mesher=mesher):
                faked.clear()
                project, _ = self.made("a", mesher)
                with mock.patch.object(history_options, "history_problems", once):
                    edited, text = self.edit(project, [(fake, "held")])
                self.assertEqual(faked, [True])
                again = text.split(setup_run.HISTORY_CHOOSE_AGAIN, 1)
                self.assertEqual(len(again), 2, text)
                self.assertNotIn(removed, again[0])
                self.assertEqual(again[1].count(removed), 1, again[1])
                self.assertLess(again[1].index(removed), again[1].index("  CHANGES\n"))
                config = config_a()
                del config["loads"][0]["curve"]
                del config["curves"]["pulse"]
                self.assertEqual(edited.read_bytes(), self.reference(config, mesher))
                self.assert_written_well(edited, text)
                self.assertIn("  curve pulse          removed (no load uses it)\n", self.changes(text))

    def test_r2_3_edit_refusal_word_for_word_as_edit_run_prints_it(self):
        self.assertEqual(history_options.EDIT_REFUSAL, self.WORDS)
        for mesher in ("tet", "hex"):
            with self.subTest(mesher=mesher):
                project, path = self.made("a", mesher)
                before = path.read_bytes()
                out = io.StringIO()
                with mock.patch.object(cli, "PROJECTS_DIR", project.parent), \
                        contextlib.redirect_stdout(out):
                    code = cli.main(["edit-run", project.name, "my_run", "--force", "LOAD_FACE=-600"])
                self.assertEqual(code, 1, out.getvalue())
                self.assertIn(f"\n  {self.WORDS}\n  Nothing was written.\n", out.getvalue())
                self.assertEqual(path.read_bytes(), before)


# ------------------------------------------------------------------------- P5: the menu door
class MenuDoorTests(_EditFixture):
    def test_the_menu_entry_starts_the_edit_child_which_writes_the_same_file(self):
        project, path = self.made("a")
        needles = [("Curve for the force on LOAD_FACE", "change"), ("value (the factor at the peak)", "4")]
        twin, twin_path = self.made("a")
        self.edit(project, needles)
        given = list(self.responder.given)
        started = []
        with mock.patch.object(cli, "PROJECTS_DIR", twin.parent), \
                mock.patch.object(cli, "execute_module", lambda module, argv: started.append((module, argv))):
            cli._run_action(twin.name, "my_run", "edit_run")
        self.assertEqual(started, [("tagging.setup_run", [str(twin), "my_run", "--edit"])])
        done = subprocess.run([sys.executable, "-m", "tagging.setup_run", *started[0][1]], cwd=str(ROOT),
                              input="\n".join(given) + "\n", capture_output=True, text=True, timeout=120,
                              env={**os.environ, "FEA_NO_GUI": "1"})
        self.assertEqual(done.returncode, 0, done.stdout[-2000:] + done.stderr[-2000:])
        self.assertEqual(twin_path.read_bytes(), path.read_bytes())
        self.assertIn('"value": 4.0', twin_path.read_text(encoding="utf-8"))


class RefusalTextTests(unittest.TestCase):
    def test_the_two_refusal_lines_name_the_way_that_works(self):
        self.assertIn("fea setup <project> <run> --edit", history_options.EDIT_REFUSAL)
        self.assertIn("--config FILE.json (MCP: setup_run)", history_options.EDIT_REFUSAL)
        self.assertIn("Edit setup > Edit this run's values", history_options.EDIT_REFUSAL_MENU)
        for line in (history_options.EDIT_REFUSAL, history_options.EDIT_REFUSAL_MENU):
            self.assertNotIn("by hand", line)
            self.assertNotIn("\n", line)


if __name__ == "__main__":
    unittest.main()
