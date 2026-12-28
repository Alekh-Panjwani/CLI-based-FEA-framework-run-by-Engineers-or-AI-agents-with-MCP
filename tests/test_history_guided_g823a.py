"""
G8.2.3.a: the guided set-up of a NEW run offers a static run with a load history as the fourth
analysis type (AGENTS/runs/designer-20261228-0017/G8.2.3.a/PLAN.md, Amendment A wins).

Driven headless by scripted answers against temporary projects (no mesh, no solver, no Gmsh; the
route the existing menu tests use, tests._scripted.typed). The projects' earlier run carries the
tags FIXED_END, LOAD_FACE and SIDES (the H1 tags of G8.2.2.b) and, for the parity rows, a tet or a
hex mesh RECORD (no mesh is built).

  P1  the H1 settings of G8.2.2.b as A6 reads them (force LOAD_FACE [0, -500, 0] N on a new
      half_sine `pulse`, pressure SIDES 0.1 MPa on a new sine `wave`, FIXED_END fixed, duration 1,
      4 output times, response LOAD_FACE): run_config.py byte-equal to `fea setup --config` with the
      same values as the guided route stores them (floats; the count an int), on a tet and a hex
      mesh record; the closing lines hold written_message (7 steps; peak 3 end 0; peak 0.9 end 0.1).
      Plus a CSV table curve and a curve shared by two loads ("Use curve pulse").
  P3  must-fail: duration 0 and not a number; output times 0 and 201; a sine frequency 0; a table
      not increasing; a CSV path relative, and absolute but unreadable; no load on a curve; a
      corners_merge across two curves (refused after H4, asked again, nothing written before Yes);
      /q at H3; /b from H1 back to the last static question.
  P4  option 4 never asks the symmetry plane or large deflection, never lists a plastic material and
      never offers the known-answer check.
  A5  a CSV path dragged with escaped spaces, and one in quotes, is read.

Run with:
    python -m unittest tests.test_history_guided_g823a -v
"""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from core import load_curves, prompts, run_layout
from core.logging_setup import PipelineError
from core.materials import material_loader
from meshing import mesh_run_state
from solving import history_options
from tagging import fingerprint, setup_config, setup_run
from tests._scripted import typed
from tests.test_setup_step_back import SetupFixture

HISTORY = "4"                               # the fourth answer of "Analysis type"
H_PRELUDE = ["my_run", HISTORY, ""]
H_SS304 = str(setup_run.history_materials()[0].index("ss304") + 1)
ROLES = ["1",                               # FIXED_END: fully fixed
         "3", "2", "-500", "1",             # LOAD_FACE: a force along y, -500 N, through the centroid
         "4", "0.1"]                        # SIDES: a pressure of 0.1 MPa
NO_GRAVITY = ["1"]
TIMES = ["1", "4"]                          # H1 duration 1, H2 4 output times
PULSE_NEW = ["2", "pulse", "6", "0.25", "0.5", "3"]          # a new half-sine pulse
WAVE_NEW = ["2", "wave", "5", "0.8", "2", "0.25", "0.1"]      # a new sine
HELD = ["1"]
RESPONSE_LOAD_FACE = ["3"]                  # 1 None, 2 FIXED_END, 3 LOAD_FACE, 4 SIDES
WRITE = ["1"]

P1_JSON = ('{"material": "ss304", "constraints": [{"target": "FIXED_END", "dof": [1, 2, 3]}], '
           '"loads": [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -500.0, 0.0], "curve": "pulse"}, '
           '{"target": "SIDES", "type": "pressure", "magnitude": 0.1, "curve": "%s"}], '
           '"curves": {"pulse": {"shape": "half_sine", "start": 0.25, "duration": 0.5, "value": 3.0}%s}, '
           '"history": {"duration": 1.0, "output_count": 4, "response": "LOAD_FACE"}}')
WAVE_JSON = ', "wave": {"shape": "sine", "amplitude": 0.8, "frequency": 2.0, "start": 0.25, "mean": 0.1}'

READBACK = ("Load history: duration 1, 4 output times asked -> 7 steps to be solved",
            "force LOAD_FACE: curve pulse (half_sine), peak 3, end 0",
            "pressure SIDES: curve wave (sine), peak 0.9, end 0.1",
            "Response place: LOAD_FACE")

TAB_CSV = "time,factor\n0,0\n1,0.5\n3,1.5\n4,-2.0\n5,0.25\n"


def answers(curves=PULSE_NEW + WAVE_NEW, roles=ROLES, times=TIMES, response=RESPONSE_LOAD_FACE,
            tail=WRITE, material=(H_SS304,)):
    return (list(H_PRELUDE) + list(roles) + NO_GRAVITY + list(material) + list(times) + list(curves)
            + list(response) + list(tail))


def add_sides(project, run="prev"):
    """The tag SIDES (a face) in the earlier run's manifest, beside FIXED_END and LOAD_FACE."""
    path = run_layout.manifest_file(run_layout.run_root(project, run))
    data = json.loads(path.read_text(encoding="utf-8"))
    entries = dict(data["tags"])
    entries["SIDES"] = fingerprint.make_entry(fingerprint.DIM_FACE, [
        {"centroid": [200.0, 0.0, 10.0], "size": 8000.0, "direction": [0.0, -1.0, 0.0]}])
    with contextlib.redirect_stdout(io.StringIO()):
        fingerprint.save_manifest(path, entries, data["geometry_file"])


class _Fixture(SetupFixture):
    def project(self, mesher=None):
        project = self.make_project()
        add_sides(project)
        if mesher is not None:
            mesh_run_state.save_state(run_layout.run_root(project, "prev"), mesher, 5.0, {"nodes": 1})
        self._before = self.tree(project)
        return project

    def run_setup(self, script, project=None):
        project = project or self.project()
        self.project_dir = project
        with typed(*script) as (scripted, out):
            path = setup_run.setup_run(project)
        self.prompts = scripted.prompts
        self.assertEqual(scripted.remaining, [])
        return path, out.getvalue()

    def refused(self, script, error=PipelineError):
        project = self.project()
        with typed(*script) as (scripted, out), self.assertRaises(error) as raised:
            setup_run.setup_run(project)
        self.prompts = scripted.prompts
        return str(raised.exception), out.getvalue(), project

    def headless(self, project, config: dict, config_dir=None):
        with contextlib.redirect_stdout(io.StringIO()):
            return setup_config.write_run_from_config(project, "my_run", config, config_dir=config_dir)

    def csv_file(self, text=TAB_CSV, folder="dir with space"):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        place = Path(tmp.name) / folder
        place.mkdir()
        path = place / "tab.csv"
        path.write_text(text, encoding="utf-8")
        return path


# ------------------------------------------------------------------------- the type question
class TypeQuestionTests(_Fixture):
    def test_the_fourth_type_is_the_load_history_in_a1_words_and_enter_stays_static(self):
        _, text = self.run_setup(answers())
        block = text.split(setup_run.ANALYSIS_TYPE_QUESTION, 1)[1].split("Where do this run's", 1)[0]
        self.assertIn("1. static  -  supports and loads: displacements and stresses (the standard "
                      "analysis) (default)", block)
        self.assertIn("3. buckling  -  ", block)
        self.assertIn(f"4. {setup_run.HISTORY_TYPE_LABEL}\n", block)
        self.assertIn("solving it is not built in this version yet", setup_run.HISTORY_TYPE_LABEL)
        self.assertNotIn("5.", block)
        self.assertIn("  > [1] ", self.prompts[1])

    def test_the_words_s_and_static_still_pick_static(self):
        for answer in ("s", "static"):
            with self.subTest(answer=answer):
                project = self.project()
                with typed("my_run", answer, "", "/q") as (_, out), \
                        self.assertRaises(prompts.ChainCancelled):
                    setup_run.setup_run(project)
                self.assertNotIn("matches more than one option", out.getvalue())
                self.assertIn("For each one, say what it does.", out.getvalue())

    def test_the_word_load_picks_the_history(self):
        path, _ = self.run_setup(["my_run", "load", ""] + answers()[3:])
        self.assertIn(b"HISTORY = ", path.read_bytes())


# ------------------------------------------------------------------------- P1: parity
class ParityTests(_Fixture):
    def test_p1_byte_for_byte_with_fea_setup_config_on_a_tet_and_a_hex_mesh_record(self):
        for mesher in ("tet", "hex"):
            with self.subTest(mesher=mesher):
                guided, text = self.run_setup(answers(), project=self.project(mesher))
                guided_project = self.project_dir
                headless_project = self.project(mesher)
                headless = self.headless(headless_project, json.loads(P1_JSON % ("wave", WAVE_JSON)))
                self.assertNotEqual(guided_project, headless_project)
                self.assertEqual(guided_project.name, headless_project.name)     # "proj"
                for project in (guided_project, headless_project):
                    self.assertEqual(mesh_run_state.load_state(
                        run_layout.run_root(project, "prev"))["mesher_type"], mesher)
                self.assertEqual(guided.read_bytes(), headless.read_bytes())
                written = "\n".join(f"  {line}" for line in
                                    setup_config.written_message(guided).splitlines())
                self.assertIn(written + "\n", text)
                for line in READBACK:
                    self.assertIn(line, text)

    def test_the_curves_are_stored_as_floats_and_the_count_as_an_int(self):
        path, _ = self.run_setup(answers())
        text = path.read_text(encoding="utf-8")
        self.assertIn('"pulse": {"shape": "half_sine", "start": 0.25, "duration": 0.5, "value": 3.0},', text)
        self.assertIn('HISTORY = {"duration": 1.0, "output_count": 4, "response": "LOAD_FACE"}', text)

    def test_another_answer_gives_other_bytes(self):
        guided, _ = self.run_setup(answers(times=["1", "5"]))
        headless = self.headless(self.project(), json.loads(P1_JSON % ("wave", WAVE_JSON)))
        self.assertNotEqual(guided.read_bytes(), headless.read_bytes())

    def test_a_curve_shared_by_two_loads(self):
        guided, text = self.run_setup(answers(curves=PULSE_NEW + ["3"]))
        block = text.split("Curve for the pressure on SIDES (0.1 MPa)?", 1)[1].split("/b back", 1)[0]
        self.assertIn("3. Use curve pulse (half-sine pulse)", block)
        headless = self.headless(self.project(), json.loads(P1_JSON % ("pulse", "")))
        self.assertEqual(guided.read_bytes(), headless.read_bytes())
        self.assertIn("pressure SIDES: curve pulse (half_sine), peak 3, end 0", text)

    def test_a_csv_table_curve_and_a_held_load(self):
        csv = self.csv_file()
        curves = ["2", "tab", "2", str(csv)] + HELD
        guided, text = self.run_setup(answers(curves=curves, times=["5", "5"]))
        config = json.loads(P1_JSON % ("wave", WAVE_JSON))
        config["loads"][0]["curve"] = "tab"
        del config["loads"][1]["curve"]
        config["curves"] = {"tab": {"shape": "table", "csv": str(csv)}}
        config["history"] = {"duration": 5.0, "output_count": 5, "response": "LOAD_FACE"}
        headless = self.headless(self.project(), config)
        self.assertEqual(guided.read_bytes(), headless.read_bytes())
        self.assertIn(f"# curve tab: points read at setup from {csv} (sha256 ", guided.read_text(encoding="utf-8"))
        self.assertIn("pressure SIDES: no curve, held at full value for the whole history", text)

    def test_a_typed_table_writes_its_points(self):
        curves = ["2", "tab", "1", "0, 0", "0.5, 1", "1 0.25", ""] + HELD
        guided, _ = self.run_setup(answers(curves=curves))
        config = json.loads(P1_JSON % ("wave", WAVE_JSON))
        config["loads"][0]["curve"] = "tab"
        del config["loads"][1]["curve"]
        config["curves"] = {"tab": {"shape": "table", "points": [[0.0, 0.0], [0.5, 1.0], [1.0, 0.25]]}}
        self.assertEqual(guided.read_bytes(), self.headless(self.project(), config).read_bytes())


class GravityAndDrivenTests(_Fixture):
    """E-7: gravity and a prescribed displacement are asked for a curve too (the read-back order)."""
    FIX = {"target": "FIXED_END", "dof": [1, 2, 3]}

    def test_gravity_on_a_ramp_beside_a_held_force(self):
        roles = ["1", "3", "2", "-500", "1", ""]          # SIDES: nothing
        script = (list(H_PRELUDE) + roles + ["2", "4", ""] + [H_SS304] + TIMES
                  + HELD + ["2", "g1", "3", "", "1", "", ""] + [""] + WRITE)
        guided, text = self.run_setup(script)
        self.assertIn("Curve for gravity (the part's own weight)?", text)
        config = {"material": "ss304", "constraints": [self.FIX],
                  "loads": [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -500.0, 0.0]}],
                  "gravity": {"direction": [0, -1, 0], "g": 9810.0, "curve": "g1"},
                  "curves": {"g1": {"shape": "ramp", "start": 0.0, "end": 1.0, "value": 1.0, "smooth": False}},
                  "history": {"duration": 1.0, "output_count": 4}}
        self.assertEqual(guided.read_bytes(), self.headless(self.project(), config).read_bytes())
        self.assertIn("gravity: curve g1 (ramp), peak 1, end 1", text)
        self.assertIn("Response place: none", text)

    def test_a_prescribed_displacement_on_a_step(self):
        roles = ["1", "6", "1", "0.1", ""]                # LOAD_FACE driven 0.1 mm along x
        script = (list(H_PRELUDE) + roles + NO_GRAVITY + [H_SS304] + ["1"] + TIMES
                  + ["2", "d1", "4", "0.5", ""] + [""] + WRITE)   # strain: no (asked: no pressure)
        guided, text = self.run_setup(script)
        self.assertIn("Curve for the prescribed displacement of LOAD_FACE (0.1 mm)?", text)
        config = {"material": "ss304",
                  "constraints": [self.FIX, {"target": "LOAD_FACE", "dof": [1], "value": 0.1, "curve": "d1"}],
                  "loads": [], "curves": {"d1": {"shape": "step", "at": 0.5, "value": 1.0}},
                  "history": {"duration": 1.0, "output_count": 4}}
        self.assertEqual(guided.read_bytes(), self.headless(self.project(), config).read_bytes())


# ------------------------------------------------------------------------- A5: dragged paths
class CsvPathTests(_Fixture):
    def test_a_path_with_escaped_spaces_and_a_quoted_path_are_read(self):
        csv = self.csv_file()
        for typed_path in (str(csv).replace(" ", "\\ "), f"'{csv}'", f'"{csv}"'):
            with self.subTest(typed_path=typed_path):
                guided, _ = self.run_setup(answers(curves=["2", "tab", "2", typed_path] + HELD,
                                                   times=["5", "5"]))
                self.assertIn(f"from {csv} (sha256", guided.read_text(encoding="utf-8"))

    def test_csv_path_from_answer(self):
        self.assertEqual(setup_run.csv_path_from_answer("/a\\ b/c.csv"), "/a b/c.csv")
        self.assertEqual(setup_run.csv_path_from_answer(" '/a b/c.csv' "), "/a b/c.csv")
        self.assertEqual(setup_run.csv_path_from_answer('"/a\\ b/c.csv"'), "/a\\ b/c.csv")
        self.assertEqual(setup_run.csv_path_from_answer("~/c.csv"), str(Path.home() / "c.csv"))
        self.assertEqual(setup_run.csv_path_from_answer("tab.csv"), "tab.csv")

    def test_a_relative_path_is_refused_in_place(self):
        csv = self.csv_file()
        _, text = self.run_setup(answers(curves=["2", "tab", "2", "tab.csv", str(csv)] + HELD,
                                         times=["5", "5"]))
        self.assertIn(f"{setup_run.HISTORY_CSV_FULL_PATH} 'tab.csv' does not start at the top of a disk.", text)
        self.assertEqual(sum(setup_run.HISTORY_CSV_QUESTION in p for p in self.prompts), 2)

    def test_an_absolute_path_that_cannot_be_read_is_refused_in_place(self):
        csv = self.csv_file()
        missing = csv.parent / "none.csv"
        _, text = self.run_setup(answers(curves=["2", "tab", "2", str(missing), str(csv)] + HELD,
                                         times=["5", "5"]))
        self.assertIn(f"curve 'tab': The load-curve file {str(missing)!r} cannot be read", text)
        self.assertIn("(load-curve refusal csv_unreadable)", text)


# ------------------------------------------------------------------------- P3: must-fail
class MustFailTests(_Fixture):
    def asked(self, text: str) -> int:
        return sum(text in prompt for prompt in self.prompts)

    def test_a_duration_of_0_and_one_that_is_not_a_number_are_refused_in_place(self):
        _, text = self.run_setup(answers(times=["0", "abc", "1", "4"]))
        self.assertIn("The duration of the history must be a finite number above 0, but it is 0.0.", text)
        self.assertIn("That is not a number.", text)
        self.assertEqual(self.asked(setup_run.HISTORY_DURATION_QUESTION), 3)

    def test_output_times_0_and_201_are_refused_in_place(self):
        _, text = self.run_setup(answers(times=["1", "0", "201", "4"]))
        self.assertIn("The number of output times must be a whole number of at least 1, but it is 0.", text)
        self.assertIn("The history asks for 201 output times; at most 200 are allowed.", text)
        self.assertEqual(self.asked(setup_run.HISTORY_COUNT_QUESTION), 3)

    def test_a_sine_frequency_of_0_is_refused_where_it_is_typed(self):
        wave = ["2", "wave", "5", "0.8", "0", "2", "0.25", "0.1"]
        path, text = self.run_setup(answers(curves=PULSE_NEW + wave))
        self.assertIn("The parameter 'frequency' of the sine load curve (cycles per time unit) must be "
                      "above 0, but it is 0.0.", text)
        self.assertEqual(self.asked("frequency (cycles per time unit)"), 2)
        self.assertIn('"frequency": 2.0', path.read_text(encoding="utf-8"))

    def test_a_table_that_does_not_increase_is_refused_point_by_point(self):
        curves = ["2", "tab", "1", "0, 0", "0.5, 1", "0.5, 2", "x", "-1, 0", "1, 0.25", ""] + HELD
        path, text = self.run_setup(answers(curves=curves))
        self.assertIn("The times of the load-curve table must increase strictly, but point 3 (time 0.5) "
                      "does not come after point 2 (time 0.5).", text)
        self.assertIn(setup_run.HISTORY_POINT_WORDS, text)
        self.assertIn("point 3 of the load-curve table is -1.0, but a load-curve time cannot be negative", text)
        self.assertIn('"points": [\n        [0.0, 0.0], [0.5, 1.0], [1.0, 0.25],', path.read_text(encoding="utf-8"))

    def test_a_first_point_with_a_negative_time_and_a_table_of_one_point_are_refused(self):
        curves = ["2", "tab", "1", "-1, 0", "0, 0", "", "1, 1", ""] + HELD
        _, text = self.run_setup(answers(curves=curves))
        self.assertIn("the time of point 1 of the load-curve table is -1.0", text.lower())
        self.assertIn("The load-curve table has 1 point; it needs at least 2", text)

    def test_no_load_on_a_curve_is_named_and_the_curves_are_asked_again(self):
        _, text = self.run_setup(answers(curves=HELD + HELD + PULSE_NEW + WAVE_NEW))
        self.assertIn(setup_run.HISTORY_NO_CURVE_LINE, text)
        self.assertEqual(text.count("Curve for the force on LOAD_FACE (500 N along -y)?"), 2)

    def test_a_corner_merge_across_two_curves_is_refused_after_h4_and_the_curve_asked_again(self):
        table = ["2", "tab", "1", "0, 0", "0.5, 1", "0.5000000018, 0", ""]
        step = ["2", "jump", "4", "0.5000000009", ""]
        again = ["", "", "", "0.6, 0", ""]          # shape kept; points 1, 2 kept; point 3 changed
        project = self.project()
        script = answers(curves=table + step, tail=[]) + again + WRITE
        with typed(*script) as (scripted, out):
            path = setup_run.setup_run(project)
        self.assertEqual(scripted.remaining, [])
        text = out.getvalue()
        refusal = text.split(setup_run.HISTORY_RESPONSE_QUESTION, 1)[1]
        self.assertIn("curve 'tab': The table load curve has corners or peaks at times 0.5 and "
                      "0.5000000018 that the merge joins", refusal)
        self.assertIn("(load-curve refusal corners_merge)", refusal)
        self.assertIn(setup_run.HISTORY_CHOOSE_AGAIN, refusal)
        self.assertIn(setup_run.HISTORY_CURVE_AGAIN, refusal)
        self.assertLess(refusal.index(setup_run.HISTORY_CHOOSE_AGAIN), refusal.index("SUMMARY"))
        self.assertIn("Shape of curve tab", refusal.split(setup_run.HISTORY_CHOOSE_AGAIN, 1)[1])
        self.assertIn("[0.0, 0.0], [0.5, 1.0], [0.6, 0.0],", path.read_text(encoding="utf-8"))
        # the summary keeps ten digits, so the step time does not read as 0.5
        self.assertIn("  curve jump           step: at 0.5000000009, value 1\n", text)

    def test_a_corner_merge_writes_nothing_when_the_answers_end(self):
        table = ["2", "tab", "1", "0, 0", "0.5, 1", "0.5000000018, 0", ""]
        step = ["2", "jump", "4", "0.5000000009", ""]
        message, text, project = self.refused(answers(curves=table + step, tail=[]))
        self.assertEqual(message, "Cancelled. Nothing was written.")
        self.assertIn("(load-curve refusal corners_merge)", text)
        self.assertNotIn("SUMMARY", text)
        self.assert_nothing_written(project)

    def test_slash_q_at_h3_writes_nothing(self):
        message, _, project = self.refused(answers(curves=["/q"], response=[], tail=[]),
                                           error=prompts.ChainCancelled)
        self.assert_nothing_written(project)

    def test_slash_b_at_h1_goes_back_to_the_material(self):
        path, text = self.run_setup(answers(times=["/b", "", "1", "4"]))
        first = next(i for i, p in enumerate(self.prompts) if setup_run.HISTORY_DURATION_QUESTION in p)
        # the material again (the last static question asked), the earlier answer its default
        self.assertEqual(self.prompts[first + 1], f"  > [{H_SS304}] ")
        self.assertEqual(text.count("Which material?"), 2)
        self.assertEqual(self.asked(setup_run.HISTORY_DURATION_QUESTION), 2)
        self.assertIn(b"HISTORY = ", path.read_bytes())

    def test_slash_b_inside_the_points_takes_back_the_last_point(self):
        curves = ["2", "tab", "1", "0, 0", "0.5, 9", "/b", "", "1, 0.25", ""] + HELD
        path, _ = self.run_setup(answers(curves=curves))
        self.assertIn("[0.0, 0.0], [0.5, 9.0], [1.0, 0.25],", path.read_text(encoding="utf-8"))
        self.assertIn("  Point 2 (t, f) [0.5, 9.0] > ", self.prompts)


# ------------------------------------------------------------------------- P4 and the screens
class ScreenTests(_Fixture):
    def test_no_symmetry_large_deflection_plastic_material_or_known_answer_offer(self):
        _, text = self.run_setup(answers())
        seen = text + "\n".join(self.prompts)
        for words in ("Is this run symmetric about a plane?", "allow for large deflection",
                      "Add a known-answer check", "Which known-answer check?"):
            self.assertNotIn(words, seen)
        listed = text.split("Which material?", 1)[1].split("/b back", 1)[0]
        for name in material_loader.available_materials():
            plastic = material_loader.has_plasticity(material_loader.load_material(name))
            self.assertEqual(f". {name}\n" in listed, not plastic, name)
        self.assertIn(setup_run.HISTORY_MATERIAL_NOTE[0], text)
        confirm = text.split("Write this configuration?", 1)[1].split("/b back", 1)[0]
        self.assertIn("1. Yes (default)", confirm)
        self.assertIn("2. No, cancel", confirm)
        self.assertNotIn("3.", confirm)

    def test_the_summary_lists_the_history_and_the_not_solved_line(self):
        _, text = self.run_setup(answers())
        summary = text.split("SUMMARY", 1)[1].split("Write this configuration?", 1)[0]
        for line in ("  analysis             static with a load history",
                     "  duration             1 (in the time unit of the curves)",
                     "  output times         4 asked, evenly spaced",
                     "  force LOAD_FACE      curve pulse",
                     "  pressure SIDES       curve wave",
                     "  curve pulse          half-sine pulse: start 0.25, duration 0.5, value 3",
                     "  curve wave           sine: amplitude 0.8, frequency 2, start 0.25, mean 0.1",
                     "  response place       LOAD_FACE",
                     f"  {setup_run.HISTORY_NOT_SOLVED}"):
            self.assertIn(line, summary)

    def test_the_closing_hints_name_presolve_check_and_never_fea_run(self):
        _, text = self.run_setup(answers())
        closing = text.split("Written: ", 1)[1]
        self.assertIn("      fea presolve-check proj my_run\n", closing)
        self.assertNotIn("      fea run ", closing)
        self.assertTrue(closing.rstrip().endswith(setup_run.HISTORY_NOT_SOLVED))

    def test_the_prompts_name_each_parameter_with_its_meaning(self):
        _, text = self.run_setup(answers())
        for words in (setup_run.HISTORY_FACTOR_LINE, setup_run.HISTORY_TIME_NOTE[0],
                      setup_run.HISTORY_RESPONSE_NOTE[1], "Curve for the force on LOAD_FACE (500 N along -y)?",
                      "Shape of curve pulse", "6. half-sine pulse  -  ", "1. None (default)",
                      "3. LOAD_FACE"):
            self.assertIn(words, text)
        for prompt in ("  start (the time the pulse begins) [0] > ",
                       "  duration (the length of the pulse, in time) > ",
                       "  value (the factor at the peak) [1] > ",
                       "  frequency (cycles per time unit) > ",
                       "  Name of the new curve [curve1] > "):
            self.assertIn(prompt, self.prompts)

    def test_the_end_of_the_answers_writes_nothing(self):
        message, _, project = self.refused(answers(tail=[]))
        self.assertEqual(message, "Cancelled. Nothing was written.")
        self.assert_nothing_written(project)


# ------------------------------------------------------------------------- the menu's tables
class TableTests(unittest.TestCase):
    def test_the_parameters_are_those_of_core_load_curves_in_its_order(self):
        for shape, parameters in setup_run.HISTORY_PARAMETERS.items():
            self.assertEqual(tuple(name for name, _ in parameters), load_curves._PARAMETERS[shape])
        self.assertEqual(set(setup_run.HISTORY_PARAMETERS) | {"table"}, set(load_curves.SHAPES))
        self.assertEqual({shape for _, shape, _ in setup_run.HISTORY_SHAPES}, set(load_curves.SHAPES))

    def test_the_required_parameters_are_those_the_module_gives_no_default(self):
        for shape, parameters in setup_run.HISTORY_PARAMETERS.items():
            defaults = setup_run.history_defaults(shape)
            for name, _ in parameters:
                with self.subTest(shape=shape, name=name):
                    required = name in setup_run.HISTORY_REQUIRED[shape]
                    self.assertEqual(name in defaults, not required)
                    if required:
                        probe = {n: 1.0 for n in setup_run.HISTORY_REQUIRED[shape] if n != name}
                        with self.assertRaises(load_curves.LoadCurveError) as raised:
                            load_curves.curve_from_spec({"shape": shape, **probe})
                        self.assertEqual(raised.exception.branch, "missing_parameter")

    def test_parse_point(self):
        self.assertEqual(setup_run.parse_point("0.5, 1"), [0.5, 1.0])
        self.assertEqual(setup_run.parse_point(" 2 3 "), [2.0, 3.0])
        self.assertIsNone(setup_run.parse_point("1"))
        self.assertIsNone(setup_run.parse_point("a, b"))
        self.assertIsNone(setup_run.parse_point("1, 2, 3"))

    def test_the_history_type_is_no_type_word_of_analysis_options(self):
        from solving import analysis_options
        self.assertNotIn(setup_run.HISTORY_TYPE, (analysis_options.STATIC, analysis_options.MODAL,
                                                  analysis_options.BUCKLING))
        self.assertIs(history_options.EDIT_REFUSAL, history_options.EDIT_REFUSAL)


if __name__ == "__main__":
    unittest.main()
