"""
L1.2 Session B, chunk B2a: the guided setup and the guided Edit know about gravity.

tagging.setup_run.setup_run is driven for real (the real chain, the real prompts, the real
config_patch), with scripted answers in place of the keyboard. This file REPLACES the Session A
tests of the temporary stop T-d ("runs with GRAVITY cannot be edited through guided setup yet"),
on purpose: the stop is gone, a run with GRAVITY is edited like any other.

What is pinned
  * the new run-level question, its place (after the entity questions, BEFORE the "no loads"
    check, the material and the large-deflection question), direction with no default for a new
    run, g validated through parse_gravity, "/b" across it;
  * a gravity-only run is a run (has_any_load), and a run with neither is still refused;
  * require_density in the guided path after BOTH answers (also after "/b"): absent density
    refused, 7850 (kg/m^3) refused, 7.85e-9 accepted;
  * gravity + large deflection, gravity + plasticity, gravity + pressure refused in the guided
    path (each with its no-gravity twin accepted);
  * Edit: the default comes from the file, a hand-written direction is kept, an all-defaults
    edit is byte-identical, add / change / remove round trips, and BN-6: an edit that removes
    gravity from a run carrying a gravity validator is REFUSED, one that changes it gets a visible
    WARNING (and is written).

Not driven here (owner visual check): the reference window beside the questions (a terminal),
the look of the direction menu.

Run with:
    python -m unittest tests.test_gravity_guided_setup -v
"""

import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from core import run_layout
from core.logging_setup import PipelineError
from core.materials import material_loader
from tagging import setup_run
from tests import _project_builder as builder
from tests._scripted import typed
from tests.fixtures import specs
from tests.test_setup_step_back import PRELUDE, SetupFixture

FIXED = specs.BEAM_FIXED
LOAD = specs.BEAM_LOAD
G_DOWN = {"direction": [0, -1, 0], "g": 9810.0}

# New-run answers, after PRELUDE (run name, replicate the tags): FIXED_END fixed; LOAD_FACE ...
FIXED_END = ["1"]
FORCE_Y = ["3", "2", "-300", "1"]        # force, along y, -300 N, through the centroid
NO_LOAD = ["5"]                          # "Nothing - only used for measuring results"
PRESSURE = ["4", ""]                     # pressure, default 0.1 MPa
GRAVITY_NO = ["1"]
GRAVITY_MINUS_Y = ["2", "4", ""]         # yes, -y (4th), g default
TAIL = ["1", "1", "1"]                   # symmetry none, large deflection no, write (a gravity run is not asked the strain question, D2)
TAIL_NO_GRAVITY = TAIL + ["1"]            # a run WITHOUT gravity is: strain no (D2) comes before the write
SS304 = "6"                              # position in the real library


def _load(path):
    spec = importlib.util.spec_from_file_location("_t_guided_gravity", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def new_run_answers(load, gravity, material=SS304, tail=TAIL):
    return PRELUDE + FIXED_END + load + gravity + [material] + tail


class NewRunTests(SetupFixture):
    prompts: list = []

    def run_setup(self, answers):
        project = self.make_project()
        with typed(*answers) as (scripted, out):
            path = setup_run.setup_run(project)
        self.prompts = scripted.prompts
        self.assertEqual(scripted.remaining, [])
        return path, out.getvalue()

    def refused(self, answers, project=None):
        project = project or self.make_project()
        with typed(*answers) as (_, out), self.assertRaises(PipelineError) as raised:
            setup_run.setup_run(project)
        return str(raised.exception), out.getvalue(), project

    # ------------------------------------------------------------- the question
    def test_gravity_only_run_is_written_with_the_gravity_block(self):
        path, text = self.run_setup(new_run_answers(NO_LOAD, GRAVITY_MINUS_Y))
        module = _load(path)
        self.assertEqual(module.GRAVITY, {"direction": [0, -1, 0], "g": 9810.0})
        self.assertEqual(module.LOADS, [])
        self.assertEqual(path.read_text(encoding="utf-8").count("GRAVITY = "), 1)
        self.assertIn("gravity", text.split("SUMMARY", 1)[1])
        self.assertIn("direction (0, -1, 0), g = 9810 mm/s^2", text)

    def test_the_question_comes_after_the_tags_and_before_check_material_and_nlgeom(self):
        _, text = self.run_setup(new_run_answers(NO_LOAD, GRAVITY_MINUS_Y))
        ask = text.index("Include the part's own weight (gravity)?")
        self.assertGreater(ask, text.index("What is LOAD_FACE for?"))
        self.assertLess(ask, text.index("Which material?"))
        self.assertLess(ask, text.index("Is this run symmetric about a plane?"))
        self.assertLess(ask, text.index("allow for large deflection"))
        self.assertEqual(text.count("Include the part's own weight (gravity)?"), 1)

    def test_no_gravity_twin_writes_exactly_what_it_wrote_before(self):
        path, _ = self.run_setup(new_run_answers(FORCE_Y, GRAVITY_NO, tail=TAIL_NO_GRAVITY))
        self.assertNotIn("GRAVITY", path.read_text(encoding="utf-8"))
        self.assertIsNone(getattr(_load(path), "GRAVITY", None))

    def test_gravity_with_a_force_load_keeps_both(self):
        path, _ = self.run_setup(new_run_answers(FORCE_Y, GRAVITY_MINUS_Y))
        module = _load(path)
        self.assertEqual(module.GRAVITY, G_DOWN)
        self.assertEqual(module.LOADS[0]["vector"], [0.0, -300.0, 0.0])

    def test_each_of_the_six_directions(self):
        wanted = {"+x": [1, 0, 0], "-x": [-1, 0, 0], "+y": [0, 1, 0],
                  "-y": [0, -1, 0], "+z": [0, 0, 1], "-z": [0, 0, -1]}
        for number, (name, vector) in enumerate(wanted.items(), start=1):
            for typed_answer in (str(number), name):          # the number and the label
                with self.subTest(direction=name, typed=typed_answer):
                    path, _ = self.run_setup(new_run_answers(NO_LOAD, ["2", typed_answer, ""]))
                    self.assertEqual(_load(path).GRAVITY["direction"], vector)

    def test_a_new_run_has_no_default_direction(self):
        # Enter on the direction question is refused and the question is asked again.
        path, text = self.run_setup(new_run_answers(NO_LOAD, ["2", "", "6", ""]))
        self.assertEqual(_load(path).GRAVITY["direction"], [0, 0, -1])
        self.assertIn("there is no default", text)
        direction_block = text.split("Which direction does gravity act in?", 1)[1].split("Which material?", 1)[0]
        self.assertNotIn("(default)", direction_block)

    def test_g_default_is_9810_and_another_value_is_kept(self):
        path, _ = self.run_setup(new_run_answers(NO_LOAD, ["2", "6", "1635"]))
        self.assertEqual(_load(path).GRAVITY["g"], 1635.0)
        path, text = self.run_setup(new_run_answers(NO_LOAD, ["2", "6", ""]))
        self.assertEqual(_load(path).GRAVITY["g"], 9810.0)
        g_prompts = [p for p in self.prompts if "Gravity g in mm/s^2" in p]
        self.assertEqual(len(g_prompts), 1)
        self.assertIn("standard gravity is 9810, NOT 9.81", g_prompts[0])
        self.assertIn("[9810]", g_prompts[0])

    def test_a_bad_g_is_refused_and_asked_again(self):
        # zero and negative by the number prompt, nan and inf by parse_gravity
        path, text = self.run_setup(new_run_answers(NO_LOAD, ["2", "6", "0", "-5", "nan", "inf", "9000"]))
        self.assertEqual(_load(path).GRAVITY["g"], 9000.0)
        self.assertIn("Must be greater than zero", text)
        self.assertEqual(text.count("GRAVITY 'g' must be a finite number greater than zero"), 2)

    # ----------------------------------------------------------- the loads check
    def test_a_gravity_only_run_is_not_refused_as_having_no_loads(self):
        path, _ = self.run_setup(new_run_answers(NO_LOAD, GRAVITY_MINUS_Y))
        self.assertTrue(path.is_file())

    def test_no_loads_and_no_gravity_is_still_refused(self):
        message, _, project = self.refused(new_run_answers(NO_LOAD, GRAVITY_NO))
        self.assertIn("No loads were set", message)
        self.assertIn("defines no loads and no prescribed displacement", message)
        self.assert_nothing_written(project)

    def test_gravity_does_not_excuse_missing_constraints(self):
        answers = PRELUDE + ["5"] + NO_LOAD + GRAVITY_MINUS_Y + [SS304] + TAIL
        message, _, project = self.refused(answers)
        self.assertIn("No constraints were set", message)
        self.assert_nothing_written(project)

    # --------------------------------------------------------------------- back
    def test_back_across_the_new_step_gives_the_same_file(self):
        straight, _ = self.run_setup(new_run_answers(FORCE_Y, GRAVITY_MINUS_Y))
        # a precise detour: answer gravity, step back from the material question to the g question,
        # then to the direction, correct it, go on.
        stepped_answers = PRELUDE + FIXED_END + FORCE_Y + [
            "2", "3", "",              # gravity yes, +y (wrong), g
            "/b",                      # at the material question -> back to the g question
            "/b",                      # -> back to the direction question
            "4", "",                   # -y, g default
            SS304] + TAIL
        stepped, text = self.run_setup(stepped_answers)
        self.assertEqual(stepped.read_bytes(), straight.read_bytes())

    def test_back_from_the_gravity_question_enters_the_last_entity_question(self):
        straight, _ = self.run_setup(new_run_answers(FORCE_Y, GRAVITY_MINUS_Y))
        answers = PRELUDE + FIXED_END + FORCE_Y + [
            "/b",                      # at the gravity question -> LOAD_FACE "through" question
            "",                        # Enter keeps the earlier answer
            "2", "4", "",              # gravity again
            SS304] + TAIL
        stepped, _ = self.run_setup(answers)
        self.assertEqual(stepped.read_bytes(), straight.read_bytes())

    def test_the_earlier_gravity_answers_are_the_defaults_after_stepping_back(self):
        answers = PRELUDE + FIXED_END + FORCE_Y + [
            "2", "5", "1234",          # yes, +z, g 1234
            "/b", "/b", "/b",          # material -> g -> direction -> the yes/no question
            "", "", "",                # Enter on all three: the earlier answers
            SS304] + TAIL
        path, text = self.run_setup(answers)
        self.assertEqual(_load(path).GRAVITY, {"direction": [0, 0, 1], "g": 1234.0})
        self.assertIn("[1234]", "".join(self.prompts))


class RefusalTests(SetupFixture):
    """require_density in the guided path, after BOTH the gravity answer and the material;
    large deflection, plasticity and pressure refused with gravity. Every refusal has its twin."""

    def setUp(self):
        self._lib = tempfile.TemporaryDirectory()
        self.addCleanup(self._lib.cleanup)
        base = json.loads((material_loader.LIBRARY_DIR / "ss304.json").read_text(encoding="utf-8"))
        for stem, density in (("steel_good", 7.85e-9), ("steel_kg", 7850), ("steel_nodens", None)):
            data = dict(base, name=stem)
            data.pop("density")
            if density is not None:
                data["density"] = density
            (Path(self._lib.name) / f"{stem}.json").write_text(json.dumps(data), encoding="utf-8")
        patcher = mock.patch.object(material_loader, "LIBRARY_DIR", Path(self._lib.name))
        patcher.start()
        self.addCleanup(patcher.stop)
        # the library is now [steel_good, steel_kg, steel_nodens]: 1, 2, 3

    GOOD, KG, NODENS = "1", "2", "3"

    def attempt(self, answers):
        project = self.make_project()
        with typed(*answers) as (scripted, out):
            try:
                path = setup_run.setup_run(project)
                error = None
            except PipelineError as exc:
                path, error = None, str(exc)
        return path, error, out.getvalue(), project

    def test_a_material_without_density_is_refused_with_gravity_and_nothing_written(self):
        _, error, text, project = self.attempt(new_run_answers(NO_LOAD, GRAVITY_MINUS_Y, self.NODENS))
        self.assertIn("has no density", error)
        self.assertIn("Nothing was written", error)
        self.assert_nothing_written(project)
        self.assertLess(text.index("Include the part's own weight"), text.index("Which material?"))

    def test_the_same_material_without_gravity_is_fine(self):
        path, error, _, _ = self.attempt(new_run_answers(FORCE_Y, GRAVITY_NO, self.NODENS, TAIL_NO_GRAVITY))
        self.assertIsNone(error)
        self.assertEqual(_load(path).MATERIAL, "steel_nodens")

    def test_a_density_in_kg_per_m3_is_refused_with_gravity(self):
        _, error, _, project = self.attempt(new_run_answers(NO_LOAD, GRAVITY_MINUS_Y, self.KG))
        self.assertIn("7850", error)
        self.assertIn("kg/m^3", error)
        self.assert_nothing_written(project)

    def test_a_good_density_is_accepted_with_gravity(self):
        path, error, _, _ = self.attempt(new_run_answers(NO_LOAD, GRAVITY_MINUS_Y, self.GOOD))
        self.assertIsNone(error)
        self.assertEqual(_load(path).GRAVITY, G_DOWN)

    def test_the_density_check_also_fires_after_stepping_back(self):
        # gravity no, an undense material, then back to the gravity question and "yes": the check
        # that fires on the way forward again is the one that refuses.
        answers = PRELUDE + FIXED_END + FORCE_Y + GRAVITY_NO + [self.NODENS, "/b",   # symmetry -> material
                                                                "/b",                  # -> gravity
                                                                "2", "4", "",          # now yes
                                                                ""]                    # material: Enter keeps it
        _, error, _, project = self.attempt(answers)
        self.assertIn("has no density", error)
        self.assert_nothing_written(project)

    def test_changing_the_material_after_going_back_cures_the_refusal_path(self):
        answers = PRELUDE + FIXED_END + FORCE_Y + GRAVITY_MINUS_Y + [self.GOOD] + TAIL
        path, error, _, _ = self.attempt(answers)
        self.assertIsNone(error)

    def test_gravity_with_large_deflection_is_refused_in_the_guided_path(self):
        # the non-plastic branch tells the person why and asks again; "no" then goes on
        tail = ["1", "2", "1", "1"]            # symmetry none, large deflection YES (refused), then no, write
        path, error, text, _ = self.attempt(new_run_answers(NO_LOAD, GRAVITY_MINUS_Y, self.GOOD, tail))
        self.assertIsNone(error)
        self.assertIn("GRAVITY is not supported together with large deflection (nlgeom)", text)
        self.assertNotIn("ANALYSIS", path.read_text(encoding="utf-8"))
        self.assertEqual(_load(path).GRAVITY, G_DOWN)

    def test_the_same_large_deflection_without_gravity_is_accepted(self):
        tail = ["1", "2", "1", "1"]      # symmetry none, large deflection yes, strain no (D2), write
        path, error, text, _ = self.attempt(new_run_answers(FORCE_Y, GRAVITY_NO, self.GOOD, tail))
        self.assertIsNone(error)
        self.assertNotIn("not supported together", text)
        self.assertEqual(_load(path).ANALYSIS["nlgeom"], True)

    def test_gravity_with_a_pressure_load_is_refused_in_the_guided_path(self):
        _, error, _, project = self.attempt(new_run_answers(PRESSURE, GRAVITY_MINUS_Y, self.GOOD))
        self.assertIn("GRAVITY together with a pressure load is not supported", error)
        self.assert_nothing_written(project)

    def test_the_same_pressure_without_gravity_is_accepted(self):
        path, error, _, _ = self.attempt(new_run_answers(PRESSURE, GRAVITY_NO, self.GOOD))
        self.assertIsNone(error)
        self.assertEqual(_load(path).LOADS[0]["type"], "pressure")


class PlasticityTests(SetupFixture):
    """Gravity with a plasticity material, on the real library (benchmark_plastic has a density)."""

    def attempt(self, gravity):
        plastic = str(material_loader.available_materials().index("benchmark_plastic") + 1)
        project = self.make_project()
        answers = new_run_answers(NO_LOAD if gravity != GRAVITY_NO else FORCE_Y, gravity,
                                  plastic, ["1", "1", "1"])
        with typed(*answers):
            try:
                return setup_run.setup_run(project), None, project
            except PipelineError as exc:
                return None, str(exc), project

    def test_gravity_with_a_plasticity_material_is_refused_in_the_guided_path(self):
        _, error, project = self.attempt(GRAVITY_MINUS_Y)
        self.assertIn("GRAVITY is not supported together with plasticity", error)
        self.assertIn("Nothing was written", error)
        self.assert_nothing_written(project)

    def test_the_same_plasticity_material_without_gravity_is_accepted(self):
        path, error, _ = self.attempt(GRAVITY_NO)
        self.assertIsNone(error)
        self.assertTrue(_load(path).ANALYSIS["plasticity"])


# --------------------------------------------------------------------------- Edit
def render(**kw):
    loads = kw.pop("loads", LOAD)
    material = kw.pop("material", "ss304")
    return setup_run.render_config(material, FIXED, loads, "proj", "r1", **kw)


class EditTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project = Path(self._tmp.name) / "proj"
        self.run_dir = run_layout.run_root(self.project, "r1")
        self.run_dir.mkdir(parents=True)
        builder.install_tags(self.run_dir)
        self.config = run_layout.config_file(self.run_dir)

    def write(self, text):
        self.config.write_bytes(text.encode("utf-8"))
        return text

    def edit(self, answers=None):
        """The real guided edit. Every answer is Enter except where the current question contains
        a key of `answers` (a string, or a list used up one answer per asking)."""
        answers = {k: ([v] if isinstance(v, str) else list(v)) for k, v in (answers or {}).items()}
        out = io.StringIO()

        def fake_input(prompt):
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
        return self.config.read_text(encoding="utf-8")

    # ------------------------------------------------------------- the stop is gone
    def test_a_run_with_gravity_is_edited_not_stopped(self):
        original = self.write(render(gravity=G_DOWN))
        asked = []
        with mock.patch.object(setup_run, "_input", lambda p: asked.append(p) or ""), \
                redirect_stdout(io.StringIO()), self.assertRaises(PipelineError) as raised:
            setup_run.setup_run(self.project, "r1", edit=True)      # Enter everywhere: "No, cancel"
        self.assertNotIn("TEMPORARY", str(raised.exception))
        self.assertIn("Cancelled", str(raised.exception))
        self.assertGreater(len(asked), 5)
        self.assertEqual(self.read(), original)

    def test_enter_on_every_question_leaves_a_gravity_run_byte_identical(self):
        for text in (render(gravity=G_DOWN), render(loads=[], gravity=G_DOWN),
                     render(gravity={"direction": [0, 0, 1], "g": 1635.0}),
                     render(symmetry_plane="XY", gravity=G_DOWN)):
            with self.subTest(text=text[-120:]):
                self.write(text)
                self.edit()
                self.assertEqual(self.read(), text)

    def test_a_hand_written_block_without_g_stays_byte_identical(self):
        text = self.write(render(gravity=G_DOWN).replace(
            'GRAVITY = {"direction": [0, -1, 0], "g": 9810}', 'GRAVITY = {"direction": [0, -1, 0]}'))
        self.assertIn('{"direction": [0, -1, 0]}', text)
        out = self.edit()
        self.assertEqual(self.read(), text)
        self.assertNotIn("Internal error", out)

    def test_a_hand_written_oblique_direction_is_kept_by_enter(self):
        text = self.write(render(gravity={"direction": [0.3, -0.9, 0.1], "g": 9810.0}))
        out = self.edit()
        self.assertIn("Keep the direction already in the file (0.3, -0.9, 0.1)", out)
        self.assertEqual(self.read(), text)

    def test_the_defaults_come_from_the_file(self):
        self.write(render(gravity={"direction": [0, 0, 1], "g": 1635.0}))
        out = self.edit()
        self.assertIn("2. Yes - the part's own weight acts on it (default)", out)
        self.assertIn("5. +z  (the part is pulled toward +z) (default)", out)
        self.write(render())
        out = self.edit()
        self.assertIn("1. No (default)", out)

    def test_the_prompt_default_for_g_is_the_files_g(self):
        self.write(render(gravity={"direction": [0, 0, 1], "g": 1635.0}))
        seen = []
        out = io.StringIO()

        def fake_input(prompt):
            seen.append(prompt)
            return "2" if "Overwrite it?" in out.getvalue().rsplit("\n\n", 1)[-1] else ""
        with mock.patch.object(setup_run, "_input", fake_input), redirect_stdout(out):
            setup_run.setup_run(self.project, "r1", edit=True)
        self.assertTrue(any("Gravity g in mm/s^2" in p and "[1635]" in p for p in seen), seen)

    # ------------------------------------------------------------ round trips
    def test_adding_gravity_to_a_plain_run_and_removing_it_again(self):
        original = self.write(render())
        out = self.edit({"Include the part's own weight": "2", "Which direction does gravity": "4"})
        self.assertEqual(self.read(), render(gravity=G_DOWN))
        self.assertIn("gravity               none -> direction (0, -1, 0), g = 9810 mm/s^2", out)
        self.edit({"Include the part's own weight": "1"})
        self.assertEqual(self.read(), original)

    def test_changing_the_direction_and_g_replaces_only_the_assignment(self):
        original = self.write(render(gravity=G_DOWN))
        out = self.edit({"Which direction does gravity": "6", "Gravity g in mm/s^2": "9000"})
        self.assertEqual(self.read(), render(gravity={"direction": [0, 0, -1], "g": 9000.0}))
        self.assertIn("gravity               direction (0, -1, 0), g = 9810 mm/s^2 -> "
                      "direction (0, 0, -1), g = 9000 mm/s^2", out)
        changed = [l for l in self.read().splitlines() if l not in original.splitlines()]
        self.assertEqual(len(changed), 1)

    def test_oblique_to_an_axis_and_the_keep_choice(self):
        oblique = {"direction": [0.3, -0.9, 0.1], "g": 9810.0}
        self.write(render(gravity=oblique))
        self.edit({"Which direction does gravity": "7"})                  # 7 = keep
        self.assertEqual(_load(self.config).GRAVITY["direction"], [0.3, -0.9, 0.1])
        self.edit({"Which direction does gravity": "4"})
        self.assertEqual(self.read(), render(gravity=G_DOWN))

    def test_gravity_edit_with_a_symmetry_plane_declared_in_the_same_edit(self):
        self.write(render())
        self.edit({"Include the part's own weight": "2", "Which direction does gravity": "4",
                   "symmetric about a plane": "2"})
        self.assertEqual(self.read(), render(symmetry_plane="XY", gravity=G_DOWN))

    def test_removing_gravity_from_a_gravity_only_run_is_refused_untouched(self):
        original = self.write(render(loads=[], gravity=G_DOWN))
        with self.assertRaises(PipelineError) as raised:
            self.edit({"Include the part's own weight": "1"})
        self.assertIn("No loads were set", str(raised.exception))
        self.assertIn("defines no loads and no prescribed displacement", str(raised.exception))
        self.assertEqual(self.read(), original)

    def test_an_existing_malformed_gravity_is_refused_before_any_question(self):
        original = self.write(render(gravity=G_DOWN).replace('"direction": [0, -1, 0]', '"direction": [0, 0, 0]'))
        asked = []
        with mock.patch.object(setup_run, "_input", lambda p: asked.append(p) or ""), \
                redirect_stdout(io.StringIO()), self.assertRaises(PipelineError) as raised:
            setup_run.setup_run(self.project, "r1", edit=True)
        self.assertIn("GRAVITY in", str(raised.exception))
        self.assertIn("Nothing was written", str(raised.exception))
        self.assertEqual(asked, [])
        self.assertEqual(self.read(), original)

    def test_gravity_with_a_pressure_load_is_refused_in_the_edit(self):
        original = self.write(render(loads=[{"target": "LOAD_FACE", "type": "pressure", "magnitude": 0.1}]))
        with self.assertRaises(PipelineError) as raised:
            self.edit({"Include the part's own weight": "2", "Which direction does gravity": "4"})
        self.assertIn("pressure load", str(raised.exception))
        self.assertEqual(self.read(), original)

    def test_gravity_with_large_deflection_is_refused_in_the_edit(self):
        # the non-plastic branch re-asks; answering "yes" and then "no" ends without ANALYSIS
        self.write(render(gravity=G_DOWN))
        out = self.edit({"large deflection": ["2", "1"]})
        self.assertIn("GRAVITY is not supported together with large deflection", out)
        self.assertEqual(self.read(), render(gravity=G_DOWN))

    # ---------------------------------------------------- BN-6: gravity validator
    VALIDATION = '\nVALIDATION = {"case": "hanging_bar_self_weight"}\n'

    def gravity_validator_run(self, gravity=None, extra=""):
        return self.write(render(loads=[], gravity=gravity or G_DOWN) + self.VALIDATION + extra)

    def test_removing_gravity_from_a_run_with_a_gravity_validator_is_refused(self):
        original = self.gravity_validator_run()
        # a force load too, so that "no loads" is not what stops it: the validator is
        with self.assertRaises(PipelineError) as raised:
            self.edit({"Include the part's own weight": "1", "What is LOAD_FACE for?": "3",
                       "Along which": "2", "Total force": "-5"})
        message = str(raised.exception)
        self.assertIn("hanging_bar_self_weight", message)
        self.assertIn("needs a GRAVITY block", message)
        self.assertIn("Nothing was written", message)
        self.assertEqual(self.read(), original)

    def test_changing_gravity_on_a_run_with_a_gravity_validator_warns_and_writes(self):
        self.gravity_validator_run()
        out = self.edit({"Which direction does gravity": "6"})
        self.assertIn("WARNING: this run carries a self-weight VALIDATION case", out)
        self.assertEqual(_load(self.config).GRAVITY["direction"], [0, 0, -1])
        self.assertIn('VALIDATION = {"case": "hanging_bar_self_weight"}', self.read())

    def test_an_unchanged_gravity_on_such_a_run_gives_no_warning_and_no_change(self):
        original = self.gravity_validator_run()
        out = self.edit()
        self.assertNotIn("self-weight VALIDATION case", out)
        self.assertEqual(self.read(), original)

    def test_adding_a_load_to_a_run_with_a_gravity_validator_is_refused(self):
        original = self.gravity_validator_run()
        with self.assertRaises(PipelineError) as raised:
            self.edit({"What is LOAD_FACE for?": "3", "Along which": "2", "Total force": "-5"})
        self.assertIn("LOADS must be empty", str(raised.exception))
        self.assertEqual(self.read(), original)

    def test_adding_gravity_to_a_run_whose_validator_is_not_a_gravity_case_is_refused(self):
        original = self.write(render() + '\nVALIDATION = {"case": "cantilever_tip_deflection", '
                                         '"target": "LOAD_FACE", "direction": 1, "force": -500.0}\n')
        with self.assertRaises(PipelineError) as raised:
            self.edit({"Include the part's own weight": "2", "Which direction does gravity": "4"})
        self.assertIn("cannot be used on a run with GRAVITY", str(raised.exception))
        self.assertEqual(self.read(), original)

    def test_the_twin_without_gravity_edits_its_validator_run_as_before(self):
        original = self.write(render() + '\nVALIDATION = {"case": "cantilever_tip_deflection", '
                                         '"target": "LOAD_FACE", "direction": 1, "force": -500.0}\n')
        out = self.edit()
        self.assertNotIn("self-weight VALIDATION", out)
        self.assertEqual(self.read(), original)


if __name__ == "__main__":
    unittest.main()
