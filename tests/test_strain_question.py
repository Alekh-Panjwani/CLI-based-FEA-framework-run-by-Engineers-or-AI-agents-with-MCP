"""
D2 (L2.2 follow-up): the guided strain question, the menu path of O1.1 (PK-17).

One question, asked after the material and after large deflection are known, default NO:

  * Enter on it writes exactly what the guided setup wrote before D2 (no ANALYSIS block, so the .inp is
    unchanged); "yes" writes ANALYSIS "strain": True (alone, or with nlgeom);
  * it is NOT asked (and says why, loudly) for a plastic material, a symmetry plane, a pressure load, an
    offset force and GRAVITY: those combinations were not measured with the strain output;
  * stepping back across it works; Edit values keeps the key (the question defaults to yes there);
    Copy-a-run keeps the key of a file the menu wrote.

Every refusal has an allowed twin. The numbers of a strain run are those of TEST_8 / the O1.1 tests;
no solve here.

Run with:
    python -m unittest tests.test_strain_question -v
"""

import importlib.util
import io
import unittest
from contextlib import redirect_stdout
from unittest import mock

import cli
from core import run_layout
from core.materials import material_loader
from tagging import copy_run, setup_run
from tests import _project_builder as beam
from tests._scripted import typed
from tests.test_gravity_guided_setup import (
    FIXED_END, FORCE_Y, GRAVITY_MINUS_Y, GRAVITY_NO, PRESSURE, SS304)
from tests.test_setup_step_back import PRELUDE, SetupFixture
from tests.test_strain_output import analysis_of

QUESTION = "Should the results also include the strain?"
NOT_OFFERED = "The strain output is not offered for a run with"


def load(path):
    spec = importlib.util.spec_from_file_location("_t_strain_q", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def answers(load_answers=FORCE_Y, gravity=GRAVITY_NO, material=SS304, symmetry="1", nlgeom="1",
            strain=("",), write="1"):
    """A new run on the beam. `strain` is the list of answers typed from the strain question on (the
    question is absent for the combinations that are not offered: then pass ())."""
    return (PRELUDE + FIXED_END + load_answers + gravity + [material, symmetry, nlgeom]
            + list(strain) + [write])


class StrainQuestionTests(SetupFixture):
    def run_setup(self, typed_answers):
        project = self.make_project()
        with typed(*typed_answers) as (scripted, out):
            path = setup_run.setup_run(project)
        self.assertEqual(scripted.remaining, [])
        self.prompts = scripted.prompts
        return path, out.getvalue()

    # ------------------------------------------------------------------ default: no
    def test_enter_writes_the_run_exactly_as_before_the_question_existed(self):
        path, text = self.run_setup(answers(strain=("",)))
        self.assertIn(QUESTION, text)
        self.assertIn("1. No - stresses and displacements only (the standard output) (default)", text)
        module = load(path)
        self.assertFalse(hasattr(module, "ANALYSIS"))
        # the file equals what render_config writes for a run without any analysis (the pre-D2 file)
        expected = setup_run.render_config("ss304", module.CONSTRAINTS, module.LOADS, "proj", "my_run")
        self.assertEqual(path.read_text(encoding="utf-8"), expected)

    def test_an_explicit_no_equals_enter(self):
        enter, _ = self.run_setup(answers(strain=("",)))
        no, _ = self.run_setup(answers(strain=("1",)))
        self.assertEqual(no.read_bytes(), enter.read_bytes())

    # ------------------------------------------------------------------ yes
    def test_yes_writes_analysis_strain_true_alone(self):
        path, text = self.run_setup(answers(strain=("2",)))
        self.assertEqual(analysis_of(path.read_text(encoding="utf-8")), {"strain": True})
        self.assertNotIn("nlgeom", path.read_text(encoding="utf-8").split("ANALYSIS", 1)[1].split("\n", 1)[0])
        self.assertIn("strain output", text.split("SUMMARY", 1)[1])
        self.assertNotIn("kept from the run", text)
        module = load(path)
        expected = setup_run.render_config("ss304", module.CONSTRAINTS, module.LOADS, "proj", "my_run",
                                           analysis={"strain": True})
        self.assertEqual(path.read_text(encoding="utf-8"), expected)

    def test_yes_with_large_deflection_writes_both(self):
        path, _ = self.run_setup(answers(nlgeom="2", strain=("2",)))
        self.assertEqual(analysis_of(path.read_text(encoding="utf-8")),
                         {"nlgeom": True, "max_increments": 100, "strain": True})

    def test_large_deflection_without_strain_gets_no_strain_key(self):
        path, _ = self.run_setup(answers(nlgeom="2", strain=("",)))
        self.assertEqual(analysis_of(path.read_text(encoding="utf-8")),
                         {"nlgeom": True, "max_increments": 100})

    def test_a_displacement_only_run_is_asked_the_question(self):
        # role 6 (prescribed displacement), x, 0.1 mm: no load at all
        path, text = self.run_setup(answers(load_answers=["6", "1", "0.1"], strain=("2",)))
        self.assertIn(QUESTION, text)
        self.assertEqual(analysis_of(path.read_text(encoding="utf-8")), {"strain": True})

    # ------------------------------------------------------------------ not offered
    def assert_not_offered(self, typed_answers, reason):
        path, text = self.run_setup(typed_answers)
        self.assertNotIn(QUESTION, text)
        self.assertIn(NOT_OFFERED, text)
        self.assertIn(reason, text.split(NOT_OFFERED, 1)[1].split("\n", 1)[0])
        self.assertNotIn("ANALYSIS", path.read_text(encoding="utf-8"))      # no strain key was written
        return path

    def test_a_symmetry_plane_is_not_offered_the_question(self):
        self.assert_not_offered(answers(symmetry="2", strain=()), "a symmetry plane (XY)")

    def test_a_pressure_load_is_not_offered_the_question(self):
        self.assert_not_offered(answers(load_answers=PRESSURE, strain=()), "a pressure load")

    def test_an_offset_force_is_not_offered_the_question(self):
        offset = ["3", "2", "-300", "2", "1", "5"]          # through an offset of 5 mm along x
        self.assert_not_offered(answers(load_answers=offset, strain=()), "an offset (eccentric) force load")

    def test_gravity_is_not_offered_the_question(self):
        self.assert_not_offered(answers(load_answers=["5"], gravity=GRAVITY_MINUS_Y, strain=()),
                                "GRAVITY (self-weight)")

    def test_a_plastic_material_is_not_asked_and_not_given_strain(self):
        plastic = str(material_loader.available_materials().index("benchmark_plastic") + 1)
        path, text = self.run_setup(answers(material=plastic, strain=()))
        self.assertNotIn(QUESTION, text)
        # N5: the skip says why, in the same style as the other refusals
        self.assertIn(NOT_OFFERED + " a plastic material", text)
        analysis = analysis_of(path.read_text(encoding="utf-8"))
        self.assertTrue(analysis["plasticity"])
        self.assertNotIn("strain", analysis)

    def test_an_elastic_material_prints_no_plastic_reason(self):
        _, text = self.run_setup(answers(strain=("",)))
        self.assertNotIn("plastic material", text)

    def test_the_allowed_twin_of_each_refusal_is_asked(self):
        for typed_answers in (answers(), answers(symmetry="1"), answers(load_answers=FORCE_Y)):
            _, text = self.run_setup(typed_answers)
            self.assertIn(QUESTION, text)

    # ------------------------------------------------------------------ step back
    def test_stepping_back_across_the_question_keeps_the_earlier_answer_and_writes_the_same_file(self):
        straight, _ = self.run_setup(answers(strain=("2",)))
        stepped_answers = (PRELUDE + FIXED_END + FORCE_Y + GRAVITY_NO + [SS304, "1", "1",
                           "2",          # strain: yes
                           "/b",         # at the confirmation: back to the strain question
                           "/b",         # at the strain question: back to large deflection
                           "1",          # large deflection: no again
                           "",           # strain: the earlier answer (yes) is the default
                           "1"])         # write
        stepped, _ = self.run_setup(stepped_answers)
        self.assertEqual(stepped.read_bytes(), straight.read_bytes())
        self.assertIn("  > [2] ", self.prompts)            # the strain question showed the earlier yes

    def test_slash_b_at_the_question_goes_to_large_deflection_and_slash_q_cancels_cleanly(self):
        project = self.make_project()
        with typed(*(PRELUDE + FIXED_END + FORCE_Y + GRAVITY_NO + [SS304, "1", "1", "/q"])):
            with self.assertRaises(Exception) as raised:
                setup_run.setup_run(project)
        self.assertIn("Cancel", type(raised.exception).__name__ + str(raised.exception))
        self.assert_nothing_written(project)


class EditAndCopyOfAMenuWrittenFileTests(SetupFixture):
    """The file is written by the guided menu (not by the headless path), then edited and copied."""

    def written(self, strain="2", nlgeom="1", load_answers=FORCE_Y):
        project = self.make_project()
        with typed(*answers(load_answers=load_answers, nlgeom=nlgeom, strain=(strain,))):
            path = setup_run.setup_run(project)
        return project, path

    def edit(self, project, typed_answers):
        with typed(*typed_answers) as (scripted, out):
            setup_run.setup_run(project, "my_run", edit=True)
        return scripted, out.getvalue()

    # FIXED_END role, LOAD_FACE role, axis, force, through, gravity, material, symmetry, large deflection,
    # strain, "Overwrite it?" (2 = yes), write.
    ENTER_ALL = [""] * 10 + ["2", ""]

    def test_edit_values_with_enter_everywhere_keeps_the_strain_key_byte_identical(self):
        project, path = self.written("2")
        before = path.read_bytes()
        scripted, text = self.edit(project, self.ENTER_ALL)
        self.assertEqual(scripted.remaining, [])
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(analysis_of(path.read_text(encoding="utf-8")), {"strain": True})
        self.assertIn(QUESTION, text)

    def test_edit_values_default_of_the_question_is_yes_when_the_run_has_the_key(self):
        project, _ = self.written("2")
        scripted, _ = self.edit(project, self.ENTER_ALL)
        self.assertEqual(scripted.prompts[9], "  > [2] ")          # the strain question: default yes

    def test_edit_values_on_a_plain_run_shows_default_no(self):
        project, _ = self.written("")
        scripted, _ = self.edit(project, self.ENTER_ALL)
        self.assertEqual(scripted.prompts[9], "  > [1] ")

    def test_edit_values_on_a_plain_run_defaults_to_no_and_adds_no_key(self):
        project, path = self.written("")
        before = path.read_bytes()
        self.edit(project, self.ENTER_ALL)
        self.assertEqual(path.read_bytes(), before)
        self.assertNotIn("ANALYSIS", path.read_text(encoding="utf-8"))

    def test_edit_values_answering_no_removes_the_key_and_yes_adds_it(self):
        project, path = self.written("2")
        self.edit(project, [""] * 9 + ["1", "2", ""])          # strain: no
        self.assertNotIn("ANALYSIS", path.read_text(encoding="utf-8"))
        self.edit(project, [""] * 9 + ["2", "2", ""])          # strain: yes again
        self.assertEqual(analysis_of(path.read_text(encoding="utf-8")), {"strain": True})

    def test_an_edit_that_turns_large_deflection_on_keeps_the_key(self):
        project, path = self.written("2")
        self.edit(project, [""] * 8 + ["2", "", "2", ""])      # large deflection yes, strain Enter (kept)
        self.assertEqual(analysis_of(path.read_text(encoding="utf-8")),
                         {"nlgeom": True, "max_increments": 100, "strain": True})

    def test_a_run_with_the_key_and_an_offset_load_keeps_it_with_a_warning(self):
        project = self.make_project()
        run_dir = run_layout.run_root(project, "my_run")
        run_dir.mkdir(parents=True)
        beam.install_tags(run_dir)
        text = setup_run.render_config(
            "ss304", [{"target": "FIXED_END", "dof": [1, 2, 3]}],
            [{"target": "LOAD_FACE", "type": "force", "vector": [0, -300.0, 0], "offset": [5.0, 0, 0]}],
            "proj", "my_run", analysis={"strain": True})
        config = run_layout.config_file(run_dir)
        config.write_text(text, encoding="utf-8")
        before = config.read_bytes()
        out = io.StringIO()

        def enter_everywhere(prompt):                  # Enter on everything; "2" at "Overwrite it?"
            return "2" if "Overwrite it?" in out.getvalue().rsplit("\n\n", 1)[-1] else ""

        with mock.patch.object(setup_run, "_input", enter_everywhere), redirect_stdout(out):
            setup_run.setup_run(project, "my_run", edit=True)
        self.assertIn("WARNING: this run's strain output is kept", out.getvalue())
        self.assertNotIn(QUESTION, out.getvalue())
        self.assertEqual(config.read_bytes(), before)


class CopyRunOfAMenuWrittenFileTests(SetupFixture):
    def make(self):
        project = self.make_project()
        with typed(*answers(strain=("2",))):
            path = setup_run.setup_run(project)
        self.project, self.path = project, path
        self.text = path.read_text(encoding="utf-8")
        return project

    def test_snapshot_of_the_menu_file_carries_the_key_and_the_summary_says_so(self):
        self.make()
        snapshot = copy_run.read_snapshot_from_text(self.text)
        self.assertEqual(snapshot.analysis, {"strain": True})
        self.assertIn("Strain output: ON", "\n".join(copy_run.summarize(snapshot)))

    def test_a_copy_without_edits_keeps_the_key_byte_for_byte_apart_from_the_run_name(self):
        project = self.make()
        projects = project.parent
        for patcher in (mock.patch.object(cli, "PROJECTS_DIR", projects),
                        mock.patch.object(cli, "mesh_menu_run", lambda *a, **k: None)):
            patcher.start()
            self.addCleanup(patcher.stop)
        with typed("1", "my_copy", "5", "1"):          # run 1 of the sorted list is my_run
            cli.copy_run_menu(project.name)
        new = run_layout.config_file(run_layout.run_root(project, "my_copy")).read_text(encoding="utf-8")
        self.assertEqual(analysis_of(new), {"strain": True})
        self.assertEqual(new.replace("my_copy", "my_run"), self.text)


if __name__ == "__main__":
    unittest.main()
