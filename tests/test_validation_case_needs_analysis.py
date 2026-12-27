"""
Tests for the headless "this validation case needs <ANALYSIS setting>" check.

One shared rule and text (solving.analysis_options.case_analysis_problem) is used by the pre-solve check
VALIDATION_CASE_NEEDS_ANALYSIS (solving/presolve_checks.py, so run.py and `fea presolve-check`) and by
tagging.setup_config.validate_config (headless setup and the guided menu). Four cases: cantilever_large_deflection
(nlgeom), bar_bilinear_plastic (plasticity), bar_plastic_finite_strain (plasticity and nlgeom),
cantilever_plastic_increment (plasticity). Nothing is meshed or solved here.

Run with:
    python -m unittest tests.test_validation_case_needs_analysis -v
"""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from core import run_layout
from solving import presolve_checks as pc
from solving.analysis_options import AnalysisOptions, case_analysis_problem
from tagging import setup_config
from tests import _project_builder as beam

REPO = Path(__file__).resolve().parent.parent
NEW_ID = "VALIDATION_CASE_NEEDS_ANALYSIS"
PLAIN = {"target": "FIXED_END", "dof": [1, 2, 3]}
FORCE = {"target": "LOAD_FACE", "type": "force", "vector": [0.0, -500.0, 0.0]}

# case -> (settings it needs, an ANALYSIS dict that satisfies it)
NEEDS = {
    "cantilever_large_deflection": (("nlgeom",), {"nlgeom": True}),
    "bar_bilinear_plastic": (("plasticity",), {"plasticity": True}),
    "bar_plastic_finite_strain": (("plasticity", "nlgeom"), {"plasticity": True, "nlgeom": True}),
    "cantilever_plastic_increment": (("plasticity",), {"plasticity": True}),
}


# A complete block for each case. cantilever_plastic_increment now also needs its own keys
# (VALIDATION_BLOCK_INVALID, chunk 2 of the night session), so these tests, which are about the ANALYSIS
# rule alone, give it a valid block instead of {"case": case}; every other case keeps {"case": case}.
PLASTIC_INCREMENT_BLOCK = {"role": "control", "target": "LOAD_FACE", "length": 400.0, "width": 20.0,
                           "height": 20.0, "station": 20.0, "slab_half_width": 3.5}


def block(case):
    return {"case": case, **(PLASTIC_INCREMENT_BLOCK if case == "cantilever_plastic_increment" else {})}


def material_for(analysis):
    return "benchmark_plastic" if analysis and analysis.get("plasticity") else "ss304"


def presolve(case, analysis, **extra):
    """check_presolve ids for a config with this case and ANALYSIS (None = absent)."""
    material = extra.pop("material_name", None) or material_for(analysis)
    return pc.check_presolve(constraints=[PLAIN], loads=[FORCE], validation_spec=block(case),
                             material_name=material, analysis_spec=analysis, **extra)


def headless(case, analysis="absent", **changes):
    config = {"material": changes.pop("material", None) or material_for(
                  None if analysis == "absent" else analysis),
              "constraints": [PLAIN], "loads": [FORCE], "validation": block(case)}
    if analysis != "absent":
        config["analysis"] = analysis
    config.update(changes)
    return config


class SharedRuleTests(unittest.TestCase):
    def test_each_case_names_itself_and_its_settings_in_both_forms(self):
        for case, (needs, _ok) in NEEDS.items():
            with self.subTest(case):
                text = case_analysis_problem(case, AnalysisOptions())
                self.assertIn(f"Validation case '{case}' is only meaningful with", text)
                python_form = "{" + ", ".join(f'"{k}": True' for k in needs) + "}"
                json_form = "{" + ", ".join(f'"{k}": true' for k in needs) + "}"
                self.assertIn(f"ANALYSIS = {python_form}", text)
                self.assertIn(f'"analysis": {json_form}', text)
                self.assertEqual("plasticity curve" in text, "plasticity" in needs)

    def test_present_settings_pass_and_other_cases_have_no_requirement(self):
        for case, (_needs, ok) in NEEDS.items():
            self.assertIsNone(case_analysis_problem(case, AnalysisOptions(**ok)), case)
        for case in ("cantilever_end_load", "cantilever_udl", "nafems_le10", "hanging_bar_self_weight",
                     "cantilever_self_weight", "bar_prescribed_displacement",
                     "cantilever_plastic_large_deflection", "no_such_case", ""):
            self.assertIsNone(case_analysis_problem(case, AnalysisOptions()), case)

    def test_the_two_required_cases_are_not_over_refused(self):
        # D4: bar_bilinear_plastic with nlgeom on, cantilever_large_deflection with plasticity on or off
        self.assertIsNone(case_analysis_problem("bar_bilinear_plastic",
                                                AnalysisOptions(plasticity=True, nlgeom=True)))
        self.assertIsNone(case_analysis_problem("cantilever_large_deflection",
                                                AnalysisOptions(nlgeom=True, plasticity=True)))
        self.assertIsNone(case_analysis_problem("cantilever_large_deflection", AnalysisOptions(nlgeom=True)))

    def test_one_missing_of_two_still_refuses(self):
        for flags in ({"plasticity": True}, {"nlgeom": True}):
            self.assertIn("BOTH", case_analysis_problem("bar_plastic_finite_strain", AnalysisOptions(**flags)))

    def test_the_text_is_lower_cased_on_the_case(self):
        self.assertIn("'cantilever_large_deflection'",
                      case_analysis_problem("Cantilever_Large_Deflection", AnalysisOptions()))


class PresolveCheckTests(unittest.TestCase):
    def test_missing_setting_gives_the_new_id_alone_for_every_case(self):
        for case, (_n, ok) in NEEDS.items():
            for label, analysis in (("absent", None), ("empty", {})):
                with self.subTest(case=case, analysis=label):
                    failed = presolve(case, analysis, material_name="ss304")
                    self.assertEqual([f.id for f in failed], [NEW_ID])
                    self.assertIn(f"Validation case '{case}'", failed[0].message)
                    self.assertTrue(failed[0].owner_feature)

    def test_present_setting_passes_for_every_case(self):
        for case, (_n, ok) in NEEDS.items():
            with self.subTest(case):
                self.assertEqual(presolve(case, ok), [])

    def test_a_plastic_case_with_only_nlgeom_is_refused(self):
        failed = presolve("bar_bilinear_plastic", {"nlgeom": True}, material_name="ss304")
        self.assertEqual([f.id for f in failed], [NEW_ID])
        failed = presolve("bar_plastic_finite_strain", {"nlgeom": True}, material_name="ss304")
        self.assertEqual([f.id for f in failed], [NEW_ID])
        failed = presolve("bar_plastic_finite_strain", {"plasticity": True}, material_name="benchmark_plastic")
        self.assertEqual([f.id for f in failed], [NEW_ID])

    def test_not_refused_combinations(self):
        self.assertEqual(presolve("bar_bilinear_plastic", {"plasticity": True, "nlgeom": True}), [])
        for analysis, material in (({"nlgeom": True}, "ss304"),
                                   ({"nlgeom": True, "plasticity": True}, "benchmark_plastic")):
            self.assertEqual(presolve("cantilever_large_deflection", analysis, material_name=material), [])
        self.assertEqual(presolve("cantilever_large_deflection", {"nlgeom": True}), [])

    def test_other_cases_are_untouched(self):
        for case in ("cantilever_end_load", "cantilever_plastic_large_deflection", "nafems_le10",
                     "cantilever_udl"):
            with self.subTest(case):
                self.assertNotIn(NEW_ID, [f.id for f in presolve(case, None, material_name="ss304")])

    def test_the_case_name_is_lower_cased(self):
        failed = presolve("Cantilever_Large_Deflection", None, material_name="ss304")
        self.assertEqual([f.id for f in failed], [NEW_ID])

    def test_validation_spec_none_passes(self):
        self.assertEqual(pc.check_presolve(constraints=[PLAIN], loads=[FORCE], validation_spec=None,
                                           material_name="ss304"), [])

    def test_an_unparsable_analysis_shows_only_the_parse_problem(self):
        for bad, expected in (({"nlgeom": "y"}, "ANALYSIS_NLGEOM_NOT_BOOL"), (3, "ANALYSIS_NOT_DICT"),
                              ({"x": 1}, "ANALYSIS_UNKNOWN_KEY")):
            with self.subTest(bad=bad):
                failed = presolve("cantilever_large_deflection", bad, material_name="ss304")
                self.assertEqual([f.id for f in failed], [expected])

    def test_it_is_the_last_id_and_comes_after_the_other_checks(self):
        # CHANGED ON PURPOSE (chunk 2): VALIDATION_BLOCK_INVALID is now the last id, this one the one before.
        # CHANGED ON PURPOSE (G8.2.2.b): the load-history ids (owner G822B) stand after them, last.
        # CHANGED ON PURPOSE (G8.2.2.c, PLAN A7): VALIDATION_CONTROL_RUN_HAS_HISTORY stands after
        # VALIDATION_BLOCK_INVALID, last before the load-history ids.
        ids = [i for i, owner in pc.CHECKS if owner != pc.G822B]
        self.assertEqual(ids[-1], "VALIDATION_CONTROL_RUN_HAS_HISTORY")
        self.assertEqual(ids[-2], "VALIDATION_BLOCK_INVALID")
        self.assertEqual(ids[-3], NEW_ID)
        self.assertEqual(ids[-4], "LD_VALIDATION_CONFIG")
        self.assertEqual(list(pc.ALL_CHECK_IDS[len(ids):]), [i for i, owner in pc.CHECKS if owner == pc.G822B])
        failed = pc.check_presolve(constraints=[PLAIN], loads=[FORCE], symmetry_plane="ab",
                                   validation_spec={"case": "cantilever_large_deflection"},
                                   material_name="ss304")
        self.assertEqual([f.id for f in failed], ["SYMMETRY_PLANE_INVALID", NEW_ID])

    def test_a_non_dict_validation_after_an_earlier_fault_keeps_the_earlier_id_first(self):
        for validation in ("abc", [1], 5):
            with self.subTest(validation=validation):
                failed = pc.check_presolve(constraints=[PLAIN], loads=[FORCE], symmetry_plane="XQ",
                                           validation_spec=validation, material_name="ss304")
                self.assertEqual(failed[0].id, "SYMMETRY_PLANE_INVALID")
                self.assertNotIn(NEW_ID, [f.id for f in failed])

    def test_a_crash_inside_the_new_check_after_a_first_failure_is_recorded_not_raised(self):
        from unittest import mock
        with mock.patch.object(pc, "case_analysis_problem", side_effect=ValueError("boom")):
            failed = pc.check_presolve(constraints=[PLAIN], loads=[FORCE], symmetry_plane="XQ",
                                       validation_spec={"case": "cantilever_large_deflection"},
                                       material_name="ss304")
        self.assertEqual([f.id for f in failed], ["SYMMETRY_PLANE_INVALID", pc.INTERNAL_ERROR_ID])

    def test_require_presolve_raises_it_with_the_id(self):
        with self.assertRaises(pc.PresolveRefusal) as ctx:
            pc.require_presolve(constraints=[PLAIN], loads=[FORCE], material_name="ss304",
                                validation_spec={"case": "bar_bilinear_plastic"})
        self.assertEqual(ctx.exception.check_id, NEW_ID)
        self.assertIn("'bar_bilinear_plastic' is only meaningful with plasticity", str(ctx.exception))


class SetupConfigTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.project = beam.make_project(Path(self._tmp.name), previous_run="base")

    def tearDown(self):
        self._tmp.cleanup()

    def problems(self, config):
        return setup_config.validate_config(self.project, "r1", config)

    def test_missing_setting_is_refused_for_every_case_when_analysis_is_absent_or_empty(self):
        for case, (_n, ok) in NEEDS.items():
            for label, analysis in (("absent", "absent"), ("empty", {}), ("null", None)):
                with self.subTest(case=case, analysis=label):
                    problems = self.problems(headless(case, analysis, material="ss304"))
                    self.assertEqual(len(problems), 1, problems)
                    self.assertEqual(problems[0], case_analysis_problem(case, AnalysisOptions()))

    def test_present_setting_is_accepted_for_every_case(self):
        for case, (_n, ok) in NEEDS.items():
            with self.subTest(case):
                self.assertEqual(self.problems(headless(case, ok)), [])

    def test_same_text_as_presolve(self):
        for case, (_n, ok) in NEEDS.items():
            with self.subTest(case):
                failed = presolve(case, None, material_name="ss304")
                self.assertEqual(self.problems(headless(case, "absent", material="ss304")),
                                 [failed[0].message])

    def test_not_refused_combinations(self):
        self.assertEqual(self.problems(headless("bar_bilinear_plastic", {"plasticity": True, "nlgeom": True})), [])
        self.assertEqual(self.problems(headless("cantilever_large_deflection", {"nlgeom": True},
                                                material="ss304")), [])
        self.assertEqual(self.problems(headless("cantilever_large_deflection",
                                                {"nlgeom": True, "plasticity": True})), [])

    def test_upper_case_case_name(self):
        problems = self.problems(headless("Cantilever_Large_Deflection", "absent", material="ss304"))
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("'cantilever_large_deflection'", problems[0])

    def test_other_cases_are_untouched(self):
        for case in ("cantilever_end_load", "cantilever_plastic_large_deflection"):
            with self.subTest(case):
                problems = self.problems(headless(case, "absent", material="ss304"))
                self.assertFalse(any("only meaningful" in p for p in problems), problems)

    def test_an_unparsable_analysis_shows_only_the_parse_problem(self):
        for bad in ({"nlgeom": "y"}, 3, {"x": 1}):
            with self.subTest(bad=bad):
                problems = self.problems(headless("cantilever_large_deflection", bad, material="ss304"))
                self.assertEqual(len(problems), 1, problems)
                self.assertTrue(problems[0].startswith("analysis:"), problems)
                self.assertFalse(any("only meaningful" in p for p in problems))

    def test_a_load_mismatch_and_a_missing_setting_are_both_listed(self):
        config = headless("cantilever_large_deflection", "absent", material="ss304",
                          validation={"case": "cantilever_large_deflection", "target": "LOAD_FACE",
                                      "direction": 1, "force": -80.0, "length": 400.0,
                                      "width": 20.0, "height": 20.0})
        problems = self.problems(config)       # LOADS holds -500 in y
        self.assertEqual(len(problems), 2, problems)
        self.assertFalse(problems[0].startswith("Validation case"))
        self.assertTrue(problems[1].startswith("Validation case 'cantilever_large_deflection'"))

    def test_loads_not_ok_still_runs_the_new_rule(self):
        config = headless("cantilever_large_deflection", "absent", material="ss304", loads="oops")
        problems = self.problems(config)
        self.assertTrue(any(p.startswith("Validation case 'cantilever_large_deflection'") for p in problems),
                        problems)

    def test_a_non_dict_validation_gets_its_own_problem_only(self):
        config = headless("cantilever_large_deflection", "absent", material="ss304", validation="abc")
        problems = self.problems(config)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("validation must be an object", problems[0])

    def test_nothing_is_written_on_refusal(self):
        with self.assertRaises(setup_config.ConfigRefused):
            setup_config.write_run_from_config(self.project, "r1",
                                               headless("bar_plastic_finite_strain", "absent", material="ss304"))
        self.assertFalse(run_layout.run_root(self.project, "r1").exists())


class RunPyPathTests(unittest.TestCase):
    """run.py refuses BEFORE any mesh, with the id line and exit code 1; the run summary has the reason."""

    def _run(self, analysis_line, case):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            text = ('MATERIAL = "ss304"\nCONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]\n'
                    'LOADS = [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -5.0, 0.0]}]\n'
                    + analysis_line + f'VALIDATION = {{"case": "{case}"}}\n')
            beam.write_run_text(project, "r1", text)
            result = subprocess.run([sys.executable, "run.py", str(project), "r1"], cwd=REPO,
                                    capture_output=True, text=True)
            run_dir = project / "runs" / "r1"
            summary = (run_dir / "run_summary.txt").read_text()
            produced = sorted(p.name for p in run_dir.rglob("*") if p.suffix in (".inp", ".msh", ".frd", ".dat"))
        return result, summary, produced

    def test_every_case_is_refused_before_meshing(self):
        for case in NEEDS:
            with self.subTest(case):
                result, summary, produced = self._run("", case)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn(f"Check id: {NEW_ID}\n", result.stderr)
                self.assertIn(f"Validation case '{case}' is only meaningful with", result.stderr)
                self.assertIn('"analysis": {', result.stderr)
                self.assertIn(f"Validation case '{case}' is only meaningful with", summary)
                self.assertEqual(produced, [])
                self.assertNotIn("UNEXPECTED ERROR", result.stderr)


class RegisteredTests(unittest.TestCase):
    def test_the_legacy_run_py_texts_are_still_there_for_the_tests_that_read_them(self):
        source = (REPO / "run.py").read_text(encoding="utf-8")
        self.assertIn("Validation case 'bar_bilinear_plastic' is only meaningful with", source)
        self.assertIn("Validation case 'bar_plastic_finite_strain' is only meaningful", source)
        self.assertIn("DEAD DEFENCE", source)


if __name__ == "__main__":
    unittest.main()
