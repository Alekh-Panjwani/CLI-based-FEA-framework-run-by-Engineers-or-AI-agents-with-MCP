"""
L2.2 chunk C2b: the displacement-aware equilibrium check (postprocessing/equilibrium.py), the verdict
consumers that read its text (equilibrium_failed, equilibrium_banner, report_writer._parse_equilibrium_force,
run.py's exit code) and the texts (run summary, report) of a run driven by a prescribed displacement.

The synthetic bar is the two-cube mesh of tests/equilibrium_cases.py: x = 0 face held in x, y, z, x = 2 face
driven by +0.1 mm in x. The expected reaction is an INDEPENDENT hand number: A E delta / L with unit cubes
(A = 1 mm^2, L = 2 mm), E = 193000 MPa, delta = 0.1 mm -> 9650 N. Nothing here reads the pipeline's own
reaction code to get it.

The check cannot see a wrong prescribed value (the driven reaction and the support reactions cancel whatever
the value is), so the "value dropped / x0.9 / sign flipped" tests show BOTH halves: the equilibrium text PASSES,
and the independent analytic comparison FAILS. That is the guard the text promises.

Run with:
    python -m unittest tests.test_displacement_equilibrium -v
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import run as run_module
from core.logging_setup import PipelineError
from postprocessing import equilibrium, run_summary
from tagging.setup_run import render_config
from tests import _project_builder as beam
from tests import equilibrium_cases as ec
from tests.test_exit_codes import GENTLE
from tools import mesh_menu
from viewing import report_writer

E_MPA = 193000.0
DELTA = 0.1
AREA = 1.0
LENGTH = 2.0
ANALYTIC = AREA * E_MPA * DELTA / LENGTH          # 9650 N, by hand

HOLD = {"target": "FIXED_END", "dof": [1, 2, 3]}
DRIVEN = {"target": "LOAD_FACE", "dof": [1], "value": DELTA}
CONSTRAINTS = [HOLD, DRIVEN]


def parsed_for(fixed_total=-ANALYTIC, driven_total=ANALYTIC, noise=0.0):
    """Printed reactions: the supports carry `fixed_total` in x, the driven face `driven_total`."""
    per = {n: (fixed_total / len(ec.FIXED), 0.0, 0.0) for n in ec.FIXED}
    per.update({n: (driven_total / len(ec.LOADED), 0.0, 0.0) for n in ec.LOADED})
    first = ec.FIXED[0]
    per[first] = (per[first][0] + noise, 0.0, 0.0)
    return ec.parsed_with_forces(per)


def check(parsed, constraints=CONSTRAINTS, node_sets=None, loads=(), gravity=None):
    return equilibrium.check_equilibrium(
        parsed, node_sets or ec.NODE_SETS, list(constraints), list(loads), {}, gravity=gravity)


class DisplacementPassTests(unittest.TestCase):
    def test_the_balanced_bar_prints_the_exact_headline_and_reports_the_driven_reaction(self):
        text = check(parsed_for())
        self.assertIn("BALANCED - residual is 0.000000% of the reaction scale.", text)
        self.assertNotIn("DOES NOT BALANCE", text)
        # the driven entry's reaction is REPORTED, with its value and direction
        driven_line = next(l for l in text.splitlines() if l.strip().startswith("LOAD_FACE"))
        self.assertIn("prescribed 0.1 mm in x", driven_line)
        self.assertIn("9650", driven_line)
        self.assertIn("cannot see a wrong prescribed value", text)
        self.assertIn("A E delta / L", text)

    def test_a_printing_rounding_residual_passes_where_a_fixed_1e_minus_3_floor_would_not(self):
        # the Tester measured 0.003 N on 19300 N; here 0.003 N on 9650 N (3.1e-7 of the scale)
        text = check(parsed_for(noise=0.003))
        self.assertNotIn("DOES NOT BALANCE", text)
        self.assertRegex(text, r"BALANCED - residual is 0\.0000[0-9]+% of the reaction scale\.")
        self.assertFalse(equilibrium.equilibrium_failed(text))
        self.assertEqual(equilibrium.equilibrium_banner(text), "")

    def test_new_labels_do_not_collide_with_the_parsed_labels(self):
        text = check(parsed_for())
        for line in text.splitlines():
            for forbidden in ("Applied load", "Residual", "Reaction at constraints"):
                self.assertFalse(line.lstrip().startswith(forbidden), line)

    def test_report_writer_reads_the_pass_headline(self):
        section = report_writer._parse_equilibrium_force(check(parsed_for(noise=0.003)))
        self.assertIs(section["data"]["passed"], True)
        self.assertIsNotNone(section["data"]["residual_percent"])
        self.assertLess(section["data"]["residual_percent"], 0.5)
        self.assertRegex(section["narrative"]["headline"],
                         r"^BALANCED - residual is [\d.]+% of the reaction scale\.$")
        self.assertAlmostEqual(section["data"]["reaction_scale_N"], ANALYTIC, delta=1e-3)
        self.assertEqual(section["data"]["basis"], "reaction_scale")
        self.assertIn("cannot see a wrong prescribed value", section["narrative"]["detail"])

    def test_a_plain_run_text_is_read_as_before(self):
        plain = equilibrium.check_equilibrium(
            ec.parsed_with_forces(ec.spread((0.0, 10.0, 0.0))), ec.NODE_SETS, ec.CONSTRAINTS,
            [ec.force_load((0.0, -10.0, 0.0))], ec.TAGS)
        section = report_writer._parse_equilibrium_force(plain)
        self.assertIs(section["data"]["passed"], True)
        self.assertNotIn("basis", section["data"])
        self.assertIn("of the applied load", section["narrative"]["headline"])


class DisplacementFailTests(unittest.TestCase):
    def failing(self):
        return check(parsed_for(fixed_total=-0.9 * ANALYTIC))        # one entry's reaction scaled by 0.9

    def test_synthetic_imbalance_gives_does_not_balance_and_never_the_word_balanced(self):
        text = self.failing()
        self.assertIn("*** DOES NOT BALANCE ***", text)
        self.assertNotIn("BALANCED", text)
        self.assertIn("cannot see a wrong prescribed value", text)

    def test_the_verdict_consumers_react(self):
        text = self.failing()
        self.assertTrue(equilibrium.equilibrium_failed(text))
        banner = equilibrium.equilibrium_banner(text)
        self.assertIn("EQUILIBRIUM CHECK FAILED", banner)
        self.assertNotIn("applied load", banner)
        section = report_writer._parse_equilibrium_force(text)
        self.assertIs(section["data"]["passed"], False)
        self.assertGreater(section["data"]["residual_percent"], 0.5)
        self.assertTrue(section["narrative"]["headline"].startswith("*** DOES NOT BALANCE ***"))

    def test_run_py_exit_code_is_two_for_a_displacement_mode_failure(self):
        failing = self.failing()
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run(project, "r1", loads=GENTLE)
            mesh_menu.build_run_mesh(project, "r1", "tet", 10.0)
            with mock.patch("sys.stdout"), \
                    mock.patch("postprocessing.equilibrium.check_equilibrium", return_value=failing):
                code = run_module.run(project, "r1", export_vtu=False, quiet=True)
            self.assertEqual(code, 2)

    def test_run_py_exit_code_is_zero_for_the_displacement_mode_pass(self):
        passing = check(parsed_for(noise=0.003))
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run(project, "r1", loads=GENTLE)
            mesh_menu.build_run_mesh(project, "r1", "tet", 10.0)
            with mock.patch("sys.stdout"), \
                    mock.patch("postprocessing.equilibrium.check_equilibrium", return_value=passing):
                code = run_module.run(project, "r1", export_vtu=False, quiet=True)
            self.assertEqual(code, 0)

    def test_an_omitted_support_entry_is_a_failure_not_a_pass(self):
        # only the driven face is listed as held: its reaction has nothing to cancel against
        text = check(parsed_for(), constraints=[DRIVEN])
        self.assertIn("*** DOES NOT BALANCE ***", text)
        self.assertNotIn("BALANCED", text)
        self.assertIn("100.000000% of the reaction scale", text)
        self.assertNotIn("0.00%", text)

    def test_a_driven_entry_that_matches_no_node_is_refused_never_a_silent_empty_text(self):
        node_sets = dict(ec.NODE_SETS)
        node_sets["LOAD_FACE"] = []
        with self.assertRaises(PipelineError) as ctx:
            check(parsed_for(), node_sets=node_sets)
        self.assertIn("LOAD_FACE", str(ctx.exception))
        self.assertIn("matched no node", str(ctx.exception))

    def test_no_constrained_node_at_all_is_refused_for_a_displacement_run(self):
        with self.assertRaises(PipelineError):
            check(parsed_for(), node_sets={"FIXED_END": [], "LOAD_FACE": []})

    def test_a_result_without_nodal_forces_is_refused_not_skipped(self):
        parsed = parsed_for()
        del parsed["nodal_force"]
        with self.assertRaises(PipelineError):
            check(parsed)

    def test_a_displacement_run_that_drives_no_reaction_fails(self):
        text = check(parsed_for(fixed_total=0.0, driven_total=0.0))
        self.assertIn("*** DOES NOT BALANCE ***", text)
        self.assertNotIn("BALANCED", text)
        self.assertNotIn("nan", text)

    def test_a_load_with_a_displacement_is_refused(self):
        with self.assertRaises(PipelineError):
            check(parsed_for(), loads=[ec.force_load((0.0, -10.0, 0.0))])


class IndependentAnalyticGuardTests(unittest.TestCase):
    """The equilibrium check cancels the value; only the hand number catches a wrong one."""

    @staticmethod
    def analytic_matches(driven_total, rel=1e-4):
        return abs(abs(driven_total) - ANALYTIC) <= rel * ANALYTIC and driven_total > 0

    def test_the_right_value_passes_both(self):
        text = check(parsed_for())
        self.assertNotIn("DOES NOT BALANCE", text)
        self.assertTrue(self.analytic_matches(ANALYTIC))

    def test_value_times_point_nine_balances_but_the_analytic_number_catches_it(self):
        total = 0.9 * ANALYTIC                      # a value of 0.09 mm drives 8685 N
        text = check(parsed_for(fixed_total=-total, driven_total=total))
        self.assertNotIn("DOES NOT BALANCE", text)          # the check cannot see it
        self.assertFalse(self.analytic_matches(total))      # the independent number does

    def test_sign_flipped_value_balances_but_the_analytic_number_catches_it(self):
        text = check(parsed_for(fixed_total=ANALYTIC, driven_total=-ANALYTIC))
        self.assertNotIn("DOES NOT BALANCE", text)
        self.assertFalse(self.analytic_matches(-ANALYTIC))

    def test_value_dropped_drives_no_reaction_and_fails_the_check_itself(self):
        text = check(parsed_for(fixed_total=0.0, driven_total=0.0))
        self.assertIn("DOES NOT BALANCE", text)
        self.assertFalse(self.analytic_matches(0.0))


class NonDisplacementUnchangedTests(unittest.TestCase):
    def test_a_plain_run_never_takes_the_displacement_path(self):
        text = equilibrium.check_equilibrium(
            ec.parsed_with_forces(ec.spread((0.0, 10.0, 0.0))), ec.NODE_SETS, ec.CONSTRAINTS,
            [ec.force_load((0.0, -10.0, 0.0))], ec.TAGS)
        self.assertNotIn("reaction scale", text)
        self.assertIn("of the applied load", text)

    def test_a_plain_run_with_no_constrained_node_still_returns_the_empty_text(self):
        parsed = ec.parsed_with_forces({})
        self.assertEqual(equilibrium.check_equilibrium(
            parsed, {"FIXED_END": []}, ec.CONSTRAINTS, [], {}), "")

    def test_per_constraint_is_still_a_list_of_three_tuples(self):
        held = equilibrium.constrained_reaction(parsed_for(), ec.NODE_SETS, CONSTRAINTS)
        self.assertTrue(all(len(row) == 3 for row in held.per_constraint))
        self.assertEqual(len(held.per_constraint_entry), len(held.per_constraint))


class TextTests(unittest.TestCase):
    """The run summary and the report of a displacement-only run state the value; no zero-load wording."""

    def record(self, **extra):
        rec = {"status": "COMPLETED", "exit_code": 0, "analysis": "linear static", "material": "ss304",
               "loads": [], "constraints": CONSTRAINTS}
        rec.update(extra)
        return rec

    def summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            return run_summary.build_text(self.record(), Path(tmp))

    def test_run_summary_states_the_value_and_says_displacement_only(self):
        text = self.summary()
        self.assertIn("LOAD_FACE: dof [1] - prescribed 0.1 mm in x", text)
        self.assertIn("none (the run is driven by a prescribed displacement, below)", text)
        self.assertNotIn("none read", text)
        self.assertNotIn("0.00%", text)
        self.assertIn("FIXED_END: dof [1, 2, 3]\n", text)          # the plain entry reads as it always did

    def test_the_value_is_not_rounded_in_the_text(self):
        rec = self.record(constraints=[HOLD, {"target": "LOAD_FACE", "dof": [1], "value": -0.0125}])
        with tempfile.TemporaryDirectory() as tmp:
            text = run_summary.build_text(rec, Path(tmp))
        self.assertIn("prescribed -0.0125 mm in x", text)

    def test_report_section_states_the_value_and_has_no_zero_loads(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            text = render_config(material="ss304", constraints=CONSTRAINTS, loads=[], project="p", run_name="r1")
            run_dir = beam.write_run_text(project, "r1", text)
            section = report_writer._data_run_summary("p", "r1", run_dir, {"name": "ss304"})
        headline = section["narrative"]["headline"]
        self.assertEqual(headline, "r1 - 2 constraint(s), no applied load (prescribed displacement)")
        self.assertNotIn("0 load(s)", headline)
        descriptions = {c["target"]: c["description"] for c in section["data"]["constraints"]}
        self.assertEqual(descriptions["LOAD_FACE"], "prescribed 0.1 mm in x")
        self.assertEqual(descriptions["FIXED_END"], "fully fixed")
        self.assertEqual(section["data"]["constraints"][1]["value_mm"], 0.1)
        html_text = report_writer._html_run_summary(section)
        self.assertIn("prescribed 0.1 mm in x", html_text)
        self.assertNotIn("0 load(s)", html_text)

    def test_plain_run_headline_is_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            text = render_config(material="ss304", constraints=beam.FIXED, loads=[], project="p", run_name="r1")
            section = report_writer._data_run_summary("p", "r1", beam.write_run_text(project, "r1", text),
                                                      {"name": "ss304"})
        self.assertEqual(section["narrative"]["headline"], "r1 - 1 constraint(s), 0 load(s)")


if __name__ == "__main__":
    unittest.main()
