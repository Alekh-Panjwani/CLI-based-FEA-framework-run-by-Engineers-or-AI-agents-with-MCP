"""
Exit-code honesty: a genuine failure of the equilibrium, yield or symmetry
check must leave run.py's exit code at 2 (the existing convention for a result
that is not trusted), and an informational banner must not.

The predicates (equilibrium_failed, symmetry_failed, yield_exceeded) are tested
on real report text produced by the real check functions with synthetic data;
the exit code is tested through run.run() on a real mesh and a real solve of a
temporary project built from the beam STEP fixture.

Run with:
    python -m unittest tests.test_exit_codes -v
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import run as run_module
from postprocessing import equilibrium, frd_parser, symmetry
from tools import mesh_menu

from tests import _project_builder as beam

OVERLOAD = [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -5000.0, 0.0]}]   # peak well above 215 MPa
GENTLE = [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -200.0, 0.0]}]      # peak below 0.8 of yield
APPROACHING = [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -650.0, 0.0]}]  # between 0.8 and 1.0 of yield


def _equilibrium_report(reaction_y: float) -> str:
    parsed = {"node_ids": np.array([1, 2]), "nodal_force": np.array([[0.0, reaction_y / 2, 0.0]] * 2)}
    return equilibrium.check_equilibrium(
        parsed, {"FIX": [1, 2]}, [{"target": "FIX", "dof": [1, 2, 3]}],
        [{"target": "LOAD", "type": "force", "vector": [0.0, -100.0, 0.0]}], {})


def _symmetry_report(break_it: bool) -> str:
    # four nodes mirrored about z = 0
    coords = np.array([[0, 0, 1.0], [0, 0, -1.0], [1, 0, 1.0], [1, 0, -1.0]])
    disp = np.array([[0.0, 0.1, 0.0]] * 4)
    if break_it:
        disp[1] = [0.0, 5.0, 0.0]
        disp[3] = [0.0, 7.0, 0.0]
    parsed = {"coordinates": coords, "displacement": disp, "mises": np.array([10.0, 10.0, 10.0, 10.0])}
    return symmetry.symmetry_report(symmetry.check_symmetry(parsed, "XY", element_size=1.0))


class PredicateTests(unittest.TestCase):
    def test_equilibrium_failed_on_a_real_failing_report(self):
        failing = _equilibrium_report(reaction_y=60.0)          # 100 N applied, 60 N reacted
        self.assertIn("DOES NOT BALANCE", failing)
        self.assertTrue(equilibrium.equilibrium_failed(failing))
        self.assertNotEqual(equilibrium.equilibrium_banner(failing), "")

    def test_equilibrium_not_failed_when_balanced(self):
        balanced = _equilibrium_report(reaction_y=100.0)
        self.assertIn("BALANCED", balanced)
        self.assertFalse(equilibrium.equilibrium_failed(balanced))
        self.assertEqual(equilibrium.equilibrium_banner(balanced), "")

    def test_equilibrium_without_a_comparison_is_informational(self):
        report = "EQUILIBRIUM\nThe applied resultant could not be determined: x.\n"
        self.assertFalse(equilibrium.equilibrium_failed(report))
        self.assertFalse(equilibrium.equilibrium_failed(""))

    def test_symmetry_failed_on_a_real_asymmetric_result(self):
        report = _symmetry_report(break_it=True)
        self.assertTrue(symmetry.symmetry_failed(report))
        self.assertNotEqual(symmetry.symmetry_banner(report), "")

    def test_symmetry_not_failed_when_symmetric(self):
        report = _symmetry_report(break_it=False)
        self.assertFalse(symmetry.symmetry_failed(report))

    def test_symmetry_with_no_pairs_gives_no_verdict(self):
        coords = np.array([[0, 0, 5.0], [1, 0, 6.0]])
        parsed = {"coordinates": coords, "displacement": np.zeros((2, 3))}
        report = symmetry.symmetry_report(symmetry.check_symmetry(parsed, "XY", 1.0))
        self.assertIn("No nodes paired", report)
        self.assertFalse(symmetry.symmetry_failed(report))

    def test_yield_exceeded_only_at_or_above_one(self):
        material = {"name": "m", "yield_strength": 100.0}
        for peak, expected in ((50.0, False), (79.0, False), (85.0, False), (99.9, False),
                               (100.0, True), (180.0, True)):
            parsed = {"mises": np.array([peak, 1.0])}
            self.assertEqual(frd_parser.yield_exceeded(parsed, material), expected, peak)

    def test_yield_exceeded_false_without_yield_strength_or_for_plastic(self):
        self.assertFalse(frd_parser.yield_exceeded({"mises": np.array([1e9])}, {"name": "m"}))
        self.assertFalse(frd_parser.yield_exceeded({"mises": np.array([1e9])}, None))


def _clean(peak, all_excluded=False):
    return {"peak_clean": peak, "peak_clean_node": 7, "peak_unfiltered": 180.0,
            "excluded_count": 3, "total_count": 10, "all_excluded": all_excluded}


class YieldRuleTests(unittest.TestCase):
    """The three EXCEEDS YIELD cases: (a) clean peak over yield, (b) only the
    whole-model peak over yield, (c) no clean peak available."""
    MATERIAL = {"name": "m", "yield_strength": 100.0}
    PARSED = {"mises": np.array([180.0, 30.0]), "node_ids": np.array([11, 12])}

    def test_a_clean_peak_over_yield_is_invalid(self):
        clean = _clean(150.0)
        self.assertTrue(frd_parser.yield_exceeded(self.PARSED, self.MATERIAL, clean))
        self.assertFalse(frd_parser.yield_artefact(self.PARSED, self.MATERIAL, clean))
        self.assertIn("THIS RESULT IS NOT VALID", frd_parser.yield_banner(self.PARSED, self.MATERIAL, clean))
        self.assertIn("THIS RESULT IS NOT VALID", frd_parser.check_yield(self.PARSED, self.MATERIAL, clean))

    def test_b_only_whole_model_peak_over_yield_is_an_artefact(self):
        clean = _clean(60.0)
        self.assertFalse(frd_parser.yield_exceeded(self.PARSED, self.MATERIAL, clean))
        self.assertTrue(frd_parser.yield_artefact(self.PARSED, self.MATERIAL, clean))
        for text in (frd_parser.yield_banner(self.PARSED, self.MATERIAL, clean),
                     frd_parser.check_yield(self.PARSED, self.MATERIAL, clean)):
            self.assertNotIn("NOT VALID", text)
            self.assertIn("ARTEFACT", text.upper())
            self.assertIn("180", text)          # whole-model peak value
            self.assertIn("node 11", text)      # and its location
            self.assertIn("60", text)           # clean peak value
            self.assertIn("node 7", text)       # and its location

    def test_c_no_clean_peak_is_invalid(self):
        for clean in (None, _clean(float("nan"), all_excluded=True)):
            self.assertTrue(frd_parser.yield_exceeded(self.PARSED, self.MATERIAL, clean))
            self.assertIn("THIS RESULT IS NOT VALID",
                          frd_parser.yield_banner(self.PARSED, self.MATERIAL, clean))

    def test_below_yield_is_none_whatever_the_clean_peak(self):
        parsed = {"mises": np.array([50.0]), "node_ids": np.array([1])}
        self.assertIsNone(frd_parser.yield_verdict(parsed, self.MATERIAL, _clean(10.0)))


class RunExitCodeTests(unittest.TestCase):
    """Real solves of a coarse beam (about 1,800 nodes, about a second each)."""

    def _run(self, loads, **kwargs):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run(project, "r1", loads=loads, **kwargs.get("config", {}))
            mesh_menu.build_run_mesh(project, "r1", "tet", 10.0)
            with mock.patch("sys.stdout"):
                code = run_module.run(project, "r1", export_vtu=False, quiet=True)
            return code

    def test_clean_run_still_exits_zero(self):
        self.assertEqual(self._run(GENTLE), 0)

    def test_approaching_yield_is_informational_and_exits_zero(self):
        self.assertEqual(self._run(APPROACHING), 0)

    def test_exceeding_yield_exits_two(self):
        self.assertEqual(self._run(OVERLOAD), 2)

    def test_yield_artefact_exits_zero_and_clean_absence_exits_two(self):
        # The same overload: a clean peak below yield -> informational, exit 0;
        # no clean peak at all -> exit 2 (the old behaviour).
        with mock.patch("postprocessing.clean_stress.compute_clean_stress",
                        return_value=_clean(60.0)):
            self.assertEqual(self._run(OVERLOAD), 0)
        with mock.patch("postprocessing.clean_stress.compute_clean_stress", return_value=None):
            self.assertEqual(self._run(OVERLOAD), 2)

    def test_equilibrium_failure_exits_two(self):
        failing = _equilibrium_report(reaction_y=60.0)
        with mock.patch("postprocessing.equilibrium.check_equilibrium", return_value=failing):
            self.assertEqual(self._run(GENTLE), 2)

    def test_symmetry_failure_exits_two(self):
        failing = _symmetry_report(break_it=True)
        with mock.patch("postprocessing.symmetry.check_symmetry", return_value={"x": 1}), \
             mock.patch("postprocessing.symmetry.symmetry_report", return_value=failing):
            self.assertEqual(self._run(GENTLE, config={"symmetry_plane": "XY"}), 2)

    def test_symmetry_with_no_pairs_exits_zero(self):
        # the beam spans z = 0..20, so a mirror about z = 0 pairs no node: no verdict
        self.assertEqual(self._run(GENTLE, config={"symmetry_plane": "XY"}), 0)

    def test_unrelated_validation_failure_still_exits_two(self):
        validation = ('VALIDATION = {"case": "cantilever_end_load", "target": "LOAD_FACE", '
                      '"direction": 1, "force": -200.0, "length": 400.0, "width": 20.0, "height": 2.0}\n')
        self.assertEqual(self._run(GENTLE, config={"validation_source": validation}), 2)


if __name__ == "__main__":
    unittest.main()
