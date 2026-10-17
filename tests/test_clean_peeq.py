"""
Unit tests for postprocessing/clean_peeq.py (maximum PEEQ away from constraints).

The cases with closed-form answers are worked by hand in the comments. The rule
itself is the one of postprocessing/clean_stress.py; one test pins that the two
modules agree on random data. Convergence of the quantity under mesh refinement
is NOT tested here (that is a measurement, made by the Tester on saved arrays).

Run with:
    python -m unittest tests.test_clean_peeq -v
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from core import run_layout
from postprocessing import clean_peeq, clean_stress


def line_model(n=11):
    """Nodes 1..n at x = 0..n-1 on a line, PEEQ equal to x."""
    x = np.arange(n, dtype=float)
    return {
        "node_ids": np.arange(1, n + 1),
        "coordinates": np.column_stack([x, np.zeros(n), np.zeros(n)]),
        "peeq": x.copy(),
    }


class ClosedFormCases(unittest.TestCase):
    def test_single_node_set_uses_the_floor(self):
        # Constraint at x=0 only; element_size 1 -> floor 2 -> excluded x <= 2 (3 nodes);
        # kept x = 3..10, PEEQ = x, so B = 10 at node 11.
        r = clean_peeq.compute_boundary_peeq(line_model(), {"FIX": [1]},
                                             [{"target": "fix", "dof": [1, 2, 3]}], 1.0)
        self.assertEqual(r["boundary_excluded_status"], "ok")
        self.assertIsNone(r["boundary_excluded_reason"])
        self.assertEqual(r["boundary_excluded_nodes_excluded"], 3)
        self.assertEqual(r["boundary_excluded_max_peeq"], 10.0)
        self.assertEqual(r["boundary_excluded_max_peeq_node"], 11)
        self.assertEqual(r["all_node_max_peeq"], 10.0)
        self.assertEqual(r["boundary_excluded_constraints_used"], ["FIX"])

    def test_peak_at_the_constraint_is_excluded(self):
        # PEEQ falls with x: the all-node maximum (node 1, at the constraint) is
        # excluded; kept x = 3..10 -> B = 7 at node 4.
        model = line_model()
        model["peeq"] = 10.0 - model["coordinates"][:, 0]
        r = clean_peeq.compute_boundary_peeq(model, {"FIX": [1]}, [{"target": "FIX"}], 1.0)
        self.assertEqual(r["all_node_max_peeq"], 10.0)
        self.assertEqual(r["all_node_max_peeq_node"], 1)
        self.assertEqual(r["boundary_excluded_max_peeq"], 7.0)
        self.assertEqual(r["boundary_excluded_max_peeq_node"], 4)

    def test_two_node_set(self):
        # Set at x=0 and x=1: each has ONE neighbour (k = min(4, 1) = 1) at distance 1,
        # below the floor 2, so both radii are 2: excluded x <= 3 (4 nodes).
        r = clean_peeq.compute_boundary_peeq(line_model(), {"FIX": [1, 2]},
                                             [{"target": "FIX"}], 1.0)
        self.assertEqual(r["boundary_excluded_nodes_excluded"], 4)
        self.assertEqual(r["boundary_excluded_max_peeq"], 10.0)

    def test_two_constraint_sets(self):
        # Sets {x=0} and {x=10}, floor 2: excluded x <= 2 and x >= 8 (6 nodes); kept
        # x = 3..7 -> B = 7 at node 8, although the all-node maximum is 10.
        r = clean_peeq.compute_boundary_peeq(
            line_model(), {"A": [1], "B": [11]}, [{"target": "A"}, {"target": "B"}], 1.0)
        self.assertEqual(r["boundary_excluded_nodes_excluded"], 6)
        self.assertEqual(r["boundary_excluded_max_peeq"], 7.0)
        self.assertEqual(r["boundary_excluded_max_peeq_node"], 8)
        self.assertEqual(r["boundary_excluded_constraints_used"], ["A", "B"])

    def test_non_collinear_constraint_nodes(self):
        # Four corners of the unit square in the plane z=0, element_size 0.1 (floor 0.2).
        # A corner's 3 neighbours are at 1, 1, sqrt(2): median 1 -> every radius is 1.
        # Model nodes: 4 corners (ids 1-4, PEEQ 9), centre (id 5, dist 0.707 -> excluded),
        # (1.9, 0, 0) (id 6, dist 0.9 to a corner -> excluded) and (3, 0, 0) (id 7, dist 2
        # -> kept, PEEQ 5). B = 5 at node 7; the all-node maximum is 9 at a corner.
        coords = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                           [0.5, 0.5, 0], [1.9, 0, 0], [3, 0, 0]], dtype=float)
        model = {"node_ids": np.arange(1, 8), "coordinates": coords,
                 "peeq": np.array([9, 9, 9, 9, 8, 7, 5], dtype=float)}
        r = clean_peeq.compute_boundary_peeq(model, {"CORNERS": [1, 2, 3, 4]},
                                             [{"target": "CORNERS"}], 0.1)
        self.assertEqual(r["boundary_excluded_status"], "ok")
        self.assertEqual(r["boundary_excluded_nodes_excluded"], 6)
        self.assertEqual(r["boundary_excluded_max_peeq"], 5.0)
        self.assertEqual(r["boundary_excluded_max_peeq_node"], 7)
        self.assertEqual(r["all_node_max_peeq"], 9.0)

    def test_hex_like_lattice(self):
        # 5 x 5 x 5 lattice, spacing 1; constraint = the x=0 plane. A node's 4 nearest
        # same-set neighbours are at distance 1 -> median 1, below the floor 2 (element
        # size 1), so the excluded region is x <= 2 and B is the maximum over x = 3, 4.
        g = np.arange(5, dtype=float)
        pts = np.array([[x, y, z] for x in g for y in g for z in g])
        model = {"node_ids": np.arange(1, 126), "coordinates": pts,
                 "peeq": pts[:, 0] * 10 + pts[:, 1]}
        members = [int(i + 1) for i in np.flatnonzero(pts[:, 0] == 0)]
        r = clean_peeq.compute_boundary_peeq(model, {"FACE": members}, [{"target": "FACE"}], 1.0)
        self.assertEqual(r["boundary_excluded_nodes_excluded"], 3 * 25)
        self.assertEqual(r["boundary_excluded_max_peeq"], 44.0)


class StatusesAreExplicit(unittest.TestCase):
    def check_unavailable(self, record, *words):
        self.assertEqual(record["boundary_excluded_status"], "unavailable")
        self.assertIsNone(record["boundary_excluded_max_peeq"])
        for word in words:
            self.assertIn(word, record["boundary_excluded_reason"])

    def test_no_peeq(self):
        model = line_model()
        del model["peeq"]
        self.check_unavailable(clean_peeq.compute_boundary_peeq(
            model, {"FIX": [1]}, [{"target": "FIX"}], 1.0), "PEEQ")

    def test_non_finite_peeq(self):
        model = line_model()
        model["peeq"][3] = float("nan")
        self.check_unavailable(clean_peeq.compute_boundary_peeq(
            model, {"FIX": [1]}, [{"target": "FIX"}], 1.0), "non-finite")

    def test_no_coordinates(self):
        model = line_model()
        del model["coordinates"]
        self.check_unavailable(clean_peeq.compute_boundary_peeq(
            model, {"FIX": [1]}, [{"target": "FIX"}], 1.0), "coordinates")

    def test_no_constraints(self):
        r = clean_peeq.compute_boundary_peeq(line_model(), {}, [], 1.0)
        self.check_unavailable(r, "no constraints")
        self.assertEqual(r["all_node_max_peeq"], 10.0)   # the all-node value is still given

    def test_one_missing_node_set_is_not_a_partial_exclusion(self):
        # clean_stress would skip B and exclude around A only; here the whole value is
        # refused, because the excluded region would be incomplete.
        r = clean_peeq.compute_boundary_peeq(
            line_model(), {"A": [1]}, [{"target": "A"}, {"target": "B"}], 1.0)
        self.check_unavailable(r, "'B'", "incomplete")

    def test_empty_node_set(self):
        self.check_unavailable(clean_peeq.compute_boundary_peeq(
            line_model(), {"A": []}, [{"target": "A"}], 1.0), "'A'")

    def test_node_set_with_no_node_in_results(self):
        self.check_unavailable(clean_peeq.compute_boundary_peeq(
            line_model(), {"A": [999]}, [{"target": "A"}], 1.0), "'A'", "present")

    def test_bad_element_size(self):
        for bad in (0, -1.0, float("nan"), None):
            with self.subTest(bad=bad):
                self.check_unavailable(clean_peeq.compute_boundary_peeq(
                    line_model(), {"A": [1]}, [{"target": "A"}], bad), "element_size")

    def test_all_nodes_excluded(self):
        # Floor 2 x 10 = 20 covers the whole 11-node line.
        r = clean_peeq.compute_boundary_peeq(line_model(), {"A": [1]}, [{"target": "A"}], 10.0)
        self.assertEqual(r["boundary_excluded_status"], "all_excluded")
        self.assertIn("too small", r["boundary_excluded_reason"])
        self.assertIsNone(r["boundary_excluded_max_peeq"])
        self.assertEqual(r["boundary_excluded_nodes_excluded"], 11)

    def test_record_is_json_ready_and_labelled_provisional(self):
        r = clean_peeq.compute_boundary_peeq(line_model(), {"A": [1]}, [{"target": "A"}], 1.0)
        json.dumps(r)
        self.assertIn("PROVISIONAL", r["boundary_excluded_rule_status"])
        self.assertIn("one cantilever geometry", r["boundary_excluded_rule_status"])


class AgreesWithCleanStress(unittest.TestCase):
    def test_same_region_as_compute_clean_stress(self):
        # The rule is imported, not copied: on random clouds with two constraint sets the
        # excluded count and the node of the maximum equal what compute_clean_stress finds
        # when it is handed the PEEQ as its "mises".
        rng = np.random.default_rng(7)
        for trial in range(5):
            n = 400
            coords = rng.uniform(0, 20, size=(n, 3))
            peeq = rng.uniform(0, 1, size=n)
            ids = np.arange(100, 100 + n)
            sets = {"A": [int(i) for i in ids[:25]], "B": [int(i) for i in ids[25:31]]}
            cons = [{"target": "A"}, {"target": "B"}]
            parsed = {"node_ids": ids, "coordinates": coords, "peeq": peeq}
            mine = clean_peeq.compute_boundary_peeq(parsed, sets, cons, 1.5)
            ref = clean_stress.compute_clean_stress(
                {"node_ids": ids, "coordinates": coords, "mises": peeq}, sets, cons, 1.5)
            self.assertEqual(mine["boundary_excluded_nodes_excluded"], ref["excluded_count"])
            if ref["all_excluded"]:
                self.assertEqual(mine["boundary_excluded_status"], "all_excluded")
            else:
                self.assertEqual(mine["boundary_excluded_max_peeq_node"], ref["peak_clean_node"])
                self.assertEqual(mine["boundary_excluded_max_peeq"], ref["peak_clean"])


class ReportFile(unittest.TestCase):
    def test_second_file_is_written_and_the_first_is_not_touched(self):
        record = clean_peeq.compute_boundary_peeq(line_model(), {"A": [1]}, [{"target": "A"}], 1.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = clean_peeq.write_boundary_report(record, Path(tmp) / "results")
            self.assertEqual(path, run_layout.plasticity_boundary_report_file(Path(tmp) / "results"))
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), record)
            self.assertFalse(run_layout.plasticity_report_file(Path(tmp) / "results").exists())
            self.assertNotEqual(path.name, run_layout.plasticity_report_file(Path(tmp)).name)


class GuardedWrite(unittest.TestCase):
    """CRITIC_2 F7: what run.py calls must never raise for this report-only figure."""

    def test_malformed_constraint_is_recorded_as_unavailable_not_raised(self):
        # No "target" key: compute_boundary_peeq itself raises KeyError on this.
        with self.assertRaises(KeyError):
            clean_peeq.compute_boundary_peeq(line_model(), {"A": [1]}, [{"dof": [1]}], 1.0)
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp) / "results"
            record = clean_peeq.compute_and_write_boundary_peeq(
                line_model(), {"A": [1]}, [{"dof": [1]}], 1.0, results)
            self.assertEqual(record["boundary_excluded_status"], "unavailable")
            self.assertIn("KeyError", record["boundary_excluded_reason"])
            self.assertIsNone(record["boundary_excluded_max_peeq"])
            saved = json.loads(run_layout.plasticity_boundary_report_file(results)
                               .read_text(encoding="utf-8"))
            self.assertEqual(saved, record)

    def test_stand_in_that_raises_does_not_end_the_run(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(clean_peeq, "compute_boundary_peeq",
                                  side_effect=RuntimeError("boom")):
            record = clean_peeq.compute_and_write_boundary_peeq(
                line_model(), {"A": [1]}, [{"target": "A"}], 1.0, Path(tmp))
        self.assertEqual(record["boundary_excluded_status"], "unavailable")
        self.assertIn("RuntimeError: boom", record["boundary_excluded_reason"])

    def test_unwritable_target_is_recorded_and_does_not_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            blocker = Path(tmp) / "results"
            blocker.write_text("a file where the folder should be", encoding="utf-8")
            record = clean_peeq.compute_and_write_boundary_peeq(
                line_model(), {"A": [1]}, [{"target": "A"}], 1.0, blocker)
        self.assertEqual(record["boundary_excluded_status"], "unavailable")
        self.assertIn("could not be written", record["boundary_excluded_reason"])

    def test_normal_case_equals_compute_then_write(self):
        direct = clean_peeq.compute_boundary_peeq(line_model(), {"A": [1]}, [{"target": "A"}], 1.0)
        with tempfile.TemporaryDirectory() as tmp:
            record = clean_peeq.compute_and_write_boundary_peeq(
                line_model(), {"A": [1]}, [{"target": "A"}], 1.0, Path(tmp))
        self.assertEqual(record, direct)


if __name__ == "__main__":
    unittest.main()
