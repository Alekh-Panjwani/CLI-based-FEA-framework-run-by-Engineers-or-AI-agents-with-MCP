"""
Unit tests for the plastic-strain side of tools/convergence.py: the record keys read
from a child's own report files, the table and verdict text, the third plot, the
extrapolation guard, and the failed-entry reason. run.run(), the mesh build and the
base run's mesh state are replaced by stand-ins (as in test_convergence_exit_code), so
no solver is involved: each stand-in solve writes a minimal parsed_results.npz and, for
a plastic child, the two report files run.py would write.

Whether the boundary-excluded PEEQ really converges is a MEASUREMENT on a real study,
not something these tests can show. The 5 percent threshold is PROVISIONAL.

Run with:
    python -m unittest tests.test_convergence_plastic -v
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from core import run_layout
from tests import _project_builder as builder
from tools import convergence

BASE_RUN = "base"

# size -> (all-node max PEEQ, boundary-excluded max PEEQ)
CONVERGING_B = {5.0: (0.0100, 0.0090), 4.0: (0.0125, 0.0100), 3.0: (0.0160, 0.0104),
                2.5: (0.0200, 0.0105)}


def _make_project(root: Path) -> Path:
    project = root / "proj"
    run_dir = run_layout.run_root(project, BASE_RUN)
    run_dir.mkdir(parents=True)
    run_layout.config_file(run_dir).write_text('MATERIAL = "ss304"\n', encoding="utf-8")
    builder.install_tags(run_dir)
    return project


def _fake_run(exit_codes=None, values=None, plastic=True, state=None, passed=None,
              boundary_status=None, write_boundary=True):
    exit_codes = exit_codes or {}
    values = values or CONVERGING_B
    boundary_status = boundary_status or {}
    state = state or {}
    passed = passed or {}

    def fake(project_dir, run_name, export_vtu=True, verbose=False, quiet=False):
        size = run_layout.child_size(run_name)
        results = run_layout.results_dir(run_layout.run_root(Path(project_dir), run_name))
        run_layout.raw_of_results(results).mkdir(parents=True, exist_ok=True)
        nodes = int(1000 / size)
        np.savez(run_layout.parsed_results_file(results),
                 node_ids=np.arange(nodes), disp_magnitude=np.full(nodes, 10.0 + 1.0 / size))
        if plastic:
            a, b = values[size]
            this_state = state.get(size, "yielded")
            run_layout.plasticity_report_file(results).write_text(json.dumps({
                "state": this_state, "passed": passed.get(size, this_state in ("elastic", "yielded")),
                "max_peeq": a, "curve_limit_peeq": 0.4}), encoding="utf-8")
            if write_boundary:
                status = boundary_status.get(size, "ok")
                run_layout.plasticity_boundary_report_file(results).write_text(json.dumps({
                    "boundary_excluded_status": status,
                    "boundary_excluded_reason": None if status == "ok" else "because",
                    "boundary_excluded_max_peeq": b if status == "ok" else None,
                    "boundary_excluded_max_peeq_node": 7 if status == "ok" else None,
                }), encoding="utf-8")
        return exit_codes.get(size, 0)
    return fake


def _study(project, sizes, **kwargs):
    with mock.patch("run.run", side_effect=_fake_run(**kwargs)), \
         mock.patch("tools.mesh_menu.build_run_mesh"), \
         mock.patch("meshing.mesh_run_state.load_state", return_value={"element_size": 3.5}):
        return convergence.run_convergence_study(project, BASE_RUN, sizes)


def _manifest(project):
    return json.loads(run_layout.study_manifest_file(run_layout.run_root(project, BASE_RUN)).read_text())


class PlasticRecordsAndGuard(unittest.TestCase):

    def test_plastic_records_carry_the_new_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = _make_project(Path(tmp))
            _study(project, [5.0, 4.0, 3.0, 2.5])
            manifest = _manifest(project)
            record = manifest["records"][0]          # coarsest first: 5 mm
            self.assertEqual(record["max_peeq"], 0.0100)
            self.assertEqual(record["peeq_clean"], 0.0090)
            self.assertEqual(record["peeq_clean_node"], 7)
            self.assertEqual(record["peeq_clean_status"], "ok")
            self.assertEqual(record["plastic_state"], "yielded")
            self.assertIn("peeq", manifest["plots"])
            self.assertTrue((run_layout.run_root(project, BASE_RUN)
                             / manifest["plots"]["peeq"]).is_file())
            self.assertIn("peeq_extrapolation", manifest)

    def test_extrapolation_uses_only_the_boundary_excluded_series(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = _make_project(Path(tmp))
            _study(project, [5.0, 4.0, 3.0, 2.5])
            manifest = _manifest(project)
            expected = convergence.richardson_extrapolate(
                [5.0, 4.0, 3.0, 2.5], [0.0090, 0.0100, 0.0104, 0.0105])
            self.assertIsNotNone(expected)
            self.assertEqual(manifest["peeq_extrapolation"], expected)
            self.assertIsNone(manifest["peeq_extrapolation_null_reason"])
            # No key anywhere extrapolates the all-node series.
            self.assertFalse([k for k in manifest if "all" in k and "extrap" in k])

    def test_all_node_series_is_never_extrapolated_even_when_it_looks_convergent(self):
        values = {5.0: (0.0100, 0.0100), 4.0: (0.0150, 0.0101), 3.0: (0.0180, 0.0102),
                  2.5: (0.0190, 0.0103)}                    # A converging, B flat-ish
        with tempfile.TemporaryDirectory() as tmp:
            project = _make_project(Path(tmp))
            _study(project, [5.0, 4.0, 3.0, 2.5], values=values)
            estimate = _manifest(project)["peeq_extrapolation"]
            b_only = convergence.richardson_extrapolate([5.0, 4.0, 3.0, 2.5],
                                                        [0.0100, 0.0101, 0.0102, 0.0103])
            self.assertEqual(estimate, b_only)

    def test_unavailable_size_blocks_the_extrapolation_and_is_stated(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = _make_project(Path(tmp))
            outcome = _study(project, [5.0, 4.0, 3.0, 2.5], boundary_status={4.0: "unavailable"})
            manifest = _manifest(project)
            self.assertIsNone(manifest["peeq_extrapolation"])
            self.assertEqual(manifest["peeq_extrapolation_null_reason"], "not_ok_status")
            record = [r for r in manifest["records"] if r["element_size"] == 4.0][0]
            self.assertIsNone(record["peeq_clean"])
            self.assertEqual(record["peeq_clean_status"], "unavailable")
            self.assertEqual(record["peeq_clean_reason"], "because")
            self.assertIn("n/a (unavailable)", outcome["report"])

    def test_finest_size_not_assessed_is_said_in_the_verdict(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = _make_project(Path(tmp))
            outcome = _study(project, [5.0, 4.0, 3.0], boundary_status={3.0: "all_excluded"})
            self.assertIn("WAS NOT ASSESSED at the finest size (all_excluded: because)",
                          outcome["report"])
            self.assertNotIn("HAS CONVERGED", outcome["report"].split("PLASTIC STRAIN")[1])

    def test_missing_boundary_file_is_not_recorded_never_ok(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = _make_project(Path(tmp))
            outcome = _study(project, [5.0, 4.0, 3.0], write_boundary=False)
            record = _manifest(project)["records"][0]
            self.assertEqual(record["peeq_clean_status"], "not_recorded")
            self.assertIsNone(record["peeq_clean"])
            self.assertIsNone(_manifest(project)["peeq_extrapolation"])
            self.assertIn("not_recorded", outcome["report"])

    def test_two_sizes_give_no_estimate(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = _make_project(Path(tmp))
            _study(project, [5.0, 4.0])
            manifest = _manifest(project)
            self.assertIsNone(manifest["peeq_extrapolation"])
            self.assertEqual(manifest["peeq_extrapolation_null_reason"], "fewer_than_three")

    def test_diverging_boundary_series_gets_no_estimate(self):
        values = {5.0: (0.01, 0.0100), 4.0: (0.02, 0.0110), 3.0: (0.03, 0.0130),
                  2.5: (0.05, 0.0170)}                      # differences grow: no estimate
        with tempfile.TemporaryDirectory() as tmp:
            project = _make_project(Path(tmp))
            outcome = _study(project, [5.0, 4.0, 3.0, 2.5], values=values)
            manifest = _manifest(project)
            self.assertIsNone(manifest["peeq_extrapolation"])
            self.assertEqual(manifest["peeq_extrapolation_null_reason"], "not_monotone")
            self.assertIn("HAS NOT SETTLED", outcome["report"])

    def test_table_and_verdict_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = _make_project(Path(tmp))
            report = _study(project, [5.0, 4.0, 3.0, 2.5])["report"]
        self.assertIn("PLASTIC STRAIN (maximum equivalent plastic strain, PEEQ)", report)
        self.assertIn("away from constraints", report)
        # B moved (0.0105 - 0.0104) / 0.0104 = 0.96 percent: converged under 5 percent.
        self.assertIn("PEAK PLASTIC STRAIN (away from constraints) HAS CONVERGED, moving 0.96%",
                      report)
        # A moved 25 percent: the all-node maximum is flagged as not to be quoted.
        self.assertIn("all-node maximum moved 25.00%", report)
        self.assertIn("must not be quoted", report)
        self.assertIn("PROVISIONAL", report)
        self.assertIn("one cantilever geometry only", report)

    def test_plot_is_a_plastic_only_third_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = _make_project(Path(tmp))
            plots = _study(project, [5.0, 4.0, 3.0])["plots"]
            self.assertIn("peeq", plots)
            self.assertEqual(plots["peeq"].name, "convergence_peeq.png")


class ElasticStudyIsUnchanged(unittest.TestCase):

    def test_elastic_children_add_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = _make_project(Path(tmp))
            outcome = _study(project, [5.0, 4.0, 3.0], plastic=False)
            manifest = _manifest(project)
            self.assertNotIn("peeq", manifest["plots"])
            self.assertNotIn("peeq_extrapolation", manifest)
            self.assertNotIn("peeq_extrapolation_null_reason", manifest)
            for record in manifest["records"]:
                self.assertEqual(sorted(record), ["element_size", "max_displacement", "nodes",
                                                  "peak_mises", "peak_node", "peak_on_boundaries",
                                                  "run_name"])
            self.assertNotIn("PLASTIC", outcome["report"])

    def test_a_manifest_from_before_the_change_still_reports(self):
        records = [{"element_size": s, "run_name": f"r/{s}", "nodes": 100,
                    "max_displacement": 10.0 + 1.0 / s, "peak_mises": None, "peak_node": None,
                    "peak_on_boundaries": None} for s in (5.0, 4.0, 3.0)]
        self.assertNotIn("PLASTIC", convergence.build_report(records))

    def test_mixed_records_do_not_crash(self):
        records = [{"element_size": 5.0, "run_name": "r/5", "nodes": 100, "max_displacement": 10.2,
                    "peak_mises": None, "peak_node": None, "peak_on_boundaries": None},
                   {"element_size": 4.0, "run_name": "r/4", "nodes": 200, "max_displacement": 10.25,
                    "peak_mises": None, "peak_node": None, "peak_on_boundaries": None,
                    "max_peeq": 0.01, "peeq_clean": 0.009, "peeq_clean_status": "ok",
                    "plastic_state": "yielded"}]
        text = convergence.build_report(records)
        self.assertIn("not recorded", text)


class ReportSection(unittest.TestCase):
    """viewing/report_writer's convergence section reads the manifest back."""

    def test_plastic_study_adds_peeq_data_and_html(self):
        from viewing import report_writer
        with tempfile.TemporaryDirectory() as tmp:
            project = _make_project(Path(tmp))
            _study(project, [5.0, 4.0, 3.0, 2.5], boundary_status={4.0: "unavailable"})
            run_dir = run_layout.run_root(project, BASE_RUN)
            section = report_writer._data_convergence(run_dir)
            data = section["data"]
            self.assertEqual(data["peeq_all_node"], [0.0100, 0.0125, 0.0160, 0.0200])
            self.assertEqual(data["peeq_away_from_constraints"], [0.0090, None, 0.0104, 0.0105])
            self.assertEqual(data["peeq_away_status"], ["ok", "unavailable", "ok", "ok"])
            self.assertEqual(data["peeq_extrapolation_null_reason"], "not_ok_status")
            self.assertTrue(data["peeq_plot_path"].endswith("convergence_peeq.png"))
            self.assertIn("PROVISIONAL", section["narrative"]["detail"])
            page = report_writer._html_convergence(section)
            self.assertIn("Max PEEQ, away from constraints", page)
            self.assertIn("n/a (unavailable)", page)
            self.assertIn("convergence_peeq.png", page)

    def test_elastic_study_report_data_has_no_peeq_keys(self):
        from viewing import report_writer
        with tempfile.TemporaryDirectory() as tmp:
            project = _make_project(Path(tmp))
            _study(project, [5.0, 4.0, 3.0], plastic=False)
            section = report_writer._data_convergence(run_layout.run_root(project, BASE_RUN))
            self.assertFalse([k for k in section["data"] if "peeq" in k or "plastic" in k])
            self.assertNotIn("Plastic", section["narrative"]["detail"])
            self.assertNotIn("PEEQ", report_writer._html_convergence(section))


class FailedEntryReason(unittest.TestCase):

    def test_invalid_plastic_result_gets_a_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = _make_project(Path(tmp))
            outcome = _study(project, [5.0, 4.0, 3.0], exit_codes={4.0: 2},
                             state={4.0: "beyond_curve"}, passed={4.0: False})
            entry = outcome["failed"][0]
            self.assertEqual(entry["exit_code"], 2)
            self.assertIn("plastic state beyond_curve", entry["reason"])
            self.assertIn("all-node max PEEQ 0.0125", entry["reason"])
            self.assertIn("boundary-excluded max PEEQ 0.01", entry["reason"])
            self.assertIn("curve limit 0.4", entry["reason"])
            self.assertIn("Other checks may also have failed", entry["reason"])
            self.assertIn(entry["reason"], convergence.failure_summary(outcome["failed"]))
            # The size is still not recorded (roadmap item 29 is unchanged).
            self.assertEqual([r["element_size"] for r in outcome["records"]], [5.0, 3.0])

    def test_yielded_child_that_failed_for_another_reason_gets_no_plastic_reason(self):
        # NC-2: exit 2 can come from equilibrium, symmetry or validation. A child whose plastic
        # state is "yielded" (passed) must not be blamed on plasticity.
        with tempfile.TemporaryDirectory() as tmp:
            project = _make_project(Path(tmp))
            outcome = _study(project, [5.0, 4.0, 3.0], exit_codes={4.0: 2})
            self.assertEqual(outcome["failed"], [
                {"element_size": 4.0, "run_name": run_layout.child_ref(BASE_RUN, 4), "exit_code": 2}])

    def test_peeq_unavailable_state_gets_a_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = _make_project(Path(tmp))
            outcome = _study(project, [5.0, 4.0, 3.0], exit_codes={4.0: 2},
                             state={4.0: "peeq_unavailable"}, passed={4.0: False},
                             boundary_status={4.0: "unavailable"})
            self.assertIn("plastic state peeq_unavailable", outcome["failed"][0]["reason"])
            self.assertIn("n/a (unavailable)", outcome["failed"][0]["reason"])

    def test_elastic_failure_keeps_the_exact_old_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = _make_project(Path(tmp))
            outcome = _study(project, [5.0, 4.0, 3.0], exit_codes={4.0: 2}, plastic=False)
            self.assertEqual(outcome["failed"], [
                {"element_size": 4.0, "run_name": run_layout.child_ref(BASE_RUN, 4), "exit_code": 2}])


if __name__ == "__main__":
    unittest.main()
