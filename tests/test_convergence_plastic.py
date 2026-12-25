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
         mock.patch("meshing.mesh_run_state.load_state", return_value={"element_size": 3.5, "mesher_type": "tet"}):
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
            block = outcome["report"]
            self.assertNotIn("HAS CONVERGED",
                             block[block.index("PLASTIC STRAIN (maximum"):])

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
        self.assertIn("all-node maximum rose 25.00%", report)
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


# The real six-size series of the BUILD_2 study (120 mm tet cantilever): size -> (A, B).
REAL_SIX = {4.0: (0.0156946, 0.0144427), 3.2: (0.0169772, 0.0144580),
            3.0: (0.0165985, 0.0144351), 2.7: (0.0172266, 0.0144764),
            2.5: (0.0177329, 0.0144747), 2.2: (0.0196471, 0.0144901)}


def _real(sizes):
    return {s: REAL_SIX[s] for s in sizes}


class ConvergedWordingNeedsMonotoneShrinkingSeries(unittest.TestCase):
    """CRITIC_2 F1: "HAS CONVERGED" only for a monotone series with non-growing changes."""

    def _texts(self, sizes, values):
        from viewing import report_writer
        with tempfile.TemporaryDirectory() as tmp:
            project = _make_project(Path(tmp))
            report = _study(project, sizes, values=values)["report"]
            section = report_writer._data_convergence(run_layout.run_root(project, BASE_RUN))
            return (report[report.index("PLASTIC STRAIN (maximum"):],
                    section["narrative"]["detail"])

    def test_real_six_sizes_do_not_print_converged(self):
        sizes = [4.0, 3.2, 3.0, 2.7, 2.5, 2.2]
        report, detail = self._texts(sizes, _real(sizes))
        for text in (report, detail):
            self.assertNotIn("HAS CONVERGED", text)
            self.assertIn("convergence is NOT established", text)
            self.assertIn("not monotone", text)
            self.assertIn("successive changes do not shrink", text)
        self.assertIn("+0.106%", report)             # successive changes are listed
        self.assertIn("-0.158%", report)
        self.assertIn("between 2.5 and 2.2 mm", report)
        self.assertIn("between 2.5 and 2.2 mm", detail)

    def test_pre_stated_subset_does_not_print_converged(self):
        sizes = [4.0, 3.2, 2.7, 2.2]
        report, detail = self._texts(sizes, _real(sizes))
        for text in (report, detail):
            self.assertNotIn("HAS CONVERGED", text)
            self.assertIn("convergence is NOT established", text)
        # Monotone rising, but the changes 0.106, 0.127 percent grow: stated as such.
        self.assertIn("successive changes do not shrink", report)
        self.assertNotIn("not monotone", report)

    def _everything(self, sizes, values):
        """Console report, manifest and report_writer data/narrative of one study."""
        from viewing import report_writer
        with tempfile.TemporaryDirectory() as tmp:
            project = _make_project(Path(tmp))
            report = _study(project, sizes, values=values)["report"]
            manifest = _manifest(project)
            section = report_writer._data_convergence(run_layout.run_root(project, BASE_RUN))
            page = report_writer._html_convergence(section)
        return report, manifest, section, page

    def test_pre_stated_subset_prints_no_estimate_G1(self):
        # CRITIC_3 G1: Richardson accepts the subset (its three finest sizes shrink) but the
        # whole-series verdict is "NOT established", so no estimate may appear anywhere.
        sizes = [4.0, 3.2, 2.7, 2.2]
        report, manifest, section, page = self._everything(sizes, _real(sizes))
        richardson = convergence.richardson_extrapolate(
            sizes, [_real(sizes)[s][1] for s in sizes])
        self.assertIsNotNone(richardson)            # the old code would have printed it
        value_text = f"{richardson['extrapolated_value']:.5g}"
        self.assertNotIn("Estimated converged", report)
        self.assertNotIn(value_text, report)
        self.assertIn("No extrapolation of plastic strain was made (convergence not "
                      "established: successive changes do not shrink)", report)
        self.assertIsNone(manifest["peeq_extrapolation"])
        self.assertEqual(manifest["peeq_extrapolation_null_reason"], "convergence_not_established")
        data = section["data"]
        self.assertIsNone(data["peeq_extrapolated"])
        self.assertIsNone(data["peeq_percent_from_estimate"])
        self.assertEqual(data["peeq_extrapolation_null_reason"], "convergence_not_established")
        for text in (section["narrative"]["detail"], page):
            self.assertNotIn("Estimated converged", text)
            self.assertNotIn(value_text, text)

    def test_real_six_sizes_print_no_estimate_G1(self):
        sizes = [4.0, 3.2, 3.0, 2.7, 2.5, 2.2]
        report, manifest, section, page = self._everything(sizes, _real(sizes))
        self.assertNotIn("Estimated converged", report)
        self.assertIn("No extrapolation of plastic strain was made", report)
        self.assertIsNone(manifest["peeq_extrapolation"])
        self.assertIsNotNone(manifest["peeq_extrapolation_null_reason"])
        self.assertIsNone(section["data"]["peeq_extrapolated"])
        self.assertIsNone(section["data"]["peeq_percent_from_estimate"])
        for text in (section["narrative"]["detail"], page):
            self.assertNotIn("Estimated converged", text)

    def test_not_settled_series_prints_no_estimate_G1(self):
        values = {5.0: (0.01, 0.0100), 4.0: (0.02, 0.0130), 3.0: (0.03, 0.0150),
                  2.5: (0.04, 0.0160)}
        records = [{"element_size": s, "run_name": f"r/{s}", "nodes": 1, "max_displacement": 1.0,
                    "peak_mises": None, "peak_node": None, "peak_on_boundaries": None,
                    "max_peeq": a, "peeq_clean": b, "peeq_clean_status": "ok",
                    "plastic_state": "yielded"} for s, (a, b) in values.items()]
        self.assertEqual(convergence.peeq_extrapolation(records),
                         (None, "convergence_not_established"))
        self.assertIn("convergence not established: the last change of 6.67% exceeds the "
                      "threshold of 5%", convergence.build_report(records))

    def test_saved_manifest_estimate_is_gated_on_verdict_H1(self):
        # CRITIC_4 H1: a manifest written by earlier code may hold an estimate next to a
        # verdict that is not "converged"; the report data must not pass it through.
        from viewing import report_writer
        sizes = [4.0, 3.2, 2.7, 2.2]                 # the pre-stated subset: not established
        with tempfile.TemporaryDirectory() as tmp:
            project = _make_project(Path(tmp))
            _study(project, sizes, values=_real(sizes))
            path = run_layout.study_manifest_file(run_layout.run_root(project, BASE_RUN))
            manifest = json.loads(path.read_text())
            manifest["peeq_extrapolation"] = {"extrapolated_value": 0.123,
                                              "percent_from_estimate": 0.01}
            manifest["peeq_extrapolation_null_reason"] = None
            path.write_text(json.dumps(manifest))
            data = report_writer._data_convergence(
                run_layout.run_root(project, BASE_RUN))["data"]
        self.assertIsNone(data["peeq_extrapolated"])
        self.assertIsNone(data["peeq_percent_from_estimate"])
        self.assertIsNotNone(data["peeq_extrapolation_null_reason"])

    def test_monotone_shrinking_series_keeps_its_estimate_G1(self):
        report, manifest, section, page = self._everything([5.0, 4.0, 3.0, 2.5], CONVERGING_B)
        self.assertIn("Estimated converged peak plastic strain away from constraints", report)
        self.assertIsNotNone(manifest["peeq_extrapolation"])
        self.assertIsNone(manifest["peeq_extrapolation_null_reason"])
        self.assertEqual(section["data"]["peeq_extrapolated"],
                         manifest["peeq_extrapolation"]["extrapolated_value"])
        self.assertIsNotNone(section["data"]["peeq_percent_from_estimate"])

    def test_monotone_shrinking_series_still_prints_converged(self):
        report, detail = self._texts([5.0, 4.0, 3.0, 2.5], CONVERGING_B)
        self.assertIn("HAS CONVERGED, moving 0.96% on the last refinement (between 3 and 2.5 mm",
                      report)
        self.assertIn("HAS CONVERGED", detail)
        self.assertNotIn("NOT established", report)

    def test_two_sizes_cannot_be_called_converged_C1(self):
        values = {5.0: (0.0100, 0.0100), 4.0: (0.0125, 0.0101)}      # one change, 1 percent
        report, detail = self._texts([5.0, 4.0], values)
        for text in (report, detail):
            self.assertNotIn("HAS CONVERGED", text)
            self.assertIn("only two sizes: no trend can be judged", text)

    def test_last_change_beyond_threshold_is_not_settled_not_converged(self):
        values = {5.0: (0.01, 0.0100), 4.0: (0.02, 0.0110), 3.0: (0.03, 0.0120)}
        report, detail = self._texts([5.0, 4.0, 3.0], values)
        self.assertIn("HAS NOT SETTLED", report)
        self.assertNotIn("HAS CONVERGED", detail)


class AllNodeWording(unittest.TestCase):
    """CRITIC_2 F2 and F3."""

    def _report(self, a_values):
        values = {s: (a, 0.0100) for s, a in zip((5.0, 4.0, 3.0), a_values)}
        with tempfile.TemporaryDirectory() as tmp:
            project = _make_project(Path(tmp))
            outcome = _study(project, [5.0, 4.0, 3.0], values=values)
            from viewing import report_writer
            detail = report_writer._data_convergence(
                run_layout.run_root(project, BASE_RUN))["narrative"]["detail"]
            return outcome["report"], detail

    def test_rise_prints_the_keep_rising_caution(self):
        report, _ = self._report([0.010, 0.012, 0.016])
        self.assertIn("rose 33.33% on the last refinement (between 4 and 3 mm)", report)
        self.assertIn("expected to keep rising", report)

    def test_fall_prints_a_different_sentence(self):
        report, _ = self._report([0.020, 0.016, 0.012])
        self.assertNotIn("expected to keep rising", report)
        self.assertIn("fell 25.00% on the last refinement (between 4 and 3 mm)", report)
        self.assertNotIn("rose", report.split("all-node")[-1])

    def test_small_last_step_after_a_rise_gets_a_note_not_a_verdict(self):
        report, _ = self._report([0.010, 0.016, 0.0161])
        self.assertNotIn("expected to keep rising", report)
        self.assertIn("Note (not a verdict): over the whole series the all-node maximum rose "
                      "61.00% from 5 to 3 mm", report)

    def test_report_sentence_is_conditional_on_measured_movement(self):
        _, detail = self._report([0.0100, 0.0100, 0.0100])
        self.assertIn("changed +0.00% between 4 and 3 mm", detail)
        self.assertIn("may not converge", detail)
        self.assertNotIn("is not expected to converge", detail)
        _, detail = self._report([0.010, 0.012, 0.016])
        self.assertIn("changed +33.33% between 4 and 3 mm and +60.00% from 5 to 3 mm", detail)


class LastRefinementNamesItsSizes(unittest.TestCase):
    """CRITIC_2 F4: a size with no usable value is not silently spanned."""

    def test_unavailable_middle_size_is_not_spanned(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = _make_project(Path(tmp))
            report = _study(project, [5.0, 4.0, 3.0, 2.5],
                            boundary_status={3.0: "unavailable"})["report"]
        block = report[report.index("PLASTIC STRAIN (maximum"):]
        self.assertNotIn("HAS CONVERGED", block)
        self.assertNotIn("moving", block)
        self.assertIn("NOT ASSESSED between 3 and 2.5 mm: the 3 mm size has no usable value",
                      report)

    def test_report_writer_not_assessed_sentence_names_the_reason_C4(self):
        from viewing import report_writer
        with tempfile.TemporaryDirectory() as tmp:
            project = _make_project(Path(tmp))
            _study(project, [5.0, 4.0, 3.0, 2.5], boundary_status={3.0: "unavailable"})
            detail = report_writer._data_convergence(
                run_layout.run_root(project, BASE_RUN))["narrative"]["detail"]
        self.assertIn("NOT ASSESSED for the last two sizes (between 3 and 2.5 mm: the 3 mm size "
                      "has no usable value (unavailable))", detail)

    def test_finest_size_unavailable_is_not_assessed(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = _make_project(Path(tmp))
            report = _study(project, [5.0, 4.0, 3.0],
                            boundary_status={3.0: "all_excluded"})["report"]
        self.assertIn("NOT ASSESSED at the finest size (all_excluded", report)


class MixedPlasticAndNonPlasticRecords(unittest.TestCase):
    """CRITIC_2 F5."""

    def _plastic(self, size):
        return {"element_size": size, "run_name": f"r/{size}", "nodes": 100,
                "max_displacement": 10.0, "peak_mises": None, "peak_node": None,
                "peak_on_boundaries": None, "max_peeq": 0.01, "peeq_clean": 0.009 + size / 1e4,
                "peeq_clean_status": "ok", "plastic_state": "yielded"}

    def test_extrapolation_is_blocked_with_a_named_reason(self):
        old = {"element_size": 5.0, "run_name": "r/5", "nodes": 100, "max_displacement": 10.0,
               "peak_mises": None, "peak_node": None, "peak_on_boundaries": None}
        records = [old, self._plastic(4.0), self._plastic(3.0), self._plastic(2.5)]
        estimate, reason = convergence.peeq_extrapolation(records)
        self.assertIsNone(estimate)
        self.assertEqual(reason, "mixed_plastic_and_non_plastic_records")
        # The same three plastic records alone are accepted by the guard's other clauses.
        self.assertNotEqual(convergence.peeq_extrapolation(records[1:])[1],
                            "mixed_plastic_and_non_plastic_records")
        self.assertIn("mixed_plastic_and_non_plastic_records", convergence.build_report(records))
