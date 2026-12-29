"""
G6.5.5.a: the report page and plots of a convergence study (tools/convergence.py:
generate_convergence_plots, watched_plot_data, watched_plot_names, watched_plot_key,
touches_condition, shown_extrapolation, band_limits, study_verdict_texts; viewing/report_writer.py:
_data_convergence, _html_convergence). One plot per watched quantity (value against node count),
the report headline from the menu's verdict block (one decision with --json), a part per watched
quantity on the page and in the data file, the stored stop line of an --auto study, and the gate
that never shows an extrapolated value or band for a stress at a boundary condition.

NO mesher and NO solver: the fail-closed stand-ins of tests/test_converge_allow_g652c.py (TET 10, 5,
2.5 mm; HEX-A the same sizes, all three counts raised on the last step; HEX-B 20, 10, 5 mm, the last
step along the length only), of tests/test_converge_auto_g652f.py (--auto) and the zero case H0 of
tests/test_verdict_zero_g652b2.py. Rows P1-P7 of the leaf's PLAN.md; P7 compares with the section
the parent commit faafdf4 gave (tests/golden_g655a_p7.json).

Run with:
    python -m unittest tests.test_convergence_report_g655a -v
"""

import html
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core import run_layout
from tests import test_converge_allow_g652c as g652c
from tests import test_converge_auto_g652f as g652f
from tests import test_verdict_zero_g652b2 as g652b2
from tools import convergence
from viewing import report_writer

WATCH = "disp:LOAD,reaction:FIXED,mises:FIXED"
QUANTITIES = WATCH.split(",")
GOLDEN = Path(__file__).with_name("golden_g655a_p7.json")
# the page's headline block (the normalising rule of P7 drops it, with the line break after it)
VERDICT_BLOCK = re.compile(r'<div class="verdicts">(?:<div class="check (?:pass|warn|fail)">'
                           r'[^<]*</div>)*</div>\n')
DROPPED = ("verdict_lines", "verdicts", "displacement_converged")
WORDS = {"converged": True, "not_settled": False}


def data_file(section: dict) -> dict:
    """The section as the report data file holds it (write_report: json.dumps, default=str)."""
    return json.loads(json.dumps(section, indent=2, default=str))


def unwrapped(lines: list[str]) -> list[str]:
    """The menu's verdict block joined back to one text per line (continuations: 6 spaces)."""
    texts: list[str] = []
    for line in lines:
        if line.startswith(" " * 6):
            texts[-1] += " " + line.strip()
        else:
            texts.append(line.strip())
    return texts


def by_quantity(entries: list[dict]) -> dict:
    return {entry["quantity"]: entry for entry in entries}


class Studies(g652c.Workspace):

    def study(self, name: str, watch=(WATCH,), allow=()):
        body, project, doors = self.json_run(name, list(watch), list(allow))
        self.assertEqual((body["status"], body["exit_code"]), ("ok", 0), body["message"])
        self.assertEqual(len(doors.solves()), 3)
        return body, run_layout.run_root(project, g652c.STUDIES[name][0])


class P1P2Plots(Studies):
    """P1 (TET) and P2 (HEX-A, HEX-B): one PNG per watched quantity, named in the manifest's plots
    (relative path), its plot data x = the records' node counts, y = the rows' values."""

    def check(self, name: str):
        body, run_dir = self.study(name)
        manifest = body["manifest"]
        plots, records = manifest["plots"], manifest["records"]
        self.assertEqual(sorted(plots), sorted(["displacement", "stress"]
                                               + [f"watched:{q}" for q in QUANTITIES]))
        names = convergence.watched_plot_names(manifest["watched"])
        section = report_writer._data_convergence(run_dir)
        shown = by_quantity(section["data"]["watched"])
        for entry in manifest["watched"]:
            with self.subTest(study=name, quantity=entry["quantity"]):
                relative = plots[convergence.watched_plot_key(entry["quantity"])]
                self.assertEqual(relative, "studies/convergence/" + names[entry["quantity"]])
                self.assertNotIn(":", Path(relative).name)
                self.assertTrue((run_dir / relative).read_bytes().startswith(b"\x89PNG"))
                data = convergence.watched_plot_data(entry)
                self.assertEqual(data["x"], [record["nodes"] for record in records])
                self.assertEqual(data["y"], [row["value"] for row in entry["rows"]])
                estimate = convergence.shown_extrapolation(entry)
                self.assertEqual(data["estimate"], estimate and estimate["extrapolated_value"])
                self.assertEqual(data["band"], convergence.band_limits(estimate))
                self.assertEqual(shown[entry["quantity"]]["plot_path"], "../" + relative)
        return body, section

    def test_p1_tet(self):
        body, _ = self.check("TET")
        watched = by_quantity(body["manifest"]["watched"])
        # the stand-in series of disp:LOAD gives an estimate with a band: it is drawn
        data = convergence.watched_plot_data(watched["disp:LOAD"])
        self.assertIsNotNone(data["estimate"])
        self.assertIsNotNone(data["band"])
        self.assertIs(convergence.watched_plot_data(watched["mises:FIXED"])["touches"], True)

    def test_p2_hex_a(self):
        self.check("HEX-A")

    def test_p2_hex_b_not_established(self):
        body, section = self.check("HEX-B")
        self.assertEqual(body["displacement_verdict"], "not_established")
        self.assertTrue(section["data"]["verdict_lines"][0].startswith(
            "Largest displacement: CONVERGENCE NOT ESTABLISHED: "), section["data"]["verdict_lines"])
        self.assertIsNone(section["data"]["displacement_converged"])

    def test_file_names_are_legal_and_distinct(self):
        entries = [{"kind": "mises", "tag": "Fix", "quantity": "mises:Fix"},
                   {"kind": "mises", "tag": "FIX", "quantity": "mises:FIX"},
                   {"kind": "disp", "tag": "a:b c", "quantity": "disp:a:b c"}]
        self.assertEqual(convergence.watched_plot_names(entries),
                         {"mises:Fix": "convergence_watch_mises_Fix.png",
                          "mises:FIX": "convergence_watch_mises_FIX_2.png",
                          "disp:a:b c": "convergence_watch_disp_a-b-c.png"})

    def test_the_study_plots_read_the_estimates_they_are_given(self):
        """D3: the dashed line and the band of the displacement and stress plots are the given
        objects; nothing is extrapolated while drawing (both doors of the arithmetic raise)."""
        records = [{"element_size": s, "nodes": n, "max_displacement": v, "peak_mises": 10 * v,
                    "peak_on_boundaries": []} for s, n, v in ((10.0, 100, 4.0), (5.0, 800, 4.1))]
        given = {"extrapolated_value": 4.2, "finest_value": 4.1, "gci_fine": 0.01}
        with tempfile.TemporaryDirectory(dir=g652c.g652a._scratch()) as folder, \
                mock.patch("tools.convergence.extrapolate_with_reason", side_effect=AssertionError), \
                mock.patch("tools.convergence.richardson_extrapolate", side_effect=AssertionError):
            paths = convergence.generate_convergence_plots(records, Path(folder), given, given)
            self.assertEqual(sorted(paths), ["displacement", "stress"])
            self.assertTrue(all(path.is_file() for path in paths.values()))


class P3Auto(g652f.Case):
    """P3: an --auto stand-in study of two steps: the page and the data file hold the stop line
    auto_stop_head(manifest["auto"]), and the held line, as the menu's ended line has them."""

    def test_p3_stop_line(self):
        from cli import _auto_ended_line

        self.base_results()
        body = g652f.json_door(self.project, ["--auto", "--max-steps", "2"], g652f.Auto())
        self.assertEqual((body["status"], body["auto"]["stop"], body["auto"]["steps"]),
                         ("ok", "max_steps", 2), body["message"])
        manifest = convergence.read_study_record(self.base_dir)
        auto = manifest["auto"]
        head = convergence.auto_stop_head(auto)
        held = convergence.auto_held_text(auto, manifest["records"], None,
                                          auto["limits"][convergence.STOP_RULE_DISPLACEMENT])
        section = data_file(report_writer._data_convergence(self.base_dir))
        self.assertEqual(section["data"]["auto_stop"], head)
        self.assertEqual(section["data"]["auto_held"], held)
        page = report_writer._html_convergence(section)
        self.assertIn(html.escape(f"Stopped: {head} {held}"), page)
        line = _auto_ended_line({"auto": auto, "manifest": manifest}, "refine until settled")
        self.assertIn(f"{head} {held}", line)


class P4Numbers(Studies):
    """P4: a script over the data file: every value, change, estimate and band of the section
    equals the manifest's."""

    def test_p4(self):
        bands = 0
        for name in ("TET", "HEX-A"):
            _, run_dir = self.study(name)
            manifest = convergence.read_study_record(run_dir)
            data = data_file(report_writer._data_convergence(run_dir))["data"]
            records = manifest["records"]
            with self.subTest(study=name):
                self.assertEqual(data["sizes_mm"], [r["element_size"] for r in records])
                self.assertEqual(data["nodes"], [r["nodes"] for r in records])
                self.assertEqual(data["max_displacement_mm"], [r["max_displacement"] for r in records])
                self.assertEqual(data["peak_mises_mpa"], [r["peak_mises"] for r in records])
                for key, unit in (("displacement", "mm"), ("stress", "mpa")):
                    estimate = manifest[f"{key}_extrapolation"]
                    self.assertEqual(data[f"{key}_extrapolated_{unit}"],
                                     estimate and estimate["extrapolated_value"])
                    self.assertEqual(data[f"{key}_percent_from_estimate"],
                                     estimate and estimate["percent_from_estimate"])
                self.assertEqual([e["quantity"] for e in data["watched"]], QUANTITIES)
            for got, entry in zip(data["watched"], manifest["watched"]):
                with self.subTest(study=name, quantity=entry["quantity"]):
                    touches = convergence.touches_condition(entry)
                    self.assertEqual(got["rows"], entry["rows"])
                    for key in ("kind", "tag", "unit", "limit", "verdict", "reason"):
                        self.assertEqual(got[key], entry[key], key)
                    self.assertEqual(got["verdict_line"], convergence.watch_verdict_line(entry))
                    self.assertEqual(got["extrapolation"], None if touches else entry["extrapolation"])
                    band = (None if touches else convergence.band_line(
                        entry["quantity"], entry["extrapolation"], entry["unit"]))
                    self.assertEqual(got["band_line"], band)
                    bands += band is not None
        self.assertGreater(bands, 0)          # the rows are not all empty


def check_one_decision(test: unittest.TestCase, body: dict, run_dir: Path, word):
    """P5: the headline lines are the menu's block unwrapped (head left out), and the two words and
    reasons are those of --json."""
    manifest = convergence.read_study_record(run_dir)
    section = report_writer._data_convergence(run_dir)
    lines = section["data"]["verdict_lines"]
    test.assertEqual(lines, unwrapped(convergence.study_verdict_lines(manifest))[1:])
    test.assertEqual(section["narrative"]["headline"], " ".join(lines))
    for key in ("displacement", "stress"):
        got = section["data"]["verdicts"][key]
        test.assertEqual(got["verdict"], body[f"{key}_verdict"], key)
        test.assertEqual(got["reason"], body.get(f"{key}_verdict_reason"), key)
    test.assertEqual(body["displacement_verdict"], word)
    test.assertEqual(section["data"]["displacement_converged"], WORDS.get(word))
    block = VERDICT_BLOCK.findall(report_writer._html_convergence(section))
    test.assertEqual(len(block), 1)
    for line in lines:
        test.assertIn(html.escape(line), block[0])


class P5OneDecision(Studies):

    def test_tet_converged(self):
        body, run_dir = self.study("TET", watch=())
        check_one_decision(self, body, run_dir, "converged")

    def test_tet_not_settled(self):
        body, run_dir = self.study("TET", watch=(WATCH,), allow=("disp=1",))
        check_one_decision(self, body, run_dir, "not_settled")

    def test_hex_not_established(self):
        body, run_dir = self.study("HEX-B")
        check_one_decision(self, body, run_dir, "not_established")


class P5Zero(g652b2.Case):

    def test_older_value_zero(self):
        body, project = self.door(g652b2.H0, "TET")
        self.assertEqual(body["displacement_verdict_reason"], "zero_value")
        check_one_decision(self, body, run_layout.run_root(project, g652b2.RUN), None)


class P6MustFail(Studies):
    """P6: a stress at a tag that touches a boundary condition never shows an extrapolated value or
    a band, on the page, in the data file or in its plot data, even when the manifest holds one;
    nor does the peak stress whose finest peak sits on a boundary condition."""

    PLANTED = {"extrapolated_value": 101.0, "apparent_order": 2.0, "finest_size": 2.5,
               "finest_value": 100.0, "percent_from_estimate": 0.0099, "e_a21": 0.004,
               "gci_fine": 0.002}

    def plant(self, run_dir: Path, change) -> None:
        path = run_layout.study_manifest_file(run_dir)
        manifest = json.loads(path.read_text(encoding="utf-8"))
        change(manifest)
        path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    def test_p6_watched_stress_at_the_clamp(self):
        _, run_dir = self.study("TET")

        def planted(manifest):
            entry = by_quantity(manifest["watched"])["mises:FIXED"]
            self.assertEqual((entry["verdict"], entry["reason"], entry["condition"]["tag"]),
                             ("not_judged", "touches_condition", "FIXED"))
            entry["extrapolation"], entry["extrapolation_reason"] = dict(self.PLANTED), None

        self.plant(run_dir, planted)
        manifest = convergence.read_study_record(run_dir)
        entry = by_quantity(manifest["watched"])["mises:FIXED"]
        self.assertEqual(entry["extrapolation"]["gci_fine"], 0.002)       # the manifest holds one
        section = data_file(report_writer._data_convergence(run_dir))
        got = by_quantity(section["data"]["watched"])["mises:FIXED"]
        for key in ("extrapolation", "estimate_line", "band_line"):
            self.assertIsNone(got[key], key)
        self.assertEqual(got["extrapolation_reason"], "touches_condition")
        self.assertIn("shares a node with FIXED", got["condition_line"])
        page = report_writer._html_convergence(section)
        self.assertNotIn("of mises:FIXED:", page)
        self.assertNotIn("101 MPa", page)
        plot = convergence.watched_plot_data(entry)
        self.assertEqual((plot["estimate"], plot["band"], plot["touches"]), (None, None, True))
        # the gate is no blanket: the displacement at the load keeps its value and band
        load = by_quantity(section["data"]["watched"])["disp:LOAD"]
        self.assertIsNotNone(load["band_line"])
        self.assertIn(html.escape(load["band_line"]), page)

    def test_p6_peak_stress_on_a_boundary(self):
        _, run_dir = self.study("TET", watch=())
        self.assertIsNotNone(convergence.read_study_record(run_dir)["stress_extrapolation"])

        def planted(manifest):
            manifest["records"][-1]["peak_on_boundaries"] = ["FIXED"]

        self.plant(run_dir, planted)
        self.assertIsNotNone(convergence.read_study_record(run_dir)["stress_extrapolation"])
        section = data_file(report_writer._data_convergence(run_dir))
        for key in ("stress_extrapolated_mpa", "stress_percent_from_estimate",
                    "stress_apparent_order"):
            self.assertIsNone(section["data"][key], key)
        self.assertNotIn("true converged peak stress", section["narrative"]["detail"])


class P7WithoutWatched(Studies):
    """P7: a study without watched quantities: data file and page as the parent commit faafdf4
    gave them, after dropping the data keys verdict_lines, verdicts, displacement_converged, the
    narrative headline and the page's headline block (the normalising rule of PLAN.md)."""

    def normalised(self, section: dict):
        data = data_file(section)["data"]
        data.pop("created_at")
        for key in DROPPED:
            data.pop(key)
        narrative = dict(section["narrative"])
        narrative.pop("headline")
        page = report_writer._html_convergence(section)
        self.assertEqual(len(VERDICT_BLOCK.findall(page)), 1)
        return data, narrative, VERDICT_BLOCK.sub("", page, count=1)

    def golden(self, name: str):
        golden = json.loads(GOLDEN.read_text(encoding="utf-8"))[name]
        data = dict(golden["data"])
        data.pop("displacement_converged")
        narrative = dict(golden["narrative"])
        narrative.pop("headline")
        return data, narrative, golden["page"]

    def test_p7_tet_m2(self):
        body, section, _ = g652c.m2_study(self.root, [])
        self.assertEqual(body["status"], "ok")
        self.assertEqual(self.normalised(section), self.golden("M2"))

    def test_p7_hex_b(self):
        _, run_dir = self.study("HEX-B", watch=())
        self.assertEqual(self.normalised(report_writer._data_convergence(run_dir)),
                         self.golden("HEX-B"))


if __name__ == "__main__":
    unittest.main()
