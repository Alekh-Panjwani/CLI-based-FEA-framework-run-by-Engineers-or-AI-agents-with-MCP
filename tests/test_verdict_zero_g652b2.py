"""
G6.5.2.b2: a verdict of the study whose older value of the last refinement is exactly 0 is NO
verdict, at every reader (tools/convergence.py: study_verdict, displacement_verdict,
stress_verdict, build_report, _auto_change_text, _study_body; core/study_json.py: ZERO_VALUE,
VERDICT_REASONS and the keys displacement_verdict_reason / stress_verdict_reason of build_body).
Before, such a verdict read "converged" (on a hex study whose last refinement did not raise all
three counts, "not_established") and the report said it had moved "by 0.00%".

The hand cases of the leaf's plan (PLAN.md H0-H9 and Amendment A1), records coarse -> fine, as
size (mm) -> (largest displacement mm, peak stress MPa):
  H0  disp 3.0, 0.0, 3.9 WITH stress 100, 0.0, 103: TET 6, 5, 4; HEX-L 6, 5, 4 (67x4x4, 80x4x4,
      100x4x4: the last step raises the length count only); HEX-A 5, 3.33, 2.5 (80x4x4, 120x6x6,
      160x8x8: all three directions; the zero then stands at 3.33 mm). Every reader: --json
      (_study_body), the human report, the menu block, the HTML report section, --auto (the stop
      rule and its stop text, on the recorded records) and run-status.
  H1  disp 3.0, 0.0, 3.9; stress 100, 104, 106 (TET)       H2  disp 3.8, 3.9, 3.95; stress 100,
  H3  disp 3.0, 0.0, 0.0 (TET)                                 0.0, 103 (TET)
  H4  the H1 values on HEX-L and HEX-A                     H5  --auto TET, 0 at step 2, 3 steps
  H6  the HTML section of H1 on tet and hex                H7  the menu block of H1 and --json
  H8  run-status of a study job whose stored body is H0's  H9  no reason key where no value is 0
The units of Amendment A2 (build_body) and of the rule itself (study_verdict) close the file.

NO mesher and NO solver. The size runs are the stand-ins of tests/test_menu_verdict_g653a.py
(Series, fail closed: a size that is not in the table raises), with every node but the peak node
at 0 (displacement and von Mises), so that a size whose table value is 0.0 records 0.0 exactly;
the study takes the raw peak (the stand-in results hold no coordinates). --auto uses the stand-ins
of tests/test_converge_auto_g652f.py; run-status reads a stored body with the job's record and
its liveness replaced. Scratch: the folder named by FEA_TEST_SCRATCH when it is set.

Run with:
    python -m unittest tests.test_verdict_zero_g652b2 -v
"""

import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from core import run_job, run_layout, study_json
from tests import test_converge_auto_g652f as g652f
from tests import test_converge_watch_g652a as g652a
from tests import test_menu_verdict_g653a as g653a
from tools import convergence
from viewing import report_writer

RUN = g653a.RUN
ZERO = "zero_value"
DISP_NO = "  DISPLACEMENT: NO VERDICT. Its value at {} mm is zero, so no relative change can be taken."
STRESS_NO = "  PEAK STRESS: NO VERDICT. Its value at {} mm is zero, so no relative change can be taken."
MENU_DISP_NO = ("    Largest displacement: no verdict: its value at {} mm is zero, so no relative "
                "change can be taken.")
MENU_STRESS_NO = "    Peak stress: no verdict: its value at {} mm is zero, so no relative change can be taken."
HEADLINES = ("DISPLACEMENT HAS", "DISPLACEMENT: CONVERGENCE", "PEAK STRESS HAS", "PEAK STRESS: CONVERGENCE")
ADVICE = ("The peak sits on", "IT WILL NEVER SETTLE", "The peak is in open material",
          "Check where the peak is")
# G6.5.5.a: the report headline is the menu's verdict block; its displacement line of a zero
ZERO_HEADLINE = ("Largest displacement: no verdict: its value at {} mm is zero, so no relative "
                 "change can be taken.")

H0 = {6: (3.0, 100.0), 5: (0.0, 0.0), 4: (3.9, 103.0)}
H0_ALL = {5: (3.0, 100.0), 3.33: (0.0, 0.0), 2.5: (3.9, 103.0)}
H1 = {6: (3.0, 100.0), 5: (0.0, 104.0), 4: (3.9, 106.0)}
H1_ALL = {5: (3.0, 100.0), 3.33: (0.0, 104.0), 2.5: (3.9, 106.0)}
H2 = {6: (3.8, 100.0), 5: (3.9, 0.0), 4: (3.95, 103.0)}
H3 = {6: (3.0, 100.0), 5: (0.0, 104.0), 4: (0.0, 106.0)}
STUDIES = {"TET": ("tet", "6,5,4"), "HEX-L": ("hex", "6,5,4"), "HEX-A": ("hex", "5,3.33,2.5")}
DIVISIONS = {"HEX-L": [[67, 4, 4], [80, 4, 4], [100, 4, 4]],
             "HEX-A": [[80, 4, 4], [120, 6, 6], [160, 8, 8]]}
JOB = "job-20261229-120000-0a1b2c"


class Zeros(g653a.Series):
    """The stand-ins of g653a.Series; the solve writes 0 at every node but the peak node (17),
    which holds the table's displacement (as -y) and von Mises stress."""

    def solve(self, project_dir, run_name, export_vtu=True, verbose=False, quiet=False):
        size = self._size(run_name)
        self.calls.append(("solve", size))
        disp, stress = self.table[size]
        vectors = np.zeros((g653a.NODE_COUNT, 3))
        vectors[g653a.PEAK_NODE - 1, 1] = -disp
        mises = np.zeros(g653a.NODE_COUNT)
        mises[g653a.PEAK_NODE - 1] = stress
        results = run_layout.results_dir(run_layout.run_root(Path(project_dir), run_name))
        g652a.write_results(results, np.arange(1, g653a.NODE_COUNT + 1), vectors, mises,
                            g652a.deck_text(lambda k: k, g653a.SETS),
                            run_layout.jobname(project_dir, run_name))
        return 0


class Case(g653a.Workspace):

    def fresh(self, name: str) -> Path:
        return self.base(f"{name}_{len(os.listdir(self.root))}")

    def door(self, table, study: str):
        """--json of a fresh project (the real door, _study_body reached); (body, project). The
        records hold the table's values exactly (a 0.0 included)."""
        mesher, sizes = STUDIES[study]
        project = self.fresh(study)
        doors = Zeros(table, mesher)
        body = g652a.json_door(project, RUN, ["--sizes", sizes], doors)
        self.assertEqual((body["status"], body["exit_code"]), ("ok", 0), body["message"])
        records = body["manifest"]["records"]
        self.assertEqual([(r["max_displacement"], r["peak_mises"]) for r in records],
                         [values for values in table.values()])
        self.assertEqual(len(doors.solves()), 3)
        if mesher == "hex":
            self.assertEqual([r["divisions"] for r in records], DIVISIONS[study])
        return body, project

    def human(self, table, study: str) -> str:
        """The report of the command without --json, on a fresh project (stdout)."""
        mesher, sizes = STUDIES[study]
        code, text = g652a.human_door(self.fresh(study), RUN, ["--sizes", sizes], Zeros(table, mesher))
        self.assertEqual(code, 0)
        return text

    def section(self, project: Path) -> dict:
        return report_writer._data_convergence(run_layout.run_root(project, RUN))

    def assertOnRecord(self, project: Path):
        """H6: the HTML report gives no displacement verdict (as at 06ea551); since G6.5.5.a its
        headline is the menu's verdict block, which opens with the zero line of the displacement
        (the size of the zero as the record holds it)."""
        section = self.section(project)
        self.assertIsNone(section["data"]["displacement_converged"])
        self.assertEqual(section["data"]["verdicts"]["displacement"]["reason"], ZERO)
        manifest = convergence.read_study_record(run_layout.run_root(project, RUN))
        older = manifest["records"][-2]["element_size"]
        self.assertTrue(section["narrative"]["headline"].startswith(
            ZERO_HEADLINE.format(f"{older:g}")), section["narrative"]["headline"])

    def assertWords(self, body, displacement, stress):
        """The two words and the reason keys: a reason exactly beside a null of the zero rule."""
        self.assertEqual((body["displacement_verdict"], body["stress_verdict"]),
                         (displacement[0], stress[0]))
        for key, (_, reason) in (("displacement_verdict_reason", displacement),
                                 ("stress_verdict_reason", stress)):
            if reason is None:
                self.assertNotIn(key, body)
            else:
                self.assertEqual(body[key], reason)


class H0TheDoneTestRow(Case):
    """A1: disp 3.0, 0.0, 3.9 with stress 100, 0.0, 103 at every reader, on tet and hex."""

    def check(self, table, study: str, zero_at: str):
        body, project = self.door(table, study)
        records = body["manifest"]["records"]
        # --json: both null, both reasons, each key right after its verdict
        self.assertWords(body, (None, ZERO), (None, ZERO))
        keys = list(body)
        at = keys.index("displacement_verdict")
        self.assertEqual(keys[at:at + 4], ["displacement_verdict", "displacement_verdict_reason",
                                           "stress_verdict", "stress_verdict_reason"])
        # the human report: two NO VERDICT lines, no percent, no headline word, no advice
        text = self.human(table, study)
        lines = text.splitlines()
        disp_line, stress_line = DISP_NO.format(zero_at), STRESS_NO.format(zero_at)
        self.assertEqual((lines.count(disp_line), lines.count(stress_line)), (1, 1), text)
        self.assertLess(lines.index(disp_line), lines.index(stress_line))
        for line in (disp_line, stress_line):
            self.assertNotIn("%", line)
        for word in HEADLINES:
            self.assertNotIn(word, text)
        after = text[text.index(stress_line):]
        for word in ADVICE:
            self.assertNotIn(word, after)
        self.assertNotIn("Estimated true converged", text)
        # the menu block
        block = g653a.blocks("\n".join(convergence.study_verdict_lines(body["manifest"])) + "\n")[0]
        self.assertEqual(block[1:], [MENU_DISP_NO.format(zero_at), MENU_STRESS_NO.format(zero_at)])
        # the HTML report
        self.assertOnRecord(project)
        # --auto, function level on the recorded records: held, and the stop text has no percent
        judged = convergence.auto_judgement(records, None, convergence.DISPLACEMENT_TOLERANCE)
        self.assertEqual(judged, {"judged": ["displacement"], "held_by": ["displacement"],
                                  "excluded": []})
        auto = {"stop": "max_steps", "steps": 3, "ratio": 1.5, "max_steps": 3,
                "held_by": judged["held_by"], "excluded": [], "predicted_nodes": [1, 2, 3]}
        stop = convergence.auto_stop_text(auto, "", records, None,
                                          convergence.DISPLACEMENT_TOLERANCE)
        self.assertIn(f"The study did not settle: displacement has no verdict: its value at "
                      f"{zero_at} mm is zero.", stop)
        self.assertNotIn("%", stop)
        return text

    def test_h0_tet(self):
        self.check(H0, "TET", "5")

    def test_h0_hex_last_step_along_the_length_only(self):
        text = self.check(H0, "HEX-L", "5")
        # W-3: the refinement note stays after the headline, as beside NOT SETTLED
        self.assertIn("  Refined along the length only (80 -> 100 elements, 4 x 4 across in both)",
                      text)

    def test_h0_hex_all_three_directions(self):
        text = self.check(H0_ALL, "HEX-A", "3.33")
        self.assertIn("  Refined in all three directions", text)

    def test_h8_run_status_of_a_study_job(self):
        body, project = self.door(H0, "TET")
        run_dir = run_layout.run_root(project, RUN)
        stored = run_layout.job_result_file(run_dir)
        stored.parent.mkdir(parents=True, exist_ok=True)
        stored.write_text(study_json.dumps(body), encoding="utf-8")
        record = {"job": JOB, "kind": run_job.KIND_STUDY, "sizes": "6,5,4",
                  "started_at": "2026-12-29 12:00:00"}
        with mock.patch.object(run_job, "read_record", return_value=record), \
                mock.patch.object(run_job, "job_alive", return_value="gone"):
            answer = run_job.status(project, RUN)
        self.assertEqual((answer["command"], answer["status"], answer["exit_code"]),
                         ("run-status", "ok", 0), answer["message"])
        self.assertEqual(answer["result"], body)
        self.assertWords(answer["result"], (None, ZERO), (None, ZERO))


class H1toH7(Case):
    """H1-H4 at --json and in the report; H6 on tet and hex; H7 the menu block and --json."""

    def test_h1_tet_zero_displacement(self):
        body, project = self.door(H1, "TET")
        self.assertWords(body, (None, ZERO), ("converged", None))
        lines = convergence.build_report(body["manifest"]["records"]).splitlines()
        self.assertIn(DISP_NO.format("5"), lines)
        self.assertIn("  PEAK STRESS HAS CONVERGED, moving 1.92% on the last refinement.", lines)
        self.assertOnRecord(project)                                    # H6 tet

    def test_h2_tet_zero_stress(self):
        body, project = self.door(H2, "TET")
        self.assertWords(body, ("converged", None), (None, ZERO))
        lines = convergence.build_report(body["manifest"]["records"]).splitlines()
        self.assertIn("  DISPLACEMENT HAS CONVERGED. The last refinement moved it by 1.28%,", lines)
        self.assertIn(STRESS_NO.format("5"), lines)
        self.assertNotIn("PEAK STRESS HAS", "\n".join(lines))

    def test_h3_tet_zero_to_zero(self):
        body, _ = self.door(H3, "TET")
        self.assertWords(body, (None, ZERO), ("converged", None))
        lines = convergence.build_report(body["manifest"]["records"]).splitlines()
        self.assertIn(DISP_NO.format("5"), lines)

    def test_h4_hex_length_only_and_all_directions(self):
        for table, study, zero_at, stress in ((H1, "HEX-L", "5", "not_established"),
                                              (H1_ALL, "HEX-A", "3.33", "converged")):
            with self.subTest(study=study):
                body, project = self.door(table, study)
                self.assertWords(body, (None, ZERO), (stress, None))
                report = convergence.build_report(body["manifest"]["records"])
                self.assertIn(DISP_NO.format(zero_at), report.splitlines())
                self.assertNotIn("DISPLACEMENT: CONVERGENCE NOT ESTABLISHED", report)
                self.assertOnRecord(project)                            # H6 hex

    def test_h7_the_menu_block_and_json_agree(self):
        project = self.fresh("menu")
        series = Zeros(H1, "tet")
        # G6.5.3.c (6c1148d) asks the limits and the watched quantities after the sizes: Enter, Enter
        text = self.menu(project, "1", "6,5,4", "", "", "b", series=series)
        self.assertEqual(series.solves(), [6.0, 5.0, 4.0])
        expected = [g653a.HEAD_TET, MENU_DISP_NO.format("5"),
                    "    Peak stress: CONVERGED: the last refinement (5 -> 4 mm) moved it by 1.92%, "
                    "within the 5% limit (provisional default)."]
        self.assertEqual(g653a.blocks(text), [expected])
        self.assertPrinted(text)
        body = g652a.json_door(self.fresh("twin"), RUN, ["--sizes", "6,5,4"], Zeros(H1, "tet"))
        self.assertSameAsJson(expected, body)
        self.assertWords(body, (None, ZERO), ("converged", None))


class H5Auto(unittest.TestCase):
    """H5 (W-4): --auto TET with the displacement 3.0, 0.0, 3.9 at steps 1-3 and --max-steps 3:
    the step after the zero is held (not settled), and the stop text names the zero."""

    def test_h5_held_after_the_zero(self):
        tmp = tempfile.TemporaryDirectory(dir=g652a._scratch())
        self.addCleanup(tmp.cleanup)
        project = g652f._make_project(Path(tmp.name))
        results = run_layout.results_dir(run_layout.run_root(project, g652f.BASE_RUN))
        run_layout.parsed_results_file(results).parent.mkdir(parents=True, exist_ok=True)
        np.savez(run_layout.parsed_results_file(results), node_ids=np.arange(100))
        steps = {1: 3.0, 2: 0.0, 3: 3.9}
        auto = g652f.Auto(law=lambda h: steps[round(math.log(10 / h) / math.log(1.5))])
        body = g652f.json_door(project, ["--auto", "--max-steps", "3"], auto)
        a = body["auto"]
        self.assertEqual((body["status"], a["stop"], a["steps"], a["held_by"]),
                         ("ok", "max_steps", 3, ["displacement"]), body["message"])
        self.assertEqual([r["max_displacement"] for r in body["manifest"]["records"]], [3.0, 0.0, 3.9])
        self.assertEqual((body["displacement_verdict"], body["displacement_verdict_reason"]),
                         (None, ZERO))
        zero_at = f"{10 / 1.5 ** 2:g}"
        self.assertEqual(zero_at, "4.44444")
        self.assertIn(f"The study did not settle: displacement has no verdict: its value at "
                      f"{zero_at} mm is zero.", body["_stderr"])
        self.assertNotIn("changed 0%", body["_stderr"])


class H9NoZeroUnchanged(Case):
    """H9: a study with no older value of 0 keeps its words and its keys; no reason key."""

    def test_h9_p1_tet(self):
        body, _ = self.door(g653a.P1, "TET")
        self.assertWords(body, ("converged", None), ("not_settled", None))
        self.assertEqual(list(body), ["command", "status", "exit_code", "message", "project", "run",
                                      "sizes", "failed", "manifest_path", "manifest",
                                      "displacement_verdict", "stress_verdict"])


class BuildBody(unittest.TestCase):
    """A2: the reason keys in core/study_json.build_body."""

    COMMON = dict(project="p", run="r", sizes=[6.0, 5.0, 4.0], failed=[], manifest_path="m.json",
                  manifest={})

    def test_the_words(self):
        self.assertEqual((study_json.ZERO_VALUE, study_json.VERDICT_REASONS), (ZERO, (ZERO,)))
        self.assertEqual(study_json.VERDICT_WORDS, ("converged", "not_settled", "not_established"))

    def test_a_reason_beside_a_null_verdict(self):
        body = study_json.build_body("ok", 0, "", **self.COMMON, displacement_verdict=None,
                                     stress_verdict=None, displacement_verdict_reason=ZERO,
                                     stress_verdict_reason=ZERO)
        self.assertEqual(list(body)[-4:], ["displacement_verdict", "displacement_verdict_reason",
                                           "stress_verdict", "stress_verdict_reason"])
        body = study_json.build_body("size_failed", 2, "one failed", project="p", run="r",
                                     sizes=[6.0, 5.0, 4.0], failed=[{"element_size": 4.0}],
                                     manifest_path="m.json", manifest={}, displacement_verdict=None,
                                     stress_verdict="converged", displacement_verdict_reason=ZERO)
        self.assertNotIn("stress_verdict_reason", body)
        self.assertEqual(body["displacement_verdict_reason"], ZERO)

    def test_refused_beside_a_word(self):
        for key in ("displacement_verdict", "stress_verdict"):
            for word in study_json.VERDICT_WORDS:
                with self.subTest(key=key, word=word), self.assertRaises(ValueError) as caught:
                    study_json.build_body("ok", 0, "", **{**self.COMMON, "displacement_verdict": None,
                                                          "stress_verdict": None, key: word,
                                                          f"{key}_reason": ZERO})
                self.assertIn("a reason belongs to a null verdict and only to it", str(caught.exception))

    def test_refused_words_and_places(self):
        for bad in (None, "near_zero", "", "ZERO_VALUE", ["zero_value"], 0):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                study_json.build_body("ok", 0, "", **self.COMMON, displacement_verdict=None,
                                      stress_verdict=None, stress_verdict_reason=bad)
        for status, code in (("refused", 1), ("error", 1), ("locked", 1), ("usage_error", 2)):
            with self.subTest(status=status), self.assertRaises(ValueError) as caught:
                study_json.build_body(status, code, "no", displacement_verdict_reason=ZERO)
            self.assertIn("displacement_verdict_reason", str(caught.exception))
        with self.assertRaises(ValueError) as caught:              # shape (ii): not known
            study_json.build_body("resource_stop", 3, "stop", project="p", run="r", sizes=[2.0],
                                  failed=None, manifest_path=None, manifest=None,
                                  displacement_verdict=None, stress_verdict=None,
                                  displacement_verdict_reason=ZERO)
        self.assertIn("second shape of resource_stop", str(caught.exception))


class TheRule(unittest.TestCase):
    """study_verdict on hand records: the zero is tested before the limit and the hex rule, on
    exactly 0 only; the word functions are its word."""

    def records(self, disp, stress, hex_divisions=None):
        divisions = hex_divisions or (None, None, None)
        return [g653a.point(size, d, s, None, div)
                for size, d, s, div in zip((6, 5, 4), disp, stress, divisions)]

    def test_the_table(self):
        length = ((67, 4, 4), (80, 4, 4), (100, 4, 4))
        every = ((40, 4, 4), (80, 6, 6), (120, 8, 8))
        cases = (
            (self.records((3.0, 0.0, 3.9), (100.0, 0.0, 103.0)), (None, ZERO), (None, ZERO)),
            (self.records((3.0, 0.0, 3.9), (100.0, 0.0, 103.0), length), (None, ZERO), (None, ZERO)),
            (self.records((3.0, 0.0, 3.9), (100.0, 0.0, 103.0), every), (None, ZERO), (None, ZERO)),
            (self.records((3.0, -0.0, 3.9), (100.0, 0.0, 103.0)), (None, ZERO), (None, ZERO)),
            (self.records((3.0, 0.0, 0.0), (100.0, 104.0, 106.0)), (None, ZERO), ("converged", None)),
            (self.records((3.0, 1e-12, 3.9), (100.0, 104.0, 106.0)), ("not_settled", None),
             ("converged", None)),
            (self.records((3.8, 3.9, 3.95), (100.0, 0.0, None)), ("converged", None), (None, None)),
            (self.records((3.8, 3.9, 3.95), (0.0, None, 103.0)), ("converged", None), (None, ZERO)),
            (self.records((3.8, 3.9, 3.95), (100.0, 104.0, 106.0), length), ("not_established", None),
             ("not_established", None)),
            (self.records((3.8, 3.9, 3.95), (100.0, 104.0, 106.0))[:1], (None, None), (None, None)),
        )
        for index, (records, displacement, stress) in enumerate(cases):
            with self.subTest(case=index):
                got = (convergence.study_verdict(records, convergence.FIELD_DISPLACEMENT, 0.02),
                       convergence.study_verdict(records, convergence.FIELD_STRESS, 0.05))
                self.assertEqual(got, (displacement, stress))
                self.assertEqual((convergence.displacement_verdict(records),
                                  convergence.stress_verdict(records)), (displacement[0], stress[0]))

    def test_the_stop_text_of_a_change_is_unchanged(self):
        records = self.records((3.8, 3.9, 3.95), (100.0, 104.0, 106.0))
        self.assertEqual(convergence._auto_change_text("displacement", records, None, 0.01),
                         f"displacement changed {0.05 / 3.9 * 100:.6g}% on the last refinement "
                         f"(limit 1%)")
        self.assertEqual(convergence._auto_change_text("displacement", records[:1], None, 0.01),
                         "displacement (fewer than two steps were recorded)")


if __name__ == "__main__":
    unittest.main()
