"""
G6.5.2.c: the allowable change of each quantity of `fea converge` can be set:
`--watch KIND:TAG@PCT` for a watched quantity and `--allow disp=PCT,stress=PCT` for the study's two
verdicts (tools/convergence.py: allowable_change, parse_allow, parse_watch, study_limits,
manifest_limits, percent_text, displacement_verdict, stress_verdict, build_report, _assess,
watch_verdict_line; core/study_json.py: displacement_limit and stress_limit of build_body;
viewing/report_writer.py: the displacement decision of _data_convergence).

NO mesher and NO solver. The fail-closed stand-ins of tests/test_converge_watch_g652a.py (the two
mesh build doors, run.run, the hex geometry reader and the STEP lookup accept only the size runs of
the case and raise an AssertionError for anything else; every call is written to a call list), with
the solve of each size run writing the case of PLAN_CASES.md (G6.5.2.c) by hand: node id = 100 s + k
at the s-th size (coarsest first), 16, 17 and 18 nodes; node sets FIXED (k1, k2), LOAD (k3, k4), TIP
(k5-k7), MID (k8-k10), WEB (k11-k13), ROLLER (k16); k14, k15, k17, k18 in no set. k15 (the peak
stress) stands 200 mm from every support, outside any exclusion radius of the clean peak.
Rows: S2, S1, SX, C0a, C0b on TET, HEX-A and HEX-B; F1; the 70 refusals and the extra refusals of
PLAN.md F2 and A2; the unit rows of G5, G6 and A2.

Run with:
    python -m unittest tests.test_converge_allow_g652c -v
"""

import ast
import contextlib
import inspect
import io
import os
import unittest
from pathlib import Path

import numpy as np

from core import run_layout, study_json
from tagging import fingerprint
from tests import test_converge_watch_g652a as g652a
from tools import convergence
from viewing import report_writer

R_TET, R_HEX = g652a.R_TET, g652a.R_HEX
STUDIES = g652a.STUDIES

SETS = {"FIXED": (1, 2), "LOAD": (3, 4), "TIP": (5, 6, 7), "MID": (8, 9, 10),
        "WEB": (11, 12, 13), "ROLLER": (16,)}
NODES = {1: 16, 2: 17, 3: 18}
ZERO3 = [(0.0, 0.0, 0.0)] * 3
# x of node k, mm: FIXED at 0, LOAD and ROLLER at 400, k15 at 200 (200 mm from every support)
X = {1: 0.0, 2: 0.0, 3: 400.0, 4: 400.0, 5: 390.0, 6: 390.0, 7: 390.0, 8: 100.0, 9: 100.0,
     10: 100.0, 11: 300.0, 12: 300.0, 13: 300.0, 14: 395.0, 15: 200.0, 16: 400.0, 17: 150.0,
     18: 250.0}
DISP = {3: [(0.0, -3.95, 0.0), (0.0, -4.25, 0.0), (0.0, -4.42, 0.0)],
        4: [(0.0, -3.0, 0.0)] * 3,
        5: [(2.256, -3.008, 0.0), (2.4, -3.2, 0.0), (2.436, -3.248, 0.0)],
        6: [(0.0, -3.5, 0.0)] * 3, 7: [(0.0, -2.0, 0.0)] * 3,
        14: [(0.0, -4.80, 0.0), (0.0, -5.00, 0.0), (0.0, -5.075, 0.0)]}
VM = {1: (100, 100, 100), 2: (100, 100, 100), 3: (50, 50, 50), 4: (50, 50, 50),
      5: (20, 20, 20), 6: (20, 20, 20), 7: (20, 20, 20), 8: (105, 100, 98.5), 9: (90, 92, 93),
      10: (60, 60, 60), 11: (80, 75, 72), 12: (64, 66, 67), 13: (40, 40, 40), 14: (30, 30, 30),
      15: (180, 200, 203), 16: (10, 10, 10), 17: (0, 0, 0), 18: (0, 0, 0)}
FORCES = {1: [(0.0, 200.0, 0.0), (0.0, 220.0, 0.0), (0.0, 223.0, 0.0)],
          2: [(0.0, 180.0, 0.0), (0.0, 180.0, 0.0), (0.0, 183.0, 0.0)],
          3: [(0.0, -250.0, 0.0)] * 3, 4: [(0.0, -250.0, 0.0)] * 3,
          16: [(0.0, 120.0, 0.0), (0.0, 100.0, 0.0), (0.0, 94.0, 0.0)]}

CONFIG = ('MATERIAL = "ss304"\n'
          'CONSTRAINTS = [{"target": "FIXED", "dof": [1, 2, 3]}, {"target": "ROLLER", "dof": [2]}]\n'
          'LOADS = [{"target": "LOAD", "type": "force", "vector": [0.0, -500.0, 0.0]}]\n')

# row: (quantity name in the body, values s1..s3, changes s2 and s3 as fractions)
ROWS = {
    "T": ("disp:TIP", (3.76, 4.00, 4.06), (0.24 / 3.76, 0.06 / 4.0)),
    "L": ("disp:LOAD", (3.95, 4.25, 4.42), (0.3 / 3.95, 0.17 / 4.25)),
    "M": ("mises:MID", (105.0, 100.0, 98.5), (5 / 105, 1.5 / 100)),
    "W": ("mises:WEB", (80.0, 75.0, 72.0), (5 / 80, 3 / 75)),
    "G": ("mises:FIXED", (100.0, 100.0, 100.0), (0.0, 0.0)),
    "R": ("reaction:FIXED", (380.0, 400.0, 406.0), (20 / 380, 6 / 400)),
    "D": ("max_displacement", (4.80, 5.00, 5.075), (0.2 / 4.8, 0.075 / 5)),
    "P": ("peak_mises", (180.0, 200.0, 203.0), (20 / 180, 3 / 200)),
}
RUNS = {
    "S2": (["disp:TIP@2,disp:LOAD,mises:MID@2,mises:WEB,reaction:FIXED@2"], ["disp=2,stress=2"]),
    "S1": (["disp:TIP@1,disp:LOAD@3,mises:MID@1,mises:WEB@3,reaction:FIXED@1"],
           ["disp=1,stress=1"]),
    "SX": (["disp:TIP@1,disp:LOAD@99,mises:MID@2,mises:WEB,mises:FIXED@50,reaction:FIXED"],
           ["disp=2.5,stress=1"]),
    "C0a": ([], []),
    "C0b": (["disp:TIP,disp:LOAD,mises:MID,mises:WEB,reaction:FIXED"], []),
}
# run: {row: (A in percent, given or default), verdict TET and HEX-A, verdict HEX-B}
C, N, E, G = "converged", "not_settled", "not_established", "not_judged"
TABLE = {
    "S2": {"T": (2, C, E), "L": (2, N, N), "M": (2, C, E), "W": (5, C, E), "R": (2, C, E),
           "D": (2, C, E), "P": (2, C, E)},
    "S1": {"T": (1, N, N), "L": (3, N, N), "M": (1, N, N), "W": (3, N, N), "R": (1, N, N),
           "D": (1, N, N), "P": (1, N, N)},
    "SX": {"T": (1, N, N), "L": (99, C, E), "M": (2, C, E), "W": (5, C, E), "G": (50, G, G),
           "R": (2, C, E), "D": (2.5, C, E), "P": (1, N, N)},
    "C0a": {"D": (2, C, E), "P": (5, C, E)},
    "C0b": {"T": (2, C, E), "L": (2, N, N), "M": (5, C, E), "W": (5, C, E), "R": (2, C, E),
            "D": (2, C, E), "P": (5, C, E)},
}
BODY_LIMITS = {"S2": (0.02, 0.02), "S1": (0.01, 0.01), "SX": (0.025, 0.01)}
HEADLINE = {"displacement": {C: "DISPLACEMENT HAS CONVERGED.", N: "DISPLACEMENT HAS NOT SETTLED.",
                             E: "DISPLACEMENT: CONVERGENCE NOT ESTABLISHED."},
            "stress": {C: "PEAK STRESS HAS CONVERGED,", N: "PEAK STRESS HAS NOT SETTLED,",
                       E: "PEAK STRESS: CONVERGENCE NOT ESTABLISHED,"}}


def close(test, got, want, what=""):
    """1e-9 relative; a zero to 1e-12 absolute (PLAN_CASES.md, the tolerance)."""
    if want == 0.0:
        test.assertLessEqual(abs(got), 1e-12, what)
    else:
        test.assertAlmostEqual(got, want, delta=1e-9 * abs(want), msg=what)


def deck_text(ids_of, count) -> str:
    lines = ["** stand-in solver input of the allow tests (nothing was solved)", "*NODE"]
    lines += [f"{ids_of(k)}, {X[k]}, 0.0, 0.0" for k in range(1, count + 1)]
    for name, ks in SETS.items():
        lines += [f"*NSET,NSET={name}", ", ".join(str(ids_of(k)) for k in ks) + ","]
    return "\n".join(lines) + "\n"


def write_case(results: Path, s: int, ids_of, job: str, vm=None) -> None:
    """The parsed results and the one solver input of the s-th size run (or the base run)."""
    vm = VM if vm is None else vm
    ks = range(1, NODES[s] + 1)
    displacement = np.array([DISP.get(k, ZERO3)[s - 1] for k in ks], dtype=float)
    arrays = {"node_ids": np.array([ids_of(k) for k in ks]),
              "coordinates": np.array([[X[k], 0.0, 0.0] for k in ks]),
              "displacement": displacement,
              "disp_magnitude": np.linalg.norm(displacement, axis=1),
              "mises": np.array([float(vm[k][s - 1]) for k in ks]),
              "nodal_force": np.array([FORCES.get(k, ZERO3)[s - 1] for k in ks], dtype=float)}
    run_layout.raw_of_results(results).mkdir(parents=True, exist_ok=True)
    archive = run_layout.parsed_results_file(results)
    run_layout.ensure_parent(archive)
    np.savez(archive, **arrays)
    run_layout.inp_file(results, job).write_text(deck_text(ids_of, NODES[s]), encoding="utf-8")


def make_base(root: Path, run: str) -> Path:
    project = Path(root) / "proj"
    run_dir = run_layout.run_root(project, run)
    run_dir.mkdir(parents=True)
    run_layout.config_file(run_dir).write_text(CONFIG, encoding="utf-8")
    entries = {name: fingerprint.make_entry(fingerprint.DIM_FACE,
                                            [{"centroid": [float(index), 0.0, 0.0], "size": 1.0,
                                              "direction": [1.0, 0.0, 0.0]}])
               for index, name in enumerate(SETS)}
    fingerprint.save_manifest(run_layout.manifest_file(run_dir), entries, geometry_file="beam.step")
    write_case(run_layout.results_dir(run_dir), 1, lambda k: k, run_layout.jobname(project, run))
    return project


class Doors(g652a.Standins):
    """The stand-ins of G6.5.2.a; the solve writes this case (vm: a changed stress table, F1)."""

    def __init__(self, sizes, mesher="tet", vm=None):
        super().__init__(sizes, mesher)
        self.vm = vm

    def solve(self, project_dir, run_name, export_vtu=True, verbose=False, quiet=False):
        s = self.s_of[self._size(run_name)]
        self.calls.append(("solve", run_name))
        results = run_layout.results_dir(run_layout.run_root(Path(project_dir), run_name))
        write_case(results, s, lambda k: 100 * s + k, run_layout.jobname(project_dir, run_name),
                   self.vm)
        return 0


def words_of(sizes, watch, allow) -> list[str]:
    words = ["--sizes", g652a.sizes_word(sizes)]
    for text in watch:
        words += ["--watch", text]
    for text in allow:
        words += ["--allow", text]
    return words


class Workspace(g652a.Workspace):

    def fresh(self, name: str) -> Path:
        run = STUDIES[name][0]
        return make_base(self.root / f"{name}_{len(os.listdir(self.root))}", run)

    def json_run(self, name, watch, allow, vm=None):
        run, mesher, sizes = STUDIES[name]
        project = self.fresh(name)
        doors = Doors(sizes, mesher, vm)
        body = g652a.json_door(project, run, words_of(sizes, watch, allow), doors)
        return body, project, doors

    def human_run(self, name, watch, allow):
        run, mesher, sizes = STUDIES[name]
        project = self.fresh(name)
        doors = Doors(sizes, mesher)
        code, text = g652a.human_door(project, run, words_of(sizes, watch, allow), doors)
        return code, text, project


class CaseRows(Workspace):
    """G1 (P1-P5): S2, S1, SX, C0a and C0b on TET, HEX-A and HEX-B, --json and human; G5 through
    the doors (report_writer's decision from the same manifest)."""

    def check(self, study: str, run_word: str):
        watch, allow = RUNS[run_word]
        hex_b = study == "HEX-B"
        body, project, doors = self.json_run(study, watch, allow)
        self.assertEqual((body["status"], body["exit_code"]), ("ok", 0))
        self.assertEqual(len(doors.solves()), 3)
        self.assertEqual(len(doors.builds()), 3)
        manifest = body["manifest"]
        records = manifest["records"]
        self.assertEqual([r["nodes"] for r in records], [16, 17, 18])
        # the body and manifest limits: only with --allow (F3)
        if run_word in BODY_LIMITS:
            want = BODY_LIMITS[run_word]
            for where in (body, manifest):
                close(self, where["displacement_limit"], want[0], "displacement_limit")
                close(self, where["stress_limit"], want[1], "stress_limit")
        else:
            for where in (body, manifest):
                self.assertNotIn("displacement_limit", where)
                self.assertNotIn("stress_limit", where)
        watched = {entry["quantity"]: entry for entry in body.get("watched") or []}
        if watch:
            self.assertEqual(manifest["watched"], body["watched"])
        else:
            self.assertNotIn("watched", body)
        code, text, _ = self.human_run(study, watch, allow)
        self.assertEqual(code, 0)
        for row, (pct, verdict, verdict_b) in TABLE[run_word].items():
            name, values, changes = ROWS[row]
            want = verdict_b if hex_b else verdict
            with self.subTest(study=study, run=run_word, row=row):
                if row in ("D", "P"):
                    key = "displacement" if row == "D" else "stress"
                    for record, value in zip(records, values):
                        close(self, record[name], value, name)
                    self.assertEqual(body[f"{key}_verdict"], want)
                    limit = convergence.study_limits(
                        convergence.parse_allow(allow or None))[0 if row == "D" else 1]
                    close(self, limit, pct / 100.0, "study limit")
                    rec = [{"max_displacement": r["max_displacement"], "peak_mises": r["peak_mises"],
                            **({"mesher_type": r["mesher_type"], "divisions": r["divisions"]}
                               if "divisions" in r else {})} for r in records]
                    for index, change in ((1, changes[0]), (2, changes[1])):
                        got = abs(rec[index][name] - rec[index - 1][name]) / rec[index - 1][name]
                        close(self, got, change, "change")
                    headline = HEADLINE[key][want]
                    lines = [line for line in text.splitlines() if headline in line]
                    self.assertEqual(len(lines), 1, headline)
                    pct_text = f"{pct:g}%"
                    if row == "D":
                        joined = text[text.index(headline):text.index(headline) + 260]
                        self.assertIn(f"the {pct_text} threshold", joined)
                    elif allow:
                        self.assertIn(f"(limit {pct_text}", lines[0])
                    else:
                        self.assertNotIn("limit", lines[0])        # F5: unchanged without --allow
                    continue
                entry = watched[name]
                close(self, entry["limit"], pct / 100.0, "limit")
                for got, value in zip(entry["rows"], values):
                    close(self, got["value"], value, "value")
                self.assertIsNone(entry["rows"][0]["change"])
                if row != "G":
                    for got, change in zip(entry["rows"][1:], changes):
                        close(self, got["change"], change, "change")
                self.assertEqual(entry["verdict"], want)
                if row == "G":
                    self.assertEqual(entry["reason"], "touches_condition")
                    self.assertEqual(entry["condition"]["tag"], "FIXED")
                line = convergence.watch_verdict_line(entry)
                self.assertIn(line, text)                     # the human line = the JSON word
                self.assertIn(f"the {pct:g}% limit", line)
        # G5: report_writer's decision from the same manifest as the --json word (G6.5.5.a:
        # displacement_converged is True only for converged, False for not_settled, else null)
        section = report_writer._data_convergence(run_layout.run_root(project, STUDIES[study][0]))
        self.assertEqual(section["data"]["displacement_converged"],
                         {C: True, N: False}.get(body["displacement_verdict"]))

    def test_tet(self):
        for run_word in RUNS:
            self.check("TET", run_word)

    def test_hex_a(self):
        for run_word in RUNS:
            self.check("HEX-A", run_word)

    def test_hex_b(self):
        for run_word in RUNS:
            self.check("HEX-B", run_word)


class MustFail(Workspace):
    """F1 (G2): k8 at s3 holds 97.0: row M of S2 fails on its value and verdict, by name."""

    def test_f1(self):
        vm = dict(VM)
        vm[8] = (105, 100, 97.0)
        watch, allow = RUNS["S2"]
        body, _, _ = self.json_run("TET", watch, allow, vm=vm)
        entry = {e["quantity"]: e for e in body["watched"]}["mises:MID"]
        close(self, entry["rows"][-1]["value"], 97.0)
        close(self, entry["rows"][-1]["change"], 0.03)
        self.assertNotAlmostEqual(entry["rows"][-1]["value"], ROWS["M"][1][-1], delta=1e-6)
        self.assertEqual(entry["verdict"], N)
        line = convergence.watch_verdict_line(entry)
        self.assertIn("mises:MID", line)
        self.assertIn("2.5", line)


class Refusals(Workspace):
    """G3: the 70 refusals (seven values x five slots x tet and hex), and '@' empty, an unknown
    key, a key twice (one word and across words, A2), an --allow word that is empty."""

    VALUES = ("0", "-1", "100", "150", "nan", "inf", "abc")

    def slots(self, value):
        return [(["disp:TIP@" + value], [], "disp:TIP@" + value),
                (["mises:MID@" + value], [], "mises:MID@" + value),
                (["reaction:FIXED@" + value], [], "reaction:FIXED@" + value),
                ([], [f"disp={value},stress=2"], f"disp={value}"),
                ([], [f"disp=2,stress={value}"], f"stress={value}")]

    def refused(self, name, watch, allow, item, text=None):
        run, mesher, sizes = STUDIES[name]
        project = self.fresh(name)
        before = g652a.sha_tree(project)
        doors = Doors(sizes, mesher)
        body = g652a.json_door(project, run, words_of(sizes, watch, allow), doors)
        self.assertEqual((body["status"], body["exit_code"]), ("refused", 1), body["message"])
        self.assertIn(repr(item), body["message"])
        if text is not None:
            self.assertIn(repr(text), body["message"])
        self.assertTrue(body["message"].startswith("No size run was built: "))
        self.assertEqual(g652a.sha_tree(project), before)
        self.assertFalse(run_layout.study_dir(run_layout.run_root(project, run)).exists())
        self.assertEqual(doors.calls, [])

    def test_seventy(self):
        count = 0
        for name in ("TET", "HEX-A"):
            for value in self.VALUES:
                for watch, allow, item in self.slots(value):
                    with self.subTest(study=name, item=item):
                        self.refused(name, watch, allow, item, value)
                        count += 1
        self.assertEqual(count, 70)

    def test_extra(self):
        for name in ("TET", "HEX-A"):
            cases = [(["disp:TIP@"], [], "disp:TIP@"),
                     ([], ["disp=2,speed=3"], "speed=3"),
                     ([], ["disp=2,disp=3"], "disp=3"),
                     ([], ["disp=1", "disp=2"], "disp=2"),
                     ([], [""], ""),
                     (["disp:TIP@1,disp:TIP@2"], [], "disp:TIP@2"),
                     (["disp:TIP@1e1"], [], "disp:TIP@1e1")]
            for watch, allow, item in cases:
                with self.subTest(study=name, item=item):
                    self.refused(name, watch, allow, item)

    def test_human_door(self):
        run, mesher, sizes = STUDIES["TET"]
        project = self.fresh("TET")
        doors = Doors(sizes, mesher)
        for words in (["--allow", "disp=0"], ["--watch", "disp:TIP@abc"]):
            with self.subTest(words=words), self.assertRaises(convergence.StudyRefused):
                with doors.active(), contextlib.redirect_stdout(io.StringIO()):
                    convergence.main([str(project), run, "--sizes", "10,5,2.5", *words])
        self.assertEqual(doors.calls, [])


# Round 2 (ROUND2.md M2, M2b, M2c, R2-2): the TET stand-in study at sizes 10, 5 whose peak stress
# away from constraints (k15, 200 mm from every support) goes 200 -> 203 MPa (1.5 %).
M2_SIZES = (10.0, 5.0)
M2_VM = {**VM, 15: (200, 203, 203)}
FLAT_TEXT = "it means the stress has already converged"


def m2_study(root: Path, allow: list[str]):
    """(--json body, report_writer._data_convergence of the same manifest) of the M2 study."""
    project = make_base(Path(root) / f"m2_{len(os.listdir(root))}", R_TET)
    doors = Doors(M2_SIZES, "tet", M2_VM)
    body = g652a.json_door(project, R_TET, words_of(M2_SIZES, [], allow), doors)
    section = report_writer._data_convergence(run_layout.run_root(project, R_TET))
    return body, section, doors


class Round2Rows(Workspace):
    """R2-1 (M2, M2b, M2c) and R2-2: the HTML report's narrative and data never call a quantity
    converged when the study's verdict under the manifest's limit is not converged."""

    def run_m2(self, allow):
        body, section, doors = m2_study(self.root, allow)
        self.assertEqual((body["status"], body["exit_code"]), ("ok", 0))
        self.assertEqual((len(doors.builds()), len(doors.solves())), (2, 2))
        self.assertEqual([r["peak_mises"] for r in body["manifest"]["records"]], [200.0, 203.0])
        self.assertEqual(body["manifest"]["records"][-1]["peak_on_boundaries"], [])
        return body, section

    def test_m2_stress_allow_1_no_flat_claim(self):
        """M2: --allow stress=1: not_settled in --json; the report gives no already_flat reason and
        no "already converged" text (both stood at cda7137, the must-fail of the parent)."""
        body, section = self.run_m2(["stress=1"])
        self.assertEqual(body["stress_verdict"], N)
        close(self, body["stress_limit"], 0.01, "stress_limit")
        self.assertNotEqual(section["data"]["stress_extrapolation_null_reason"], "already_flat")
        html_text = report_writer._html_convergence(section)
        for text in (section["narrative"]["headline"], section["narrative"]["detail"], html_text):
            self.assertNotIn("already converged", text)

    def test_m2b_stress_allow_2_may_say_converged(self):
        """M2b: --allow stress=2: converged in --json; the report's flat claim agrees with it."""
        body, section = self.run_m2(["stress=2"])
        self.assertEqual(body["stress_verdict"], C)
        self.assertEqual(section["data"]["stress_extrapolation_null_reason"], "already_flat")
        self.assertIn(FLAT_TEXT, section["narrative"]["detail"])

    def test_m2c_no_allow_report_as_at_cda7137(self):
        """M2c: no --allow: the report section equals the one cda7137 gave (M2C_AT_CDA7137, taken
        at cda7137 with this study; created_at is the manifest's own stamp). G6.5.5.a: the
        headline is the menu's verdict block (M2C_HEADLINE) and the data hold verdict_lines and
        verdicts besides."""
        body, section = self.run_m2([])
        self.assertEqual(body["stress_verdict"], C)
        self.assertNotIn("stress_limit", body["manifest"])
        data = dict(section["data"])
        self.assertEqual(data.pop("created_at"), body["manifest"]["created_at"])
        self.assertEqual(data.pop("verdict_lines"), M2C_HEADLINE)
        self.assertEqual(data.pop("verdicts"),
                         {"displacement": {"verdict": N, "reason": None, "limit": 0.02},
                          "stress": {"verdict": C, "reason": None, "limit": 0.05}})
        narrative = dict(section["narrative"])
        self.assertEqual(narrative.pop("headline"), " ".join(M2C_HEADLINE))
        golden = dict(M2C_AT_CDA7137["narrative"])
        del golden["headline"]
        self.assertEqual({"data": data, "narrative": narrative},
                         {"data": M2C_AT_CDA7137["data"], "narrative": golden})

    def test_r2_2_displacement_narrative_follows_the_limit(self):
        """R2-2: the displacement change is 0.2 / 4.8 = 4.17 %: --allow disp=4 is not_settled and
        disp=5 converged; report_writer's decision and headline give the same word (G6.5.5.a: the
        headline is the menu's verdict block, its displacement line first)."""
        for pct, word, headline in ((4, N, "Largest displacement: NOT SETTLED: "),
                                    (5, C, "Largest displacement: CONVERGED: ")):
            with self.subTest(pct=pct):
                body, section = self.run_m2([f"disp={pct}"])
                self.assertEqual(body["displacement_verdict"], word)
                self.assertEqual(section["data"]["displacement_converged"], word == C)
                self.assertTrue(section["narrative"]["headline"].startswith(headline),
                                section["narrative"]["headline"])
                if word == N:
                    self.assertNotIn("isplacement has converged",
                                     section["narrative"]["detail"])


# The M2c section as cda7137 gave it (MEASURED at cda7137 by the Builder, round 2; created_at removed).
M2C_AT_CDA7137 = {
    "data": {
        "base_element_size_mm": 8.0, "displacement_apparent_order": None,
        "displacement_apparent_order_reasonable": None, "displacement_converged": False,
        "displacement_extrapolated_mm": None, "displacement_percent_from_estimate": None,
        "displacement_percent_spread": 0.040816326530612276,
        "displacement_plot_path": "../studies/convergence/convergence_displacement.png",
        "max_displacement_mm": [4.8, 5.0], "nodes": [16, 17], "peak_boundary_names": [],
        "peak_mises_mpa": [200.0, 203.0], "peak_on_boundary": False, "sizes_mm": [10.0, 5.0],
        "stress_apparent_order": None, "stress_apparent_order_reasonable": None,
        "stress_extrapolated_mpa": None, "stress_extrapolation_null_reason": "already_flat",
        "stress_percent_from_estimate": None, "stress_percent_spread": 0.01488833746898263,
        "stress_plot_path": "../studies/convergence/convergence_stress.png"},
    "narrative": {
        "detail": (
            "Solving the same problem at a set of user-chosen mesh sizes and comparing the answer. "
            "Displacement is expected to settle to a stable value; peak stress often does not, "
            "because a stress singularity at a sharp corner under a load or constraint has no true "
            "finite value for any mesh to converge toward. Displacement varied by 4.08% in total "
            "across every mesh size tested. Peak stress (away from constraints) varied by 1.49% in "
            "total across every mesh size tested. Peak stress has not been extrapolated: it is "
            "already essentially flat across the study (1.49% total spread), so there is no real "
            "trend to fit toward a finer-mesh estimate. This is not a boundary artefact - it means "
            "the stress has already converged, and that is a good outcome, not missing "
            "information."),
        "headline": "Displacement has not settled"},
}

# G6.5.5.a: the headline lines of the M2c study (the menu's verdict block, head left out); the
# headline of M2C_AT_CDA7137 above is that of cda7137 and is no longer compared.
M2C_HEADLINE = [
    "Largest displacement: NOT SETTLED: the last refinement (10 -> 5 mm) moved it by 4.17%, above "
    "the 2% limit (provisional default). Refine further and repeat.",
    "Peak stress: CONVERGED: the last refinement (10 -> 5 mm) moved it by 1.50%, within the 5% "
    "limit (provisional default).",
]


class Units(unittest.TestCase):
    """Units of G5, G6 and A2."""

    def test_parse_watch_at(self):
        items = convergence.parse_watch(["disp:TIP@1.5,mises:MID"])
        self.assertEqual(items[0], {"kind": "disp", "typed_tag": "TIP", "item": "disp:TIP@1.5",
                                    "limit": 0.015})
        self.assertEqual(items[1], {"kind": "mises", "typed_tag": "MID", "item": "mises:MID"})
        with self.assertRaises(convergence.StudyRefused) as caught:
            convergence.parse_watch(["disp:TIP@1", "disp:tip"])
        self.assertIn("disp:tip", str(caught.exception))

    def test_parse_allow_append(self):
        """A2: --allow disp=1 --allow stress=3 judges both; disp twice is refused."""
        self.assertEqual(convergence.parse_allow(["disp=1", "stress=3"]),
                         {"disp": 0.01, "stress": 0.03})
        self.assertEqual(convergence.parse_allow(["STRESS=2.5"]), {"stress": 0.025})
        self.assertIsNone(convergence.parse_allow(None))
        with self.assertRaises(convergence.StudyRefused):
            convergence.parse_allow(["disp=1", "disp=2"])
        self.assertEqual(convergence.study_limits({"stress": 0.03}), (0.02, 0.03))

    def test_percent_text(self):
        self.assertEqual([convergence.percent_text(v) for v in (0.02, 0.05, 0.015, 0.99, 0.025)],
                         ["2%", "5%", "1.5%", "99%", "2.5%"])
        for value in (0.02, 0.05):
            self.assertEqual(convergence.percent_text(value), f"{value:.0%}")

    def records(self, hex_last_all=True):
        return [{"element_size": 10.0, "nodes": 10, "max_displacement": 100.0, "peak_mises": 200.0},
                {"element_size": 5.0, "nodes": 20, "max_displacement": 101.5, "peak_mises": 203.0}]

    def test_g5_one_decision(self):
        """G5: a 1.5 % change at allow 2 is converged, at allow 1 not settled, in the headline, the
        verdict word and report_writer's limit from the manifest."""
        for pct, word, head in ((2, C, "DISPLACEMENT HAS CONVERGED."),
                                (1, N, "DISPLACEMENT HAS NOT SETTLED.")):
            allow = convergence.parse_allow([f"disp={pct},stress={pct}"])
            records = self.records()
            with self.subTest(pct=pct):
                self.assertEqual(convergence.displacement_verdict(records, allow["disp"]), word)
                self.assertEqual(convergence.stress_verdict(records, allow["stress"]), word)
                report = convergence.build_report(records, allow)
                self.assertIn(head, report)
                self.assertIn(f"the {pct}% threshold", report)
                self.assertIn(f"(limit {pct}%)", report)
                manifest = {"displacement_limit": allow["disp"], "stress_limit": allow["stress"]}
                self.assertEqual(convergence.manifest_limits(manifest), (allow["disp"], allow["stress"]))
        self.assertEqual(convergence.manifest_limits({}), (0.02, 0.05))
        for bad in (0, 1, -0.1, float("nan"), "0.02", True):
            with self.subTest(bad=bad), self.assertRaises(convergence.PipelineError):
                convergence.manifest_limits({"displacement_limit": bad})

    def test_build_report_unchanged_without_allow(self):
        records = self.records()
        self.assertEqual(convergence.build_report(records), convergence.build_report(records, None))
        self.assertNotIn("(limit", convergence.build_report(records))

    def test_g6_values_and_provisional(self):
        self.assertEqual(convergence.DISPLACEMENT_TOLERANCE, 0.02)
        self.assertEqual(convergence.STRESS_TOLERANCE, 0.05)
        tree = ast.parse(inspect.getsource(convergence))
        docs = {}
        body = tree.body
        for node, after in zip(body, body[1:]):
            if (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                    and isinstance(after, ast.Expr) and isinstance(after.value, ast.Constant)):
                docs[node.targets[0].id] = after.value.value
        for name in ("DISPLACEMENT_TOLERANCE", "STRESS_TOLERANCE"):
            self.assertIn("PROVISIONAL", docs[name], name)

    def test_body_limits(self):
        common = dict(project="p", run="r", sizes=[2.0], failed=None, manifest_path=None,
                      manifest=None, displacement_verdict=None, stress_verdict=None)
        body = study_json.build_body(study_json.RESOURCE_STOP, 3, "stop", **common,
                                     displacement_limit=0.01, stress_limit=0.05)
        self.assertEqual((body["displacement_limit"], body["stress_limit"]), (0.01, 0.05))
        body = study_json.build_body(study_json.RESOURCE_STOP, 3, "stop", **common)
        self.assertNotIn("displacement_limit", body)
        with self.assertRaises(ValueError):
            study_json.build_body(study_json.RESOURCE_STOP, 3, "stop", **common,
                                  displacement_limit=0.01)
        with self.assertRaises(ValueError):
            study_json.build_body(study_json.RESOURCE_STOP, 3, "stop", **common,
                                  displacement_limit=1.0, stress_limit=0.05)
        with self.assertRaises(ValueError):
            study_json.build_body(study_json.REFUSED, 1, "no", displacement_limit=0.01,
                                  stress_limit=0.05)


if __name__ == "__main__":
    unittest.main()
