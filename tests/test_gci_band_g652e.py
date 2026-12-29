"""
G6.5.2.e: the Grid Convergence Index band beside every extrapolated value (tools/convergence.py:
GCI_SAFETY_FACTOR, extrapolate_with_reason, richardson_extrapolate, _estimate_with_reason,
stress_boundary_reason, band_line, EXTRAPOLATION_REASONS, write_study_record, watch_assessment,
build_report, watch_report; core/study_json.py: the schema words).

NO mesher and NO solver: direct calls with records written by hand, and the fail-closed stand-ins of
tests/test_converge_watch_g652a.py (the add path through tests/test_converge_add_watch_g652d.py).

THE READING OF THE SOURCE (Celik, Ghia, Roache, Freitas, Coleman, Raad 2008, J. Fluids Eng. 130(7)
078001, Table 1; PDF page 9, printed page 7): column 1 is fed with sizes h = 1, 1.5, 2, so that
r21 = 1.5 and r32 = 4/3 EXACTLY, the ratios eq. (2) gives from N = 18000, 8000, 4500 (h ~ N^-1/2).
The table prints r32 as 1.333, 4/3 rounded for display: with the literal 1.333 the arithmetic gives
p 1.537 and phi_ext 6.1682, which match neither printed digit (1.53, 6.1685); 4/3 matches both. Do
not "correct" these inputs to 1.333. Columns 2 and 3: h = 1, 2, 30/7 (r21 = 2, r32 = 15/7, from
N = 18000, 4500, 980).

Units of PLAN.md (G6.5.2.e, with Amendment A): U1 Celik C1-C3, U2 each reason word, U3 a finest
value of 0, U4 a null among the finest three, U5 today's dict plus the two keys, U6 hex, U7 the
band line, U8 the add path; MR-2 an undecided guard, A3 the boundary states, A8 the precedence,
not_finite.

Run with:
    python -m unittest tests.test_gci_band_g652e -v
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core import run_layout, study_json
from tests import test_converge_add_watch_g652d as g652d
from tests import test_converge_watch_g652a as g652a
from tools import convergence

EXACT = 1e-7          # relative: the iteration stops at |dp| < 1e-9 (PLAN_CASES "Tolerance")
T1_SIZES = (16.0, 9.0, 4.0)


def t1_disp(h):
    return 4.2 - 0.001 * h ** 2


def t1_stress(h):
    return 130.0 - 0.25 * h ** 1.5


def t1_mid(h):
    return 60.0 - 0.001 * h ** 3


def records_of(sizes, disp, stress=None, on_boundaries=(), mesher=None):
    """Study records (coarsest first) written by hand."""
    records = []
    for index, size in enumerate(sizes):
        record = {"element_size": size, "run_name": f"r/{size:g}mm", "nodes": 100 * (index + 1),
                  "max_displacement": disp[index],
                  "peak_mises": None if stress is None else stress[index], "peak_node": None,
                  "peak_on_boundaries": list(on_boundaries) if on_boundaries is not None else None}
        if mesher:
            record["mesher_type"] = mesher
        records.append(record)
    return records


def close(case, got, want):
    case.assertAlmostEqual(got, want, delta=EXACT * abs(want))


class Workspace(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(dir=g652a._scratch())
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def manifest(self, records, label="base"):
        base = self.root / label
        base.mkdir()
        path, _ = convergence.write_study_record(base, "r", 8.0, records,
                                                 [(r["element_size"], r["run_name"]) for r in records],
                                                 "2026-12-29T00:00:00+00:00", [])
        text = path.read_text(encoding="utf-8")
        json.loads(text)
        return json.loads(text)


class U1Celik(unittest.TestCase):
    """C1, C2 to the printed digits, read from the function's return; C3 none (oscillatory)."""

    def check(self, sizes, values, p, ext, e_a21_pct, gci_pct):
        estimate, reason = convergence.extrapolate_with_reason(list(sizes), list(values))
        self.assertIsNone(reason)
        self.assertEqual(round(estimate["apparent_order"], 2), p)
        self.assertEqual(round(estimate["extrapolated_value"], 4), ext)
        self.assertEqual(round(100 * estimate["e_a21"], 1), e_a21_pct)
        self.assertEqual(round(100 * estimate["gci_fine"], 1), gci_pct)

    def test_c1_monotone(self):
        self.check((1.0, 1.5, 2.0), (6.063, 5.972, 5.863), 1.53, 6.1685, 1.5, 2.2)

    def test_c2_order_below_one(self):
        self.check((1.0, 2.0, 30.0 / 7.0), (10.7880, 10.7250, 10.6050), 0.75, 10.8801, 0.6, 1.1)

    def test_c3_oscillatory_gives_no_band(self):
        estimate, reason = convergence.extrapolate_with_reason([1.0, 2.0, 30.0 / 7.0],
                                                               [6.0042, 5.9624, 6.0909])
        self.assertIsNone(estimate)
        self.assertEqual(reason, convergence.OSCILLATORY)

    def test_the_factor_is_named(self):
        self.assertEqual(convergence.GCI_SAFETY_FACTOR, 1.25)
        source = Path(convergence.__file__).read_text(encoding="utf-8")
        self.assertIn('GCI_SAFETY_FACTOR = 1.25\n"""The factor of safety of the Grid Convergence '
                      'Index', source)
        self.assertIn("Celik, Ghia, Roache, Freitas, Coleman,\nRaad 2008", source)


class U2EachReasonWord(unittest.TestCase):
    """Each word of the arithmetic once (finest_zero and not_finite keep the estimate)."""

    CASES = {
        "fewer_than_three": ([1.0, 2.0], [1.0, 2.0], False),
        "zero_difference": ([1.0, 2.0, 4.0], [1.0, 1.0, 2.0], False),
        "oscillatory": ([1.0, 2.0, 4.0], [1.0, 2.0, 1.5], False),
        "not_monotone": ([1.0, 2.0, 4.0], [1.0, 2.0, 2.5], False),
        "order_out_of_range": ([1.0, 1.01, 1.0201], [10.0, 9.0, 7.5], False),
        "extrapolated_zero": ([1.0, 2.0, 4.0], [1.0, 2.0, 4.0], False),
        "finest_zero": ([1.0, 2.0, 4.0], [0.0, 1.0, 3.0], True),
        "not_finite": ([1.0, 2.0, 4.0], [1e-320, 1.0, 3.0], True),
    }

    def test_each_word(self):
        for word, (sizes, values, kept) in self.CASES.items():
            with self.subTest(word=word):
                estimate, reason = convergence.extrapolate_with_reason(sizes, values)
                self.assertEqual(reason, word)
                self.assertIn(word, convergence.EXTRAPOLATION_REASONS)
                if kept:
                    self.assertIsNotNone(estimate)
                    self.assertIsNone(estimate["e_a21"])
                    self.assertIsNone(estimate["gci_fine"])
                    json.dumps(estimate, allow_nan=False)
                else:
                    self.assertIsNone(estimate)
                self.assertEqual(convergence.richardson_extrapolate(sizes, values), estimate)

    def test_the_words_are_distinct(self):
        self.assertEqual(len(set(convergence.EXTRAPOLATION_REASONS)),
                         len(convergence.EXTRAPOLATION_REASONS))


class U3FinestZero(unittest.TestCase):
    """A5 / MR-8: a finest value of 0 keeps today's estimate and its line, with no band."""

    def test_estimate_kept_band_null(self):
        estimate, reason = convergence.extrapolate_with_reason([1.0, 2.0, 4.0], [0.0, 1.0, 3.0])
        self.assertEqual(reason, convergence.FINEST_ZERO)
        self.assertEqual(estimate["extrapolated_value"], -1.0)
        self.assertEqual(estimate["percent_from_estimate"], 1.0)
        report = convergence.build_report(records_of([4.0, 2.0, 1.0], [3.0, 1.0, 0.0]))
        self.assertIn("Estimated true converged displacement: -1 mm", report)
        self.assertNotIn("Discretisation band", report)


class U5TodaysDict(unittest.TestCase):
    """richardson_extrapolate gives today's five keys and values, plus e_a21 and gci_fine."""

    def test_exact_power_law(self):
        estimate = convergence.richardson_extrapolate(list(T1_SIZES), [t1_disp(h) for h in T1_SIZES])
        self.assertEqual(sorted(estimate), ["apparent_order", "e_a21", "extrapolated_value",
                                            "finest_size", "finest_value", "gci_fine",
                                            "percent_from_estimate"])
        close(self, estimate["apparent_order"], 2.0)
        close(self, estimate["extrapolated_value"], 4.2)
        self.assertEqual(estimate["finest_size"], 4.0)
        close(self, estimate["finest_value"], 4.184)
        close(self, estimate["percent_from_estimate"], 0.016 / 4.2)
        close(self, estimate["e_a21"], 0.0155353728)
        close(self, estimate["gci_fine"], 0.00478011472)

    def test_none_in_the_same_cases(self):
        self.assertIsNone(convergence.richardson_extrapolate([5.0, 4.0], [1.0, 2.0]))
        self.assertIsNone(convergence.richardson_extrapolate([1.0, 2.0, 4.0], [1.0, 2.0, 1.5]))


class T1Manifest(Workspace):
    """C2 / C3 on T1 by direct records: gci_fine in the manifest and one band line each."""

    def t1(self, on_boundaries=()):
        return records_of(T1_SIZES, [t1_disp(h) for h in T1_SIZES],
                          [t1_stress(h) for h in T1_SIZES], on_boundaries)

    def test_manifest_bands(self):
        manifest = self.manifest(self.t1())
        disp, stress = manifest["displacement_extrapolation"], manifest["stress_extrapolation"]
        close(self, disp["gci_fine"], 0.00478011472)
        close(self, disp["e_a21"], 0.0155353728)
        close(self, disp["apparent_order"], 2.0)
        close(self, stress["gci_fine"], 0.01953125)
        close(self, stress["e_a21"], 0.037109375)
        close(self, stress["apparent_order"], 1.5)
        close(self, stress["extrapolated_value"], 130.0)
        self.assertIsNone(manifest["displacement_extrapolation_reason"])
        self.assertIsNone(manifest["stress_extrapolation_reason"])

    def test_report_lines(self):
        report = convergence.build_report(self.t1())
        bands = [line for line in report.splitlines() if "Discretisation band" in line]
        self.assertEqual(bands, [
            "  Discretisation band (GCI, Celik et al. 2008) of the max displacement: 4.184 mm "
            "+/- 0.0200 mm (0.478 %), discretisation only.",
            "  Discretisation band (GCI, Celik et al. 2008) of the peak stress: 128 MPa "
            "+/- 2.50 MPa (1.95 %), discretisation only."])
        for line in bands:
            self.assertNotIn("converg", line.lower())
            line.encode("ascii")

    def test_a3_boundary_states(self):
        unknown = self.manifest(self.t1(on_boundaries=None), "unknown")
        self.assertIsNone(unknown["stress_extrapolation"])
        self.assertEqual(unknown["stress_extrapolation_reason"], "boundary_status_unknown")
        close(self, unknown["displacement_extrapolation"]["gci_fine"], 0.00478011472)
        legacy = self.manifest(self.t1(on_boundaries=["FIXED"]), "legacy")
        self.assertIsNone(legacy["stress_extrapolation"])
        self.assertEqual(legacy["stress_extrapolation_reason"], "touches_condition")
        report = convergence.build_report(self.t1(on_boundaries=None))
        self.assertEqual(sum("Discretisation band" in line for line in report.splitlines()), 1)

    def test_two_sizes(self):
        manifest = self.manifest(records_of((9.0, 4.0), [4.119, 4.184], [123.25, 128.0]))
        self.assertEqual((manifest["displacement_extrapolation_reason"],
                          manifest["stress_extrapolation_reason"]),
                         ("fewer_than_three", "fewer_than_three"))

    def test_not_finite_never_a_dumps_error(self):
        manifest = self.manifest(records_of((4.0, 2.0, 1.0), [3.0, 1.0, 1e-320]))
        self.assertEqual(manifest["displacement_extrapolation_reason"], "not_finite")
        self.assertIsNone(manifest["displacement_extrapolation"]["gci_fine"])
        study_json.dumps(manifest)

    def test_withheld_with_the_extrapolations(self):
        base = self.root / "withheld"
        base.mkdir()
        manifest = {"records": [{"element_size": 5.0}], "sizes": [], "plots": {},
                    "displacement_extrapolation": {}, "stress_extrapolation": None,
                    "displacement_extrapolation_reason": None,
                    "stress_extrapolation_reason": "fewer_than_three", "updated_at": None}
        path = run_layout.study_manifest_file(base)
        run_layout.ensure_parent(path).write_text(json.dumps(manifest), encoding="utf-8")
        read = convergence.read_study_record(base)
        self.assertIsNone(read["stress_extrapolation_reason"])
        self.assertIsNone(read["displacement_extrapolation"])


class U6Hex(Workspace):
    """Hex: no band, reason hex_study, the arithmetic never called (MR-6), today's line."""

    def test_hex(self):
        records = records_of(T1_SIZES, [t1_disp(h) for h in T1_SIZES],
                             [t1_stress(h) for h in T1_SIZES], (), mesher="hex")
        with mock.patch("tools.convergence.extrapolate_with_reason",
                        wraps=convergence.extrapolate_with_reason) as arithmetic:
            manifest = self.manifest(records, "hex")
            report = convergence.build_report(records)
        self.assertEqual(arithmetic.call_count, 0)
        self.assertIsNone(manifest["displacement_extrapolation"])
        self.assertEqual(manifest["displacement_extrapolation_reason"], "hex_study")
        self.assertEqual(manifest["stress_extrapolation_reason"], "hex_study")
        self.assertIn(convergence.HEX_NO_ESTIMATE_LINE, report)
        self.assertNotIn("Discretisation band", report)
        tet = records_of(T1_SIZES, [t1_disp(h) for h in T1_SIZES])
        with mock.patch("tools.convergence.extrapolate_with_reason",
                        wraps=convergence.extrapolate_with_reason) as arithmetic:
            self.manifest(tet, "tet")
        self.assertGreater(arithmetic.call_count, 0)


class A8Precedence(unittest.TestCase):
    TET = records_of((4.0, 2.0, 1.0), [1.0, 2.0, 2.5])
    HEX = records_of((4.0, 2.0, 1.0), [1.0, 2.0, 2.5], mesher="hex")

    def test_order(self):
        good = ([16.0, 9.0, 4.0], [t1_disp(h) for h in T1_SIZES])
        # G6.5.2.j (PLAN.md Amendment A2): one order for tet and hex, the withheld word first.
        self.assertEqual(convergence._estimate_with_reason(self.HEX, *good, withheld="no_value"),
                         (None, "no_value"))
        self.assertEqual(convergence._estimate_with_reason(self.TET, *good, withheld="near_zero"),
                         (None, "near_zero"))
        self.assertEqual(convergence._estimate_with_reason(self.TET, [9.0, 4.0], [1.0, 2.0],
                                                           withheld="boundary_status_unknown"),
                         (None, "boundary_status_unknown"))
        self.assertEqual(convergence._estimate_with_reason(self.TET, [9.0, 4.0], [1.0, 2.0]),
                         (None, "fewer_than_three"))
        self.assertIsNone(convergence._estimate_with_reason(self.TET, *good)[1])

    def test_boundary_words(self):
        self.assertIsNone(convergence.stress_boundary_reason([]))
        self.assertEqual(convergence.stress_boundary_reason(None), "boundary_status_unknown")
        self.assertEqual(convergence.stress_boundary_reason(["FIXED"]), "touches_condition")


class U7BandLine(unittest.TestCase):
    def line(self, values, name, unit):
        estimate = convergence.richardson_extrapolate(list(T1_SIZES), values)
        return convergence.band_line(name, estimate, unit)

    def test_t1_lines(self):
        self.assertEqual(self.line([t1_mid(h) for h in T1_SIZES], "mises:MID", "MPa"),
                         "Discretisation band (GCI, Celik et al. 2008) of mises:MID: 59.936 MPa "
                         "+/- 0.0800 MPa (0.133 %), discretisation only.")

    def test_mr7_negative_series_positive_band(self):
        estimate = convergence.richardson_extrapolate(list(T1_SIZES), [-t1_disp(h) for h in T1_SIZES])
        close(self, estimate["gci_fine"], 0.00478011472)
        self.assertEqual(convergence.band_line("uy:LOAD", estimate, "mm"),
                         "Discretisation band (GCI, Celik et al. 2008) of uy:LOAD: -4.184 mm "
                         "+/- 0.0200 mm (0.478 %), discretisation only.")

    def test_no_band_no_line(self):
        self.assertIsNone(convergence.band_line("x", None, "mm"))
        self.assertIsNone(convergence.band_line("x", {"finest_value": 0.0, "gci_fine": None}, "mm"))

    def test_three_significant(self):
        self.assertEqual(convergence._three_significant(123.0), "123")
        self.assertEqual(convergence._three_significant(2.5), "2.50")


class WatchedPaths(unittest.TestCase):
    """MR-2 / MR-5 / A2: the two keys on every path of _assess; a not_judged verdict gives no band
    and its own word (also an undecided guard: no_value with every value present)."""

    QUANTITY = {"quantity": "mises:MID", "kind": "mises", "tag": "MID"}

    def records(self, values):
        return [{"element_size": size, "nodes": 10, "watched_values": {"mises:MID": value}}
                for size, value in zip(T1_SIZES, values)]

    def test_not_judged_words(self):
        values = [t1_mid(h) for h in T1_SIZES]
        real = convergence._judge
        for reason in ("no_value", "touches_condition", "near_zero"):
            def judged(records, readings, watch, quantity, reason=reason):
                entry = real(records[:1], readings[:1], watch, quantity)
                entry["rows"] = [{"element_size": r["element_size"], "nodes": 10,
                                  "value": r["watched_values"]["mises:MID"], "change": None}
                                 for r in records]
                entry.update(verdict="not_judged", reason=reason)
                return entry
            with self.subTest(reason=reason), mock.patch("tools.convergence._judge", judged):
                entry = convergence._assess(self.records(values), [None] * 3, None, self.QUANTITY)
                self.assertIsNone(entry["extrapolation"])
                self.assertEqual(entry["extrapolation_reason"], reason)

    def test_one_record(self):
        entry = convergence._assess(self.records([1.0]), [None], None, self.QUANTITY)
        self.assertEqual(sorted(entry), g652a.ENTRY_KEYS)
        self.assertEqual((entry["extrapolation"], entry["extrapolation_reason"]),
                         (None, "fewer_than_three"))


class StandinStudies(g652a.Workspace):
    """The fail-closed stand-ins of g652a: every watched entry on TET and HEX-A (U4 a null among
    the finest three; the human band lines)."""

    def test_tet_and_hex(self):
        expect = {"disp:LOAD": None, "uy:LOAD": None, "uz:LOAD": "near_zero",
                  "mises:ROOT": "touches_condition", "mises:NEAR_L": "touches_condition",
                  "mises:SYM": None, "mises:PRESS": None, "mises:FIXED": "touches_condition"}
        for name in ("TET", "HEX-A"):
            run, mesher, sizes = g652a.STUDIES[name]
            project = g652a.make_base(self.root / name, run)
            body = g652a.json_door(project, run, ["--sizes", g652a.sizes_word(sizes), "--watch",
                                                  g652a.WATCH], g652a.Standins(sizes, mesher))
            self.assertEqual(body["status"], "ok")
            self.assertEqual(body["manifest"]["watched"], body["watched"])
            for entry in body["watched"]:
                with self.subTest(study=name, quantity=entry["quantity"]):
                    want = expect[entry["quantity"]]
                    if mesher == "hex" and want is None:
                        # G6.5.2.j: HEX-A 40x4x4 -> 80x4x4 -> 160x8x8, the first refinement
                        # along the length only; the withheld words keep their place (A2).
                        want = "hex_not_all_directions"
                    self.assertEqual(entry["extrapolation_reason"], want)
                    if want is None:
                        values = [row["value"] for row in entry["rows"]]
                        direct = convergence.richardson_extrapolate(list(sizes), values)
                        self.assertEqual(entry["extrapolation"], direct)
                        self.assertGreater(entry["extrapolation"]["gci_fine"], 0)
                    else:
                        self.assertIsNone(entry["extrapolation"])
        # disp:LOAD (4.0, 4.12, 4.15) at 10, 5, 2.5: p 2, gci 1.25 (0.03 / 4.15) / 3
        tet = {e["quantity"]: e for e in g652a.json_door(
            g652a.make_base(self.root / "again", g652a.R_TET), g652a.R_TET,
            ["--sizes", "10,5,2.5", "--watch", "disp:LOAD"],
            g652a.Standins((10.0, 5.0, 2.5)))["watched"]}
        close(self, tet["disp:LOAD"]["extrapolation"]["gci_fine"], 1.25 * (0.03 / 4.15) / 3.0)

    def test_human_band_lines(self):
        project = g652a.make_base(self.root / "human", g652a.R_TET)
        code, text = g652a.human_door(project, g652a.R_TET,
                                      ["--sizes", "10,5,2.5", "--watch", g652a.WATCH],
                                      g652a.Standins((10.0, 5.0, 2.5)))
        self.assertEqual(code, 0)
        bands = [line for line in text.splitlines() if "Discretisation band" in line]
        names = [line.split(" of ", 1)[1].split(": ", 1)[0] for line in bands]
        self.assertEqual([n for n in names if ":" in n],
                         ["disp:LOAD", "uy:LOAD", "mises:SYM", "mises:PRESS"])
        for line in bands:
            self.assertNotIn("converg", line.lower())
            self.assertTrue(line.endswith(", discretisation only."), line)

    def test_u4_null_among_the_finest_three(self):
        sets = dict(g652a.SETS)
        sets.pop("LOAD")
        project = g652a.make_base(self.root / "u4", g652a.R_TET)
        body = g652a.json_door(project, g652a.R_TET, ["--sizes", "10,5,2.5", "--watch", "disp:LOAD"],
                               g652a.Standins((10.0, 5.0, 2.5), sets={1: sets}))
        self.assertEqual((body["status"], body["exit_code"]), ("ok", 0))
        entry = body["watched"][0]
        self.assertIsNone(entry["rows"][0]["value"])
        self.assertEqual(entry["verdict"], "converged")
        self.assertEqual((entry["extrapolation"], entry["extrapolation_reason"]), (None, "no_value"))


class U8AddPath(g652d.AddCase):
    """The add path of G6.5.2.d gives the same bands as a study made from the start."""

    def test_twin(self):
        project, run, spy = self.stored("TET")
        body = self.add(project, run, spy, ["--watch", "disp:LOAD,mises:SYM"])
        twin = self.twin("TET", ["disp:LOAD,mises:SYM"])
        for added, made in zip(body["watched"], twin["watched"]):
            with self.subTest(quantity=added["quantity"]):
                self.assertEqual(added["extrapolation"], made["extrapolation"])
                self.assertIsNone(added["extrapolation_reason"])
                self.assertIsNotNone(added["extrapolation"]["gci_fine"])
        self.assertEqual(g652d.comparable(body), g652d.comparable(twin))


if __name__ == "__main__":
    unittest.main()
