"""G8.2.2.a: the load-curve module core/load_curves.py.

Rows P1 to P6 of the leaf's benchmark (its copy PLAN_CASES.md) and A2 to A6 of its plan amendment.
Every expected value below is a hand value written here, never computed by the module under test.
Nothing is meshed or solved; the CSV files are written into a temporary folder of the test.

The caps and the merge tolerance are PROVISIONAL and pinned here by literal: 2 to 10,000 points
per table, at most 200 output times after the merge, a work cap of 2,000 candidates, and a merge
tolerance of 1e-9 x the duration.

Round 2 (the leaf's CRITIC_WORK.md): C-1, a merge group that holds two corners or peaks of ONE
curve, chained through other candidates between them, is refused (corners_merge); N-3, a large
wrong-typed input is cut before it is written into a refusal.

Run with:
    python -m unittest tests.test_load_curves_g822a -v
"""

import ast
import math
import tempfile
import time
import tracemalloc
import unittest
from pathlib import Path

from core import load_curves
from core.load_curves import LoadCurveError, curve_from_spec, output_times, read_csv_points, sample
from core.logging_setup import PipelineError

ROOT = Path(__file__).resolve().parent.parent
MODULE = ROOT / "core" / "load_curves.py"

TOL = 1e-12          # factors: |f - hand| <= 1e-12
MERGE = 1e-9         # PROVISIONAL merge tolerance, x the duration, written by hand

# ---- hand cases (PLAN_CASES.md "Case definition")
T = {"shape": "table", "points": [[0.5, 0.2], [1.0, 1.0], [3.0, -0.5]]}
C_TEXT = "time,factor\n0.5,0.2\n 1.0 , 1.0\n\n3.0,-0.5\n"
RL = {"shape": "ramp", "start": 1, "end": 3, "value": 2}
RS = {"shape": "ramp", "start": 1, "end": 3, "value": 2, "smooth": True}
ST = {"shape": "step", "at": 0.5, "value": -1.5}
S0 = {"shape": "step"}
SN = {"shape": "sine", "amplitude": 0.8, "frequency": 2, "start": 0.25, "mean": 0.1}
HS = {"shape": "half_sine", "start": 0.25, "duration": 0.5, "value": 3}
RC = {"shape": "rectangular", "start": 0.25, "duration": 0.5, "value": 3}
TR = {"shape": "triangular", "start": 0.25, "duration": 0.5, "value": 3, "peak_at": 0.25}
TR_DEFAULT = {"shape": "triangular", "start": 0.25, "duration": 0.5, "value": 3}
R0 = {"shape": "rectangular", "start": 0, "duration": 0.125, "value": 3}

# ---- P1: (time, hand factor); "=" marks a jump side or a hold, compared exactly
P1 = {
    "T": (T, [(0, 0.2, "="), (0.25, 0.2, "="), (0.5, 0.2, "="), (0.75, 0.6, ""), (1.0, 1.0, ""), (2.0, 0.25, ""),
              (3.0, -0.5, "="), (4.0, -0.5, "=")]),
    "RL": (RL, [(0, 0.0, "="), (1, 0.0, "="), (2, 1.0, ""), (3, 2.0, "="), (5, 2.0, "=")]),
    "RS": (RS, [(1.5, 0.20703125, ""), (2, 1.0, ""), (2.5, 1.79296875, ""), (1, 0.0, "="), (3, 2.0, "="), (5, 2.0, "=")]),
    "ST": (ST, [(0.25, 0.0, "="), (0.5 - 1e-9, 0.0, "="), (0.5, -1.5, "="), (2, -1.5, "=")]),
    "S0": (S0, [(0, 1.0, "=")]),
    "SN": (SN, [(0, 0.1, "="), (0.25, 0.1, ""), (0.3125, 0.665685424949238, ""), (0.375, 0.9, ""), (0.625, -0.7, ""),
                (0.75, 0.1, ""), (0.875, 0.9, ""), (1.0625, -0.465685424949238, "")]),
    "HS": (HS, [(0.125, 0.0, "="), (0.25, 0.0, ""), (0.375, 2.121320343559643, ""), (0.5, 3.0, ""), (0.75, 0.0, ""),
                (1.0, 0.0, "=")]),
    "RC": (RC, [(0.25 - 1e-9, 0.0, "="), (0.25, 3.0, "="), (0.5, 3.0, "="), (0.75 - 1e-9, 3.0, "="), (0.75, 0.0, "="),
                (1.0, 0.0, "=")]),
    "TR": (TR, [(0.25, 0.0, ""), (0.3125, 1.5, ""), (0.375, 3.0, ""), (0.5625, 1.5, ""), (0.75, 0.0, "="),
                (1.0, 0.0, "=")]),
    "TR default peak_at": (TR_DEFAULT, [(0.5, 3.0, "")]),
}

# ---- corners and peaks in (0, D], by hand (PLAN_CASES.md "CORNERS AND PEAKS")
CORNERS = [
    ("T", T, 4, [0.5, 1.0, 3.0]),
    ("T within D = 1", T, 1, [0.5, 1.0]),
    ("RL", RL, 5, [1.0, 3.0]),
    ("ST", ST, 1, [0.5]),
    ("S0 (its corner 0 is no output time)", S0, 1, []),
    ("SN", SN, 1, [0.25, 0.375, 0.625, 0.875]),
    ("HS", HS, 1, [0.25, 0.5, 0.75]),
    ("RC (its mid point counts as its peak)", RC, 1, [0.25, 0.5, 0.75]),
    ("TR", TR, 1, [0.25, 0.375, 0.75]),
    ("TR default peak_at", TR_DEFAULT, 1, [0.25, 0.5, 0.75]),
    ("R0", R0, 1, [0.0625, 0.125]),
]

# ---- P5: the sampled tables of O2 and O6, by hand
O2_TIMES = [0.0625, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0]
SN_TABLE = [(0.0, 0.1), (0.0625, 0.1), (0.125, 0.1), (0.25, 0.1), (0.375, 0.9), (0.5, 0.1), (0.625, -0.7), (0.75, 0.1),
            (0.875, 0.9), (1.0, 0.1)]
R0_TABLE = [(0.0, 3.0), (0.0625, 3.0), (0.125, 0.0), (0.25, 0.0), (0.375, 0.0), (0.5, 0.0), (0.625, 0.0), (0.75, 0.0),
            (0.875, 0.0), (1.0, 0.0)]
O6 = {"shape": "rectangular", "start": 0.2, "duration": 0.4, "value": 3}
O6_END = 0.6000000000000001      # 0.2 + 0.4 as computed in doubles
O6_TIMES = [0.2, 0.4, O6_END, 1.0]
O6_TABLE = [(0.0, 0.0), (0.2, 3.0), (0.4, 3.0), (O6_END, 0.0), (1.0, 0.0)]

# ---- round 2, C-1: corners of ONE curve that a chain joins into one merge group (D = 1, n = 1,
# tolerance 1e-9). Each curve's own corners lie more than 1e-9 apart; the curves between them do not.
C1_PULSE = {"shape": "rectangular", "start": 0.3, "duration": 2.2e-9, "value": 3}   # the Critic's example
C1_MID = 0.3 + 2.2e-9 / 2        # its peak, start + duration / 2: 1.1e-9 after the start
C1_END = 0.3 + 2.2e-9
C1_STEPS = [{"shape": "step", "at": 0.3 + 0.55e-9}, {"shape": "step", "at": 0.3 + 1.65e-9}]
C1_RAMP = {"shape": "ramp", "start": 0.5, "end": 0.5 + 1.5e-9}                       # the simpler chain
C1_RAMP_STEP = {"shape": "step", "at": 0.5 + 0.75e-9}
C1_ZERO_PULSE = {"shape": "triangular", "duration": 2.4e-9}     # corners 0, 1.2e-9 (its peak), 2.4e-9
C1_ZERO_STEP = {"shape": "step", "at": 6e-10}                   # chains the peak to 0

BRANCHES = {"not_increasing", "negative_time", "not_finite", "too_few", "too_many", "csv_unreadable", "csv_columns",
            "unknown_shape", "unknown_parameter", "too_many_output_times", "missing_parameter", "out_of_range",
            "corners_merge", "wrong_type"}


def interpolate(table, t):
    """Linear interpolation of a sampled table, written here (not the module's)."""
    for (t0, f0), (t1, f1) in zip(table, table[1:]):
        if t0 <= t <= t1:
            return f0 + (t - t0) * (f1 - f0) / (t1 - t0)
    raise AssertionError(f"time {t} outside the table")


class _Base(unittest.TestCase):
    maxDiff = None

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="g822a_")
        self.folder = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def csv(self, name: str, text: str) -> str:
        path = self.folder / name
        path.write_bytes(text.encode("utf-8"))
        return str(path)

    def refused(self, branch: str, call, *words) -> str:
        """The call raises LoadCurveError of `branch` (a PipelineError), returns nothing, and its
        message is one sentence that holds every word of `words`."""
        with self.assertRaises(LoadCurveError) as caught:
            call()
        error = caught.exception
        self.assertIsInstance(error, PipelineError)
        self.assertEqual(error.branch, branch, str(error))
        message = str(error)
        for word in words:
            self.assertIn(word, message)
        self.assertTrue(message.endswith("."), message)
        self.assertNotIn("\n", message)
        return message

    def assert_output_list(self, times, duration, count, curves):
        """P2: 0 absent, last == D, strictly increasing, every D*k/n and every corner or peak in
        (0, D] within the merge tolerance of a member; times only (floats)."""
        self.assertTrue(all(isinstance(t, float) for t in times))
        self.assertNotIn(0.0, times)
        self.assertEqual(times[-1], duration)
        self.assertTrue(all(a < b for a, b in zip(times, times[1:])), times)
        tolerance = MERGE * duration
        wanted = [duration * k / count for k in range(1, count + 1)]
        wanted += [c for curve in curves for c in curve.corners_and_peaks(duration)]
        for w in wanted:
            self.assertTrue(any(abs(w - t) <= tolerance for t in times), (w, times))

    def assert_times(self, times, hand, duration):
        self.assertEqual(len(times), len(hand), times)
        for got, want in zip(times, hand):
            self.assertLessEqual(abs(got - want), 1e-12 * duration, (got, want))


class P1Factors(_Base):
    def test_p1_every_factor_of_the_derivation(self):
        for name, (spec, rows) in P1.items():
            curve = curve_from_spec(spec)
            for t, hand, exact in rows:
                with self.subTest(curve=name, t=t):
                    got = curve.factor(t)
                    self.assertIsInstance(got, float)
                    if exact:
                        self.assertEqual(got, hand)
                    else:
                        self.assertLessEqual(abs(got - hand), TOL, (got, hand))

    def test_p1_c_gives_t_factors(self):
        curve = curve_from_spec({"shape": "table", "csv": self.csv("c.csv", C_TEXT)})
        typed = curve_from_spec(T)
        for t, hand in ((0, 0.2), (0.75, 0.6), (2, 0.25), (4, -0.5)):
            with self.subTest(t=t):
                self.assertLessEqual(abs(curve.factor(t) - hand), TOL)
                self.assertEqual(curve.factor(t), typed.factor(t))

    def test_defaults_are_filled_in(self):
        self.assertEqual(curve_from_spec(S0).parameters, {"at": 0.0, "value": 1.0})
        self.assertEqual(curve_from_spec(TR_DEFAULT).parameters["peak_at"], 0.5)
        self.assertEqual(curve_from_spec({"shape": "ramp", "end": 2}).parameters,
                         {"start": 0.0, "end": 2.0, "value": 1.0, "smooth": False})
        self.assertEqual(curve_from_spec({"shape": "sine", "frequency": 3}).parameters,
                         {"amplitude": 1.0, "frequency": 3.0, "start": 0.0, "mean": 0.0})
        self.assertEqual(curve_from_spec({"shape": "half_sine", "duration": 2}).parameters,
                         {"start": 0.0, "duration": 2.0, "value": 1.0})

    def test_corners_and_peaks_by_hand(self):
        for name, spec, duration, hand in CORNERS:
            with self.subTest(curve=name):
                self.assertEqual(curve_from_spec(spec).corners_and_peaks(duration), hand)


class P2OutputTimes(_Base):
    def test_o1_no_curve(self):
        times = output_times(1, 4, [])
        self.assertEqual(times, [0.25, 0.5, 0.75, 1.0])
        self.assert_output_list(times, 1.0, 4, [])

    def test_o2_sine_and_a_pulse_from_zero(self):
        curves = [curve_from_spec(SN), curve_from_spec(R0)]
        times = output_times(1, 4, curves)
        self.assert_times(times, O2_TIMES, 1.0)
        self.assertEqual(len(times), 9)
        self.assert_output_list(times, 1.0, 4, curves)

    def test_o3_a_step_just_after_an_even_time(self):
        at = 1 / 3 + 5e-10        # within 1e-9 of 1/3: one time, the step's own
        step = curve_from_spec({"shape": "step", "at": at})
        times = output_times(1, 3, [step])
        self.assertEqual(len(times), 3)
        self.assertEqual(times[0], at)                     # bitwise
        self.assertEqual(step.factor(times[0]), 1.0)
        self.assert_times(times, [at, 2 / 3, 1.0], 1.0)
        self.assert_output_list(times, 1.0, 3, [step])
        at = 1 / 3 + 2e-9         # 2e-9 apart: two times (F3: a tolerance above 2e-9 x D fails this)
        step = curve_from_spec({"shape": "step", "at": at})
        times = output_times(1, 3, [step])
        self.assertEqual(len(times), 4)
        self.assertLessEqual(abs(times[0] - 0.3333333333333333), 1e-12)
        self.assertEqual(times[1], at)
        self.assertEqual([step.factor(times[0]), step.factor(times[1])], [0.0, 1.0])
        self.assert_output_list(times, 1.0, 3, [step])

    def test_o4_a_ramp_ending_just_before_d(self):
        ramp = curve_from_spec({"shape": "ramp", "end": 1 - 5e-10})
        times = output_times(1, 2, [ramp])
        self.assertEqual(times, [0.5, 1.0])
        self.assertEqual(ramp.factor(1.0), 1.0)
        self.assert_output_list(times, 1.0, 2, [ramp])

    def test_o5_a_pulse_ending_past_d(self):
        pulse = curve_from_spec({"shape": "triangular", "start": 0.75, "duration": 0.5, "value": 3})
        times = output_times(1, 1, [pulse])
        self.assertEqual(times, [0.75, 1.0])
        self.assertEqual(pulse.factor(1.0), 3.0)
        self.assert_output_list(times, 1.0, 1, [pulse])

    def test_o6_the_end_of_a_pulse_as_computed(self):
        pulse = curve_from_spec(O6)
        self.assertEqual(0.2 + 0.4, O6_END)
        times = output_times(1, 1, [pulse])
        self.assertEqual(times, O6_TIMES)
        self.assertEqual(pulse.factor(0.4), 3.0)
        self.assertEqual(pulse.factor(O6_END), 0.0)
        self.assert_output_list(times, 1.0, 1, [pulse])


class P3Csv(_Base):
    def test_p3_c_reads_to_t_points(self):
        points = read_csv_points(self.csv("c.csv", C_TEXT))
        self.assertEqual(points, [(0.5, 0.2), (1.0, 1.0), (3.0, -0.5)])
        curve = curve_from_spec({"shape": "table", "csv": self.csv("c2.csv", C_TEXT)})
        self.assertEqual(curve.parameters["points"], [(0.5, 0.2), (1.0, 1.0), (3.0, -0.5)])

    def test_byte_order_mark_and_crlf_read_the_same(self):
        path = self.folder / "c_windows.csv"
        path.write_bytes(b"\xef\xbb\xbf" + C_TEXT.replace("\n", "\r\n").encode("utf-8"))
        self.assertEqual(read_csv_points(str(path)), [(0.5, 0.2), (1.0, 1.0), (3.0, -0.5)])
        self.assertEqual(read_csv_points(path), [(0.5, 0.2), (1.0, 1.0), (3.0, -0.5)])

    def test_10000_lines_accepted(self):
        text = "".join(f"{k},0\n" for k in range(10000))
        self.assertEqual(len(read_csv_points(self.csv("full.csv", text))), 10000)


class P4Refusals(_Base):
    """One row per refusal of P4 (R1 to R10), F1 to F5, and the R11 rows of A3."""

    def rows(self):
        c = self.csv
        many = [[k, 0] for k in range(10001)]
        merged_many = [[(k + 0.5) / 150, 0] for k in range(100)]
        return [
            ("R1 F2 a typed jump", "not_increasing",
             lambda: curve_from_spec({"shape": "table", "points": [[0, 0], [1, 0], [1, 1], [2, 1]]}),
             ("point 3", "point 2", "time 1.0")),
            ("R1 sampling at [0.1, 0.1]", "not_increasing", lambda: sample(curve_from_spec(T), [0.1, 0.1]),
             ("time 2", "time 1", "0.1")),
            ("R1 csv lines", "not_increasing", lambda: read_csv_points(c("r1.csv", "0,0\n\n1,1\n1,2\n")),
             ("line 4", "line 3", "time 1.0")),
            ("R2 negative table time", "negative_time",
             lambda: curve_from_spec({"shape": "table", "points": [[-0.5, 0], [1, 1]]}),
             ("point 1", "-0.5", "cannot be negative (times start at 0)")),
            ("R2 shape start -1", "negative_time", lambda: curve_from_spec({"shape": "ramp", "start": -1, "end": 1}),
             ("'start'", "-1.0", "cannot be negative (times start at 0)")),
            ("R2 sampling time", "negative_time", lambda: sample(curve_from_spec(T), [-0.25]),
             ("Sampling time 1", "-0.25", "cannot be negative")),
            ("R3 inf factor", "not_finite", lambda: curve_from_spec({"shape": "table", "points": [[0, 0], [1, math.inf]]}),
             ("point 2", "inf")),
            ("R3 csv nan", "not_finite", lambda: read_csv_points(c("r3.csv", "0,0\n1,nan\n")), ("line 2", "nan")),
            ("R3 nan parameter", "not_finite", lambda: curve_from_spec({"shape": "step", "value": math.nan}),
             ("'value'", "nan")),
            ("R3 an int too large for a double", "not_finite", lambda: curve_from_spec({"shape": "step", "value": 10 ** 400}),
             ("'value'", "finite")),
            ("R4 one point", "too_few", lambda: curve_from_spec({"shape": "table", "points": [[0, 0]]}),
             ("1 point", "at least 2")),
            ("R4 10,001 points", "too_many", lambda: curve_from_spec({"shape": "table", "points": many}),
             ("10001 points", "at most 10000")),
            ("R4 csv of one data line", "too_few", lambda: read_csv_points(c("r4.csv", "time,factor\n0,1\n")),
             ("1 data line", "at least 2")),
            ("R4 csv of 10,001 data lines, stopped there", "too_many",
             lambda: read_csv_points(c("r4b.csv", "".join(f"{k},0\n" for k in range(10001)) + "abc\n")),
             ("line 10001", "at most 10000")),
            ("R5a a cell abc on line 2", "csv_unreadable", lambda: read_csv_points(c("r5.csv", "0,0\nabc,1\n")),
             ("line 2", "'abc'", "r5.csv")),
            ("R5a a path that does not exist", "csv_unreadable",
             lambda: read_csv_points(str(self.folder / "missing.csv")), ("missing.csv", "No such file")),
            ("R5b three columns", "csv_columns", lambda: read_csv_points(c("r5b.csv", "0,0\n0,0,1\n")),
             ("3 columns", "line 2", "exactly 2")),
            ("F4 semicolons", "csv_columns", lambda: read_csv_points(c("f4.csv", C_TEXT.replace(",", ";"))),
             ("1 column", "line 1")),
            ("R6a cosine", "unknown_shape", lambda: curve_from_spec({"shape": "cosine"}),
             ("'cosine'", "table", "ramp", "step", "sine", "half_sine", "rectangular", "triangular")),
            ("R6b a ramp with duration", "unknown_parameter",
             lambda: curve_from_spec({"shape": "ramp", "end": 1, "duration": 2}),
             ("'duration'", "start, end, value, smooth")),
            ("R6b a table with points and csv", "unknown_parameter",
             lambda: curve_from_spec({"shape": "table", "points": T["points"], "csv": "c.csv"}), ("never from both",)),
            ("R7 F3 201 output times", "too_many_output_times", lambda: output_times(1, 201, []), ("201", "200")),
            ("R7 250 after the merge", "too_many_output_times",
             lambda: output_times(1, 150, [curve_from_spec({"shape": "table", "points": merged_many})]),
             ("250 output times after", "200")),
            ("R8 half_sine without duration", "missing_parameter", lambda: curve_from_spec({"shape": "half_sine"}),
             ("'duration'", "no default")),
            ("R8 a spec without shape", "missing_parameter", lambda: curve_from_spec({"value": 1}), ("'shape'",)),
            ("R8 a table without points or csv", "missing_parameter", lambda: curve_from_spec({"shape": "table"}),
             ("'points'", "'csv'")),
            ("R9 ramp end before start", "out_of_range", lambda: curve_from_spec({"shape": "ramp", "start": 2, "end": 1}),
             ("end", "(1.0)", "(2.0)")),
            ("R9 ramp end at start", "out_of_range", lambda: curve_from_spec({"shape": "ramp", "start": 1, "end": 1}),
             ("end", "(1.0)")),
            ("R9 duration 0", "out_of_range", lambda: curve_from_spec({"shape": "rectangular", "duration": 0}),
             ("'duration'", "above 0", "0.0")),
            ("R9 duration -1", "out_of_range", lambda: curve_from_spec({"shape": "half_sine", "duration": -1}),
             ("'duration'", "above 0", "-1.0")),
            ("R9 frequency 0", "out_of_range", lambda: curve_from_spec({"shape": "sine", "frequency": 0}),
             ("'frequency'", "above 0")),
            ("R9 frequency -1", "out_of_range", lambda: curve_from_spec({"shape": "sine", "frequency": -1}),
             ("'frequency'", "-1.0")),
            ("R9 peak_at 0", "out_of_range",
             lambda: curve_from_spec({"shape": "triangular", "duration": 1, "peak_at": 0}), ("'peak_at'", "(0, 1)", "0.0")),
            ("F1 peak_at 1.0", "out_of_range",
             lambda: curve_from_spec({"shape": "triangular", "duration": 1, "peak_at": 1.0}), ("'peak_at'", "(0, 1)", "1.0")),
            ("R9 peak_at 1.5", "out_of_range",
             lambda: curve_from_spec({"shape": "triangular", "duration": 1, "peak_at": 1.5}), ("'peak_at'", "1.5")),
            ("R9 n 0", "out_of_range", lambda: output_times(1, 0, []), ("number of output times", "at least 1", "0")),
            ("R9 n -3", "out_of_range", lambda: output_times(1, -3, []), ("number of output times", "-3")),
            ("R9 n 2.5", "out_of_range", lambda: output_times(1, 2.5, []), ("whole number", "2.5")),
            ("R9 D 0", "out_of_range", lambda: output_times(0, 4, []), ("duration of the history", "above 0", "0")),
            ("R9 D -1", "out_of_range", lambda: output_times(-1, 4, []), ("duration of the history", "-1")),
            ("R9 D nan", "out_of_range", lambda: output_times(math.nan, 4, []), ("duration of the history", "nan")),
            ("R9 D inf", "out_of_range", lambda: output_times(math.inf, 4, []), ("duration of the history", "inf")),
            ("R10 a pulse of 5e-10 in D = 1", "corners_merge",
             lambda: output_times(1, 1, [curve_from_spec({"shape": "rectangular", "duration": 5e-10})]),
             ("rectangular", "2.5e-10", "5e-10")),
            ("R10 round 2, C-1: the pulse chained through two steps", "corners_merge",
             lambda: output_times(1, 1, [curve_from_spec(spec) for spec in [C1_PULSE] + C1_STEPS]),
             ("Curve 1", "rectangular", f"{0.3!r} and {C1_MID!r}", "one output time")),
            ("R10 round 2: a ramp chained through one step", "corners_merge",
             lambda: output_times(1, 1, [curve_from_spec(C1_RAMP_STEP), curve_from_spec(C1_RAMP)]),
             ("Curve 2", "ramp", f"{0.5!r} and {0.5 + 1.5e-9!r}")),
            ("R10 round 2: a peak chained into the group of 0", "corners_merge",
             lambda: output_times(1, 1, [curve_from_spec(C1_ZERO_PULSE), curve_from_spec(C1_ZERO_STEP)]),
             ("Curve 1", "triangular", f"{0.0!r} and {1.2e-9!r}")),
            ("R11 a factor typed true", "wrong_type",
             lambda: curve_from_spec({"shape": "table", "points": [[0, True], [1, 1]]}),
             ("factor of point 1", "True", "bool")),
            ("R11 a time typed as the text 1", "wrong_type",
             lambda: curve_from_spec({"shape": "table", "points": [[0, 0], ["1", 1]]}),
             ("time of point 2", "'1'", "str")),
            ("R11 smooth as the text false", "wrong_type",
             lambda: curve_from_spec({"shape": "ramp", "end": 1, "smooth": "false"}), ("'smooth'", "'false'", "true or false")),
            ("R11 smooth as 0", "wrong_type",
             lambda: curve_from_spec({"shape": "ramp", "end": 1, "smooth": 0}), ("'smooth'", "0 (int)")),
            ("R11 points as a text", "wrong_type",
             lambda: curve_from_spec({"shape": "table", "points": "[[0, 0], [1, 1]]"}), ("list of [time, factor] pairs", "str")),
            ("R11 points as an object", "wrong_type",
             lambda: curve_from_spec({"shape": "table", "points": {"0": 0}}), ("list of [time, factor] pairs", "dict")),
            ("R11 a point of one number", "wrong_type",
             lambda: curve_from_spec({"shape": "table", "points": [[0.5], [1, 1]]}), ("Point 1", "pair", "[0.5]")),
            ("R11 a point of three numbers", "wrong_type",
             lambda: curve_from_spec({"shape": "table", "points": [[0, 0], [1, 1, 5]]}), ("Point 2", "pair", "[1, 1, 5]")),
            ("R11 csv not a path text", "wrong_type", lambda: curve_from_spec({"shape": "table", "csv": 5}),
             ("csv", "5", "int")),
            ("R11 a spec that is no object", "wrong_type", lambda: curve_from_spec(["table"]), ("'shape'", "list")),
            ("R11 a shape that is no text", "wrong_type", lambda: curve_from_spec({"shape": 5}), ("shape", "5", "int")),
            ("R11 n true", "wrong_type", lambda: output_times(1, True, []), ("number of output times", "True", "bool")),
            ("R11 n as a text", "wrong_type", lambda: output_times(1, "4", []), ("number of output times", "'4'")),
            ("R11 D as a text", "wrong_type", lambda: output_times("1", 4, []), ("duration of the history", "'1'")),
            ("R11 value typed true", "wrong_type",
             lambda: curve_from_spec({"shape": "rectangular", "duration": 1, "value": True}), ("'value'", "True")),
            ("R11 frequency as a text", "wrong_type", lambda: curve_from_spec({"shape": "sine", "frequency": "2"}),
             ("'frequency'", "'2'")),
            ("R11 at null", "wrong_type", lambda: curve_from_spec({"shape": "step", "at": None}), ("'at'", "None")),
            ("R11 a factor asked at a time typed true", "wrong_type", lambda: curve_from_spec(T).factor(True),
             ("time at which", "True")),
            ("R11 sampling times as a text", "wrong_type", lambda: sample(curve_from_spec(T), "0.1"),
             ("sampling times", "str")),
            ("R11 sampling a spec", "wrong_type", lambda: sample(S0, [0.0]), ("curve_from_spec", "dict")),
            ("R11 curves that are no list", "wrong_type", lambda: output_times(1, 4, curve_from_spec(S0)),
             ("curves of a history", "<load curve step>")),
            ("R11 a curve that is a spec", "wrong_type", lambda: output_times(1, 4, [S0]), ("Curve 1", "dict")),
        ]

    def test_p4_every_refusal(self):
        messages = []
        for name, branch, call, words in self.rows():
            with self.subTest(row=name):
                messages.append(self.refused(branch, call, *words))
        self.assertEqual(len(messages), len(set(messages)), "two rows gave one message")

    def test_every_branch_is_listed(self):
        self.assertEqual(set(load_curves.BRANCHES), BRANCHES)
        self.assertEqual(len(load_curves.BRANCHES), 14)
        self.assertEqual({branch for _, branch, _, _ in self.rows()}, BRANCHES)

    def test_a6_header_rule(self):
        """A first line is a header only when neither cell reads as a number; a mistyped first
        data row is refused, never dropped."""
        self.refused("csv_unreadable", lambda: read_csv_points(self.csv("h1.csv", "time,0.5\n0.5,0.2\n1,1\n")),
                     "line 1", "'time'", "header")
        self.refused("csv_unreadable", lambda: read_csv_points(self.csv("h2.csv", "O.5,0.2\n1.0,1.0\n3.0,-0.5\n")),
                     "line 1", "'O.5'")
        self.assertEqual(read_csv_points(self.csv("h3.csv", "\n\ntime,factor\n0,0\n1,1\n")), [(0.0, 0.0), (1.0, 1.0)])
        # a second line of words is no header
        self.refused("csv_unreadable", lambda: read_csv_points(self.csv("h4.csv", "time,factor\nt,f\n0,0\n1,1\n")),
                     "line 2", "'t'")

    def test_10000_points_accepted(self):
        curve = curve_from_spec({"shape": "table", "points": [[k, 0] for k in range(10000)]})
        self.assertEqual(len(curve.parameters["points"]), 10000)


class P5ClosingRule(_Base):
    def check_table(self, curve, times, hand_table, duration):
        table = sample(curve, [0.0] + times)
        self.assertTrue(all(isinstance(t, float) and isinstance(f, float) for t, f in table))
        self.assertEqual(table[0], (0.0, curve.factor(0.0)))
        self.assertEqual(table[-1][0], duration)
        self.assertTrue(all(a[0] < b[0] for a, b in zip(table, table[1:])))
        self.assertEqual([t for t, _ in table[1:]], times)
        for t, f in table:
            self.assertEqual(f, curve.factor(t))
        self.assertEqual(len(table), len(hand_table))
        for (t, f), (hand_t, hand_f) in zip(table, hand_table):
            self.assertLessEqual(abs(t - hand_t), 1e-12 * duration)
            self.assertLessEqual(abs(f - hand_f), TOL, (t, f, hand_f))
        for t, hand_f in hand_table:
            self.assertLessEqual(abs(interpolate(table, t) - hand_f), TOL, (t, hand_f))

    def test_p5_o2(self):
        sine, pulse = curve_from_spec(SN), curve_from_spec(R0)
        times = output_times(1, 4, [sine, pulse])
        self.check_table(sine, times, SN_TABLE, 1.0)
        self.check_table(pulse, times, R0_TABLE, 1.0)
        self.assertEqual(pulse.factor(0.0625), 3.0)     # R0 is solved at a time with factor 3

    def test_p5_o6(self):
        pulse = curve_from_spec(O6)
        self.check_table(pulse, output_times(1, 1, [pulse]), O6_TABLE, 1.0)


class P6Purity(_Base):
    def test_p6_imports_only_the_standard_library_and_logging_setup(self):
        tree = ast.parse(MODULE.read_text(encoding="utf-8"))
        imported = sorted(alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names)
        self.assertEqual(imported, ["bisect", "math", "os", "re"])
        froms = sorted((node.module, tuple(alias.name for alias in node.names))
                       for node in ast.walk(tree) if isinstance(node, ast.ImportFrom))
        self.assertEqual(froms, [("__future__", ("annotations",)), ("core.logging_setup", ("PipelineError",))])

    def test_p6_no_word_static(self):
        text = MODULE.read_text(encoding="utf-8").lower().replace("staticmethod", "")
        self.assertNotIn("static", text)


class A2CapsBeforeAllocation(_Base):
    def test_a2_refused_at_once(self):
        rows = (
            ("n = 10**9", lambda: output_times(1, 10 ** 9, []), "1000000000"),
            ("a sine of 1e8 per time unit over D = 1",
             lambda: output_times(1, 4, [curve_from_spec({"shape": "sine", "frequency": 1e8})]), "2000"),
            ("its corners and peaks alone",
             lambda: curve_from_spec({"shape": "sine", "frequency": 1e8}).corners_and_peaks(1), "2000"),
        )
        for name, call, word in rows:
            with self.subTest(row=name):
                start = time.perf_counter()
                self.refused("too_many_output_times", call, word)
                self.assertLess(time.perf_counter() - start, 0.5)

    def test_a2_work_cap_at_2000_candidates(self):
        """n + the corners inside D = 2,000 passes the work cap (then refused after the merge);
        2,001 is refused before any candidate list."""
        at_cap = curve_from_spec({"shape": "table", "points": [[k / 2000, 0] for k in range(1, 1801)]})
        over = curve_from_spec({"shape": "table", "points": [[k / 2000, 0] for k in range(1, 1802)]})
        self.refused("too_many_output_times", lambda: output_times(1, 200, [at_cap]), "after", "200")
        self.refused("too_many_output_times", lambda: output_times(1, 200, [over]), "candidate", "2000", "1801")

    def test_a2_200_counted_after_the_merge(self):
        step = curve_from_spec({"shape": "step", "at": 0.5})
        times = output_times(1, 200, [step])
        self.assertEqual(len(times), 200)
        self.assertEqual(times[-1], 1.0)


class A4LastIsD(_Base):
    def test_a4_d_03(self):
        times = output_times(0.3, 3, [])
        self.assertEqual(times[-1], 0.3)                  # bitwise
        self.assert_times(times, [0.1, 0.2, 0.3], 0.3)
        # merge tolerance 1e-9 x 0.3 = 3e-10: 2e-10 merges, 6e-10 does not
        at = 0.1 + 2e-10
        times = output_times(0.3, 3, [curve_from_spec({"shape": "step", "at": at})])
        self.assertEqual(len(times), 3)
        self.assertEqual(times[0], at)
        at = 0.1 + 6e-10
        times = output_times(0.3, 3, [curve_from_spec({"shape": "step", "at": at})])
        self.assertEqual(len(times), 4)
        self.assertEqual(times[1], at)

    def test_a4_the_same_history_in_another_unit(self):
        """D = 1000 (ms) with the step 5e-7 after D/3: the tolerance is 1e-6, so one time, as in
        seconds (O3)."""
        at = 1000 / 3 + 5e-7
        times = output_times(1000, 3, [curve_from_spec({"shape": "step", "at": at})])
        self.assertEqual(len(times), 3)
        self.assertEqual(times[0], at)
        self.assertEqual(times[-1], 1000.0)


class A5PublicNames(_Base):
    def test_a5_names_and_caps(self):
        for name in ("curve_from_spec", "read_csv_points", "output_times", "sample", "Curve", "LoadCurveError"):
            self.assertTrue(hasattr(load_curves, name), name)
        curve = curve_from_spec(S0)
        self.assertIsInstance(curve, load_curves.Curve)
        self.assertTrue(callable(curve.factor) and callable(curve.corners_and_peaks))
        self.assertEqual(curve.shape, "step")
        # PROVISIONAL caps and tolerance, by literal
        self.assertEqual(load_curves.MAX_TABLE_POINTS, 10000)
        self.assertEqual(load_curves.MAX_OUTPUT_TIMES, 200)
        self.assertEqual(load_curves.MAX_CANDIDATE_TIMES, 2000)
        self.assertEqual(load_curves.MERGE_REL_TOL, 1e-9)
        self.assertEqual(load_curves.SHAPES,
                         ("table", "ramp", "step", "sine", "half_sine", "rectangular", "triangular"))
        self.assertTrue(issubclass(LoadCurveError, PipelineError))


class Round2ChainedMerge(_Base):
    """C-1: each curve the three "round 2" rows of P4 refuse keeps its corners as output times of
    their own when the curves between them are left out, so the refusal comes from the chain alone;
    curves of one corner each still merge as in round 1."""

    def test_the_pulse_alone_keeps_its_factor_3(self):
        pulse = curve_from_spec(C1_PULSE)
        times = output_times(1, 1, [pulse])
        self.assertEqual(times, [0.3, C1_MID, C1_END, 1.0])
        self.assertEqual(sample(pulse, [0.0] + times),
                         [(0.0, 0.0), (0.3, 3.0), (C1_MID, 3.0), (C1_END, 0.0), (1.0, 0.0)])
        self.assert_output_list(times, 1.0, 1, [pulse])

    def test_the_ramp_alone_and_the_step_alone(self):
        self.assertEqual(output_times(1, 1, [curve_from_spec(C1_RAMP)]), [0.5, 0.5 + 1.5e-9, 1.0])
        self.assertEqual(output_times(1, 1, [curve_from_spec(C1_RAMP_STEP)]), [0.5 + 0.75e-9, 1.0])

    def test_the_pulse_from_0_alone(self):
        self.assertEqual(output_times(1, 1, [curve_from_spec(C1_ZERO_PULSE)]), [1.2e-9, 2.4e-9, 1.0])

    def test_three_steps_of_one_corner_each_still_merge(self):
        """Three steps 0.55e-9 apart make ONE output time, the last step's, where all three are on:
        the refusal holds only for two corners of one curve."""
        steps = [curve_from_spec({"shape": "step", "at": 0.3 + k * 0.55e-9}) for k in range(3)]
        times = output_times(1, 1, steps)
        self.assertEqual(times, [0.3 + 2 * 0.55e-9, 1.0])
        self.assertEqual([step.factor(times[0]) for step in steps], [1.0, 1.0, 1.0])


class N3ShownCutFirst(_Base):
    """N-3: a large wrong-typed input is cut BEFORE it is written into a refusal, never copied
    whole. The inputs are made before the trace starts; the bound of 1,000,000 bytes is a test
    threshold for inputs of about 10 MB (a whole copy is about 10 MB)."""

    def test_n3_large_inputs_are_not_copied(self):
        text = "x" * 10_000_000
        numbers = list(range(1_000_000))
        rows = (
            ("points typed as a text of 10 MB", lambda: curve_from_spec({"shape": "table", "points": text}),
             "'" + "x" * 56 + "..."),
            ("a point of a million numbers", lambda: curve_from_spec({"shape": "table", "points": [[0, 0], numbers]}),
             repr(numbers[:30])[:57] + "..."),
            ("a shape of 10 MB", lambda: curve_from_spec({"shape": text}), "'" + "x" * 56 + "..."),
        )
        for name, call, shown in rows:
            with self.subTest(row=name):
                tracemalloc.start()
                try:
                    with self.assertRaises(LoadCurveError) as caught:
                        call()
                    peak = tracemalloc.get_traced_memory()[1]
                finally:
                    tracemalloc.stop()
                self.assertLess(peak, 1_000_000)
                message = str(caught.exception)
                self.assertIn(shown, message)
                self.assertLess(len(message), 300)

    def test_n3_short_values_are_shown_whole(self):
        self.refused("wrong_type", lambda: curve_from_spec({"shape": "table", "points": [(0.5,), [1, 1]]}),
                     "but it is (0.5,).")
        self.refused("wrong_type", lambda: curve_from_spec({"shape": "table", "points": {"0": 0, "a": [1, None]}}),
                     "{'0': 0, 'a': [1, None]} (dict)")
        self.refused("wrong_type", lambda: curve_from_spec({"shape": "step", "at": b"1"}), "b'1' (bytes)")


if __name__ == "__main__":
    unittest.main()
