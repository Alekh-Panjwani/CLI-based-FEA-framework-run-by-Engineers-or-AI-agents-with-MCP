"""G8.2.2.b1: the load-history read-back names every curve whose largest factor is never solved
(solving.history_options.cut_curves and curve_statements; the note of `fea presolve-check`).

Driven in process; nothing is meshed or solved and no Gmsh is loaded: the project is a skeleton
(core.project_files) whose tag manifest is hand-made (the fixture of
tests/test_history_settings_g822b.py), and the runs are written by `fea setup --config`'s own
function (setup_config.write_run_from_config). Two real child processes of tools.presolve_check
(text and --json), no solver.

Rows (PLAN.md D-1..D-5 and Amendment A; PLAN_CASES.md, the hand values of BENCHMARK.md):
  C1-C9  each benchmark row: steps, peak, end, OWN, SOLVED (1e-12), WHERE, the first time OWN is
         reached, and the whole read-back of the written run (S1, S2, S3, S4); c1_tet and c1_hex
         equal but for the run name (S6)
  S5     `fea presolve-check` on every row: PASSED, exit 0, the seven keys; the note is the PASSED
         note and then the read-back's statements on the run's curves, byte-equal (A1, A2); the text
         door prints the PASSED line and then each statement on its own line; C5 and a run without
         a history (K0) as at the parent
  A3     the Critic's sine row (amplitude -1, mean 0.5: the trough of larger size, t 0.75)
  A4     a peak merged away inside the duration (its own wording, t with ten digits); a table with
         its largest factor at 0 AND after the duration (two lines); +s and -s
  A5     a run without HISTORY never computes the statements; a fault inside gives INTERNAL_ERROR
  D-2    the margin: a gap of 2e-10 x OWN gives no line; a curve with OWN 0 gives none

Run with:
    FEA_NO_GUI=1 python -m unittest tests.test_history_cut_g822b1 -v
"""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core import load_curves, project_files, run_layout
from core.load_curves import LoadCurveError
from solving import history_options as ho
from tagging import setup_config
from tests.test_history_settings_g822b import BASE_TEXT, h1, write_hand_run
from tools import presolve_check

ROOT = Path(__file__).resolve().parent.parent
PROJECT = "g822b1"
TOL = 1e-12
TAGS = ["FIXED_END", "LOAD_FACE", "SIDES"]
FIX = {"target": "FIXED_END", "dof": [1, 2, 3]}
PASSED_TEXT = "pre-solve checks passed; mesh, tags, element types and solver were NOT checked"

SIN36 = 0.5877852522924731      # sin(0.2 pi) = sin(0.8 pi), BENCHMARK.md:12
SIN72 = 0.9510565162951535      # sin(0.4 pi), BENCHMARK.md:19


def case(name: str, spec: dict, duration, count: int, *more_loads, curves=None) -> dict:
    """One force on LOAD_FACE [0, -500, 0] N on the curve `name` (PLAN_CASES.md:8), FIXED_END held."""
    return {"material": "ss304", "constraints": [FIX],
            "loads": [{"target": "LOAD_FACE", "type": "force", "vector": [0, -500, 0], "curve": name}, *more_loads],
            "curves": dict(curves or {name: spec}),
            "history": {"duration": duration, "output_count": count, "response": "LOAD_FACE"}}


def head(duration: str, count: int, steps: int) -> str:
    return (f"Load history: duration {duration}, {count} output times asked -> {steps} steps to be solved "
            f"(one per output time; corners and peaks of the curves added).")


TAB_POINTS = [[0, 0], [1, 0.5], [3, 1.5], [4, -2.0], [5, 0.25]]

# id -> (run(s), configuration, steps, peak list, end, OWN, SOLVED, WHERE or None (no cut line),
#        first time OWN is reached or None, the read-back lines after "Written: <path>")
ROWS = {
    "C1": (("c1_tet", "c1_hex"),
           case("cut_half_sine", {"shape": "half_sine", "start": 0.9, "duration": 0.5, "value": 3}, 1, 4),
           5, [3 * SIN36], 3 * SIN36, 3.0, 3 * SIN36, ho.WHERE_AFTER, 1.15,
           [head("1", 4, 5), "force LOAD_FACE: curve cut_half_sine (half_sine), peak 1.76336, end 1.76336",
            "Curve cut_half_sine: its largest factor 3 is reached at time 1.15, after the duration 1, so it is "
            "never solved; the largest solved factor is 1.76336.",
            "Response place: LOAD_FACE"]),
    "C2": (("c2",), case("late_ramp", {"shape": "ramp", "end": 2.5, "value": -4}, 1, 4),
           4, [-1.6], -1.6, 4.0, 1.6, ho.WHERE_AFTER, 2.5,
           [head("1", 4, 4), "force LOAD_FACE: curve late_ramp (ramp), peak -1.6, end -1.6",
            "Curve late_ramp: its largest factor -4 is reached at time 2.5, after the duration 1, so it is never "
            "solved; the largest solved factor is -1.6.",
            "Response place: LOAD_FACE"]),
    "C3": (("c3",), case("late_step", {"shape": "step", "at": 1.5, "value": 2}, 1, 2),
           2, [0.0], 0.0, 2.0, 0.0, ho.WHERE_AFTER, 1.5,
           [head("1", 2, 2), "force LOAD_FACE: curve late_step (step), peak 0, end 0",
            "Curve late_step: its largest factor 2 is reached at time 1.5, after the duration 1, so it is never "
            "solved; the largest solved factor is 0.",
            "Response place: LOAD_FACE"]),
    "C4": (("c4",), case("peak_at_zero", {"shape": "table", "points": [[0, 2], [1, 0]]}, 1, 2),
           2, [1.0], 0.0, 2.0, 1.0, ho.WHERE_ZERO, 0.0,
           [head("1", 2, 2), "force LOAD_FACE: curve peak_at_zero (table), peak 1, end 0",
            "Curve peak_at_zero: its largest factor 2 stands at time 0, which is never an output time, so it is "
            "never solved; the largest solved factor is 1.",
            "Response place: LOAD_FACE"]),
    "C6": (("c6",), case("tab", {"shape": "table", "points": TAB_POINTS}, 2, 4),
           4, [1.0], 1.0, 2.0, 1.0, None, None,
           [head("2", 4, 4), "force LOAD_FACE: curve tab (table), peak 1, end 1",
            "Curve tab: 3 points after the duration 2 are not solved (largest |factor| among them 2); largest "
            "|factor| inside the duration 1.",
            "Response place: LOAD_FACE"]),
    "C7": (("c7",), case("cut_rect", {"shape": "rectangular", "start": 0.9, "duration": 0.5, "value": 3}, 1, 4),
           5, [3.0], 3.0, 3.0, 3.0, None, None,
           [head("1", 4, 5), "force LOAD_FACE: curve cut_rect (rectangular), peak 3, end 3",
            "Response place: LOAD_FACE"]),
    "C8": (("c8",), case("cut_sine", {"shape": "sine", "amplitude": 1, "frequency": 1, "start": 0, "mean": -0.5},
                         0.4, 2),
           3, [0.5], -0.5 + SIN36, 1.5, 0.5, ho.WHERE_AFTER, 0.75,
           [head("0.4", 2, 3), "force LOAD_FACE: curve cut_sine (sine), peak 0.5, end 0.0877853",
            "Curve cut_sine: its largest factor -1.5 is reached at time 0.75, after the duration 0.4, so it is "
            "never solved; the largest solved factor is 0.5.",
            "Response place: LOAD_FACE"]),
    "C9": (("c9",), case("zero_and_late", {"shape": "table", "points": [[0, 5], [1, 0], [3, 2]]}, 2, 2),
           2, [1.0], 1.0, 5.0, 1.0, ho.WHERE_ZERO, 0.0,
           [head("2", 2, 2), "force LOAD_FACE: curve zero_and_late (table), peak 1, end 1",
            "Curve zero_and_late: 1 point after the duration 2 is not solved (largest |factor| among them 2); "
            "largest |factor| inside the duration 1.",
            "Curve zero_and_late: its largest factor 5 stands at time 0, which is never an output time, so it is "
            "never solved; the largest solved factor is 1.",
            "Response place: LOAD_FACE"]),
}
C5_LINES = [head("1", 4, 7), "force LOAD_FACE: curve pulse (half_sine), peak 3, end 0",
            "pressure LOAD_FACE: curve wave (sine), peak 0.9, end 0.1",
            "pressure SIDES: no curve, held at full value for the whole history", "Response place: LOAD_FACE"]
K0 = {"material": "ss304", "constraints": [FIX],
      "loads": [{"target": "LOAD_FACE", "type": "force", "vector": [0, -500, 0]}]}

F = {}      # the fixture of this module


def setUpModule():
    holder = tempfile.TemporaryDirectory(prefix="g822b1_")
    unittest.addModuleCleanup(holder.cleanup)
    tmp = Path(os.path.realpath(holder.name))
    project = tmp / "projects" / PROJECT
    project_files.ensure_project_files(project)
    write_hand_run(project, "r0", BASE_TEXT)
    paths = {}
    configs = {"c5": h1(), "k0": K0}
    for runs, config, *_ in ROWS.values():
        configs.update({run: config for run in runs})
    for run, config in configs.items():
        paths[run] = setup_config.write_run_from_config(project, run, config, physical_defaults=True, notes=[],
                                                        config_dir=None)
    F.update(tmp=tmp, project=project, paths=paths)


def readback_of(config: dict) -> dict:
    """readback() of a configuration that history_problems passes (asserted)."""
    keys = dict(curves=config["curves"], history=config["history"], loads=config["loads"],
                constraints=config["constraints"], gravity=config.get("gravity"))
    problems = ho.history_problems(**keys, tag_names=TAGS)
    if problems:
        raise AssertionError(problems)
    return ho.readback(**keys)


def statements_of(lines: list) -> list:
    """The lines of a read-back that are statements on curves (each begins "Curve ")."""
    return [line for line in lines if line.startswith("Curve ")]


# ------------------------------------------------------------------------------- S4: in process
class RowValueTests(unittest.TestCase):
    """S4 (and A3 of PLAN.md): steps, peak, end, OWN, SOLVED of every row within 1e-12; WHERE, the
    first time OWN is reached and YES/NO exact."""

    def test_rows(self):
        for row, (_, config, steps, peak, end, own, solved, where, reached, _lines) in ROWS.items():
            with self.subTest(row):
                found = readback_of(config)
                self.assertEqual(found["steps"], steps)
                [load] = found["loads"]
                self.assertEqual(len(load["peak"]), len(peak))
                for got, want in zip(load["peak"], peak):
                    self.assertLessEqual(abs(got - want), TOL)
                self.assertLessEqual(abs(load["end"] - end), TOL)
                [(name, spec)] = config["curves"].items()
                curve = load_curves.curve_from_spec(spec)
                self.assertLessEqual(abs(ho._largest(curve)[0] - own), TOL)
                at_times = max(abs(curve.factor(time)) for time in found["output_times"])
                self.assertLessEqual(abs(at_times - solved), TOL)
                if where is None:
                    self.assertEqual(found["cut_curves"], [])
                    continue
                [item] = found["cut_curves"]
                self.assertEqual(sorted(item), ["curve", "own", "own_values", "reached_at", "shape", "solved",
                                                "solved_values", "where"])
                self.assertEqual((item["curve"], item["where"]), (name, where))
                self.assertLessEqual(abs(item["own"] - own), TOL)
                self.assertLessEqual(abs(item["solved"] - solved), TOL)
                self.assertLessEqual(abs(item["reached_at"] - reached), TOL)

    def test_c5_h1_has_no_cut_line(self):
        found = readback_of(h1())
        self.assertEqual(found["cut_curves"], [])
        self.assertEqual(ho.readback_lines(found), C5_LINES)
        self.assertEqual(ho.curve_statements(found), [])

    def test_c6_one_points_line_and_no_cut_line(self):
        lines = ho.readback_lines(readback_of(ROWS["C6"][1]))
        self.assertEqual(len(statements_of(lines)), 1)
        self.assertIn("points after the duration", statements_of(lines)[0])

    def test_lines_of_every_row(self):
        for row, (_, config, *_, lines) in ROWS.items():
            with self.subTest(row):
                found = readback_of(config)
                self.assertEqual(ho.readback_lines(found), lines)
                self.assertEqual(ho.curve_statements(found), statements_of(lines))


class AmendmentRowTests(unittest.TestCase):
    """A3 and A4 of PLAN.md, the margin of D-2, and the order of D-3; in process."""

    def one_cut(self, name: str, spec: dict, duration, count: int) -> tuple[dict, list]:
        found = readback_of(case(name, spec, duration, count))
        return found, ho.curve_statements(found)

    def test_a3_the_critics_sine_row(self):
        found, lines = self.one_cut("crit_sine", {"shape": "sine", "amplitude": -1, "mean": 0.5, "frequency": 1,
                                                  "start": 0}, 0.2, 2)
        [item] = found["cut_curves"]
        self.assertEqual(item["where"], ho.WHERE_AFTER)
        self.assertLessEqual(abs(item["own"] - 1.5), TOL)
        self.assertLessEqual(abs(item["reached_at"] - 0.75), TOL)         # the trough of -sin, not 0.25
        self.assertLessEqual(abs(item["solved"] - (SIN72 - 0.5)), TOL)    # |0.5 - sin(0.4 pi)|
        self.assertEqual(lines, ["Curve crit_sine: its largest factor 1.5 is reached at time 0.75, after the "
                                 "duration 0.2, so it is never solved; the largest solved factor is -0.451057."])

    def test_a4a_a_peak_merged_away_inside_the_duration(self):
        spec = {"shape": "triangular", "start": 1 - 1e-8, "duration": 2e-8, "value": 1, "peak_at": 0.475}
        found, lines = self.one_cut("merged", spec, 1, 1)
        self.assertEqual(found["steps"], 2)
        [item] = found["cut_curves"]
        self.assertEqual(item["where"], ho.WHERE_MERGED)
        self.assertLessEqual(abs(item["reached_at"] - (1 - 5e-10)), 1e-15)
        # f(D) = 1e-8 / 1.05e-8; the differences of numbers near 1 keep about 8 digits, so 1e-6
        self.assertLessEqual(abs(item["solved"] - 1e-8 / 1.05e-8), 1e-6)
        self.assertEqual(lines, ["Curve merged: its largest factor 1 is reached at time 0.9999999995, which is not "
                                 "an output time (it was merged with a nearby time), so it is never solved; the "
                                 "largest solved factor is 0.952381."])
        self.assertNotIn("after the duration", lines[0])

    def test_a4b_a_table_with_its_largest_factor_at_0_and_after_the_duration(self):
        found, lines = self.one_cut("both", {"shape": "table", "points": [[0, 2], [1, 0], [3, -2]]}, 1, 2)
        self.assertEqual(lines, [
            "Curve both: 1 point after the duration 1 is not solved (largest |factor| among them 2); largest "
            "|factor| inside the duration 1.",
            "Curve both: its largest factor 2 and -2 stands at time 0, which is never an output time, so it is "
            "never solved; the largest solved factor is 1."])

    def test_a4c_plus_and_minus(self):
        found, lines = self.one_cut("w", {"shape": "sine", "amplitude": 1, "frequency": 1}, 0.2, 2)
        self.assertEqual(lines, ["Curve w: its largest factor 1 and -1 is reached at time 0.25, after the duration "
                                 "0.2, so it is never solved; the largest solved factor is 0.951057."])
        found, lines = self.one_cut("s", {"shape": "table", "points": [[0, 3], [0.5, 1], [1, -1]]}, 1, 2)
        self.assertEqual(lines, ["Curve s: its largest factor 3 stands at time 0, which is never an output time, so "
                                 "it is never solved; the largest solved factor is 1 and -1."])

    def test_a_rectangular_pulse_after_the_duration(self):
        found, lines = self.one_cut("late_rect", {"shape": "rectangular", "start": 1.5, "duration": 1, "value": -2},
                                    1, 2)
        self.assertEqual(lines, ["Curve late_rect: its largest factor -2 is reached at time 1.5, after the duration "
                                 "1, so it is never solved; the largest solved factor is 0."])

    def test_d2_margin_and_own_zero(self):
        # BENCHMARK.md:52: the peak 0.9999999998 merges with D; OWN exceeds SOLVED by 2e-10 only
        found, lines = self.one_cut("near", {"shape": "triangular", "start": 0, "duration": 2, "value": 1,
                                             "peak_at": 0.4999999999}, 1, 2)
        self.assertLess(found["loads"][0]["peak"][0], 1.0)
        self.assertEqual((found["cut_curves"], lines), ([], []))
        found, lines = self.one_cut("flat", {"shape": "ramp", "end": 2, "value": 0}, 1, 2)
        self.assertEqual((found["cut_curves"], lines), ([], []))

    def test_d3_order_points_lines_then_cut_lines_in_curves_order(self):
        config = case("zero_and_late", None, 2, 2,
                      {"target": "SIDES", "type": "pressure", "magnitude": 0.1, "curve": "late_step"},
                      curves={"zero_and_late": {"shape": "table", "points": [[0, 5], [1, 0], [3, 2]]},
                              "late_step": {"shape": "step", "at": 2.5, "value": 2}})
        lines = ho.curve_statements(readback_of(config))
        self.assertEqual([line.split(":")[0] + (" cut" if "its largest factor" in line else " points") for line in lines],
                         ["Curve zero_and_late points", "Curve zero_and_late cut", "Curve late_step cut"])

    def test_every_shape_has_a_rule_and_another_is_refused(self):
        specs = {"table": {"points": [[0, 0], [1, 1]]}, "ramp": {"end": 1}, "step": {"at": 0.5},
                 "sine": {"frequency": 1}, "half_sine": {"duration": 1}, "rectangular": {"duration": 1},
                 "triangular": {"duration": 1}}
        self.assertEqual(sorted(specs), sorted(load_curves.SHAPES))
        for shape, given in specs.items():
            with self.subTest(shape):
                ho.cut_curves({shape: load_curves.curve_from_spec(dict(given, shape=shape))}, [0.5, 1.0])

        class Cosine(load_curves.Curve):
            shape = "cosine"

            def _value(self, t):
                return 1.0

        with self.assertRaises(LoadCurveError) as raised:
            ho.cut_curves({"x": Cosine({})}, [1.0])
        self.assertEqual(raised.exception.branch, "unknown_shape")


# ------------------------------------------------------------------------------- S1, S2, S3, S6: written
class WrittenRunTests(unittest.TestCase):
    def test_s1_s2_s3_the_message_of_every_written_run(self):
        for row, (runs, *_, lines) in ROWS.items():
            for run in runs:
                with self.subTest(row=row, run=run):
                    path = F["paths"][run]
                    run_dir = path.parent
                    self.assertTrue(path.is_file())
                    self.assertTrue(run_layout.record_file(run_dir).is_file())
                    self.assertFalse(run_layout.mesh_file(run_dir).exists())
                    message = setup_config.written_message(path).splitlines()
                    self.assertEqual(message, [f"Written: {path}", *lines])
        self.assertEqual(setup_config.written_message(F["paths"]["c5"]).splitlines()[1:], C5_LINES)

    def test_s6_tet_and_hex_equal_but_for_the_run_name(self):
        tet, hex_ = F["paths"]["c1_tet"], F["paths"]["c1_hex"]
        self.assertEqual(tet.read_text(encoding="utf-8").replace("c1_tet", "c1_hex"), hex_.read_text(encoding="utf-8"))
        self.assertEqual(setup_config.written_message(tet).replace(str(tet), "P"),
                         setup_config.written_message(hex_).replace(str(hex_), "P"))


# ------------------------------------------------------------------------------- S5: presolve-check
class PresolveNoteTests(unittest.TestCase):
    def main(self, run: str, *flags) -> tuple:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = presolve_check.main([str(F["project"]), run, *flags])
        return code, out.getvalue()

    def parent_text(self, run: str) -> str:
        return f"fea presolve-check  {PROJECT}/{run}\nstatus: PRESOLVE_CHECKS_PASSED\n{PASSED_TEXT}\n"

    def test_s5_every_row_passes_and_its_note_carries_the_read_back_statements(self):
        for row, (runs, *_, lines) in ROWS.items():
            statements = statements_of(lines)
            for run in runs:
                with self.subTest(row=row, run=run):
                    result, handed = presolve_check.check_run_with_statements(F["project"], run)
                    self.assertEqual(list(result), ["command", "project", "run", "status", "exit_code",
                                                    "failed_checks", "note"])
                    self.assertEqual((result["status"], result["exit_code"], result["failed_checks"]),
                                     ("PRESOLVE_CHECKS_PASSED", 0, []))
                    self.assertEqual(handed, statements)
                    self.assertEqual(result["note"], " ".join([PASSED_TEXT, *statements]))
                    self.assertEqual(presolve_check.check_run(F["project"], run), result)
                    # the --json door (main) and the text door: the PASSED line, then each statement
                    code, out = self.main(run, "--json")
                    self.assertEqual((code, json.loads(out)), (0, result))
                    code, out = self.main(run)
                    self.assertEqual(code, 0)
                    if statements:
                        self.assertEqual(out, self.parent_text(run) + "".join(f"{line}\n" for line in statements))
                    else:
                        self.assertEqual(out, self.parent_text(run))

    def test_s5_c6_and_c9_carry_their_points_line_and_c9_its_cut_line(self):
        c6 = presolve_check.check_run(F["project"], "c6")["note"]
        self.assertIn("Curve tab: 3 points after the duration 2 are not solved", c6)
        self.assertNotIn("its largest factor", c6)
        c9 = presolve_check.check_run(F["project"], "c9")["note"]
        self.assertIn("Curve zero_and_late: 1 point after the duration 2", c9)
        self.assertIn("Curve zero_and_late: its largest factor 5 stands at time 0", c9)

    def test_c5_and_k0_as_at_the_parent(self):
        for run in ("c5", "k0"):
            with self.subTest(run):
                result = presolve_check.check_run(F["project"], run)
                self.assertEqual((result["status"], result["note"]), ("PRESOLVE_CHECKS_PASSED", PASSED_TEXT))
                self.assertEqual(self.main(run), (0, self.parent_text(run)))

    def test_a5_a_run_without_history_never_computes_the_statements(self):
        with mock.patch.object(ho, "curve_statements", side_effect=AssertionError("called")), \
                mock.patch.object(ho, "readback", side_effect=AssertionError("called")):
            result = presolve_check.check_run(F["project"], "k0")
        self.assertEqual((result["status"], result["note"]), ("PRESOLVE_CHECKS_PASSED", PASSED_TEXT))

    def test_a5_a_fault_while_the_statements_are_made_is_internal_error(self):
        with mock.patch.object(ho, "readback", side_effect=RuntimeError("boom")):
            result, handed = presolve_check.check_run_with_statements(F["project"], "c1_tet")
        self.assertEqual((result["status"], result["exit_code"], result["failed_checks"], handed),
                         ("INTERNAL_ERROR", 4, [], []))
        self.assertIn("RuntimeError: boom", result["note"])

    def test_the_real_process_text_and_json(self):
        run = "c1_tet"
        statements = statements_of(ROWS["C1"][-1])
        env = {**os.environ, "FEA_NO_GUI": "1"}
        done = subprocess.run([sys.executable, "-m", "tools.presolve_check", str(F["project"]), run], cwd=str(ROOT),
                              capture_output=True, text=True, timeout=120, env=env)
        self.assertEqual((done.returncode, done.stdout),
                         (0, self.parent_text(run) + "".join(f"{line}\n" for line in statements)), done.stderr)
        done = subprocess.run([sys.executable, "-m", "tools.presolve_check", str(F["project"]), run, "--json"],
                              cwd=str(ROOT), capture_output=True, text=True, timeout=120, env=env)
        body = json.loads(done.stdout)
        self.assertEqual((done.returncode, body["status"], body["note"]),
                         (0, "PRESOLVE_CHECKS_PASSED", " ".join([PASSED_TEXT, *statements])), done.stderr)


if __name__ == "__main__":
    unittest.main()
