"""
G6.5.2.f: `fea converge <project> <run> --auto [--ratio R] [--max-steps N]` refines until settled
(tools/convergence.py: parse_auto, _auto_study, auto_judgement, auto_stop_text, _solve_size;
core/study_json.py: AUTO_STOPS, the body keys auto and auto_note).

NO mesher and NO solver: the two build doors, run.run, the base run's mesh state, the hex geometry
reader and the STEP lookup are recorded stand-ins; the RAM is the fixtures' 16 GiB stub, so the run
guard (resource_policy.check_nodes) is the real one. The stand-in solver gives the closed forms of
PLAN_CASES.md: TET f(h) = 4 - 0.012 h^2 mm (settled) or 2 (h/10)^-0.3 mm (must fail), the stress
25 f MPa, M_k = 100 x 2^k nodes at step k (NOT the R^3 law); HEX f(N) = 4 - 1.2 (N_b/N)^(2/3).

Units of PLAN.md: U1 tet sizes h0/R^k and the step-before prediction; U2 hex counts by exact ceil
(R 1.35 on 180); U3 each stop word; U4 the guard gets the auto prediction (rounded up); U5 each
refusal with 0 calls; U6 --auto is tested before the add form; U7 an add call on an auto study
keeps `auto` (with --allow); U8 studies without --auto have no `auto`, and a --sizes call on an
auto study drops it with one line. Amendment A rows: SF1, RS-in, no_value, near_zero, node_ids.

Run with:
    python -m unittest tests.test_converge_auto_g652f -v
"""

import contextlib
import io
import json
import math
import os
import tempfile
import types
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

import numpy as np

from core import resource_policy as policy
from core import run_layout, study_json
from meshing import mesh_sizing
from tests import test_converge_watch_g652a as g652a
from tests.test_convergence_exit_code import BASE_RUN, _make_project
from tools import convergence

GIB = 1024 ** 3
BEAM = {"axial_length": 400.0, "side_a_length": 20.0, "side_b_length": 20.0,
        "side_a_tag": 1, "side_b_tag": 2}
TET_BASE = {"element_size": 10.0, "mesher_type": "tet"}
HEX_A = {"element_size": 20.0, "mesher_type": "hex",
         "stats": {"nodes": 785, "divisions_axial": 8, "divisions_cross_a": 4,
                   "divisions_cross_b": 4}}
HEX_B = {"element_size": 10.0, "mesher_type": "hex",
         "stats": {"nodes": 1865, "divisions_axial": 20, "divisions_cross_a": 4,
                   "divisions_cross_b": 4}}


def tet_settled(h: float) -> float:
    return 4 - 0.012 * h * h


def must_fail(h: float) -> float:
    return 2 * (h / 10) ** -0.3


class Auto:
    """The stand-ins of one --auto study and their call log."""

    def __init__(self, base=TET_BASE, ratio="1.5", law=tet_settled, fail_at=None, raise_at=None,
                 base_nodes=None, stress=None):
        self.base, self.ratio, self.law = base, Fraction(ratio), law
        self.fail_at, self.raise_at = fail_at, raise_at
        self.base_nodes = base_nodes or (base.get("stats") or {}).get("nodes")
        self.stress = stress
        self.calls: list[tuple] = []
        self.divisions_of: dict[str, list[int]] = {}
        self.guard = mock.Mock(side_effect=policy.check_nodes)

    def tet(self, project_dir, run_name, mesher, size, *args, **kwargs):
        self.calls.append(("mesh", size))

    def hex(self, project_dir, run_name, along, across_a, across_b, tag_a, tag_b):
        self.calls.append(("hex", [along, across_a, across_b]))
        self.divisions_of[run_name] = [along, across_a, across_b]

    def solve(self, project_dir, run_name, export_vtu=True, verbose=False, quiet=False):
        step = sum(1 for call in self.calls if call[0] == "run") + 1
        self.calls.append(("run", run_name))
        if step == self.raise_at:
            raise policy.ResourceStop("stand-in: the time limit was reached", reason="time_limit")
        h = float(Fraction(self.base["element_size"]) / self.ratio ** step)
        if run_name in self.divisions_of:
            nodes = mesh_sizing.hex_node_count(*self.divisions_of[run_name])
            f = 4 - 1.2 * (self.base_nodes / nodes) ** (2 / 3)
        else:
            nodes = 100 * 2 ** step
            f = self.law(h)
        stress = self.stress(h) if self.stress else 25 * f
        results = run_layout.results_dir(run_layout.run_root(Path(project_dir), run_name))
        run_layout.raw_of_results(results).mkdir(parents=True, exist_ok=True)
        np.savez(run_layout.parsed_results_file(results), node_ids=np.arange(nodes),
                 disp_magnitude=np.full(nodes, f), mises=np.full(nodes, stress))
        return 2 if step == self.fail_at else 0

    def builds(self):
        return [call for call in self.calls if call[0] in ("mesh", "hex")]

    def solves(self):
        return [call for call in self.calls if call[0] == "run"]

    @contextlib.contextmanager
    def active(self):
        with mock.patch("run.run", side_effect=self.solve), \
             mock.patch("tools.mesh_menu.build_run_mesh", side_effect=self.tet), \
             mock.patch("tools.mesh_menu.build_run_hex_mesh", side_effect=self.hex), \
             mock.patch("meshing.mesh_sizing.hex_geometry", return_value=dict(BEAM)), \
             mock.patch("meshing.mesh_state.current_fingerprint_for_run",
                        return_value={"step_path": Path("beam.step")}), \
             mock.patch("meshing.mesh_run_state.load_state", return_value=self.base), \
             mock.patch.object(policy, "installed_ram_bytes", return_value=16 * GIB), \
             mock.patch.object(policy, "check_nodes", self.guard), \
             mock.patch("core.logging_setup.setup_logging"):
            yield


def json_door(project: Path, words: list[str], auto: Auto) -> dict:
    out, err = io.StringIO(), io.StringIO()
    with auto.active(), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = convergence.main([str(project), BASE_RUN, *words, "--json"])
    body = json.loads(out.getvalue())
    assert body["exit_code"] == code
    body["_stderr"] = err.getvalue()
    return body


def human_door(project: Path, words: list[str], auto: Auto) -> tuple[int, str]:
    out = io.StringIO()
    with auto.active(), contextlib.redirect_stdout(out):
        code = convergence.main([str(project), BASE_RUN, *words])
    return code, out.getvalue()


def tet_sizes(ratio: str, k: int) -> list[float]:
    return [10 / float(Fraction(ratio)) ** step for step in range(1, k + 1)]


class Case(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project = _make_project(Path(self._tmp.name))
        self.base_dir = run_layout.run_root(self.project, BASE_RUN)

    def base_results(self, nodes=100, keys=("node_ids",)):
        results = run_layout.results_dir(self.base_dir)
        run_layout.parsed_results_file(results).parent.mkdir(parents=True, exist_ok=True)
        arrays = {key: np.arange(nodes) for key in keys}
        np.savez(run_layout.parsed_results_file(results), **arrays)

    def manifest(self) -> dict:
        return json.loads(run_layout.study_manifest_file(self.base_dir).read_text())

    def assertNothingWritten(self, auto: Auto):
        self.assertEqual(auto.calls, [])
        self.assertFalse(run_layout.studies_dir(self.base_dir).exists())

    def assertSizes(self, got, expected):
        self.assertEqual(len(got), len(expected), got)
        for a, b in zip(got, expected):
            self.assertAlmostEqual(a, b, delta=1e-9 * b)


class U1TetSteps(Case):

    def test_t0a_settles_at_step_4_with_the_step_before_prediction(self):
        self.base_results()
        auto = Auto()
        body = json_door(self.project, ["--auto", "--max-steps", "10"], auto)
        self.assertEqual((body["status"], body["exit_code"]), ("ok", 0), body["message"])
        a = body["auto"]
        self.assertEqual((a["stop"], a["steps"], a["held_by"]), ("settled", 4, []))
        self.assertEqual(a["predicted_nodes"], [337.5, 675.0, 1350.0, 2700.0])
        self.assertSizes(body["sizes"], tet_sizes("1.5", 4))
        self.assertSizes([call[1] for call in auto.builds()], tet_sizes("1.5", 4))
        self.assertEqual(len(auto.solves()), 4)
        self.assertEqual(body["displacement_verdict"], "converged")
        self.assertEqual(body["stress_verdict"], "converged")
        self.assertEqual(body["manifest"]["auto"], a)
        self.assertEqual(a["judged"], ["displacement"])
        self.assertEqual(a["limits"], {"displacement": 0.02})
        self.assertEqual(a["ratio"], 1.5)
        self.assertIn("Stopped: settled at step 4", body["_stderr"])

    def test_t0b_settles_at_step_5_at_ratio_1_3(self):
        self.base_results()
        auto = Auto(ratio="1.3")
        body = json_door(self.project, ["--auto", "--ratio", "1.3", "--max-steps", "10"], auto)
        a = body["auto"]
        self.assertEqual((a["stop"], a["steps"]), ("settled", 5))
        for got, want in zip(a["predicted_nodes"], [219.7, 439.4, 878.8, 1757.6, 3515.2]):
            self.assertAlmostEqual(got, want, delta=1e-9 * want)
        self.assertSizes(body["sizes"], tet_sizes("1.3", 5))

    def test_the_human_door_prints_the_stop_line_and_exits_0(self):
        self.base_results()
        code, text = human_door(self.project, ["--auto"], Auto())
        self.assertEqual(code, 0)
        self.assertIn("Stopped: settled at step 4 (ratio 1.5)", text)
        self.assertIn("Step 1: predicted 338 nodes", text)     # whole nodes in the human line


class U2HexCounts(Case):

    def test_exact_ceil_of_1_35_on_180_is_243(self):
        self.assertEqual(math.ceil(Fraction("1.35") * 180), 243)
        self.assertEqual(math.ceil(1.35 * 180), 244)          # float ceil would differ
        base = {"element_size": 10.0, "mesher_type": "hex",
                "stats": {"nodes": 1, "divisions_axial": 180, "divisions_cross_a": 4,
                          "divisions_cross_b": 4}}
        auto = Auto(base=base, ratio="1.35", base_nodes=mesh_sizing.hex_node_count(180, 4, 4))
        body = json_door(self.project, ["--auto", "--ratio", "1.35", "--max-steps", "2"], auto)
        self.assertEqual(auto.builds()[0], ("hex", [243, 6, 6]))
        self.assertEqual(body["hex_plan"][0]["divisions"], [243, 6, 6])
        # step 2: 329 x 9 x 9 = 125,300 nodes > the guard's 100,000: a planned stop, not built
        self.assertEqual(body["auto"]["stop"], "node_ceiling")
        self.assertEqual(body["auto"]["predicted_nodes"],
                         [mesh_sizing.hex_node_count(243, 6, 6),
                          mesh_sizing.hex_node_count(329, 9, 9)])
        self.assertEqual(body["auto"]["stop_detail"]["which"], "guard")

    def test_ha_prime_settles_at_step_4_on_odd_counts(self):
        auto = Auto(base=HEX_A)
        body = json_door(self.project, ["--auto", "--max-steps", "10"], auto)
        self.assertEqual([call[1] for call in auto.builds()],
                         [[12, 6, 6], [18, 9, 9], [27, 14, 14], [41, 21, 21]])
        a = body["auto"]
        self.assertEqual((a["stop"], a["steps"], a["predicted_nodes"]),
                         ("settled", 4, [2317, 7120, 24135, 78980]))
        self.assertEqual(body["displacement_verdict"], "converged")
        self.assertSizes(body["sizes"], [20 / 1.5 ** k for k in range(1, 5)])
        self.assertEqual([entry["divisions"] for entry in body["hex_plan"]],
                         [[12, 6, 6], [18, 9, 9], [27, 14, 14], [41, 21, 21]])

    def test_hb_prime_5_settles_before_max_steps(self):
        auto = Auto(base=HEX_A, ratio="1.3")
        body = json_door(self.project, ["--auto", "--ratio", "1.3"], auto)
        a = body["auto"]
        self.assertEqual((a["stop"], a["steps"]), ("settled", 5))
        self.assertEqual(a["predicted_nodes"], [2135, 4815, 11448, 26528, 59829])


class U3StopWords(Case):

    def test_max_steps_must_fail(self):
        self.base_results()
        auto = Auto(law=must_fail)
        body = json_door(self.project, ["--auto"], auto)
        a = body["auto"]
        self.assertEqual((body["status"], a["stop"], a["steps"]), ("ok", "max_steps", 5))
        self.assertEqual(len(auto.solves()), 5)
        self.assertEqual(a["held_by"], ["displacement"])
        self.assertEqual(body["displacement_verdict"], "not_settled")
        self.assertIn("The study did not settle: displacement changed 12.9347%", body["_stderr"])

    def test_node_ceiling_of_the_guard_lowered_for_a_test(self):
        self.base_results()
        auto = Auto(law=must_fail)
        with mock.patch.dict(os.environ, {policy.TEST_NODE_CEILING_ENV: "2000"}):
            body = json_door(self.project, ["--auto", "--max-steps", "10"], auto)
        a = body["auto"]
        self.assertEqual((body["status"], a["stop"], a["steps"]), ("ok", "node_ceiling", 3))
        self.assertEqual(a["predicted_nodes"], [337.5, 675.0, 1350.0, 2700.0])
        self.assertEqual(a["stop_detail"], {"which": "guard", "limit": 2000, "predicted": 2700.0})
        self.assertIn("2,700 nodes", body["_stderr"])
        self.assertIn("2,000", body["_stderr"])

    def test_node_ceiling_of_the_study_is_checked_before_the_guard(self):
        auto = Auto(base=HEX_B, ratio="2")
        body = json_door(self.project, ["--auto", "--ratio", "2", "--max-steps", "10"], auto)
        a = body["auto"]
        self.assertEqual((a["stop"], a["steps"]), ("node_ceiling", 2))
        self.assertEqual(a["predicted_nodes"], [12465, 90593, 689601])
        self.assertEqual(a["stop_detail"], {"which": "study", "limit": 250000,
                                            "predicted": 689601})

    def test_memory_budget(self):
        self.base_results()
        auto = Auto(law=must_fail)
        with mock.patch.dict(os.environ, {policy.TEST_MEMORY_BUDGET_ENV: "285"}):
            body = json_door(self.project, ["--auto", "--max-steps", "10"], auto)
        a = body["auto"]
        self.assertEqual((body["status"], body["exit_code"]), ("ok", 0))
        self.assertEqual((a["stop"], a["steps"]), ("memory_budget", 2))
        self.assertEqual(a["predicted_nodes"], [337.5, 675.0, 1350.0])
        self.assertEqual(a["stop_detail"]["which"], "budget")

    def test_resource_stop_inside_a_step(self):
        self.base_results()
        auto = Auto(raise_at=2)
        body = json_door(self.project, ["--auto"], auto)
        self.assertEqual((body["status"], body["exit_code"]), ("resource_stop", 3))
        self.assertEqual(body["auto"]["stop"], "resource_stop")
        self.assertEqual(len(body["sizes"]), 2)
        self.assertEqual([entry["element_size"] for entry in body["failed"]], [body["sizes"][1]])

    def test_size_failed_at_step_3(self):
        self.base_results()
        auto = Auto(fail_at=3)
        body = json_door(self.project, ["--auto"], auto)
        self.assertEqual((body["status"], body["exit_code"]), ("size_failed", 2))
        a = body["auto"]
        self.assertEqual((a["stop"], a["steps"]), ("size_failed", 2))
        self.assertSizes(body["sizes"], tet_sizes("1.5", 3))
        self.assertEqual([entry["element_size"] for entry in body["failed"]], [body["sizes"][2]])
        self.assertEqual(a["predicted_nodes"], [337.5, 675.0, 1350.0])

    def test_sf1_size_failed_at_step_1(self):
        self.base_results()
        auto = Auto(fail_at=1)
        body = json_door(self.project, ["--auto"], auto)
        self.assertEqual((body["status"], body["exit_code"]), ("size_failed", 2), body["message"])
        self.assertSizes(body["sizes"], tet_sizes("1.5", 1))
        self.assertEqual(len(body["failed"]), 1)
        self.assertEqual((body["auto"]["stop"], body["auto"]["steps"]), ("size_failed", 0))
        self.assertEqual(body["auto"]["held_by"], ["displacement"])
        self.assertIsNone(body["manifest"])

    def test_every_stop_word_is_listed(self):
        self.assertEqual(study_json.AUTO_STOPS, ("settled", "max_steps", "node_ceiling",
                                                 "memory_budget", "resource_stop", "size_failed"))

    def test_the_peak_stress_is_not_part_of_the_stop_rule(self):
        # T0s: the stress never settles (22.47 % at every step); the study settles all the same
        self.base_results()
        auto = Auto(stress=lambda h: 100 * (h / 10) ** -0.5)
        body = json_door(self.project, ["--auto", "--max-steps", "10"], auto)
        self.assertEqual((body["auto"]["stop"], body["auto"]["steps"]), ("settled", 4))
        self.assertEqual(body["stress_verdict"], "not_settled")


class U4GuardGetsTheAutoPrediction(Case):

    def test_tet_prediction_rounded_up(self):
        self.base_results()
        auto = Auto()
        json_door(self.project, ["--auto", "--max-steps", "10"], auto)
        self.assertEqual([c.args[0] for c in auto.guard.call_args_list], [338, 675, 1350, 2700])
        self.assertEqual({c.args[1] for c in auto.guard.call_args_list}, {"tet"})

    def test_hex_exact_count(self):
        auto = Auto(base=HEX_A)
        json_door(self.project, ["--auto", "--max-steps", "10"], auto)
        self.assertEqual([c.args[0] for c in auto.guard.call_args_list],
                         [2317, 7120, 24135, 78980])


class U5Refusals(Case):

    def refused(self, words, needle, base_results=True, auto=None, env=None):
        if base_results:
            self.base_results()
        auto = auto or Auto()
        sha_before = g652a.sha_tree(self.base_dir)
        with mock.patch.dict(os.environ, env or {}):
            body = json_door(self.project, words, auto)
        self.assertEqual((body["status"], body["exit_code"]), ("refused", 1), body["message"])
        self.assertIn(needle, body["message"])
        self.assertNothingWritten(auto)
        self.assertEqual(g652a.sha_tree(self.base_dir), sha_before)
        return body

    def test_ratio_below_the_floor(self):
        for text in ("1.29", "1"):
            with self.subTest(text):
                body = self.refused(["--auto", "--ratio", text], text)
                self.assertIn("Celik et al. 2008", body["message"])
                self.assertIn("1.3", body["message"])

    def test_ratio_not_finite(self):
        for text in ("nan", "inf", "-inf"):
            with self.subTest(text):
                self.refused(["--auto", f"--ratio={text}"], text)

    def test_ratio_minus_inf_as_two_words_is_argparse_usage(self):
        auto = Auto()
        body = json_door(self.project, ["--auto", "--ratio", "-inf"], auto)
        self.assertEqual((body["status"], body["exit_code"]), ("usage_error", 2))
        self.assertEqual(auto.calls, [])

    def test_ratio_1_3_is_accepted(self):
        self.base_results()
        body = json_door(self.project, ["--auto", "--ratio", "1.3", "--max-steps", "2"],
                         Auto(ratio="1.3"))
        self.assertEqual(body["status"], "ok")

    def test_max_steps(self):
        for text in ("0", "1", "11", "2.5", "x"):
            with self.subTest(text):
                body = self.refused(["--auto", "--max-steps", text], text)
                self.assertIn("2 to 10", body["message"])

    def test_max_steps_1_on_a_hex_base(self):
        body = self.refused(["--auto", "--max-steps", "1"], "2 to 10", base_results=False,
                            auto=Auto(base=HEX_A))
        self.assertIn("1", body["message"])

    def test_auto_with_sizes_and_with_force(self):
        self.refused(["--auto", "--sizes", "5,4"], "--sizes")
        body = self.refused(["--auto", "--force"], "--force")
        self.assertNotIn("Nothing was added", body["message"])     # never ADD_FORCE

    def test_ratio_without_auto(self):
        self.refused(["--sizes", "5,4", "--ratio", "2"], "--auto")

    def test_a_run_that_holds_a_study(self):
        self.base_results()
        first = json_door(self.project, ["--auto"], Auto())
        self.assertEqual(first["status"], "ok")
        manifest_before = run_layout.study_manifest_file(self.base_dir).read_bytes()
        auto = Auto()
        body = json_door(self.project, ["--auto"], auto)
        self.assertEqual((body["status"], body["exit_code"]), ("refused", 1))
        self.assertIn("fea delete-study", body["message"])
        self.assertEqual(auto.calls, [])
        self.assertEqual(run_layout.study_manifest_file(self.base_dir).read_bytes(),
                         manifest_before)

    def test_hex_nonlinear(self):
        auto = Auto(base=HEX_A)
        with mock.patch("meshing.mesh_sizing.run_kind", return_value=policy.KIND_NONLINEAR):
            self.refused(["--auto"], "nonlinear", base_results=False, auto=auto)

    def test_hex_base_without_division_counts(self):
        base = {"element_size": 20.0, "mesher_type": "hex", "stats": {"nodes": 785}}
        self.refused(["--auto"], "division counts", base_results=False, auto=Auto(base=base))

    def test_tet_base_without_results(self):
        self.refused(["--auto"], "no results file", base_results=False)

    def test_tet_base_results_without_node_ids(self):
        self.base_results(keys=("disp_magnitude",))
        self.refused(["--auto"], "node count", base_results=False)

    def test_first_step_above_a_ceiling(self):
        body = self.refused(["--auto"], "338 nodes", env={policy.TEST_NODE_CEILING_ENV: "300"})
        self.assertIn("300", body["message"])
        body = self.refused(["--auto"], "2,317 nodes", base_results=False, auto=Auto(base=HEX_A),
                            env={policy.TEST_NODE_CEILING_ENV: "2000"})
        self.assertIn("2,000", body["message"])

    def test_first_step_above_the_memory_budget(self):
        self.refused(["--auto"], "memory budget", env={policy.TEST_MEMORY_BUDGET_ENV: "260"})

    def test_the_human_door_refuses_too(self):
        self.base_results()
        auto = Auto()
        with auto.active(), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(convergence.StudyRefused):
                convergence.main([str(self.project), BASE_RUN, "--auto", "--max-steps", "1"])
        self.assertNothingWritten(auto)


class U6AutoBeforeTheAddForm(Case):

    def test_auto_with_watch_and_no_sizes_starts_a_study(self):
        calls = {}

        def study(**kwargs):
            calls.update(kwargs)
            raise convergence.StudyRefused("stopped here by the test")

        with mock.patch.object(convergence, "run_convergence_study", side_effect=study), \
             mock.patch.object(convergence, "add_watched_quantities") as add:
            body = json_door(self.project, ["--auto", "--watch", "disp:LOAD"], Auto())
        self.assertEqual(add.call_count, 0)
        self.assertEqual(calls["sizes"], [])
        self.assertEqual(calls["auto"]["max_steps"], 5)
        self.assertEqual(calls["auto"]["ratio"], Fraction(3, 2))
        self.assertEqual(body["status"], "refused")

    def test_auto_alone_is_no_usage_error(self):
        body = json_door(self.project, ["--auto"], Auto())
        self.assertNotEqual(body["status"], "usage_error")


class StopRule(unittest.TestCase):
    """auto_judgement: no_value holds the stop, near_zero and touches_condition are left out."""

    RECORDS = [{"element_size": 5.0, "max_displacement": 1.0},
               {"element_size": 4.0, "max_displacement": 1.001}]

    def entry(self, quantity, verdict, reason=None):
        return {"quantity": quantity, "verdict": verdict, "reason": reason}

    def test_no_value_holds(self):
        got = convergence.auto_judgement(self.RECORDS, [self.entry("disp:TIP", "not_judged",
                                                                   "no_value")], 0.02)
        self.assertEqual(got["held_by"], ["disp:TIP"])
        self.assertEqual(got["judged"], ["displacement", "disp:TIP"])

    def test_near_zero_and_touches_are_left_out(self):
        got = convergence.auto_judgement(self.RECORDS, [
            self.entry("uz:TIP", "not_judged", "near_zero"),
            self.entry("mises:FIXED", "not_judged", "touches_condition"),
            self.entry("disp:TIP", "converged")], 0.02)
        self.assertEqual(got["held_by"], [])
        self.assertEqual(got["excluded"], [{"quantity": "uz:TIP", "reason": "near_zero"},
                                           {"quantity": "mises:FIXED",
                                            "reason": "touches_condition"}])

    def test_fewer_than_two_records_hold(self):
        got = convergence.auto_judgement(self.RECORDS[:1], [self.entry("disp:TIP", None)], 0.02)
        self.assertEqual(got["held_by"], ["displacement", "disp:TIP"])


class WatchedRows(Case):
    """The stop rule with watched quantities, through _study with a stand-in watch."""

    def study(self, verdict_of):
        self.base_results()
        auto = Auto()
        watch = types.SimpleNamespace(solved=set(), forget=lambda folder: None)

        def assessment(base_run_dir, records, plan):
            return [dict(quantity=name, kind="disp", tag="T", unit="mm", limit=0.02, rows=[
                {"element_size": r["element_size"], "nodes": r["nodes"], "value": None,
                 "change": None} for r in records], condition=None, problem=None,
                extrapolation=None, extrapolation_reason=None,
                **verdict_of(name, len(records))) for name in ("disp:A", "uz:B")]

        parsed = convergence.parse_auto(True, False, False, None, "5")
        with auto.active(), contextlib.redirect_stdout(io.StringIO()), \
             mock.patch.object(convergence, "watch_assessment", side_effect=assessment), \
             mock.patch.object(convergence, "watch_report", return_value=""), \
             mock.patch.object(convergence, "watched_record_values", return_value=({}, {}, {})):
            return convergence._study(self.project, BASE_RUN, [], False, watch, None, parsed)

    def test_a_missing_value_from_step_2_never_settles(self):
        def verdict_of(name, count):
            if name == "disp:A" and count >= 2:
                return {"verdict": "not_judged", "reason": "no_value"}
            return {"verdict": "converged" if count >= 2 else None, "reason": None}
        outcome = self.study(verdict_of)
        self.assertEqual(outcome["auto"]["stop"], "max_steps")
        self.assertEqual(outcome["auto"]["steps"], 5)
        self.assertIn("disp:A", outcome["auto"]["held_by"])

    def test_a_near_zero_component_settles_on_the_others_and_is_named(self):
        def verdict_of(name, count):
            if name == "uz:B" and count >= 2:
                return {"verdict": "not_judged", "reason": "near_zero"}
            return {"verdict": "converged" if count >= 2 else None, "reason": None}
        outcome = self.study(verdict_of)
        self.assertEqual((outcome["auto"]["stop"], outcome["auto"]["steps"]), ("settled", 4))
        self.assertEqual(outcome["auto"]["excluded"], [{"quantity": "uz:B", "reason": "near_zero"}])
        self.assertIn("Not part of the stop rule: uz:B (not_judged, near_zero)", outcome["report"])


class U7U8StoredAuto(unittest.TestCase):
    """An add call keeps `auto`; a --sizes call drops it; studies without --auto have none."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(dir=g652a._scratch())
        self.addCleanup(self._tmp.cleanup)
        run, mesher, self.sizes = g652a.STUDIES["TET"]
        self.run = run
        self.project = g652a.make_base(Path(self._tmp.name) / "w", run)
        self.spy = g652a.Standins(self.sizes, mesher)
        body = g652a.json_door(self.project, run, ["--sizes", g652a.sizes_word(self.sizes),
                                                   "--watch", "disp:LOAD"], self.spy)
        self.assertEqual(body["status"], "ok", body["message"])
        self.assertNotIn("auto", body)                                 # U8
        self.assertNotIn("auto_note", body)
        self.assertNotIn("auto", body["manifest"])
        self.file = run_layout.study_manifest_file(run_layout.run_root(self.project, run))
        self.stored_auto = {"ratio": 1.5, "max_steps": 10, "steps": 3, "stop": "settled",
                            "predicted_nodes": [1, 2, 3], "judged": ["displacement", "disp:LOAD"],
                            "held_by": [], "excluded": [],
                            "limits": {"displacement": 0.02, "disp:LOAD": 0.02},
                            "stop_detail": None}
        manifest = json.loads(self.file.read_text())
        manifest["auto"] = self.stored_auto                       # the study as --auto leaves it
        self.file.write_text(json.dumps(manifest, indent=2) + "\n")

    def test_u7_an_add_call_with_allow_keeps_auto_and_says_so(self):
        self.spy.calls.clear()
        body = g652a.json_door(self.project, self.run, ["--watch", "disp:LOAD", "--allow",
                                                        "disp=1"], self.spy)
        self.assertEqual(body["status"], "ok", body["message"])
        self.assertEqual(self.spy.calls, [])
        self.assertEqual(body["auto"], self.stored_auto)
        self.assertEqual(body["manifest"]["auto"], self.stored_auto)
        self.assertEqual(body["auto_note"], convergence.AUTO_KEPT_LINE.format(
            stop="settled", names="displacement, disp:LOAD"))
        self.assertEqual(body["displacement_limit"], 0.01)

    def test_a_sizes_call_drops_auto_with_one_line(self):
        body = g652a.json_door(self.project, self.run, ["--sizes", "2.5"], self.spy)
        self.assertEqual(body["status"], "ok", body["message"])
        self.assertNotIn("auto", body)
        self.assertNotIn("auto", body["manifest"])
        self.assertEqual(body["auto_note"], convergence.AUTO_DROPPED_LINE)


if __name__ == "__main__":
    unittest.main()
