"""
"Solve anyway" after a resource stop (owner instruction 2026-11-25): the menu asks a real
question, y re-runs with an explicit per-run override that is recorded, n returns with no
solve, and the non-overridable limits stay. Everything is mocked: no solve is ever run.

Run with:
    python -m unittest tests.test_resource_override -v
"""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cli
import run as run_module
from core import prompts, resource_policy as policy, run_layout
from core.logging_setup import PipelineError
from tools import mesh_menu

from tests import _project_builder as beam
from tests._scripted import typed

GIB = 1024 ** 3
STOP_474 = {"reason": "memory_budget",
            "detail": {"nodes": 147_795, "mesher": "tet", "kind": "linear", "ceiling": 300_000,
                       "ram_bytes": 8 * GIB, "budget_bytes": int(5.6 * GIB),
                       "estimate_bytes": int(4.48 * GIB)}}


class PolicyOverrideTests(unittest.TestCase):
    def test_budget_is_a_general_fraction(self):
        self.assertEqual(policy.BUDGET_FRACTION, 0.7)
        self.assertAlmostEqual(policy.solver_budget_bytes(8 * GIB) / GIB, 5.6, places=2)
        self.assertAlmostEqual(policy.solver_budget_bytes(16 * GIB) / GIB, 11.2, places=2)

    def test_the_147795_node_case_now_passes(self):
        result = policy.check_nodes(147_795, "tet", "nonlinear", 8 * GIB)
        self.assertLess(result.estimate_bytes, result.budget_bytes)
        self.assertEqual(result.overrides, ())

    def test_without_the_override_it_still_stops(self):
        with self.assertRaises(policy.ResourceStop) as ctx:
            policy.check_nodes(200_000, "tet", "nonlinear", 8 * GIB)
        self.assertEqual(ctx.exception.reason, "memory_budget")
        self.assertEqual(ctx.exception.detail["nodes"], 200_000)

    def test_override_skips_only_the_accepted_stop_and_records_it(self):
        result = policy.check_nodes(200_000, "tet", "nonlinear", 8 * GIB, accepted=("memory_budget",))
        self.assertEqual(len(result.overrides), 1)
        self.assertIn("RESOURCE LIMIT OVERRIDDEN BY USER: memory budget", result.overrides[0])
        self.assertIn("RESOURCE LIMIT OVERRIDDEN BY USER", result.summary())
        # accepting the memory budget does not accept the node ceiling
        with self.assertRaises(policy.ResourceStop) as ctx:
            policy.check_nodes(400_000, "tet", "nonlinear", 64 * GIB, accepted=("memory_budget",))
        self.assertEqual(ctx.exception.reason, "node_ceiling")
        # and the other way round
        with self.assertRaises(policy.ResourceStop) as ctx:
            policy.check_nodes(300_000, "tet", "nonlinear", 8 * GIB, accepted=("node_ceiling",))
        self.assertEqual(ctx.exception.reason, "memory_budget")
        policy.check_nodes(120_000, "tet", "linear", 64 * GIB, accepted=("node_ceiling",))

    def test_ram_minimum_cannot_be_overridden(self):
        with self.assertRaises(policy.ResourceStop) as ctx:
            policy.check_nodes(1000, "tet", "linear", 4 * GIB, accepted=("memory_budget", "node_ceiling"))
        self.assertEqual(ctx.exception.reason, "ram_minimum")

    def test_time_limit_and_watchdog_names_are_not_overridable(self):
        for reason in ("ram_minimum", "time_limit", "memory_exceeded", "thickness"):
            self.assertNotIn(reason, policy.OVERRIDABLE_REASONS)
            with self.assertRaises(PipelineError):
                policy.check_nodes(1000, "tet", "linear", 8 * GIB, accepted=(reason,))

    def test_solve_runner_has_no_override_path(self):
        text = (Path(__file__).resolve().parent.parent / "solving" / "solve_runner.py").read_text(encoding="utf-8")
        for name in ("OVERRIDABLE_REASONS", "accept_resource_risk", "--accept-resource-risk", "accepted="):
            self.assertNotIn(name, text)


class RunOverrideTests(unittest.TestCase):
    def _prepared(self, tmp):
        project = beam.make_project(Path(tmp))
        beam.write_run(project, "r1", loads=[{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -200.0, 0.0]}])
        mesh_menu.build_run_mesh(project, "r1", "tet", 10.0)
        return project, run_layout.run_root(project, "r1")

    def _run(self, project, **kwargs):
        with mock.patch("sys.stdout"):
            return run_module.run(project, "r1", export_vtu=False, quiet=True, **kwargs)

    def test_flag_not_set_still_exits_three_and_leaves_a_stop_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir = self._prepared(tmp)
            with mock.patch.object(policy, "NODE_CEILING_LINEAR", 1000):
                with self.assertRaises(policy.ResourceStop):
                    self._run(project)
            record = json.loads((run_layout.resource_stop_file(run_dir)).read_text(encoding="utf-8"))
            self.assertEqual(record["reason"], "node_ceiling")

    def test_flag_is_recorded_in_the_summary_and_printed(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir = self._prepared(tmp)
            out = io.StringIO()
            with mock.patch.object(policy, "NODE_CEILING_LINEAR", 1000), \
                 mock.patch("solving.pygccx_builder.create_model", side_effect=PipelineError("stub: no solve")), \
                 contextlib.redirect_stdout(out):
                with self.assertRaises(PipelineError):
                    run_module.run(project, "r1", export_vtu=False, quiet=True,
                                   accept_resource_risk=("node_ceiling",))
            text = run_layout.summary_file(run_dir).read_text(encoding="utf-8")
            self.assertIn("RESOURCE LIMIT OVERRIDDEN BY USER: node ceiling", text)
            self.assertIn("RESOURCE LIMIT OVERRIDDEN BY USER", out.getvalue())
            self.assertFalse((run_layout.resource_stop_file(run_dir)).exists())   # stale record cleared

    def test_cli_flag_is_parsed_per_run_and_never_a_default(self):
        with mock.patch.object(run_module, "run", return_value=0) as run_mock:
            run_module.main([cli.project_path("p"), "r1"])
            self.assertEqual(run_mock.call_args.kwargs["accept_resource_risk"], ())
            run_module.main([cli.project_path("p"), "r1", "--accept-resource-risk", "memory_budget"])
            self.assertEqual(run_mock.call_args.kwargs["accept_resource_risk"], ("memory_budget",))
        with self.assertRaises(SystemExit):                       # time limit etc. are not choices
            with contextlib.redirect_stderr(io.StringIO()):
                run_module.main([cli.project_path("p"), "r1", "--accept-resource-risk", "time_limit"])


class MenuQuestionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.project = beam.make_project(Path(tmp.name), "proj", previous_run="r1")
        self.run_dir = run_layout.run_root(self.project, "r1")
        patcher = mock.patch.object(cli, "PROJECTS_DIR", self.project.parent)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _stop(self, stop):
        run_layout.resource_stop_file(self.run_dir).write_text(json.dumps(stop), encoding="utf-8")

    def _go(self, answers, codes, terminal=True):
        calls = []

        def fake_execute(script, arguments):
            calls.append(list(arguments))
            if len(calls) == 1:
                self._stop(STOP_474)
            return codes[len(calls) - 1]

        with mock.patch.object(cli, "execute", side_effect=fake_execute), \
             mock.patch.object(prompts, "stdin_is_terminal", return_value=terminal), \
             typed(*answers) as (scripted, out):
            result = cli.run_with_resource_question("proj", "r1", [cli.project_path("proj"), "r1"])
        return calls, result, out.getvalue(), scripted

    def test_question_shows_numbers_and_risk(self):
        text = cli.resource_risk_text(STOP_474)
        for needed in ("147,795 nodes", "4.48 GiB", "5.60 GiB", "70 percent", "swap", "slow", "crash",
                       "this one run only"):
            self.assertIn(needed, text.replace("very slow", "slow"))

    def test_n_returns_to_the_menu_with_no_second_solve(self):
        for answer in ("n", "", "/b"):
            calls, code, out, scripted = self._go([answer], [3])
            self.assertEqual(len(calls), 1, answer)
            self.assertEqual(code, 3)
            self.assertIn("Solve anyway?", scripted.prompts[0])
            self.assertIn("[y] solve anyway / [n] back", scripted.prompts[0])
            self.assertIn("Back to the menu", out)

    def test_y_reruns_with_the_recorded_flag(self):
        calls, code, out, _ = self._go(["y"], [3, 0])
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1], [cli.project_path("proj"), "r1", "--accept-resource-risk", "memory_budget"])
        self.assertEqual(code, 0)
        self.assertNotIn("--accept-resource-risk", calls[0])      # the first call never carried it

    def test_no_question_without_a_terminal(self):
        calls, code, out, scripted = self._go([], [3], terminal=False)
        self.assertEqual((len(calls), code, scripted.prompts), (1, 3, []))

    def test_other_stops_are_not_offered(self):
        for reason in ("ram_minimum", "time_limit", "memory_exceeded"):
            calls = []

            def fake_execute(script, arguments, reason=reason):
                calls.append(arguments)
                self._stop({"reason": reason, "detail": {}})
                return 3

            with mock.patch.object(cli, "execute", side_effect=fake_execute), \
                 mock.patch.object(prompts, "stdin_is_terminal", return_value=True), \
                 typed() as (scripted, out):
                self.assertEqual(cli.run_with_resource_question("proj", "r1", ["a", "b"]), 3)
            self.assertEqual((len(calls), scripted.prompts), (1, []), reason)

    def test_run_action_uses_the_question_path(self):
        with mock.patch.object(cli, "run_with_resource_question") as q, \
             typed("", ):
            cli._run_action("proj", "r1", "run")
        q.assert_called_once_with("proj", "r1", [cli.project_path("proj"), "r1"])


if __name__ == "__main__":
    unittest.main()
