"""
G2.17.2.a: stop texts say "the user decides" / "approve" only where a path exists.
STATUS_STOP, the convergence failure line, the mesh help line, the target_unreachable
options and the node_ceiling / memory_budget option (a) on the run path (which offers
--accept-resource-risk in option (c)). Wording only; exit codes and reasons unchanged.
Everything is mocked or uses the tiny beam project: no real solve.

Run with:
    python -m unittest tests.test_stop_wording_g2172 -v
"""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cli
import run as run_module
from core import resource_policy as policy, run_layout
from meshing import mesh_sizing as sizing
from postprocessing import run_summary
from tools import convergence, mesh_menu

from tests import _project_builder as beam
from tests.test_stop_wording import LOADS, stop_text, GIB


class StatusStopTests(unittest.TestCase):
    def test_p1_status_constant(self):
        s = run_summary.STATUS_STOP
        self.assertTrue(s.startswith("RESOURCE STOP"))
        self.assertIn("run NOT completed", s)
        for bad in ("decide", "approve"):
            self.assertNotIn(bad, s)

    def test_p1_summary_of_a_non_overridable_stop_through_the_real_writer(self):
        exc = policy.ResourceStop("RAM BELOW THE REGISTERED MINIMUM.", reason="ram_minimum")
        self.assertNotIn("ram_minimum", policy.OVERRIDABLE_REASONS)
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run(project, "r1", loads=LOADS)
            mesh_menu.build_run_mesh(project, "r1", "tet", 10.0)
            with mock.patch.object(policy, "preflight_for_run", side_effect=exc), \
                 mock.patch("sys.stdout"):
                with self.assertRaises(policy.ResourceStop):
                    run_module.run(project, "r1", export_vtu=False, quiet=True)
            text = run_layout.summary_file(run_layout.run_root(project, "r1")).read_text(
                encoding="utf-8")
        self.assertIn("RESOURCE STOP - run NOT completed", text)
        self.assertNotIn("the user decides", text)
        self.assertNotIn("approve", text)


class ConvergenceAndHelpTests(unittest.TestCase):
    def test_p2_failure_summary_names_exit_3_without_a_question(self):
        text = convergence.failure_summary([{"element_size": 2.0, "exit_code": 3,
                                             "run_name": "x", "reason": "r"}])
        self.assertIn("3 = resource stop", text)
        self.assertNotIn("decide", text)
        self.assertNotIn("ask", text)

    def test_p2_p6_predicted_refusal_through_the_real_study_path(self):
        # The study calls check_nodes WITHOUT offer_override: no solve-anyway, no command.
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run(project, "r1", loads=LOADS)
            mesh_menu.build_run_mesh(project, "r1", "tet", 10.0)
            with mock.patch.object(policy, "NODE_CEILING_LINEAR", 10), \
                 contextlib.redirect_stdout(io.StringIO()):
                outcome = convergence.run_convergence_study(project, "r1", [5.0, 4.0])
        failed = outcome["failed"]
        self.assertTrue(failed)
        for entry in failed:
            self.assertEqual(entry["exit_code"], 3)
            reason = entry["reason"]
            self.assertIn("NODE CEILING EXCEEDED", reason)
            self.assertNotIn("solve anyway", reason)
            self.assertNotIn("--accept-resource-risk", reason)
            self.assertIn("no setting or flag of `fea converge` raises it", reason)   # G2.14.2.a

    def test_p3_cli_help_mesh_line(self):
        src = Path(cli.__file__).read_text(encoding="utf-8")
        block = src.split("fea mesh <project> <run>")[1].split("fea converge")[0]
        self.assertIn("exit 3 = resource stop", block)
        self.assertNotIn("decides", block)
        # `fea mesh` has no override flag (mesh_cli), so the text must not offer one
        mesh_cli = Path(cli.__file__).parent / "tools" / "mesh_cli.py"
        self.assertTrue(mesh_cli.is_file(), mesh_cli)          # a missing file must fail, not skip
        self.assertNotIn("accept-resource-risk", mesh_cli.read_text(encoding="utf-8"))


class TargetUnreachableTests(unittest.TestCase):
    def test_p4_options_name_real_actions(self):
        curve = lambda h: int(50_000 + 2_000 / h)
        with self.assertRaises(policy.ResourceStop) as ctx:
            sizing.sizing_loop(curve, 10_000, 1000.0, 3.0, max_size=100.0)
        self.assertEqual(ctx.exception.reason, "target_unreachable")
        text = str(ctx.exception).split("Exit code 3")[0]     # options, not the footer
        for bad in ("approve", "raise the budget", "decide"):
            self.assertNotIn(bad, text)
        self.assertIn("--target-nodes", text)
        self.assertIn("--size", text)
        self.assertNotIn("knowingly", text)
        self.assertIn("no setting or flag of `fea mesh` accepts the nearest achievable mesh", text)


class OptionAFlagTests(unittest.TestCase):
    def test_p5_run_path_option_a_does_not_deny_the_flag_it_prints(self):
        for reason in ("node_ceiling", "memory_budget"):
            text, exc = stop_text(reason)                       # offer_override=True
            self.assertEqual(exc.reason, reason)
            self.assertNotIn("no setting or flag", text)
            self.assertNotIn("no setting of", text)   # G2.32.2.a: run-path option (a) removed
            self.assertIn("solve anyway", text)
            self.assertIn("override is recorded", text)

    def test_p5_run_path_with_command_prints_the_flag_and_not_no_flag(self):
        from core import workspace
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(workspace, "projects_dir", return_value=Path(tmp)):
                for reason in ("node_ceiling", "memory_budget"):
                    text, _ = stop_text(reason, Path(tmp) / "P", "r1")
                    self.assertIn(f"--accept-resource-risk {reason}", text)
                    self.assertNotIn("no setting or flag", text)

    def test_p5_without_override_the_old_meaning_holds(self):
        for nodes, ram, ceil in ((500_000, 64 * GIB, 100_000), (250_000, 8 * GIB, 10_000_000)):
            with mock.patch.object(policy, "NODE_CEILING_LINEAR", ceil):
                with self.assertRaises(policy.ResourceStop) as ctx:
                    policy.check_nodes(nodes, "tet", "linear", ram, offer_override=False)
            text = str(ctx.exception)
            self.assertNotIn("no setting or flag", text)      # G2.14.2.a: no command named, no claim
            self.assertNotIn("no setting changes it", text)
            self.assertNotIn("solve anyway", text)
            self.assertNotIn("--accept-resource-risk", text)


class ThicknessStopTests(unittest.TestCase):
    """P10 (POST-HOC): thickness stop option (a) names a real `fea mesh` action."""

    def test_p10_option_a_names_the_real_size_option(self):
        import tools.mesh_cli as mesh_cli
        self.assertIn("--size", mesh_cli.build_parser().format_help())
        for args, word in (((10000.0, 4.0, 3.0), "fits within"),
                           ((5_000_000.0, 1.0, 5.0), "EXCEEDS")):
            with self.assertRaises(policy.ResourceStop) as ctx:
                sizing.thickness_stop(*args, "linear", "tet")
            text = str(ctx.exception)
            self.assertEqual(ctx.exception.reason, "thickness")
            self.assertNotIn("raise the budget", text)
            needed = args[1] / policy.MIN_ELEMENTS_ACROSS
            self.assertIn(f"fea mesh --size {needed:g}", text)
            self.assertIn(word, text)
            self.assertIn("-node ceiling", text)


if __name__ == "__main__":
    unittest.main()
