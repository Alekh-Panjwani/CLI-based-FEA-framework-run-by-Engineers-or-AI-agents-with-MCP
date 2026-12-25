"""
Exit code 3 (RESOURCE STOP) for every kind of stop, and
the shape of every exit-3 message: cause, measured and limiting values, the
user's options, and "nothing continues". Each stop is forced for real or through
the smallest possible mock.

Run with:
    python -m unittest tests.test_exit_three -v
"""

import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

from core import resource_policy as policy, run_layout
from meshing import mesh_sizing as sizing
from tools import mesh_cli, mesh_menu

from tests import _project_builder as beam

GIB = 1024 ** 3


def assert_stop_format(case, text, footer="Exit code 3: NOT SOLVED"):
    for needed in ("Measured", "Limit", "Options for the user", "(a)", "(b)", footer, "The choice is the user's."):  # G2.32.2.a: shortened footer
        case.assertIn(needed, text)


def mesh_cli_code(argv):
    err = io.StringIO()
    with redirect_stderr(err), redirect_stdout(io.StringIO()):
        code = mesh_cli.main(argv)
    return code, err.getvalue()


class MessageFormatTests(unittest.TestCase):
    def test_ram_minimum(self):
        with self.assertRaises(policy.ResourceStop) as ctx:
            policy.solver_budget_bytes(4 * GIB)
        self.assertEqual(ctx.exception.reason, "ram_minimum")
        assert_stop_format(self, str(ctx.exception))

    def test_node_ceiling(self):
        with self.assertRaises(policy.ResourceStop) as ctx:
            policy.check_nodes(120_000, "tet", "linear", 16 * GIB)
        self.assertEqual(ctx.exception.reason, "node_ceiling")
        text = str(ctx.exception)
        assert_stop_format(self, text)
        self.assertIn("120,000", text)
        self.assertIn("100,000", text)

    def test_memory_budget(self):
        with self.assertRaises(policy.ResourceStop) as ctx:
            policy.check_nodes(300_000, "hex", "nonlinear", 8 * GIB)  # 14.6 GiB estimate > 5.6 GiB
        self.assertEqual(ctx.exception.reason, "memory_budget")
        assert_stop_format(self, str(ctx.exception))

    def test_time_limit_and_memory_exceeded(self):
        from solving import solve_runner
        import subprocess

        class Model:
            ccx_path = "ccx"

            def __init__(self, folder):
                self.folder = folder

            def write_ccx_input_file(self):
                run_layout.ensure_parent(run_layout.inp_file(self.folder, "job")).write_text("*HEADING\n", encoding="utf-8")

        for reason, code in (("time_limit", "time_limit"), ("memory", "memory_exceeded")):
            stopped = subprocess.CompletedProcess(args=[], returncode=-15, stdout="", stderr="")
            stopped.total_elapsed = 301.0
            stopped.stopped_reason = reason
            stopped.peak_memory_bytes = 5 * GIB
            stopped.memory_figure = solve_runner.FIGURE_FOOTPRINT_AND_PS
            stopped.ps_only_passes = 0
            stopped.no_figure_passes = 0
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                with mock.patch.object(solve_runner, "check_solver_available", return_value="ccx"), \
                     mock.patch.object(solve_runner, "_run_with_elapsed_indicator", return_value=stopped):
                    with self.assertRaises(policy.ResourceStop) as ctx:
                        solve_runner.solve(Model(folder), folder, "job", time_limit_s=300,
                                           memory_limit_bytes=4 * GIB)
                self.assertEqual(ctx.exception.reason, code)
                assert_stop_format(self, str(ctx.exception))


class CommandExitTests(unittest.TestCase):
    """fea mesh returns 3 for every stop it can raise."""

    def _project(self, tmp):
        project = beam.make_project(Path(tmp))
        beam.write_run(project, "r1")
        return project

    def test_node_ceiling(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = self._project(tmp)
            with mock.patch.object(policy, "NODE_CEILING_LINEAR", 5_000):
                code, err = mesh_cli_code([str(project), "r1"])         # target 20,000 nodes
            self.assertEqual(code, 3, err)
            assert_stop_format(self, err, "Exit code 3: mesh NOT accepted.")

    def test_memory_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = self._project(tmp)
            with mock.patch.object(policy, "installed_ram_bytes", return_value=8 * GIB), \
                 mock.patch.object(policy, "KIB_PER_NODE_TET", 1_000_000):
                code, err = mesh_cli_code([str(project), "r1", "--size", "10"])
            self.assertEqual(code, 3, err)
            self.assertIn("MEMORY BUDGET", err)

    def test_thickness(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = self._project(tmp)
            code, err = mesh_cli_code([str(project), "r1", "--size", "15"])
            self.assertEqual(code, 3, err)
            self.assertIn("THICKNESS CHECK", err)
            assert_stop_format(self, err, "Exit code 3: mesh NOT accepted.")

    def test_convergence_command_exits_three_for_a_resource_stop(self):
        from tools import convergence
        outcome = {"records": [], "report": "r", "plots": [],
                   "failed": [{"element_size": 2.0, "run_name": "x", "exit_code": 3, "reason": "why"}]}
        with mock.patch.object(convergence, "run_convergence_study", return_value=outcome), \
             redirect_stdout(io.StringIO()):
            self.assertEqual(convergence.main(["p", "r", "--sizes", "2"]), 3)
        outcome["failed"][0]["exit_code"] = 2
        with mock.patch.object(convergence, "run_convergence_study", return_value=outcome), \
             redirect_stdout(io.StringIO()):
            self.assertEqual(convergence.main(["p", "r", "--sizes", "2"]), 2)


if __name__ == "__main__":
    unittest.main()
