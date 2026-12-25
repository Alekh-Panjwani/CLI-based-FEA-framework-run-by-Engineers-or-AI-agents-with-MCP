"""
Tests for the resource policy (core/resource_policy.py): the provisional
constants, the RAM budget, the node and memory guard, the time-limit and
memory-limit termination of the solver process, the run.py preflight (exit
code 3) and the per-size guard of the convergence tool.

Real Gmsh meshes are built in a temporary project made from the beam STEP fixture; no
CalculiX solve is needed (the guard stops before it) except where noted.

Run with:
    python -m unittest tests.test_resource_policy -v
"""

import ctypes
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from core import resource_policy as policy, run_layout
from core.logging_setup import PipelineError
from solving import solve_runner
from solving.analysis_options import AnalysisOptions

from tests import _project_builder as beam

REPO = Path(__file__).resolve().parent.parent
GIB = 1024 ** 3


class ConstantsTests(unittest.TestCase):
    def test_provisional_values_as_decided(self):
        self.assertEqual(policy.NODE_CEILING_LINEAR, 100_000)
        self.assertEqual(policy.NODE_CEILING_NONLINEAR, 300_000)
        self.assertEqual(policy.TARGET_NODES_LINEAR, 20_000)
        self.assertEqual(policy.TARGET_NODES_NONLINEAR, 10_000)
        self.assertEqual(policy.TIME_LIMIT_LINEAR_S, 300)
        self.assertEqual(policy.TIME_LIMIT_NONLINEAR_S, 1800)
        self.assertEqual(policy.BUDGET_FRACTION, 0.7)     # owner raised 2026-11-25 (was 0.5)
        self.assertEqual(policy.MINIMUM_RAM_BYTES, 8 * GIB)
        self.assertEqual(policy.SIZING_C, 2.08)
        self.assertEqual(policy.ACCEPT_WINDOW, 0.30)
        self.assertEqual(policy.FLOOR_DIVISOR, 8)
        self.assertEqual(policy.MAX_ITERATIONS, 5)
        self.assertEqual(policy.MIN_ELEMENTS_ACROSS, 2)
        self.assertEqual(policy.KIB_PER_NODE_TET, 30)
        self.assertEqual(policy.KIB_PER_NODE_HEX, 50)

    def test_every_constant_is_marked_provisional_in_the_source(self):
        text = (REPO / "core" / "resource_policy.py").read_text(encoding="utf-8")
        for name in ("NODE_CEILING_LINEAR", "NODE_CEILING_NONLINEAR", "TARGET_NODES_LINEAR",
                     "TARGET_NODES_NONLINEAR", "TIME_LIMIT_LINEAR_S", "TIME_LIMIT_NONLINEAR_S",
                     "BUDGET_FRACTION", "MINIMUM_RAM_BYTES", "MEMORY_BASE_BYTES",
                     "KIB_PER_NODE_TET", "KIB_PER_NODE_HEX", "SIZING_C", "ACCEPT_WINDOW",
                     "FLOOR_DIVISOR", "MAX_ITERATIONS", "MIN_ELEMENTS_ACROSS"):
            start = text.index(f"\n{name} = ")
            docstring = text[start:start + 700]
            self.assertIn("PROVISIONAL", docstring, name)

    def test_analysis_kind(self):
        self.assertEqual(policy.analysis_kind(None), "linear")
        self.assertEqual(policy.analysis_kind(AnalysisOptions()), "linear")
        self.assertEqual(policy.analysis_kind(AnalysisOptions(nlgeom=True)), "nonlinear")
        self.assertEqual(policy.analysis_kind(AnalysisOptions(plasticity=True)), "nonlinear")
        self.assertEqual(policy.node_ceiling("nonlinear"), 300_000)
        self.assertEqual(policy.time_limit_seconds("linear"), 300)


class BudgetTests(unittest.TestCase):
    def test_budget_is_seventy_percent_of_ram(self):
        # owner raised 50 -> 70 percent on 2026-11-25 (5.6 GiB on an 8 GiB Mac)
        self.assertEqual(policy.solver_budget_bytes(8 * GIB), int(8 * GIB * 0.7))
        self.assertEqual(policy.solver_budget_bytes(16 * GIB), int(16 * GIB * 0.7))
        self.assertEqual(policy.solver_budget_bytes(64 * GIB), int(64 * GIB * 0.7))

    def test_below_the_minimum_is_a_resource_stop(self):
        with self.assertRaises(policy.ResourceStop) as ctx:
            policy.solver_budget_bytes(4 * GIB)
        self.assertEqual(ctx.exception.reason, "ram_minimum")
        self.assertIsInstance(ctx.exception, PipelineError)

    def test_slightly_below_eight_gib_is_tolerated(self):
        # Windows reports about 7.8 GiB for an 8 GB machine.
        self.assertEqual(policy.solver_budget_bytes(int(7.8 * GIB)), int(int(7.8 * GIB) * 0.7))

    def test_memory_estimate(self):
        self.assertEqual(policy.memory_estimate_bytes(0, "tet"), int(0.25 * GIB))
        self.assertEqual(policy.memory_estimate_bytes(1000, "tet"), int(0.25 * GIB) + 1000 * 30 * 1024)
        self.assertEqual(policy.memory_estimate_bytes(1000, "hex"), int(0.25 * GIB) + 1000 * 50 * 1024)

    @unittest.skipUnless(sys.platform == "darwin", "macOS path")
    def test_macos_reads_sysctl(self):
        expected = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True,
                                      text=True).stdout)
        self.assertEqual(policy.installed_ram_bytes(), expected)

    def test_windows_path_with_a_stub(self):
        def fake_call(reference):
            reference._obj.ullTotalPhys = 16 * GIB
            return 1
        fake_windll = mock.Mock()
        fake_windll.kernel32.GlobalMemoryStatusEx.side_effect = fake_call
        with mock.patch.object(sys, "platform", "win32"), \
             mock.patch.object(ctypes, "windll", fake_windll, create=True):
            self.assertEqual(policy.installed_ram_bytes(), 16 * GIB)

    def test_unreadable_ram_is_a_pipeline_error_not_a_guess(self):
        with mock.patch.object(sys, "platform", "linux"), \
             mock.patch("pathlib.Path.read_text", side_effect=OSError("no proc")):
            with self.assertRaises(PipelineError) as ctx:
                policy.installed_ram_bytes()
        self.assertIn("could not be read", str(ctx.exception))


class CheckNodesTests(unittest.TestCase):
    def test_at_the_ceiling_passes_above_refuses(self):
        policy.check_nodes(100_000, "tet", "linear", 16 * GIB)
        with self.assertRaises(policy.ResourceStop) as ctx:
            policy.check_nodes(100_001, "tet", "linear", 16 * GIB)
        self.assertEqual(ctx.exception.reason, "node_ceiling")
        self.assertIn("NOT solved", str(ctx.exception))

    def test_nonlinear_ceiling_is_lower(self):
        # 64 GiB RAM so the memory budget does not mask the ceiling
        policy.check_nodes(300_000, "tet", "nonlinear", 64 * GIB)
        with self.assertRaises(policy.ResourceStop) as ctx:
            policy.check_nodes(300_001, "tet", "nonlinear", 64 * GIB)
        self.assertEqual(ctx.exception.reason, "node_ceiling")

    def test_300k_nonlinear_is_refused_by_memory_on_8_gib(self):
        with self.assertRaises(policy.ResourceStop) as ctx:
            policy.check_nodes(300_000, "tet", "nonlinear", 8 * GIB)
        self.assertEqual(ctx.exception.reason, "memory_budget")

    def test_memory_estimate_above_budget_refuses(self):
        # 100,000 hex nodes: 0.25 GiB + 100,000 x 50 KiB = 5.13 GiB, over the 70 percent
        # budget of a 6 GiB-budget case: use 8 GiB RAM -> 5.6 GiB budget is NOT exceeded, so
        # use the 100,000-node hex mesh on 7.2 GiB-equivalent: 8 GiB * 0.7 = 5.6 > 5.13 passes.
        policy.check_nodes(100_000, "hex", "linear", 8 * GIB)
        # 300,000 tet nodes nonlinear: 8.8 GiB estimate > 5.6 GiB budget is refused
        with self.assertRaises(policy.ResourceStop) as ctx:
            policy.check_nodes(200_000, "hex", "nonlinear", 8 * GIB)
        self.assertEqual(ctx.exception.reason, "memory_budget")
        # the same mesh passes on a 16 GiB machine
        policy.check_nodes(200_000, "hex", "nonlinear", 16 * GIB)

    def test_preflight_summary_names_the_numbers(self):
        result = policy.check_nodes(20_000, "tet", "linear", 8 * GIB)
        text = result.summary()
        self.assertIn("20,000 nodes", text)
        self.assertIn("5.6 GiB budget", text)
        self.assertEqual(result.time_limit_s, 300)


class MeshNodeCountTests(unittest.TestCase):
    def test_count_matches_the_mesh_state_of_a_real_build(self):
        from tools import mesh_menu
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            run_dir = beam.write_run(project, "r1")
            stats = mesh_menu.build_run_mesh(project, "r1", "tet", 10.0)
            self.assertEqual(policy.count_mesh_nodes(run_layout.mesh_file(run_dir)), stats["nodes"])

    def test_missing_file_is_refused(self):
        with self.assertRaises(PipelineError):
            policy.count_mesh_nodes(Path("/nonexistent/mesh.msh"))

    def test_format_2_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.msh"
            path.write_text("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n7\n", encoding="utf-8")
            self.assertEqual(policy.count_mesh_nodes(path), 7)


class SolverTerminationTests(unittest.TestCase):
    """The time limit and the memory limit terminate the solver PROCESS."""

    def _run(self, code, **limits):
        started = time.monotonic()
        result = solve_runner._run_with_elapsed_indicator(
            [sys.executable, "-c", code], cwd=".", env=dict(os.environ), quiet=True, **limits)
        return result, time.monotonic() - started

    def test_time_limit_terminates_the_process_cleanly(self):
        result, elapsed = self._run("import time; time.sleep(60)", time_limit_s=1)
        self.assertEqual(result.stopped_reason, "time_limit")
        self.assertLess(elapsed, 15)
        self.assertNotEqual(result.returncode, 0)

    @unittest.skipIf(sys.platform == "win32", "ps-based sampling is POSIX only")
    def test_memory_limit_terminates_the_process_cleanly(self):
        code = (
            "x = bytearray(300 * 1024 * 1024)\n"
            "import time\n"
            "end = time.time() + 60\n"
            "while time.time() < end:\n"
            "    for i in range(0, len(x), 4096): x[i] = 1\n"
            "    time.sleep(0.05)"
        )
        result, elapsed = self._run(code, memory_limit_bytes=100 * 1024 * 1024)
        self.assertEqual(result.stopped_reason, "memory_exceeded")
        self.assertLess(elapsed, 20)
        self.assertGreater(result.peak_memory_bytes, 100 * 1024 * 1024)

    def test_a_normal_process_is_untouched_and_reports_peak_memory(self):
        result, _ = self._run("print('ok')", time_limit_s=60, memory_limit_bytes=8 * GIB)
        self.assertIsNone(result.stopped_reason)
        self.assertEqual(result.returncode, 0)
        self.assertIn("ok", result.stdout)

    def test_solve_turns_a_time_limit_stop_into_a_resource_stop(self):
        class Model:
            ccx_path = "ccx"

            def __init__(self, folder):
                self.folder = folder

            def write_ccx_input_file(self):
                run_layout.ensure_parent(run_layout.inp_file(self.folder, "job")).write_text("*HEADING\n", encoding="utf-8")

        stopped = subprocess.CompletedProcess(args=[], returncode=-15, stdout="", stderr="")
        stopped.total_elapsed = 301.0
        stopped.stopped_reason = "time_limit"
        stopped.peak_memory_bytes = 123456789
        stopped.memory_figure = solve_runner.FIGURE_FOOTPRINT_AND_PS
        stopped.ps_only_passes = 0
        stopped.no_figure_passes = 0
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with mock.patch.object(solve_runner, "check_solver_available", return_value="ccx"), \
                 mock.patch.object(solve_runner, "_run_with_elapsed_indicator", return_value=stopped):
                with self.assertRaises(policy.ResourceStop) as ctx:
                    solve_runner.solve(Model(folder), folder, "job", time_limit_s=300)
            self.assertEqual(ctx.exception.reason, "time_limit")
            self.assertIn("TIME LIMIT EXCEEDED", str(ctx.exception))
            self.assertIn("INCOMPLETE", str(ctx.exception))
            log = run_layout.solver_log_file(folder, "job").read_text(encoding="utf-8")
            self.assertIn("peak memory MB: 118", log)


class RunPreflightTests(unittest.TestCase):
    def test_run_refuses_a_mesh_above_the_ceiling_and_never_solves(self):
        import run as run_module
        from tools import mesh_menu
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            run_dir = beam.write_run(project, "r1")
            mesh_menu.build_run_mesh(project, "r1", "tet", 10.0)       # about 1,800 nodes
            with mock.patch.object(policy, "NODE_CEILING_LINEAR", 1000):
                with self.assertRaises(policy.ResourceStop) as ctx:
                    run_module.run(project, "r1", export_vtu=False, quiet=True)
            self.assertEqual(ctx.exception.reason, "node_ceiling")
            self.assertEqual(run_layout.frd_files(run_layout.results_dir(run_dir)), [])

    def test_run_refuses_on_a_machine_below_the_ram_minimum(self):
        import run as run_module
        from tools import mesh_menu
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run(project, "r1")
            mesh_menu.build_run_mesh(project, "r1", "tet", 10.0)
            with mock.patch.object(policy, "installed_ram_bytes", return_value=4 * GIB):
                with self.assertRaises(policy.ResourceStop) as ctx:
                    run_module.run(project, "r1", export_vtu=False, quiet=True)
            self.assertEqual(ctx.exception.reason, "ram_minimum")

    def test_command_line_exit_code_is_3_for_a_resource_stop(self):
        from tools import mesh_menu
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run(project, "r1")
            # Fine enough to exceed the real 100,000-node ceiling (about 110,000 nodes).
            mesh_menu.build_run_mesh(project, "r1", "tet", 2.2)
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
            done = subprocess.run([sys.executable, str(REPO / "run.py"), str(project), "r1", "--no-vtu"],
                                  capture_output=True, text=True, cwd=str(REPO), env=env)
            self.assertEqual(done.returncode, 3, done.stderr[-600:])
            self.assertIn("RESOURCE STOP", done.stderr)
            self.assertIn("NOT solved", done.stderr)


class ConvergenceGuardTests(unittest.TestCase):
    """A size that would exceed the ceiling is refused and reported; the other
    sizes still run."""

    def test_oversize_is_refused_without_aborting_the_others(self):
        from tools import convergence
        built = []

        def fake_run(project_dir, run_name, export_vtu=True, verbose=False, quiet=False):
            size = run_layout.child_size(run_name)
            results = run_layout.results_dir(run_layout.run_root(Path(project_dir), run_name))
            run_layout.raw_of_results(results).mkdir(parents=True, exist_ok=True)
            np.savez(run_layout.parsed_results_file(results), node_ids=np.arange(int(1000 / size)),
                     disp_magnitude=np.full(int(1000 / size), 10.0 + 1.0 / size))
            return 0

        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "proj"
            run_layout.run_root(project, "base").mkdir(parents=True)
            run_layout.config_file(run_layout.run_root(project, "base")).write_text('MATERIAL = "ss304"\n', encoding="utf-8")
            beam.install_tags(run_layout.run_root(project, "base"))
            state = {"element_size": 5.0, "mesher_type": "tet", "stats": {"nodes": 10000}}
            with mock.patch("run.run", side_effect=fake_run), \
                 mock.patch("tools.mesh_menu.build_run_mesh", side_effect=lambda *a, **k: built.append(a[3])), \
                 mock.patch("meshing.mesh_run_state.load_state", return_value=state), \
                 mock.patch.object(policy, "installed_ram_bytes", return_value=16 * GIB):
                outcome = convergence.run_convergence_study(project, "base", [5.0, 4.0, 2.0])
            # 2 mm predicts 10,000 x (5/2)^3 = 156,250 nodes: refused. 5 and 4 mm ran.
            self.assertEqual(sorted(built), [4.0, 5.0])
            self.assertEqual([r["element_size"] for r in outcome["records"]], [5.0, 4.0])
            self.assertEqual(len(outcome["failed"]), 1)
            refused = outcome["failed"][0]
            self.assertEqual(refused["element_size"], 2.0)
            self.assertEqual(refused["exit_code"], policy.EXIT_CODE_RESOURCE_STOP)
            self.assertIn("ceiling", refused["reason"])
            self.assertFalse(run_layout.run_root(project, run_layout.child_ref("base", 2)).exists())
            self.assertIn("ceiling", convergence.failure_summary(outcome["failed"]))

    def test_time_limit_during_a_size_stops_the_study_and_exit_is_three(self):
        from tools import convergence

        def fake_run(project_dir, run_name, export_vtu=True, verbose=False, quiet=False):
            size = run_layout.child_size(run_name)
            if size == 4.0:
                raise policy.ResourceStop("TIME LIMIT EXCEEDED: test", reason="time_limit")
            results = run_layout.results_dir(run_layout.run_root(Path(project_dir), run_name))
            run_layout.raw_of_results(results).mkdir(parents=True, exist_ok=True)
            np.savez(run_layout.parsed_results_file(results), node_ids=np.arange(100),
                     disp_magnitude=np.full(100, 10.0 + 1.0 / size))
            return 0

        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "proj"
            run_layout.run_root(project, "base").mkdir(parents=True)
            run_layout.config_file(run_layout.run_root(project, "base")).write_text('MATERIAL = "ss304"\n', encoding="utf-8")
            beam.install_tags(run_layout.run_root(project, "base"))
            with mock.patch("run.run", side_effect=fake_run), \
                 mock.patch("tools.mesh_menu.build_run_mesh"), \
                 mock.patch("meshing.mesh_run_state.load_state",
                            return_value={"element_size": 5.0, "mesher_type": "tet"}):
                outcome = convergence.run_convergence_study(project, "base", [6.0, 5.0, 4.0, 3.0])
            # the runtime stop at 4 mm ends the study: 3 mm is NOT started
            self.assertEqual([r["element_size"] for r in outcome["records"]], [6.0, 5.0])
            self.assertFalse(run_layout.run_root(project, run_layout.child_ref("base", 3)).exists())
            self.assertEqual(outcome["failed"][0]["exit_code"], 3)
            self.assertIn("TIME LIMIT", outcome["failed"][0]["reason"])


if __name__ == "__main__":
    unittest.main()
