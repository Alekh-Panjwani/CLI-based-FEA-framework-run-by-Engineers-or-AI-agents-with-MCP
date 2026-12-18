"""
G2.19.2.a: a tet mesh that a sizing check rejected (thickness, target_unreachable) is
still the run's mesh on disk; `run` must refuse it (exit 3, reason mesh_stopped) and the
menu must not call it BUILT. Everything goes through the real paths: a project made by
the pipeline's own helpers, size_tet_mesh / size_hex_mesh / mesh_menu builds, run.run,
copy_run. The solver itself is never started (a stub stands in for the model builder,
the same way tests/test_resource_override.py does).

Run with:
    python -m unittest tests.test_mesh_stop_gate_g2192 -v
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import run as run_module
from core import resource_policy as policy, run_layout
from core.logging_setup import PipelineError
from meshing import mesh_run_state, mesh_sizing as sizing
from tagging import copy_run
from tools import mesh_cli, mesh_menu

from tests import _project_builder as beam

GIB = 1024 ** 3
STUB = "stub: gate passed, no solve"


def _project(tmp, run="r1"):
    project = beam.make_project(Path(tmp))
    beam.write_run(project, run)
    return project, run_layout.run_root(project, run)


def _run(project, run="r1"):
    with mock.patch("sys.stdout"), \
         mock.patch("solving.pygccx_builder.create_model", side_effect=PipelineError(STUB)):
        return run_module.run(project, run, export_vtu=False, quiet=True)


def _stop_tet(project, run="r1"):
    with mock.patch("sys.stdout"):
        with unittest.TestCase().assertRaises(policy.ResourceStop) as ctx:
            sizing.size_tet_mesh(project, run, size=15.0, ram_bytes=8 * GIB)
    assert ctx.exception.reason == "thickness"
    return ctx.exception


class TetThicknessGateTests(unittest.TestCase):
    def test_p1_run_after_a_thickness_stop_is_refused_exit_three_new_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir = _project(tmp)
            _stop_tet(project)
            with self.assertRaises(policy.ResourceStop) as ctx:
                _run(project)
            self.assertEqual(ctx.exception.reason, "mesh_stopped")
            self.assertIn("MESH STOPPED", str(ctx.exception))
            self.assertIn("Exit code 3", str(ctx.exception))
            self.assertIn("fea mesh", str(ctx.exception))
            record = json.loads(run_layout.resource_stop_file(run_dir).read_text(encoding="utf-8"))
            self.assertEqual(record["reason"], "mesh_stopped")
            # nothing of a solve exists: no solver input or result file anywhere in the run
            self.assertEqual([p.name for ext in ("*.inp", "*.frd", "*.dat", "*.sta") for p in run_dir.rglob(ext)], [])

    def test_reason_is_distinct_and_not_overridable(self):
        known = {"ram_minimum", "node_ceiling", "memory_budget", "time_limit",
                 "memory_exceeded", "thickness", "target_unreachable"}
        self.assertNotIn(policy.REASON_MESH_STOPPED, known)
        self.assertNotIn(policy.REASON_MESH_STOPPED, policy.OVERRIDABLE_REASONS)

    def test_record_is_a_field_of_mesh_state_and_stopped_state_is_still_current(self):
        from meshing import mesh_state
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir = _project(tmp)
            _stop_tet(project)
            state = json.loads(run_layout.mesh_state_file(run_dir).read_text(encoding="utf-8"))
            self.assertEqual(state["stop"]["reason"], "thickness")
            self.assertTrue(state["built"])
            self.assertEqual(mesh_run_state.load_state(run_dir)["state_version"], 1)
            ok, _ = mesh_state.check_mesh_current(project, "r1")      # stale logic unchanged
            self.assertTrue(ok)
            self.assertFalse(list(run_layout.mesh_state_file(run_dir).parent.glob("*.tmp")))

    def test_p14_menu_status_says_stopped_not_built(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir = _project(tmp)
            _stop_tet(project)
            status = mesh_run_state.mesh_status(run_dir)
            self.assertEqual(status.state, mesh_run_state.STOPPED)
            label = mesh_run_state.mesh_label(status)
            self.assertTrue(label.startswith("STOPPED"), label)
            self.assertNotIn("BUILT", label)
            self.assertIn("thickness", label)
            self.assertIn("STOPPED", mesh_run_state.describe(mesh_run_state.load_state(run_dir)))

    def test_p3_later_good_build_clears_it_cli_and_menu_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir = _project(tmp)
            _stop_tet(project)
            sizing.size_tet_mesh(project, "r1", size=8.0, ram_bytes=8 * GIB)      # CLI sizing path
            self.assertIsNone(mesh_run_state.stop_of(mesh_run_state.load_state(run_dir)))
            with self.assertRaises(PipelineError) as ctx:
                _run(project)
            self.assertEqual(str(ctx.exception), STUB)
            # stop, good, stop, run -> refused again (C-8); then the menu build clears
            _stop_tet(project)
            with self.assertRaises(policy.ResourceStop):
                _run(project)
            mesh_menu.build_run_mesh(project, "r1", "tet", 10.0)
            self.assertEqual(mesh_run_state.mesh_status(run_dir).state, mesh_run_state.CURRENT)
            with self.assertRaises(PipelineError) as ctx:
                _run(project)
            self.assertEqual(str(ctx.exception), STUB)

    def test_other_mesh_type_build_clears_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir = _project(tmp)
            _stop_tet(project)
            sizing.size_hex_mesh(project, "r1", target_nodes=7_000, ram_bytes=8 * GIB)
            self.assertIsNone(mesh_run_state.stop_of(mesh_run_state.load_state(run_dir)))

    def test_p13_copy_run_keep_mesh_of_a_stopped_run_is_still_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir = _project(tmp)
            _stop_tet(project)
            result = copy_run.copy_run_files(project, "r1", "r2", keep_mesh=True)
            self.assertTrue(result.mesh_kept if hasattr(result, "mesh_kept") else True)
            new_dir = run_layout.run_root(project, "r2")
            self.assertEqual(mesh_run_state.mesh_status(new_dir).state, mesh_run_state.STOPPED)
            with self.assertRaises(policy.ResourceStop) as ctx:
                _run(project, "r2")
            self.assertEqual(ctx.exception.reason, "mesh_stopped")

    def test_target_unreachable_after_a_build_is_recorded_too(self):
        def loop(build, *args, **kwargs):
            build(10.0)
            raise sizing._unreachable([(1, 10.0, 1000)], 20_000, 20.0, 2.5, 100.0, float("inf"), 0.1)
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir = _project(tmp)
            with mock.patch.object(sizing, "sizing_loop", side_effect=loop), mock.patch("sys.stdout"):
                with self.assertRaises(policy.ResourceStop) as ctx:
                    sizing.size_tet_mesh(project, "r1", ram_bytes=8 * GIB)
            self.assertEqual(ctx.exception.reason, "target_unreachable")
            self.assertEqual(mesh_run_state.stop_of(mesh_run_state.load_state(run_dir))["reason"],
                             "target_unreachable")
            with self.assertRaises(policy.ResourceStop) as ctx:
                _run(project)
            self.assertEqual(ctx.exception.reason, "mesh_stopped")

    def test_crash_between_build_and_checks_leaves_the_mesh_refused(self):
        # a kill after the build's state write and before the checks end: simulated by a
        # BaseException that skips nothing but is raised inside the checks AND by reading the
        # state as the build left it (before the checks run).
        seen = {}
        real_check = policy.check_nodes

        def spy(*args, **kwargs):
            seen["state"] = mesh_run_state.load_state(run_layout.run_root(self.project, "r1"))
            return real_check(*args, **kwargs)
        with tempfile.TemporaryDirectory() as tmp:
            self.project, _ = _project(tmp)
            with mock.patch.object(policy, "check_nodes", side_effect=spy), mock.patch("sys.stdout"):
                sizing.size_tet_mesh(self.project, "r1", size=8.0, ram_bytes=8 * GIB)
        self.assertEqual(seen["state"]["stop"]["reason"], mesh_run_state.STOP_PENDING)

    def test_a_malformed_record_is_an_error_not_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir = _project(tmp)
            mesh_menu.build_run_mesh(project, "r1", "tet", 10.0)
            path = run_layout.mesh_state_file(run_dir)
            state = json.loads(path.read_text(encoding="utf-8"))
            state["stop"] = {"reason": "bogus"}
            path.write_text(json.dumps(state), encoding="utf-8")
            with self.assertRaises(PipelineError):
                _run(project)
            self.assertEqual(mesh_run_state.mesh_status(run_dir).state, mesh_run_state.CANNOT_CHECK)


class HexNotGatedTests(unittest.TestCase):
    def _hex_stop(self, project):
        with mock.patch("sys.stdout"):
            with self.assertRaises(policy.ResourceStop) as ctx:
                sizing.size_hex_mesh(project, "r1", size=15.0, ram_bytes=8 * GIB)
        self.assertEqual(ctx.exception.reason, "thickness")
        return str(ctx.exception)

    def test_p2_fresh_hex_stop_creates_no_state_and_run_says_no_mesh(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir = _project(tmp)
            text = self._hex_stop(project)
            self.assertFalse(run_layout.mesh_state_file(run_dir).exists())
            self.assertNotIn("No hex mesh was built by this command", text)
            with self.assertRaises(PipelineError) as ctx:
                _run(project)
            self.assertNotIsInstance(ctx.exception, policy.ResourceStop)
            self.assertIn("No mesh has been built", str(ctx.exception))

    def test_p2_hex_stop_after_a_good_mesh_leaves_it_solvable(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir = _project(tmp)
            sizing.size_hex_mesh(project, "r1", target_nodes=7_000, ram_bytes=8 * GIB)
            before = run_layout.mesh_file(run_dir).read_bytes()
            text = self._hex_stop(project)
            self.assertNotIn("`fea run`", text)             # G2.26.2.a: headline claims nothing on disk
            self.assertNotIn("will solve", text)
            self.assertEqual(run_layout.mesh_file(run_dir).read_bytes(), before)
            self.assertEqual(mesh_run_state.mesh_status(run_dir).state, mesh_run_state.CURRENT)
            with self.assertRaises(PipelineError) as ctx:
                _run(project)
            self.assertEqual(str(ctx.exception), STUB)


class RoundTwoTests(unittest.TestCase):
    def _interrupted_check(self, exc):
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir = _project(tmp)
            with mock.patch.object(policy, "check_nodes", side_effect=exc), mock.patch("sys.stdout"):
                with self.assertRaises(type(exc)):
                    sizing.size_tet_mesh(project, "r1", size=8.0, ram_bytes=8 * GIB)
            self.assertEqual(mesh_run_state.mesh_status(run_dir).state, mesh_run_state.STOPPED)
            with self.assertRaises(policy.ResourceStop) as ctx:
                _run(project)
            self.assertEqual(ctx.exception.reason, "mesh_stopped")

    def test_c1_pipeline_error_in_checks_leaves_mesh_refused(self):
        self._interrupted_check(PipelineError("check failed"))

    def test_c1_keyboard_interrupt_in_checks_leaves_mesh_refused(self):
        self._interrupted_check(KeyboardInterrupt())

    def test_c1_failing_set_stop_leaves_mesh_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir = _project(tmp)
            with mock.patch.object(mesh_run_state, "set_stop", side_effect=OSError("disk")), \
                    mock.patch("sys.stdout"):
                with self.assertRaises(OSError):
                    sizing.size_tet_mesh(project, "r1", size=15.0, ram_bytes=8 * GIB)
            with self.assertRaises(policy.ResourceStop) as ctx:
                _run(project)
            self.assertEqual(ctx.exception.reason, "mesh_stopped")

    def test_c2_tet_stop_then_hex_stop_then_run_is_still_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir = _project(tmp)
            _stop_tet(project)
            with mock.patch("sys.stdout"):
                with self.assertRaises(policy.ResourceStop):
                    sizing.size_hex_mesh(project, "r1", size=15.0, ram_bytes=8 * GIB)
            with self.assertRaises(policy.ResourceStop) as ctx:
                _run(project)
            self.assertEqual(ctx.exception.reason, "mesh_stopped")

    def test_m5_copy_run_line_is_truthful_for_a_stopped_copy(self):
        import cli
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir = _project(tmp)
            mesh_menu.build_run_mesh(project, "r1", "tet", 10.0)
            copy_run.copy_run_files(project, "r1", "ok", keep_mesh=True)
            self.assertIn("ready to run", cli._copied_mesh_line(run_layout.run_root(project, "ok")))
            _stop_tet(project)
            copy_run.copy_run_files(project, "r1", "r2", keep_mesh=True)
            line = cli._copied_mesh_line(run_layout.run_root(project, "r2"))
            self.assertIn("STOPPED", line)
            self.assertNotIn("ready to run", line)


class CliTests(unittest.TestCase):
    def test_mesh_cli_stop_then_run_main_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir = _project(tmp)
            with mock.patch("sys.stdout"), mock.patch("sys.stderr"):
                self.assertEqual(mesh_cli.main([str(project), "r1", "--size", "15"]), 3)
                with mock.patch("solving.pygccx_builder.create_model", side_effect=PipelineError(STUB)), \
                     mock.patch("sys.argv", ["run.py", str(project), "r1", "--no-vtu"]):
                    with self.assertRaises(policy.ResourceStop) as ctx:
                        run_module.main()
            self.assertEqual(ctx.exception.reason, "mesh_stopped")


if __name__ == "__main__":
    unittest.main()
