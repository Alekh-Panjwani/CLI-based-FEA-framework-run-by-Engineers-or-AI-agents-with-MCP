"""G2.28.2.a: progress lines while meshing (start line, heartbeat) and the
solver node-limit line after 'Mesh built'."""

import contextlib
import io
import subprocess
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import cli
from core import prompts
from core import resource_policy as policy
from core.logging_setup import PipelineError
from meshing import mesher


def _run_menu_build(nodes, kind="linear", kind_error=None, size=9.0):
    stats = {"nodes": nodes, "tet10_elements": 5, "mesher_type": "tet", "element_size": size}
    out = io.StringIO()
    if kind_error is not None:
        rk = mock.patch("meshing.mesh_sizing.run_kind", side_effect=kind_error)
    else:
        rk = mock.patch("meshing.mesh_sizing.run_kind", return_value=kind)
    with contextlib.redirect_stdout(out), rk, \
            mock.patch.object(prompts, "ask_number", return_value=size), \
            mock.patch("tools.mesh_menu.build_run_mesh", lambda *a: stats), \
            mock.patch.object(cli, "PROJECTS_DIR", Path("/nonexistent_projects")):
        ok = cli._mesh_menu_build_tet("proj", "r1", None)
    assert ok
    return out.getvalue()


class StartLineTests(unittest.TestCase):
    def test_t1_start_line_once_with_type_and_size(self):  # T1
        text = _run_menu_build(10)
        self.assertEqual(text.count("Meshing (tet, 9 mm)"), 1)
        self.assertLess(text.index("Meshing (tet"), text.index("Mesh built:"))

    def test_start_line_interval_from_constant(self):
        with mock.patch.object(mesher, "HEARTBEAT_S", 45):
            text = _run_menu_build(10)
        self.assertIn("progress every 45 s.", text)
        self.assertNotIn("every 60 s", text)

    def test_element_count_has_separators(self):
        text = _run_menu_build(10)
        self.assertIn("10 nodes, 5 C3D10", text)
        stats = {"nodes": 1234567, "tet10_elements": 7654321, "mesher_type": "tet",
                 "element_size": 9.0}
        out = io.StringIO()
        with contextlib.redirect_stdout(out), \
                mock.patch("meshing.mesh_sizing.run_kind", return_value="linear"), \
                mock.patch.object(prompts, "ask_number", return_value=9.0), \
                mock.patch("tools.mesh_menu.build_run_mesh", lambda *a: stats), \
                mock.patch.object(cli, "PROJECTS_DIR", Path("/nonexistent_projects")):
            cli._mesh_menu_build_tet("proj", "r1", None)
        self.assertIn("1,234,567 nodes, 7,654,321 C3D10 elements", out.getvalue())


class HeartbeatTests(unittest.TestCase):
    def _run(self, fake_run, interval=0.1):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), \
                mock.patch.object(mesher, "HEARTBEAT_S", interval), \
                mock.patch.object(mesher.subprocess, "run", fake_run):
            result = mesher._run_worker({})
        return result, out

    def test_t2_heartbeat_lines_while_waiting_and_none_after(self):  # T2
        def slow(*a, **k):
            time.sleep(0.35)
            return mock.Mock(returncode=1, stderr="x")
        before = threading.active_count()
        result, out = self._run(slow)
        self.assertFalse(result["ok"])
        n = out.getvalue().count("Still meshing:")
        self.assertGreaterEqual(n, 2)
        self.assertIn(f"each attempt stops at {mesher.ATTEMPT_TIMEOUT_S // 60} min", out.getvalue())
        time.sleep(0.3)
        self.assertEqual(out.getvalue().count("Still meshing:"), n)
        self.assertEqual(threading.active_count(), before)

    def test_t2b_short_mesh_prints_nothing(self):
        result, out = self._run(lambda *a, **k: mock.Mock(returncode=1, stderr="x"), interval=5)
        self.assertEqual(out.getvalue(), "")

    def test_t5_timeout_stops_heartbeat(self):  # T5
        def timeout(*a, **k):
            time.sleep(0.25)
            raise subprocess.TimeoutExpired("cmd", 1)
        before = threading.active_count()
        result, out = self._run(timeout)
        self.assertFalse(result["ok"])
        self.assertIn("exceeded", result["message"])
        n = out.getvalue().count("Still meshing:")
        self.assertGreaterEqual(n, 1)
        time.sleep(0.3)
        self.assertEqual(out.getvalue().count("Still meshing:"), n)
        self.assertEqual(threading.active_count(), before)

    def test_exception_stops_heartbeat(self):
        def boom(*a, **k):
            raise OSError("nope")
        before = threading.active_count()
        out = io.StringIO()
        with self.assertRaises(OSError), contextlib.redirect_stdout(out), \
                mock.patch.object(mesher, "HEARTBEAT_S", 0.1), \
                mock.patch.object(mesher.subprocess, "run", boom):
            mesher._run_worker({})
        n = out.getvalue().count("Still meshing:")
        time.sleep(0.35)
        self.assertEqual(out.getvalue().count("Still meshing:"), n)
        self.assertEqual(threading.active_count(), before)


class NodeLimitTests(unittest.TestCase):
    L = policy.NODE_CEILING_LINEAR

    def test_t3_boundary(self):  # T3
        for n in (self.L - 1, self.L):
            text = _run_menu_build(n)
            self.assertNotIn("Over the solver node limit", text)
            self.assertNotIn("not checked", text)
        text = _run_menu_build(self.L + 1)
        self.assertEqual(text.count("Over the solver node limit"), 1)
        self.assertIn(f"{self.L + 1:,} nodes, limit {self.L:,} (linear run)", text)
        self.assertIn(f"Mesh built: {self.L + 1:,} nodes", text)
        self.assertNotIn("will stop", text)
        self.assertNotIn("will ask", text)
        self.assertIn("stops at this limit unless the risk is accepted", text)

    def test_t4_nonlinear_ceiling(self):  # T4
        N = policy.NODE_CEILING_NONLINEAR
        self.assertNotIn("Over the solver", _run_menu_build(self.L + 1, kind="nonlinear"))
        text = _run_menu_build(N + 1, kind="nonlinear")
        self.assertIn(f"limit {N:,} (nonlinear run)", text)

    def test_t6_unreadable_kind_is_reported(self):  # T6
        text = _run_menu_build(5_000_000, kind_error=PipelineError("ANALYSIS is not a plain literal"))
        self.assertEqual(text.count("Solver node limit not checked: ANALYSIS is not a plain literal."), 1)
        self.assertNotIn("Over the solver node limit", text)

    def test_unknown_node_count_is_reported(self):
        for bad in (None, "12", 3.5):
            self.assertEqual(cli._node_limit_line(Path("."), "r", bad),
                             "Solver node limit not checked: the node count is unknown.")

    def test_node_ceiling_error_is_reported_first_line(self):
        from meshing import mesh_sizing
        with mock.patch.object(mesh_sizing, "run_kind", return_value="linear"), \
                mock.patch.object(policy, "node_ceiling",
                                  side_effect=ValueError("no ceiling\nsecond line")):
            line = cli._node_limit_line(Path("."), "r", 100)
        self.assertEqual(line, "Solver node limit not checked: no ceiling.")
        self.assertNotIn("\n", line)

    def test_run_kind_error_first_line_direct(self):
        from meshing import mesh_sizing
        with mock.patch.object(mesh_sizing, "run_kind", side_effect=PipelineError("bad kind\nmore")):
            line = cli._node_limit_line(Path("."), "r", 100)
        self.assertTrue(line.startswith("Solver node limit not checked: "))
        self.assertIn("bad kind", line)
        self.assertNotIn("more", line)


if __name__ == "__main__":
    unittest.main()
