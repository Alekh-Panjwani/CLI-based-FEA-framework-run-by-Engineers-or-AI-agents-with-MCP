"""G2.31.2.a: sweep line only for hex runs, node-limit line without the element-size advice,
command echo flushed before the child starts. Wording/order only; no engineering value."""
import io
import logging
import unittest
from pathlib import Path
from unittest import mock

import cli
import run as run_module


class SweepGate(unittest.TestCase):
    def _call(self, record):
        with mock.patch.object(run_module, "log_sweep_classification") as sweep:
            started = run_module.log_sweep_classification_if_hex(record, Path("x.step"))
        return started, sweep

    def test_t1_tet_mesh_stop_state_no_call(self):
        started, sweep = self._call({"mesher_type": "tet", "stop": {"reason": "thickness"}})
        self.assertFalse(started)
        sweep.assert_not_called()

    def test_t1b_missing_mesher_type_no_call(self):
        started, sweep = self._call({"element_size": 3.0})
        self.assertFalse(started)
        sweep.assert_not_called()

    def test_t1c_tet_emits_no_record_at_any_level(self):
        with mock.patch.object(run_module.subprocess, "run") as sub, \
                self.assertNoLogs(run_module.log, level=logging.DEBUG):
            run_module.log_sweep_classification_if_hex({"mesher_type": "tet"}, Path("x.step"))
        sub.assert_not_called()

    def test_t2_hex_still_classifies(self):
        started, sweep = self._call({"mesher_type": "hex"})
        self.assertTrue(started)
        sweep.assert_called_once_with(Path("x.step"))


class NodeLimitLine(unittest.TestCase):
    def test_t3_no_element_size_advice(self):
        with mock.patch("meshing.mesh_sizing.run_kind", return_value="tet"), \
                mock.patch("core.resource_policy.node_ceiling", return_value=1000):
            line = cli._node_limit_line(Path("p"), "r1", 2500)
        self.assertIn("2,500", line)
        self.assertIn("1,000", line)
        self.assertNotIn("larger element size", line)
        self.assertNotIn("element size avoids", line)


class EchoOrder(unittest.TestCase):
    def _order(self, func, *args):
        events = []
        real_print = print

        def fake_print(*a, **k):
            events.append(("print", bool(k.get("flush"))))
            real_print(*a, file=io.StringIO())

        def fake_run(*a, **k):
            events.append(("child", None))
            return mock.Mock(returncode=0)

        with mock.patch("builtins.print", fake_print), \
                mock.patch.object(cli.subprocess, "run", fake_run):
            func(*args)
        return events

    def test_t4_execute_echo_flushed_before_child(self):
        self.assertEqual(self._order(cli.execute, "run.py", ["p", "r"]),
                         [("print", True), ("child", None)])

    def test_t4_execute_module_echo_flushed_before_child(self):
        self.assertEqual(self._order(cli.execute_module, "tools.x", ["p"]),
                         [("print", True), ("child", None)])


if __name__ == "__main__":
    unittest.main()
