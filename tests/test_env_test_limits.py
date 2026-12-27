"""FEA_TEST_NODE_CEILING and FEA_TEST_MEMORY_BUDGET_MB: test-only variables that LOWER a resource limit.

Rows U1 to U7 of AGENTS/runs/designer-20261227-2332/TESTLIMITS/BENCHMARK.md (owner order 2026-12-27:
a limit is tested by lowering it on a tiny mesh, never by building a mesh above the real limit).
No mesh, no solve."""

import os
import unittest
from unittest import mock

from core import resource_policy as policy
from core.logging_setup import PipelineError

GIB = 1024 ** 3
NODE = policy.TEST_NODE_CEILING_ENV
BUDGET = policy.TEST_MEMORY_BUDGET_ENV


def env(**values):
    """A patch of os.environ with the two variables removed, then `values` set."""
    clean = {k: v for k, v in os.environ.items() if k not in (NODE, BUDGET)}
    clean.update(values)
    return mock.patch.dict(os.environ, clean, clear=True)


class TestUnset(unittest.TestCase):
    def test_u1_unset_and_empty_change_nothing(self):
        for values in ({}, {NODE: "", BUDGET: ""}, {NODE: "  "}):
            with env(**values):
                self.assertEqual(policy.node_ceiling("linear"), 100_000)
                self.assertEqual(policy.node_ceiling("nonlinear"), 300_000)
                self.assertEqual(policy.solver_budget_bytes(8 * GIB), int(8 * GIB * 0.7))
                self.assertEqual(policy.env_test_limit_lines(), [])


class TestNodeCeiling(unittest.TestCase):
    def test_u2_lowered_for_every_kind(self):
        with env(**{NODE: "500"}):
            for kind in policy.KINDS:
                self.assertEqual(policy.node_ceiling(kind), 500, kind)
                self.assertEqual(policy.own_node_ceiling(kind), 300_000 if kind == "nonlinear" else 100_000)

    def test_u3_never_raised(self):
        with env(**{NODE: "999999999"}):
            self.assertEqual(policy.node_ceiling("linear"), 100_000)
            self.assertEqual(policy.node_ceiling("nonlinear"), 300_000)

    def test_u4_bad_values_refused_by_name(self):
        for bad in ("abc", "0", "-5", "1.5", "1e3", "5 0", "\u00b2", "\u0661\u0662"):   # a superscript two, Arabic-Indic digits
            with env(**{NODE: bad}):
                with self.assertRaises(PipelineError) as caught:
                    policy.node_ceiling("linear")
                self.assertIn(NODE, str(caught.exception))
            with env(**{BUDGET: bad}):
                with self.assertRaises(PipelineError) as caught:
                    policy.solver_budget_bytes(8 * GIB)
                self.assertIn(BUDGET, str(caught.exception))

    def test_u5_stop_names_the_variable_and_the_own_ceiling(self):
        with env(**{NODE: "500"}):
            with self.assertRaises(policy.ResourceStop) as caught:
                policy.check_nodes(2_000, "tet", "linear", ram_bytes=8 * GIB)
        self.assertEqual(caught.exception.reason, "node_ceiling")
        text = str(caught.exception)
        self.assertIn(NODE, text)
        self.assertIn("100,000", text)
        self.assertIn("500-node ceiling", text)

    def test_u5_control_without_variable_passes(self):
        with env():
            result = policy.check_nodes(2_000, "tet", "linear", ram_bytes=8 * GIB)
        self.assertEqual(result.ceiling, 100_000)


class TestMemoryBudget(unittest.TestCase):
    def test_u6_lowered_budget_stops(self):
        with env(**{BUDGET: "100"}):
            self.assertEqual(policy.solver_budget_bytes(8 * GIB), 100 * 1024 * 1024)
            with self.assertRaises(policy.ResourceStop) as caught:
                policy.check_nodes(2_000, "tet", "linear", ram_bytes=8 * GIB)
        self.assertEqual(caught.exception.reason, "memory_budget")
        self.assertIn(BUDGET, str(caught.exception))
        self.assertIn("5.60 GiB", str(caught.exception))

    def test_u6_never_raised(self):
        with env(**{BUDGET: "10000000"}):
            self.assertEqual(policy.solver_budget_bytes(8 * GIB), int(8 * GIB * 0.7))

    def test_ram_minimum_still_first(self):
        with env(**{BUDGET: "100"}):
            with self.assertRaises(policy.ResourceStop) as caught:
                policy.solver_budget_bytes(4 * GIB)
        self.assertEqual(caught.exception.reason, "ram_minimum")


class TestSummaryLine(unittest.TestCase):
    def test_u7_summary_names_limits_in_force(self):
        with env(**{NODE: "5000", BUDGET: "2000"}):
            text = policy.check_nodes(1_000, "tet", "linear", ram_bytes=8 * GIB).summary()
        self.assertIn(f"TEST LIMIT in force: {NODE}=5000", text)
        self.assertIn(f"TEST LIMIT in force: {BUDGET}=2000", text)
        self.assertIn("ceiling 5,000", text)

    def test_u7_summary_silent_without(self):
        with env():
            text = policy.check_nodes(1_000, "tet", "linear", ram_bytes=8 * GIB).summary()
        self.assertNotIn("TEST LIMIT", text)


if __name__ == "__main__":
    unittest.main()
