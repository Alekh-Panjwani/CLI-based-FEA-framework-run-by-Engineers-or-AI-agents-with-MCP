"""Sizing driver upgrade: the secant (power-law) update on synthetic size-versus-nodes
curves, and the early "target unreachable" stop (exit 3).

Run with:
    python -m unittest tests.test_sizing_secant -v
"""

import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

from core import resource_policy as policy, run_layout
from meshing import mesh_run_state, mesh_sizing as sizing
from tools import mesh_cli, mesh_menu

from tests import _project_builder as beam

GIB = 1024 ** 3


def assert_stop_format(case, text):
    for needed in ("Measured", "Limit", "Options for the user", "(a)", "(b)", "Exit code 3: mesh NOT accepted.", "The choice is the user's."):  # G2.32.2.a: shortened footer
        case.assertIn(needed, text)


def mesh_cli_code(argv):
    err = io.StringIO()
    with redirect_stderr(err), redirect_stdout(io.StringIO()):
        code = mesh_cli.main(argv)
    return code, err.getvalue()


class UnreachableCommandTests(unittest.TestCase):
    def _project(self, tmp):
        project = beam.make_project(Path(tmp))
        beam.write_run(project, "r1")
        return project

    def test_target_unreachable(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = self._project(tmp)
            beam_calls = []

            def flat(project_dir, run_name, mesher, size, stop=None):
                beam_calls.append(size)
                mesh_run_state.save_state(run_layout.run_root(project_dir, run_name), mesher, size, {},
                                          stop=stop)           # what the real build writes
                return {"nodes": 57_000 - int(size)}          # nearly insensitive to size

            with mock.patch.object(mesh_menu, "build_run_mesh", side_effect=flat):
                code, err = mesh_cli_code([str(project), "r1"])
            self.assertEqual(code, 3, err)
            self.assertIn("TARGET UNREACHABLE", err)
            assert_stop_format(self, err)
            self.assertLess(len(beam_calls), policy.MAX_ITERATIONS)
            state = mesh_run_state.load_state(run_layout.run_root(project, "r1"))
            self.assertEqual(mesh_run_state.stop_of(state)["reason"], "target_unreachable")


class SizingCurveTests(unittest.TestCase):
    """The secant update on synthetic size-versus-nodes curves."""
    V, T = 160_000.0, 20.0

    def test_smooth_curve_converges_and_beats_the_cube_root_rule(self):
        # nodes = a h^-2: the cube-root rule (exponent 3) undershoots, the fit does not
        a = 40_000 * 6.0 ** 2
        curve = lambda h: int(a / h ** 2)
        size, nodes, history, note = sizing.sizing_loop(curve, 40_000, self.V, self.T,
                                                        first_size=10.0)
        self.assertIn("within 30 percent", note)
        self.assertLessEqual(len(history), 3)

    def test_fit_recovers_the_exponent(self):
        history = [(1, 4.0, int(1e6 / 4.0 ** 2)), (2, 2.0, int(1e6 / 2.0 ** 2))]
        p, a = sizing.fit_power_law(history, 100_000)
        self.assertAlmostEqual(p, 2.0, places=2)
        self.assertAlmostEqual(a, 1e6, delta=1e3)

    def test_degenerate_fit_falls_back_to_the_cube_root_rule(self):
        self.assertIsNone(sizing.fit_power_law([(1, 3.0, 1000)], 1000))
        self.assertIsNone(sizing.fit_power_law([(1, 3.0, 1000), (2, 3.0, 1100)], 1000))
        h, p = sizing.next_size([(1, 3.0, 8000)], 1000, 3.0, 8000)
        self.assertIsNone(p)
        self.assertAlmostEqual(h, 3.0 * 8.0 ** (1 / 3), places=6)

    def test_curvature_dominated_curve_stops_early_as_unreachable(self):
        # nodes = 50,000 + a small size-dependent part: coarsening never reaches 10,000
        curve = lambda h: int(50_000 + 2_000 / h)
        with self.assertRaises(policy.ResourceStop) as ctx:
            sizing.sizing_loop(curve, 10_000, self.V, self.T, max_size=100.0)
        self.assertEqual(ctx.exception.reason, "target_unreachable")
        text = str(ctx.exception)
        assert_stop_format(self, text)
        self.assertIn("nearest achievable", text)
        self.assertIn("size needed", text)

    def test_flat_curve_stops_after_two_iterations(self):
        built = []

        def flat(h):
            built.append(h)
            return 57_000

        with self.assertRaises(policy.ResourceStop) as ctx:
            sizing.sizing_loop(flat, 20_000, self.V, self.T, max_size=100.0)
        self.assertEqual(ctx.exception.reason, "target_unreachable")
        self.assertEqual(len(built), 2)

    def test_size_beyond_the_floor_stops_as_unreachable(self):
        # nodes fall slowly with h and the target needs a size finer than t/8
        curve = lambda h: int(1_000 / h ** 0.5)
        with self.assertRaises(policy.ResourceStop) as ctx:
            sizing.sizing_loop(curve, 2_000, self.V, self.T, first_size=15.0, max_size=100.0)
        self.assertEqual(ctx.exception.reason, "target_unreachable")
        self.assertIn("finer than", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
