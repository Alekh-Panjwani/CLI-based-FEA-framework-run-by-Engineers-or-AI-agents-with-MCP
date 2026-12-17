"""
Tests for the mesh-sizing driver (meshing/mesh_sizing.py), the procedure of
OPERATOR_MANUAL.txt section 9.3: the pure loop with synthetic builders, the stops
(ceiling, thickness), the hex node formula, and real meshes of the beam.

Run with:
    python -m unittest tests.test_mesh_sizing -v
"""

import tempfile
import unittest
from pathlib import Path

from core import resource_policy as policy, run_layout
from meshing import mesh_sizing as sizing

from tests import _project_builder as beam

GIB = 1024 ** 3
BEAM_STEP = beam.step_file("beam")
V, T = 160_000.0, 20.0


def cubic(c_true):
    """A synthetic mesher: nodes = V (c_true / h)^3."""
    return lambda h: int(V * (c_true / h) ** 3)


class OpeningSizeTests(unittest.TestCase):
    def test_formula(self):
        # C (V/N)^(1/3) = 2.08 x (160000/20000)^(1/3) = 4.16
        self.assertAlmostEqual(sizing.opening_size(V, 20_000, T), 4.16, places=3)

    def test_never_below_t_over_8(self):
        # a huge target would ask for 1.0 mm; the floor is 20/8 = 2.5 mm
        self.assertEqual(sizing.opening_size(V, 2_000_000, T), 2.5)


class LoopTests(unittest.TestCase):
    def test_accepts_inside_the_window_at_once(self):
        size, nodes, history, note = sizing.sizing_loop(cubic(2.08), 20_000, V, T)
        self.assertEqual(len(history), 1)
        self.assertIn("within 30 percent", note)
        self.assertTrue(14_000 <= nodes <= 26_000)

    def test_rescales_by_the_cube_root_when_outside(self):
        # a mesher that produces half as many nodes as predicted: the first mesh is
        # 0.5 x target (outside), the size shrinks by (0.5)^(1/3) and the next is inside
        size, nodes, history, note = sizing.sizing_loop(cubic(2.08 * 0.5 ** (1 / 3)), 20_000, V, T)
        self.assertEqual(len(history), 2)
        self.assertLess(history[1][1], history[0][1])
        self.assertAlmostEqual(history[1][1], round(history[0][1] * 0.5 ** (1 / 3), 3), places=3)
        self.assertIn("within 30 percent", note)

    def test_too_many_nodes_increases_the_size(self):
        size, nodes, history, note = sizing.sizing_loop(cubic(2.08 * 2 ** (1 / 3)), 20_000, V, T)
        self.assertGreater(history[1][1], history[0][1])

    def test_never_finer_than_t_over_8_and_accepts_the_floor(self):
        size, nodes, history, note = sizing.sizing_loop(cubic(2.08), 5_000_000, V, T)
        self.assertEqual(size, 2.5)
        self.assertIn("finest allowed", note)
        self.assertLessEqual(len(history), 2)

    def test_at_most_five_iterations(self):
        calls = []

        def wild(h):                       # never settles: alternates far outside the window
            calls.append(h)
            return 1_000_000 if len(calls) % 2 else 100
        size, nodes, history, note = sizing.sizing_loop(wild, 20_000, V, T)
        self.assertLessEqual(len(history), policy.MAX_ITERATIONS)
        self.assertEqual(len(calls), len(history))
        # the reported result is the LAST mesh built (the one on disk)
        self.assertEqual((size, nodes), (history[-1][1], history[-1][2]))


class StopTests(unittest.TestCase):
    def test_thickness_stop_names_both_choices_and_the_node_count(self):
        with self.assertRaises(policy.ResourceStop) as ctx:
            sizing.thickness_stop(V, T, 15.0, "linear", "tet")
        self.assertEqual(ctx.exception.reason, "thickness")
        text = str(ctx.exception)
        self.assertIn("(a) mesh finer with `fea mesh --size", text)
        self.assertIn("(b) no setting or flag of `fea mesh` accepts a mesh that fails this check", text)
        self.assertNotIn("knowingly", text)
        self.assertIn("ceiling", text)
        self.assertIn("1.33 elements", text)

    def test_two_elements_across_passes(self):
        sizing.thickness_stop(V, T, 10.0, "linear", "tet")

    def test_thickness_stop_says_when_the_need_exceeds_the_ceiling(self):
        with self.assertRaises(policy.ResourceStop) as ctx:
            sizing.thickness_stop(5_000_000.0, 1.0, 5.0, "linear", "tet")
        self.assertIn("EXCEEDS", str(ctx.exception))


class HexTests(unittest.TestCase):
    def test_node_formula_matches_the_measured_mesh(self):
        self.assertEqual(sizing.hex_node_count(20, 2, 2), 621)        # measured on the beam
        self.assertEqual(sizing.hex_node_count(80, 4, 4), 7265)       # documented 80x4x4

    def test_divisions_even_and_at_least_four_across(self):
        nx, na, nb = sizing.hex_divisions_for_size(5.0, 400.0, 20.0, 20.0)
        self.assertEqual((nx, na, nb), (80, 4, 4))
        nx, na, nb = sizing.hex_divisions_for_size(3.0, 400.0, 20.0, 20.0)
        self.assertEqual(na % 2, 0)
        self.assertGreaterEqual(na, 4)
        _, na, _ = sizing.hex_divisions_for_size(50.0, 400.0, 20.0, 20.0)
        self.assertEqual(na, 4)


class RealBeamTests(unittest.TestCase):
    def test_measure_part(self):
        m = sizing.measure_part(BEAM_STEP)
        self.assertAlmostEqual(m.volume, 160_000.0, places=1)
        self.assertAlmostEqual(m.area, 32_800.0, places=1)
        self.assertTrue(m.sweepable)
        self.assertAlmostEqual(m.thinnest, 20.0, places=3)      # cross-section, not 2V/A = 9.76

    def test_thinnest_of_a_thick_plate_is_its_thickness_not_its_section(self):
        # NAFEMS LE10: a 600 mm thick elliptic plate (sweepable along z); the
        # smallest cross-section span is 2750 mm, the thickness is 600 mm.
        step = beam.step_file("plate")
        m = sizing.measure_part(step)
        self.assertTrue(m.sweepable)
        self.assertAlmostEqual(m.thinnest, 600.0, delta=1.0)

    def test_thinnest_for_a_non_sweepable_part_uses_the_smaller_estimate(self):
        self.assertAlmostEqual(sizing.thinnest_dimension(160_000.0, 32_800.0, [20, 20, 400], False, None),
                               2 * 160_000.0 / 32_800.0)

    def test_tet_sizing_of_the_real_beam_lands_in_the_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run(project, "r1")
            result = sizing.size_tet_mesh(project, "r1", ram_bytes=8 * GIB)
            self.assertTrue(14_000 <= result.nodes <= 26_000, result.nodes)
            self.assertEqual(result.mesher, "tet")
            self.assertEqual(result.kind, "linear")
            self.assertGreaterEqual(result.elements_across, 2)
            self.assertRegex(result.report_line(), r"^Mesh: element size [\d.]+ mm, [\d,]+ nodes, \d iteration\(s\)\.$")
            self.assertTrue(run_layout.mesh_file(run_layout.run_root(project, "r1")).is_file())

    def test_nonlinear_run_gets_the_lower_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run(project, "nl", material="benchmark_soft", analysis={"nlgeom": True, "max_increments": 100})
            result = sizing.size_tet_mesh(project, "nl", ram_bytes=8 * GIB)
            self.assertEqual(result.kind, "nonlinear")
            self.assertTrue(7_000 <= result.nodes <= 13_000, result.nodes)

    def test_explicit_size_bypasses_the_loop_but_not_the_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run(project, "r1")
            result = sizing.size_tet_mesh(project, "r1", size=8.0, ram_bytes=8 * GIB)
            self.assertEqual(result.iterations, 1)
            self.assertEqual(result.size, 8.0)
            # far above the ceiling: refused BEFORE meshing
            with self.assertRaises(policy.ResourceStop) as ctx:
                sizing.size_tet_mesh(project, "r1", size=1.0, ram_bytes=8 * GIB)
            self.assertEqual(ctx.exception.reason, "node_ceiling")
            # a coarse size trips the thickness check
            with self.assertRaises(policy.ResourceStop) as ctx:
                sizing.size_tet_mesh(project, "r1", size=15.0, ram_bytes=8 * GIB)
            self.assertEqual(ctx.exception.reason, "thickness")

    def test_hard_stop_above_the_ceiling_after_meshing(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run(project, "r1")
            with unittest_patch(policy, "NODE_CEILING_LINEAR", 5_000):
                with self.assertRaises(policy.ResourceStop) as ctx:
                    sizing.size_tet_mesh(project, "r1", ram_bytes=8 * GIB)       # target 20,000 > 5,000
            self.assertEqual(ctx.exception.reason, "node_ceiling")

    def test_a_run_without_a_configuration_is_refused_not_invented(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            with self.assertRaises(policy.PipelineError) as ctx:
                sizing.size_tet_mesh(project, "nothing_here", ram_bytes=8 * GIB)
            self.assertIn("run_config.py", str(ctx.exception))

    def test_hex_sizing_of_the_real_beam_builds_the_predicted_mesh(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run(project, "h1")
            result = sizing.size_hex_mesh(project, "h1", target_nodes=7_000, ram_bytes=8 * GIB)
            self.assertEqual(result.mesher, "hex")
            self.assertEqual(result.nodes, sizing.hex_node_count(*result.divisions))
            self.assertEqual(result.divisions[1] % 2, 0)
            self.assertIn("hex", result.report_line())


from unittest import mock


def unittest_patch(obj, name, value):
    return mock.patch.object(obj, name, value)


if __name__ == "__main__":
    unittest.main()
