"""G2.21.2.a round 2: RAM-minimum stop of `fea mesh` says the mesh was not accepted (C-1);
the next-step hint of every `fea mesh` node/memory stop is true on its path (C-2)."""

import tempfile
import unittest
from unittest import mock
from pathlib import Path

from core import resource_policy as policy
from meshing import mesh_sizing as sizing

from tests import _project_builder as beam
from tests.test_stop_wording_g2182 import _measure
from tests.test_wording_g2212 import (GEOMETRY, GIB, MESH_FOOTER, RUN_FOOTER,
                                      assert_mesh_wording)

SIZE_HINT = "use a coarser element size (`fea mesh --size <larger>`)"
TARGET_HINT = "use a lower node target (`fea mesh --target-nodes <lower>`)"


class RamMinimum(unittest.TestCase):
    def test_mesh_step_footer_tet_and_hex(self):
        for mesher in ("tet", "hex"):
            with self.assertRaises(policy.ResourceStop) as ctx:
                policy.check_nodes(1000, mesher, "linear", 1 * GIB, command="`fea mesh`",
                                   step=policy.STEP_MESH)
            self.assertEqual(ctx.exception.reason, "ram_minimum")
            assert_mesh_wording(self, str(ctx.exception))

    def test_default_keeps_run_footer(self):
        with self.assertRaises(policy.ResourceStop) as ctx:
            policy.check_nodes(1000, "tet", "linear", 1 * GIB)
        self.assertIn(RUN_FOOTER, str(ctx.exception))
        with self.assertRaises(policy.ResourceStop) as ctx:
            policy.solver_budget_bytes(1 * GIB)
        self.assertIn(RUN_FOOTER, str(ctx.exception))

    def test_through_size_functions(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run(project, "r1")
            with self.assertRaises(policy.ResourceStop) as ctx:
                sizing.size_tet_mesh(project, "r1", size=5.0, ram_bytes=1 * GIB,
                                     measure=_measure(), build=lambda h: 1000)
            assert_mesh_wording(self, str(ctx.exception))
            with self.assertRaises(policy.ResourceStop) as ctx:
                sizing.size_hex_mesh(project, "r1", size=5.0, ram_bytes=1 * GIB,
                                     geometry=GEOMETRY, measure=_measure(),
                                     build_hex=lambda *a: {"nodes": 1})
            assert_mesh_wording(self, str(ctx.exception))


class Hints(unittest.TestCase):
    def _stop(self, **kw):
        with self.assertRaises(policy.ResourceStop) as ctx:
            policy.check_nodes(500_000, kw.pop("mesher", "hex"), "linear", 64 * GIB,
                               command="`fea mesh`", step=policy.STEP_MESH, **kw)
        return str(ctx.exception)

    def test_size_given_and_auto(self):
        for mesher in ("tet", "hex"):
            self.assertIn(SIZE_HINT, self._stop(mesher=mesher, size_given=True))
            auto = self._stop(mesher=mesher, size_given=False)
            self.assertIn(TARGET_HINT, auto)
            self.assertNotIn("--size", auto)

    def test_run_path_text_unchanged(self):
        with self.assertRaises(policy.ResourceStop) as ctx:
            policy.check_nodes(500_000, "hex", "linear", 64 * GIB, command="`fea run`")
        self.assertIn("use a coarser mesh or a smaller model", str(ctx.exception))

    def _project(self, tmp):
        project = beam.make_project(Path(tmp))
        beam.write_run(project, "r1")
        return project

    def test_tet_actual_stop_with_size_names_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(policy.ResourceStop) as ctx:
                sizing.size_tet_mesh(self._project(tmp), "r1", size=5.0, ram_bytes=64 * GIB,
                                     measure=_measure(), build=lambda h: 120_000)
        self.assertIn(SIZE_HINT, str(ctx.exception))
        self.assertNotIn("coarser mesh or a smaller model", str(ctx.exception))

    def test_tet_auto_stop_names_target_nodes(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(policy.ResourceStop) as ctx:
                sizing.size_tet_mesh(self._project(tmp), "r1", target_nodes=120_000,
                                     ram_bytes=64 * GIB, measure=_measure(),
                                     build=lambda h: 120_000)
        self.assertEqual(ctx.exception.reason, "node_ceiling")
        self.assertIn(TARGET_HINT, str(ctx.exception))

    def test_hex_auto_stop_names_target_nodes(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(policy, "NODE_CEILING_LINEAR", 20_000):
            with self.assertRaises(policy.ResourceStop) as ctx:
                sizing.size_hex_mesh(self._project(tmp), "r1", target_nodes=49_000,
                                     ram_bytes=64 * GIB, geometry=GEOMETRY,
                                     measure=_measure(), build_hex=lambda *a: {"nodes": 1})
        self.assertEqual(ctx.exception.reason, "node_ceiling")
        self.assertIn(TARGET_HINT, str(ctx.exception))
        self.assertNotIn("--size <larger>", str(ctx.exception))

    def test_hex_size_stop_names_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(policy.ResourceStop) as ctx:
                sizing.size_hex_mesh(self._project(tmp), "r1", size=1.8, ram_bytes=64 * GIB,
                                     geometry=GEOMETRY, measure=_measure(),
                                     build_hex=lambda *a: {"nodes": 1})
        self.assertIn(SIZE_HINT, str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
