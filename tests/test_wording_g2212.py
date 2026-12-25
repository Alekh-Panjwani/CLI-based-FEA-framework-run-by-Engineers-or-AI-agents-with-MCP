"""
G2.21.2.a: four wording defects, no change of which stops fire, exit codes or reasons.
  E-1 copy-run never prints "No changes made." (now "No setting changes.");
  E-2 `fea run` mesh_stopped quotes the stored mesh stop (no "<value>", no "stop text above");
  E-3 hex `fea mesh` node stop names a larger --size;
  E-6 every `fea mesh` stop says the mesh was NOT accepted, `fea run` keeps "NOT SOLVED".

Run with:
    python -m unittest tests.test_wording_g2212 -v
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import run as run_module
from core import resource_policy as policy, run_layout
from meshing import mesh_sizing as sizing

from tests import _project_builder as beam
from tests.test_stop_wording_g2182 import _measure

GIB = 1024 ** 3
MESH_FOOTER = "Exit code 3: mesh NOT accepted."
RUN_FOOTER = "Exit code 3: NOT SOLVED."
GEOMETRY = {"axial_length": 400.0, "side_a_length": 20.0, "side_b_length": 20.0,
            "side_a_tag": 1, "side_b_tag": 2}


def assert_mesh_wording(case, text):
    case.assertIn(MESH_FOOTER, text)
    case.assertNotIn("NOT SOLVED", text)
    case.assertNotIn("NOT solved", text)
    case.assertIn("\n  Exit code 3", text)            # prefix the stored-record cut relies on


class MeshStopSites(unittest.TestCase):
    """One test per `fea mesh` stop site."""

    def test_unreachable(self):
        curve = lambda h: int(50_000 + 2_000 / h)
        with self.assertRaises(policy.ResourceStop) as ctx:
            sizing.sizing_loop(curve, 10_000, 1000.0, 3.0, max_size=100.0)
        assert_mesh_wording(self, str(ctx.exception))

    def test_thickness(self):
        with self.assertRaises(policy.ResourceStop) as ctx:
            sizing.thickness_stop(160_000.0, 20.0, 15.0, "linear", "tet")
        assert_mesh_wording(self, str(ctx.exception))

    def _project(self, tmp):
        project = beam.make_project(Path(tmp))
        beam.write_run(project, "r1")
        return project

    def test_tet_predicted(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(policy.ResourceStop) as ctx:
                sizing.size_tet_mesh(self._project(tmp), "r1", size=1.0, ram_bytes=8 * GIB,
                                     measure=_measure(), build=lambda h: 1)
        assert_mesh_wording(self, str(ctx.exception))

    def test_hex_predicted_names_a_larger_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(policy.ResourceStop) as ctx:
                sizing.size_hex_mesh(self._project(tmp), "r1", size=0.2, ram_bytes=8 * GIB,
                                     geometry=GEOMETRY, measure=_measure(),
                                     build_hex=lambda *a: {"nodes": 1})
        assert_mesh_wording(self, str(ctx.exception))
        self.assertIn("(b) use a coarser element size (`fea mesh --size <larger>`)",
                      str(ctx.exception))

    def test_tet_actual_node_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(policy.ResourceStop) as ctx:
                sizing.size_tet_mesh(self._project(tmp), "r1", size=5.0, ram_bytes=64 * GIB,
                                     measure=_measure(), build=lambda h: 120_000)
        self.assertEqual(ctx.exception.reason, "node_ceiling")
        text = str(ctx.exception)
        assert_mesh_wording(self, text)
        self.assertIn("The mesh is NOT accepted for solving.", text)

    def test_hex_actual_node_stop_names_a_larger_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(policy.ResourceStop) as ctx:
                sizing.size_hex_mesh(self._project(tmp), "r1", size=1.8, ram_bytes=64 * GIB,
                                     geometry=GEOMETRY, measure=_measure(),
                                     build_hex=lambda *a: {"nodes": 1})
        self.assertEqual(ctx.exception.reason, "node_ceiling")
        text = str(ctx.exception)
        assert_mesh_wording(self, text)
        self.assertIn("The mesh is NOT accepted for solving.", text)
        self.assertIn("(b) use a coarser element size (`fea mesh --size <larger>`)", text)

    def test_memory_twin(self):
        with mock.patch.object(policy, "NODE_CEILING_LINEAR", 10_000_000):
            with self.assertRaises(policy.ResourceStop) as ctx:
                policy.check_nodes(250_000, "hex", "linear", 8 * GIB, command="`fea mesh`",
                                   step=policy.STEP_MESH)
        self.assertEqual(ctx.exception.reason, "memory_budget")
        text = str(ctx.exception)
        assert_mesh_wording(self, text)
        self.assertIn("is NOT accepted for solving.\n  Measured", text)
        self.assertNotIn("never swaps", text)

    def test_unknown_step_is_refused(self):
        with self.assertRaises(ValueError):
            policy.stop_message("h", "m", "l", ["a"], step="solve")


class RunTextsUnchanged(unittest.TestCase):
    def test_default_check_nodes_and_stop_message_keep_the_run_text(self):
        for mesher in ("tet", "hex"):
            with self.assertRaises(policy.ResourceStop) as ctx:
                policy.check_nodes(500_000, mesher, "linear", 64 * GIB, command="`fea converge`")
            text = str(ctx.exception)
            self.assertIn("The mesh is NOT solved.", text)
            self.assertIn(RUN_FOOTER, text)
            self.assertIn("(b) use a coarser mesh or a smaller model", text)
            self.assertNotIn("mesh NOT accepted", text)
        self.assertIn(RUN_FOOTER, policy.stop_message("h", "m", "l", ["a"]))

    def test_fea_run_mesh_stopped_keeps_not_solved_footer(self):
        text = _mesh_stopped_text(_THICKNESS_STORED)
        self.assertIn(RUN_FOOTER, text)


_THICKNESS_STORED = (
    "THICKNESS CHECK FAILED: too few elements across the thinnest dimension (20 mm) at an "
    "element size of 15 mm. The mesh is NOT accepted for solving. The rejected mesh is on disk.\n"
    "  Measured : 1.33 elements across\n"
    "  Limit    : at least 2 elements across (element size 10 mm or finer)\n"
    "  Options for the user:\n"
    "    (a) mesh finer with `fea mesh --size 10` (or smaller): about 1,439 nodes would be needed\n"
    "    (b) no setting or flag of `fea mesh` accepts a mesh that fails this check")


def _mesh_stopped_text(message, reason="thickness"):
    measured, limit, option_a = run_module.mesh_stop_remedy(
        "p", "r", {"reason": reason, "message": message})
    return policy.stop_message("MESH STOPPED: x", measured, limit, [option_a, "b"])


class MeshStoppedText(unittest.TestCase):
    def test_thickness_record_quotes_size_and_measured_value(self):
        text = _mesh_stopped_text(_THICKNESS_STORED)
        self.assertIn("--size 10", text)
        self.assertIn("1.33 elements across", text)
        self.assertIn("(element size 10 mm or finer)", text)
        self.assertNotIn("stop text above", text)
        self.assertNotIn("<value>", text)

    def test_record_without_the_lines_gives_the_plain_text_and_no_number(self):
        for reason, message in (("sizing_unfinished", "the sizing checks of this mesh did not finish"),
                                ("thickness", "THICKNESS CHECK FAILED\n  Measured : 1.33"),
                                ("target_unreachable", "")):
            text = _mesh_stopped_text(message, reason)
            self.assertIn("run `fea mesh p r` again to see the size it needs", text)
            self.assertNotIn("--size", text)
            self.assertNotIn("1.33", text)
            self.assertNotIn("<value>", text)

    def test_target_unreachable_record_is_read_from_its_own_lines(self):
        message = ("SIZING TARGET UNREACHABLE: x\n"
                   "  Measured : nearest achievable 50,222 nodes at 8.985 mm; size needed: no finite size\n"
                   "  Limit    : 10,000-node target, size within [2.5, 100] mm\n"
                   "  Options for the user:\n"
                   "    (a) choose another node target (--target-nodes) or element size (--size)\n"
                   "    (b) nothing")
        text = _mesh_stopped_text(message, "target_unreachable")
        self.assertIn("50,222 nodes", text)
        self.assertIn("10,000-node target", text)
        self.assertIn("(a) as the mesh command's stop text says: choose another node target", text)

    def test_stored_record_has_no_footer_and_is_parsed_through_the_real_stop(self):
        from meshing import mesh_run_state
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run(project, "r1")
            with mock.patch("sys.stdout"):
                with self.assertRaises(policy.ResourceStop):
                    sizing.size_tet_mesh(project, "r1", size=15.0, ram_bytes=8 * GIB)
            record = mesh_run_state.load_state(run_layout.run_root(project, "r1"))
            stop = mesh_run_state.stop_of(record)
            self.assertNotIn("Exit code", stop["message"])
            self.assertIn("Measured :", stop["message"])
            from core.logging_setup import PipelineError
            with mock.patch("sys.stdout"), \
                 mock.patch("solving.pygccx_builder.create_model", side_effect=PipelineError("stub")):
                with self.assertRaises(policy.ResourceStop) as ctx:
                    run_module.run(project, "r1", export_vtu=False, quiet=True)
            text = str(ctx.exception)
            self.assertEqual(ctx.exception.reason, "mesh_stopped")
            self.assertIn("--size 10", text)
            self.assertIn("1.33", text)
            self.assertNotIn("stop text above", text)
            self.assertNotIn("<value>", text)
            self.assertIn(RUN_FOOTER, text)


if __name__ == "__main__":
    unittest.main()
