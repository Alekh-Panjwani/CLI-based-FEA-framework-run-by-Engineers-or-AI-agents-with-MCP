"""
G2.18.2.a: no stop option offers "accept ... knowingly" where no accept path exists.
Wording only. Every site is reached through its real raising function: sizing_loop
(target unreachable), thickness_stop, size_tet_mesh / size_hex_mesh (predicted node
ceiling; builders and measurements injected, so no mesher runs) and
resource_policy.check_nodes (node ceiling, memory budget).

Run with:
    python -m unittest tests.test_stop_wording_g2182 -v
"""

import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core import resource_policy as policy
from meshing import mesh_sizing as sizing

from tests import _project_builder as beam

GIB = 1024 ** 3
OLD = "knowingly"


def _options(exc) -> str:
    """The option lines only (before the footer)."""
    return str(exc).split("Exit code 3")[0]


def _measure():
    return sizing.PartMeasure(volume=160_000.0, area=32_800.0, spans=[20.0, 20.0, 400.0],
                              thinnest=20.0, sweepable=True)


class MeshSizingSites(unittest.TestCase):
    def test_site1_target_unreachable(self):
        curve = lambda h: int(50_000 + 2_000 / h)
        with self.assertRaises(policy.ResourceStop) as ctx:
            sizing.sizing_loop(curve, 10_000, 1000.0, 3.0, max_size=100.0)
        self.assertEqual(ctx.exception.reason, "target_unreachable")
        text = _options(ctx.exception)
        self.assertNotIn(OLD, text)
        self.assertNotIn("accept the nearest", text)
        self.assertIn("no setting or flag of `fea mesh` accepts the nearest achievable mesh", text)
        self.assertIn("--target-nodes", text)
        self.assertIn("--size", text)

    def test_site2_thickness(self):
        with self.assertRaises(policy.ResourceStop) as ctx:
            sizing.thickness_stop(160_000.0, 20.0, 15.0, "linear", "tet")
        self.assertEqual(ctx.exception.reason, "thickness")
        text = str(ctx.exception)
        self.assertNotIn(OLD, text)
        self.assertIn("(a) mesh finer with `fea mesh --size 10`", text)
        self.assertIn("(b) no setting or flag of `fea mesh` accepts a mesh that fails this check "
                      "(every element size, including --size, is checked)", text)

    def test_site2_option_a_size_passes_the_check_it_names(self):
        # the printed size must itself clear the thickness check, parsed back from the text.
        # 1/3 and 12.34567891 re-hit the check when %g rounds UP (MEASURED before G2.19.2.a);
        # the size is now rounded DOWN at the printed precision.
        for thinnest in (20.0, 3.3, 0.7, 4.5, 16.0, 1 / 3, 12.34567891, 0.1, 7.0):
            with self.assertRaises(policy.ResourceStop) as ctx:
                sizing.thickness_stop(1000.0, thinnest, thinnest, "linear", "tet")
            printed = float(re.search(r"--size ([0-9.e+-]+)", str(ctx.exception)).group(1))
            sizing.thickness_stop(1000.0, thinnest, printed, "linear", "tet")   # must not raise
            self.assertGreaterEqual(thinnest / printed, 2.0)

    def _ceiling_text(self, exc):
        self.assertEqual(exc.reason, "node_ceiling")
        text = _options(exc)
        self.assertNotIn(OLD, text)
        self.assertIn("no setting or flag of `fea mesh` raises it", text)
        self.assertIn("use a coarser element size (`fea mesh --size <larger>`)", text)
        return text

    def test_site3_tet_predicted_ceiling(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run(project, "r1")
            built = []
            with self.assertRaises(policy.ResourceStop) as ctx:
                sizing.size_tet_mesh(project, "r1", size=1.0, ram_bytes=8 * GIB,
                                     measure=_measure(), build=lambda h: built.append(h) or 1)
            self.assertEqual(built, [])                      # refused before meshing
            self._ceiling_text(ctx.exception)

    def test_site4_hex_predicted_ceiling(self):
        geometry = {"axial_length": 400.0, "side_a_length": 20.0, "side_b_length": 20.0,
                    "side_a_tag": 1, "side_b_tag": 2}
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run(project, "r1")
            built = []
            with self.assertRaises(policy.ResourceStop) as ctx:
                sizing.size_hex_mesh(project, "r1", size=0.2, ram_bytes=8 * GIB,
                                     geometry=geometry, measure=_measure(),
                                     build_hex=lambda *a: built.append(a) or {"nodes": 1})
            self.assertEqual(built, [])
            self._ceiling_text(ctx.exception)

    def test_named_command_exists_in_mesh_cli(self):
        import tools.mesh_cli as mesh_cli
        parser = mesh_cli.build_parser()
        for argv in (["p", "r", "--size", "5"], ["p", "r", "--target-nodes", "9000"]):
            parser.parse_args(argv)                          # parse only; SystemExit if unknown


class ResourcePolicySites(unittest.TestCase):
    def _stop(self, nodes, ram, ceiling, **kw):
        with mock.patch.object(policy, "NODE_CEILING_LINEAR", ceiling):
            with self.assertRaises(policy.ResourceStop) as ctx:
                policy.check_nodes(nodes, "tet", "linear", ram, **kw)
        return ctx.exception

    def test_node_ceiling_and_memory_budget_option_b(self):
        cases = (("node_ceiling", 500_000, 64 * GIB, 100_000),
                 ("memory_budget", 250_000, 8 * GIB, 10_000_000))
        for reason, nodes, ram, ceiling in cases:
            for offer in (True, False):
                exc = self._stop(nodes, ram, ceiling, offer_override=offer)
                self.assertEqual(exc.reason, reason)
                text = _options(exc)
                self.assertNotIn(OLD, text)
                self.assertNotIn("accept a coarser", text)
                self.assertIn("use a coarser mesh or a smaller model", text)
                if offer:
                    self.assertIn("solve anyway", text)
                else:
                    self.assertNotIn("solve anyway", text)
                    self.assertNotIn("--accept-resource-risk", text)

    def test_option_c_command_is_unchanged_with_a_project(self):
        from core import workspace
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(workspace, "projects_dir", return_value=Path(tmp)):
                with mock.patch.object(policy, "NODE_CEILING_LINEAR", 100_000):
                    with self.assertRaises(policy.ResourceStop) as ctx:
                        policy.check_nodes(500_000, "tet", "linear", 64 * GIB,
                                           offer_override=True, project_dir=Path(tmp) / "P",
                                           run_name="r1")
        self.assertIn("--accept-resource-risk node_ceiling", str(ctx.exception))


class DocstringTests(unittest.TestCase):
    def test_no_ask_the_user_in_the_two_docstrings(self):
        for mod in (sizing, policy):
            self.assertNotIn("ask the user", Path(mod.__file__).read_text(encoding="utf-8"))
            self.assertNotIn("ask the user", mod.__doc__ or "")
        self.assertNotIn("ask the user", sizing.size_tet_mesh.__doc__)


if __name__ == "__main__":
    unittest.main()
