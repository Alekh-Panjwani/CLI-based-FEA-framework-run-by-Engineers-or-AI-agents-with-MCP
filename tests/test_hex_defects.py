"""
Tests for the two hex defects fixed in Part 3:

  a. tools.mesh_menu.build_run_mesh(..., "hex", ...) used to build a TET mesh and
     record it as hex; it now raises a clear error pointing at
     build_run_hex_mesh.
  b. meshing.hex_mesher.build_hex_mesh used to write mesh.msh BEFORE its own
     all-HEX20 check, so a failed build left a bad mesh behind; it now builds into
     a temporary file and replaces mesh.msh only after the check has passed.

Run with:
    python -m unittest tests.test_hex_defects -v
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core import run_layout
from core.logging_setup import PipelineError
from meshing import hex_mesher, mesh_sizing
from tools import mesh_menu

from tests import _project_builder as beam


class BuildRunMeshRefusesHexTests(unittest.TestCase):
    def test_hex_request_raises_and_builds_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            run_dir = beam.write_run(project, "r1")
            with self.assertRaises(PipelineError) as ctx:
                mesh_menu.build_run_mesh(project, "r1", "hex", 5.0)
            message = str(ctx.exception)
            self.assertIn("build_run_hex_mesh", message)
            self.assertIn("tetrahedra only", message)
            self.assertFalse(run_layout.mesh_file(run_dir).exists())
            self.assertFalse(run_layout.mesh_state_file(run_dir).exists())

    def test_tet_request_still_works(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            run_dir = beam.write_run(project, "r1")
            stats = mesh_menu.build_run_mesh(project, "r1", "tet", 10.0)
            self.assertEqual(stats["mesher_type"], "tet")
            self.assertTrue(run_layout.mesh_file(run_dir).is_file())

    def test_an_unknown_type_is_still_refused_with_its_own_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run(project, "r1")
            with self.assertRaises(PipelineError) as ctx:
                mesh_menu.build_run_mesh(project, "r1", "wedge", 5.0)
            self.assertIn("not a valid mesher type", str(ctx.exception))


class HexBuildIsAtomicTests(unittest.TestCase):
    def _geometry(self, project):
        step = next((project / "geometry").glob("*.step"))
        return mesh_sizing.hex_geometry(step)

    def test_a_failed_check_leaves_the_previous_mesh_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            run_dir = beam.write_run(project, "r1")
            mesh_menu.build_run_mesh(project, "r1", "tet", 10.0)
            before = run_layout.mesh_file(run_dir).read_bytes()
            state_before = run_layout.mesh_state_file(run_dir).read_bytes()
            geometry = self._geometry(project)
            # Make the all-HEX20 check fail: pretend HEX20 is a different type.
            with mock.patch.object(hex_mesher, "ELEM_TYPE_HEX20", 99):
                with self.assertRaises(PipelineError) as ctx:
                    mesh_menu.build_run_hex_mesh(project, "r1", 20, 2, 2,
                                                 geometry["side_a_tag"], geometry["side_b_tag"])
            self.assertIn("clean all-hex20", str(ctx.exception))
            self.assertEqual(run_layout.mesh_file(run_dir).read_bytes(), before)
            self.assertEqual(run_layout.mesh_state_file(run_dir).read_bytes(), state_before)
            self.assertEqual(list(run_dir.glob("*.building*")), [])

    def test_a_failed_check_with_no_previous_mesh_leaves_no_mesh_at_all(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            run_dir = beam.write_run(project, "r1")
            geometry = self._geometry(project)
            with mock.patch.object(hex_mesher, "ELEM_TYPE_HEX20", 99):
                with self.assertRaises(PipelineError):
                    mesh_menu.build_run_hex_mesh(project, "r1", 20, 2, 2,
                                                 geometry["side_a_tag"], geometry["side_b_tag"])
            self.assertFalse(run_layout.mesh_file(run_dir).exists())
            self.assertEqual(list(run_dir.glob("*.building*")), [])

    def test_a_good_build_replaces_the_mesh_and_leaves_no_temporary_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            run_dir = beam.write_run(project, "r1")
            mesh_menu.build_run_mesh(project, "r1", "tet", 10.0)
            tet_bytes = run_layout.mesh_file(run_dir).read_bytes()
            geometry = self._geometry(project)
            stats = mesh_menu.build_run_hex_mesh(project, "r1", 20, 2, 2,
                                                 geometry["side_a_tag"], geometry["side_b_tag"])
            self.assertEqual(stats["nodes"], 621)
            self.assertEqual(stats["hex20_elements"], 80)
            self.assertNotEqual(run_layout.mesh_file(run_dir).read_bytes(), tet_bytes)
            self.assertEqual(list(run_dir.glob("*.building*")), [])
            self.assertEqual(mesh_sizing.policy.count_mesh_nodes(run_layout.mesh_file(run_dir)), 621)


if __name__ == "__main__":
    unittest.main()
