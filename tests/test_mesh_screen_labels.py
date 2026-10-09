"""
The Mesh (Create/Edit) screen: the run-picker label, the status line and the
offered action agree with each other for the four situations a run can be in.

Run with:
    python -m unittest tests.test_mesh_screen_labels -v
"""

import unittest
from unittest import mock

from core import run_layout
import cli
from meshing import mesh_run_state
from tests._scripted import typed
from tests.test_menu_prompts import MenuTestCase

STATE = ('{"state_version": 1, "built": true, "mesher_type": "tet", '
         '"element_size": 5.0, "stats": {}}')


class MeshScreenTests(MenuTestCase):
    def setUp(self):
        super().setUp()
        self.dir = self.run_dir("r1")

    def make(self, state=True, mesh=True):
        if state:
            run_layout.ensure_parent(run_layout.mesh_state_file(self.dir)).write_text(STATE, encoding="utf-8")
        if mesh:
            run_layout.ensure_parent(run_layout.mesh_file(self.dir)).write_text("mesh")

    def picker(self):
        # the project screen: its run lines carry the mesh status
        with typed("b") as (_, out):
            cli.project_menu("proj")
        return out.getvalue()

    def status(self, current=(True, "the mesh is current")):
        with mock.patch("meshing.mesh_state.check_mesh_current", lambda *a: current), \
                typed("b") as (_, out):
            cli.mesh_menu_run("proj", "r1", mesh_run_state)
        return out.getvalue()

    # -- mesh file present and current
    def test_present_and_current(self):
        self.make()
        self.assertIn("r1                       BUILT (tet, 5 mm)", self.picker())
        text = self.status()
        self.assertIn("mesh state: BUILT (tet, 5 mm)", text)
        self.assertNotIn("OUT OF DATE", text)
        self.assertIn("Edit and regenerate", text)

    # -- state present, mesh file missing
    def test_file_missing(self):
        self.make(mesh=False)
        picker = self.picker()
        self.assertIn("NOT BUILT (mesh file missing; was tet, 5 mm)", picker)
        self.assertNotIn("   BUILT (tet", picker)
        # The real check says the file is missing; the screen must not repeat
        # that as a second, contradicting line.
        text = self.status((False, "mesh state exists but mesh.msh is missing"))
        self.assertIn("NOT BUILT (mesh file missing; was tet, 5 mm)", text)
        self.assertNotIn("OUT OF DATE", text)
        self.assertNotIn("state: BUILT", text)
        self.assertIn("Build the mesh", text)
        self.assertNotIn("Edit and regenerate", text)

    def test_file_missing_offers_a_working_build(self):
        self.make(mesh=False)
        from tools import mesh_menu
        built = []

        def build(project_dir, run, mesher, size):
            built.append((run, mesher, size))
            return {"nodes": 1, "tet10_elements": 1, "mesher_type": mesher,
                    "element_size": size}

        with mock.patch.object(mesh_menu, "build_run_mesh", build), \
                mock.patch("meshing.mesh_state.check_mesh_current",
                           lambda *a: (False, "mesh state exists but mesh.msh is missing")), \
                typed("1", "", "", "b"):
            cli.mesh_menu_run("proj", "r1", mesh_run_state)
        self.assertEqual(built, [("r1", "tet", 5.0)])

    # -- state absent
    def test_state_absent(self):
        self.make(state=False, mesh=False)
        self.assertIn("r1                       NOT BUILT   (solved)\n", self.picker())
        text = self.status()
        self.assertIn("mesh state: NOT BUILT\n", text)
        self.assertIn("Build the mesh", text)
        self.assertNotIn("OUT OF DATE", text)

    # -- stale inputs, mesh file present: label and reason unchanged
    def test_stale_with_file_keeps_label_and_reason(self):
        self.make()
        self.assertIn("BUILT (tet, 5 mm)", self.picker())
        text = self.status((False, "the geometry file changed"))
        self.assertIn("mesh state: BUILT (tet, 5 mm)", text)
        self.assertIn("BUILT (tet, 5 mm), OUT OF DATE (the geometry file changed)", text)
        self.assertIn("Edit and regenerate", text)


class DescribeTests(unittest.TestCase):
    def test_hex(self):
        state = {"mesher_type": "hex", "stats": {
            "divisions_axial": 10, "divisions_cross_a": 4, "divisions_cross_b": 4}}
        self.assertEqual(mesh_run_state.describe(state), "BUILT (hex, 10x4x4 divisions)")
        self.assertEqual(mesh_run_state.describe(state, False),
                         "NOT BUILT (mesh file missing; was hex, 10x4x4 divisions)")
        self.assertEqual(mesh_run_state.describe({"mesher_type": "hex"}, False),
                         "NOT BUILT (mesh file missing; was hex)")

    def test_default_argument_keeps_old_callers(self):
        self.assertEqual(mesh_run_state.describe(None), "NOT BUILT")
        self.assertEqual(mesh_run_state.describe({"mesher_type": "tet", "element_size": 3.0}),
                         "BUILT (tet, 3 mm)")


if __name__ == "__main__":
    unittest.main()
