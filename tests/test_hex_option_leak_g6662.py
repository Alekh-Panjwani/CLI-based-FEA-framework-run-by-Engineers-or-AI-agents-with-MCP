"""
G6.6.2.a: the hex mesher must not leave its global Gmsh options behind.

build_hex_mesh sets Mesh.RecombineAll=1, Mesh.ElementOrder=2 and
Mesh.SecondOrderIncomplete=1 on the shared Gmsh session; a tet mesh built later in
the same process used to inherit RecombineAll=1 (pyramids). The fix restores the
three options after every hex build (also a failed one) and makes the tet settings
set RecombineAll=0 themselves.

The production tet path runs in a worker subprocess (meshing/mesher.py), so the
leak only bites in-process callers; the tests therefore run the worker's own
run_job() in this process, which is the real tet path.

Run with:
    python -m unittest tests.test_hex_option_leak_g6662 -v
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core import run_layout
from meshing import gmsh_import, hex_mesher, mesh_sizing, mesh_state, mesh_worker
from tools import mesh_menu

from tests import _project_builder as beam

OPTIONS = ("Mesh.RecombineAll", "Mesh.ElementOrder", "Mesh.SecondOrderIncomplete")
PYRAMID_TYPES = (7, 14, 19)
TET10 = 11


def _get(name):
    return gmsh_import.init_gmsh().option.getNumber(name)


def _set(name, value):
    gmsh_import.init_gmsh().option.setNumber(name, value)


def _snapshot():
    return {name: _get(name) for name in OPTIONS}


class _Raises:
    def __contains__(self, item):
        raise RuntimeError("injected failure after the options were set")


class HexOptionLeakTests(unittest.TestCase):
    def setUp(self):
        # Restore whatever the process had, whatever a test (or an unfixed build) does.
        before = _snapshot()
        self.addCleanup(lambda: [_set(k, v) for k, v in before.items()])

    def _project(self, tmp):
        project = beam.make_project(Path(tmp))
        run_dir = beam.write_run(project, "r1")
        step = next((project / "geometry").glob("*.step"))
        return project, run_dir, mesh_sizing.hex_geometry(step)

    def _hex(self, project, geometry):
        return mesh_menu.build_run_hex_mesh(project, "r1", 20, 2, 2,
                                            geometry["side_a_tag"], geometry["side_b_tag"])

    def _tet_in_process(self, project, run_dir, tmp):
        inputs = mesh_state.current_fingerprint_for_run(project, "r1")
        out = Path(tmp) / "tet_inproc.msh"
        mesh_worker.run_job({
            "step_path": str(inputs["step_path"]), "run_dir": str(run_dir),
            "required_tags": sorted(inputs["required_tags"]), "element_size": 10.0,
            "curvature_elements": 12, "high_order_optimize": 1, "mesh_path": str(out)})
        # run_job leaves its model current; read it directly (init_gmsh would replace it).
        types, tags, _ = gmsh_import._gmsh.model.mesh.getElements(3)
        try:
            return {int(t): len(x) for t, x in zip(types, tags)}
        finally:
            gmsh_import.finalize_gmsh()

    def test_t1_tet_after_hex_in_one_process_is_all_tet10(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir, geometry = self._project(tmp)
            self._hex(project, geometry)
            counts = self._tet_in_process(project, run_dir, tmp)
            self.assertEqual(set(counts), {TET10}, f"3D element type counts: {counts}")
            for t in PYRAMID_TYPES:
                self.assertNotIn(t, counts)

    def test_t2_options_restored_after_a_good_hex_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, _, geometry = self._project(tmp)
            before = _snapshot()
            self._hex(project, geometry)
            self.assertEqual(_snapshot(), before)

    def test_t3_options_restored_after_a_failure_following_the_option_setting(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, _, geometry = self._project(tmp)
            before = _snapshot()
            with mock.patch.object(hex_mesher, "_KNOWN_SOLID_TYPES", _Raises()):
                with self.assertRaises(RuntimeError) as ctx:
                    self._hex(project, geometry)
            self.assertIn("injected failure", str(ctx.exception))
            self.assertEqual(_snapshot(), before)

    def test_t4_the_hex_mesh_itself_is_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, _, geometry = self._project(tmp)
            stats = self._hex(project, geometry)
            self.assertEqual(stats["hex20_elements"], 80)
            self.assertEqual(stats["nodes"], 621)

    def test_t5_tet_settings_set_recombine_off_themselves(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir, _ = self._project(tmp)
            _set("Mesh.RecombineAll", 1)
            counts = self._tet_in_process(project, run_dir, tmp)
            self.assertEqual(_get("Mesh.RecombineAll"), 0)
            self.assertEqual(set(counts), {TET10}, f"3D element type counts: {counts}")

    def test_t6_a_failure_before_the_options_are_set_keeps_its_own_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, _, geometry = self._project(tmp)
            before = _snapshot()
            from core.logging_setup import PipelineError
            with self.assertRaises(PipelineError) as ctx:
                mesh_menu.build_run_hex_mesh(project, "r1", 20, 2, 2, 9999, 9998)
            self.assertNotIsInstance(ctx.exception, NameError)
            self.assertEqual(_snapshot(), before)

    def test_t7_a_failed_restore_after_a_good_build_is_loud(self):
        import gmsh
        from core.logging_setup import PipelineError
        real = gmsh.option.setNumber

        def failing_restore(name, value):
            if name == "Mesh.RecombineAll" and value == 0:     # only the restore sets it back to 0
                raise RuntimeError("injected restore failure")
            return real(name, value)

        with tempfile.TemporaryDirectory() as tmp:
            project, _, geometry = self._project(tmp)
            with mock.patch.object(gmsh.option, "setNumber", failing_restore):
                with self.assertRaises(PipelineError) as ctx:
                    self._hex(project, geometry)
            self.assertIn("could not be restored", str(ctx.exception))
            self.assertIn("injected restore failure", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
