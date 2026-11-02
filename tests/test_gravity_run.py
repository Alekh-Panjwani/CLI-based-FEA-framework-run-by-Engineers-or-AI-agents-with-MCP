"""
Unit tests for run.py's handling of the GRAVITY block (L1.2 chunk C1): the
parse, the refusals (density, nlgeom/plasticity, pressure, the GRAVITY/VALIDATION
pairing rules), the no-load rule, and that GRAVITY is not a mesh-fingerprint
input. The saved gravity result itself is chunk C3/C4 and the Tester's solves.

Run with:
    python -m unittest tests.test_gravity_run -v
"""

import inspect
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import run as run_module
from core.logging_setup import PipelineError
from core.materials import material_loader
from meshing import mesh_state
from tagging.setup_run import render_config
from tests import _project_builder as beam

GOOD = 'GRAVITY = {"direction": [0, -1, 0]}\n'
FORCE = [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -200.0, 0.0]}]
PRESSURE = [{"target": "LOAD_FACE", "type": "pressure", "magnitude": 1.0}]
VALIDATION = ('VALIDATION = {"case": "cantilever_end_load", "target": "LOAD_FACE", '
              '"direction": 1, "force": -200.0, "length": 400.0, "width": 20.0, "height": 2.0}\n')


class RunGravityTests(unittest.TestCase):
    def _run(self, extra="", loads=(), analysis=None, mesh=False, validation_source=None):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            text = render_config(
                material="ss304", constraints=beam.FIXED, loads=list(loads), project="beamcopy",
                run_name="r1", analysis=analysis, validation_source=validation_source) + extra
            beam.write_run_text(project, "r1", text)
            if mesh:
                from tools import mesh_menu
                mesh_menu.build_run_mesh(project, "r1", "tet", 10.0)
            with mock.patch("sys.stdout"):
                return run_module.run(project, "r1", export_vtu=False, quiet=True)

    def _refused(self, *args, **kwargs):
        with self.assertRaises(PipelineError) as ctx:
            self._run(*args, **kwargs)
        return str(ctx.exception)

    def test_malformed_gravity_refused_before_anything(self):
        for bad in ('GRAVITY = {"direction": [0, 0, 0]}\n', 'GRAVITY = {"g": 9810}\n',
                    'GRAVITY = {"direction": [0, 0, -1], "g": -1}\n',
                    'GRAVITY = {"direction": [0, 0, -1], "gg": 1}\n', 'GRAVITY = [0, 0, -1]\n'):
            with self.subTest(bad=bad):
                self.assertIn("GRAVITY", self._refused(bad, loads=FORCE))

    # The Session A temporary stop T-c (GRAVITY + any VALIDATION refused) is replaced on purpose by
    # the pairing rules of Session B (BN-8): a gravity validation case is allowed on a gravity run
    # with no LOADS; any other case is refused on a gravity run; a gravity case without GRAVITY or
    # with LOADS is refused. All of it before meshing.
    def test_gravity_with_an_existing_validation_case_is_refused_naming_the_reason(self):
        text = self._refused(GOOD, loads=FORCE, validation_source=VALIDATION)
        self.assertIn("cantilever_end_load", text)
        self.assertIn("cannot be used on a run with GRAVITY", text)
        self.assertIn("self-weight", text)
        self.assertIn("Nothing was meshed or solved", text)
        self.assertNotIn("TEMPORARY", text)

    def test_existing_validation_case_without_gravity_is_not_stopped_by_the_pairing(self):
        # deliberate-failure twin: without GRAVITY the same config is not stopped by the pairing rule
        # (here it fails later, for want of a mesh).
        with self.assertRaises(Exception) as ctx:
            self._run("", loads=FORCE, validation_source=VALIDATION)
        self.assertNotIn("cannot be used on a run with GRAVITY", str(ctx.exception))

    def test_gravity_validation_case_without_gravity_is_refused(self):
        for case in ("hanging_bar_self_weight", "cantilever_self_weight"):
            with self.subTest(case=case):
                source = (f'VALIDATION = {{"case": "{case}", "target": "LOAD_FACE"}}\n')
                text = self._refused("", loads=FORCE, validation_source=source)
                self.assertIn("needs a GRAVITY block", text)

    def test_gravity_validation_case_with_loads_is_refused(self):
        for case in ("hanging_bar_self_weight", "cantilever_self_weight"):
            for loads in (FORCE, PRESSURE):
                with self.subTest(case=case, kind=loads[0]["type"]):
                    source = (f'VALIDATION = {{"case": "{case}", "target": "LOAD_FACE"}}\n')
                    text = self._refused(GOOD, loads=loads, validation_source=source)
                    self.assertIn("LOADS must be empty", text)
                    self.assertNotIn("TEMPORARY", text)

    def test_gravity_validation_case_with_gravity_and_no_loads_passes_the_pairing(self):
        # twin of the two refusals above: the pairing lets it through (it then fails for want of a mesh)
        for case in ("hanging_bar_self_weight", "cantilever_self_weight"):
            with self.subTest(case=case):
                source = (f'VALIDATION = {{"case": "{case}", "target": "LOAD_FACE"}}\n')
                with self.assertRaises(Exception) as ctx:
                    self._run(GOOD, loads=(), validation_source=source)
                self.assertNotIn("cannot be used on a run with GRAVITY", str(ctx.exception))
                self.assertNotIn("needs a GRAVITY block", str(ctx.exception))
                self.assertNotIn("LOADS must be empty", str(ctx.exception))

    def test_gravity_validation_case_with_a_forbidden_key_or_no_tip_is_refused(self):
        for key in ('"force": 1.0', '"direction": 1', '"pressure": 1.0'):
            with self.subTest(key=key):
                source = f'VALIDATION = {{"case": "hanging_bar_self_weight", {key}}}\n'
                self.assertIn("takes only the keys", self._refused(GOOD, loads=(), validation_source=source))
        source = 'VALIDATION = {"case": "cantilever_self_weight"}\n'
        self.assertIn("needs \"target\"", self._refused(GOOD, loads=(), validation_source=source))

    def test_gravity_with_nlgeom_refused(self):
        text = self._refused(GOOD, loads=FORCE, analysis={"nlgeom": True})
        self.assertIn("GRAVITY", text)
        self.assertIn("large deflection", text)

    def test_gravity_with_pressure_refused(self):
        text = self._refused(GOOD, loads=PRESSURE)
        self.assertIn("pressure", text)
        self.assertIn("GRAVITY", text)

    def test_gravity_without_density_refused(self):
        plain = {k: v for k, v in material_loader.load_material("ss304").items() if k != "density"}
        with mock.patch.object(run_module.material_loader, "load_material", return_value=plain):
            text = self._refused(GOOD, loads=FORCE)
        self.assertIn("density", text)
        self.assertIn("gravity", text)

    def test_density_is_not_demanded_without_gravity(self):
        plain = {k: v for k, v in material_loader.load_material("ss304").items() if k != "density"}
        with mock.patch.object(run_module.material_loader, "load_material", return_value=plain):
            self.assertEqual(self._run("", loads=FORCE, mesh=True), 0)

    def test_gravity_only_is_not_refused_as_no_load_and_is_solved(self):
        # C3 removed the temporary stop, C4 wired the equilibrium check: a gravity-only
        # real solve (tet mesh, cantilever fixed at one end) must pass it, exit code 0.
        self.assertEqual(self._run(GOOD, loads=[], mesh=True), 0)

    def test_neither_loads_nor_gravity_is_still_refused(self):
        self.assertEqual(self._refused("", loads=[], mesh=True),
                         "The run configuration defines no loads and no prescribed displacement.")


class FingerprintTests(unittest.TestCase):
    def test_gravity_is_not_an_input_of_the_mesh_fingerprint(self):
        names = set(inspect.signature(mesh_state.compute_fingerprint).parameters)
        self.assertEqual(names, {"step_path", "manifest_path", "element_size",
                                 "curvature_elements", "required_tags"})
        step = beam.step_file()
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "m.json"
            manifest.write_text("{}")
            result = mesh_state.compute_fingerprint(step, manifest, 5.0, 12, {"A"})
        self.assertFalse(any("gravity" in str(k).lower() for k in result))


if __name__ == "__main__":
    unittest.main()
