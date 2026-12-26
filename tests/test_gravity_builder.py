"""
Builder-level tests for gravity (L1.2 chunk C3): a real pygccx model on a small
hand-built mesh (two unit C3D8 cubes, the C2 bar helper), the generated .inp
lines, the metadata the equilibrium check consumes, and the loud refusals.
Expected numbers are hand-derived: V = 2 mm^3, centroid (1, .5, .5), W = rho g V.

Run with:
    python -m unittest tests.test_gravity_builder -v
"""

import math
import tempfile
import unittest
from pathlib import Path

from pygccx import enums

from core import pipeline_config as cfg
from core.logging_setup import PipelineError
from solving import pygccx_builder
from solving.gravity_options import parse_gravity
from tests.test_body_force import two_cube_mesh

RHO = 7.9e-9
G = 9810.0
MATERIAL = {"name": "unit_plain", "unit_system": "mm-N-MPa-t",
            "youngs_modulus": 210000.0, "poissons_ratio": 0.3, "density": RHO}
CONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]
FORCE = [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -5.0, 0.0]}]


def build(gravity, loads=(), material=None, etype=enums.EEtypes.C3D8, constraints=None):
    """Build the model; return (metadata, the text of the .inp, the model closed)."""
    elements, coords = two_cube_mesh()
    with tempfile.TemporaryDirectory() as tmp:
        with pygccx_builder.create_model(cfg.CCX_PATH, cfg.CGX_PATH, "t", Path(tmp)) as model:
            mesh = model.mesh
            for nid in sorted(coords):
                mesh.add_node(coords[nid], id=nid)
            body = mesh.add_set("BODY", enums.ESetTypes.ELEMENT, [])
            for _, nodes in elements:
                mesh.add_element(etype, tuple(nodes), el_set=body)
            mesh.add_set("FIXED_END", enums.ESetTypes.NODE,
                         [n for n, p in coords.items() if p[0] == 0])
            mesh.add_set("LOAD_FACE", enums.ESetTypes.NODE,
                         [n for n, p in coords.items() if p[0] == 2])
            meta = pygccx_builder.build_model(
                model, MATERIAL if material is None else material,
                CONSTRAINTS if constraints is None else constraints, list(loads),
                face_centroids={"LOAD_FACE": [2.0, 0.5, 0.5]}, gravity=gravity)
            model.write_ccx_input_file()
            text = (Path(tmp) / "t.inp").read_text()
    return meta, text


def build_tet(gravity, loads):
    """One C3D4 tetrahedron (it has element faces and a gravity load)."""
    coords = {1: (0.0, 0.0, 0.0), 2: (1.0, 0.0, 0.0), 3: (0.0, 1.0, 0.0), 4: (0.0, 0.0, 1.0)}
    with tempfile.TemporaryDirectory() as tmp:
        with pygccx_builder.create_model(cfg.CCX_PATH, cfg.CGX_PATH, "t", Path(tmp)) as model:
            mesh = model.mesh
            for nid in sorted(coords):
                mesh.add_node(coords[nid], id=nid)
            body = mesh.add_set("BODY", enums.ESetTypes.ELEMENT, [])
            mesh.add_element(enums.EEtypes.C3D4, (1, 2, 3, 4), el_set=body)
            mesh.add_set("FIXED_END", enums.ESetTypes.NODE, [1, 3, 4])
            mesh.add_set("LOAD_FACE", enums.ESetTypes.NODE, [2, 3, 4])
            meta = pygccx_builder.build_model(
                model, MATERIAL, CONSTRAINTS, list(loads),
                face_centroids={"LOAD_FACE": [1 / 3, 1 / 3, 1 / 3]}, gravity=gravity)
            model.write_ccx_input_file()
            text = (Path(tmp) / "t.inp").read_text()
    return meta, text


class GravityInpTests(unittest.TestCase):
    def setUp(self):
        self.gravity = parse_gravity({"direction": [2, 0, 0]})     # not unit on purpose
        self.meta, self.text = build(self.gravity)
        self.lines = [ln.strip() for ln in self.text.splitlines()]

    def test_density_row_with_temperature_column(self):
        i = self.lines.index("*DENSITY")
        self.assertEqual(self.lines[i + 1], "7.9000000e-09,2.9400000e+02")

    def test_dload_grav_on_the_body_set_with_unit_direction(self):
        i = self.lines.index("*DLOAD")
        self.assertEqual(self.lines[i + 1],
                         "BODY,GRAV,9.8100000e+03,1.0000000e+00,0.0000000e+00,0.0000000e+00")

    def test_density_follows_the_elastic_card_and_precedes_the_section(self):
        names = [ln for ln in self.lines if ln.startswith("*")]
        self.assertLess(names.index("*ELASTIC,TYPE=ISO"), names.index("*DENSITY"))
        self.assertLess(names.index("*DENSITY"), names.index("*SOLID SECTION,MATERIAL=UNIT_PLAIN,ELSET=BODY"))

    def test_metadata_values(self):
        g = self.meta["gravity"]
        self.assertEqual(g["direction"], [1.0, 0.0, 0.0])
        self.assertEqual(g["g"], G)
        self.assertEqual(g["rho"], RHO)
        self.assertAlmostEqual(g["volume"], 2.0, places=12)
        for got, want in zip(g["centroid"], (1.0, 0.5, 0.5)):
            self.assertAlmostEqual(got, want, places=12)
        self.assertAlmostEqual(g["weight"][0], RHO * G * 2.0, places=18)
        self.assertEqual(g["weight"][1:], [0.0, 0.0])
        self.assertEqual(g["element_types"], ["C3D8"])

    def test_constrained_node_loads_are_the_held_face_share(self):
        loads = self.meta["gravity"]["constrained_node_loads"]
        self.assertEqual(sorted(loads), ["1", "2", "3", "4"])   # x = 0 nodes of the helper's numbering
        # cube 1 gives V/8 = 1/8 to each corner of its own face: 4 nodes * RHO*G*(1/8)
        total = sum(v[0] for v in loads.values())
        self.assertAlmostEqual(total, RHO * G * 4 / 8.0, places=18)

    def test_metadata_is_json_friendly(self):
        import json
        json.dumps(self.meta["gravity"])

    def test_non_gravity_metadata_has_no_gravity_key(self):
        meta, text = build(None, FORCE, etype=enums.EEtypes.C3D8I)
        self.assertNotIn("gravity", meta)
        self.assertNotIn("*DENSITY", text)
        self.assertNotIn("GRAV", text)

    def test_gravity_with_a_force_keeps_the_force_and_the_body_load(self):
        meta, text = build_tet(self.gravity, FORCE)
        self.assertIn("*DLOAD", text)
        self.assertIn("*CLOAD", text)
        self.assertEqual(len(meta["loads"]), 1)
        self.assertIn("gravity", meta)

    def test_single_dof_constraint_still_lists_every_node_of_the_set(self):
        meta, _ = build(self.gravity, constraints=[{"target": "FIXED_END", "dof": [1]}])
        self.assertEqual(sorted(meta["gravity"]["constrained_node_loads"]), ["1", "2", "3", "4"])


class GravityRefusalTests(unittest.TestCase):
    def test_no_density_refused_before_the_inp_is_written(self):
        plain = {k: v for k, v in MATERIAL.items() if k != "density"}
        with self.assertRaises(PipelineError) as ctx:
            build(parse_gravity({"direction": [0, 0, -1]}), material=plain)
        self.assertIn("density", str(ctx.exception))

    def test_density_twin_passes(self):
        build(parse_gravity({"direction": [0, 0, -1]}))

    def test_unsupported_element_type_refused(self):
        for etype in (enums.EEtypes.C3D8I, enums.EEtypes.C3D8R):
            with self.subTest(etype=etype.name):
                if etype is enums.EEtypes.C3D8R:      # supported: deliberate-failure twin
                    build(parse_gravity({"direction": [0, 0, -1]}), etype=etype)
                    continue
                with self.assertRaises(PipelineError) as ctx:
                    build(parse_gravity({"direction": [0, 0, -1]}), etype=etype)
                self.assertIn("C3D8I", str(ctx.exception))
                self.assertIn("Refusing", str(ctx.exception))

    def test_wedge_refused(self):
        elements, coords = two_cube_mesh()
        with tempfile.TemporaryDirectory() as tmp:
            with pygccx_builder.create_model(cfg.CCX_PATH, cfg.CGX_PATH, "t", Path(tmp)) as model:
                mesh = model.mesh
                for nid in sorted(coords):
                    mesh.add_node(coords[nid], id=nid)
                body = mesh.add_set("BODY", enums.ESetTypes.ELEMENT, [])
                mesh.add_element(enums.EEtypes.C3D6, (1, 2, 3, 5, 6, 7), el_set=body)
                mesh.add_set("FIXED_END", enums.ESetTypes.NODE, [1, 2])
                with self.assertRaises(PipelineError) as ctx:
                    pygccx_builder.build_model(
                        model, MATERIAL, CONSTRAINTS, [], face_centroids={},
                        gravity=parse_gravity({"direction": [0, 0, -1]}))
                self.assertIn("wedge", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
