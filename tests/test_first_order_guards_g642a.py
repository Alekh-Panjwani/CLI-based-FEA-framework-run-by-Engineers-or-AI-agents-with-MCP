"""
G6.4.2.a: the guards first-order elements need. No mesher, no solver: one-element
models built in memory, and the C3D4 shape measure on hand-written coordinates.

Run with:
    python -m unittest tests.test_first_order_guards_g642a -v
"""

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from pygccx import enums

from core import pipeline_config as cfg
from core.logging_setup import PipelineError
from meshing import mesh_quality as mq
from solving import pygccx_builder

MATERIAL = {"name": "unit_plain", "unit_system": "mm-N-MPa-t",
            "youngs_modulus": 210000.0, "poissons_ratio": 0.3}
CONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]
LOADS = {"force": {"target": "LOAD_FACE", "type": "force", "vector": [0.0, -5.0, 0.0]},
         "pressure": {"target": "LOAD_FACE", "type": "pressure", "magnitude": 2.0}}

_HEX = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
_HEX_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
              (0, 4), (1, 5), (2, 6), (3, 7)]
_TET = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
_TET_EDGES = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]


def _with_midsides(corners, edges):
    return corners + [tuple((corners[a][k] + corners[b][k]) / 2 for k in range(3)) for a, b in edges]


ELEMENTS = {
    "C3D8": _HEX, "C3D8R": _HEX, "C3D8I": _HEX,
    "C3D20": _with_midsides(_HEX, _HEX_EDGES), "C3D20R": _with_midsides(_HEX, _HEX_EDGES),
    "C3D10": _with_midsides(_TET, _TET_EDGES),
}


def build(type_name, load_type):
    """One element; return (the .inp text, number of faces of the load surface)."""
    points = ELEMENTS[type_name]
    tet = type_name == "C3D10"
    with tempfile.TemporaryDirectory() as tmp:
        with pygccx_builder.create_model(cfg.CCX_PATH, cfg.CGX_PATH, "t", Path(tmp)) as model:
            mesh = model.mesh
            for nid, point in enumerate(points, 1):
                mesh.add_node(point, id=nid)
            body = mesh.add_set("BODY", enums.ESetTypes.ELEMENT, [])
            mesh.add_element(getattr(enums.EEtypes, type_name),
                             tuple(range(1, len(points) + 1)), el_set=body)
            mesh.add_set("FIXED_END", enums.ESetTypes.NODE,
                         [n for n, p in enumerate(points, 1) if p[0] == 0])
            mesh.add_set("LOAD_FACE", enums.ESetTypes.NODE,
                         [n for n, p in enumerate(points, 1)
                          if (abs(sum(p) - 1) < 1e-12 if tet else p[0] == 1)])
            pygccx_builder.build_model(
                model, MATERIAL, CONSTRAINTS, [LOADS[load_type]],
                face_centroids={"LOAD_FACE": [1.0, 0.5, 0.5]})
            faces = sum(len(s.element_faces) for s in mesh.surfaces)
            model.write_ccx_input_file()
            text = (Path(tmp) / "t.inp").read_text()
    return text, faces


class LoadSurfaceGuard(unittest.TestCase):
    def test_types_without_a_face_table_are_refused_in_one_line(self):
        for type_name in ("C3D8", "C3D8R", "C3D20"):
            for load_type in ("force", "pressure"):
                with self.subTest(type=type_name, load=load_type):
                    with self.assertRaises(PipelineError) as ctx:
                        build(type_name, load_type)
                    message = str(ctx.exception)
                    self.assertNotIn("\n", message)
                    for part in (f"{load_type} load on 'LOAD_FACE'", f"element type {type_name})",
                                 "no element faces", "load would be lost",
                                 "solver was not started"):
                        self.assertIn(part, message)

    def test_types_with_a_face_table_build_a_surface(self):
        for type_name in ("C3D8I", "C3D20R", "C3D10"):
            for load_type in ("force", "pressure"):
                with self.subTest(type=type_name, load=load_type):
                    text, faces = build(type_name, load_type)
                    self.assertEqual(faces, 1)
                    self.assertIn("*SURFACE", text)


def _regular(a):
    return [(0, 0, 0), (a, 0, 0), (a / 2, a * math.sqrt(3) / 2, 0),
            (a / 2, a * math.sqrt(3) / 6, a * math.sqrt(2 / 3))]


def _corner(s):
    return [(0, 0, 0), (s, 0, 0), (0, s, 0), (0, 0, s)]


class Tet4Quality(unittest.TestCase):
    def check_values(self, points, det, q):
        quality = mq.tet4_quality(np.array([points], dtype=float))
        self.assertAlmostEqual(quality["min_det"] / det, 1.0, delta=1e-12)
        self.assertAlmostEqual(quality["min_scaled_jacobian"] / q, 1.0, delta=1e-12)
        self.assertEqual(quality["n_inverted"], 0)
        mq.check_tet4_quality(quality)
        return quality

    def test_known_values_at_three_sizes(self):
        for s in (1e-3, 1.0, 1e3):
            with self.subTest(size=s):
                quality = self.check_values(_regular(s), s ** 3 / math.sqrt(2), 1.0)
                self.assertAlmostEqual(quality["min_edge_mm"] / s, 1.0, delta=1e-12)
                self.check_values(_corner(s), s ** 3, math.sqrt(2) / 2)

    def test_same_keys_as_tet10(self):
        tet10 = mq.tet10_quality(np.array([ELEMENTS["C3D10"]], dtype=float))
        self.assertEqual(set(mq.tet4_quality(np.array([_corner(1)], dtype=float))), set(tet10))

    def refused(self, *elements):
        quality = mq.tet4_quality(np.array(elements, dtype=float))
        with self.assertRaises(PipelineError):
            mq.check_tet4_quality(quality)
        return quality

    def test_inverted_is_refused(self):
        p = _corner(1)
        quality = self.refused([p[0], p[2], p[1], p[3]])
        self.assertLess(quality["min_det"], 0)
        self.assertEqual(quality["n_inverted"], 1)

    def test_flat_is_refused(self):
        quality = self.refused([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)])
        self.assertEqual(quality["min_det"], 0.0)

    def test_sliver_with_positive_det_is_refused_by_the_shape_limit(self):
        quality = self.refused([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 1e-3)])
        self.assertGreater(quality["min_det"], 0)
        self.assertLess(quality["min_scaled_jacobian"], mq.MIN_TET4_SHAPE)

    def test_collapsed_to_points_gives_minus_one(self):
        a, b = (0, 0, 0), (1, 0, 0)
        for points in ([a, a, a, a], [a, a, b, b]):
            with self.subTest(points=points):
                self.assertEqual(self.refused(points)["min_scaled_jacobian"], -1.0)

    def test_one_bad_element_among_good_ones_is_refused(self):
        sliver = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 1e-3)]
        self.assertEqual(self.refused(_corner(1), sliver, _regular(1))["n_elements"], 3)

    def test_bad_input_is_refused(self):
        for bad in (np.zeros((1, 10, 3)), np.zeros((0, 4, 3)), np.full((1, 4, 3), np.nan)):
            with self.assertRaises(PipelineError):
                mq.tet4_quality(bad)


if __name__ == "__main__":
    unittest.main()
