"""
The Gmsh mesh viewer's display options (viewing/geo_writer.mesh_display_options),
resolved for a real tet mesh and a real hex (HEX20) mesh, through BOTH display
paths: the in-process options and the .geo script the native application reads.

Run with:
    python -m unittest tests.test_mesh_display_options -v
"""

import tempfile
import unittest
from pathlib import Path

import gmsh

from viewing import geo_writer, gmsh_viewer

NEON_GREEN = (0, 255, 132)


def _build_mesh(path: Path, hexahedra: bool) -> None:
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("display_test")
        gmsh.model.occ.addBox(0, 0, 0, 10, 2, 2)
        gmsh.model.occ.synchronize()
        if hexahedra:
            for _dim, curve in gmsh.model.getEntities(1):
                gmsh.model.mesh.setTransfiniteCurve(curve, 5 if curve in (1, 3, 5, 7) else 3)
            for _dim, surface in gmsh.model.getEntities(2):
                gmsh.model.mesh.setTransfiniteSurface(surface)
                gmsh.model.mesh.setRecombine(2, surface)
            gmsh.model.mesh.setTransfiniteVolume(1)
            gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 1)
        else:
            gmsh.option.setNumber("Mesh.MeshSizeMax", 2.0)
        gmsh.model.mesh.generate(3)
        gmsh.model.mesh.setOrder(2)
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


def _resolved_options(geo_path: Path) -> dict:
    """What a Gmsh session reads out of the .geo script."""
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(str(geo_path))
        out = {name: gmsh.option.getNumber(name)
               for name in ("Mesh.SurfaceFaces", "Mesh.SurfaceEdges", "Mesh.VolumeEdges",
                            "Mesh.VolumeFaces", "Mesh.LineWidth")}
        out["lines"] = gmsh.option.getColor("Mesh.Color.Lines")[:3]
        out["one"] = gmsh.option.getColor("Mesh.Color.One")[:3]
        out["two"] = gmsh.option.getColor("Mesh.Color.Two")[:3]
        return out
    finally:
        gmsh.finalize()


class MeshDisplayOptionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.meshes = {}
        for kind in ("tet", "hex"):
            cls.meshes[kind] = root / f"{kind}.msh"
            _build_mesh(cls.meshes[kind], kind == "hex")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _detect(self, kind: str) -> bool:
        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.merge(str(self.meshes[kind]))
            return gmsh_viewer._has_hex_elements(gmsh)
        finally:
            gmsh.finalize()

    def test_element_type_is_detected(self):
        self.assertFalse(self._detect("tet"))
        self.assertTrue(self._detect("hex"))

    def test_options_dictionary_depends_on_element_type_only_in_volume_edges(self):
        tet, tet_colours = geo_writer.mesh_display_options(False)
        hexa, hex_colours = geo_writer.mesh_display_options(True)
        self.assertEqual(tet["Mesh.VolumeEdges"], 0)
        self.assertEqual(hexa["Mesh.VolumeEdges"], 1)
        self.assertEqual({k: v for k, v in tet.items() if k != "Mesh.VolumeEdges"},
                         {k: v for k, v in hexa.items() if k != "Mesh.VolumeEdges"})
        self.assertEqual(tet_colours, hex_colours)

    def test_in_process_path_resolves_for_tet_and_hex(self):
        for kind, volume_edges in (("tet", 0), ("hex", 1)):
            with self.subTest(kind=kind):
                gmsh.initialize()
                try:
                    gmsh.option.setNumber("General.Terminal", 0)
                    gmsh.merge(str(self.meshes[kind]))
                    geo_writer.apply_mesh_display_options(gmsh, gmsh_viewer._has_hex_elements(gmsh))
                    self.assertEqual(gmsh.option.getNumber("Mesh.VolumeEdges"), volume_edges)
                    self.assertEqual(gmsh.option.getNumber("Mesh.SurfaceEdges"), 1)
                    self.assertEqual(gmsh.option.getNumber("Mesh.VolumeFaces"), 1)
                    self.assertEqual(gmsh.option.getNumber("Mesh.LineWidth"), geo_writer.MESH_LINE_WIDTH)
                    self.assertEqual(gmsh.option.getColor("Mesh.Color.Lines")[:3],
                                     geo_writer.MESH_EDGE_COLOUR)
                    self.assertEqual(gmsh.option.getColor("Mesh.Color.One")[:3],
                                     geo_writer.MESH_FACE_PALETTE[0])
                finally:
                    gmsh.finalize()

    def test_native_geo_path_resolves_for_tet_and_hex(self):
        for kind, volume_edges in (("tet", 0), ("hex", 1)):
            with self.subTest(kind=kind):
                geo = Path(self.tmp.name) / f"{kind}.geo"
                geo_writer.write_mesh_geo(self.meshes[kind], geo, show_volume_edges=self._detect(kind))
                got = _resolved_options(geo)
                self.assertEqual(got["Mesh.VolumeEdges"], volume_edges)
                self.assertEqual(got["Mesh.SurfaceEdges"], 1)
                self.assertEqual(got["Mesh.SurfaceFaces"], 1)
                self.assertEqual(got["Mesh.VolumeFaces"], 1)
                self.assertEqual(got["Mesh.LineWidth"], geo_writer.MESH_LINE_WIDTH)
                self.assertEqual(got["lines"], geo_writer.MESH_EDGE_COLOUR)
                self.assertEqual(got["one"], geo_writer.MESH_FACE_PALETTE[0])
                self.assertEqual(got["two"], geo_writer.MESH_FACE_PALETTE[1])

    def test_neon_green_is_gone_and_edges_are_darker_than_every_face(self):
        _numbers, colours = geo_writer.mesh_display_options(False)
        self.assertNotIn(NEON_GREEN, geo_writer.MESH_FACE_PALETTE)
        edge = sum(geo_writer.MESH_EDGE_COLOUR)
        for colour in geo_writer.MESH_FACE_PALETTE:
            self.assertLess(max(colour), 220, "face colours must stay mid-tone")
            self.assertGreater(sum(colour), edge + 150, "edges must be much darker than faces")
        self.assertGreater(geo_writer.MESH_LINE_WIDTH, 1.0)


if __name__ == "__main__":
    unittest.main()
