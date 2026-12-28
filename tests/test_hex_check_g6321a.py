"""G6.3.2.a: `fea hex-check <project | STEP file> [--json]`, the sweepability report.

Every case of the leaf's case table: R1 (beam_400x20x20.step), R2 (le10_plate.step), R3 (a project
made from R1 by `fea new --step`), T1 to T5, F1 to F6, M1 and M2 (walls joined along the direction:
a rounded rectangle and a cylinder split lengthwise) (parts built here with gmsh OCC and written
as STEP into the test's own temporary folder; gmsh.write of a .step file is no mesh), and the
must-fails (a missing path, a file that is not STEP, a text file named .step that Gmsh cannot read,
a project with no STEP file and one with two, project words that name folders of the pipeline:
each ONE line, never a traceback). The project word is resolved as `fea mesh` resolves it
(cli.resolve_project, in the workspace's projects folder), never in the child's working folder.
The fixture preconditions (volumes, faces, imprinted faces, nothing outside the solids) are asserted
on the STEP files as gmsh reads them back, before any report is asked.

NOTHING IS MESHED OR SOLVED: the reports use Gmsh's geometry calls only.

Run with:
    python -m unittest tests.test_hex_check_g6321a -v
"""

import hashlib
import io
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import gmsh

from core import hex_check_json
from tools import hex_check

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures" / "step"
R1 = FIXTURES / "beam_400x20x20.step"
R2 = FIXTURES / "le10_plate.step"
LIMIT = 120.0       # PROVISIONAL (no measured basis; generous on purpose): seconds a child process may take
TOL = 1e-3          # mm, for the end positions read back (print rounding only: ends lie 5 mm apart or more)

_STATE = {}


def _prism(occ):
    """T4: the triangle (0,0,0), (40,0,0), (0,30,0) extruded by (0,0,100); returns the volume tag."""
    points = [occ.addPoint(*xyz) for xyz in ((0, 0, 0), (40, 0, 0), (0, 30, 0))]
    lines = [occ.addLine(points[i], points[(i + 1) % 3]) for i in range(3)]
    surface = occ.addPlaneSurface([occ.addCurveLoop(lines)])
    return [tag for dim, tag in occ.extrude([(2, surface)], 0, 0, 100) if dim == 3][0]


def _build(name, occ):
    if name == "T1":
        occ.addBox(0, 0, 0, 100, 100, 5)
    elif name == "T2":
        occ.addBox(0, 0, 0, 20, 20, 20)
    elif name == "T3":
        occ.cut([(3, occ.addBox(0, 0, 0, 100, 50, 10))], [(3, occ.addCylinder(50, 25, 0, 0, 0, 10, 10))])
    elif name == "T4":
        _prism(occ)
    elif name == "T5":
        occ.addBox(0, 0, 0, 20, 400, 20)
    elif name == "F1":
        occ.addCone(0, 0, 0, 0, 0, 20, 20, 10)
    elif name == "F2":
        occ.fuse([(3, occ.addCylinder(0, 0, 0, 0, 0, 15, 10))], [(3, occ.addCylinder(0, 0, 15, 0, 0, 15, 5))])
    elif name == "F3":
        occ.addBox(0, 0, 0, 20, 20, 20)
        occ.addBox(40, 0, 0, 20, 20, 20)
    elif name == "F4":
        volume = _prism(occ)
        line = occ.addLine(occ.addPoint(0, 0, 10), occ.addPoint(40, 0, 90))
        occ.fragment([(3, volume)], [(1, line)])
    elif name == "F5":
        volume = _prism(occ)
        points = [occ.addPoint(*xyz) for xyz in ((10, 0, 40), (20, 0, 40), (20, 0, 60), (10, 0, 60))]
        loop = occ.addCurveLoop([occ.addLine(points[i], points[(i + 1) % 4]) for i in range(4)])
        occ.fragment([(3, volume)], [(2, occ.addPlaneSurface([loop]))])
    elif name == "F6":
        volume = _prism(occ)
        line = occ.addLine(occ.addPoint(0, 0, 100), occ.addPoint(20, 15, 100))
        occ.fragment([(3, volume)], [(1, line)])
    elif name == "M1":
        occ.extrude([(2, occ.addRectangle(0, 0, 0, 40, 20, roundedRadius=5))], 0, 0, 100)
    elif name == "M2":
        volume = occ.addCylinder(0, 0, 0, 0, 0, 100, 10)
        line = occ.addLine(occ.addPoint(-10, 0, 0), occ.addPoint(-10, 0, 100))
        occ.fragment([(3, volume)], [(1, line)])
    else:
        raise AssertionError(name)
    occ.synchronize()


PARTS = ("T1", "T2", "T3", "T4", "T5", "F1", "F2", "F3", "F4", "F5", "F6", "M1", "M2")
VOLUMES = {name: 1 for name in PARTS} | {"F3": 2}
FACES = {"T1": 6, "T2": 6, "T3": 7, "T4": 5, "T5": 6, "F1": 3, "F2": 5, "F3": 12, "F4": 6, "F5": 6, "F6": 6,
         "M1": 10, "M2": 4}
IN_PLANE = {"F4": ("y", 0.0, 2), "F5": ("y", 0.0, 2), "F6": ("z", 100.0, 2)}


def _read_back(path: Path) -> dict:
    """What gmsh reads back from the STEP file: the fixture preconditions."""
    gmsh.model.add(path.stem + "_check")
    gmsh.model.occ.importShapes(str(path))
    gmsh.model.occ.synchronize()
    volumes = gmsh.model.getEntities(3)
    bounded = {abs(t) for _d, t in gmsh.model.getBoundary(volumes, combined=False, oriented=False)}
    surfaces = {t for _d, t in gmsh.model.getEntities(2)}
    curves = {t for _d, t in gmsh.model.getEntities(1)}
    edged = {abs(t) for _d, t in gmsh.model.getBoundary([(2, s) for s in surfaces], combined=False,
                                                        oriented=False)}
    planes = {}
    kinds = dict(Counter(gmsh.model.getType(2, surface) for surface in surfaces))
    for axis, index in (("x", 0), ("y", 1), ("z", 2)):
        for surface in surfaces:
            box = gmsh.model.getBoundingBox(2, surface)
            if abs(box[index] - box[index + 3]) < 1e-4:
                planes.setdefault((axis, round(box[index], 3) + 0.0), []).append(surface)
    gmsh.model.remove()
    return {"volumes": len(volumes), "faces": len(surfaces), "outside_surfaces": sorted(surfaces - bounded),
            "outside_curves": sorted(curves - edged), "planes": planes, "kinds": kinds}


def setUpModule():
    holder = tempfile.TemporaryDirectory()
    _STATE["holder"] = holder
    folder = Path(holder.name)
    paths = {}
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        for name in PARTS:
            gmsh.model.add(name)
            _build(name, gmsh.model.occ)
            paths[name] = folder / f"{name}.step"
            gmsh.write(str(paths[name]))
            gmsh.model.remove()
        _STATE["fixtures"] = {name: _read_back(path) for name, path in paths.items()}
    finally:
        gmsh.finalize()
    _STATE["paths"] = paths
    _STATE["reports"] = {}


def tearDownModule():
    _STATE["holder"].cleanup()


def report(name: str) -> dict:
    """The report of a case, made once (in process: the module's own functions, read-only)."""
    if name not in _STATE["reports"]:
        path = {"R1": R1, "R2": R2}.get(name) or _STATE["paths"][name]
        _STATE["reports"][name] = hex_check.make_report(path)
    return _STATE["reports"][name]


def by_axis(rep: dict) -> dict:
    return {d["axis_name"]: d for d in rep["directions"]}


def sha_tree(folder: Path) -> dict:
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


def fea(args, workspace: Path):
    env = dict(os.environ, FEA_NO_GUI="1", FEA_WORKSPACE=str(workspace))
    return subprocess.run([sys.executable, str(ROOT / "cli.py"), *args], cwd=str(ROOT), env=env,
                          capture_output=True, text=True, timeout=LIMIT, stdin=subprocess.DEVNULL)


class FixturePreconditions(unittest.TestCase):
    def test_p6(self):
        """P6: volumes, faces, imprinted faces and nothing outside the solids, as gmsh reads back."""
        for name in PARTS:
            with self.subTest(name):
                got = _STATE["fixtures"][name]
                self.assertEqual(got["volumes"], VOLUMES[name])
                self.assertEqual(got["faces"], FACES[name])
                self.assertEqual(got["outside_surfaces"], [])
                self.assertEqual(got["outside_curves"], [])
                if name in IN_PLANE:
                    axis, position, count = IN_PLANE[name]
                    self.assertEqual(len(got["planes"].get((axis, position), [])), count)


class Directions(unittest.TestCase):
    def assert_direction(self, rep, axis, low, high, verdict, counts=(1, 1), reason=None):
        d = by_axis(rep)[axis]
        self.assertEqual([e["side"] for e in d["ends"]], ["min", "max"])
        self.assertAlmostEqual(d["ends"][0]["position"], low, delta=TOL)
        self.assertAlmostEqual(d["ends"][1]["position"], high, delta=TOL)
        self.assertEqual(tuple(e["face_count"] for e in d["ends"]), counts)
        self.assertEqual(d["verdict"], verdict, d["reason_text"])
        if reason is not None:
            self.assertEqual(d["reason"], reason, d["reason_text"])
        if verdict != "block":
            self.assertTrue(d["reason_text"].strip() and "\n" not in d["reason_text"])

    def assert_only(self, rep, axes):
        self.assertEqual(sorted(by_axis(rep)), sorted(axes))

    def test_r1_beam(self):
        rep = report("R1")
        self.assert_only(rep, "xyz")
        self.assert_direction(rep, "x", 0, 400, "block")
        self.assert_direction(rep, "y", 0, 20, "swept", reason="length_rule")
        self.assert_direction(rep, "z", 0, 20, "swept", reason="length_rule")
        self.assertEqual((rep["today"]["status"], rep["today"]["axis_name"]), ("builds", "x"))
        self.assertEqual(rep["part"]["verdict"], "block")

    def test_r2_le10(self):
        rep = report("R2")
        self.assert_only(rep, "z")
        self.assert_direction(rep, "z", -300, 300, "swept")
        self.assertEqual(rep["part"]["verdict"], "swept")

    def test_t1_plate_and_t2_cube(self):
        for name, sizes in (("T1", (100, 100, 5)), ("T2", (20, 20, 20))):
            with self.subTest(name):
                rep = report(name)
                self.assert_only(rep, "xyz")
                for axis, size in zip("xyz", sizes):
                    self.assert_direction(rep, axis, 0, size, "swept")
                self.assertEqual(rep["part"]["verdict"], "swept")

    def test_t3_holed_plate(self):
        rep = report("T3")
        self.assert_only(rep, "xyz")
        self.assert_direction(rep, "z", 0, 10, "swept")
        self.assert_direction(rep, "x", 0, 100, "not_hexable", reason="wall_not_parallel")
        self.assert_direction(rep, "y", 0, 50, "not_hexable", reason="wall_not_parallel")
        self.assertEqual(rep["part"]["verdict"], "swept")

    def test_t4_prism(self):
        rep = report("T4")
        self.assert_only(rep, "z")
        self.assert_direction(rep, "z", 0, 100, "swept", reason="end_not_rectangular")
        self.assertEqual(rep["part"]["verdict"], "swept")

    def test_t5_long_box_in_y(self):
        rep = report("T5")
        self.assert_only(rep, "xyz")
        self.assert_direction(rep, "x", 0, 20, "swept", reason="length_rule")
        self.assert_direction(rep, "y", 0, 400, "block")
        self.assert_direction(rep, "z", 0, 20, "swept", reason="length_rule")
        today = rep["today"]["axis_name"]
        if today == "y":
            self.assertEqual(rep["part"]["verdict"], "block")
        else:
            self.assertEqual((rep["part"]["verdict"], rep["part"]["reason"]), ("swept", "length_rule"))
            self.assertIn(f"along {today}", rep["part"]["reason_text"])

    def test_f1_to_f6_not_hexable(self):
        expected = {"F1": ((0, 20), "taper"), "F2": ((0, 30), "step_at_level"),
                    "F4": ((0, 100), "wall_not_spanning"), "F5": ((0, 100), "imprinted_patch"),
                    "F6": ((0, 100), "end_of_several_faces")}
        for name, ((low, high), reason) in expected.items():
            with self.subTest(name):
                rep = report(name)
                self.assert_only(rep, "z")
                counts = (1, 2) if name == "F6" else (1, 1)
                self.assert_direction(rep, "z", low, high, "not_hexable", counts=counts, reason=reason)
                self.assertEqual(rep["part"]["verdict"], "not_hexable")
                self.assertTrue(rep["part"]["reason_text"].strip())
        self.assertIn("2 faces", report("F6")["directions"][0]["reason_text"])

    def test_m1_rounded_rectangle_walls_join_along_z(self):
        """C-1 (a): each tangent fillet meets a flat wall along a line parallel to z: two walls,
        each spanning end to end, no split; the end is no rectangle."""
        self.assertEqual(_STATE["fixtures"]["M1"]["kinds"], {"Plane": 6, "Cylinder": 4})
        rep = report("M1")
        self.assert_only(rep, "xyz")
        self.assert_direction(rep, "z", 0, 100, "swept", reason="end_not_rectangular")
        self.assertEqual((rep["today"]["status"], rep["today"]["axis_name"]), ("builds", "z"))
        self.assertEqual(rep["part"]["verdict"], "swept")

    def test_m2_cylinder_split_lengthwise(self):
        """C-1 (b): a cylinder whose lateral face is split in two along z (as CAD exports write it)."""
        self.assertEqual(_STATE["fixtures"]["M2"]["kinds"], {"Cylinder": 2, "Plane": 2})
        rep = report("M2")
        self.assert_only(rep, "z")
        self.assert_direction(rep, "z", 0, 100, "swept", reason="end_not_rectangular")
        self.assertEqual((rep["today"]["status"], rep["today"]["axis_name"]), ("builds", "z"))
        self.assertEqual(rep["part"]["verdict"], "swept")

    def test_f3_two_solids(self):
        rep = report("F3")
        self.assertEqual((rep["solids"], rep["directions"]), (2, []))
        self.assertEqual((rep["part"]["verdict"], rep["part"]["reason"]), ("not_hexable", "several_solids"))
        self.assertIn("2 solids", rep["part"]["reason_text"])
        self.assertEqual(rep["today"]["status"], "refuses")
        self.assertFalse(rep["tet"]["available"])
        self.assertIn("refused", rep["tet"]["line"])
        self.assertIn("2 solids", rep["tet"]["line"])

    def test_p3_reasons_differ(self):
        reasons = [report(name)["part"]["reason"] for name in ("F1", "F2", "F3", "F5", "F6")]
        self.assertEqual(len(set(reasons)), 5, reasons)

    def test_p4_tet_line(self):
        for name in ("R1", "R2", "T1", "T2", "T3", "T4", "T5", "F1", "F2", "F4", "F5", "F6"):
            with self.subTest(name):
                self.assertEqual(report(name)["tet"], {"available": True, "line": hex_check.TET_AVAILABLE})

    def test_human_lines(self):
        rep = report("R1")
        lines = hex_check.report_lines(rep)
        self.assertEqual(len(lines), 3 + 3)
        self.assertIn("Today's `fea mesh --hex` builds along x", lines[3])
        self.assertTrue(lines[4].startswith("Part beam_400x20x20.step: block"))
        self.assertEqual(lines[5], "A tet mesh stays available for this part.")

    def test_body_schema(self):
        rep = report("R1")
        body = hex_check_json.build_body("ok", 0, "", report=rep)
        self.assertEqual(list(body), list(hex_check_json.KEYS))
        self.assertTrue(body["read_only"])
        json.loads(hex_check_json.dumps(body))
        with self.assertRaises(ValueError):
            hex_check_json.build_body("ok", 1, "", report=rep)
        with self.assertRaises(ValueError):
            hex_check_json.build_body("error", 1, "x", report=rep)
        self.assertEqual(hex_check_json.EXIT_CODES, {"ok": 0, "error": 1, "usage_error": 2})

    def test_gmsh_cannot_import(self):
        """(a) A file that begins as STEP but that Gmsh cannot import: one PipelineError, no other
        exception (OpenCASCADE may print its own parse line here; the door test covers the text file)."""
        from core.logging_setup import PipelineError
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "broken.step"
            path.write_text("ISO-10303-21;\nthis is no exchange structure\n", encoding="utf-8")
            with self.assertRaises(PipelineError) as caught:
                hex_check.make_report(path)
        self.assertTrue(str(caught.exception).startswith("Gmsh cannot read broken.step as a STEP file: "),
                        str(caught.exception))
        self.assertEqual(hex_check.one_line("a\n\n  b \n"), "a b")

    def test_any_failure_on_real_geometry_is_one_line(self):
        """C-4: a failure nobody foresaw while the geometry is read ends both doors with exit 1 and
        ONE line, never a traceback (here make_report, then report_lines, raise on purpose)."""
        line = ("fea hex-check: the report on beam_400x20x20.step could not be made: "
                "RuntimeError: OCC failed here")
        # The door runs as a fresh child with no log handler; an earlier test in this interpreter
        # (the MCP server's FastMCP) may have put an INFO handler on stderr, so it is set aside here.
        fresh = mock.patch.object(logging.getLogger(), "handlers", [])
        for target, fault in (("make_report", RuntimeError("OCC failed\n here")),
                              ("report_lines", ValueError("no\nline"))):
            with self.subTest(target), mock.patch.object(hex_check, target, side_effect=fault), fresh:
                out, err = io.StringIO(), io.StringIO()
                with redirect_stdout(out), redirect_stderr(err):
                    code = hex_check.main([str(R1)])
                self.assertEqual((code, out.getvalue()), (1, ""))
                self.assertEqual(len(err.getvalue().splitlines()), 1, err.getvalue())
                self.assertNotIn("Traceback", err.getvalue())
                if target == "make_report":
                    self.assertEqual(err.getvalue().strip(), line)
                    with redirect_stderr(io.StringIO()):
                        body = hex_check.json_body([str(R1)])
                    self.assertEqual((body["status"], body["exit_code"]), ("error", 1))
                    self.assertEqual("fea hex-check: " + body["message"], line)
                else:
                    self.assertEqual(err.getvalue().strip(),
                                     "fea hex-check: the report could not be made: ValueError: no line")


class TheDoor(unittest.TestCase):
    """The command through cli.py as a child process, in a workspace of the test's own."""

    @classmethod
    def setUpClass(cls):
        cls.holder = tempfile.TemporaryDirectory()
        cls.ws = Path(cls.holder.name) / "ws"
        (cls.ws / "projects").mkdir(parents=True)
        made = fea(["new", "r3_beam", "--step", str(R1)], cls.ws)
        assert made.returncode == 0, made.stdout + made.stderr
        none = cls.ws / "projects" / "no_step"
        (none / "geometry").mkdir(parents=True)
        (none / "project_config.py").write_text("PROJECT_NAME = 'no_step'\n", encoding="utf-8")
        two = cls.ws / "projects" / "two_step"
        (two / "geometry").mkdir(parents=True)
        (two / "project_config.py").write_text("PROJECT_NAME = 'two_step'\n", encoding="utf-8")
        shutil.copyfile(R1, two / "geometry" / "a.step")
        shutil.copyfile(R1, two / "geometry" / "b.step")
        (Path(cls.holder.name) / "notes.txt").write_text("not a STEP file\n", encoding="utf-8")
        (Path(cls.holder.name) / "x.step").write_text("a text file, not STEP\n", encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls.holder.cleanup()

    def json_of(self, args):
        done = fea(["hex-check", *args, "--json"], self.ws)
        body = json.loads(done.stdout)
        self.assertEqual(done.stdout.count("\n"), done.stdout.rstrip("\n").count("\n") + 1)
        self.assertEqual(body["exit_code"], done.returncode)
        self.assertEqual(list(body), list(hex_check_json.KEYS))
        return body

    def test_r3_project_read_only(self):
        """R3: the project gives the directions, ends and verdicts of R1; nothing changes (P5)."""
        watched = [self.ws, FIXTURES] + [_STATE["paths"][name].parent for name in ("T1",)]
        before = [sha_tree(folder) for folder in watched]
        body = self.json_of(["r3_beam"])
        after = [sha_tree(folder) for folder in watched]
        self.assertEqual(before, after)
        self.assertEqual((body["status"], body["project"]), ("ok", "r3_beam"))
        self.assertEqual([(d["axis_name"], d["verdict"], [e["position"] for e in d["ends"]])
                          for d in body["directions"]],
                         [(d["axis_name"], d["verdict"], [e["position"] for e in d["ends"]])
                          for d in report("R1")["directions"]])
        self.assertEqual(body["part"], report("R1")["part"])

    def test_r1_human_and_f3_json(self):
        done = fea(["hex-check", str(R1)], self.ws)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("Part beam_400x20x20.step: block", done.stdout)
        self.assertIn("A tet mesh stays available for this part.", done.stdout)
        body = self.json_of([str(_STATE["paths"]["F3"])])
        self.assertEqual((body["status"], body["solids"], body["part"]["reason"]), ("ok", 2, "several_solids"))
        self.assertFalse(body["tet"]["available"])

    def test_must_fail(self):
        """C3: each refusal exits 1 with ONE line (no traceback) and writes nothing; usage exits 2."""
        cases = {"missing": [str(Path(self.holder.name) / "nothing.step")],
                 "not_step": [str(Path(self.holder.name) / "notes.txt")],
                 "unreadable": [str(Path(self.holder.name) / "x.step")],
                 "no_step": ["no_step"], "two_step": ["two_step"], "unknown": ["no_such_project"],
                 "pipeline_tools": ["tools"], "pipeline_core": ["core"]}
        for name, args in cases.items():
            with self.subTest(name):
                before = sha_tree(Path(self.holder.name))
                done = fea(["hex-check", *args], self.ws)
                self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
                self.assertEqual(done.stdout, "")
                self.assertEqual(len(done.stderr.splitlines()), 1, done.stderr)
                self.assertTrue(done.stderr.startswith("fea hex-check: "), done.stderr)
                self.assertNotIn("Traceback", done.stderr)
                body, stderr = self.json_and_stderr(args)
                self.assertEqual((body["status"], body["exit_code"]), ("error", 1))
                self.assertNotIn("\n", body["message"])
                self.assertEqual(len(stderr.splitlines()), 1, stderr)
                self.assertEqual(stderr, done.stderr)
                self.assertEqual(sha_tree(Path(self.holder.name)), before)
        self.assertIn("Multiple STEP files", self.json_of(["two_step"])["message"])
        self.assertIn("No STEP file", self.json_of(["no_step"])["message"])
        self.assertTrue(self.json_of([str(Path(self.holder.name) / "x.step")])["message"].startswith(
            "x.step is not a STEP file: it does not begin with ISO-10303-21;"))
        usage = fea(["hex-check"], self.ws)
        self.assertEqual(usage.returncode, 2)
        body = self.json_of([])
        self.assertEqual((body["status"], body["exit_code"]), ("usage_error", 2))

    def test_project_word_as_fea_mesh_reads_it(self):
        """(b) The child starts in fea_pipeline/, yet a project word is resolved by cli.resolve_project
        in the workspace's projects folder, as `fea mesh` resolves it: `tools` and `core` (folders of
        the pipeline) are no projects there, and a unique prefix finds its project."""
        for word in ("tools", "core"):
            with self.subTest(word):
                message = self.json_of([word])["message"]
                self.assertTrue(message.startswith(f"No project named '{word}'. Available: "), message)
                self.assertIn("r3_beam", message)
                self.assertNotIn(str(ROOT), message)
        body = self.json_of(["r3"])
        self.assertEqual((body["status"], body["project"]), ("ok", "r3_beam"))
        self.assertEqual(Path(body["step_file"]).parent,
                         (self.ws / "projects" / "r3_beam" / "geometry").resolve())

    def json_and_stderr(self, args):
        done = fea(["hex-check", *args, "--json"], self.ws)
        body = json.loads(done.stdout)
        self.assertEqual(body["exit_code"], done.returncode)
        self.assertEqual(list(body), list(hex_check_json.KEYS))
        return body, done.stderr


if __name__ == "__main__":
    unittest.main()
