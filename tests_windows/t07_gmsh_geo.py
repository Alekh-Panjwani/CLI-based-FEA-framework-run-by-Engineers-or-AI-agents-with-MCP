"""T07 - W-006 / W-007 (and the gmsh.merge(str(path)) sites): Gmsh reading the files the
pipeline writes, headless, in a folder whose name contains a space.

The pipeline's own writers (viewing.geo_writer.write_geometry_geo, write_mesh_geo and
tagging.interactive._write_tagging_geo) are called for real. Gmsh's Python API then loads
each generated .geo and the entity counts are asserted. Line endings are checked as
written (CRLF on Windows) and with both variants forced. The API call gmsh.merge(str(path))
(backslash paths on Windows) is checked on the generated mesh.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import IS_WINDOWS, ROOT, Recorder  # noqa: E402

import gmsh  # noqa: E402

from tagging.interactive import _write_tagging_geo  # noqa: E402
from viewing.geo_writer import write_geometry_geo, write_mesh_geo  # noqa: E402

rec = Recorder("t07_gmsh_geo", ["W-006", "W-007", "W-027"])

# ---- a real tracked STEP file, copied into a folder with a space in its name
tracked = subprocess.run(["git", "ls-files", "*.step", "*.stp"], cwd=ROOT, capture_output=True, text=True).stdout.split()
preferred = "projects/beam_cantilever/geometry/beam_400x20x20.step"
source = ROOT / (preferred if preferred in tracked else (tracked[0] if tracked else preferred))
if not source.is_file():
    rec.check("a tracked STEP file is available for the test", False, str(source))
    sys.exit(rec.finish())
work = Path(tempfile.mkdtemp(prefix="gm_")) / "Path With Space" / "geometry folder"
work.mkdir(parents=True)
step = work / source.name
shutil.copyfile(source, step)
rec.info("STEP used", str(source.relative_to(ROOT)) + " (" + str(step.stat().st_size) + " bytes) copied to " + str(work))


def load_geo(geo_path) -> dict:
    """Open a .geo with the Gmsh API and count what arrived. Never raises."""
    info = {"ok": False, "volumes": 0, "surfaces": 0, "nodes": 0, "elements3d": 0, "physical": [], "detail": ""}
    try:
        gmsh.initialize(argv=[], readConfigFiles=False)
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(str(geo_path))
        info["volumes"] = len(gmsh.model.getEntities(3))
        info["surfaces"] = len(gmsh.model.getEntities(2))
        info["nodes"] = len(gmsh.model.mesh.getNodes()[0])
        types, tags, _nodes = gmsh.model.mesh.getElements(3)
        info["elements3d"] = int(sum(len(t) for t in tags))
        info["physical"] = [gmsh.model.getPhysicalName(d, t) for d, t in gmsh.model.getPhysicalGroups()]
        info["ok"] = info["volumes"] > 0 or info["nodes"] > 0
    except Exception as exc:  # noqa: BLE001
        info["detail"] = repr(exc)[:200]
    finally:
        try:
            gmsh.finalize()
        except Exception:  # noqa: BLE001
            pass
    return info


def merge_line(geo_path: Path):
    m = re.search(r'^Merge "(.*)";\s*$', Path(geo_path).read_bytes().decode("utf-8"), re.M)
    return m.group(1) if m else None


def is_crlf_only(data: bytes) -> bool:
    return b"\r\n" in data and data.count(b"\n") == data.count(b"\r\n")


# ---- CONTROLS: the helpers must be able to fail
bad_geo = work / "bad_merge.geo"
bad_geo.write_text('SetFactory("OpenCASCADE");\nMerge "' + (work / "no_such_file.step").as_posix() + '";\n', encoding="utf-8")
rec.control("loader reports NOT ok for a .geo whose Merge file does not exist", load_geo(bad_geo)["ok"] is False)
empty_geo = work / "empty.geo"
empty_geo.write_text("// nothing\n", encoding="utf-8")
rec.control("loader reports NOT ok for an empty .geo", load_geo(empty_geo)["ok"] is False)
rec.control("is_crlf_only() is False for LF-only bytes", is_crlf_only(b"a\nb\n") is False)
rec.control("is_crlf_only() is True for CRLF bytes", is_crlf_only(b"a\r\nb\r\n") is True)
rec.control("is_crlf_only() is False for mixed endings", is_crlf_only(b"a\r\nb\n") is False)

# ---- 1. geometry .geo written by the pipeline
geom_geo = write_geometry_geo(step, work / "_view_geometry.geo")
data = geom_geo.read_bytes()
ml = merge_line(geom_geo)
rec.check("write_geometry_geo: a Merge line is present and names the STEP file", bool(ml) and ml.endswith(step.name), ml)
rec.check("write_geometry_geo: the Merge path uses forward slashes only", bool(ml) and "\\" not in ml, ml)
rec.windows_guard("write_geometry_geo: on Windows the Merge path starts with a drive letter and a slash", lambda: (bool(re.match(r"^[A-Za-z]:/", ml or "")), ml))
r = load_geo(geom_geo)
rec.check("Gmsh loads the geometry .geo as written (volume and six faces)", r["volumes"] >= 1 and r["surfaces"] >= 6, r)

# ---- 2. line endings (W-007)
rec.windows_guard("W-007: the .geo files are written with CRLF on Windows (no bare LF)", lambda: (is_crlf_only(data), "crlf=" + str(b"\r\n" in data) + " lf=" + str(data.count(b"\n"))))
rec.info("line endings as written on this OS", "CRLF only=" + str(is_crlf_only(data)) + ", contains CRLF=" + str(b"\r\n" in data))
lf_bytes = data.replace(b"\r\n", b"\n")
crlf_bytes = lf_bytes.replace(b"\n", b"\r\n")
(work / "variant_lf.geo").write_bytes(lf_bytes)
(work / "variant_crlf.geo").write_bytes(crlf_bytes)
r_lf, r_crlf = load_geo(work / "variant_lf.geo"), load_geo(work / "variant_crlf.geo")
rec.check("Gmsh loads the LF-only variant of the geometry .geo", r_lf["volumes"] >= 1 and r_lf["surfaces"] >= 6, r_lf)
rec.check("Gmsh loads the CRLF variant of the geometry .geo", r_crlf["volumes"] >= 1 and r_crlf["surfaces"] >= 6, r_crlf)
rec.check("LF and CRLF variants give identical entity counts", (r_lf["volumes"], r_lf["surfaces"]) == (r_crlf["volumes"], r_crlf["surfaces"]))

# ---- 3. tagging .geo (round trip syntax: a physical group declaration appended back)
tag_geo = _write_tagging_geo(step, work / "_tagging.geo", existing=['Physical Surface("FIXED_FACE") = {1};'])
ml_t = merge_line(tag_geo)
rec.check("_write_tagging_geo: forward-slash Merge line naming the STEP file", bool(ml_t) and ml_t.endswith(step.name) and "\\" not in ml_t, ml_t)
r_t = load_geo(tag_geo)
rec.check("Gmsh loads the tagging .geo and the appended physical group FIXED_FACE exists", r_t["volumes"] >= 1 and "FIXED_FACE" in r_t["physical"], r_t)

# ---- 4. a mesh generated by Gmsh, then the mesh .geo
msh = work / "beam.msh"
try:
    gmsh.initialize(argv=[], readConfigFiles=False)
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.open(str(geom_geo))
    gmsh.option.setNumber("Mesh.MeshSizeMax", 10.0)
    gmsh.model.mesh.generate(3)
    gmsh.write(str(msh))
    made = True
except Exception as exc:  # noqa: BLE001
    made = False
    rec.check("Gmsh generated a mesh from the geometry .geo", False, repr(exc)[:200])
finally:
    try:
        gmsh.finalize()
    except Exception:  # noqa: BLE001
        pass
if made:
    rec.check("Gmsh wrote the mesh file into the folder with a space", msh.is_file() and msh.stat().st_size > 1000, str(msh.stat().st_size if msh.is_file() else "missing"))
    mesh_geo = write_mesh_geo(msh, work / "_view_mesh.geo")
    ml_m = merge_line(mesh_geo)
    rec.check("write_mesh_geo: forward-slash Merge line naming the mesh file", bool(ml_m) and ml_m.endswith("beam.msh") and "\\" not in ml_m, ml_m)
    r_m = load_geo(mesh_geo)
    rec.check("Gmsh loads the mesh .geo: nodes and 3D elements arrive", r_m["nodes"] > 0 and r_m["elements3d"] > 0, r_m)

    # ---- 5. the API call used by the pipeline: gmsh.merge(str(path)) (backslashes on Windows)
    try:
        gmsh.initialize(argv=[], readConfigFiles=False)
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.merge(str(msh))
        n_nodes = len(gmsh.model.mesh.getNodes()[0])
    except Exception as exc:  # noqa: BLE001
        n_nodes = -1
        rec.info("gmsh.merge raised", repr(exc)[:200])
    finally:
        try:
            gmsh.finalize()
        except Exception:  # noqa: BLE001
            pass
    rec.check("gmsh.merge(str(path)) loads the mesh from a folder with a space (W-027 sites)", n_nodes > 0, "nodes=" + str(n_nodes) + " path=" + str(msh))

    # ---- 6. recorded only: would a raw backslash path in a .geo script have worked?
    raw_geo = work / "raw_backslash.geo"
    raw_geo.write_text('Merge "' + str(msh) + '";\n', encoding="utf-8")
    r_raw = load_geo(raw_geo)
    rec.info("a .geo using the raw str(path) (backslashes on Windows) loads", str(r_raw["nodes"] > 0) + " (nodes=" + str(r_raw["nodes"]) + "); recorded only, to show whether as_posix() is needed")

shutil.rmtree(work.parent.parent, ignore_errors=True)
sys.exit(rec.finish())
