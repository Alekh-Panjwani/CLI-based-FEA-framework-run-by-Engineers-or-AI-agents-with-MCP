"""T08 - W-028 (and W-006 / W-007 with the OFFICIAL gmsh.exe): the pipeline's own STEP import
and the native Gmsh application, headless, in a folder whose name contains a space.

  * meshing.gmsh_import.import_step() is called for real on the tracked STEP file: the solid
    and its six faces arrive, and the bounding box has the size the file name promises (this
    also proves the millimetre setting is applied before the import);
  * a missing file and a file that is not STEP are refused;
  * a mesh is generated and written with gmsh.write(str(path)) into the folder with a space;
  * the OFFICIAL Gmsh application (OFFICIAL_GMSH_EXE on Windows) is run in batch mode on the
    .geo written by the pipeline (CRLF on Windows) and must mesh the part and write a .msh.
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

from core.logging_setup import PipelineError  # noqa: E402
from meshing.gmsh_import import import_step  # noqa: E402
from viewing.geo_writer import write_geometry_geo  # noqa: E402

rec = Recorder("t08_pipeline_gmsh", ["W-028", "W-006", "W-007"])

tracked = subprocess.run(["git", "ls-files", "*.step", "*.stp"], cwd=ROOT, capture_output=True, text=True).stdout.split()
preferred = "projects/beam_cantilever/geometry/beam_400x20x20.step"
source = ROOT / (preferred if preferred in tracked else (tracked[0] if tracked else preferred))
if not source.is_file():
    rec.check("a tracked STEP file is available for the test", False, str(source))
    sys.exit(rec.finish())
work = Path(tempfile.mkdtemp(prefix="gi_")) / "Path With Space" / "geometry folder"
work.mkdir(parents=True)
step = work / source.name
shutil.copyfile(source, step)
rec.info("STEP used", str(source.relative_to(ROOT)) + " copied to " + str(work))


def run_import(path) -> dict:
    """Call the pipeline's import_step; never raises; always finalizes Gmsh."""
    out = {"ok": False, "volumes": 0, "faces": 0, "bbox": None, "error": ""}
    g = None
    try:
        g = import_step(path)
        out["volumes"] = len(g.model.getEntities(3))
        out["faces"] = len(g.model.getEntities(2))
        out["bbox"] = tuple(g.model.getBoundingBox(-1, -1))
        out["ok"] = out["volumes"] >= 1
    except PipelineError as exc:
        out["error"] = "PipelineError: " + str(exc)[:200]
    except Exception as exc:  # noqa: BLE001
        out["error"] = repr(exc)[:200]
    finally:
        try:
            import gmsh
            if gmsh.isInitialized():
                gmsh.finalize()
        except Exception:  # noqa: BLE001
            pass
    return out


# ---- CONTROLS
not_step = work / "not_really.step"
not_step.write_text("this is not a STEP file\n", encoding="ascii")
rec.control("helper reports NOT ok for a text file named .step", run_import(not_step)["ok"] is False)
rec.control("helper reports NOT ok for a file that does not exist", run_import(work / "missing.step")["ok"] is False)

# ---- 1. the pipeline's STEP import
r = run_import(step)
rec.check("import_step: the solid and at least six faces arrive", r["ok"] and r["faces"] >= 6, r)
m = re.search(r"(\d+)x(\d+)x(\d+)", step.name)
if m and r["bbox"]:
    dims = sorted(round(r["bbox"][i + 3] - r["bbox"][i], 6) for i in range(3))
    want = sorted(float(x) for x in m.groups())
    rec.check("import_step: the bounding box has the size in the file name, in millimetres (units applied before the import)", all(abs(a - b) < 1e-6 for a, b in zip(dims, want)), "got %s want %s" % (dims, want))
else:
    rec.info("bounding-box check [skipped: no NxNxN in the file name]", step.name)
missing = run_import(work / "missing.step")
rec.check("import_step refuses a missing file with a PipelineError naming it", missing["error"].startswith("PipelineError") and "missing.step" in missing["error"], missing["error"])
bad = run_import(not_step)
rec.check("import_step refuses a file that is not STEP (error, not a crash)", (not bad["ok"]) and bad["error"] != "", bad["error"])

# ---- 2. mesh and write with str(path)
msh = work / "beam_from_import.msh"
try:
    g = import_step(step)
    g.option.setNumber("Mesh.MeshSizeMax", 10.0)
    g.model.mesh.generate(3)
    g.write(str(msh))
    rec.check("gmsh.write(str(path)) writes the mesh into the folder with a space", msh.is_file() and msh.stat().st_size > 1000, str(msh.stat().st_size if msh.is_file() else "missing"))
except Exception as exc:  # noqa: BLE001
    rec.check("gmsh.write(str(path)) writes the mesh into the folder with a space", False, repr(exc)[:300])
finally:
    try:
        import gmsh
        if gmsh.isInitialized():
            gmsh.finalize()
    except Exception:  # noqa: BLE001
        pass

# ---- 3. the OFFICIAL Gmsh application in batch mode on the pipeline's own .geo
app = os.environ.get("OFFICIAL_GMSH_EXE", "").strip()
src = "OFFICIAL_GMSH_EXE (workflow download)"
if not app and not IS_WINDOWS:
    app = shutil.which("gmsh") or ""
    src = "gmsh found on PATH (validation on a non-Windows machine)"
if app and Path(app).is_file():
    geo = write_geometry_geo(step, work / "_batch_geometry.geo")
    data = geo.read_bytes()
    rec.info("application", app + "  [" + src + "]")
    rec.info("the .geo given to the application has CRLF line endings", str(b"\r\n" in data))
    out_msh = work / "from_application.msh"
    try:
        p = subprocess.run([app, str(geo), "-3", "-clmax", "10", "-format", "msh4", "-o", str(out_msh), "-nopopup"], capture_output=True, text=True, timeout=300, cwd=str(work))
        text = out_msh.read_text(errors="replace") if out_msh.is_file() else ""
        rec.check("the application meshes the pipeline's .geo in batch mode: exit code 0 and a .msh with nodes and elements", p.returncode == 0 and "$Nodes" in text and "$Elements" in text, "rc=%s out=%r err=%r" % (p.returncode, p.stdout[-200:], p.stderr[-200:]))
        rec.check("the application read the STEP file through the Merge path (no 'Unable to open' / 'Error' line)", "unable to open" not in (p.stdout + p.stderr).lower() and "error" not in (p.stdout + p.stderr).lower(), (p.stdout + p.stderr)[-300:])
    except Exception as exc:  # noqa: BLE001
        rec.check("the application meshes the pipeline's .geo in batch mode", False, repr(exc)[:300])
    # negative control: the same call on a .geo whose Merge file does not exist must not look successful
    bad_geo = work / "_bad.geo"
    bad_geo.write_text('SetFactory("OpenCASCADE");\nMerge "' + (work / "nothing_here.step").as_posix() + '";\n', encoding="utf-8")
    bad_out = work / "bad_out.msh"
    pb = subprocess.run([app, str(bad_geo), "-3", "-o", str(bad_out), "-nopopup"], capture_output=True, text=True, timeout=300, cwd=str(work))
    bad_text = bad_out.read_text(errors="replace") if bad_out.is_file() else ""
    rec.control("the same batch call on a .geo with a missing Merge file does NOT produce a mesh with elements", "$Elements" not in bad_text or "unable to open" in (pb.stdout + pb.stderr).lower() or "error" in (pb.stdout + pb.stderr).lower(), "rc=%s out=%r" % (pb.returncode, (pb.stdout + pb.stderr)[-200:]))
else:
    rec.info("official Gmsh application in batch mode [skipped: none available]", "OFFICIAL_GMSH_EXE=" + repr(os.environ.get("OFFICIAL_GMSH_EXE")))

shutil.rmtree(work.parent.parent, ignore_errors=True)
sys.exit(rec.finish())
