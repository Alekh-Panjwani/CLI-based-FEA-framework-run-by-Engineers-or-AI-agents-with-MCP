"""T12 - the guided HEX mesher on Windows: W-028 (meshing/hex_mesher.py gmsh.write), W-027, W-029.

A copy of the tracked files is placed in a folder whose path contains a space (own venv, sees the CI packages). The
pipeline's own hex path is driven without the Gmsh window: the sweep classifier and detect_rectangle find the cap faces
and one curve of each cross-section direction (the same helpers the guided menu uses, minus the click-tagging step),
then tools.mesh_menu.build_run_hex_mesh builds the mesh with the owner's divisions (100 x 5 x 5). Then:
  * the build statistics and the written mesh_state.json must equal the owner's (fixtures/mac_reference/mesh_state.json);
  * the mesh must carry the physical groups; whether the .msh bytes equal the Mac's (raw, and after CRLF becomes LF)
    is RECORDED, not asserted (a different last digit on another platform would not make the mesh wrong);
  * the real launcher solves it with the real Windows CalculiX and the numbers must equal the Mac's to 1e-6 relative
    (the same-input comparison of T10, now through the pipeline's own hex mesher).
Every comparison helper is shown able to fail (CONTROL rows).
"""

import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import OUT_DIR, ROOT, Recorder  # noqa: E402

import _e2e  # noqa: E402

rec = Recorder("t12_hex_mesh", ["W-028", "W-027", "W-029"])

ccx, ccx_source = _e2e.ccx_executable()
if not ccx:
    rec.info("hex mesh run [skipped: no CalculiX available]", "REAL_CCX_EXE=%r (the download step failed or was skipped)" % os.environ.get("REAL_CCX_EXE"))
    sys.exit(rec.finish())
rec.info("executable", ccx + "  [" + ccx_source + "]")

REF = json.loads((_e2e.FIXTURE_DIR / "beam_cantilever_my_first_run.json").read_text(encoding="utf-8"))
STATE = json.loads((_e2e.FIXTURE_DIR / "mesh_state.json").read_text(encoding="utf-8"))


def same_stats(built: dict, state: dict) -> bool:
    """The numeric build statistics of the owner's hex mesh (not the tag table, which Gmsh returns as tuples)."""
    keys = ("nodes", "hex20_elements", "divisions_axial", "divisions_cross_a", "divisions_cross_b")
    return all(built.get(k) == state["stats"].get(k) for k in keys)


def lf(data: bytes) -> bytes:
    return data.replace(b"\r\n", b"\n")


# ------------------------------------------------------------------ CONTROLS
rec.control("same_stats rejects a build with 50 axial divisions", same_stats(dict(STATE["stats"], divisions_axial=50), STATE) is False)
rec.control("same_stats accepts the owner's statistics", same_stats(dict(STATE["stats"]), STATE) is True)
rec.control("rel_close rejects a value 0.1 percent away at a 1e-6 tolerance", _e2e.rel_close(REF["max_displacement_mm"] * 1.001, REF["max_displacement_mm"], 1e-6) is False)
rec.control("lf() leaves LF bytes alone and turns CRLF into LF", lf(b"a\nb\r\nc") == b"a\nb\nc")
_ctl = Path(tempfile.mkdtemp(prefix="t12c_"))
(_ctl / "empty.msh").write_text("$MeshFormat\n4.1 0 8\n$EndMeshFormat\n", encoding="utf-8")
rec.control("mesh_group_names finds nothing in a mesh file without physical names", _e2e.mesh_group_names(_ctl / "empty.msh") == set())
shutil.rmtree(_ctl, ignore_errors=True)

# ------------------------------------------------------------------ set-up
tmp = Path(tempfile.mkdtemp(prefix="hex_"))
elsewhere = tmp / "started elsewhere"
elsewhere.mkdir()
copy, problems = _e2e.make_copy(tmp)
rec.check("set-up: a copy in a folder with a space, with its own venv that sees the CI packages", not problems, "; ".join(problems))
if problems:
    shutil.rmtree(tmp, ignore_errors=True)
    sys.exit(rec.finish())
run_dir = copy / "projects" / _e2e.PROJECT / "runs" / _e2e.RUN
jobname = _e2e.PROJECT + "_" + _e2e.RUN

# ------------------------------------------------------------------ PART 1: the pipeline's own hex build
code = (
    "import json; from pathlib import Path; "
    "from tools.sweep_classifier import classify_sweepability; "
    "from meshing import gmsh_import, rectangular_cross_section as rcs; "
    "from tools import mesh_menu; "
    "step = Path('projects/beam_cantilever/geometry/beam_400x20x20.step'); "
    "v = classify_sweepability(str(step)); "
    "print('VERDICT=' + v.status); "
    "gmsh_import.import_step(step); "
    "rect = rcs.detect_rectangle(v.cap_faces[0]); "
    "gmsh_import.finalize_gmsh(); "
    "s = mesh_menu.build_run_hex_mesh(Path('projects/beam_cantilever'), 'my_first_run', 100, 5, 5, rect.side_a_tags[0], rect.side_b_tags[0]); "
    "print('STATS_JSON=' + json.dumps({k: s[k] for k in s if k != 'entity_tags'}))"
)
rc, out, err, secs = _e2e.run_python(copy, ["-c", code], _e2e.make_env(ccx))
stdout = _e2e.text(out)
m = re.search(r"STATS_JSON=(\{.*\})", stdout)
built = json.loads(m.group(1)) if m else None
rec.check("PART 1: the sweep classifier calls the beam SWEEPABLE", "VERDICT=SWEEPABLE" in stdout, "rc=%s out=%r err=%r" % (rc, stdout[-200:], _e2e.text(err)[-300:]))
rec.check("PART 1: build_run_hex_mesh (100 x 5 x 5) ran to the end and reported its statistics", rc == 0 and built is not None, "rc=%s stats=%s err=%r" % (rc, built, _e2e.text(err)[-400:]))
rec.check("PART 1: the statistics equal the owner's hex mesh (13296 nodes, 2500 hex20 elements, 100 x 5 x 5)", built is not None and same_stats(built, STATE), "built=%s owner=%s" % (built, STATE["stats"]))
mesh_path = run_dir / "mesh.msh"
rec.check("PART 1: mesh.msh was written and carries the physical groups FIXED_END, LOAD_FACE and BODY", mesh_path.is_file() and mesh_path.stat().st_size > 10000 and {"FIXED_END", "LOAD_FACE", "BODY"} <= _e2e.mesh_group_names(mesh_path), "size=%s groups=%s" % (mesh_path.stat().st_size if mesh_path.is_file() else "missing", sorted(_e2e.mesh_group_names(mesh_path))))


def state_ok():
    written = json.loads((run_dir / "mesh_state.json").read_text(encoding="utf-8"))
    return written.get("mesher_type") == "hex" and same_stats(written["stats"], STATE) and written.get("element_size") == STATE["element_size"], json.dumps(written)[:300]


rec.guard("PART 1: mesh_state.json was written with the hex mesher, 4 mm and the owner's statistics", state_ok)
if mesh_path.is_file():
    raw = mesh_path.read_bytes()
    mac = (_e2e.FIXTURE_DIR / "mesh.msh").read_bytes()
    rec.info("PART 1: the mesh bytes against the Mac's (recorded, not asserted)", "bytes=%d (Mac %d) ; identical raw=%s ; identical after CRLF to LF=%s ; CRLF=%d ; sha256=%s" % (len(raw), len(mac), raw == mac, lf(raw) == mac, raw.count(b"\r\n"), hashlib.sha256(raw).hexdigest()[:16]))

# ------------------------------------------------------------------ PART 2: the real solve of the Windows-built hex mesh
rc, out, err, secs = _e2e.launch(copy, ["run", _e2e.PROJECT, _e2e.RUN, "--no-vtu"], _e2e.make_env(ccx), elsewhere)
stdout, stderr = _e2e.text(out), _e2e.text(err)
rec.check("PART 2: the launcher run exits with code 0 and shows no failure text", rc == 0 and not _e2e.has_failure_text(stdout + stderr), "rc=%s stderr=%r stdout tail=%r" % (rc, stderr[-300:], stdout[-300:]))
res = _e2e.load_results(run_dir)
rec.check("PART 2: parsed results exist for every node of the hex mesh", res is not None and built is not None and res["nodes"] == built.get("nodes"), "%s built=%s" % (res, built))
if res:
    d_disp = abs(res["max_disp"] - REF["max_displacement_mm"]) / REF["max_displacement_mm"]
    d_mises = abs(res["max_mises"] - REF["max_von_mises_mpa"]) / REF["max_von_mises_mpa"]
    rec.info("PART 2: relative differences to the Mac", "max displacement %.3e (%.12g vs %.12g) ; max von Mises %.3e (%.10g vs %.10g)" % (d_disp, res["max_disp"], REF["max_displacement_mm"], d_mises, res["max_mises"], REF["max_von_mises_mpa"]))
    rec.check("PART 2: max displacement equals the Mac's to 1e-6 relative", d_disp <= 1e-6, "relative difference %.3e" % d_disp)
    rec.check("PART 2: max von Mises stress equals the Mac's to 1e-6 relative", d_mises <= 1e-6, "relative difference %.3e" % d_mises)
summary = _e2e.read_text_or_empty(run_dir / "results" / "summary.txt")
peak = _e2e.peak_clean_stress(summary)
rec.check("PART 2: the clean peak stress equals the Mac's 146.173 MPa to 0.001 MPa", peak is not None and abs(peak - REF["max_von_mises_clean_mpa"]) <= 0.001, "got %s" % peak)
eq = _e2e.read_text_or_empty(run_dir / "results" / "equilibrium.txt")
resid = _e2e.residual_vector(eq)
rec.check("PART 2: equilibrium is BALANCED and the y residual equals the Mac's -0.0014 N to 1e-4 N", "BALANCED" in eq and resid is not None and abs(resid[1] - REF["equilibrium_residual_y_n"]) <= 1e-4, "residual=%s" % resid)
inp = run_dir / "results" / (jobname + ".inp")
inp_bytes = inp.read_bytes() if inp.is_file() else b""
rec.check("PART 2: after converting CRLF to LF the .inp has exactly the byte size of the Mac's .inp", len(lf(inp_bytes)) == REF["inp_bytes"], "got %d want %d (raw %d, CRLF %d)" % (len(lf(inp_bytes)), REF["inp_bytes"], len(inp_bytes), inp_bytes.count(b"\r\n")))


def keep() -> str:
    try:
        dest = OUT_DIR / "t12_files"
        dest.mkdir(parents=True, exist_ok=True)
        names = []
        for pattern, folder in (("mesh.msh", run_dir), ("mesh_state.json", run_dir), ("summary.txt", run_dir / "results"), ("equilibrium.txt", run_dir / "results"), ("*_solver.log", run_dir / "results")):
            for f in folder.glob(pattern):
                shutil.copyfile(f, dest / f.name)
                names.append(f.name)
        return ", ".join(sorted(names))
    except OSError as exc:
        return "could not copy (%r)" % (exc,)


rec.info("evidence files kept in tests_windows/out/t12_files (uploaded with the JSON)", keep())
shutil.rmtree(tmp, ignore_errors=True)
sys.exit(rec.finish())
