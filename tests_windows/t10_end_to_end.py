"""T10 - the pipeline end to end on Windows: W-001 / W-027 / W-028 / W-029 (and W-008, W-015 context).

A copy of the tracked files is placed in a folder whose path contains a space (own venv, sees the CI
packages). Then, through the launcher (fea.bat in cmd.exe on Windows, `fea` elsewhere):

  PART 1  the pipeline's OWN mesh build (tools.mesh_menu.build_run_mesh, Gmsh Python API, 5 mm tets)
          of the tracked beam project;
  PART 2  a run whose CCX_PATH does not exist (must fail, name the path, produce no result);
  PART 3  the real run: CalculiX (the downloaded Windows build) solves the Windows-built mesh; the
          result is compared with the closed-form beam value P*L^3/(3*E*I) and, within a tolerance,
          with the owner's Mac (a different mesh is expected to differ a little);
  PART 4  the SAME INPUT as the Mac: the Mac's mesh (fixtures/mac_reference/mesh.msh) is solved and the
          numbers must equal the Mac's to a tight tolerance, which isolates solver, pygccx and file
          handling from the mesher.
Every comparison helper is shown able to fail (CONTROL rows). Observed facts are INFO rows.
"""

import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import IS_WINDOWS, OUT_DIR, ROOT, Recorder  # noqa: E402

import _e2e  # noqa: E402

rec = Recorder("t10_end_to_end", ["W-001", "W-027", "W-028", "W-029", "W-008", "W-015"])

ccx, ccx_source = _e2e.ccx_executable()
if not ccx:
    rec.info("end-to-end run [skipped: no CalculiX available]", "REAL_CCX_EXE=%r (the download step failed or was skipped)" % os.environ.get("REAL_CCX_EXE"))
    sys.exit(rec.finish())
rec.info("executable", ccx + "  [" + ccx_source + "]")

REF = json.loads((_e2e.FIXTURE_DIR / "beam_cantilever_my_first_run.json").read_text(encoding="utf-8"))
MATERIAL = json.loads((ROOT / "core" / "materials" / "library" / "ss304.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------ helpers (each has CONTROLS below)
def rel_close(value: float, reference: float, tol: float) -> bool:
    return abs(value - reference) <= tol * abs(reference)


def analytical_tip(modulus: float) -> float:
    """Euler-Bernoulli cantilever: P L^3 / (3 E I), P=500 N, L=400 mm, 20 x 20 mm section."""
    return 500.0 * 400.0 ** 3 / (3.0 * modulus * (20.0 * 20.0 ** 3 / 12.0))


def mesh_group_names(path: Path) -> set:
    """Physical group names of a Gmsh .msh file (the $PhysicalNames section); empty when unreadable."""
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return set()
    names = set()
    if "$PhysicalNames" in lines:
        start = lines.index("$PhysicalNames") + 2
        for line in lines[start:]:
            if line.startswith("$"):
                break
            m = re.match(r'\s*\d+\s+\d+\s+"([^"]+)"', line)
            if m:
                names.add(m.group(1))
    return names


def has_failure_text(text: str) -> bool:
    return any(s in text for s in ("Traceback (most recent call last)", "PIPELINE ERROR", "UNEXPECTED ERROR", "UnicodeEncodeError", "UnicodeDecodeError"))


def peak_clean_stress(summary: str):
    m = re.search(r"Peak away from constraints\s*:\s*([0-9.eE+-]+)\s*MPa", summary)
    return float(m.group(1)) if m else None


def residual_vector(equilibrium: str):
    m = re.search(r"Residual\s+\(([^)]*)\)", equilibrium)
    if not m:
        return None
    try:
        return [float(x) for x in m.group(1).split(",")]
    except ValueError:
        return None


def load_results(run_dir: Path):
    npz = run_dir / "results" / "parsed_results.npz"
    if not npz.is_file():
        return None
    data = np.load(str(npz), allow_pickle=True)
    return {"nodes": int(data["node_ids"].shape[0]), "max_disp": float(data["disp_magnitude"].max()), "max_mises": float(data["mises"].max())}


# ------------------------------------------------------------------ CONTROLS for the helpers
rec.control("rel_close rejects a value 0.1 percent away at a 1e-6 tolerance", rel_close(REF["max_displacement_mm"] * 1.001, REF["max_displacement_mm"], 1e-6) is False)
rec.control("rel_close accepts an equal value", rel_close(REF["max_displacement_mm"], REF["max_displacement_mm"], 1e-6) is True)
rec.control("the closed-form value with DOUBLE the modulus is rejected by the 2 percent comparison", rel_close(analytical_tip(2.0 * MATERIAL["youngs_modulus"]), analytical_tip(MATERIAL["youngs_modulus"]), 0.02) is False)
_tmp_ctl = Path(tempfile.mkdtemp(prefix="t10c_"))
(_tmp_ctl / "empty.msh").write_text("$MeshFormat\n4.1 0 8\n$EndMeshFormat\n", encoding="utf-8")
rec.control("mesh_group_names finds nothing in a mesh file without physical names", mesh_group_names(_tmp_ctl / "empty.msh") == set())
rec.control("mesh_group_names finds nothing in a file that does not exist", mesh_group_names(_tmp_ctl / "missing.msh") == set())
shutil.rmtree(_tmp_ctl, ignore_errors=True)
rec.control("has_failure_text detects a traceback", has_failure_text("x\nTraceback (most recent call last):\n  File") is True)
rec.control("has_failure_text does not fire on an ordinary summary", has_failure_text("RESULT SUMMARY\nBALANCED") is False)
rec.control("peak_clean_stress returns None for a summary without the line", peak_clean_stress("RESULT SUMMARY") is None)
rec.control("residual_vector returns None for a text without a Residual line", residual_vector("BALANCED") is None)
rec.control("the sha256 comparison rejects changed bytes", hashlib.sha256(b"not the mesh").hexdigest() != REF["mesh_sha256"])

# ------------------------------------------------------------------ the fixture itself
fixture_mesh = _e2e.FIXTURE_DIR / "mesh.msh"
rec.guard("fixture: fixtures/mac_reference/mesh.msh is byte-exact (sha256 equals the recorded one)", lambda: (hashlib.sha256(fixture_mesh.read_bytes()).hexdigest() == REF["mesh_sha256"] and fixture_mesh.stat().st_size == REF["mesh_bytes"], "size=%d sha256=%s" % (fixture_mesh.stat().st_size, hashlib.sha256(fixture_mesh.read_bytes()).hexdigest())))
rec.guard("fixture: the Mac mesh carries the physical groups FIXED_END, LOAD_FACE and BODY", lambda: ({"FIXED_END", "LOAD_FACE", "BODY"} <= mesh_group_names(fixture_mesh), sorted(mesh_group_names(fixture_mesh))))

# ------------------------------------------------------------------ set-up
tmp = Path(tempfile.mkdtemp(prefix="e2e_"))
elsewhere = tmp / "started elsewhere"
elsewhere.mkdir()
copy, problems = _e2e.make_copy(tmp)
rec.check("set-up: a copy in a folder with a space, with its own venv that sees the CI packages", not problems, "; ".join(problems))
if problems:
    shutil.rmtree(tmp, ignore_errors=True)
    sys.exit(rec.finish())
rc, out, err, secs = _e2e.run_python(copy, ["-c", "import gmsh, numpy, scipy, pygccx; print('packages ok', gmsh.__version__, numpy.__version__)"], _e2e.make_env(ccx))
rec.check("set-up: the copy's Python imports gmsh, numpy, scipy and pygccx from the CI environment", rc == 0 and "packages ok" in _e2e.text(out), "rc=%s out=%r err=%r" % (rc, _e2e.text(out)[-200:], _e2e.text(err)[-300:]))
rec.info("copy location", str(copy))

run_dir = copy / "projects" / _e2e.PROJECT / "runs" / _e2e.RUN
results_dir = run_dir / "results"
jobname = _e2e.PROJECT + "_" + _e2e.RUN

# ------------------------------------------------------------------ PART 1: the pipeline's own mesh build
code = (
    "import json; from pathlib import Path; from tools import mesh_menu; "
    "s = mesh_menu.build_run_mesh(Path('projects/beam_cantilever'), 'my_first_run', 'tet', 5.0); "
    "print('STATS_JSON=' + json.dumps({k: s[k] for k in ('nodes', 'tet10_elements', 'mesher_type', 'element_size')}))"
)
rc, out, err, secs = _e2e.run_python(copy, ["-c", code], _e2e.make_env(ccx))
stats = None
m = re.search(r"STATS_JSON=(\{.*\})", _e2e.text(out))
if m:
    stats = json.loads(m.group(1))
rec.check("PART 1: build_run_mesh (tet, 5 mm) ran to the end and reported its statistics", rc == 0 and stats is not None and stats["nodes"] > 0 and stats["tet10_elements"] > 0, "rc=%s stats=%s err=%r" % (rc, stats, _e2e.text(err)[-400:]))
rec.info("PART 1: mesh statistics (Windows-built) versus the Mac mesh", "built=%s ; Mac mesh: nodes=%d ; %.1f s" % (stats, REF["nodes"], secs))
rec.check("PART 1: mesh.msh was written and is not empty", (run_dir / "mesh.msh").is_file() and (run_dir / "mesh.msh").stat().st_size > 10000, str((run_dir / "mesh.msh").stat().st_size if (run_dir / "mesh.msh").is_file() else "missing"))
rec.check("PART 1: the written mesh carries the physical groups FIXED_END and LOAD_FACE", {"FIXED_END", "LOAD_FACE"} <= mesh_group_names(run_dir / "mesh.msh"), sorted(mesh_group_names(run_dir / "mesh.msh")))


def state_ok():
    st = json.loads((run_dir / "mesh_state.json").read_text(encoding="utf-8"))
    return (st.get("mesher_type") == "tet" and st.get("element_size") == 5.0 and st.get("stats", {}).get("nodes") == (stats or {}).get("nodes")), json.dumps(st)[:300]


rec.guard("PART 1: mesh_state.json was written with the tet mesher, 5 mm and the same node count", state_ok)

# ------------------------------------------------------------------ PART 2: a run with a CCX_PATH that does not exist
missing = str(copy / "no_such_solver" / "ccx_missing.exe")
rc, out, err, secs = _e2e.launch(copy, ["run", _e2e.PROJECT, _e2e.RUN, "--no-vtu"], _e2e.make_env(missing), elsewhere)
both = _e2e.text(out) + _e2e.text(err)
rec.control("PART 2: a run whose CCX_PATH does not exist exits non-zero, names that path and leaves no result file", rc != 0 and "ccx_missing" in both and not list(results_dir.glob("*.frd")), "rc=%s tail=%r" % (rc, both[-300:]))

# ------------------------------------------------------------------ PART 3: the real run on the Windows-built mesh
rc, out, err, secs = _e2e.launch(copy, ["run", _e2e.PROJECT, _e2e.RUN, "--no-vtu"], _e2e.make_env(ccx), elsewhere)
stdout, stderr = _e2e.text(out), _e2e.text(err)
rec.check("PART 3: the launcher run exits with code 0", rc == 0, "rc=%s stderr=%r stdout tail=%r" % (rc, stderr[-300:], stdout[-300:]))
rec.check("PART 3: the output has the result summary, the equilibrium report and the verdict BALANCED", all(s in stdout for s in ("RESULT SUMMARY", "EQUILIBRIUM", "BALANCED")), stdout[-300:])
rec.check("PART 3: no traceback, PIPELINE ERROR, UNEXPECTED ERROR or Unicode error in stdout or stderr", not has_failure_text(stdout + stderr), (stdout + stderr)[-300:])
rec.info("PART 3: output facts", "seconds=%.1f ; stdout bytes=%d ; bytes above 127=%d ; carriage returns=%d ; solver warning NOTE present=%s" % (secs, len(out), sum(1 for b in out + err if b > 127), out.count(b"\r"), "CalculiX emitted" in stdout))
expected = [jobname + ext for ext in (".inp", ".frd", ".dat", ".sta", "_solver.log")] + ["summary.txt", "equilibrium.txt", "parsed_results.npz"]
missing_files = [n for n in expected if not (results_dir / n).is_file()]
rec.check("PART 3: the expected result files exist (.inp .frd .dat .sta solver log, summary, equilibrium, parsed results)", not missing_files and (results_dir / (jobname + ".frd")).stat().st_size > 0, "missing=%s found=%s" % (missing_files, sorted(p.name for p in results_dir.iterdir()) if results_dir.is_dir() else "no results folder"))
solver_log = (results_dir / (jobname + "_solver.log")).read_text(encoding="utf-8", errors="replace") if (results_dir / (jobname + "_solver.log")).is_file() else ""
rec.check("PART 3: the pipeline's solver log records exit status 0", "exit status: 0" in solver_log, solver_log[:300])
rec.info("PART 3: solver command line as logged", solver_log.splitlines()[0] if solver_log else "no log")
inp_bytes = (results_dir / (jobname + ".inp")).read_bytes() if (results_dir / (jobname + ".inp")).is_file() else b""
rec.info("PART 3: the .inp written by pygccx (W-029)", "bytes=%d ; CRLF=%d ; LF=%d ; bytes above 127=%d" % (len(inp_bytes), inp_bytes.count(b"\r\n"), inp_bytes.count(b"\n"), sum(1 for b in inp_bytes if b > 127)))
rec.check("PART 3: the .inp is a CalculiX input deck (starts with a comment or keyword line and contains *NODE and *ELEMENT)", inp_bytes[:1] == b"*" and b"*NODE" in inp_bytes.upper() and b"*ELEMENT" in inp_bytes.upper(), inp_bytes[:80])

res = load_results(run_dir)
E = MATERIAL["youngs_modulus"]
ana = analytical_tip(E)
rec.check("PART 3: parsed results exist and hold displacements for every node of the Windows-built mesh", res is not None and res["nodes"] == (stats or {}).get("nodes"), "%s stats=%s" % (res, stats))
if res:
    rec.info("PART 3: numbers", "max displacement=%.9g mm ; closed form=%.9g mm ; Mac=%.9g mm ; max von Mises=%.6g MPa (Mac %.6g; mesh-dependent near the clamp)" % (res["max_disp"], ana, REF["max_displacement_mm"], res["max_mises"], REF["max_von_mises_mpa"]))
    rec.check("PART 3: max displacement is within 2 percent of the closed-form beam value P*L^3/(3*E*I)", rel_close(res["max_disp"], ana, 0.02), "got %.9g want %.9g (difference %.4f percent)" % (res["max_disp"], ana, 100.0 * (res["max_disp"] - ana) / ana))
    rec.check("PART 3: max displacement is within 1 percent of the Mac (different mesh expected)", rel_close(res["max_disp"], REF["max_displacement_mm"], 0.01), "got %.9g Mac %.9g (difference %.4f percent)" % (res["max_disp"], REF["max_displacement_mm"], 100.0 * (res["max_disp"] - REF["max_displacement_mm"]) / REF["max_displacement_mm"]))
summary_text = (results_dir / "summary.txt").read_text(encoding="utf-8", errors="replace") if (results_dir / "summary.txt").is_file() else ""
peak = peak_clean_stress(summary_text)
rec.check("PART 3: the clean peak stress (away from constraints) is within 3 percent of the Mac", peak is not None and rel_close(peak, REF["max_von_mises_clean_mpa"], 0.03), "got %s Mac %s" % (peak, REF["max_von_mises_clean_mpa"]))
equilibrium_text = (results_dir / "equilibrium.txt").read_text(encoding="utf-8", errors="replace") if (results_dir / "equilibrium.txt").is_file() else ""
resid = residual_vector(equilibrium_text)
rec.check("PART 3: equilibrium is BALANCED and the residual force is below 0.1 percent of the 500 N load", "BALANCED" in equilibrium_text and resid is not None and max(abs(x) for x in resid) < 0.5, "residual=%s" % resid)

# ------------------------------------------------------------------ PART 4: the same input as the Mac
same_name = "mac_mesh_run"
same_dir = copy / "projects" / _e2e.PROJECT / "runs" / same_name
same_dir.mkdir(parents=True)
shutil.copyfile(run_dir / "run_config.py", same_dir / "run_config.py")
shutil.copyfile(copy / "fixtures" / "mac_reference" / "mesh_state.json", same_dir / "mesh_state.json")
shutil.copyfile(copy / "fixtures" / "mac_reference" / "mesh.msh", same_dir / "mesh.msh")
# The fixture predates the stale-mesh check (meshing/mesh_state.py's
# check_mesh_current, called by run.py before every solve) and carries no
# mesh.mesh_inputs.json of its own ("Nothing in the pipeline reads this
# folder" - fixtures/mac_reference/README.txt - true until this check
# existed). Without one the check would refuse this run with "rebuild once
# to record the mesh inputs", which is correct in general but wrong here:
# this run's mesh.msh genuinely matches the current geometry/manifest/tags
# (see the README: hex, 4 mm, FIXED_END + LOAD_FACE). Computed in the copy
# itself, from its own current geometry and manifest, not hand-written.
fp_code = (
    "from pathlib import Path; from meshing import mesh_state; import json; "
    "fp = mesh_state.compute_fingerprint("
    "step_path=Path('projects/beam_cantilever/geometry/beam_400x20x20.step'), "
    "manifest_path=Path('projects/beam_cantilever/tagging/tag_manifest.json'), "
    "element_size=4.0, curvature_elements=0, "
    "required_tags={'FIXED_END', 'LOAD_FACE'}); "
    "mesh_state.save_fingerprint(Path('projects/beam_cantilever/runs/mac_mesh_run/mesh.msh'), fp)"
)
rc_fp, out_fp, err_fp, _ = _e2e.run_python(copy, ["-c", fp_code], _e2e.make_env(ccx, utf8=True))
rec.check("PART 4 set-up: the Mac mesh's stale-mesh fingerprint was computed and written", rc_fp == 0, "rc=%s err=%r" % (rc_fp, _e2e.text(err_fp)[-300:]))
rc, out, err, secs = _e2e.launch(copy, ["run", _e2e.PROJECT, same_name, "--no-vtu"], _e2e.make_env(ccx), elsewhere)
stdout, stderr = _e2e.text(out), _e2e.text(err)
rec.check("PART 4: the launcher run on the Mac's mesh exits with code 0 and shows no failure text", rc == 0 and not has_failure_text(stdout + stderr), "rc=%s stderr=%r stdout tail=%r" % (rc, stderr[-300:], stdout[-300:]))
same = load_results(same_dir)
rec.check("PART 4: the node count equals the Mac's", same is not None and same["nodes"] == REF["nodes"], "%s" % (same,))
if same:
    d_disp = abs(same["max_disp"] - REF["max_displacement_mm"]) / REF["max_displacement_mm"]
    d_mises = abs(same["max_mises"] - REF["max_von_mises_mpa"]) / REF["max_von_mises_mpa"]
    rec.info("PART 4: relative differences to the Mac at full precision", "max displacement %.3e (%.12g vs %.12g) ; max von Mises %.3e (%.10g vs %.10g)" % (d_disp, same["max_disp"], REF["max_displacement_mm"], d_mises, same["max_mises"], REF["max_von_mises_mpa"]))
    rec.check("PART 4: max displacement equals the Mac's to 1e-6 relative", d_disp <= 1e-6, "relative difference %.3e" % d_disp)
    rec.check("PART 4: max von Mises stress equals the Mac's to 1e-6 relative", d_mises <= 1e-6, "relative difference %.3e" % d_mises)
same_summary = (same_dir / "results" / "summary.txt").read_text(encoding="utf-8", errors="replace") if (same_dir / "results" / "summary.txt").is_file() else ""
same_peak = peak_clean_stress(same_summary)
rec.check("PART 4: the clean peak stress equals the Mac's 146.173 MPa to 0.001 MPa", same_peak is not None and abs(same_peak - REF["max_von_mises_clean_mpa"]) <= 0.001, "got %s" % same_peak)
same_eq = (same_dir / "results" / "equilibrium.txt").read_text(encoding="utf-8", errors="replace") if (same_dir / "results" / "equilibrium.txt").is_file() else ""
same_resid = residual_vector(same_eq)
same_inp_path = same_dir / "results" / (_e2e.PROJECT + "_" + same_name + ".inp")
same_inp = same_inp_path.read_bytes() if same_inp_path.is_file() else b""
normalised = same_inp.replace(b"\r\n", b"\n")
rec.info("PART 4: the .inp that pygccx wrote from the Mac's mesh (W-029)", "bytes=%d ; CRLF=%d ; LF=%d ; bytes above 127=%d ; size after converting CRLF to LF=%d ; Mac file=%d" % (len(same_inp), same_inp.count(b"\r\n"), same_inp.count(b"\n"), sum(1 for b in same_inp if b > 127), len(normalised), REF["inp_bytes"]))
rec.control("the .inp size comparison rejects a file that is one byte longer", len(normalised + b"x") != REF["inp_bytes"])
rec.check("PART 4: after converting CRLF to LF the .inp has exactly the byte size of the Mac's .inp", len(normalised) == REF["inp_bytes"], "got %d want %d" % (len(normalised), REF["inp_bytes"]))
rec.check("PART 4: equilibrium is BALANCED and the y residual equals the Mac's -0.0014 N to 1e-4 N", "BALANCED" in same_eq and same_resid is not None and abs(same_resid[1] - REF["equilibrium_residual_y_n"]) <= 1e-4, "residual=%s" % same_resid)

# ------------------------------------------------------------------ keep the evidence files (uploaded with the result JSON)
def keep(source_run: Path, label: str) -> str:
    try:
        dest = OUT_DIR / "t10_files" / label
        dest.mkdir(parents=True, exist_ok=True)
        names = []
        for pattern, folder in (("mesh.msh", source_run), ("mesh_state.json", source_run), ("*.inp", source_run / "results"), ("*_solver.log", source_run / "results"), ("summary.txt", source_run / "results"), ("equilibrium.txt", source_run / "results"), ("parsed_results.npz", source_run / "results")):
            for f in folder.glob(pattern):
                shutil.copyfile(f, dest / f.name)
                names.append(f.name)
        return "%s: %s" % (label, ", ".join(sorted(names)))
    except OSError as exc:
        return "%s: could not copy (%r)" % (label, exc)


rec.info("evidence files kept in tests_windows/out/t10_files (uploaded with the JSON)", keep(run_dir, "ci_built_mesh") + " | " + keep(same_dir, "mac_mesh"))

shutil.rmtree(tmp, ignore_errors=True)
sys.exit(rec.finish())
