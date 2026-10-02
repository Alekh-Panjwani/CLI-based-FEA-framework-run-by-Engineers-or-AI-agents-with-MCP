"""T18 - W-023 (the .frd to .vtu conversion for ParaView) and W-022 (the offscreen result render) on Windows.

A copy of the tracked files is set up as in T10 (folder with a space). The pipeline builds the tet mesh and the real
launcher solves it with the real CalculiX (--no-vtu). Then, from the copy's own Python:
  W-023 (ASSERTED)  viewing.vtu_export.frd_to_vtu converts the real .frd; the .vtu exists and is not empty; pyvista
                    reads it WITHOUT a window; it has exactly the nodes of the mesh and a displacement field 'U'
                    whose largest magnitude equals the pipeline's own parsed result (to the .frd's printed precision).
  W-022 (RECORDED)  viewing.quick_view.render_isometric_png renders the result offscreen to a PNG. A Windows Server
                    machine has no graphics card, so VTK may not be able to create a render window at all: that is
                    recorded as information (return code, whether a PNG of plausible size and a valid PNG header
                    appeared, the first lines of any error), never asserted. It runs in a child process with a time limit.
No window is ever shown. Every helper is shown able to fail (CONTROL rows).
"""

import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import Recorder  # noqa: E402

import _e2e  # noqa: E402

rec = Recorder("t18_vtu_and_render", ["W-023", "W-022"])

ccx, ccx_source = _e2e.ccx_executable()
if not ccx:
    rec.info("vtu and render run [skipped: no CalculiX available]", "REAL_CCX_EXE=%r (the download step failed or was skipped)" % os.environ.get("REAL_CCX_EXE"))
    sys.exit(rec.finish())
rec.info("executable", ccx + "  [" + ccx_source + "]")

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def is_png(data: bytes) -> bool:
    return data[:8] == PNG_MAGIC and len(data) > 1000


rec.control("is_png accepts a PNG header with enough bytes", is_png(PNG_MAGIC + b"\x00" * 2000) is True)
rec.control("is_png rejects a text file", is_png(b"this is not an image" * 200) is False)
rec.control("is_png rejects a PNG header with almost no data", is_png(PNG_MAGIC + b"\x00" * 10) is False)
rec.control("rel_close rejects a displacement 0.1 percent away at 1e-4", _e2e.rel_close(4.1406363 * 1.001, 4.1406363, 1e-4) is False)

tmp = Path(tempfile.mkdtemp(prefix="vtu_"))
elsewhere = tmp / "started elsewhere"
elsewhere.mkdir()
copy, problems = _e2e.make_copy(tmp)
rec.check("set-up: a copy in a folder with a space, with its own venv that sees the CI packages", not problems, "; ".join(problems))
if problems:
    shutil.rmtree(tmp, ignore_errors=True)
    sys.exit(rec.finish())
run_dir = copy / "projects" / _e2e.PROJECT / "runs" / _e2e.RUN
results_dir = run_dir / "results"
jobname = _e2e.PROJECT + "_" + _e2e.RUN

code = (
    "import json; from pathlib import Path; from tools import mesh_menu; "
    "s = mesh_menu.build_run_mesh(Path('projects/beam_cantilever'), 'my_first_run', 'tet', 5.0); "
    "print('STATS_JSON=' + json.dumps({k: s[k] for k in ('nodes', 'tet10_elements')}))"
)
rc, out, err, secs = _e2e.run_python(copy, ["-c", code], _e2e.make_env(ccx, utf8=True))
m = re.search(r"STATS_JSON=(\{.*\})", _e2e.text(out))
stats = json.loads(m.group(1)) if m else None
rec.check("set-up: the pipeline's own tet mesh build ran", rc == 0 and stats is not None, "rc=%s err=%r" % (rc, _e2e.text(err)[-300:]))
rc, out, err, secs = _e2e.launch(copy, ["run", _e2e.PROJECT, _e2e.RUN, "--no-vtu"], _e2e.make_env(ccx, utf8=True), elsewhere)
frd = results_dir / (jobname + ".frd")
rec.check("set-up: the launcher run exits with code 0 and leaves the .frd", rc == 0 and frd.is_file(), "rc=%s stderr=%r" % (rc, _e2e.text(err)[-300:]))
parsed = _e2e.load_results(run_dir)

# ------------------------------------------------------------------ W-023
conv = (
    "import json; import numpy as np; import pyvista as pv; from pathlib import Path; "
    "from viewing import vtu_export; "
    "vtu = vtu_export.frd_to_vtu(Path(r'%s')); "
    "mesh = pv.read(str(vtu)); "
    "u = np.asarray(mesh.point_data['U']); "
    "print('VTU_JSON=' + json.dumps({'path': str(vtu), 'bytes': Path(vtu).stat().st_size, 'points': int(mesh.n_points), "
    "'fields': list(mesh.point_data.keys()), 'ushape': list(u.shape), 'umax': float(np.linalg.norm(u, axis=1).max())}))"
) % str(frd)
rc, out, err, secs = _e2e.run_python(copy, ["-c", conv], _e2e.make_env(ccx, utf8=True), timeout=600)
m = re.search(r"VTU_JSON=(\{.*\})", _e2e.text(out))
vtu = json.loads(m.group(1)) if m else None
rec.check("W-023: frd_to_vtu converts the real .frd without error", rc == 0 and vtu is not None, "rc=%s out=%r err=%r" % (rc, _e2e.text(out)[-200:], _e2e.text(err)[-500:]))
if vtu:
    rec.info("W-023: the converted file", "%s ; %d bytes ; %d points ; fields=%s ; %.1f s" % (Path(vtu["path"]).name, vtu["bytes"], vtu["points"], vtu["fields"], secs))
    rec.check("W-023: the .vtu exists and is not empty", Path(vtu["path"]).is_file() and vtu["bytes"] > 100000, "bytes=%s" % vtu["bytes"])
    rec.check("W-023: pyvista reads it without a window and it has exactly the nodes of the mesh", stats is not None and vtu["points"] == stats["nodes"], "points=%s nodes=%s" % (vtu["points"], (stats or {}).get("nodes")))
    rec.check("W-023: it carries the displacement field U as a vector per node plus the stress fields", "U" in vtu["fields"] and vtu["ushape"][1] == 3 and any(f.startswith("S") for f in vtu["fields"]), "fields=%s ushape=%s" % (vtu["fields"], vtu["ushape"]))
    rec.check("W-023: the largest displacement in the .vtu equals the pipeline's own parsed result (relative 1e-4)", parsed is not None and _e2e.rel_close(vtu["umax"], parsed["max_disp"], 1e-4), "vtu=%s parsed=%s" % (vtu["umax"], (parsed or {}).get("max_disp")))

# ------------------------------------------------------------------ W-022 (recorded only)
if vtu:
    png = tmp / "render.png"
    render = (
        "from pathlib import Path; from viewing import quick_view; "
        "p = quick_view.render_isometric_png(Path(r'%s'), Path(r'%s')); print('PNG=' + str(p['png_path']))"
    ) % (vtu["path"], str(png))
    try:
        rc, out, err, secs = _e2e.run_python(copy, ["-c", render], _e2e.make_env(ccx, utf8=True), timeout=240)
        data = png.read_bytes() if png.is_file() else b""
        rec.info("W-022 RECORDED (not an assertion): offscreen render of the result to a PNG", "rc=%s ; png exists=%s ; bytes=%d ; valid PNG=%s ; %.1f s ; stderr tail=%r" % (rc, png.is_file(), len(data), is_png(data), secs, _e2e.text(err)[-300:].replace("\n", " | ")))
    except Exception as exc:  # noqa: BLE001  (a timeout is information too)
        rec.info("W-022 RECORDED (not an assertion): offscreen render of the result to a PNG", "did not finish: %r" % (exc,))

shutil.rmtree(tmp, ignore_errors=True)
sys.exit(rec.finish())
