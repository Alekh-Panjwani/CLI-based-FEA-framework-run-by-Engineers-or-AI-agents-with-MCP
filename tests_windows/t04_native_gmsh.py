"""T04 - W-003 / W-004 / W-005: native Gmsh detection helpers (headless).

Checks the '.exe + MZ header' rule with fake files, records what the pip-installed
gmsh provides on Windows, and - if the workflow managed to download the official
Gmsh Windows zip (env OFFICIAL_GMSH_EXE) - verifies that real gmsh.exe is
accepted and runs headless (-version). No window is opened.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import IS_WINDOWS, Recorder  # noqa: E402

from core.logging_setup import PipelineError  # noqa: E402
from viewing import native_gmsh as ng  # noqa: E402

rec = Recorder("t04_native_gmsh", ["W-003", "W-004", "W-005"])
tmp = Path(tempfile.mkdtemp(prefix="gm_"))
is_native = ng._is_native_windows_executable

# ---- CONTROLS: the helper must be able to answer both ways
good = tmp / "gmsh.exe"
good.write_bytes(b"MZ\x90\x00" + b"\x00" * 64)
text_exe = tmp / "shim.exe"
text_exe.write_text("#!/usr/bin/env python\nprint('shim')\n", encoding="utf-8")
rec.control("helper says True for an MZ-header .exe", is_native(good) is True)
rec.control("helper says False for a text file named .exe", is_native(text_exe) is False)

# ---- CHECKS with fake files
noext = tmp / "gmsh"
noext.write_bytes(b"MZ\x90\x00" + b"\x00" * 64)
rec.check("an MZ header without the .exe suffix is rejected", is_native(noext) is False)
rec.check("a missing file is rejected", is_native(tmp / "nope.exe") is False)
folder = tmp / "folder.exe"
folder.mkdir()
try:
    rec.check("a folder named *.exe is rejected", is_native(folder) is False)
except Exception as exc:  # noqa: BLE001
    rec.check("a folder named *.exe is rejected", False, "raised " + repr(exc))
upper = tmp / "GMSH.EXE"
upper.write_bytes(b"MZ\x90\x00" + b"\x00" * 64)
rec.check("upper-case suffix .EXE is accepted", is_native(upper) is True)

# ---- a GMSH_APP that points at a missing file must raise a clear PipelineError (every OS)
def override_raises(path):
    """(raised_pipeline_error, message) for find_native_gmsh() with GMSH_APP=path."""
    saved_app = os.environ.get("GMSH_APP")
    os.environ["GMSH_APP"] = str(path)
    try:
        try:
            ng.find_native_gmsh()
            return False, "did not raise"
        except PipelineError as exc:
            return True, str(exc)
    finally:
        if saved_app is None:
            os.environ.pop("GMSH_APP", None)
        else:
            os.environ["GMSH_APP"] = saved_app


rec.control("override check: an EXISTING file does not raise", override_raises(good)[0] is False)
raised, message = override_raises(tmp / "no_such_gmsh.exe")
rec.check("a GMSH_APP pointing at a missing file raises PipelineError", raised, message[:200])
rec.check("the error names GMSH_APP or the missing path", raised and ("GMSH_APP" in message or "no_such_gmsh" in message), message[:200])

# ---- GMSH_APP override (Windows)
def override_returns_path():
    saved = os.environ.get("GMSH_APP")
    os.environ["GMSH_APP"] = str(good)
    try:
        result = ng.find_native_gmsh()
    finally:
        if saved is None:
            os.environ.pop("GMSH_APP", None)
        else:
            os.environ["GMSH_APP"] = saved
    return (result is not None and os.path.normcase(str(result)) == os.path.normcase(str(good)), "returned " + repr(result))


rec.windows_guard("Windows: GMSH_APP pointing at a native-looking .exe is what find_native_gmsh returns", override_returns_path)

# ---- what the pip-installed gmsh provides (recorded, never failing)
rec.info("running inside a virtual environment", str(sys.prefix != getattr(sys, "base_prefix", sys.prefix)) + " (sys.prefix=" + sys.prefix + ")")
if IS_WINDOWS:
    scripts = Path(sys.prefix) / "Scripts"
    found = sorted(scripts.glob("gmsh*")) if scripts.is_dir() else []
    rec.info("pip Scripts folder", str(scripts) + " ; gmsh entries: " + str([p.name for p in found]))
    for p in found:
        head = p.read_bytes()[:2] if p.is_file() else b""
        accepted = is_native(p) if p.is_file() else None
        detail = "size=" + str(p.stat().st_size if p.is_file() else "n/a") + " first2=" + repr(head) + " accepted_by_our_check=" + str(accepted)
        if p.suffix.lower() == ".exe":
            try:
                out = subprocess.run([str(p), "-version"], capture_output=True, text=True, timeout=30)
                detail += " ; -version exit=" + str(out.returncode) + " out=" + (out.stdout or out.stderr).strip()[:80]
            except Exception as exc:  # noqa: BLE001
                detail += " ; -version raised " + repr(exc)
        rec.info("pip gmsh file " + p.name + " (REVIEW if accepted_by_our_check=True)", detail)
    try:
        saved = os.environ.pop("GMSH_APP", None)
        rec.info("find_native_gmsh() with GMSH_APP unset", repr(ng.find_native_gmsh()))
    except Exception as exc:  # noqa: BLE001
        rec.info("find_native_gmsh() with GMSH_APP unset raised", repr(exc)[:300])
    finally:
        if saved is not None:
            os.environ["GMSH_APP"] = saved
else:
    rec.info("pip gmsh files on Windows [skipped: not Windows]")

# ---- the official zip (optional; set by the workflow)
official = os.environ.get("OFFICIAL_GMSH_EXE", "")
if official and Path(official).is_file():
    p = Path(official)
    rec.info("official gmsh.exe location", str(p))
    rec.check("official gmsh.exe is accepted by the .exe + MZ rule", is_native(p) is True)

    def official_via_override():
        saved_app = os.environ.get("GMSH_APP")
        os.environ["GMSH_APP"] = str(p)
        try:
            result = ng.find_native_gmsh()
        finally:
            if saved_app is None:
                os.environ.pop("GMSH_APP", None)
            else:
                os.environ["GMSH_APP"] = saved_app
        return (result is not None and os.path.normcase(str(result)) == os.path.normcase(str(p)), "returned " + repr(result))

    rec.guard("official gmsh.exe is what find_native_gmsh returns when GMSH_APP points at it", official_via_override)
    try:
        out = subprocess.run([str(p), "-version"], capture_output=True, text=True, timeout=60)
        rec.check("official gmsh.exe runs headless (-version) and exits 0", out.returncode == 0, (out.stdout or out.stderr)[:120])
        rec.info("official gmsh version output", (out.stdout or out.stderr).strip()[:80])
    except Exception as exc:  # noqa: BLE001
        rec.check("official gmsh.exe runs headless (-version) and exits 0", False, repr(exc))
    guessed = [Path(x) for x in getattr(ng, "WINDOWS_APP_PATHS", [])]
    rec.info("W-003: the official zip's gmsh.exe is at one of the GUESSED default paths", str(any(os.path.normcase(str(p)) == os.path.normcase(str(g)) for g in guessed)) + " (guessed: " + str([str(g) for g in guessed]) + ")")
else:
    rec.info("official Gmsh zip NOT AVAILABLE in this run", "OFFICIAL_GMSH_EXE not set; W-003 and the official-exe part of W-004 are NOT COVERED")

sys.exit(rec.finish())
