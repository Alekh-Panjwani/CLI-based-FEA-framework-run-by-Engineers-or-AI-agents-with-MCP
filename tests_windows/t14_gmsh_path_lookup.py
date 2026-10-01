"""T14 - W-003: find_native_gmsh looks at EVERY folder on PATH for a native gmsh.exe.

Before Prompt 17 the PATH tier used shutil.which("gmsh"), which stops at the first match for the bare name. In a virtual
environment that match can be the pip launcher (gmsh.bat or a text script), which is rejected, so a real gmsh.exe further
along PATH was never reached. The new helper viewing.native_gmsh._find_windows_gmsh_on_path takes a PATH string, so
rows 1-6 run on every OS with fake files (a real gmsh.exe starts with the two bytes MZ). Rows 7-8 run on Windows only:
the integrated find_native_gmsh with PATH altered in this process, with a fake exe and, if the workflow downloaded it,
with the OFFICIAL gmsh.exe behind a folder that holds pip-style launcher files.
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import IS_WINDOWS, Recorder  # noqa: E402

from viewing import native_gmsh  # noqa: E402

rec = Recorder("t14_gmsh_path_lookup", ["W-003"])

tmp = Path(tempfile.mkdtemp(prefix="gp_"))
shim = tmp / "venv scripts"
real = tmp / "real gmsh"
text_exe = tmp / "text named exe"
empty = tmp / "empty"
for d in (shim, real, text_exe, empty):
    d.mkdir()
(shim / "gmsh").write_bytes(b"#!python\nprint('shim')\n")
(shim / "gmsh.bat").write_bytes(b"@echo off\r\npython -m gmsh %*\r\n")
(real / "gmsh.exe").write_bytes(b"MZ" + b"\x00" * 64)
(text_exe / "gmsh.exe").write_bytes(b"this is not a program\n")
SEP = os.pathsep


def lookup(*folders) -> Path | None:
    return native_gmsh._find_windows_gmsh_on_path(SEP.join(str(f) for f in folders))


def same(a, b) -> bool:
    try:
        return a is not None and os.path.samefile(str(a), str(b))
    except OSError:
        return False


# ---- CONTROLS: the helper can say no
rec.control("lookup returns None when the only folder holds just launcher files", lookup(shim) is None)
rec.control("lookup returns None for a gmsh.exe that is a text file (no MZ header)", lookup(text_exe) is None)
rec.control("lookup returns None for an empty PATH string", lookup() is None)
rec.control("same() rejects two different files", same(real / "gmsh.exe", shim / "gmsh.bat") is False)

# ---- CHECKS on every OS
rec.guard("a gmsh.exe in the second folder is found behind a folder with pip-style launcher files", lambda: (same(lookup(shim, real), real / "gmsh.exe"), str(lookup(shim, real))))
rec.guard("a gmsh.exe in the first folder is found", lambda: (same(lookup(real, shim), real / "gmsh.exe"), str(lookup(real, shim))))
rec.guard("a text file named gmsh.exe is skipped and the real one behind it is found", lambda: (same(lookup(text_exe, real), real / "gmsh.exe"), str(lookup(text_exe, real))))
rec.guard("empty entries and quoted entries in the PATH string are tolerated", lambda: (same(native_gmsh._find_windows_gmsh_on_path(SEP + SEP + '"' + str(real) + '"' + SEP), real / "gmsh.exe"), str(native_gmsh._find_windows_gmsh_on_path(SEP + '"' + str(real) + '"'))))
rec.guard("a folder that does not exist is skipped", lambda: (same(lookup(tmp / "nowhere", real), real / "gmsh.exe"), str(lookup(tmp / "nowhere", real))))


# ---- CHECKS on Windows: the integrated function
def integrated(path_value: str):
    saved = {k: os.environ.get(k) for k in ("PATH", "GMSH_APP")}
    try:
        os.environ["PATH"] = path_value
        os.environ.pop("GMSH_APP", None)
        return native_gmsh.find_native_gmsh()
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


rec.windows_guard("find_native_gmsh with GMSH_APP unset finds a fake gmsh.exe that sits behind a launcher folder on PATH", lambda: (same(integrated(SEP.join([str(shim), str(real)])), real / "gmsh.exe"), str(integrated(SEP.join([str(shim), str(real)])))))
official = os.environ.get("OFFICIAL_GMSH_EXE", "").strip()
if IS_WINDOWS and official and Path(official).is_file():
    rec.info("official gmsh.exe", official)
    rec.guard("find_native_gmsh with GMSH_APP unset finds the OFFICIAL gmsh.exe from its own folder on PATH, behind a launcher folder", lambda: (same(integrated(SEP.join([str(shim), str(Path(official).parent)])), official), str(integrated(SEP.join([str(shim), str(Path(official).parent)])))))
else:
    rec.info("official gmsh.exe row [skipped: not Windows or no download]", "OFFICIAL_GMSH_EXE=%r" % os.environ.get("OFFICIAL_GMSH_EXE"))

shutil.rmtree(tmp, ignore_errors=True)
sys.exit(rec.finish())
