"""T03 - W-008 / W-010: CalculiX executable discovery with FAKE executables.

No CalculiX is run. The file-name handling is what is under test: on Windows a
bare name such as ccx_static must be found as ccx_static.exe through PATHEXT, a
second different build must make discovery refuse, an explicit CCX_PATH must win,
and the not-found message must carry the platform's remedy.
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import IS_WINDOWS, Recorder  # noqa: E402

from core.logging_setup import PipelineError  # noqa: E402
from solving import solve_runner as sr  # noqa: E402

rec = Recorder("t03_ccx_discovery", ["W-008", "W-010"])
EXE = ".exe" if IS_WINDOWS else ""


def fake(directory, base, content=b"MZ\x90\x00fake-ccx"):
    path = Path(directory) / (base + EXE)
    path.write_bytes(content)
    os.chmod(path, 0o755)
    return path


def same_file(a, b) -> bool:
    return os.path.normcase(os.path.realpath(str(a))) == os.path.normcase(os.path.realpath(str(b)))


class Env:
    """Isolated PATH (only `directory`), clean CCX_PATH, cwd in an empty folder."""

    def __init__(self, directory, ccx_path=None):
        self.directory, self.ccx_path = directory, ccx_path

    def __enter__(self):
        self.saved = (os.environ.get("PATH"), os.environ.get("CCX_PATH"), os.getcwd())
        self.empty = tempfile.mkdtemp(prefix="cwd_")
        os.chdir(self.empty)  # Windows searches the current directory first
        os.environ["PATH"] = str(self.directory)
        if self.ccx_path is None:
            os.environ.pop("CCX_PATH", None)
        else:
            os.environ["CCX_PATH"] = self.ccx_path
        return self

    def __exit__(self, *exc):
        path, ccx, cwd = self.saved
        os.chdir(cwd)
        shutil.rmtree(self.empty, ignore_errors=True)
        if path is None:
            os.environ.pop("PATH", None)
        else:
            os.environ["PATH"] = path
        if ccx is None:
            os.environ.pop("CCX_PATH", None)
        else:
            os.environ["CCX_PATH"] = ccx


def discover(directory, ccx_path=None):
    with Env(directory, ccx_path):
        try:
            return "path", sr.check_solver_available()
        except PipelineError as exc:
            return "error", str(exc)


def new_dir(name="bin dir"):  # a space in the folder name on purpose
    base = Path(tempfile.mkdtemp(prefix="ccx_"))
    d = base / name
    d.mkdir()
    return base, d


# ---- CONTROLS
base, d = new_dir()
fake(d, "ccx_static")
old_behaviour = None
with Env(d):
    old_behaviour = shutil.which("ccx")
new_kind, new_val = discover(d)
rec.control("OLD single-name lookup (only 'ccx') does NOT find a lone ccx_static: the test distinguishes old from new", old_behaviour is None and new_kind == "path", (old_behaviour, new_kind))
shutil.rmtree(base, ignore_errors=True)
base, d = new_dir()
kind, val = discover(d)
rec.control("an EMPTY PATH finds nothing (no real ccx leaks into the tests)", kind == "error", val)
shutil.rmtree(base, ignore_errors=True)

# ---- CHECKS
base, d = new_dir()
a = fake(d, "ccx")
kind, val = discover(d)
rec.check("only ccx" + EXE + " resolves to that file (folder name has a space)", kind == "path" and same_file(val, a), val)
shutil.rmtree(base, ignore_errors=True)

base, d = new_dir()
a = fake(d, "ccx_static")
kind, val = discover(d)
rec.check("only ccx_static" + EXE + " is found by the bare name (PATHEXT on Windows)", kind == "path" and same_file(val, a), val)
shutil.rmtree(base, ignore_errors=True)

base, d = new_dir()
a = fake(d, "ccx", b"MZ\x90\x00build-one")
b = fake(d, "ccx_static", b"MZ\x90\x00build-two-different")
kind, val = discover(d)
rec.check("two DIFFERENT builds: discovery refuses", kind == "error" and "More than one" in val, val)
rec.check("two DIFFERENT builds: both are listed and CCX_PATH is suggested", kind == "error" and "ccx_static" in val and "CCX_PATH" in val, val)
kind, val = discover(d, ccx_path=str(b))
rec.check("explicit CCX_PATH (full path) wins over the ambiguity", kind == "path" and same_file(val, b), val)
kind, val = discover(d, ccx_path="ccx_static")
rec.check("explicit CCX_PATH given as a bare name resolves through PATH", kind == "path" and same_file(val, b), val)
kind, val = discover(d, ccx_path=str(d / ("missing" + EXE)))
rec.check("explicit CCX_PATH that does not exist is an error with NO fallback", kind == "error" and "explicitly" in val, val)
shutil.rmtree(base, ignore_errors=True)

base, d = new_dir()
(d / ("ccx" + EXE)).mkdir()  # a FOLDER with the executable's name
kind, val = discover(d)
rec.check("a folder named like the executable is not accepted", kind == "error", val)
shutil.rmtree(base, ignore_errors=True)

# ---- the platform hint of the LIVE not-found message
base, d = new_dir()
kind, val = discover(d)
if sys.platform == "win32":
    ok = kind == "error" and "set CCX_PATH=" in val and "$env:CCX_PATH" in val and "brew" not in val
elif sys.platform == "darwin":
    ok = kind == "error" and "brew install costerwi/calculix/calculix-ccx" in val
else:
    ok = kind == "error" and "brew" not in val and "CCX_PATH" in val
rec.check("live not-found message carries this platform's remedy (" + sys.platform + ")", ok, val)
shutil.rmtree(base, ignore_errors=True)

# ---- Windows-only facts
if IS_WINDOWS:
    base, d = new_dir()
    up = Path(d) / "CCX_STATIC.EXE"
    up.write_bytes(b"MZ\x90\x00upper")
    kind, val = discover(d)
    rec.check("Windows: CCX_STATIC.EXE (upper case) is found by the bare name ccx_static", kind == "path" and same_file(val, up), val)
    shutil.rmtree(base, ignore_errors=True)

    base, d = new_dir()
    one = fake(d, "ccx", b"MZ\x90\x00same-content")
    two = Path(d) / "ccx_static.exe"
    try:
        os.link(one, two)
        kind, val = discover(d)
        rec.info("hard-linked alias (recorded only)", "treated as: " + ("ONE executable -> " + str(val) if kind == "path" else "TWO -> " + val[:120]))
    except OSError as exc:
        rec.info("hard-link test [skipped]", repr(exc))
    shutil.rmtree(base, ignore_errors=True)

    rec.check("Windows: SYSTEMROOT is present in os.environ (dict(os.environ) keeps it for the solver)", bool(os.environ.get("SYSTEMROOT")))
else:
    rec.info("Windows-only facts (case-insensitive lookup, hard links, SYSTEMROOT) [skipped: not Windows]")

sys.exit(rec.finish())
