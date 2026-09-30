"""T00 - every tracked module compiles and imports (foundation for all other tests).

Covers no single register entry; it is the precondition for all of them and also
records the versions of the interpreter and the third-party packages (INFO).
"""

import importlib
import importlib.metadata as md
import py_compile
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import ROOT, Recorder  # noqa: E402

rec = Recorder("t00_imports", ["foundation"])

try:
    tracked = subprocess.run(
        ["git", "ls-files", "*.py"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
except (subprocess.CalledProcessError, OSError) as exc:
    rec.check("git ls-files works (needed to list the modules)", False, repr(exc)[:300])
    sys.exit(rec.finish())
SKIP_PREFIXES = ("tests_windows/", "projects/", "fixtures/")
sources = [p for p in tracked if not p.startswith(SKIP_PREFIXES)]
rec.info("tracked .py files", str(len(tracked)) + " tracked, " + str(len(sources)) + " checked")


def compiles(path: str) -> tuple:
    try:
        with tempfile.TemporaryDirectory() as tmp:
            py_compile.compile(str(ROOT / path), cfile=str(Path(tmp) / "x.pyc"), doraise=True)
        return True, ""
    except py_compile.PyCompileError as exc:
        return False, str(exc)[:300]


def module_name(path: str) -> str:
    name = path[:-3].replace("/", ".")
    return name[: -len(".__init__")] if name.endswith(".__init__") else name


def imports(name: str) -> tuple:
    try:
        importlib.import_module(name)
        return True, ""
    except BaseException as exc:  # noqa: BLE001
        return False, type(exc).__name__ + ": " + str(exc)[:300]


# CONTROLS: the SAME helpers must be able to fail
bad_src = Path(tempfile.mkdtemp()) / "broken.py"
bad_src.write_text("def broken(:\n", encoding="utf-8")
rec.control("compile helper detects a syntax error", compiles(str(bad_src))[0] is False)
rec.control("import helper detects a module that does not exist", imports("no_such_module_xyz_123")[0] is False)

for path in sources:
    rec.guard("compiles: " + path, lambda p=path: compiles(p))
for path in sources:
    rec.guard("imports: " + module_name(path), lambda p=path: imports(module_name(p)))

# INFO: versions
rec.info("python", sys.version.replace("\n", " "))
for dist in ("gmsh", "numpy", "scipy", "pygccx", "pyvista", "vtk", "ccx2paraview", "matplotlib"):
    try:
        rec.info("package " + dist, md.version(dist))
    except md.PackageNotFoundError:
        rec.info("package " + dist, "NOT INSTALLED")
try:
    import tkinter  # noqa: F401

    rec.info("tkinter importable", "yes")
except Exception as exc:  # noqa: BLE001
    rec.info("tkinter importable", "NO: " + repr(exc))

sys.exit(rec.finish())
