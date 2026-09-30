"""T06 - W-001: the Windows launcher fea.bat, run for real from cmd.exe and PowerShell.

A copy of the tracked files is placed in a folder whose path contains a space, with its own
real virtual environment (python -m venv, no packages needed: cli.py imports only the
standard library and core/ for the commands used here). Then fea.bat is started the way a
person would type it, and its output and exit codes are asserted: arguments (including one
with a space) reach cli.py, the exit code comes back, the interactive menu starts and ends
cleanly when input is at end-of-file, and the missing-virtual-environment message appears
with exit code 1. Windows only; elsewhere every row is an INFO so the file can be checked
on a Mac first.
"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import IS_WINDOWS, ROOT, Recorder  # noqa: E402

rec = Recorder("t06_launcher", ["W-001"])

if not IS_WINDOWS:
    rec.info("launcher tests [skipped: not Windows]", "fea.bat is run in cmd.exe and PowerShell on Windows only")
    sys.exit(rec.finish())

tmp = Path(tempfile.mkdtemp(prefix="lau_"))
SPACE_DIR = tmp / "Path With Space" / "fea copy"
NOVENV_DIR = tmp / "No Venv Here" / "fea copy"
BROKEN_DIR = tmp / "Broken Launcher" / "fea copy"
WRAP = tmp / "wrap"
EMPTY = tmp / "empty cwd"
for d in (SPACE_DIR, NOVENV_DIR, BROKEN_DIR, WRAP, EMPTY):
    d.mkdir(parents=True)

# ---- set up: a copy of the tracked files, its own venv, and two reduced copies
files = [f for f in subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\0") if f]
for rel in files:
    src = ROOT / rel
    if src.is_file():
        dst = SPACE_DIR / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)  # bytes preserved, so the CRLF of fea.bat is preserved
made = subprocess.run([sys.executable, "-m", "venv", str(SPACE_DIR / ".venv")], capture_output=True, text=True)
rec.check("set-up: a real venv was created inside the folder with a space", made.returncode == 0 and (SPACE_DIR / ".venv" / "Scripts" / "python.exe").is_file(), (made.stderr or made.stdout)[-200:])
shutil.copyfile(SPACE_DIR / "fea.bat", NOVENV_DIR / "fea.bat")
(BROKEN_DIR / "fea.bat").write_bytes(b"@echo off\r\nexit /b 0\r\n")
BAT = SPACE_DIR / "fea.bat"
CLEAN_ENV = {k: v for k, v in os.environ.items() if k != "CCX_PATH"}


def run_cmd(lines: str, cwd=EMPTY, stdin=subprocess.DEVNULL):
    """Type `lines` into cmd.exe via a wrapper .bat (no quoting pitfalls); return (rc, out, err)."""
    wrapper = WRAP / ("case_%d.bat" % len(list(WRAP.iterdir())))
    wrapper.write_bytes(("@echo off\r\n" + lines + "\r\nexit /b %errorlevel%\r\n").encode("ascii"))
    r = subprocess.run(["cmd.exe", "/d", "/c", str(wrapper)], capture_output=True, text=True, cwd=str(cwd), stdin=stdin, env=CLEAN_ENV, timeout=180)
    return r.returncode, r.stdout, r.stderr


def run_ps(lines: str, cwd=EMPTY):
    script = WRAP / ("case_%d.ps1" % len(list(WRAP.iterdir())))
    script.write_bytes((lines + "\r\nexit $LASTEXITCODE\r\n").encode("ascii"))
    r = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(script)], capture_output=True, text=True, cwd=str(cwd), stdin=subprocess.DEVNULL, env=CLEAN_ENV, timeout=180)
    return r.returncode, r.stdout, r.stderr


def unknown_command_ok(bat: Path, arg="bogus_cmd", expect=None) -> tuple:
    rc, out, err = run_cmd('call "%s" %s' % (bat, arg if " " not in arg else '"%s"' % arg))
    want = expect or ("Unknown command '%s'" % arg)
    return (rc == 1 and want in out), "rc=%s out=%r err=%r" % (rc, out[-160:], err[-160:])


def missing_venv_ok(bat: Path) -> tuple:
    rc, out, err = run_cmd('call "%s" list' % bat)
    return (rc == 1 and "No virtual environment at" in err), "rc=%s err=%r" % (rc, err[-200:])


# ---- CONTROLS: the helpers must be able to fail
rec.control("helper: a launcher that never starts Python does NOT look like a working launcher", unknown_command_ok(BROKEN_DIR / "fea.bat")[0] is False)
rec.control("helper: the missing-venv check does NOT fire for a copy that HAS its venv", missing_venv_ok(BAT)[0] is False)

# ---- CHECKS in cmd.exe
data = BAT.read_bytes()
rec.check("fea.bat is CRLF-only in this checkout (.gitattributes applied)", b"\r\n" in data and data.count(b"\n") == data.count(b"\r\n"), "crlf=%d lf=%d" % (data.count(b"\r\n"), data.count(b"\n")))
rc, out, err = run_cmd('call "%s" --help' % BAT)
rec.check("cmd.exe, from another folder: --help reaches cli.py (exit 0, usage printed)", rc == 0 and len(out.strip()) > 0, "rc=%s out=%r err=%r" % (rc, out[-200:], err[-200:]))
rec.guard("cmd.exe: an unknown command gives exit code 1 and cli.py's message", lambda: unknown_command_ok(BAT))
rec.guard("cmd.exe: an argument containing a space reaches cli.py intact", lambda: unknown_command_ok(BAT, arg="two words"))
rc, out, err = run_cmd('cd /d "%s"\r\ncall fea.bat bogus_cmd' % SPACE_DIR)
rec.check("cmd.exe, started from inside the folder with a space (no path given): works", rc == 1 and "Unknown command 'bogus_cmd'" in out, "rc=%s out=%r err=%r" % (rc, out[-160:], err[-160:]))
rc, out, err = run_cmd('call "%s" list' % BAT)
rec.check("cmd.exe: 'list' prints the projects (beam_cantilever is listed, exit 0)", rc == 0 and "beam_cantilever" in out, "rc=%s out=%r err=%r" % (rc, out[-200:], err[-160:]))
rc, out, err = run_cmd('call "%s"' % BAT)
rec.check("cmd.exe: the interactive menu starts (banner printed) and ends cleanly when input is at end-of-file (exit 0)", rc == 0 and "FEA PIPELINE" in out, "rc=%s out=%r err=%r" % (rc, out[-200:], err[-160:]))
rec.guard("cmd.exe: a folder without a venv gives the missing-venv message on stderr and exit code 1", lambda: missing_venv_ok(NOVENV_DIR / "fea.bat"))
rc, out, err = run_cmd('call "%s" list' % (NOVENV_DIR / "fea.bat"))
rec.check("the missing-venv message names the folder (spaces intact)", "No Venv Here" in err, err[-200:])
rec.info("missing-venv message text as printed", err.strip()[:300])

# ---- CHECKS in PowerShell
rc, out, err = run_ps("& '%s' bogus_cmd" % BAT)
rec.check("PowerShell: & 'path with space\\fea.bat' arg -> exit code 1 and cli.py's message", rc == 1 and "Unknown command 'bogus_cmd'" in out, "rc=%s out=%r err=%r" % (rc, out[-160:], err[-200:]))
rc, out, err = run_ps("Set-Location '%s'\r\n.\\fea.bat --help" % SPACE_DIR)
rec.check("PowerShell: .\\fea.bat --help from inside the folder with a space works (exit 0)", rc == 0 and len(out.strip()) > 0, "rc=%s out=%r err=%r" % (rc, out[-160:], err[-200:]))

shutil.rmtree(tmp, ignore_errors=True)
sys.exit(rec.finish())
