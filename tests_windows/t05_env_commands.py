"""T05 - W-010: the two commands shown in the Windows not-found message.

The message tells a person to type one command in cmd.exe and one in PowerShell.
The text is parsed out of the pipeline's own hint (so the test can never drift from
what is displayed) and, on Windows, both are actually executed; a child Python then
reports the value of CCX_PATH it sees. Parsing checks run on every OS.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import IS_WINDOWS, Recorder  # noqa: E402

from solving import solve_runner as sr  # noqa: E402

rec = Recorder("t05_env_commands", ["W-010"])
EXPECTED = "C:\\path\\to\\ccx.exe"


def extract(hint: str, label: str):
    for line in hint.splitlines():
        stripped = line.strip()
        if stripped.startswith(label):
            return stripped[len(label):].strip()
    return None


hint = sr._ccx_install_hint("win32")
cmd_cmd = extract(hint, "cmd.exe:")
ps_cmd = extract(hint, "PowerShell:")

# ---- CONTROLS (every OS)
rec.control("extract() returns None when the label is missing", extract("no labels here", "cmd.exe:") is None)
rec.control("extract() finds a label that is present", extract("  cmd.exe:   set X=1", "cmd.exe:") == "set X=1")

# ---- CHECKS (every OS): the hint contains both commands in the expected form
rec.check("the Windows hint contains a cmd.exe command starting with 'set CCX_PATH='", bool(cmd_cmd) and cmd_cmd.startswith("set CCX_PATH="), cmd_cmd)
rec.check("the Windows hint contains a PowerShell command starting with '$env:CCX_PATH'", bool(ps_cmd) and ps_cmd.startswith("$env:CCX_PATH"), ps_cmd)
rec.check("both commands point at the documented example path", bool(cmd_cmd) and bool(ps_cmd) and EXPECTED in cmd_cmd and EXPECTED in ps_cmd, (cmd_cmd, ps_cmd))

# ---- Windows only: execute them
tmp = Path(tempfile.mkdtemp(prefix="envcmd_"))
probe = tmp / "print_env.py"
probe.write_text("import os\nprint(os.environ.get('CCX_PATH', '<unset>'))\n", encoding="utf-8")
clean_env = {k: v for k, v in os.environ.items() if k != "CCX_PATH"}


def value_via_cmd(command_line: str) -> str:
    bat = tmp / "run.bat"
    bat.write_bytes(("@echo off\r\n" + command_line + "\r\n" + '"' + sys.executable + '" "' + str(probe) + '"\r\n').encode("ascii"))
    result = subprocess.run(["cmd.exe", "/d", "/c", str(bat)], capture_output=True, text=True, env=clean_env, timeout=60)
    return result.stdout.strip()


def value_via_powershell(command: str) -> str:
    script = command + "; & '" + sys.executable + "' '" + str(probe) + "'"
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", script],
        capture_output=True, text=True, env=clean_env, timeout=60,
    )
    return result.stdout.strip()


fake = tmp / "fake_ccx.exe"
fake.write_bytes(b"MZ\x90\x00fake-ccx")
pick = tmp / "pick.py"
pick.write_text(
    "import sys\nsys.path.insert(0, %r)\nfrom solving import solve_runner as sr\n"
    "try:\n    print(sr.check_solver_available())\nexcept Exception as exc:\n    print('ERROR: ' + str(exc)[:200])\n" % str(Path(__file__).resolve().parent.parent),
    encoding="utf-8",
)
ROOT_DIR = str(Path(__file__).resolve().parent.parent)


def same_path(a: str, b: str) -> bool:
    return os.path.normcase(os.path.realpath(a.strip())) == os.path.normcase(os.path.realpath(b.strip()))


def pickup_via_cmd(command_line: str) -> str:
    bat = tmp / "pick.bat"
    bat.write_bytes(("@echo off\r\n" + command_line + "\r\n" + '"' + sys.executable + '" "' + str(pick) + '"\r\n').encode("ascii"))
    result = subprocess.run(["cmd.exe", "/d", "/c", str(bat)], capture_output=True, text=True, env=clean_env, cwd=ROOT_DIR, timeout=120)
    return result.stdout.strip()


def pickup_via_powershell(command: str) -> str:
    script = command + "; & '" + sys.executable + "' '" + str(pick) + "'"
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", script],
        capture_output=True, text=True, env=clean_env, cwd=ROOT_DIR, timeout=120,
    )
    return result.stdout.strip()


if IS_WINDOWS and cmd_cmd and ps_cmd:
    # the same commands as shown, with only the example path replaced by a real (fake) executable
    cmd_real = cmd_cmd.replace(EXPECTED, str(fake))
    ps_real = ps_cmd.replace(EXPECTED, str(fake))
    rec.control("pickup helper (cmd.exe) does NOT report the fake exe when CCX_PATH points elsewhere", not same_path(pickup_via_cmd("set CCX_PATH=" + str(tmp / "nope.exe")), str(fake)))
    rec.control("pickup helper (PowerShell) does NOT report the fake exe when CCX_PATH points elsewhere", not same_path(pickup_via_powershell("$env:CCX_PATH = '" + str(tmp / "nope.exe") + "'"), str(fake)))
    rec.guard("cmd.exe: after the shown command, check_solver_available finds the executable", lambda: (same_path(pickup_via_cmd(cmd_real), str(fake)), "output=" + repr(pickup_via_cmd(cmd_real))))
    rec.guard("PowerShell: after the shown command, check_solver_available finds the executable", lambda: (same_path(pickup_via_powershell(ps_real), str(fake)), "output=" + repr(pickup_via_powershell(ps_real))))
    rec.control("cmd.exe helper can detect a DIFFERENT value", value_via_cmd("set CCX_PATH=other_value") != EXPECTED)
    rec.control("PowerShell helper can detect a DIFFERENT value", value_via_powershell("$env:CCX_PATH = 'other_value'") != EXPECTED)
    rec.guard("cmd.exe: the command shown in the message sets CCX_PATH as typed", lambda: (value_via_cmd(cmd_cmd) == EXPECTED, "value=" + repr(value_via_cmd(cmd_cmd))))
    rec.guard("PowerShell: the command shown in the message sets CCX_PATH as typed", lambda: (value_via_powershell(ps_cmd) == EXPECTED, "value=" + repr(value_via_powershell(ps_cmd))))
else:
    rec.info("executing the commands in cmd.exe and PowerShell [skipped: not Windows]")

sys.exit(rec.finish())
