"""T09 - W-008 / W-009 / W-025 context: a REAL CalculiX, run headless.

On Windows the workflow downloads Guido Dhondt's own Windows package (dhondt.de) and sets
REAL_CCX_EXE to its ccx_static.exe. On a Mac or Linux box (for validating this file) the
installed ccx is used instead. Nothing here needs the pipeline's meshing or solving code
except check_solver_available().

What is asserted:
  * the executable starts and reports a version;
  * the pipeline's own discovery finds it, by bare name on PATH and by explicit CCX_PATH;
  * a one-element tension test (written by hand, so the answer is known in closed form) is
    solved from a folder with a space in its path and reproduces the closed-form displacements
    and stress; a deliberately wrong input (double the modulus) is detected as a mismatch;
  * facts about exit codes are RECORDED (a broken input, and a terminated child process).
"""

import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import IS_WINDOWS, Recorder  # noqa: E402

from solving import solve_runner as sr  # noqa: E402

rec = Recorder("t09_real_ccx", ["W-008", "W-009", "W-025"])

exe = os.environ.get("REAL_CCX_EXE", "").strip()
source = "REAL_CCX_EXE (workflow download)"
if not exe and not IS_WINDOWS:
    exe = shutil.which("ccx") or ""
    source = "ccx found on PATH (validation on a non-Windows machine)"
if not exe or not Path(exe).is_file():
    rec.info("real CalculiX [skipped: none available]", "REAL_CCX_EXE=" + repr(os.environ.get("REAL_CCX_EXE")) + " (the download step failed or was skipped)")
    sys.exit(rec.finish())
exe = str(Path(exe).resolve())
exe_dir = str(Path(exe).parent)
rec.info("executable", exe + "  [" + source + "]")
rec.info("download source and zip sha256 (set by the workflow step)", "url=%s zip_sha256=%s" % (os.environ.get("REAL_CCX_SOURCE", "none"), os.environ.get("REAL_CCX_ZIP_SHA256", "none")))
rec.info("executable size and sha256", str(Path(exe).stat().st_size) + " bytes, " + hashlib.sha256(Path(exe).read_bytes()).hexdigest())
rec.info("files next to the executable", ", ".join(sorted(p.name for p in Path(exe_dir).iterdir()))[:700])

clean_env = {k: v for k, v in os.environ.items() if k != "CCX_PATH"}
clean_env["OMP_NUM_THREADS"] = "1"

# ---- 1. it starts
try:
    v = subprocess.run([exe, "-v"], capture_output=True, text=True, env=clean_env, timeout=120)
    vout = (v.stdout + v.stderr).strip()
    rec.check("'ccx -v' starts and prints a version", "Version" in vout, "rc=%s out=%r" % (v.returncode, vout[:200]))
    rec.info("ccx -v exit code", str(v.returncode))
except Exception as exc:  # noqa: BLE001
    rec.check("'ccx -v' starts and prints a version", False, repr(exc))

# ---- 2. the pipeline's discovery finds it
def same(a, b) -> bool:
    return os.path.normcase(os.path.realpath(str(a))) == os.path.normcase(os.path.realpath(str(b)))


def discover(env_changes: dict):
    saved = {k: os.environ.get(k) for k in env_changes}
    try:
        for k, val in env_changes.items():
            if val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = val
        return sr.check_solver_available()
    finally:
        for k, val in saved.items():
            if val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = val


rec.guard("discovery: explicit CCX_PATH (full path) returns this executable", lambda: (same(discover({"CCX_PATH": exe}), exe), exe))
candidates = {"ccx", "ccx_static", "ccx_2.23"}
stem = Path(exe).stem.lower() if IS_WINDOWS else Path(exe).name.lower()
if stem in candidates:
    rec.guard("discovery: with only its folder on PATH, the bare names find this executable", lambda: (same(discover({"CCX_PATH": None, "PATH": exe_dir}), exe), exe_dir))
else:
    rec.info("discovery by bare name [skipped: the executable is named " + Path(exe).name + ", not one of " + ", ".join(sorted(candidates)) + "]")

# ---- 3. a one-element tension test with a closed-form answer
MODULUS, NU, FORCE = 210000.0, 0.3, 100.0           # MPa, -, N on a 1 mm x 1 mm face
EPS = FORCE / MODULUS                                # 4.7619e-4
EXPECT_UX, EXPECT_LAT = EPS, -NU * EPS               # 4.7619e-4 mm, -1.4286e-4 mm
INP = """*NODE, NSET=NALL
1, 0., 0., 0.
2, 1., 0., 0.
3, 1., 1., 0.
4, 0., 1., 0.
5, 0., 0., 1.
6, 1., 0., 1.
7, 1., 1., 1.
8, 0., 1., 1.
*ELEMENT, TYPE=C3D8, ELSET=EALL
1, 1, 2, 3, 4, 5, 6, 7, 8
*MATERIAL, NAME=STEEL
*ELASTIC
{E}, 0.3
*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL
*BOUNDARY
1, 1, 1
4, 1, 1
5, 1, 1
8, 1, 1
1, 2, 2
2, 2, 2
5, 2, 2
6, 2, 2
1, 3, 3
2, 3, 3
3, 3, 3
4, 3, 3
*STEP
*STATIC
*CLOAD
2, 1, 25.
3, 1, 25.
6, 1, 25.
7, 1, 25.
*NODE PRINT, NSET=NALL
U
*EL PRINT, ELSET=EALL
S
*END STEP
"""
work = Path(tempfile.mkdtemp(prefix="ccx_")) / "Path With Space" / "solve folder"
work.mkdir(parents=True)


def solve(job: str, modulus: float, threads: str = "1"):
    (work / (job + ".inp")).write_text(INP.replace("{E}", repr(modulus)), encoding="ascii", newline="\n")
    env = dict(clean_env)
    env["OMP_NUM_THREADS"] = threads
    t0 = time.time()
    r = subprocess.run([exe, "-i", job], cwd=str(work), capture_output=True, text=True, env=env, timeout=300)
    return r, time.time() - t0


def parse_dat(job: str):
    """Return ({node: (ux, uy, uz)}, [(sxx, syy, szz, sxy, sxz, syz) per integration point]) or None."""
    path = work / (job + ".dat")
    if not path.is_file():
        return None
    text = path.read_text(errors="replace")
    disp, stress, mode = {}, [], None
    for line in text.splitlines():
        low = line.strip().lower()
        if low.startswith("displacements"):
            mode = "u"
            continue
        if low.startswith("stresses"):
            mode = "s"
            continue
        parts = line.split()
        try:
            nums = [float(p) for p in parts]
        except ValueError:
            continue
        if mode == "u" and len(nums) == 4:
            disp[int(nums[0])] = tuple(nums[1:])
        elif mode == "s" and len(nums) == 8:
            stress.append(tuple(nums[2:]))
    return (disp, stress) if disp and stress else None


def close(a: float, b: float, rel: float = 1e-5, floor: float = 1e-9) -> bool:
    return abs(a - b) <= max(rel * abs(b), floor)


def answer_is_right(parsed) -> tuple:
    """(True/False, detail): are the displacements and the stress the closed-form ones?"""
    if not parsed:
        return False, "no parsed output"
    disp, stress = parsed
    try:
        ok_u = all(close(disp[n][0], EXPECT_UX) for n in (2, 3, 6, 7)) and all(close(disp[n][1], EXPECT_LAT) for n in (3, 4, 7, 8)) and all(close(disp[n][2], EXPECT_LAT) for n in (5, 6, 7, 8))
        ok_s = len(stress) == 8 and all(abs(s[0] - FORCE) < 1e-3 and all(abs(x) < 1e-3 for x in s[1:]) for s in stress)
    except KeyError as exc:
        return False, "missing node " + str(exc)
    return ok_u and ok_s, "ux(2)=%r uy(3)=%r uz(5)=%r sxx(ip1)=%r" % (disp.get(2), disp.get(3), disp.get(5), stress[0] if stress else None)


# CONTROLS: the comparison must be able to fail
rec.control("parser returns None when the output file is missing", parse_dat("does_not_exist") is None)
r_bad, _ = solve("cube_wrong_modulus", MODULUS * 2)
bad_parsed = parse_dat("cube_wrong_modulus")
rec.control("the comparison REJECTS a solve with double the modulus (answer_is_right is False)", bad_parsed is not None and answer_is_right(bad_parsed)[0] is False, answer_is_right(bad_parsed)[1] if bad_parsed else "no output")

r, seconds = solve("cube", MODULUS)
rec.check("ccx solves the one-element test from a folder with a space: exit code 0", r.returncode == 0, "rc=%s stderr=%r stdout tail=%r" % (r.returncode, r.stderr[-200:], r.stdout[-300:]))
rec.check("the expected output files exist (.dat, .frd, .sta)", all((work / ("cube" + ext)).is_file() for ext in (".dat", ".frd", ".sta")), ", ".join(sorted(p.name for p in work.glob("cube.*"))))
ok, detail = answer_is_right(parse_dat("cube"))
rec.check("the displacements and the stress equal the closed-form values (ux=4.7619e-4 mm, lateral=-1.4286e-4 mm, sxx=100 MPa)", ok, detail)
rec.info("solve time, seconds", "%.2f" % seconds)
rec.info("files produced by ccx", ", ".join(sorted(p.name for p in work.iterdir() if p.stem == "cube" or p.name.startswith("spooles"))))
r2, _ = solve("cube_t2", MODULUS, threads="2")
ok2, detail2 = answer_is_right(parse_dat("cube_t2"))
rec.check("the same test with OMP_NUM_THREADS=2 also gives the closed-form answer", r2.returncode == 0 and ok2, "rc=%s %s" % (r2.returncode, detail2))

# ---- 4. exit codes: recorded facts for W-009
(work / "broken.inp").write_text("*NODE\n1, 0., 0., 0.\n*ELEMENT, TYPE=C3D8, ELSET=EALL\n1, 1, 2, 3, 4, 5, 6, 7, 8\n*SOLID SECTION, ELSET=EALL, MATERIAL=NOPE\n*STEP\n*STATIC\n*END STEP\n", encoding="ascii", newline="\n")
rb = subprocess.run([exe, "-i", "broken"], cwd=str(work), capture_output=True, text=True, env=clean_env, timeout=300)
rec.info("exit code of ccx for an invalid input (a material that does not exist)", "rc=%s ; stdout has *ERROR: %s" % (rb.returncode, "*ERROR" in rb.stdout))
rec.check("an invalid input is reported by a NON-ZERO exit code and an *ERROR line (the pipeline relies on the exit code)", rb.returncode != 0 and "*ERROR" in rb.stdout, "rc=%s tail=%r" % (rb.returncode, rb.stdout[-300:]))
rm = subprocess.run([exe, "-i", "no_such_job"], cwd=str(work), capture_output=True, text=True, env=clean_env, timeout=300)
rec.info("exit code of ccx when the input file does not exist", "rc=%s ; %r" % (rm.returncode, (rm.stdout + rm.stderr)[-160:]))
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
time.sleep(1.0)
child.terminate()
term_rc = child.wait(timeout=60)
rec.info("return code of a child process that was terminated", str(term_rc))
rec.windows_guard("W-009: on Windows a terminated child reports a POSITIVE return code (so a 'negative code means killed' test can never fire)", lambda: (term_rc > 0, "rc=%s" % term_rc))
rec.windows_guard("W-009: on Windows ccx was not killed by a signal: its exit code for the broken input is not negative", lambda: (rb.returncode >= 0, "rc=%s" % rb.returncode))

shutil.rmtree(work.parent.parent, ignore_errors=True)
sys.exit(rec.finish())
