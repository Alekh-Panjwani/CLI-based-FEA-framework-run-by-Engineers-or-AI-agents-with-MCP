# Agent Setup Instructions - Windows

**Audience:** an AI coding agent (the Claude VS Code extension or equivalent)
installing and commissioning this pipeline on a user's Windows machine. The
macOS version is `SETUP_AGENT.md`; the guide for a person is
`SETUP_HUMAN_WINDOWS.md`, which has the same steps with explanations.

**Target environment:** Windows 10 or 11, PowerShell. The user is a mechanical
engineer, not a programmer: explain what you are doing in engineering terms.
Everything below is verified headless on Windows Server 2022 and 2025 unless a
step says **[not checked]**. Windows has not been tried on a desktop with a
screen, so every window (Gmsh, the results viewer, ParaView) is the user's to
open and judge.

---

## Objective

Reach a state where these two commands succeed, in this order:

```powershell
.\.venv\Scripts\python.exe -c "from pathlib import Path; from tools import mesh_menu; mesh_menu.build_run_mesh(Path('projects/beam_cantilever'), 'my_first_run', 'tet', 5.0)"
.\fea.bat run beam_cantilever my_first_run --no-vtu
```

The second must exit with code 0, print `BALANCED`, and report a maximum
displacement within 0.5 % of the closed-form 4.14508 mm. That one run exercises
STEP import, meshing, input generation, the real solver, result parsing and the
equilibrium check. Nothing short of it proves the installation.

---

## Constraints - do not violate these

1. **Do not substitute a different solver, mesher or FEA library** (not
   FreeCAD FEM, `pyccx`, `pycalculix`, FEniCS ...). The stack is Gmsh + pygccx +
   CalculiX.
2. **Do not change the element order, the unit system, the fingerprint
   tolerances in `core\pipeline_config.py`, or any material value.** Do not add
   `try`/`except` that swallows `PipelineError`.
3. **Do not run `pip install pygccx`.** It is not on PyPI. Follow Step 4.
4. **Do not change `CCX_NUM_THREADS` or `CCX_EQUATION_SOLVER_THREADS`.** The
   pipeline pins the equation solver to one thread on purpose; on this Windows
   build the same model run unpinned at four threads gave different answers on
   different runs.
5. **Do not activate the virtual environment and do not change PowerShell's
   execution policy.** Call `.\.venv\Scripts\python.exe` by its path.
6. **Never send synthetic input events - mouse clicks, keystrokes or keyboard
   shortcuts - to any window.** You cannot verify which window has focus.
   Launch a window, report that it launched, and hand the visual check to the
   user.
7. **Do not change system settings, install software silently, or disable
   antivirus.** Stop and ask the user for anything that needs administrator
   rights (the Python installer in Step 1 may). Downloads below are from the
   named sites only; verify each hash before using the file.
8. **Do not edit a test, a tolerance or an assertion to reach a green result.**

---

## Step 1 - Prerequisites

```powershell
python --version
```

Must print `Python 3.12.` + a number. If Python is missing or is not 3.12, ask
the user to install it from <https://www.python.org/downloads/windows/> with
**Add python.exe to PATH** ticked, then open a new PowerShell. **[not checked]**
Do not use Python 3.13 or newer (untested).

Work from the pipeline root (the folder that contains `fea.bat`). A path with
spaces or non-English letters is fine.

---

## Step 2 - Virtual environment and packages

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r docs\requirements.txt
```

**Gate:** each command exits 0. (`docs\requirements.txt` is the file's real
location. The `fea.bat` missing-environment message names `requirements.txt`
without `docs\`; that wording is a known mistake.)

---

## Step 3 - pygccx

pygccx is a wheel on GitHub releases, not on PyPI.

1. Download the `.whl` asset of release **v0.3.0** from
   <https://github.com/calculix/pygccx/releases> (with `gh` if it is installed:
   `gh release download v0.3.0 --repo calculix/pygccx --pattern "*.whl" --dir wheel`;
   otherwise ask the user to download it in a browser).
2. Verify:

```powershell
(Get-FileHash .\wheel\pygccx-0.3.0-py3-none-any.whl -Algorithm SHA256).Hash.ToLower()
```

**Gate:** it equals `278a7006934cc7459950de319bcea09aca7c04059bd78a4272ab26101293c6eb`.
If not, stop and report; do not install it.

3. Install:

```powershell
.\.venv\Scripts\python.exe -m pip install .\wheel\pygccx-0.3.0-py3-none-any.whl
.\.venv\Scripts\python.exe -c "import gmsh, pygccx, numpy, scipy; print('All packages OK')"
```

**Gate:** it prints `All packages OK`.

---

## Step 4 - CalculiX

CalculiX has no Windows installer. Use Guido Dhondt's build:

```powershell
Invoke-WebRequest -Uri https://www.dhondt.de/calculix_2.23_4win.zip -OutFile calculix_2.23_4win.zip -UseBasicParsing
(Get-FileHash .\calculix_2.23_4win.zip -Algorithm SHA256).Hash
```

**Gate:** the hash equals
`87FC4E1721DF37370EC67D0A244BB14F9BF804B0A95DF49E2AE7369D30EC72E8`. If it does
not, stop and tell the user: Dhondt may have published a new file, which has not
been checked by this project; do not proceed without their decision.

```powershell
Expand-Archive .\calculix_2.23_4win.zip -DestinationPath C:\CalculiX
$env:CCX_PATH = 'C:\CalculiX\calculix_2.23_4win\ccx_static.exe'
& $env:CCX_PATH -v
```

**Gate:** it prints `This is Version 2.23`. The exit code is 201; that is normal
for this build. The solver file is `ccx_static.exe` (41861637 bytes); the other
programs in the folder are not used.

`$env:CCX_PATH` lasts for this PowerShell window. To keep it for the user, ask
before running `setx CCX_PATH "C:\CalculiX\calculix_2.23_4win\ccx_static.exe"`
(**[not checked]**; takes effect in new windows). Alternatively the folder
`C:\CalculiX\calculix_2.23_4win` on PATH is found by name; with two different
CalculiX builds on PATH the pipeline refuses to choose and asks for `CCX_PATH`.

---

## Step 5 - Gmsh program (optional)

Needed only for tagging and the viewers; meshing uses the Python package.

```powershell
.\.venv\Scripts\python.exe -c "import gmsh; print(gmsh.__version__)"
```

Download `https://gmsh.info/bin/Windows/gmsh-VERSION-Windows64.zip` (VERSION from
the line above; 4.15.2 was checked), unpack it, and set
`$env:GMSH_APP = '<path>\gmsh.exe'` or put its folder on PATH (both ways are
verified to be found). Do not point `GMSH_APP` at the file the `gmsh` package
puts in `.venv\Scripts` - it is only a launcher. Launching the window and
looking at it are **[not checked]**: report that it launched, nothing more.

---

## Step 6 - Commissioning run

From the pipeline root, in the window where `CCX_PATH` is set:

```powershell
.\.venv\Scripts\python.exe -c "from pathlib import Path; from tools import mesh_menu; mesh_menu.build_run_mesh(Path('projects/beam_cantilever'), 'my_first_run', 'tet', 5.0)"
.\fea.bat run beam_cantilever my_first_run --no-vtu
```

(`--no-vtu` skips the ParaView export, which is not verified on Windows.)

**Acceptance criteria - all must hold:**

| Check | Expected |
|---|---|
| Exit code of the second command | `0` |
| Mesh | tet, about 13165 nodes (13155 to 13213 depending on the computer) |
| Max magnitude (displacement) | 4.14064 mm on the verified machines; within 0.5 % of 4.14508 mm |
| Peak away from constraints | about 145.5 MPa |
| Equilibrium | `BALANCED`, residual about 0.0015 N of 500 N |
| Files | `.inp`, `.frd`, `_solver.log`, `summary.txt`, `equilibrium.txt`, `parsed_results.npz` in `projects\beam_cantilever\runs\my_first_run\results` |
| Solver log | `exit status: 0` |

The raw "Max von Mises" (about 150 MPa) sits at the clamp and is a numerical
artefact; do not quote it. The displacement is legitimately a little below the
closed-form value (full clamping stiffens the model).

---

## Step 7 - Optional second check

`fixtures\mac_reference` holds the owner's hex mesh and its results. Solving that
mesh in a copy of the run folder must give 4.14149 mm and a clean peak of
146.173 MPa to the printed digits. The exact steps are PART 4 of
`tests_windows\t10_end_to_end.py`. Only do this if asked.

Connecting an AI program (MCP), only when the user asks: follow that section of `SETUP_AGENT.md`, with `.\fea.bat mcp --print-config` as the command; the block then names `fea.bat`. Untested on Windows (tag W-081 in `cli.py`).

---

## Known cosmetic issues - do not "fix" them

- Older versions of `fea new` printed `open projects/<name>/geometry` (a macOS
  command); it now prints `explorer projects\<name>\geometry` on Windows.
- The results window needs working OpenGL graphics drivers; on a machine without
  them (a cloud Windows Server) the render step crashes with `osmesa.dll not
  found`. Do not try to "fix" that by installing Mesa; report it to the user.
- When the solver is ended from outside, the pipeline says `CalculiX was stopped
  before it finished (exit status 1)`. That is the expected message, not a bug.
- The macOS guide's commands (`mkdir -p`, `cp`, `open`, `source`) do not apply.

---

## Reporting back

State which gates passed and which did not. If Step 6 does not reach the
criteria, report the actual numbers next to the expected ones and the contents
of `results\*_solver.log`; do not adjust tolerances or swap components. When you
launch a window (Step 5), say that it launched and hand the visual check to the
user. List plainly what you did not verify. If the user has a Windows desktop,
point them to `WINDOWS_DESKTOP_CHECKLIST.md`: its checks are the ones nothing
automatic can do.
