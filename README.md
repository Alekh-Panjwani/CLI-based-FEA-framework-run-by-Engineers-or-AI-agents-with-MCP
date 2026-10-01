# Python-Offline-Autonomous-FEA-User-and-Agentic-Toolkit

Offline, Python-based finite element analysis pipeline. Give it a STEP file;
it meshes (Gmsh), solves (CalculiX), and validates the results — no cloud
dependency, no license server, and no GUI required to run it.

Menu-driven for interactive use, and fully scriptable/agent-drivable for
automated or unattended runs.

## What it does

STEP file -> tag geometry (loads, constraints) -> mesh -> solve -> validated
results (stress, displacement, equilibrium checks, convergence).

## Requirements

- Python 3.12
- [Gmsh](https://gmsh.info/) (meshing)
- [CalculiX](http://www.calculix.de/) (`ccx`, solver)
- pygccx (installed from a release wheel; not on PyPI)

See `docs/requirements.txt` and `docs/SETUP_HUMAN.md` for exact versions and
setup steps. On Windows follow `docs/SETUP_HUMAN_WINDOWS.md` (or hand
`docs/SETUP_AGENT_WINDOWS.md` to an AI agent).

## Running it

```
./fea            (macOS, Linux)
.\fea.bat         (Windows PowerShell; just fea in cmd.exe)
```

Opens the interactive menu. Direct commands (`fea run`, `fea view`,
`fea tag`, `fea check`) are also available — see `fea --help`.

## Status

Actively developed on macOS. On Windows the whole calculation (STEP import,
meshing, solve with CalculiX 2.23, results, equilibrium check) is verified
headless on GitHub Actions, on Windows Server 2022 and 2025, with every change
to the code (see `.github/workflows/windows-ci.yml`). Not yet verified on a
real Windows desktop: the clickable windows (Gmsh tagging and viewing, the
results viewer, ParaView) are untested. What is and is not checked is listed in
`docs/SETUP_HUMAN_WINDOWS.md`; the checks a person with a desktop can do are in
`docs/WINDOWS_DESKTOP_CHECKLIST.md`.
