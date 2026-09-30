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
setup steps.

## Running it

```
./fea
```

Opens the interactive menu. Direct commands (`fea run`, `fea view`,
`fea tag`, `fea check`) are also available — see `fea --help`.

## Status

Actively developed on macOS; Windows compatibility work in progress (see
CI). Not yet verified on a real Windows machine outside GitHub Actions.
