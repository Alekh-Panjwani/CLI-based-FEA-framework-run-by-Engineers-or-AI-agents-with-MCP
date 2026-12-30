# CLI based FEA Framework for Engineers and AI Agents with MCP

Give it a STEP file and it meshes the part, solves it, checks the answer and
writes a report. It runs offline on your own computer, using two open-source
programs: [Gmsh](https://gmsh.info/) for meshing and
[CalculiX](https://www.calculix.de/) for solving.

You can work it yourself through a numbered menu, or let an AI agent run the
same steps with commands. Either way, fixed rules judge the result. The person
or agent who ran the analysis does not get to decide whether it passed.
(Modal and buckling results are not judged yet, except in the built-in test
cases, and the run summary says so.)

## How it works

```
STEP file  →  name the faces  →  set supports and loads  →  mesh  →  solve  →  checks  →  report
```

Each analysis is called a *run* and has its own folder. To try another load,
material or mesh, copy a run and change that one value.

## What it can do

| | |
|---|---|
| **Analyses** | Linear static, large deflection, plasticity, natural frequencies (modal), buckling |
| **Loads and supports** | Force (centred or offset), pressure, gravity, prescribed displacement, fixed faces, faces or edges held in one direction |
| **Meshing** | Tetrahedral for any single solid; hexahedral for rectangular bars and blocks; automatic sizing within a node limit |
| **Checks** | Force and moment balance, yield, mesh convergence, repeatability of the solver, comparison with textbook and NAFEMS answers |
| **Results** | HTML report, 3D viewer, ParaView files, reaction at any support |
| **For AI agents** | Every step as a command, JSON output, an MCP server and an operator manual |

**Partly built:** loads that change over time, rotating parts (centrifugal
load) and supports in local axes can be set up, but not solved yet.

**Not built:** contact, assemblies, thermal, dynamics, local mesh refinement.

## Start here

1. **Install it:** [macOS](Docs_README/How_to_setup/SETUP_HUMAN.md) or
   [Windows](Docs_README/How_to_setup/SETUP_HUMAN_WINDOWS.md). Both guides end
   with a small test analysis.
2. **Learn to use it:** [How to use](Docs_README/HOW_TO_USE.md) takes you from a
   STEP file to a checked result.
3. **Open the menu:** `./fea` on macOS, `.\fea.bat` on Windows.

To see how it is built, there are two short illustrated PDFs:
[System architecture](Docs_README/Project%20Architecture%20%26%20Design/1_System_Architecture.pdf) and
[How an analysis runs](Docs_README/Project%20Architecture%20%26%20Design/2_How_an_Analysis_Runs.pdf).

## Finding your way around

| Where | What is there |
|---|---|
| `Docs_README/` | Guides for people. Installation is in `How_to_setup/`, drawings of the design in `Project Architecture & Design/` |
| `OPERATOR_MANUAL_FOR_AI.md` | The full reference, written for AI agents. People can skip it |
| `fea`, `fea.bat` | What you start (macOS, Windows) |
| `cli.py`, `run.py`, `view.py` | The menu and commands, one analysis from start to finish, the viewers |
| `tagging/` | Naming faces and edges, and the questions that set up a run |
| `meshing/` | STEP import and meshing with Gmsh |
| `solving/` | Writing the CalculiX input, checks before solving, running the solver |
| `postprocessing/` | Reading results, checking them, writing the report |
| `viewing/` | 3D windows for geometry, mesh and results |
| `core/` | Shared settings, resource limits and the material library |
| `tools/` | Mesh convergence, solver repeatability and other studies |
| `mcp_server/` | The connection for AI programs |
| `fixtures/` | Small test parts with known answers |
| `tests/`, `tests_windows/` | Automatic tests |

Your own projects are not kept in this folder. They go in `fea_workspace/`,
which is created next to it.

## Platforms

Developed and used on macOS. On Windows, meshing and solving passed automatic
tests on an earlier version (October 2026), but the clickable windows have not
been tried on a real Windows desktop.

## License

Copyright 2026 Alekh Panjwani. Licensed under the Apache License 2.0, see
[LICENSE.md](LICENSE.md).

This covers the code in this repository. The programs and libraries it uses are
installed separately and keep their own licenses. Gmsh, CalculiX and pygccx are
under the GNU GPL, so anyone who bundles them with this code and passes it on
must follow the GPL as well.
