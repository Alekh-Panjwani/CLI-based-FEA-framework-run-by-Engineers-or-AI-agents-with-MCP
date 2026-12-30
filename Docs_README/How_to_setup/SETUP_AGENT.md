# Agent Setup Instructions

> **Windows?** Use `SETUP_AGENT_WINDOWS.md` instead.

**Audience:** an AI coding agent (Claude VS Code extension or equivalent)
installing and commissioning this pipeline on the user's machine.

**Target environment:** macOS, Apple Silicon or Intel. The user is a mechanical
engineer, not a programmer. Explain what you are doing in engineering terms and
do not assume familiarity with Python packaging, virtual environments, or shell
conventions.

---

## Objective

Reach a state where this command succeeds and reports `PASS`:

```bash
python run.py projects/beam_cantilever run_01
```

That single command exercises STEP import, fingerprint resolution, meshing,
CalculiX input generation, solving, result parsing, and analytical validation.
If it passes, the installation is correct. Nothing short of it is.

---

## Constraints — do not violate these

These are locked architectural decisions, not defaults awaiting improvement.
Each exists to prevent a specific silent-wrong-answer failure mode. If you
believe one is wrong, say so and stop; do not act unilaterally.

1. **Do not substitute a different solver, mesher, or FEA library.** Not
   FreeCAD FEM, not `pyccx`, not `pycalculix`, not FEniCS, not `sfepy`. The
   stack is Gmsh + pygccx + CalculiX.
2. **Do not change element order to linear.** `Mesh.ElementOrder = 2` in
   `meshing/mesh_config.py` is mandatory. Linear tetrahedra shear-lock in
   bending and under-predict deflection by tens of percent while reporting no
   error. The post-generation assertion that rejects C3D4 must stay.
3. **Do not widen the fingerprint tolerances in `core/pipeline_config.py` to
   make a failing resolution pass.** A failed match means the geometry no
   longer matches the manifest. The correct response is re-tagging.
4. **Do not add `try`/`except` blocks that swallow `PipelineError`.** Every
   raise site is a deliberate hard-fail gate.
5. **Do not write material property values inline into a run config.**
   Materials are referenced by name and resolved from
   `core/materials/library/`.
6. **Do not change the unit system.** Everything is mm, N, MPa, tonne.
7. **Do not `pip install pygccx`.** It is not on PyPI. That command installs
   nothing, or something unrelated. Follow step 4 below.
8. **Never send synthetic input events - mouse clicks, keystrokes, or
   keyboard shortcuts - to any GUI application.** That includes clicking at
   coordinates, Cmd+Z, Cmd+S, and anything similar. You cannot verify which
   window holds focus, so those events may land in an unrelated application
   and modify the user's documents. Interactive menus and GUI windows (the
   `fea` menu, Gmsh, ParaView) are the user's to drive - launch them, report
   that they launched, and hand the visual check to them. Piped input to a
   terminal program is fine; the constraint is about windows.

---

## Step 1 — Verify system prerequisites

```bash
xcode-select -p
brew --version
uname -m
```

- `xcode-select -p` must print a path. If it errors, run
  `xcode-select --install` and wait for the GUI installer to complete.
- If `brew` is missing, install Homebrew from
  <https://brew.sh> and then **run the PATH commands it prints at the end.**
  Confirm with `brew --version` in a new shell before continuing.
- Record the output of `uname -m`. `arm64` means the Homebrew prefix is
  `/opt/homebrew`; `x86_64` means `/usr/local`. You need the correct prefix in
  step 3.

---

## Step 2 — Install CalculiX

CalculiX is **not** in homebrew-core. It comes from a third-party tap that
builds current versions and is tested on Apple Silicon.

```bash
brew install costerwi/calculix/calculix-ccx
```

This compiles from source and may take several minutes. Tell the user to expect
that before you start it.

**Verification gate:**

```bash
ccx -v
```

Must print a version string, e.g. `This is Version 2.22`. If `command not
found`, Homebrew's `bin` is not on PATH — resolve that before continuing rather
than working around it with an absolute path.

Do **not** install `calculix-cgx`. It requires XQuartz and this pipeline never
invokes it.

---

## Step 3 — Python environment

```bash
brew install python@3.12
```

Use 3.12 specifically. pygccx requires >= 3.10, and its latest release predates
Python 3.13, so 3.13 and 3.14 are untested. Do not use the system Python at
`/usr/bin/python3`.

From the pipeline root directory:

```bash
/opt/homebrew/bin/python3.12 -m venv .venv    # /usr/local/... on Intel
source .venv/bin/activate
pip install --upgrade pip
pip install -r Docs_README/How_to_setup/requirements.txt
```

**Verification gate:**

```bash
python --version          # must be 3.12.x
python -c "import gmsh; print(gmsh.GMSH_API_VERSION)"
```

---

## Step 4 — Install pygccx

pygccx is distributed as a wheel attached to its GitHub releases. There is no
PyPI package.

1. Fetch the release list from
   <https://github.com/calculix/pygccx/releases> and identify the newest
   release carrying a `.whl` asset.
2. Download that asset.
3. Install it:

```bash
pip install /path/to/pygccx-<version>-py3-none-any.whl
```

If no wheel asset is available, fall back to a source install:

```bash
git clone https://github.com/calculix/pygccx.git /tmp/pygccx
pip install /tmp/pygccx
```

**Verification gate:**

```bash
python -c "from pygccx import model, model_keywords, step_keywords, enums; print('pygccx OK')"
```

**Known characteristic, not a bug:** importing pygccx calls `gmsh.initialize()`
at module scope and sets `Mesh.SecondOrderIncomplete = 1` globally. This
pipeline accounts for both — `meshing/gmsh_import.py` checks
`gmsh.isInitialized()` before initialising and works inside its own named Gmsh
model, and `meshing/mesh_config.py` resets `SecondOrderIncomplete` explicitly.
Do not remove either safeguard.

---

## Step 5 — Generate the test geometry

```bash
python -m fixtures.make_test_beam
```

Creates `projects/beam_cantilever/geometry/beam_400x20x20.step`: a 400 × 20 × 20 mm
prism with its origin on the fixed end face.

This is a fixture, not a pipeline dependency. Nothing under `core/`, `meshing/`,
`solving/` or `postprocessing/` imports it. The pipeline's designed input is an
arbitrary STEP file from any CAD source; the fixture exists only so the
commissioning case needs no CAD package installed.

**Verification gate:** the file exists and is roughly 15 kB.

---

## Step 6 — Confirm the tag manifest

`projects/beam_cantilever/tagging/tag_manifest.json` ships pre-populated:

| Name | Centroid | Area | Normal |
|---|---|---|---|
| `FIXED_END` | (0, 10, 10) | 400 mm² | (−1, 0, 0) |
| `LOAD_FACE` | (400, 10, 10) | 400 mm² | (+1, 0, 0) |

If it is missing or fails to resolve, regenerate it from a coordinate table -
this bundled commissioning geometry has known, simple face numbers, so the
table-based tool is the right one here rather than clicking:

```bash
python -m tagging.pick projects/beam_cantilever --list
python -m tagging.pick projects/beam_cantilever --tag FIXED_END=1 --tag LOAD_FACE=2
```

Confirm from the `--list` output that face 1 is the one at x = 0 and face 2 the
one at x = 400 before recording them. Gmsh entity numbering is not guaranteed
stable across versions — that instability is precisely why fingerprints exist.

**On a real, unfamiliar part (not this commissioning case):** the user's
everyday tool is `fea tag <project>` (or the `fea` menu's "Tag faces and edges
- click them in Gmsh"), which opens the part in Gmsh for the user to click
faces and edges directly and name them interactively - this is
`tagging/interactive.py`, not `tagging.pick`. `tagging.pick`'s coordinate-table
approach remains available (`fea tag <project> --list` /
`--tag NAME=number`) for cases like this fixture, where the face numbers are
already known and simple, but do not default to it for a real part with
geometry the user has not already identified - that is exactly the click-to-
tag workflow's purpose, and it is the user's window to drive per the standing
constraint above.

---

## Step 7 — Commissioning run

```bash
python run.py projects/beam_cantilever run_01
```

**Acceptance criteria — all must hold:**

| Check | Expected |
|---|---|
| Exit code | `0` |
| Mesh element type | C3D10 only; any C3D4 raises |
| Tip deflection | ≈ 4.138 mm |
| Euler-Bernoulli reference | 4.14508 mm |
| Relative error | within ±0.5% (tolerance gate is 5%) |
| Peak von Mises | ≈ 154 MPa, at the fixed end |
| Final line | `Result             : PASS` |

Reference values from a verified run (CalculiX 2.21, Gmsh 4.15.2, pygccx 0.3.0):

```
Simulated          : 4.13838 mm
Euler-Bernoulli    : 4.14508 mm   (error -0.162%)
Timoshenko (shear) : 4.1531 mm    (error -0.354%)
Max von Mises      : 153.999 MPa
Nodes              : 22102
```

Small deviations are expected: Gmsh meshing is not bit-identical across
platforms. A deviation beyond about 0.5% indicates a real problem — investigate
rather than adjusting the tolerance.

**The simulated deflection is legitimately slightly below the Euler-Bernoulli
value.** Full restraint of the fixed face suppresses Poisson contraction and
cross-section warping that ideal beam theory permits, stiffening the model near
the support. Roughly −0.2% is correct. A result *above* Euler-Bernoulli by more
than the Timoshenko shear term suggests an over-soft mesh; well below −0.5%
suggests over-constraint.

**Note on `python run.py` versus `fea run`:** this document uses the direct
`python run.py projects/<project> <run>` form throughout, since it is
unambiguous for an agent to script and verify. The user's own everyday
interface is the `fea` command (`fea run <project> <run>`, or the interactive
menu), which wraps the same underlying scripts - the two are equivalent, and
either is fine to use here. Prefer the direct form for anything you are
scripting or verifying yourself, since it makes exactly what ran explicit in
the command itself; mention the `fea` equivalent to the user when reporting
back, since that is the form they will actually type day to day.

---

## Step 8 — Regression checks

Run these to confirm the hard-fail gates work. They should all fail, loudly and
specifically. A gate that does not fire is worse than no gate.

**8a. Mesh reuse produces a linear response.** Copy `run_01` to `run_02`, halve
the load to −250 N and set `"force": 250.0` in the `VALIDATION` block, then:

```bash
python run.py projects/beam_cantilever run_02 --reuse-mesh
```

Expected: deflection ≈ 2.069 mm, exactly half, same relative error (−0.162%).
Equal relative error confirms the mesh really was reused rather than
regenerated.

**8b. Changed geometry must be refused.** Generate a 500 mm beam into a copy of
the project, keeping the original manifest, and run it. Expected: exit code 1
and `Fingerprint 'LOAD_FACE' matched no face`, with a candidate table showing
the 100 mm centroid offset.

**8c. Unit mismatch must be refused.** Add a material JSON declaring
`"unit_system": "m-N-Pa-kg"` and reference it. Expected: `PipelineError`
refusing to solve. Delete the file afterwards.

**8d. A resultant force load on a tagged edge must be refused, not crash the
solver.** Tag any edge (rather than a face) and reference it as a `force`
load's target in a run configuration, then run it. Expected: exit code 1 and a
`PipelineError` containing "is an edge" and "small face instead" - NOT a
CalculiX crash (a negative exit status such as -11/SIGSEGV). This guards a
real defect confirmed once already: pygccx silently builds an empty
element-face surface when asked to build one from an edge's node set (an
edge's nodes do not bound any element face), and a `*COUPLING, DISTRIBUTING`
referencing that empty surface crashes CalculiX rather than failing cleanly.
`solving/pygccx_builder.py`'s `build_model()` now checks `entity_dims` before
reaching that code, mirroring the equivalent existing check for a pressure
load on an edge. Do not attempt to "fix" this by routing the load through a
node-based surface instead - pygccx's own `Coupling` keyword class hard-requires
an `EL_FACE` surface type and raises its own `ValueError` for anything else, so
that path does not work either; genuine support for an edge-targeted force
load would mean writing the `*COUPLING` keyword by hand, which is a separate,
deliberately deferred piece of feature work, not something to attempt inside
a regression check.

---

## Connecting an AI program (MCP) — only when the user asks

Not part of the installation, and not a verification gate. The pipeline has an
MCP server; an AI client program starts it itself from a block that the
pipeline prints. Status: tested here with the pipeline's own test client only.
No AI program was connected. The AI program can create and change projects in
the workspace: connect one only on the user's word.

**M1. Print the block.** From the pipeline folder:

```bash
./fea mcp --print-config
```

This starts no server and writes no file.

- Standard output: ONE JSON document and nothing else. Take it whole.
- Standard error: one line that says what the block is for (and a `NOTE:` when
  `CCX_PATH` is set to a path that is not absolute). It is not part of the block.
- Exit code 0: the JSON document was printed on standard output.
- Exit code 1: the block cannot be given (the `fea` launcher file is absent, or
  `FEA_WORKSPACE` is a relative path). One line on standard error, nothing on
  standard output. Stop and report the line.
- Exit code 2: anything else after `mcp` (an unknown option, a further word).
  The words are named on standard error, nothing on standard output.

The document has this shape. The paths below are placeholders; use the values
the command printed, never these:

```json
{
  "mcpServers": {
    "fea": {
      "command": "/path/to/fea_pipeline/fea",
      "args": [
        "mcp"
      ],
      "env": {
        "FEA_WORKSPACE": "/path/to/fea_workspace"
      }
    }
  }
}
```

`command` is the absolute path of this pipeline's `fea` launcher. `env` holds
`FEA_WORKSPACE` (the absolute path of the workspace in use at the time of the
command) and `CCX_PATH` only when that variable is set. To connect another
workspace, set `FEA_WORKSPACE` to its absolute path before the command.

**M2. Where the block goes.** The client program must start one process: the
block's `command`, with its `args`, with the variables of its `env` set, and
speak MCP with it on standard input and output. The command writes the block
into no client's configuration; that is done once, by the user or on their word:

- A client that reads an `mcpServers` object from its configuration file: the block as it stands; when the file already holds an `mcpServers` object, only the entry `"fea"` is added to it.
- Claude Desktop: `~/Library/Application Support/Claude/claude_desktop_config.json` on macOS, `%APPDATA%\Claude\claude_desktop_config.json` on Windows, an object `mcpServers` (from the program's documentation, read 2026-12-25; not run here).
- Claude Code: `claude mcp add --env <KEY>=<value> --transport stdio <name> -- <command> [args...]` (from the program's documentation, read 2026-12-25; not run here).
- Claude Code: `claude mcp add-json <name> '<json object with command, args, env>'` (from the program's documentation, read 2026-12-25; not run here).

`<name>` is `fea`; `<KEY>=<value>` is each entry of the block's `env`;
`<command>` and `[args...]` are the block's `command` and `args`; the json
object is the value of `"fea"` in the block.

**M3. The client program is started again** by the user. It starts the server
(`fea mcp`) itself. Do not start `fea mcp` by hand and leave it running, and do
not start a client program yourself to try it.

**M4. Check.** A process started from the block's `command`, `args` and `env`
answers the MCP requests `initialize` and `tools/list`; that listing, which the server itself answers, is the authority
for the tool names (among them `new_project`, `setup_run`, `mesh_run`,
`start_run`, `run_status`, `render_report`). `OPERATOR_MANUAL_FOR_AI.md`, section 2b,
row `python -m mcp_server`, says what the server offers and names some of the
tools, not all. In the client program the user asks which tools of the
pipeline it sees.

**M5. What the connected AI reads first.** The server offers the prompt
`run_analysis` and the resources `fea://manual/preamble`, `fea://manual/1` to
`fea://manual/9` (the operator manual, read from `OPERATOR_MANUAL_FOR_AI.md` at the
time of the read) and `fea://materials`. Nothing else has to be handed to it.

When reporting back, say which of M1 to M4 were done and by whom. Do not report
that an AI program works with the pipeline unless the user saw it list the tools.

---

## Module map

```
run.py                              entry point; orchestrates all stages
cli.py                              interactive menu; also the `fea` command's dispatcher
view.py                             visualisation entry point (geometry, tags, mesh, results)
core/pipeline_config.py             unit system, solver paths, tolerances
core/logging_setup.py               logging; defines PipelineError
core/materials/material_loader.py   name -> validated properties
core/materials/library/*.json       one file per material
core/materials/sources.md           provenance record; update when adding
tagging/fingerprint.py              compute, store, re-match face/edge fingerprints
tagging/pick.py                     CLI for tagging by topological entity ID
tagging/resolve.py                  CLI for tagging by geometric criteria (no GUI, no ID lookup)
tagging/interactive.py              click-to-tag via the Gmsh GUI - the user's everyday tool
tagging/setup_run.py                guided run-configuration builder (`fea setup`)
meshing/gmsh_import.py              Gmsh session + unit-forced STEP import
meshing/tag_resolution.py           manifest -> live face/edge tags; hard-fail gate
meshing/physical_groups.py          named faces/edges + mandatory whole-body group
meshing/mesh_config.py              C3D10 settings; post-generation assertions
meshing/mesher.py                   meshing stage orchestrator
solving/pygccx_builder.py           mesh + material + BCs -> CalculiX model
solving/solve_runner.py             invokes ccx, captures log, detects failure
postprocessing/frd_parser.py        .frd -> numpy arrays + text summary
postprocessing/equilibrium.py       reaction versus applied load, on every run
postprocessing/clean_stress.py      peak von Mises excluding nodes near a constraint
postprocessing/validation.py        analytical comparison; regression bed
viewing/gmsh_viewer.py              geometry/tag/mesh views via native Gmsh
viewing/native_gmsh.py              finds and launches the native Gmsh application
viewing/quick_view.py               instant PyVista results window
tools/convergence.py                automated mesh convergence study (`fea converge`)
tools/check_solver_determinism.py   repeat-solve comparison (`fea check`)
fixtures/make_test_beam.py          test geometry generator (not a dependency)
```

---

## Design notes an agent will need

**Loads use distributing couplings, not divided nodal forces.** A pilot node is
created at the loaded face centroid, tied to the face with
`*COUPLING, DISTRIBUTING`, and the force applied there. Dividing a force equally
between nodes is wrong for quadratic elements — the consistent load vector
weights corner and midside nodes differently — and produces a spurious local
stress pattern. Do not "simplify" this to a direct `*CLOAD` on the face node
set. The pilot node is always placed at the loaded face's centroid - there is
currently no way to apply a resultant force off-centre (an eccentric or
torsional load); that is a deliberately deferred feature, not an oversight.

**`*DLOAD` cannot express a transverse face load.** CalculiX distributed loads
are pressures, acting normal to the face. A cantilever tip load is in-plane
with the end face. This is why the coupling approach is used rather than a
pressure.

**A resultant force load cannot currently target an edge.** See Step 8d above
for the full reasoning; the short version is that pygccx's element-face
surface builder silently produces an empty surface from an edge's node set,
which crashes CalculiX, and pygccx's own Coupling class blocks the obvious
node-based-surface alternative. `entity_dims` is checked before either force
or pressure loads reach that code, and both cases raise a clear
`PipelineError` instead. A constraint (fixed or single-DOF) on an edge works
correctly with no special handling, since `Boundary()` only needs a node set
and does not care where its nodes came from topologically.

**pygccx discards anything not in a physical group.**
`Model.update_mesh_from_gmsh()` converts only nodes and elements belonging to at
least one physical group. Tagging the boundary faces alone leaves the solid body
out of the model entirely. `meshing/physical_groups.py` therefore always creates
a `BODY` volume group. Do not make it conditional.

**`Geometry.OCCTargetUnit` must be set before `importShapes`, never after.**
Setting it afterwards fails silently and every dimension is wrong by a factor of
1000.

**`solve_runner.py` deliberately does not call `pygccx.Model.solve()`.** That
method neither captures solver output nor checks the exit status, and CalculiX
exits zero in several failure modes. This module writes the input with pygccx,
then invokes `ccx` itself with output capture and explicit failure detection.
Keep it that way — the substitution is not a portability workaround, it is the
failure-detection layer.

**A negative solver exit status means the OS killed the process** - almost
always memory exhaustion on a large model, but confirmed at least once to also
occur from a genuine CalculiX segfault (SIGSEGV, exit status -11) triggered by
malformed input the solver should never have been given in the first place
(see Step 8d). Do not assume every negative exit status is memory pressure
without checking what was actually being solved.

**Validation measures the mean displacement over the loaded face**, not the
single largest nodal value. A distributing coupling introduces slight local
variation across the face; averaging recovers the rigid-body-equivalent
deflection beam theory predicts.

**The peak-stress-away-from-constraints check
(`postprocessing/clean_stress.py`) reports a SECOND stress figure alongside
the existing whole-model peak, never replacing it.** The whole-model peak
routinely sits at a constraint and is a documented mesh-dependent artefact
there; clean-stress excludes nodes near a constraint using a per-node local
exclusion radius (not a per-constrained-set bounding-box radius - an earlier
version used the latter and failed on a ring-shaped constraint whose own
bounding box was nearly the whole model's). Only constrained node sets are
excluded, not loaded faces - a stress concentration under a load may be a
real design feature, and folding it into the same exclusion risks hiding a
genuine result.

**`tagging/resolve.py`'s `--criteria` JSON schema, written down exactly
because guessing it once already cost a wrong attempt.** All keys are
top-level in one flat JSON object - never nested under a nested object -
and any combination given is ANDed together:

| Key | Shape | Required alongside |
|---|---|---|
| `normal` (faces) / `direction` (edges) | list of 3 numbers, a direction vector; a face `normal` is SIGNED (compared against the face's outward normal), an edge `direction` is unsigned | `tolerance_deg` |
| `tolerance_deg` | a number, max angular deviation in degrees | only meaningful with `normal`/`direction` present |
| `size_min` | a number, inclusive lower bound on area (faces) or length (edges) | none - valid alone |
| `size_max` | a number, inclusive upper bound | none - valid alone |
| `centroid_near` | list of 3 numbers, a point | `radius` |
| `radius` | a number, max distance from `centroid_near` | only meaningful with `centroid_near` present |

The pairing check only runs one way: giving `normal` without `tolerance_deg`
(or `centroid_near` without `radius`) raises `PipelineError` immediately
("Criteria key 'normal' requires 'tolerance_deg' alongside it."). Giving
`tolerance_deg` or `radius` alone, with no `normal`/`direction` or
`centroid_near` to pair with, is **not** rejected - it is silently ignored,
narrowing nothing, which usually surfaces as an ambiguity refusal listing
every entity of that dimension rather than a clear "you forgot a key" error.
If a query unexpectedly matches far more candidates than expected, re-check
that every criterion is paired correctly before assuming the geometry itself
is the problem.

**Sign of a face `normal` criterion.** For FACES, `normal` is compared SIGNED
against the face's outward normal (the direction pointing out of the solid):
`{"normal": [0,0,1], "tolerance_deg": 5}` matches a face pointing +Z and does
NOT match one pointing -Z. This is deliberately different from
`fingerprint.py`, whose re-matching compares directions unsigned (see its
"WHY DIRECTIONS ARE COMPARED UNSIGNED") because it re-identifies one
already-tagged face on a re-imported copy of the same geometry, where the CAD
kernel may have flipped the parametrisation. `resolve.py` asks a different
question - which of several different faces points a given way - so a
vector and its opposite must be different answers. Gmsh's raw normal is not
trusted to be outward: for each face that survives the other criteria,
`resolve.py` probes just off the surface on both sides, asks Gmsh which side
is inside the solid, and flips the raw normal if necessary. If the outward
direction cannot be established (no solid volume in the STEP file, or the
probes disagree) the command raises a `PipelineError` instead of guessing; in
that case tag the face by its topological tag with `tagging.pick`. When a
query matches nothing only because of the sign, the error says so and lists
the faces that lie along the requested axis but point the opposite way -
negate the vector to select them. An EDGE `direction` has no physical sign
and remains unsigned (a tangent and its opposite match equally). The stored
tag manifest is unchanged by this: a tag recorded with `--tag` still stores
the raw fingerprint direction, and later fingerprint re-matching is unaffected.
Previously (before this was fixed) `normal` was unsigned and matched +Z and -Z
faces equally, so a second criterion such as `centroid_near`/`radius` was
needed to separate them; that workaround still works and is still the way to
separate two faces with the SAME outward direction (for example the two
parallel +Z faces of a stepped part).

Real, working examples (run against `projects/beam_cantilever`):

```bash
# A single criterion, standalone - matches faces 3, 4, 5, 6 (area 8000):
python -m tagging.resolve projects/beam_cantilever --dim face \
    --criteria '{"size_min": 7000, "size_max": 9000}'

# normal + tolerance_deg alone selects exactly one face, because a face's
# normal is compared signed against its outward direction (face 6, the +Z one):
python -m tagging.resolve projects/beam_cantilever --dim face \
    --criteria '{"normal": [0,0,1], "tolerance_deg": 5}'
# -> Matched: tag=6  centroid=[200.0, 10.0, 20.0]  size=8000.0000  direction=[0.0, 0.0, 1.0]

# The opposite vector selects the opposite face (face 5, the -Z one):
python -m tagging.resolve projects/beam_cantilever --dim face \
    --criteria '{"normal": [0,0,-1], "tolerance_deg": 5}'
# -> Matched: tag=5  centroid=[200.0, 10.0, 0.0]  size=8000.0000  direction=[0.0, 0.0, -1.0]

# Adding centroid_near is still valid, and is how two faces with the SAME
# outward direction are told apart:
python -m tagging.resolve projects/beam_cantilever --dim face \
    --criteria '{"normal": [0,0,1], "tolerance_deg": 5,
                 "centroid_near": [200,10,20], "radius": 1}'
# -> Matched: tag=6  centroid=[200.0, 10.0, 20.0]  size=8000.0000  direction=[0.0, 0.0, 1.0]

# Edges use "direction" instead of "normal", same tolerance_deg pairing:
python -m tagging.resolve projects/beam_cantilever --dim edge \
    --criteria '{"direction": [1,0,0], "tolerance_deg": 5,
                 "centroid_near": [200,0,0], "radius": 1}'
# -> Matched: tag=9  centroid=[200.0, 0.0, 0.0]  size=400.0000  direction=[1.0, 0.0, -0.0]

# Add --tag NAME to record the single resolved match to the manifest,
# exactly as tagging.pick would:
python -m tagging.resolve projects/beam_cantilever --dim face \
    --criteria '{"normal": [0,0,1], "tolerance_deg": 5,
                 "centroid_near": [200,10,20], "radius": 1}' --tag TOP_FACE
```

---

## Reporting back

State plainly which verification gates passed and which did not. If step 7 does
not reach `PASS`, report the actual numbers alongside the expected ones and the
contents of `results/*_solver.log` — do not adjust tolerances, swap components,
or relax an assertion to reach a green result. A failing gate here is
information, and it is the only information this pipeline exists to protect.

When reporting a Gmsh-window step (tagging, viewing geometry, viewing the
mesh) to the user, report that the window launched and hand the visual check
to them - do not attempt to verify what the window shows by any means other
than what the pipeline itself already prints to the terminal (face counts,
tag names, colours assigned). See the standing constraint at the top of this
document.
