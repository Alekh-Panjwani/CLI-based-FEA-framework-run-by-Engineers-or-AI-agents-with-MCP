# Agent Setup Instructions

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
8. **Do not build a bespoke 3D viewer.** Visualisation is Gmsh for
   pre-processing and PyVista or ParaView for post. If a viewer appears not to
   work, diagnose it - do not replace it with something hand-rolled.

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
pip install -r requirements.txt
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

## Step 4b — Install visualisation tooling

`ccx2paraview` and `pyvista` arrive with `requirements.txt` in step 3. ParaView
is a desktop application and installs separately:

```bash
brew install --cask paraview
```

Roughly 1 GB. Warn the user before starting it.

The Gmsh GUI needs no installation — the `gmsh` wheel ships the full
application as an executable in the virtual environment's `bin`.

**Verification gate:**

```bash
python -c "import pyvista, ccx2paraview; print('viewers OK')"
gmsh -version
```

Both must succeed. `gmsh -version` printing a version confirms the GUI binary is
present and executable.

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

If it is missing or fails to resolve, regenerate it:

```bash
python -m tagging.pick projects/beam_cantilever --list
python -m tagging.pick projects/beam_cantilever --tag FIXED_END=1 --tag LOAD_FACE=2
```

Confirm from the `--list` output that face 1 is the one at x = 0 and face 2 the
one at x = 400 before recording them. Gmsh entity numbering is not guaranteed
stable across versions — that instability is precisely why fingerprints exist.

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

---

## Step 7b — Verify the visual layer

Confirm each view opens. These require a window server, so run them
interactively rather than capturing output.

```bash
python view.py projects/beam_cantilever --geometry
python view.py projects/beam_cantilever --tags
python view.py projects/beam_cantilever run_01 --mesh --quality
python view.py projects/beam_cantilever run_01 --results
python view.py projects/beam_cantilever run_01 --paraview
```

**Expected:**

| View | Expected |
|---|---|
| `--geometry` | Gmsh window, six faces, tag numbers drawn on each |
| `--tags` | `FIXED_END` red at x = 0, `LOAD_FACE` blue at x = 400, rest grey |
| `--mesh --quality` | Mesh with `FIXED_END`, `LOAD_FACE`, `BODY` in the tree; worst minSICN ≈ 0.30, mean ≈ 0.81, none below 0.1 |
| `--results` | Deformed beam, von Mises contour peaking ≈ 154 MPa at the fixed end, auto scale ≈ 4.8× |
| `--paraview` | Prints the .vtu path and a ParaView crib sheet |

On a headless machine, substitute
`--results --screenshot /tmp/check.png` and confirm the image renders.

**Physical sanity check on the contour:** von Mises must peak at the *fixed*
end and fall roughly linearly to about an eighth of that value near the tip.
That is the bending moment diagram M = P(L − x). A contour peaking at the
loaded end instead means the constraint and load faces are swapped.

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

---

## Module map

```
run.py                              entry point; orchestrates all stages
core/pipeline_config.py             unit system, solver paths, tolerances
core/logging_setup.py               logging; defines PipelineError
core/materials/material_loader.py   name -> validated properties
core/materials/library/*.json       one file per material
core/materials/sources.md           provenance record; update when adding
tagging/fingerprint.py              compute, store, re-match face fingerprints
tagging/pick.py                     CLI for first-time face identification
meshing/gmsh_import.py              Gmsh session + unit-forced STEP import
meshing/tag_resolution.py           manifest -> live face tags; hard-fail gate
meshing/physical_groups.py          named faces + mandatory whole-body group
meshing/mesh_config.py              C3D10 settings; post-generation assertions
meshing/mesher.py                   meshing stage orchestrator
solving/pygccx_builder.py           mesh + material + BCs -> CalculiX model
solving/solve_runner.py             invokes ccx, captures log, detects failure
postprocessing/frd_parser.py        .frd -> numpy arrays + text summary
postprocessing/validation.py        analytical comparison; regression bed
fixtures/make_test_beam.py          test geometry generator (not a dependency)
view.py                             visualisation entry point
viewing/gmsh_viewer.py              geometry, tagged faces, mesh, element quality
viewing/vtu_export.py               .frd -> .vtu via ccx2paraview
viewing/quick_view.py               instant PyVista deformed-shape viewer
```

---

## Design notes an agent will need

**Loads use distributing couplings, not divided nodal forces.** A pilot node is
created at the loaded face centroid, tied to the face with
`*COUPLING, DISTRIBUTING`, and the force applied there. Dividing a force equally
between nodes is wrong for quadratic elements — the consistent load vector
weights corner and midside nodes differently — and produces a spurious local
stress pattern. Do not "simplify" this to a direct `*CLOAD` on the face node
set.

**`*DLOAD` cannot express a transverse face load.** CalculiX distributed loads
are pressures, acting normal to the face. A cantilever tip load is in-plane
with the end face. This is why the coupling approach is used rather than a
pressure.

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

**The quick viewer exaggerates deformation by default**, scaling the largest
displacement to 5% of the model diagonal. The factor is always printed and
drawn on screen. Do not remove that annotation - an unlabelled deformed-shape
plot misrepresents the result.

**Validation measures the mean displacement over the loaded face**, not the
single largest nodal value. A distributing coupling introduces slight local
variation across the face; averaging recovers the rigid-body-equivalent
deflection beam theory predicts.

---

## Reporting back

State plainly which verification gates passed and which did not. If step 7 does
not reach `PASS`, report the actual numbers alongside the expected ones and the
contents of `results/*_solver.log` — do not adjust tolerances, swap components,
or relax an assertion to reach a green result. A failing gate here is
information, and it is the only information this pipeline exists to protect.
