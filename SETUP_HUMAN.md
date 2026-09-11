# Setup and Operation Guide

For running the pipeline on macOS. Written to be followed line by line; no
programming knowledge is assumed. Everything in a grey box is typed into
Terminal and followed by Enter.

If you would rather have the Claude VS Code extension do the installation for
you, hand it `SETUP_AGENT.md` instead and skip to
[Running the commissioning case](#4-running-the-commissioning-case).

---

## What you are installing

| Component | What it does | How it arrives |
|---|---|---|
| **Xcode Command Line Tools** | Apple's compilers. CalculiX is built from source, so these are required. | `xcode-select` |
| **Homebrew** | macOS package manager. | Install script |
| **CalculiX (`ccx`)** | The solver. Takes the mesh and boundary conditions, returns displacements and stresses. | Homebrew, third-party tap |
| **Python 3.12** | The pipeline is written in Python. | Homebrew |
| **Gmsh** | Meshing. Imports the STEP file and divides it into elements. | `pip` |
| **pygccx** | Builds CalculiX input files from Python objects instead of hand-written text. | Manual download — **not on PyPI** |
| **ccx2paraview** | Converts CalculiX results into a format ParaView can open. | `pip` |
| **PyVista** | The instant result viewer — deformed shape and stress contours in a couple of seconds. | `pip` |
| **ParaView** | Full post-processor: clipping, slicing, node probing, comparing runs. The open-source equivalent of Abaqus/Viewer. | Homebrew cask |

You also get a **3D preprocessor for free**. The `gmsh` package installs the
complete Gmsh application, not just the Python library — geometry display,
face labelling, click-to-identify, mesh viewing, section clipping. Nothing extra
to install.

Two things commonly catch people out and are worth knowing before you start:

- **CalculiX is not in the main Homebrew catalogue.** It comes from a
  third-party tap. The command below includes it.
- **pygccx cannot be installed with `pip install pygccx`.** That command will
  fail. The package is distributed as a file on GitHub which you download and
  install manually. Step 3 covers this.

---

## 1. System prerequisites

**1a. Xcode Command Line Tools**

```
xcode-select --install
```

If a dialog appears, accept it and wait for it to finish. If Terminal instead
says the tools are already installed, that is fine — carry on.

**1b. Homebrew**

Check whether you already have it:

```
brew --version
```

If that prints a version number, skip ahead. If it says `command not found`,
install it:

```
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

At the end, Homebrew prints two or three commands beginning with `echo` and
`eval`. **Run them.** They add Homebrew to your PATH; skipping them means
nothing installed afterwards will be findable.

---

## 2. Install CalculiX

```
brew install costerwi/calculix/calculix-ccx
```

This compiles the solver from source and takes a few minutes. It is normal for
it to look like it has stalled while text scrolls past.

Verify:

```
ccx -v
```

Expected output: a line reporting the CalculiX version, such as
`This is Version 2.22`.

> **If you get `command not found: ccx`** — Homebrew is not on your PATH. Close
> Terminal, open a new window, and try again. If it still fails, the `echo` and
> `eval` lines from step 1b were not run.

You do **not** need `calculix-cgx`. That is the graphical pre/post-processor,
it requires XQuartz, and this pipeline never calls it.

---

## 3. Python environment

**3a. Install Python 3.12**

```
brew install python@3.12
```

Version 3.12 specifically. pygccx requires 3.10 or newer, and its most recent
release predates Python 3.13, so 3.12 is the safe choice.

**3b. Create a virtual environment**

A virtual environment is a private, self-contained set of Python packages for
this project. It means nothing you install here can break anything else on your
machine, and deleting the folder undoes everything cleanly.

Navigate to the pipeline folder — replace the path with wherever you saved it:

```
cd ~/Documents/fea_pipeline
```

Create and activate the environment:

```
/opt/homebrew/bin/python3.12 -m venv .venv
source .venv/bin/activate
```

> On an Intel Mac, Homebrew installs to `/usr/local` rather than `/opt/homebrew`,
> so the first command becomes `/usr/local/bin/python3.12 -m venv .venv`.

Your Terminal prompt now begins with `(.venv)`. **This matters.** Every command
from here on must be run with `(.venv)` showing. If you close Terminal and come
back later, `cd` to the folder and run the `source` line again.

**3c. Install the Python packages**

```
pip install --upgrade pip
pip install -r requirements.txt
```

**3d. Install pygccx**

This one is manual, because pygccx is not published to PyPI.

1. Open <https://github.com/calculix/pygccx/releases> in a browser.
2. Find the most recent release and open its **Assets** section.
3. Download the file ending in `.whl` (a "wheel" — a pre-built Python package).
4. Install it, replacing the filename with the one you actually downloaded:

```
pip install ~/Downloads/pygccx-0.3.0-py3-none-any.whl
```

**3e. Install the visualisation packages**

```
pip install ccx2paraview pyvista
```

Both are already listed in `requirements.txt`, so if step 3c succeeded these
are present. This is here for completeness.

**3f. Install ParaView**

```
brew install --cask paraview
```

Around 1 GB, so give it a few minutes. ParaView is the detailed post-processor;
the quick viewer covers day-to-day use, but for clipping through a stress field
or comparing two runs side by side this is the tool.

**3g. Verify everything**

```
python -c "import gmsh, pygccx, numpy, scipy, pyvista, ccx2paraview; print('All packages OK')"
ccx -v
gmsh -version
```

You want `All packages OK`, a CalculiX version, and a Gmsh version. If all three
appear, the installation is complete.

---

## 4. Running the commissioning case

The bundled example is a 400 × 20 × 20 mm SS304 cantilever with a 500 N load at
the free end. It has a textbook closed-form answer, which is the point: it
proves the pipeline produces correct numbers, not merely numbers.

**4a. Generate the test geometry**

```
python -m fixtures.make_test_beam
```

Writes a STEP file to `projects/beam_cantilever/geometry/`. Real projects use
your own STEP file; this exists so the example needs no CAD package.

**4b. Run it**

```
python run.py projects/beam_cantilever run_01
```

Roughly 30 seconds. The final block should read:

```
ANALYTICAL VALIDATION
============================================================
Case               : cantilever_end_load
Quantity           : tip deflection (mean over loaded face)

Simulated          : 4.13838 mm
Euler-Bernoulli    : 4.14508 mm   (error -0.162%)
Timoshenko (shear) : 4.1531 mm    (error -0.354%)

Tolerance          : 5.0% against Euler-Bernoulli
Result             : PASS
```

Your numbers should match to roughly three decimal places. Meshing is not
perfectly deterministic across machines, so tiny differences are expected;
anything more than about 0.5% away means something is wrong.

**Why the simulated value is slightly below beam theory.** The fixed face is
fully restrained in all three directions, which also prevents the Poisson
contraction and cross-section warping that an idealised beam is free to
undergo. That makes the solid model marginally stiffer than the closed-form
result near the support. Two-tenths of a percent is the expected size of this
effect, and it goes the opposite way to a mesh that is too coarse — which is
why both numbers are reported.

**4c. Where the outputs land**

```
projects/beam_cantilever/runs/run_01/
├── mesh.msh                            the mesh, kept so other runs can reuse it
├── run_config.py                       what you asked for
├── run_log.txt                         full record of the run
└── results/
    ├── beam_cantilever_run_01.inp      the CalculiX input file
    ├── beam_cantilever_run_01.frd      raw solver output
    ├── beam_cantilever_run_01_solver.log   everything the solver printed
    ├── parsed_results.npz              displacements and stresses as arrays
    ├── summary.txt                     maxima and where they occur
    └── validation.txt                  the analytical comparison
```

Nothing is ever overwritten between runs. Every number is traceable to the
configuration that produced it.

---

## 5. Seeing what is happening

Every visual is reached through one command, `view.py`, so there is one thing to
remember rather than four.

### Geometry, and identifying faces

```
python view.py projects/beam_cantilever --geometry
```

Opens the solid in Gmsh with **every face labelled by its number, drawn on the
face itself**. Rotate with left-drag, zoom with scroll, pan with middle-drag.
Clicking a face reports its number in the status bar at the bottom.

This replaces reading a coordinate table and working out in your head which
face is which. Look at the part, find the face you want, read its number.

### Confirming the boundary conditions landed correctly

```
python view.py projects/beam_cantilever --tags
```

Shows the same solid with the faces from your tag manifest **coloured and
named** — `FIXED_END` red, `LOAD_FACE` blue, everything else grey.

Run this before solving. It is the difference between believing the constraint
is on the right face and having seen that it is. A pipeline that solves the
wrong problem correctly is the failure mode this whole project is built to
avoid, and thirty seconds here closes that gap.

### The mesh

```
python view.py projects/beam_cantilever run_01 --mesh
python view.py projects/beam_cantilever run_01 --mesh --quality
```

The generated mesh, with named groups listed in the tree at **Tools →
Visibility** so you can toggle each one and see exactly which elements a
boundary condition covers.

`--quality` adds an element quality colour map and prints the statistics.
The measure is minSICN: 1.0 is a perfectly shaped element, values near 0 are
nearly degenerate, negative means inverted and the result cannot be trusted.
The bundled cantilever gives a worst of 0.30 and a mean of 0.81, with nothing
below 0.1 — that is a healthy mesh.

### Results, the quick look

```
python view.py projects/beam_cantilever run_01 --results
```

Opens in about two seconds: the deformed shape coloured by von Mises stress,
with the undeformed silhouette underneath for reference. This is the view for
the question you will ask twenty times a day — did it deform the way I
expected, and where is the peak.

**Deformation is exaggerated by default.** Real elastic deflection is usually
invisible at true scale, so the scale factor is chosen automatically to make
the largest displacement 5% of the part's diagonal. The factor is printed and
shown on screen, because a deformed-shape picture without a stated scale factor
is misleading. For the bundled beam it comes out around 4.8×.

Useful variations:

```
python view.py projects/beam_cantilever run_01 --results --scale 1
python view.py projects/beam_cantilever run_01 --results --field U
python view.py projects/beam_cantilever run_01 --results --field ERROR
python view.py projects/beam_cantilever run_01 --results --no-undeformed
```

Available fields: `S_Mises` (default), `U` displacement, `S` stress tensor,
`S_Principal`, `RF` reaction forces, and `ERROR`.

**`ERROR` is worth knowing about.** It is CalculiX's own estimate of the
discretisation error in the stress field, as a percentage. High values mark
regions where the mesh is too coarse for the stress result to be believed —
information a stress contour on its own will not give you.

### Results, properly

```
python view.py projects/beam_cantilever run_01 --paraview
```

Prints the file path to open in ParaView, along with a short crib sheet for
getting a deformed contour plot up.

Use ParaView when you need to clip through the part, take a section, probe a
specific node's value, animate through load steps, or compare two runs side by
side. The quick viewer deliberately does none of that — it trades capability
for opening instantly.

Results are converted to ParaView format automatically at the end of every run.
Add `--no-vtu` to the run command to skip it.

### A note on what this is not

This is not Abaqus/CAE. There is no single window where you build the model,
apply loads by clicking, and read results. What you have instead is Gmsh for
everything before the solve, and PyVista or ParaView for everything after —
which is the standard open-source FEA workflow and, for post-processing
specifically, genuinely competitive with the commercial tools.

What you gain in exchange is that every step is a text file under version
control. A run is reproducible from its `run_config.py` alone, and the
difference between two analyses is a diff rather than a memory of which
buttons were pressed.

## 6. Everyday use

### Changing the load, constraints, or material

Copy an existing run folder, edit its `run_config.py`, and run it with
`--reuse-mesh`:

```
cp -r projects/beam_cantilever/runs/run_01 projects/beam_cantilever/runs/run_02
rm -rf projects/beam_cantilever/runs/run_02/results
```

Edit `projects/beam_cantilever/runs/run_02/run_config.py`, then:

```
python run.py projects/beam_cantilever run_02 --reuse-mesh
```

`--reuse-mesh` matters. Re-meshing produces slightly different node positions
each time, so two runs meshed separately are not cleanly comparable. Reusing
the mesh means the only thing that changed is the thing you changed.

Drop the flag whenever the geometry or the element size changes.

### Changing the mesh density

Edit `ELEMENT_SIZE` in the run config and run **without** `--reuse-mesh`.
Smaller number, finer mesh, longer solve.

If a result moves meaningfully when you refine the mesh, it is not converged
and the coarse answer should not be used. For reference, the bundled cantilever
gives 4.1364 mm at 8 mm elements, 4.1384 mm at 4 mm, and 4.1392 mm at 2.5 mm —
a 0.07% spread across a twenty-sevenfold increase in element count. That is
what converged looks like.

### Setting up a new part

1. Make a project folder:
   ```
   mkdir -p projects/my_part/geometry projects/my_part/tagging projects/my_part/runs/run_01
   ```
2. Put exactly one STEP file in `projects/my_part/geometry/`.
3. Copy `project_config.py` and a `run_config.py` from the beam project and
   edit them.
4. List the faces:
   ```
   python -m tagging.pick projects/my_part --list
   ```
   A table of every face appears, with its number, centre point, area and
   normal direction. Work out which face is which from the coordinates.
5. Record your choices — the names are yours, use whatever is descriptive:
   ```
   python -m tagging.pick projects/my_part --tag FIXED_END=1 --tag LOAD_FACE=7
   ```
6. Reference those same names in `run_config.py`, and run it.

Step 4 and 5 happen **once per part**, not once per run. Afterwards the
pipeline re-finds those faces automatically by matching their centre point,
area and orientation — so it keeps working if you re-export the STEP or make
small changes elsewhere on the model.

---

## 7. When something goes wrong

Every failure prints a block headed `PIPELINE ERROR` explaining what could not
be established. The pipeline is deliberately built to stop rather than guess: a
finite element analysis does not crash when it is set up wrongly, it returns a
confident and incorrect number. Stopping is the feature.

| Message | Cause | Fix |
|---|---|---|
| `Fingerprint 'X' matched no face` | The geometry changed, or the manifest belongs to a different part. | Re-run the tagging step. Do not widen the tolerances — that trades a loud failure for a silent wrong answer. |
| `Fingerprint 'X' matched N faces` | Two faces are geometrically indistinguishable. | Pick a more distinctive face, or tighten `FP_CENTROID_TOL` in `core/pipeline_config.py`. |
| `CalculiX executable 'ccx' was not found` | The solver is not installed or not on PATH. | Re-run step 2. Check `ccx -v` works in a fresh Terminal window. |
| `pygccx converted zero elements` | The mesh has no whole-body physical group. | Re-mesh without `--reuse-mesh`. |
| `The mesh contains N linear tetrahedra` | Element order was not applied. | Report it — this should be impossible and indicates a real bug. |
| `declares unit system '...' but the pipeline is configured for '...'` | A material file is in the wrong units. | Convert the values. Everything in this pipeline is mm, N, MPa, tonne. |
| `Validation FAILED` | The pipeline ran but the answer disagrees with beam theory by more than 5%. | The result is not trustworthy. Check the load direction, the geometry dimensions in the `VALIDATION` block, and the mesh density. |
| `ccx2paraview is not installed` | Viewer packages missing. | `pip install ccx2paraview pyvista` with the venv active. |
| `No .vtu file in ...` | The run predates the export, or used `--no-vtu`. | `python view.py <project> <run> --export-vtu` |
| `Field 'X' is not in ...` | Misspelled field name. | The error lists the available fields. |
| Gmsh window opens blank or does not appear | Rare macOS windowing issue. | Check `gmsh -version` works, then try opening the file directly: `gmsh projects/<project>/geometry/<file>.step` |

If a run fails, `run_log.txt` and `results/*_solver.log` between them contain
everything that happened. Those two files are the right thing to attach when
asking for help.

---

## 8. Scope of this version

Built and working:

- Arbitrary STEP input, any source
- Automatic face identification by geometric fingerprint
- Quadratic tetrahedral meshing with curvature refinement
- Linear-static structural analysis in CalculiX
- Results as numpy arrays plus a text summary
- Analytical validation against the cantilever closed-form solution
- Geometry, tagged-face and mesh visualisation in the Gmsh GUI
- Element quality inspection
- Instant deformed-shape and contour viewer
- ParaView export with error-estimate field

Deliberately not built yet, and parked on purpose:

- Any physics beyond linear static — modal, thermal, nonlinear, buckling
- Hexahedral meshing
- Local mesh refinement near loads and constraints
- Report generation
- Automated mesh convergence studies
- Stress-field validation against a closed-form solution (displacement is
  validated; stress is not yet)
- Any AI or agent layer

Materials: SS304 only. Adding another is a matter of dropping a JSON file into
`core/materials/library/` and recording its source in `sources.md`. No code
changes are needed.
