# Setup and Operation Guide

> **Windows?** Use `SETUP_HUMAN_WINDOWS.md` instead.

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
pip install -r docs/requirements.txt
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

**3e. Verify everything**

```
python -c "import gmsh, pygccx, numpy, scipy; print('All packages OK')"
ccx -v
```

You want `All packages OK` followed by a CalculiX version. If both appear, the
installation is complete.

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

The everyday way to run anything in this pipeline is the `fea` command, which
opens an interactive menu — nothing to memorise, and it prints the equivalent
direct command as it goes, so the two are always learnable from each other.

```
fea
```

Pick `beam_cantilever` from the list, then `Run an analysis`, then the run
(`run_01`). This is equivalent to typing `python run.py projects/beam_cantilever
run_01` directly, which still works if you prefer typing commands — the menu
is a front end to the same thing, not a different thing.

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

## 5. Everyday use

Everything below can be done two ways: through the `fea` menu (type `fea` with
no arguments, and pick options by number), or with the direct commands the
menu itself prints as it runs. Neither is more "correct" than the other — the
menu exists so nothing needs to be memorised, and the direct commands remain
available for anyone who prefers typing them, or for scripting. This guide
shows the menu path first in each case, with the equivalent direct command
alongside it.

### Setting up a new part

**1. Create the project.**

From the menu: `fea` → `Create a new project` → type a name.

Direct equivalent: `fea new my_part`

This creates `projects/my_part/geometry/`, `projects/my_part/tagging/`, and
`projects/my_part/runs/`, along with a `project_config.py` you can edit
afterwards if the defaults do not suit the part.

**2. Add the geometry.**

Put exactly one STEP file in `projects/my_part/geometry/`. There is no menu
step for this — it is a file you place yourself, in Finder or Terminal.

**3. Look at it, and check the size is right.**

From the menu: pick `my_part` → `View geometry, with face numbers labelled`.

Direct equivalent: `fea view my_part --geometry`

This opens the part in Gmsh with every face's topological number drawn on it.
Confirm the bounding box printed in the terminal matches your part's real
size in millimetres — if it is off by a factor of 1000, the STEP file's units
were not read as expected, and this needs fixing before doing anything else.

**4. Tag the faces and edges you need.**

Boundary conditions attach to named faces and edges, not raw numbers, because
Gmsh's own numbering is not guaranteed stable — re-export the same part and
face 3 might become face 5. Tagging assigns a durable name to each entity by
recording its geometric fingerprint (its centre point, size, and orientation),
which is re-matched automatically every time the part is used afterwards.

The everyday way to tag is by clicking, directly in the Gmsh window:

From the menu: pick `my_part` → `Tag faces and edges - click them in Gmsh`.

Direct equivalent: `fea tag my_part`

This opens the part in Gmsh. Click a face (or an edge, for a line-shaped
boundary condition such as a knife-edge support), give it a name when
prompted, and repeat for every face or edge a constraint or load will attach
to. Close the Gmsh window when done — the names you gave are saved
automatically.

If you already know the topological face numbers from an earlier `--geometry`
view and would rather type them than click, a table-based alternative exists:

From the menu: pick `my_part` → `Tag from a coordinate table instead`.

Direct equivalent: `fea tag my_part --list`, followed by
`fea tag my_part --tag FIXED_END=1 --tag LOAD_FACE=7` once you have read the
numbers off the printed table.

Either way, tagging happens **once per part**, not once per run. The pipeline
re-finds each named face or edge automatically afterwards by matching its
fingerprint — so it keeps working if you re-export the STEP file or make
small changes elsewhere on the model. A tag can be removed later from the
menu (`Remove a tag`) or with `fea untag my_part <name>` if a mistake needs
correcting.

**5. Check the tags landed where you expect.**

From the menu: pick `my_part` → `Check tagged faces - confirm the BCs are
right`.

Direct equivalent: `fea view my_part --tags`

Each named face or edge is shown coloured and labelled. Untagged geometry is
grey. Confirm every colour sits where you intended before setting up a run —
this is the point to catch a face tagged in the wrong place, not after
solving.

**6. Build the run configuration by answering questions.**

Once tagging is done, the guided setup reads the tags already recorded, asks
what each one is for (fully fixed, held in one direction only, carries a
force, carries a pressure, or nothing), asks for the material and a mesh
density, and writes an ordinary `run_config.py` from the answers.

From the menu: pick `my_part` → `Set up a new run - answer a few questions`.

Direct equivalent: `fea setup my_part`

While this runs, a view of the part with every tagged entity shown - the
same picture `--tags` shows on its own - opens alongside it automatically as
a passive visual reference, so the question "What is FIXED_END for?" can be
answered while actually looking at where FIXED_END is, rather than only from
its name and a coordinate. This window is not clickable or wired to
anything; rotate and look at it freely, and close it whenever suits.

The file this writes is still an ordinary, readable, git-trackable Python
file. Answering questions is an easier way to produce one than typing it by
hand, but it is not a different kind of thing — the file itself remains the
system of record, and can be opened and edited directly at any time
afterwards, whether or not it was originally written by the guided setup.

**7. Run it.**

From the menu: pick `my_part` → `Run an analysis` → pick the run.

Direct equivalent: `fea run my_part run_01`

---

### Changing the load, constraints, or material on an existing part

The run configuration is a plain Python file — open
`projects/my_part/runs/run_01/run_config.py` directly and edit `CONSTRAINTS`,
`LOADS`, or `MATERIAL`, then run it again. `run.py` checks on its own whether
the geometry, tags, element size or curvature setting have changed since the
mesh was last built, and only re-meshes when one of those actually has -
editing a load or constraint does not require or trigger a re-mesh, so a
repeat run after a boundary-condition change reuses the existing mesh
automatically, with no flag needed. `--reuse-mesh` exists as a manual
override for the rarer case of deliberately keeping an old mesh despite a
change that would otherwise trigger a rebuild - it warns when used this way.

To try a genuinely different set of boundary conditions on the same tagged
geometry rather than editing in place, set up a fresh run instead:

From the menu: pick `my_part` → `Set up a new run` again, and give it a new
run name when asked.

This re-asks the same questions against the same tags, without disturbing
`run_01`. Nothing is ever overwritten between runs — every configuration and
its results stay traceable to each other.

### Changing the mesh density

Edit `ELEMENT_SIZE` in the run config (or answer the guided setup's element
size question differently when creating a new run) and run **without**
`--reuse-mesh`, so the mesh is actually rebuilt at the new density. Smaller
number, finer mesh, longer solve.

If a result moves meaningfully when you refine the mesh, it is not converged
and the coarse answer should not be used. For reference, the bundled
cantilever gives 4.1364 mm at 8 mm elements, 4.1384 mm at 4 mm, and 4.1392 mm
at 2.5 mm — a 0.07% spread across a twenty-sevenfold increase in element
count. That is what converged looks like.

A convergence study across three densities can also be run automatically:

From the menu: pick `my_part` → `Check mesh convergence - is the mesh fine
enough?`.

Direct equivalent: `fea converge my_part run_01`

### Letting an AI program work the pipeline (MCP)

An AI program that supports MCP can work this pipeline itself: create projects,
and set up, mesh, solve and report runs. You connect it once. The pipeline
prints a small block of text; you put that block into the AI program's
configuration.

Status: tested here with the pipeline's own test client only. No AI program was
connected.

Trust: the AI program can create and change projects in the workspace. Connect
only a program you trust.

**1. Get the block.**

From the menu: `fea` → under `OTHERS`, pick `Connect an AI program (MCP)`. The
screen shows the block. Copy it from the first `{` to the last `}`. Press Enter
to go back.

Direct equivalent: `fea mcp --print-config`

If `fea` is not installed as a command, open a Terminal in the pipeline folder
and type `./fea mcp --print-config` instead. Either way nothing is started. The
block is printed, and one more line says what it is for. The block looks like
this, with the real paths of your machine in place of the two `/path/to/...`
entries:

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

`command` is the `fea` launcher of the pipeline that printed the block.
`FEA_WORKSPACE` is the workspace in use when the block was printed. A line
`CCX_PATH` stands under `env` only when that variable is set on your machine.
Use the block as it is printed. Do not type the paths by hand.

**2. Put the block into the AI program's configuration.**

The AI program must start one process: the `command` of the block, with its
`args`, and with the variables of `env` set. Where that is written depends on
the program:

- A program that reads an `mcpServers` object from its configuration file: put the block in as it stands. If the file already holds an `mcpServers` object, add only the entry `"fea": { ... }` to it.
- Claude Desktop: the file is `~/Library/Application Support/Claude/claude_desktop_config.json` on macOS and `%APPDATA%\Claude\claude_desktop_config.json` on Windows; it holds an `mcpServers` object (from the program's documentation, read 2026-12-25; not run here).
- Claude Code, first form: `claude mcp add --env <KEY>=<value> --transport stdio <name> -- <command> [args...]` (from the program's documentation, read 2026-12-25; not run here).
- Claude Code, second form: `claude mcp add-json <name> '<json object with command, args, env>'` (from the program's documentation, read 2026-12-25; not run here).

In the last two lines `<name>` is `fea`, `<KEY>=<value>` is each entry of the
block's `env`, `<command>` and `[args...]` are the block's `command` and `args`,
and the json object is the part of the block inside `"fea":`.

**3. Start the AI program again.**

Close the AI program and open it again. It starts the pipeline's server itself.
You start nothing by hand, and no Terminal has to stay open.

**4. Check.**

Ask the AI program which tools of the pipeline it sees. It should name the
pipeline's tools, among them `new_project`, `setup_run`, `mesh_run`,
`start_run`, `run_status` and `render_report`. The list the AI program
itself shows is the full one: the pipeline's server answers it.
`OPERATOR_MANUAL.md`, section 2b, row `python -m mcp_server`, says what the
server offers and names some of the tools, not all. If it names none,
the block is not in the place the program reads, or a path in it is wrong: print
the block again (step 1) and compare.

**5. What the AI is told first.**

Nothing has to be explained to it. The server offers the prompt `run_analysis`:
it names the steps of a whole analysis in order, and what to ask you instead of
guessing. The server also offers the operator manual as resources
(`fea://manual/preamble`, `fea://manual/1` to `fea://manual/9`) and the material
library (`fea://materials`). The AI program reads them itself.

---

## 6. When something goes wrong

Every failure prints a block headed `PIPELINE ERROR` explaining what could not
be established. The pipeline is deliberately built to stop rather than guess: a
finite element analysis does not crash when it is set up wrongly, it returns a
confident and incorrect number. Stopping is the feature.

| Message | Cause | Fix |
|---|---|---|
| `Fingerprint 'X' matched no face` | The geometry changed, or the manifest belongs to a different part. | Re-tag the part (step 4 above). Do not widen the tolerances — that trades a loud failure for a silent wrong answer. |
| `Fingerprint 'X' matched N faces` | Two faces are geometrically indistinguishable. | Pick a more distinctive face, or tighten `FP_CENTROID_TOL` in `core/pipeline_config.py`. |
| `CalculiX executable 'ccx' was not found` | The solver is not installed or not on PATH. | Re-run step 2. Check `ccx -v` works in a fresh Terminal window. |
| `pygccx converted zero elements` | The mesh has no whole-body physical group. | Re-mesh without `--reuse-mesh`. |
| `The mesh contains N linear tetrahedra` | Element order was not applied. | Report it — this should be impossible and indicates a real bug. |
| `declares unit system '...' but the pipeline is configured for '...'` | A material file is in the wrong units. | Convert the values. Everything in this pipeline is mm, N, MPa, tonne. |
| `Load on 'X' is a resultant force, but 'X' is an edge` | A force load was set up on a tagged edge rather than a face. | Not supported - a real contact patch (a bolt head, a bracket foot) almost always has some finite area anyway. Tag a small face instead of the edge. |
| `Load on 'X' is a pressure, but 'X' is an edge` | Same underlying reason as above - pressure needs an area to act over. | Use a face, or apply a resultant force instead. |
| `Validation FAILED` | The pipeline ran but the answer disagrees with beam theory by more than 5%. | The result is not trustworthy. Check the load direction, the geometry dimensions in the `VALIDATION` block, and the mesh density. |

If a run fails, `run_log.txt` and `results/*_solver.log` between them contain
everything that happened. Those two files are the right thing to attach when
asking for help.

---

## 7. Scope of this version

Built and working:

- Arbitrary STEP input, any source
- Automatic face and edge identification by geometric fingerprint, either by
  clicking in Gmsh or from a coordinate table
- A guided run-configuration builder that asks what each tagged entity is
  for, with the tagged geometry shown alongside it as a visual reference
- Quadratic tetrahedral meshing with curvature refinement
- Linear-static structural analysis in CalculiX
- Constraints and resultant forces on either a face or an edge; pressure and
  distributed loads on a face
- Equilibrium, yield, and peak-stress-away-from-constraints checks on every
  run
- Results as numpy arrays plus a text summary
- Analytical validation against closed-form and published benchmark cases
- Automated mesh convergence studies
- Interactive geometry, mesh, and results viewers, opened from the same `fea`
  command

Deliberately not built yet, and parked on purpose:

- Any physics beyond linear static — modal, thermal, nonlinear, buckling
- Hexahedral meshing
- Local mesh refinement near loads and constraints
- A resultant force applied off-centre on a face (an eccentric or torsional
  load) — the pilot node used to apply a force is currently always placed at
  the loaded face's centroid
- Constraining an arbitrary group of mesh nodes directly, independent of any
  tagged CAD face or edge
- Any AI or agent layer

Materials: SS304 only, currently with provisional (nominal, not yet
traced-to-source) properties — see `core/materials/sources.md`. Adding
another material is a matter of dropping a JSON file into
`core/materials/library/` and recording its source there. No code changes
are needed.
