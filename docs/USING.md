# Using the Pipeline

Day-to-day guide. For first-time installation see `SETUP_HUMAN.md`.

Everything is reached through one command:

```
fea
```

That opens a menu. Pick a project, pick what to do. Nothing needs memorising and
nothing needs activating.

Every command the menu runs is printed before it runs, so the direct form stays
visible if you ever want it.

---

## The workflow

Five steps, and only the first is ever repeated per part.

| Step | Menu entry | What it does |
|---|---|---|
| 1 | *(see below)* | Create a project and put a STEP file in it |
| 2 | Tag faces and edges | Click the faces you care about and name them |
| 3 | Set up a new run | Say what each face does, pick a material and mesh size |
| 4 | Run an analysis | Mesh if needed, solve, check |
| 5 | View results | Look at the deformed shape and stress |

Step 2 happens **once per part**, not once per run. After that the pipeline
re-finds those faces automatically, even if you re-export the STEP.

Step 3 happens once per **run**. Several runs can share one set of tags — a
different load, a different material, a finer mesh.

---

## 1. Creating a project

```
mkdir -p projects/my_part/geometry projects/my_part/tagging projects/my_part/runs
cp projects/beam_cantilever/project_config.py projects/my_part/
open projects/my_part/geometry
```

Drag your STEP file into the Finder window that appears. Then `fea list` should
show it, marked `[not tagged]`.

> **On Windows** the three lines above are macOS/Linux commands. Run
> `.\fea.bat new my_part` instead (it creates the same folders and a
> `project_config.py`), then open `projects\my_part\geometry` with
> `explorer projects\my_part\geometry` and put your STEP file there. See
> `SETUP_HUMAN_WINDOWS.md`.

Export STEP from your CAD package with a single solid body. Assemblies, surface
bodies and wireframe geometry are not supported.

**Check the import before going further.** From the menu, *View geometry*. The
terminal prints a bounding box:

```
Bounding box (mm): x [-4.000, 4.000], y [-1.800, 1.800], z [-8.150, 8.150]
```

Those numbers must be your part's real dimensions in millimetres. Your CAD
package writes unit information into the STEP header and the pipeline converts
everything to millimetres on import. If the numbers are out by a factor of a
thousand, stop — everything downstream would be wrong by the same factor.

---

## 2. Tagging

From the menu: **Tag faces and edges**. Gmsh opens with your part.

1. Left tree → **Geometry → Physical groups → Add → Surface**
2. Click a face. It highlights.
3. Type a name — `FIXED_END`, `LOAD_FACE`, whatever describes it
4. Press **`e`** to finish that group
5. Repeat for each face
6. **Close the window.** Tagging continues in the terminal.

For an edge, use **Add → Curve** instead of Surface. Edges are for line
constraints — a support along a line, or removing a single direction of movement
that no face can express.

Names are cleaned up automatically: spaces become underscores and everything is
upper-cased, because a CalculiX set name cannot contain a space. `bottom face`
becomes `BOTTOM_FACE`.

**Tagging is additive.** Tags you already have are loaded into the session and
kept, so correcting one face does not mean re-selecting all of them.

**Select one entity per name.** If two faces need the same treatment, give them
two names and list both when setting up the run.

### Did you click the right face?

The terminal prints what it got:

```
  TAGGED
  ------------------------------------------------------------
  FIXED_END            face  at (0.0, 10.0, 10.0)
  LOAD_FACE            face  at (400.0, 10.0, 10.0)
  ------------------------------------------------------------
```

Read the coordinates. They tell you which face you actually selected, which is
not always the one you meant.

Then, from the menu, **Check tagged faces**. Your part appears with each tagged
face in a different colour and everything else grey. Confirm the colours sit
where you intended *before* solving anything — an analysis of the wrong problem
is still an analysis, and it looks exactly as convincing as the right one.

### Removing a tag

From the menu: **Remove a tag**, then pick it from the list. Deleting a group
inside Gmsh does not work — Gmsh records additions to its file but not removals,
so a deleted group comes back.

---

## 3. Setting up a run

From the menu: **Set up a new run**. It asks about each tagged entity in turn:

```
  What is FIXED_END for?
      1. Fully fixed - clamped, cannot move at all
      2. Held in one direction only - a symmetry plane or a support
      3. Carries a force
      4. Carries a pressure
      5. Nothing - only used for measuring results (default)
```

Then material, element size, and a name for the run. It shows a summary before
writing anything.

**On element size:** it suggests roughly five elements across the thinnest part
of your geometry. That is a starting point, not an answer. The way to know
whether it is fine enough is to halve it and see whether the result moves. If it
does, the coarse one was too coarse to trust.

**On pressure:** positive pushes *into* the face. Negative pulls.

**On force:** the value is the total resultant on that face, in newtons, and it
is spread across the face properly rather than dumped on one node.

The result is an ordinary `run_config.py` — commented, readable, editable. If
changing one number is quicker than answering the questions again, just edit it.

---

## 4. Running

From the menu: **Run an analysis**.

**The mesh is built only when it needs to be.** Run the same thing twice and the
second one goes straight to solving:

```
--- Meshing stage skipped: the mesh is current ---
```

Change the element size, the geometry or the tags and it rebuilds, telling you
which of those changed:

```
--- Meshing stage: the element size changed from 4 to 2 mm ---
```

If you want to look at the mesh before committing to a solve, use **Build the
mesh only**, then **View the mesh**. Turn on quality shading to see whether any
elements are badly shaped.

---

## 5. Reading the result

### Displacement and stress

```
Max magnitude      : 4.13837 mm at node 55
Max von Mises      : 153.999 MPa at node 2640
```

Stress within roughly one thickness of a load or a constraint is an artefact of
how that boundary condition was applied, not a physical result. Do not quote a
peak stress that sits right at a clamped face.

### The equilibrium check

```
EQUILIBRIUM
Reaction at constraints    (    0.004,      500.0,      0.001) N
Applied load               (        0,     -500.0,          0) N
  BALANCED - residual is 0.00% of the applied load.
```

Whatever load goes in must come back out through the constraints. This needs no
reference answer, so it is the one check that works on a real part.

It catches a load on the wrong face, a load in the wrong direction, a value
entered in the wrong units, a constraint you did not intend carrying part of the
load, and a coupling that failed to attach.

It is a **necessary** check, not a sufficient one. A balanced model can still
have too coarse a mesh or the wrong material. If it does *not* balance, stop and
check the tagged faces before believing anything else in the output.

### The yield check

```
  *** EXCEEDS YIELD ***   THIS RESULT IS NOT VALID
  Peak 308 MPa is 1.43x the 215 MPa yield of Stainless Steel AISI 304
```

Linear-elastic analysis assumes the material never yields. Past that point the
assumption is false and the whole result is void — not just the stresses, but
the displacements too, since a yielded part is no longer as stiff as the solver
assumed.

CalculiX cannot catch this itself. It is given a modulus and a Poisson's ratio
and nothing else, so it computes a perfectly self-consistent answer to a
question that does not describe reality.

Below 0.8x yield nothing is said. From 0.8x you get a margin warning. At 1.0x
and above the result is flagged as invalid.

### Validation

The bundled example projects carry a `VALIDATION` block comparing against a
known answer, and report PASS or FAIL. A real part has no known answer, so no
validation block, and the run says so. That is expected, not a problem — it is
why the equilibrium and yield checks exist.

---

## Judging a result with no reference answer

The bundled examples are checked against textbook and published values. Your own
part is not. In rough order of value:

1. **Equilibrium.** Automatic, and the strongest thing available.
2. **Your own estimate.** Work out roughly what you expect before you run it.
   A hand calculation within 20% is a real check; agreeing with a number you
   only computed after seeing the answer is not.
3. **Mesh convergence.** Halve the element size and re-run. If the answer moves
   more than a few percent, the coarse mesh was not good enough.
4. **Does it deform the way you expect?** Weakest of the four, and the easiest
   to fool yourself with — but a result that bends the wrong way is obvious.

---

## Where things are

```
projects/my_part/
├── geometry/            your STEP file
├── tagging/
│   └── tag_manifest.json    the tagged faces, found again by geometry
└── runs/
    └── bend_01/
        ├── run_config.py       what you asked for
        ├── mesh.msh            the mesh
        ├── run_log.txt         complete record of the run
        └── results/
            ├── summary.txt         maxima and the yield check
            ├── equilibrium.txt     the equilibrium check
            ├── validation.txt      the analytical comparison, if any
            ├── *.inp               the CalculiX input file
            ├── *.frd               raw solver output
            ├── *_solver.log        everything the solver printed
            ├── *.vtu               for ParaView
            └── parsed_results.npz  displacements and stresses as arrays
```

Nothing is overwritten between runs. Every number traces back to the
configuration that produced it, and the configuration is a text file under
version control.

---

## Direct commands

The menu covers everything, but each entry has a direct form:

```
fea list                        projects and runs
fea view <project> --geometry   the part, with face numbers
fea view <project> --tags       the tagged faces, coloured
fea tag <project>               click to tag
fea untag <project> [NAME]      remove a tag
fea setup <project>             build a run configuration
fea mesh <project> <run>        mesh only, no solve
fea run <project> <run>         mesh if needed, solve, check
fea view <project> <run> --results     deformed shape and contours
fea view <project> <run> --mesh        the mesh
fea view <project> <run> --paraview    open in ParaView
fea check <project> <run>       solver determinism self-test
```

Project names can be abbreviated: `beam` finds `beam_cantilever`, `le10` finds
`nafems_le10`.

---

## When something goes wrong

Every failure prints a block headed `PIPELINE ERROR` explaining what could not
be established. The pipeline stops rather than guessing, deliberately: a finite
element analysis does not crash when it is set up wrongly, it returns a
confident and incorrect number.

| Message | Cause | Fix |
|---|---|---|
| `Fingerprint 'X' matched no face` | The geometry changed, or the manifest belongs to another part | Re-tag. Do not widen tolerances — that trades a loud failure for a silent wrong answer |
| `Fingerprint 'X' matched N faces` | Two entities are geometrically indistinguishable | Pick a more distinctive one, or tighten `FP_CENTROID_TOL` in `core/pipeline_config.py` |
| `No physical groups were created` | Nothing was tagged in Gmsh, or `e` was not pressed | Re-tag. The sequence is Add → Surface, click, name, `e` |
| `These groups hold more than one entity` | Several faces were selected into one group | Give each its own name |
| `*** DOES NOT BALANCE ***` | Load not fully reacted | Check the tagged faces and the load direction before believing anything |
| `*** EXCEEDS YIELD ***` | Past the elastic limit | Reduce the load, change material or section. The result is not valid as it stands |
| `CalculiX executable 'ccx' was not found` | Solver not installed or not on PATH | See `SETUP_HUMAN.md` step 2 |
| `declares unit system '...'` | A material file is in the wrong units | Everything is mm, N, MPa, tonne |
| No Gmsh window appears | Native Gmsh not installed | Install it from gmsh.info — see `SETUP_HUMAN.md` |

`run_log.txt` and `results/*_solver.log` between them contain everything that
happened. Those two files are the right thing to attach when asking for help.

---

## What this version does and does not do

**Does:**

- Any STEP file with a single solid body
- Faces and edges identified by clicking, found again automatically
- Quadratic tetrahedral meshing with curvature refinement
- Linear-static structural analysis
- Forces and pressures; full, partial and line constraints
- Equilibrium and yield checks on every run
- Validation against closed-form and published references
- Viewing at every stage

**Does not:**

- Any physics beyond linear static — no modal, thermal, buckling, contact, or
  plasticity
- Hexahedral meshing
- Local mesh refinement near loads and constraints
- Assemblies or multi-body parts
- Automatic mesh convergence studies
- Report generation

Materials: SS304 and the LE10 benchmark material. Adding one means dropping a
JSON file into `core/materials/library/` and recording its source in
`sources.md`. No code changes needed.
