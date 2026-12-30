# How to use the pipeline

This guide takes you from a STEP file to a result you can judge. If you have not
installed the pipeline yet, start with the guide for
[macOS](How_to_setup/SETUP_HUMAN.md) or
[Windows](How_to_setup/SETUP_HUMAN_WINDOWS.md).

Open the menu from inside the `fea_pipeline` folder:

```
./fea           macOS
.\fea.bat       Windows
```

This guide writes `./fea` everywhere. On Windows, type `.\fea.bat` instead.

## Three words to know

- **Project:** one part. It holds one STEP file and all the analyses of it.
- **Run:** one analysis of that part, with its own loads, material, mesh and
  results. A project can have as many runs as you like.
- **Tag:** a name you give to a face or an edge, such as `FIXED_END`. Supports and
  loads are attached to tags.

## Using the menu

- Type the number of an entry and press Enter.
- `/b` goes back one step. `/q` cancels or quits.
- When a question shows a value in brackets, such as `[run_01]`, pressing Enter
  accepts it.
- `/g` opens your part in a window, wherever the screen offers it.

The menu only shows what you can do at that moment. **View results**, for
example, appears once there are results. This also means the numbers change, so
this guide refers to entries by name.

## A complete analysis

### 1. Create a project

Choose **Create a new project** and give it a name. A file window opens; pick your
STEP file. The pipeline copies it, so your original is not touched.

The file must contain **one solid body**. Assemblies and surface-only models do
not work.

### 2. Check the size

Choose **View geometry, with face numbers labelled**. The terminal prints the size
of the part in millimetres:

```
Bounding box (mm): x [0.000, 400.000], y [0.000, 20.000], z [0.000, 20.000]
```

Compare this with your real part. If it is 1000 times too large or too small, fix
the units in your CAD program and export again. Every later result depends on it.

### 3. Set up a run

Choose **Set up a new run**. You are asked for a name, then the type of analysis:

| Type | What it tells you |
|---|---|
| **Static** | How far the part moves and how high the stress is. Use this unless you need one of the others |
| **Modal** | The frequencies at which the part naturally vibrates |
| **Buckling** | The load at which a slender part suddenly gives way |
| **Load history** | Loads that change over time. You can set this up, but it **cannot be solved yet** |

**Name the faces.** For the first run of a project, Gmsh opens:

1. In the tree on the left, open **Geometry > Physical groups > Add > Surface**.
   For an edge, use **Curve** instead of **Surface**.
2. Click the face. If several faces belong together, click all of them.
3. Type a name in the **Name** box and press `e` to finish.
4. Repeat for every face that is held or loaded.
5. Close the window and go back to the terminal.

In Gmsh, `u` undoes the last click and `q` drops the current selection. Later runs
can reuse these names, so you normally do this once per part.

**Say what each face does.** For every tag you choose one of these:

| Choice | Use it when |
|---|---|
| Fully fixed | The face cannot move at all |
| Held in one direction only | The face can slide but not move in one direction, such as a roller or a symmetry plane |
| Carries a force | You know the total force on the face, in newtons. It is spread over the face for you |
| Carries a pressure | You know the pressure, in MPa. Positive presses into the face |
| Prescribed displacement | You know how far the face moves, in mm, and want the force that takes |
| Nothing | You only want to read results there |

A minus sign reverses the direction. For example, `-500` along y acts downwards
when y points up.

**Choose the material.** `ss304` (stainless steel) is the only real material
supplied, and its values still need checking against a published source before you
rely on them. The others are for test cases. Take care here: the default is a test
material, so pressing Enter does **not** give you steel.

The remaining questions can usually be left at their defaults:

- **Gravity:** include it if the part's own weight matters.
- **Symmetry:** this only checks that the result is symmetric. It does not turn
  half a part into a whole one.
- **Large deflection:** switch it on if the part visibly changes shape under load.

You then see a summary. Read it before you accept.

### 4. Check the faces

On the run's screen, choose **Edit setup**, then **Check tagged faces**. Your
tagged faces are coloured and the rest is grey. A load on the wrong face still
gives a believable-looking answer, so take a moment here.

### 5. Build the mesh

Choose **Mesh**, then **Build the mesh**. The mesh divides the part into small
elements.

- **Tet** works for any solid. Choose this if you are unsure.
- **Hex** only works for rectangular bars and blocks.

Then enter an element size in millimetres. A good first try is a quarter of the
thinnest part: for a 20 mm bar, use 5 mm. Smaller elements are more accurate but
take longer. The mesh opens so you can look at it.

### 6. Solve

Choose **Run an analysis**. Small models take seconds. On a Mac, **Run in the
background** lets you close the menu while a long analysis continues.

The pipeline stops an analysis that is too big for your computer. A standard
analysis can have up to 100,000 nodes and 5 minutes of solving; large deflection
and plasticity can have 300,000 nodes and 30 minutes. If you reach a limit, use a
larger element size.

### 7. Look at the results

| Menu entry | What you get |
|---|---|
| **Run Summary** | The main numbers and whether the result is trusted. Start here |
| **View results** | The deformed part in 3D, coloured by stress, displacement and more |
| **Open a saved report** | An HTML page with pictures and all the checks, easy to share |
| **Open results in ParaView** | The full results, for detailed study |
| **Reaction at a tagged face** | The force and moment at a support |

The 3D view may exaggerate the bending so that you can see it. Read the numbers,
not the shape, to see how far the part moved.

## Can I trust the result?

The **Status** line in the run summary tells you:

| Status | Meaning |
|---|---|
| `result trusted` | The automatic checks passed |
| `RESULT NOT TRUSTED` | A check failed. The reason is printed; do not use the numbers |
| `RESOURCE STOP` | The analysis was too big for the limits. There is no result |
| `ERROR` | Something went wrong and the message says what. There is no result |
| `modal result` or `buckling factors not checked` | It solved, but there is no automatic check for this type yet. Compare it with a hand calculation |

"Trusted" means the model is consistent with itself. It cannot tell whether you
entered the right load or the right material. These four checks help you decide:

**1. Does the force balance?** Every load on the part must be carried by the
supports. The report should say `BALANCED`. If it does not, look at your loads and
supports first.

**2. Is the stress below yield?** Above the yield strength, metal deforms
permanently and a standard analysis is no longer valid. This applies to the
displacement as well as the stress.

**3. Is the peak stress real?** Stress right at a clamped face is usually too high,
because no real support is perfectly rigid. Use the line **Peak away from
constraints** instead.

**4. Is the mesh fine enough?** See the next section. It also helps to estimate the
answer by hand *before* you run.

## Is my mesh fine enough?

If a finer mesh changes the answer, the first mesh was too coarse. The pipeline can
test this for you. On a solved run, choose **Check mesh convergence**, then either:

- **Refine until settled:** it makes the mesh finer, step by step, until the answer
  stops changing.
- **Add mesh sizes to study:** you choose the sizes, for example `10,7,5`.

You get a table like this one, from the test beam:

```
element size      nodes        max disp     change
       10 mm       1839      4.13825 mm          -
        7 mm       6176      4.13936 mm     +0.03%
        5 mm      13155      4.14064 mm     +0.03%
```

Here the answer barely moves, so even the coarsest mesh was good enough for
displacement. Stress usually needs a finer mesh. If the peak stress keeps climbing
with every step, it is probably at a sharp corner or a support, where no mesh will
settle it.

## Changing something and running again

- **To compare two versions,** choose **Copy a run**. You can change the force, its
  direction, the material or large deflection. The mesh can be reused, so there is
  nothing to rebuild.
- **To correct a mistake,** choose **Edit setup**, then **Edit this run's values**.
  Solve again afterwards, because the old results belong to the old values.
- **To change the mesh,** choose **Mesh**, then **Edit and regenerate**.

If you change the part in CAD, create a new project for the new version. The
pipeline recognises faces by their position, size and direction. If a face has
moved, it stops and tells you instead of guessing.

## Where your files are

Projects are kept in `fea_workspace`, next to the `fea_pipeline` folder:

```
fea_workspace/projects/my_part/
├── geometry/               your STEP file
└── runs/run_01/
    ├── run_config.py       your settings, as readable text
    ├── run_summary.txt     the main numbers and the status
    ├── setup/              the tagged faces
    ├── mesh/               the mesh
    ├── results/            summary and force balance
    │   └── raw/            solver files, logs and the ParaView file (.vtu)
    └── report/             the HTML report and its pictures
```

To keep projects somewhere else, set `FEA_WORKSPACE` to the full path of that
folder.

## Commands instead of the menu

Almost everything in the menu can also be typed. The menu prints each command as
it runs it, so you can pick them up as you go. These are the most useful:

```
./fea list                                  show projects and runs
./fea new my_part --step part.step          create a project
./fea setup my_part                         set up a run
./fea mesh my_part run_01 --size 5          build a mesh with 5 mm elements
./fea run my_part run_01                    solve
./fea summary my_part run_01                show the run summary
./fea view my_part run_01 --results         open the 3D view
./fea converge my_part run_01 --auto        check mesh convergence
./fea copy-run my_part run_01 run_02 --force LOAD_FACE=-800
```

`./fea --help` lists them all. The full reference is
[OPERATOR_MANUAL_FOR_AI.md](../OPERATOR_MANUAL_FOR_AI.md). It is written for AI
agents, so it is long and dense.

## When something goes wrong

The pipeline stops when it is unsure. The text under `PIPELINE ERROR` explains why.

| What you see | What it means | What to do |
|---|---|---|
| `matched no face` | A tagged face is no longer where it was | Tag it again |
| `matched N faces` | Two faces look the same to the pipeline | Tag a more distinctive face |
| `DOES NOT BALANCE` | The supports do not carry the whole load | Check the tagged faces and the force direction |
| `EXCEEDS YIELD` | The stress is past the elastic limit | Reduce the load, or change the part or material |
| `RESOURCE STOP` | Too many nodes, or not enough memory or time | Use a larger element size |
| CalculiX was not found | The solver is not installed, or cannot be found | Go back to the installation guide |
| The Gmsh window does not open | The Gmsh application is missing | Go back to the installation guide |

If you need help from someone, send them `run_summary.txt` and the two `.log` files
in `results/raw/`.

## Limits

- One solid part per project. No assemblies and no contact between parts.
- No heat, impact or time-dependent analysis.
- You choose one element size for the whole part. You cannot refine a single area.
- A force acts on a face, not on an edge.
- Large deflection works with a centred force on a face. It is refused together
  with pressure, gravity, an offset force or a prescribed displacement.
- Units are always millimetres, newtons, MPa and tonnes.

To add a material, copy `core/materials/library/ss304.json`, change the values and
note where they came from in `core/materials/sources.md`.
