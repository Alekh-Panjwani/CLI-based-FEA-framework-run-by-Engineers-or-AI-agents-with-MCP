# Install on macOS

On Windows, use [SETUP_HUMAN_WINDOWS.md](SETUP_HUMAN_WINDOWS.md) instead.

You need a Mac with at least 8 GB of memory and an internet connection. You do
not need to know programming: copy each grey box into the Terminal app and press
Enter. Most of the waiting is in steps 1 and 2.

## 1. Install Homebrew

Homebrew installs other programs for you. Check whether you already have it:

```
brew --version
```

If you see a version number, go to step 2. If you see `command not found`, run:

```
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

When it finishes, it prints a few lines under **Next steps**. Copy and run those
lines too, otherwise Terminal will not find anything you install.

## 2. Install the solver, Python and Gmsh

```
brew install costerwi/calculix/calculix-ccx
brew install python@3.12
```

The first line builds the CalculiX solver on your Mac. It can look stuck for
several minutes, which is normal.

Next, download Gmsh for macOS from <https://gmsh.info/#Download> and drag
**Gmsh** into your **Applications** folder. This is the window where you click
on faces.

[ParaView](https://www.paraview.org/download/) is optional. Install it if you
want to explore results in more detail.

## 3. Download the pipeline

1. On the GitHub page, press **Code**, then **Download ZIP**, and unzip it.
2. Make a folder called `FEA` in your Documents.
3. Move the unzipped folder into `FEA` and rename it `fea_pipeline`.

Your projects will later appear beside it, in `FEA/fea_workspace`.

Go into the folder. Every command from here on is typed from inside it:

```
cd ~/Documents/FEA/fea_pipeline
```

## 4. Install the Python packages

Run these one at a time:

```
python3.12 -m venv .venv
.venv/bin/pip install -r Docs_README/How_to_setup/requirements.txt
.venv/bin/pip install https://github.com/calculix/pygccx/releases/download/v0.3.0/pygccx-0.3.0-py3-none-any.whl
```

Everything goes into a hidden folder called `.venv` inside the pipeline, so it
does not affect other software on your Mac.

## 5. Check the installation

```
ccx -v
.venv/bin/python -c "import gmsh, pygccx, pyvista; print('All packages OK')"
./fea list
```

You should see a CalculiX version, then `All packages OK`, then a list of
projects, which is empty for now.

## 6. Run a test analysis

This test is a steel bar, 400 × 20 × 20 mm, clamped at one end with 500 N
pushing down on the other. The textbook answer is 4.145 mm of bending, so you
can tell whether your installation gives correct numbers.

Create the part and a project for it:

```
.venv/bin/python -m fixtures.make_test_beam --output test_beam.step
./fea new beam_test --step test_beam.step
./fea
```

The last line opens the menu. Type the number of an entry and press Enter.

1. Choose **beam_test**, then **Set up a new run**. Press Enter to accept the
   name `run_01`, and again to accept **static**.
2. Gmsh opens. Name the two ends of the bar:
   - In the tree on the left, open **Geometry > Physical groups > Add > Surface**.
   - Click the small end face at x = 0. Type `FIXED_END` in the **Name** box and
     press `e`.
   - Turn the bar around and click the other end. Name it `LOAD_FACE` and press
     `e`.
   - Close the Gmsh window and go back to Terminal.
3. Answer the questions:

   | Question | Answer |
   |---|---|
   | What is FIXED_END for? | Fully fixed |
   | What is LOAD_FACE for? | Carries a force |
   | Direction | y |
   | Total force | `-500` |
   | Which material? | **ss304** (not the default) |
   | Everything else | Press Enter |

4. Choose **Mesh**, then **Build the mesh**, then **Tet**. Enter `5` as the
   element size. The mesh opens in a window; close it when you have looked.
5. Choose **Run an analysis** and press Enter at the question about terminal
   output. It takes a few seconds.

Look for these two lines:

```
Max magnitude      : 4.14064 mm
BALANCED - residual is 0.00% of the applied load.
```

A value between 4.12 and 4.17 mm means everything works. You can now delete
`test_beam.step`, and carry on with [How to use](../HOW_TO_USE.md).

## Optional: connect an AI program

An AI program that supports MCP can run analyses for you. It will be able to
create and change your projects, so only connect one you trust. This has been
tested with our own test program, but not yet with a real AI program.

1. Print the settings with `./fea mcp --print-config`. In the menu, the same
   thing is under `OTHERS`, `Connect an AI program (MCP)`.
2. Copy everything from the first `{` to the last `}` into the AI program's MCP
   settings. Its own help pages say where those are.
3. Restart the AI program and ask which `fea` tools it can see.

## If something goes wrong

| What you see | What to do |
|---|---|
| `command not found: brew` | Run the **Next steps** lines from step 1, then open a new Terminal window |
| `command not found: ccx` | Open a new Terminal window. If it still fails, repeat step 2 |
| `No virtual environment at ...` | Repeat step 4 from inside the `fea_pipeline` folder |
| `No module named ...` | Run the two `pip install` lines in step 4 again |
| The Gmsh window does not open | Check that Gmsh is in Applications and opens when you double-click it |
| The test gives a different answer | Check the material is `ss304`, the force is `-500` along y, and the two ends are named correctly |

## Uninstall

Delete the `fea_pipeline` folder. Your projects are in `fea_workspace`; delete
that as well only if you no longer want them. To remove the solver, run
`brew uninstall calculix-ccx`.
