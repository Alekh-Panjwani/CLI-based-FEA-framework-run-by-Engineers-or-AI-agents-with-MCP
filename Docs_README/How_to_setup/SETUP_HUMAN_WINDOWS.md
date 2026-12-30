# Install on Windows

On a Mac, use [SETUP_HUMAN.md](SETUP_HUMAN.md) instead.

You need Windows 10 or 11 (64-bit), at least 8 GB of memory and an internet
connection. You do not need to know programming: copy each grey box into
**PowerShell** and press Enter. To open PowerShell, press the Windows key, type
`PowerShell` and press Enter.

> **Not fully tested on Windows.** Meshing and solving passed automatic tests on
> Windows Server in October 2026, on an earlier version. The windows you click
> in (Gmsh, the results viewer, ParaView) have not been tried on a real Windows
> desktop. If something here does not work, please report it.

## 1. Install Python 3.12

Download the 64-bit installer for Python **3.12** from
<https://www.python.org/downloads/windows/>. On its first screen, tick **Add
python.exe to PATH**, then press **Install Now**.

Open a new PowerShell window and check:

```
python --version
```

It should say `Python 3.12` followed by another number. Newer versions, such as
3.13, have not been tested.

## 2. Install the solver

CalculiX has no installer on Windows. You download a zip file and tell Windows
where you put it.

1. Download <https://www.dhondt.de/calculix_2.23_4win.zip>.
2. Unpack it to `C:\CalculiX`:

```
Expand-Archive $HOME\Downloads\calculix_2.23_4win.zip -DestinationPath C:\CalculiX
```

3. Save its location:

```
setx CCX_PATH "C:\CalculiX\calculix_2.23_4win\ccx_static.exe"
```

## 3. Install Gmsh

Gmsh is the window where you click on faces. It has no installer either.

1. Download <https://gmsh.info/bin/Windows/gmsh-4.15.2-Windows64.zip>.
2. Unpack it to `C:\Gmsh`:

```
Expand-Archive $HOME\Downloads\gmsh-4.15.2-Windows64.zip -DestinationPath C:\Gmsh
```

3. Save its location:

```
setx GMSH_APP "C:\Gmsh\gmsh-4.15.2-Windows64\gmsh.exe"
```

**Now close PowerShell and open a new window.** The locations you saved only
work in new windows.

[ParaView](https://www.paraview.org/download/) is optional. Install it if you
want to explore results in more detail.

## 4. Download the pipeline

1. On the GitHub page, press **Code**, then **Download ZIP**, and unzip it.
2. Make a folder called `C:\FEA`.
3. Move the unzipped folder into it and rename it `fea_pipeline`. When you open
   `C:\FEA\fea_pipeline`, you should see `fea.bat` straight away.

Your projects will later appear beside it, in `C:\FEA\fea_workspace`.

Go into the folder. Every command from here on is typed from inside it:

```
cd C:\FEA\fea_pipeline
```

## 5. Install the Python packages

Run these one at a time:

```
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r Docs_README\How_to_setup\requirements.txt
.\.venv\Scripts\python.exe -m pip install https://github.com/calculix/pygccx/releases/download/v0.3.0/pygccx-0.3.0-py3-none-any.whl
```

Everything goes into a folder called `.venv` inside the pipeline, so it does not
affect other software on your computer.

## 6. Check the installation

```
& $env:CCX_PATH -v
.\.venv\Scripts\python.exe -c "import gmsh, pygccx, pyvista; print('All packages OK')"
.\fea.bat list
```

You should see `This is Version 2.23`, then `All packages OK`, then a list of
projects, which is empty for now. CalculiX may also report error code 201 after
its version. That is normal.

## 7. Run a test analysis

This test is a steel bar, 400 x 20 x 20 mm, clamped at one end with 500 N
pushing down on the other. The textbook answer is 4.145 mm of bending, so you
can tell whether your installation gives correct numbers.

Create the part and a project for it:

```
.\.venv\Scripts\python.exe -m fixtures.make_test_beam --output test_beam.step
.\fea.bat new beam_test --step test_beam.step
.\fea.bat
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
   - Close the Gmsh window and go back to PowerShell.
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
create and change your projects, so only connect one you trust. This is
untested on Windows.

1. Print the settings with `.\fea.bat mcp --print-config`.
2. Copy everything from the first `{` to the last `}` into the AI program's
   settings. Its own help pages say where those are.
3. Restart the AI program and ask which `fea` tools it can see.

## If something goes wrong

| What you see | What to do |
|---|---|
| `python` is not recognised, or the Microsoft Store opens | Run the Python installer again and tick **Add python.exe to PATH** |
| `No CalculiX executable was found on PATH` | Repeat the `setx CCX_PATH` line in step 2, then open a new PowerShell window |
| CalculiX or Gmsh is reported as missing from the place you set | The path does not match where you unpacked it. Find `ccx_static.exe` or `gmsh.exe` in Explorer and repeat the `setx` line with that path |
| `No virtual environment at ...` | Repeat step 5 from inside the `fea_pipeline` folder |
| `No module named ...` | Run the two `pip install` lines in step 5 again |
| `running scripts is disabled` | You tried to activate `.venv`. You do not need to; use the commands as written here |
| `Could not delete ...` | Close any Gmsh or ParaView window showing that project, then try again |
| The results window crashes | Update your graphics driver |
| The test gives a different answer | Check the material is `ss304`, the force is `-500` along y, and the two ends are named correctly |

## Uninstall

Delete `C:\FEA\fea_pipeline`, `C:\CalculiX` and `C:\Gmsh`. Your projects are in
`C:\FEA\fea_workspace`; delete that as well only if you no longer want them. To
remove the saved locations, search for **environment variables** in the Start
menu and delete `CCX_PATH` and `GMSH_APP`.
