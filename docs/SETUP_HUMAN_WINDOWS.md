# Setup and Operation Guide - Windows

For running the pipeline on Windows. Written to be followed line by line; no
programming knowledge is assumed. Everything in a grey box is typed into
**PowerShell** (the blue window; press the Windows key, type `PowerShell`, press
Enter) and followed by Enter. The macOS guide is `SETUP_HUMAN.md`; the guide for
an AI agent is `SETUP_AGENT_WINDOWS.md`.

---

## Read this first: what has and has not been checked

This pipeline is developed on a Mac. Its Windows support is checked
automatically on GitHub, on two real Windows machines that run without a
screen (Windows Server 2022 and Windows Server 2025), every time the code
changes. Every step below is marked:

- **[CI]** the step, or the thing it relies on, is run by that automatic check,
  on both Windows versions. The command or the result shown is what the check
  saw.
- **[not checked]** nothing automatic runs it. It is standard Windows practice
  and should work, but nobody has proved it for this pipeline.

Windows has **not** yet been tried on a real desktop with a screen, a mouse and
a graphics card. So the clickable parts - the Gmsh window where you click
faces, the results viewer, ParaView - are **not verified**. The calculation
itself (STEP file in, mesh, solve, numbers out) **is** verified, from the
command line. The full list is in section 12. If you have a real Windows
desktop, `WINDOWS_DESKTOP_CHECKLIST.md` lists the checks that would close the
gap, with what to report back.

---

## What you are installing

| Component | What it does | How it arrives |
|---|---|---|
| **Python 3.12** | The pipeline is written in Python. | python.org installer |
| **Gmsh (Python package)** | Meshing. Imports the STEP file and divides it into elements. | `pip` |
| **pygccx** | Builds CalculiX input files from Python objects. | Downloaded wheel file - **not on PyPI** |
| **CalculiX 2.23 for Windows** | The solver. Takes the mesh and the loads, returns displacements and stresses. | A zip file from Guido Dhondt (the author of CalculiX) |
| **Gmsh program (optional)** | The window in which you click faces to tag them and look at meshes. | A zip file from gmsh.info |

Three things commonly catch people out:

- **CalculiX has no installer on Windows.** You download a zip, unpack it, and
  tell the pipeline where `ccx_static.exe` is (section 5).
- **`ccx_static.exe -v` prints its version and then reports an error code
  (201).** That is normal for this build; the pipeline does not use that
  command. **[CI]**
- **pygccx cannot be installed with `pip install pygccx`.** It is a file you
  download (section 4).

---

## 1. Python

Download the **Windows installer (64-bit)** for Python **3.12** from
<https://www.python.org/downloads/windows/>. On the first screen of the
installer tick **Add python.exe to PATH**, then choose Install Now. **[not
checked]** (The automatic check uses the python.org build 3.12.10, set up by
GitHub's own tool.)

Close PowerShell, open a new one, and check:

```
python --version
```

It must print `Python 3.12.` followed by a number. Version 3.13 or newer is
not tested.

---

## 2. Get the pipeline

Put the pipeline folder anywhere you like, for example `C:\fea_pipeline`.
A folder name with spaces, or with accented or other non-English letters, has
been tested and works. **[CI]** Then move into it:

```
cd C:\fea_pipeline
```

Every command below is typed from inside this folder.

---

## 3. The Python environment

A virtual environment is a private set of Python packages for this project;
deleting its folder undoes everything.

```
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r docs\requirements.txt
```

**[CI]** You never need to "activate" the environment. The `fea.bat` command
uses it directly, and this guide always names `.\.venv\Scripts\python.exe`
in full. (So the PowerShell "running scripts is disabled" message, which
concerns activation, does not matter here.)

---

## 4. pygccx

1. Open <https://github.com/calculix/pygccx/releases> and find release
   **v0.3.0**.
2. Under **Assets** download the file ending in `.whl`
   (`pygccx-0.3.0-py3-none-any.whl`).
3. Check that it is the right file. In PowerShell, replace the path with where
   your browser saved it:

```
Get-FileHash $HOME\Downloads\pygccx-0.3.0-py3-none-any.whl -Algorithm SHA256
```

The hash printed must be (letters in either case):

```
278a7006934cc7459950de319bcea09aca7c04059bd78a4272ab26101293c6eb
```

4. Install it:

```
.\.venv\Scripts\python.exe -m pip install $HOME\Downloads\pygccx-0.3.0-py3-none-any.whl
```

**[CI]** (the automatic check downloads this exact release, compares this hash,
and installs it the same way).

---

## 5. CalculiX

1. Download <https://www.dhondt.de/calculix_2.23_4win.zip>.
2. Check the file. The hash printed must be:

```
Get-FileHash $HOME\Downloads\calculix_2.23_4win.zip -Algorithm SHA256
87FC4E1721DF37370EC67D0A244BB14F9BF804B0A95DF49E2AE7369D30EC72E8
```

(The first line is the command; the second line is the hash it must print.) If
the hash differs, Dhondt has published a new file: it is probably fine, but it
has not been checked by this project.

3. Unpack it into a folder of your choice:

```
Expand-Archive $HOME\Downloads\calculix_2.23_4win.zip -DestinationPath C:\CalculiX
```

The solver is the file `C:\CalculiX\calculix_2.23_4win\ccx_static.exe`
(41861637 bytes). Use that one. The folder holds other programs
(`ccx_dynamic.exe`, `cgx_STATIC.exe`, `tetgen.exe`); the pipeline does not use
them. **[CI]**

4. Tell the pipeline where it is. For the current PowerShell window only:

```
$env:CCX_PATH = 'C:\CalculiX\calculix_2.23_4win\ccx_static.exe'
```

**[CI]** (If you use `cmd.exe` instead: `set CCX_PATH=C:\CalculiX\calculix_2.23_4win\ccx_static.exe`.)

To make it permanent, so every new window knows it:

```
setx CCX_PATH "C:\CalculiX\calculix_2.23_4win\ccx_static.exe"
```

then close the window and open a new one. **[not checked]**

An alternative to `CCX_PATH` is to put the folder `C:\CalculiX\calculix_2.23_4win`
on your PATH; the pipeline then finds `ccx_static.exe` by itself. **[CI]**
Do not do both with two different CalculiX builds: the pipeline refuses to
guess between two different builds and tells you to set `CCX_PATH`.

5. Check it starts:

```
& $env:CCX_PATH -v
```

It must print `This is Version 2.23` (and then reports error code 201, which is
normal). **[CI]**

---

## 6. The Gmsh program (optional, needed only for clicking)

Meshing needs only the Python package from section 3. The Gmsh **program** is
needed for **tagging** (clicking faces) and for the **mesh and geometry
viewers**.

1. Find your Gmsh version:

```
.\.venv\Scripts\python.exe -c "import gmsh; print(gmsh.__version__)"
```

2. Download `https://gmsh.info/bin/Windows/gmsh-VERSION-Windows64.zip`, with
   VERSION replaced by what step 1 printed (the automatic check used 4.15.2:
   <https://gmsh.info/bin/Windows/gmsh-4.15.2-Windows64.zip>), and unpack it,
   for example into `C:\Gmsh`. It contains a folder `gmsh-VERSION-Windows64`
   with `gmsh.exe` in it. There is no installer. **[CI]**

3. Tell the pipeline where it is, either with
   `$env:GMSH_APP = 'C:\Gmsh\gmsh-4.15.2-Windows64\gmsh.exe'` (and `setx GMSH_APP`
   to keep it), or by putting the folder `C:\Gmsh\gmsh-4.15.2-Windows64` on
   your PATH. **[CI]** Both ways were shown to find the program.

4. The window itself opening, showing your part, and answering your clicks has
   **not** been verified on a real desktop. **[not checked]**

---

## 7. Check everything is installed

```
.\.venv\Scripts\python.exe -c "import gmsh, pygccx, numpy, scipy; print('All packages OK')"
.\fea.bat list
```

**[CI]** The first line must print `All packages OK`. The second prints the
projects in the folder; a fresh copy shows `beam_cantilever` with its run
`my_first_run`. (In PowerShell a program in the current folder must be typed
`.\fea.bat`. In `cmd.exe` you can type `fea`.)

---

## 8. Running the commissioning case

The bundled example is a 400 x 20 x 20 mm stainless-steel (SS304) cantilever
with a 500 N load at the free end. It has a textbook closed-form answer, which
is the point: it shows the pipeline produces correct numbers, not merely
numbers. The part's STEP file and the run `my_first_run` are already in the
folder `projects\beam_cantilever`.

**8a. Build the mesh.** The simplest way is a single command **[CI]**:

```
.\.venv\Scripts\python.exe -c "from pathlib import Path; from tools import mesh_menu; mesh_menu.build_run_mesh(Path('projects/beam_cantilever'), 'my_first_run', 'tet', 5.0)"
```

It takes about a second. (The same step from the menu is `.\fea.bat`, pick
`beam_cantilever`, then `Mesh (Create/Edit)`. **[not checked]** on a real console
beyond the menu starting.)

**8b. Solve it:**

```
.\fea.bat run beam_cantilever my_first_run --no-vtu
```

**[CI]** About 5 seconds. `--no-vtu` skips writing a file for ParaView (that
step is not verified on Windows).

**8c. What you should see.** On both Windows test machines:

```
Nodes: 13165
Max magnitude      : 4.14064 mm
Peak away from constraints : 145.527 MPa
BALANCED - residual is 0.00% of the applied load.
```

The textbook value for the tip deflection is 4.14508 mm. Your number should be
within 0.5 % of it (anything between about 4.124 and 4.166 mm). The result is
legitimately a little below the textbook value; the model is fully clamped,
which the idealised beam is not. Two further things are normal:

- **The node count differs between computers.** Gmsh built 13155 nodes on a
  Mac, 13165 on Windows and 13213 on Linux for this same case, and the answers
  agree to about 0.1 %. Do not worry about a different count.
- The raw "Max von Mises" is larger than "Peak away from constraints" and sits
  at the clamped face. The clamp is a numerical artefact there; quote the
  "away from constraints" figure.

**8d. A second check, with the Mac's own mesh.** The folder `fixtures\mac_reference`
holds the mesh the Mac used (a hex mesh, 4 mm). Solving it on Windows gave the
Mac's numbers (4.14149 mm, clean peak 146.173 MPa) to the six digits the solver
prints. **[CI]** You do not need to repeat this.

**8e. Where the outputs land:**

```
projects\beam_cantilever\runs\my_first_run\
    mesh.msh                              the mesh
    mesh_state.json                       how it was built
    run_config.py                         what you asked for
    results\
        beam_cantilever_my_first_run.inp          the CalculiX input file
        beam_cantilever_my_first_run.frd          raw solver output
        beam_cantilever_my_first_run_solver.log   everything the solver printed
        parsed_results.npz                displacements and stresses
        summary.txt                       maxima and where they occur
        equilibrium.txt                   the load-balance check
```

Nothing is overwritten between runs of different names.

---

## 9. Everyday use

`USING.md` explains the workflow. Its commands with `mkdir -p`, `cp` and `open`
are for macOS; on Windows use:

```
.\fea.bat new my_part
explorer projects\my_part\geometry
```

The first creates the project folders. The second opens the geometry folder in
Explorer; put exactly one STEP file there. (After `fea new` the pipeline prints
the same `explorer projects\my_part\geometry` line as a hint; the function that
chooses it is checked by the automatic test **[CI]**, but `fea new` itself, and
the hint as printed in a real console, are **[not checked]**.)

Then: tagging faces (`.\fea.bat tag my_part`, needs section 6 and a desktop),
setting up a run (`.\fea.bat setup my_part`), building the mesh, running
(`.\fea.bat run my_part run_01`). The interactive menu `.\fea.bat` offers all
of these. The clicking steps and the viewers are **[not checked]**.

Project and run names may use letters, digits, `_` and `-`; the pipeline
refuses names Windows cannot create (for example `con`, `aux`, `nul`, `com1`)
and says why. **[CI]**

Letting an AI program work the pipeline (MCP): follow that part of section 5 of `SETUP_HUMAN.md`, with `.\fea.bat mcp --print-config` as the command; the block then names `fea.bat`. Untested on Windows. **[not checked]**

---

## 10. When something goes wrong

Every failure prints a block headed `PIPELINE ERROR` that says what could not be
established. The pipeline stops rather than guess, because a wrongly set-up
analysis returns a confident wrong number.

| You see | Cause | Fix |
|---|---|---|
| `No CalculiX executable was found on PATH` | `CCX_PATH` is not set in this window, or the folder is not on PATH. | Repeat section 5, step 4, in the same window. The message prints the exact command for PowerShell and for cmd.exe. |
| `More than one different CalculiX executable was found on PATH` | Two different builds are on PATH. | Set `CCX_PATH` to the one you want. |
| `CalculiX executable '...' was not found. This path was given explicitly` | `CCX_PATH` points at a file that does not exist. | Correct the path; there is no fallback by design. |
| `GMSH_APP is set to ..., but no file exists there.` | `GMSH_APP` points at a missing file. | Correct it, or remove it and use PATH. |
| `No virtual environment at ...` (printed by `fea.bat`) | The `.venv` folder is missing. | Repeat section 3. (The message says `requirements.txt`; the file is `docs\requirements.txt`.) |
| `Could not delete '...'. N item(s) were blocked` | A Gmsh or ParaView window still shows files from that folder. | Close it and repeat the delete. |
| `Fingerprint 'X' matched no face` | The geometry changed. | Re-tag the part. Do not widen the tolerances. |
| `CalculiX exited with status N` | The solver failed. | Open `results\*_solver.log`; the first `*ERROR` line says why. |
| `CalculiX was stopped before it finished (exit status 1)` | The solver was ended from outside: Task Manager, antivirus software, or the machine ran out of memory. CalculiX reports its own errors with status 201. | Run again; if it repeats, use a larger element size or check the antivirus settings. **[CI]** (the automatic test ends a real solve with `taskkill /F` and sees status 1.) |
| A result more than 0.5 % from the textbook value for the example | Something is set up wrongly. | Stop and check the tagged faces and the load direction. |

If a run fails, `results\*_solver.log` and the terminal text are what to send
when asking for help.

---

## 11. Uninstalling

Delete the pipeline folder (it contains `.venv`), `C:\CalculiX` and `C:\Gmsh`.
If you used `setx`, remove `CCX_PATH` and `GMSH_APP` in Settings, System, About,
Advanced system settings, Environment Variables. Nothing else was changed.

---

## 12. What has NOT been verified on Windows

- Any **window**: the Gmsh window for tagging and viewing, the results viewer
  (PyVista), ParaView, the file dialog for choosing a STEP file, whether a
  window opens in front of the terminal or behind it.
- A **real Windows 10 or 11 machine**; the checks run on Windows Server.
- **PowerShell 7**, **Windows Terminal**, and typing at the interactive menu in
  a real console (the menu has been shown to start and to end cleanly).
- Whether `ccx_static.exe` needs `glut64.dll` or another file beside it (the
  unpacked folder was always complete), and installing CalculiX in a folder
  whose name contains a space.
- A CalculiX build other than Dhondt's 2.23.
- Paths longer than about 200 characters; the effect of antivirus software on a
  long study; what the pipeline prints if the operating system kills the solver
  (for example when memory runs out).
- **Graphics.** The results window (PyVista) and the picture saved for the report
  need working OpenGL graphics drivers. On a Windows Server without a graphics
  card the picture step **crashes the viewer process** (`osmesa.dll not found`;
  seen on both test machines). A normal desktop with the manufacturer's driver
  should be fine but has not been tried. The `.vtu` file itself is converted and
  read correctly on both test machines **[CI]**; opening it in ParaView is not
  checked.
- The convergence study on Windows.

Everything else in this guide has been run on Windows. The result files of each
run are kept in `CI_EVIDENCE` in the project documentation.
