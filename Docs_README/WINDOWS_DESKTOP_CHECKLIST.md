# Windows Desktop Checklist

For a person at a **real Windows 10 or 11 desktop** (a screen, a mouse, a
graphics card). The automatic checks run on Windows Server without a screen, so
they cannot see windows. This list is what would close that gap. Each item says
what to do, what should happen, and what to report. Nothing here changes any
file in the pipeline; a few items create and delete a test project.

Do the installation first, from `SETUP_HUMAN_WINDOWS.md` (including step 3,
the Gmsh program). Work in a normal PowerShell window in the pipeline folder,
with `CCX_PATH` set. If something does not behave as written, that is the
useful result: write down exactly what you saw.

How to report: copy the item numbers and for each write PASS, FAIL or SKIPPED
and one sentence of what you saw. For a FAIL copy the red text from the
terminal. Also report your Windows version (Settings, System, About) and the
graphics card.

Register entry (W-xxx) in brackets: the open question this item answers.

---

## A. Windows and the Gmsh program

**D1. A window opens on the part [W-005, W-006, W-021].**
Run `.\fea.bat view beam_cantilever --geometry`. Expected: the Gmsh window
opens and shows the beam with face numbers. Report: did it open; was it in
front of the terminal or hidden behind it; did the terminal stay usable.

**D2. A folder with a space [W-006].**
Copy the whole pipeline folder to `C:\Test Folder\fea copy` and repeat D1 from
there. Expected: the same. Report PASS or FAIL.

**D3. Tagging round trip [W-006, W-007].**
Run `.\fea.bat new desk_test`, put the file
`projects\beam_cantilever\geometry\beam_400x20x20.step` into
`projects\desk_test\geometry`, then `.\fea.bat tag desk_test`. In the Gmsh window
follow `HOW_TO_USE.md`, "Set up a run": tag one face `FIXED_END` and the opposite face
`LOAD_FACE`, close the window. Expected: the terminal prints a TAGGED table
with both names and coordinates. Then `.\fea.bat view desk_test --tags`.
Report: did the table appear; did the picture show the two faces coloured.

**D4. The STEP file dialog [W-002].**
Run `.\fea.bat`, choose `Create a new project`, give a name. If a file dialog
asks for a STEP file, pick the beam file. Expected: the dialog opens, accepts
the file, Cancel also works, and the file is copied into `geometry`. Report what
happened (or that no dialog appeared).

**D5. Deleting while a window holds the folder [W-011].**
Open a run's mesh with `.\fea.bat view beam_cantilever my_first_run --mesh` and
leave the Gmsh window open. In another PowerShell choose `Delete a run` for a
**test copy** (make one with `Set up a new run`, do not delete `my_first_run`).
Expected: a warning appears before the confirmation, and the delete stops naming
the blocked file. Close the Gmsh window and repeat: the run is deleted. Report
both outcomes.

---

## B. Results and viewers

**D6. The results viewer [W-022, W-021].** (On a cloud Windows Server without a graphics card this step crashed with `osmesa.dll not found`; a desktop with a graphics driver should not.)
Run the commissioning case (`SETUP_HUMAN_WINDOWS.md`, step 7), then
`.\fea.bat view beam_cantilever my_first_run --results`. Expected: a window with
the deformed beam and stress colours opens, can be rotated, saves a PNG and
closes. Report: did it open; was it in front; any graphics error text.

**D7. ParaView export [W-023].**
Run `.\fea.bat run beam_cantilever my_first_run` (without `--no-vtu`), then
`.\fea.bat view beam_cantilever my_first_run --paraview` with ParaView installed.
Expected: a `.vtu` file appears under `results` and ParaView opens it. Report
PASS or FAIL and the file size.

**D8. The progress line [W-015].**
Run D6's solve in plain `cmd.exe` and in Windows Terminal. Expected: one line
that updates in place, cleared at the end, not a column of repeated lines.
Report which of the two behaves which way.

---

## C. Console behaviour

**D9. The interactive menu [W-001, W-013].**
Type `.\fea.bat` and walk through: list projects, create a project named
`con` (must be refused with a reason), `Con1`, a 41-character name, a name with
a space, and a capital-letter twin of an existing project. Expected: each
refusal shows its reason; each accepted name creates a folder. Report any
crash or unclear message.

**D10. Other consoles [W-001].**
Repeat `.\fea.bat list` and `.\fea.bat run beam_cantilever my_first_run --no-vtu`
in PowerShell 7 (if installed), Windows Terminal and `cmd.exe` (as `fea`).
Report PASS or FAIL for each.

---

## D. The solver

**D11. Does the solver need its neighbours [W-008].**
Make an empty folder `C:\Lone`. Copy **only** `ccx_static.exe` into it. In that
folder run `.\ccx_static.exe -v`. Expected: `This is Version 2.23` (then an
error code 201). Report whether it starts, or what error Windows shows (a
missing-DLL message names the file).

**D12. CalculiX in a folder with a space [W-008].**
Unpack the CalculiX zip into `C:\Program Files\CalculiX` (needs administrator
rights) or `C:\My Tools\CalculiX`, set `CCX_PATH` to the `ccx_static.exe` in
it and repeat the commissioning run. Report PASS or FAIL.

**D13. The solver is killed [W-009].**
Start `.\fea.bat converge beam_cantilever my_first_run --sizes 5,4,3,2.5`. While
it solves, open Task Manager, find `ccx_static.exe` and choose End task.
Expected: the pipeline stops with a clear message. Report the exact message and
exit text.

---

## E. Environment

**D14. A long path [W-028].**
Copy the pipeline folder into a path of about 220 characters (nested folders)
and run the commissioning case. Windows may need long paths enabled. Report
PASS, or the error text.

**D15. Antivirus [W-024].**
On a default Windows machine with real-time protection on, run
`.\fea.bat converge beam_cantilever my_first_run --sizes 5,4,3,2.5` to the end.
Expected: no "permission denied" or "file in use" errors. Report PASS or the
error text.

**D16. Reserved names on a client edition [W-014].**
Check in Explorer that a folder cannot be created with the name `con`, and
note whether `com0` and `lpt0` can be. Report what you saw.

---

## F. The whole guide

**D17. A clean machine [W-020].**
On a machine (or user account) that has never had the pipeline, follow only
`SETUP_HUMAN_WINDOWS.md`, line by line, without outside help, until the
commissioning run finishes. Report: where you got stuck, every step whose
wording was unclear, and the final numbers. This is the test of the guide
itself.
