"""
Single entry point for the pipeline.

Running `fea` with no arguments opens an interactive menu: choose a project,
choose what to do, and it runs. Nothing needs to be memorised, and the virtual
environment is handled by the `fea` wrapper script rather than being something
to remember to activate.

Direct commands remain available for anyone who prefers them, and are what the
menu prints as it goes, so the two are always learnable from each other:

    fea list
    fea run <project> [run]
    fea view <project> [run]
    fea tag <project>
    fea check <project> [run]

Project and run names may be given bare - `beam_cantilever` rather than
`projects/beam_cantilever` - since projects always live in the same place.
"""

import shutil
import subprocess
import sys
from pathlib import Path

# WINDOWS-UNTESTED [W-033]: importing readline here is assumed to fix backspace
# across a wrapped line in every interactive prompt (ask_text, choose,
# choose_with_default) by giving input() GNU readline's own line editing - the
# standard, well-known Python behaviour of "importing readline anywhere makes
# every later input() call in the process use it automatically" - confirmed only
# by reading CPython's own documented behaviour, not by comparing a terminal
# session with and without this import side by side on a real Windows console
# (there is none here) | RISK: LOW | VERIFY: on a real Windows console, type a
# line long enough to wrap and confirm backspace behaves the same with this
# import present as pyreadline3-free Windows always has (readline is simply
# absent there, so behaviour is unchanged by design - the guard exists so the
# import never raises, not to add editing on Windows)
try:
    import readline  # noqa: F401  (line editing on macOS/Linux)
except ImportError:
    pass  # Windows has no readline; behaviour unchanged there

from core.fs_safety import open_files_warning, remove_file, remove_tree
from core.logging_setup import PipelineError
from core.names import ask_valid_name, check_directory_name, check_project_name_input

PROJECT_ROOT = Path(__file__).parent.resolve()
PROJECTS_DIR = PROJECT_ROOT / "projects"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# --------------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------------- #

def list_projects() -> list[str]:
    """Every directory under projects/ that has a project_config.py."""
    if not PROJECTS_DIR.is_dir():
        return []
    return sorted(
        p.name for p in PROJECTS_DIR.iterdir()
        if p.is_dir() and (p / "project_config.py").is_file()
    )


def list_runs(project: str) -> list[str]:
    """Every run directory of a project that has a run_config.py."""
    runs_dir = PROJECTS_DIR / project / "runs"
    if not runs_dir.is_dir():
        return []
    return sorted(
        r.name for r in runs_dir.iterdir()
        if r.is_dir() and (r / "run_config.py").is_file()
    )


def has_results(project: str, run: str) -> bool:
    results = PROJECTS_DIR / project / "runs" / run / "results"
    return results.is_dir() and any(results.glob("*.frd"))


def has_mesh(project: str, run: str) -> bool:
    return (PROJECTS_DIR / project / "runs" / run / "mesh.msh").is_file()


def has_built_mesh(project: str, run: str) -> bool:
    """
    Whether a run has a mesh BUILT via the "Mesh (Create/Edit)" menu, per
    meshing.mesh_run_state's own persistent per-run state - the authoritative
    source of truth this restructure introduced, distinct from has_mesh()'s
    simple file-presence check (still used for "View the mesh", which only
    cares whether a mesh file exists to look at, not whether the new
    tracked-state model considers it built).
    """
    from meshing import mesh_run_state
    run_dir = PROJECTS_DIR / project / "runs" / run
    return mesh_run_state.load_state(run_dir) is not None


def has_geometry(project: str) -> bool:
    geometry = PROJECTS_DIR / project / "geometry"
    return geometry.is_dir() and any(
        p.suffix.lower() in (".step", ".stp") for p in geometry.glob("*")
    )


def has_manifest(project: str) -> bool:
    return (PROJECTS_DIR / project / "tagging" / "tag_manifest.json").is_file()


def resolve_project(name: str) -> str:
    """Accept a bare name, a path, a unique prefix, or a unique substring."""
    projects = list_projects()
    candidate = Path(name).name.rstrip("/")
    if candidate in projects:
        return candidate
    matches = [p for p in projects if p.startswith(candidate)]
    if not matches:
        # Fall back to a substring match, so "le10" finds "nafems_le10".
        matches = [p for p in projects if candidate in p]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise SystemExit(
            f"No project named '{name}'.\nAvailable: {', '.join(projects) or 'none'}"
        )
    raise SystemExit(f"'{name}' matches several projects: {', '.join(matches)}")


# --------------------------------------------------------------------------- #
# Command execution
# --------------------------------------------------------------------------- #

def execute(script: str, arguments: list[str]) -> int:
    """Run one of the pipeline scripts, echoing the equivalent command first."""
    command = [sys.executable, str(PROJECT_ROOT / script), *arguments]
    printable = " ".join(["python", script, *arguments])
    print(f"\n  $ {printable}\n")
    return subprocess.run(command, cwd=str(PROJECT_ROOT)).returncode


def execute_module(module: str, arguments: list[str]) -> int:
    command = [sys.executable, "-m", module, *arguments]
    printable = " ".join(["python", "-m", module, *arguments])
    print(f"\n  $ {printable}\n")
    return subprocess.run(command, cwd=str(PROJECT_ROOT)).returncode


# --------------------------------------------------------------------------- #
# Interactive menu
# --------------------------------------------------------------------------- #

def choose(prompt: str, options: list[tuple[str, str]]) -> str | None:
    """
    Present a numbered menu and return the chosen key.

    Args:
        prompt: Heading shown above the options.
        options: List of (key, label) pairs.

    Returns:
        The chosen key, or None if the user went back or quit.
    """
    print()
    print(prompt)
    print("-" * max(len(prompt), 40))
    for index, (_, label) in enumerate(options, start=1):
        print(f"  {index:>2}. {label}")
    print("   b. back      q. quit")
    print()

    while True:
        try:
            answer = input("  > ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            raise SystemExit(0)

        if answer in ("q", "quit", "exit"):
            raise SystemExit(0)
        if answer in ("b", "back", ""):
            return None
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1][0]
        print(f"  Enter 1 to {len(options)}, or b to go back, or q to quit.")


def choose_with_default(prompt: str, options: list[tuple[str, str]], default_index: int = 1) -> str:
    """
    Present a numbered menu where bare Enter accepts a shown default,
    rather than choose()'s own "blank means go back" convention.

    choose()'s blank-means-back behaviour is right for this project's
    top-level project/action menus, where stepping back out of a submenu
    is a sensible thing for Enter to do. It is the wrong tool inside a
    linear multi-step wizard (hex mesh setup): a blank answer partway
    through such a flow silently discarded every prior answer and
    aborted back to the mesh menu with nothing built - a real usability
    regression against this project's own established convention
    elsewhere (tagging/setup_run.py's ask_choice(), which shows a
    bracketed "[default]" and treats bare Enter as accepting it, never
    as aborting). This is that same convention, reused here rather than
    reimplemented differently.

    Args:
        prompt: Heading shown above the options.
        options: List of (key, label) pairs.
        default_index: 1-based index of the option Enter accepts.

    Returns:
        The chosen key. Never None - there is no "back" here; an
        invalid answer re-prompts the same question instead.
    """
    print()
    print(prompt)
    print("-" * max(len(prompt), 40))
    for index, (_, label) in enumerate(options, start=1):
        marker = " (default)" if index == default_index else ""
        print(f"  {index:>2}. {label}{marker}")
    print()

    while True:
        try:
            answer = input(f"  > [{default_index}] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            raise SystemExit(0)

        if not answer:
            return options[default_index - 1][0]
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1][0]
        print(f"  Enter 1 to {len(options)}, or press Enter for the default.")


def choose_run_from(project: str, runs: list[str]) -> str | None:
    """Pick one run from an already-filtered list, labelled with its mesh/
    solved state. Shared by choose_run() (no filtering) and the run-analysis
    path (pre-filtered to only runs with a built mesh)."""
    if not runs:
        print(f"\n  {project} has no runs. Create one under "
              f"projects/{project}/runs/<n>/run_config.py\n")
        return None
    if len(runs) == 1:
        return runs[0]

    labels = []
    for run in runs:
        marks = []
        if has_mesh(project, run):
            marks.append("meshed")
        if has_results(project, run):
            marks.append("solved")
        labels.append((run, f"{run}" + (f"   ({', '.join(marks)})" if marks else "")))
    return choose(f"Which run of {project}?", labels)


def choose_run(project: str, require_results: bool = False) -> str | None:
    runs = list_runs(project)
    if require_results:
        runs = [r for r in runs if has_results(project, r)]
        if not runs:
            print(f"\n  No run of {project} has results yet. Run an analysis first.\n")
            return None
    return choose_run_from(project, runs)


def project_menu(project: str) -> None:
    while True:
        actions: list[tuple[str, str]] = []
        if has_geometry(project):
            actions.append(("geometry", "View geometry, with face numbers labelled"))
            actions.append(("tag", "Tag faces and edges  -  click them in Gmsh"))
            actions.append(("taglist", "Tag from a coordinate table instead"))
        if has_manifest(project):
            actions.append(("tags", "Check tagged faces - confirm the BCs are right"))
            actions.append(("untag", "Remove a tag"))
        if has_manifest(project):
            actions.append(("setup", "Set up a new run  -  answer a few questions"))
        if list_runs(project):
            actions.append(("edit_run", "Edit an existing run's values"))
            actions.append(("copy_run", "Copy a run  -  reuse an existing run's settings"))
            actions.append(("mesh_state", "Mesh (Create/Edit)"))
        if any(has_built_mesh(project, r) for r in list_runs(project)):
            # Hidden entirely (no error state) unless at least one run has a
            # mesh built via "Mesh (Create/Edit)" - per Alekh's own explicit
            # decision. Solving no longer meshes implicitly (see run.py).
            actions.append(("run", "Run an analysis"))
        if any(has_mesh(project, r) for r in list_runs(project)):
            actions.append(("mesh", "View the mesh"))
        if any(has_results(project, r) for r in list_runs(project)):
            actions.append(("results", "View results"))
            actions.append(("report", "Generate report"))
            actions.append(("paraview", "Open results in ParaView"))
            actions.append(("converge", "Check mesh convergence  -  is the mesh fine enough?"))
            actions.append(("check", "Check solver determinism"))
        if list_runs(project):
            actions.append(("delete_run", "Delete a run"))
        actions.append(("delete_project", "Delete this project"))

        action = choose(f"{project}  -  what would you like to do?", actions)
        if action is None:
            return

        if action == "geometry":
            execute("view.py", [f"projects/{project}", "--geometry"])
        elif action == "tags":
            execute("view.py", [f"projects/{project}", "--tags"])
        elif action == "tag":
            execute_module("tagging.interactive", [f"projects/{project}"])
        elif action == "untag":
            untag_menu(project)
        elif action == "taglist":
            print("\n  Listing every face and edge. Note the numbers you want, then")
            print("  record them all in one command - see the example printed at the end.\n")
            execute_module("tagging.pick", [f"projects/{project}"])
        elif action == "setup":
            execute_module("tagging.setup_run", [f"projects/{project}"])
        elif action == "edit_run":
            run = choose_run(project)
            if run:
                execute_module("tagging.setup_run", [f"projects/{project}", run, "--edit"])
        elif action == "copy_run":
            copy_run_menu(project)
        elif action == "mesh_state":
            # Reuses meshing.mesh_run_state's persistent per-run state
            # model and tools.mesh_menu's build/edit logic, unchanged
            # from Part 1 - this is a menu-placement fix only. Already
            # inside this project's own menu, so no project re-selection
            # is needed, unlike the old top-level placement.
            mesh_menu_project(project)
        elif action == "run":
            # Only runs with a built mesh are offered - this menu item is
            # itself hidden unless at least one exists (see the action list
            # above), and here the individual-run choice is restricted the
            # same way, so an unmeshed run can never be selected to solve.
            meshed_runs = [r for r in list_runs(project) if has_built_mesh(project, r)]
            stale_runs = set()
            unreadable_runs = {}
            if len(meshed_runs) > 1:
                from meshing import mesh_state as mesh_state_module

                for r in meshed_runs:
                    try:
                        ok, _reason = mesh_state_module.check_mesh_current(PROJECTS_DIR / project, r)
                    except PipelineError as exc:
                        # The check could not be made at all (for example an
                        # unreadable project_config.py): not the same thing
                        # as a stale mesh, and never shown as current.
                        unreadable_runs[r] = str(exc)
                        continue
                    if not ok:
                        stale_runs.add(r)
                for message in dict.fromkeys(unreadable_runs.values()):
                    print(f"\n{message}\n")
            if stale_runs or unreadable_runs:
                labels = [
                    (r, f"{r}" + (
                        "   (CANNOT CHECK - see the message above)" if r in unreadable_runs
                        else "   (OUT OF DATE)" if r in stale_runs else ""
                    ))
                    for r in meshed_runs
                ]
                run = choose(f"Which run of {project}?", labels) if len(labels) > 1 else labels[0][0]
            else:
                run = choose_run_from(project, meshed_runs)
            if run:
                verbosity = choose(
                    "Terminal output?",
                    [("clean", "Clean (default) - full detail still goes to the run's log file"),
                     ("verbose", "Verbose - print everything to the terminal too")],
                )
                arguments = [f"projects/{project}", run]
                if verbosity == "verbose":
                    arguments.append("--verbose")
                execute("run.py", arguments)
        elif action == "mesh":
            run = choose_run(project)
            if run:
                view_run_mesh(project, run)
        elif action == "results":
            run = choose_run(project, require_results=True)
            if run:
                view_results_menu(project, run)
        elif action == "report":
            run = choose_run(project, require_results=True)
            if run:
                generate_report_menu(project, run)
        elif action == "paraview":
            run = choose_run(project, require_results=True)
            if run:
                execute("view.py", [f"projects/{project}", run, "--paraview"])
        elif action == "converge":
            run = choose_run(project, require_results=True)
            if run:
                convergence_menu(project, run)
        elif action == "check":
            run = choose_run(project, require_results=True)
            if run:
                execute_module("tools.check_solver_determinism",
                               [f"projects/{project}", run, "--sweep"])
        elif action == "delete_run":
            delete_run_menu(project)
        elif action == "delete_project":
            if delete_project_menu(project):
                return


def interactive() -> int:
    projects = list_projects()
    if not projects:
        print(f"\nNo projects found in {PROJECTS_DIR}.\n")
        return 1

    print()
    print("=" * 52)
    print("  FEA PIPELINE")
    print("=" * 52)
    print("  Every command it runs is printed as it goes, so the")
    print("  direct form is always visible if you want it.")

    while True:
        labels = []
        for project in projects:
            runs = list_runs(project)
            solved = sum(1 for r in runs if has_results(project, r))
            detail = f"{len(runs)} run(s)" + (f", {solved} solved" if solved else "")
            labels.append((project, f"{project:<24} {detail}"))
        labels.append(("__new__", "Create a new project"))
        project = choose("Which project?", labels)
        if project is None:
            return 0
        if project == "__new__":
            try:
                name = input("\n  Name for the new project > ").strip()
            except (EOFError, KeyboardInterrupt):
                continue
            if name:
                new_project(name)
                projects = list_projects()
            continue
        project_menu(project)


# --------------------------------------------------------------------------- #
# Direct commands
# --------------------------------------------------------------------------- #

def untag(project: str, names: list[str]) -> int:
    """
    Remove tags from a project's manifest by name.

    Deleting a physical group in the Gmsh GUI does not work: Gmsh records
    additions in the .geo file but not removals, so a deleted group reappears
    on the next read. Removing a tag therefore happens here instead.

    Clicking is the right tool for SELECTING a face, because you need to see
    the part to know which one you want. Removing a name you can already read
    in a list needs no 3D view at all.
    """
    from core.logging_setup import PipelineError
    from tagging import fingerprint

    manifest_path = PROJECTS_DIR / project / "tagging" / "tag_manifest.json"
    try:
        manifest = fingerprint.load_manifest(manifest_path)
    except PipelineError as exc:
        print(f"\n{exc}\n")
        return 1

    entries = dict(manifest["tags"])

    if not names:
        print(f"\n  Tags in {project}:")
        print("  " + "-" * 56)
        for name, entry in sorted(entries.items()):
            kind = "face" if entry["dim"] == fingerprint.DIM_FACE else "edge"
            members = fingerprint.as_members(entry)
            if len(members) > 1:
                kind = f"{kind}s x{len(members)}"
            centroid = ", ".join(f"{v:.1f}" for v in fingerprint.entry_centroid(entry))
            print(f"  {name:<20} {kind:<10} at ({centroid})")
        print("  " + "-" * 56)
        print(f"\n  Remove one with:  fea untag {project} <n>\n")
        return 0

    wanted = [n.strip().upper() for n in names]
    missing = [n for n in wanted if n not in entries]
    if missing:
        print(f"\n  No tag named {', '.join(missing)} in {project}.")
        print(f"  Present: {', '.join(sorted(entries))}\n")
        return 1

    if len(wanted) >= len(entries):
        print(f"\n  That would remove every tag from {project}, leaving a manifest")
        print("  the pipeline cannot read. Re-tag the part instead:")
        print(f"      fea tag {project}\n")
        return 1

    for name in wanted:
        entry = entries.pop(name)
        kind = "face" if entry["dim"] == fingerprint.DIM_FACE else "edge"
        count = len(fingerprint.as_members(entry))
        print(f"  Removed {name} ({count} {kind}{'s' if count > 1 else ''})")

    fingerprint.save_manifest(
        manifest_path, entries, geometry_file=manifest.get("geometry_file", "")
    )

    # The tagging session file is stale now; it is regenerated on demand.
    # WINDOWS-UNTESTED [W-012]: deleting a file that another program holds open succeeds, but on Windows it raises PermissionError: the two former bare unlink calls (cli.py, when a tag is removed, and tools/convergence.py, when a convergence study is deleted) now go through core.fs_safety.remove_file, which clears a read-only flag and otherwise reports a blocked file by name (untag: a note, because the stale tagging file is rebuilt on demand; study delete: a PipelineError that says to close the program and repeat): verified headless on Windows Server 2025 and 2022 (T16, run 10): with a file really held open a plain unlink fails, remove_file returns False in best-effort mode and otherwise raises a PipelineError naming the file (PermissionError WinError 32), a convergence study whose manifest is held open stops with a named error, and the file is removed once the handle is closed | RISK: LOW | VERIFY: with Gmsh open on the tagging file run fea untag on a real desktop and read the note
    stale = PROJECTS_DIR / project / "tagging" / "_tagging.geo"
    if not remove_file(stale, best_effort=True):
        print(f"\n  Note: {stale.name} is open in another program and was left in place;")
        print("  it is rebuilt the next time you tag, so nothing is lost.")

    print(f"\n  {len(entries)} tag(s) remain: {', '.join(sorted(entries))}")
    print(f"\n  Check them:  fea view {project} --tags\n")
    return 0


def geometry_folder_hint(slug: str, platform: str | None = None) -> str:
    """The command that opens a new project's geometry folder, for the current OS."""
    platform = sys.platform if platform is None else platform
    # WINDOWS-UNTESTED [W-016]: the hint printed after fea new used the macOS open command, which does not exist on Windows; it now comes from geometry_folder_hint(), which names explorer with backslashes on win32 and open elsewhere: verified headless on Windows Server 2025 and 2022 (T16, run 10: the function returns the explorer form for win32 and for the running OS); the text as printed in a real console is unchecked | RISK: LOW | VERIFY: run fea new on a real Windows desktop and read the printed hint
    if platform == "win32":
        return f"explorer projects\\{slug}\\geometry"
    return f"open projects/{slug}/geometry"


def untag_menu(project: str) -> None:
    """
    Remove a tag by picking it from a list.

    Typing a name works, but a name is easy to mistype and awkward to quote if
    it contains anything unusual. Choosing a number cannot go wrong.
    """
    from core.logging_setup import PipelineError
    from tagging import fingerprint

    manifest_path = PROJECTS_DIR / project / "tagging" / "tag_manifest.json"
    try:
        manifest = fingerprint.load_manifest(manifest_path)
    except PipelineError as exc:
        print(f"\n{exc}\n")
        return

    entries = manifest["tags"]
    if len(entries) <= 1:
        print(f"\n  {project} has only {len(entries)} tag. Removing it would leave a")
        print("  manifest the pipeline cannot read. Re-tag the part instead.\n")
        return

    options = []
    for name, entry in sorted(entries.items()):
        kind = "face" if entry["dim"] == fingerprint.DIM_FACE else "edge"
        members = fingerprint.as_members(entry)
        if len(members) > 1:
            kind = f"{kind}s x{len(members)}"
        centroid = ", ".join(f"{v:.1f}" for v in fingerprint.entry_centroid(entry))
        options.append((name, f"{name:<20} {kind:<10} at ({centroid})"))

    chosen = choose("Which tag should be removed?", options)
    if chosen is None:
        return

    confirm = choose(f"Remove {chosen}?", [("no", "No"), ("yes", "Yes, remove it")])
    if confirm == "yes":
        untag(project, [chosen])


def _convergence_manifest(project: str, run: str) -> dict | None:
    """Read a run's convergence_study.json, or None if no study exists."""
    import json

    manifest_path = PROJECTS_DIR / project / "runs" / run / "convergence_study.json"
    if not manifest_path.is_file():
        return None
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _current_element_size(project: str, run: str) -> float | None:
    """Read a run's own current element size from its tracked mesh state
    (meshing.mesh_run_state) - run_config.py no longer carries ELEMENT_SIZE
    at all (Part 2 of the mesh-menu restructure)."""
    from meshing import mesh_run_state

    run_dir = PROJECTS_DIR / project / "runs" / run
    state = mesh_run_state.load_state(run_dir)
    return float(state["element_size"]) if state else None


def _ensure_vtu(project: str, run: str) -> Path | None:
    """
    The run's own result .vtu, creating it from the .frd when it is missing.

    A solved run whose .vtu conversion was never run used to crash the
    results menus with an uncaught PipelineError. The conversion is the same
    one view.py --export-vtu calls (vtu_export.frd_to_vtu). Returns None
    after printing a plain message (with the manual command) when the view
    file cannot be made: the last solve failed, there is no .frd, or the
    conversion itself raised.
    """
    from core.names import solver_jobname
    from viewing import vtu_export

    run_dir = PROJECTS_DIR / project / "runs" / run
    results_dir = run_dir / "results"
    jobname = solver_jobname(PROJECTS_DIR / project, run)
    manual = f"python view.py projects/{project} {run} --export-vtu"

    if vtu_export.list_increments(results_dir, jobname):
        return vtu_export.find_vtu(results_dir, jobname=jobname)

    marker = results_dir / "SOLVE_FAILED.txt"
    if marker.is_file():
        print(
            f"\n  The last solve for this run failed. The results folder holds "
            f"only partial output and nothing here is displayed or converted.\n"
            f"  See {marker} for the error, and re-run the analysis."
        )
        return None

    frd_path = results_dir / f"{jobname}.frd"
    if not frd_path.is_file():
        print(
            f"\n  This run has no result file ({frd_path.name}). Run the "
            f"analysis first.\n  If the result exists elsewhere, convert it "
            f"with:  {manual}"
        )
        return None

    print("  The view file for this run is missing - creating it from the result file.")
    try:
        vtu_export.frd_to_vtu(frd_path)
        return vtu_export.find_vtu(results_dir, jobname=jobname)
    except PipelineError as exc:
        print(f"\n  Could not create the view file: {exc}\n  Try it by hand:  {manual}")
        return None


def _vtu_field_choices(project: str, run: str) -> list[tuple[str, str]]:
    """
    (key, label) pairs for every field actually present in this run's own
    result file - built from the shared catalogue (viewing/fields.py) so
    the menu never offers a field the real .vtu does not have. Returns an
    empty list (after a plain message) when the view file cannot be made;
    callers return to their menu on an empty list.
    """
    from viewing import fields as field_catalogue

    vtu_path = _ensure_vtu(project, run)
    if vtu_path is None:
        return []

    import pyvista as pv
    mesh = pv.read(str(vtu_path))
    specs = field_catalogue.available_fields(mesh.point_data.keys())
    return [(spec.key, f"{spec.label} ({spec.key})") for spec in specs]


def _increment_choices(project: str, run: str) -> list[tuple[str, str]]:
    from core.names import solver_jobname
    from viewing import increments, vtu_export

    run_dir = PROJECTS_DIR / project / "runs" / run
    results_dir = run_dir / "results"
    jobname = solver_jobname(PROJECTS_DIR / project, run)
    available = vtu_export.list_increments(results_dir, jobname)
    choices = [("last", f"Last (increment {available[-1]})" if available else "Last")]
    for n in available:
        caption = increments.increment_caption(results_dir, jobname, n)
        choices.append((str(n), caption.capitalize()))
    return choices


def view_results_menu(project: str, run: str) -> None:
    """
    "View results": pick one field, a scale, an increment and whether to
    show the undeformed outline, then open the interactive PyVista window
    for that single field. Does not generate the report (see
    generate_report_menu for that) - the two used to be forced together,
    which is exactly what this split undoes.
    """
    field_choices = _vtu_field_choices(project, run)
    if not field_choices:
        return
    field_default = 1
    for index, (key, _label) in enumerate(field_choices, start=1):
        if key == "S_Mises":
            field_default = index
            break
    field_key = choose_with_default("Which field?", field_choices, field_default)

    from viewing import view_settings as vs
    from core.names import solver_jobname
    run_dir = PROJECTS_DIR / project / "runs" / run
    jobname = solver_jobname(PROJECTS_DIR / project, run)
    frd_path = run_dir / "results" / f"{jobname}.frd"
    saved = vs.field_settings(run_dir, frd_path, field_key)

    scale_options = [
        ("default", "Default - true scale for a large-deflection run, otherwise auto (never shrinks)"),
        ("true", "True scale (x1)"),
        ("auto", "Auto - scaled to a fixed fraction of model size (can shrink a large deflection)"),
        ("custom", "Custom number"),
    ]
    use_saved = False
    if saved is not None:
        print(f"\n  Saved view for '{field_key}': scale={saved['scale']!r}, "
              f"increment={saved['increment']!r}, "
              f"undeformed outline={'yes' if saved['show_undeformed'] else 'no'}.")
        use_saved = choose_with_default(
            "Use this saved view?", [("yes", "Yes, use the saved view"), ("no", "No, choose again")], 1,
        ) == "yes"

    if use_saved:
        scale_arg = saved["scale"]
        increment_arg = saved["increment"]
        show_undeformed = saved["show_undeformed"]
    else:
        scale_choice = choose_with_default("Deformation scale?", scale_options, 1)
        if scale_choice == "custom":
            while True:
                raw = input("  Scale factor > ").strip()
                try:
                    scale_arg = str(float(raw))
                    break
                except ValueError:
                    print("  That is not a number.")
        else:
            scale_arg = scale_choice

        increment_choices = _increment_choices(project, run)
        increment_arg = choose_with_default("Which increment?", increment_choices, 1)

        undeformed_choice = choose_with_default(
            "Show the undeformed outline?", [("y", "Yes"), ("n", "No")], 1,
        )
        show_undeformed = undeformed_choice == "y"

    arguments = [
        f"projects/{project}", run, "--results",
        "--field", field_key, "--scale", scale_arg, "--increment", increment_arg,
    ]
    if not show_undeformed:
        arguments.append("--no-undeformed")
    execute("view.py", arguments)


def generate_report_menu(project: str, run: str) -> None:
    """
    "Generate report": pick one or several fields (comma-separated, or
    "all"), reusing the same parse-with-reprompt pattern already used by
    the mesh-convergence sizes prompt below, then write the HTML report
    with one rendered image per field - no PyVista window.
    """
    field_choices = _vtu_field_choices(project, run)
    if not field_choices:
        return
    print()
    print("Which field(s)? (comma-separated numbers, or 'all')")
    print("-" * 44)
    for index, (_, label) in enumerate(field_choices, start=1):
        print(f"  {index:>2}. {label}")
    print()

    default_keys = [k for k, _ in field_choices if k in ("S_Mises", "U")]
    default_display = ",".join(
        str(i) for i, (k, _) in enumerate(field_choices, start=1) if k in ("S_Mises", "U")
    ) or "1"

    while True:
        try:
            raw = input(f"  > [{default_display}] ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not raw:
            selected_keys = default_keys or [field_choices[0][0]]
            break
        if raw.strip().lower() == "all":
            selected_keys = [k for k, _ in field_choices]
            break
        try:
            indices = [int(part.strip()) for part in raw.split(",") if part.strip()]
        except ValueError:
            print(f"  Could not parse '{raw}' as a comma-separated list of "
                  f"numbers, or 'all' - try again, e.g. 1,2.")
            continue
        if not indices:
            print("  Enter at least one number, or 'all'.")
            continue
        out_of_range = [i for i in indices if not (1 <= i <= len(field_choices))]
        if out_of_range:
            print(f"  {', '.join(str(i) for i in out_of_range)} is out of range "
                  f"(1 to {len(field_choices)}) - try again.")
            continue
        if len(set(indices)) != len(indices):
            print("  The same number was entered more than once - try again.")
            continue
        selected_keys = [field_choices[i - 1][0] for i in indices]
        break

    execute("view.py", [
        f"projects/{project}", run, "--report",
        "--fields", ",".join(selected_keys),
    ])


def _ask_force_target(targets: list[str]) -> str:
    if len(targets) == 1:
        return targets[0]
    return choose_with_default("Which force?", [(t, t) for t in targets], default_index=1)


def _maybe_sync_validation(current_text: str, target: str, new_axis: int,
                           new_value: float, changes: list[str]):
    """
    After a force value or axis change, if VALIDATION has "force" or
    "direction" keys, ask whether to update it to match (default Yes).

    Returns (current_text, synced: bool) - synced is True only if the user
    said yes AND the patch(es) actually applied; on a decline, a warning is
    printed and (current_text, False) is returned unchanged.
    """
    from tagging import config_patch, copy_run

    snapshot = copy_run.read_snapshot_from_text(current_text)
    validation = snapshot.validation
    if not validation or ("force" not in validation and "direction" not in validation):
        return current_text, False

    old_force = validation.get("force")
    old_direction = validation.get("direction")
    do_sync = choose_with_default(
        "Update the validation force to match?", [("yes", "Yes"), ("no", "No")],
        default_index=1,
    ) == "yes"
    if not do_sync:
        print("\n  Warning: the validation will compare against a different load than "
              "the one applied.\n")
        return current_text, False

    if "force" in validation and old_force != new_value:
        result = config_patch.patch_validation_literal(current_text, "force", new_value)
        if result.ok:
            current_text = result.new_text
            changes.append(f"Validation force: {old_force} -> {new_value:g}")
    if "direction" in validation and old_direction != new_axis:
        result = config_patch.patch_validation_literal(current_text, "direction", new_axis)
        if result.ok:
            current_text = result.new_text
            changes.append(f"Validation direction: {old_direction} -> {new_axis}")
    return current_text, True


def copy_run_menu(project: str) -> None:
    """
    "Copy a run": reuse an existing run's settings under a new name, with
    an on-the-spot edit loop, instead of copying a run folder by hand
    (which drags results/ and another run's leftover jobname files along -
    the stray-file problem viewing/vtu_export.py's jobname-aware find_vtu()
    already has to work around) or re-answering the whole guided setup
    just to change one number.
    """
    from tagging import config_patch, copy_run
    from tagging.setup_run import ask_text

    runs = list_runs(project)
    source = choose_run_from(project, runs)
    if source is None:
        return

    project_dir = PROJECTS_DIR / project

    suffix = 2
    default_name = f"{source}_{suffix}"
    while default_name in runs:
        suffix += 1
        default_name = f"{source}_{suffix}"

    new_name = ask_valid_name(
        ask_text, f"Name for the new run (copied from '{source}')",
        default=default_name, existing=runs,
    )

    if copy_run.has_built_mesh(project_dir, source):
        keep_mesh = choose_with_default(
            "Mesh for the new run?",
            [("keep", "Keep the same mesh - solves immediately, no remeshing"),
             ("new", "Build a different mesh")],
            default_index=1,
        ) == "keep"
    else:
        print(f"\n  '{source}' has no built mesh, so 'keep the same mesh' is not "
              f"available here - the new run will need a mesh built via "
              f"'Mesh (Create/Edit)'.\n")
        keep_mesh = False

    source_config_path = copy_run.source_run_dir(project_dir, source) / "run_config.py"
    current_text = source_config_path.read_text(encoding="utf-8")
    snapshot = copy_run.read_snapshot_from_text(current_text)

    print(f"\n  Current settings of '{source}':")
    for line in copy_run.summarize(snapshot):
        print(f"    {line}")

    changes: list[str] = []  # plain "old -> new" lines, in order, for the final summary

    while True:
        actions = [
            ("force", "Change a force"),
            ("axis", "Change the load direction (axis)"),
            ("material", "Change the material"),
            ("nlgeom", "Large deflection on/off"),
        ]
        if snapshot.validation and "force" in snapshot.validation:
            actions.append(("validation_force", "Change the validation force"))
        actions.append(("done", "Done"))

        action = choose_with_default("What would you like to change?", actions,
                                     default_index=len(actions))
        if action == "done":
            break

        if action == "force":
            targets = copy_run.editable_force_targets(snapshot)
            if not targets:
                print("\n  No editable force loads in this run. Pressure loads, offsets, "
                      "constraints, tags and the symmetry plane are not editable here - "
                      "use 'Set up a new run' for those.\n")
                continue
            target = _ask_force_target(targets)
            axis, old_value = copy_run.force_axis_and_value(snapshot, target)
            raw = ask_text(f"New value along {copy_run.AXIS_NAMES[axis]} (N, signed)",
                           default=str(old_value))
            try:
                new_value = float(raw)
            except ValueError:
                print(f"\n  '{raw}' is not a number.\n")
                continue
            result = config_patch.patch_load_force(current_text, target, new_value, axis)
            if not result.ok:
                print(f"\n  {result.reason}\n")
                continue
            current_text = result.new_text
            changes.append(f"Load '{target}' {copy_run.AXIS_NAMES[axis]} value: "
                           f"{old_value:g} -> {new_value:g}")
            current_text, _ = _maybe_sync_validation(current_text, target, axis, new_value, changes)
            snapshot = copy_run.read_snapshot_from_text(current_text)

        elif action == "axis":
            targets = copy_run.editable_force_targets(snapshot)
            if not targets:
                print("\n  No editable force loads in this run.\n")
                continue
            target = _ask_force_target(targets)
            old_axis, value = copy_run.force_axis_and_value(snapshot, target)
            axis_options = [(str(i), copy_run.AXIS_NAMES[i]) for i in (0, 1, 2)]
            new_axis = int(choose_with_default(
                "New axis?", axis_options, default_index=old_axis + 1,
            ))
            if new_axis == old_axis:
                continue
            result = config_patch.patch_load_force(current_text, target, value, new_axis)
            if not result.ok:
                print(f"\n  {result.reason}\n")
                continue
            current_text = result.new_text
            changes.append(
                f"Load '{target}' axis: {copy_run.AXIS_NAMES[old_axis]} -> "
                f"{copy_run.AXIS_NAMES[new_axis]} (value {value:g} carried over)"
            )
            current_text, _ = _maybe_sync_validation(current_text, target, new_axis, value, changes)
            snapshot = copy_run.read_snapshot_from_text(current_text)

        elif action == "material":
            from core.materials import material_loader
            available = material_loader.available_materials()
            choice = choose_with_default(
                "Which material?", [(m, m) for m in available],
                default_index=(available.index(snapshot.material) + 1
                              if snapshot.material in available else 1),
            )
            if choice == snapshot.material:
                continue
            problem = copy_run.validate_new_material(choice)
            if problem:
                print(f"\n  {problem}\n")
                continue
            pair_problem = copy_run.validate_material_analysis(choice, snapshot.analysis)
            if pair_problem:
                print(f"\n  {pair_problem}")
                print("  Changing between a plastic and a non-plastic material needs a "
                      "new run: use 'Set up a new run'.\n")
                continue
            result = config_patch.patch_material(current_text, choice)
            if not result.ok:
                print(f"\n  {result.reason}\n")
                continue
            changes.append(f"Material: {snapshot.material} -> {choice}")
            current_text = result.new_text
            snapshot = copy_run.read_snapshot_from_text(current_text)

        elif action == "nlgeom":
            if snapshot.analysis and snapshot.analysis.get("plasticity"):
                print("\n  This run is a plastic analysis. Large deflection is not "
                      "supported together with plasticity yet, and a plastic run's "
                      "analysis settings are not edited here - use 'Set up a new "
                      "run'.\n")
                continue
            currently_on = bool(snapshot.analysis and snapshot.analysis.get("nlgeom"))
            turn_on = choose_with_default(
                "Large deflection?",
                [("off", "Off (standard linear analysis)"),
                 ("on", "On (geometric nonlinearity)")],
                default_index=2 if currently_on else 1,
            ) == "on"

            if not turn_on and snapshot.validation and \
                    snapshot.validation.get("case") == "cantilever_large_deflection":
                print("\n  This run's VALIDATION case is 'cantilever_large_deflection', "
                      "which requires large deflection to be on - refusing to turn it "
                      "off. Remove or change the VALIDATION block by hand first if you "
                      "really want a linear run here.\n")
                continue

            new_analysis = None
            if turn_on:
                default_increments = (
                    snapshot.analysis.get("max_increments", 100) if snapshot.analysis else 100
                )
                raw = ask_text("Max increments", default=str(default_increments))
                try:
                    max_increments = int(raw)
                except ValueError:
                    print(f"\n  '{raw}' is not a whole number.\n")
                    continue
                new_analysis = {"nlgeom": True, "max_increments": max_increments}

            problem = copy_run.validate_new_analysis(
                snapshot.loads, snapshot.symmetry_plane, new_analysis,
            )
            if not problem:
                problem = copy_run.validate_material_analysis(
                    snapshot.material, new_analysis
                )
            if problem:
                print(f"\n  {problem}\n")
                continue

            old_increments = (snapshot.analysis or {}).get("max_increments", 100)
            new_increments = new_analysis["max_increments"] if turn_on else None
            if turn_on == currently_on and old_increments == new_increments:
                continue

            result = config_patch.patch_analysis(current_text, new_analysis)
            if not result.ok:
                print(f"\n  {result.reason}\n")
                continue
            old_desc = f"on (max_increments={old_increments})" if currently_on else "off"
            new_desc = f"on (max_increments={new_increments})" if turn_on else "off"
            changes.append(f"Large deflection: {old_desc} -> {new_desc}")
            current_text = result.new_text
            snapshot = copy_run.read_snapshot_from_text(current_text)

        elif action == "validation_force":
            old_force = snapshot.validation.get("force")
            raw = ask_text("New validation force (N, signed)", default=str(old_force))
            try:
                new_force = float(raw) if ("." in raw or "e" in raw.lower()) else int(raw)
            except ValueError:
                print(f"\n  '{raw}' is not a number.\n")
                continue
            if new_force == old_force:
                continue
            result = config_patch.patch_validation_literal(current_text, "force", new_force)
            if not result.ok:
                print(f"\n  {result.reason}\n")
                continue
            changes.append(f"Validation force: {old_force} -> {new_force}")
            current_text = result.new_text
            snapshot = copy_run.read_snapshot_from_text(current_text)

        warning = config_patch.check_validation_consistency(snapshot.loads, snapshot.validation)
        if warning:
            print(f"\n  Warning: {warning}\n")

        print("\n  Updated settings of the new run:")
        for line in copy_run.summarize(snapshot):
            print(f"    {line}")

    if not changes:
        print("\n  No changes made.")
    else:
        print("\n  Changes from the source run:")
        for line in changes:
            print(f"    - {line}")

    create = choose_with_default(
        f"Create run '{new_name}'?", [("yes", "Yes"), ("no", "No, cancel")], default_index=1,
    )
    if create != "yes":
        print("\n  Cancelled. Nothing was written.\n")
        return

    result = copy_run.copy_run_files(project_dir, source, new_name, keep_mesh=keep_mesh)
    if not result.ok:
        print(f"\n  {result.reason}\n")
        return

    (result.new_run_dir / "run_config.py").write_text(current_text, encoding="utf-8")

    print(f"\n  Created '{new_name}'.")
    if keep_mesh:
        print("  Mesh copied - ready to run an analysis.")
        print()
        return

    print("  Now build its mesh.\n")
    from meshing import mesh_run_state
    mesh_menu_run(project, new_name, mesh_run_state)

    if not copy_run.has_built_mesh(project_dir, new_name):
        print(f"\n  '{new_name}' has no mesh yet. Build one later via 'Mesh (Create/Edit)' "
              f"from the project menu.\n")


def convergence_menu(project: str, run: str) -> None:
    """
    Mesh Convergence submenu for one run: add sizes, delete, view results, or
    view one individual tested size's own results.

    Navigation confirmed directly with Alekh: Add mesh sizes is always
    available for a meshed+solved run; Delete study, View results, and
    View individual result only appear once a study actually exists.

    The record is additive, not one-shot (confirmed directly with Alekh
    after live testing showed the previous all-or-nothing model wasting a
    full re-solve of every size just to add one more): every "Add mesh
    sizes" invocation solves whatever sizes are typed and merges them into
    the run's existing record. A typed size already present in the record
    gets its own y/n re-solve confirmation, decided HERE before calling
    tools.convergence.run_convergence_study() - that function itself always
    (re)solves whatever it is given, per its own docstring's separation of
    "decide" (this menu) from "do" (that function).
    """
    from core.logging_setup import PipelineError
    from tools import convergence

    while True:
        manifest = _convergence_manifest(project, run)

        actions: list[tuple[str, str]] = [("create", "Add mesh sizes to study")]
        if manifest is not None:
            actions.append(("delete", "Delete study"))
            actions.append(("view", "View results"))
            actions.append(("view_one", "View individual result"))

        action = choose(f"Mesh Convergence  -  {project} / {run}", actions)
        if action is None:
            return

        if action == "create":
            current_size = _current_element_size(project, run)
            reminder = f" (your current run uses {current_size:g}mm)" if current_size else ""
            try:
                raw = input(
                    f"\n  Enter mesh sizes to test, comma-separated{reminder} - "
                    f"4 is a typical choice:\n  > "
                ).strip()
            except (EOFError, KeyboardInterrupt):
                print()
                continue
            if not raw:
                print("  No sizes entered.\n")
                continue
            try:
                sizes = [float(part.strip()) for part in raw.split(",") if part.strip()]
            except ValueError:
                print(f"  Could not parse '{raw}' as a comma-separated list of "
                      f"numbers - try again, e.g. 5,4,3,2.5\n")
                continue
            if len(sizes) < 1:
                print("  Enter at least one mesh size.\n")
                continue

            # Per-size re-solve confirmation: decided HERE, before calling
            # into run_convergence_study(), which always (re)solves
            # whatever it is given. A size the user declines to re-solve is
            # simply left out of the call entirely - its existing entry and
            # persisted run folder are untouched.
            already_present = convergence.existing_study_sizes(PROJECTS_DIR / project, run)
            sizes_to_solve = []
            for size in sizes:
                if size not in already_present or size in sizes_to_solve:
                    sizes_to_solve.append(size)
                    continue
                try:
                    confirm = input(
                        f"\n  This run already has a {size:g}mm result. Re-solve "
                        f"and overwrite it? [y/N] > "
                    ).strip().lower()
                except (EOFError, KeyboardInterrupt):
                    print()
                    continue
                if confirm == "y":
                    sizes_to_solve.append(size)
                else:
                    print(f"  Skipping {size:g}mm - existing result unchanged.\n")

            if not sizes_to_solve:
                print("  Nothing to solve.\n")
                continue
            if manifest is None and len(sizes_to_solve) < 2:
                print("  A convergence study needs at least two mesh sizes "
                      "the first time - enter two or more.\n")
                continue

            try:
                outcome = convergence.run_convergence_study(
                    project_dir=PROJECTS_DIR / project,
                    run_name=run,
                    sizes=sizes_to_solve,
                )
            except PipelineError as exc:
                print(f"\n{exc}\n")
            else:
                if outcome["failed"]:
                    print(convergence.failure_summary(outcome["failed"]))

        elif action == "delete":
            try:
                confirm = input(
                    f"\n  Delete the convergence study for {run}? This removes "
                    f"every persisted mesh-size run it created. This cannot be "
                    f"undone. [y/N] > "
                ).strip().lower()
            except (EOFError, KeyboardInterrupt):
                print()
                continue
            if confirm != "y":
                print("  Not deleted.\n")
                continue
            try:
                convergence.delete_convergence_study(PROJECTS_DIR / project, run)
                print(f"\n  Deleted the convergence study for {run}\n")
            except PipelineError as exc:
                print(f"\n{exc}\n")

        elif action == "view":
            # Same report the run's own normal "View results" opens - Prompt
            # C's report_writer.py already includes the convergence section
            # whenever convergence_study.json exists, so there is no
            # separate convergence-only report to build or open here.
            # --report-only skips the interactive PyVista window this
            # command would normally also open: that window always shows
            # the BASE run's own single mesh, which is not what "View
            # results" means for a study spanning several different mesh
            # sizes - the report's own convergence section (charts across
            # every tested size) is the actually relevant view here.
            execute("view.py", [f"projects/{project}", run, "--results", "--report-only"])

        elif action == "view_one":
            sizes = manifest.get("sizes", [])
            if not sizes:
                print("\n  This study has no recorded sizes.\n")
                continue
            options = [
                (entry["run_name"], f"{entry['size']:g} mm")
                for entry in sizes
            ]
            chosen = choose("Which tested size?", options)
            if chosen is None:
                continue
            # The persisted run is a real, ordinary run directory (Prompt
            # A's own persistence) - reuse the exact same single-run
            # results flow as any other normal run, not a separate path.
            execute("view.py", [f"projects/{project}", chosen, "--results"])


# --------------------------------------------------------------------------- #
# Mesh (Create/Edit) menu - lives inside a project's own menu (project_menu),
# not as a top-level entry - Part 1 of the hex-meshing menu-integration
# restructure.
# --------------------------------------------------------------------------- #

def mesh_menu_project(project: str) -> None:
    """List every run of a project with its current mesh state (NOT BUILT
    or BUILT, per meshing.mesh_run_state), including runs that have never
    been meshed at all - shown explicitly, never hidden or omitted, per
    Alekh's own instruction. Called from within project_menu(), so the
    project is already known - no project re-selection here."""
    from meshing import mesh_run_state

    while True:
        runs = list_runs(project)
        if not runs:
            print(f"\n  {project} has no runs yet. Create one first: "
                  f"from the project's own menu, 'Set up a new run'.\n")
            return

        labels = []
        for run in runs:
            run_dir = PROJECTS_DIR / project / "runs" / run
            state = mesh_run_state.load_state(run_dir)
            labels.append((run, f"{run:<24} {mesh_run_state.describe(state)}"))

        run = choose(f"Mesh (Create/Edit)  -  {project}  -  which run?", labels)
        if run is None:
            return
        mesh_menu_run(project, run, mesh_run_state)


def mesh_menu_run(project: str, run: str, mesh_run_state) -> None:
    """Build (first time) or edit (regenerate) a single run's mesh."""
    run_dir = PROJECTS_DIR / project / "runs" / run

    while True:
        state = mesh_run_state.load_state(run_dir)
        print(f"\n  {project} / {run}  -  mesh state: {mesh_run_state.describe(state)}")

        if state is not None:
            from meshing import mesh_state as mesh_state_module

            try:
                current_ok, current_reason = mesh_state_module.check_mesh_current(
                    PROJECTS_DIR / project, run
                )
            except PipelineError as exc:
                # The check could not be made at all (for example an
                # unreadable project_config.py): say so, never show the mesh
                # as current, and keep the menu running.
                print(f"  CANNOT CHECK THE MESH: {exc}")
            else:
                if not current_ok:
                    if current_reason in (
                        "no mesh has been built yet",
                        "rebuild once to record the mesh inputs",
                        "the mesh's input record is unreadable - rebuild once to record it",
                        "the mesh was built by an older version of the pipeline - rebuild once to record it",
                    ):
                        print(f"  NO INPUT RECORD: {current_reason}")
                    else:
                        print(f"  OUT OF DATE: {current_reason}")

        print()

        if state is None:
            actions = [("build", "Build the mesh")]
        else:
            actions = [("edit", "Edit and regenerate (change type/size)")]

        action = choose("What would you like to do?", actions)
        if action is None:
            return

        default_type = state["mesher_type"] if state else mesh_run_state.MESHER_TET
        type_options = [
            (mesh_run_state.MESHER_TET, "Tet (Delaunay)"),
            (mesh_run_state.MESHER_HEX, "Hex (guided, rectangular sweeps only)"),
        ]
        default_type_index = 2 if default_type == mesh_run_state.MESHER_HEX else 1
        mesher_type = choose_with_default(
            f"Mesher type{' (current: ' + default_type + ')' if state else ''}?",
            type_options, default_index=default_type_index,
        )

        if mesher_type == mesh_run_state.MESHER_TET:
            _mesh_menu_build_tet(project, run, state)
        else:
            _mesh_menu_build_hex(project, run)


def _mesh_menu_build_tet(project: str, run: str, state) -> None:
    """The existing tet build/edit flow, unchanged in behaviour - split out
    of mesh_menu_run only to make room for the new tet/hex choice above it."""
    from meshing import mesh_run_state

    default_size = (
        state["element_size"] if state and state["mesher_type"] == mesh_run_state.MESHER_TET
        else None
    )
    prompt = (
        f"\n  Element size in mm{f' (current: {default_size:g})' if default_size else ''} > "
    )
    try:
        raw = input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return
    if not raw and default_size:
        element_size = default_size
    else:
        try:
            element_size = float(raw)
        except ValueError:
            print(f"  '{raw}' is not a number.\n")
            return
        if element_size <= 0:
            print("  Element size must be positive.\n")
            return

    from tools import mesh_menu as mesh_menu_module
    try:
        stats = mesh_menu_module.build_run_mesh(
            PROJECTS_DIR / project, run, mesh_run_state.MESHER_TET, element_size,
        )
    except PipelineError as exc:
        print(f"\n{exc}\n")
        return

    print(
        f"\n  Mesh built: {stats.get('nodes')} nodes, "
        f"{stats.get('tet10_elements')} C3D10 elements "
        f"({stats['mesher_type']}, {stats['element_size']:g} mm)\n"
    )


def _ask_positive_float(question: str) -> float:
    """
    Ask for a positive number, re-prompting on empty or invalid input
    rather than aborting the flow - there is no sensible default for a
    target element size (unlike the mesher-type or closest/second-choice
    picks elsewhere in hex setup, which do show a bracketed default via
    choose_with_default), so the fallback here is simply "ask again",
    matching this project's own established re-prompt convention
    (tagging/setup_run.py's ask_number()) rather than choose()'s
    "blank means go back" one - blank previously aborted the entire hex
    setup flow with everything gathered so far discarded.
    """
    while True:
        try:
            raw = input(f"\n  {question} > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            continue
        if not raw:
            print("  Enter a number.")
            continue
        try:
            value = float(raw)
        except ValueError:
            print(f"  '{raw}' is not a number.")
            continue
        if value <= 0:
            print("  Must be positive.")
            continue
        return value


def _ask_positive_int(question: str) -> int:
    """Same re-prompt discipline as _ask_positive_float, for a whole
    division count."""
    while True:
        try:
            raw = input(f"\n  {question} > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            continue
        if not raw:
            print("  Enter a whole number.")
            continue
        try:
            value = int(raw)
        except ValueError:
            print(f"  '{raw}' is not a whole number.")
            continue
        if value < 1:
            print("  Must be at least 1.")
            continue
        return value


def _mesh_menu_build_hex(project: str, run: str) -> None:
    """
    Guided hex mesh build flow (Part 3a): checks the cross-section is a
    clean rectangle, asks Element Size or Divisions, click-tags cross-A/
    cross-B in the Gmsh viewer, resolves final division counts, generates
    the mesh, then closes the pre-mesh viewer and reopens showing the
    actual generated mesh.
    """
    from meshing import hex_edge_tagging, mesh_run_state, rectangular_cross_section
    from meshing.hex_mesher import resolve_size_candidates
    from tools import mesh_menu as mesh_menu_module
    from tools.sweep_classifier import classify_sweepability

    project_dir = PROJECTS_DIR / project
    step_files = sorted(
        p for p in (project_dir / "geometry").glob("*")
        if p.suffix.lower() in (".step", ".stp")
    )
    if not step_files:
        print(f"\n  No STEP file in {project_dir / 'geometry'}.\n")
        return
    step_path = step_files[0]

    try:
        verdict = classify_sweepability(str(step_path))
    except PipelineError as exc:
        print(f"\n{exc}\n")
        return
    if verdict.status != "SWEEPABLE":
        print(
            f"\n  Hex meshing needs a simple prismatic sweep; "
            f"the classifier reported {verdict.status}: {verdict.reason}\n"
        )
        return

    from meshing import gmsh_import
    gmsh = gmsh_import.import_step(step_path)
    try:
        try:
            rect = rectangular_cross_section.detect_rectangle(verdict.cap_faces[0])
        except PipelineError as exc:
            print(
                f"\n  Only rectangular cross-sections are currently supported "
                f"for guided hex setup: {exc}\n"
            )
            return
    finally:
        gmsh_import.finalize_gmsh()

    input_mode = choose_with_default(
        "Element size or exact divisions?",
        [("size", "Element Size (one target, resolved per direction)"),
         ("divisions", "Divisions (enter each direction's count directly)")],
        default_index=1,
    )

    try:
        cross_a_tag, cross_b_tag = hex_edge_tagging.tag_cross_sections(
            project_dir, step_path, verdict.cap_faces, verdict.axis,
        )
    except PipelineError as exc:
        print(f"\n{exc}\n")
        return

    if cross_a_tag in rect.side_a_tags:
        cross_a_length, cross_b_length = rect.side_a_length, rect.side_b_length
    else:
        cross_a_length, cross_b_length = rect.side_b_length, rect.side_a_length

    gmsh = gmsh_import.import_step(step_path)
    try:
        try:
            axial_length = rectangular_cross_section.axial_length_of(verdict.cap_faces)
        except PipelineError as exc:
            print(f"\n  Could not determine the axial edge length: {exc}\n")
            return
    finally:
        gmsh_import.finalize_gmsh()

    if input_mode == "size":
        target_size = _ask_positive_float("Target element size in mm")

        divisions = {}
        for direction_name, length in (
            ("axial", axial_length), ("cross-A", cross_a_length), ("cross-B", cross_b_length),
        ):
            primary, secondary = resolve_size_candidates(length, target_size)
            size_primary = length / primary

            if primary == secondary:
                # The target size divides this direction's edge length with
                # zero remainder (floor(L/T) == ceil(L/T)) - there is no
                # genuine second choice, so only ONE option is shown,
                # labelled as an exact match. Previously this case still
                # ran the closest/second-choice picker below with two
                # options that displayed identical numbers ("100 divisions
                # (4.000mm, closest)" and "100 divisions (4.000mm)"),
                # which read as broken even though the underlying division
                # count was correct - confirmed directly: a 4mm target
                # against beam_cantilever's own 400mm and 20mm edges hits
                # this exactly (400/4=100, 20/4=5, both exact).
                print(
                    f"\n  {direction_name} (length {length:g} mm): "
                    f"{primary} divisions ({size_primary:.3f} mm) - exact match to target"
                )
                divisions[direction_name] = primary
                continue

            size_secondary = length / secondary
            print(
                f"\n  {direction_name} (length {length:g} mm): "
                f"{primary} divisions ({size_primary:.3f} mm, closest) or "
                f"{secondary} divisions ({size_secondary:.3f} mm)"
            )
            choice = choose_with_default(
                f"Divisions for {direction_name}?",
                [(str(primary), f"{primary} divisions ({size_primary:.3f} mm) - closest to target"),
                 (str(secondary), f"{secondary} divisions ({size_secondary:.3f} mm)")],
                default_index=1,
            )
            divisions[direction_name] = int(choice)

        divisions_axial = divisions["axial"]
        divisions_cross_a = divisions["cross-A"]
        divisions_cross_b = divisions["cross-B"]
    else:
        divisions_values = {}
        for direction_name in ("axial", "cross-A", "cross-B"):
            divisions_values[direction_name] = _ask_positive_int(f"Divisions for {direction_name}")

        divisions_axial = divisions_values["axial"]
        divisions_cross_a = divisions_values["cross-A"]
        divisions_cross_b = divisions_values["cross-B"]

    try:
        stats = mesh_menu_module.build_run_hex_mesh(
            project_dir, run, divisions_axial, divisions_cross_a, divisions_cross_b,
            cross_a_tag, cross_b_tag,
        )
    except PipelineError as exc:
        print(f"\n{exc}\n")
        return

    print(
        f"\n  Hex mesh built: {stats.get('nodes')} nodes, "
        f"{stats.get('hex20_elements')} HEX20 elements "
        f"(axial={stats.get('divisions_axial')}, cross_a={stats.get('divisions_cross_a')}, "
        f"cross_b={stats.get('divisions_cross_b')})\n"
    )

    # Open a fresh viewer on the generated mesh, per Part 3a's own VIEWER
    # BEHAVIOR spec: close the pre-mesh edge-tagging viewer (already closed
    # by this point - tag_cross_sections above blocks until its own native
    # Gmsh window is closed) and show the actual result, no manual step
    # required. A short settle delay before launching mirrors
    # native_gmsh.py's own existing pattern (its launch()/launch_background()
    # both sleep 0.5s before asking macOS to raise a just-started process) -
    # launching a second native Gmsh window immediately after the first one's
    # process has only just exited risks the front-raise step targeting an
    # application still mid-teardown and doing nothing visible, which is
    # indistinguishable from the viewer not opening at all. Any failure here
    # is reported rather than silently swallowed - this call was previously
    # unguarded, so an exception would propagate silently past the point
    # where the user could tell whether it fired.
    import time
    time.sleep(0.5)

    from viewing import gmsh_viewer
    mesh_path = project_dir / "runs" / run / "mesh.msh"
    try:
        gmsh_viewer.view_mesh(mesh_path)
    except PipelineError as exc:
        print(f"\n  Mesh was built, but the viewer could not be opened: {exc}\n")


def view_run_mesh(project: str, run: str) -> None:
    """
    Open menu item "View the mesh" for a specific run.

    Reads the run's own mesh_run_state.json (Part 1's established source
    of truth for "what did the user explicitly choose to build, and did
    they build it") to determine whether tet or hex is CURRENT for this
    run, rather than assuming tet - a hard-coded assumption this menu
    entry carried from before hex meshing existed, since both mesher
    types write their output to the same mesh.msh path and this entry
    previously opened that path directly without checking which one is
    actually current.

    If mesh_run_state reports NOT BUILT (no tracked state at all) but a
    mesh.msh file happens to exist on disk anyway - e.g. a leftover from
    before Part 1's tracked-state model existed, or a file left behind by
    some other means - that file is opened anyway with a note that its
    origin is not tracked, rather than refusing outright: this menu item
    is only reachable at all when has_mesh() (a raw file-presence check)
    already found something to look at (see project_menu's own action-
    list gating), so silently doing nothing here would contradict that
    gate. This differs from "Run an analysis" (Part 2), which is hidden
    entirely rather than shown with a caveat - solving has a hard
    correctness requirement on the mesh being the one actually chosen,
    while viewing does not.
    """
    from meshing import mesh_run_state
    from viewing import gmsh_viewer

    run_dir = PROJECTS_DIR / project / "runs" / run
    mesh_path = run_dir / "mesh.msh"
    state = mesh_run_state.load_state(run_dir)

    if state is None:
        if not mesh_path.is_file():
            print(f"\n  No mesh exists for {project}/{run}.\n")
            return
        print(
            f"\n  {project}/{run} has a mesh.msh file, but no tracked mesh "
            f"state (mesh_run_state.json) - its mesher type is not known. "
            f"Opening it anyway.\n"
        )
    else:
        print(f"\n  {project}/{run}: {mesh_run_state.describe(state)}\n")

    try:
        gmsh_viewer.view_mesh(mesh_path)
    except PipelineError as exc:
        print(f"\n{exc}\n")


def delete_run_menu(project: str) -> None:
    """
    Delete a run by picking it from a list, then confirming.

    Deletes the run's folder entirely - mesh, results, run_config.py,
    everything under it. No partial "clear results but keep the config"
    mode: that would need its own separate confirmation flow for a case
    that is easy enough to redo via `fea setup` anyway, and this project
    favours the simplest option that covers the real need.

    A plain y/N confirmation is enough here, unlike delete_project_menu()
    below - a run is real but recoverable work, typically minutes to
    redo, not the hours a whole project can represent.
    """
    runs = list_runs(project)
    if not runs:
        print(f"\n  {project} has no runs to delete.\n")
        return

    options = []
    for run in runs:
        marks = []
        if has_mesh(project, run):
            marks.append("meshed")
        if has_results(project, run):
            marks.append("solved")
        options.append((run, f"{run}" + (f"   ({', '.join(marks)})" if marks else "")))

    chosen = choose("Which run should be deleted?", options)
    if chosen is None:
        return

    run_dir = PROJECTS_DIR / project / "runs" / chosen
    print("  " + open_files_warning())
    try:
        confirm = input(
            f"\n  Delete {project}/runs/{chosen} entirely? This cannot be undone. "
            f"[y/N] > "
        ).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return

    if confirm != "y":
        print("  Not deleted.\n")
        return

    try:
        remove_tree(run_dir, allowed_root=PROJECTS_DIR / project / "runs")
    except PipelineError as exc:
        print(f"\n{exc}\n")
        return
    print(f"\n  Deleted {project}/runs/{chosen}\n")


def delete_project_menu(project: str) -> bool:
    """
    Delete an entire project, after typing its own name back to confirm.

    Removes geometry, tags, and every run under it - potentially hours of
    work, with no undo. A plain y/N is not enough here the way it is for a
    single run: typing the full project name back is a deliberately higher
    bar, decided with Alekh directly, so a single mis-typed keystroke on a
    quick y/N cannot cause an unrecoverable loss.

    Returns:
        True if the project was actually deleted, so the caller
        (project_menu) knows to return immediately rather than looping
        again to redraw a menu for a project that no longer exists.
    """
    print(f"\n  This will permanently delete {project} - its geometry, tags,")
    print(f"  and every run. This cannot be undone.")
    print("  " + open_files_warning())
    try:
        typed = input(f"\n  Type '{project}' to confirm > ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return False

    if typed != project:
        print("  Names did not match. Not deleted.\n")
        return False

    try:
        remove_tree(PROJECTS_DIR / project, allowed_root=PROJECTS_DIR)
    except PipelineError as exc:
        print(f"\n{exc}\n")
        return False
    print(f"\n  Deleted {project}\n")
    return True


def _ask_for_step_file_macos() -> str | None:
    """
    Ask macOS for a STEP file via its native file-choosing dialog, and
    return the chosen path - or None if the user cancelled or the dialog
    could not be shown.

    This is a normal OS-level request for the user's own input, not a
    synthetic input event: the dialog is native, macOS shows it, and only
    the user clicks inside it. Nothing here simulates a click or keystroke
    on the user's behalf - see the standing constraint in the accompanying
    prompt for why that distinction matters.

    Isolated into its own function so the one line that actually shells out
    to `osascript` is the only thing that cannot be exercised off the real
    machine.
    """
    script = (
        'POSIX path of (choose file '
        'with prompt "Choose a STEP file for this project" '
        'of type {"public.data"})'
    )
    try:
        result = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True, text=True, check=False,
        )
    except Exception:  # noqa: BLE001
        return None
    if result.returncode != 0:
        # Non-zero covers the user clicking Cancel as well as any other
        # failure - osascript does not distinguish them in a way worth
        # acting on differently. Either way there is nothing to copy.
        return None
    path = result.stdout.strip()
    return path or None


# WINDOWS-UNTESTED [W-002]: the Windows STEP picker uses tkinter.filedialog.askopenfilename (filetypes, title); tkinter is installed with the Windows Python and returns a usable path: the logic around the dialog was checked headless on Windows Server 2025 and 2022 (T19, run 11: Cancel copies nothing, a file that is not .step or .stp is skipped with an explanation, a STEP file is copied into the geometry folder, a second STEP file is refused) and a hidden Tk root could be created, updated and destroyed in the CI session (recorded); the native dialog itself opening, accepting a file and cancelling has not been seen | RISK: MEDIUM | VERIFY: on a real Windows desktop, new-project STEP pick opens a native dialog, returns a path, cancel returns None, and the file is copied into the geometry folder (checklist item D4)
def _ask_for_step_file_windows() -> str | None:
    """
    Ask Windows for a STEP file via tkinter's native file-choosing dialog,
    and return the chosen path - or None if the user cancelled.

    WRITTEN TO SPEC, NOT TESTED - no Windows machine has been available to
    verify this. See 05_ENVIRONMENT_AND_QUIRKS.txt.

    Same standing-constraint reasoning as the macOS branch above: this is a
    normal OS-level request for the user's own input, not a synthetic input
    event. tkinter shows a genuine native Windows dialog, and only the user
    clicks inside it - the code only reads back what they chose once they
    are done, exactly the same distinction already recorded for the macOS
    osascript dialog.
    """
    from tkinter import Tk, filedialog

    root = Tk()
    root.withdraw()  # No blank Tk window left visible behind the dialog.
    try:
        path = filedialog.askopenfilename(
            title="Choose a STEP file for this project",
            filetypes=[("STEP files", "*.step *.stp")],
        )
    finally:
        root.destroy()
    return path or None


def _ask_for_step_file() -> str | None:
    """
    Ask the user for a STEP file via a native picker, and return the chosen
    path - or None if the user cancelled or no dialog could be shown.

    Branches by platform: macOS uses its native osascript dialog, Windows
    uses tkinter.filedialog. Both branches return the same shape (str or
    None) so callers never need to know which OS they are on.
    """
    if sys.platform == "darwin":
        return _ask_for_step_file_macos()
    # WINDOWS-UNTESTED [W-002]: the Windows STEP picker uses tkinter.filedialog.askopenfilename (filetypes, title); tkinter is installed with the Windows Python and returns a usable path: the logic around the dialog was checked headless on Windows Server 2025 and 2022 (T19, run 11: Cancel copies nothing, a file that is not .step or .stp is skipped with an explanation, a STEP file is copied into the geometry folder, a second STEP file is refused) and a hidden Tk root could be created, updated and destroyed in the CI session (recorded); the native dialog itself opening, accepting a file and cancelling has not been seen | RISK: MEDIUM | VERIFY: on a real Windows desktop, new-project STEP pick opens a native dialog, returns a path, cancel returns None, and the file is copied into the geometry folder (checklist item D4)
    if sys.platform == "win32":
        return _ask_for_step_file_windows()
    raise PipelineError(
        f"No native STEP-file picker is available on this platform "
        f"({sys.platform}). Copy the STEP file into the project's "
        f"geometry folder directly instead."
    )


def pick_and_copy_step_file(geometry_dir: Path) -> None:
    """
    Ask the user to choose a STEP file anywhere on disk, via a native picker,
    and copy it into geometry_dir.

    Deliberately best-effort, the same philosophy this project already
    applies to every convenience layered on top of a step that has already
    succeeded: project creation is complete (folders made, config written)
    before this is ever called, and nothing here - cancelling, picking the
    wrong file type, a folder that already has a STEP file, or a copy
    failure - can undo that or leave the project in a worse state than an
    empty geometry folder. The original fallback (drag or paste a file in
    by hand) remains available in every one of these cases; each one prints
    a short explanation of what happened and why nothing was copied.
    """
    import shutil

    chosen = _ask_for_step_file()
    if chosen is None:
        return

    source = Path(chosen)
    if source.suffix.lower() not in (".step", ".stp"):
        print(f"\n  '{source.name}' is not a .step or .stp file - skipped.")
        print(f"  Copy the correct file into {geometry_dir} yourself.\n")
        return

    existing = [
        p for p in geometry_dir.glob("*")
        if p.suffix.lower() in (".step", ".stp")
    ]
    if existing:
        print(f"\n  {geometry_dir} already has a STEP file "
              f"({existing[0].name}). The pipeline expects exactly one.")
        print(f"  '{source.name}' was NOT copied - remove the existing file "
              f"first if you want to replace it.\n")
        return

    try:
        shutil.copy2(source, geometry_dir / source.name)
    except Exception as exc:  # noqa: BLE001
        print(f"\n  Could not copy '{source.name}' into {geometry_dir}: {exc}")
        print(f"  Copy it yourself instead.\n")
        return

    print(f"\n  Copied {source.name} into {geometry_dir}\n")


def new_project(name: str) -> int:
    """
    Create an empty project, ready for a STEP file.

    Three directories and a configuration file. Doing it by hand is not hard,
    but it is three commands to remember at exactly the point someone is least
    likely to remember them - starting a new part, having not done it for weeks.
    """
    from core import pipeline_config as cfg
    from tagging import fingerprint

    def _ask(question: str, default: str = "") -> str:
        return name

    try:
        slug = ask_valid_name(
            _ask,
            "Name for the new project",
            default=name,
            existing=[p.name for p in PROJECTS_DIR.iterdir() if p.is_dir()]
            if PROJECTS_DIR.is_dir() else [],
            transform=lambda text: fingerprint.normalise_name(text).lower(),
            raw_check=check_project_name_input,
            max_attempts=1,
        )
    except PipelineError as exc:
        print(f"\n  '{name}' cannot be used as a project name: {exc}\n")
        return 1
    except Exception:  # noqa: BLE001
        print(f"\n  '{name}' cannot be used as a project name.\n")
        return 1

    project_dir = PROJECTS_DIR / slug
    if project_dir.exists():
        print(f"\n  A project called {slug} already exists.\n")
        return 1

    problem = check_directory_name(slug)
    if problem is not None:
        raise PipelineError(f"Invalid project name {slug!r}: {problem}.")

    for sub in ("geometry", "tagging", "runs"):
        (project_dir / sub).mkdir(parents=True)

    (project_dir / "project_config.py").write_text(
        f'"""\n'
        f"{slug}\n"
        f"\n"
        f"Settings shared by every run of this part. Anything that changes\n"
        f"between runs belongs in that run's own run_config.py instead.\n"
        f"\n"
        f"Units are {cfg.UNIT_SYSTEM}: lengths in mm, forces in N, stresses and\n"
        f"pressures in MPa.\n"
        f'"""\n'
        f"\n"
        f'PROJECT_NAME = "{slug}"\n'
        f"\n"
        f"DEFAULT_ELEMENT_SIZE = 5.0\n"
        f'"""Fallback element size in mm. Setting up a run suggests one from the\n'
        f'geometry and overrides this, so it rarely matters."""\n'
        f"\n"
        f"CURVATURE_ELEMENTS = 12\n"
        f'"""Elements placed around a full turn of curvature. Higher values\n'
        f'resolve fillets and holes more finely."""\n',
        encoding="utf-8",
    )

    print()
    print(f"  Created projects/{slug}")
    print()
    print("  Next: put ONE STEP file in the geometry folder.")
    # WINDOWS-UNTESTED [W-016]: the hint printed after fea new used the macOS open command, which does not exist on Windows; it now comes from geometry_folder_hint(), which names explorer with backslashes on win32 and open elsewhere: verified headless on Windows Server 2025 and 2022 (T16, run 10: the function returns the explorer form for win32 and for the running OS); the text as printed in a real console is unchecked | RISK: LOW | VERIFY: run fea new on a real Windows desktop and read the printed hint
    print(f"      {geometry_folder_hint(slug)}")
    print()

    pick_and_copy_step_file(project_dir / "geometry")

    print("  Then, from the menu: View geometry, and check the bounding box")
    print("  printed in the terminal matches your part's real size in mm.")
    print()
    return 0


USAGE = """
fea - FEA pipeline

  fea                          interactive menu, nothing to memorise
  fea list                     show projects and runs
  fea new <n>               create an empty project, ready for a STEP file
  fea run <project> [run]      solve and validate (the run must already have a
                               built mesh - use the interactive menu's own
                               "Mesh (Create/Edit)" entry to build one)
  fea view <project> [run]     view geometry, mesh or results
  fea tag <project>            click faces and edges in Gmsh to tag them
  fea tag <project> --list     tag from a coordinate table instead
  fea untag <project> [NAME]   remove a tag, or list them if no name given
  fea setup <project> [run]    build a run configuration by answering questions
  fea converge <project> [run] --sizes 5,4,3,2.5   solve at custom mesh sizes
  fea check <project> [run]    solver determinism self-test

Anything after the project and run is passed straight through, so the
underlying options still work:

  fea run beam run_01 --verbose
  fea view le10 run_01 --results --field U
  fea view le10 --tags
"""


def main(argv: list[str]) -> int:
    if not argv:
        return interactive()

    command = argv[0].lower()
    rest = argv[1:]

    if command in ("-h", "--help", "help"):
        print(USAGE)
        return 0

    if command == "new":
        if not rest:
            print("What should the project be called?  fea new <n>")
            return 1
        return new_project(rest[0])

    if command == "list":
        projects = list_projects()
        if not projects:
            print(f"\nNo projects in {PROJECTS_DIR}\n")
            return 1
        print()
        for project in projects:
            flags = []
            if not has_geometry(project):
                flags.append("no geometry")
            if not has_manifest(project):
                flags.append("not tagged")
            print(f"  {project}" + (f"   [{', '.join(flags)}]" if flags else ""))
            for run in list_runs(project):
                marks = []
                if has_mesh(project, run):
                    marks.append("meshed")
                if has_results(project, run):
                    marks.append("solved")
                print(f"      {run:<16} {', '.join(marks) or 'not run'}")
        print()
        return 0

    if command not in ("run", "view", "tag", "untag", "setup",
                       "converge", "check"):
        print(f"Unknown command '{command}'.")
        print(USAGE)
        return 1

    if not rest:
        print(f"Which project? Try:  fea list\n{USAGE}")
        return 1

    project = resolve_project(rest[0])
    remainder = rest[1:]

    if command == "untag":
        return untag(project, remainder)

    if command == "setup":
        return execute_module("tagging.setup_run", [f"projects/{project}", *remainder])

    if command == "tag":
        # Default to clicking; --list and friends fall through to the table tool.
        if remainder:
            return execute_module("tagging.pick", [f"projects/{project}", *remainder])
        return execute_module("tagging.interactive", [f"projects/{project}"])

    # Separate a run name from pass-through options.
    run = None
    if remainder and not remainder[0].startswith("-"):
        run = remainder[0]
        remainder = remainder[1:]

    if command == "run":
        if run is None:
            runs = list_runs(project)
            if len(runs) != 1:
                print(f"Which run? {project} has: {', '.join(runs) or 'none'}")
                return 1
            run = runs[0]
        return execute("run.py", [f"projects/{project}", run, *remainder])

    if command == "view":
        arguments = [f"projects/{project}"]
        if run:
            arguments.append(run)
        if not remainder:
            remainder = ["--results"] if run else ["--geometry"]
        return execute("view.py", [*arguments, *remainder])

    if command == "converge":
        if run is None:
            runs = list_runs(project)
            if len(runs) != 1:
                print(f"Which run? {project} has: {', '.join(runs) or 'none'}")
                return 1
            run = runs[0]
        return execute_module("tools.convergence",
                              [f"projects/{project}", run, *remainder])

    if command == "check":
        if run is None:
            runs = [r for r in list_runs(project) if has_results(project, r)]
            if len(runs) != 1:
                print(f"Which run? Solved runs: {', '.join(runs) or 'none'}")
                return 1
            run = runs[0]
        return execute_module("tools.check_solver_determinism",
                              [f"projects/{project}", run, *remainder])

    return 1


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except SystemExit:
        raise
    except KeyboardInterrupt:
        print()
        sys.exit(130)
    except BrokenPipeError:
        # Output was piped into something that closed early, such as `head`.
        sys.exit(0)
