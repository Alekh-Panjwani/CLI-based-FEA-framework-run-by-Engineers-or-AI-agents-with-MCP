"""
Single entry point for the pipeline.

Running `fea` with no arguments opens an interactive menu: choose a project,
choose what to do, and it runs. Nothing needs to be memorised, and the virtual
environment is handled by the `fea` wrapper script rather than being something
to remember to activate.

Direct commands remain available for anyone who prefers them, and are what the
menu prints as it goes, so the two are always learnable from each other:

    fea list [--json]
    fea status <project> --json
    fea materials --json
    fea run <project> [run] [--json]
    fea start-run <project> <run> [--accept-resource-risk REASON] [--json]
    fea run-status <project> <run> [--job ID] [--json]
    fea stop-run <project> <run> [--job ID] [--json]
    fea start-study <project> <run> [--sizes a,b[,c] [--force] | --auto [--ratio R] [--max-steps N]] [--watch KIND:TAG,...] [--allow disp=PCT,stress=PCT] [--json]
    fea start-check <project> <run> [--threads N] [--trials N] [--json]
    fea view <project> [run]
    fea tag <project>
    fea check <project> [run] [--json]
    fea summary <project> [run] [--json]
    fea open-report <project> [run]
    fea copy-run <project> <source_run> <new_name> [edit options]
    fea edit-run <project> <run> [edit options] [--allow-stale-results] [--json]
    fea rename-run <project> <run> <new_name>
    fea rename-project <project> <new_name>
    fea delete-run <project> <run> [--yes]
    fea delete-study <project> <run> [--yes]
    fea delete-project <project> [--yes] [--confirm-name NAME]
    fea mcp [--print-config]

Project and run names may be given bare - `beam_cantilever` rather than
`projects/beam_cantilever` - since projects always live in the same place: the workspace
folder (FEA_WORKSPACE, default ../fea_workspace; see core/workspace.py).
"""

import contextlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path, PureWindowsPath
from typing import NamedTuple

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
from core import (check_json, mesh_json, picture_json, prompts, run_json, run_layout, run_lock, study_json, tagging_json,
                  view_json, workspace)
from core.logging_setup import PipelineError
from core.names import ask_valid_name, check_directory_name, check_project_name_input
from tagging import run_record

PROJECT_ROOT = Path(__file__).parent.resolve()
try:
    PROJECTS_DIR = workspace.projects_dir()
except workspace.WorkspaceError as _exc:
    raise SystemExit(str(_exc))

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
    return run_layout.list_runs(PROJECTS_DIR / project)


def has_results(project: str, run: str) -> bool:
    return run_record.run_has_results(run_dir_of(project, run))


def has_mesh(project: str, run: str) -> bool:
    """Whether the run's mesh file exists (what "View the mesh" needs)."""
    from meshing import mesh_run_state
    return mesh_run_state.mesh_file_exists(run_dir_of(project, run))


def mesh_status(project: str, run: str):
    """The run's mesh status - the shared decision of meshing.mesh_run_state;
    no screen in this file decides or words it any other way."""
    from meshing import mesh_run_state
    return mesh_run_state.mesh_status(run_dir_of(project, run))


def has_built_mesh(project: str, run: str) -> bool:
    """Whether "Run an analysis" is offered for this run (see
    mesh_run_state.offers_analysis)."""
    from meshing import mesh_run_state
    return mesh_run_state.offers_analysis(mesh_status(project, run))


def has_geometry(project: str) -> bool:
    geometry = PROJECTS_DIR / project / "geometry"
    return geometry.is_dir() and any(
        p.suffix.lower() in (".step", ".stp") for p in geometry.glob("*")
    )


def has_manifest(project: str) -> bool:
    """Whether at least one run of the project has tags (a tag manifest of its own): what
    "fea list" shows as "not tagged" when it is False."""
    return any(run_layout.manifest_exists(run_dir_of(project, run))
               for run in list_runs(project))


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

def project_path(project: str) -> str:
    """The project's folder as a full path, for the commands the menu runs (read at call time)."""
    return str(PROJECTS_DIR / project)


def _shown(argument: str) -> str:
    """An argument as it is echoed: in double quotes when it holds a space, so it can be pasted."""
    return f'"{argument}"' if any(c.isspace() for c in argument) else argument


def execute(script: str, arguments: list[str]) -> int:
    """Run one of the pipeline scripts, echoing the equivalent command first.

    `fea run ... --json` (run.py with the exact word --json among its arguments) promises ONE JSON
    object on stdout: for that one case no banner is printed and the child's stdout goes through the
    safety net (_relay_run_json). Every other call keeps its banner and its inherited stdout."""
    command = [sys.executable, str(PROJECT_ROOT / script), *arguments]
    printable = " ".join(["python", script, *map(_shown, arguments)])
    if script == "run.py" and "--json" in arguments:
        return _relay_run_json(command, printable)
    print(f"\n  $ {printable}\n", flush=True)  # flushed: the child's output must not come first
    return subprocess.run(command, cwd=str(PROJECT_ROOT)).returncode


def _write_stdout(data: bytes) -> None:
    """Bytes to stdout exactly as given (no newline translation). A stdout that is text only (a test
    double) gets the decoded text."""
    sys.stdout.flush()
    raw = getattr(sys.stdout, "buffer", None)
    if raw is None:
        sys.stdout.write(data.decode("utf-8"))
    else:
        raw.write(data)
    sys.stdout.flush()


def _emit_run_json(body: dict) -> int:
    """Write one `fea run --json` body in the text form of core/run_json.py; returns its exit code."""
    _write_stdout(run_json.dumps(body).encode("ascii"))
    return body["exit_code"]


def _relay_run_json(command: list[str], printable: str) -> int:
    """The safety net of `fea run ... --json` (GM.1.2.b): start run.py with its stdout captured (its
    stderr passes through live) and write ONE JSON object on stdout whatever the child did.

    When the child's stdout is exactly one body of core/run_json.py whose exit_code is the child's
    return code (run_json.read_child_body), those bytes are passed on unchanged and that code is
    returned. Anything else (nothing, stray text, a body that does not match the return code, a child
    ended by a signal): what the child wrote goes to stderr, and the net writes its own body, which is
    ALWAYS status "error" with exit code 1 and child_exit_code = the child's raw return code
    (negative = ended by that signal). The net never writes ok, untrusted or resource_stop, and it
    names no project or run: it only knows that run.py did not deliver."""
    done = subprocess.run(command, cwd=str(PROJECT_ROOT), stdout=subprocess.PIPE)
    data = done.stdout if isinstance(done.stdout, bytes) else b""
    if run_json.read_child_body(data, done.returncode) is not None:
        _write_stdout(data)
        return done.returncode
    if data:
        sys.stderr.write(data.decode("utf-8", errors="replace"))
        sys.stderr.flush()
    # WINDOWS-UNTESTED [W-056]: a negative return code means "ended by that signal" on POSIX only; on Windows a killed child gives a positive code and the message then says "ended with exit code" | RISK: LOW | VERIFY: a Windows run that ends the run.py child of `fea run ... --json` must still give ONE body with status error, exit code 1 and the child's raw code in child_exit_code
    how = (f"was ended by signal {-done.returncode}" if done.returncode < 0
           else f"ended with exit code {done.returncode}")
    return _emit_run_json(run_json.build_body(
        run_json.ERROR, 1,
        f"run.py {how} without writing exactly one JSON body that matches it "
        f"(child_exit_code {done.returncode}); this body says nothing about the run. "
        f"Whatever run.py wrote on stdout was passed to stderr. Command: {printable}",
        child_exit_code=done.returncode))


def _emit_pick_json(body: dict) -> int:
    """Write one `fea tag ... --json` body in the text form of core/tagging_json.py; returns its exit code."""
    _write_stdout(tagging_json.dumps(body).encode("ascii"))
    return body["exit_code"]


def _relay_pick_json(command: list[str], printable: str) -> int:
    """The safety net of `fea tag <project> --list ... --json` (GM.1.2.d): start tagging.pick with its
    stdout captured (its stderr passes through live) and write ONE JSON object on stdout whatever the
    child did. No banner is printed.

    When the child's stdout is exactly one body of core/tagging_json.build_pick_body whose exit_code
    is the child's return code (tagging_json.read_child_pick_body), those bytes are passed on
    unchanged and that code is returned. Anything else: what the child wrote goes to stderr, and the
    net writes its own body, ALWAYS status "error" with exit code 1 and child_exit_code = the child's
    raw return code. The net never writes ok and says nothing about the geometry."""
    done = subprocess.run(command, cwd=str(PROJECT_ROOT), stdout=subprocess.PIPE)
    data = done.stdout if isinstance(done.stdout, bytes) else b""
    if tagging_json.read_child_pick_body(data, done.returncode) is not None:
        _write_stdout(data)
        return done.returncode
    if data:
        sys.stderr.write(data.decode("utf-8", errors="replace"))
        sys.stderr.flush()
    # WINDOWS-UNTESTED [W-059]: a negative return code means "ended by that signal" on POSIX only; on Windows a killed child gives a positive code and the message then says "ended with exit code" | RISK: LOW | VERIFY: a Windows run that ends the tagging.pick child of `fea tag ... --list --json` must still give ONE body with status error, exit code 1 and the child's raw code in child_exit_code
    how = (f"was ended by signal {-done.returncode}" if done.returncode < 0
           else f"ended with exit code {done.returncode}")
    return _emit_pick_json(tagging_json.build_pick_body(
        tagging_json.ERROR, 1,
        f"tagging.pick {how} without writing exactly one JSON body that matches it "
        f"(child_exit_code {done.returncode}); this body says nothing about the geometry. "
        f"Whatever tagging.pick wrote on stdout was passed to stderr. Command: {printable}",
        child_exit_code=done.returncode))


def tag_json_command(words: list[str]) -> int:
    """`fea tag <project> --list [--list-edges] --json` (GM.1.2.d): words = what stands after `tag`
    with the exact word --json taken out. ONE JSON object on stdout on every path, in the body of
    core/tagging_json.build_pick_body (command "tagging.pick").

    No project word, an unknown project or several matches: status unknown_project, exit 1 (as the
    run sibling). Without one of the exact words --list / --list-edges: status usage_error, exit 2,
    and the Gmsh click tool (tagging.interactive) is NOT started. Otherwise tagging.pick is started
    with --json behind the safety net (execute_module -> _relay_pick_json)."""
    build = tagging_json.build_pick_body
    typed = words[0] if words and not words[0].startswith("-") else ""
    reason = None if typed else "no project was given. Try:  fea list"
    project = None
    if typed:
        try:
            project = resolve_project(typed)
        except SystemExit as exc:
            reason = str(exc.code)
    if reason is not None:
        return _emit_pick_json(build(tagging_json.UNKNOWN_PROJECT, 1, reason))
    remainder = words[1:]
    if not any(word in ("--list", "--list-edges") for word in remainder):
        return _emit_pick_json(build(
            tagging_json.USAGE_ERROR, 2,
            "fea tag <project> --json needs --list or --list-edges (the exact words): --json only "
            "lists the geometry. The Gmsh click tool was not started and nothing was written."))
    return execute_module("tagging.pick", [project_path(project), *remainder, "--json"])


def _emit_mesh_json(body: dict) -> int:
    """Write one `fea mesh ... --json` body in the text form of core/mesh_json.py; returns its exit code."""
    _write_stdout(mesh_json.dumps(body).encode("ascii"))
    return body["exit_code"]


def _relay_mesh_json(command: list[str], printable: str) -> int:
    """The safety net of `fea mesh <project> [run] ... --json` (GM.1.2.e): start tools.mesh_cli with
    its stdout captured (its stderr passes through live) and write ONE JSON object on stdout whatever
    the child did. No banner is printed.

    When the child's stdout is exactly one body of core/mesh_json.build_body whose exit_code is the
    child's return code (mesh_json.read_child_body), those bytes are passed on unchanged and that code
    is returned. Anything else (nothing, stray text, a body that does not match the return code, a
    child ended by a signal): what the child wrote goes to stderr, and the net writes its own body,
    ALWAYS status "error" with exit code 1 and child_exit_code = the child's raw return code. The
    net never writes ok or resource_stop: the return code alone (3, 0) establishes nothing about
    the mesh, and no file is read here."""
    done = subprocess.run(command, cwd=str(PROJECT_ROOT), stdout=subprocess.PIPE)
    data = done.stdout if isinstance(done.stdout, bytes) else b""
    if mesh_json.read_child_body(data, done.returncode) is not None:
        _write_stdout(data)
        return done.returncode
    if data:
        sys.stderr.write(data.decode("utf-8", errors="replace"))
        sys.stderr.flush()
    # WINDOWS-UNTESTED [W-060]: a negative return code means "ended by that signal" on POSIX only; on Windows a killed child gives a positive code and the message then says "ended with exit code" | RISK: LOW | VERIFY: a Windows run that ends the tools.mesh_cli child of `fea mesh ... --json` must still give ONE body with status error, exit code 1 and the child's raw code in child_exit_code
    how = (f"was ended by signal {-done.returncode}" if done.returncode < 0
           else f"ended with exit code {done.returncode}")
    return _emit_mesh_json(mesh_json.build_body(
        mesh_json.ERROR, 1,
        f"tools.mesh_cli {how} without writing exactly one JSON body that matches it "
        f"(child_exit_code {done.returncode}); this body says nothing about the mesh: the run's "
        f"mesh may or may not have been replaced. Whatever tools.mesh_cli wrote on stdout was passed "
        f"to stderr. Command: {printable}",
        child_exit_code=done.returncode))


def mesh_json_command(words: list[str]) -> int:
    """`fea mesh <project> [run] [flags] --json` (GM.1.2.e): words = what stands after `mesh` with the
    exact word --json taken out (it may stand anywhere). ONE JSON object on stdout on every path, in
    the body of core/mesh_json.build_body (command "mesh"), with the exit codes of the form without
    --json.

    No project word, an unknown project or several matches: status unknown_project, exit 1. No run
    named and not exactly one run: status ambiguous_run, exit 1. Otherwise tools.mesh_cli is started
    with --json behind the safety net (execute_module -> _relay_mesh_json)."""
    build = mesh_json.build_body
    typed = words[0] if words and not words[0].startswith("-") else ""
    reason = None if typed else "no project was given. Try:  fea list"
    project = None
    if typed:
        try:
            project = resolve_project(typed)
        except SystemExit as exc:
            reason = str(exc.code)
    if reason is not None:
        return _emit_mesh_json(build(mesh_json.UNKNOWN_PROJECT, 1, reason))
    remainder = words[1:]
    run = None
    if remainder and not remainder[0].startswith("-"):
        run, remainder = remainder[0], remainder[1:]
    if run is None:
        runs = list_runs(project)
        if len(runs) != 1:
            return _emit_mesh_json(build(
                mesh_json.AMBIGUOUS_RUN, 1,
                f"Which run? {project} has: {', '.join(runs) or 'none'}", project=project))
        run = runs[0]
    return execute_module("tools.mesh_cli", [project_path(project), run, *remainder, "--json"])


def _emit_study_json(body: dict) -> int:
    """Write one `fea converge ... --json` body in the text form of core/study_json.py; returns its exit code."""
    _write_stdout(study_json.dumps(body).encode("ascii"))
    return body["exit_code"]


def _relay_study_json(command: list[str], printable: str) -> int:
    """The safety net of `fea converge <project> [run] --sizes ... --json` (GM.20.2.b): start
    tools.convergence with its stdout captured (its stderr passes through live) and write ONE JSON
    object on stdout whatever the child did. No banner is printed.

    When the child's stdout is exactly one body of core/study_json.build_body whose exit_code is the
    child's return code (study_json.read_child_body), those bytes are passed on unchanged and that
    code is returned. Anything else: what the child wrote goes to stderr, and the net writes its own
    body, ALWAYS status "error" with exit code 1 and child_exit_code = the child's raw return code.
    The net never writes ok, size_failed or resource_stop, and no file is read here."""
    done = subprocess.run(command, cwd=str(PROJECT_ROOT), stdout=subprocess.PIPE)
    data = done.stdout if isinstance(done.stdout, bytes) else b""
    if study_json.read_child_body(data, done.returncode) is not None:
        _write_stdout(data)
        return done.returncode
    if data:
        sys.stderr.write(data.decode("utf-8", errors="replace"))
        sys.stderr.flush()
    # WINDOWS-UNTESTED [W-083]: a negative return code means "ended by that signal" on POSIX only; on Windows a killed child gives a positive code and the message then says "ended with exit code" | RISK: LOW | VERIFY: a Windows run that ends the tools.convergence child of `fea converge ... --json` must still give ONE body with status error, exit code 1 and the child's raw code in child_exit_code
    how = (f"was ended by signal {-done.returncode}" if done.returncode < 0
           else f"ended with exit code {done.returncode}")
    return _emit_study_json(study_json.build_body(
        study_json.ERROR, 1,
        f"tools.convergence {how} without writing exactly one JSON body that matches it "
        f"(child_exit_code {done.returncode}); this body says nothing about the study: size runs "
        f"may or may not have been built and the study record may or may not have changed. Whatever "
        f"tools.convergence wrote on stdout was passed to stderr. Command: {printable}",
        child_exit_code=done.returncode))


def _relay_check_json(command: list[str], printable: str) -> int:
    """The safety net of `fea check <project> [run] ... --json` (GM.20.2.c3): start
    tools.check_solver_determinism with its stdout captured (its stderr passes through live) and
    write ONE JSON object on stdout whatever the child did. No banner is printed.

    The child's body (check_json.read_child_body) is passed on unchanged with its code. Anything
    else (nothing, a cut-off text, a child ended by a signal): what the child wrote goes to stderr,
    and the net writes check_json.net_body: status "error", exit code 1, child_exit_code."""
    done = subprocess.run(command, cwd=str(PROJECT_ROOT), stdout=subprocess.PIPE)
    data = done.stdout if isinstance(done.stdout, bytes) else b""
    if check_json.read_child_body(data, done.returncode) is not None:
        _write_stdout(data)
        return done.returncode
    if data:
        sys.stderr.write(data.decode("utf-8", errors="replace"))
        sys.stderr.flush()
    # WINDOWS-UNTESTED [W-GM202C3-1]: a negative return code means "ended by that signal" on POSIX only; on Windows a killed child gives a positive code and the message then says "ended with exit code" | RISK: LOW | VERIFY: a Windows run that ends the tools.check_solver_determinism child of `fea check ... --json` must still give ONE body with status error, exit code 1 and the child's raw code in child_exit_code
    how = (f"was ended by signal {-done.returncode}" if done.returncode < 0
           else f"ended with exit code {done.returncode}")
    body = check_json.net_body(
        f"tools.check_solver_determinism {how} without writing exactly one JSON body that matches it "
        f"(child_exit_code {done.returncode}); this body says nothing about the solver: trial solves "
        f"may have been started and a _determinism_trial_* folder may be left in the run. Whatever "
        f"the check wrote on stdout was passed to stderr. Command: {printable}",
        done.returncode)
    _emit_json(body)
    return body["exit_code"]


def converge_json_command(words: list[str]) -> int:
    """`fea converge <project> [run] --sizes a,b[,c] [--force] --json` (GM.20.2.b), and the add
    form `fea converge <project> <run> --watch KIND:TAG,... --json` without --sizes (G6.5.2.d),
    each with the further words of the command: words = what
    stands after `converge` with the exact word --json taken out (it may stand anywhere). ONE JSON
    object on stdout on every path, in the body of core/study_json.build_body (command "converge"),
    with the exit codes of the form without --json.

    No project word, an unknown project or several matches: status unknown_project, exit 1. No run
    named and not exactly one run: status ambiguous_run, exit 1. Otherwise tools.convergence is
    started with --json behind the safety net (execute_module -> _relay_study_json)."""
    build = study_json.build_body
    typed = words[0] if words and not words[0].startswith("-") else ""
    reason = None if typed else "no project was given. Try:  fea list"
    project = None
    if typed:
        try:
            project = resolve_project(typed)
        except SystemExit as exc:
            reason = str(exc.code)
    if reason is not None:
        return _emit_study_json(build(study_json.UNKNOWN_PROJECT, 1, reason))
    remainder = words[1:]
    run = None
    if remainder and not remainder[0].startswith("-"):
        run, remainder = remainder[0], remainder[1:]
    if run is None:
        runs = list_runs(project)
        if len(runs) != 1:
            return _emit_study_json(build(
                study_json.AMBIGUOUS_RUN, 1,
                f"Which run? {project} has: {', '.join(runs) or 'none'}", project=project))
        run = runs[0]
    return execute_module("tools.convergence", [project_path(project), run, *remainder, "--json"])


def setup_json_command(words: list[str]) -> int:
    """`fea setup <project> <run> --config FILE|- [--no-physical-defaults] --json` (words = what
    stands after `setup`, without --json). The body is built by tagging.setup_run in a child
    process (schema: tagging.setup_config.json_body); the child gets this process's standard
    input (`--config -`) and stdout, and no banner is printed. What cli.py refuses itself (no
    project word, a word that is not a project) is one body of the same keys: status
    "usage_error" (exit 2) or "error" (exit 1).

    With --json the project word is taken EXACTLY: the full name of a listed project, or the
    absolute path of that project's folder in the projects folder (the form the MCP tool
    setup_run passes: the folder its name guard checked). The matching by prefix or substring of
    resolve_project is not used here, so a machine never writes into a project it did not name."""
    from tagging import setup_config
    body = None
    if not words or words[0].startswith("-"):
        body = setup_config.json_body(
            "usage_error", "Which project? fea setup <project> <run> --config FILE.json --json")
    else:
        word = words[0]
        # WINDOWS-UNTESTED [W-MCP-006]: the folder form of the project word is held against the projects folder with os.path.isabs and os.path.realpath; drive letters in another case and short (8.3) names are assumed to compare equal after realpath | RISK: LOW | VERIFY: a Windows run of the setup rows of T8 that pass the project folder must show status written, and a folder of the same name outside the projects folder status error
        project = Path(word).name if os.path.isabs(word) else word
        listed = list_projects()
        exact = project in listed and (
            not os.path.isabs(word)
            or os.path.realpath(word) == os.path.realpath(PROJECTS_DIR / project))
        if not exact:
            body = setup_config.json_body(
                "error", f"No project named {word!r}: with --json the exact, full name of a project "
                         f"(or the path of its folder in {PROJECTS_DIR}) is needed. "
                         f"Available: {', '.join(listed) or 'none'}")
    if body is not None:
        sys.stdout.write(setup_config.json_text(body))
        return body["exit_code"]
    command = [sys.executable, "-m", "tagging.setup_run", project_path(project), *words[1:], "--json"]
    return subprocess.run(command, cwd=str(PROJECT_ROOT)).returncode


VIEW_SCRIPT = "view.py"     # the script of `fea view` (execute() gets the same name from its callers)


def view_json_command(words: list[str]) -> int:
    """`fea view <project> <run> --report [--fields F] [--increment N] [--scale S]
    [--no-undeformed] --json` (GM.3.2.b): words = what stands after `view` with the exact word
    --json taken out (it may stand anywhere). ONE JSON object on stdout on every path, in the body
    of core/view_json.build_body (command "view"), with the exit codes of the form without --json
    (0, 1, 2). No banner is printed and no web browser is opened.

    No project word, an unknown project or several matches: status unknown_project, exit 1 (as
    the mesh sibling). Otherwise view.py is started with --json: it builds the body itself, and
    it refuses every route but --report as usage_error (exit 2) before any window. The child
    gets this process's stdout; a child that a signal ends writes no body.

    THE PICTURE DOOR (GM.20.2.c1): with the exact word --picture among the words the command is
    `fea view-picture <project> <run> --field F --json` (main adds the word) and every body, the
    refusal made here included, is the body of core/picture_json.build_body (other keys and the
    command word "view-picture"). view.py decides everything else of that door before any window."""
    picture = picture_json.OPTION in words
    typed = words[0] if words and not words[0].startswith("-") else ""
    reason = None if typed else "no project was given. Try:  fea list"
    project = None
    if typed:
        try:
            project = resolve_project(typed)
        except SystemExit as exc:
            reason = str(exc.code)
    if reason is not None:
        if picture:
            body = picture_json.build_body(picture_json.UNKNOWN_PROJECT, reason)
            _write_stdout(picture_json.dumps(body).encode("ascii"))
            return body["exit_code"]
        body = view_json.build_body(view_json.UNKNOWN_PROJECT, reason)
        _write_stdout(view_json.dumps(body).encode("ascii"))
        return body["exit_code"]
    command = [sys.executable, str(PROJECT_ROOT / VIEW_SCRIPT), project_path(project), *words[1:], "--json"]
    return subprocess.run(command, cwd=str(PROJECT_ROOT)).returncode


JOB_COMMANDS = ("start-run", "run-status", "stop-run", "start-study", "start-check")
JOB_USAGE = {
    "start-run": "Usage:  fea start-run <project> <run> [--accept-resource-risk REASON] [--json]",
    "run-status": "Usage:  fea run-status <project> <run> [--job ID] [--json]",
    "stop-run": "Usage:  fea stop-run <project> <run> [--job ID] [--json]",
    "start-study": ("Usage:  fea start-study <project> <run> [--sizes a,b[,c] [--force] | --auto [--ratio R] "
                    "[--max-steps N]] [--watch KIND:TAG,...] [--allow disp=PCT,stress=PCT] [--json]"),
    "start-check": "Usage:  fea start-check <project> <run> [--threads N] [--trials N] [--json]",
}


def job_command(door: str, words: list[str], *, give_body: bool = False):
    """`fea start-run`, `fea run-status` and `fea stop-run` (GM.4.2.b; core/run_job.py): a run as a
    background job. door = the command word; words = what stands after it. Returns the exit code, which is
    the body's (core/job_json.py: the three tables of status words and codes).

    Project and run are BOTH needed and nothing is guessed. The project word is matched as
    everywhere (name, unique prefix, unique substring); the run by its exact name. `--job ID`
    (run-status, stop-run): the call is answered only when ID is the run's current job, else
    other_job. `--accept-resource-risk REASON` (start-run only, may be repeated) is handed to the
    job's `fea run` as it stands. With the exact word --json (anywhere) ONE JSON object is written
    on stdout on every path and nothing else; without it the same facts are printed as text.
    start-run returns at once: the job is a process of its own that goes on when this terminal
    ends. run-status starts nothing and writes nothing.

    `fea start-study <project> <run> [--sizes a,b[,c] [--force] | --auto [--ratio R] [--max-steps
    N]] [--watch KIND:TAG,...] [--allow disp=PCT,stress=PCT]` (GM.20.2.b2; the words after --force
    since G6.5.2.g): the convergence study of the run as the run's background job. The door takes
    the words of `fea converge` by their exact names only (no abbreviation, which converge's own
    parser takes); each of --sizes, --watch, --allow, --ratio and --max-steps needs a value (`--x V`
    or `--x=V`; the next word is the value, whatever it begins with), and at least one of --sizes,
    --watch and --auto must be given. It judges nothing else: each value goes unchanged to the job,
    which is `fea converge <project> <run> [--sizes=<text>] [--force] [the other words in the order
    typed: --watch=<v>, --allow=<v>, --auto, --ratio=<v>, --max-steps=<v>] --json`: each value is
    ONE word joined to its option's name (GM.20.2.b3), so a text that begins with a minus sign is
    read as that value by the study and gets the study's own refusal; every combination and every
    value is judged by the study (its refusal arrives through run-status, as for --sizes). A job
    of --sizes [--force] alone has exactly the words it had before G6.5.2.g. The job record keeps
    the sizes text and, each only when given, watch, allow (the typed texts), auto, ratio and
    max_steps (run_job.start). Its status words and codes are those of start-run. run-status and
    stop-run read and end that job as they do a run's. A door this function does not know is an
    error (ValueError), never a stop.

    `fea start-check <project> <run> [--threads N] [--trials N]` (GM.20.2.c4): the determinism
    check as the run's background job, `fea check ... --json` with only the words given. N is a
    whole number of 1 or more; --threads above the pipeline setting is refused, and so are --sweep
    and --unpinned (this door makes no resource check).

    give_body=True (the menu's entries of a background run, GM.4.3.b1, through job_body): the
    same words, the same rules and the same body on every path; the body is RETURNED and nothing
    is printed, so the menu words its own screen and holds no rule of its own."""
    import re
    from core import job_json, pipeline_config, run_job
    if door not in JOB_USAGE:
        raise ValueError(f"job_command: {door!r} is no job command ({', '.join(JOB_USAGE)})")
    as_json = "--json" in words
    words = [word for word in words if word != "--json"]
    positional, accept, job, fault, sizes, force = [], [], None, None, None, False
    typed, given = [], {}                       # start-study (G6.5.2.g): the job's words after --sizes and
    #                                             --force, in the order typed; the record keys of run_job.start
    counts = {}                                 # start-check: the option -> its number
    at = 0
    while at < len(words) and fault is None:
        word, value = words[at], None
        name, joined, text = word.partition("=")
        if name == "--job" and door in ("run-status", "stop-run"):
            value = text if joined else (words[at + 1] if at + 1 < len(words) else None)
            if value is None or run_job.JOB_ID.fullmatch(value) is None:
                fault = f"--job needs a job id as start-run gave it (job-YYYYMMDD-HHMMSS-xxxxxx), got {value!r}."
            job = value
        elif name == "--accept-resource-risk" and door == "start-run":
            value = text if joined else (words[at + 1] if at + 1 < len(words) else None)
            if not value or value.startswith("-"):
                fault = "--accept-resource-risk needs the reason word of the stop to accept."
            accept.append(value)
        elif name == "--sizes" and door == "start-study":
            value = text if joined else (words[at + 1] if at + 1 < len(words) else None)
            if not value:
                fault = "--sizes needs the element sizes of the study, e.g. --sizes 5,4"
            sizes = value
        elif word == "--force" and door == "start-study":
            force = True
        elif name in ("--watch", "--allow", "--ratio", "--max-steps") and door == "start-study":
            # G6.5.2.g: the exact name only; the value goes to the study unchanged, joined to its name
            value = text if joined else (words[at + 1] if at + 1 < len(words) else None)
            if not value:
                fault = f"{name} needs a value (fea start-study hands it to the study as {name}=<value>)."
            else:
                typed.append(f"{name}={value}")
                key = name[2:].replace("-", "_")
                if key in ("watch", "allow"):
                    given.setdefault(key, []).append(value)
                else:
                    given[key] = value                  # the study reads the last one typed
        elif word == "--auto" and door == "start-study":
            typed.append(word)
            given["auto"] = True
        elif name in ("--threads", "--trials") and door == "start-check":
            value = text if joined else (words[at + 1] if at + 1 < len(words) else None)
            if value is None or not re.fullmatch("[0-9]{1,9}", value) or int(value) < 1:
                fault = f"{name} needs a whole number of 1 or more, got {value!r}."
            elif name == "--threads" and int(value) > pipeline_config.CCX_NUM_THREADS:
                fault = (f"--threads {value} is above the pipeline setting CCX_NUM_THREADS "
                         f"({pipeline_config.CCX_NUM_THREADS}); a background check does not go above it.")
            else:
                counts[name] = str(int(value))
        elif name in ("--sweep", "--unpinned") and door == "start-check":
            fault = (f"fea start-check does not take {name}: use the foreground command `fea check` "
                     f"for it (a background check makes no resource check).")
        elif word.startswith("-"):
            fault = f"fea {door} does not take the option {word!r}."
        else:
            positional.append(word)
        at += 1 if (value is None or joined) else 2
    if fault is None and len(positional) != 2:
        fault = f"fea {door} needs exactly <project> and <run>."
    if fault is None and door == "start-study" and sizes is None and "watch" not in given \
            and "auto" not in given:
        fault = ("fea start-study needs --sizes a,b[,c] (the element sizes of the study, mm), --watch "
                 "KIND:TAG,... (alone: adds watched quantities to the finished study) or --auto "
                 "(refines until settled).")

    def answer(body: dict):
        if give_body:
            return body
        if as_json:
            _write_stdout(job_json.dumps(body).encode("ascii"))
            return body["exit_code"]
        print(f"\n  {door}: {body['status']}" + (f"   ({body['job']})" if body["job"] else ""))
        print(f"  {body['message']}")
        if body["status"] == job_json.USAGE_ERROR:
            print(JOB_USAGE[door])
        for line in body["log_tail"] or []:
            print(f"      {line}")
        print()
        return body["exit_code"]

    if fault is not None:
        return answer(job_json.build_body(door, job_json.USAGE_ERROR, fault))
    try:
        project = resolve_project(positional[0])
    except SystemExit as exc:
        return answer(job_json.build_body(door, job_json.UNKNOWN_PROJECT, str(exc.code)))
    project_dir, run = PROJECTS_DIR / project, positional[1]
    try:
        run_layout.require_existing_run(project_dir, run)
    except PipelineError as exc:
        return answer(job_json.build_body(door, job_json.UNKNOWN_RUN, str(exc), project=project))
    try:
        if door == "start-run":
            # The job is `fea run <project> <run> --json`, with the override words handed on.
            run_words = ["run", project, run]
            for reason in accept:
                run_words += ["--accept-resource-risk", reason]
            body = run_job.start(project_dir, run, [*run_words, "--json"])
        elif door == "start-study":
            # G8.2.2.c: a run with a load history is refused AT ONCE (status error, exit 1, the one
            # line of the study's guard), before any job record exists: a study meshes and solves
            # one final state per size and does not read a load history in this version.
            from solving import analysis_options
            if analysis_options.run_has_history(run_layout.run_root(project_dir, run)):
                from tools.convergence import DOOR_CONVERGE
                analysis_options.refuse_unless_static(run_layout.run_root(project_dir, run),
                                                      DOOR_CONVERGE, f"{project}/{run}")
            # The job is `fea converge <project> <run> [--sizes=<text>] [--force] [the other words
            # as typed] --json`: each value as typed, joined to its option in ONE word (a text that
            # begins with "-" would be read as an option in the two-word form); every check of the
            # words is the study's own.
            study_words = ["converge", project, run]
            if sizes is not None:
                study_words.append(f"--sizes={sizes}")
            if force:
                study_words.append("--force")
            body = run_job.start(project_dir, run, [*study_words, *typed, "--json"],
                                 kind=run_job.KIND_STUDY, sizes=sizes, study=given)
        elif door == "run-status":
            body = run_job.status(project_dir, run, job)
        elif door == "stop-run":
            body = run_job.stop(project_dir, run, job)
        elif door == "start-check":
            # G5.2.2.e round 2 (R2-2): a buckling run gets the check's buckling line (status
            # error, exit 1) BEFORE run_job.start looks for the solver input, whose refusal would
            # say "solve it first (`fea run ...`)", advice that never leads to a check of a buckling
            # run (the check refuses every run that is not static).
            # G8.2.2.c: a run with a load history likewise (the line of history_line), before the
            # marker and solver-input refusals of run_job.start ("solve it first").
            from solving import analysis_options
            if (analysis_options.is_buckling_run(run_layout.run_root(project_dir, run))
                    or analysis_options.run_has_history(run_layout.run_root(project_dir, run))):
                from tools.check_solver_determinism import DOOR_CHECK
                analysis_options.refuse_unless_static(run_layout.run_root(project_dir, run), DOOR_CHECK,
                                                      f"{project}/{run}")
            check_words = ["check", project, run]
            for option in ("--threads", "--trials"):
                if option in counts:
                    check_words += [option, counts[option]]
            body = run_job.start(project_dir, run, [*check_words, "--json"], kind=run_job.KIND_CHECK)
        else:
            raise ValueError(f"job_command: no branch for {door!r}")
    except Exception as exc:  # noqa: BLE001 - ONE body on every path; the fault is named, never guessed away
        text = str(exc) if isinstance(exc, PipelineError) else f"UNEXPECTED ERROR: {type(exc).__name__}: {exc}"
        body = job_json.build_body(door, job_json.ERROR, text, project=project, run=run)
    return answer(body)


def job_body(door: str, project: str, run: str, *words: str) -> dict:
    """What `fea <door> <project> <run> [words]` answers, as its body (core/job_json.py): the
    menu's entries of a background job call the command a person would type, job_command, and word
    their screen from its body (GM.4.3.b1). words: only for start-study, the words of that command
    (the menu gives its --sizes=<text> word, GM.20.3.b1, then one --watch=<item> word per watched
    item and one --allow=<item> word per limit it hands on, G6.5.3.c); the other entries add none."""
    return job_command(door, [project, run, *words], give_body=True)


def release_job_lock(argv: list[str]) -> None:
    """The last act of this process on EVERY way out when it is the LEADING process of a
    background job (GM.20.2.b2, round 2): the job's lock is removed when no child of this process
    ever adopted it (a child that ended before its first act on the run: a word its parser
    rejects, a refusal before the lock, an import error, a kill; or an answer this process gave
    itself before it started a child). core.run_lock.release_unadopted holds the rule: only a
    lock that holds the job's token AND whose holder is this process. Without the token in the
    environment (every command at a terminal) nothing is read and nothing is done. The run folder
    comes from the job's own words, `run|converge|check <project> <run> ...` as job_command above
    builds them (the project by its full name, the run by its exact name); words of another form
    name no run folder and nothing is done. Never raises: how the job ended is never masked."""
    if not os.environ.get(run_lock.TOKEN_ENV):
        return
    try:
        if len(argv) < 3 or argv[1].startswith("-") or argv[2].startswith("-"):
            return
        run_lock.release_unadopted(run_layout.run_root(PROJECTS_DIR / argv[1], argv[2]))
    except Exception:  # noqa: BLE001 - the last act of a job's leader; its exit code stands
        pass


def execute_module(module: str, arguments: list[str]) -> int:
    command = [sys.executable, "-m", module, *arguments]
    printable = " ".join(["python", "-m", module, *map(_shown, arguments)])
    # `fea tag <project> --list ... --json` (tagging.pick with the exact word --json) promises ONE JSON
    # object on stdout: for that one case no banner is printed and the child's stdout goes through the
    # safety net (_relay_pick_json), as `fea run ... --json` does in execute(). GM.1.2.d.
    if module == "tagging.pick" and "--json" in arguments:
        return _relay_pick_json(command, printable)
    # `fea mesh ... --json` (tools.mesh_cli with the exact word --json): the same promise and the same
    # treatment, through _relay_mesh_json. GM.1.2.e.
    if module == "tools.mesh_cli" and "--json" in arguments:
        return _relay_mesh_json(command, printable)
    # `fea converge ... --json` (tools.convergence with the exact word --json): the same promise and
    # the same treatment, through _relay_study_json. GM.20.2.b.
    if module == "tools.convergence" and "--json" in arguments:
        return _relay_study_json(command, printable)
    # `fea check ... --json` (tools.check_solver_determinism with the exact word --json): the same
    # promise and the same treatment, through _relay_check_json. GM.20.2.c3.
    if module == "tools.check_solver_determinism" and "--json" in arguments:
        return _relay_check_json(command, printable)
    # `fea reaction ... --json` promises PURE JSON on stdout (it is piped into a parser), so this one
    # command prints no banner when --json is given. Every other command keeps its banner as before.
    # `fea presolve-check <unknown project> <run>` hands the resolver's message to the tool with the internal
    # --project-error flag; the tool prints that error itself (status line and note), so the banner, which
    # would echo the flag and the same multi-line text, is left out. Scoped to this one tool.
    quiet = (module in ("tools.reaction_probe", "tools.presolve_check")
             and "--json" in arguments) or \
            (module == "tools.presolve_check" and "--project-error" in arguments)
    if not quiet:
        print(f"\n  $ {printable}\n", flush=True)
    return subprocess.run(command, cwd=str(PROJECT_ROOT)).returncode


# --------------------------------------------------------------------------- #
# Interactive menu
# --------------------------------------------------------------------------- #

def choose(prompt: str, options: list[tuple[str, str]], *,
           show_back: bool = True, chain: bool = False,
           headings: dict[str, str] | None = None) -> str | None:
    """
    Present a numbered menu and return the chosen key.

    Args:
        prompt: Heading shown above the options.
        options: List of (key, label) pairs.
        show_back: False on the main menu, where only "/q quit" is shown.
        chain: True when the menu is one question of a chain: back then raises
            prompts.GoBack and quit raises prompts.ChainCancelled.
        headings: Optional group headings: option key -> heading line printed above
            that option (not selectable, numbering continues).

    Returns:
        The chosen key, or None if the user went back. Quit leaves the
        program (exit code 0). The reading rules live in core.prompts.
    """
    if headings:
        return prompts.choose(prompt, options, show_back=show_back, chain=chain,
                              headings=headings)
    return prompts.choose(prompt, options, show_back=show_back, chain=chain)


def choose_with_default(prompt: str, options: list[tuple[str, str]],
                        default_index: int = 1) -> str:
    """
    Numbered menu where bare Enter accepts the shown default, for use inside a
    linear multi-step wizard (choose()'s blank-means-back is wrong there: a
    blank answer partway through would silently discard every earlier answer).

    Never returns None: "/b" or "b" raises prompts.GoBack, "/q" or "q" raises
    prompts.ChainCancelled; an invalid answer re-prompts.
    """
    return prompts.choose_with_default(prompt, options, default_index)


def run_dir_of(project: str, run: str) -> Path:
    return run_layout.run_root(PROJECTS_DIR / project, run)


# What `fea summary` and its --json form say of a run that has no run_summary.txt (G-H.14.2.a). It
# states the rule only: the code cannot see WHY the file is absent (never run, killed, write failed).
NO_SUMMARY_TEXT = ("has no run_summary.txt (the file is removed when a run is started and written "
                   "when that run ends).")


def has_summary(project: str, run: str) -> bool:
    """Whether the run has a run_summary.txt (run.py removes it when it starts a run and writes it
    when that run ends)."""
    return run_layout.summary_file(run_dir_of(project, run)).is_file()


def has_report(project: str, run: str) -> bool:
    """Whether the run has a saved HTML report (report_<run>.html) AND the marker of a run not
    completed does not stand (the one rule: run_record.run_has_report)."""
    return run_record.run_has_report(run_dir_of(project, run), run)


def run_marks(project: str, run: str) -> list[str]:
    """The state words shown beside a run in every listing (fea list and the menus)."""
    marks = []
    if has_mesh(project, run):
        marks.append("meshed")
    if has_results(project, run):
        marks.append("solved")
    if has_summary(project, run):
        marks.append("summary")
    if has_report(project, run):
        marks.append("report")
    return marks


def show_run_summary(project: str, run: str) -> bool:
    """Print the run's run_summary.txt. False (with a message) when there is none.
    Non-interactive: the menu entry "Run Summary" calls exactly this.
    G8.2.2.c: on a run with a load history, a run_summary.txt with no marker of a run not completed
    beside it is refused with the one line (history_summary_refusal); False."""
    path = run_layout.summary_file(run_dir_of(project, run))
    if not path.is_file():
        print(f"\n  {project}/{run} {NO_SUMMARY_TEXT}\n")
        return False
    refusal = history_summary_refusal(project, run)
    if refusal is not None:
        print(f"\n  {refusal}\n")
        return False
    print()
    print(path.read_text(encoding="utf-8").rstrip())
    print(f"\n  File: {path}\n")
    return True


DOOR_SUMMARY = "the run summary (Run Summary, fea summary)"
"""G8.2.2.c: the door's words in the one line of a run with a load history (history_summary_refusal)."""


def history_summary_refusal(project: str, run: str) -> str | None:
    """G8.2.2.c: the one line of solving.analysis_options.history_line when the run has a load
    history and its run_summary.txt stands WITHOUT the marker of a run not completed
    (run_layout.solve_failed_file) beside it: such a file would be the summary of one final state.
    None otherwise: with the marker the file is the record of a start that was refused or stopped
    (the start of a load history ends at its refusal, G8.2.2.b K-6) and is shown as it is; a run
    without a load history is shown as before. Called only when run_summary.txt stands, so a run
    with no file keeps its no_summary answer."""
    from solving import analysis_options
    run_dir = run_dir_of(project, run)
    if run_layout.solve_failed_file(run_layout.results_dir(run_dir)).exists():
        return None
    return analysis_options.history_refusal(run_dir, DOOR_SUMMARY, f"{project}/{run}")


def _emit_json(body: dict) -> None:
    """The one JSON object a --json command writes: all of stdout, nothing before or after."""
    print(json.dumps(body, indent=2, ensure_ascii=False))


def run_type_keys(project: str, run: str) -> dict:
    """G5.1.2.d3: the analysis type of one run as the two keys of a listing: `analysis_type` = the
    word solving.analysis_options.run_analysis_type gives (the ONE reader: "static", "modal", or a
    word no door knows, as the file holds it), or null when that reader raised; and
    `analysis_type_error` = null, or "<ExceptionType>: <text>" of what it raised. The ONE place the
    listings read a run's type (`fea list`, `fea list --json`, `fea status --json` through
    _project_entry). The reader IMPORTS the run's run_config.py (the code of the file runs): what it
    prints through sys.stdout goes to sys.stderr, and an Exception or a SystemExit of it (never a
    KeyboardInterrupt) is caught here, so one run whose file cannot be read or exits never ends the
    listing of the others and is never called static."""
    from solving.analysis_options import run_analysis_type
    try:
        with contextlib.redirect_stdout(sys.stderr):
            word = run_analysis_type(run_dir_of(project, run))
    except (Exception, SystemExit) as exc:
        return {"analysis_type": None, "analysis_type_error": f"{type(exc).__name__}: {exc}"}
    return {"analysis_type": word, "analysis_type_error": None}


def run_type_suffix(keys: dict) -> str:
    """What the human `fea list` adds after a run's marks (G5.1.2.d3): nothing for a static run (its
    line is as before), `   [<word>]` for any other word, `   [analysis type unreadable]` when the
    type could not be read (run_type_keys)."""
    word = keys["analysis_type"]
    if word is None:
        return "   [analysis type unreadable]"
    return "" if word == "static" else f"   [{word}]"


def _project_entry(name: str) -> dict:
    """One project's entry {name, has_geometry, has_manifest, runs: [{name, marks, analysis_type,
    analysis_type_error}]}. The ONE place it is built: list_json (`fea list --json`) and status_json
    (`fea status <project> --json`) both call it, so the two bodies cannot disagree on these keys.
    The two type keys come from run_type_keys (each run's run_config.py is imported)."""
    return {
        "name": name,
        "has_geometry": has_geometry(name),
        "has_manifest": has_manifest(name),
        "runs": [{"name": run, "marks": run_marks(name, run), **run_type_keys(name, run)}
                 for run in list_runs(name)],
    }


def list_json() -> tuple[dict, int]:
    """`fea list --json`: the body and exit code of the same listing `fea list` prints.

    Body (ONE object on stdout, nothing else):
        command        "list"
        status         "ok" (exit 0) | "no_projects" (exit 1)
        exit_code      the process exit code
        read_only      true (a listing changes nothing)
        error          only when status is "no_projects": the message (absent when ok)
        projects_dir   the projects folder
        projects       [{name, has_geometry, has_manifest,
                         runs: [{name, marks, analysis_type, analysis_type_error}]}]
                       marks = the words the human list prints after
                       the run name ("meshed", "solved", "summary", "report"; [] = "not run")
                       analysis_type = the run's analysis type word ("static", "modal", or the
                       word its run_config.py holds, as it stands), null when it could not be
                       read; analysis_type_error = null, or "<ExceptionType>: <text>" (run_type_keys)
    Built from the same helpers as the human listing (list_projects, has_geometry, has_manifest,
    list_runs, run_marks, run_type_keys). Only the exact word --json selects it; any other flag is
    ignored as before. The command IMPORTS every run's run_config.py (the code of the file runs; its
    prints go to stderr; one that raises or exits gives that run analysis_type null, the listing
    goes on and status stays "ok").
    """
    projects = [_project_entry(name) for name in list_projects()]
    code = 0 if projects else 1
    body = {"command": "list", "status": "ok" if projects else "no_projects", "exit_code": code,
            "read_only": True, "projects_dir": str(PROJECTS_DIR), "projects": projects}
    if not projects:
        body["error"] = f"No projects in {PROJECTS_DIR}"
    return body, code


STATUS_EXIT_CODES = {"ok": 0, "unknown_project": 1, "usage_error": 2, "error": 1}
# Status word -> exit code of `fea status <project> --json` (status_json): the ONE table. The
# body's exit_code and the code cli.main returns are both read from it.


def _status_body(status: str, message: str | None, project: dict | None = None) -> dict:
    """A body of `fea status`: the same six keys in every status (schema: status_json)."""
    return {"command": "status", "status": status, "exit_code": STATUS_EXIT_CODES[status],
            "read_only": True, "message": message, "project": project}


def _status_mesh_keys(project: str, run: str) -> dict:
    """The five mesh_ keys of one run in the body of `fea status` (schema: status_json): what
    mesh_status(project, run) returns, passed on unchanged. When that call raises anything (an
    Exception or a SystemExit, never a KeyboardInterrupt) nothing is guessed: mesh_error holds
    "<ExceptionType>: <text>" and the other four keys are null."""
    try:
        found = mesh_status(project, run)
    except (Exception, SystemExit) as exc:
        return {"mesh_state": None, "mesh_reason": None, "mesh_previous": None,
                "mesh_before_build": None, "mesh_error": f"{type(exc).__name__}: {exc}"}
    return {"mesh_state": found.state, "mesh_reason": found.reason, "mesh_previous": found.previous,
            "mesh_before_build": found.before_build, "mesh_error": None}


def _status_build(words: list[str]) -> dict:
    """The body of `fea status` for the words after `status` (schema: status_json). Called by
    status_json only, inside its stdout guard and its net."""
    options = [word for word in words if word.startswith("-")]
    plain = [word for word in words if not word.startswith("-")]
    unknown = [word for word in options if word != "--json"]
    if unknown:
        return _status_body("usage_error", f"unknown option {unknown[0]!r}. Usage: fea status <project> --json")
    if not options:
        return _status_body("usage_error", "the word --json is required (fea status has no other form). "
                                           "Usage: fea status <project> --json")
    if not plain or not plain[0]:
        return _status_body("usage_error", "no project was given. Usage: fea status <project> --json")
    if len(plain) > 1:
        return _status_body("usage_error", f"one project word is taken, {len(plain)} were given "
                                           f"({', '.join(repr(word) for word in plain)}). "
                                           f"Usage: fea status <project> --json")
    try:
        name = resolve_project(plain[0])
    except SystemExit as exc:
        return _status_body("unknown_project", str(exc.code))
    entry = _project_entry(name)
    for run in entry["runs"]:
        run.update(_status_mesh_keys(name, run["name"]))
    return _status_body("ok", None, entry)


def status_json(words: list[str]) -> tuple[dict, int]:
    """`fea status <project> --json`: the body and the exit code for ONE project.

    words = the words after `status`. The word --json is REQUIRED (the command has no other form) and
    may stand before or after the project word.

    Body: the same six keys in every status.
        command    "status"
        status     "ok" (exit 0) | "unknown_project" (exit 1) | "usage_error" (exit 2) | "error" (exit 1):
                   the table STATUS_EXIT_CODES. "ok" means the project was found and its runs are
                   listed; it does NOT mean that the mesh state of every run was established (a run
                   can carry mesh_state null with mesh_error, see below).
                   "usage_error": no project word (or an empty one), a second plain word, an option
                   other than --json, or no --json. DIFFERENT from the --json forms of run, mesh,
                   tag --list and summary, which answer a MISSING project word with unknown_project
                   (exit 1): here it is usage_error (exit 2).
                   "unknown_project": the project word names no project or several; message is the
                   text of resolve_project (a bare name, a unique prefix or a unique substring is
                   accepted, as resolve_project does it; of a path only its last part is read; the
                   folder it points to is not). A word whose last part is empty
                   matches every project: `ok` for the project of a one-project workspace,
                   `unknown_project` with several.
                   "error": anything else that was raised while the body was built (an Exception or a
                   SystemExit); message is "<ExceptionType>: <text>".
        exit_code  the exit code (cli.main returns the same number)
        read_only  always true. It means: the code of this command creates, changes or deletes no file.
                   It does NOT mean that no code of the project runs: EVERY run's run_config.py is
                   imported once to read its analysis type (run_type_keys, G5.1.2.d3; the code of
                   the file runs). Besides, only for a run that has a mesh
                   record (mesh/mesh_state.json) with a mesh file and no stop record can mesh_status
                   call the mesh currency check (meshing.mesh_state.check_mesh_current). Unless that
                   check ends earlier, it IMPORTS that run's run_config.py by path (the code of the
                   file runs; core.config_loader.load_config_module). After that, unless it ends
                   earlier, it reads project_config.py as text and EXECUTES that text as Python source,
                   but only when the mesh record's mesher_type is not "hex" and the record of the
                   mesh's inputs (mesh/mesh.mesh_inputs.json) holds a curvature_elements value that is
                   not null. What an executed configuration file does is not this command's and this
                   key says nothing about it.
        message    null when status is ok; otherwise a text that is not empty
        project    null unless status is ok. Then ONE OBJECT (DIFFERENT from the --json bodies of
                   summary, run and mesh, where the key `project` is the project name as a text, or
                   null):
            name, has_geometry, has_manifest, runs: [{name, marks}]
                   the entry `fea list --json` gives for this project, built by the same call
                   (_project_entry). name is the RESOLVED project name. marks is a list of the words
                   run_marks gives, each a test that a file exists, no file is opened:
                   "meshed" = the run's mesh file (mesh/mesh.msh) is a file, also when that mesh is
                   STOPPED, STALE or was never checked; "solved" = at least one results/raw/*.frd
                   exists AND the marker of a run not completed (results/SOLVE_FAILED.txt) does not
                   stand: a solve that completed, not one that failed, was ended, was refused
                   before its solve, or is still running; "summary" = the run's run_summary.txt is a
                   file; "report" = the run's saved HTML report is a file AND that marker does not
                   stand.
            right after marks, on each run, the two keys of its analysis type (run_type_keys, the
            same call as `fea list --json`; G5.1.2.d3):
            analysis_type      "static", "modal", or the type word the run's run_config.py holds,
                               as it stands (never mapped to "static"); null when the type could
                               not be read (the file is missing, cannot be imported, raises or
                               exits; ANALYSIS is no dictionary; "type" is no text)
            analysis_type_error  null, or "<ExceptionType>: <text>" of what the reader raised;
                               the other runs still answer and status stays "ok"
            and on each run five more keys, from ONE call of mesh_status(project, run), passed on
            unchanged (no word is mapped or reworded):
            mesh_state         "NO_STATE" (no mesh record) | "FILE_MISSING" (a record that names a
                               mesh, no mesh file, also when that record holds a stop) | "STALE" (the
                               check says the mesh is out of date) | "CANNOT_CHECK" (the record or the
                               check raised a PipelineError) | "CURRENT" | "STOPPED" (the record holds
                               a stop and names no mesh, or its mesh file exists: `fea run` refuses
                               that mesh); null when the call raised anything else
            mesh_reason        "" or a text: for STALE the check's sentence, for CANNOT_CHECK the
                               error text, for STOPPED the stop reason word. It can hold an ABSOLUTE
                               PATH (CANNOT_CHECK names the file). null when the call raised
            mesh_previous      "" or the mesh the record names: "tet, 10 mm", "hex, 40x4x4 divisions",
                               "hex". null when the call raised
            mesh_before_build  true or false (MeshStatus.before_build); null when the call raised.
                               true only with STOPPED: the record holds a stop and names no mesh, or
                               its stop carries before_build true; false in every other answer that
                               is not null. With mesh_state "STOPPED" and mesh_before_build true the
                               stop came BEFORE the request's mesh was built: mesh_previous is then ""
                               (the record names no mesh) or names an OLDER mesh that the stop did not
                               judge
            mesh_error         null, or "<ExceptionType>: <text>" when mesh_status raised an Exception
                               or a SystemExit for this run (a mesh_state.json that is JSON but no
                               object; a run_config.py that raises or exits). Then mesh_state,
                               mesh_reason, mesh_previous and mesh_before_build are null, the other
                               runs still answer and status stays "ok"

    cli.main hands the body to _emit_json as ONE JSON object and returns the exit code, for every
    command line whose first word is `status`. stdout guard: while the body is built, sys.stdout is
    redirected to sys.stderr, so what Python code prints through sys.stdout (a `print` of an executed
    run_config.py) does not reach stdout. Text written straight to the process's output by other
    means (file descriptor 1, a child process a configuration file starts) is NOT covered.
    No JSON object is printed when the
    process ends before cli.main (FEA_WORKSPACE not absolute: its text on stderr, exit 1) or when
    _emit_json raises (a character the encoding of stdout cannot carry, such as an absolute path in
    mesh_reason: a traceback, exit 1). Other cases: not listed.
    """
    try:
        with contextlib.redirect_stdout(sys.stderr):
            body = _status_build(words)
    except (Exception, SystemExit) as exc:
        body = _status_body("error", f"{type(exc).__name__}: {exc}")
    return body, body["exit_code"]


MATERIALS_EXIT_CODES = {"ok": 0, "library_error": 1, "usage_error": 2, "error": 1}
# Status word -> exit code of `fea materials --json` (materials_json): the ONE table. The body's
# exit_code and the code cli.main returns are both read from it.


def _materials_body(status: str, message: str, unit_system: str | None = None,
                    library_dir: str | None = None, materials: list | None = None,
                    refused: list | None = None) -> dict:
    """A body of `fea materials`: the same nine keys in every status (schema: materials_json)."""
    return {"command": "materials", "status": status, "exit_code": MATERIALS_EXIT_CODES[status],
            "read_only": True, "message": message, "unit_system": unit_system,
            "library_dir": library_dir, "materials": materials,
            "refused": [] if refused is None else refused}


def _materials_build(words: list[str]) -> dict:
    """The body of `fea materials` for the words after `materials` (schema: materials_json). Called
    by materials_json only, inside its stdout guard and its net. The library is reached ONLY through
    material_loader.available_materials() and load_material(): no file is listed or opened here."""
    usage = "Usage: fea materials --json"
    options = [word for word in words if word.startswith("-")]
    plain = [word for word in words if not word.startswith("-")]
    unknown = [word for word in options if word != "--json"]
    if unknown:
        return _materials_body("usage_error", f"unknown option '{unknown[0]}'. {usage}")
    if plain:
        quoted = ", ".join(f"'{word}'" for word in plain)
        return _materials_body("usage_error", f"no word is taken, {len(plain)} "
                                              f"{'was' if len(plain) == 1 else 'were'} given ({quoted}). {usage}")
    if not options:
        return _materials_body("usage_error", f"--json is required. {usage}")
    # Imported here, inside the guard and the net of materials_json: a fault of this import is
    # answered as status "error", not as a traceback.
    from core import pipeline_config
    from core.materials import material_loader
    library_dir = str(material_loader.LIBRARY_DIR)
    names = material_loader.available_materials()
    if not names:
        # Zero names is never "ok" with an empty list. library_error also when the loader lists
        # no file at all; why none was listed (a folder with no entry named *.json, a missing
        # path, a path that is no folder, a folder that cannot be listed) is not told apart.
        return _materials_body("library_error",
                               f"the library folder holds no material file (*.json), or it is missing, "
                               f"no folder or cannot be listed: {library_dir}. No list is given.",
                               library_dir=library_dir)
    loaded, refused = [], []
    for name in names:
        try:
            loaded.append(material_loader.load_material(name))
        except Exception as exc:      # recorded, and the loop goes on: the file is never skipped
            refused.append({"name": name, "file": f"{name}.json", "error": f"{type(exc).__name__}: {exc}"})
    if refused:
        stems = ", ".join(entry["name"] for entry in refused)
        return _materials_body("library_error",
                               f"{len(refused)} of {len(names)} library file(s) could not be loaded: "
                               f"{stems}. No list is given.", library_dir=library_dir, refused=refused)
    return _materials_body("ok", f"{len(loaded)} material(s) in the library",
                           unit_system=pipeline_config.UNIT_SYSTEM, library_dir=library_dir, materials=loaded)


def materials_json(words: list[str]) -> tuple[dict, int]:
    """`fea materials --json`: the body and the exit code for the material library.

    words = the words after `materials`. The word --json is REQUIRED (the command has no form
    without it) and may be given more than once.
    The command takes no project word and no other word. Its code reaches the library only through
    core.materials.material_loader.available_materials() and load_material(name): it lists and
    opens no library file itself.

    Body: the same nine keys in every status.
        command      "materials"
        status       "ok" (exit 0) | "library_error" (exit 1) | "usage_error" (exit 2) | "error" (exit 1):
                     the table MATERIALS_EXIT_CODES.
                     "ok": at least one file was listed AND every file the library lists was loaded
                     by load_material without an exception. It does NOT say that the numbers are
                     right (what the loader checks: see `materials`).
                     "library_error": no list is given: `materials` is null, never a shorter list.
                     Two cases. load_material raised an exception (the class Exception and below)
                     for at least one listed name: `refused` then holds every such name. Or
                     available_materials() listed no name: `refused` is then []. library_error
                     also when the loader lists no file at all; why none was listed (a folder with
                     no entry named *.json, a missing path, a path that is no folder, a folder that
                     cannot be listed) is not told apart.
                     "usage_error": a rule refuses the words. The rules, in this order: a word
                     that starts with "-" and is not --json (message "unknown option '<word>'.
                     Usage: fea materials --json"); a plain word ("no word is taken, <N> was given
                     (<the words>). Usage: fea materials --json", "were given" when N is above 1);
                     no --json ("--json is required. Usage: fea materials --json").
                     "error": anything else that was raised while the body was built (an Exception
                     or a SystemExit), such as a fault of the loader's import or a raise of
                     available_materials(); message is "<ExceptionType>: <text>".
        exit_code    the exit code (cli.main returns the same number)
        read_only    always true. It means: the code of this command creates, changes or deletes no
                     file. The interpreter's byte-code cache is not the command's.
        message      a text that is not empty, in every status. With ok: "<n> material(s) in the
                     library". With library_error: "<k> of <n> library file(s) could not be loaded:
                     <the names>. No list is given.", or, when no name was listed, "the library
                     folder holds no material file (*.json), or it is missing, no folder or cannot
                     be listed: <library_dir>. No list is given."
        unit_system  null unless status is ok. Then the text of core.pipeline_config.UNIT_SYSTEM,
                     "mm-N-MPa-t": lengths in mm, forces in N, stresses and moduli in MPa, mass in
                     t. So youngs_modulus is in MPa and density is in t/mm3. With status ok, the
                     body carries this unit system word and the command adds no unit word per
                     value.
        library_dir  null with usage_error and error. With ok and library_error: the text of
                     material_loader.LIBRARY_DIR, the folder the loader lists and reads.
        materials    null unless status is ok. Then a list with ONE object for every name
                     available_materials() gives, in that order. Each object IS what
                     load_material(name) returned (the parsed JSON object of the file): nothing is
                     added, renamed, dropped or converted. So the library FILES define the keys of
                     an object: a new key in a file appears here with no change of this code.
                     Keys of ONE material object:
            name, unit_system, youngs_modulus, poissons_ratio
                     always present (material_loader.REQUIRED_FIELDS: a file that lacks one of them
                     is refused). What the loader checks of them: name equals the stem of the file
                     name; unit_system equals core.pipeline_config.UNIT_SYSTEM;
                     float(youngs_modulus) is above 0; float(poissons_ratio) is above -1.0 and
                     below 0.5. youngs_modulus is in MPa; poissons_ratio has no unit.
            density  OPTIONAL: density can be absent from a material object. When the key is present
                     the loader has checked it: a finite number (not true or false) above
                     material_loader.DENSITY_MIN and below DENSITY_MAX (the loader calls that range
                     PROVISIONAL), in t/mm3.
            plasticity
                     OPTIONAL. When the key is present the loader has checked it: an object with
                     exactly the keys model, stress_measure, strain_measure and hardening_curve;
                     hardening_curve is a list that is not empty, of objects with exactly the keys
                     {plastic_strain, true_stress}, each a finite number. The loader's further
                     rules of the block: material_loader._validate_plasticity.
            every other key of the file
                     passed on as the file has it. The shipped files have display_name, notes,
                     yield_strength and ultimate_tensile_strength among them. yield_strength is
                     checked only in a file that has a plasticity block (there it is absent, null,
                     or a finite number that agrees with the first true_stress of the curve);
                     display_name, notes and ultimate_tensile_strength are not checked.
        refused      [] unless status is library_error and a load raised. Then one object for every
                     name whose load_material call raised, in listing order:
            {name, file, error}
                     name = the stem of the file name; file = name + ".json"; error =
                     "<ExceptionType>: <the exception's text>". The error text can hold an
                     absolute path.

    Unless a case ends it first (some are named below), cli.main hands the body to _emit_json and
    returns the exit code, for every command line whose first word is `materials`. The stdout
    guard covers what Python code prints through sys.stdout while the body is built; text written
    to the process's output by other means is not covered. No body is printed by a process that
    ends before cli.main (FEA_WORKSPACE not absolute), by a KeyboardInterrupt (Ctrl-C) raised
    while the body is built (the net does not take it; when cli.py is the script, its entry block
    prints an empty line and ends with exit 130), or when the print of the body itself raises (a
    character the encoding of stdout cannot carry; the MCP door sets the encoding to utf-8).
    Other cases: not listed.

    NAMED LIMIT, not mended: when the body the command builds has status ok and holds a non-finite
    number the loader let through (for example Infinity for youngs_modulus, or NaN for
    yield_strength in a file without a plasticity block), the text of that body, when the command
    prints it, holds that number as a bare word (Infinity, -Infinity or NaN) and is not strict
    JSON, and the tool door answers error with data {}. When the status is ok, a
    number given as a TEXT for youngs_modulus or poissons_ratio that passed the loader's range
    check (the loader converts it with float() for that check) is passed on as the text.
    Other cases: not listed.
    """
    try:
        with contextlib.redirect_stdout(sys.stderr):
            body = _materials_build(words)
    except (Exception, SystemExit) as exc:
        body = _materials_body("error", f"{type(exc).__name__}: {exc}")
    return body, body["exit_code"]


def _json_refusal(command: str, status: str, code: int, message: str, **fields) -> int:
    """One JSON error object for the --json form of summary / check / run; returns the exit code.
    A `run` refusal is built by the one body function of core/run_json.py (its keys, not the
    summary / check ones)."""
    if command == "run":
        return _emit_run_json(run_json.build_body(status, code, message, **fields))
    if command == "check":   # a refusal before any solve: nothing was started, nothing was written
        body = check_json.refusal_body(status, code, message, **fields)
        _emit_json(body)
        return code
    body = {"command": command, "status": status, "exit_code": code, "project": None, "run": None}
    if command == "summary":
        body["read_only"] = True
    body.update(summary_path=None, summary_text=None)
    body.update(fields)
    body["message"] = message
    body["error"] = message   # the error message under the key "error" (kept equal to "message")
    _emit_json(body)
    return code


def summary_json(project: str, run: str | None, extra: list[str]) -> int:
    """`fea summary <project> [run] --json`: the --json twin of summary_command (same exit codes).

    Body (ONE object on stdout):
        command "summary"; read_only true; error (= message, on every non-ok status); exit_code; project; run (null when not known); message ("" when ok)
        status  "ok" (0, summary shown) | "no_summary" (1) | "unknown_run" (1) | "ambiguous_run" (1:
                run not named and the project has 0 or several runs; "runs" lists them) |
                "usage_error" (2: extra arguments) | "unknown_project" (1; given by the caller
                of this function, see main) | "error" (1: file not readable as UTF-8; or, G8.2.2.c,
                a run with a load history whose run_summary.txt stands with no marker of a run
                not completed beside it: message = the one line of history_summary_refusal)
        summary_path   the run_summary.txt path (null when the run is not known)
        summary_text   the file's content, VERBATIM (exact bytes decoded as UTF-8, nothing stripped);
                       null unless status is ok
        modes          only with ok, only for a modal run (G5.1.2.f): the object `modes` of the
                       `fea run --json` body, read from the run's results/mode_table.json by
                       postprocessing.run_summary.modes_of_table; null when the summary names a modal
                       analysis and no mode table is there, and null while the marker of a run not
                       completed (run_layout.solve_failed_file) stands, whatever table is on disk
                       (G5.1.2.f round 2, CRITIC_WORK C-2). A mode table that cannot be read: status
                       "error" (1). Absent for every other run.
        buckling       only with ok, only for a buckling run (G5.2.2.g): the object `buckling` of the
                       `fea run --json` body, built from the run's results/buckling_factors.json by
                       postprocessing.run_summary.buckling_block_of_file (the one builder; nothing is
                       worked out again here); null when the summary names a buckling analysis and no
                       factor table is there, and null while the marker of a run not completed stands,
                       whatever table is on disk. A factor table the builder cannot show: status
                       "error" (1), message = the builder's one line (PLAN_AMENDMENT_A A4). Absent
                       for every other run.
    """
    if extra:
        return _json_refusal("summary", "usage_error", 2, f"Usage:  fea summary <project> [run] [--json]",
                             project=project, summary_path=None, summary_text=None)
    if run is None:
        runs = list_runs(project)
        if len(runs) != 1:
            return _json_refusal("summary", "ambiguous_run", 1,
                                 f"Which run? {project} has: {', '.join(runs) or 'none'}",
                                 project=project, summary_path=None, summary_text=None, runs=runs)
        run = runs[0]
    else:
        try:
            run_layout.require_existing_run(PROJECTS_DIR / project, run)
        except PipelineError as error:
            return _json_refusal("summary", "unknown_run", 1, str(error), project=project,
                                 summary_path=None, summary_text=None)
    path = run_layout.summary_file(run_dir_of(project, run))
    fields = {"project": project, "run": run, "summary_path": str(path), "summary_text": None}
    if not path.is_file():
        return _json_refusal("summary", "no_summary", 1,
                             f"{project}/{run} {NO_SUMMARY_TEXT}", **fields)
    # G8.2.2.c: a run with a load history whose run_summary.txt is not the record of a refused or
    # stopped start: status error (exit 1) with the one line; the file is not read
    refusal = history_summary_refusal(project, run)
    if refusal is not None:
        return _json_refusal("summary", "error", 1, refusal, **fields)
    try:
        text = path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError) as error:
        return _json_refusal("summary", "error", 1, f"{path} could not be read: {error}", **fields)
    # G5.1.2.f (CRITIC_PLAN C-5): a modal run's table as data, read from ONE stored file
    # (results/mode_table.json) by the one reader the run's own --json body uses; never run_config.py
    # or the solver log. The key stands only for a modal run: the table file is there, or the summary
    # names a modal analysis (then null: no table was saved). Every other body is unchanged.
    modal = {}
    results = run_layout.results_dir(run_dir_of(project, run))
    table = run_layout.mode_table_file(results)
    if run_layout.solve_failed_file(results).exists():
        # the run is marked not completed: its table is not shown as a result (C-2); the key stays
        # for a modal run (table there, or the summary names a modal analysis) and is null
        if table.is_file() or SUMMARY_MODAL_LINE in text:
            modal["modes"] = None
    elif table.is_file():
        from postprocessing import run_summary
        try:
            modal["modes"] = run_summary.modes_of_table(table)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
            return _json_refusal("summary", "error", 1, f"{table} could not be read as a mode table: "
                                 f"{type(error).__name__}: {error}", **fields)
    elif SUMMARY_MODAL_LINE in text:
        modal["modes"] = None
    # G5.2.2.g: a buckling run's factor table as data, from ONE stored file
    # (results/buckling_factors.json) through the one builder the run's own --json body uses. The key
    # stands only for a buckling run (the table file is there, or the summary names a buckling analysis)
    # and is null while the marker stands or when no table was saved. Every other body is unchanged.
    factors = run_layout.buckling_factors_file(results)
    if run_layout.solve_failed_file(results).exists():
        if factors.is_file() or SUMMARY_BUCKLING_LINE in text:
            modal["buckling"] = None
    elif factors.is_file():
        from postprocessing import run_summary
        try:
            modal["buckling"] = run_summary.buckling_block_of_file(factors)
        except run_summary.BucklingTableError as error:
            return _json_refusal("summary", "error", 1, str(error), **fields)
    elif SUMMARY_BUCKLING_LINE in text:
        modal["buckling"] = None
    _emit_json({"command": "summary", "status": "ok", "exit_code": 0, **fields,
                "summary_text": text, "read_only": True, **modal, "message": ""})
    return 0


SUMMARY_MODAL_LINE = "\nAnalysis type : modal ("
"""How run_summary.txt names a modal run (postprocessing.run_summary.build_text with run._modal_label):
`fea summary --json` gives `modes` null for such a run when no mode table was saved (G5.1.2.f)."""

SUMMARY_BUCKLING_LINE = "\nAnalysis type : Linear buckling"
"""How run_summary.txt names a buckling run (postprocessing.run_summary.build_text with run.buckling_label,
which begins with run.BUCKLING_LABEL): `fea summary --json` gives `buckling` null for such a run when no
factor table was saved, or while the marker of a run not completed stands (G5.2.2.g)."""


DOOR_OPEN_REPORT = "the saved report (Open a saved report, fea open-report)"


def refused_not_static(project: str, run: str, door: str) -> bool:
    """G5.1.2.d: True (after the one line is printed) when the run cannot be shown by a door of a
    static result: its run_config.py asks for another analysis type (the line of
    solving.analysis_options.refuse_unless_static), or the type cannot be read (the error naming
    the file). False for a static run; nothing is read but run_config.py and nothing is written.
    False also when the run has no run_config.py at all (no run): the door then says that itself.
    G8.2.2.c: True also for a run with a load history (the guard's HistoryRun: the one line of
    solving.analysis_options.history_line), so every menu and terminal door that asks this says it."""
    from solving import analysis_options
    if not run_layout.config_file(run_dir_of(project, run)).is_file():
        return False
    try:
        analysis_options.refuse_unless_static(run_dir_of(project, run), door, f"{project}/{run}")
    except PipelineError as refusal:
        print("\n  " + str(refusal).replace("\n", "\n  ") + "\n")
        return True
    return False


def open_saved_report(project: str, run: str, opener=None) -> Path | None:
    """Open the run's saved HTML report in the default browser WITHOUT regenerating
    it. Returns the report path, or None (with a message) when there is none.
    `opener` replaces webbrowser.open (used by the tests)."""
    path = run_layout.report_file(run_dir_of(project, run), run)
    # G5.1.2.d: a run whose ANALYSIS is not static is refused before anything is read or opened.
    if refused_not_static(project, run, DOOR_OPEN_REPORT):
        return None
    # The marker of a run not completed is read FIRST (G-H.14.2.b1): nothing is opened.
    not_completed = run_record.not_completed_text(run_layout.results_dir(run_dir_of(project, run)))
    if not_completed is not None:
        print("\n  " + not_completed.replace("\n", "\n  ") + "\n")
        return None
    if not path.is_file():
        print(f"\n  {project}/{run} has no saved report. Use 'Generate report' first.\n")
        return None
    from viewing import native_gmsh  # the one FEA_NO_GUI predicate (G2.38.2.a)
    if native_gmsh.gui_disabled():
        # before any opener (injected or real) and before the "Opened" line
        print(f"\n  Report not opened: {native_gmsh.NO_GUI_ENV} is set ({path}).\n")
        return None
    if opener is None:
        import webbrowser
        # WINDOWS-UNTESTED [W-046]: webbrowser.open(path.resolve().as_uri()) hands a file:///C:/... URI to the default Windows handler (os.startfile), percent-encoding spaces and non-ASCII letters, and returns False when there is no handler (open-report turns that into an error; the report auto-open ignores it) | RISK: LOW | VERIFY: on a real Windows machine run `fea open-report` and the report auto-open on a project path with a space and with a non-ASCII letter and confirm the HTML report opens in the default browser
        opener = webbrowser.open
    opener(path.resolve().as_uri())
    print(f"\n  Opened {path}\n")
    return path


class _OpenFailed(Exception):
    """The system opener reported that it could not open the report."""


def _read_only_run(command: str, project: str, run: str | None, extra: list[str]) -> str | int:
    """The run for `fea summary` / `fea open-report`, or an exit code (already explained on
    screen): 2 = extra arguments (usage), 1 = ambiguous or unknown run."""
    if extra:
        print(f"Usage:  fea {command} <project> [run]")
        return 2
    if run is None:
        runs = list_runs(project)
        if len(runs) != 1:
            print(f"Which run? {project} has: {', '.join(runs) or 'none'}")
            return 1
        return runs[0]
    try:
        run_layout.require_existing_run(PROJECTS_DIR / project, run)
    except PipelineError as error:
        print(f"\n  {error}\n")
        return 1
    return run


def summary_command(project: str, run: str | None, extra: list[str]) -> int:
    """fea summary <project> [run]: the menu's Run Summary, exit 0 shown / 1 nothing to show."""
    chosen = _read_only_run("summary", project, run, extra)
    if isinstance(chosen, int):
        return chosen
    return 0 if show_run_summary(project, chosen) else 1


def open_report_command(project: str, run: str | None, extra: list[str]) -> int:
    """fea open-report <project> [run]: the menu's Open a saved report, exit 0 opened / 1 not.
    When the system opener returns False nothing is claimed as opened: the path is printed and
    the exit is 1 (open_saved_report itself is unchanged; the opener is wrapped here)."""
    chosen = _read_only_run("open-report", project, run, extra)
    if isinstance(chosen, int):
        return chosen
    import webbrowser

    def opener(uri: str) -> None:
        # WINDOWS-UNTESTED [W-046]: webbrowser.open(path.resolve().as_uri()) hands a file:///C:/... URI to the default Windows handler (os.startfile), percent-encoding spaces and non-ASCII letters, and returns False when there is no handler (open-report turns that into an error; the report auto-open ignores it) | RISK: LOW | VERIFY: on a real Windows machine run `fea open-report` and the report auto-open on a project path with a space and with a non-ASCII letter and confirm the HTML report opens in the default browser
        if not webbrowser.open(uri):
            raise _OpenFailed(uri)

    try:
        return 0 if open_saved_report(project, chosen, opener=opener) else 1
    except _OpenFailed:
        path = run_layout.report_file(run_dir_of(project, chosen), chosen)
        print(f"\n  Could not open the browser. The saved report is at:\n  {path}\n")
        return 1


COPY_RUN_USAGE = (
    "Usage:  fea copy-run <project> <source_run> <new_name> [--keep-mesh | --new-mesh]\n"
    "            [--force TAG=VALUE] [--axis TAG=x|y|z] [--material NAME]\n"
    "            [--nlgeom on|off] [--validation-force VALUE]\n"
    "            [--centrifugal-speed S] [--centrifugal-unit rpm|rad/s|Hz]\n"
    "            [--centrifugal-point X,Y,Z] [--centrifugal-direction A,B,C] [--json]"
)

# The status words of `fea copy-run --json` and their exit codes (GM.20.2.a). Every word but
# "created" and "error" says that nothing was written. "error": the copy or the write of the
# edited run_config.py broke off; the body's key run_folder_left says whether the new run folder
# still stands.
COPY_RUN_EXIT_CODES = {"created": 0, "refused": 1, "error": 1, "unknown_project": 1, "usage_error": 2}


class _CopyRunUsage(Exception):
    """A command-line mistake in `fea copy-run` (exit 2)."""


class _CopyRunRefused(Exception):
    """An edit or a check refused by the same rules as the menu (exit 1, nothing written)."""


def _parse_copy_run_args(args: list[str], command: str = "copy-run") -> dict:
    """The words after the project name -> {"source", "new_name", "mesh", "force", "axis",
    "material", "nlgeom", "validation_force", "centrifugal_speed", "centrifugal_unit",
    "centrifugal_point", "centrifugal_direction"}; _CopyRunUsage on an unknown option, a missing
    value, a missing or extra positional, or any option given twice (same TAG twice in --force
    or --axis included). The value after an option is taken verbatim, so "--validation-force
    -250" and "--centrifugal-point -5,2.5,1000" work; "--opt=value" works too. command="edit-run"
    (slice 3): exactly one positional (the run, stored as "source"), no mesh options, and the one
    extra flag --allow-stale-results. G7.1.2.f (PLAN Amendment A2): the four centrifugal words, once
    each, for copy-run and edit-run alike; their values are judged in _copy_run_edits."""
    editing = command == "edit-run"
    single = {"--material": "material", "--nlgeom": "nlgeom",
              "--validation-force": "validation_force",
              "--centrifugal-speed": "centrifugal_speed", "--centrifugal-unit": "centrifugal_unit",
              "--centrifugal-point": "centrifugal_point",
              "--centrifugal-direction": "centrifugal_direction"}
    tagged = {"--force": "force", "--axis": "axis"}
    options: dict = {"mesh": None, "force": {}, "axis": {}, "material": None, "nlgeom": None,
                     "validation_force": None, "centrifugal_speed": None, "centrifugal_unit": None,
                     "centrifugal_point": None, "centrifugal_direction": None}
    if editing:
        options["allow_stale"] = False
    positionals: list[str] = []
    seen_flags: set[str] = set()
    index = 0
    while index < len(args):
        word = args[index]
        index += 1
        if not word.startswith("-"):
            positionals.append(word)
            continue
        name, equals, inline = word.partition("=")
        if editing and name == "--allow-stale-results":
            if equals:
                raise _CopyRunUsage(f"{name} takes no value.")
            if options["allow_stale"]:
                raise _CopyRunUsage(f"{name} was given twice.")
            options["allow_stale"] = True
            continue
        if not editing and name in ("--keep-mesh", "--new-mesh"):
            if equals:
                raise _CopyRunUsage(f"{name} takes no value.")
            if name in seen_flags:
                raise _CopyRunUsage(f"{name} was given twice.")
            if seen_flags:
                raise _CopyRunUsage("--keep-mesh and --new-mesh cannot be combined.")
            seen_flags.add(name)
            options["mesh"] = "keep" if name == "--keep-mesh" else "new"
            continue
        if name not in single and name not in tagged:
            raise _CopyRunUsage(f"Unknown option '{name}'.")
        if equals:
            value = inline
        elif index < len(args):
            value = args[index]
            index += 1
        else:
            raise _CopyRunUsage(f"{name} needs a value.")
        if name in single:
            key = single[name]
            if options[key] is not None:
                raise _CopyRunUsage(f"{name} was given twice.")
            options[key] = value
        else:
            tag, split, rest = value.partition("=")
            if not split or not tag or rest == "":
                raise _CopyRunUsage(f"{name} needs TAG=VALUE, got '{value}'.")
            if tag in options[tagged[name]]:
                raise _CopyRunUsage(f"{name} was given twice for tag '{tag}'.")
            options[tagged[name]][tag] = rest
    wanted = 1 if editing else 2
    if len(positionals) < wanted:
        raise _CopyRunUsage("fea edit-run needs <run>." if editing
                            else "fea copy-run needs <source_run> and <new_name>.")
    if len(positionals) > wanted:
        raise _CopyRunUsage(f"Unexpected extra argument '{positionals[wanted]}'.")
    if editing:
        options["source"] = positionals[0]
    else:
        options["source"], options["new_name"] = positionals
    return options


def _finite(raw: str, what: str) -> float:
    """float(raw), refused unless a finite number (D6: nan, inf and 1e999 are not numbers here)."""
    import math
    try:
        value = float(raw)
    except ValueError:
        raise _CopyRunRefused(f"'{raw}' is not a number ({what}).") from None
    if not math.isfinite(value):
        raise _CopyRunRefused(f"'{raw}' is not a finite number ({what}).")
    return value


def _sync_validation_without_asking(current_text: str, new_axis: int, new_value: float,
                                    changes: list[str]) -> str:
    """_maybe_sync_validation with the menu's default answer (Yes) and no prompt: after a
    force value or axis edit, VALIDATION "force" / "direction" keys are patched to match, with
    the same change lines. Kept in step with _maybe_sync_validation by the parity test."""
    from tagging import config_patch, copy_run

    validation = copy_run.read_snapshot_from_text(current_text).validation
    if not validation or ("force" not in validation and "direction" not in validation):
        return current_text
    old_force = validation.get("force")
    old_direction = validation.get("direction")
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
    return current_text


def _copy_run_edits(options: dict, text: str, run_dir: Path,
                    sync_validation: bool = True,
                    written: dict | None = None) -> tuple[str, list[str]]:
    """Apply the edits of `fea copy-run` to the source config text, in this fixed order: force
    values, axes, material, large deflection, validation force, the centrifugal load (G7.1.2.f).
    The same sequencing and per-edit
    rules as the nested edit_step of _copy_run_menu (which is not touched), with a refusal
    (_CopyRunRefused) where the menu prints a message and goes back to its list. Returns
    (new_text, "old -> new" change lines); nothing is written here. sync_validation=False (used
    by `fea edit-run`, slice 3 D3) leaves the VALIDATION block alone after a force or axis edit;
    the default keeps `fea copy-run` exactly as it was. run_dir: the source run's folder, whose
    analysis type the force, axis, material and validation-force edits take from
    analysis_options.run_analysis_type (G5.1.2.d2 round 2).

    G7.1.2.f (PLAN Amendment A2): the words --centrifugal-speed, --centrifugal-unit,
    --centrifugal-point and --centrifugal-direction change the run's CENTRIFUGAL block: refused in
    one line on a run without the block, on a modal or a buckling run, and on a block its parser
    refuses (copy_run.centrifugal_edit_refusal); the values are judged by the block's one parser
    with its own messages (copy_run.centrifugal_change) and written by config_patch.patch_centrifugal.
    `written`: a dict the caller hands in to learn what was written: its key "centrifugal" gets the
    changed keys and values (for copy_run.centrifugal_kept; {} when nothing changed). The material
    and --nlgeom edits pass the run's CENTRIFUGAL to validate_new_material (R3: a material without
    density) and validate_new_analysis (R4: G7.1.2.b's combinations)."""
    from core.materials import material_loader
    from solving import analysis_options, history_options
    from tagging import config_patch, copy_run

    snapshot = copy_run.read_snapshot_from_text(text)
    written = {} if written is None else written
    written["centrifugal"] = {}
    # G8.2.2.b (PLAN A5): an edit of a run with a load history (CURVES or HISTORY) is refused before
    # anything is asked or written, in one line: the patches would keep no curve of an entry they
    # rewrite. A copy without edits keeps run_config.py byte for byte.
    # G7.1.2.f: the centrifugal words too (a load history with the load is refused by G7.1.2.b)
    if ((options["force"] or options["axis"] or options["material"] is not None
         or options["nlgeom"] is not None
         or any(options.get(key) is not None for key in copy_run.CENTRIFUGAL_EDIT_KEYS))
            and history_options.has_history(snapshot.curves, snapshot.history)):
        raise _CopyRunRefused(history_options.EDIT_REFUSAL)
    changes: list[str] = []
    type_word: list[str] = []

    def analysis_type() -> str:
        # G5.1.2.d2 round 2: THE type of the run, from the ONE type reader (its folder's
        # run_config.py as the pipeline imports it), read once when an edit first needs it. A file
        # it cannot read raises its PipelineError (status refused), never taken as static.
        if not type_word:
            type_word.append(analysis_options.run_analysis_type(run_dir))
        return type_word[0]

    # G5.1.2.a: --nlgeom on or off never rebuilds a modal ANALYSIS; refused before any edit.
    # G5.2.2.e (CRITIC_PLAN C-2): `--nlgeom on` on a buckling ANALYSIS is refused with exactly the
    # buckling_with_nlgeom message of the block rule (the run's ANALYSIS with "nlgeom": True added)
    if options["nlgeom"] is not None:
        type_refusal = config_patch.analysis_type_refusal(snapshot.analysis)
        if type_refusal:
            if options["nlgeom"] == "on" and analysis_options.is_buckling(snapshot.analysis):
                found = analysis_options._buckling_block_problems({**snapshot.analysis, "nlgeom": True})
                words = [message for branch, message in found if branch == "buckling_with_nlgeom"]
                if words:
                    raise _CopyRunRefused(words[0])
            raise _CopyRunRefused(type_refusal)

    def patched(result):
        if not result.ok:
            raise _CopyRunRefused(result.reason)
        return result.new_text

    def force_target(tag: str) -> tuple[int, float]:
        # G5.1.2.d2: a modal run has no load; said before any force lookup
        load_refusal = copy_run.load_edit_refusal(analysis_type())
        if load_refusal:
            raise _CopyRunRefused(load_refusal)
        targets = copy_run.editable_force_targets(snapshot)
        if not targets:
            # G7.1.2.f: on a run with a centrifugal load the line names the words that change it
            spin = ("" if snapshot.centrifugal is None else
                    " The centrifugal load is changed with the words --centrifugal-speed, "
                    "--centrifugal-unit, --centrifugal-point and --centrifugal-direction.")
            raise _CopyRunRefused(
                "No editable force loads in this run. Pressure loads, offsets, gravity, "
                "constraints, tags and the symmetry plane are not editable here - use "
                "'Set up a new run' for those." + spin)
        if tag not in targets:
            raise _CopyRunRefused(
                f"'{tag}' is not an editable force load of this run (editable: "
                f"{', '.join(targets)}).")
        return copy_run.force_axis_and_value(snapshot, tag)

    for tag, raw in options["force"].items():
        axis, old_value = force_target(tag)
        new_value = _finite(raw, f"--force {tag}")
        text = patched(config_patch.patch_load_force(text, tag, new_value, axis))
        changes.append(f"Load '{tag}' {copy_run.AXIS_NAMES[axis]} value: "
                       f"{old_value:g} -> {new_value:g}")
        if sync_validation:
            text = _sync_validation_without_asking(text, axis, new_value, changes)
        snapshot = copy_run.read_snapshot_from_text(text)

    for tag, raw in options["axis"].items():
        old_axis, value = force_target(tag)
        names = {name: number for number, name in copy_run.AXIS_NAMES.items()}
        if raw.lower() not in names:
            raise _CopyRunRefused(f"'{raw}' is not an axis for --axis {tag} (use x, y or z).")
        new_axis = names[raw.lower()]
        if new_axis == old_axis:
            continue
        text = patched(config_patch.patch_load_force(text, tag, value, new_axis))
        changes.append(f"Load '{tag}' axis: {copy_run.AXIS_NAMES[old_axis]} -> "
                       f"{copy_run.AXIS_NAMES[new_axis]} (value {value:g} carried over)")
        if sync_validation:
            text = _sync_validation_without_asking(text, new_axis, value, changes)
        snapshot = copy_run.read_snapshot_from_text(text)

    if options["material"] is not None:
        choice = options["material"]
        if choice not in material_loader.available_materials():
            raise _CopyRunRefused(
                f"Unknown material '{choice}' (available: "
                f"{', '.join(material_loader.available_materials())}).")
        if choice != snapshot.material:
            # G5.1.2.d2: the modal material rule of G5.1.2.a first (no density, a plasticity curve)
            modal_problem = copy_run.modal_material_refusal(snapshot, choice, analysis_type())
            if modal_problem:
                raise _CopyRunRefused(modal_problem)
            problem = copy_run.validate_new_material(choice, snapshot.gravity, snapshot.centrifugal)
            if problem:
                raise _CopyRunRefused(problem)
            pair_problem = copy_run.validate_material_analysis(choice, snapshot.analysis)
            if pair_problem:
                raise _CopyRunRefused(
                    f"{pair_problem} Changing between a plastic and a non-plastic material "
                    f"needs a new run: use 'Set up a new run'.")
            text = patched(config_patch.patch_material(text, choice))
            changes.append(f"Material: {snapshot.material} -> {choice}")
            snapshot = copy_run.read_snapshot_from_text(text)

    if options["nlgeom"] is not None:
        if snapshot.analysis and snapshot.analysis.get("plasticity"):
            raise _CopyRunRefused(
                "This run is a plastic analysis. Large deflection is not supported together "
                "with plasticity yet, and a plastic run's analysis settings are not edited "
                "here - use 'Set up a new run'.")
        currently_on = bool(snapshot.analysis and snapshot.analysis.get("nlgeom"))
        turn_on = options["nlgeom"] == "on"
        if not turn_on and snapshot.validation and \
                snapshot.validation.get("case") == "cantilever_large_deflection":
            raise _CopyRunRefused(
                "This run's VALIDATION case is 'cantilever_large_deflection', which requires "
                "large deflection to be on - refusing to turn it off. Remove or change the "
                "VALIDATION block by hand first if you really want a linear run here.")
        strain_kept = bool(snapshot.analysis and snapshot.analysis.get("strain") is True)
        new_analysis = {"strain": True} if strain_kept else None
        if turn_on:
            max_increments = snapshot.analysis.get("max_increments", 100) if snapshot.analysis else 100
            new_analysis = {"nlgeom": True, "max_increments": max_increments}
            if strain_kept:
                new_analysis["strain"] = True
        problem = copy_run.validate_new_analysis(
            snapshot.loads, snapshot.symmetry_plane, new_analysis,
            snapshot.gravity, snapshot.constraints, centrifugal=snapshot.centrifugal)
        if not problem:
            problem = copy_run.validate_material_analysis(snapshot.material, new_analysis)
        if problem:
            raise _CopyRunRefused(problem)
        old_increments = (snapshot.analysis or {}).get("max_increments", 100)
        new_increments = new_analysis["max_increments"] if turn_on else None
        if not (turn_on == currently_on and old_increments == new_increments):
            text = patched(config_patch.patch_analysis(text, new_analysis))
            old_desc = f"on (max_increments={old_increments})" if currently_on else "off"
            new_desc = f"on (max_increments={new_increments})" if turn_on else "off"
            changes.append(f"Large deflection: {old_desc} -> {new_desc}")
            snapshot = copy_run.read_snapshot_from_text(text)

    if options["validation_force"] is not None:
        load_refusal = copy_run.load_edit_refusal(analysis_type())
        if load_refusal:
            raise _CopyRunRefused(load_refusal)
        if not (snapshot.validation and "force" in snapshot.validation):
            raise _CopyRunRefused("This run has no VALIDATION force to change.")
        old_force = snapshot.validation.get("force")
        raw = options["validation_force"]
        if "." in raw or "e" in raw.lower():
            new_force = _finite(raw, "--validation-force")
        else:
            try:
                new_force = int(raw)
            except ValueError:
                raise _CopyRunRefused(f"'{raw}' is not a number (--validation-force).") from None
        if new_force != old_force:
            text = patched(config_patch.patch_validation_literal(text, "force", new_force))
            changes.append(f"Validation force: {old_force} -> {new_force}")
            snapshot = copy_run.read_snapshot_from_text(text)

    # G7.1.2.f (PLAN Amendment A2): the centrifugal load, last; every asked word is judged at once
    asked = {block_key: options[option_key]
             for option_key, block_key in copy_run.CENTRIFUGAL_EDIT_KEYS.items()
             if options.get(option_key) is not None}
    if asked:
        spin_refusal = copy_run.centrifugal_edit_refusal(snapshot, analysis_type())
        if spin_refusal:
            raise _CopyRunRefused(spin_refusal)
        values = {key: copy_run.centrifugal_typed_value(key, word) for key, word in asked.items()}
        try:
            spin_changes, spin_lines = copy_run.centrifugal_change(snapshot.centrifugal, values)
        except PipelineError as refusal:
            raise _CopyRunRefused(str(refusal)) from None
        if spin_changes:
            text = patched(config_patch.patch_centrifugal(text, spin_changes))
            changes.extend(spin_lines)
            written["centrifugal"] = spin_changes
            snapshot = copy_run.read_snapshot_from_text(text)

    # G5.2.2.e (CRITIC_PLAN C-1): an edited buckling run passes the buckling rules of `fea setup
    # --config` again (one rule function), once, after all edits: a zero force, for one, leaves the
    # buckling factors nothing to scale. Asked only when the text was edited by an edit that read
    # the run's type (force, axis, material, validation force), so a plain copy and an --nlgeom
    # edit read no type (as before; --nlgeom on a buckling run is refused above).
    if changes and type_word and analysis_type() == analysis_options.BUCKLING:
        # G5.2.2.j: the run's own tags are what the buckling case's face tests read (run_dir)
        buckling_refusal = copy_run.buckling_edit_refusal(text, run_dir)
        if buckling_refusal:
            raise _CopyRunRefused(buckling_refusal)

    return text, changes


def _copied_mesh_line(new_run_dir: Path, net: bool = False) -> str:
    """One truthful line about a copied mesh: a copied sizing stop still refuses the run.

    net (the --json door only): any fault of the mesh check gives the cannot-check line, so a copy
    that stands whole is answered as created and never left without a body."""
    from meshing import mesh_run_state
    try:
        status = mesh_run_state.mesh_status(new_run_dir)
    except Exception:  # noqa: BLE001 - the copy stands; the line says that its mesh cannot be checked
        if not net:
            raise
        return "  mesh: copied, but its state cannot be checked - see `fea mesh`."
    if status.state == mesh_run_state.STOPPED:
        return ("  mesh: copied, but STOPPED by a sizing check - `fea run` will refuse it "
                "until a mesh that passes is built (fea mesh).")
    if status.state == mesh_run_state.CANNOT_CHECK:
        return "  mesh: copied, but its state cannot be checked - see `fea mesh`."
    return "  mesh: copied - ready to run an analysis."


def _write_new_run_config(path: Path, text: str) -> None:
    # WINDOWS-UNTESTED [W-044]: writing the bytes of text.encode("utf-8") keeps every "\n" as "\n", where write_text() would translate it to "\r\n" on Windows (inferred from the documented text-mode behaviour, not run) | RISK: LOW | VERIFY: on a real Windows machine create a run from a config and copy a run (terminal and menu), then check run_config.py has no "\r" byte, and that `fea edit-run` on it removes the ANALYSIS trailer and leaves LF endings
    path.write_bytes(text.encode("utf-8"))


def copy_run_json(words: list[str]) -> int:
    """`fea copy-run <project> <source_run> <new_name> [options] --json` (GM.20.2.a): words = what
    stands after `copy-run` with the exact word --json taken out. ONE JSON object on stdout on
    every path and nothing else; the exit code is the body's (COPY_RUN_EXIT_CODES).

    The project word is taken EXACTLY (the full name of a listed project): the matching by prefix
    or substring of resolve_project is not used, so a machine never writes into a project it did
    not name. A missing or unknown one is status unknown_project, exit 1.

    Body keys: command, status, exit_code, project, run (the source run), new_run, run_folder (the
    new run's folder; null unless created), mesh_kept (true / false when created, else null: the
    mesh is kept when the source has one unless --new-mesh was given), mesh_note (one line on the
    copied mesh, or null), changes (the change lines of the edit options, [] for none), warning
    (the VALIDATION consistency text, or null), run_folder_left (true / false under status error:
    whether the new run folder still stands; else null), message. The copy itself is
    copy_run_command: the same code, checks and files as without --json."""
    import contextlib
    import io
    facts = {"project": None, "run": None, "new_run": None, "run_folder": None, "mesh_kept": None,
             "mesh_note": None, "changes": [], "warning": None, "run_folder_left": None}
    typed = words[0] if words and not words[0].startswith("-") else ""
    listed = list_projects()
    if typed not in listed:
        facts.update(status="unknown_project",
                     message=(f"No project named {typed!r}: with --json the exact, full name of a project "
                              f"is needed. Available: {', '.join(listed) or 'none'}. Nothing was written."
                              if typed else
                              "No project was given. fea copy-run <project> <source_run> <new_name> --json. "
                              "Nothing was written."))
    else:
        facts["project"] = typed
        try:
            with contextlib.redirect_stdout(io.StringIO()):     # the texts of the form without --json
                copy_run_command(typed, words[1:], facts, net=True)
        except Exception as exc:  # noqa: BLE001 - ONE body on every path (as job_command); the fault is named
            new_name = facts.get("new_run")
            left = bool(new_name) and os.path.lexists(run_layout.runs_dir(PROJECTS_DIR / typed) / str(new_name))
            facts.update(status="error", run_folder=None, mesh_kept=None, mesh_note=None,
                         run_folder_left=left,
                         message=(f"UNEXPECTED ERROR: {type(exc).__name__}: {' '.join(str(exc).split())}. "
                                  + (f"A run folder named '{new_name}' stands in the project: check it "
                                     f"(project_status) before it is used." if left else
                                     "No new run folder stands.")))
    status = facts.pop("status")
    message = facts.pop("message")
    _emit_json({"command": "copy-run", "status": status, "exit_code": COPY_RUN_EXIT_CODES[status],
                **facts, "message": message})
    return COPY_RUN_EXIT_CODES[status]


def copy_run_command(project: str, args: list[str], facts: dict | None = None, net: bool = False) -> int:
    """fea copy-run <project> <source_run> <new_name> [options]: the menu's "Copy a run" with
    the edits given as options (see COPY_RUN_USAGE). All-or-nothing: every option is checked
    before the run folder is created, and if writing the edited config then fails the new
    folder is removed. Exit 0 created, 1 refused / not found, 2 usage.

    facts: a dict the outcome is written into for copy_run_json (status, message and the body's
    keys); the exit code returned is always COPY_RUN_EXIT_CODES[status]. net: True from
    copy_run_json only (a mesh check that raises gives the cannot-check line there)."""
    from tagging import copy_run

    facts = {} if facts is None else facts

    def end(status: str, message: str, **more) -> int:
        facts.update(status=status, message=" ".join(str(message).split()), **more)
        return COPY_RUN_EXIT_CODES[status]

    try:
        options = _parse_copy_run_args(args)
        if options["nlgeom"] not in (None, "on", "off"):
            raise _CopyRunUsage(f"--nlgeom takes on or off, got '{options['nlgeom']}'.")
    except _CopyRunUsage as error:
        print(f"\n  {error}\n{COPY_RUN_USAGE}")
        return end("usage_error", f"{error} Nothing was written.")

    source, new_name = options["source"], options["new_name"]
    facts.update(run=source, new_run=new_name)
    project_dir = PROJECTS_DIR / project
    try:
        if "/" in source:
            raise _CopyRunRefused(
                f"'{source}' is a convergence-study child, not a run; copy the run itself.")
        try:
            run_layout.require_existing_run(project_dir, source)
        except PipelineError as error:
            raise _CopyRunRefused(str(error)) from None
        source_root = run_layout.run_root(project_dir, source)
        if run_layout.is_old_layout(source_root):
            raise _CopyRunRefused(run_layout.old_layout_message(source_root))
        source_config_path = run_layout.config_file(source_root)
        if not source_config_path.is_file():
            raise _CopyRunRefused(f"Source run '{source}' has no run_config.py.")
        reason = check_directory_name(new_name, existing=list_runs(project))
        if reason:
            raise _CopyRunRefused(f"'{new_name}' cannot be used as a run name: {reason}.")

        has_mesh = copy_run.has_built_mesh(project_dir, source)
        if options["mesh"] == "keep" and not has_mesh:
            raise _CopyRunRefused(f"'{source}' has no built mesh, so --keep-mesh is not available.")
        keep_mesh = has_mesh and options["mesh"] != "new"

        source_text = source_config_path.read_text(encoding="utf-8")
        written: dict = {}
        new_text, changes = _copy_run_edits(options, source_text, source_root, written=written)

        snapshot = copy_run.read_snapshot_from_text(new_text)
        kept_problem = (copy_run.gravity_kept(source_text, new_text)
                        or copy_run.constraints_kept(source_text, new_text)
                        or copy_run.centrifugal_kept(source_text, new_text, written.get("centrifugal")))
        if kept_problem:
            raise _CopyRunRefused(kept_problem)
    except _CopyRunUsage as error:
        print(f"\n  {error}\n{COPY_RUN_USAGE}")
        return end("usage_error", f"{error} Nothing was written.")
    except (_CopyRunRefused, PipelineError) as error:
        print(f"\n  {error}\n  Nothing was written.\n")
        return end("refused", f"{error} Nothing was written.")

    if not has_mesh and options["mesh"] != "new":
        print(f"\n  '{source}' has no built mesh, so 'keep the same mesh' is not available - "
              f"the new run will need a mesh built via 'Mesh (Create/Edit)'.")

    if changes:
        print(f"\n  Changes from the source run '{source}':")
        for line in changes:
            print(f"    - {line}")
    else:
        print("\n  No setting changes.")

    from tagging import config_patch
    warning = config_patch.check_validation_consistency(snapshot.loads, snapshot.validation)
    if warning:
        print(f"\n  Warning: {warning}")

    facts.update(changes=list(changes), warning=warning or None)
    new_run_dir = run_layout.run_root(project_dir, new_name)
    result = copy_run.copy_run_files(project_dir, source, new_name, keep_mesh=keep_mesh)
    if not result.ok and not result.broke_off:
        print(f"\n  {result.reason}\n  Nothing was written.\n")
        return end("refused", f"{result.reason} Nothing was written.")
    if not result.ok:
        # The copy broke off after the new folder was made: say whether that folder still stands.
        # WINDOWS-UNTESTED [W-GM202A-1]: a half-made run folder that the removal left behind (on Windows a file of it held open by another program) is assumed to be seen by os.path.lexists, here and after a failed write of the edited run_config.py below, as on macOS | RISK: LOW | VERIFY: on a Windows machine hold a file of the new run folder open while `fea copy-run ... --json` fails in its write; the body must say status error with run_folder_left true, and false when the folder was removed
        left = os.path.lexists(new_run_dir)
        rest = (f"The half-made run folder could NOT be removed and still stands: {new_run_dir}" if left
                else "Nothing was written.")
        print(f"\n  {result.reason}\n  {rest}\n")
        return end("error", f"{result.reason} {rest}", run_folder_left=left)
    try:
        _write_new_run_config(run_layout.config_file(result.new_run_dir), new_text)
    except OSError as error:
        # Only the folder this command just created is removed (nothing else is touched).
        remove_tree(result.new_run_dir, allowed_root=run_layout.runs_dir(project_dir),
                    best_effort=True)
        left = os.path.lexists(result.new_run_dir)
        rest = (f"The new run folder could NOT be removed and still stands: {result.new_run_dir}" if left
                else "The new run folder was removed; nothing was kept.")
        print(f"\n  Could not write the edited run_config.py: {error}\n"
              f"  {rest}\n")
        return end("error", f"Could not write the edited run_config.py: {error}. {rest}",
                   run_folder_left=left)

    mesh_line = (_copied_mesh_line(result.new_run_dir, net=net) if keep_mesh
                 else "  mesh: none (build one via Mesh)")
    print(f"\n  Created run '{new_name}' in project '{project}': {result.new_run_dir}")
    print(mesh_line)
    print()
    return end("created", f"Created run '{new_name}' in project '{project}' as a copy of '{source}'. "
                          + ("The mesh of the source run was copied." if keep_mesh
                             else "No mesh was copied: build one (fea mesh)."),
               run_folder=str(result.new_run_dir), mesh_kept=bool(keep_mesh),
               mesh_note=mesh_line.strip())


EDIT_RUN_USAGE = (
    "Usage:  fea edit-run <project> <run> [--force TAG=VALUE] [--axis TAG=x|y|z]\n"
    "            [--material NAME] [--nlgeom on|off] [--validation-force VALUE]\n"
    "            [--centrifugal-speed S] [--centrifugal-unit rpm|rad/s|Hz]\n"
    "            [--centrifugal-point X,Y,Z] [--centrifugal-direction A,B,C]\n"
    "            [--allow-stale-results] [--json]"
)

# The status words of `fea edit-run --json` and their exit codes (GM.20.2.b1). Every word of exit
# 1 or 2 but "error" says that nothing was changed. "edited": run_config.py was replaced.
# "unchanged": the options ask for the values the run has; nothing was written. "has_results": the
# run holds a file under results/ and --allow-stale-results was not given. "locked": a live lock
# of another process stands on the run. "error": the write of run_config.py failed, or a fault
# that no rule names; the body's key `written` says whether run_config.py was replaced (false =
# the original stands).
EDIT_RUN_EXIT_CODES = {"edited": 0, "unchanged": 0, "has_results": 1, "locked": 1, "refused": 1,
                       "error": 1, "unknown_project": 1, "usage_error": 2}

STALE_RESULTS_NOTE = ("results/ belong to the OLD values: report, reaction probe and viewers "
                      "read the new config next to the old results; re-solve before trusting "
                      "them")


class _EditRunHasResults(_CopyRunRefused):
    """edit-run on a run that holds a file under results/ without --allow-stale-results."""


def _write_config_atomically(path: Path, data: bytes) -> None:
    """Replace `path` with `data` through a temporary file in the SAME folder and os.replace, so
    a failure at any step leaves the original file untouched (bytes and modification time) and
    no temporary file behind. OSError propagates after the cleanup."""
    import tempfile

    handle, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".run_config.",
                                        suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
        shutil.copymode(path, tmp)
        # WINDOWS-UNTESTED [W-042]: replacing run_config.py with os.replace() from a temporary
        # file in the same folder is assumed to overwrite atomically as on macOS (MoveFileExW
        # with MOVEFILE_REPLACE_EXISTING); on Windows it fails with PermissionError if an
        # editor or antivirus scanner holds run_config.py open, in which case the command
        # reports the error and the original stays | RISK: LOW | VERIFY: on a real Windows
        # machine run `fea edit-run` on a run twice, then once with run_config.py open in an
        # editor that locks it, and confirm the edit lands, the lock gives a clear error with
        # the original intact, and no .run_config.*.tmp file remains
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def edit_run_json(words: list[str]) -> int:
    """`fea edit-run <project> <run> [edit options] --json` (GM.20.2.b1): words = what stands after
    `edit-run` with the exact word --json taken out. ONE JSON object on stdout on every path and
    nothing else; the exit code is the body's (EDIT_RUN_EXIT_CODES).

    The project word is taken EXACTLY (the full name of a listed project), as copy_run_json does;
    a missing or unknown one is status unknown_project, exit 1.

    Body keys: command, status, exit_code, project, run, config_path (the run's run_config.py; null
    before the run was found), changes (the change lines "what: old -> new", [] for none), warning
    (the VALIDATION consistency text, or null), written (true when run_config.py was replaced,
    else false), stale_results (true when the edit was written into a run that holds results,
    with --allow-stale-results; else false), message. The edit itself is edit_run_command: the
    same code, checks and file as without --json."""
    import io
    facts = {"project": None, "run": None, "config_path": None, "changes": [], "warning": None,
             "written": False, "stale_results": False}
    typed = words[0] if words and not words[0].startswith("-") else ""
    listed = list_projects()
    if typed not in listed:
        facts.update(status="unknown_project",
                     message=(f"No project named {typed!r}: with --json the exact, full name of a project "
                              f"is needed. Available: {', '.join(listed) or 'none'}. Nothing was written."
                              if typed else
                              "No project was given. fea edit-run <project> <run> [edit options] --json. "
                              "Nothing was written."))
    else:
        facts["project"] = typed
        try:
            with contextlib.redirect_stdout(io.StringIO()):     # the texts of the form without --json
                edit_run_command(typed, words[1:], facts)
        except Exception as exc:  # noqa: BLE001 - ONE body on every path (as copy_run_json); the fault is named
            facts.update(status="error",
                         message=(f"UNEXPECTED ERROR: {type(exc).__name__}: {' '.join(str(exc).split())}. "
                                  + ("run_config.py WAS replaced before the fault: read it before any "
                                     "other call." if facts.get("written") else
                                     "run_config.py was not replaced: the original stands.")))
    status = facts.pop("status")
    message = facts.pop("message")
    _emit_json({"command": "edit-run", "status": status, "exit_code": EDIT_RUN_EXIT_CODES[status],
                **facts, "message": message})
    return EDIT_RUN_EXIT_CODES[status]


def edit_run_command(project: str, args: list[str], facts: dict | None = None) -> int:
    """fea edit-run <project> <run> [options]: edit the values of an EXISTING run in place, with
    the same per-edit rules as `fea copy-run` but with VALIDATION left alone (D3). A run with
    results/ is refused unless --allow-stale-results; a run with convergence children, or a
    "/" run name, is always refused. All-or-nothing, atomic write, no-op writes nothing. Exit 0
    edited / no change, 1 refused / not found / write failed, 2 usage.

    facts: a dict the outcome is written into for edit_run_json (status, message and the body's
    keys); the exit code returned is always EDIT_RUN_EXIT_CODES[status]."""
    from tagging import config_patch, copy_run

    facts = {} if facts is None else facts

    def end(status: str, message: str, **more) -> int:
        facts.update(status=status, message=" ".join(str(message).split()), **more)
        return EDIT_RUN_EXIT_CODES[status]

    try:
        options = _parse_copy_run_args(args, command="edit-run")
        if options["nlgeom"] not in (None, "on", "off"):
            raise _CopyRunUsage(f"--nlgeom takes on or off, got '{options['nlgeom']}'.")
    except _CopyRunUsage as error:
        print(f"\n  {error}\n{EDIT_RUN_USAGE}")
        return end("usage_error", f"{error} Nothing was written.")

    run = options["source"]
    facts.update(run=run)
    project_dir = PROJECTS_DIR / project
    try:
        if "/" in run:
            raise _CopyRunRefused(
                f"'{run}' is a convergence-study child, not a run; it is never edited in place.")
        try:
            run_layout.require_existing_run(project_dir, run)
        except PipelineError as error:
            raise _CopyRunRefused(str(error)) from None
        run_root = run_layout.run_root(project_dir, run)
        if run_layout.is_old_layout(run_root):
            raise _CopyRunRefused(run_layout.old_layout_message(run_root))
        config_path = run_layout.config_file(run_root)
        if not config_path.is_file():
            raise _CopyRunRefused(f"Run '{run}' has no run_config.py.")
        facts.update(config_path=str(config_path))
        run_lock.refuse_if_locked(run_root)      # one writer per run (GM.4.2.a); RunLocked is a PipelineError
        children = run_layout.study_sizes(run_root)
        if children:
            raise _CopyRunRefused(
                f"Run '{run}' has convergence-study children ({', '.join(children)}); they hold "
                f"copies of its old config, so it is never edited in place. Copy the run "
                f"instead (fea copy-run).")
        # "has results" = any file under results/ (a fresh run has the empty folder already, so
        # the folder alone says nothing); stricter than the menu's .frd test on purpose (D4).
        results_folder = run_layout.results_dir(run_root)
        stale = results_folder.is_dir() and any(p.is_file() for p in results_folder.rglob("*"))
        if stale and not options["allow_stale"]:
            raise _EditRunHasResults(
                f"Run '{run}' has results/. Editing its config would leave them describing "
                f"other values. Copy the run instead (fea copy-run), or pass "
                f"--allow-stale-results to edit anyway.")

        original = config_path.read_bytes()
        source_text = original.decode("utf-8")
        written: dict = {}
        new_text, changes = _copy_run_edits(options, source_text, run_root, sync_validation=False,
                                            written=written)
        kept_problem = (copy_run.gravity_kept(source_text, new_text)
                        or copy_run.constraints_kept(source_text, new_text)
                        or copy_run.centrifugal_kept(source_text, new_text, written.get("centrifugal")))
        if kept_problem:
            raise _CopyRunRefused(kept_problem)
        snapshot = copy_run.read_snapshot_from_text(new_text)
    except _CopyRunUsage as error:
        print(f"\n  {error}\n{EDIT_RUN_USAGE}")
        return end("usage_error", f"{error} Nothing was written.")
    except run_lock.RunLocked as error:
        print(f"\n  {error}\n  Nothing was written.\n")
        return end("locked", f"{error} Nothing was written.")
    except _EditRunHasResults as error:
        print(f"\n  {error}\n  Nothing was written.\n")
        return end("has_results", f"{error} Nothing was written.")
    except (_CopyRunRefused, PipelineError, UnicodeDecodeError, OSError) as error:
        print(f"\n  {error}\n  Nothing was written.\n")
        return end("refused", f"{error} Nothing was written.")

    print(f"\n  Project '{project}', run '{run}': {config_path}")
    if new_text == source_text:
        print("  no change - run_config.py was not touched.\n")
        return end("unchanged", f"No change: run '{run}' of project '{project}' holds these values "
                                f"already. run_config.py was not touched.")

    print("  Changes:")
    for line in changes:
        print(f"    - {line}")
    warning = config_patch.check_validation_consistency(snapshot.loads, snapshot.validation)
    if warning:
        print(f"\n  Warning: {warning}")
    facts.update(changes=list(changes), warning=warning or None)
    try:
        _write_config_atomically(config_path, new_text.encode("utf-8"))
    except OSError as error:
        print(f"\n  Could not write run_config.py: {error}\n"
              f"  The original run_config.py is unchanged.\n")
        return end("error", f"Could not write run_config.py: {error}. The original run_config.py is "
                            f"unchanged.", changes=[], warning=None)
    facts.update(written=True, stale_results=bool(stale))
    if stale:
        print(f"\n  Note: {STALE_RESULTS_NOTE}.")
    print("\n  run_config.py updated (mesh, manifest and record untouched).\n")
    return end("edited", f"Edited run '{run}' of project '{project}': run_config.py was updated "
                         f"({len(changes)} change(s)); mesh, manifest and record are untouched."
                         + (f" Note: {STALE_RESULTS_NOTE}." if stale else ""))


RENAME_RUN_USAGE = "Usage:  fea rename-run <project> <run> <new_name> [--json]"

# The status words of `fea rename-run --json` and of `fea rename-project --json` with their exit
# codes (GM.20.2.a; the words are core.run_rename's). Every word but "renamed" and "failed" says
# that nothing was changed. "failed": the rename broke off after it had begun; the body's key
# `undone` is true (every change was taken back, the old name stands) or false (check by hand).
RENAME_RUN_EXIT_CODES = {"renamed": 0, "locked": 1, "refused": 1, "failed": 1, "unknown_project": 1,
                         "usage_error": 2}
RENAME_PROJECT_EXIT_CODES = {"renamed": 0, "locked": 1, "refused": 1, "failed": 1, "unknown_project": 1,
                             "usage_error": 2}


def _rename_refusal_text(error) -> str:
    """The lines of a rename that did not happen, for the form without --json. The three cases are
    told apart by the fault's own status word (core.run_rename), never by its text: a refusal and
    a live lock changed nothing; a rename that broke off says whether its changes were taken back."""
    from core import run_rename
    if error.status == run_rename.FAILED:
        return (f"\n  FAILED: {error}\n  "
                + ("Every change was taken back: the old name stands." if error.undone else
                   "NOT every change was taken back: check the folder by hand before any other command.")
                + "\n")
    if error.status == run_rename.LOCKED:
        return f"\n  REFUSED (locked): {error}\n  Nothing was renamed.\n"
    return f"\n  REFUSED: {error}\n  Nothing was renamed.\n"


def _rename_refusal_message(error) -> str:
    """The same, as the ONE line of the --json body's `message`."""
    from core import run_rename
    text = " ".join(str(error).split())
    if error.status == run_rename.FAILED:
        return text + (" Every change was taken back: the old name stands." if error.undone else
                       " NOT every change was taken back: check the folder by hand before any other "
                       "command.")
    # said once: several refusals of core.run_rename end on these words themselves
    return text if "nothing was renamed" in text.lower() else text + " Nothing was renamed."


def _rename_unexpected(exc: BaseException) -> str:
    """The `message` of a fault that no rename rule names, under --json (status `failed`, `undone`
    false: the door cannot say how the names stand, so it never says that nothing was changed)."""
    return (f"UNEXPECTED ERROR: {type(exc).__name__}: {' '.join(str(exc).split())}. The rename ended on "
            f"a fault the command does not know, so it cannot say that nothing was changed: check the "
            f"folder by hand before any other command.")


def rename_run_command(args: list[str], as_json: bool = False) -> int:
    """fea rename-run <project> <run> <new_name>: rename ONE run (the run screen's Rename run, which
    calls this same function). No prompt. Moves the run folder and the file names inside it that carry
    the run name (also inside convergence-study children), and updates the study manifest; file
    contents of solver output and written reports are never rewritten. Exit 0 = renamed, 1 = refused,
    locked (nothing changed) or failed (broke off: changes undone, or not: the text says which),
    2 = usage.

    as_json (the caller took the exact word --json out of args): ONE JSON object on stdout on every
    path and nothing else. Keys: command, status, exit_code (RENAME_RUN_EXIT_CODES), project, run
    (the OLD name), new_run, run_folder (the folder under the NEW name; null unless renamed), undone
    (true / false under status failed, else null), message."""
    from core import run_rename

    def answer(status: str, message: str, text: str, **more) -> int:
        if as_json:
            body = {"command": "rename-run", "status": status, "exit_code": RENAME_RUN_EXIT_CODES[status],
                    "project": None, "run": None, "new_run": None, "run_folder": None, "undone": None}
            body.update(more)
            body["message"] = message
            _emit_json(body)
        else:
            print(text)
        return RENAME_RUN_EXIT_CODES[status]

    positional = [word for word in args if not word.startswith("-")]
    if len(positional) != 3 or len(positional) != len(args):
        return answer("usage_error",
                      "fea rename-run needs exactly <project>, <run> and <new_name>. Nothing was renamed.",
                      f"\n  fea rename-run needs exactly <project>, <run> and <new_name>.\n{RENAME_RUN_USAGE}")
    project_word, old, new = positional
    named = {"project": project_word, "run": old, "new_run": new}
    try:
        if not project_word.strip():
            raise run_rename.RenameRefused("the project name is empty.",
                                           status=run_rename.UNKNOWN_PROJECT)
        project = project_word      # exact name only: a rename never guesses a project from a prefix
        if project not in list_projects():
            raise run_rename.RenameRefused(f"No project is named exactly '{project}'. Projects: "
                                           f"{', '.join(list_projects()) or 'none'}.",
                                           status=run_rename.UNKNOWN_PROJECT)
        project_dir = PROJECTS_DIR / project
        run_rename.rename_run(project_dir, old, new)
    except run_rename.RenameRefused as error:
        return answer(error.status, _rename_refusal_message(error), _rename_refusal_text(error),
                      **named, undone=error.undone)
    except Exception as exc:  # noqa: BLE001 - under --json ONE body on every path (as job_command)
        if not as_json:
            raise
        return answer("failed", _rename_unexpected(exc), "", **named, undone=False)
    return answer("renamed",
                  f"Renamed run '{old}' to '{new}' in project '{project}'. Old written reports and the "
                  f"text inside solver output keep the old name (history).",
                  f"\n  Renamed run '{old}' to '{new}' in project '{project}'. Old written reports and the "
                  f"text inside solver output keep the old name (history).\n",
                  **named, run_folder=str(run_layout.run_root(project_dir, new)))


RENAME_PROJECT_USAGE = "Usage:  fea rename-project <project> <new_name> [--json]"


def rename_project_command(args: list[str], as_json: bool = False) -> int:
    """fea rename-project <project> <new_name>: rename a whole project (the project screen's Rename
    project, which calls this same function). No prompt. Renames the project folder, the solver files
    of every run (their job name starts with the project name) and PROJECT_NAME in project_config.py.
    Written reports and solver output text keep the old name (history). Exit 0 = renamed, 1 = refused,
    locked (nothing changed) or failed (broke off: changes undone, or not: the text says which),
    2 = usage.

    as_json (the caller took the exact word --json out of args): ONE JSON object on stdout on every
    path and nothing else. Keys: command, status, exit_code (RENAME_PROJECT_EXIT_CODES), project (the
    OLD name), new_project, project_path (the folder under the NEW name; null unless renamed), undone
    (true / false under status failed, else null), message."""
    from core import run_rename

    def answer(status: str, message: str, text: str, **more) -> int:
        if as_json:
            body = {"command": "rename-project", "status": status,
                    "exit_code": RENAME_PROJECT_EXIT_CODES[status],
                    "project": None, "new_project": None, "project_path": None, "undone": None}
            body.update(more)
            body["message"] = message
            _emit_json(body)
        else:
            print(text)
        return RENAME_PROJECT_EXIT_CODES[status]

    positional = [word for word in args if not word.startswith("-")]
    if len(positional) != 2 or len(positional) != len(args):
        return answer("usage_error",
                      "fea rename-project needs exactly <project> and <new_name>. Nothing was renamed.",
                      f"\n  fea rename-project needs exactly <project> and <new_name>.\n{RENAME_PROJECT_USAGE}")
    project_word, new = positional
    named = {"project": project_word, "new_project": new}
    try:
        if not project_word.strip():
            raise run_rename.RenameRefused("the project name is empty.",
                                           status=run_rename.UNKNOWN_PROJECT)
        project = project_word      # exact name only: a rename never guesses a project from a prefix
        run_rename.rename_project(PROJECTS_DIR, project, new)
    except run_rename.RenameRefused as error:
        return answer(error.status, _rename_refusal_message(error), _rename_refusal_text(error),
                      **named, undone=error.undone)
    except Exception as exc:  # noqa: BLE001 - under --json ONE body on every path (as job_command)
        if not as_json:
            raise
        return answer("failed", _rename_unexpected(exc), "", **named, undone=False)
    return answer("renamed",
                  f"Renamed project '{project}' to '{new}'. Every later call must name the project "
                  f"'{new}'. Old written reports and the text inside solver output keep the old name "
                  f"(history).",
                  f"\n  Renamed project '{project}' to '{new}'. Old written reports and the text inside "
                  f"solver output keep the old name (history).\n",
                  **named, project_path=str(PROJECTS_DIR / new))


DELETE_RUN_USAGE = "Usage:  fea delete-run <project> <run> [--yes]"

DELETE_RUN_NOTE = ("Note: the next new run may reuse this run's sequence number (the first free "
                   "run_NN name), and the default tag source of the next new run (the previous "
                   "run's tags) may change.")


class _DeleteRunRefused(Exception):
    """A check that refuses the delete (exit 1, nothing deleted)."""


def _parse_delete_run_args(args: list[str]) -> tuple[str, str, bool]:
    """The words after `fea delete-run` -> (project, run, yes). Exactly two positionals; the only
    option is the flag --yes, before or after them, once. Anything else that starts with "-"
    ("-y", "--yes=1", "--force", a second --yes) is a usage error (_CopyRunUsage, exit 2)."""
    positional: list[str] = []
    yes = False
    for word in args:
        if word == "--yes":
            if yes:
                raise _CopyRunUsage("--yes was given twice.")
            yes = True
        elif word.startswith("-"):
            raise _CopyRunUsage(f"Unknown option '{word}'; the only option is --yes.")
        else:
            positional.append(word)
    if len(positional) != 2:
        raise _CopyRunUsage("fea delete-run needs exactly <project> and <run>.")
    return positional[0], positional[1], yes


def _check_delete_run_name(run: str) -> None:
    """Refuse a run name that is not one plain folder name, BEFORE any path is built (D4)."""
    from pathlib import PureWindowsPath

    problem = None
    if not run.strip():
        problem = "the run name is empty"
    elif run in (".", ".."):
        problem = f"'{run}' is not a run name"
    elif "/" in run or "\\" in run:
        problem = ("it contains a path separator (a convergence-study child like 'run/10mm' is "
                   "not a run; remove a study with the menu, Delete study)")
    elif os.path.isabs(run) or PureWindowsPath(run).is_absolute() or PureWindowsPath(run).drive:
        problem = "it is an absolute path"
    elif run.startswith("~"):
        problem = "it starts with '~'"
    elif "\x00" in run:
        problem = "it contains a NUL character"
    if problem:
        raise _DeleteRunRefused(f"'{run}' is not a valid run name: {problem}.")


def _is_junction(path) -> bool:
    """True for an NTFS directory junction. os.path.isjunction exists from Python 3.12 and is
    always False off Windows; where it is missing the answer is False."""
    # WINDOWS-UNTESTED [W-049]: on Windows an NTFS directory junction is not a symbolic link for os.path.islink, Path.is_symlink, os.lstat or os.walk, so without this test a junction inside a run folder is counted as a plain folder and walked into, and a junction runs/ or run folder passes the symbolic-link refusals; os.path.isjunction (Python 3.12) is assumed to report it; it is always False on macOS and Linux, so nothing changes there | RISK: LOW | VERIFY: on a real Windows machine make a junction (mklink /J) inside a scratch run folder pointing at a folder with files, run `fea delete-run <project> <run>` as a dry run and confirm the junction is counted as one link and its target files are not counted, then make runs/ a junction and confirm the command refuses
    check = getattr(os.path, "isjunction", None)
    return bool(check(path)) if check is not None else False


def _is_link_or_junction(path: Path) -> bool:
    return path.is_symlink() or _is_junction(path)


def _delete_run_counts(run_dir: Path) -> tuple[int, int, int, int]:
    """(files, links, folders, bytes) of a run folder. os.walk never follows links and every
    size comes from lstat, so a link counts as itself and its target is never visited (D6).
    A directory junction (Windows) is treated as a link too and is taken out of dirnames so
    that os.walk does not descend into it."""
    import stat as stat_module

    files = links = folders = size = 0
    for root, dirnames, filenames in os.walk(run_dir, followlinks=False):
        for name in list(dirnames):
            full = os.path.join(root, name)
            if os.path.islink(full):
                links += 1  # a link to a folder: listed in dirnames, never descended
            elif _is_junction(full):
                links += 1
                dirnames.remove(name)  # os.walk would descend into a junction's target
            else:
                folders += 1
        for name in filenames:
            try:
                mode = os.lstat(os.path.join(root, name))
            except OSError:
                files += 1
                continue
            if stat_module.S_ISLNK(mode.st_mode):
                links += 1
            else:
                files += 1
                size += mode.st_size
    return files, links, folders, size


def delete_run_command(args: list[str]) -> int:
    """fea delete-run <project> <run> [--yes]: delete ONE run folder (the menu's Delete a run).
    Dry run unless --yes; both run the same refusal checks. Refuses a run with convergence
    children and a runs/ folder that is a symbolic link, both stricter than the menu. Deletes
    through core.fs_safety.remove_tree with allowed_root = the project's runs folder, exactly as
    the menu. Exit 0 = deleted, or a dry run of a deletable run; 1 = refused / not found / delete
    failed; 2 = usage."""
    try:
        project_word, run, yes = _parse_delete_run_args(args)
    except _CopyRunUsage as error:
        print(f"\n  {error}\n{DELETE_RUN_USAGE}")
        return 2

    try:
        _check_delete_run_name(run)
        if not project_word.strip():
            raise _DeleteRunRefused("the project name is empty.")
        project = resolve_project(project_word)
        project_dir = PROJECTS_DIR / project
        runs_folder = run_layout.runs_dir(project_dir)
        if _is_link_or_junction(runs_folder):
            raise _DeleteRunRefused(
                f"The runs folder of '{project}' is a symbolic link ({runs_folder}); the command "
                f"never deletes through it.")
        try:
            run_layout.require_existing_run(project_dir, run)
        except PipelineError as error:
            raise _DeleteRunRefused(str(error)) from None
        if run not in run_layout.list_runs(project_dir):
            raise _DeleteRunRefused(
                f"No run is named exactly '{run}' in '{project}' (the name must match its folder "
                f"letter for letter). Runs: {', '.join(run_layout.list_runs(project_dir))}.")
        run_dir = run_layout.run_root(project_dir, run)
        if _is_link_or_junction(run_dir) or not run_dir.is_dir():
            raise _DeleteRunRefused(f"'{run_dir}' is a symbolic link or not a folder.")
        if run_dir.resolve().parent != runs_folder.resolve():
            raise _DeleteRunRefused(
                f"'{run_dir}' is not a direct child of the runs folder '{runs_folder}'.")
        children = run_layout.study_sizes(run_dir)
        if children:
            raise _DeleteRunRefused(
                f"Run '{run}' has convergence-study children ({', '.join(children)}). Remove the "
                f"study with the menu (Delete study) first; in a terminal use: "
                f"fea delete-study {project} {run}.")
        try:                                     # one writer per run (GM.4.2.a): never under a writer
            run_lock.refuse_if_locked(run_dir)
        except run_lock.RunLocked as locked:
            raise _DeleteRunRefused(str(locked)) from None
    except _DeleteRunRefused as error:
        print(f"\n  REFUSED: {error}\n  Nothing was deleted.\n")
        return 1

    files, links, folders, size = _delete_run_counts(run_dir)
    print(f"\n  Project '{project}', run '{run}': {run_dir}")
    print(f"  Would remove: {files} file(s), {links} link(s) (not followed), {folders} "
          f"folder(s) inside it, {size} bytes." if not yes else
          f"  Removing: {files} file(s), {links} link(s) (not followed), {folders} "
          f"folder(s) inside it, {size} bytes.")
    print(f"  {DELETE_RUN_NOTE}")
    if not yes:
        print(f"\n  DRY RUN - nothing was deleted. To delete this run:\n"
              f"    fea delete-run {project} {run} --yes\n")
        return 0

    print("  " + open_files_warning())
    try:
        remove_tree(run_dir, allowed_root=runs_folder)
        if run_dir.exists():
            raise PipelineError(f"'{run_dir}' is still there after the delete.")
    except (PipelineError, OSError) as error:
        print(f"\n  {error}")
        if run_dir.is_dir() and not run_dir.is_symlink():
            try:
                left = sorted(entry.name for entry in os.scandir(run_dir))
            except OSError:
                left = []
            print(f"  What remains in {run_dir} (top level): {', '.join(left) or 'nothing listed'}.")
        print(f"  FAILED: run '{run}' was NOT fully deleted. Remove what is left of "
              f"{run_dir} by hand if needed.\n")
        return 1
    print(f"\n  Deleted run '{run}' of project '{project}': {run_dir}\n")
    return 0


DELETE_STUDY_USAGE = "Usage:  fea delete-study <project> <run> [--yes]"

DELETE_STUDY_NOTE = ("Note: the base run itself is NOT deleted. An already written report in the run "
                     "keeps its old convergence section, whose plot links will point at deleted "
                     "files until the report is written again; a new study starts fresh; "
                     "`fea delete-run` is allowed for the run afterwards.")

_STUDY_SIZE_TOKEN = None  # compiled on first use (re is imported lazily like the other helpers)


def _parse_delete_study_args(args: list[str]) -> tuple[str, str, bool]:
    """Same grammar as fea delete-run (two positionals, --yes only); only the words differ."""
    try:
        return _parse_delete_run_args(args)
    except _CopyRunUsage as error:
        raise _CopyRunUsage(str(error).replace("fea delete-run", "fea delete-study")) from None


def _validate_study_manifest(manifest, run: str, project_dir: Path, study_resolved: Path) -> list[str]:
    """The run_name of every manifest size entry, each checked to be exactly '<run>/<size>mm' and
    to resolve to a DIRECT child of the study folder. Raises _DeleteRunRefused for the first bad
    entry (the menu's function trusts these names blindly; this command does not, D3)."""
    import re

    global _STUDY_SIZE_TOKEN
    if _STUDY_SIZE_TOKEN is None:
        _STUDY_SIZE_TOKEN = re.compile(r"^[0-9]+(\.[0-9]+)?(e[-+]?[0-9]+)?mm$")
    if not isinstance(manifest, dict) or not isinstance(manifest.get("sizes", []), list):
        raise _DeleteRunRefused("the study manifest is not in the expected form (no 'sizes' list).")
    names = []
    for entry in manifest.get("sizes", []):
        name = entry.get("run_name") if isinstance(entry, dict) else None
        if not isinstance(name, str):
            raise _DeleteRunRefused(f"a manifest entry has no run_name text: {entry!r}.")
        parts = name.split("/")
        if len(parts) != 2 or parts[0] != run or not _STUDY_SIZE_TOKEN.match(parts[1]):
            raise _DeleteRunRefused(
                f"the manifest names '{name}', which is not '{run}/<size>mm'; the study "
                f"is not deleted (it could point at another run).")
        child = run_layout.run_root(project_dir, name)
        if child.resolve().parent != study_resolved:
            raise _DeleteRunRefused(
                f"the manifest entry '{name}' does not resolve to a folder directly inside the "
                f"study folder '{study_resolved}'.")
        names.append(name)
    return names


def delete_study_command(args: list[str]) -> int:
    """fea delete-study <project> <run> [--yes]: delete the convergence study of ONE run (the
    menu's Delete study). A study has no name; it is addressed by its base run, which is not
    deleted. Dry run unless --yes; both run the same refusal checks, all before any deletion.
    Re-implements the deletion with allowed_root (the menu's function takes none and trusts the
    manifest names) and checks the end state itself. Exit 0 = deleted, or a dry run of a
    deletable study; 1 = refused / not found / delete failed; 2 = usage."""
    import json

    try:
        project_word, run, yes = _parse_delete_study_args(args)
    except _CopyRunUsage as error:
        print(f"\n  {error}\n{DELETE_STUDY_USAGE}")
        return 2

    try:
        _check_delete_run_name(run)
        if not project_word.strip():
            raise _DeleteRunRefused("the project name is empty.")
        project = resolve_project(project_word)
        project_dir = PROJECTS_DIR / project
        runs_folder = run_layout.runs_dir(project_dir)
        if _is_link_or_junction(runs_folder):
            raise _DeleteRunRefused(
                f"The runs folder of '{project}' is a symbolic link ({runs_folder}); the command "
                f"never deletes through it.")
        try:
            run_layout.require_existing_run(project_dir, run)
        except PipelineError as error:
            raise _DeleteRunRefused(str(error)) from None
        if run not in run_layout.list_runs(project_dir):
            raise _DeleteRunRefused(
                f"No run is named exactly '{run}' in '{project}' (the name must match its folder "
                f"letter for letter). Runs: {', '.join(run_layout.list_runs(project_dir))}.")
        run_dir = run_layout.run_root(project_dir, run)
        if _is_link_or_junction(run_dir) or not run_dir.is_dir():
            raise _DeleteRunRefused(f"'{run_dir}' is a symbolic link or not a folder.")
        if run_dir.resolve().parent != runs_folder.resolve():
            raise _DeleteRunRefused(
                f"'{run_dir}' is not a direct child of the runs folder '{runs_folder}'.")
        studies_folder = run_layout.studies_dir(run_dir)
        study_folder = run_layout.study_dir(run_dir)
        for label, folder in (("studies folder", studies_folder), ("study folder", study_folder)):
            if _is_link_or_junction(folder):
                raise _DeleteRunRefused(
                    f"The {label} '{folder}' is a symbolic link; the command never deletes "
                    f"through it.")
        try:
            # Never under a live study, solve or mesh build (GM.20.2.b2): the base run and each
            # size run; read only. Refused also as a dry run. Read BEFORE the manifest is looked
            # for (round 2): a study that is being written has no manifest yet.
            run_lock.refuse_if_locked(run_dir)
        except run_lock.RunLocked as locked:
            raise _DeleteRunRefused(str(locked)) from None
        manifest_path = run_layout.study_manifest_file(run_dir)
        if (not study_folder.is_dir() or _is_link_or_junction(manifest_path)
                or not manifest_path.is_file()):
            raise _DeleteRunRefused(
                f"No convergence study exists for '{run}' - nothing to delete. (A study folder "
                f"without its convergence_study.json is not offered by the menu either; no "
                f"command removes it.)")
        if study_folder.resolve() != run_layout.study_dir(runs_folder.resolve() / run):
            raise _DeleteRunRefused(
                f"'{study_folder}' does not resolve to the study folder of run '{run}'.")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise _DeleteRunRefused(f"the study manifest cannot be read: {error}") from None
        sizes = _validate_study_manifest(manifest, run, project_dir, study_folder.resolve())
    except _DeleteRunRefused as error:
        print(f"\n  REFUSED: {error}\n  Nothing was deleted.\n")
        return 1

    files, links, folders, size = _delete_run_counts(study_folder)
    others = sorted(entry.name for entry in os.scandir(studies_folder)
                    if entry.name != study_folder.name)
    print(f"\n  Project '{project}', convergence study of run '{run}': {study_folder}")
    print(f"  Size runs in the manifest: {', '.join(sizes) or 'none'}.")
    print((f"  Removing: " if yes else "  Would remove: ")
          + f"{files} file(s), {links} link(s) (not followed), {folders} folder(s) inside it, "
          f"{size} bytes (the whole study folder, also a size folder the manifest does not list).")
    print(f"  The studies folder is removed too only if it is then empty"
          + (f" (it also holds: {', '.join(others)}, so it stays)." if others else "."))
    print(f"  {DELETE_STUDY_NOTE}")
    if not yes:
        print(f"\n  DRY RUN - nothing was deleted. To delete this study:\n"
              f"    fea delete-study {project} {run} --yes\n")
        return 0

    print("  " + open_files_warning())
    try:
        remove_tree(study_folder, allowed_root=studies_folder)
    except (PipelineError, OSError) as error:
        print(f"\n  {error}")
    if os.path.lexists(study_folder):
        try:
            left = sorted(entry.name for entry in os.scandir(study_folder))
        except OSError:
            left = []
        print(f"  What remains in {study_folder} (top level): {', '.join(left) or 'nothing listed'}.")
        print(f"  FAILED: the study of run '{run}' was NOT fully deleted. The menu no longer "
              f"offers it if its manifest is gone; remove what is left of {study_folder} by hand.\n")
        return 1
    try:
        if (studies_folder.is_dir() and not _is_link_or_junction(studies_folder)
                and not any(studies_folder.iterdir())):
            studies_folder.rmdir()
    except OSError as error:
        print(f"\n  Note: the empty studies folder '{studies_folder}' could not be removed: {error}")
    print(f"\n  Deleted the convergence study of run '{run}' of project '{project}': "
          f"{study_folder}\n  The run '{run}' itself was not deleted.\n")
    return 0


DELETE_PROJECT_USAGE = "Usage:  fea delete-project <project> [--yes] [--confirm-name NAME]"

DELETE_PROJECT_NOTE = (
    "Note: a run that is in progress cannot be detected (no lock or marker exists); do not delete "
    "a project while a solve is running in it (accepted limit). A project folder is recognised by "
    "its project_config.py; a folder without one is not a project and is not deletable here.")


def _parse_delete_project_args(args: list[str]) -> tuple[str, bool, str | None]:
    """The words after `fea delete-project` -> (project word, yes, confirm_name). Exactly one
    positional; options are the flag --yes (once) and --confirm-name NAME (once, the name is the
    next word, whatever it looks like). Any other word that starts with "-" ("-y", "--yes=1",
    "--confirm-name=x", "--force") is a usage error (_CopyRunUsage, exit 2)."""
    positional: list[str] = []
    yes = False
    confirm: str | None = None
    words = list(args)
    index = 0
    while index < len(words):
        word = words[index]
        if word == "--yes":
            if yes:
                raise _CopyRunUsage("--yes was given twice.")
            yes = True
        elif word == "--confirm-name":
            if confirm is not None:
                raise _CopyRunUsage("--confirm-name was given twice.")
            if index + 1 >= len(words):
                raise _CopyRunUsage("--confirm-name needs the project name after it.")
            index += 1
            confirm = words[index]
        elif word.startswith("-"):
            raise _CopyRunUsage(
                f"Unknown option '{word}'; the options are --yes and --confirm-name NAME.")
        else:
            positional.append(word)
        index += 1
    if len(positional) != 1:
        raise _CopyRunUsage("fea delete-project needs exactly one <project>.")
    return positional[0], yes, confirm


def _check_delete_project_name(word: str) -> None:
    """Refuse a project word that is not one plain folder name, BEFORE any path is built."""
    from pathlib import PureWindowsPath

    problem = None
    if not word.strip():
        problem = "the project name is empty"
    elif word in (".", ".."):
        problem = f"'{word}' is not a project name"
    elif "/" in word or "\\" in word:
        problem = "it contains a path separator (give the project's folder name only)"
    elif os.path.isabs(word) or PureWindowsPath(word).is_absolute() or PureWindowsPath(word).drive:
        problem = "it is an absolute path"
    elif word.startswith("~"):
        problem = "it starts with '~'"
    elif "\x00" in word:
        problem = "it contains a NUL character"
    if problem:
        raise _DeleteRunRefused(f"'{word}' is not a valid project name: {problem}.")


def _delete_project_study_children(project_dir: Path) -> tuple[int, int]:
    """(runs holding convergence-study children, number of those children), read without
    following a link: a runs/ folder or a run folder that is a link is skipped."""
    runs_folder = run_layout.runs_dir(project_dir)
    if _is_link_or_junction(runs_folder) or not runs_folder.is_dir():
        return 0, 0
    runs_with = children = 0
    try:
        names = run_layout.list_runs(project_dir)
    except OSError:
        return 0, 0
    for name in names:
        run_dir = run_layout.run_root(project_dir, name)
        if _is_link_or_junction(run_dir):
            continue
        try:
            sizes = run_layout.study_sizes(run_dir)
        except (OSError, ValueError):
            continue
        if sizes:
            runs_with += 1
            children += len(sizes)
    return runs_with, children


def delete_project_command(args: list[str]) -> int:
    """fea delete-project <project> [--yes] [--confirm-name NAME]: delete a WHOLE project folder
    (the menu's Delete this project). Dry run by default: prints what would be removed, deletes
    nothing. Deleting needs --yes AND --confirm-name equal to the exact full project name (the
    menu's typed-name bar). The project word must be the folder name exactly (no prefix or
    substring matching), one plain name, a DIRECT child of the projects folder; the projects
    folder and the project folder must not be links. Deletes through
    core.fs_safety.remove_tree with allowed_root = the projects folder, as the menu, and prints
    "Deleted" only after checking the end state (project gone, siblings intact). Exit 0 = deleted,
    or a dry run of a deletable project; 1 = refused / not found / delete failed; 2 = usage.
    No --json (INCOMPLETE, like delete-run and delete-study)."""
    try:
        project_word, yes, confirm = _parse_delete_project_args(args)
    except _CopyRunUsage as error:
        print(f"\n  {error}\n{DELETE_PROJECT_USAGE}")
        return 2

    try:
        _check_delete_project_name(project_word)
        projects_root = PROJECTS_DIR  # read at call time (tests patch it)
        if _is_link_or_junction(projects_root):
            raise _DeleteRunRefused(
                f"The projects folder ({projects_root}) is a symbolic link; the command never "
                f"deletes through it.")
        if not projects_root.is_dir():
            raise _DeleteRunRefused(f"The projects folder ({projects_root}) does not exist.")
        projects = list_projects()
        project_dir = projects_root / project_word
        if project_word not in projects:
            if os.path.lexists(project_dir) and project_word not in os.listdir(projects_root):
                detail = (" (a folder differing only in letter case exists; the name must match "
                          "its folder letter for letter)")
            elif os.path.lexists(project_dir):
                detail = (" ('" + project_word + "' has no project_config.py, so it is not a "
                          "project and is not deletable here)")
            else:
                detail = ""
            raise _DeleteRunRefused(
                f"No project is named exactly '{project_word}'{detail}. Projects: "
                f"{', '.join(projects) or 'none'}.")
        project = project_word
        if _is_link_or_junction(project_dir) or not project_dir.is_dir():
            raise _DeleteRunRefused(
                f"The project folder '{project_dir}' is a symbolic link or not a folder; the "
                f"command never deletes through it.")
        if project_dir.resolve().parent != projects_root.resolve():
            raise _DeleteRunRefused(
                f"'{project_dir}' is not a direct child of the projects folder '{projects_root}'.")
        try:                                     # one writer per run (GM.4.2.a): no run of it is being written
            run_lock.refuse_if_project_locked(project_dir)
        except run_lock.RunLocked as locked:
            raise _DeleteRunRefused(str(locked)) from None
    except _DeleteRunRefused as error:
        print(f"\n  REFUSED: {error}\n  Nothing was deleted.\n")
        return 1

    files, links, folders, size = _delete_run_counts(project_dir)
    try:
        run_count = len(run_layout.list_runs(project_dir)) if not _is_link_or_junction(
            run_layout.runs_dir(project_dir)) else 0
    except OSError:
        run_count = 0
    runs_with, children = _delete_project_study_children(project_dir)
    print(f"\n  Project '{project}': {project_dir}")
    print((f"  Removing: " if yes else "  Would remove: ")
          + f"{files} file(s), {links} link(s) (not followed), {folders} folder(s) inside it, "
          f"{size} bytes.")
    print(f"  It holds {run_count} run(s); {children} convergence-study size run(s) in "
          f"{runs_with} run(s) are removed with it (they sit inside the runs).")
    print(f"  This deletes geometry, tags and every run, with no undo; meshes and results are "
          f"not kept in git.")
    print(f"  {DELETE_PROJECT_NOTE}")
    print("  " + open_files_warning())

    if not yes:
        if confirm is not None and confirm != project:
            print(f"  Note: --confirm-name '{confirm}' does not match '{project}' exactly; "
                  f"a delete would be refused.")
        print(f"\n  DRY RUN - nothing was deleted. To delete this project, repeat the command "
              f"with both options:\n"
              f"    fea delete-project {project} --yes --confirm-name {project}\n")
        return 0

    if confirm is None:
        print(f"\n  REFUSED: deleting a whole project needs --confirm-name {project} as well as "
              f"--yes (the menu makes you type the full name).\n  Nothing was deleted.\n")
        return 1
    if confirm != project:
        print(f"\n  REFUSED: --confirm-name '{confirm}' is not exactly the project name "
              f"'{project}' (case and every letter must match).\n  Nothing was deleted.\n")
        return 1

    siblings = sorted(name for name in os.listdir(projects_root) if name != project)
    problem = None
    try:
        remove_tree(project_dir, allowed_root=projects_root)
    except (PipelineError, OSError) as error:
        print(f"\n  {error}")
        problem = "the delete reported an error"
    if problem is None and os.path.lexists(project_dir):
        problem = f"'{project_dir}' is still there after the delete"
    if problem is None:
        try:
            after = sorted(os.listdir(projects_root))
        except OSError:
            after = []
        if after != siblings:
            problem = (f"the other entries of '{projects_root}' are not as before "
                       f"(before: {', '.join(siblings) or 'none'}; after: "
                       f"{', '.join(after) or 'none'})")
    if problem is not None:
        print(f"\n  {problem[0].upper() + problem[1:]}.")
        if project_dir.is_dir() and not project_dir.is_symlink():
            try:
                left = sorted(entry.name for entry in os.scandir(project_dir))
            except OSError:
                left = []
            print(f"  What remains in {project_dir} (top level): {', '.join(left) or 'nothing listed'}.")
        print(f"  FAILED: project '{project}' was NOT fully deleted. Check the folders above and "
              f"remove what is left of {project_dir} by hand if needed.\n")
        return 1
    print(f"\n  Deleted project '{project}': {project_dir}\n")
    return 0


def choose_run_from(project: str, runs: list[str]) -> str | None:
    """Pick one run from an already-filtered list, labelled with its mesh/
    solved state. Shared by choose_run() (no filtering) and the run-analysis
    path (pre-filtered to only runs with a built mesh)."""
    if not runs:
        print(f"\n  {project} has no runs. Create one under "
              f"{PROJECTS_DIR / project}/runs/<n>/run_config.py\n")
        return None
    if len(runs) == 1:
        return runs[0]

    labels = []
    for run in runs:
        marks = run_marks(project, run)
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


def _flatten_groups(groups: list[tuple[str, list[tuple[str, str]]]]):
    """Turn [(heading, [(key, label), ...]), ...] into the options and the headings of
    choose(): a group with no entries is left out, its heading with it."""
    options: list[tuple[str, str]] = []
    headings: dict[str, str] = {}
    for heading, entries in groups:
        if entries:
            headings[entries[0][0]] = heading
            options.extend(entries)
    return options, headings


def _run_line(project: str, run: str) -> str:
    """One run on the project screen: its mesh status (the one wording of every screen,
    mesh_run_state.mesh_label) and what it holds."""
    from meshing import mesh_run_state

    if run_layout.is_old_layout(run_dir_of(project, run)):
        return f"{run:<24} {run_layout.OLD_LAYOUT_LABEL}"
    job = job_state(project, run)
    mark = (job_project_mark(job, job_study(project, run), job_is_check(project, run))
            if job is not None else None)
    if mark is not None:
        # A background run that works, was stopped, failed or did not finish stands IN THE PLACE
        # of the marks (one status on the line; beside the marks it could contradict them).
        return f"{run:<24} {mesh_run_state.mesh_label(mesh_status(project, run))}   ({mark})"
    marks = [m for m in run_marks(project, run) if m != "meshed"]
    return (f"{run:<24} {mesh_run_state.mesh_label(mesh_status(project, run))}"
            + (f"   ({', '.join(marks)})" if marks else ""))


# --------------------------------------------------------------------------- #
# A run in the background, from the menu (GM.4.3.b1). Every fact comes from the three job
# commands through job_body(); only the words of the screen are made here.
# --------------------------------------------------------------------------- #

def background_run_offered() -> bool:
    """Whether this system has a background job at all (`fea start-run` is refused on win32)."""
    # WINDOWS-UNTESTED [W-GM43B1-1]: on win32 the run screen does not show "Run in the background" (start-run is refused there, W-GM42B-2); the screen was not run on Windows | RISK: LOW | VERIFY: on Windows open the run screen of a meshed run: SOLVE holds "Run an analysis" only
    return sys.platform != "win32" and hasattr(os, "killpg")


def job_state(project: str, run: str) -> dict | None:
    """What `fea run-status <project> <run>` says now (job_body; read only), or None when the run
    has no job record. The file is looked for first so that a screen with many runs asks the
    process listing only for runs that have a job."""
    from core import job_json
    try:
        if not os.path.lexists(run_layout.job_record_file(run_dir_of(project, run))):
            return None
    except (OSError, PipelineError):
        return None
    body = job_body("run-status", project, run)
    return None if body["status"] == job_json.NO_JOB else body


def job_since(started_at) -> str:
    """The start time of a job for a screen line: "19:21" when it started today, else with its
    date, "24 Dec 22:10"; the text of the record as it stands when it is no date."""
    import datetime
    try:
        at = datetime.datetime.strptime(str(started_at), "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return str(started_at)
    if at.date() == datetime.date.today():
        return at.strftime("%H:%M")
    return f"{at.day} {at.strftime('%b %H:%M')}"


def job_elapsed(seconds) -> str:
    """Seconds as "45 s", "12 min" or "2 h 05 min" (never bare seconds beyond a minute)."""
    if type(seconds) is not int:
        return "time not known"
    if seconds < 60:
        return f"{seconds} s"
    if seconds < 3600:
        return f"{seconds // 60} min"
    return f"{seconds // 3600} h {seconds % 3600 // 60:02d} min"


def job_running(job: dict | None) -> bool:
    from core import job_json
    return job is not None and job["status"] == job_json.RUNNING


def job_study(project: str, run: str) -> str | None:
    """The sizes text when the run's job is a convergence study (`fea start-study`, GM.20.2.b2),
    else None (a plain run, or no job). Read from the job's record: the body of run-status
    carries no key for it."""
    from core import run_job
    try:
        return run_job.study_sizes_of(run_job.read_record(run_dir_of(project, run)))
    except (OSError, PipelineError):
        return None


def job_study_description(project: str, run: str) -> str | None:
    """What the run's job studies, for the screen lines that name a study job (G6.5.2.g): the one
    description of core/run_job.study_description ("sizes <text>" for a job of --sizes alone,
    else also the refinement until settled, the quantities added from the stored results or the
    quantities watched), or None when the job is no convergence study (or there is no job).
    job_study keeps its meaning (the sizes text; "" for a job without --sizes)."""
    from core import run_job
    try:
        record = run_job.read_record(run_dir_of(project, run))
    except (OSError, PipelineError):
        return None
    return run_job.study_description(record) if run_job.kind_of(record) == run_job.KIND_STUDY else None


def job_is_check(project: str, run: str) -> bool:
    """Whether the run's job is a determinism check (`fea start-check`, GM.20.2.c4), from the
    job's record (run_job.kind_of)."""
    from core import run_job
    try:
        return run_job.kind_of(run_job.read_record(run_dir_of(project, run))) == run_job.KIND_CHECK
    except (OSError, PipelineError):
        return False


def job_is_buckling(project: str, run: str) -> bool:
    """G5.2.2.f round 2 (R2-1, CRITIC_WORK C-1 b): whether the run's results folder holds a file of a
    buckling result (solving.analysis_options.buckling_result_file: only looked for, never opened).
    Every run start removes the files of the earlier solve, so beside a job whose run answered `ok`
    it says that the job solved a buckling run. A fault of the lookup is not caught (as has_results):
    the screen never falls back to the line of a static run."""
    from solving import analysis_options
    return analysis_options.buckling_result_file(run_dir_of(project, run)) is not None


def job_buckling_phrase(project: str, run: str) -> str | None:
    """G5.2.2.j: None when the run's results folder holds no file of a buckling result (job_is_buckling);
    else the Status phrase of the run's summary for a buckling run that answered ok, read from the run's
    files by postprocessing.run_summary.buckling_status_phrase ("COMPLETED - result trusted" for a run
    whose buckling validation case passed, else "COMPLETED - buckling factors not checked yet"). A fault
    of the lookup is not caught (as job_is_buckling)."""
    if not job_is_buckling(project, run):
        return None
    from postprocessing import run_summary
    return run_summary.buckling_status_phrase(run_layout.results_dir(run_dir_of(project, run)))


def check_ended_lines(job: dict) -> list[str]:
    """job_ended_lines for a job that is a determinism check: repeatability only."""
    from core import job_json
    status, result = job["status"], job["result"]
    name = "Background determinism check"
    if status == job_json.STOPPED:
        return [f"{name} was stopped before it completed: nothing is established about "
                f"repeatability. The results of this run itself were not touched."]
    if status == job_json.LOST:
        return [f"{name} did not finish: its process ended without a result (killed, or the "
                f"machine was restarted). Nothing is established about repeatability."]
    if not isinstance(result, dict):
        return [f"{name}: {job['message']}"]
    word = result.get("status")
    entry = next((r for r in result.get("results") or [] if isinstance(r, dict)), {})
    threads = entry.get("threads", "?")
    count = f"{threads} thread" + ("" if threads == 1 else "s")
    if word == job_json.DETERMINISTIC:
        return [f"{name}: the solve is reproducible at {count} ({entry.get('trials', '?')} solves "
                f"compared). This is about repeatability only."]
    if word == job_json.NON_DETERMINISTIC:
        return [f"{name}: the solve is NOT reproducible at {count} (the solves differ)."]
    if word == job_json.NOT_COMPARED:
        return [f"{name}: one solve, nothing compared; nothing is established."]
    said = [line.strip() for line in str(result.get("message") or "").splitlines() if line.strip()]
    return [f"{name} failed: {said[0] if said else word}"]


def check_project_mark(job: dict) -> str | None:
    """job_project_mark for a job that is a determinism check: repeatability only."""
    from core import job_json
    status, result = job["status"], job["result"]
    if status == job_json.RUNNING:
        return f"determinism check running in the background since {job_since(job['started_at'])}"
    if status == job_json.STOPPED:
        return "background determinism check stopped"
    if status == job_json.LOST:
        return "background determinism check did not finish"
    if not isinstance(result, dict) or result.get("status") == job_json.DETERMINISTIC:
        return None
    if result.get("status") == job_json.NON_DETERMINISTIC:
        return "background determinism check: NOT reproducible"
    if result.get("status") == job_json.NOT_COMPARED:
        return "background determinism check: nothing compared"
    return "background determinism check failed"


def study_ended_lines(job: dict, sizes: str, described: str | None = None) -> list[str]:
    """job_ended_lines for a job that is a convergence study: the lines name the study and its
    sizes; none says anything about the results of the run itself. described (G6.5.2.g): what the
    study does (job_study_description), named in place of "sizes <sizes>"; None: that text."""
    from core import job_json
    status, result = job["status"], job["result"]
    name = f"Background study ({described if described is not None else f'sizes {sizes}'})"
    if status == job_json.STOPPED:
        return [f"{name} was stopped before it completed. The results of this run itself were "
                f"not touched; start the study again when needed."]
    if status == job_json.LOST:
        return [f"{name} did not finish: its process ended without a result (killed, or the "
                f"machine was restarted). Run the study again."]
    if not isinstance(result, dict):
        return [f"{name}: {job['message']}"]
    word = result.get("status")
    if word == job_json.OK and result.get("added_from_stored") is True:
        # G6.5.6.a (G6.23.2.a item 1): a job of the add form (--watch without --sizes) built and
        # solved nothing; on a study made by --auto its result carries the STORED auto, whose stop
        # is that of the earlier --auto job, never of this one: the add line, never a stop line.
        return [_added_ended_line(name, result)]
    if word == job_json.OK and isinstance(result.get("auto"), dict):
        line = _auto_ended_line(result, described if described is not None else f"sizes {sizes}")
        if line is not None:
            return [line]
    if word == job_json.OK:
        return [f"{name} finished: every size was solved and recorded. Its verdict: "
                f"\"Check mesh convergence\"."]
    said = [line.strip() for line in str(result.get("message") or "").splitlines() if line.strip()]
    if word == job_json.SIZE_FAILED:
        failed = ", ".join(f"{entry.get('element_size'):g} mm" for entry in result.get("failed") or []
                           if isinstance(entry, dict) and isinstance(entry.get("element_size"), (int, float)))
        return [f"{name} ended with a failed size: {failed or 'see the study'} was not recorded. "
                f"The other sizes are in the study: \"Check mesh convergence\"."]
    head = {job_json.ERROR: f"{name} failed",
            job_json.REFUSED: f"{name} was refused, nothing was built",
            job_json.RESOURCE_STOP: f"{name} stopped at a resource limit",
            }.get(word, f"{name} ended: {word}")
    return [head + (f": {said[0]}" if said else ".")]


def _auto_ended_line(result: dict, described: str) -> str | None:
    """G6.5.3.b: the ended line of a background --auto study that ended ok, naming its stop from the
    stored body with the door's own head (tools.convergence.auto_stop_head; for node_ceiling and
    memory_budget the clause made from the stored stop_detail, as the body does not hold the door's
    clause) and, at a stop other than settled, the door's "The study did not settle: ..." sentence
    (auto_held_text) where the body holds what it needs. None when the stored auto record cannot
    give a head: the line of before is then printed."""
    from tools import convergence
    auto = result["auto"]
    try:
        head = convergence.auto_stop_head(auto)
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    held = ""
    if auto.get("stop") != "settled":
        try:
            records = (result.get("manifest") or {}).get("records") or []
            limit = auto["limits"][convergence.STOP_RULE_DISPLACEMENT]
            held = " " + convergence.auto_held_text(auto, records, result.get("watched"), limit)
        except (KeyError, TypeError, ValueError, AttributeError, IndexError):
            held = ""
    return (f"Background study, {described}, finished: {head}{held} Its verdict: \"Check mesh "
            f"convergence\".")


def _added_ended_line(name: str, result: dict) -> str:
    """G6.5.6.a (G6.23.2.a item 1): the ended line of a background job of the add form (`fea
    start-study <project> <run> --watch ...`, the result's added_from_stored true), on a study made
    by --auto or not: after the job's name, the line the add call itself prints,
    tools.convergence.added_line of the recorded sizes of the result ("Added from the stored
    results of 3 sizes (6, 5, 4 mm); nothing was meshed or solved."). Such a job built and solved
    nothing, so the line names no stop and no step (a stored auto record belongs to the earlier
    --auto job). Sizes that are no list of numbers give the same line without the sizes."""
    from tools import convergence
    sizes = result.get("sizes")
    if (isinstance(sizes, list) and sizes
            and all(isinstance(size, (int, float)) and not isinstance(size, bool) for size in sizes)):
        added = convergence.added_line([float(size) for size in sizes])
    else:
        added = "Added from the stored results; nothing was meshed or solved."
    return f"{name} finished. {added} Its verdict: \"Check mesh convergence\"."


def job_ended_lines(job: dict, study: str | None = None, check: bool = False,
                    buckling: bool | str = False, *, described: str | None = None) -> list[str]:
    """The line(s) the run screen shows above its entries for a job that has ENDED, from the
    answer of `fea run-status` at that moment. They stand for as long as the job's record does
    (the next solve, mesh build or report removes it: run_job.clear_ended). study: the sizes
    text when the job is a convergence study (job_study); the lines then name the study. check:
    the job is a determinism check (job_is_check); the lines then name the check. buckling: the
    run holds a buckling result (job_is_buckling); an `ok` answer then gives the Status phrase of
    the run's summary (run_summary.STATUS_BUCKLING), never "every check passed": no check of a
    buckling result existed (G5.2.2.f round 2). G5.2.2.j: buckling may be that phrase itself
    (job_buckling_phrase: "COMPLETED - result trusted" for a run whose buckling case passed), which
    an `ok` answer then gives; True gives run_summary.STATUS_BUCKLING as before. Every other line is
    the same with or without it. described (G6.5.2.g): for a study job, what the study does
    (job_study_description), named in place of "sizes <study>"; None: that text, as before."""
    from core import job_json
    if check:
        return check_ended_lines(job)
    if study is not None:
        return study_ended_lines(job, study, described)
    status, result = job["status"], job["result"]
    if status == job_json.STOPPED:
        return ["Background run was stopped. The run has no usable results (the files on disk are "
                "incomplete or of an earlier solve); solve it again when needed."]
    if status == job_json.LOST:
        return ["Background run did not finish: its process ended without a result (killed, or "
                "the machine was restarted). Solve the run again."]
    if not isinstance(result, dict):
        # No answer of a run to show (run-status itself met a fault): its own line, unchanged.
        return [f"Background run: {job['message']}"]
    if result.get("status") == job_json.OK:
        if buckling:
            from postprocessing import run_summary
            phrase = buckling if isinstance(buckling, str) else run_summary.STATUS_BUCKLING
            return [f"Background run finished: {phrase}."]
        return ["Background run finished: every check passed."]
    said = [line.strip() for line in str(result.get("message") or "").splitlines() if line.strip()]
    # Plain words per verdict (no status word of the code on the screen); a word this table does
    # not hold keeps the form with the word itself.
    head = {job_json.ERROR: "Background run failed",
            job_json.UNTRUSTED: "Background run finished, but its results are not trusted",
            job_json.RESOURCE_STOP: "Background run stopped at a resource limit",
            }.get(result.get("status"), f"Background run ended: {result.get('status')}")
    lines = [head + (f": {said[0]}" if said else ".")]
    if result.get("status") == job_json.RESOURCE_STOP:
        lines.append('To answer the question of this stop, use "Run an analysis".')
    return lines


def job_project_mark(job: dict, study: str | None = None, check: bool = False) -> str | None:
    """What stands in place of a run's marks on the project screen, or None (the ordinary marks:
    no job to show, a job that ended ok, or a state that could not be read). study: the sizes
    text when the job is a convergence study; the mark then names the study. check: the job is a
    determinism check."""
    from core import job_json
    if check:
        return check_project_mark(job)
    status = job["status"]
    if study is not None:
        if status == job_json.RUNNING:
            return f"convergence study running in the background since {job_since(job['started_at'])}"
        if status == job_json.STOPPED:
            return "background study stopped"
        if status == job_json.LOST:
            return "background study did not finish"
        if not isinstance(job["result"], dict) or job["result"].get("status") == job_json.OK:
            return None
        if job["result"].get("status") == job_json.SIZE_FAILED:
            return "background study ended with a failed size: open the run"
        if job["result"].get("status") == job_json.RESOURCE_STOP:
            return "background study stopped at a resource limit: open the run"
        return "background study failed"
    if status == job_json.RUNNING:
        return f"running in the background since {job_since(job['started_at'])}"
    if status == job_json.STOPPED:
        return "background run stopped"
    if status == job_json.LOST:
        return "background run did not finish"
    if not isinstance(job["result"], dict) or job["result"].get("status") == job_json.OK:
        return None
    if job["result"].get("status") == job_json.UNTRUSTED:
        return "background run ended: results not trusted"
    if job["result"].get("status") == job_json.RESOURCE_STOP:
        return "background run stopped at a resource limit: open the run"
    return "background run failed"                 # an end with error only


def print_busy_line(project: str, run: str, own: dict | None) -> bool:
    """The one "Not started" line of the menu when a background job makes a start busy
    (GM.20.3.b1; used by "Run in the background" and "Add mesh sizes in the background").
    own: the run's own live job (the body or state that holds its `started_at`), else None, and
    the job of another run is looked for with the command's own scan (run_job._other_live_job,
    the function the start doors refuse by). True when a job was named and the line printed."""
    from core import run_job
    if own is not None:
        named = (project, run, own["started_at"], job_study(project, run))
        check = job_is_check(project, run)
    else:
        other = run_job._other_live_job(PROJECTS_DIR, run_dir_of(project, run))
        if other is None:
            return False
        named = (other[0], other[1], other[2].get("started_at"), run_job.study_sizes_of(other[2]))
        check = run_job.kind_of(other[2]) == run_job.KIND_CHECK
    doing = ("is running in the background" if named[3] is None
             else "has a convergence study running in the background")
    if check:
        doing = "has a determinism check running in the background"
    print(f"\n  Not started: {named[0]} / {named[1]} {doing} since {job_since(named[2])}. One "
          f"background run or study at a time: wait for it, or stop it on its run screen.\n")
    return True


def start_background_run(project: str, run: str) -> dict:
    """The entry "Run in the background": `fea start-run <project> <run>` (job_body), no question.
    Returns the command's body."""
    from core import job_json
    body = job_body("start-run", project, run)
    if body["status"] == job_json.STARTED:
        # The job id stands on the head of the Follow screen, not here.
        print("\n  Started in the background. It keeps running when the menu is closed. To see "
              "how far it is: \"Follow the background run\".\n")
        return body
    # Which job it is: the run's own (the body names it), else the one the command's scan finds.
    if body["status"] == job_json.BUSY \
            and print_busy_line(project, run, body if body["job"] else None):
        return body
    print(f"\n  {body['message']}\n")              # every other refusal: the command's own line
    return body


def follow_background_run(project: str, run: str) -> None:
    """The entry "Follow the background run": what `fea run-status` gives, read once per showing.
    "Read again" reads it again; when the job has ended the screen closes and the run screen
    shows how it ended."""
    while True:
        job = job_state(project, run)
        if not job_running(job):
            return
        study = job_study(project, run)
        check = job_is_check(project, run)
        what = "check" if check else "run" if study is None else "study"
        if check:
            print(f"\n  {project} / {run}  -  background determinism check (job {job['job']})")
        elif study is None:
            print(f"\n  {project} / {run}  -  background run (job {job['job']})")
        else:
            described = job_study_description(project, run) or f"sizes {study}"
            print(f"\n  {project} / {run}  -  background convergence study, {described} "
                  f"(job {job['job']})")
        print(f"  Running since {job_since(job['started_at'])} ({job_elapsed(job['seconds'])}). "
              f"It keeps running when the menu is closed.")
        if study is None and not check:
            try:
                print(f"  Log: {run_layout.pipeline_log_file(run_dir_of(project, run), run)}")
            except PipelineError as exc:
                print(f"  Log: {exc}")
        else:
            # A study or a check writes its progress into the JOB's log, not into the run's
            # pipeline log.
            print(f"  Log: {run_layout.job_log_file(run_dir_of(project, run))}")
        if job["log_tail"]:
            print(f"  Last lines of the log:")
            for line in job["log_tail"]:
                print(f"      {line}")
        else:
            print("  The log has no lines yet.")
        action = choose("What would you like to do?",
                        [("again", "Read again"), ("stop", f"Stop the background {what}")])
        if action is None:
            return
        if action == "stop" and stop_background_run(project, run):
            return


def stop_background_run(project: str, run: str) -> bool:
    """The entry "Stop the background run": one question (a stop is not harmless), then `fea
    stop-run <project> <run>` (job_body). The run's job is read BEFORE the question and AGAIN
    after the answer, directly before the act (work review C-24): when the job the question was
    asked about no longer runs (it ended, or another job stands on the run by then), nothing is
    stopped and the screen says so. True when the job was stopped."""
    from core import job_json, run_job
    job = job_state(project, run)
    if not job_running(job):
        return False                               # ended meanwhile: the run screen says how
    study = job_study(project, run)
    check = job_is_check(project, run)
    what = "check" if check else "run" if study is None else "study"
    described = (job_study_description(project, run) or f"sizes {study}") if study is not None else None
    question = (f"Stop the background run of {run}? It cannot be resumed: the run "
                f"will have no usable results until it is solved again." if study is None else
                f"Stop the background convergence study of {run} ({described})? It cannot be "
                f"resumed: the sizes it has not finished are not recorded. The results of {run} "
                f"itself are not touched.")
    if check:
        question = (f"Stop the background determinism check of {run}? It cannot be resumed: nothing "
                    f"is established about repeatability. The results of {run} itself are not "
                    f"touched.")
    if not prompts.ask_yes_no(question):
        print("  Not stopped.\n")
        return False
    now = job_state(project, run)
    if not job_running(now) or now["job"] != job["job"]:
        print(f"  Not stopped: the background {what} had already ended.\n")
        return False
    print(f"  Stopping (up to {run_job.TERM_WAIT_S + run_job.GONE_WAIT_S:g} s) ...", flush=True)
    body = job_body("stop-run", project, run)
    if body["status"] == job_json.STOPPED:
        if check:
            print(f"  Stopped. The determinism check of {run} was not completed; the results of "
                  f"{run} itself were not touched.\n")
            if run_job.TRIALS_LEFT in body["message"]:
                print(f"  {body['message']}\n")
        elif study is None:
            print(f"  Stopped. {run} has no usable results; solve it again when needed.\n")
        else:
            print(f"  Stopped. The convergence study of {run} ({described}) was not completed; "
                  f"the results of {run} itself were not touched. Start the study again when "
                  f"needed.\n")
        return True
    print(f"  {body['message']}\n")                # a refusal: the command's own line
    return False


def project_menu(project: str) -> None:
    """The project screen: pick a run (it opens the run screen), set up a new run, or one of
    the things that belong to the project and not to a run (Others)."""
    while True:
        runs = list_runs(project)
        options, headings = _flatten_groups([
            ("RUN",
             [(f"run:{run}", _run_line(project, run)) for run in runs]
             + ([("setup", "Set up a new run  -  answer a few questions")]
                if has_geometry(project) else [])),
            ("OTHERS",
             ([("geometry", "View geometry, with face numbers labelled")]
              if has_geometry(project) else [])
             + ([("copy_run", "Copy a run  -  reuse an existing run's settings"),
                 ("delete_run", "Delete a run")] if runs else [])
             + [("rename_project", "Rename project"),
                ("delete_project", "Delete this project")]),
        ])

        action = choose(f"{project}  -  which run?", options, headings=headings)
        if action is None:
            return
        if action.startswith("run:"):
            run_menu(project, action[len("run:"):])
            continue

        if action == "rename_project":
            # The screen continues on the renamed project (M2).
            project = prompts.cancelled_guard(lambda: rename_project_menu(project),
                                              "Cancelled - nothing was changed.") or project
            continue
        runs_before = set(list_runs(project))
        deleted = prompts.cancelled_guard(
            lambda: _project_action(project, action), "Cancelled - nothing was changed."
        )
        if deleted:
            return
        if action in ("setup", "copy_run"):
            # A run was just created: its screen is the next thing waiting (Mesh is the next step).
            created = [r for r in list_runs(project) if r not in runs_before]
            if len(created) == 1:
                run_menu(project, created[0])


def _project_action(project: str, action: str) -> bool:
    """Run one project-screen action. True means the project was deleted. A
    prompts.GoBack / ChainCancelled escaping from here is a normal return to
    the menu (see prompts.cancelled_guard), not an error."""
    if action == "geometry":
        execute("view.py", [project_path(project), "--geometry"])
    elif action == "setup":
        execute_module("tagging.setup_run", [project_path(project)])
    elif action == "copy_run":
        copy_run_menu(project)
    elif action == "delete_run":
        delete_run_menu(project)
    elif action == "delete_project":
        return bool(delete_project_menu(project))
    return False


def run_menu(project: str, run: str) -> None:
    """The run screen: everything that acts on one run, in the order of the work - Setup (one
    entry, "Edit setup", which opens the tags and values of the run), Mesh, Solve, Results,
    Checks and studies. An entry that does not apply to this run is not shown. "/b" returns to
    the project screen.

    A run in the background (GM.4.3.b1): "Run in the background" stands straight after "Run an
    analysis". While a job of this run is alive the head line says so and "Follow the background
    run" and "Stop the background run" stand IN THE PLACE of those two entries (no number on the
    screen moves). After the job has ended, how it ended stands above the entries for as long
    as its record stands."""
    from meshing import mesh_run_state

    while True:
        if not run_layout.config_file(run_dir_of(project, run)).is_file():
            return                                  # the run is gone (deleted elsewhere)
        if run_layout.is_old_layout(run_dir_of(project, run)):
            print(f"\n{run_layout.old_layout_message(run_dir_of(project, run))}\n")
            return
        job = job_state(project, run)
        running = job_running(job)
        study = job_study(project, run) if job is not None else None
        described = ((job_study_description(project, run) or f"sizes {study}")
                     if study is not None else None)
        check = job is not None and job_is_check(project, run)
        doing = "check" if check else "run" if study is None else "study"
        print(f"\n  {project} / {run}  -  mesh state: "
              f"{mesh_run_state.mesh_label(mesh_status(project, run))}"
              + (f"  -  " + ("determinism check " if check else
                             "" if study is None else f"convergence study ({described}) ")
                 + f"running in the background since {job_since(job['started_at'])}"
                 if running else ""))
        if job is not None and not running:
            for line in job_ended_lines(job, study, check, buckling=job_buckling_phrase(project, run) or False,
                                        described=described):
                print(f"  {line}")
        options, headings = _flatten_groups([
            ("SETUP",
             [("edit_setup", "Edit setup")]),
            ("MESH",
             [("mesh_state", "Mesh")]
             + ([("mesh", "View the mesh")] if has_mesh(project, run) else [])),
            ("SOLVE",
             [("job_follow", f"Follow the background {doing}"),
              ("job_stop", f"Stop the background {doing}")] if running
             else ([("run", "Run an analysis")]
                   + ([("run_background", "Run in the background")]
                      if background_run_offered() else []))
             if has_built_mesh(project, run) else []),
            ("RESULTS",
             ([("summary", "Run Summary")]
              if has_summary(project, run) else [])
             + ([("results", "View results"), ("report", "Generate report")]
                if has_results(project, run) else [])
             + ([("open_report", "Open a saved report")] if has_report(project, run) else [])
             + ([("paraview", "Open results in ParaView")] if has_results(project, run) else [])
             + ([("reaction", "Reaction at a tagged face")]
                if has_results(project, run) else [])),
            ("CHECKS AND STUDIES",
             [("converge", "Check mesh convergence"),
              ("check", "Check solver determinism")] if has_results(project, run) else []),
            ("OTHERS",
             [("rename_run", "Rename run")]),
        ])
        action = choose("What would you like to do?", options, headings=headings)
        if action is None:
            return
        if action == "rename_run":
            # The run screen continues on the renamed run (M2: land on what was just changed).
            run = prompts.cancelled_guard(lambda: rename_run_menu(project, run),
                                          "Cancelled - nothing was changed.") or run
            continue
        prompts.cancelled_guard(
            lambda: _run_action(project, run, action), "Cancelled - nothing was changed."
        )


def setup_menu(project: str, run: str) -> None:
    """The Edit setup screen of one run: tag by clicking, tag from a coordinate table, check the
    tags, remove a tag, edit the run's values. After an action the screen is shown again (the
    one the action was started from); "/b" returns to the run screen."""
    while True:
        if not run_layout.config_file(run_dir_of(project, run)).is_file():
            return                                  # the run is gone (deleted elsewhere)
        tagged = run_layout.manifest_exists(run_dir_of(project, run))
        options = (
            ([("tag", "Tag faces and edges  -  click them in Gmsh"),
              ("taglist", "Tag from a coordinate table instead")] if has_geometry(project) else [])
            + ([("tags", "Check tagged faces - confirm the BCs are right"),
                ("untag", "Remove a tag")] if tagged else [])
            + [("edit_run", "Edit this run's values")]
            # Added last so no other entry moves. Wraps `fea presolve-check <project> <run>`.
            + [("presolve_check", "Pre-solve check of this run's values  -  "
                                  "does NOT check mesh, tags, element types or solver")]
        )
        print(f"\n  {project} / {run}  -  edit setup")
        action = choose("What would you like to do?", options)
        if action is None:
            return
        prompts.cancelled_guard(
            lambda: _run_action(project, run, action), "Cancelled - nothing was changed."
        )


def _run_action(project: str, run: str, action: str) -> None:
    """Run one run-screen or Edit setup action on the run. A prompts.GoBack / ChainCancelled
    escaping from here is a normal return to the screen the action was started from (see
    prompts.cancelled_guard), not an error."""
    if action == "edit_setup":
        setup_menu(project, run)
    elif action == "tag":
        execute_module("tagging.interactive", [project_path(project), "--run", run])
    elif action == "taglist":
        print("\n  Listing every face and edge. Note the numbers you want, then")
        print("  record them all in one command - see the example printed at the end.\n")
        execute_module("tagging.pick", [project_path(project), "--run", run])
    elif action == "tags":
        execute("view.py", [project_path(project), run, "--tags"])
    elif action == "untag":
        untag_menu(project, run)
    elif action == "edit_run":
        execute_module("tagging.setup_run", [project_path(project), run, "--edit"])
    elif action == "presolve_check":
        # exactly what `fea presolve-check <project> <run>` runs; its text and exit code are the command's
        execute_module("tools.presolve_check", [project_path(project), run])
    elif action == "mesh_state":
        # Reuses meshing.mesh_run_state's persistent per-run state model and
        # tools.mesh_menu's build/edit logic, unchanged.
        from meshing import mesh_run_state

        mesh_menu_run(project, run, mesh_run_state)
    elif action == "mesh":
        view_run_mesh(project, run)
    elif action == "run":
        # Offered only when this run has a built mesh (see run_menu). Enter takes the
        # labelled default (Clean); "/b" and "/q" cancel and return to the run screen
        # WITHOUT starting the solve (the GoBack / ChainCancelled they raise is handled
        # by prompts.cancelled_guard around this action).
        verbosity = choose_with_default(
            "Terminal output?",
            [("clean", "Clean (default) - full detail still goes to the run's log file"),
             ("verbose", "Verbose - print everything to the terminal too")],
            default_index=1,
        )
        arguments = [project_path(project), run]
        if verbosity == "verbose":
            arguments.append("--verbose")
        run_with_resource_question(project, run, arguments)
    elif action == "run_background":
        start_background_run(project, run)          # `fea start-run <project> <run>`
    elif action == "job_follow":
        follow_background_run(project, run)         # `fea run-status <project> <run>`
    elif action == "job_stop":
        stop_background_run(project, run)           # `fea stop-run <project> <run> --job <id>`
    elif action == "summary":
        show_run_summary(project, run)
    elif action == "results":
        view_results_menu(project, run)
    elif action == "report":
        generate_report_menu(project, run)
    elif action == "open_report":
        open_saved_report(project, run)
    elif action == "paraview":
        execute("view.py", [project_path(project), run, "--paraview"])
    elif action == "reaction":
        reaction_probe_menu(project, run)
    elif action == "converge":
        convergence_menu(project, run)
    elif action == "check":
        execute_module("tools.check_solver_determinism",
                       [project_path(project), run, "--sweep"])


def read_resource_stop(project: str, run: str) -> dict | None:
    """The record run.py leaves for its last resource stop (reason and numbers), or None."""
    import json
    try:
        path = run_layout.resource_stop_file(run_dir_of(project, run))
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def resource_risk_text(stop: dict) -> str:
    """The question text of an overridable resource stop: measured vs limit, then the risk."""
    from core import resource_policy as rp
    d = stop.get("detail") or {}
    needed = ("nodes", "mesher", "estimate_bytes", "budget_bytes", "ram_bytes") \
        if stop["reason"] == "memory_budget" else ("nodes", "mesher", "kind", "ceiling")
    if any(k not in d for k in needed):
        return (f"  {stop['reason'].replace('_', ' ').upper()}: the numbers of this stop were not "
                f"recorded, so the risk cannot be shown.\n  Run `fea mesh` again to see them.")
    if stop["reason"] == "memory_budget":
        head = (f"  MEMORY BUDGET EXCEEDED\n"
                f"    Measured : {d['nodes']:,} nodes ({d['mesher']}); estimated "
                f"{d['estimate_bytes'] / rp.GIB:.2f} GiB\n"
                f"    Limit    : {d['budget_bytes'] / rp.GIB:.2f} GiB solver budget "
                f"({rp.BUDGET_FRACTION * 100:.0f} percent of {d['ram_bytes'] / rp.GIB:.1f} GiB installed)")
    else:
        head = (f"  NODE CEILING EXCEEDED\n"
                f"    Measured : {d['nodes']:,} nodes ({d['mesher']}, {d['kind']} run)\n"
                f"    Limit    : {d['ceiling']:,}-node ceiling (provisional)")
    return (head + "\n  RISK: solving anyway may make this Mac swap to disk, become very slow, "
            "or crash.\n  The override applies to this one run only and is recorded in "
            "the run summary.\n  The RAM minimum, the time limit and the memory watchdog "
            "still apply.")


def run_with_resource_question(project: str, run: str, arguments: list[str]) -> int:
    """Run run.py; on a resource stop that may be accepted (memory budget, node ceiling) ask
    a real question. y re-runs with --accept-resource-risk REASON (this run only, never
    remembered); n, Enter, /b or /q return to the menu without solving. Other stops, and
    every stop in a non-interactive path, are left as they are (exit code 3)."""
    from core import resource_policy as rp
    accepted: list[str] = []
    while True:
        code = execute("run.py", arguments)
        if code != rp.EXIT_CODE_RESOURCE_STOP or not prompts.stdin_is_terminal():
            return code
        stop = read_resource_stop(project, run)
        if not stop or stop.get("reason") not in rp.OVERRIDABLE_REASONS \
                or stop["reason"] in accepted:
            return code
        print("\n" + resource_risk_text(stop) + "\n")
        try:
            yes = prompts.ask_yes_no("Solve anyway?  [y] solve anyway / [n] back", default=False)
        except (prompts.GoBack, prompts.ChainCancelled):
            yes = False
        if not yes:
            print("  Not solved. Back to the menu.")
            return code
        accepted.append(stop["reason"])
        arguments = [*arguments, "--accept-resource-risk", stop["reason"]]


def reaction_probe_menu(project: str, run: str) -> None:
    """RESULTS > "Reaction at a tagged face": choose one of the run's tags that holds a DOF,
    optionally a reference point for the moment, and print the probe's own text (tools.reaction_probe,
    called directly: no subprocess, so a negative coordinate needs no "--about=" form). A refusal
    is printed as the probe's message. "/b" steps back one question, "/q" cancels (the
    GoBack / ChainCancelled they raise is handled by prompts.cancelled_guard around the action)."""
    from tools import reaction_probe

    tags, problem = reaction_probe.held_tags(PROJECTS_DIR / project, run)
    if problem:
        print(f"\n  {problem}\n")
        return
    # G5.1.2.d1: a run whose ANALYSIS is not static is refused before the first question (after
    # the tag list, which reads run_config.py only, so an unreadable file keeps its own message).
    if refused_not_static(project, run, reaction_probe.DOOR_REACTION):
        return
    if not tags:
        print("\n  No tag of this run holds a degree of freedom, so there is no support "
              "reaction to read. (A tag that carries a load is not offered either.)\n")
        return
    state: dict = {}

    def tag_step(_state: dict):
        _state["tag"] = choose_with_default(
            "Reaction at which tagged face?", [(t, t) for t in tags],
            default_index=(tags.index(_state["tag"]) + 1) if _state.get("tag") in tags else 1)

    def about_step(_state: dict):
        print("\n      The moment is taken about a reference point. Leave it blank to use the")
        print("      middle of the face's bounding box (named in the result), or type x,y,z in mm.")
        while True:
            raw = prompts.ask_text("Reference point x,y,z in mm (blank = default)", default="")
            if not raw:
                _state["about"] = None
                return
            try:
                _state["about"] = reaction_probe.parse_about(raw)
            except ValueError as exc:
                print(f"      {exc}")
                continue
            return

    prompts.run_chain([tag_step, about_step], state)
    result = reaction_probe.probe(PROJECTS_DIR / project, run, state["tag"], state["about"])
    print(reaction_probe.format_text(result))


MCP_MENU_LABEL = "Connect an AI program (MCP)"


def mcp_connect_screen() -> None:
    """The menu's screen of `fea mcp --print-config`: the block an AI program needs, built by the
    one function mcp_client_config and printed in the command's own form, from column 1. It starts
    nothing (no server, no child process) and writes nothing to disk. The screen is held with the
    hint line: Enter, /b or b goes back; /q or q quits."""
    print()
    print(MCP_MENU_LABEL)
    print("-" * max(len(MCP_MENU_LABEL), 40))
    notes: list = []
    try:
        block = mcp_client_config(notes)
    except (McpConfigError, workspace.WorkspaceError) as exc:
        print("  The block cannot be given:")
        print(f"  fea mcp --print-config: {exc}")
    else:
        print("  An AI program that supports MCP (for example Claude Desktop) can work this")
        print("  pipeline itself: create projects, and set up, mesh, solve and report runs.")
        print(f"  Workspace: {block['mcpServers']['fea']['env'][workspace.ENV_VAR]}")
        print()
        print("  What to do: copy the block below, from the first { to the last }, into the")
        print("  configuration of the AI program. That program then starts the pipeline's")
        print("  server itself. Nothing is started from this menu.")
        print("  The AI program can create and change projects in this workspace: connect")
        print("  only a program you trust.")
        print()
        print("  $ fea mcp --print-config")
        print()
        print(json.dumps(block, indent=2))     # the same form as mcp_command prints
        print()
        for note in notes:
            print(f"  NOTE: {note}.")
        print("  Not tested with an AI program yet.")
    print()
    prompts.print_hint(show_back=True)
    print()
    while True:
        answer = prompts.default_reader("  > ").strip().lower()
        if prompts.command_of(answer) == "quit" or answer in prompts.MENU_QUIT_WORDS:
            raise SystemExit(0)
        if prompts.command_of(answer) == "back" or answer in prompts.MENU_BACK_WORDS or answer == "":
            return
        print("  Enter or /b to go back, or /q to quit.")


def interactive() -> int:
    projects = list_projects()

    print()
    print("=" * 52)
    print("  FEA PIPELINE")
    print("=" * 52)
    print("  Every command it runs is printed as it goes, so the")
    print("  direct form is always visible if you want it.")
    print(f"  Projects folder: {PROJECTS_DIR}")

    while True:
        labels = []
        for project in projects:
            runs = list_runs(project)
            solved = sum(1 for r in runs if has_results(project, r))
            detail = f"{len(runs)} run(s)" + (f", {solved} solved" if solved else "")
            labels.append((project, f"{project:<24} {detail}"))
        labels.append(("__new__", "Create a new project"))
        labels.append(("__mcp__", MCP_MENU_LABEL))
        project = choose("Which project?", labels, show_back=False,
                         headings={"__mcp__": "OTHERS"})
        if project is None:
            return 0
        if project == "__mcp__":
            mcp_connect_screen()
            continue
        if project == "__new__":
            def _create() -> None:
                print()
                refusal = step_picker_refusal()
                if refusal is not None:
                    # Same rule and message as `fea new`: creating a project ends
                    # by opening the native picker, so refuse before anything is
                    # created and go back to the project list.
                    print(f"\n  {refusal}\n")
                    return
                name = prompts.ask_text("Name for the new project")
                if name:
                    new_project(name)

            prompts.cancelled_guard(_create, "Cancelled - no project was created.")
            projects = list_projects()
            continue
        project_menu(project)


# --------------------------------------------------------------------------- #
# Direct commands
# --------------------------------------------------------------------------- #

# The status words of `fea untag --json` and their exit codes (GM.20.2.b1; untag has no exit code
# 2). Every word of exit 1 says that nothing was changed. "removed": the named tags left the
# run's manifest. "listed": no tag was named, the tags are listed. "has_results": the run was
# solved, its tags are never changed. "unknown_tag": a named tag is not in the manifest. "locked":
# a live lock of another process stands on the run. "refused": every other refusal.
UNTAG_EXIT_CODES = {"removed": 0, "listed": 0, "has_results": 1, "unknown_tag": 1, "locked": 1,
                    "refused": 1, "unknown_project": 1, "usage_error": 1}


def untag_json(words: list[str], untag_run: str | None, run_value_missing: bool = False) -> int:
    """`fea untag <project> [NAME ...] --run R --json` (GM.20.2.b1): words = what stands after
    `untag` with the exact word --json and the run option with its value taken out (main does
    both); untag_run = that value, or None; run_value_missing = the run option stood last, with
    no value (status usage_error). ONE JSON object on stdout on every path and nothing else; the
    exit code is the body's (UNTAG_EXIT_CODES).

    The project word is taken EXACTLY (the full name of a listed project); a missing or unknown
    one is status unknown_project, exit 1.

    Body keys: command, status, exit_code, project, run, removed (the tag names removed, [] unless
    status removed), tags (the tag names of the manifest after the call, sorted; null when the
    manifest was not read), manifest_changed (true only when the tag manifest differs from what
    stood before the call), message. The removal itself is untag: the same code, checks and files
    as without --json.

    A fault that no rule of untag names: the manifest's bytes as they stood before are put back
    when it was changed, and the body is `refused` with manifest_changed false. Only when that
    fails too is manifest_changed true under `refused` (the message says so: check by hand)."""
    import io
    facts = {"project": None, "run": None, "removed": [], "tags": None, "manifest_changed": False}
    typed = words[0] if words and not words[0].startswith("-") else ""
    listed = list_projects()
    remainder = words[1:]
    if typed not in listed:
        facts.update(status="unknown_project",
                     message=(f"No project named {typed!r}: with --json the exact, full name of a project "
                              f"is needed. Available: {', '.join(listed) or 'none'}. Nothing was changed."
                              if typed else
                              "No project was given. fea untag <project> [NAME] --run R --json. "
                              "Nothing was changed."))
    elif run_value_missing:
        facts.update(project=typed, status="usage_error",
                     message="The run option needs a run name. Nothing was changed.")
    else:
        facts["project"] = typed
        facts["run"] = untag_run
        try:
            with contextlib.redirect_stdout(io.StringIO()):     # the texts of the form without --json
                untag(typed, remainder, run=untag_run, facts=facts)
        except Exception as exc:  # noqa: BLE001 - ONE body on every path; the fault is named
            changed = False
            path, before = facts.get("_manifest_path"), facts.get("_manifest_before")
            if path is not None and before is not None:
                try:
                    if Path(path).read_bytes() != before:
                        Path(path).write_bytes(before)
                    changed = Path(path).read_bytes() != before
                except OSError:
                    changed = True
            facts.update(status="refused", removed=[], manifest_changed=changed,
                         message=(f"UNEXPECTED ERROR: {type(exc).__name__}: {' '.join(str(exc).split())}. "
                                  + ("The tag manifest WAS changed and could NOT be put back: check it "
                                     "by hand (fea untag <project> with the run named lists the tags) "
                                     "before any other call." if changed else
                                     "The tag manifest stands as it stood before: nothing was changed.")))
    facts.pop("_manifest_path", None)
    facts.pop("_manifest_before", None)
    status = facts.pop("status")
    message = facts.pop("message")
    _emit_json({"command": "untag", "status": status, "exit_code": UNTAG_EXIT_CODES[status],
                **facts, "message": message})
    return UNTAG_EXIT_CODES[status]


def untag(project: str, names: list[str], run: str | None = None, facts: dict | None = None) -> int:
    """
    Remove tags from a project's manifest by name.

    Deleting a physical group in the Gmsh GUI does not work: Gmsh records
    additions in the .geo file but not removals, so a deleted group reappears
    on the next read. Removing a tag therefore happens here instead.

    Clicking is the right tool for SELECTING a face, because you need to see
    the part to know which one you want. Removing a name you can already read
    in a list needs no 3D view at all.

    While a live lock of another process stands on the run (a solve, a mesh build, a report, a
    background job) a removal is refused and nothing is changed (GM.20.2.b1: the tags of a run
    under a live solve are never changed); listing the tags takes no lock.

    facts: a dict the outcome is written into for untag_json (status, message and the body's
    keys); the exit code returned is always UNTAG_EXIT_CODES[status].
    """
    from core.logging_setup import PipelineError
    from tagging import fingerprint

    facts = {} if facts is None else facts

    def end(status: str, message: str, **more) -> int:
        facts.update(status=status, message=" ".join(str(message).split()), **more)
        return UNTAG_EXIT_CODES[status]

    try:
        run_dir = run_record.target_run_dir(PROJECTS_DIR / project, run, "--run NAME")
        manifest_path = run_layout.require_manifest(run_dir)
        manifest = fingerprint.load_manifest(manifest_path)
    except PipelineError as exc:
        print(f"\n{exc}\n")
        return end("refused", f"{exc} Nothing was changed.")
    if names:
        try:
            run_lock.refuse_if_locked(run_dir)      # one writer per run: never under a live solve or mesh build
        except run_lock.RunLocked as exc:
            print(f"\n{exc}\n  Nothing was changed.\n")
            return end("locked", f"{exc} Nothing was changed.", tags=sorted(manifest["tags"]))
        try:
            run_record.refuse_tag_edit_if_results(run_dir)
        except PipelineError as exc:
            print(f"\n{exc}\n")
            return end("has_results", f"{exc} Nothing was changed.", tags=sorted(manifest["tags"]))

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
        print(f"\n  Remove one with:  fea untag {project} <NAME> --run {run_dir.name}\n")
        return end("listed", f"{len(entries)} tag(s) in run '{run_dir.name}' of project '{project}': "
                             f"{', '.join(sorted(entries))}. No tag was named: nothing was changed.",
                   tags=sorted(entries))

    wanted = [n.strip().upper() for n in names]
    missing = [n for n in wanted if n not in entries]
    if missing:
        print(f"\n  No tag named {', '.join(missing)} in {project}.")
        print(f"  Present: {', '.join(sorted(entries))}\n")
        return end("unknown_tag", f"No tag named {', '.join(missing)} in run '{run_dir.name}' of project "
                                  f"'{project}'. Present: {', '.join(sorted(entries))}. Nothing was changed.",
                   tags=sorted(entries))

    if len(wanted) >= len(entries):
        print(f"\n  That would remove every tag from {project}, leaving a manifest")
        print("  the pipeline cannot read. Re-tag the part instead:")
        print(f"      fea tag {project} --run {run_dir.name}\n")
        return end("refused", f"That would remove every tag of run '{run_dir.name}', leaving a manifest "
                              f"the pipeline cannot read. Nothing was changed.", tags=sorted(entries))

    facts.update(_manifest_path=str(manifest_path), _manifest_before=Path(manifest_path).read_bytes())
    removed = []
    for name in wanted:
        entry = entries.pop(name)
        removed.append(name)
        kind = "face" if entry["dim"] == fingerprint.DIM_FACE else "edge"
        count = len(fingerprint.as_members(entry))
        print(f"  Removed {name} ({count} {kind}{'s' if count > 1 else ''})")

    fingerprint.save_manifest(
        manifest_path, entries, geometry_file=manifest.get("geometry_file", "")
    )
    facts.update(manifest_changed=True)

    # The tagging session file is stale now; it is regenerated on demand.
    # WINDOWS-UNTESTED [W-012]: deleting a file that another program holds open succeeds, but on Windows it raises PermissionError: the two former bare unlink calls (cli.py, when a tag is removed, and tools/convergence.py, when a convergence study is deleted) now go through core.fs_safety.remove_file, which clears a read-only flag and otherwise reports a blocked file by name (untag: a note, because the stale tagging file is rebuilt on demand; study delete: a PipelineError that says to close the program and repeat): verified headless on Windows Server 2025 and 2022 (T16, run 10): with a file really held open a plain unlink fails, remove_file returns False in best-effort mode and otherwise raises a PipelineError naming the file (PermissionError WinError 32), a convergence study whose manifest is held open stops with a named error, and the file is removed once the handle is closed | RISK: LOW | VERIFY: with Gmsh open on the tagging file run fea untag on a real desktop and read the note
    stale = run_layout.tagging_geo_file(run_dir)
    session_left = not remove_file(stale, best_effort=True)
    if session_left:
        print(f"\n  Note: {stale.name} is open in another program and was left in place;")
        print("  it is rebuilt the next time you tag, so nothing is lost.")

    print(f"\n  {len(entries)} tag(s) remain: {', '.join(sorted(entries))}")
    print(f"\n  Check them:  fea view {project} {run_dir.name} --tags\n")
    return end("removed", f"Removed {', '.join(removed)} from run '{run_dir.name}' of project '{project}'. "
                          f"{len(entries)} tag(s) remain: {', '.join(sorted(entries))}."
                          + (f" Note: {stale.name} is open in another program and was left in place; it "
                             f"is rebuilt at the next tagging." if session_left else ""),
               removed=removed, tags=sorted(entries))


def geometry_folder_hint(slug: str, platform: str | None = None) -> str:
    """The command that opens a new project's geometry folder, for the current OS."""
    platform = sys.platform if platform is None else platform
    # WINDOWS-UNTESTED [W-016]: the hint printed after fea new used the macOS open command, which does not exist on Windows; it now comes from geometry_folder_hint(), which names explorer with backslashes on win32 and open elsewhere: verified headless on Windows Server 2025 and 2022 (T16, run 10: the function returns the explorer form for win32 and for the running OS); the text as printed in a real console is unchecked | RISK: LOW | VERIFY: run fea new on a real Windows desktop and read the printed hint
    # WINDOWS-UNTESTED (G0.2, 2026-12-17): the hint now names the full workspace path in double quotes
    # (PureWindowsPath on win32); the Windows check above predates this and has not been re-run.
    if platform == "win32":
        return f'explorer "{PureWindowsPath(PROJECTS_DIR / slug / "geometry")}"'
    return f'open "{PROJECTS_DIR / slug / "geometry"}"'


def untag_menu(project: str, run: str) -> None:
    """
    Remove a tag of a run by picking it from a list.

    Typing a name works, but a name is easy to mistype and awkward to quote if
    it contains anything unusual. Choosing a number cannot go wrong.
    """
    from core.logging_setup import PipelineError
    from tagging import fingerprint

    try:
        run_dir = run_dir_of(project, run)
        manifest = fingerprint.load_manifest(run_layout.require_manifest(run_dir))
        run_record.refuse_tag_edit_if_results(run_dir)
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
        untag(project, [chosen], run=run)


def _convergence_manifest(project: str, run: str) -> dict | None:
    """A run's study record, or None if no study exists. Through the ONE read side
    (tools.convergence.read_study_record, GM.20.2.b4): a recorded size whose run does not hold
    the solve the record describes is not in `sizes` or `records`; it is named under
    `replaced_not_completed`."""
    from tools import convergence

    return convergence.read_study_record(run_dir_of(project, run))


def _current_element_size(project: str, run: str) -> float | None:
    """Read a run's own current element size from its tracked mesh state
    (meshing.mesh_run_state) - run_config.py no longer carries ELEMENT_SIZE
    at all (Part 2 of the mesh-menu restructure)."""
    from meshing import mesh_run_state

    run_dir = run_dir_of(project, run)
    state = mesh_run_state.load_built_state(run_dir)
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
    from viewing import vtu_export

    run_dir = run_dir_of(project, run)
    results_dir = run_layout.results_dir(run_dir)
    jobname = run_layout.jobname(PROJECTS_DIR / project, run)
    manual = f"python view.py {_shown(project_path(project))} {run} --export-vtu"

    # The marker of a run not completed is read FIRST, before a .vtu that stands (G-H.14.2.b1):
    # its own text, then the one fixed line.
    not_completed = run_record.not_completed_text(results_dir)
    if not_completed is not None:
        print("\n  " + not_completed.replace("\n", "\n  "))
        return None

    if vtu_export.list_increments(results_dir, jobname):
        return vtu_export.find_vtu(results_dir, jobname=jobname)

    frd_path = run_layout.frd_file(results_dir, jobname)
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
    from viewing import increments, vtu_export

    run_dir = run_dir_of(project, run)
    results_dir = run_layout.results_dir(run_dir)
    jobname = run_layout.jobname(PROJECTS_DIR / project, run)
    available = vtu_export.list_increments(results_dir, jobname)
    choices = [("last", f"Last (increment {available[-1]})" if available else "Last")]
    for n in available:
        caption = increments.increment_caption(results_dir, jobname, n)
        choices.append((str(n), caption.capitalize()))
    return choices


def _default_index(options: list[tuple[str, str]], previous: str | None,
                   fallback: int = 1) -> int:
    """1-based index of the option whose key is `previous` (an answer given
    earlier in a chain of questions), else `fallback`."""
    for index, (key, _label) in enumerate(options, start=1):
        if key == previous:
            return index
    return fallback


def view_results_menu(project: str, run: str) -> None:
    """
    "View results": pick one field, a scale, an increment and whether to
    show the undeformed outline, then open the interactive PyVista window
    for that single field. Does not generate the report (see
    generate_report_menu for that) - the two used to be forced together,
    which is exactly what this split undoes.

    The questions are a chain with an answer history (prompts.run_chain):
    "/b" steps back one question with the earlier answer as the default, "/b"
    at the first question and "/q" anywhere cancel without opening a viewer.
    Nothing is written or started before the last question.
    """
    import view
    if refused_not_static(project, run, view.DOOR_RESULTS):      # G5.1.2.d: before the result file
        return
    field_choices = _vtu_field_choices(project, run)
    if not field_choices:
        return

    from viewing import view_settings as vs
    run_dir = run_dir_of(project, run)
    jobname = run_layout.jobname(PROJECTS_DIR / project, run)
    frd_path = run_layout.frd_file(run_layout.results_dir(run_dir), jobname)

    scale_options = [
        ("default", "Default - true scale for a large-deflection run, otherwise auto (never shrinks)"),
        ("true", "True scale (x1)"),
        ("auto", "Auto - scaled to a fixed fraction of model size (can shrink a large deflection)"),
        ("custom", "Custom number"),
    ]
    increment_choices = None

    def field_step(state: dict):
        field_default = _default_index(field_choices, state.get("field"), 0)
        if field_default == 0:
            field_default = _default_index(field_choices, "S_Mises", 1)
        state["field"] = choose_with_default("Which field?", field_choices, field_default)

    def saved_step(state: dict):
        saved = vs.field_settings(run_dir, frd_path, state["field"])
        state["saved"] = saved
        if saved is None:
            state["use_saved"] = False
            return prompts.SKIP
        print(f"\n  Saved view for '{state['field']}': scale={saved['scale']!r}, "
              f"increment={saved['increment']!r}, "
              f"undeformed outline={'yes' if saved['show_undeformed'] else 'no'}.")
        yes_no = [("yes", "Yes, use the saved view"), ("no", "No, choose again")]
        previous = {True: "yes", False: "no"}.get(state.get("use_saved"))
        state["use_saved"] = choose_with_default(
            "Use this saved view?", yes_no, _default_index(yes_no, previous),
        ) == "yes"

    def scale_step(state: dict):
        if state["use_saved"]:
            return prompts.SKIP
        state["scale_choice"] = choose_with_default(
            "Deformation scale?", scale_options,
            _default_index(scale_options, state.get("scale_choice")),
        )

    def custom_scale_step(state: dict):
        if state["use_saved"] or state["scale_choice"] != "custom":
            return prompts.SKIP
        state["custom_scale"] = prompts.ask_number(
            "Scale factor", default=state.get("custom_scale"),
        )

    def increment_step(state: dict):
        nonlocal increment_choices
        if state["use_saved"]:
            return prompts.SKIP
        if increment_choices is None:
            increment_choices = _increment_choices(project, run)
        state["increment"] = choose_with_default(
            "Which increment?", increment_choices,
            _default_index(increment_choices, state.get("increment")),
        )

    def undeformed_step(state: dict):
        if state["use_saved"]:
            return prompts.SKIP
        yes_no = [("y", "Yes"), ("n", "No")]
        state["undeformed"] = choose_with_default(
            "Show the undeformed outline?", yes_no,
            _default_index(yes_no, state.get("undeformed")),
        )

    state = prompts.run_chain(
        [field_step, saved_step, scale_step, custom_scale_step, increment_step,
         undeformed_step]
    )

    if state["use_saved"]:
        saved = state["saved"]
        scale_arg = saved["scale"]
        increment_arg = saved["increment"]
        show_undeformed = saved["show_undeformed"]
    else:
        if state["scale_choice"] == "custom":
            scale_arg = str(state["custom_scale"])
        else:
            scale_arg = state["scale_choice"]
        increment_arg = state["increment"]
        show_undeformed = state["undeformed"] == "y"

    arguments = [
        project_path(project), run, "--results",
        "--field", state["field"], "--scale", scale_arg, "--increment", increment_arg,
    ]
    if not show_undeformed:
        arguments.append("--no-undeformed")
    execute("view.py", arguments)


def parse_field_selection(raw: str, n_choices: int) -> list[int]:
    """
    Parse the report menu's comma-separated list of 1-based field numbers.
    Raises ValueError with the message shown to the user if anything is not a
    clean integer list, any number is outside 1..n_choices, or one repeats.
    """
    try:
        indices = [int(part.strip()) for part in raw.split(",") if part.strip()]
    except ValueError:
        raise ValueError(
            f"Could not parse '{raw}' as a comma-separated list of numbers, or 'all'"
        ) from None
    if not indices:
        raise ValueError("Enter at least one number, or 'all'")
    out_of_range = [i for i in indices if not (1 <= i <= n_choices)]
    if out_of_range:
        raise ValueError(
            f"{', '.join(str(i) for i in out_of_range)} is out of range (1 to {n_choices})"
        )
    if len(set(indices)) != len(indices):
        raise ValueError("The same number was entered more than once")
    return indices


def generate_report_menu(project: str, run: str) -> None:
    """
    "Generate report": pick one or several fields (comma-separated, or
    "all"), reusing the same parse-with-reprompt pattern already used by
    the mesh-convergence sizes prompt below, then write the HTML report
    with one rendered image per field - no PyVista window.
    """
    import view
    if refused_not_static(project, run, view.DOOR_REPORT):       # G5.1.2.d: before the result file
        return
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
        raw = prompts.read_answer(f"  > [{default_display}] ")
        if not raw:
            selected_keys = default_keys or [field_choices[0][0]]
            break
        if raw.strip().lower() == "all":
            selected_keys = [k for k, _ in field_choices]
            break
        try:
            indices = parse_field_selection(raw, len(field_choices))
        except ValueError as exc:
            print(f"  {exc} - try again, e.g. 1,2.")
            continue
        selected_keys = [field_choices[i - 1][0] for i in indices]
        break

    execute("view.py", [
        project_path(project), run, "--report",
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


def _geometry_for(project: str):
    """The /g opener for a setup chain of this project (the one the guided setup uses)."""
    from tagging import setup_run
    return setup_run._geometry_opener(PROJECTS_DIR / project)


def copy_run_menu(project: str) -> None:
    """"Copy a run" (see _copy_run_menu). Every prompt of it offers /g: the geometry opens, then the
    same prompt is shown again."""
    from tagging.setup_run import InputClosed

    with prompts.geometry_offered(_geometry_for(project)):
        try:
            _copy_run_menu(project)
        except InputClosed as exc:
            # Input ended inside a question (a closed pipe or Ctrl-C). The action is over and nothing
            # was written; say so and return to the menu (D3, N12: this used to be a traceback).
            print(f"\n  {exc}\n")


def _copy_run_menu(project: str) -> None:
    """
    "Copy a run": reuse an existing run's settings under a new name, with
    an on-the-spot edit loop, instead of copying a run folder by hand
    (which drags results/ and another run's leftover jobname files along -
    the stray-file problem viewing/vtu_export.py's jobname-aware find_vtu()
    already has to work around) or re-answering the whole guided setup
    just to change one number.

    G8.2.2.c: on a source run with a load history the source, name and mesh questions are asked as
    always; at "What would you like to change?" picking force, axis, material or large deflection
    prints history_options.EDIT_REFUSAL_MENU (G8.2.3.b1: it names Edit this run's values, which
    changes such a run) before that edit's own question and offers the same list again (nothing
    written); "Done" copies the run byte for byte.
    """
    from solving import analysis_options, history_options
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

    # The questions are a chain with an answer history (prompts.run_chain):
    # "/b" steps back one question, "/b" at the first one and "/q" anywhere
    # cancel. Nothing is written until "Create run?" is answered yes. Edits
    # are held in memory (current_text): stepping back out of the edit menu
    # keeps the edits made so far; "/b" inside one edit undoes only that edit.
    source_config_path = run_layout.config_file(run_layout.run_root(project_dir, source))
    current_text = source_config_path.read_text(encoding="utf-8")
    snapshot = copy_run.read_snapshot_from_text(current_text)
    type_word: list[str] = []

    def analysis_type() -> str:
        # G5.1.2.d2 round 2: the source run's type from the ONE type reader, read once when an
        # entry first needs it; a file it cannot read raises its PipelineError (printed below)
        from solving import analysis_options
        if not type_word:
            type_word.append(analysis_options.run_analysis_type(
                run_layout.run_root(project_dir, source)))
        return type_word[0]

    history_read: list[bool] = []

    def has_load_history() -> bool:
        # G8.2.2.c (PLAN A3): the source run's load history, read once when an edit entry first
        # needs it, as `fea run` reads it (solving.analysis_options.run_has_history)
        if not history_read:
            history_read.append(analysis_options.run_has_history(run_layout.run_root(project_dir, source)))
        return history_read[0]

    changes: list[str] = []  # plain "old -> new" lines, in order, for the final summary

    state: dict = {}

    def name_step(_state: dict):
        _state["new_name"] = ask_valid_name(
            ask_text, f"Name for the new run (copied from '{source}')",
            default=_state.get("new_name", default_name), existing=runs,
        )

    def mesh_step(_state: dict):
        if not copy_run.has_built_mesh(project_dir, source):
            print(f"\n  '{source}' has no built mesh, so 'keep the same mesh' is not "
                  f"available here - the new run will need a mesh built via "
                  f"'Mesh (Create/Edit)'.\n")
            _state["keep_mesh"] = False
            return prompts.SKIP
        mesh_options = [("keep", "Keep the same mesh - solves immediately, no remeshing"),
                        ("new", "Build a different mesh")]
        _state["mesh_choice"] = choose_with_default(
            "Mesh for the new run?", mesh_options,
            _default_index(mesh_options, _state.get("mesh_choice")),
        )
        _state["keep_mesh"] = _state["mesh_choice"] == "keep"

    def edit_step(_state: dict):
        nonlocal current_text, snapshot
        if changes:
            print("\n  Settings of the new run so far (your edits are kept):")
        else:
            print(f"\n  Current settings of '{source}':")
        for line in copy_run.summarize(snapshot):
            print(f"    {line}")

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
            if action in ("force", "axis", "material", "nlgeom") and has_load_history():
                # G8.2.2.c (PLAN A3): the source run has a load history; these questions would
                # rewrite entries whose curves they cannot show. Refused before the edit's own
                # question; the same list is offered again and nothing is written ("Done" copies the
                # run byte for byte). G8.2.3.b1 (A6): the menu's own words, naming the menu path.
                print(f"\n  {history_options.EDIT_REFUSAL_MENU}\n")
                continue
            saved_text, saved_changes = current_text, list(changes)
            try:
                if action in ("force", "axis", "validation_force"):
                    # G5.1.2.d2: a modal run has no load; said before any force lookup
                    try:
                        load_refusal = copy_run.load_edit_refusal(analysis_type())
                    except PipelineError as fault:
                        load_refusal = str(fault)
                    if load_refusal:
                        print(f"\n  {load_refusal}\n")
                        continue
                if action == "force":
                    targets = copy_run.editable_force_targets(snapshot)
                    if not targets:
                        # G7.1.2.f (PLAN R5): on a run with a centrifugal load the line names it among
                        # what this menu does not edit (the terminal words do: fea copy-run, edit-run)
                        spin = "" if snapshot.centrifugal is None else "the centrifugal load, "
                        print(f"\n  No editable force loads in this run. Pressure loads, offsets, gravity, "
                              f"{spin}constraints, tags and the symmetry plane are not editable here - "
                              f"use 'Set up a new run' for those.\n")
                        continue
                    target = _ask_force_target(targets)
                    axis, old_value = copy_run.force_axis_and_value(snapshot, target)
                    raw = ask_text(f"New value along {copy_run.AXIS_NAMES[axis]} (N, signed)",
                                   default=str(old_value))
                    # G5.10.1.a: the terminal's finite check (_finite), so nan, inf and -inf are
                    # refused with one line naming the value and the list is asked again
                    try:
                        new_value = _finite(raw, f"force on '{target}'")
                    except _CopyRunRefused as refusal:
                        print(f"\n  {refusal}\n")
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
                    # G5.1.2.d2: the modal material rule of G5.1.2.a first (no density, a plasticity curve)
                    try:
                        modal_problem = copy_run.modal_material_refusal(snapshot, choice,
                                                                        analysis_type())
                    except PipelineError as fault:
                        modal_problem = str(fault)
                    if modal_problem:
                        print(f"\n  {modal_problem}\n")
                        continue
                    problem = copy_run.validate_new_material(choice, snapshot.gravity,
                                                             snapshot.centrifugal)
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
                    # G5.1.2.a: a modal ANALYSIS is never rebuilt here; refused before the question
                    type_refusal = config_patch.analysis_type_refusal(snapshot.analysis)
                    if type_refusal:
                        print(f"\n  {type_refusal}\n")
                        continue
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

                    # O1.1: the run's strain key is carried through this edit, never dropped.
                    strain_kept = bool(snapshot.analysis and snapshot.analysis.get("strain") is True)
                    new_analysis = {"strain": True} if strain_kept else None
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
                        if strain_kept:
                            new_analysis["strain"] = True

                    problem = copy_run.validate_new_analysis(
                        snapshot.loads, snapshot.symmetry_plane, new_analysis,
                        snapshot.gravity, snapshot.constraints, centrifugal=snapshot.centrifugal,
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
            except prompts.GoBack:
                # "/b" inside one edit: undo just that edit, back to the menu.
                current_text = saved_text
                changes[:] = saved_changes
                snapshot = copy_run.read_snapshot_from_text(current_text)
                continue

            # G5.2.2.e (CRITIC_PLAN C-1): right after a force, axis or validation-force patch of a
            # buckling run, the edited text passes the buckling rules again (the type was read by
            # the load entry above); a refusal prints the line and undoes that edit.
            if action in ("force", "axis", "validation_force") and current_text != saved_text \
                    and type_word and type_word[0] == analysis_options.BUCKLING:
                # G5.2.2.j: the source run's tags are what the buckling case's face tests read
                buckling_refusal = copy_run.buckling_edit_refusal(current_text, run_dir_of(project, source))
                if buckling_refusal:
                    print(f"\n  {buckling_refusal}\n")
                    current_text = saved_text
                    changes[:] = saved_changes
                    snapshot = copy_run.read_snapshot_from_text(current_text)
                    continue

            warning = config_patch.check_validation_consistency(snapshot.loads, snapshot.validation)
            if warning:
                print(f"\n  Warning: {warning}\n")

            print("\n  Updated settings of the new run:")
            for line in copy_run.summarize(snapshot):
                print(f"    {line}")

    def create_step(_state: dict):
        if not changes:
            print("\n  No setting changes.")
        else:
            print("\n  Changes from the source run:")
            for line in changes:
                print(f"    - {line}")

        create = choose_with_default(
            f"Create run '{_state['new_name']}'?", [("yes", "Yes"), ("no", "No, cancel")],
            default_index=1,
        )
        if create != "yes":
            print("\n  Cancelled. Nothing was written.\n")
            _state["cancelled"] = True

    prompts.run_chain([name_step, mesh_step, edit_step, create_step], state)
    if state.get("cancelled"):
        return
    new_name = state["new_name"]
    keep_mesh = state["keep_mesh"]

    kept_problem = copy_run.gravity_kept(
        source_config_path.read_text(encoding="utf-8"), current_text)
    if kept_problem:
        print(f"\n  {kept_problem}\n")
        return

    # L2.2: a copy carries the source run's CONSTRAINTS (a prescribed displacement "value"
    # included) exactly; the same final guard as for GRAVITY.
    constraints_problem = copy_run.constraints_kept(
        source_config_path.read_text(encoding="utf-8"), current_text)
    if constraints_problem:
        print(f"\n  {constraints_problem}\n")
        return

    # G7.1.2.f (PLAN R2): the menu changes no centrifugal value, so the copy carries the block exactly
    centrifugal_problem = copy_run.centrifugal_kept(
        source_config_path.read_text(encoding="utf-8"), current_text)
    if centrifugal_problem:
        print(f"\n  {centrifugal_problem}\n")
        return

    result = copy_run.copy_run_files(project_dir, source, new_name, keep_mesh=keep_mesh)
    if not result.ok:
        print(f"\n  {result.reason}\n")
        return

    # WINDOWS-UNTESTED [W-044]: writing the bytes of current_text.encode("utf-8") keeps every "\n" as "\n", where write_text() would translate it to "\r\n" on Windows (inferred from the documented text-mode behaviour, not run) | RISK: LOW | VERIFY: on a real Windows machine create a run from a config and copy a run (terminal and menu), then check run_config.py has no "\r" byte, and that `fea edit-run` on it removes the ANALYSIS trailer and leaves LF endings
    run_layout.config_file(result.new_run_dir).write_bytes(current_text.encode("utf-8"))

    print(f"\n  Created '{new_name}'.")
    if keep_mesh:
        print(_copied_mesh_line(result.new_run_dir).replace("mesh: ", "Mesh ", 1))
        print()
        return

    print("  Now build its mesh.\n")
    from meshing import mesh_run_state
    mesh_menu_run(project, new_name, mesh_run_state, show_status=False)

    if not copy_run.has_built_mesh(project_dir, new_name):
        print(f"\n  '{new_name}' has no mesh yet. Build one later via 'Mesh (Create/Edit)' "
              f"from the project menu.\n")


# --------------------------------------------------------------------------- #
# The questions of the Mesh Convergence entries (G6.5.3.c). Every answer is judged IN PLACE by the
# study's own functions (tools.convergence: parse_allow, parse_watch, watch_plan, allowable_change)
# and handed on as the words of `fea converge`; nothing is started before the last answer.
# --------------------------------------------------------------------------- #

NOT_BUILT_LEAD = "No size run was built: "
"""The lead-in of every refusal line of the study's parsers and judges. An answer refused in place
prints that line without it (nothing was started), after "Not accepted: "."""

WATCH_KINDS_LINE = ("Kinds: disp (displacement magnitude), ux, uy, uz (displacement in one "
                    "direction), mises (von Mises stress), reaction (reaction force at a support)")

AUTO_STOP_RULE_LINE = ("The study stops when the largest displacement and every judged watched "
                       "quantity are within their limits; the peak stress is judged but does not "
                       "stop it (to steer by a stress, watch one away from supports and loads: "
                       "mises:TAG).")
"""G6.5.3.b: the line under the limits question of "Refine until settled" (the stop rule of
tools.convergence.auto_judgement: a watched quantity not judged because it touches a support or a
load, or is near zero, is left out of the rule)."""

AUTO_HELD_LINE = ("This run already holds a convergence study. Refine until settled starts a new "
                  "one: take 'Delete study' first, then this entry.")
"""G6.5.3.b: the line of "Refine until settled" on a run that holds a study (the door refuses
--auto there: tools.convergence.AUTO_HELD); nothing is asked."""


def _question_lines(text: str, indent: str = "  ") -> str:
    """One line of a question of the Mesh Convergence entries, wrapped at the width of the verdict
    block (tools.convergence.VERDICT_WIDTH); continuation lines are indented 6 spaces."""
    import textwrap
    from tools import convergence
    return "\n".join(textwrap.wrap(text, width=convergence.VERDICT_WIDTH, initial_indent=indent,
                                   subsequent_indent=" " * 6, break_long_words=False,
                                   break_on_hyphens=False))


def _not_accepted(exc: Exception) -> str:
    """The ONE line of an answer refused in place: "Not accepted: " and the study's own line from
    its first word after NOT_BUILT_LEAD, word for word otherwise (one line, not wrapped)."""
    text = str(exc)
    if text.startswith(NOT_BUILT_LEAD):
        text = text[len(NOT_BUILT_LEAD):]
    return f"  Not accepted: {text}"


def _kind_limit(kind: str) -> float:
    """The limit a watched quantity is judged with when no percent is given: its kind's default as
    the study takes it (tools.convergence._judge: STRESS_TOLERANCE for mises, else
    DISPLACEMENT_TOLERANCE; both PROVISIONAL)."""
    from tools import convergence
    return convergence.STRESS_TOLERANCE if kind == "mises" else convergence.DISPLACEMENT_TOLERANCE


def _percent_word(fraction: float) -> str:
    """A stored limit (a fraction) as the percent text handed on in a word: the shortest plain
    decimal that the study's own reader (tools.convergence.allowable_change) gives back as EXACTLY
    that fraction, so that a limit is never changed on the way. A fraction that no such text gives
    is a PipelineError: refused, never rounded."""
    from tools import convergence
    for digits in range(1, 18):
        text = f"{fraction * 100:.{digits}g}"
        try:
            if convergence.allowable_change(text, "the stored limit", text) == fraction:
                return text
        except PipelineError:
            continue
    raise PipelineError(f"The stored limit {fraction!r} cannot be written as a percent that the "
                        f"study reads back exactly; nothing was started.")


def _stored_study(project: str, run: str) -> dict:
    """What the run's study manifest holds AS IT STANDS ON DISK (not through read_study_record, which
    sets `watched` to null when it drops a point): {"watched": the stored list as it stands,
    "items": its entries as tools.convergence.merged_watch_items reads them (kind, typed_tag, item,
    limit; an entry it cannot read is its PipelineError), "allow": {"disp": fraction, "stress":
    fraction} when the manifest holds displacement_limit or stress_limit (manifest_limits; a value
    that is no fraction is its PipelineError), else None}. No manifest: no entry and no limit."""
    from tools import convergence
    path = run_layout.study_manifest_file(run_dir_of(project, run))
    if not path.is_file():
        return {"watched": None, "items": [], "allow": None}
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise PipelineError(f"The study manifest of {project}/{run} cannot be read ({exc}); "
                            f"nothing was started.") from None
    if not isinstance(manifest, dict):
        raise PipelineError(f"The study manifest of {project}/{run} is not an object; nothing was "
                            f"started.")
    watched = manifest.get("watched")
    items = convergence.merged_watch_items(watched, [], f"{project}/{run}")
    allow = None
    if "displacement_limit" in manifest or "stress_limit" in manifest:
        displacement_limit, stress_limit = convergence.manifest_limits(manifest)
        allow = {"disp": displacement_limit, "stress": stress_limit}
    return {"watched": watched, "items": items, "allow": allow}


class StudyQuestions:
    """The questions of the entries "Add mesh sizes to study" and "Add mesh sizes in the
    background" (with_sizes=True: the sizes, one re-solve question per typed size already recorded,
    the limits of the largest displacement and the peak stress, the watched quantities, then one
    allowable change per typed quantity without @PCT) and "Watch another quantity (no solve)"
    (with_sizes=False: the last two only), G6.5.3.c.

    A chain in which /b steps back ONE question, whatever it is, and a question asked again offers
    its earlier answer as Enter (06 D36). /b at the first question cancels (prompts.BackAtStart);
    /q cancels anywhere (prompts.ChainCancelled). Each answer is judged in place by the study's own
    function; a refusal prints its one line (_not_accepted) and the same question is asked again.
    Nothing is started here: ask() returns the words, or None when the entry ends without a study
    (its line printed).

    KEEP: the watched list is the stored entries in their stored order, each with its stored limit,
    then the typed ones, by the add form's rule (tools.convergence.merged_watch_items): a quantity
    typed again keeps its place and is not refused, and its limit question offers its present
    limit. Enter at the limits question keeps the limits the study stores (none stored: none is
    handed on); a limit not typed keeps its stored value.

    auto=True (G6.5.3.b, "Refine until settled" and its background twin, on a run with no study):
    the refinement ratio and the most steps (each judged by tools.convergence.parse_auto; Enter =
    not handed on, the door's default), then the limits, with one line on what stops the study,
    and the watched quantities as above."""

    def __init__(self, project: str, run: str, with_sizes: bool, auto: bool = False):
        from tools import convergence
        self.project, self.run, self.with_sizes, self.auto = project, run, with_sizes, auto
        self.where = f"{project}/{run}"
        self.stored = _stored_study(project, run)
        self.stored_limits = {self.key(item): item["limit"] for item in self.stored["items"]}
        self.manifest = _convergence_manifest(project, run) if with_sizes else None
        self.present = (convergence.existing_study_sizes(PROJECTS_DIR / project, run)
                        if with_sizes else set())
        self.sizes_answer: str | None = None
        self.ratio_answer: str | None = None
        self.steps_answer: str | None = None
        self.typed_sizes: list[tuple[float, str]] = []
        self.resolve: dict[tuple[int, float], bool] = {}
        self.limits_answer: str | None = None
        self.watch_answer: str | None = None
        self.typed: list[dict] = []
        self.merged: list[dict] = []
        self.names: dict[tuple[str, str], str] = {}
        self.percents: dict[tuple[str, str], str] = {}
        self._tags: tuple[list[str], str] | None = None

    @staticmethod
    def key(item: dict) -> tuple[str, str]:
        """A watched quantity: its kind and its tag compared case-insensitively (the study's rule)."""
        return item["kind"], item["typed_tag"].upper()

    # ---- the chain ----

    def steps(self) -> list[tuple[str, object]]:
        """The questions, as far as the answers so far decide them, in the order they are asked."""
        seq: list[tuple[str, object]] = []
        if self.auto:
            seq.append(("ratio", None))
            if self.ratio_answer is None:
                return seq
            seq.append(("max_steps", None))
            if self.steps_answer is None:
                return seq
            seq.append(("limits", None))
            if self.limits_answer is None:
                return seq
        if self.with_sizes:
            seq.append(("sizes", None))
            if self.sizes_answer is None:
                return seq
            accepted: list[float] = []
            for index, (size, _) in enumerate(self.typed_sizes):
                if size in self.present and size not in accepted:
                    key = (index, size)
                    seq.append(("resolve", key))
                    if key not in self.resolve:
                        return seq
                    if not self.resolve[key]:
                        continue
                accepted.append(size)
            seq.append(("limits", None))
            if self.limits_answer is None:
                return seq
        seq.append(("watch", None))
        if self.watch_answer is None:
            return seq
        seq += [("percent", self.key(item)) for item in self.typed if "limit" not in item]
        return seq

    def ask(self) -> dict | None:
        """Ask the chain to its end: the words (result), or None (the entry's line printed)."""
        index = 0
        while True:
            seq = self.steps()
            if index >= len(seq):
                try:
                    return self.result()
                except PipelineError as exc:
                    print(f"\n  {exc}\n")
                    return None
            name, key = seq[index]
            try:
                stop = getattr(self, f"ask_{name}")(key)
            except prompts.GoBack:
                if index == 0:
                    raise prompts.BackAtStart() from None
                index -= 1
                continue
            if stop:
                return None
            index += 1

    # ---- the questions (True: the entry ends here, its line printed) ----

    def ratio_example(self) -> str:
        """The ratio question's first line (G6.5.3.b): what the ratio does on this run's mesh, with
        the first three steps of the default ratio (a tet: the element sizes; a hex: the division
        counts, each ceil(R x n) as the study makes them). Nothing more when the mesh record
        cannot give them (the study then says why itself)."""
        import math
        from fractions import Fraction

        from meshing import mesh_run_state
        from tools import convergence
        default = convergence.AUTO_RATIO_DEFAULT
        ratio = Fraction(default)
        try:
            state = mesh_run_state.load_built_state(run_dir_of(self.project, self.run)) or {}
        except PipelineError:
            state = {}
        if state.get("mesher_type") == mesh_run_state.MESHER_HEX:
            stats = state.get("stats") or {}
            counts = [stats.get(key) for key in ("divisions_axial", "divisions_cross_a",
                                                 "divisions_cross_b")]
            shown = ""
            if all(isinstance(count, int) and count >= 1 for count in counts):
                steps = []
                for _ in range(2):
                    counts = [int(math.ceil(ratio * count)) for count in counts]
                    steps.append(" x ".join(str(count) for count in counts))
                now = " x ".join(str(stats[key]) for key in ("divisions_axial", "divisions_cross_a",
                                                             "divisions_cross_b"))
                shown = f" (your current mesh has {now} divisions; {default} gives {', '.join(steps)}, ...)"
            return f"Refinement ratio: each step multiplies the divisions by it, rounded up{shown}."
        size = state.get("element_size")
        shown = ""
        if isinstance(size, (int, float)) and size > 0:
            sizes = ", ".join(f"{float(Fraction(size) / ratio ** step):.3g}" for step in (1, 2, 3))
            shown = f" (your current run uses {float(size):g} mm; {default} gives {sizes}, ... mm)"
        return f"Refinement ratio: each step divides the element size by it{shown}."

    def ask_ratio(self, _key) -> bool:
        from tools import convergence
        earlier = self.ratio_answer
        floor = f"{float(convergence.AUTO_RATIO_FLOOR):g}"
        offered = (f"{earlier} (your earlier answer)" if earlier else
                   f"{convergence.AUTO_RATIO_DEFAULT}, the provisional default")
        while True:
            print()
            print(_question_lines(self.ratio_example()))
            print(_question_lines(f"{floor} or more. Enter = {offered}:"))
            raw = (prompts.read_answer("  > ") or (earlier or "")).strip()
            try:
                convergence.parse_auto(True, False, False, raw or None, None)
            except PipelineError as exc:
                print(_not_accepted(exc))
                continue
            self.ratio_answer = raw
            return False

    def ask_max_steps(self, _key) -> bool:
        from tools import convergence
        earlier = self.steps_answer
        low, high = convergence.AUTO_MAX_STEPS_RANGE
        offered = (f"{earlier} (your earlier answer)" if earlier else
                   f"{convergence.AUTO_MAX_STEPS_DEFAULT}, the provisional default")
        while True:
            print()
            print(_question_lines(f"At most how many finer meshes to solve, {low} to {high}? "
                                  f"Enter = {offered}:"))
            raw = (prompts.read_answer("  > ") or (earlier or "")).strip()
            try:
                convergence.parse_auto(True, False, False, self.ratio_answer or None, raw or None)
            except PipelineError as exc:
                print(_not_accepted(exc))
                continue
            self.steps_answer = raw
            return False

    def ask_sizes(self, _key) -> bool:
        current_size = _current_element_size(self.project, self.run)
        reminder = f" (your current run uses {current_size:g}mm)" if current_size else ""
        print(f"\n  Enter mesh sizes to test, comma-separated{reminder} - "
              f"4 is a typical choice:")
        earlier = self.sizes_answer
        if earlier:
            print(f"  Enter = {earlier} (your earlier answer)")
        raw = prompts.read_answer("  > ") or (earlier or "")
        if not raw:
            print("  No sizes entered.\n")
            return True
        typed = [part.strip() for part in raw.split(",") if part.strip()]
        try:
            sizes = [float(part) for part in typed]
        except ValueError:
            print(f"  Could not parse '{raw}' as a comma-separated list of "
                  f"numbers - try again, e.g. 5,4,3,2.5\n")
            return True
        if len(sizes) < 1:
            print("  Enter at least one mesh size.\n")
            return True
        self.sizes_answer = raw
        self.typed_sizes = list(zip(sizes, typed))
        return False

    def ask_resolve(self, key) -> bool:
        # Per-size re-solve confirmation: decided HERE, before the study is called, which always
        # (re)solves whatever it is given. A size the user declines to re-solve is left out of the
        # call entirely - its existing entry and persisted run folder are untouched.
        _, size = key
        print()
        answer = prompts.ask_yes_no(
            f"This run already has a {size:g}mm result. Re-solve "
            f"and overwrite it?", default=bool(self.resolve.get(key, False)))
        self.resolve[key] = answer
        if not answer:
            print(f"  Skipping {size:g}mm - existing result unchanged.\n")
        return False

    def sizes_to_solve(self) -> list[str]:
        """The typed sizes to solve AS TYPED: a recorded size only when its re-solve was answered y."""
        accepted: list[float] = []
        texts: list[str] = []
        for index, (size, text) in enumerate(self.typed_sizes):
            if size in self.present and size not in accepted and not self.resolve.get((index, size)):
                continue
            accepted.append(size)
            texts.append(text)
        return texts

    def ask_limits(self, _key) -> bool:
        from tools import convergence
        if not self.auto:
            texts = self.sizes_to_solve()
            if not texts:
                print("  Nothing to solve.\n")
                return True
            if self.manifest is None and len(texts) < 2:
                print("  A convergence study needs at least two mesh sizes "
                      "the first time - enter two or more.\n")
                return True
        stored = self.stored["allow"]
        if stored:
            now = (f"{convergence.percent_text(stored['disp'])} and "
                   f"{convergence.percent_text(stored['stress'])} (this study's own)")
        else:
            now = (f"{convergence.percent_text(convergence.DISPLACEMENT_TOLERANCE)} and "
                   f"{convergence.percent_text(convergence.STRESS_TOLERANCE)} (provisional defaults)")
        earlier = self.limits_answer
        while True:
            print()
            print(_question_lines(f"Limits of the largest displacement and the peak stress: {now}."))
            if self.auto:
                print(_question_lines(AUTO_STOP_RULE_LINE))
            if earlier:
                print(_question_lines(f"Enter = {earlier} (your earlier answer); type keep to keep "
                                      f"them, or type new ones:"))
            else:
                print(_question_lines("Enter = keep them, or type new ones (for example disp=1.5, "
                                      "stress=3):"))
            print(_question_lines("A limit you do not type keeps its value."))
            raw = prompts.read_answer("  > ") or (earlier or "")
            if raw.lower() == "keep":
                raw = ""
            if raw:
                try:
                    convergence.parse_allow([raw])
                except PipelineError as exc:
                    print(_not_accepted(exc))
                    continue
            self.limits_answer = raw
            return False

    def tag_lines(self) -> tuple[list[str], str]:
        """(the line naming the run's tags, supports marked, the example of the watch question
        built from those tags). A tag list that cannot be read gives the study's own line."""
        from tagging import fingerprint
        from tools import convergence, reaction_probe
        if self._tags is None:
            try:
                tags = fingerprint.load_manifest(
                    run_layout.manifest_file(run_dir_of(self.project, self.run)))["tags"]
            except PipelineError as exc:
                text = convergence.WATCH_NO_TAGS.format(where=self.where, why=exc)
                text = text[len(NOT_BUILT_LEAD):] if text.startswith(NOT_BUILT_LEAD) else text
                self._tags = ([_question_lines(text[:1].upper() + text[1:], "    ")], "uy:TAG")
                return self._tags
            held = {str(name).upper() for name in
                    reaction_probe.held_tags(PROJECTS_DIR / self.project, self.run)[0]}
            named, supports, others = [], [], []
            for name, entry in tags.items():
                what = "face" if entry.get("dim") == fingerprint.DIM_FACE else "edge"
                if str(name).upper() in held:
                    named.append(f"{name} ({what}, support)")
                    supports.append(name)
                else:
                    named.append(f"{name} ({what})")
                    others.append(name)
            example = [f"uy:{(others or supports)[0]}"] + ([f"reaction:{supports[0]}"] if supports else [])
            self._tags = ([_question_lines(f"Tags of this run: {', '.join(named)}", "    ")],
                          ", ".join(example))
        return self._tags

    def watch_question(self, earlier: str | None) -> list[str]:
        from tools import convergence
        lines = [_question_lines("Watch anything besides the largest displacement and the peak "
                                 "stress?")]
        if self.stored["items"]:
            kept = ", ".join(f"{item['item']} ({convergence.percent_text(item['limit'])})"
                             for item in self.stored["items"])
            lines.append(_question_lines(f"This study already watches (kept): {kept}. Type one "
                                         f"again to change its limit.", "    "))
        tag_lines, example = self.tag_lines()
        lines += tag_lines
        lines.append(_question_lines(WATCH_KINDS_LINE, "    "))
        offered = (f"Enter = {earlier} (your earlier answer); type none for nothing more." if earlier
                   else "Enter = nothing more.")
        lines.append(_question_lines(f"Type KIND:TAG, several separated by commas (for example "
                                     f"{example}). {offered}"))
        return lines

    def ask_watch(self, _key) -> bool:
        from tools import convergence
        earlier = self.watch_answer
        while True:
            print()
            print("\n".join(self.watch_question(earlier)))
            raw = prompts.read_answer("  > ") or (earlier or "")
            if raw.strip().lower() == "none":
                raw = ""
            try:
                typed = convergence.parse_watch([raw]) if raw else []
                merged = convergence.merged_watch_items(self.stored["watched"], typed, self.where)
                quantities = []
                if merged and (typed or self.with_sizes):
                    quantities = convergence.watch_plan(run_dir_of(self.project, self.run),
                                                        self.where, merged).quantities
            except PipelineError as exc:
                print(_not_accepted(exc))
                continue
            self.watch_answer = raw
            self.typed, self.merged = typed, merged
            self.names = {self.key(item): f"{quantity['kind']}:{quantity['tag']}"
                          for item, quantity in zip(merged, quantities)}
            return False

    def ask_percent(self, key) -> bool:
        from tools import convergence
        item = next(item for item in self.typed if self.key(item) == key)
        name = self.names.get(key, item["item"])
        earlier = self.percents.get(key)
        if earlier:
            offered = f"Enter = {earlier}%, your earlier answer"
        elif key in self.stored_limits:
            offered = f"Enter = {convergence.percent_text(self.stored_limits[key])}, its present limit"
        else:
            offered = (f"Enter = {convergence.percent_text(_kind_limit(item['kind']))}, the "
                       f"provisional default")
        while True:
            print()
            print(_question_lines(f"Allowable change of {name} in percent ({offered}):"))
            raw = prompts.read_answer("  > ") or (earlier or "")
            if raw:
                try:
                    convergence.allowable_change(raw, "the --watch item", f"{item['item']}@{raw}")
                except PipelineError as exc:
                    print(_not_accepted(exc))
                    continue
            self.percents[key] = raw
            return False

    # ---- the words ----

    def result(self) -> dict:
        """The words of the answers: "sizes" (the sizes to solve as typed; with_sizes only),
        "allow" (the --allow items, or None: none handed on), "watch" (the --watch items of the
        whole list in its order), "typed" (the typed ones, in the order typed), "new" and
        "new_names" (the typed ones the study does not watch yet, with and without their limit).
        An item whose limit is its kind's default is written without @PCT."""
        from tools import convergence
        typed_keys = [self.key(item) for item in self.typed]
        texts: dict[tuple[str, str], str] = {}
        for item in self.merged:
            key = self.key(item)
            if key in typed_keys and "limit" not in item:
                answer = self.percents.get(key) or ""
                fraction = (convergence.allowable_change(answer, "the --watch item",
                                                         f"{item['item']}@{answer}")
                            if answer else self.stored_limits.get(key))
            else:
                fraction = item.get("limit")
            name = self.names.get(key, item["item"])
            if fraction is not None and fraction != _kind_limit(item["kind"]):
                name += f"@{_percent_word(fraction)}"
            texts[key] = name
        words = {"sizes": self.sizes_to_solve() if self.with_sizes else None, "allow": None,
                 "ratio": self.ratio_answer or None, "max_steps": self.steps_answer or None,
                 "watch": [texts[self.key(item)] for item in self.merged],
                 "typed": [texts[key] for key in typed_keys],
                 "new": [texts[key] for key in typed_keys if key not in self.stored_limits],
                 "new_names": [self.names.get(key, texts[key].split("@")[0])
                               for key in typed_keys if key not in self.stored_limits]}
        present = self.stored["allow"]
        if (self.with_sizes or self.auto) and self.limits_answer:
            allow = []
            for piece in self.limits_answer.split(","):
                name, _, value = piece.partition("=")
                allow.append(f"{name.strip().lower()}={value.strip()}")
            given = convergence.parse_allow(allow)
            allow += [f"{name}={_percent_word(present[name])}" for name in convergence.ALLOW_KEYS
                      if present and name not in given]
            words["allow"] = allow
        elif self.with_sizes and present:
            words["allow"] = [f"{name}={_percent_word(present[name])}"
                              for name in convergence.ALLOW_KEYS]
        return words


def _ask_study_words(project: str, run: str, with_sizes: bool, auto: bool = False) -> dict | None:
    """StudyQuestions(...).ask(), or None after the one line of a study manifest that cannot be
    read (its watched list or its limits)."""
    try:
        questions = StudyQuestions(project, run, with_sizes, auto)
    except PipelineError as exc:
        print(f"\n  {exc}\n")
        return None
    return questions.ask()


def ask_study_sizes(project: str, run: str) -> dict | None:
    """The questions of "Add mesh sizes to study" and "Add mesh sizes in the background", one set
    for both (StudyQuestions with sizes): the sizes, one re-solve question per size already
    recorded, the limits of the two verdicts, the watched quantities and their limits. Returns the
    words (StudyQuestions.result: the sizes to solve AS TYPED, one text each, and the --watch and
    --allow items), or None when nothing is to be solved (the line that says why is already
    printed). "/b" steps back one question (at the first one it cancels: prompts.BackAtStart); "/q"
    raises prompts.ChainCancelled."""
    return _ask_study_words(project, run, True)


def study_in_menu(project: str, run: str, words: dict) -> None:
    """The entry "Add mesh sizes to study" after its questions (G6.5.3.c): the study in the
    foreground, `fea converge <project> <run> --sizes <sizes> [--watch <item> ...] [--allow <item>
    ...]` (tools.convergence.run_convergence_study; with no watched quantity and no limit handed on
    the call of before, the sizes alone). Then, for quantities NEW to a study that keeps sizes this
    call did not solve, the add form `fea converge <project> <run> --watch <the new items>`
    (add_watched_quantities: no mesh, no solve), so that every recorded size gets their value; it
    prints the add form's one line. A refusal of either prints its line; the screen comes back."""
    from tools import convergence
    call = {"project_dir": PROJECTS_DIR / project, "run_name": run,
            "sizes": [float(size) for size in words["sizes"]]}
    try:
        if words["watch"]:
            call["watch"] = convergence.parse_watch(words["watch"])
        if words["allow"]:
            call["allow"] = convergence.parse_allow(words["allow"])
        outcome = convergence.run_convergence_study(**call)
    except PipelineError as exc:
        print(f"\n{exc}\n")
        return
    if outcome["failed"]:
        print(convergence.failure_summary(outcome["failed"]))
    solved = set(call["sizes"])
    kept = [record for record in outcome.get("records") or [] if record["element_size"] not in solved]
    if not (words["new"] and kept and outcome.get("manifest_path")):
        return
    try:
        added = convergence.add_watched_quantities(PROJECTS_DIR / project, run,
                                                   convergence.parse_watch(words["new"]))
    except PipelineError as exc:
        print(f"\n  {exc}\n")
        return
    print(f"\n  {convergence.added_line(added['sizes'])}\n")


def watch_another_quantity(project: str, run: str) -> None:
    """The entry "Watch another quantity (no solve)" (G6.5.3.c), shown only with a study whose record
    holds points: the watched-quantity questions (StudyQuestions without sizes), then the add form
    `fea converge <project> <run> --watch <the typed items>` (no --sizes:
    tools.convergence.add_watched_quantities, which keeps the stored entries and limits itself;
    nothing is meshed or solved). It prints the add form's one line, or its refusal (no_study,
    stored_size_unusable, the study lock, the analysis type). Enter with nothing typed calls nothing
    and writes nothing."""
    from tools import convergence
    words = _ask_study_words(project, run, False)
    if words is None:
        return
    if not words["typed"]:
        print("\n  Nothing was added.\n")
        return
    try:
        added = convergence.add_watched_quantities(PROJECTS_DIR / project, run,
                                                   convergence.parse_watch(words["typed"]))
    except PipelineError as exc:
        print(f"\n  {exc}\n")
        return
    print(f"\n  {convergence.added_line(added['sizes'])}\n")


# PROVISIONAL: how long the menu reads the state of a study job it has just started, so that a study
# the pipeline refuses at once shows its one line instead of "Started".
STUDY_START_WAIT_S = 5.0


def start_background_study(project: str, run: str) -> bool:
    """The entry "Add mesh sizes in the background" (GM.20.3.b1): the same questions as the
    foreground entry (ask_study_sizes), then `fea start-study <project> <run> --sizes=<text>
    [--watch=<item> ...] [--allow=<item> ...]` (job_body; never --force; G6.5.3.c: one --watch word
    per watched item of the whole list, one --allow word per limit handed on, so a job of sizes
    alone has exactly the one word of before). A live job of this run or of another one is said
    BEFORE any question. Before the job starts, one line names each typed quantity that is new to a
    study keeping sizes this job does not solve: those sizes get no value of it from the job. True
    when a job was started (the submenu then closes and the run screen follows); the Started line
    names the job as core/run_job.study_description does. No line about an END is printed here: the
    run screen prints it (job_ended_lines)."""
    from core import run_job

    job = job_state(project, run)
    if print_busy_line(project, run, job if job_running(job) else None):
        return False
    words = ask_study_sizes(project, run)
    if words is None:
        return False
    text = ",".join(words["sizes"])
    if words["new_names"]:
        solving = {float(size) for size in words["sizes"]}
        kept = [record["element_size"] for record in
                (_convergence_manifest(project, run) or {}).get("records") or []
                if record["element_size"] not in solving]
        if kept:
            listed = ", ".join(f"{size:g}" for size in kept)
            print()
            for name in words["new_names"]:
                print(_question_lines(f"{name} is new to this study: the sizes already solved "
                                      f"({listed} mm) get no value of it from this job. Choose "
                                      f"'Watch another quantity' when the job has ended (no solve)."))
    job_words = [f"--sizes={text}", *(f"--watch={item}" for item in words["watch"]),
                 *(f"--allow={item}" for item in words["allow"] or [])]
    described = run_job.study_description({"sizes": text, "watch": words["watch"]})
    return _start_study_job(project, run, job_words, described)


def _start_study_job(project: str, run: str, job_words: list[str], described: str) -> bool:
    """`fea start-study <project> <run> <job_words>` (job_body) for the two background entries of
    the Mesh Convergence screen: its refusal or busy line, or, when the job did not end within
    STUDY_START_WAIT_S, the Started line that names the job as core/run_job.study_description does
    (`described`). True when a job was started."""
    import time

    from core import job_json

    print("\n  Starting the background study ...", flush=True)
    body = job_body("start-study", project, run, *job_words)
    if body["status"] != job_json.STARTED:
        if not (body["status"] == job_json.BUSY
                and print_busy_line(project, run, body if body["job"] else None)):
            print(f"\n  {body['message']}\n")          # the command's own line
        return False
    deadline = time.monotonic() + STUDY_START_WAIT_S
    while True:
        now = job_state(project, run)
        if not job_running(now) or now["job"] != body["job"]:
            return True                                # ended, or no longer this job
        if time.monotonic() >= deadline:
            break
        time.sleep(0.25)
    print(f"\n  Started in the background: convergence study, {described}. It keeps running when "
          f"the menu is closed. To see how far it is: \"Follow the background study\".\n")
    return True


def refine_in_menu(project: str, run: str) -> str | None:
    """The entry "Refine until settled" (G6.5.3.b), on a run with no study: its questions
    (StudyQuestions with auto), then the study in the foreground, `fea converge <project> <run>
    --auto [--ratio R] [--max-steps N] [--watch <item> ...] [--allow <item> ...]`
    (tools.convergence.run_convergence_study with sizes [] and auto = parse_auto of the typed
    texts; a text not typed is not handed on). Returns the text to print after the verdict block:
    the study's own stop lines (outcome["auto_stop"], the door's text) and then the failed step,
    if any; None when nothing was started (a refusal prints its one line here)."""
    from tools import convergence
    words = _ask_study_words(project, run, False, auto=True)
    if words is None:
        return None
    call = {"project_dir": PROJECTS_DIR / project, "run_name": run, "sizes": []}
    try:
        call["auto"] = convergence.parse_auto(True, False, False, words["ratio"], words["max_steps"])
        if words["watch"]:
            call["watch"] = convergence.parse_watch(words["watch"])
        if words["allow"]:
            call["allow"] = convergence.parse_allow(words["allow"])
        outcome = convergence.run_convergence_study(**call)
    except PipelineError as exc:
        print(f"\n{exc}\n")
        return None
    text = outcome.get("auto_stop") or ""
    if outcome.get("failed"):
        text += convergence.failure_summary(outcome["failed"])
    return text or None


def start_background_auto(project: str, run: str) -> bool:
    """The entry "Refine until settled in the background" (G6.5.3.b), on a run with no study: a
    live job is said BEFORE any question (as "Add mesh sizes in the background"), then the
    questions of "Refine until settled" and `fea start-study <project> <run> --auto
    [--ratio=R] [--max-steps=N] [--watch=<item> ...] [--allow=<item> ...]` (a ratio or a number of
    steps not typed is not handed on: the study's default). True when a job was started."""
    from core import run_job

    job = job_state(project, run)
    if print_busy_line(project, run, job if job_running(job) else None):
        return False
    words = _ask_study_words(project, run, False, auto=True)
    if words is None:
        return False
    job_words, record = ["--auto"], {"auto": True, "watch": words["watch"]}
    if words["ratio"] is not None:
        job_words.append(f"--ratio={words['ratio']}")
        record["ratio"] = words["ratio"]
    if words["max_steps"] is not None:
        job_words.append(f"--max-steps={words['max_steps']}")
        record["max_steps"] = words["max_steps"]
    job_words += [*(f"--watch={item}" for item in words["watch"]),
                  *(f"--allow={item}" for item in words["allow"] or [])]
    return _start_study_job(project, run, job_words, run_job.study_description(record))


def convergence_menu(project: str, run: str) -> None:
    """
    Mesh Convergence submenu for one run: add sizes, delete, view results, or
    view one individual tested size's own results.

    Navigation confirmed directly with Alekh: Add mesh sizes is always
    available for a meshed+solved run; Delete study, View results, and
    View individual result only appear once a study actually exists.
    "Add mesh sizes in the background" stands straight after "Add mesh sizes
    to study" where there is a background job (start_background_study).

    The record is additive, not one-shot (confirmed directly with Alekh
    after live testing showed the previous all-or-nothing model wasting a
    full re-solve of every size just to add one more): every "Add mesh
    sizes" invocation solves whatever sizes are typed and merges them into
    the run's existing record. A typed size already present in the record
    gets its own y/n re-solve confirmation, decided in ask_study_sizes before
    tools.convergence.run_convergence_study() - that function itself always
    (re)solves whatever it is given, per its own docstring's separation of
    "decide" (this menu) from "do" (that function).

    G6.5.3.a: each time the screen is shown with a stored study whose record holds points, the
    study's verdict block (tools.convergence.study_verdict_lines: largest displacement, peak
    stress, each stored watched quantity) is printed above the title, from the record alone.

    G6.5.3.c: both "Add mesh sizes" entries ask, after the sizes, the limits of the two verdicts and
    what to watch besides them, with an allowable change per typed quantity (StudyQuestions); the
    study's stored watched quantities and limits are kept. With a record that holds points, "Watch
    another quantity (no solve)" stands third: the add form of `fea converge` (watch_another_quantity).

    G6.5.3.b: "Refine until settled" (refine_in_menu, `fea converge --auto`) and, where "Add mesh
    sizes in the background" stands, "Refine until settled in the background"
    (start_background_auto, `fea start-study --auto`): on a run with no study straight after the two
    "Add mesh sizes" entries; on a run with a study they stand last and say only AUTO_HELD_LINE. The
    stop lines of a study refined here are printed once, after the verdict block, just above the
    entries.
    """
    from core.logging_setup import PipelineError
    from tools import convergence

    stop_lines: str | None = None
    while True:
        manifest = _convergence_manifest(project, run)

        replaced = (manifest or {}).get(convergence.REPLACED_NOT_COMPLETED) or []
        if replaced:
            # The one line for a size that is no longer a point of the study (GM.20.2.b4).
            print(f"\n  {convergence.replaced_line(replaced, convergence.derived_withheld(manifest))}\n")

        # G6.5.3.a: the verdict of the stored study, every time this screen is shown with one
        # (after a study, after View results, after a background study); none without records.
        try:
            verdict = convergence.study_verdict_lines(manifest)
        except PipelineError as exc:
            verdict = [f"  {exc}"]
        if verdict:
            print(("" if replaced else "\n") + "\n".join(verdict))
        if stop_lines:
            # G6.5.3.b: the stop lines of the study refined just now (the door's own text)
            print(stop_lines, end="")
            stop_lines = None

        actions: list[tuple[str, str]] = [("create", "Add mesh sizes to study")]
        # WINDOWS-UNTESTED [W-GM203B1-1]: on win32 the submenu does not show "Add mesh sizes in the background" (start-study is refused there, W-GM42B-2); the submenu was not run on Windows | RISK: LOW | VERIFY: on Windows open "Check mesh convergence" of a solved run: the second entry is not the background one
        offered = background_run_offered()
        if offered:
            actions.append(("create_background", "Add mesh sizes in the background"))
        refine = [("auto", "Refine until settled")]
        if offered:
            refine.append(("auto_background", "Refine until settled in the background"))
        if manifest is None:
            actions += refine
        if manifest is not None:
            records = manifest.get("records")
            if isinstance(records, list) and records:
                # G6.5.3.c: shown only when the verdict block can show (a record with points)
                actions.append(("watch", "Watch another quantity (no solve)"))
            actions.append(("delete", "Delete study"))
            actions.append(("view", "View results"))
            actions.append(("view_one", "View individual result"))
            actions += refine          # G6.5.3.b: last, so the entries above keep their numbers

        action = choose(f"Mesh Convergence  -  {project} / {run}", actions)
        if action is None:
            return

        try:
            if action in ("auto", "auto_background") and manifest is not None:
                # G6.5.3.b: --auto refuses a run that holds a study (AUTO_HELD); nothing is asked
                print("\n" + _question_lines(AUTO_HELD_LINE) + "\n")
                continue

            if action == "create":
                # G5.1.2.d1: a run whose ANALYSIS is not static is refused before the sizes
                # question; the convergence screen comes back.
                if refused_not_static(project, run, convergence.DOOR_CONVERGE):
                    continue
                words = ask_study_sizes(project, run)
                if words is None:
                    continue
                study_in_menu(project, run, words)

            elif action == "create_background":
                if refused_not_static(project, run, convergence.DOOR_CONVERGE):
                    continue
                if start_background_study(project, run):
                    return

            elif action == "auto":
                if refused_not_static(project, run, convergence.DOOR_CONVERGE):
                    continue
                stop_lines = refine_in_menu(project, run)

            elif action == "auto_background":
                if refused_not_static(project, run, convergence.DOOR_CONVERGE):
                    continue
                if start_background_auto(project, run):
                    return

            elif action == "watch":
                if refused_not_static(project, run, convergence.DOOR_CONVERGE):
                    continue
                watch_another_quantity(project, run)

            elif action == "delete":
                print()
                if not prompts.ask_yes_no(
                    f"Delete the convergence study for {run}? This removes "
                    f"every persisted mesh-size run it created. This cannot be "
                    f"undone."
                ):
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
                execute("view.py", [project_path(project), run, "--results", "--report-only"])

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
                execute("view.py", [project_path(project), chosen, "--results"])
        except (prompts.GoBack, prompts.ChainCancelled):
            print("\n  Cancelled - nothing was changed.\n")
            continue


# --------------------------------------------------------------------------- #
# Mesh (Create/Edit) menu - lives inside a project's own menu (project_menu),
# not as a top-level entry - Part 1 of the hex-meshing menu-integration
# restructure.
# --------------------------------------------------------------------------- #

def mesh_menu_run(project: str, run: str, mesh_run_state, show_status: bool = True) -> None:
    """Build (first time) or edit (regenerate) a single run's mesh. After a successful build at a
    terminal the mesh viewer opens by itself and, when it is closed, this returns to the screen it
    was called from (see _open_built_mesh); without a terminal the status screen comes back.
    show_status=False leaves out the header status line: Copy a run, which opens the run screen
    (with its own status line) right after this screen, passes it."""
    run_dir = run_dir_of(project, run)

    while True:
        status = mesh_status(project, run)
        try:
            state = mesh_run_state.load_built_state(run_dir)
        except PipelineError:
            state = None  # unreadable state: the status line already says so
        if show_status:
            print(f"\n  {project} / {run}  -  mesh state: {mesh_run_state.mesh_label(status)}")
            print()

        if mesh_run_state.offers_build_not_edit(status):
            # No mesh to edit: the edit path would ask the same questions and
            # run the same build (tools.mesh_menu.build_run_mesh has no
            # precondition on an existing mesh), so offer it as a build.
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
        mesher_type = default_type
        built = False
        # "/b" at the mesher-type question returns to this run's mesh menu;
        # "/b" at a later question (element size, the hex questions) returns
        # to the mesher-type question with the earlier answer as the default.
        # "/q" leaves to the project menu (it propagates). Nothing is built
        # before the last question, except hex's Gmsh tagging step, which
        # "/b" cannot undo (see _mesh_menu_build_hex).
        try:
            # Every question from the mesher type on offers /g (the geometry opens, then the same
            # question is shown again).
            with prompts.geometry_offered(_geometry_for(project)):
                while True:
                    mesher_type = choose_with_default(
                        f"Mesher type{' (current: ' + default_type + ')' if state else ''}?",
                        type_options,
                        default_index=_default_index(type_options, mesher_type),
                    )
                    try:
                        if mesher_type == mesh_run_state.MESHER_TET:
                            built = _mesh_menu_build_tet(project, run, state)
                        else:
                            built = _mesh_menu_build_hex(project, run)
                    except prompts.GoBack:
                        continue
                    break
        except prompts.GoBack:
            continue
        if built and prompts.stdin_is_terminal():
            _open_built_mesh(project, run, mesh_run_state,
                             settle=mesher_type == mesh_run_state.MESHER_HEX)
            return


def _open_built_mesh(project: str, run: str, mesh_run_state, settle: bool = False) -> None:
    """After a successful interactive build: open the mesh viewer - the same function the "View the
    mesh" entry uses - once. It returns when the window is closed; a viewer that cannot be opened
    costs one line. The caller then returns to the screen the mesh entry was chosen from, and that
    screen prints the mesh status once. settle: a short pause first, because a Gmsh window (the
    hex cross-section tagging) was only just closed and a new native window opened at once may
    not be raised (see native_gmsh.launch)."""
    if settle:
        import time
        time.sleep(0.5)

    from viewing import gmsh_viewer
    try:
        gmsh_viewer.view_mesh(run_layout.mesh_file(run_dir_of(project, run)))
    except Exception as exc:  # noqa: BLE001 - the mesh is built; a viewer that fails costs a line
        reason = (str(exc).strip().splitlines() or [type(exc).__name__])[0]
        print(f"  The mesh was built, but the viewer could not be opened: {reason}\n")


def _mesh_menu_build_tet(project: str, run: str, state) -> bool:
    """The existing tet build/edit flow, unchanged in behaviour - split out
    of mesh_menu_run only to make room for the new tet/hex choice above it.
    True when the mesh was built."""
    from meshing import mesh_run_state

    default_size = (
        state["element_size"] if state and state["mesher_type"] == mesh_run_state.MESHER_TET
        else None
    )
    print()
    element_size = prompts.ask_number(
        "Element size in mm", default=default_size, allow_negative=False,
    )

    from tools import mesh_menu as mesh_menu_module
    from meshing import mesher as mesher_module
    print(f"\n  Meshing (tet, {element_size:g} mm). Large parts can take several "
          f"minutes; progress every {mesher_module.HEARTBEAT_S:g} s.", flush=True)
    try:
        stats = mesh_menu_module.build_run_mesh(
            PROJECTS_DIR / project, run, mesh_run_state.MESHER_TET, element_size,
        )
    except PipelineError as exc:
        print(f"\n{exc}\n")
        return False

    nodes = stats.get("nodes")
    nodes_text = _with_separators(nodes)
    print(
        f"\n  Mesh built: {nodes_text} nodes, "
        f"{_with_separators(stats.get('tet10_elements'))} C3D10 elements "
        f"({stats['mesher_type']}, {stats['element_size']:g} mm)"
    )
    limit_line = _node_limit_line(PROJECTS_DIR / project, run, nodes)
    if limit_line:
        print(f"  {limit_line}")
    print()
    return True


def _with_separators(value) -> str:
    return f"{value:,}" if isinstance(value, int) else f"{value}"


def _node_limit_line(project_dir, run: str, nodes) -> str:
    """One line stating the fact when the mesh is over the solver node limit, or
    a line saying the limit could not be checked. Empty when the mesh is within it.
    The solve itself stops at the limit unless the risk is accepted
    (resource_policy.check_nodes; run_with_resource_question asks only on a terminal)."""
    if not isinstance(nodes, int):
        return "Solver node limit not checked: the node count is unknown."
    try:
        from core import resource_policy as policy
        from meshing import mesh_sizing
        kind = mesh_sizing.run_kind(project_dir, run)
        ceiling = policy.node_ceiling(kind)
    except Exception as exc:  # noqa: BLE001 - reported, never skipped silently
        reason = (str(exc).strip().splitlines() or [type(exc).__name__])[0]
        return f"Solver node limit not checked: {reason}."
    if nodes <= ceiling:
        return ""
    return (f"Over the solver node limit: {nodes:,} nodes, limit {ceiling:,} ({kind} run). "
            f"The solve stops at this limit unless the risk is accepted.")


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
    print()
    return prompts.ask_number(question, allow_negative=False)


def _ask_positive_int(question: str) -> int:
    """Same discipline as _ask_positive_float, for a whole division count."""
    print()
    return prompts.ask_number(question, allow_negative=False, integer=True)


def _ask_hex_divisions(input_mode: str, axial_length: float,
                       cross_a_length: float, cross_b_length: float) -> dict[str, int]:
    """
    The hex division questions as a chain with an answer history: a target
    size and a pick per direction ("size" mode), or a count per direction
    ("divisions" mode). "/b" steps back one question; at the first question
    it raises prompts.BackAtStart, "/q" raises prompts.ChainCancelled.
    """
    from meshing.hex_mesher import resolve_size_candidates

    directions = (("axial", axial_length), ("cross-A", cross_a_length),
                  ("cross-B", cross_b_length))
    steps = []

    if input_mode == "size":
        def target_step(state: dict):
            print()
            state["target"] = prompts.ask_number(
                "Target element size in mm", default=state.get("target"),
                allow_negative=False,
            )
        steps.append(target_step)

        def direction_step(direction_name: str, length: float):
            def step(state: dict):
                primary, secondary = resolve_size_candidates(length, state["target"])
                size_primary = length / primary
                if primary == secondary:
                    # The target divides this direction's edge length with
                    # zero remainder: only ONE option exists, shown as an
                    # exact match (no picker with two identical lines).
                    print(
                        f"\n  {direction_name} (length {length:g} mm): "
                        f"{primary} divisions ({size_primary:.3f} mm) - exact match to target"
                    )
                    state[f"div:{direction_name}"] = primary
                    return prompts.SKIP
                size_secondary = length / secondary
                print(
                    f"\n  {direction_name} (length {length:g} mm): "
                    f"{primary} divisions ({size_primary:.3f} mm, closest) or "
                    f"{secondary} divisions ({size_secondary:.3f} mm)"
                )
                options = [
                    (str(primary), f"{primary} divisions ({size_primary:.3f} mm) - closest to target"),
                    (str(secondary), f"{secondary} divisions ({size_secondary:.3f} mm)"),
                ]
                choice = choose_with_default(
                    f"Divisions for {direction_name}?", options,
                    _default_index(options, str(state.get(f"div:{direction_name}"))),
                )
                state[f"div:{direction_name}"] = int(choice)
            return step

        steps += [direction_step(name, length) for name, length in directions]
    else:
        def count_step(direction_name: str):
            def step(state: dict):
                print()
                state[f"div:{direction_name}"] = prompts.ask_number(
                    f"Divisions for {direction_name}",
                    default=state.get(f"div:{direction_name}"),
                    allow_negative=False, integer=True,
                )
            return step

        steps += [count_step(name) for name, _ in directions]

    state = prompts.run_chain(steps)
    return {name: int(state[f"div:{name}"]) for name, _ in directions}


def _mesh_menu_build_hex(project: str, run: str) -> bool:
    """
    Guided hex mesh build flow (Part 3a): checks the cross-section is a
    clean rectangle, asks Element Size or Divisions, click-tags cross-A/
    cross-B in the Gmsh viewer, resolves final division counts and generates
    the mesh. True when the mesh was built; the viewer on the generated mesh
    is opened by mesh_menu_run (_open_built_mesh), as for a tet build.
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
        return False
    step_path = step_files[0]

    try:
        verdict = classify_sweepability(str(step_path))
    except PipelineError as exc:
        print(f"\n{exc}\n")
        return False
    if verdict.status != "SWEEPABLE":
        print(
            f"\n  Hex meshing needs a simple prismatic sweep; "
            f"the classifier reported {verdict.status}: {verdict.reason}\n"
        )
        return False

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
            return False
    finally:
        gmsh_import.finalize_gmsh()

    # Chain 1: the one question before the Gmsh step. Then the Gmsh step (a
    # barrier: "/b" never undoes it). Chain 2: the division questions. "/b" at
    # the first question of chain 2 returns to chain 1's question; the Gmsh
    # window then has to be used again if the answer is confirmed.
    input_mode_options = [
        ("size", "Element Size (one target, resolved per direction)"),
        ("divisions", "Divisions (enter each direction's count directly)"),
    ]
    input_mode = None
    while True:
        input_mode = choose_with_default(
            "Element size or exact divisions?", input_mode_options,
            _default_index(input_mode_options, input_mode),
        )

        try:
            run_folder = run_layout.run_root(project_dir, run)
            run_layout.require_manifest(run_folder)
            cross_a_tag, cross_b_tag = hex_edge_tagging.tag_cross_sections(
                run_folder, step_path, verdict.cap_faces, verdict.axis,
            )
        except PipelineError as exc:
            print(f"\n{exc}\n")
            return False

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
                return False
        finally:
            gmsh_import.finalize_gmsh()

        try:
            divisions = _ask_hex_divisions(
                input_mode, axial_length, cross_a_length, cross_b_length,
            )
        except prompts.BackAtStart:
            print(
                "\n  Going back. The cross-section tagging in Gmsh cannot be undone: "
                "its scratch file mesh/_hex_cross_section.geo is on disk, but no "
                "mesh has been built and no run file was changed. If you continue, "
                "Gmsh opens again for the tagging.\n"
            )
            continue
        break

    divisions_axial = divisions["axial"]
    divisions_cross_a = divisions["cross-A"]
    divisions_cross_b = divisions["cross-B"]

    try:
        stats = mesh_menu_module.build_run_hex_mesh(
            project_dir, run, divisions_axial, divisions_cross_a, divisions_cross_b,
            cross_a_tag, cross_b_tag,
        )
    except PipelineError as exc:
        print(f"\n{exc}\n")
        return False

    print(
        f"\n  Hex mesh built: {stats.get('nodes')} nodes, "
        f"{stats.get('hex20_elements')} HEX20 elements "
        f"(axial={stats.get('divisions_axial')}, cross_a={stats.get('divisions_cross_a')}, "
        f"cross_b={stats.get('divisions_cross_b')})\n"
    )
    return True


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

    run_dir = run_dir_of(project, run)
    mesh_path = run_layout.mesh_file(run_dir)
    status = mesh_status(project, run)
    label = mesh_run_state.mesh_label(status)

    if not mesh_run_state.mesh_file_exists(run_dir):
        print(f"\n  No mesh file exists for {project}/{run}: {label}.\n")
        return
    if status.state == mesh_run_state.NO_STATE:
        print(
            f"\n  {project}/{run} has a mesh.msh file, but no tracked mesh "
            f"state (mesh_state.json) - its mesher type is not known. "
            f"Opening it anyway.\n"
        )
    else:
        print()   # the run screen that comes back prints the mesh state once; not repeated here

    try:
        gmsh_viewer.view_mesh(mesh_path)
    except PipelineError as exc:
        print(f"\n{exc}\n")


def rename_run_menu(project: str, run: str) -> str | None:
    """Ask for the new name and call the same function as `fea rename-run` (no confirmation, M9).
    Returns the run's name afterwards (the new name when renamed, None when it was not)."""
    new = prompts.ask_text(f"New name for run '{run}'")
    if not new:
        return None
    code = rename_run_command([project, run, new])
    return new if code == 0 else None


def rename_project_menu(project: str) -> str | None:
    """Ask for the new name and call the same function as `fea rename-project` (no confirmation, M9).
    Returns the new name when renamed, None when not."""
    new = prompts.ask_text(f"New name for project '{project}'")
    if not new:
        return None
    return new if rename_project_command([project, new]) == 0 else None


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
        marks = run_marks(project, run)          # the same marks as `fea list` (one rule)
        options.append((run, f"{run}" + (f"   ({', '.join(marks)})" if marks else "")))

    chosen = choose("Which run should be deleted?", options)
    if chosen is None:
        return

    run_dir = run_dir_of(project, chosen)
    try:                                         # one writer per run (GM.4.2.a): the same refusal as `fea delete-run`
        run_lock.refuse_if_locked(run_dir)
    except run_lock.RunLocked as locked:
        print(f"\n  {locked}\n  Not deleted.\n")
        return
    print("  " + open_files_warning())
    print()
    if not prompts.ask_yes_no(
        f"Delete {project}/runs/{chosen} entirely? This cannot be undone."
    ):
        print("  Not deleted.\n")
        return

    try:
        # Checked AGAIN directly before the act (work review C-24): a background run can have been
        # started on this run while the question stood open.
        run_lock.refuse_if_locked(run_dir)
    except run_lock.RunLocked as locked:
        print(f"\n  {locked}\n  Not deleted.\n")
        return
    try:
        remove_tree(run_dir, allowed_root=run_layout.runs_dir(PROJECTS_DIR / project))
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
    try:                                         # one writer per run (GM.4.2.a): the same refusal as `fea delete-project`
        run_lock.refuse_if_project_locked(PROJECTS_DIR / project)
    except run_lock.RunLocked as locked:
        print(f"\n  {locked}\n  Not deleted.\n")
        return False
    print(f"\n  This will permanently delete {project} - its geometry, tags,")
    print(f"  and every run. This cannot be undone.")
    print("  " + open_files_warning())
    print()
    typed = prompts.ask_text(f"Type '{project}' to confirm")

    if typed != project:
        print("  Names did not match. Not deleted.\n")
        return False

    try:
        # Checked AGAIN directly before the act (work review C-24), as in delete_run_menu.
        run_lock.refuse_if_project_locked(PROJECTS_DIR / project)
    except run_lock.RunLocked as locked:
        print(f"\n  {locked}\n  Not deleted.\n")
        return False
    try:
        remove_tree(PROJECTS_DIR / project, allowed_root=PROJECTS_DIR)
    except PipelineError as exc:
        print(f"\n{exc}\n")
        return False
    print(f"\n  Deleted {project}\n")
    return True


from viewing.native_gmsh import NO_GUI_ENV  # noqa: E402  one name source (R5)


def step_picker_refusal() -> str | None:
    """
    The one rule for every native STEP-file picker: it opens only when a
    human is at a terminal. Returns the refusal text when the picker must NOT
    be launched, or None when it may be.

    The picker is refused when the environment variable FEA_NO_GUI is set to
    any non-empty value, or when standard input is not a terminal (an agent,
    a script, a pipe, a test). Why: an osascript or tkinter dialog opens on
    whoever's screen the machine has, and nothing in a non-interactive run can
    answer it - it stalls the run and interrupts the person at the desk.
    """
    if os.environ.get(NO_GUI_ENV):
        reason = f"{NO_GUI_ENV} is set"
    else:
        isatty = getattr(sys.stdin, "isatty", None)
        try:
            is_terminal = bool(isatty()) if isatty is not None else False
        except Exception:  # noqa: BLE001
            is_terminal = False
        if is_terminal:
            return None
        reason = "standard input is not a terminal"
    return (
        "A file picker is needed to choose the STEP file, and it was NOT opened "
        f"({reason}). Run it from a terminal, or copy the STEP file into the "
        f"project's geometry folder yourself ({PROJECTS_DIR}/<project>/geometry/) "
        "- this is the non-GUI way."
    )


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

    The single choke point for every native picker: step_picker_refusal()
    is checked first, so neither branch can open a dialog unless a human is
    at a terminal and FEA_NO_GUI is unset.
    """
    refusal = step_picker_refusal()
    if refusal is not None:
        raise PipelineError(refusal)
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
    The checks and the copy are copy_step_into(), shared with `fea new --step`.
    """
    chosen = _ask_for_step_file()
    if chosen is None:
        return
    outcome = copy_step_into(Path(chosen), geometry_dir)
    _print_step_outcome(outcome, geometry_dir)


# Exit codes of `fea new <name> --step PATH` (listed on the USAGE line).
# 1 and 2 keep their old meaning (1 = no name / name unusable or taken on the
# plain route, 2 = no picker possible). Each refusal class has its own number.
STEP_EXIT_MISSING = 4       # --step path does not exist / is not a file
STEP_EXIT_SUFFIX = 5        # not a .step or .stp file
STEP_EXIT_DIRECTORY = 6     # --step path is a folder
STEP_EXIT_NAME_TAKEN = 7    # a project of that name already exists
STEP_EXIT_SECOND_STEP = 8   # geometry folder already holds a STEP file
STEP_EXIT_USAGE = 9         # --step without a value, or an unknown argument
STEP_EXIT_BAD_NAME = 10     # the project name cannot be used
STEP_EXIT_COPY_FAILED = 11  # the copy itself failed (project already made)


class StepOutcome(NamedTuple):
    """One STEP check/copy result: code 0 = ok, otherwise a refusal class."""
    code: int
    message: str


def check_step_source(source: Path, geometry_dir: Path | None = None) -> StepOutcome:
    """
    Check a STEP source path without writing anything. Shared by the picker
    and `fea new --step` (one copy of the refusal logic). When geometry_dir
    already holds a STEP file the result is the second-STEP refusal.
    """
    if source.is_dir():
        return StepOutcome(
            STEP_EXIT_DIRECTORY, f"'{source}' is a folder, not a STEP file.")
    if not source.is_file():
        return StepOutcome(
            STEP_EXIT_MISSING, f"STEP file '{source}' does not exist.")
    if source.suffix.lower() not in (".step", ".stp"):
        return StepOutcome(
            STEP_EXIT_SUFFIX,
            f"'{source.name}' is not a .step or .stp file - skipped.")
    if geometry_dir is not None:
        existing = [
            p for p in geometry_dir.glob("*")
            if p.suffix.lower() in (".step", ".stp")
        ]
        if existing:
            return StepOutcome(
                STEP_EXIT_SECOND_STEP,
                f"{geometry_dir} already has a STEP file "
                f"({existing[0].name}). The pipeline expects exactly one.\n"
                f"  '{source.name}' was NOT copied - remove the existing "
                f"file first if you want to replace it.")
    return StepOutcome(0, "")


def copy_step_into(source: Path, geometry_dir: Path) -> StepOutcome:
    """Check, then copy source into geometry_dir. Refusals are returned."""
    outcome = check_step_source(source, geometry_dir)
    if outcome.code != 0:
        return outcome
    try:
        shutil.copy2(source, geometry_dir / source.name)
    except Exception as exc:  # noqa: BLE001
        return StepOutcome(
            STEP_EXIT_COPY_FAILED,
            f"Could not copy '{source.name}' into {geometry_dir}: {exc}")
    return StepOutcome(0, f"Copied {source.name} into {geometry_dir}")


def _print_step_outcome(outcome: StepOutcome, geometry_dir: Path) -> None:
    print(f"\n  {outcome.message}")
    if outcome.code == STEP_EXIT_SUFFIX:
        print(f"  Copy the correct file into {geometry_dir} yourself.")
    elif outcome.code == STEP_EXIT_COPY_FAILED:
        print("  Copy it yourself instead.")
    print()


def _new_project_slug(name: str) -> tuple[str | None, str | None, str]:
    """
    Resolve a project name WITHOUT creating or printing anything. Returns
    (slug, problem, message); problem is None, "bad_name", "exists" or
    "bad_dir_name".
    """
    from tagging import fingerprint

    def _ask(question: str, default: str = "") -> str:
        return name

    try:
        # A taken name is told apart from an unusable one (own exit code).
        taken = fingerprint.normalise_name(name).lower()
        if taken and PROJECTS_DIR.is_dir() and (PROJECTS_DIR / taken).is_dir() \
                and check_project_name_input(name) is None:
            return taken, "exists", f"A project called {taken} already exists."
    except Exception:  # noqa: BLE001
        pass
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
        return None, "bad_name", f"'{name}' cannot be used as a project name: {exc}"
    except Exception:  # noqa: BLE001
        return None, "bad_name", f"'{name}' cannot be used as a project name."

    if (PROJECTS_DIR / slug).exists():
        return slug, "exists", f"A project called {slug} already exists."
    problem = check_directory_name(slug)
    if problem is not None:
        return slug, "bad_dir_name", f"Invalid project name {slug!r}: {problem}."
    return slug, None, ""


def new_project_with_step(name: str, step_text: str, made: dict | None = None) -> int:
    """
    `fea new <name> --step PATH`: validate everything first, create nothing
    on any refusal, then make the project and copy the named STEP file.
    Returns 0 or a distinct STEP_EXIT_* code. No picker, no GUI.
    """
    source = Path(step_text).expanduser()
    outcome = check_step_source(source)
    if outcome.code != 0:
        print(f"\n  {outcome.message}\n  No project was created.\n")
        return outcome.code
    _, problem, message = _new_project_slug(name)
    if problem is not None:
        print(f"\n  {message}\n  No project was created.\n")
        return STEP_EXIT_NAME_TAKEN if problem == "exists" else STEP_EXIT_BAD_NAME
    return new_project(name, step_source=source, made=made)


NEW_EXIT_CODES = {"created": 0, "error": 1, "step_missing": 4, "not_a_step_file": 5, "step_is_folder": 6,
                  "name_taken": 7, "usage_error": 9, "bad_name": 10, "copy_failed": 11}
# Status word -> exit code of `fea new <name> --step PATH --json` (new_json_command): the ONE table
# of the JSON form. The numbers are the STEP_EXIT_* codes above, which the command has without
# --json too (a test compares them); 8 cannot come from `fea new` (a new project holds no STEP
# file yet). "error" (1) is the two answers of new_project itself: a name that was taken between
# the two checks, and a folder name that raises.


def _new_body(status: str, message: str, made: dict | None = None) -> dict:
    """A body of `fea new ... --json`: the same seven keys in every status (schema: new_json_command)."""
    made = made or {}
    return {"command": "new", "status": status, "exit_code": NEW_EXIT_CODES[status],
            "project": made.get("project"), "project_path": made.get("project_path"),
            "step_file": made.get("step_file"), "message": message}


def _new_build(rest: list[str]) -> dict:
    """The body of `fea new <name> --step PATH --json` (rest = the words after `new`)."""
    import io

    words = [a for a in rest if a != "--json"]
    if not any(a == "--step" or a.startswith("--step=") for a in words):
        return _new_body("usage_error", "--json is the answer form of `fea new <n> --step PATH`: "
                                        "give --step PATH. Nothing was created.")
    made: dict = {}
    said = io.StringIO()
    try:
        with contextlib.redirect_stdout(said):
            code = _new_with_step_args(words, made=made)
    except (Exception, SystemExit) as exc:  # noqa: BLE001 - one body on every ending
        text = " ".join((said.getvalue() + " " + str(exc)).split())
        return _new_body("error", f"{type(exc).__name__}: {text}", made)
    message = " ".join(said.getvalue().split())
    words_of = {number: word for word, number in NEW_EXIT_CODES.items()}
    if code not in words_of:
        return _new_body("error", f"fea new ended with the exit code {code}, which the JSON form "
                                  f"has no status word for: {message}", made)
    if code == 0 and made.get("project_path") and made.get("step_file"):
        # A created project: what was done, without the terminal's "Next: put ONE STEP file ..."
        # (already done) and without its menu line. The terminal text itself is unchanged.
        message = (f"Created the project folder {made['project_path']}. "
                   f"Copied the STEP file into it: {made['step_file']}.")
    return _new_body(words_of[code], message, made)


def new_json_command(rest: list[str]) -> int:
    """`fea new <name> --step PATH --json`: ONE JSON object on stdout, on every ending.

        command       "new"
        status        one word per exit code (NEW_EXIT_CODES): "created" 0; "step_missing" 4;
                      "not_a_step_file" 5; "step_is_folder" 6; "name_taken" 7; "usage_error" 9;
                      "bad_name" 10; "copy_failed" 11 (the project WAS made and holds no
                      geometry); "error" 1 (the name was taken between the two checks, a folder
                      name that raises, or a failure nobody foresaw)
        exit_code     the process's exit code, the same number as without --json
        project       the name of the project folder AS CREATED (the normalised, lower-case
                      name, not the word given); null when no project was made
        project_path  that folder's path; null when no project was made
        step_file     the path of the copy inside the project; null unless status is "created"
        message       status "created": what was done (the project folder, the STEP copy), with
                      no instruction; every other status: the text the command prints without
                      --json, on one line
    Nothing else is written to stdout: what the command prints is collected into `message`.
    """
    try:
        body = _new_build(rest)
    except (Exception, SystemExit) as exc:  # noqa: BLE001
        body = _new_body("error", f"{type(exc).__name__}: {exc}")
    _emit_json(body)
    return body["exit_code"]


def new_project(name: str, step_source: Path | None = None, made: dict | None = None) -> int:
    """
    Create an empty project, ready for a STEP file.

    Two directories (geometry and runs; tags live inside each run) and a
    configuration file. Doing it by hand is not hard,
    but it is several commands to remember at exactly the point someone is least
    likely to remember them - starting a new part, having not done it for weeks.

    With step_source (an already checked path, from `fea new --step`) that file
    is copied in and the exit code reports the copy; without it the native
    picker is offered and the result is always 0, as before.

    made: a dict the caller hands in (`fea new ... --json`) gets "project" (the folder name as
    created), "project_path" and, after a copy that worked, "step_file" (the path of the copy).
    """
    slug, problem, message = _new_project_slug(name)
    if problem in ("bad_name", "exists"):
        print(f"\n  {message}\n")
        return 1
    if problem == "bad_dir_name":
        raise PipelineError(message)

    project_dir = PROJECTS_DIR / slug

    for folder in (project_dir / "geometry", run_layout.runs_dir(project_dir)):
        folder.mkdir(parents=True)

    from core import project_files

    (project_dir / project_files.PROJECT_CONFIG_NAME).write_text(
        project_files.project_config_text(slug), encoding="utf-8"
    )
    if made is not None:
        made.update(project=slug, project_path=str(project_dir))

    print()
    print(f"  Created {project_dir}")
    print()
    print("  Next: put ONE STEP file in the geometry folder.")
    # WINDOWS-UNTESTED [W-016]: the hint printed after fea new used the macOS open command, which does not exist on Windows; it now comes from geometry_folder_hint(), which names explorer with backslashes on win32 and open elsewhere: verified headless on Windows Server 2025 and 2022 (T16, run 10: the function returns the explorer form for win32 and for the running OS); the text as printed in a real console is unchecked | RISK: LOW | VERIFY: run fea new on a real Windows desktop and read the printed hint
    print(f"      {geometry_folder_hint(slug)}")
    print()

    step_code = 0
    if step_source is not None:
        outcome = copy_step_into(step_source, project_dir / "geometry")
        _print_step_outcome(outcome, project_dir / "geometry")
        step_code = outcome.code
        if made is not None and step_code == 0:
            made["step_file"] = str(project_dir / "geometry" / step_source.name)
    else:
        pick_and_copy_step_file(project_dir / "geometry")

    print("  Then, from the menu: View geometry, and check the bounding box")
    print("  printed in the terminal matches your part's real size in mm.")
    print()
    return step_code


USAGE = """
fea - FEA pipeline

  fea                          interactive menu, nothing to memorise
  fea list                     show projects and runs
  fea new <n> [--step PATH] [--json]
                               create an empty project, ready for a STEP file;
                               with --step PATH copy that STEP file in, no window
                               (works under FEA_NO_GUI); nothing is created on a
                               refusal. Exit 0 = ok, 1 = no name / name unusable
                               (without --step), 2 = no picker possible (without
                               --step), 4 = path missing, 5 = not .step/.stp,
                               6 = path is a folder, 7 = project name exists,
                               8 = project already has a STEP file, 9 = bad
                               --step usage, 10 = project name unusable,
                               11 = copy failed (project made, geometry empty).
                               --json (with --step): ONE JSON object on stdout, with
                               the name of the folder as created under "project"
  fea run <project> [run]      solve and validate (the run must already have a
                               built mesh - use "fea mesh" below or the interactive
                               menu's own "Mesh (Create/Edit)" entry to build one)
  fea start-run <project> <run> [--accept-resource-risk REASON] [--json]
                               start that run as a BACKGROUND job and return at once;
                               the job goes on when the terminal ends. One background
                               job per workspace. Exit 0 = started, 1 = locked / busy /
                               unknown project or run / error, 2 = usage
  fea run-status <project> <run> [--job ID] [--json]
                               the state of that job; starts and writes nothing.
                               Exit 4 = still running (read no result yet); when it
                               has ended the run's own code: 0 = ok, 2 = untrusted,
                               3 = resource stop, 1 = error / lost / stopped / no job
  fea stop-run <project> <run> [--job ID] [--json]
                               end that job and every process of it. Exit 0 = stopped,
                               1 = not running / no job / other job / error, 2 = usage
  fea start-study <project> <run> [--sizes a,b[,c] [--force] | --auto [--ratio R] [--max-steps N]] [--watch KIND:TAG,...] [--allow disp=PCT,stress=PCT] [--json]
                               start the mesh convergence study of that run (fea converge
                               with the same words, each value joined to its option) as
                               its BACKGROUND job and return at once; the words are
                               judged by the study, so a refusal arrives in run-status.
                               run-status then gives the study's own code when it has
                               ended (0 = every size recorded, 2 = a size failed, 3 =
                               resource stop, 1 = refused / error / lost / stopped);
                               stop-run ends it. Exit codes of start-study: as start-run
  fea start-check <project> <run> [--threads N] [--trials N] [--json]
                               start the solver determinism check of that run (fea check)
                               as its BACKGROUND job and return at once; the run must have
                               been solved. NO resource check is made: its solves have no
                               memory or time limit. run-status then gives 0 = reproduced
                               or one solve (nothing compared), 2 = not reproducible, 1 =
                               error / lost / stopped; stop-run ends it. Exit codes of
                               start-check: as start-run
  fea view <project> [run]     view geometry, mesh or results
                               (fea view <project> <run> --tags shows that run's tags)
  fea view <project> <run> --report --json [--fields F] [--increment N] [--scale S] [--no-undeformed]
                               write the HTML report of a solved run and print ONE JSON
                               object on stdout (status ok 0; no_results, solve_failed,
                               unknown_project, unknown_run, not_static, load_history,
                               error 1; usage_error 2);
                               no web browser is opened; --json stands only with --report
  fea view-picture <project> <run> --field F --json [--increment N] [--scale S] [--no-undeformed]
                               write ONE picture of ONE result field of a solved run
                               without a window, inside the run folder at
                               results/pictures/F.png (F_incN.png with --increment N),
                               and print ONE JSON object on stdout (status ok 0;
                               no_results, solve_failed, unknown_field, no_picture_route,
                               locked, unknown_project, unknown_run, not_static,
                               load_history, error 1; usage_error 2). It takes no file
                               word; for a person:
                               fea view <project> <run> --results --field F --screenshot FILE
  fea tag <project> --run R    click faces and edges in Gmsh to tag run R (a terminal)
  fea tag <project> --list     list the faces and edges (the coordinate table route);
                               record with: fea tag <project> --run R --tag NAME=<n>
  fea untag <project> [NAME] --run R [--json]
                               remove a tag of run R, or list them if no name given; a removal
                               is refused while another process writes into the run (locked).
                               --json: one JSON object (status removed, listed, has_results,
                               unknown_tag, locked, refused, unknown_project, usage_error;
                               the project by its exact name)
  fea setup <project> [run]    build a run configuration by answering questions
  fea setup <project> <run> --config FILE.json [--no-physical-defaults] [--json]
                               no questions: write the run from a JSON file (the one
                               word - reads the JSON text from standard input); every
                               missing field is listed at once; the material, the
                               constraints and the loads are never defaulted;
                               its "tags" setting gives the run's tags ("replicate" or new
                               ones as entity numbers), so a first run needs no window.
                               --no-physical-defaults refuses a file that leaves out a
                               physical value the command would fill in (gravity g,
                               9810.0 mm/s^2). --json: ONE JSON object on stdout
                               (status written 0, refused 1, error 1, usage_error 2,
                               resource_stop 3; every problem under "problems")
  fea mesh <project> <run> [--hex] [--target-nodes N] [--size S]
                               headless mesh of a run (sizing procedure, tet by
                               default); prints one line; exit 3 = resource stop
  fea hex-check <project | STEP file> [--json]
                               can this part get a hex mesh, along which directions,
                               and if not why: each direction block, swept or not
                               hexable with its reason, the direction today's
                               `fea mesh --hex` takes, the part's verdict, and
                               whether a tet mesh stays available. Read-only: no
                               mesh, no file written. Exit 0 = report made
                               (whatever the verdicts), 1 = input refused, 2 = usage
  fea converge <project> [run] [--sizes 5,4,3,2.5 | --auto [--ratio R] [--max-steps N]] [--watch KIND:TAG,...] [--allow disp=PCT,stress=PCT] [--json]
                               solve at custom mesh sizes; --watch adds a table and one
                               verdict for each quantity named at a tag (kinds disp,
                               ux, uy, uz, mises, reaction; each item takes an optional
                               @PCT, its allowable change in percent); --watch without
                               --sizes adds them to the finished study from its stored
                               results (nothing is meshed or solved); --auto (a run
                               with no study) refines by the ratio R (at least 1.3,
                               default 1.5) until the displacement and the watched
                               quantities settle, for at most N steps (2 to 10,
                               default 5), or until a node ceiling or the memory
                               budget stops it
  fea check <project> [run]    solver determinism self-test
  fea summary <project> [run]  print the run's run_summary.txt (what the menu's Run
                               Summary shows); exit 0 = shown, 1 = none / unknown
                               run / run not named, 2 = usage
  fea status <project> --json  one project as ONE JSON object: each run with its marks
                               (as fea list) and its mesh state. --json is required
                               (no other form). Writes nothing itself; it can execute
                               the run_config.py of a run whose mesh is checked, and
                               project_config.py.
                               exit 0 = ok, 1 = unknown project / error, 2 = usage
  fea materials --json         the material library as JSON: every material file as the
                               loader returned it, under the file's own key names
                               (youngs_modulus in MPa, poissons_ratio, density in t/mm3
                               where the file has one). --json is required (no form
                               without it); no project word is taken. If the loader refuses
                               a library file, or no material file is listed, no list
                               is given (exit 1). Writes nothing itself.
                               exit 0 = ok, 1 = library error / error, 2 = usage
  fea open-report <project> [run]
                               open the run's saved HTML report in the browser without
                               regenerating it; exit 0 = opened, 1 = none / unknown run /
                               browser did not open (path printed), 2 = usage
  fea copy-run <project> <source_run> <new_name> [--keep-mesh | --new-mesh]
               [--force TAG=VALUE] [--axis TAG=x|y|z] [--material NAME]
               [--nlgeom on|off] [--validation-force VALUE]
               [--centrifugal-speed S] [--centrifugal-unit rpm|rad/s|Hz]
               [--centrifugal-point X,Y,Z] [--centrifugal-direction A,B,C] [--json]
                               copy a run under a new name with the menu's edits as options;
                               the mesh is kept when the source has one (--new-mesh: none, build
                               it via Mesh); a refused edit writes nothing. exit 0 = created,
                               1 = refused / not found, 2 = usage. --json: one JSON object
                               (status created, refused, error, unknown_project, usage_error;
                               the project by its exact name). The --centrifugal-... words change
                               the speed, unit, axis point and axis direction of the run's
                               centrifugal load (refused on a run without one)
  fea edit-run <project> <run> [--force TAG=VALUE] [--axis TAG=x|y|z] [--material NAME]
               [--nlgeom on|off] [--validation-force VALUE]
               [--centrifugal-speed S] [--centrifugal-unit rpm|rad/s|Hz]
               [--centrifugal-point X,Y,Z] [--centrifugal-direction A,B,C]
               [--allow-stale-results] [--json]
                               edit a run's values IN PLACE (the menu's Edit run values, same
                               option grammar as copy-run); VALIDATION is not synced; a run with
                               results/ needs --allow-stale-results (results then belong to the
                               OLD values), a run with convergence children is refused; atomic
                               write, a no-op writes nothing; exit 0 = edited / no change,
                               1 = refused / not found, 2 = usage. --json: one JSON object
                               (status edited, unchanged, has_results, locked, refused, error,
                               unknown_project, usage_error; the project by its exact name)
  fea rename-run <project> <run> <new_name> [--json]
                               rename one run (the run screen's Rename run): moves the run
                               folder, renames the solver/log/report files inside it (and in
                               its convergence-study children) that carry the run name, and
                               updates the study manifest. No prompt. Solver output text and
                               old written reports keep the old name. A study child is refused
                               (rename its base run). Exit 0 = renamed, 1 = refused or locked
                               (nothing changed) or failed (it broke off; the text says whether
                               the changes were taken back), 2 = usage. --json: one JSON object
                               (status renamed, locked, refused, failed, unknown_project,
                               usage_error)
  fea rename-project <project> <new_name> [--json]
                               rename a whole project (the project screen's Rename project):
                               the project folder, the solver files of every run (job name
                               starts with the project name) and PROJECT_NAME in
                               project_config.py. No prompt. Written reports and solver output
                               text keep the old name. exit 0 = renamed, 1 = refused or locked
                               (nothing changed) or failed (it broke off; the text says whether
                               the changes were taken back), 2 = usage. --json: one JSON object
                               (the same status words as rename-run)
  fea delete-run <project> <run> [--yes]
                               DELETE one run folder (the menu's Delete a run). Without --yes
                               it is a dry run: prints the path, file count and size, deletes
                               nothing; with --yes it deletes. A run with convergence children
                               is refused (use the menu's Delete study first), so is a runs/
                               folder that is a symbolic link. exit 0 = deleted / dry run of a
                               deletable run, 1 = refused / not found / failed, 2 = usage
  fea delete-study <project> <run> [--yes]
                               DELETE the convergence study of a run (the menu's Delete study).
                               A study has no name of its own: it is addressed by its BASE RUN,
                               and the base run itself is NOT deleted. Without --yes it is a dry
                               run: prints the folder, file count and size, deletes nothing; with
                               --yes it deletes the whole studies/convergence folder (manifest,
                               plots and every size folder, also a failed size kept on disk).
                               Refused: no manifest (as the menu), a manifest that names anything
                               but <run>/<size>mm inside the study, a link as the run, studies/ or
                               studies/convergence, a runs/ folder that is a link. exit 0 =
                               deleted / dry run, 1 = refused / not found / failed, 2 = usage
  fea delete-project <project> [--yes] [--confirm-name NAME]
                               DELETE a WHOLE project folder (the menu's Delete this project;
                               geometry, tags and every run, no undo). Dry run by default: prints
                               the path, file / link / folder counts, size, the runs and the
                               convergence-study size runs inside, deletes nothing. Deleting needs
                               --yes AND --confirm-name equal to the exact full project name
                               (the menu's typed-name bar). The name must match the folder
                               exactly (no prefix or substring), be one plain name that is a
                               direct child of projects/; a link as projects/ or as the project
                               folder, and a folder without project_config.py, are refused. A run
                               in progress cannot be detected (accepted limit). No --json yet
                               (INCOMPLETE). exit 0 = deleted / dry run, 1 = refused / not found /
                               failed, 2 = usage
  fea reaction <project> <run> <TAG> [--about x,y,z] [--json]
                               force and moment of a tag's reaction in a SOLVED run
                               (a tag that holds DOFs; RF = the force the support exerts on
                               the body; the moment is about the tag's bounding-box centre
                               unless --about is given; exit 0 = ok, 1 = refused, 2 = usage)
  fea presolve-check <project> <run> [--json]
                               the pre-solve checks (O3.1) of one run, every failed check with
                               its id; solves nothing, writes nothing; a pass says only that
                               mesh, tags, element types and solver were NOT checked (this is
                               not `fea check`). exit 0 = checks passed, 1 = checks failed,
                               2 = usage, 3 = config could not be loaded or the project is
                               unknown / ambiguous / left out, 4 = internal error
  fea mcp [--print-config]     start the MCP server of this pipeline on standard input
                               and output, from any folder (for an AI client program:
                               standard output carries protocol lines only; it ends
                               when its input is closed). --print-config starts no
                               server: it prints ONE JSON document, the block a client
                               program needs to start the server (command, args, env).
                               exit 0 = served to the end / block printed, 1 = the
                               block cannot be given, 2 = usage (nothing on stdout)

Anything after the project and run is passed straight through, so the
underlying options still work:

  fea run beam run_01 --verbose
  fea view le10 run_01 --results --field U
  fea view le10 run_01 --tags
"""


def _new_with_step_args(rest: list[str], made: dict | None = None) -> int:
    """Parse `fea new <name> --step PATH`; the picker guard does not apply."""
    usage = "Usage: fea new <n> --step PATH   (one name, one path after --step)"
    name = None
    step = None
    i = 0
    while i < len(rest):
        arg = rest[i]
        if arg == "--step":
            if step is not None or i + 1 >= len(rest):
                print(f"\n  {usage}\n")
                return STEP_EXIT_USAGE
            step = rest[i + 1]
            i += 2
            continue
        if arg.startswith("--step="):
            step = None if step is not None else arg[len("--step="):]
            if not step:
                print(f"\n  {usage}\n")
                return STEP_EXIT_USAGE
        elif arg.startswith("--") or name is not None:
            print(f"\n  Unexpected argument '{arg}'.  {usage}\n")
            return STEP_EXIT_USAGE
        else:
            name = arg
        i += 1
    if name is None:
        print(f"\n  What should the project be called?  {usage}\n")
        return STEP_EXIT_USAGE
    return new_project_with_step(name, step, made=made)


MCP_USAGE = "Usage: fea mcp [--print-config]"


class McpConfigError(RuntimeError):
    """The block for a client program cannot be given as a true one."""


def mcp_client_config(notes: list | None = None) -> dict:
    """The block an MCP client program needs to start THIS pipeline's server: the ONE function that
    builds it (`fea mcp --print-config` prints it; a menu entry prints the same object).

        {"mcpServers": {"fea": {"command": <absolute path of the `fea` launcher of this pipeline>,
                                "args": ["mcp"],
                                "env": {"FEA_WORKSPACE": <the absolute workspace in use>,
                                        "CCX_PATH": <its value, ONLY when the variable is set>}}}}

    Every value is read at the time of the call; nothing is guessed: a launcher file that is absent
    raises McpConfigError (a path that does not exist is never printed). FEA_NO_GUI is not in `env`:
    the server sets it for every command it starts. A CCX_PATH that is no absolute path is given as
    it is set, and a sentence that says so is appended to `notes` when a list is handed in. The shape
    (mcpServers / command / args / env) is the usual one of a stdio entry; it was NOT tested with a
    client program here."""
    # WINDOWS-UNTESTED [W-081]: on win32 the launcher is taken to be fea.bat beside cli.py, and a client
    # program is assumed to start a .bat file given as `command` with the standard streams handed on to
    # the Python child (fea.bat runs it as a child, it does not replace itself) | RISK: MEDIUM |
    # VERIFY: on Windows, `fea mcp --print-config` prints the path of fea.bat with escaped backslashes,
    # and a process started from that command, args and env answers initialize with `{` as first byte
    launcher = PROJECT_ROOT / ("fea.bat" if sys.platform == "win32" else "fea")
    if not launcher.is_file():
        raise McpConfigError(f"the launcher of this pipeline is absent: {launcher} is no file, so no "
                             f"command that starts the server can be given")
    env = {workspace.ENV_VAR: str(workspace.workspace_dir())}
    solver = os.environ.get("CCX_PATH", "")
    if solver.strip():
        env["CCX_PATH"] = solver
        if notes is not None and not os.path.isabs(solver):
            notes.append(f"CCX_PATH is set to '{solver}', which is no absolute path: it is printed as it "
                         f"is set, and a client program started elsewhere may not find the solver with it")
    return {"mcpServers": {"fea": {"command": str(launcher), "args": ["mcp"], "env": env}}}


def mcp_command(rest: list[str]) -> int:
    """`fea mcp [--print-config]`.

    No word after `mcp`: the MCP server of this pipeline on standard input and output, the same
    server as `python -m mcp_server` from the pipeline folder, by calling that module's own main
    (ONE start order: the standard-output guard FIRST, only then the server and its SDK). This
    function and cli.main write NOTHING on standard output before that call (no banner, no usage
    text): standard output belongs to the protocol. Returns 0 when the client closes the input.

    `--print-config` alone: no server, no guard; ONE strict JSON document on standard output (the
    object of mcp_client_config), one line on standard error that says what it is for; returns 0, or
    1 with one line on standard error and nothing on standard output when the block cannot be given.

    Anything else after `mcp` (an unknown option, a further word, the option twice, --help): a usage
    error, decided BEFORE the guard: the words named on standard error, NOTHING on standard output,
    returns 2, no server.

    A relative FEA_WORKSPACE never reaches this function: cli.py ends at its import (exit code 1,
    the text of core.workspace on standard error, nothing on standard output)."""
    option = "--print-config"     # the one option word of `fea mcp`, parsed here by hand
    if rest == [option]:
        notes: list = []
        try:
            block = mcp_client_config(notes)
        except (McpConfigError, workspace.WorkspaceError) as exc:
            print(f"fea mcp {option}: {exc}", file=sys.stderr)
            return 1
        line = ("fea mcp: the JSON block on standard output is what an MCP client program needs to start "
                "this pipeline's server (put it into the client's configuration); not tested with a "
                "client program here.")
        for note in notes:
            line += f" NOTE: {note}."
        print(line, file=sys.stderr)
        print(json.dumps(block, indent=2))
        return 0
    if rest:
        print(f"fea mcp: cannot be used with {' '.join(repr(word) for word in rest)}: the only "
              f"option is {option}, alone. {MCP_USAGE}", file=sys.stderr)
        return 2
    from mcp_server.__main__ import main as serve_mcp     # imports the guard only, not the SDK
    return serve_mcp()


def main(argv: list[str]) -> int:
    if not argv:
        return interactive()

    command = argv[0].lower()
    rest = argv[1:]
    json_summary = False
    json_run = False

    if command in ("-h", "--help", "help"):
        print(USAGE)
        return 0

    if command == "new":
        if not rest:
            print("What should the project be called?  fea new <n>")
            return 1
        if rest.count("--json"):
            # `fea new <n> --step PATH --json`: ONE JSON object on every path (GM.3.2.a).
            return new_json_command(rest)
        if any(a == "--step" or a.startswith("--step=") for a in rest):
            return _new_with_step_args(rest)
        refusal = step_picker_refusal()
        if refusal is not None:
            # Refused before anything is created: `fea new` ends by opening
            # the native picker, so a run that cannot answer it makes no project.
            print(f"\n  {refusal}\n")
            return 2
        return new_project(rest[0])

    if command == "list":
        if "--json" in rest:
            body, code = list_json()
            _emit_json(body)
            return code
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
                marks = run_marks(project, run)
                # G5.1.2.d3: a static run's line as before; any other type word, or an unreadable
                # type, is named after the marks (run_type_suffix).
                print(f"      {run:<16} {', '.join(marks) or 'not run'}"
                      + run_type_suffix(run_type_keys(project, run)))
        print()
        return 0

    if command == "status":
        # `fea status <project> --json` (the one form):
        # it is answered here, above the lines that print "Which project?" and above
        # resolve_project's SystemExit text (schema and limits: status_json).
        body, code = status_json(rest)
        _emit_json(body)
        return code

    if command == "materials":
        # `fea materials --json` (it takes no project word): it is answered here,
        # above the lines that print "Which project?", so a second word never reaches
        # resolve_project (schema and limits: materials_json).
        body, code = materials_json(rest)
        _emit_json(body)
        return code

    if command in ("start-run", "run-status", "stop-run", "start-study", "start-check"):
        # `fea start-run | run-status | stop-run <project> <run>` (GM.4.2.b): a run as a background
        # job; `fea start-study` (GM.20.2.b2): its convergence study as that job; `fea start-check`
        # (GM.20.2.c4): its determinism check. Answered here,
        # above the lines that print "Which project?": with --json ONE JSON object on every path.
        return job_command(command, rest)

    if command == "view-picture":
        # `fea view-picture <project> <run> --field F --json` (GM.20.2.c1): ONE picture of ONE field
        # without a window. It has the machine form only; view.py decides everything else.
        if "--json" not in rest:
            print("Usage:  fea view-picture <project> <run> --field F --json  (the machine form only). "
                  "For a person:  fea view <project> <run> --results --field F --screenshot FILE",
                  file=sys.stderr)
            return 2
        return view_json_command([a for a in rest if a != "--json"] + [picture_json.OPTION])

    if command == "mcp":
        # `fea mcp [--print-config]` (GM.6.2.b): the MCP server on standard input and output.
        # Answered here, above every line that prints: nothing may reach standard output
        # before the server's own guard is installed (mcp_command).
        return mcp_command(rest)

    if command == "hex-check":
        # `fea hex-check <project | STEP file> [--json]` (G6.3.2.a): read-only. Answered here, above
        # the tuple: the word may be a STEP file. A word that ends in .step/.stp or names an
        # existing file, seen from the current folder, is handed on as its full path. Any other
        # word is a project word, resolved by resolve_project as every command resolves it (the
        # projects folder of the workspace, never a folder of PROJECT_ROOT, where the child
        # starts); the child gets the project's folder. A word that resolves to no project is
        # refused here in ONE line (with --json also one body: tools.hex_check.refusal); every
        # other refusal is the child's, one line too. No banner is printed.
        from tools import hex_check
        words = list(rest)
        at = next((i for i, word in enumerate(words) if not word.startswith("-")), None)
        if at is not None:
            word = words[at]
            if word.lower().endswith(hex_check.STEP_SUFFIXES) or Path(word).expanduser().is_file():
                words[at] = str(Path(word).expanduser().resolve())
            else:
                try:
                    words[at] = project_path(resolve_project(word))
                except SystemExit as exc:
                    code, data = hex_check.refusal(rest, str(exc.code))
                    if data:
                        _write_stdout(data)
                    return code
        # WINDOWS-UNTESTED [W-087]: a relative STEP path is made absolute here, and a project word becomes its folder in the projects folder, before the child starts in PROJECT_ROOT; the child's stdout (one JSON object with --json) reaches the caller unchanged | RISK: LOW | VERIFY: a Windows run of `fea hex-check <relative path>.step --json` from another folder gives status ok and the same directions as on macOS, and `fea hex-check tools --json` in a workspace with no such project gives status error
        return subprocess.run([sys.executable, "-m", "tools.hex_check", *words],
                              cwd=str(PROJECT_ROOT)).returncode

    if command not in ("run", "view", "tag", "untag", "setup",
                       "converge", "check", "mesh", "reaction",
                       "presolve-check", "summary", "open-report", "copy-run", "edit-run",
                       "delete-run", "delete-study", "delete-project", "rename-run",
                       "rename-project"):
        print(f"Unknown command '{command}'.")
        print(USAGE)
        return 1

    if command == "rename-run":
        # With the exact word --json (anywhere): ONE JSON object on every path (GM.20.2.a).
        return rename_run_command([a for a in rest if a != "--json"], as_json="--json" in rest)

    if command == "rename-project":
        return rename_project_command([a for a in rest if a != "--json"], as_json="--json" in rest)

    if command == "copy-run" and "--json" in rest:
        # `fea copy-run <project> <source_run> <new_name> ... --json` (GM.20.2.a): ONE JSON object
        # on every path; answered here, above the lines that print "Which project?" and above
        # resolve_project's SystemExit text. The project word is taken exactly.
        return copy_run_json([a for a in rest if a != "--json"])

    if command == "edit-run" and "--json" in rest:
        # `fea edit-run <project> <run> ... --json` (GM.20.2.b1): ONE JSON object on every path;
        # answered here, above the lines that print "Which project?". The project word is taken exactly.
        return edit_run_json([a for a in rest if a != "--json"])

    if command == "untag" and "--json" in rest:
        # `fea untag <project> [NAME] --run R --json` (GM.20.2.b1): ONE JSON object on every path;
        # answered here, above the lines that print "Which project?". The project word is taken
        # exactly. The run option is split off here, as for the form without --json below.
        words = [a for a in rest if a != "--json"]
        untag_run, value_missing = None, False
        if "--run" in words:
            at = words.index("--run")
            if at + 1 >= len(words):
                value_missing = True
            else:
                untag_run = words[at + 1]
            words = words[:at] + words[at + 2:]
        return untag_json(words, untag_run, value_missing)

    if command == "delete-run":
        return delete_run_command(rest)

    if command == "delete-study":
        return delete_study_command(rest)

    if command == "delete-project":
        return delete_project_command(rest)

    if command == "presolve-check":
        # Only this command reports a project that cannot be resolved (unknown, ambiguous, left out) as
        # its own CONFIG_LOAD_ERROR (exit 3, JSON when --json is given), so the tool prints the result.
        # Every other command goes through the lines below unchanged.
        typed = rest[0] if rest and not rest[0].startswith("-") else ""
        reason = None
        if not typed:
            reason = "no project was given"
        else:
            try:
                resolve_project(typed)
            except SystemExit as exc:
                reason = str(exc.code)
        if reason is not None:
            typed_run = rest[1] if len(rest) > 1 and not rest[1].startswith("-") else ""
            return execute_module("tools.presolve_check",
                                  [Path(typed).name, typed_run, "--project-error", reason,
                                   *(["--json"] if "--json" in rest else [])])

    if command in ("summary", "check", "run") and "--json" in rest:
        # --json promises ONE JSON object on every path, so an unknown / ambiguous / missing project
        # is reported here as JSON (resolve_project's SystemExit text would leave stdout empty).
        # For summary the word --json may stand anywhere (it takes no other option).
        # For run it may stand anywhere too (GM.1.2.b): it is taken out here, before the run name is
        # split off, and handed to run.py again where the child is started.
        if command == "summary":
            rest = [a for a in rest if a != "--json"]
            json_summary = True
        if command == "run":
            rest = [a for a in rest if a != "--json"]
            json_run = True
        typed = rest[0] if rest and not rest[0].startswith("-") else ""
        reason = "no project was given. Try:  fea list" if not typed else None
        if typed:
            try:
                resolve_project(typed)
            except SystemExit as exc:
                reason = str(exc.code)
        if reason is not None:
            return _json_refusal(command, "unknown_project", 1, reason)

    if command == "tag" and "--json" in rest:
        # `fea tag <project> --list [--list-edges] --json` (GM.1.2.d): ONE JSON object on every path,
        # so the refusals cli.py makes itself are JSON too, and without a list flag the Gmsh click
        # tool is never started. The word --json may stand anywhere after `tag`.
        return tag_json_command([a for a in rest if a != "--json"])

    if command == "mesh" and "--json" in rest:
        # `fea mesh <project> [run] ... --json` (GM.1.2.e): ONE JSON object on every path, so the
        # refusals cli.py makes itself (project, "Which run?") are JSON too. The word --json may stand
        # anywhere after `mesh`: it is taken out before the run name is split off and handed to
        # tools.mesh_cli again where the child is started.
        return mesh_json_command([a for a in rest if a != "--json"])

    if command == "setup" and "--json" in rest:
        # `fea setup <project> <run> --config FILE|- --json` (GM.3.2.a): ONE JSON object on every
        # path, so the refusals cli.py makes itself are JSON too and no banner is printed.
        return setup_json_command([a for a in rest if a != "--json"])

    if command == "view" and "--json" in rest:
        # `fea view <project> <run> --report ... --json` (GM.3.2.b): ONE JSON object on every path,
        # so the refusal cli.py makes itself (the project) is JSON too; no banner, no browser.
        if picture_json.OPTION in rest:
            # One door per picture (GM.20.2.c1): the picture without a window is `fea view-picture`.
            body = picture_json.build_body(
                picture_json.USAGE_ERROR,
                "fea view does not take --picture: use  fea view-picture <project> <run> --field F "
                "--json  (ONE picture of one field, without a window). Nothing was written.")
            _write_stdout(picture_json.dumps(body).encode("ascii"))
            return body["exit_code"]
        return view_json_command([a for a in rest if a != "--json"])

    if command == "converge" and "--json" in rest:
        # `fea converge <project> [run] --sizes a,b --json` (GM.20.2.b): ONE JSON object on every
        # path, so it is answered here, above the lines that print "Which project?": the refusals
        # cli.py makes itself are JSON too and no banner is printed.
        return converge_json_command([a for a in rest if a != "--json"])

    if not rest:
        print(f"Which project? Try:  fea list\n{USAGE}")
        return 1

    project = resolve_project(rest[0])
    remainder = rest[1:]

    if command == "untag":
        untag_run = None
        if "--run" in remainder:
            at = remainder.index("--run")
            if at + 1 >= len(remainder):
                print("\n  --run needs a run name.\n")
                return 1
            untag_run = remainder[at + 1]
            remainder = remainder[:at] + remainder[at + 2:]
        return untag(project, remainder, run=untag_run)

    if command == "setup":
        return execute_module("tagging.setup_run", [project_path(project), *remainder])

    if command == "copy-run":
        return copy_run_command(project, remainder)

    if command == "edit-run":
        return edit_run_command(project, remainder)

    if command == "tag":
        # The coordinate route (--list, --tag, ...) goes to the table tool; anything else
        # (--run NAME) clicks in Gmsh. Editing tags needs the run named with --run.
        if any(argument in ("--list", "--list-edges", "--tag", "--tag-edge")
               for argument in remainder):
            return execute_module("tagging.pick", [project_path(project), *remainder])
        return execute_module("tagging.interactive", [project_path(project), *remainder])

    # Separate a run name from pass-through options.
    run = None
    if remainder and not remainder[0].startswith("-"):
        run = remainder[0]
        remainder = remainder[1:]

    if command == "summary":
        if json_summary:
            return summary_json(project, run, remainder)
        return summary_command(project, run, remainder)

    if command == "open-report":
        return open_report_command(project, run, remainder)

    if command == "run":
        if run is None:
            runs = list_runs(project)
            if len(runs) != 1:
                if json_run:
                    return _json_refusal("run", "ambiguous_run", 1,
                                         f"Which run? {project} has: {', '.join(runs) or 'none'}",
                                         project=project)
                print(f"Which run? {project} has: {', '.join(runs) or 'none'}")
                return 1
            run = runs[0]
        return execute("run.py", [project_path(project), run, *remainder,
                                  *(["--json"] if json_run else [])])

    if command == "view":
        arguments = [project_path(project)]
        if run:
            arguments.append(run)
        if not remainder:
            remainder = ["--results"] if run else ["--geometry"]
        return execute("view.py", [*arguments, *remainder])

    if command == "mesh":
        if run is None:
            runs = list_runs(project)
            if len(runs) != 1:
                print(f"Which run? {project} has: {', '.join(runs) or 'none'}")
                return 1
            run = runs[0]
        return execute_module("tools.mesh_cli", [project_path(project), run, *remainder])

    if command == "converge":
        if run is None:
            runs = list_runs(project)
            if len(runs) != 1:
                print(f"Which run? {project} has: {', '.join(runs) or 'none'}")
                return 1
            run = runs[0]
        return execute_module("tools.convergence",
                              [project_path(project), run, *remainder])

    if command == "reaction":
        # fea reaction <project> <run> <TAG> [--about x,y,z] [--json]: all three are needed,
        # nothing is guessed (a run or tag left out is a usage error, exit 2).
        if run is None or not remainder or remainder[0].startswith("-"):
            print("Usage:  fea reaction <project> <run> <TAG> [--about x,y,z] [--json]")
            return 2
        return execute_module("tools.reaction_probe",
                              [project_path(project), run, *remainder])

    if command == "presolve-check":
        # fea presolve-check <project> <run> [--json]: the run is needed, nothing is guessed
        # (a run left out or any other option is a usage error, exit 2).
        if run is None or any(word != "--json" for word in remainder):
            print("Usage:  fea presolve-check <project> <run> [--json]")
            return 2
        return execute_module("tools.presolve_check", [project_path(project), run, *remainder])

    if command == "check":
        if run is None:
            runs = [r for r in list_runs(project) if has_results(project, r)]
            if len(runs) != 1:
                if "--json" in remainder:
                    return _json_refusal(
                        "check", "ambiguous_run" if runs else "no_solved_run", 1,
                        f"Which run? Solved runs: {', '.join(runs) or 'none'}",
                        project=project, runs=runs, solves_run=0, trial_folders_left=[])
                print(f"Which run? Solved runs: {', '.join(runs) or 'none'}")
                return 1
            run = runs[0]
        return execute_module("tools.check_solver_determinism",
                              [project_path(project), run, *remainder])

    return 1


if __name__ == "__main__":
    try:
        try:
            sys.exit(main(sys.argv[1:]))
        except SystemExit:
            raise
        except KeyboardInterrupt:
            print()
            sys.exit(130)
        except (prompts.GoBack, prompts.ChainCancelled):
            # A direct command (fea new ...) cancelled with /b or /q.
            print("\n  Cancelled.\n")
            sys.exit(0)
        except BrokenPipeError:
            # Output was piped into something that closed early, such as `head`.
            sys.exit(0)
    finally:
        # The leading process of a background job: the job's lock, when no child adopted it.
        release_job_lock(sys.argv[1:])
