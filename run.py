"""
Pipeline entry point.

Runs one analysis, end to end:

    (mesh already built via the Mesh (Create/Edit) menu) -> CalculiX input
    -> solve -> parse -> validate

A run's mesh is no longer built implicitly here - it must already exist,
built through cli.py's "Mesh (Create/Edit)" menu (meshing.mesh_run_state
tracks this per run). Solving without one raises PipelineError rather than
meshing on the fly.

Exit codes
----------
    0  completed; every check passed
    1  refusal or error (PIPELINE ERROR / UNEXPECTED ERROR); no result written
    2  completed and results written, but the result is NOT trusted (a failed
       or inconclusive validation, an invalid plastic result, or a failed
       equilibrium, yield or symmetry check)
    3  RESOURCE STOP: the resource policy (core/resource_policy.py) refused to
       solve (node ceiling, memory budget) or terminated the solver (time
       limit); the run is incomplete

Usage
-----
    python run.py projects/beam_cantilever run_01
    python run.py projects/beam_cantilever run_01 --verbose
    python run.py projects/beam_cantilever run_01 --json     (ONE JSON object on stdout, all human
                                                              text on stderr; schema: the docstring
                                                              of core.run_json.build_body)
"""

import argparse
import datetime
import json
import logging
import os
import subprocess
import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core import pipeline_config as cfg, run_json, run_layout, run_lock  # noqa: E402
from core.config_loader import load_config_module  # noqa: E402,F401  (the one loader)
from core.logging_setup import PipelineError, get_logger, setup_logging  # noqa: E402
from core import resource_policy  # noqa: E402
from core.resource_policy import EXIT_CODE_RESOURCE_STOP, ResourceStop  # noqa: E402
from core.materials import material_loader  # noqa: E402
from solving import centrifugal_options, displacement_options, history_options, presolve_checks  # noqa: E402
from solving import local_axes_options  # noqa: E402
from solving.gravity_options import GRAVITY_VALIDATION_CASES  # noqa: E402

log = get_logger("run")

# The resource stop record (reason and numbers) is written next to run_summary.txt so the menu can ask
# its question; its path comes from run_layout.resource_stop_file (the reader in cli.py uses the same one).


# --------------------------------------------------------------------------- #
# Configuration loading
# --------------------------------------------------------------------------- #

def mesh_stop_remedy(project: str, run_name: str, mesh_stop: dict) -> tuple[str, str, str]:
    """(measured, limit, option (a)) of a `fea run` mesh_stopped message, taken from the stored
    mesh stop text (the stop_message format: "Measured :", "Limit    :", "(a) ..." lines).

    When any of the three lines cannot be read (older record, a pending sizing_unfinished
    record, another format) the plain text is returned: it names no size (hard rule 13)."""
    from meshing import mesh_run_state

    words = mesh_run_state.STOP_REASON_WORDS.get(mesh_stop["reason"], mesh_stop["reason"])
    found = {}
    for line in mesh_stop["message"].splitlines():
        for key, prefix in (("measured", "  Measured : "), ("limit", "  Limit    : "),
                            ("a", "    (a) ")):
            if line.startswith(prefix) and key not in found:
                found[key] = line[len(prefix):].strip()
    if len(found) == 3:
        return (f"{found['measured']} (stop recorded by the mesh command: {words})",
                found["limit"],
                f"as the mesh command's stop text says: {found['a']} "
                f"(`fea mesh {project} {run_name}`)")
    return (f"stop recorded by the mesh command: {words}",
            "a mesh that passes the sizing checks (thickness, reachable target)",
            f"run `fea mesh {project} {run_name}` again to see the size it needs")


def find_step_file(project_dir: Path) -> Path:
    geometry_dir = project_dir / "geometry"
    step_files = sorted(
        p for p in geometry_dir.glob("*") if p.suffix.lower() in (".step", ".stp")
    )
    if not step_files:
        raise PipelineError(
            f"No STEP file in {geometry_dir}. For the bundled example, generate it "
            f"with:  python -m fixtures.make_test_beam"
        )
    if len(step_files) > 1:
        raise PipelineError(
            f"Multiple STEP files in {geometry_dir}: {[p.name for p in step_files]}. "
            f"A project holds exactly one geometry."
        )
    return step_files[0]


def log_sweep_classification(step_path: Path) -> None:
    """
    Run tools/sweep_classifier.py against the run's geometry and log the
    verdict. Purely informational groundwork for a future hex-meshing path -
    this pipeline has no hex-meshing capability today, and this call never
    changes what gets meshed or blocks the run.

    Run as a subprocess rather than imported and called in-process: the
    classifier manages its own Gmsh session (gmsh.initialize()/gmsh.finalize())
    with no awareness of meshing.gmsh_import's shared-session discipline (see
    that module's docstring - it deliberately never calls gmsh.finalize(),
    because pygccx owns the session for the rest of the run). Calling the
    classifier in-process during a run would tear down that shared session out
    from under later meshing/solving stages. A subprocess sidesteps this
    entirely, at the cost of a second Gmsh startup - acceptable for a one-off
    diagnostic check.
    """
    try:
        result = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "tools" / "sweep_classifier.py"), str(step_path)],
            capture_output=True, text=True, timeout=120,
        )
        if result.returncode != 0:
            # classify_sweepability() raises PipelineError for anything
            # outside its declared scope (multi-solid geometry, a bad STEP
            # file, ...) - the last traceback line carries that message.
            cause = result.stderr.strip().splitlines()[-1] if result.stderr.strip() else "unknown error"
            raise RuntimeError(cause)
        verdict = json.loads(result.stdout)
        status, reason = verdict["status"], verdict["reason"]
    except Exception as exc:
        # Never let a classification failure affect an otherwise-normal run.
        # This is diagnostic-only.
        log.warning("Sweep classification skipped: %s", exc)
        return

    if status == "SWEEPABLE":
        log.info("Sweep classification: SWEEPABLE - %s", reason)
    else:
        log.warning("Sweep classification: %s - %s", status, reason)


def log_sweep_classification_if_hex(mesh_state_record: dict, step_path: Path) -> bool:
    """Call log_sweep_classification only when the run's mesh state records mesher_type == "hex".
    Any other value or a missing key: no call, no log record (the line is diagnostic only).
    Returns whether the classification was started."""
    if mesh_state_record.get("mesher_type") != "hex":
        return False
    log_sweep_classification(step_path)
    return True


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

class _WarningCollector(logging.Handler):
    """Collects the WARNING and ERROR messages of a run for run_summary.txt."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.messages.append(f"{record.levelname}: {record.getMessage()}")
        except Exception:  # noqa: BLE001 - collecting must never break a run
            pass


def run(
    project_dir: Path,
    run_name: str,
    export_vtu: bool = True,
    verbose: bool = False,
    quiet: bool = False,
    report: bool = False,
    accept_resource_risk: tuple = (),
    record: dict | None = None,
) -> int:
    """Run one analysis end to end; run_summary.txt is REMOVED at the start and written at the end.

    The start step has ONE order (G-H.14.2.b1), before anything else of the run: (0) a run of the
    old layout, a run without its manifest and a run whose results folder or report folder is a
    link (_refuse_linked_folders) are refused with NOTHING changed, the earlier summary
    included (read only; no summary is written for them); then the run's lock is taken
    (core/run_lock.py, GM.4.2.a: a run another process writes into is refused with RunLocked,
    nothing changed, no summary written) and held to the end of the call; (1) the run_summary.txt of an earlier run
    is removed (_clear_earlier_summary): a run that is killed, or whose summary write fails, can
    then leave no earlier summary that reads as its own. A removal that fails is a PipelineError
    that names the file, raised before anything of the run was changed (the earlier file and the
    stop record stay as they were); (2) the marker of a run not completed is written
    (_write_not_completed_marker); (3) the stop record is removed; (4) every file the earlier
    solve left under results/ and report/ is removed (_remove_earlier_solve), after the run's own
    earlier solve time was read for the progress line. The marker is removed only in _run_core,
    after the results of a completed solve were saved.
    At the end the summary is written on a pass (exit 0), an untrusted result
    (2), a resource stop (3) or an error (1). The exception, if any, is re-raised
    after the write was tried. accept_resource_risk: the resource stops the user
    knowingly accepted for THIS run only (core.resource_policy.OVERRIDABLE_REASONS);
    never persisted, recorded in the summary. With report=True the HTML report is then written by
    the same code the menu uses (view.py --report) WITHOUT opening a browser; a
    failure there is recorded in the summary and never changes the exit code.

    record: an optional dict the caller hands in to hold the facts of THIS call on return and on a
    raise alike (the --json body is built from it, never from a file read back). It is emptied as
    the FIRST act of the call, before the run is even looked for, so it never carries facts of an
    earlier call (a call refused because the run does not exist leaves it empty). Two marks in it
    are set only by this call:
    "_run_folder" (the run was started: the run exists and its record was created) and
    "_summary_path" (set only AFTER the summary write returned; absent when the write failed or was
    skipped, and absent when the start was refused because the earlier summary could not be removed).
    """
    rec: dict = {} if record is None else record
    rec.clear()                    # first: a caller that reuses one dict never keeps an earlier call's facts

    from postprocessing import run_summary

    project_dir = Path(project_dir).resolve()
    run_layout.require_existing_run(project_dir, run_name)       # before anything is created
    run_dir = run_layout.run_root(project_dir, run_name)
    collector = _WarningCollector()
    rec.update({"project": project_dir.name, "run": run_name, "_collector": collector,
                "_accepted": tuple(accept_resource_risk), "_run_folder": str(run_dir)})
    stop_file = run_layout.resource_stop_file(run_dir)
    # A run started as a BACKGROUND JOB (`fea start-run`, core/run_job.py, GM.4.2.b) finds the token
    # of the run's lock in its environment: the lock is its own already. It makes itself the holder
    # before anything else and removes the lock when this call ends, however it ends. The token is
    # taken out of the environment there, so no child of this process (the solver, the watcher)
    # gets it. Every other run: None, and the ordinary lock below.
    job_hold = run_lock.adopt_job(run_dir)
    try:
        return _run_checked(project_dir, run_name, run_dir, rec, collector, stop_file,
                            export_vtu, verbose, quiet, report)
    finally:
        if job_hold is not None:
            run_lock.release(job_hold)


def _run_checked(project_dir: Path, run_name: str, run_dir: Path, rec: dict, collector, stop_file: Path,
                 export_vtu: bool, verbose: bool, quiet: bool, report: bool) -> int:
    """run() from step (0) of the start on (the docstring of run() is the description)."""
    # The start step has ONE order (G-H.14.2.b1; docstring of _start_run).
    run_layout.require_current_layout(run_dir)              # (0) read only: a run that can never be
    run_layout.require_manifest(run_dir)                    #     started is refused, NOTHING changed
    _refuse_linked_folders(run_dir)                         #     (step (4) deletes inside these folders)
    # ONE writer per run (GM.4.2.a, core/run_lock.py): the lock is taken here, by the outermost door
    # of this process, before step (1) and OUTSIDE the `try` whose `finally` writes the summary, and
    # released after that `finally`. A run another process writes into is refused here (RunLocked):
    # nothing of it is changed and no summary is written for the refused call. The report door and
    # the mesh door called inside this run find the lock held by their own process and go on.
    with run_lock.held(run_dir, run_lock.WHAT_RUN):
        return _run_locked(project_dir, run_name, run_dir, rec, collector, stop_file,
                           export_vtu, verbose, quiet, report)


def _run_locked(project_dir: Path, run_name: str, run_dir: Path, rec: dict, collector, stop_file: Path,
                export_vtu: bool, verbose: bool, quiet: bool, report: bool) -> int:
    """run() from step (1) of the start to the written summary, under the run's lock (run() holds
    it around this call; the docstring of run() is the description)."""
    from postprocessing import run_summary

    # The record, result and log of an ENDED background job of this run go before anything is
    # written (MEND C-6 (a)): `fea run-status` then says no_job, never the answer of a job whose
    # results this run replaces. Nothing is removed in the job's own process.
    from core import run_job
    run_job.clear_ended(run_dir)
    _clear_earlier_summary(run_dir)                         # (1) refused here, nothing of the run is changed
    _write_not_completed_marker(run_dir)                    # (2) from here no door shows results
    stop_file.unlink(missing_ok=True)                       # (3) a stale stop record must never be read
    _remove_earlier_solve(project_dir, run_name, rec)       # (4) nothing of the earlier solve is left
    logging.getLogger().addHandler(collector)
    try:
        try:
            code = _run_core(project_dir, run_name, export_vtu, verbose, quiet, rec)
        except ResourceStop as exc:
            rec.update(exit_code=EXIT_CODE_RESOURCE_STOP, status=run_summary.STATUS_STOP,
                       reason=str(exc))
            # What the stop knows is shown in the summary (same formats as a pass); a stop
            # that carries no figures (ram_minimum, before meshing) stays "not reached".
            nodes_known = exc.detail.get("nodes")
            if nodes_known is not None:
                rec.update(nodes=f"{int(nodes_known):,}",
                           resource_check=f"STOPPED ({exc.reason}): {int(nodes_known):,} nodes "
                                          f"({exc.detail.get('mesher', '?')}); not solved, "
                                          f"see Reason")
            try:
                stop_file.write_text(json.dumps({"reason": exc.reason, "detail": exc.detail},
                                                indent=2) + "\n", encoding="utf-8")
            except OSError:
                pass
            raise
        except BaseException as exc:
            rec.update(exit_code=1, status=run_summary.STATUS_ERROR,
                       reason=str(exc) or type(exc).__name__)
            raise
        rec["exit_code"] = code
        if code == 0 and rec.get("modal_result"):
            # G5.1.2.e: a modal run whose results were saved and that no case checked: its phrase never
            # says "trusted" (the status word stays ok: run_summary.STATUS_WORD). G5.1.2.g: a modal run
            # whose validation case (MODAL_VALIDATORS) ended PASS, with no rigid-body mode, is trusted.
            rec["status"] = (run_summary.STATUS_TRUSTED if rec.get("modal_validation") == MODAL_CASE_PASS
                             else run_summary.STATUS_MODAL)
        elif code == 0 and rec.get("buckling_result"):
            # G5.2.2.f: a buckling run whose results were saved: no check judges a buckling result yet
            # (G5.2.2.g), so its phrase never says "trusted" (the status word stays ok).
            # G5.2.2.j: a buckling run whose validation case (BUCKLING_VALIDATORS) ended PASS is
            # trusted; every other buckling run that ended 0 keeps that phrase.
            rec["status"] = (run_summary.STATUS_TRUSTED if rec.get("buckling_validation") == BUCKLING_CASE_PASS
                             else run_summary.STATUS_BUCKLING)
        else:
            rec["status"] = run_summary.STATUS_TRUSTED if code == 0 else run_summary.STATUS_UNTRUSTED
        if code != 0 and not rec.get("untrusted"):
            rec["untrusted"] = ["a validation or plastic-result check failed (see the validation text)"]
        if report and rec.get("modal_result"):
            # The HTML report shows a static result only (its door refuses a modal run, G5.1.2.d): it
            # is not started on a modal run, and the summary says so in one line.
            rec["report_note"] = MODAL_REPORT_NOTE
        elif report and rec.get("buckling_result"):
            # G5.2.2.f (CRITIC_PLAN C-6): the same for a buckling run (its door refuses it, G5.2.2.e).
            rec["report_note"] = BUCKLING_REPORT_NOTE
        elif report:
            _report_after_run(project_dir, run_name, run_dir, rec, export_vtu)
        return code
    finally:
        logging.getLogger().removeHandler(collector)
        rec["warnings"] = collector.messages
        try:
            if run_dir.is_dir():
                written = run_summary.write_run_summary(rec, run_dir)
                rec["_summary_path"] = str(written)      # the mark: only after the write returned
        except Exception as exc:  # noqa: BLE001 - never mask the run's own outcome
            print(f"  (run_summary.txt could not be written: {exc})", file=sys.stderr)


LINKED_FOLDER_LINE = ("This run was not started: its {what} folder is a link to another folder ({path}). "
                      "A run start deletes the files of the earlier solve inside the results folder "
                      "and the report folder, and it never deletes through a link. Nothing of the run "
                      "was changed. Replace the link by a real folder, then run again.")


def _refuse_linked_folders(run_dir: Path) -> None:
    """Part of step (0) of the start (read only): refuse a run whose results folder or report
    folder is itself a LINK (G-H.14.2.b1, work review C-1). Step (4) walks these two folders and
    deletes every file in them; through a link it would delete files OUTSIDE the run folder, the
    opposite of core.fs_safety.remove_tree, which refuses a link. A link placed INSIDE the folders
    is no reason to refuse: step (4) removes it as a link and never enters its target."""
    for what, folder in (("results", run_layout.results_dir(run_dir)),
                         ("report", run_layout.report_dir(run_dir))):
        # WINDOWS-UNTESTED [W-GH142B1-2]: an NTFS directory junction is no symbolic link for Path.is_symlink; os.path.isjunction (Python 3.12, always False on macOS and Linux) is asked too | RISK: MEDIUM | VERIFY: on Windows make the results folder of a scratch run a junction (mklink /J) to a folder that holds a file, start the run: it is refused with this line and the file stands
        if folder.is_symlink() or os.path.isjunction(folder):
            raise PipelineError(LINKED_FOLDER_LINE.format(what=what, path=folder))


def _clear_earlier_summary(run_dir: Path) -> None:
    """Remove the run_summary.txt an earlier run left in run_dir (G-H.14.2.a); no file is no fault.

    The summary is written at the END of a run. Without this step a run that is started again and
    then killed, or whose summary write fails, leaves the EARLIER text on disk, and `fea summary`,
    its --json form and the mark "summary" show it as this run's. A removal that fails is a
    PipelineError that names the file: a run never goes on beside a summary it could not clear.
    """
    summary = run_layout.summary_file(run_dir)
    try:
        # WINDOWS-UNTESTED [W-GH142A-1]: unlink removes a read-only file and a file another program
        # holds open (POSIX: the folder's rights decide) | RISK: MEDIUM | VERIFY: on Windows a
        # read-only or open run_summary.txt gives the PipelineError below, and the run is not started
        summary.unlink(missing_ok=True)
    except OSError as exc:
        raise PipelineError(
            f"The run_summary.txt of an earlier run could not be removed, so this run was not "
            f"started: {summary} ({type(exc).__name__}: {exc}). Nothing of the run was changed. "
            f"That file is the record of the EARLIER run, not of this command. Remove or release "
            f"the file, then run again.") from exc


REMOVED_LINE = ("{count} file{s} of the earlier solve {were} removed; to keep results, copy the run "
                "and solve the copy")


def _write_not_completed_marker(run_dir: Path) -> None:
    """Step (2) of a run start: write the marker of a run NOT COMPLETED (G-H.14.2.b1).

    The marker (run_layout.solve_failed_file; the file keeps its name) is written BEFORE anything
    of the earlier solve is deleted, so a run that is killed at any later moment, or is refused
    before its solve, leaves it standing; while it stands the marks "solved" and "report" are off
    and `fea view`, `fea open-report`, the menu's View results and `fea reaction` refuse. It is
    removed at ONE place: _run_core, after the results of a completed solve were saved. A start
    that cannot write it is a PipelineError: the earlier summary was removed (step 1), nothing
    else of the run was changed.
    """
    results_dir = run_layout.results_dir(run_dir)
    marker = run_layout.solve_failed_file(results_dir)
    started = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    from tagging import run_record
    text = (f"{run_record.RUN_NOT_COMPLETED_PREFIX} this run was started at {started} and has not "
            f"completed a solve since.\n"
            f"Result and report files of an earlier solve, if any, are removed at that start.\n")
    try:
        results_dir.mkdir(parents=True, exist_ok=True)
        marker.write_text(text, encoding="utf-8")
    except OSError as exc:
        raise PipelineError(
            f"The marker of a run not completed could not be written, so this run was not started: "
            f"{marker} ({type(exc).__name__}: {exc}). The run_summary.txt of the earlier run was "
            f"removed; nothing else of the run was changed. Make the results folder writable, "
            f"then run again.") from exc


def _remove_earlier_solve(project_dir: Path, run_name: str, rec: dict) -> None:
    """Step (4) of a run start: delete every file the earlier solve left (G-H.14.2.b1).

    Deleted: every file under the run's results folder and under its report folder
    (_earlier_solve_files: the solver's input and output, the parsed results, the result
    texts, the VTU files, the logs, the report page with its data and pictures). NOT touched: the
    marker, view_settings.json, mesh/, setup/, studies/, run_config.py. Folders stay.
    BEFORE the deletion the run's own earlier solve time is read from its solver log
    (solve_runner._read_previous_elapsed) into rec["_previous_solve_seconds"]: the solve's progress
    line keeps "(est., based on Ns last time)". rec["_removed_files"] holds the count (the run's own
    pipeline log is removed and not counted: every start writes it anew); when it is not 0
    _run_core says it where the progress lines go and in the pipeline log.
    The deletion goes on past a file it cannot delete and then refuses the start with ONE
    PipelineError that names every file left; the marker stands, so no door shows what is left.
    """
    run_dir = run_layout.run_root(project_dir, run_name)
    results_dir = run_layout.results_dir(run_dir)
    try:
        from solving import solve_runner
        rec["_previous_solve_seconds"] = solve_runner._read_previous_elapsed(
            run_layout.solver_log_file(results_dir, run_layout.jobname(project_dir, run_name)))
    except Exception:  # noqa: BLE001 - a display figure never stops a start
        rec["_previous_solve_seconds"] = None
    # The run's own pipeline log is removed like every other file, but it is NOT counted: every start
    # writes it anew (as before this leaf), also a start that was refused before any solve, so a
    # run that never solved would otherwise be told that "1 file of the earlier solve" was removed.
    own_log = run_layout.pipeline_log_file(run_dir, run_name)
    removed, left = 0, []
    for path in _earlier_solve_files(run_dir):
        try:
            # WINDOWS-UNTESTED [W-GH142B1-1]: unlink of a file another program holds open (ParaView, a browser) or of a read-only file is refused on Windows and allowed on POSIX, where the folder's rights decide | RISK: MEDIUM | VERIFY: on Windows start a solved run again while its .vtu is open in ParaView: the start is refused with the line below naming that file, the marker stands, and `fea list` shows the run without "solved"
            path.unlink()
            removed += 0 if path == own_log else 1
        except FileNotFoundError:
            pass
        except OSError as exc:
            left.append(f"{path} ({type(exc).__name__})")
    rec["_removed_files"] = removed
    if left:
        raise PipelineError(
            f"This run was not started: {len(left)} file{'s' if len(left) != 1 else ''} of the earlier "
            f"solve could not be removed: {'; '.join(left)}. {removed} other file"
            f"{'s were' if removed != 1 else ' was'} removed and the run_summary.txt of the earlier run "
            f"too. The marker of a run not completed stands, so nothing of this run is shown as "
            f"results. Remove or release the file{'s' if len(left) != 1 else ''} named, then run again.")


def _earlier_solve_files(run_dir: Path) -> list[Path]:
    """Every file a run start removes: all files under the results folder and under the report
    folder, at any depth, but the marker (run_layout.solve_failed_file) and the user's saved view
    (run_layout.view_settings_file: stale by its own hash rule, never deleted silently). Folders
    are not listed. Not under these two folders, so never listed: mesh/, setup/, studies/,
    run_config.py."""
    results = run_layout.results_dir(run_dir)
    keep = {run_layout.solve_failed_file(results), run_layout.view_settings_file(run_dir)}
    found: list[Path] = []
    for folder in (results, run_layout.report_dir(run_dir)):
        if folder.is_dir():
            found += [p for p in sorted(folder.rglob("*"))
                      if p not in keep and (p.is_symlink() or not p.is_dir())]
    return found


def removed_line(count: int) -> str:
    """The one line a run start says about the files it removed (count >= 1)."""
    return REMOVED_LINE.format(count=count, s="" if count == 1 else "s", were="was" if count == 1 else "were")


def _report_after_run(project_dir: Path, run_name: str, run_dir: Path, rec: dict,
                      export_vtu: bool) -> None:
    """The automatic report after a run: rec["report_note"] says whether it was written. The report
    is never load-bearing: any fault becomes the note "HTML report NOT written: <its text>" and
    leaves the run's exit code and status as they were. A run whose ANALYSIS is not static is
    refused by the report door (G5.1.2.d, NotStaticRun): that line is the note."""
    try:
        if not export_vtu:
            raise PipelineError("the HTML report needs the .vtu export (--no-vtu was given)")
        _write_report(project_dir, run_name)
        rec["report_note"] = f"HTML report: {run_layout.report_file(run_dir, run_name).name} (written without opening a browser)."
    except Exception as exc:  # noqa: BLE001 - the report is never load-bearing
        rec["report_note"] = f"HTML report NOT written: {exc}"
        log.warning("HTML report not written: %s", exc)


def _write_report(project_dir: Path, run_name: str) -> None:
    """The menu's report (view.py --report, default fields) with no browser."""
    import view
    code = view.main([str(project_dir), run_name, "--report", "--fields", "S_Mises,U", "--no-open"])
    if code not in (0, None):
        raise PipelineError(f"view.py --report ended with exit status {code}")


def _result_facts(parsed: dict, material: dict, clean_result: dict | None) -> dict:
    """The numbers run_summary.txt restates (nothing here is computed afresh
    beyond argmax and one ratio)."""
    import numpy as np
    from postprocessing import frd_parser

    node_ids = parsed["node_ids"]
    magnitude = parsed["disp_magnitude"]
    facts: dict = {"peak_displacement": float(np.max(magnitude)),
                   "peak_displacement_node": int(node_ids[int(np.argmax(magnitude))])}
    if "mises" in parsed:
        mises = parsed["mises"]
        idx = int(np.argmax(mises))
        facts.update(peak_mises=float(mises[idx]), peak_mises_node=int(node_ids[idx]),
                     clean_peak=None, clean_node=None, yield_ratio=None, clean_yield_ratio=None)
        if clean_result is not None and not clean_result.get("all_excluded"):
            facts.update(clean_peak=float(clean_result["peak_clean"]),
                         clean_node=clean_result["peak_clean_node"])
        strength = material.get("yield_strength")
        if strength and frd_parser.plastic_status(parsed, material) is None:
            facts.update(yield_strength=float(strength), yield_ratio=facts["peak_mises"] / float(strength))
            if facts["clean_peak"] is not None:
                facts["clean_yield_ratio"] = facts["clean_peak"] / float(strength)
        status = frd_parser.plastic_status(parsed, material)
        if status is not None:
            facts["plastic_state"] = status.get("state")
    else:
        facts.update(peak_mises=float("nan"), peak_mises_node=0)
    return facts


# --------------------------------------------------------------------------- the modal run (G5.1.2.e)
MODAL_REPORT_NOTE = ("HTML report: not written for a modal run (the report shows a static result only; "
                     "the screens of a modal result are not built yet).")

MODAL_TABLE_COLUMNS = ["X", "Y", "Z", "RX", "RY", "RZ"]
"""The six columns of the participation and effective-mass rows, in the order of the .dat file."""

MODAL_TABLE_UNITS = {
    "eigenvalue": "(rad/s)^2",
    "frequency_hz": "Hz (cycles per second)",
    "imaginary": "rad/s",
    "participation": "X, Y, Z: t^0.5 (sqrt of tonne); RX, RY, RZ: t^0.5*mm",
    "effective_mass": "X, Y, Z: t (tonne); RX, RY, RZ: t*mm^2",
    "note": ("PROVISIONAL: the units of the model (t, mm, s) as CalculiX is understood to print them; "
             "not measured on a file of CalculiX 2.23 (leaf G5.1.2.h). Mode shapes are mass-"
             "normalised and have no physical size."),
}
"""The `units` block of mode_table.json: the text of each quantity, PROVISIONAL (no file measured)."""

FREQUENCY_STEP_NOT_COMPLETED = (
    "The frequency step of {project}/{run} did not complete: {why} A modal run is complete only "
    "when the solver ended with exit status 0, its .dat file holds no *ERROR line, and the mode "
    "table of the .dat file and a mode shape in the .frd file for every one of its modes are read "
    "without error. Nothing of this run is shown as a result. See {log}.")
"""G5.1.2.e, the completion rule of a frequency step (plan R-2 with CRITIC_PLAN C-1): the failure line."""

# --------------------------------------------------------------------------- what a modal run tells (G5.1.2.f)
RIGID_BODY_EIGENVALUE = 1.0
"""(rad/s)^2. A mode is a rigid-body mode when its eigenvalue is below this value or its imaginary part
is not 0 (G5.1.2.f, CRITIC_PLAN C-2). 1.0 (rad/s)^2 (frequency 1/(2 pi) = 0.159 Hz) is the shift of
CalculiX's eigensolver (SCOUT G5.1.1.a:20); CalculiX prints a negative eigenvalue with frequency 0 and
its size in the imaginary column (SCOUT :24), so every eigenvalue <= 0 is inside the rule.
PROVISIONAL until leaf G5.1.2.h (3) measures real rigid-body modes."""

RIGID_BODY_LINE = "some modes are rigid-body modes: a support is missing in some direction"
"""The note and the one untrusted reason of a modal run with a rigid-body mode (exit 2, untrusted)."""

RANGE_WARNING_TEXT = "not all frequencies in the requested interval might be found"
"""The words of CalculiX's warning that the requested range may hold more modes, looked for in the
solver log (CalculiX's stdout) ignoring case and reading each run of white space as one blank. From the
CalculiX development source arpack.c:1258-1260 as SCOUT G5.1.1.a:19 read it; PROVISIONAL, not read in
CalculiX 2.23 (leaf G5.1.2.h (2) records the real warning)."""

NOTE_FEWER = "fewer_modes_than_asked"
NOTE_RANGE = "range_may_hold_more"
NOTE_RIGID = "rigid_body_modes"
MODAL_NOTE_IDS = (NOTE_FEWER, NOTE_RANGE, NOTE_RIGID)
"""The ids of the notes of a modal run, in the order they are listed (mode_table.json `notes`)."""


def _validate_modal_cantilever(**inputs):
    """The case modal_cantilever (postprocessing.modal_validation; imported only when a run asks for it)."""
    from postprocessing import modal_validation
    return modal_validation.validate_modal_cantilever(**inputs)


MODAL_VALIDATORS = {
    "modal_cantilever": _validate_modal_cantilever,
}
"""G5.1.2.g (CRITIC_PLAN C-1): the validation cases of a MODAL run, called by _run_modal after the mode
table and the mode shapes were saved (the static validators table further down is never reached on a
modal run). Each takes table_path, shapes_path, node_ids, coordinates and held_node_ids and returns a
result with state ("pass", "fail", "inconclusive"), passed, report() and as_data()."""

MODAL_CASE_PASS = "pass"
MODAL_CASE_LINES = {
    "fail": ("the modal validation case modal_cantilever: fail (a gated frequency or share lies outside "
             "its tolerance; see the validation text)"),
    "inconclusive": ("the modal validation case modal_cantilever: inconclusive (no verdict could be "
                     "reached, for the reasons in the validation text; never a pass)"),
}
"""G5.1.2.g (CRITIC_PLAN C-4): the untrusted reason of a modal run whose case did not pass. Both end
exit 2, status untrusted; the state word in the line (and in validation_report.json) tells them apart."""

NO_MODAL_CASE_LINE = ("No known-answer check was asked for this run: its frequencies are not checked "
                      "(the one modal case: modal_cantilever).")
"""Printed by a modal run without a validation case (G5.1.2.g; it was "No check of a modal result is
built yet in this version.")."""


def _modal_case_of(validation_spec) -> str | None:
    """The modal validation case a VALIDATION value names (lower-cased; a key of MODAL_VALIDATORS), or None."""
    if isinstance(validation_spec, dict) and isinstance(validation_spec.get("case"), str):
        case = validation_spec["case"].lower()
        return case if case in MODAL_VALIDATORS else None
    return None


def _modal_case_tag_dims(run_dir: Path, validation_spec) -> dict | None:
    """G5.1.2.g: the tag dimensions of the run's manifest (NAME -> 2 face, 1 edge), handed to the
    pre-solve checks only when VALIDATION names a modal case (MODAL_CASE_SUPPORT tells a face by them);
    None for every other run, which reads nothing more than before."""
    if _modal_case_of(validation_spec) is None:
        return None
    from tagging import fingerprint
    manifest = fingerprint.load_manifest(run_layout.manifest_file(run_dir))
    return {str(name).upper(): int(entry["dim"]) for name, entry in manifest["tags"].items()}


def _modal_case_geometry(model, constraints: list) -> dict:
    """G5.1.2.g (CRITIC_PLAN C-2): what the modal case needs of the mesh this run solves, read from the
    mesh the run loaded (solving.pygccx_builder.load_mesh_into_model): every node id with its coordinates
    (model.mesh.nodes) and the node ids of the held face's tag (the one constraint entry; the pre-solve
    check MODAL_CASE_SUPPORT holds it to one entry). G5.2.2.j: the buckling case reads the same, BEFORE
    build_model (which adds the pilot node of a force to the mesh), so only mesh nodes are in it (its
    pre-solve check BUCKLING_CASE_SUPPORT holds the constraints to one entry)."""
    import numpy as np

    nodes = model.mesh.nodes
    ids = sorted(int(n) for n in nodes)
    coordinates = np.asarray([nodes[n] for n in ids], dtype=np.float64).reshape(-1, 3)
    held_tag = str(constraints[0]["target"]).upper()
    held = sorted(int(n) for n in model.mesh.get_node_set_by_name(held_tag).ids)
    return {"node_ids": np.asarray(ids, dtype=np.int64), "coordinates": coordinates, "held_node_ids": held}


# --------------------------------------------------------------------------- the buckling case (G5.2.2.j)
def _validate_buckling_euler_column(**inputs):
    """The case buckling_euler_column (postprocessing.buckling_validation; imported only when a run asks
    for it)."""
    from postprocessing import buckling_validation
    return buckling_validation.validate_buckling_euler_column(**inputs)


BUCKLING_VALIDATORS = {
    "buckling_euler_column": _validate_buckling_euler_column,
}
"""G5.2.2.j: the validation cases of a BUCKLING run, called by _run_buckling after the factor table and the
buckled shapes were saved and read back (the static validators table further down is never reached on a
buckling run). Each takes table_path, shapes_path, node_ids, coordinates and held_node_ids and returns a
result with state ("pass", "fail", "inconclusive"), passed, report() and as_data()."""

BUCKLING_CASE_PASS = "pass"
BUCKLING_CASE_LINES = {
    "fail": ("the buckling validation case buckling_euler_column: fail (a factor is not positive, a "
             "bending pair is incomplete, or a gated factor lies outside its tolerance; see the "
             "validation text)"),
    "inconclusive": ("the buckling validation case buckling_euler_column: inconclusive (no verdict could be "
                     "reached, for the reasons in the validation text; never a pass)"),
}
"""G5.2.2.j (PLAN J3): the untrusted reason of a buckling run whose case did not pass. Both end exit 2,
status untrusted; the state word in the line (and in validation_report.json) tells them apart. It joins
the reason NO_POSITIVE_TEXT of G5.2.2.g when both hold."""


def _buckling_case_of(validation_spec) -> str | None:
    """The buckling validation case a VALIDATION value names (lower-cased; a key of BUCKLING_VALIDATORS),
    or None."""
    if isinstance(validation_spec, dict) and isinstance(validation_spec.get("case"), str):
        case = validation_spec["case"].lower()
        return case if case in BUCKLING_VALIDATORS else None
    return None


def _buckling_case_tags(run_dir: Path, validation_spec) -> dict | None:
    """G5.2.2.j (PLAN_AMENDMENT_A B1): the tags of the run's own manifest (NAME -> entry with its members'
    centroid, normal and area), handed to the pre-solve checks only when VALIDATION names the buckling
    case (its BUCKLING_CASE_* face tests read them); None for every other run, which reads nothing more
    than before."""
    from solving import analysis_options
    if not analysis_options.names_buckling_case(validation_spec):
        return None
    from tagging import fingerprint
    return fingerprint.load_manifest(run_layout.manifest_file(run_dir))["tags"]


def _history_tag_names(run_dir: Path, history_spec) -> list | None:
    """G8.2.2.b: the names of the tags of the run's own manifest, handed to the pre-solve checks only
    when HISTORY names a response place (HISTORY_RESPONSE_INVALID holds it against them); None for every
    other run, which reads nothing more than before, and None when the manifest cannot be read (the place
    is then refused as unchecked, HISTORY_RESPONSE_UNCHECKED). tools/presolve_check.py reads the same."""
    if not (isinstance(history_spec, dict) and "response" in history_spec):
        return None
    from tagging import fingerprint
    try:
        return list(fingerprint.load_manifest(run_layout.manifest_file(run_dir))["tags"])
    except PipelineError:
        return None


def _validation_sibling_history(project_dir: Path, validation_spec) -> list:
    """G8.2.2.c: one line for each run of the project that VALIDATION names for its validator to read
    (control_run, twin_run) and that has a load history (solving.analysis_options
    .validation_sibling_history, which reads that run's run_config.py as `fea run` reads CURVES and
    HISTORY), handed to the pre-solve checks (VALIDATION_CONTROL_RUN_HAS_HISTORY); [] for every other
    run, which reads nothing more than before. tools/presolve_check.py reads the same."""
    from solving import analysis_options
    return analysis_options.validation_sibling_history(project_dir, validation_spec)


def is_rigid_body(eigenvalue: float, imaginary: float) -> bool:
    """The rigid-body rule of G5.1.2.f (RIGID_BODY_EIGENVALUE): eigenvalue < 1.0 (rad/s)^2 or an
    imaginary part that is not 0."""
    return float(eigenvalue) < RIGID_BODY_EIGENVALUE or float(imaginary) != 0.0


def mass_shares(effective_mass: list, total_mass: list) -> tuple[list, list]:
    """The share of each mode in each of the six columns, effective_mass[i][d] / total_mass[d] (the
    .dat's TOTAL EFFECTIVE MASS block; never the TOTAL row of the listed modes), and the running total
    = the sum of the shares of modes 0..i in the order of the table, rigid-body rows included. A
    column whose total_mass is 0 gives None for both (never NaN). Returns (shares, running totals),
    one list of six per mode."""
    shares, running = [], []
    sums = [0.0] * len(total_mass)
    for row in effective_mass:
        share_row, running_row = [], []
        for d, total in enumerate(total_mass):
            if float(total) == 0.0:
                share_row.append(None)
                running_row.append(None)
                continue
            share = float(row[d]) / float(total)
            sums[d] += share
            share_row.append(share)
            running_row.append(sums[d])
        shares.append(share_row)
        running.append(running_row)
    return shares, running


def _range_warned(solver_text: str) -> bool:
    """Whether the solver's output holds RANGE_WARNING_TEXT (case and white space as its docstring)."""
    return RANGE_WARNING_TEXT in " ".join(solver_text.lower().split())


def modal_notes(asked: int, range_hz, frequencies: list, rigid: list, solver_text: str) -> list:
    """The notes of a modal run, each only when the files show it ([{id, text}], order MODAL_NOTE_IDS):
    fewer modes found than asked; the range may hold more modes (CalculiX's warning in its output, or,
    CRITIC_PLAN N-5, a range was asked, every mode asked was found and the highest lies below the
    range's upper value); some modes are rigid-body modes (RIGID_BODY_LINE)."""
    notes = []
    found = len(frequencies)
    if found < asked:
        notes.append({"id": NOTE_FEWER, "text": f"fewer modes were found than asked: {found} of {asked}"})
    if _range_warned(solver_text):
        notes.append({"id": NOTE_RANGE, "text": (
            f"the solver warned that the requested range may hold more modes than were found "
            f"(its output: \"{RANGE_WARNING_TEXT}\"); ask for more modes")})
    elif range_hz is not None and found and found >= asked and max(frequencies) < float(range_hz[1]):
        notes.append({"id": NOTE_RANGE, "text": (
            f"all {asked} modes asked were found below the upper value of the range ({float(range_hz[1]):g} "
            f"Hz), so the range may hold more modes; ask for more modes")})
    if any(rigid):
        notes.append({"id": NOTE_RIGID, "text": RIGID_BODY_LINE})
    return notes


def _solver_output_text(solver_log: Path) -> str:
    """The solver log of the frequency step (CalculiX's stdout and stderr), for the range warning. A log
    that cannot be read is a PipelineError: the note could not be decided (never a quiet absence)."""
    try:
        return solver_log.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise PipelineError(f"The solver log {solver_log} could not be read ({type(exc).__name__}: {exc}), "
                            f"so it is not known whether CalculiX warned that the requested range may "
                            f"hold more modes. The modal result is not shown.") from exc


def _dat_error_lines(dat_path: Path) -> list[str]:
    """The lines of the .dat file that hold `*ERROR` in any case ([] when the file is absent: the
    reader then names the missing file)."""
    if not dat_path.is_file():
        return []
    text = dat_path.read_text(encoding="utf-8", errors="replace")
    return [line.strip() for line in text.splitlines() if "*error" in line.lower()]


def modal_completion(results_dir: Path, jobname: str, frd_path: Path, solver_log: Path, where: dict):
    """The completion rule of a frequency step (G5.1.2.e, plan R-2 as CRITIC_PLAN C-1 words it),
    applied right after solve_runner.solve(..., frequency_step=True) returned (which already held
    the exit status, the error markers of the solver's output and a non-empty .frd): the .dat file
    holds no line with `*ERROR` (any case), and postprocessing.modal_results.read_modal_result reads
    the .dat and the .frd without error. That reader IS the cross-check, both ways (every mode of
    the .dat has its shape in the .frd and the reverse, frequencies within its FREQUENCY_REL_TOL); no
    second copy of it here. Fewer modes than asked is not a failed solve here (leaf G5.1.2.f).
    Returns the ModalResult; anything else is a PipelineError naming the reason."""
    from postprocessing import modal_results

    dat_path = run_layout.dat_file(results_dir, jobname)
    errors = _dat_error_lines(dat_path)
    if errors:
        why = (f"its .dat file ({dat_path}) holds {len(errors)} line{'s' if len(errors) != 1 else ''} "
               f"with *ERROR: {' | '.join(errors[:5])}.")
        raise PipelineError(FREQUENCY_STEP_NOT_COMPLETED.format(why=why, log=solver_log, **where))
    try:
        return modal_results.read_modal_result(dat_path, frd_path)
    except modal_results.ModalResultError as exc:
        why = f"its result files cannot be read as a complete modal result ({exc})."
        raise PipelineError(FREQUENCY_STEP_NOT_COMPLETED.format(why=why, log=solver_log, **where)) from None


def mode_table(result, asked: int, range_hz=None, solver_text: str = "") -> dict:
    """mode_table.json of a ModalResult (G5.1.2.e CRITIC_PLAN C-3; G5.1.2.f CRITIC_PLAN C-1, C-2, C-5):
    values as read_modal_result gives them, in the order of the .dat file. Worked out here (G5.1.2.f):
    each mode's share_of_total [6] and running_total [6] (mass_shares: divided by total_mass, null for a
    column whose total_mass is 0) and rigid_body (is_rigid_body); at table level asked (the modes the
    run asked for), range_hz (null or [low, high]) and notes (modal_notes; solver_text is the solver
    log). The FRACTION OF TOTALS row of the .dat, one row for the whole table, stands as
    fraction_of_totals (null when the .dat has none)."""
    table = result.table

    def row(values) -> list:
        return [float(v) for v in values]

    effective = [row(values) for values in table.effective_mass]
    total = row(table.total_mass)
    shares, running = mass_shares(effective, total)
    rigid = [is_rigid_body(table.eigenvalue[i], table.imaginary[i]) for i in range(len(table.modes))]
    frequencies = [float(f) for f in table.frequency]
    span = None if range_hz is None else [float(range_hz[0]), float(range_hz[1])]
    return {
        "modes": [{"mode": int(mode),
                   "eigenvalue": float(table.eigenvalue[i]),
                   "frequency_hz": float(table.frequency[i]),
                   "imaginary": float(table.imaginary[i]),
                   "participation": row(table.participation[i]),
                   "effective_mass": effective[i],
                   "share_of_total": shares[i],
                   "running_total": running[i],
                   "rigid_body": rigid[i]}
                  for i, mode in enumerate(table.modes)],
        "effective_mass_total": row(table.effective_mass_total),
        "total_mass": total,
        "fraction_of_totals": None if table.fraction is None else row(table.fraction),
        "asked": int(asked),
        "range_hz": span,
        "notes": modal_notes(asked, span, frequencies, rigid, solver_text),
        "columns": list(MODAL_TABLE_COLUMNS),
        "units": dict(MODAL_TABLE_UNITS),
    }


def mode_shapes(result) -> dict:
    """The arrays of mode_shapes.npz (CRITIC_PLAN C-3): modes int (m), frequency_hz (m), node_ids int
    (n, ascending), displacement (m, n, 3), row j of every mode being node node_ids[j]. The reader
    holds every mode to the same id set (its rule F3); a mode whose ids differ is refused here too."""
    import numpy as np

    shapes = result.shapes
    node_ids = np.sort(np.asarray(shapes[0].node_ids, dtype=np.int64))
    displacement = np.empty((len(shapes), len(node_ids), 3), dtype=np.float64)
    for index, shape in enumerate(shapes):
        ids = np.asarray(shape.node_ids, dtype=np.int64)
        order = np.argsort(ids)
        if not np.array_equal(ids[order], node_ids):
            raise PipelineError(f"mode {shape.mode} of the .frd file does not carry the node ids of "
                                f"mode {shapes[0].mode}: the mode shapes were not saved.")
        displacement[index] = np.asarray(shape.displacement, dtype=np.float64)[order]
    return {"modes": np.asarray(result.modes, dtype=np.int64),
            "frequency_hz": np.asarray(result.frequency, dtype=np.float64),
            "node_ids": node_ids,
            "displacement": displacement}


def save_modal_result(result, results_dir: Path, asked: int, range_hz=None,
                      solver_text: str = "") -> tuple[Path, Path]:
    """Write mode_table.json and mode_shapes.npz (paths from core/run_layout.py) and read both back:
    the JSON must load equal to the table written and the .npz (read with allow_pickle=False) must
    hold the same arrays, names, dtypes and values. Any difference is a PipelineError, raised before
    the marker of a run not completed is removed. asked, range_hz, solver_text: as mode_table.
    Returns (table path, shapes path)."""
    import numpy as np

    table = mode_table(result, asked, range_hz, solver_text)
    arrays = mode_shapes(result)
    table_path = run_layout.mode_table_file(results_dir)
    shapes_path = run_layout.mode_shapes_file(results_dir)
    run_layout.ensure_parent(table_path).write_text(json.dumps(table, indent=2, allow_nan=False) + "\n",
                                                    encoding="utf-8")
    with open(shapes_path, "wb") as handle:
        np.savez(handle, **arrays)
    back = json.loads(table_path.read_text(encoding="utf-8"))
    with np.load(shapes_path, allow_pickle=False) as stored:
        same_arrays = (sorted(stored.files) == sorted(arrays)
                       and all(stored[name].dtype == arrays[name].dtype
                               and stored[name].shape == arrays[name].shape
                               and np.array_equal(stored[name], arrays[name]) for name in arrays))
    if back != table or not same_arrays:
        which = [name for name, same in ((table_path.name, back == table), (shapes_path.name, same_arrays))
                 if not same]
        raise PipelineError(f"The modal result was written but did not read back equal "
                            f"({', '.join(which)} in {results_dir}): it is not shown as a result.")
    return table_path, shapes_path


def _modal_label(options) -> str:
    """The `Analysis type` line of a modal run's summary."""
    text = f"modal (frequency step), {options.modes} mode{'s' if options.modes != 1 else ''} asked"
    if options.frequency_range is not None:
        low, high = options.frequency_range
        text += f", range {low:g} to {high:g} Hz"
    return text


def _run_modal(project_dir: Path, run_name: str, run_dir: Path, results_dir: Path, mesh_path: Path,
               required_tags: set, constraints: list, loads: list, material: dict, entity_centroids: dict,
               manifest: dict, analysis_options, gravity, preflight, verbose: bool, quiet: bool, rec: dict,
               solve_failed_marker: Path, validation_spec=None) -> tuple[Path, Path, dict]:
    """The modal path of _run_core (G5.1.2.e), after the shared start (pre-solve checks, mesh test,
    resource check): the deck of solving/pygccx_builder.build_model (one *FREQUENCY step; loads and
    constraints handed as LISTS, G5.1.2.b CRITIC_WORK C-1), the solve with the resource check's time
    and memory limits and frequency_step=True (no .sta gate), the completion rule of a frequency step
    (modal_completion), then mode_table.json and mode_shapes.npz written and read back
    (save_modal_result). Every PipelineError of the solve, the rule or the save writes its text into
    the marker of a run not completed (it stays) and is raised: exit 1. A ResourceStop passes as in a
    static run. Returns (table path, shapes path, the facts of the summary); the caller removes the
    marker.
    G5.1.2.g: when VALIDATION names a modal case (MODAL_VALIDATORS), the node coordinates and the held
    face's node ids are read from the loaded mesh (_modal_case_geometry), and after the two files were
    saved and read back the case runs on them: its text goes to rec["validation"] and validation.txt,
    its data to validation_report.json (core.run_layout), its state word to rec["modal_validation"]."""
    from solving import pygccx_builder, solve_runner

    log.stage("--- Solving stage (modal: one frequency step) ---")
    jobname = run_layout.jobname(project_dir, run_name)
    where = {"project": project_dir.name, "run": run_name}
    solver_log = run_layout.solver_log_file(results_dir, jobname)
    case = _modal_case_of(validation_spec)
    geometry = None
    with pygccx_builder.create_model(
        ccx_path=cfg.CCX_PATH,
        cgx_path=cfg.CGX_PATH,
        jobname=jobname,
        working_dir=run_layout.raw_dir(run_dir),
    ) as model:
        pygccx_builder.load_mesh_into_model(model, mesh_path, required_tags, verbose=verbose)
        if case is not None:
            geometry = _modal_case_geometry(model, constraints)
        pygccx_builder.build_model(
            model,
            material=material,
            constraints=list(constraints),
            loads=list(loads),
            face_centroids=entity_centroids,
            entity_dims={name.upper(): entry["dim"] for name, entry in manifest["tags"].items()},
            analysis=analysis_options,
            gravity=gravity,
        )
        try:
            earlier = ({"previous_elapsed_s": rec["_previous_solve_seconds"]}
                       if rec.get("_previous_solve_seconds") else {})
            frd_path = solve_runner.solve(
                model, results_dir, jobname, verbose=verbose, quiet=quiet,
                time_limit_s=preflight.time_limit_s,
                memory_limit_bytes=preflight.budget_bytes,
                frequency_step=True,
                **earlier,
            )
        except PipelineError as exc:
            solve_failed_marker.write_text(str(exc) + "\n", encoding="utf-8")
            raise

    log.stage("--- Modal result: completion check, mode table, mode shapes ---")
    from postprocessing import run_summary
    try:
        result = modal_completion(results_dir, jobname, frd_path, solver_log, where)
        table_path, shapes_path = save_modal_result(result, results_dir, analysis_options.modes,
                                                    analysis_options.frequency_range,
                                                    _solver_output_text(solver_log))
        # G5.1.2.f: the ONE reader of the stored table (also `fea summary --json`) gives what the
        # summary and the --json body show; read here, before the marker goes.
        try:
            modes = run_summary.modes_of_table(table_path)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            raise PipelineError(f"The mode table {table_path} was written but could not be read as a "
                                f"mode table ({type(exc).__name__}: {exc}): it is not shown as a "
                                f"result.") from exc
    except PipelineError as exc:
        solve_failed_marker.write_text(str(exc) + "\n", encoding="utf-8")
        raise
    frequency = [float(f) for f in result.frequency]
    facts = {"modes": len(result.modes), "first_hz": frequency[0], "last_hz": frequency[-1],
             "mode_table": str(table_path), "mode_shapes": str(shapes_path), "table": modes}
    if case is not None:
        log.stage("--- Validation stage (modal case %s) ---", case)
        outcome = MODAL_VALIDATORS[case](table_path=table_path, shapes_path=shapes_path, **geometry)
        report = outcome.report()
        rec["validation"] = report.strip()
        rec["modal_validation"] = outcome.state
        run_layout.validation_file(results_dir).write_text(report, encoding="utf-8")
        run_layout.validation_report_file(results_dir).write_text(
            json.dumps(outcome.as_data(), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        facts["validation_report"] = report
    return table_path, shapes_path, facts


# --------------------------------------------------------------------------- the buckling run (G5.2.2.f)
BUCKLING_LABEL = "Linear buckling"
"""The `Analysis type` line of a buckling run's summary (plan G5.2.2.f, amendment A1); since G5.2.2.g
(amendment A1) followed by the number of factors asked: buckling_label."""


def buckling_label(asked: int) -> str:
    """G5.2.2.g (PLAN_AMENDMENT_A A1): the `Analysis type` of a buckling run, with the number of
    factors the run asks for (ANALYSIS "modes"): "Linear buckling, 3 factors asked"."""
    return f"{BUCKLING_LABEL}, {int(asked)} factor{'s' if int(asked) != 1 else ''} asked"


BUCKLING_REPORT_NOTE = ("HTML report: not written for a buckling run (the report shows a static result "
                        "only; the screens of a buckling result are not built yet).")
"""G5.2.2.f (CRITIC_PLAN C-6): the report is not started on a buckling run; this is the summary's line."""

BUCKLE_STEP_NOT_COMPLETED = (
    "The buckling step of {project}/{run} did not complete: {why} A buckling run is complete only "
    "when the solver ended with exit status 0, its .dat file holds no *ERROR line, the buckling factor "
    "table of the .dat file, the static answer and a buckled shape in the .frd file for every factor "
    "are read without error, and the stored result files read back equal. Nothing of this run is "
    "shown as a result. See {log}.")
"""G5.2.2.f: the failure line of the completion rule of a buckling step (the solver's own exit status,
error text and empty .frd are refused earlier by solving.solve_runner.solve, in its own words)."""


def buckling_completion(results_dir: Path, jobname: str, frd_path: Path, solver_log: Path, where: dict):
    """The completion rule of a buckling step (G5.2.2.f), applied right after
    solve_runner.solve(..., buckle_step=True) returned (which already held the exit status, the error
    markers of the solver's output and a non-empty .frd): the .dat file holds no line with `*ERROR`
    (any case), and postprocessing.modal_results.read_buckling_result reads the .dat factor table and
    the .frd fields without error. That reader IS the cross-check (one static block of VALUE 0, one
    field per factor in file order, each VALUE equal to its factor, one node id set); no second copy
    of it here. Fewer factors than asked is not a failed solve (both counts are stored). Returns the
    BucklingResult; anything else is a PipelineError naming the reason (a BucklingResultError is
    caught here: it is not a ModalResultError)."""
    from postprocessing import modal_results

    dat_path = run_layout.dat_file(results_dir, jobname)
    errors = _dat_error_lines(dat_path)
    if errors:
        why = (f"its .dat file ({dat_path}) holds {len(errors)} line{'s' if len(errors) != 1 else ''} "
               f"with *ERROR: {' | '.join(errors[:5])}.")
        raise PipelineError(BUCKLE_STEP_NOT_COMPLETED.format(why=why, log=solver_log, **where))
    try:
        return modal_results.read_buckling_result(dat_path, frd_path)
    except modal_results.BucklingResultError as exc:
        why = f"its result files cannot be read as a complete buckling result ({exc})."
        raise PipelineError(BUCKLE_STEP_NOT_COMPLETED.format(why=why, log=solver_log, **where)) from None


def buckling_factors_table(result, asked: int, applied_loads: list) -> dict:
    """buckling_factors.json of a BucklingResult (plan G5.2.2.f, amendment A1): factors_asked (the
    factors the run asked for), factors_found (the rows of the .dat table), factors [{number, factor}]
    in the order of the .dat file with the sign as printed (never sorted, equal factors kept apart), and
    applied_loads = the LOADS list of run_config.py as written (every factor multiplies all of them)."""
    table = result.table
    return {"factors_asked": int(asked),
            "factors_found": len(table.numbers),
            "factors": [{"number": int(number), "factor": float(factor)}
                        for number, factor in zip(table.numbers, table.factors.tolist())],
            "applied_loads": applied_loads}


def _sorted_rows(node_ids, displacement, reference, what: str):
    """(displacement rows in the order of `reference`, the ascending ids): the rows of one field put in
    the order of the ascending node ids; a field whose id set differs from `reference` is refused."""
    import numpy as np

    ids = np.asarray(node_ids, dtype=np.int64)
    order = np.argsort(ids)
    if not np.array_equal(ids[order], reference):
        raise PipelineError(f"{what} of the .frd file does not carry the node ids of the first buckled "
                            f"shape: the buckling result was not saved.")
    return np.asarray(displacement, dtype=np.float64)[order]


def buckled_shapes(result) -> dict:
    """The arrays of buckled_shapes.npz (amendment A1; the stored form of G5.1.2.e with the factor in
    the place of the frequency): modes int64 (n,) the factor numbers in file order, factors float64 (n,),
    node_ids int64 (k,) ascending, displacement float64 (n, k, 3) as read (no physical size), row j of
    every shape being node node_ids[j]. The reader holds every field to one id set; a shape whose ids
    differ is refused here too."""
    import numpy as np

    shapes = result.shapes
    node_ids = np.sort(np.asarray(shapes[0].node_ids, dtype=np.int64))
    displacement = np.empty((len(shapes), len(node_ids), 3), dtype=np.float64)
    for index, shape in enumerate(shapes):
        displacement[index] = _sorted_rows(shape.node_ids, shape.displacement, node_ids,
                                           f"buckled shape {shape.number}")
    return {"modes": np.asarray([int(shape.number) for shape in shapes], dtype=np.int64),
            "factors": np.asarray([float(shape.factor) for shape in shapes], dtype=np.float64),
            "node_ids": node_ids,
            "displacement": displacement}


def buckling_static(result, node_ids) -> dict:
    """The arrays of buckling_static.npz (amendment A1): node_ids int64 (k,) (the ascending ids of the
    buckled shapes), displacement float64 (k, 3) in mm, the static answer to the applied load, and
    value float64 () = the VALUE of the static block (0.0). Never an entry of the buckled shapes."""
    import numpy as np

    static = result.static
    return {"node_ids": np.asarray(node_ids, dtype=np.int64),
            "displacement": _sorted_rows(static.node_ids, static.displacement, node_ids, "the static block"),
            "value": np.asarray(float(static.value), dtype=np.float64)}


def _remove_buckling_files(results_dir: Path) -> list[str]:
    """Remove the three files of a buckling result (core.run_layout); returns those that could not be
    removed (the marker of a run not completed stands, so no door shows them)."""
    left = []
    for path in (run_layout.buckling_factors_file(results_dir), run_layout.buckled_shapes_file(results_dir),
                 run_layout.buckling_static_file(results_dir)):
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            left.append(f"{path} ({type(exc).__name__})")
    return left


def _same_npz(path: Path, arrays: dict) -> bool:
    """Whether the .npz at path, read with allow_pickle=False, holds exactly these arrays (names, dtypes,
    shapes, values)."""
    import numpy as np

    with np.load(path, allow_pickle=False) as stored:
        return (sorted(stored.files) == sorted(arrays)
                and all(stored[name].dtype == arrays[name].dtype and stored[name].shape == arrays[name].shape
                        and np.array_equal(stored[name], arrays[name]) for name in arrays))


def save_buckling_result(result, results_dir: Path, asked: int, loads: list) -> tuple[Path, Path, Path]:
    """Write buckling_factors.json, buckled_shapes.npz and buckling_static.npz (paths from
    core/run_layout.py) and read all three back: the JSON must load equal to the table written and each
    .npz (allow_pickle=False) must hold the same arrays, names, dtypes and values. Any difference, and
    any fault of the write or the read, is a PipelineError raised after the three files were removed
    (amendment A1: the marker of a run not completed stays). Returns (table, shapes, static) paths."""
    import numpy as np

    table_path = run_layout.buckling_factors_file(results_dir)
    shapes_path = run_layout.buckled_shapes_file(results_dir)
    static_path = run_layout.buckling_static_file(results_dir)
    try:
        applied = json.loads(json.dumps(list(loads), allow_nan=False))      # the LOADS list as JSON holds it
        table = buckling_factors_table(result, asked, applied)
        shapes = buckled_shapes(result)
        static = buckling_static(result, shapes["node_ids"])
        run_layout.ensure_parent(table_path).write_text(
            json.dumps(table, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for path, arrays in ((shapes_path, shapes), (static_path, static)):
            with open(path, "wb") as handle:
                np.savez(handle, **arrays)
        same = {table_path.name: json.loads(table_path.read_text(encoding="utf-8")) == table,
                shapes_path.name: _same_npz(shapes_path, shapes),
                static_path.name: _same_npz(static_path, static)}
        if not all(same.values()):
            raise PipelineError(f"The buckling result was written but did not read back equal "
                                f"({', '.join(name for name, ok in same.items() if not ok)} in {results_dir}).")
    except (PipelineError, OSError, ValueError, TypeError) as exc:
        left = _remove_buckling_files(results_dir)
        text = str(exc) if isinstance(exc, PipelineError) else (
            f"The buckling result could not be written and read back in {results_dir} "
            f"({type(exc).__name__}: {exc}).")
        text += " The files of the buckling result were removed; it is not shown as a result."
        if left:
            text += f" These could not be removed: {'; '.join(left)}."
        raise PipelineError(text) from exc
    return table_path, shapes_path, static_path


def buckling_block_of_saved(table_path: Path) -> dict:
    """G5.2.2.g (F6): the block of the ONE builder (postprocessing.run_summary.buckling_block) on the
    factor table as it was written and read back, so that the summary, the screen and the --json body
    show what the file holds. A table the builder cannot show (F4: a load type that is neither force
    nor pressure, a value or a product that is not finite, ...) is a PipelineError with the builder's
    one line: the caller keeps the marker of a run not completed and removes the three files."""
    from postprocessing import run_summary
    try:
        return run_summary.buckling_block_of_file(table_path)
    except run_summary.BucklingTableError as exc:
        raise PipelineError(f"{exc}. The files of the buckling result were removed; it is not shown as a "
                            f"result.") from exc


def _run_buckling(project_dir: Path, run_name: str, run_dir: Path, results_dir: Path, mesh_path: Path,
                  required_tags: set, constraints: list, loads: list, material: dict, entity_centroids: dict,
                  manifest: dict, analysis_options, gravity, preflight, verbose: bool, quiet: bool, rec: dict,
                  solve_failed_marker: Path, validation_spec=None) -> dict:
    """The buckling path of _run_core (G5.2.2.f; the modal path of G5.1.2.e generalised), after the
    shared start (pre-solve checks, mesh test, resource check): the deck of
    solving/pygccx_builder.build_model (one *BUCKLE step, G5.2.2.c; loads and constraints handed as
    LISTS), the solve with the resource check's time and memory limits and buckle_step=True (no .sta
    gate; one equation-solver thread), the completion rule of a buckling step (buckling_completion),
    then the factor table, the buckled shapes and the static answer written and read back
    (save_buckling_result). No static or modal check runs, prints or writes a file. Every PipelineError
    of the solve, the rule or the save writes its text into the marker of a run not completed (it
    stays), leaves none of the three files, and is raised: exit 1. A ResourceStop passes as in a static
    run. G5.2.2.g: the block of the factor table (buckling_block_of_saved) is built inside the same
    rule, so a table it cannot show ends the run the same way. Returns the facts of the summary (the
    block under "block"); the caller removes the marker.
    G5.2.2.j: when VALIDATION names a buckling case (BUCKLING_VALIDATORS), the node coordinates and the
    held face's node ids are read from the loaded mesh BEFORE build_model (_modal_case_geometry: the
    pilot node of the force is not a mesh node), and after the three files were saved and read back the
    case runs on the table and the shapes: its text goes to rec["validation"] and validation.txt, its
    data to validation_report.json (core.run_layout), its state word to rec["buckling_validation"]."""
    from solving import pygccx_builder, solve_runner

    log.stage("--- Solving stage (buckling: one buckle step) ---")
    jobname = run_layout.jobname(project_dir, run_name)
    where = {"project": project_dir.name, "run": run_name}
    solver_log = run_layout.solver_log_file(results_dir, jobname)
    case = _buckling_case_of(validation_spec)
    geometry = None
    with pygccx_builder.create_model(
        ccx_path=cfg.CCX_PATH,
        cgx_path=cfg.CGX_PATH,
        jobname=jobname,
        working_dir=run_layout.raw_dir(run_dir),
    ) as model:
        pygccx_builder.load_mesh_into_model(model, mesh_path, required_tags, verbose=verbose)
        if case is not None:
            geometry = _modal_case_geometry(model, constraints)
        pygccx_builder.build_model(
            model,
            material=material,
            constraints=list(constraints),
            loads=list(loads),
            face_centroids=entity_centroids,
            entity_dims={name.upper(): entry["dim"] for name, entry in manifest["tags"].items()},
            analysis=analysis_options,
            gravity=gravity,
        )
        try:
            earlier = ({"previous_elapsed_s": rec["_previous_solve_seconds"]}
                       if rec.get("_previous_solve_seconds") else {})
            frd_path = solve_runner.solve(
                model, results_dir, jobname, verbose=verbose, quiet=quiet,
                time_limit_s=preflight.time_limit_s,
                memory_limit_bytes=preflight.budget_bytes,
                buckle_step=True,
                **earlier,
            )
        except PipelineError as exc:
            solve_failed_marker.write_text(str(exc) + "\n", encoding="utf-8")
            raise

    log.stage("--- Buckling result: completion check, factor table, buckled shapes, static answer ---")
    try:
        result = buckling_completion(results_dir, jobname, frd_path, solver_log, where)
        table_path, shapes_path, static_path = save_buckling_result(result, results_dir,
                                                                    analysis_options.modes, loads)
        block = buckling_block_of_saved(table_path)
    except PipelineError as exc:
        _remove_buckling_files(results_dir)        # none is left (plan D6), whatever rule failed
        solve_failed_marker.write_text(str(exc) + "\n", encoding="utf-8")
        raise
    facts = {"asked": int(analysis_options.modes), "found": len(result.table.numbers),
             "factors_table": str(table_path), "buckled_shapes": str(shapes_path),
             "buckling_static": str(static_path),
             "table_in_run": table_path.relative_to(run_dir).as_posix(), "block": block}
    if case is not None:
        log.stage("--- Validation stage (buckling case %s) ---", case)
        outcome = BUCKLING_VALIDATORS[case](table_path=table_path, shapes_path=shapes_path, **geometry)
        report = outcome.report()
        rec["validation"] = report.strip()
        rec["buckling_validation"] = outcome.state
        run_layout.validation_file(results_dir).write_text(report, encoding="utf-8")
        run_layout.validation_report_file(results_dir).write_text(
            json.dumps(outcome.as_data(), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        facts["validation_report"] = report
    return facts


def type_not_built_line(project: str, run_name: str, word: str) -> str:
    """G5.2.2.a: the ONE line `fea run` ends with (PipelineError, exit 1) on a run whose analysis type
    passed its pre-solve checks but has no solve in this version. Since G5.2.2.f every known type
    (static, modal, buckling) has one; the line stays for any other word, which the pre-solve checks
    refuse first."""
    return (f"Run {project}/{run_name} is a {word} analysis (ANALYSIS \"type\": \"{word}\"). Solving a "
            f"{word} run is not built yet in this version, so the run was stopped after its pre-solve "
            f"checks, before any mesh or solver work; it is never solved as a static or a modal run. "
            f"Nothing was solved.")


def _run_core(
    project_dir: Path,
    run_name: str,
    export_vtu: bool,
    verbose: bool,
    quiet: bool,
    rec: dict,
) -> int:
    run_dir = run_layout.run_root(project_dir, run_name)
    run_layout.require_current_layout(run_dir)
    results_dir = run_layout.results_dir(run_dir)
    run_layout.raw_dir(run_dir).mkdir(parents=True, exist_ok=True)

    # The marker of a run not completed (G-H.14.2.b1). run() wrote it at the start of this run; it
    # is NOT removed here. A solve that fails writes its failure text into it (below); it is
    # removed only after the results of a completed solve were saved (below: one place for a static
    # run, one for a modal run after its mode table and mode shapes were read back, one for a buckling
    # run after its factor table, buckled shapes and static answer were read back), so a run
    # that is refused before its solve, is ended or is still solving is unmistakable from outside
    # this process (view.py, the marks, the reaction probe).
    solve_failed_marker = run_layout.solve_failed_file(results_dir)

    import logging as _logging
    pipeline_log = run_layout.pipeline_log_file(run_dir, run_name)
    setup_logging(pipeline_log,
                  level=_logging.ERROR if quiet else _logging.INFO,
                  verbose=verbose)

    # setup_logging() above replaced the root handlers; put the summary's warning
    # collector back so that warnings of this run are recorded in run_summary.txt.
    if rec.get("_collector") is not None:
        logging.getLogger().addHandler(rec["_collector"])

    log.stage("=" * 70)
    log.stage("FEA PIPELINE - %s / %s", project_dir.name, run_name)
    log.stage("Unit system: %s", cfg.UNIT_SYSTEM)
    log.stage("=" * 70)
    if rec.get("_removed_files"):
        # where the progress lines go (stdout; stderr under --json) and, by log.stage, the pipeline log
        log.stage(removed_line(rec["_removed_files"]))
        print(f"  {removed_line(rec['_removed_files'])}")      # also when quiet: files were deleted

    run_config = load_config_module(run_layout.config_file(run_dir), "run_config")

    # Tags live inside each run: a run without its own manifest stops here, with a clear
    # message, and is never read through a project-level file.
    run_layout.require_manifest(run_dir)

    step_path = find_step_file(project_dir)
    mesh_path = run_layout.mesh_file(run_dir)

    constraints = list(getattr(run_config, "CONSTRAINTS", []))
    loads = list(getattr(run_config, "LOADS", []))
    symmetry_plane = getattr(run_config, "SYMMETRY_PLANE", None)
    rec.update(loads=loads, constraints=constraints, symmetry_plane=symmetry_plane)
    # Every refusal that can be made before meshing or solving is made here, by ONE call
    # (solving/presolve_checks.py, O3.1): GRAVITY (L1.2, optional, parsed loudly, absent = None =
    # unchanged behaviour; like ANALYSIS it does not feed the mesh fingerprint), SYMMETRY_PLANE (a
    # misspelled plane used to fail only AFTER the solve), no constraints and no loads, the GRAVITY
    # and VALIDATION pairing (a gravity validation case needs GRAVITY and no LOADS; any other case
    # is refused on a gravity run), the prescribed-displacement bar case (D1), VALIDATION against
    # LOADS (the load lives in LOADS and again in VALIDATION; nothing else checks the two agree, so
    # a hand-edit of one gives a confident but meaningless PASS or FAIL: refused, no override),
    # MATERIAL, and ANALYSIS with its v1 scope limits (nlgeom with an offset load, a pressure load
    # or a symmetry plane; plasticity against the material; density for gravity; a displacement
    # with another load) - refusing early costs no solver time. ANALYSIS deliberately does not feed
    # compute_fingerprint() (see meshing/mesh_state.py): switching nlgeom on or off never changes
    # the mesh and must never trigger a remesh. The plasticity + large-deflection cantilever case
    # is refused HERE too when its role, ANALYSIS, clamp target or load do not fit.
    # The first failed check is raised as PresolveRefusal (a PipelineError whose text is the
    # message the old inline raise carried; .check_id names the check). The order is the order of
    # the old inline checks, so a config with several faults shows the same message as before.
    validation_spec = getattr(run_config, "VALIDATION", None)

    def _record_gravity(gravity) -> None:
        # recorded for the run summary (only when set, so other runs' records are unchanged)
        rec.update(gravity={"direction": list(gravity.unit_direction), "g": gravity.g})

    # G8.2.2.b: the load history (CURVES, HISTORY), read here and handed to the same ONE call
    curves_spec = getattr(run_config, "CURVES", None)
    history_spec = getattr(run_config, "HISTORY", None)
    # G7.1.2.a: the centrifugal load (CENTRIFUGAL), read here and handed to the same ONE call
    centrifugal_spec = getattr(run_config, "CENTRIFUGAL", None)
    # G7.2.2.a: the local axes (LOCAL_AXES), read here and handed to the same ONE call
    local_axes_spec = getattr(run_config, "LOCAL_AXES", None)
    parsed = presolve_checks.require_presolve(
        constraints=constraints, loads=loads, symmetry_plane=symmetry_plane,
        gravity_spec=getattr(run_config, "GRAVITY", None), validation_spec=validation_spec,
        material_name=getattr(run_config, "MATERIAL", None),
        analysis_spec=getattr(run_config, "ANALYSIS", None), on_gravity=_record_gravity,
        tag_dims=_modal_case_tag_dims(run_dir, validation_spec),
        tag_geometry=_buckling_case_tags(run_dir, validation_spec),
        curves_spec=curves_spec, history_spec=history_spec,
        tag_names=_history_tag_names(run_dir, history_spec),
        sibling_history=_validation_sibling_history(project_dir, validation_spec),
        centrifugal_spec=centrifugal_spec, local_axes_spec=local_axes_spec)
    gravity, material, analysis_options = parsed.gravity, parsed.material, parsed.analysis
    material_name = getattr(run_config, "MATERIAL", None)
    if analysis_options.type not in ("static", "modal", "buckling"):
        # G5.2.2.a: a run whose type has no solve of its own stops here, after its pre-solve checks and
        # before the analysis label, the mesh test and any solver work: it is never solved as another
        # type. Since G5.2.2.f every known type has a solve; the pre-solve checks refuse any other word
        # first, so this stays as a defence only. Not a check id.
        rec["analysis"] = analysis_options.type
        raise PipelineError(type_not_built_line(project_dir.name, run_name, analysis_options.type))
    if history_options.has_history(curves_spec, history_spec):
        # G8.2.2.b (PLAN K-6): a run with a load history passed its pre-solve checks, but solving a
        # history is not built yet: ONE line, after the checks and BEFORE the mesh test, so nothing is
        # meshed or solved. Not a check id (removed when the history is solved, G8.2.2.g).
        rec["analysis"] = "static with a load history (not solved in this version)"
        raise PipelineError(history_options.NOT_BUILT_TEXT)
    if centrifugal_spec is not None:
        # G7.1.2.a (PLAN_AMENDMENT_A A4): a run with a centrifugal load passed its pre-solve checks,
        # but the solver input does not carry the load yet (G7.1.2.d): ONE line, right after the
        # history stop and BEFORE the mesh test, so it is never meshed or solved without its load
        # (a modal or buckling run with the block too). Not a check id. The block is recorded for
        # the summary (postprocessing/run_summary.py), so the summary names the load it was not
        # solved with.
        if parsed.centrifugal is not None:
            rec["centrifugal"] = centrifugal_options.summary_record(parsed.centrifugal)
        rec["analysis"] = f"{analysis_options.type} with a centrifugal load (not solved in this version)"
        raise PipelineError(centrifugal_options.NOT_BUILT_TEXT)
    if local_axes_options.has_local_axes(local_axes_spec, constraints, loads):
        # G7.2.2.a (PLAN.md E5, Amendment A4): a run with local axes (LOCAL_AXES, or any entry with a
        # "system") passed its pre-solve checks, but the solver input does not carry local axes yet
        # (G7.2.2.c): ONE line, right after the centrifugal stop and BEFORE the mesh test, so it is never
        # meshed, and never solved in global axes by mistake. Not a check id. The systems are recorded
        # for the summary (postprocessing/run_summary.py), which names each entry's system in its own
        # letters.
        if parsed.local_axes is not None:
            rec["local_axes"] = local_axes_options.summary_record(parsed.local_axes)
        rec["analysis"] = f"{analysis_options.type} with local axes (not solved in this version)"
        raise PipelineError(local_axes_options.NOT_BUILT_TEXT)
    # G5.1.2.e: a modal run (accepted by the pre-solve checks: supports, no load, density) shares the
    # start below with a static run (mesh test, resource check) and takes its OWN path after the
    # resource check (_run_modal): no static check is entered and nothing static is written.
    # G5.2.2.f: a buckling run likewise (_run_buckling).
    modal = analysis_options.type == "modal"
    buckling = analysis_options.type == "buckling"

    required_tags = {str(e["target"]).upper() for e in constraints + loads}
    # The validation block measures displacement over a named entity, which is
    # often not the entity carrying a load or constraint - a UDL case is loaded
    # on the upper face but measured at the free end. It still needs a physical
    # group, or there is no node set to read.
    if validation_spec and validation_spec.get("target"):
        required_tags.add(str(validation_spec["target"]).upper())
    _kinds = [name for name, on in (("large deflection (nlgeom)", analysis_options.nlgeom),
                                    ("plasticity", analysis_options.plasticity)) if on]
    rec["analysis"] = ((" + ".join(_kinds) + f", max_increments {analysis_options.max_increments}")
                       if _kinds else "linear static")
    if modal:
        from postprocessing.run_summary import MODAL_NOT_APPLICABLE
        rec["analysis"] = _modal_label(analysis_options)
        rec.update(equilibrium=MODAL_NOT_APPLICABLE, validation=MODAL_NOT_APPLICABLE)
        if _modal_case_of(validation_spec) is not None:
            # G5.1.2.g: replaced by the case's own text once it ran (_run_modal)
            rec["validation"] = f"not reached (modal case {_modal_case_of(validation_spec)})"
    if buckling:
        from postprocessing.run_summary import BUCKLING_NOT_APPLICABLE
        rec["analysis"] = buckling_label(analysis_options.modes)
        rec.update(equilibrium=BUCKLING_NOT_APPLICABLE, validation=BUCKLING_NOT_APPLICABLE)
        if _buckling_case_of(validation_spec) is not None:
            # G5.2.2.j: replaced by the case's own text once it ran (_run_buckling)
            rec["validation"] = f"not reached (buckling case {_buckling_case_of(validation_spec)})"
    rec["material"] = f"{material_name} ({material.get('display_name', material_name)})"

    # ------------------------------------------------------- mesh precondition
    # Meshing is no longer triggered implicitly here - it happens exclusively
    # through the "Mesh (Create/Edit)" menu (cli.py's project_menu), tracked
    # via meshing.mesh_run_state. Solving assumes a mesh already exists;
    # this is a structural, catchable failure if it does not, not a silent
    # on-the-fly mesh. The menu itself is expected to prevent this state
    # from being reachable in the first place (an unmeshed run's project
    # does not even offer "Run an analysis") - this check is a defensive
    # backstop for any other caller (e.g. direct `python run.py` use).
    from meshing import mesh_run_state

    mesh_state_record = mesh_run_state.load_state(run_dir)
    if mesh_state_record is None:
        raise PipelineError(
            f"No mesh has been built for {project_dir.name}/{run_name}. Build one "
            f"first via the 'Mesh (Create/Edit)' menu."
        )
    # Hex-only diagnostic, gated on the run's own recorded mesher (no default: a state without
    # `mesher_type` prints nothing). Runs before the mesh-stop raise below.
    log_sweep_classification_if_hex(mesh_state_record, step_path)
    # A mesh that a sizing check rejected (thickness, target_unreachable) is still on disk
    # as the run's mesh; solving it would be a silent wrong result (hard rule 13). No override.
    mesh_stop = mesh_run_state.stop_of(mesh_state_record)
    if mesh_stop is not None:
        measured, limit, option_a = mesh_stop_remedy(project_dir.name, run_name, mesh_stop)
        words = mesh_run_state.STOP_REASON_WORDS.get(mesh_stop["reason"], mesh_stop["reason"])
        if mesh_stop.get("before_build"):
            older = ("There is no mesh to solve." if mesh_run_state.is_stop_only(mesh_state_record)
                     else "The older mesh of this run stays refused until a mesh build passes.")
            what = (f"the last mesh request for {project_dir.name}/{run_name} stopped before "
                    f"building ({words}). {older}")
        else:
            what = (f"the mesh of {project_dir.name}/{run_name} was rejected when it was built "
                    f"({words}) and has not been replaced")
        raise ResourceStop(
            resource_policy.stop_message(
                f"MESH STOPPED: {what}, so the run was NOT solved. "
                f"{mesh_stop['message'].splitlines()[0]}",
                measured, limit,
                [option_a, "no setting or flag of `fea run` accepts this mesh"]),
            reason=resource_policy.REASON_MESH_STOPPED,
            detail={"mesh_stop_reason": mesh_stop["reason"], "measured": measured,
                    "limit": limit},
        )
    element_size = float(mesh_state_record["element_size"])
    # No default for the mesher (hard rule 13): a record whose `mesher_type` is absent, null or
    # anything other than a value of mesh_run_state.VALID_MESHER_TYPES is refused here, AFTER the
    # mesh-stop raise above (a stop-only record has no `mesher_type` by design). Membership is
    # tested on the tuple, so an unhashable value (a list, an object) is refused like any other.
    _missing = object()
    mesher_type = mesh_state_record.get("mesher_type", _missing)
    if mesher_type is _missing or mesher_type not in mesh_run_state.VALID_MESHER_TYPES:
        found = "missing" if mesher_type is _missing else repr(mesher_type)
        accepted = " or ".join(f'"{word}"' for word in mesh_run_state.VALID_MESHER_TYPES)
        raise PipelineError(
            f"The mesh state record of {project_dir.name}/{run_name} has no usable mesher_type "
            f"(found: {found}): the pipeline accepts {accepted} and does not guess. "
            f"Build the mesh again: fea mesh {project_dir.name} {run_name}"
        )
    rec.update(mesher=mesher_type, element_size=element_size)
    mesh_stats = mesh_state_record.get("stats") or {}
    if mesh_stats.get("mesh_rung"):
        rec.update(mesh_rung=mesh_stats["mesh_rung"],
                   mesh_fallback_used=bool(mesh_stats.get("fallback_used")),
                   mesh_min_element_size=mesh_stats.get("min_element_size_mm"),
                   mesh_min_scaled_jacobian=mesh_stats.get("min_scaled_jacobian"),
                   mesh_effective_curvature=mesh_stats.get("effective_curvature_elements"))

    if not mesh_path.is_file():
        raise PipelineError(
            f"Mesh state for {project_dir.name}/{run_name} says a mesh was built, "
            f"but {mesh_path} is missing. Rebuild it via 'Mesh (Create/Edit)'."
        )

    # A mesh record and mesh.msh existing is not enough: the geometry, tag
    # manifest, element size or required tags may have changed since this
    # mesh was built, and the design rule for this project is validated or
    # refused, never a quiet wrong answer (see meshing/mesh_state.py's own
    # module docstring). Load/material/ANALYSIS edits never fail this check
    # (compute_fingerprint() deliberately does not hash them).
    from meshing import mesh_state

    mesh_ok, mesh_reason = mesh_state.check_mesh_current(project_dir, run_name)
    if not mesh_ok:
        raise PipelineError(
            f"The mesh for {project_dir.name}/{run_name} is out of date: {mesh_reason}.\n"
            f"Results would describe a different part than the mesh that was actually "
            f"built.\n"
            f"Rebuild the mesh: fea -> project -> Mesh (Create/Edit) -> this run; "
            f"or copy the run with 'build a different mesh'."
        )

    from tagging import fingerprint

    manifest = fingerprint.load_manifest(run_layout.manifest_file(run_dir))
    entity_centroids = {
        name.upper(): fingerprint.entry_centroid(entry)
        for name, entry in manifest["tags"].items()
    }

    # ------------------------------------------------- resource policy preflight
    # The guard (core/resource_policy.py): read the installed RAM, compute the
    # solver budget, count the nodes of the BUILT mesh, and refuse to solve above
    # the node ceiling or the memory estimate. A refusal is a ResourceStop (exit
    # code 3: a clean stop), never a crash and never a result.
    preflight = resource_policy.preflight_for_run(run_dir, analysis_options,
                                                  accepted=rec.get("_accepted", ()),
                                                  project_dir=project_dir, run_name=run_name)
    log.stage(preflight.summary())
    print(f"  {preflight.summary()}")
    rec.update(resource_check=preflight.summary(), nodes=f"{preflight.nodes:,}")
    if preflight.overrides:
        rec["resource_override"] = list(preflight.overrides)
        for line in preflight.overrides:
            log.warning(line)
            print(f"  *** {line} ***")

    if modal:
        # G5.1.2.e: the modal path. It returns after the mode table and the mode shapes were saved and
        # read back, BEFORE parse_frd and every static check (clean stress, equilibrium, yield,
        # symmetry, plasticity, validation) and before the .vtu export: none of them runs or writes.
        table_path, shapes_path, facts = _run_modal(
            project_dir, run_name, run_dir, results_dir, mesh_path, required_tags, constraints, loads,
            material, entity_centroids, manifest, analysis_options, gravity, preflight, verbose, quiet,
            rec, solve_failed_marker, validation_spec)
        # The marker of a run not completed goes only now: both files were written and read back.
        solve_failed_marker.unlink(missing_ok=True)
        rec["modal_result"] = facts
        log.stage("Run complete (modal). Outputs in %s", results_dir)
        from postprocessing.run_summary import modal_table_lines
        print()
        print(f"  Modal run complete: {facts['modes']} mode{'s' if facts['modes'] != 1 else ''} found, "
              f"{facts['first_hz']:.6g} to {facts['last_hz']:.6g} Hz.")
        print(f"  Mode table : {table_path}")
        print(f"  Mode shapes: {shapes_path}")
        print()
        for line in modal_table_lines(facts["table"]):
            print(f"  {line}")
        print()
        state = rec.get("modal_validation")
        if state is None:
            print(f"  {NO_MODAL_CASE_LINE}")
        else:
            print(facts["validation_report"])
        print()
        # G5.1.2.f (CRITIC_PLAN C-3): a rigid-body mode makes the run untrusted, exit 2, with this line as
        # its reason (never the static default of _run_locked). G5.1.2.g (CRITIC_PLAN C-4): so does a
        # modal case that did not pass, FAIL or INCONCLUSIVE, with its own line naming the state word.
        # The mode table, the shapes, the report note and the summary's table are written as for exit 0.
        reasons = []
        if any(row["rigid_body"] for row in facts["table"]["rows"]):
            reasons.append(RIGID_BODY_LINE)
        if state is not None and state != MODAL_CASE_PASS:
            reasons.append(MODAL_CASE_LINES[state])
        if reasons:
            rec["untrusted"] = reasons
            print(f"  EXIT CODE 2 - RESULT NOT TRUSTED: {'; '.join(reasons)}.")
            print()
            return 2
        return 0

    if buckling:
        # G5.2.2.f: the buckling path. It returns after the factor table, the buckled shapes and the
        # static answer were saved and read back, BEFORE parse_frd and every static check and before
        # the .vtu export: none of them runs, prints or writes; no modal check either.
        facts = _run_buckling(
            project_dir, run_name, run_dir, results_dir, mesh_path, required_tags, constraints, loads,
            material, entity_centroids, manifest, analysis_options, gravity, preflight, verbose, quiet,
            rec, solve_failed_marker, validation_spec)
        # The marker of a run not completed goes only now: the three files were written and read back.
        solve_failed_marker.unlink(missing_ok=True)
        rec["buckling_result"] = facts
        log.stage("Run complete (buckling). Outputs in %s", results_dir)
        from postprocessing.run_summary import NO_POSITIVE_TEXT, buckling_block_lines
        print()
        for line in buckling_block_lines(facts["block"]):
            print(f"  {line}")
        print()
        state = rec.get("buckling_validation")
        if state is not None:
            # G5.2.2.j: the case's text (a run with no case prints nothing more than before)
            print(facts["validation_report"])
            print()
        # G5.2.2.g (F5 b): with no positive factor no critical load of the loads as applied is known:
        # untrusted, exit 2, with that one reason (never the static default of run()). The three files,
        # the table and the summary are kept as for exit 0, and the marker is gone as for exit 0.
        # G5.2.2.j (PLAN J3): so does a buckling case that did not pass, FAIL or INCONCLUSIVE, with its
        # own line naming the state word; both lines stand when both hold.
        reasons = []
        if facts["block"]["first_positive"] is None:
            reasons.append(NO_POSITIVE_TEXT)
        if state is not None and state != BUCKLING_CASE_PASS:
            reasons.append(BUCKLING_CASE_LINES[state])
        if reasons:
            rec["untrusted"] = reasons
            print(f"  EXIT CODE 2 - RESULT NOT TRUSTED: {'; '.join(reasons)}.")
            print()
            return 2
        return 0

    # ---------------------------------------------------------------- solving
    from postprocessing import (clean_peeq, clean_stress, displacement_validation, equilibrium, frd_parser,
                                plastic_ld_validation, symmetry, validation)
    from solving import pygccx_builder, solve_runner

    log.stage("--- Solving stage ---")
    jobname = run_layout.jobname(project_dir, run_name)

    with pygccx_builder.create_model(
        ccx_path=cfg.CCX_PATH,
        cgx_path=cfg.CGX_PATH,
        jobname=jobname,
        working_dir=run_layout.raw_dir(run_dir),
    ) as model:
        pygccx_builder.load_mesh_into_model(model, mesh_path, required_tags, verbose=verbose)
        build_metadata = pygccx_builder.build_model(
            model,
            material=material,
            constraints=constraints,
            loads=loads,
            face_centroids=entity_centroids,
            entity_dims={name.upper(): entry["dim"]
                         for name, entry in manifest["tags"].items()},
            analysis=analysis_options,
            gravity=gravity,
        )

        # Captured before the model context closes; needed for validation.
        node_sets = {
            name: list(model.mesh.get_node_set_by_name(name).ids)
            for name in required_tags
        }

        try:
            # the run's own earlier solve time, read by run() before the earlier solver log was
            # removed; handed on only when there is one (a call without it behaves as before)
            earlier = ({"previous_elapsed_s": rec["_previous_solve_seconds"]}
                       if rec.get("_previous_solve_seconds") else {})
            frd_path = solve_runner.solve(
                model, results_dir, jobname, verbose=verbose, quiet=quiet,
                time_limit_s=preflight.time_limit_s,
                memory_limit_bytes=preflight.budget_bytes,
                **earlier,
            )
        except PipelineError as exc:
            solve_failed_marker.write_text(str(exc) + "\n", encoding="utf-8")
            raise

    # ---------------------------------------------------------- postprocessing
    log.stage("--- Post-processing stage ---")
    parsed = frd_parser.parse_frd(frd_path)

    clean_result = clean_stress.compute_clean_stress(
        parsed, node_sets, constraints, element_size
    )
    clean_stress_text = clean_stress.clean_stress_report(clean_result)

    rec["results"] = _result_facts(parsed, material, clean_result)
    frd_parser.save_results(parsed, results_dir, material=material,
                             clean_stress_text=clean_stress_text,
                             clean_result=clean_result)
    solve_failed_marker.unlink(missing_ok=True)   # the ONE place of a static run: a solve completed, its results are saved

    # Nonlinear solve report: nlgeom runs and plastic runs ONLY (both are
    # solved incrementally). A linear run's summary.txt and console output
    # stay byte-for-byte identical to before these features existed -
    # nothing below this guard executes for one.
    if analysis_options.nlgeom or analysis_options.plasticity:
        from solving import solve_status

        sta_rows = solve_status.parse_sta(run_layout.sta_file(results_dir, jobname))
        cvg_rows = solve_status.parse_cvg(run_layout.cvg_file(results_dir, jobname))
        solve_report = solve_status.build_solve_report(
            sta_rows, cvg_rows, cfg.STEP_TIME_PERIOD
        )
        run_layout.solve_report_file(results_dir).write_text(
            json.dumps(solve_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        solve_report_text = solve_status.solve_report_text(solve_report)
        with open(run_layout.results_summary_file(results_dir), "a", encoding="utf-8") as fh:
            fh.write(solve_report_text.lstrip("\n") + "\n")
        print(solve_report_text)
        print(
            f"  Nonlinear solve: {solve_report['increments']} increment(s), "
            f"{solve_report['total_iterations']} total iteration(s), "
            f"{solve_report['final_load_fraction']:.0%} of the load applied."
        )

    # Plastic runs ONLY: write the structured plastic status next to the
    # results (the plasticity counterpart of solve_report.json). A run with no
    # plasticity curve in its material executes nothing here, so its outputs
    # stay byte-for-byte identical.
    plastic_result = None
    if material_loader.has_plasticity(material):
        plastic_result = frd_parser.write_plasticity_report(parsed, material, results_dir)
        # REPORT-ONLY second figure (owner decision 2026-10-17): the maximum PEEQ away
        # from the constraints, in its OWN file next to plasticity_report.json (which,
        # like the state, the beyond_curve flag and the exit code, stays all-node and
        # unchanged). Used by the convergence study. Its rule is PROVISIONAL and
        # validated on one cantilever geometry only (postprocessing/clean_peeq.py).
        # Guarded: an unexpected error here is recorded as status "unavailable" and
        # never ends the run.
        boundary_peeq = clean_peeq.compute_and_write_boundary_peeq(
            parsed, node_sets, constraints, element_size, results_dir
        )
        if boundary_peeq["boundary_excluded_status"] == clean_peeq.STATUS_OK:
            log.info(
                "Max PEEQ away from constraints (PROVISIONAL rule): %.6g at node %s; "
                "all-node maximum %.6g at node %s (reported only; the plastic state "
                "above still uses the all-node value).",
                boundary_peeq["boundary_excluded_max_peeq"],
                boundary_peeq["boundary_excluded_max_peeq_node"],
                boundary_peeq["all_node_max_peeq"], boundary_peeq["all_node_max_peeq_node"],
            )
        else:
            log.warning(
                "Max PEEQ away from constraints NOT established (%s): %s",
                boundary_peeq["boundary_excluded_status"],
                boundary_peeq["boundary_excluded_reason"],
            )

    if export_vtu:
        from viewing import vtu_export
        vtu_export.frd_to_vtu(frd_path)

    equilibrium_report = equilibrium.check_equilibrium(
        parsed=parsed,
        node_sets=node_sets,
        constraints=constraints,
        loads=build_metadata["loads"],
        manifest_tags={k.upper(): v for k, v in manifest["tags"].items()},
        gravity=build_metadata["gravity"] if gravity is not None else None,
    )

    rec["equilibrium"] = (equilibrium_report or "not checked").strip()
    symmetry_report_text = ""
    if symmetry_plane:
        symmetry_result = symmetry.check_symmetry(
            parsed=parsed, symmetry_plane=symmetry_plane, element_size=element_size,
        )
        symmetry_report_text = symmetry.symmetry_report(symmetry_result)

    print()
    print(frd_parser.build_summary(parsed, material, clean_stress_text=clean_stress_text,
                                  clean_result=clean_result))
    if equilibrium_report:
        print(equilibrium_report)
        print()
        run_layout.equilibrium_file(results_dir).write_text(
            equilibrium_report.lstrip("\n") + "\n", encoding="utf-8"
        )
    if symmetry_report_text:
        print(symmetry_report_text)
        print()
        run_layout.symmetry_file(results_dir).write_text(
            symmetry_report_text.lstrip("\n") + "\n", encoding="utf-8"
        )

    # ------------------------------------------------------------- validation
    spec = validation_spec
    exit_code = 0
    # Exit-code honesty: a check whose own banner says the result is not valid or
    # not trusted must not leave the exit code at 0. Informational banners
    # (approaching yield, a plastic result that yielded, solver NOTEs, a check that
    # could pair or determine nothing) do not change it. The tests use the very
    # same predicates as the banners, so banner and exit code cannot disagree.
    untrusted: list[str] = []
    if equilibrium.equilibrium_failed(equilibrium_report):
        # The words must fit the run: a displacement run has no applied load. Same text test as the
        # banner (equilibrium.is_displacement_report), so run.py takes no new input. This string is
        # also stored in rec["untrusted"], which run_summary.txt prints as its "Not trusted :" line
        # (no JSON file carries it: READ), so that line changes for a displacement run only.
        if equilibrium.is_displacement_report(equilibrium_report):
            untrusted.append("the equilibrium check failed (the reactions at the held DOFs do not "
                             "add up to zero)")
        else:
            untrusted.append("the equilibrium check failed (the applied load is not "
                             "reacted at the constraints)")
    if symmetry.symmetry_failed(symmetry_report_text):
        untrusted.append("the declared symmetry was not respected by the result")
    if frd_parser.yield_exceeded(parsed, material, clean_result):
        untrusted.append("the peak stress exceeds the yield strength of an elastic "
                         "material away from constraints (or no clean peak is "
                         "available), so the linear-elastic result is not valid")
    if frd_parser.yield_artefact(parsed, material, clean_result):
        log.warning("Yield exceeded in the whole-model peak only; the peak away from "
                    "constraints is below yield. Likely a boundary-condition artefact: "
                    "result kept, exit code unchanged (see the banner for both peaks "
                    "and their nodes).")
    if untrusted:
        for reason in untrusted:
            log.error("Result NOT TRUSTED: %s. The pipeline ran but the result must "
                      "not be relied on.", reason)
        exit_code = 2
    if plastic_result is not None and not plastic_result["passed"]:
        # A plastic result that is not valid (past the end of the hardening
        # curve, or with no plastic strain to judge by) is reported loudly,
        # written in full so it can be inspected, and signalled structurally
        # through the exit code, exactly like a failed validation.
        log.error(
            "The plastic result is not valid (state: %s). The pipeline ran but "
            "the result is not trusted.", plastic_result["state"],
        )
        exit_code = 2
    if spec:
        log.stage("--- Validation stage ---")
        case = str(spec.get("case", "")).lower()
        validators = {
            "cantilever_end_load": validation.validate_cantilever,
            "cantilever_udl": validation.validate_cantilever_udl,
            "nafems_le10": validation.validate_nafems_le10,
            "cantilever_large_deflection": validation.validate_cantilever_large_deflection,
            "bar_bilinear_plastic": validation.validate_bar_bilinear_plastic,
            "cantilever_plastic_increment": validation.validate_cantilever_plastic_increment,
            "bar_plastic_finite_strain": validation.validate_bar_plastic_finite_strain,
            "cantilever_plastic_large_deflection":
                plastic_ld_validation.validate_cantilever_plastic_large_deflection,
            "hanging_bar_self_weight": validation.validate_hanging_bar_self_weight,
            "cantilever_self_weight": validation.validate_cantilever_self_weight,
            "bar_prescribed_displacement":
                displacement_validation.validate_bar_prescribed_displacement,
        }
        if case not in validators:
            raise PipelineError(
                f"Validation case '{case}' is not implemented. Available cases: "
                f"{', '.join(sorted(validators))}."
            )
        # DEAD DEFENCE (kept on purpose): the four "case is only meaningful with <setting>" raises
        # below can no longer fire. The same rule is now made BEFORE any mesh or solver work by the
        # pre-solve check VALIDATION_CASE_NEEDS_ANALYSIS (solving.analysis_options.case_analysis_problem,
        # shared with headless setup), whose text also names the JSON form. These raises stay, byte for
        # byte, as a second line of defence and because tests read their text in this file.
        if case == "cantilever_large_deflection" and not analysis_options.nlgeom:
            raise PipelineError(
                "Validation case 'cantilever_large_deflection' is only meaningful "
                "with large deflection switched on. Add ANALYSIS = "
                '{"nlgeom": True} to this run\'s configuration, or choose a '
                "different validation case."
            )
        if case == "bar_bilinear_plastic" and not analysis_options.plasticity:
            raise PipelineError(
                "Validation case 'bar_bilinear_plastic' is only meaningful with "
                "plasticity switched on. Add ANALYSIS = "
                '{"plasticity": True} to this run\'s configuration, with a '
                "material that has a plasticity curve, or choose a different "
                "validation case."
            )
        if case == "cantilever_plastic_increment" and not analysis_options.plasticity:
            raise PipelineError(
                "Validation case 'cantilever_plastic_increment' is only "
                "meaningful with plasticity switched on. Add ANALYSIS = "
                '{"plasticity": True} to this run\'s configuration, with a '
                "material that has a plasticity curve, or choose a different "
                "validation case."
            )
        if case == "bar_plastic_finite_strain" and not (
            analysis_options.plasticity and analysis_options.nlgeom
        ):
            raise PipelineError(
                "Validation case 'bar_plastic_finite_strain' is only meaningful "
                "with BOTH plasticity and large deflection switched on. Add "
                'ANALYSIS = {"plasticity": True, "nlgeom": True} to this run\'s '
                "configuration, with a material that has a plasticity curve, or "
                "choose a different validation case."
            )
        # D12 (2026-10-05): the two EXISTING plastic validators (bar
        # bilinear and cantilever increment) compare against a
        # linear-geometry reference. A run with nlgeom on makes that
        # reference inapplicable - the validator itself reports
        # INCONCLUSIVE rather than being refused outright here, since the
        # run still solved and its other reported-only quantities remain
        # informative (D12.3). nlgeom is passed through analytical_spec
        # because these validator signatures take no AnalysisOptions
        # parameter of their own (see postprocessing/validation.py).
        if case in ("bar_bilinear_plastic", "cantilever_plastic_increment",
                    "bar_plastic_finite_strain"):
            spec = dict(spec)
            spec["nlgeom"] = bool(analysis_options.nlgeom)
            spec["plasticity"] = bool(analysis_options.plasticity)
        if case == "cantilever_plastic_increment":
            # The control force (always needed) and this run's own plastic
            # force (needed only for role="plastic") are read from THIS run's
            # own LOADS targeting the validation target - never hard-coded in
            # the VALIDATION block - by summing the y-component (direction 1,
            # the load axis this benchmark's station_plastic_increment uses)
            # of every force-type LOADS entry aimed at spec["target"].
            target_tag = str(spec["target"]).upper()
            this_force_y = sum(
                float(entry["vector"][1])
                for entry in loads
                if str(entry.get("target", "")).upper() == target_tag
                and str(entry.get("type", "")).lower() == "force"
            )
            spec = dict(spec)
            if spec.get("role") == "control":
                spec["control_force_n"] = this_force_y
            else:
                spec["plastic_force_n"] = this_force_y
                control_run_name = spec.get("control_run")
                if control_run_name:
                    control_run_config_path = run_layout.config_file(
                        run_layout.run_root(project_dir, str(control_run_name))
                    )
                    if control_run_config_path.is_file():
                        control_config = load_config_module(
                            control_run_config_path, "control_run_config"
                        )
                        control_loads = list(getattr(control_config, "LOADS", []))
                        spec["control_force_n"] = sum(
                            float(entry["vector"][1])
                            for entry in control_loads
                            if str(entry.get("target", "")).upper() == target_tag
                            and str(entry.get("type", "")).lower() == "force"
                        )
        if case == "cantilever_plastic_large_deflection":
            # nlgeom, plasticity, this run's force, the clamp DOFs and the twin's and control's own
            # configuration facts come from the run's own files (the twin and control run_config.py,
            # read here), never from the VALIDATION block. A missing sibling file leaves its key None,
            # which the validator answers with INCONCLUSIVE.
            spec = plastic_ld_validation.complete_spec(
                spec, constraints, loads, analysis_options.nlgeom, analysis_options.plasticity, project_dir)
        if case in GRAVITY_VALIDATION_CASES:
            # The self-weight validators read everything from the run itself: GRAVITY (through the
            # build metadata, with the held-node loads the corrected reaction needs), the
            # CONSTRAINTS (the same node sets as the equilibrium check) and the (empty) LOADS. The
            # VALIDATION block only names the case and, for the cantilever, the tip tag. The
            # pre-mesh refusal above guarantees gravity is set and LOADS is empty.
            spec = {"case": case, "target": spec.get("target"),
                    "gravity": build_metadata["gravity"],
                    "constraints": constraints, "loads": loads}
        if case == displacement_options.BAR_VALIDATION_CASE:
            # The closed form comes from the VALIDATION block's own numbers (delta, length, width,
            # height, youngs_modulus), never from CONSTRAINTS "value": the equilibrium check cannot see
            # a wrong value, and a validator that read it from there could not either. CONSTRAINTS
            # (only to find which node-DOFs are driven and held) and the empty LOADS come from the run.
            spec = {"case": case, **{k: spec[k] for k in displacement_options.BAR_VALIDATION_KEYS},
                    "constraints": constraints, "loads": loads}
        result = validators[case](
            parsed=parsed,
            node_sets=node_sets,
            analytical_spec=spec,
            material=material,
            project_dir=project_dir,
            run_dir=run_dir,
        )
        report = result.report()
        rec["validation"] = report.strip()
        run_layout.validation_file(results_dir).write_text(report, encoding="utf-8")
        if hasattr(result, "as_data"):
            # Structured, machine-readable result. Only the newer validators
            # provide as_data(); an existing validator writes nothing extra, so
            # its outputs stay byte-for-byte unchanged.
            run_layout.validation_report_file(results_dir).write_text(
                json.dumps(result.as_data(), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        print(report)
        if not result.passed:
            if getattr(result, "state", None) == "inconclusive":
                log.error("Validation INCONCLUSIVE. The pipeline ran but the result is not trusted.")
            else:
                log.error("Validation FAILED. The pipeline ran but the result is not trusted.")
            exit_code = 2
    else:
        log.info("No VALIDATION block in the run configuration; skipping validation.")

    log.stage("Run complete. Outputs in %s", results_dir)

    print("View the results:")
    print(f"  fea view {project_dir.name} {run_name} --results     "
          f"# deformed shape and stress contours")
    print(f"  fea view {project_dir.name} {run_name} --mesh        "
          f"# the mesh, with the boundary-condition groups")
    print(f"  fea view {project_dir.name} {run_name} --paraview    "
          f"# open in ParaView for detailed interrogation")
    print()

    # Last thing on screen, deliberately. A warning several screens up is a
    # warning nobody reads.
    for banner in (equilibrium.equilibrium_banner(equilibrium_report),
                   symmetry.symmetry_banner(symmetry_report_text),
                   frd_parser.yield_banner(parsed, material, clean_result)):
        if banner:
            rec.setdefault("banners", []).append(banner)
            print(banner)
            print()
    rec["untrusted"] = list(untrusted)
    if untrusted:
        print(f"  EXIT CODE 2 - RESULT NOT TRUSTED: {'; '.join(untrusted)}.")
        print()

    return exit_code


JSON_FLAG = "--json"


class _Parser(argparse.ArgumentParser):
    """argparse's own parser (same usage line, help, error text and exit code) that also keeps the
    text of its last usage error, for the --json body."""

    usage_error_text: str | None = None

    def error(self, message):
        self.usage_error_text = message
        super().error(message)


def build_parser(json_flag: bool = True) -> argparse.ArgumentParser:
    """The command line of run.py.

    --json is registered HIDDEN: it is in neither the usage line nor the help, so the human texts
    are the ones from before the flag existed, and a reader of the flags still finds it among the
    parser's actions. run.py itself never parses with it: argparse would take an abbreviation such as
    --js for it, which was and stays a usage error. The exact word is found by json_requested() and
    the command line is parsed without it by build_parser(json_flag=False), the parser of before."""
    parser = _Parser(description="Run one FEA analysis end to end.")
    parser.add_argument("project_dir", type=Path, help="Path to the project directory.")
    parser.add_argument("run_name", type=str, help="Run subdirectory name, e.g. run_01.")
    parser.add_argument("--no-vtu", action="store_true",
                        help="Skip the ParaView VTU export.")
    parser.add_argument("--verbose", action="store_true",
                        help="Print full detail to the terminal (raw solver output, "
                             "Gmsh progress, full warnings and tracebacks) instead of "
                             "routing it to the run's own log file only.")
    parser.add_argument("--no-report", action="store_true",
                        help="Do not write the HTML report after the run. By default "
                             "the report is written (the same one the menu's "
                             "'Generate report' makes) WITHOUT opening a browser.")
    parser.add_argument("--accept-resource-risk", action="append", default=[],
                        choices=list(resource_policy.OVERRIDABLE_REASONS), metavar="REASON",
                        help="Solve anyway after a resource stop, for THIS run only: "
                             "REASON is the stop you accept (memory_budget or node_ceiling). "
                             "Risk: the Mac may swap, slow down or crash. The override is "
                             "recorded in run_summary.txt and printed. The RAM minimum, the "
                             "time limit and the memory watchdog still apply.")
    if json_flag:
        parser.add_argument(JSON_FLAG, action="store_true", help=argparse.SUPPRESS)
    return parser


def json_requested(argv: list[str]) -> bool:
    """Whether --json was asked for: the exact word only (as for fea list / summary / check)."""
    return JSON_FLAG in argv


def _run_keywords(args: argparse.Namespace) -> dict:
    """The keywords run() is called with for a parsed command line."""
    return dict(
        project_dir=args.project_dir,
        run_name=args.run_name,
        export_vtu=not args.no_vtu,
        verbose=args.verbose,
        report=not args.no_report,
        accept_resource_risk=tuple(args.accept_resource_risk),
    )


def main(argv: list[str] | None = None) -> int:
    """The human command line: parse it, then run(). A stop or an error escapes to the caller (the
    process entry below prints it). --json is not served here: it needs the stdout of the whole
    process, so it belongs to the process entry (json_process) and is refused in an in-process call."""
    words = sys.argv[1:] if argv is None else list(argv)
    if json_requested(words):
        raise PipelineError(
            "--json is served by the run.py process itself (`python run.py ... --json` or "
            "`fea run ... --json`), which owns the process's stdout. main() called in process "
            "writes no JSON body.")
    args = build_parser(json_flag=False).parse_args(words)
    return run(**_run_keywords(args))


def _handled(call) -> tuple[int, BaseException | None]:
    """call() under the three handlers of the run.py process. Returns (its exit code, None) when it
    returns, or (the exit code, the exception) after the human text of a stop or an error was printed
    on stderr. Text and exit codes are the ones the process always gave; with --json they are printed
    all the same. A SystemExit (argparse) is not caught here."""
    try:
        return call(), None
    except ResourceStop as exc:
        # A clean stop by the resource policy: nothing is wrong with the model,
        # but the run was not (or could not be) completed within the limits.
        print(f"\n{'=' * 70}\nRESOURCE STOP - the run was NOT completed\n{'=' * 70}\n{exc}\n",
              file=sys.stderr)
        return EXIT_CODE_RESOURCE_STOP, exc
    except PipelineError as exc:
        print(f"\n{'=' * 70}\nPIPELINE ERROR\n{'=' * 70}\n{exc}\n", file=sys.stderr)
        # A named pre-solve check (O3.1): the message above is unchanged; the id is one extra line.
        if getattr(exc, "check_id", None):
            print(f"Check id: {exc.check_id}", file=sys.stderr)
        return 1, exc
    except Exception as exc:  # noqa: BLE001
        # The full traceback always goes to the log file (if one was opened
        # by this point); it is only ALSO printed to the terminal in verbose
        # mode - a hard failure must always be visible with at least a short
        # message, but the traceback body is exactly the kind of noisy
        # detail this project otherwise keeps off the terminal by default.
        log.info("UNEXPECTED ERROR - full traceback follows", exc_info=True)
        print(f"\n{'=' * 70}\nUNEXPECTED ERROR\n{'=' * 70}", file=sys.stderr)
        if "--verbose" in sys.argv:
            traceback.print_exc()
        else:
            print("See the run's own log file for the full traceback, or "
                  "re-run with --verbose.", file=sys.stderr)
        return 1, exc


# --------------------------------------------------------------------------- #
# --json (GM.1.2.b): ONE JSON object on stdout; the schema is the docstring of
# core.run_json.build_body
# --------------------------------------------------------------------------- #

def _record_facts(record: dict, at: dict) -> dict:
    """project, run, run_folder and summary_path as THIS call established them (see run(): the two
    marks are set by run() alone; nothing is taken from a path or from a file being present)."""
    return dict(project=record.get("project") or at["project"], run=record.get("run"),
                run_folder=record.get("_run_folder"), summary_path=record.get("_summary_path"))


def _outcome_body(record: dict, at: dict, code: int, exc: BaseException | None) -> dict:
    """The body for an outcome that came back through _handled: code is the exit code it gave, exc
    the exception it caught (None when run() returned).

    The status word belongs to the human phrase run() put in the record (the one table,
    postprocessing/run_summary.STATUS_WORD). It is never taken from the exit number. Only when the
    exception came before run() could set a phrase does the handler that caught it decide."""
    from postprocessing import run_summary

    if isinstance(exc, run_lock.RunLocked):
        # Another process writes into the run: this call started nothing and changed nothing, so
        # the body names the run and neither a run folder nor a summary of this command.
        return run_json.build_body(run_json.LOCKED, code, str(exc),
                                   project=record.get("project") or at["project"], run=record.get("run"))
    if exc is not None and at["stage"] == "existence" and isinstance(exc, PipelineError):
        text = str(exc) or type(exc).__name__
        if at["project"] is None:
            # The project folder itself is not there: no project was established, so the body names
            # none. The human text on stderr and the exit code are the ones of the missing run.
            return run_json.build_body(run_json.UNKNOWN_PROJECT, code,
                                       f"No project folder at {at['folder']} (not a directory). {text}")
        return run_json.build_body(run_json.UNKNOWN_RUN, code, text, project=at["project"])
    facts = _record_facts(record, at)
    phrase = record.get("status")
    if phrase is not None:
        word = run_summary.STATUS_WORD[phrase]
    else:
        word = run_json.RESOURCE_STOP if isinstance(exc, ResourceStop) else run_json.ERROR
    if exc is None:
        # G5.1.2.f: a modal run whose mode table was saved carries `modes` (the one reader
        # postprocessing.run_summary.modes_of_table, called by run._run_modal); every other body none.
        modal = record.get("modal_result") or {}
        modes = {"modes": modal["table"]} if modal.get("table") is not None else {}
        # G5.2.2.g: a buckling run whose factor table was saved carries `buckling` (the one builder
        # postprocessing.run_summary.buckling_block, called by run._run_buckling); every other body none.
        buckled = record.get("buckling_result") or {}
        if buckled.get("block") is not None:
            modes["buckling"] = buckled["block"]
        if word == run_json.OK:
            return run_json.build_body(word, code, "", **modes, **facts)
        reasons = [str(reason) for reason in record.get("untrusted") or []]
        return run_json.build_body(word, code, f"{phrase}: {'; '.join(reasons)}",
                                   untrusted_reasons=reasons, **modes, **facts)
    if word == run_json.RESOURCE_STOP:
        return run_json.build_body(word, code, str(exc) or type(exc).__name__,
                                   stop_reason=exc.reason, **facts)
    if isinstance(exc, PipelineError):
        message = str(exc) or type(exc).__name__
    else:
        message = f"UNEXPECTED ERROR: {type(exc).__name__}: {exc}"
    return run_json.build_body(word, code, message,
                               check_id=getattr(exc, "check_id", None) or None, **facts)


def json_body(argv: list[str]) -> dict:
    """The ONE body of `run.py <argv>` with --json, for every way the command ends short of an
    interrupt (Ctrl-C: no body is promised).

    Parses the command line, checks that the run exists, runs the analysis through run() with a
    record of THIS call, lets _handled print the human text of a stop or an error on stderr as without
    --json, and builds the body from that record and from the exception that was caught. No file is
    read back, so a summary left by an earlier run is never reported.

    This function does not move stdout (json_process does that for the process); it returns the body."""
    record: dict = {}
    at = {"stage": "parse", "project": None, "folder": None}
    parser = build_parser(json_flag=False)

    def call() -> int:
        args = parser.parse_args([word for word in argv if word != JSON_FLAG])
        project_dir = Path(args.project_dir).resolve()
        # A project is established only when its folder is there (run.py started directly takes any
        # path; through `fea` the project was resolved before): otherwise "project" stays null.
        at.update(stage="existence", folder=str(project_dir),
                  project=project_dir.name if project_dir.is_dir() else None)
        # The existence test run() itself makes first, made here too so that "no such run" is known
        # as a fact of its own (status unknown_run; unknown_project when the project folder is not
        # there) and is never read out of a message text.
        run_layout.require_existing_run(project_dir, args.run_name)
        at["stage"] = "run"
        return run(**_run_keywords(args), record=record)

    try:
        try:
            code, exc = _handled(call)
        except SystemExit as stop:
            if at["stage"] != "parse":
                return run_json.build_body(
                    run_json.ERROR, 1,
                    f"The run was ended by SystemExit({stop.code!r}) raised inside the pipeline.",
                    **_record_facts(record, at))
            # argparse: a usage error (its usage and error lines are on stderr) or --help
            return run_json.build_body(
                run_json.USAGE_ERROR, 2,
                parser.usage_error_text or "--help was given together with --json: the usage text "
                                           "was printed on stderr and nothing was run.")
        return _outcome_body(record, at, code, exc)
    except Exception as fault:  # noqa: BLE001 - the schema refused the body: say so, never guess a status
        return run_json.build_body(
            run_json.ERROR, 1,
            f"INTERNAL ERROR while building the --json body ({type(fault).__name__}: {fault}). "
            f"What the run itself did is in its run_summary.txt and on stderr, not in this body.",
            **_record_facts(record, at))


def _take_stdout():
    """For --json: keep a private copy of the real stdout and point descriptor 1 at stderr for the
    rest of the process. Returns the private copy (binary); only the JSON body is written to it.

    The move is made on the DESCRIPTOR, not only on sys.stdout: Python prints, the logging console
    handler, the solve ticker, child processes (the solver) and Gmsh's own C-level output with
    --verbose all write to descriptor 1, and all of it then lands on stderr."""
    # WINDOWS-UNTESTED [W-055]: os.dup/os.dup2 on descriptors 1 and 2 behave as on POSIX and a child process inherits the diverted descriptor 1 | RISK: MEDIUM | VERIFY: a Windows run of the real-process cases of tests/test_json_run_gm12b.py must show stdout == one JSON object and the solver text on stderr
    sys.stdout.flush()
    private = os.dup(1)                 # os.dup results are not inherited by child processes
    os.dup2(2, 1)
    sys.stdout = sys.stderr             # one Python stream, so the human text keeps its order
    return os.fdopen(private, "wb", closefd=True)


def json_process(argv: list[str]) -> int:
    """The whole `run.py ... --json` process: move stdout away first, run, and write the ONE body
    and a newline to the real stdout as the last act. Returns the exit code, which is the body's."""
    real_stdout = _take_stdout()
    body = json_body(argv)
    data = run_json.dumps(body).encode("ascii")
    sys.stderr.flush()
    real_stdout.write(data)
    real_stdout.flush()
    real_stdout.close()
    return body["exit_code"]


if __name__ == "__main__":
    if json_requested(sys.argv[1:]):
        sys.exit(json_process(sys.argv[1:]))
    sys.exit(_handled(main)[0])
