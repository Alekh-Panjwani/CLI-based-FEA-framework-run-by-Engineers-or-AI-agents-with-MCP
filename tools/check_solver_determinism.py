"""
Solver determinism self-test.

WHY THIS EXISTS
---------------
A multi-threaded direct solver that contains a data race does not crash. It
returns a different answer each time it runs, exits with status zero, and logs
nothing. On the cantilever that is survivable, because the analytical
validation gate catches it. On a real part there is no closed-form answer to
compare against, so a race would corrupt results indefinitely and invisibly.

This test is the general guard. It solves the same CalculiX input repeatedly at
a given thread count and compares the displacement fields. A correct
deterministic solver reproduces its own result to the last bit; anything else
means the thread count in use is not safe on this machine.

Run it once after installation, and again after any CalculiX upgrade or
rebuild. It re-solves an existing .inp file, so no meshing is repeated and each
trial takes only as long as the solve.

USAGE
-----
    python -m tools.check_solver_determinism projects/beam_cantilever run_01
    python -m tools.check_solver_determinism projects/beam_cantilever run_01 --threads 4 --trials 10
    python -m tools.check_solver_determinism projects/beam_cantilever run_01 --sweep

`--sweep` tests 1, 2, 4 and 8 threads in turn and reports the highest count
that reproduced exactly, which is the highest count safe to use on this
machine.

MACHINE-READABLE OUTPUT (--json)
--------------------------------
    python -m tools.check_solver_determinism projects/beam_cantilever run_01 --json

With --json the whole run is quiet: every print of this tool and the logging console go to
STDERR, and STDOUT holds exactly ONE JSON object, written at the very end, on every exit path
(success, non-determinism, error, usage error, --help). Real CalculiX solves ARE run (this check is
not read-only): `fea check --json` is not a dry run.

Fields of the object (the status word is the single verdict; narrative is only in "message"):
    command            "check"
    status             "deterministic"     every tested thread count reproduced exactly; exit 0
                       "non_deterministic" at least one tested thread count did not; exit 2
                       "not_compared"      --trials below 2: no two results were compared, nothing is
                                           established; exit 0 (as without --json); "message" says so
                       "usage_error"       bad command line (argparse); exit 2
                       "error"             the check could not be completed (no run, no .inp, ccx not
                                           found, a trial failed, unexpected error), or the trials
                                           of a thread count agree on displacements that are not
                                           finite (also with --trials 1); exit 1
                       "help"              --help was asked; exit 0
                       "locked"            another live process holds the run (or its lock could not
                                           be checked): no solve was started, nothing was changed;
                                           "message" is the lock's line; exit 1
                       "not_static"        the run's run_config.py asks for an analysis type other
                                           than static (modal, or a word no door knows): refused
                                           before the lock and before any solve; "message" is the
                                           one line of solving.analysis_options.refuse_unless_static;
                                           exit 1 (G5.1.2.d1). A type that cannot be read is
                                           "error".
                       "load_history"      the run's run_config.py holds a load history (HISTORY or
                                           CURVES): refused at the same place as not_static, before
                                           the lock, the solver input and any solve; "message" is
                                           the one line of solving.analysis_options.history_line;
                                           exit 1 (G8.2.2.c)
                       (the wrapper `fea check` adds, with its own JSON and the same exit code as its
                       human text: "unknown_project", "usage_error", "no_solved_run", "ambiguous_run": exit 1)
    exit_code          the process exit code (same number as the shell sees)
    read_only          always false
    mode               "sweep" | "unpinned" | "pinned"  (sweep wins when both flags are given)
    pinned, sweep      booleans, the two flags as run
    describes_real_runs  present and false ONLY when --unpinned: those results do not describe how the
                       pipeline really solves
    project, run       names as given (null when not known)
    input              the .inp file name (null when not reached)
    solver             the ccx executable used (null when not reached)
    trials             solves requested per thread count
    results            one entry per thread count that was COMPLETED: {threads, trials, deterministic
                       (bool; null with --trials 1: nothing was compared), max_deviation,
                       magnitude_spread, magnitudes}. Non-finite numbers are
                       written as the strings "nan"/"inf"
    safe_threads, unsafe_threads   lists of thread counts (both empty with --trials 1)
    solves_run         number of CalculiX solves actually STARTED (int)
    trial_folders_left paths of _determinism_trial_* folders that EXIST on disk when the JSON is
                       written (measured with is_dir at that moment): none after a fully good check
                       (a good trial deletes its folder), the failed trial's folder after an error
    message            error / usage text, "" otherwise
    error              the error message (equal to "message"); present only when status is "error",
                       "usage_error" or "locked"

The body is built by core/check_json.py. A check process that leaves no such body (ended by a
signal) is answered by the safety net of `fea check --json` in cli.py.

THE RUN'S LOCK
--------------
The check holds the run's lock (core/run_lock.py, what = "check") from before its first trial folder
until its end: a second check, `fea run` and `fea view --report` on the run are refused meanwhile,
and a check on a run another process holds is refused. A check ended by a signal leaves the lock
file and the trial folder in flight; the next door replaces the stale lock.
"""

import argparse
import contextlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core import check_json, pipeline_config as cfg, run_layout, run_lock  # noqa: E402
from core.fs_safety import remove_tree  # noqa: E402
from core.logging_setup import PipelineError, get_logger, setup_logging  # noqa: E402
from postprocessing import frd_parser  # noqa: E402
from solving import analysis_options  # noqa: E402
from solving.solve_runner import check_solver_available  # noqa: E402

log = get_logger(__name__)

DOOR_CHECK = "the determinism check (Check solver determinism, fea check)"
"""The door's words in the one line of the guard (solving.analysis_options.refuse_unless_static):
a run whose ANALYSIS is not static is refused before the lock and before any solve (G5.1.2.d1)."""

# What the run has done so far, kept for the --json body (also when a trial raises half-way).
# Reset at the start of every main().
_TALLY = {"solves_started": 0, "results": []}

EXACT_TOLERANCE = 1e-12
"""A deterministic solver reproduces its own output exactly. Anything above
floating-point noise indicates non-determinism, not imprecision."""


def _deviation(reference: np.ndarray, field: np.ndarray) -> float:
    """
    Largest nodal difference between two displacement fields.

    A NaN is never the larger side of a comparison, so values that are not finite are judged
    here: infinity when the two fields differ in where or what they are not finite, or hold
    such values and differ elsewhere; 0.0 when such fields agree.
    """
    finite = np.isfinite(reference)
    if finite.all() and np.isfinite(field).all():
        return float(np.abs(field - reference).max())
    if reference.shape == field.shape and np.array_equal(finite, np.isfinite(field)) \
            and np.array_equal(reference[~finite], field[~finite], equal_nan=True) \
            and (np.abs(field[finite] - reference[finite]) <= EXACT_TOLERANCE).all():
        return 0.0
    return float("inf")


def _solve_once(inp_path: Path, threads: int, trial: int, pin_solver: bool = True) -> dict:
    """Run CalculiX once on an existing input file in an isolated directory."""
    work_dir = inp_path.parent / f"{run_layout.DETERMINISM_TRIAL_PREFIX}{trial}"
    if work_dir.exists():
        remove_tree(work_dir)
    work_dir.mkdir(parents=True)

    jobname = inp_path.stem
    shutil.copy(inp_path, work_dir / inp_path.name)

    # WINDOWS-UNTESTED [W-025]: tools/check_solver_determinism.py finds ccx with check_solver_available, the discovery function the main solve uses, at both places (before Prompt 17 it used its own shutil.which of the single CCX_PATH name, which ended in FileNotFoundError on Windows with only the folder of ccx_static.exe on PATH while the main solve found the build): verified headless on Windows Server 2025 and 2022 (T11, run 7): started with only that folder on PATH and no CCX_PATH the tool runs and prints the same executable as the main solve, and with no CalculiX anywhere it stops with the clear not-found message and exit 1 | RISK: MEDIUM | VERIFY: if a different Windows CalculiX build or a differently named executable is ever used, run python -m tools.check_solver_determinism <project_dir> <run_name> --threads 1 --trials 1 with only its folder on PATH and confirm it prints the same executable as the main solve
    ccx = check_solver_available(cfg.CCX_PATH)
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(threads)
    if pin_solver:
        env["CCX_NPROC_EQUATION_SOLVER"] = str(cfg.CCX_EQUATION_SOLVER_THREADS)
    else:
        env.pop("CCX_NPROC_EQUATION_SOLVER", None)

    completed = subprocess.run(
        [ccx, "-i", jobname],
        cwd=str(work_dir),
        env=env,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise PipelineError(
            f"Trial {trial} exited with status {completed.returncode}.\n"
            + "\n".join(completed.stdout.strip().splitlines()[-10:])
        )

    frd_path = run_layout.frd_in_raw(work_dir, jobname)
    if not frd_path.is_file():
        raise PipelineError(f"Trial {trial} produced no result file at {frd_path}.")

    parsed = frd_parser.parse_frd(frd_path)
    result = {
        "displacement": parsed["displacement"].copy(),
        "max_magnitude": float(parsed["disp_magnitude"].max()),
    }
    remove_tree(work_dir, best_effort=True)
    return result


def check_determinism(inp_path: Path, threads: int, trials: int, pin_solver: bool = True) -> dict:
    """
    Solve the same input `trials` times at `threads` threads and compare.

    Returns:
        Dictionary describing whether every trial agreed, and by how much they
        differed if not.

    Raises:
        PipelineError: If every trial agreed but the displacements are not finite.
    """
    print(f"\n  {threads} thread(s), {trials} trials", end="", flush=True)

    reference = None
    max_deviation = 0.0
    magnitudes = []

    for trial in range(trials):
        _TALLY["solves_started"] += 1
        result = _solve_once(inp_path, threads, trial, pin_solver=pin_solver)
        magnitudes.append(result["max_magnitude"])

        if reference is None:
            reference = result["displacement"]
        else:
            deviation = _deviation(reference, result["displacement"])
            max_deviation = max(max_deviation, deviation)

        print("." if max_deviation <= EXACT_TOLERANCE else "X", end="", flush=True)

    deterministic = max_deviation <= EXACT_TOLERANCE
    if deterministic and not np.isfinite(reference).all():
        print()
        raise PipelineError(
            f"The solver's displacements are not finite (NaN or infinity) at {threads} thread(s): "
            f"nothing can be established about determinism.")
    # max() and min() pass over a NaN or not by its place in the list
    spread = max(magnitudes) - min(magnitudes) if np.isfinite(magnitudes).all() else float("inf")

    if trials < 2:   # one solve: nothing was compared
        print("  one solve, not compared")
    else:
        print(f"  {'reproducible' if deterministic else 'NON-DETERMINISTIC'}")
    if not deterministic:
        print(f"      max nodal deviation between trials : {max_deviation:.6e} mm")
        print(f"      spread in peak displacement        : {spread:.6e} mm")
        print(f"      values seen: {', '.join(f'{m:.6g}' for m in sorted(set(magnitudes)))}")

    outcome = {
        "threads": threads,
        "trials": trials,
        "deterministic": None if trials < 2 else deterministic,   # None: nothing was compared
        "max_deviation": max_deviation,
        "magnitude_spread": spread,
        "magnitudes": magnitudes,
    }
    _TALLY["results"].append(outcome)
    return outcome


class _UsageError(Exception):
    """argparse refused the command line (--json mode only; the human mode keeps argparse's exit)."""


class _JsonParser(argparse.ArgumentParser):
    def error(self, message):
        raise _UsageError(message)


def _build_parser(parser_class=argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser = parser_class(description="Test CalculiX solver determinism.")
    parser.add_argument("project_dir", type=Path)
    parser.add_argument("run_name", type=str)
    parser.add_argument("--threads", type=int, default=None,
                        help="Thread count to test. Defaults to the pipeline setting.")
    parser.add_argument("--trials", type=int, default=6,
                        help="Solves per thread count. Default 6.")
    parser.add_argument("--sweep", action="store_true",
                        help="Test 1, 2, 4 and 8 threads and report the highest safe count.")
    parser.add_argument("--unpinned", action="store_true",
                        help="Leave the equation solver unpinned, reproducing the raw "
                             "SPOOLES defect. Diagnostic only - this is not how the "
                             "pipeline solves.")
    return parser


@contextlib.contextmanager
def _run_held(run_dir: Path):
    """The run's lock for the whole check: a job's own lock is adopted first (as run.py does)."""
    job_hold = run_lock.adopt_job(run_dir)
    try:
        with run_lock.held(run_dir, run_lock.WHAT_CHECK):
            yield
    finally:
        if job_hold is not None:
            run_lock.release(job_hold)


def _main_json(argv: list[str]) -> int:
    """The --json run: all prints and logging to stderr, ONE JSON object on the real stdout at the end."""
    real_stdout = sys.stdout
    _TALLY["solves_started"] = 0
    _TALLY["results"] = []
    ctx = {"project": None, "run": None, "input": None, "solver": None, "trials": None,
           "pinned": True, "sweep": False, "left": []}
    status, message, code = "error", "", 1
    try:
        with contextlib.redirect_stdout(sys.stderr):
            try:
                args = _build_parser(_JsonParser).parse_args([a for a in argv if a != "--json"])
                ctx.update(project=args.project_dir.name, run=args.run_name, trials=args.trials,
                           pinned=not args.unpinned, sweep=args.sweep)
                status, message, code = _check_body(args, ctx)
            except _UsageError as exc:
                status, message, code = "usage_error", str(exc), 2
            except SystemExit as exc:
                if exc.code not in (0, None):
                    raise
                status, message, code = "help", "", 0
            except run_lock.RunLocked as exc:
                status, message, code = "locked", str(exc), 1
            except analysis_options.NotStaticRun as exc:
                status, message, code = check_json.NOT_STATIC, str(exc), 1
            except analysis_options.HistoryRun as exc:      # G8.2.2.c
                status, message, code = check_json.LOAD_HISTORY, str(exc), 1
            except PipelineError as exc:
                status, message, code = "error", str(exc), 1
            except Exception as exc:  # the one JSON object must exist on every path
                status, message, code = "error", f"UNEXPECTED ERROR: {type(exc).__name__}: {exc}", 1
    finally:
        body = check_json.build_body(
            status, code, message, project=ctx["project"], run=ctx["run"], input_name=ctx["input"],
            solver=ctx["solver"], trials=ctx["trials"], pinned=ctx["pinned"], sweep=ctx["sweep"],
            results=list(_TALLY["results"]), solves_run=_TALLY["solves_started"],
            trial_folders_left=ctx["left"])
        real_stdout.write(check_json.dumps(body))
        real_stdout.flush()
    return code


def _check_body(args, ctx: dict) -> tuple[str, str, int]:
    """The --json counterpart of the checks and the loop of the human main (same order, same functions)."""
    setup_logging()  # inside the stderr redirect: the console handler binds to stderr
    import logging
    logging.getLogger("postprocessing.frd_parser").setLevel(logging.WARNING)

    run_dir = run_layout.require_existing_run(args.project_dir.resolve(), args.run_name)
    _refuse_unless_static(run_dir, args)
    with _run_held(run_dir):
        results_dir = run_layout.results_dir(run_dir)
        inp_files = run_layout.inp_files(results_dir)
        if not inp_files:
            raise PipelineError(
                f"No CalculiX input file in {results_dir}. Run the analysis once first.")
        inp_path = inp_files[0]
        ctx["input"] = inp_path.name
        try:
            ctx["solver"] = check_solver_available(cfg.CCX_PATH)
            thread_counts = [1, 2, 4, 8] if args.sweep else [args.threads or cfg.CCX_NUM_THREADS]
            for t in thread_counts:
                check_determinism(inp_path, t, args.trials, pin_solver=not args.unpinned)
        finally:   # measured while the run is still held: no other check can have made one
            ctx["left"] = sorted(str(p) for p in inp_path.parent.glob("_determinism_trial_*")
                                 if p.is_dir())
    unsafe = [r for r in _TALLY["results"] if r["deterministic"] is False]
    if unsafe:
        return "non_deterministic", "", 2
    if args.trials < 2:   # one solve per thread count: nothing was compared; exit code stays 0 as in human mode
        return ("not_compared", "Only one trial per thread count: no two results were compared, so nothing "
                "is established about determinism. Use --trials 2 or more.", 0)
    return "deterministic", "", 0


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--json" in raw:
        return _main_json(raw)
    parser = _build_parser()
    args = parser.parse_args(argv)

    setup_logging()
    import logging
    logging.getLogger("postprocessing.frd_parser").setLevel(logging.WARNING)

    run_dir = run_layout.require_existing_run(args.project_dir.resolve(), args.run_name)
    _refuse_unless_static(run_dir, args)
    with _run_held(run_dir):
        return _human_check(args, run_layout.results_dir(run_dir))


def _refuse_unless_static(run_dir: Path, args) -> None:
    """G5.1.2.d1: the guard of G5.1.2.d, right after the run is found and before its lock and any
    solve: NotStaticRun (the one line) for a run whose ANALYSIS is not static, the reader's
    PipelineError for a type that cannot be read."""
    analysis_options.refuse_unless_static(
        run_dir, DOOR_CHECK, f"{args.project_dir.resolve().name}/{args.run_name}")


def _human_check(args, results_dir: Path) -> int:
    """The human form of the check, from the solver input on; the caller holds the run's lock."""
    inp_files = run_layout.inp_files(results_dir)
    if not inp_files:
        raise PipelineError(
            f"No CalculiX input file in {results_dir}. Run the analysis once first."
        )
    inp_path = inp_files[0]

    print()
    print("=" * 68)
    print("SOLVER DETERMINISM SELF-TEST")
    print("=" * 68)
    print(f"Input      : {inp_path.name}")
    # WINDOWS-UNTESTED [W-025]: tools/check_solver_determinism.py finds ccx with check_solver_available, the discovery function the main solve uses, at both places (before Prompt 17 it used its own shutil.which of the single CCX_PATH name, which ended in FileNotFoundError on Windows with only the folder of ccx_static.exe on PATH while the main solve found the build): verified headless on Windows Server 2025 and 2022 (T11, run 7): started with only that folder on PATH and no CCX_PATH the tool runs and prints the same executable as the main solve, and with no CalculiX anywhere it stops with the clear not-found message and exit 1 | RISK: MEDIUM | VERIFY: if a different Windows CalculiX build or a differently named executable is ever used, run python -m tools.check_solver_determinism <project_dir> <run_name> --threads 1 --trials 1 with only its folder on PATH and confirm it prints the same executable as the main solve
    print(f"Solver     : {check_solver_available(cfg.CCX_PATH)}")
    print()
    print("A correct solver reproduces its own result exactly. Any variation")
    print("between identical runs is a data race, and a race produces wrong")
    print("answers silently - CalculiX will still exit cleanly.")

    pin_solver = not args.unpinned
    if pin_solver:
        print(f"Equation solver pinned to {cfg.CCX_EQUATION_SOLVER_THREADS} thread(s),")
        print("matching how the pipeline actually solves.")
    else:
        print("Equation solver UNPINNED - reproducing the raw defect, not the")
        print("pipeline's configuration. Results here do not describe real runs.")

    thread_counts = [1, 2, 4, 8] if args.sweep else [args.threads or cfg.CCX_NUM_THREADS]
    outcomes = [check_determinism(inp_path, t, args.trials, pin_solver=pin_solver)
                for t in thread_counts]

    safe = [o["threads"] for o in outcomes if o["deterministic"] is True]
    unsafe = [o["threads"] for o in outcomes if o["deterministic"] is False]

    print()
    print("=" * 68)
    if unsafe:
        print("RESULT: NON-DETERMINISTIC AT " +
              ", ".join(f"{t} thread(s)" for t in unsafe))
        print()
        print("Do not use those thread counts. Results produced with them cannot be")
        print("trusted, including any that happened to look correct.")
        if safe:
            print(f"\nHighest reproducible thread count on this machine: {max(safe)}")
            print(f"Set it with:  export CCX_NUM_THREADS={max(safe)}")
        else:
            print("\nNo tested thread count was reproducible. Investigate the CalculiX")
            print("build before relying on any result from it.")
        return 2

    if args.trials < 2:
        print(f"RESULT: not compared: one solve per thread count, at "
              f"{', '.join(str(o['threads']) for o in outcomes)} thread(s). "
              f"Nothing is established; use --trials 2 or more.")
    else:
        print(f"RESULT: reproducible at {', '.join(str(t) for t in safe)} thread(s)")
    print("=" * 68)
    print()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except PipelineError as exc:
        print(f"\n{'=' * 68}\nPIPELINE ERROR\n{'=' * 68}\n{exc}\n", file=sys.stderr)
        sys.exit(1)
