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
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core import pipeline_config as cfg, run_layout  # noqa: E402
from core.fs_safety import remove_tree  # noqa: E402
from core.logging_setup import PipelineError, get_logger, setup_logging  # noqa: E402
from postprocessing import frd_parser  # noqa: E402
from solving.solve_runner import check_solver_available  # noqa: E402

log = get_logger(__name__)

EXACT_TOLERANCE = 1e-12
"""A deterministic solver reproduces its own output exactly. Anything above
floating-point noise indicates non-determinism, not imprecision."""


def _solve_once(inp_path: Path, threads: int, trial: int, pin_solver: bool = True) -> dict:
    """Run CalculiX once on an existing input file in an isolated directory."""
    work_dir = inp_path.parent / f"_determinism_trial_{trial}"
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

    frd_path = run_layout.frd_file(work_dir, jobname)
    if not frd_path.is_file():
        raise PipelineError(f"Trial {trial} produced no result file.")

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
    """
    print(f"\n  {threads} thread(s), {trials} trials", end="", flush=True)

    reference = None
    max_deviation = 0.0
    magnitudes = []

    for trial in range(trials):
        result = _solve_once(inp_path, threads, trial, pin_solver=pin_solver)
        magnitudes.append(result["max_magnitude"])

        if reference is None:
            reference = result["displacement"]
        else:
            deviation = float(np.abs(result["displacement"] - reference).max())
            max_deviation = max(max_deviation, deviation)

        print("." if max_deviation <= EXACT_TOLERANCE else "X", end="", flush=True)

    deterministic = max_deviation <= EXACT_TOLERANCE
    spread = max(magnitudes) - min(magnitudes)

    print(f"  {'reproducible' if deterministic else 'NON-DETERMINISTIC'}")
    if not deterministic:
        print(f"      max nodal deviation between trials : {max_deviation:.6e} mm")
        print(f"      spread in peak displacement        : {spread:.6e} mm")
        print(f"      values seen: {', '.join(f'{m:.6g}' for m in sorted(set(magnitudes)))}")

    return {
        "threads": threads,
        "trials": trials,
        "deterministic": deterministic,
        "max_deviation": max_deviation,
        "magnitude_spread": spread,
        "magnitudes": magnitudes,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Test CalculiX solver determinism.")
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
    args = parser.parse_args(argv)

    setup_logging()
    import logging
    logging.getLogger("postprocessing.frd_parser").setLevel(logging.WARNING)

    results_dir = run_layout.results_dir(
        run_layout.require_existing_run(args.project_dir.resolve(), args.run_name))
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

    safe = [o["threads"] for o in outcomes if o["deterministic"]]
    unsafe = [o["threads"] for o in outcomes if not o["deterministic"]]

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
