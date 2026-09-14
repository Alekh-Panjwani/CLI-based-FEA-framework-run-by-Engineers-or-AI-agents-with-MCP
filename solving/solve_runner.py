"""
CalculiX invocation.

pygccx provides a `Model.solve()` convenience method, but it neither captures
the solver's output nor inspects its exit status. CalculiX writes diagnostics to
standard output and, in several failure modes, exits with status zero anyway -
so a run can appear to succeed while having produced nothing usable, or having
produced results from a model the solver quietly modified.

This module therefore writes the input file with pygccx and then invokes the
solver itself, so that the full solver log is captured to disk and every known
failure signature is checked before any result is read.
"""

import os
import shutil
import subprocess
from pathlib import Path

from core import pipeline_config as cfg
from core.logging_setup import PipelineError, get_logger

log = get_logger(__name__)

_ERROR_MARKERS = ("*ERROR", "job finished with errors")
_WARNING_MARKERS = ("*WARNING",)

_BENIGN_WARNINGS = (
    "the minimum increment",
)
"""Warnings CalculiX emits on every well-formed linear-static run.

The minimum-increment message appears because pygccx writes the *STATIC time
increment line without an explicit minimum, so the solver substitutes its own.
It has no effect on a linear solve.

This list exists so that genuine warnings are not buried in noise the operator
learns to scroll past. Add to it only after confirming from the CalculiX
documentation that a message is genuinely inconsequential - every entry here is
a warning nobody will read again.
"""


def check_solver_available(ccx_path: str = cfg.CCX_PATH) -> str:
    """
    Confirm the CalculiX executable can be found and run.

    Returns:
        The resolved absolute path to the executable.

    Raises:
        PipelineError: If the executable is not on PATH and not at the given path.
    """
    resolved = shutil.which(ccx_path)
    if resolved is None and Path(ccx_path).is_file():
        resolved = str(Path(ccx_path).resolve())
    if resolved is None:
        raise PipelineError(
            f"CalculiX executable '{ccx_path}' was not found.\n"
            f"Install it with:\n"
            f"    brew install costerwi/calculix/calculix-ccx\n"
            f"or set the CCX_PATH environment variable to its full path."
        )
    log.info("CalculiX executable: %s", resolved)
    return resolved


def solve(model, working_dir: Path, jobname: str, num_threads: int = cfg.CCX_NUM_THREADS) -> Path:
    """
    Write the CalculiX input file and run the solver.

    Args:
        model: A fully assembled pygccx model.
        working_dir: Directory the solver runs in; all output lands here.
        jobname: Base filename for the job.
        num_threads: Value for OMP_NUM_THREADS.

    Returns:
        Path to the produced .frd result file.

    Raises:
        PipelineError: If the solver could not be run, exited non-zero, reported
            an error, or produced no result file.
    """
    working_dir = Path(working_dir)
    working_dir.mkdir(parents=True, exist_ok=True)

    ccx = check_solver_available(model.ccx_path)

    model.write_ccx_input_file()
    inp_path = working_dir / f"{jobname}.inp"
    if not inp_path.is_file():
        raise PipelineError(f"pygccx did not produce an input file at {inp_path}")
    log.info("CalculiX input written: %s (%d lines)",
             inp_path, len(inp_path.read_text(encoding="utf-8").splitlines()))

    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(num_threads)

    # Set explicitly rather than inherited. The equation solver is the layer
    # with the known race, so the pipeline controls it on every solve instead
    # of trusting that the right value happens to be exported in this shell.
    env["CCX_NPROC_EQUATION_SOLVER"] = str(cfg.CCX_EQUATION_SOLVER_THREADS)

    log.info(
        "Running CalculiX: %d assembly thread(s), %d equation-solver thread(s)",
        num_threads, cfg.CCX_EQUATION_SOLVER_THREADS,
    )
    completed = subprocess.run(
        [ccx, "-i", jobname],
        cwd=str(working_dir),
        env=env,
        capture_output=True,
        text=True,
    )

    solver_log = working_dir / f"{jobname}_solver.log"
    solver_log.write_text(
        f"command: {ccx} -i {jobname}\n"
        f"cwd: {working_dir}\n"
        f"exit status: {completed.returncode}\n"
        f"OMP_NUM_THREADS: {num_threads}\n"
        f"CCX_NPROC_EQUATION_SOLVER: {cfg.CCX_EQUATION_SOLVER_THREADS}\n"
        f"{'=' * 70}\nSTDOUT\n{'=' * 70}\n{completed.stdout}\n"
        f"{'=' * 70}\nSTDERR\n{'=' * 70}\n{completed.stderr}\n",
        encoding="utf-8",
    )
    log.info("Solver log written: %s", solver_log)

    combined = f"{completed.stdout}\n{completed.stderr}"

    if completed.returncode < 0:
        # A negative status means the operating system killed the process. On a
        # large model that is almost always memory exhaustion, and reporting it
        # as a solver error sends people looking in the wrong place.
        raise PipelineError(
            f"CalculiX was killed by the operating system (signal "
            f"{-completed.returncode}), rather than failing on its own.\n"
            f"On a large model this is almost always running out of memory.\n"
            f"\n"
            f"Reduce the mesh density - a larger element size in the run "
            f"configuration - or solve on a machine with more memory. The model "
            f"that was attempted is described at the top of {solver_log}."
        )

    if completed.returncode != 0:
        raise PipelineError(
            f"CalculiX exited with status {completed.returncode}. "
            f"See {solver_log} for the full output.\n"
            f"Last lines:\n" + "\n".join(combined.strip().splitlines()[-15:])
        )

    for marker in _ERROR_MARKERS:
        if marker.lower() in combined.lower():
            raise PipelineError(
                f"CalculiX reported '{marker}' despite exiting cleanly. This is a "
                f"failed solve, not a warning. See {solver_log}.\n"
                f"Relevant lines:\n"
                + "\n".join(
                    line for line in combined.splitlines() if marker.lower() in line.lower()
                )[:2000]
            )

    lines = combined.splitlines()
    warnings = []
    for index, line in enumerate(lines):
        if not any(m.lower() in line.lower() for m in _WARNING_MARKERS):
            continue
        # A CalculiX warning header is followed by its explanatory lines, so
        # check the block rather than the header alone.
        block = " ".join(lines[index:index + 6]).lower()
        if any(benign.lower() in block for benign in _BENIGN_WARNINGS):
            log.debug("Suppressed known-benign solver warning: %s", line.strip())
            continue
        warnings.append(line)

    if warnings:
        log.warning(
            "CalculiX emitted %d warning(s) that are not on the known-benign list. "
            "Read them before trusting this result:", len(warnings),
        )
        for line in warnings[:20]:
            log.warning("  %s", line.strip())

    frd_path = working_dir / f"{jobname}.frd"
    if not frd_path.is_file() or frd_path.stat().st_size == 0:
        raise PipelineError(
            f"CalculiX exited cleanly but produced no usable result file at {frd_path}. "
            f"See {solver_log}."
        )

    log.info("Solve complete. Results: %s (%.1f kB)", frd_path, frd_path.stat().st_size / 1024)
    return frd_path
