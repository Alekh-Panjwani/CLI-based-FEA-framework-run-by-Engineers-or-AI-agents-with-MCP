"""
Increment selection and load-fraction lookup for the results viewer.

Maps a chosen increment number to the .sta row describing it, so the viewer
and report can show "increment N of M (load xx%)" without re-deriving the
solver's own bookkeeping - the .sta file (solving/solve_status.parse_sta)
is already this pipeline's one source of truth for what each increment's
cumulative time was.
"""

from pathlib import Path
from typing import Any

from core import pipeline_config as cfg, run_layout
from core.logging_setup import PipelineError
from solving.solve_status import parse_sta
from viewing import vtu_export


def resolve_increment(results_dir: Path, jobname: str,
                      requested: str | int) -> int:
    """
    The concrete increment number for "last" or an explicit int.

    Raises:
        PipelineError: naming the increments actually available, if an
            explicit increment has no matching .vtu, or if there is no
            .vtu at all for this jobname.
    """
    available = vtu_export.list_increments(results_dir, jobname)
    if not available:
        raise PipelineError(
            f"No .vtu file for jobname '{jobname}' in {run_layout.raw_of_results(results_dir)}."
        )
    if requested == "last":
        return available[-1]
    requested = int(requested)
    if requested not in available:
        raise PipelineError(
            f"Increment {requested} has no .vtu file for jobname '{jobname}'. "
            f"Available increments: {', '.join(str(n) for n in available)}"
        )
    return requested


def load_fraction(results_dir: Path, jobname: str, increment: int) -> float | None:
    """
    The fraction of the step's time period completed by the end of a given
    increment (tot_time / cfg.STEP_TIME_PERIOD, from the run's own .sta
    file's increment N-1 row, since .sta rows are 1-indexed to match
    CalculiX's own "inc" column). None if no .sta file exists or it has no
    matching row - never raises, since this is caption/display information,
    not something that should block a view.
    """
    sta_path = run_layout.sta_file(results_dir, jobname)
    if not sta_path.is_file():
        return None
    rows = parse_sta(sta_path)
    for row in rows:
        if row["inc"] == increment:
            return row["tot_time"] / cfg.STEP_TIME_PERIOD
    return None


def increment_caption(results_dir: Path, jobname: str, increment: int) -> str:
    """"increment N of M (load xx%)" - M is the highest increment with a
    .vtu file; the load percentage is omitted if no .sta row matches."""
    available = vtu_export.list_increments(results_dir, jobname)
    total = available[-1] if available else increment
    fraction = load_fraction(results_dir, jobname, increment)
    if fraction is None:
        return f"increment {increment} of {total}"
    return f"increment {increment} of {total} (load {fraction:.0%})"
