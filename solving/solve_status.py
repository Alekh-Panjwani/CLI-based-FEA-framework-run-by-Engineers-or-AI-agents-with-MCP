"""
Parsers for CalculiX's .sta and .cvg solver-status files.

Both are fixed-width-ish, whitespace-separated numeric tables that CalculiX
appends to as a solve progresses. Neither has a machine-friendly format of its
own - .cvg's own column header is even misspelled ("C0NVERGENCE") in every
CalculiX version checked so far - so both are parsed defensively: any line
that is not plainly a well-formed numeric row of the right width is ignored
rather than raising, since header/blank/malformed lines are expected and not
an error in themselves.

.sta: one row per CONVERGED increment - STEP INC ATT ITRS TOT_TIME STEP_TIME
INC_TIME (7 columns). Used by solving.solve_runner's completion gate to
confirm the full step time was actually reached, and by the nonlinear solve
report to summarise how a step actually proceeded.

.cvg: one row per ITERATION attempted (converged or not) - STEP INC ATT ITER
CONT.EL RESID.FORCE% CORR.DISP% RESID.FLUX% CORR.TEMP% (9 columns). Only the
last row's RESID.FORCE% and CORR.DISP% are currently consumed by this
pipeline (the nonlinear solve report), via parse_cvg()'s "iter"/"resid_force_pct"/
"corr_disp_pct" keys.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

_NUM = r"[-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?"


def parse_sta(path: Path) -> list[dict[str, Any]]:
    """
    Parse a CalculiX .sta file into one dict per converged increment.

    Returns:
        A list of dicts, each with: step, inc, att, itrs (all int), and
        tot_time, step_time, inc_time (all float). Empty if the file has no
        data rows (e.g. the solve never converged a single increment).
    """
    rows = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) == 7 and all(re.fullmatch(_NUM, p) for p in parts):
            v = [float(p) for p in parts]
            rows.append({"step": int(v[0]), "inc": int(v[1]), "att": int(v[2]),
                         "itrs": int(v[3]), "tot_time": v[4],
                         "step_time": v[5], "inc_time": v[6]})
    return rows


def parse_cvg(path: Path) -> list[dict[str, Any]]:
    """
    Parse a CalculiX .cvg file into one dict per iteration attempted.

    Returns:
        A list of dicts, each with: step, inc, att, iter (all int), and
        resid_force_pct, corr_disp_pct (both float). Empty if the file has
        no data rows (e.g. a single-increment linear solve, which has
        nothing to iterate on).
    """
    rows = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) >= 9 and all(re.fullmatch(_NUM, p) for p in parts[:9]):
            v = [float(p) for p in parts[:9]]
            rows.append({"step": int(v[0]), "inc": int(v[1]), "att": int(v[2]),
                         "iter": int(v[3]), "resid_force_pct": v[5],
                         "corr_disp_pct": v[6]})
    return rows


def build_solve_report(sta_rows: list[dict[str, Any]], cvg_rows: list[dict[str, Any]],
                       step_time_period: float) -> dict[str, Any]:
    """
    Summarise an nlgeom solve's .sta/.cvg rows into the nonlinear solve report.

    Called only for an nlgeom run, after the completion gate has already
    confirmed sta_rows is non-empty and reaches step_time_period - the
    "converged" field below is therefore always True when this is called
    from run.py's normal flow; it is still computed explicitly, not
    hardcoded, so this function gives an honest answer if ever called
    against a partial record directly (e.g. from a test).

    Args:
        sta_rows: Output of parse_sta() - one dict per converged increment.
        cvg_rows: Output of parse_cvg() - one dict per iteration attempted.
        step_time_period: The step's intended total time (cfg.STEP_TIME_PERIOD).

    Returns:
        A dict with: converged, increments, total_iterations,
        max_iterations_in_increment, cutbacks, smallest_increment,
        final_load_fraction, last_resid_force_pct, last_corr_disp_pct.
    """
    final_fraction = sta_rows[-1]["tot_time"] / step_time_period if sta_rows else 0.0
    return {
        "converged": bool(sta_rows) and final_fraction >= 1.0 - 1e-6,
        "increments": len(sta_rows),
        "total_iterations": sum(row["itrs"] for row in sta_rows),
        "max_iterations_in_increment": max((row["itrs"] for row in sta_rows), default=0),
        "cutbacks": sum(row["att"] - 1 for row in sta_rows),
        "smallest_increment": min((row["inc_time"] for row in sta_rows), default=None),
        "final_load_fraction": final_fraction,
        "last_resid_force_pct": cvg_rows[-1]["resid_force_pct"] if cvg_rows else None,
        "last_corr_disp_pct": cvg_rows[-1]["corr_disp_pct"] if cvg_rows else None,
    }


def solve_report_text(report: dict[str, Any]) -> str:
    """Plain-text 'NONLINEAR SOLVE' block for summary.txt and the console."""
    lines = [
        "",
        "NONLINEAR SOLVE",
        "-" * 60,
        f"Converged                  : {report['converged']}",
        f"Increments                 : {report['increments']}",
        f"Total iterations           : {report['total_iterations']}",
        f"Max iterations in an increment : {report['max_iterations_in_increment']}",
        f"Cutbacks                   : {report['cutbacks']}",
    ]
    if report["smallest_increment"] is not None:
        lines.append(f"Smallest increment         : {report['smallest_increment']:.6g}")
    lines.append(f"Final load fraction        : {report['final_load_fraction']:.2%}")
    if report["last_resid_force_pct"] is not None:
        lines.append(f"Last residual force        : {report['last_resid_force_pct']:.4g}%")
    if report["last_corr_disp_pct"] is not None:
        lines.append(f"Last displacement correction : {report['last_corr_disp_pct']:.4g}%")
    return "\n".join(lines)
