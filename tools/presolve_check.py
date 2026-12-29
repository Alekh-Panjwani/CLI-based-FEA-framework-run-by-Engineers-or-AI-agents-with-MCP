"""
Pre-solve check of ONE run, as a terminal command (O3.1 "check only"). It solves nothing and WRITES NOTHING.

    fea presolve-check <project> <run> [--json]
    python -m tools.presolve_check projects/<project> <run> [--json]

It loads the run's run_config.py with core.config_loader (the one place a config is imported, no bytecode
written), reads CONSTRAINTS, LOADS, SYMMETRY_PLANE, GRAVITY, VALIDATION, MATERIAL and ANALYSIS exactly as
run.py does (run.py _run_core, "constraints = list(getattr(...))" onward) and calls
solving.presolve_checks.check_presolve, which returns EVERY failed check with its id. It never calls
run.py, never creates a folder, a log or a result. (Opening the material file and importing modules is all
it touches.)
G5.2.2.j (PLAN_AMENDMENT_A B1): when VALIDATION names the buckling case "buckling_euler_column", it also
reads the run's tag manifest (tagging.fingerprint.load_manifest) and hands its tags to check_presolve as
tag_geometry, as run.py does; a manifest that cannot be read hands none, and the case is then refused
with BUCKLING_CASE_GEOMETRY. Every other run reads nothing more than before.
G8.2.2.b: it also reads CURVES and HISTORY (the load history) as run.py does and hands them to
check_presolve (the HISTORY_* ids); when HISTORY names a response place it reads the names of the run's
tags from the manifest, as run.py does (a manifest that cannot be read hands none: the place is then
refused as unchecked, HISTORY_RESPONSE_UNCHECKED). A passing run with a load history is still not
solved by `fea run` in this version (solving.history_options.NOT_BUILT_TEXT).
G8.2.2.c: when VALIDATION names a run for its validator to read (control_run, twin_run), it reads that
run's CURVES and HISTORY as run.py does (solving.analysis_options.validation_sibling_history) and hands
the lines to check_presolve (VALIDATION_CONTROL_RUN_HAS_HISTORY). Every other run reads nothing more.
G8.2.2.b1: on a PASSED run that holds HISTORY, the note also carries the lines of
solving.history_options.curve_statements (the lines of the set-up read-back on curves that are not
solved whole: a table's points after the duration, a curve whose largest factor is never solved): the
PASSED note, then one space and the lines joined by one space. The text form prints them after the
PASSED line, one per line (handed over in process by check_run_with_statements, never split out of the
note). A NOTE only: no status word, no exit code and no key is added; they are computed inside the
guard that gives INTERNAL_ERROR, and a run without HISTORY never computes them.
G7.1.2.a: it also reads CENTRIFUGAL (a centrifugal load) as run.py does and hands it to check_presolve
(the CENTRIFUGAL_* ids). A passing run with a centrifugal load is still not solved by `fea run` in this
version (solving.centrifugal_options.NOT_BUILT_TEXT).
G7.2.2.a: it also reads LOCAL_AXES (named systems of local axes) as run.py does and hands it to
check_presolve (the LOCAL_AXES_* ids, which also read the "system" key of every CONSTRAINTS and LOADS
entry). A passing run with local axes is still not solved by `fea run` in this version
(solving.local_axes_options.NOT_BUILT_TEXT).

This is NOT `fea check` (that is the solver determinism check and is unchanged).

STATUS and EXIT CODE (four distinct outcomes; 2 is argparse's usage exit, as in the neighbouring commands):
  PRESOLVE_CHECKS_PASSED  0  no check failed. Says only that: the mesh, the tags, the element types and
                             the solver were NOT checked.
  PRESOLVE_CHECKS_FAILED  1  one or more checks failed; one line per check with its id.
  CONFIG_LOAD_ERROR       3  the run or its run_config.py could not be found, loaded or executed (missing
                             run or file, SyntaxError, NameError, old folder layout, a config value that
                             cannot be read as a list). Also, through `fea presolve-check`, a project that
                             is unknown, ambiguous or left out (the note carries the resolver's message;
                             cli.py passes it with the internal option --project-error, which makes this
                             tool print that result without loading anything). A run left out stays a
                             usage error, exit 2.
  INTERNAL_ERROR          4  an unexpected exception in this command or in a check. It is never reported
                             as a failed check. check_presolve records a crash that comes AFTER a first
                             failure as the id PRESOLVE_INTERNAL_ERROR; that entry is not listed among the
                             failed checks: the status becomes INTERNAL_ERROR and the genuine failed checks
                             stay in failed_checks.

--json prints ONE JSON object on stdout and nothing else (no banner; cli.py suppresses its banner for this
command when --json is given). Fields: command, project, run, status, exit_code,
failed_checks (list of {id, message, owner_feature}, in the order check_presolve returns them), note
(a sentence; the trace for INTERNAL_ERROR, the reason for CONFIG_LOAD_ERROR; on PASSED with a load
history the statements of G8.2.2.b1 after it).

A passing result is evidence only about what the checks cover (rulebook 5.2); it never says "OK" or "valid".
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core import run_layout  # noqa: E402
from core.config_loader import load_config_module  # noqa: E402
from solving import presolve_checks  # noqa: E402

COMMAND = "presolve-check"

PASSED = "PRESOLVE_CHECKS_PASSED"
FAILED = "PRESOLVE_CHECKS_FAILED"
CONFIG_LOAD_ERROR = "CONFIG_LOAD_ERROR"
INTERNAL_ERROR = "INTERNAL_ERROR"

EXIT_CODES = {PASSED: 0, FAILED: 1, CONFIG_LOAD_ERROR: 3, INTERNAL_ERROR: 4}

PASSED_NOTE = "pre-solve checks passed; mesh, tags, element types and solver were NOT checked"

USAGE = "Usage:  fea presolve-check <project> <run> [--json]"


def _result(project_dir: Path, run: str, status: str, failed: list[dict[str, str]], note: str
            ) -> dict[str, Any]:
    return {"command": COMMAND, "project": Path(project_dir).name, "run": run, "status": status,
            "exit_code": EXIT_CODES[status], "failed_checks": failed, "note": note}


def check_run(project_dir: Path, run: str) -> dict[str, Any]:
    """The result dict for one run. Never raises (an unexpected exception becomes INTERNAL_ERROR).
    Writes nothing."""
    return check_run_with_statements(project_dir, run)[0]


def check_run_with_statements(project_dir: Path, run: str) -> tuple[dict[str, Any], list[str]]:
    """(the result dict of check_run, the statements of G8.2.2.b1 its note carries: [] unless the
    status is PASSED and the run holds HISTORY). Never raises. Writes nothing."""
    project_dir = Path(project_dir)
    try:
        run_layout.require_existing_run(project_dir, run)
        run_dir = run_layout.run_root(project_dir, run)
        run_layout.require_current_layout(run_dir)
        config = load_config_module(run_layout.config_file(run_dir), "run_config")
        # the same reads run.py makes, in the same order
        constraints = list(getattr(config, "CONSTRAINTS", []))
        loads = list(getattr(config, "LOADS", []))
        symmetry_plane = getattr(config, "SYMMETRY_PLANE", None)
        validation_spec = getattr(config, "VALIDATION", None)
        gravity_spec = getattr(config, "GRAVITY", None)
        material_name = getattr(config, "MATERIAL", None)
        analysis_spec = getattr(config, "ANALYSIS", None)
        curves_spec = getattr(config, "CURVES", None)
        history_spec = getattr(config, "HISTORY", None)
        centrifugal_spec = getattr(config, "CENTRIFUGAL", None)
        local_axes_spec = getattr(config, "LOCAL_AXES", None)
    except (Exception, SystemExit) as exc:  # noqa: BLE001  (anything the config's own code does)
        return _result(project_dir, run, CONFIG_LOAD_ERROR, [],
                       f"run_config.py of {project_dir.name}/{run} could not be loaded: "
                       f"{type(exc).__name__}: {exc}"), []

    try:
        failed = presolve_checks.check_presolve(
            constraints=constraints, loads=loads, symmetry_plane=symmetry_plane,
            gravity_spec=gravity_spec, validation_spec=validation_spec,
            material_name=material_name, analysis_spec=analysis_spec,
            tag_geometry=_buckling_case_tags(run_dir, validation_spec),
            curves_spec=curves_spec, history_spec=history_spec,
            tag_names=_history_tag_names(run_dir, history_spec),
            sibling_history=_validation_sibling_history(project_dir, validation_spec),
            centrifugal_spec=centrifugal_spec, local_axes_spec=local_axes_spec)
        # G8.2.2.b1: only when no check failed (so history_problems gave none) and HISTORY is there
        statements = ([] if failed or history_spec is None else
                      _curve_statements(curves_spec, history_spec, loads, constraints, gravity_spec))
    except Exception:  # noqa: BLE001  (never a failed check: stop loudly with the trace)
        return _result(project_dir, run, INTERNAL_ERROR, [], traceback.format_exc()), []

    genuine = [{"id": f.id, "message": f.message, "owner_feature": f.owner_feature}
               for f in failed if f.id != presolve_checks.INTERNAL_ERROR_ID]
    crashed = [f for f in failed if f.id == presolve_checks.INTERNAL_ERROR_ID]
    if crashed:
        return _result(project_dir, run, INTERNAL_ERROR, genuine,
                       "a check crashed after an earlier failure (listed in failed_checks, if any): "
                       + "; ".join(f.message for f in crashed)), []
    if genuine:
        return _result(project_dir, run, FAILED, genuine,
                       f"{len(genuine)} pre-solve check(s) failed; mesh, tags, element types and solver "
                       f"were NOT checked"), []
    return _result(project_dir, run, PASSED, [], " ".join([PASSED_NOTE, *statements])), statements


def _curve_statements(curves_spec: Any, history_spec: Any, loads: list, constraints: list,
                      gravity_spec: Any) -> list[str]:
    """G8.2.2.b1: solving.history_options.curve_statements of the run's read-back (the same lines the
    set-up prints for these values). Called only for a run with HISTORY whose checks all passed."""
    from solving import history_options
    return history_options.curve_statements(history_options.readback(
        curves=curves_spec, history=history_spec, loads=loads, constraints=constraints, gravity=gravity_spec))


def _buckling_case_tags(run_dir: Path, validation_spec: Any) -> dict[str, Any] | None:
    """G5.2.2.j: the tags of the run's manifest when VALIDATION names the buckling case, else None (and
    None when the manifest cannot be read: the case is then refused with BUCKLING_CASE_GEOMETRY)."""
    from core.logging_setup import PipelineError
    from solving import analysis_options
    if not analysis_options.names_buckling_case(validation_spec):
        return None
    from tagging import fingerprint
    try:
        return fingerprint.load_manifest(run_layout.manifest_file(run_dir))["tags"]
    except PipelineError:
        return None


def _history_tag_names(run_dir: Path, history_spec: Any) -> list | None:
    """G8.2.2.b: the names of the tags of the run's manifest when HISTORY names a response place, else
    None (and None when the manifest cannot be read: the place is then refused as unchecked), as run.py
    reads them."""
    from core.logging_setup import PipelineError
    if not (isinstance(history_spec, dict) and "response" in history_spec):
        return None
    from tagging import fingerprint
    try:
        return list(fingerprint.load_manifest(run_layout.manifest_file(run_dir))["tags"])
    except PipelineError:
        return None


def _validation_sibling_history(project_dir: Path, validation_spec: Any) -> list:
    """G8.2.2.c: the lines of solving.analysis_options.validation_sibling_history (a run VALIDATION
    names for its validator that has a load history), as run.py reads them; [] for every other run."""
    from solving import analysis_options
    return analysis_options.validation_sibling_history(project_dir, validation_spec)


def format_text(result: dict[str, Any], statements: list[str] | tuple = ()) -> str:
    """The text form of a result; on PASSED the statements of G8.2.2.b1 (check_run_with_statements)
    follow the PASSED line, one per line."""
    lines = [f"fea presolve-check  {result['project']}/{result['run']}", f"status: {result['status']}"]
    for check in result["failed_checks"]:
        lines.append(f"  FAILED {check['id']}: {check['message']}")
    if result["status"] == PASSED:
        lines.append(PASSED_NOTE)
        lines.extend(statements)
    else:
        lines.append(result["note"])
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="presolve-check",
        description="Pre-solve checks of one run (solves nothing, writes nothing).")
    parser.add_argument("project_dir", type=Path, help="projects/<project>")
    parser.add_argument("run_name")
    parser.add_argument("--json", action="store_true", help="print the result as JSON only")
    parser.add_argument("--project-error", metavar="MESSAGE", default=None,
                        help="internal (used by `fea presolve-check`): report this project-resolution "
                             "failure as CONFIG_LOAD_ERROR instead of checking a run")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)  # exit code 2 on bad usage (argparse)
    if args.project_error is not None:
        result, statements = _result(args.project_dir, args.run_name, CONFIG_LOAD_ERROR, [],
                                     f"project could not be resolved: {args.project_error}"), []
    else:
        result, statements = check_run_with_statements(args.project_dir, args.run_name)
    print(json.dumps(result, indent=2) if args.json else format_text(result, statements))
    return result["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
