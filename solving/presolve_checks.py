"""
Named pre-solve checks (O3.1): the refusals run.py makes BEFORE any mesh or solver work, as one
ordered list of checks with stable ids.

check_presolve(...) takes the raw run inputs and returns EVERY failed check, each
FailedCheck(id, message, owner_feature), in the order run.py has always made them (the order of
the pipeline's own refusals: GRAVITY parse, SYMMETRY_PLANE, no constraints/loads, gravity pairing,
bar case, VALIDATION vs LOADS, MATERIAL, ANALYSIS parse, material vs ANALYSIS, density, unsupported
combinations, large-deflection case, validation case needs an ANALYSIS setting, VALIDATION block keys and values of
nafems_le10 and cantilever_plastic_increment). An empty list means every check passed.

require_presolve(...) is what run.py calls: it raises the FIRST failed check as PresolveRefusal
(a PipelineError, so every handler that catches PipelineError is unchanged) and otherwise returns
what the later stages need (parsed gravity, material, ANALYSIS options). str(exc) is the message
the legacy raise carried, byte for byte; the id travels as .check_id and the whole list as
.failed_checks.

The message of a check is the text of the rule function that already existed (gravity_problem,
analysis_problem, gravity_validation_branch, bar_validation_branch, unsupported_problems,
material_analysis_problem, load_material, require_density, check_validation_matches_loads,
refuse_bad_configuration, case_analysis_problem, validation_block_problem); there is no second copy of any text here. The id table below is the only
new contract. NO new refusal rule is made here.

Granularity: one id per branch where the rule function is split by branch (see the tables); one id
per function where it is not (MATERIAL_UNUSABLE, GRAVITY_MATERIAL_DENSITY, VALIDATION_LOAD_MISMATCH,
LD_VALIDATION_CONFIG, VALIDATION_CASE_NEEDS_ANALYSIS: one id for the four cases, the message names
the case and the setting) and for the joined displacement-combination message (DISPLACEMENT_COMBINATION:
the legacy raise joins up to five sentences into ONE message; splitting would change the text).

When a parse fails (GRAVITY, material, ANALYSIS), the checks that need its result are not evaluated;
the checks that do not need it still are. Evaluating all checks is new behaviour of the LIST only:
run.py still raises only the first, which is the one the legacy code raised, because the legacy code
stopped at the first. An unexpected (non-PipelineError) exception raised by a check is NOT hidden when
no check has failed before it (the legacy code would have crashed the same way); after a first failure
it is recorded as PRESOLVE_INTERNAL_ERROR so that it can never replace the legacy message. This holds
only because EVERY condition and action that can run after an earlier failure sits inside c.guard (an
earlier version evaluated the large-deflection condition outside it: a non-dict VALIDATION crashed there
and replaced the first message; fixed in round 2 and pinned by tests).

Dependency direction: run.py -> solving.presolve_checks -> solving siblings and core. Two lazy imports
(tagging.config_patch, postprocessing.plastic_ld_validation), exactly the two run.py already made.
Nothing imports this module except run.py. No CalculiX, gmsh or file access beyond the material file.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core.logging_setup import PipelineError
from core.materials import material_loader
from solving import displacement_options
from solving.validation_block_options import validation_block_problem
from solving.analysis_options import (
    AnalysisOptions,
    analysis_problem,
    case_analysis_problem,
    material_analysis_problem,
    parse_analysis,
    unsupported_problems,
)
from solving.gravity_options import (
    GravityOptions,
    gravity_problem,
    gravity_validation_branch,
    parse_gravity,
)

# --------------------------------------------------------------------------- #
# The id table: (id, owner feature), in the order the checks run. Ids are a contract: tests pin them.
# --------------------------------------------------------------------------- #

L1 = "L1 gravity"
L2 = "L2 prescribed displacement"
L2_BAR = "L2/O2 bar_prescribed_displacement case"
O1 = "O1 strain"
G2132 = "G2.13.2.a equilibrium moment"
EARLIER = "earlier (pre-O3 refusal)"

_GRAVITY_IDS = {
    "not_dict": "GRAVITY_NOT_DICT",
    "unknown_key": "GRAVITY_UNKNOWN_KEY",
    "direction_missing": "GRAVITY_DIRECTION_MISSING",
    "direction_invalid": "GRAVITY_DIRECTION_INVALID",
    "direction_zero": "GRAVITY_DIRECTION_ZERO",
    "direction_too_large": "GRAVITY_DIRECTION_TOO_LARGE",
    "g_invalid": "GRAVITY_G_INVALID",
}
_PAIRING_IDS = {
    "needs_gravity": "GRAVITY_CASE_NEEDS_GRAVITY",
    "with_loads": "GRAVITY_CASE_WITH_LOADS",
    "extra_keys": "GRAVITY_CASE_EXTRA_KEYS",
    "target_missing": "GRAVITY_CASE_TARGET_MISSING",
    "target_empty": "GRAVITY_CASE_TARGET_EMPTY",
    "non_gravity_case": "GRAVITY_WITH_NON_GRAVITY_CASE",
}
_BAR_IDS = {
    "valued_entry_count": "BAR_CASE_VALUED_ENTRY_COUNT",
    "dof_count": "BAR_CASE_DOF_COUNT",
    "unknown_keys": "BAR_CASE_UNKNOWN_KEYS",
    "missing_keys": "BAR_CASE_MISSING_KEYS",
    "not_finite": "BAR_CASE_NOT_FINITE",
    "delta_zero": "BAR_CASE_DELTA_ZERO",
    "not_positive": "BAR_CASE_NOT_POSITIVE",
}
_ANALYSIS_IDS = {
    "not_dict": "ANALYSIS_NOT_DICT",
    "unknown_key": "ANALYSIS_UNKNOWN_KEY",
    "nlgeom_not_bool": "ANALYSIS_NLGEOM_NOT_BOOL",
    "plasticity_not_bool": "ANALYSIS_PLASTICITY_NOT_BOOL",
    "strain_not_bool": "ANALYSIS_STRAIN_NOT_BOOL",
    "strain_with_plasticity": "ANALYSIS_STRAIN_WITH_PLASTICITY",
    "max_increments_invalid": "ANALYSIS_MAX_INCREMENTS_INVALID",
}
_MATERIAL_ANALYSIS_IDS = {
    "plastic_material_elastic_analysis": "MATERIAL_PLASTIC_ANALYSIS_ELASTIC",
    "plasticity_without_curve": "ANALYSIS_PLASTIC_MATERIAL_ELASTIC",
}
_UNSUPPORTED_IDS = {
    "displacement_combination": "DISPLACEMENT_COMBINATION",
    "gravity_with_nlgeom_or_plasticity": "GRAVITY_WITH_NLGEOM_OR_PLASTICITY",
    "gravity_with_pressure_load": "GRAVITY_WITH_PRESSURE_LOAD",
    "eccentric_force_with_pressure_load": "ECCENTRIC_FORCE_WITH_PRESSURE_LOAD",
    "nlgeom_unsupported_features": "NLGEOM_UNSUPPORTED_FEATURES",
    "plasticity_unsupported_features": "PLASTICITY_UNSUPPORTED_FEATURES",
}

CHECKS: tuple[tuple[str, str], ...] = (
    *((i, L1) for i in _GRAVITY_IDS.values()),
    ("SYMMETRY_PLANE_INVALID", EARLIER),
    ("NO_CONSTRAINTS_OR_LOADS", EARLIER),
    *((i, L1) for i in _PAIRING_IDS.values()),
    *((i, L2_BAR) for i in _BAR_IDS.values()),
    ("VALIDATION_LOAD_MISMATCH", EARLIER),
    ("MATERIAL_NOT_NAMED", EARLIER),
    ("MATERIAL_UNUSABLE", EARLIER),
    *((i, O1 if i == "ANALYSIS_STRAIN_WITH_PLASTICITY" else EARLIER) for i in _ANALYSIS_IDS.values()),
    *((i, EARLIER) for i in _MATERIAL_ANALYSIS_IDS.values()),
    ("GRAVITY_MATERIAL_DENSITY", L1),
    ("DISPLACEMENT_COMBINATION", L2),
    ("GRAVITY_WITH_NLGEOM_OR_PLASTICITY", L1),
    ("GRAVITY_WITH_PRESSURE_LOAD", L1),
    ("ECCENTRIC_FORCE_WITH_PRESSURE_LOAD", G2132),
    ("NLGEOM_UNSUPPORTED_FEATURES", EARLIER),
    ("PLASTICITY_UNSUPPORTED_FEATURES", EARLIER),
    ("LD_VALIDATION_CONFIG", EARLIER),
    ("VALIDATION_CASE_NEEDS_ANALYSIS", EARLIER),
    ("VALIDATION_BLOCK_INVALID", EARLIER),
)
"""Every check id the list can return, with its owner feature, in run order. PRESOLVE_INTERNAL_ERROR
(below) is not a check: it records a crash of a check that came after a first failure."""

INTERNAL_ERROR_ID = "PRESOLVE_INTERNAL_ERROR"
_OWNER = dict(CHECKS)
ALL_CHECK_IDS: tuple[str, ...] = tuple(i for i, _ in CHECKS)

PAIRING_SUFFIX = " Nothing was meshed or solved."
"""run.py appended this to the gravity-pairing and bar-case refusals; kept so the text is unchanged."""

LD_CASE = "cantilever_plastic_large_deflection"
"""Mirrors the case name run.py has always tested (plastic_ld_validation.CASE)."""


@dataclass(frozen=True)
class FailedCheck:
    """One failed pre-solve check."""

    id: str
    message: str
    owner_feature: str


@dataclass
class PresolveParsed:
    """What the later stages of run.py need, produced in the same order the legacy code did."""

    gravity: GravityOptions | None = None
    material: dict[str, Any] | None = None
    analysis: AnalysisOptions | None = None


class PresolveRefusal(PipelineError):
    """The first failed pre-solve check, raised by run.py. str(exc) is the legacy message."""

    def __init__(self, failed_checks: list[FailedCheck]):
        super().__init__(failed_checks[0].message)
        self.failed_checks = list(failed_checks)
        self.check_id = failed_checks[0].id


class _Collector:
    def __init__(self) -> None:
        self.failed: list[FailedCheck] = []

    def add(self, check_id: str, message: str) -> None:
        self.failed.append(FailedCheck(check_id, message, _OWNER[check_id]))

    def guard(self, fn, pipeline_error_id: str | None = None):
        """Run fn(); returns (ok, value). A PipelineError is recorded under pipeline_error_id (its text
        is the message). Anything else that is raised (a PipelineError with no id given, or any other
        exception) propagates when nothing has failed yet (legacy parity: the legacy code would have
        stopped the same way), else it is recorded as PRESOLVE_INTERNAL_ERROR and can never replace the
        first message. EVERY condition and action that can run after an earlier failure must be inside
        a guard (audited in BUILD_2.txt); a test pins it."""
        try:
            return True, fn()
        except PipelineError as exc:
            if pipeline_error_id is not None:
                self.add(pipeline_error_id, str(exc))
                return False, None
            if not self.failed:
                raise
            self.failed.append(FailedCheck(INTERNAL_ERROR_ID,
                                           f"{type(exc).__name__}: {exc}", "presolve_checks"))
            return False, None
        except Exception as exc:  # noqa: BLE001
            if not self.failed:
                raise
            self.failed.append(FailedCheck(INTERNAL_ERROR_ID,
                                           f"{type(exc).__name__}: {exc}", "presolve_checks"))
            return False, None


def _evaluate(*, constraints: Any, loads: Any, symmetry_plane: Any, gravity_spec: Any,
              validation_spec: Any, material_name: Any, analysis_spec: Any, on_gravity=None
              ) -> tuple[list[FailedCheck], PresolveParsed]:
    c = _Collector()
    parsed = PresolveParsed()

    # 1. GRAVITY parse (L1)
    if gravity_spec is not None:
        def _gravity():
            problem = gravity_problem(gravity_spec)
            if problem is not None:
                c.add(_GRAVITY_IDS[problem[0]], problem[1])
            else:
                parsed.gravity = parse_gravity(gravity_spec)
                if on_gravity is not None:
                    # the legacy code recorded the gravity in the run summary right after parsing it,
                    # before any later refusal or crash: same order here
                    on_gravity(parsed.gravity)
        c.guard(_gravity)

    # 2. SYMMETRY_PLANE: a misspelled plane used to fail only AFTER the solve
    def _plane():
        if not symmetry_plane:
            return
        from postprocessing import symmetry as _symmetry
        if not isinstance(symmetry_plane, str) or symmetry_plane not in _symmetry.PLANES:
            c.add("SYMMETRY_PLANE_INVALID",
                  f"SYMMETRY_PLANE {symmetry_plane!r} in run_config.py is not valid. It must be "
                  f"exactly one of {', '.join(sorted(_symmetry.PLANES))} (upper case). Nothing was "
                  f"meshed or solved.")
    c.guard(_plane)

    # 3. nothing to tag: neither constraints nor loads
    def _tags():
        if not {str(e["target"]).upper() for e in constraints + loads}:
            c.add("NO_CONSTRAINTS_OR_LOADS",
                  "The run configuration defines neither constraints nor loads.")
    c.guard(_tags)

    # 4. GRAVITY and VALIDATION pair only as the self-weight cases allow
    def _pairing():
        found = gravity_validation_branch(validation_spec, parsed.gravity, loads,
                                          gravity_key_present=gravity_spec is not None)
        if found is not None:
            c.add(_PAIRING_IDS[found[0]], found[1] + PAIRING_SUFFIX)
    c.guard(_pairing)

    # 5. the bar_prescribed_displacement case
    def _bar():
        found = displacement_options.bar_validation_branch(validation_spec, constraints)
        if found is not None:
            c.add(_BAR_IDS[found[0]], found[1] + PAIRING_SUFFIX)
    c.guard(_bar)

    # 6. VALIDATION must agree with LOADS (the same rule setup and copy-a-run use as a soft warning)
    def _mismatch():
        from tagging import config_patch
        message = config_patch.check_validation_matches_loads(loads, validation_spec)
        if message:
            c.add("VALIDATION_LOAD_MISMATCH", message)
    c.guard(_mismatch)

    # 7. MATERIAL named, then loaded
    material_ok = False
    if not isinstance(material_name, str) or not material_name:
        c.add("MATERIAL_NOT_NAMED",
              "run_config.py defines no MATERIAL (or MATERIAL is not a non-empty "
              "string) - add a line such as MATERIAL = \"ss304\".")
    else:
        def _load():
            nonlocal material_ok
            parsed.material = material_loader.load_material(material_name)
            material_ok = True
        c.guard(_load, "MATERIAL_UNUSABLE")

    # 8. ANALYSIS parse (earlier features; O1 strain)
    if analysis_spec is None:
        parsed.analysis = AnalysisOptions()
    else:
        def _analysis():
            problem = analysis_problem(analysis_spec)
            if problem is not None:
                c.add(_ANALYSIS_IDS[problem[0]], problem[1])
            else:
                parsed.analysis = parse_analysis(analysis_spec)
        c.guard(_analysis)
    analysis = parsed.analysis

    # 9. material and ANALYSIS must agree on plasticity
    if material_ok and analysis is not None:
        def _material_analysis():
            found = material_analysis_problem(analysis, material_name,
                                              material_loader.has_plasticity(parsed.material))
            if found is not None:
                c.add(_MATERIAL_ANALYSIS_IDS[found[0]], found[1])
        c.guard(_material_analysis)

    # 10. density, for gravity runs only
    if parsed.gravity is not None and material_ok:
        c.guard(lambda: material_loader.require_density(parsed.material), "GRAVITY_MATERIAL_DENSITY")

    # 11. unsupported combinations (L2 displacement, L1 gravity, large deflection, plasticity)
    if analysis is not None:
        def _unsupported():
            for branch, message in unsupported_problems(analysis, loads, symmetry_plane,
                                                        parsed.gravity, constraints):
                c.add(_UNSUPPORTED_IDS[branch], message)
        c.guard(_unsupported)

    # 12. the plasticity + large-deflection cantilever case. The CONDITION is inside the guard too: a
    # non-dict VALIDATION makes validation_spec.get raise, and after an earlier failure that must not
    # replace the first message.
    if analysis is not None:
        def _ld():
            if not (validation_spec and str(validation_spec.get("case", "")).lower() == LD_CASE):
                return
            from postprocessing import plastic_ld_validation as _ld_validation
            try:
                _ld_validation.refuse_bad_configuration(
                    validation_spec, constraints, loads, analysis.nlgeom, analysis.plasticity)
            except PipelineError as exc:
                c.add("LD_VALIDATION_CONFIG", str(exc))
        c.guard(_ld)

    # 13. a VALIDATION case that is only meaningful with an ANALYSIS setting on (run.py used to find
    # this only AFTER the solve). An absent ANALYSIS is AnalysisOptions() (settings off = missing); an
    # ANALYSIS that failed to parse (analysis is None) skips the check so only the parse problem shows.
    # Everything, the case lookup included, sits in the guard; a non-dict VALIDATION is skipped here
    # (earlier checks and step 12 deal with it as before).
    if analysis is not None:
        def _case_needs_analysis():
            if not isinstance(validation_spec, dict):
                return
            message = case_analysis_problem(validation_spec.get("case", ""), analysis)
            if message is not None:
                c.add("VALIDATION_CASE_NEEDS_ANALYSIS", message)
        c.guard(_case_needs_analysis)

    # 14. the VALIDATION block of nafems_le10 / cantilever_plastic_increment must carry the keys and
    # values its validator reads (a missing key or a zero reference used to fail only AFTER the solve).
    # Independent of ANALYSIS and of every earlier check; a non-dict VALIDATION is skipped here. What it
    # does not check (point near a node, slab vs mesh size, control run results) is in the module docs.
    def _block():
        message = validation_block_problem(validation_spec)
        if message is not None:
            c.add("VALIDATION_BLOCK_INVALID", message)
    c.guard(_block)

    return c.failed, parsed


def check_presolve(*, constraints: Any, loads: Any, symmetry_plane: Any = None,
                   gravity_spec: Any = None, validation_spec: Any = None,
                   material_name: Any = None, analysis_spec: Any = None) -> list[FailedCheck]:
    """Every failed pre-solve check, as FailedCheck(id, message, owner_feature), in run order.
    Empty list = all pass. The arguments are the raw values of run_config.py (CONSTRAINTS, LOADS,
    SYMMETRY_PLANE, GRAVITY, VALIDATION, MATERIAL, ANALYSIS); nothing is meshed or solved."""
    return _evaluate(constraints=constraints, loads=loads, symmetry_plane=symmetry_plane,
                     gravity_spec=gravity_spec, validation_spec=validation_spec,
                     material_name=material_name, analysis_spec=analysis_spec)[0]


def require_presolve(*, constraints: Any, loads: Any, symmetry_plane: Any = None,
                     gravity_spec: Any = None, validation_spec: Any = None,
                     material_name: Any = None, analysis_spec: Any = None,
                     on_gravity=None) -> PresolveParsed:
    """check_presolve, then raise PresolveRefusal for the first failed check; else return the parsed
    gravity, material and ANALYSIS options. on_gravity(gravity) is called with the parsed GRAVITY (when
    one parsed) BEFORE any raise (it is called inside _evaluate right after the parse), because the
    legacy code recorded it in the run summary before its later refusals and before any later crash."""
    failed, parsed = _evaluate(constraints=constraints, loads=loads, symmetry_plane=symmetry_plane,
                               gravity_spec=gravity_spec, validation_spec=validation_spec,
                               material_name=material_name, analysis_spec=analysis_spec,
                               on_gravity=on_gravity)
    if failed:
        raise PresolveRefusal(failed)
    return parsed
