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

G5.1.2.a (the analysis type): the ANALYSIS parse lists EVERY problem of analysis_problems (for a
block without the new keys that is the one problem it always gave), and a run whose raw ANALYSIS is
modal (analysis_options.is_modal) is held against analysis_options.modal_problems, one id per
branch (_MODAL_IDS), right after the ANALYSIS parse and also when the parse failed. On a modal run
two static checks give way to the modal ids, because they would point the wrong way: check 3 (no
constraints and no loads: a modal run takes no load; MODAL_WITHOUT_SUPPORT says what it lacks) and
check 9 (a plastic material without "plasticity" on: MODAL_MATERIAL_PLASTIC). On a static run both
are unchanged.

G5.1.2.g (the modal validation case): right after the modal rules, analysis_options.modal_case_problems
is applied on every run whose VALIDATION names "modal_cantilever" (a static run too: then
MODAL_CASE_ON_STATIC_RUN), one id per branch (_MODAL_CASE_IDS). The face test of MODAL_CASE_SUPPORT is
made only when the caller hands the tag dimensions (tag_dims; run.py does, `fea presolve-check` does not,
and its PASSED note says the tags were not checked).

G5.2.2.a (the buckling type): the block rules of a buckling ANALYSIS have their own ids (in _ANALYSIS_IDS,
after the modal ones), and a run whose raw ANALYSIS is buckling (analysis_options.is_buckling) is held
against analysis_options.buckling_problems, one id per branch (_BUCKLING_IDS), right after the modal rules
and also when the parse failed. On a buckling run the static checks that would point the wrong way give
way: check 3 (BUCKLING_WITHOUT_LOAD and BUCKLING_WITHOUT_SUPPORT say what it lacks), 8c (the modal case:
BUCKLING_WITH_VALIDATION), 9 (a plastic material: BUCKLING_MATERIAL_PLASTIC), 12 and 13 (a validation case:
BUCKLING_WITH_VALIDATION); check 11 keeps only its rule of an eccentric force beside a pressure (gravity,
a prescribed displacement, nlgeom and plasticity are refused by the buckling ids in buckling words).

G5.2.2.b2 (an offset force on a buckling run): one more branch of buckling_problems, the last, with the id
BUCKLING_WITH_OFFSET_FORCE and its own owner feature. An offset force beside a pressure on a buckling run
gives both BUCKLING_WITH_OFFSET_FORCE (8b') and ECCENTRIC_FORCE_WITH_PRESSURE_LOAD (11), in that order.

G5.2.2.j (the buckling validation case): right after the modal case, analysis_options.buckling_case_problems
is applied on every run whose VALIDATION names "buckling_euler_column" (a static run too: then
BUCKLING_CASE_ON_STATIC_RUN; on a modal run it gives way to MODAL_WITH_VALIDATION), one id per branch
(_BUCKLING_CASE_IDS). Its face tests read tag_geometry, the tags of the run's manifest (run.py and `fea
presolve-check` hand them when the case is named); with none the case is refused (BUCKLING_CASE_GEOMETRY),
never passed unchecked.

G8.2.2.b (the load history): LAST, check 15, solving.history_options.history_problems on CURVES, HISTORY
and the "curve" of every entry and of GRAVITY, one id per branch (_HISTORY_IDS, owner G822B). It gives
nothing for a run without these names, so every other run is judged as before. The response place is
held against tag_names, the names of the run's tags (run.py and `fea presolve-check` read the manifest
when HISTORY names a response); with none it is refused as unchecked (HISTORY_RESPONSE_UNCHECKED). A
run that passes is still not solved: run.py ends it with history_options.NOT_BUILT_TEXT (not a check).

G8.2.2.c (a validation case that reads a run with a load history): check 14b, right after
VALIDATION_BLOCK_INVALID and before the load-history ids, VALIDATION_CONTROL_RUN_HAS_HISTORY (owner as
the other VALIDATION_* ids), one entry per line of sibling_history: the lines of
analysis_options.validation_sibling_history, which run.py and `fea presolve-check` read from the
run_config.py of each run the VALIDATION names for its validator (control_run, twin_run) and hand in.
No file is read here; None or [] gives nothing.

G7.1.2.a (a centrifugal load): check 1b, right after the GRAVITY parse, every problem of
solving.centrifugal_options.centrifugal_problems on the raw CENTRIFUGAL, one id per branch
(_CENTRIFUGAL_IDS, owner G712A); and check 10b, right after GRAVITY_MATERIAL_DENSITY, the material's
density on a run whose CENTRIFUGAL parsed (CENTRIFUGAL_MATERIAL_DENSITY,
centrifugal_options.require_material_density). Both give nothing for a run without CENTRIFUGAL, so
every other run is judged as before. A run that passes is still not solved: run.py ends it with
centrifugal_options.NOT_BUILT_TEXT (not a check).

G7.1.2.b (what a centrifugal load may stand with; forces, supports and GRAVITY are allowed): each
refused combination under its OWN id, all evaluated when the run's CENTRIFUGAL (raw) is not None,
also when the block itself is refused. Check 4b, right after the gravity pairing: a validation block
(CENTRIFUGAL_WITH_VALIDATION_CASE, analysis_options.centrifugal_validation_problem); 8b and 8b': the
modal and buckling rules get centrifugal_present (MODAL_WITH_CENTRIFUGAL right after
MODAL_WITH_GRAVITY, BUCKLING_WITH_CENTRIFUGAL right after BUCKLING_WITH_GRAVITY); check 11 gets
centrifugal_present (CENTRIFUGAL_WITH_PRESCRIBED_DISPLACEMENT, _WITH_NLGEOM, _WITH_PLASTICITY,
_WITH_PRESSURE_LOAD, _WITH_SYMMETRY_PLANE, right after the gravity ids); check 15 gets the raw
CENTRIFUGAL (HISTORY_WITH_CENTRIFUGAL, the last history id, owner G822B as every history id). On a
modal or a buckling run checks 4b and 11 are not handed the load: the type's own id refuses it, in
its own words. Owner of the other new ids: G712B (_G712B_IDS).

G7.2.2.a (local axes): check 1c, right after the CENTRIFUGAL parse, every problem of
solving.local_axes_options.local_axes_problems on the raw LOCAL_AXES, the "system" key of every CONSTRAINTS
and LOADS entry (the first check that reads a key of an entry) and, on a run with local axes, the raw
ANALYSIS, VALIDATION, CENTRIFUGAL, CURVES and HISTORY; one id per branch (_LOCAL_AXES_IDS, owner G722A). It
gives nothing for a run without LOCAL_AXES and without any "system", so every other run is judged as
before. A run that passes is still not solved: run.py ends it with local_axes_options.NOT_BUILT_TEXT (not
a check).

Granularity: one id per branch where the rule function is split by branch (see the tables); one id
per function where it is not (MATERIAL_UNUSABLE, GRAVITY_MATERIAL_DENSITY, VALIDATION_LOAD_MISMATCH,
CENTRIFUGAL_MATERIAL_DENSITY, LD_VALIDATION_CONFIG, VALIDATION_CASE_NEEDS_ANALYSIS: one id for the four
cases, the message names the case and the setting) and for the joined displacement-combination message
(DISPLACEMENT_COMBINATION: the legacy raise joins up to five sentences into ONE message; splitting would
change the text).

When a parse fails (GRAVITY, CENTRIFUGAL, material, ANALYSIS), the checks that need its result are not
evaluated; the checks that do not need it still are. Evaluating all checks is new behaviour of the LIST only:
run.py still raises only the first, which is the one the legacy code raised, because the legacy code
stopped at the first. An unexpected (non-PipelineError) exception raised by a check is NOT hidden when
no check has failed before it (the legacy code would have crashed the same way); after a first failure
it is recorded as PRESOLVE_INTERNAL_ERROR so that it can never replace the legacy message. This holds
only because EVERY condition and action that can run after an earlier failure sits inside c.guard (an
earlier version evaluated the large-deflection condition outside it: a non-dict VALIDATION crashed there
and replaced the first message; fixed in round 2 and pinned by tests).

Dependency direction: run.py -> solving.presolve_checks -> solving siblings and core. Two lazy imports
(tagging.config_patch, postprocessing.plastic_ld_validation), exactly the two run.py already made.
Imported by run.py and tools/presolve_check.py. No CalculiX, gmsh or file access beyond the material file.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core.logging_setup import PipelineError
from core.materials import material_loader
from solving import centrifugal_options, displacement_options, history_options, local_axes_options
from solving.validation_block_options import validation_block_problem
from solving.analysis_options import (
    AnalysisOptions,
    analysis_problem,
    analysis_problems,
    buckling_problems,
    buckling_case_problems,
    case_analysis_problem,
    centrifugal_validation_problem,
    is_buckling,
    is_modal,
    material_analysis_problem,
    modal_case_problems,
    modal_problems,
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
G512A = "G5.1.2.a modal analysis"
G512G = "G5.1.2.g modal validation case"
G522A = "G5.2.2.a buckling analysis"
G522B2 = "G5.2.2.b2 buckling offset force"
G522J = "G5.2.2.j buckling validation case"
G822B = "G8.2.2.b load history"
G712A = "G7.1.2.a centrifugal load"
G712B = "G7.1.2.b centrifugal load combinations"
G722A = "G7.2.2.a local axes"

_GRAVITY_IDS = {
    "not_dict": "GRAVITY_NOT_DICT",
    "unknown_key": "GRAVITY_UNKNOWN_KEY",
    "direction_missing": "GRAVITY_DIRECTION_MISSING",
    "direction_invalid": "GRAVITY_DIRECTION_INVALID",
    "direction_zero": "GRAVITY_DIRECTION_ZERO",
    "direction_too_large": "GRAVITY_DIRECTION_TOO_LARGE",
    "g_invalid": "GRAVITY_G_INVALID",
}
_CENTRIFUGAL_IDS = {
    "not_dict": "CENTRIFUGAL_NOT_DICT",
    "unknown_key": "CENTRIFUGAL_UNKNOWN_KEY",
    "speed_missing": "CENTRIFUGAL_SPEED_MISSING",
    "speed_invalid": "CENTRIFUGAL_SPEED_INVALID",
    "unit_missing": "CENTRIFUGAL_UNIT_MISSING",
    "unit_unknown": "CENTRIFUGAL_UNIT_UNKNOWN",
    "omega_too_large": "CENTRIFUGAL_OMEGA_TOO_LARGE",
    "omega_too_small": "CENTRIFUGAL_OMEGA_TOO_SMALL",
    "point_missing": "CENTRIFUGAL_POINT_MISSING",
    "point_invalid": "CENTRIFUGAL_POINT_INVALID",
    "direction_missing": "CENTRIFUGAL_DIRECTION_MISSING",
    "direction_invalid": "CENTRIFUGAL_DIRECTION_INVALID",
    "direction_zero": "CENTRIFUGAL_DIRECTION_ZERO",
}
"""G7.1.2.a: one id per branch of solving.centrifugal_options.centrifugal_problems (a centrifugal load)."""
_LOCAL_AXES_IDS = {
    "not_dict": "LOCAL_AXES_NOT_DICT",
    "empty": "LOCAL_AXES_EMPTY",
    "too_many": "LOCAL_AXES_TOO_MANY",
    "name_invalid": "LOCAL_AXES_NAME_INVALID",
    "name_repeated": "LOCAL_AXES_NAME_REPEATED",
    "system_not_dict": "LOCAL_AXES_SYSTEM_NOT_DICT",
    "type_missing": "LOCAL_AXES_TYPE_MISSING",
    "type_unknown": "LOCAL_AXES_TYPE_UNKNOWN",
    "unknown_key": "LOCAL_AXES_UNKNOWN_KEY",
    "key_missing": "LOCAL_AXES_KEY_MISSING",
    "vector_invalid": "LOCAL_AXES_VECTOR_INVALID",
    "direction_zero": "LOCAL_AXES_DIRECTION_ZERO",
    "directions_parallel": "LOCAL_AXES_DIRECTIONS_PARALLEL",
    "axis_zero": "LOCAL_AXES_AXIS_ZERO",
    "system_not_name": "LOCAL_AXES_SYSTEM_NOT_NAME",
    "system_unknown": "LOCAL_AXES_SYSTEM_UNKNOWN",
    "system_without_block": "LOCAL_AXES_SYSTEM_WITHOUT_BLOCK",
    "force_with_system": "LOCAL_AXES_FORCE_WITH_SYSTEM",
    "pressure_with_system": "LOCAL_AXES_PRESSURE_WITH_SYSTEM",
    "tag_two_systems": "LOCAL_AXES_TAG_TWO_SYSTEMS",
    "tag_mixed_global": "LOCAL_AXES_TAG_MIXED_GLOBAL",
    "force_on_local_tag": "LOCAL_AXES_FORCE_ON_LOCAL_TAG",
    "with_modal": "LOCAL_AXES_WITH_MODAL",
    "with_buckling": "LOCAL_AXES_WITH_BUCKLING",
    "with_nlgeom": "LOCAL_AXES_WITH_NLGEOM",
    "with_plasticity": "LOCAL_AXES_WITH_PLASTICITY",
    "with_history": "LOCAL_AXES_WITH_HISTORY",
    "with_validation": "LOCAL_AXES_WITH_VALIDATION",
    "with_centrifugal": "LOCAL_AXES_WITH_CENTRIFUGAL",
}
"""G7.2.2.a: one id per branch of solving.local_axes_options.local_axes_problems (local axes)."""
_PAIRING_IDS = {
    "needs_gravity": "GRAVITY_CASE_NEEDS_GRAVITY",
    "with_loads": "GRAVITY_CASE_WITH_LOADS",
    "extra_keys": "GRAVITY_CASE_EXTRA_KEYS",
    "target_missing": "GRAVITY_CASE_TARGET_MISSING",
    "target_empty": "GRAVITY_CASE_TARGET_EMPTY",
    "non_gravity_case": "GRAVITY_WITH_NON_GRAVITY_CASE",
}
_CENTRIFUGAL_CASE_IDS = {
    "centrifugal_with_validation_case": "CENTRIFUGAL_WITH_VALIDATION_CASE",
}
"""G7.1.2.b: the branch of analysis_options.centrifugal_validation_problem (check 4b)."""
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
    "type_unknown": "ANALYSIS_TYPE_UNKNOWN",
    "modes_without_modal": "ANALYSIS_MODES_WITHOUT_MODAL",
    "frequency_range_without_modal": "ANALYSIS_FREQUENCY_RANGE_WITHOUT_MODAL",
    "max_increments_with_modal": "ANALYSIS_MAX_INCREMENTS_WITH_MODAL",
    "modes_missing": "ANALYSIS_MODES_MISSING",
    "modes_invalid": "ANALYSIS_MODES_INVALID",
    "frequency_range_invalid": "ANALYSIS_FREQUENCY_RANGE_INVALID",
    "modal_with_nlgeom": "ANALYSIS_MODAL_WITH_NLGEOM",
    "modal_with_plasticity": "ANALYSIS_MODAL_WITH_PLASTICITY",
    "modal_with_strain": "ANALYSIS_MODAL_WITH_STRAIN",
    # G5.2.2.a: the block rules of a buckling ANALYSIS
    "max_increments_with_buckling": "ANALYSIS_MAX_INCREMENTS_WITH_BUCKLING",
    "buckling_modes_missing": "ANALYSIS_BUCKLING_MODES_MISSING",
    "buckling_modes_invalid": "ANALYSIS_BUCKLING_MODES_INVALID",
    "frequency_range_with_buckling": "ANALYSIS_FREQUENCY_RANGE_WITH_BUCKLING",
    "buckling_with_nlgeom": "ANALYSIS_BUCKLING_WITH_NLGEOM",
    "buckling_with_plasticity": "ANALYSIS_BUCKLING_WITH_PLASTICITY",
    "buckling_with_strain": "ANALYSIS_BUCKLING_WITH_STRAIN",
}
_G512A_ANALYSIS_IDS = {
    "ANALYSIS_TYPE_UNKNOWN", "ANALYSIS_MODES_WITHOUT_MODAL", "ANALYSIS_FREQUENCY_RANGE_WITHOUT_MODAL",
    "ANALYSIS_MAX_INCREMENTS_WITH_MODAL", "ANALYSIS_MODES_MISSING", "ANALYSIS_MODES_INVALID",
    "ANALYSIS_FREQUENCY_RANGE_INVALID", "ANALYSIS_MODAL_WITH_NLGEOM", "ANALYSIS_MODAL_WITH_PLASTICITY",
    "ANALYSIS_MODAL_WITH_STRAIN"}
"""The ANALYSIS ids G5.1.2.a added (their owner feature)."""
_G522A_ANALYSIS_IDS = {
    "ANALYSIS_MAX_INCREMENTS_WITH_BUCKLING", "ANALYSIS_BUCKLING_MODES_MISSING",
    "ANALYSIS_BUCKLING_MODES_INVALID", "ANALYSIS_FREQUENCY_RANGE_WITH_BUCKLING",
    "ANALYSIS_BUCKLING_WITH_NLGEOM", "ANALYSIS_BUCKLING_WITH_PLASTICITY", "ANALYSIS_BUCKLING_WITH_STRAIN"}
"""The ANALYSIS ids G5.2.2.a added (their owner feature)."""
_MODAL_IDS = {
    "modal_material_no_density": "MODAL_MATERIAL_NO_DENSITY",
    "modal_material_plastic": "MODAL_MATERIAL_PLASTIC",
    "modal_with_loads": "MODAL_WITH_LOADS",
    "modal_with_gravity": "MODAL_WITH_GRAVITY",
    # G7.1.2.b: a centrifugal load on a modal run (owner G712B)
    "modal_with_centrifugal": "MODAL_WITH_CENTRIFUGAL",
    "modal_with_prescribed_displacement": "MODAL_WITH_PRESCRIBED_DISPLACEMENT",
    "modal_with_symmetry_plane": "MODAL_WITH_SYMMETRY_PLANE",
    "modal_without_support": "MODAL_WITHOUT_SUPPORT",
    "modal_with_validation": "MODAL_WITH_VALIDATION",
}
_MODAL_CASE_IDS = {
    "modal_case_on_static_run": "MODAL_CASE_ON_STATIC_RUN",
    "modal_case_modes": "MODAL_CASE_MODES",
    "modal_case_range": "MODAL_CASE_RANGE",
    "modal_case_support": "MODAL_CASE_SUPPORT",
    "modal_case_keys": "MODAL_CASE_KEYS",
}
"""G5.1.2.g: one id per branch of analysis_options.modal_case_problems (the modal validation case)."""
_BUCKLING_IDS = {
    "buckling_material_plastic": "BUCKLING_MATERIAL_PLASTIC",
    "buckling_without_load": "BUCKLING_WITHOUT_LOAD",
    "buckling_with_prescribed_displacement": "BUCKLING_WITH_PRESCRIBED_DISPLACEMENT",
    "buckling_with_gravity": "BUCKLING_WITH_GRAVITY",
    # G7.1.2.b: a centrifugal load on a buckling run (owner G712B)
    "buckling_with_centrifugal": "BUCKLING_WITH_CENTRIFUGAL",
    "buckling_with_symmetry_plane": "BUCKLING_WITH_SYMMETRY_PLANE",
    "buckling_without_support": "BUCKLING_WITHOUT_SUPPORT",
    "buckling_with_validation": "BUCKLING_WITH_VALIDATION",
    # G5.2.2.b2: a force with an offset that is not zero (owner G522B2)
    "buckling_with_offset_force": "BUCKLING_WITH_OFFSET_FORCE",
}
"""G5.2.2.a: one id per branch of analysis_options.buckling_problems (a buckling run)."""
_G522B2_BUCKLING_IDS = {"BUCKLING_WITH_OFFSET_FORCE"}
"""The buckling id G5.2.2.b2 added (its owner feature)."""
_BUCKLING_CASE_IDS = {
    "buckling_case_on_static_run": "BUCKLING_CASE_ON_STATIC_RUN",
    "buckling_case_few_factors": "BUCKLING_CASE_FEW_FACTORS",
    "buckling_case_many_factors": "BUCKLING_CASE_MANY_FACTORS",
    "buckling_case_keys": "BUCKLING_CASE_KEYS",
    "buckling_case_support": "BUCKLING_CASE_SUPPORT",
    "buckling_case_load_count": "BUCKLING_CASE_LOAD_COUNT",
    "buckling_case_load_type": "BUCKLING_CASE_LOAD_TYPE",
    "buckling_case_force_size": "BUCKLING_CASE_FORCE_SIZE",
    "buckling_case_geometry": "BUCKLING_CASE_GEOMETRY",
    "buckling_case_not_face": "BUCKLING_CASE_NOT_FACE",
    "buckling_case_axis_length": "BUCKLING_CASE_AXIS_LENGTH",
    "buckling_case_face_size": "BUCKLING_CASE_FACE_SIZE",
    "buckling_case_face_normal": "BUCKLING_CASE_FACE_NORMAL",
    "buckling_case_force_axis": "BUCKLING_CASE_FORCE_AXIS",
    "buckling_case_tensile": "BUCKLING_CASE_TENSILE",
}
"""G5.2.2.j: one id per branch of analysis_options.buckling_case_problems (the buckling validation case)."""
_MATERIAL_ANALYSIS_IDS = {
    "plastic_material_elastic_analysis": "MATERIAL_PLASTIC_ANALYSIS_ELASTIC",
    "plasticity_without_curve": "ANALYSIS_PLASTIC_MATERIAL_ELASTIC",
}
_UNSUPPORTED_IDS = {
    "displacement_combination": "DISPLACEMENT_COMBINATION",
    "gravity_with_nlgeom_or_plasticity": "GRAVITY_WITH_NLGEOM_OR_PLASTICITY",
    "gravity_with_pressure_load": "GRAVITY_WITH_PRESSURE_LOAD",
    # G7.1.2.b: a centrifugal load on a static run (analysis_options._centrifugal_combination_problems)
    "centrifugal_with_prescribed_displacement": "CENTRIFUGAL_WITH_PRESCRIBED_DISPLACEMENT",
    "centrifugal_with_nlgeom": "CENTRIFUGAL_WITH_NLGEOM",
    "centrifugal_with_plasticity": "CENTRIFUGAL_WITH_PLASTICITY",
    "centrifugal_with_pressure_load": "CENTRIFUGAL_WITH_PRESSURE_LOAD",
    "centrifugal_with_symmetry_plane": "CENTRIFUGAL_WITH_SYMMETRY_PLANE",
    "eccentric_force_with_pressure_load": "ECCENTRIC_FORCE_WITH_PRESSURE_LOAD",
    "nlgeom_unsupported_features": "NLGEOM_UNSUPPORTED_FEATURES",
    "plasticity_unsupported_features": "PLASTICITY_UNSUPPORTED_FEATURES",
}
_HISTORY_IDS = {
    "curves_not_dict": "HISTORY_CURVES_NOT_DICT",
    "history_not_dict": "HISTORY_NOT_DICT",
    "history_unknown_key": "HISTORY_UNKNOWN_KEY",
    "history_key_missing": "HISTORY_KEY_MISSING",
    "curve_name_invalid": "HISTORY_CURVE_NAME_INVALID",
    "csv_not_stored": "HISTORY_CSV_NOT_STORED",
    "curve_refused": "HISTORY_CURVE_REFUSED",
    "curve_without_history": "HISTORY_CURVE_WITHOUT_HISTORY",
    "curve_on_support": "HISTORY_CURVE_ON_SUPPORT",
    "unknown_curve": "HISTORY_UNKNOWN_CURVE",
    "unused_curve": "HISTORY_UNUSED_CURVE",
    "history_without_curve": "HISTORY_WITHOUT_CURVE",
    "duration_invalid": "HISTORY_DURATION_INVALID",
    "output_count_invalid": "HISTORY_OUTPUT_COUNT_INVALID",
    "output_times_refused": "HISTORY_OUTPUT_TIMES_REFUSED",
    "response_invalid": "HISTORY_RESPONSE_INVALID",
    "response_unchecked": "HISTORY_RESPONSE_UNCHECKED",
    "with_analysis_type": "HISTORY_WITH_ANALYSIS_TYPE",
    "with_validation": "HISTORY_WITH_VALIDATION",
    "with_plasticity": "HISTORY_WITH_PLASTICITY",
    "with_nlgeom": "HISTORY_WITH_NLGEOM",
    "with_symmetry_plane": "HISTORY_WITH_SYMMETRY_PLANE",
    # G7.1.2.b: a load history beside a centrifugal load (owner G822B, as every history id)
    "with_centrifugal": "HISTORY_WITH_CENTRIFUGAL",
}
"""G8.2.2.b: one id per branch of solving.history_options.history_problems that a run_config.py can give
(every branch of history_options.BRANCHES but csv_relative, which only the set-up's CSV reading gives)."""
_G712B_IDS = {"CENTRIFUGAL_WITH_VALIDATION_CASE", "MODAL_WITH_CENTRIFUGAL", "BUCKLING_WITH_CENTRIFUGAL",
              "CENTRIFUGAL_WITH_PRESCRIBED_DISPLACEMENT", "CENTRIFUGAL_WITH_NLGEOM",
              "CENTRIFUGAL_WITH_PLASTICITY", "CENTRIFUGAL_WITH_PRESSURE_LOAD",
              "CENTRIFUGAL_WITH_SYMMETRY_PLANE"}
"""The ids G7.1.2.b added in the modal, buckling and combination tables and check 4b (their owner
feature). HISTORY_WITH_CENTRIFUGAL keeps owner G822B."""

CHECKS: tuple[tuple[str, str], ...] = (
    *((i, L1) for i in _GRAVITY_IDS.values()),
    *((i, G712A) for i in _CENTRIFUGAL_IDS.values()),
    *((i, G722A) for i in _LOCAL_AXES_IDS.values()),
    ("SYMMETRY_PLANE_INVALID", EARLIER),
    ("NO_CONSTRAINTS_OR_LOADS", EARLIER),
    *((i, L1) for i in _PAIRING_IDS.values()),
    *((i, G712B) for i in _CENTRIFUGAL_CASE_IDS.values()),
    *((i, L2_BAR) for i in _BAR_IDS.values()),
    ("VALIDATION_LOAD_MISMATCH", EARLIER),
    ("MATERIAL_NOT_NAMED", EARLIER),
    ("MATERIAL_UNUSABLE", EARLIER),
    *((i, O1 if i == "ANALYSIS_STRAIN_WITH_PLASTICITY" else G512A if i in _G512A_ANALYSIS_IDS
       else G522A if i in _G522A_ANALYSIS_IDS else EARLIER)
      for i in _ANALYSIS_IDS.values()),
    *((i, G712B if i in _G712B_IDS else G512A) for i in _MODAL_IDS.values()),
    *((i, G512G) for i in _MODAL_CASE_IDS.values()),
    *((i, G522B2 if i in _G522B2_BUCKLING_IDS else G712B if i in _G712B_IDS else G522A)
      for i in _BUCKLING_IDS.values()),
    *((i, G522J) for i in _BUCKLING_CASE_IDS.values()),
    *((i, EARLIER) for i in _MATERIAL_ANALYSIS_IDS.values()),
    ("GRAVITY_MATERIAL_DENSITY", L1),
    ("CENTRIFUGAL_MATERIAL_DENSITY", G712A),
    ("DISPLACEMENT_COMBINATION", L2),
    ("GRAVITY_WITH_NLGEOM_OR_PLASTICITY", L1),
    ("GRAVITY_WITH_PRESSURE_LOAD", L1),
    ("CENTRIFUGAL_WITH_PRESCRIBED_DISPLACEMENT", G712B),
    ("CENTRIFUGAL_WITH_NLGEOM", G712B),
    ("CENTRIFUGAL_WITH_PLASTICITY", G712B),
    ("CENTRIFUGAL_WITH_PRESSURE_LOAD", G712B),
    ("CENTRIFUGAL_WITH_SYMMETRY_PLANE", G712B),
    ("ECCENTRIC_FORCE_WITH_PRESSURE_LOAD", G2132),
    ("NLGEOM_UNSUPPORTED_FEATURES", EARLIER),
    ("PLASTICITY_UNSUPPORTED_FEATURES", EARLIER),
    ("LD_VALIDATION_CONFIG", EARLIER),
    ("VALIDATION_CASE_NEEDS_ANALYSIS", EARLIER),
    ("VALIDATION_BLOCK_INVALID", EARLIER),
    ("VALIDATION_CONTROL_RUN_HAS_HISTORY", EARLIER),
    *((i, G822B) for i in _HISTORY_IDS.values()),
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
    centrifugal: centrifugal_options.CentrifugalOptions | None = None
    """G7.1.2.a: the parsed CENTRIFUGAL, or None when the run has none (or it was refused)."""
    local_axes: local_axes_options.LocalAxesOptions | None = None
    """G7.2.2.a: the parsed LOCAL_AXES, or None when the run has none (or its block was refused)."""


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
              validation_spec: Any, material_name: Any, analysis_spec: Any, on_gravity=None,
              tag_dims: dict[str, int] | None = None,
              tag_geometry: dict[str, Any] | None = None, curves_spec: Any = None,
              history_spec: Any = None, tag_names: Any = None,
              sibling_history: Any = None,
              centrifugal_spec: Any = None,
              local_axes_spec: Any = None) -> tuple[list[FailedCheck], PresolveParsed]:
    c = _Collector()
    parsed = PresolveParsed()
    # G5.1.2.a: read from the RAW value, so the modal rules hold also when the block fails to parse
    modal = is_modal(analysis_spec)
    # G5.2.2.a: likewise for a buckling run
    buckling = is_buckling(analysis_spec)
    # G7.1.2.b: a centrifugal load is PRESENT when the raw CENTRIFUGAL is not None (also when the
    # block is refused, so every combination is named at once); on a modal or buckling run the
    # static rules (4b, 11) are not handed it: MODAL_/BUCKLING_WITH_CENTRIFUGAL refuse it there
    centrifugal_present = centrifugal_spec is not None
    centrifugal_static = centrifugal_present and not modal and not buckling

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

    # 1b. G7.1.2.a: CENTRIFUGAL parse, every problem of the block, each under its own id
    if centrifugal_spec is not None:
        def _centrifugal():
            problems = centrifugal_options.centrifugal_problems(centrifugal_spec)
            if problems:
                for branch, message in problems:
                    c.add(_CENTRIFUGAL_IDS[branch], message)
            else:
                parsed.centrifugal = centrifugal_options.parse_centrifugal(centrifugal_spec)
        c.guard(_centrifugal)

    # 1c. G7.2.2.a: local axes (the block, the "system" of every entry, the tag rules and what a run
    # with local axes may not stand with), every problem under its own id; nothing for a run without
    # LOCAL_AXES and without any "system"
    def _local_axes():
        problems = local_axes_options.local_axes_problems(
            local_axes_spec, constraints=constraints, loads=loads, analysis=analysis_spec,
            validation=validation_spec, centrifugal=centrifugal_spec, curves=curves_spec,
            history=history_spec)
        for branch, message in problems:
            c.add(_LOCAL_AXES_IDS[branch], message)
        if local_axes_spec is not None and not local_axes_options.block_problems(local_axes_spec):
            parsed.local_axes = local_axes_options.parse_local_axes(local_axes_spec)
    c.guard(_local_axes)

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

    # 3. nothing to tag: neither constraints nor loads (on a modal run it gives way to the modal ids:
    # a modal run takes no load, and MODAL_WITHOUT_SUPPORT names what it lacks; on a buckling run to
    # BUCKLING_WITHOUT_LOAD and BUCKLING_WITHOUT_SUPPORT)
    def _tags():
        if modal or buckling:
            return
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

    # 4b. G7.1.2.b: a centrifugal load takes no validation case (none judges a spinning body)
    if centrifugal_static:
        def _centrifugal_case():
            found = centrifugal_validation_problem(validation_spec)
            if found is not None:
                c.add(_CENTRIFUGAL_CASE_IDS[found[0]], found[1])
        c.guard(_centrifugal_case)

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

    # 8. ANALYSIS parse (earlier features; O1 strain; G5.1.2.a type, modes, frequency range): every
    # problem of the block, each under its own id
    if analysis_spec is None:
        parsed.analysis = AnalysisOptions()
    else:
        def _analysis():
            problems = analysis_problems(analysis_spec)
            if problems:
                for branch, message in problems:
                    c.add(_ANALYSIS_IDS[branch], message)
            else:
                parsed.analysis = parse_analysis(analysis_spec)
        c.guard(_analysis)
    analysis = parsed.analysis

    # 8b. G5.1.2.a: a modal run against the rest of its configuration (also when the parse failed)
    if modal:
        def _modal():
            material = parsed.material if material_ok else None
            for branch, message in modal_problems(
                    constraints=constraints, loads=loads, symmetry_plane=symmetry_plane,
                    gravity_present=gravity_spec is not None, validation=validation_spec,
                    material_name=material_name,
                    has_density=None if material is None else material_loader.DENSITY_KEY in material,
                    is_plastic=None if material is None else material_loader.has_plasticity(material),
                    centrifugal_present=centrifugal_present):
                c.add(_MODAL_IDS[branch], message)
        c.guard(_modal)

    # 8b'. G5.2.2.a: a buckling run against the rest of its configuration (also when the parse failed)
    if buckling:
        def _buckling():
            material = parsed.material if material_ok else None
            for branch, message in buckling_problems(
                    constraints=constraints, loads=loads, symmetry_plane=symmetry_plane,
                    gravity_present=gravity_spec is not None, validation=validation_spec,
                    material_name=material_name,
                    is_plastic=None if material is None else material_loader.has_plasticity(material),
                    centrifugal_present=centrifugal_present):
                c.add(_BUCKLING_IDS[branch], message)
        c.guard(_buckling)

    # 8c. G5.1.2.g: the modal validation case against the run (on a static run too: the case is then
    # refused; on a buckling run it gives way to BUCKLING_WITH_VALIDATION). Inside the guard, so a
    # non-dict VALIDATION or CONSTRAINTS can never replace a first message.
    def _modal_case():
        if buckling:
            return
        for branch, message in modal_case_problems(validation_spec, analysis_spec=analysis_spec,
                                                   constraints=constraints, tag_dims=tag_dims):
            c.add(_MODAL_CASE_IDS[branch], message)
    c.guard(_modal_case)

    # 8d. G5.2.2.j: the buckling validation case against the run (on a static run too: the case is
    # then refused; on a modal run it gives way to MODAL_WITH_VALIDATION). Inside the guard, so a
    # non-dict VALIDATION, CONSTRAINTS or LOADS can never replace a first message.
    def _buckling_case():
        if modal:
            return
        for branch, message in buckling_case_problems(validation_spec, analysis_spec=analysis_spec,
                                                      constraints=constraints, loads=loads,
                                                      geometry=tag_geometry):
            c.add(_BUCKLING_CASE_IDS[branch], message)
    c.guard(_buckling_case)

    # 9. material and ANALYSIS must agree on plasticity (on a modal run it gives way to
    # MODAL_MATERIAL_PLASTIC, on a buckling run to BUCKLING_MATERIAL_PLASTIC: neither tells the user to
    # switch plasticity on)
    if material_ok and analysis is not None and not modal and not buckling:
        def _material_analysis():
            found = material_analysis_problem(analysis, material_name,
                                              material_loader.has_plasticity(parsed.material))
            if found is not None:
                c.add(_MATERIAL_ANALYSIS_IDS[found[0]], found[1])
        c.guard(_material_analysis)

    # 10. density, for gravity runs only
    if parsed.gravity is not None and material_ok:
        c.guard(lambda: material_loader.require_density(parsed.material), "GRAVITY_MATERIAL_DENSITY")

    # 10b. G7.1.2.a: density, for a run whose CENTRIFUGAL parsed
    if parsed.centrifugal is not None and material_ok:
        c.guard(lambda: centrifugal_options.require_material_density(parsed.material),
                "CENTRIFUGAL_MATERIAL_DENSITY")

    # 11. unsupported combinations (L2 displacement, L1 gravity, large deflection, plasticity). On a
    # buckling run only the rule of an eccentric force beside a pressure is left (no gravity and no
    # constraints handed): the others are refused there by the buckling ids, in buckling words.
    # G7.1.2.b: a centrifugal load is handed on a static run only (centrifugal_static).
    if analysis is not None:
        def _unsupported():
            for branch, message in unsupported_problems(
                    analysis, loads, symmetry_plane,
                    None if buckling else parsed.gravity, None if buckling else constraints,
                    centrifugal_present=centrifugal_static):
                c.add(_UNSUPPORTED_IDS[branch], message)
        c.guard(_unsupported)

    # 12. the plasticity + large-deflection cantilever case. The CONDITION is inside the guard too: a
    # non-dict VALIDATION makes validation_spec.get raise, and after an earlier failure that must not
    # replace the first message. Not on a buckling run (BUCKLING_WITH_VALIDATION).
    if analysis is not None and not buckling:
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
    # (earlier checks and step 12 deal with it as before). Not on a buckling run (BUCKLING_WITH_VALIDATION:
    # the setting this check would ask for is refused on a buckling run).
    if analysis is not None and not buckling:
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

    # 14b. G8.2.2.c: a run the VALIDATION names for its validator to read (control_run, twin_run) has a
    # load history: its one final state is never read as the control. One entry per line handed in.
    def _sibling_history():
        for line in sibling_history or ():
            c.add("VALIDATION_CONTROL_RUN_HAS_HISTORY", line)
    c.guard(_sibling_history)

    # 15. G8.2.2.b: the load history (CURVES, HISTORY and the "curve" of every entry and of GRAVITY),
    # every problem of history_options.history_problems, each under its own id. It gives nothing for a
    # run without these names. Inside the guard, so a value it cannot read can never replace a first
    # message. G7.1.2.b: with the raw CENTRIFUGAL (HISTORY_WITH_CENTRIFUGAL, last).
    def _history():
        for branch, message in history_options.history_problems(
                curves=curves_spec, history=history_spec, loads=loads, constraints=constraints,
                gravity=gravity_spec, analysis=analysis_spec, validation=validation_spec,
                symmetry_plane=symmetry_plane, tag_names=tag_names, centrifugal=centrifugal_spec):
            c.add(_HISTORY_IDS[branch], message)
    c.guard(_history)

    return c.failed, parsed


def check_presolve(*, constraints: Any, loads: Any, symmetry_plane: Any = None,
                   gravity_spec: Any = None, validation_spec: Any = None,
                   material_name: Any = None, analysis_spec: Any = None,
                   tag_dims: dict[str, int] | None = None,
                   tag_geometry: dict[str, Any] | None = None, curves_spec: Any = None,
                   history_spec: Any = None, tag_names: Any = None,
                   sibling_history: Any = None, centrifugal_spec: Any = None,
                   local_axes_spec: Any = None) -> list[FailedCheck]:
    """Every failed pre-solve check, as FailedCheck(id, message, owner_feature), in run order.
    Empty list = all pass. The arguments are the raw values of run_config.py (CONSTRAINTS, LOADS,
    SYMMETRY_PLANE, GRAVITY, VALIDATION, MATERIAL, ANALYSIS); nothing is meshed or solved. tag_dims
    (G5.1.2.g, optional: tag NAME -> 2 face, 1 edge) lets MODAL_CASE_SUPPORT tell a face; None: not told.
    tag_geometry (G5.2.2.j, optional: the "tags" of the run's tag manifest, NAME -> entry) is what the
    BUCKLING_CASE_* face tests read; None: a run naming the buckling case is refused
    (BUCKLING_CASE_GEOMETRY). curves_spec, history_spec (G8.2.2.b): the raw CURVES and HISTORY;
    tag_names: the names of the run's tags, read for a HISTORY response place only (None: such a
    place is refused as unchecked). sibling_history (G8.2.2.c): the lines of
    analysis_options.validation_sibling_history (None or []: nothing to refuse). centrifugal_spec
    (G7.1.2.a): the raw CENTRIFUGAL (None: the run has none, nothing is checked). local_axes_spec
    (G7.2.2.a): the raw LOCAL_AXES (None: the run has none; a "system" of an entry is checked all the
    same)."""
    return _evaluate(constraints=constraints, loads=loads, symmetry_plane=symmetry_plane,
                     gravity_spec=gravity_spec, validation_spec=validation_spec,
                     material_name=material_name, analysis_spec=analysis_spec, tag_dims=tag_dims,
                     tag_geometry=tag_geometry, curves_spec=curves_spec, history_spec=history_spec,
                     tag_names=tag_names, sibling_history=sibling_history,
                     centrifugal_spec=centrifugal_spec, local_axes_spec=local_axes_spec)[0]


def require_presolve(*, constraints: Any, loads: Any, symmetry_plane: Any = None,
                     gravity_spec: Any = None, validation_spec: Any = None,
                     material_name: Any = None, analysis_spec: Any = None,
                     on_gravity=None, tag_dims: dict[str, int] | None = None,
                     tag_geometry: dict[str, Any] | None = None, curves_spec: Any = None,
                     history_spec: Any = None, tag_names: Any = None,
                     sibling_history: Any = None, centrifugal_spec: Any = None,
                     local_axes_spec: Any = None) -> PresolveParsed:
    """check_presolve, then raise PresolveRefusal for the first failed check; else return the parsed
    gravity, material and ANALYSIS options (and, G7.1.2.a, the parsed CENTRIFUGAL). on_gravity(gravity)
    is called with the parsed GRAVITY (when one parsed) BEFORE any raise (it is called inside _evaluate
    right after the parse), because the legacy code recorded it in the run summary before its later
    refusals and before any later crash. tag_dims, tag_geometry, curves_spec, history_spec, tag_names,
    sibling_history, centrifugal_spec, local_axes_spec: as check_presolve (G7.2.2.a: the parsed
    LOCAL_AXES is returned too)."""
    failed, parsed = _evaluate(constraints=constraints, loads=loads, symmetry_plane=symmetry_plane,
                               gravity_spec=gravity_spec, validation_spec=validation_spec,
                               material_name=material_name, analysis_spec=analysis_spec,
                               on_gravity=on_gravity, tag_dims=tag_dims, tag_geometry=tag_geometry,
                               curves_spec=curves_spec, history_spec=history_spec, tag_names=tag_names,
                               sibling_history=sibling_history, centrifugal_spec=centrifugal_spec,
                               local_axes_spec=local_axes_spec)
    if failed:
        raise PresolveRefusal(failed)
    return parsed
