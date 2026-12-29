"""
Unit tests for the named pre-solve check list (O3.1, solving/presolve_checks.py).

What is checked: every check id is provoked once by a deliberate-failure config and reported with its id;
the ids are unique and stable (pinned, a new contract); several faults come back in the order run.py has
always checked them; the message of a check is the legacy text; run.py raises the first failed check as a
PipelineError subclass whose str() is that text, and the __main__ handler adds one "Check id:" line and
nothing else; the legacy inline checks are gone from run.py (no double firing); and none of it needs
CalculiX or gmsh.

Run with:
    python -m unittest tests.test_presolve_checks -v
"""

import contextlib
import copy
import inspect
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import run as run_module
from core.logging_setup import PipelineError
from core.materials import material_loader
from solving import presolve_checks as pc
from tests import _project_builder as beam

REPO = Path(__file__).resolve().parent.parent

PLAIN = {"target": "FIXED_END", "dof": [1, 2, 3]}
DRIVEN = {"target": "LOAD_FACE", "dof": [1], "value": 0.1}
FORCE = {"target": "LOAD_FACE", "type": "force", "vector": [0.0, -500.0, 0.0]}
PRESSURE = {"target": "LOAD_FACE", "type": "pressure", "magnitude": 1.0}
GRAV = {"direction": [0, 0, -1]}
BAR = {"case": "bar_prescribed_displacement", "delta": 0.1, "length": 400, "width": 20, "height": 20,
       "youngs_modulus": 193000}
LD = {"case": "cantilever_plastic_large_deflection", "role": "zzz"}
MODAL = {"type": "modal", "modes": 10}     # G5.1.2.a
BUCK = {"type": "buckling", "modes": 3}    # G5.2.2.a (needs a force or a pressure: the good FORCE stays)
# G5.2.2.j: the buckling validation case; its face tests read the tags of the run (tag_geometry, in the
# form of a tag manifest: the beam 400 x 20 x 20 mm, end faces of 400 mm^2 at x = 0 and x = 400)
EULER_CASE = {"case": "buckling_euler_column"}
EULER_FORCE = {"target": "LOAD_FACE", "type": "force", "vector": [-1000.0, 0.0, 0.0]}
# G7.1.2.a: a centrifugal load that passes every check (A1 of the plan's cases); cent(...) drops keys
CENT = {"speed": 3000, "unit": "rpm", "axis_point": [0, 10, 10], "axis_direction": [0, 0, 1]}


def cent(*dropped, **changes):
    """CENT without the keys `dropped`, with `changes` on top."""
    block = {key: value for key, value in CENT.items() if key not in dropped}
    block.update(changes)
    return block


def _face(centroid, normal, size=400.0, dim=2):
    return {"dim": dim, "members": [{"centroid": centroid, "size": size, "direction": normal}]}


EULER_TAGS = {"FIXED_END": _face([0.0, 10.0, 10.0], [-1.0, 0.0, 0.0]),
              "LOAD_FACE": _face([400.0, 10.0, 10.0], [1.0, 0.0, 0.0])}


def euler(**changes):
    """The changes that make good() the accepted buckling case, with changes on top."""
    base = dict(loads=[EULER_FORCE], analysis_spec={"type": "buckling", "modes": 4}, validation_spec=EULER_CASE,
                tag_geometry=EULER_TAGS)
    base.update(changes)
    return base


def good(**changes):
    """A configuration that passes every check (a plain cantilever, one force), with changes."""
    base = dict(constraints=[PLAIN], loads=[FORCE], symmetry_plane=None, gravity_spec=None,
                validation_spec=None, material_name="ss304", analysis_spec=None)
    base.update(copy.deepcopy(changes))
    return base


# G8.2.2.b: a load history that passes every check (a ramp on the one force); hist(...) changes it
RAMP = {"shape": "ramp", "end": 1}
HFORCE = dict(FORCE, curve="r")
HIST = {"duration": 1, "output_count": 4}


def hist(**changes):
    """The changes that give good() a load history that passes, with changes on top."""
    base = dict(loads=[HFORCE], curves_spec={"r": RAMP}, history_spec=HIST)
    base.update(changes)
    return base


def ids(**changes):
    return [f.id for f in pc.check_presolve(**good(**changes))]


# G7.2.2.a: local axes that pass every check (a rectangular and a cylindrical system, one support on the
# tag SIDE in the cylindrical one); la(...) changes it
RECT = {"type": "rectangular", "x_direction": [1, 1, 0], "xy_direction": [0, 1, 0]}
CYL = {"type": "cylindrical", "axis_point": [0, 10, 10], "axis_direction": [1, 0, 0]}
LAX = {"FRAME": RECT, "BORE": CYL}
SIDE = {"target": "SIDE", "dof": [1], "system": "BORE"}


def la(**changes):
    """The changes that give good() local axes that pass, with changes on top."""
    base = dict(local_axes_spec=LAX, constraints=[PLAIN, SIDE])
    base.update(changes)
    return base


def lax(name="FRAME", **system):
    """LAX with the system `name` replaced by `system` (None: left out), as local_axes_spec."""
    block = dict(LAX)
    block[name] = system.pop("spec") if "spec" in system else {**LAX.get(name, {}), **system}
    return dict(local_axes_spec=block)


# id -> (changes to the good configuration, ids expected FIRST). A single fault gives its own id first.
PROVOKE = {
    "GRAVITY_NOT_DICT": dict(gravity_spec=[1]),
    "GRAVITY_UNKNOWN_KEY": dict(gravity_spec={"direction": [0, 0, -1], "x": 1}),
    "GRAVITY_DIRECTION_MISSING": dict(gravity_spec={"g": 9810.0}),
    "GRAVITY_DIRECTION_INVALID": dict(gravity_spec={"direction": [0, 0]}),
    "GRAVITY_DIRECTION_ZERO": dict(gravity_spec={"direction": [0, 0, 0]}),
    "GRAVITY_DIRECTION_TOO_LARGE": dict(gravity_spec={"direction": [1e308, 1e308, 1e308]}),
    "GRAVITY_G_INVALID": dict(gravity_spec={"direction": [0, 0, -1], "g": -1}),
    # G7.1.2.a: the centrifugal load (solving.centrifugal_options.centrifugal_problems, one id per branch)
    "CENTRIFUGAL_NOT_DICT": dict(centrifugal_spec=[CENT]),
    "CENTRIFUGAL_UNKNOWN_KEY": dict(centrifugal_spec=cent(rpm=3000)),
    "CENTRIFUGAL_SPEED_MISSING": dict(centrifugal_spec=cent("speed")),
    "CENTRIFUGAL_SPEED_INVALID": dict(centrifugal_spec=cent(speed=0)),
    "CENTRIFUGAL_UNIT_MISSING": dict(centrifugal_spec=cent("unit")),
    "CENTRIFUGAL_UNIT_UNKNOWN": dict(centrifugal_spec=cent(unit="m/s")),
    "CENTRIFUGAL_OMEGA_TOO_LARGE": dict(centrifugal_spec=cent(speed=1e200, unit="rad/s")),
    "CENTRIFUGAL_OMEGA_TOO_SMALL": dict(centrifugal_spec=cent(speed=1e-200)),
    "CENTRIFUGAL_POINT_MISSING": dict(centrifugal_spec=cent("axis_point")),
    "CENTRIFUGAL_POINT_INVALID": dict(centrifugal_spec=cent(axis_point=[0, 10])),
    "CENTRIFUGAL_DIRECTION_MISSING": dict(centrifugal_spec=cent("axis_direction")),
    "CENTRIFUGAL_DIRECTION_INVALID": dict(centrifugal_spec=cent(axis_direction=[0, 0])),
    "CENTRIFUGAL_DIRECTION_ZERO": dict(centrifugal_spec=cent(axis_direction=[0, 0, 0])),
    # G7.2.2.a: local axes (solving.local_axes_options.local_axes_problems, one id per branch)
    "LOCAL_AXES_NOT_DICT": dict(local_axes_spec=[RECT]),
    "LOCAL_AXES_EMPTY": dict(local_axes_spec={}),
    "LOCAL_AXES_TOO_MANY": dict(local_axes_spec={f"S{i}": RECT for i in range(33)}),
    "LOCAL_AXES_NAME_INVALID": dict(local_axes_spec={"1FRAME": RECT}),
    "LOCAL_AXES_NAME_REPEATED": dict(local_axes_spec={"frame": RECT, "FRAME": RECT}),
    "LOCAL_AXES_SYSTEM_NOT_DICT": lax(spec=[1, 0, 0]),
    "LOCAL_AXES_TYPE_MISSING": lax(spec={"x_direction": [1, 0, 0], "xy_direction": [0, 1, 0]}),
    "LOCAL_AXES_TYPE_UNKNOWN": lax(type="spherical"),
    "LOCAL_AXES_UNKNOWN_KEY": lax(origin=[0, 0, 0]),
    "LOCAL_AXES_KEY_MISSING": lax(spec={"type": "rectangular", "x_direction": [1, 0, 0]}),
    "LOCAL_AXES_VECTOR_INVALID": lax(x_direction=[1, 0]),
    "LOCAL_AXES_DIRECTION_ZERO": lax(x_direction=[0, 0, 0]),
    "LOCAL_AXES_DIRECTIONS_PARALLEL": lax(x_direction=[1, 0, 0], xy_direction=[2, 0.001, 0]),
    "LOCAL_AXES_AXIS_ZERO": lax("BORE", axis_direction=[0, 0, 0]),
    "LOCAL_AXES_SYSTEM_NOT_NAME": la(constraints=[PLAIN, dict(SIDE, system=5)]),
    "LOCAL_AXES_SYSTEM_UNKNOWN": la(constraints=[PLAIN, dict(SIDE, system="NOPE")]),
    "LOCAL_AXES_SYSTEM_WITHOUT_BLOCK": la(local_axes_spec=None),
    "LOCAL_AXES_FORCE_WITH_SYSTEM": la(loads=[dict(FORCE, system="FRAME")]),
    "LOCAL_AXES_PRESSURE_WITH_SYSTEM": la(loads=[dict(PRESSURE, system="FRAME")]),
    "LOCAL_AXES_TAG_TWO_SYSTEMS": la(constraints=[PLAIN, SIDE, {"target": "SIDE", "dof": [2], "system": "FRAME"}]),
    "LOCAL_AXES_TAG_MIXED_GLOBAL": la(constraints=[PLAIN, SIDE, {"target": "SIDE", "dof": [2]}]),
    "LOCAL_AXES_FORCE_ON_LOCAL_TAG": la(constraints=[PLAIN, dict(SIDE, target="LOAD_FACE")]),
    "LOCAL_AXES_WITH_MODAL": la(analysis_spec=MODAL, loads=[]),
    "LOCAL_AXES_WITH_BUCKLING": la(analysis_spec=BUCK),
    "LOCAL_AXES_WITH_NLGEOM": la(analysis_spec={"nlgeom": True}),
    "LOCAL_AXES_WITH_PLASTICITY": la(material_name="benchmark_plastic", analysis_spec={"plasticity": True}),
    "LOCAL_AXES_WITH_HISTORY": la(**hist()),
    "LOCAL_AXES_WITH_VALIDATION": la(validation_spec={"case": "cantilever_end_load"}),
    "LOCAL_AXES_WITH_CENTRIFUGAL": la(centrifugal_spec=CENT),
    "SYMMETRY_PLANE_INVALID": dict(symmetry_plane="ab"),
    "NO_CONSTRAINTS_OR_LOADS": dict(constraints=[], loads=[]),
    "GRAVITY_CASE_NEEDS_GRAVITY": dict(loads=[], validation_spec={"case": "hanging_bar_self_weight"}),
    "GRAVITY_CASE_WITH_LOADS": dict(gravity_spec=GRAV, validation_spec={"case": "hanging_bar_self_weight"}),
    "GRAVITY_CASE_EXTRA_KEYS": dict(loads=[], gravity_spec=GRAV,
                                    validation_spec={"case": "hanging_bar_self_weight", "foo": 1}),
    "GRAVITY_CASE_TARGET_MISSING": dict(loads=[], gravity_spec=GRAV,
                                        validation_spec={"case": "cantilever_self_weight"}),
    "GRAVITY_CASE_TARGET_EMPTY": dict(loads=[], gravity_spec=GRAV,
                                      validation_spec={"case": "hanging_bar_self_weight", "target": ""}),
    "GRAVITY_WITH_NON_GRAVITY_CASE": dict(loads=[], gravity_spec=GRAV,
                                          validation_spec={"case": "cantilever_end_load"}),
    # G7.1.2.b: a centrifugal load with a validation block (check 4b)
    "CENTRIFUGAL_WITH_VALIDATION_CASE": dict(centrifugal_spec=CENT, validation_spec={"case": "cantilever_end_load"}),
    "BAR_CASE_VALUED_ENTRY_COUNT": dict(loads=[], validation_spec=BAR),
    "BAR_CASE_DOF_COUNT": dict(constraints=[PLAIN, {"target": "LOAD_FACE", "dof": [1, 2], "value": 0.1}],
                               loads=[], validation_spec=BAR),
    "BAR_CASE_UNKNOWN_KEYS": dict(constraints=[PLAIN, DRIVEN], loads=[],
                                  validation_spec={**BAR, "target": "X"}),
    "BAR_CASE_MISSING_KEYS": dict(constraints=[PLAIN, DRIVEN], loads=[],
                                  validation_spec={k: v for k, v in BAR.items() if k != "width"}),
    "BAR_CASE_NOT_FINITE": dict(constraints=[PLAIN, DRIVEN], loads=[],
                                validation_spec={**BAR, "width": float("nan")}),
    "BAR_CASE_DELTA_ZERO": dict(constraints=[PLAIN, DRIVEN], loads=[], validation_spec={**BAR, "delta": 0}),
    "BAR_CASE_NOT_POSITIVE": dict(constraints=[PLAIN, DRIVEN], loads=[],
                                  validation_spec={**BAR, "length": -1}),
    "VALIDATION_LOAD_MISMATCH": dict(validation_spec={"case": "cantilever_end_load",
                                                      "force": -100.0, "direction": 1}),
    "MATERIAL_NOT_NAMED": dict(material_name=None),
    "MATERIAL_UNUSABLE": dict(material_name="no_such_material"),
    "ANALYSIS_NOT_DICT": dict(analysis_spec=3),
    "ANALYSIS_UNKNOWN_KEY": dict(analysis_spec={"x": 1}),
    "ANALYSIS_NLGEOM_NOT_BOOL": dict(analysis_spec={"nlgeom": "y"}),
    "ANALYSIS_PLASTICITY_NOT_BOOL": dict(analysis_spec={"plasticity": "y"}),
    "ANALYSIS_STRAIN_NOT_BOOL": dict(analysis_spec={"strain": "y"}),
    "ANALYSIS_STRAIN_WITH_PLASTICITY": dict(material_name="benchmark_plastic",
                                            analysis_spec={"strain": True, "plasticity": True}),
    "ANALYSIS_MAX_INCREMENTS_INVALID": dict(analysis_spec={"max_increments": 0}),
    # G5.1.2.a: the analysis type (a modal run takes no load, hence loads=[] beside MODAL)
    # (G5.2.2.a: "buckling" is a known type now; "Buckling" is still refused: exact lower case)
    "ANALYSIS_TYPE_UNKNOWN": dict(analysis_spec={"type": "Buckling"}),
    "ANALYSIS_MODES_WITHOUT_MODAL": dict(analysis_spec={"modes": 10}),
    "ANALYSIS_FREQUENCY_RANGE_WITHOUT_MODAL": dict(analysis_spec={"frequency_range": [50, 2000]}),
    "ANALYSIS_MAX_INCREMENTS_WITH_MODAL": dict(loads=[], analysis_spec={**MODAL, "max_increments": 50}),
    "ANALYSIS_MODES_MISSING": dict(loads=[], analysis_spec={"type": "modal"}),
    "ANALYSIS_MODES_INVALID": dict(loads=[], analysis_spec={"type": "modal", "modes": 0}),
    "ANALYSIS_FREQUENCY_RANGE_INVALID": dict(loads=[], analysis_spec={**MODAL, "frequency_range": [2000, 50]}),
    "ANALYSIS_MODAL_WITH_NLGEOM": dict(loads=[], analysis_spec={**MODAL, "nlgeom": True}),
    "ANALYSIS_MODAL_WITH_PLASTICITY": dict(loads=[], analysis_spec={**MODAL, "plasticity": True}),
    "ANALYSIS_MODAL_WITH_STRAIN": dict(loads=[], analysis_spec={**MODAL, "strain": True}),
    # G5.2.2.a: the block rules of a buckling ANALYSIS
    "ANALYSIS_MAX_INCREMENTS_WITH_BUCKLING": dict(analysis_spec={**BUCK, "max_increments": 50}),
    "ANALYSIS_BUCKLING_MODES_MISSING": dict(analysis_spec={"type": "buckling"}),
    "ANALYSIS_BUCKLING_MODES_INVALID": dict(analysis_spec={"type": "buckling", "modes": 0}),
    "ANALYSIS_FREQUENCY_RANGE_WITH_BUCKLING": dict(analysis_spec={**BUCK, "frequency_range": [50, 2000]}),
    "ANALYSIS_BUCKLING_WITH_NLGEOM": dict(analysis_spec={**BUCK, "nlgeom": True}),
    "ANALYSIS_BUCKLING_WITH_PLASTICITY": dict(analysis_spec={**BUCK, "plasticity": True}),
    "ANALYSIS_BUCKLING_WITH_STRAIN": dict(analysis_spec={**BUCK, "strain": True}),
    "MODAL_MATERIAL_NO_DENSITY": dict(loads=[], analysis_spec=MODAL),       # density removed by a patch below
    "MODAL_MATERIAL_PLASTIC": dict(loads=[], material_name="benchmark_plastic", analysis_spec=MODAL),
    "MODAL_WITH_LOADS": dict(analysis_spec=MODAL),
    "MODAL_WITH_GRAVITY": dict(loads=[], gravity_spec=GRAV, analysis_spec=MODAL),
    "MODAL_WITH_CENTRIFUGAL": dict(loads=[], centrifugal_spec=CENT, analysis_spec=MODAL),      # G7.1.2.b
    "MODAL_WITH_PRESCRIBED_DISPLACEMENT": dict(constraints=[PLAIN, DRIVEN], loads=[], analysis_spec=MODAL),
    "MODAL_WITH_SYMMETRY_PLANE": dict(loads=[], symmetry_plane="XZ", analysis_spec=MODAL),
    "MODAL_WITHOUT_SUPPORT": dict(constraints=[], loads=[], analysis_spec=MODAL),
    "MODAL_WITH_VALIDATION": dict(loads=[], validation_spec={"case": "cantilever_end_load"}, analysis_spec=MODAL),
    # G5.1.2.g: the modal validation case (analysis_options.modal_case_problems, one id per branch)
    "MODAL_CASE_ON_STATIC_RUN": dict(validation_spec={"case": "modal_cantilever"}),
    "MODAL_CASE_MODES": dict(loads=[], validation_spec={"case": "modal_cantilever"},
                             analysis_spec={"type": "modal", "modes": 9}),
    "MODAL_CASE_RANGE": dict(loads=[], validation_spec={"case": "modal_cantilever"},
                             analysis_spec={**MODAL, "frequency_range": [0, 5000]}),
    "MODAL_CASE_SUPPORT": dict(constraints=[{"target": "FIXED_END", "dof": [1, 2]}], loads=[],
                               validation_spec={"case": "modal_cantilever"}, analysis_spec=MODAL),
    "MODAL_CASE_KEYS": dict(loads=[], validation_spec={"case": "modal_cantilever", "density": 7.8e-9},
                            analysis_spec=MODAL),
    # G5.2.2.a: a buckling run against the rest of its configuration (analysis_options.buckling_problems)
    "BUCKLING_MATERIAL_PLASTIC": dict(material_name="benchmark_plastic", analysis_spec=BUCK),
    "BUCKLING_WITHOUT_LOAD": dict(loads=[], analysis_spec=BUCK),
    "BUCKLING_WITH_PRESCRIBED_DISPLACEMENT": dict(constraints=[PLAIN, DRIVEN], analysis_spec=BUCK),
    "BUCKLING_WITH_GRAVITY": dict(gravity_spec=GRAV, analysis_spec=BUCK),
    "BUCKLING_WITH_CENTRIFUGAL": dict(centrifugal_spec=CENT, analysis_spec=BUCK),               # G7.1.2.b
    "BUCKLING_WITH_SYMMETRY_PLANE": dict(symmetry_plane="XZ", analysis_spec=BUCK),
    "BUCKLING_WITHOUT_SUPPORT": dict(constraints=[], analysis_spec=BUCK),
    "BUCKLING_WITH_VALIDATION": dict(validation_spec={"case": "cantilever_end_load"}, analysis_spec=BUCK),
    # G5.2.2.b2: a force with an offset that is not zero on a buckling run
    "BUCKLING_WITH_OFFSET_FORCE": dict(loads=[dict(FORCE, offset=[0.0, 0.0, 10.0])], analysis_spec=BUCK),
    # G5.2.2.j: the buckling validation case (analysis_options.buckling_case_problems, one id per branch)
    "BUCKLING_CASE_ON_STATIC_RUN": dict(validation_spec=EULER_CASE),
    "BUCKLING_CASE_FEW_FACTORS": euler(analysis_spec={"type": "buckling", "modes": 3}),
    "BUCKLING_CASE_MANY_FACTORS": euler(analysis_spec={"type": "buckling", "modes": 9}),
    "BUCKLING_CASE_KEYS": euler(validation_spec={**EULER_CASE, "youngs_modulus": 231000}),
    "BUCKLING_CASE_SUPPORT": euler(constraints=[{"target": "FIXED_END", "dof": [1, 2]}]),
    "BUCKLING_CASE_LOAD_COUNT": euler(loads=[EULER_FORCE, EULER_FORCE]),
    "BUCKLING_CASE_LOAD_TYPE": euler(loads=[{"target": "LOAD_FACE", "type": "pressure", "magnitude": 2.5}]),
    "BUCKLING_CASE_FORCE_SIZE": euler(loads=[dict(EULER_FORCE, vector=[-2000.0, 0.0, 0.0])]),
    "BUCKLING_CASE_GEOMETRY": euler(tag_geometry=None),
    "BUCKLING_CASE_NOT_FACE": euler(tag_geometry={**EULER_TAGS, "FIXED_END": _face([0.0, 10.0, 10.0],
                                                                                    [-1.0, 0.0, 0.0], dim=1)}),
    "BUCKLING_CASE_AXIS_LENGTH": euler(tag_geometry={**EULER_TAGS, "LOAD_FACE": _face([400.5, 10.0, 10.0],
                                                                                      [1.0, 0.0, 0.0])}),
    "BUCKLING_CASE_FACE_SIZE": euler(tag_geometry={**EULER_TAGS, "LOAD_FACE": _face([400.0, 10.0, 10.0],
                                                                                    [1.0, 0.0, 0.0], 300.0)}),
    "BUCKLING_CASE_FACE_NORMAL": euler(tag_geometry={**EULER_TAGS, "FIXED_END": _face([0.0, 10.0, 10.0],
                                                                                      [-1.0, 0.1, 0.0])}),
    "BUCKLING_CASE_FORCE_AXIS": euler(loads=[dict(EULER_FORCE, vector=[-800.0, 600.0, 0.0])]),
    "BUCKLING_CASE_TENSILE": euler(loads=[dict(EULER_FORCE, vector=[1000.0, 0.0, 0.0])]),
    "MATERIAL_PLASTIC_ANALYSIS_ELASTIC": dict(material_name="benchmark_plastic"),
    "ANALYSIS_PLASTIC_MATERIAL_ELASTIC": dict(analysis_spec={"plasticity": True}),
    "GRAVITY_MATERIAL_DENSITY": dict(loads=[], gravity_spec=GRAV),          # density removed by a patch below
    "CENTRIFUGAL_MATERIAL_DENSITY": dict(loads=[], centrifugal_spec=CENT),  # density removed by a patch below
    "DISPLACEMENT_COMBINATION": dict(constraints=[PLAIN, DRIVEN], loads=[], analysis_spec={"nlgeom": True}),
    "GRAVITY_WITH_NLGEOM_OR_PLASTICITY": dict(loads=[], gravity_spec=GRAV, analysis_spec={"nlgeom": True}),
    "GRAVITY_WITH_PRESSURE_LOAD": dict(loads=[PRESSURE], gravity_spec=GRAV),
    # G7.1.2.b: a centrifugal load on a static run, one id per refused combination
    "CENTRIFUGAL_WITH_PRESCRIBED_DISPLACEMENT": dict(constraints=[PLAIN, DRIVEN], loads=[], centrifugal_spec=CENT),
    "CENTRIFUGAL_WITH_NLGEOM": dict(loads=[], centrifugal_spec=CENT, analysis_spec={"nlgeom": True}),
    "CENTRIFUGAL_WITH_PLASTICITY": dict(loads=[], material_name="benchmark_plastic", centrifugal_spec=CENT,
                                        analysis_spec={"plasticity": True}),
    "CENTRIFUGAL_WITH_PRESSURE_LOAD": dict(loads=[PRESSURE], centrifugal_spec=CENT),
    "CENTRIFUGAL_WITH_SYMMETRY_PLANE": dict(loads=[], symmetry_plane="XY", centrifugal_spec=CENT),
    "ECCENTRIC_FORCE_WITH_PRESSURE_LOAD": dict(loads=[PRESSURE, dict(
        target="LOAD_FACE", type="force", vector=[0, 0, -1], pilot_position=[0, 0, 0], offset=[0, 1, 0])]),
    "NLGEOM_UNSUPPORTED_FEATURES": dict(loads=[PRESSURE], analysis_spec={"nlgeom": True}),
    "PLASTICITY_UNSUPPORTED_FEATURES": dict(material_name="benchmark_plastic", symmetry_plane="XY",
                                            analysis_spec={"plasticity": True}),
    "LD_VALIDATION_CONFIG": dict(material_name="benchmark_plastic", analysis_spec={"plasticity": True},
                                 validation_spec=LD),
    "VALIDATION_CASE_NEEDS_ANALYSIS": dict(validation_spec={"case": "cantilever_large_deflection"}),
    "VALIDATION_BLOCK_INVALID": dict(validation_spec={"case": "nafems_le10", "point": [0, 0, 0], "reference": 0}),
    # G8.2.2.c: a run the VALIDATION names for its validator has a load history (the line handed in)
    "VALIDATION_CONTROL_RUN_HAS_HISTORY": dict(sibling_history=["p/c has a load history: x reads one final state."]),
    # G8.2.2.b: the load history (solving.history_options.history_problems, one id per branch)
    "HISTORY_CURVES_NOT_DICT": hist(curves_spec=[1]),
    "HISTORY_NOT_DICT": hist(history_spec=[1]),
    "HISTORY_UNKNOWN_KEY": hist(history_spec={**HIST, "x": 1}),
    "HISTORY_KEY_MISSING": hist(history_spec={"duration": 1}),
    "HISTORY_CURVE_NAME_INVALID": hist(curves_spec={"r": RAMP, "bad name": RAMP}),
    "HISTORY_CSV_NOT_STORED": hist(curves_spec={"r": {"shape": "table", "csv": "/no/such.csv"}}),
    "HISTORY_CURVE_REFUSED": hist(curves_spec={"r": {"shape": "cosine"}}),
    "HISTORY_CURVE_WITHOUT_HISTORY": hist(history_spec=None),
    "HISTORY_CURVE_ON_SUPPORT": hist(constraints=[dict(PLAIN, curve="r")]),
    "HISTORY_UNKNOWN_CURVE": hist(loads=[dict(FORCE, curve="x")]),
    "HISTORY_UNUSED_CURVE": hist(curves_spec={"r": RAMP, "s": RAMP}),
    "HISTORY_WITHOUT_CURVE": hist(curves_spec=None, loads=[FORCE]),
    "HISTORY_DURATION_INVALID": hist(history_spec={**HIST, "duration": 0}),
    "HISTORY_OUTPUT_COUNT_INVALID": hist(history_spec={**HIST, "output_count": 0}),
    "HISTORY_OUTPUT_TIMES_REFUSED": hist(history_spec={**HIST, "output_count": 200},
                                         curves_spec={"r": {"shape": "step", "at": 0.0025}}),
    "HISTORY_RESPONSE_INVALID": hist(history_spec={**HIST, "response": "TIP"}, tag_names=["FIXED_END", "LOAD_FACE"]),
    "HISTORY_RESPONSE_UNCHECKED": hist(history_spec={**HIST, "response": "LOAD_FACE"}),
    "HISTORY_WITH_ANALYSIS_TYPE": hist(analysis_spec=BUCK),
    "HISTORY_WITH_VALIDATION": hist(validation_spec={"case": "cantilever_end_load"}),
    "HISTORY_WITH_PLASTICITY": hist(material_name="benchmark_plastic", analysis_spec={"plasticity": True}),
    "HISTORY_WITH_NLGEOM": hist(analysis_spec={"nlgeom": True}),
    "HISTORY_WITH_SYMMETRY_PLANE": hist(symmetry_plane="XZ"),
    "HISTORY_WITH_CENTRIFUGAL": hist(centrifugal_spec=CENT),                                    # G7.1.2.b
}

# The ids as they were first shipped. A change here is a change of contract: it must be deliberate.
PINNED_IDS = (
    "GRAVITY_NOT_DICT", "GRAVITY_UNKNOWN_KEY", "GRAVITY_DIRECTION_MISSING", "GRAVITY_DIRECTION_INVALID",
    "GRAVITY_DIRECTION_ZERO", "GRAVITY_DIRECTION_TOO_LARGE", "GRAVITY_G_INVALID",
    # G7.1.2.a (a deliberate change of contract: the ids of a centrifugal load, right after GRAVITY's)
    "CENTRIFUGAL_NOT_DICT", "CENTRIFUGAL_UNKNOWN_KEY", "CENTRIFUGAL_SPEED_MISSING", "CENTRIFUGAL_SPEED_INVALID",
    "CENTRIFUGAL_UNIT_MISSING", "CENTRIFUGAL_UNIT_UNKNOWN", "CENTRIFUGAL_OMEGA_TOO_LARGE",
    "CENTRIFUGAL_OMEGA_TOO_SMALL", "CENTRIFUGAL_POINT_MISSING", "CENTRIFUGAL_POINT_INVALID",
    "CENTRIFUGAL_DIRECTION_MISSING", "CENTRIFUGAL_DIRECTION_INVALID", "CENTRIFUGAL_DIRECTION_ZERO",
    # G7.2.2.a (a deliberate change of contract: the ids of local axes, right after CENTRIFUGAL's)
    "LOCAL_AXES_NOT_DICT", "LOCAL_AXES_EMPTY", "LOCAL_AXES_TOO_MANY", "LOCAL_AXES_NAME_INVALID",
    "LOCAL_AXES_NAME_REPEATED", "LOCAL_AXES_SYSTEM_NOT_DICT", "LOCAL_AXES_TYPE_MISSING", "LOCAL_AXES_TYPE_UNKNOWN",
    "LOCAL_AXES_UNKNOWN_KEY", "LOCAL_AXES_KEY_MISSING", "LOCAL_AXES_VECTOR_INVALID", "LOCAL_AXES_DIRECTION_ZERO",
    "LOCAL_AXES_DIRECTIONS_PARALLEL", "LOCAL_AXES_AXIS_ZERO", "LOCAL_AXES_SYSTEM_NOT_NAME",
    "LOCAL_AXES_SYSTEM_UNKNOWN", "LOCAL_AXES_SYSTEM_WITHOUT_BLOCK", "LOCAL_AXES_FORCE_WITH_SYSTEM",
    "LOCAL_AXES_PRESSURE_WITH_SYSTEM", "LOCAL_AXES_TAG_TWO_SYSTEMS", "LOCAL_AXES_TAG_MIXED_GLOBAL",
    "LOCAL_AXES_FORCE_ON_LOCAL_TAG", "LOCAL_AXES_WITH_MODAL", "LOCAL_AXES_WITH_BUCKLING", "LOCAL_AXES_WITH_NLGEOM",
    "LOCAL_AXES_WITH_PLASTICITY", "LOCAL_AXES_WITH_HISTORY", "LOCAL_AXES_WITH_VALIDATION",
    "LOCAL_AXES_WITH_CENTRIFUGAL",
    "SYMMETRY_PLANE_INVALID", "NO_CONSTRAINTS_OR_LOADS",
    "GRAVITY_CASE_NEEDS_GRAVITY", "GRAVITY_CASE_WITH_LOADS", "GRAVITY_CASE_EXTRA_KEYS",
    "GRAVITY_CASE_TARGET_MISSING", "GRAVITY_CASE_TARGET_EMPTY", "GRAVITY_WITH_NON_GRAVITY_CASE",
    # G7.1.2.b (a deliberate change of contract: a centrifugal load with a validation case, after the pairing)
    "CENTRIFUGAL_WITH_VALIDATION_CASE",
    "BAR_CASE_VALUED_ENTRY_COUNT", "BAR_CASE_DOF_COUNT", "BAR_CASE_UNKNOWN_KEYS", "BAR_CASE_MISSING_KEYS",
    "BAR_CASE_NOT_FINITE", "BAR_CASE_DELTA_ZERO", "BAR_CASE_NOT_POSITIVE",
    "VALIDATION_LOAD_MISMATCH", "MATERIAL_NOT_NAMED", "MATERIAL_UNUSABLE",
    "ANALYSIS_NOT_DICT", "ANALYSIS_UNKNOWN_KEY", "ANALYSIS_NLGEOM_NOT_BOOL", "ANALYSIS_PLASTICITY_NOT_BOOL",
    "ANALYSIS_STRAIN_NOT_BOOL", "ANALYSIS_STRAIN_WITH_PLASTICITY", "ANALYSIS_MAX_INCREMENTS_INVALID",
    # G5.1.2.a (a deliberate change of contract: the ids of the analysis type, inside the list)
    "ANALYSIS_TYPE_UNKNOWN", "ANALYSIS_MODES_WITHOUT_MODAL", "ANALYSIS_FREQUENCY_RANGE_WITHOUT_MODAL",
    "ANALYSIS_MAX_INCREMENTS_WITH_MODAL", "ANALYSIS_MODES_MISSING", "ANALYSIS_MODES_INVALID",
    "ANALYSIS_FREQUENCY_RANGE_INVALID", "ANALYSIS_MODAL_WITH_NLGEOM", "ANALYSIS_MODAL_WITH_PLASTICITY",
    "ANALYSIS_MODAL_WITH_STRAIN",
    # G5.2.2.a (a deliberate change of contract: the ids of a buckling block, inside the list)
    "ANALYSIS_MAX_INCREMENTS_WITH_BUCKLING", "ANALYSIS_BUCKLING_MODES_MISSING", "ANALYSIS_BUCKLING_MODES_INVALID",
    "ANALYSIS_FREQUENCY_RANGE_WITH_BUCKLING", "ANALYSIS_BUCKLING_WITH_NLGEOM", "ANALYSIS_BUCKLING_WITH_PLASTICITY",
    "ANALYSIS_BUCKLING_WITH_STRAIN",
    "MODAL_MATERIAL_NO_DENSITY", "MODAL_MATERIAL_PLASTIC", "MODAL_WITH_LOADS", "MODAL_WITH_GRAVITY",
    # G7.1.2.b (a deliberate change of contract: a centrifugal load on a modal run, after the gravity)
    "MODAL_WITH_CENTRIFUGAL",
    "MODAL_WITH_PRESCRIBED_DISPLACEMENT", "MODAL_WITH_SYMMETRY_PLANE", "MODAL_WITHOUT_SUPPORT",
    "MODAL_WITH_VALIDATION",
    # G5.1.2.g (a deliberate change of contract: the ids of the modal validation case)
    "MODAL_CASE_ON_STATIC_RUN", "MODAL_CASE_MODES", "MODAL_CASE_RANGE", "MODAL_CASE_SUPPORT", "MODAL_CASE_KEYS",
    # G5.2.2.a (a deliberate change of contract: the ids of a buckling run)
    "BUCKLING_MATERIAL_PLASTIC", "BUCKLING_WITHOUT_LOAD", "BUCKLING_WITH_PRESCRIBED_DISPLACEMENT",
    "BUCKLING_WITH_GRAVITY",
    # G7.1.2.b (a deliberate change of contract: a centrifugal load on a buckling run, after the gravity)
    "BUCKLING_WITH_CENTRIFUGAL",
    "BUCKLING_WITH_SYMMETRY_PLANE", "BUCKLING_WITHOUT_SUPPORT", "BUCKLING_WITH_VALIDATION",
    # G5.2.2.b2 (a deliberate change of contract: the id of an offset force on a buckling run)
    "BUCKLING_WITH_OFFSET_FORCE",
    # G5.2.2.j (a deliberate change of contract: the ids of the buckling validation case)
    "BUCKLING_CASE_ON_STATIC_RUN", "BUCKLING_CASE_FEW_FACTORS", "BUCKLING_CASE_MANY_FACTORS", "BUCKLING_CASE_KEYS",
    "BUCKLING_CASE_SUPPORT", "BUCKLING_CASE_LOAD_COUNT", "BUCKLING_CASE_LOAD_TYPE", "BUCKLING_CASE_FORCE_SIZE",
    "BUCKLING_CASE_GEOMETRY", "BUCKLING_CASE_NOT_FACE", "BUCKLING_CASE_AXIS_LENGTH", "BUCKLING_CASE_FACE_SIZE",
    "BUCKLING_CASE_FACE_NORMAL", "BUCKLING_CASE_FORCE_AXIS", "BUCKLING_CASE_TENSILE",
    "MATERIAL_PLASTIC_ANALYSIS_ELASTIC", "ANALYSIS_PLASTIC_MATERIAL_ELASTIC",
    "GRAVITY_MATERIAL_DENSITY",
    # G7.1.2.a (the density of a run with a centrifugal load, right after GRAVITY's)
    "CENTRIFUGAL_MATERIAL_DENSITY",
    "DISPLACEMENT_COMBINATION", "GRAVITY_WITH_NLGEOM_OR_PLASTICITY", "GRAVITY_WITH_PRESSURE_LOAD",
    # G7.1.2.b (a deliberate change of contract: a centrifugal load on a static run, after the gravity ids)
    "CENTRIFUGAL_WITH_PRESCRIBED_DISPLACEMENT", "CENTRIFUGAL_WITH_NLGEOM", "CENTRIFUGAL_WITH_PLASTICITY",
    "CENTRIFUGAL_WITH_PRESSURE_LOAD", "CENTRIFUGAL_WITH_SYMMETRY_PLANE",
    "ECCENTRIC_FORCE_WITH_PRESSURE_LOAD",
    "NLGEOM_UNSUPPORTED_FEATURES", "PLASTICITY_UNSUPPORTED_FEATURES", "LD_VALIDATION_CONFIG",
    "VALIDATION_CASE_NEEDS_ANALYSIS", "VALIDATION_BLOCK_INVALID",
    # G8.2.2.c (a deliberate change of contract: a validation run whose control or twin has a load history)
    "VALIDATION_CONTROL_RUN_HAS_HISTORY",
    # G8.2.2.b (a deliberate change of contract: the ids of the load history, last)
    "HISTORY_CURVES_NOT_DICT", "HISTORY_NOT_DICT", "HISTORY_UNKNOWN_KEY", "HISTORY_KEY_MISSING",
    "HISTORY_CURVE_NAME_INVALID", "HISTORY_CSV_NOT_STORED", "HISTORY_CURVE_REFUSED",
    "HISTORY_CURVE_WITHOUT_HISTORY", "HISTORY_CURVE_ON_SUPPORT", "HISTORY_UNKNOWN_CURVE", "HISTORY_UNUSED_CURVE",
    "HISTORY_WITHOUT_CURVE", "HISTORY_DURATION_INVALID", "HISTORY_OUTPUT_COUNT_INVALID",
    "HISTORY_OUTPUT_TIMES_REFUSED", "HISTORY_RESPONSE_INVALID", "HISTORY_RESPONSE_UNCHECKED",
    "HISTORY_WITH_ANALYSIS_TYPE", "HISTORY_WITH_VALIDATION", "HISTORY_WITH_PLASTICITY", "HISTORY_WITH_NLGEOM",
    "HISTORY_WITH_SYMMETRY_PLANE",
    # G7.1.2.b (a deliberate change of contract: a load history beside a centrifugal load, the last history id)
    "HISTORY_WITH_CENTRIFUGAL",
)


def without_density(name):
    data = copy.deepcopy(material_loader.load_material(name))
    data.pop("density", None)
    return data


class IdContractTests(unittest.TestCase):
    def test_ids_are_unique(self):
        self.assertEqual(len(pc.ALL_CHECK_IDS), len(set(pc.ALL_CHECK_IDS)))

    def test_ids_are_stable_and_in_run_order(self):
        self.assertEqual(pc.ALL_CHECK_IDS, PINNED_IDS)

    def test_every_id_has_an_owner_feature_and_a_provoking_case(self):
        for check_id, owner in pc.CHECKS:
            self.assertTrue(owner, check_id)
            self.assertIn(check_id, PROVOKE, f"{check_id} has no deliberate-failure case in this test")
        self.assertEqual(set(PROVOKE), set(pc.ALL_CHECK_IDS))

    def test_ids_are_upper_case_words(self):
        for check_id in pc.ALL_CHECK_IDS:
            self.assertRegex(check_id, r"^[A-Z0-9_]+$")

    def test_the_internal_error_id_is_not_a_check(self):
        self.assertNotIn(pc.INTERNAL_ERROR_ID, pc.ALL_CHECK_IDS)

    def test_the_four_features_are_named_as_owners(self):
        owners = {owner for _, owner in pc.CHECKS}
        for word in ("L1", "L2", "O1"):
            self.assertTrue(any(o.startswith(word) for o in owners), word)


class ProvokeEachCheckTests(unittest.TestCase):
    def test_a_good_configuration_passes_every_check(self):
        self.assertEqual(pc.check_presolve(**good()), [])

    def test_every_check_is_provoked_once_and_reported_first_with_its_own_id(self):
        for check_id, changes in PROVOKE.items():
            with self.subTest(check_id):
                with contextlib.ExitStack() as stack:
                    if check_id in ("GRAVITY_MATERIAL_DENSITY", "MODAL_MATERIAL_NO_DENSITY",
                                    "CENTRIFUGAL_MATERIAL_DENSITY"):
                        stack.enter_context(mock.patch.object(
                            pc.material_loader, "load_material", return_value=without_density("ss304")))
                    failed = pc.check_presolve(**good(**changes))
                self.assertTrue(failed, f"{check_id}: nothing failed")
                self.assertEqual(failed[0].id, check_id)
                self.assertEqual(failed[0].owner_feature, dict(pc.CHECKS)[check_id])
                self.assertTrue(failed[0].message)

    def test_each_failed_check_is_a_FailedCheck_with_three_fields(self):
        failed = pc.check_presolve(**good(symmetry_plane="ab"))
        self.assertEqual(len(failed), 1)
        self.assertEqual(set(vars(failed[0])), {"id", "message", "owner_feature"})


class MessageIsTheLegacyTextTests(unittest.TestCase):
    """The literal texts run.py raised before O3.1 (copied from the pre-change tree's output)."""

    def message(self, **changes):
        return pc.check_presolve(**good(**changes))[0].message

    def test_short_legacy_texts_byte_for_byte(self):
        self.assertEqual(self.message(constraints=[], loads=[]),
                         "The run configuration defines neither constraints nor loads.")
        self.assertEqual(self.message(analysis_spec=3), "ANALYSIS in run_config.py must be a dictionary.")
        self.assertEqual(self.message(analysis_spec={"nlgeom": "y"}), "ANALYSIS 'nlgeom' must be True or False.")
        self.assertEqual(self.message(analysis_spec={"max_increments": 0}),
                         "ANALYSIS 'max_increments' must be a whole number from 1 to 10000.")
        self.assertEqual(self.message(gravity_spec={"direction": [0, 0, 0]}),
                         "GRAVITY 'direction' is the zero vector; it needs a direction.")
        self.assertEqual(self.message(material_name=None),
                         "run_config.py defines no MATERIAL (or MATERIAL is not a non-empty "
                         "string) - add a line such as MATERIAL = \"ss304\".")
        self.assertEqual(self.message(symmetry_plane="ab"),
                         "SYMMETRY_PLANE 'ab' in run_config.py is not valid. It must be exactly one of "
                         "XY, XZ, YZ (upper case). Nothing was meshed or solved.")

    def test_pairing_and_bar_texts_keep_the_run_py_suffix(self):
        pairing = self.message(loads=[], validation_spec={"case": "hanging_bar_self_weight"})
        self.assertTrue(pairing.startswith("Validation case 'hanging_bar_self_weight' compares the run"))
        self.assertTrue(pairing.endswith("choose a different validation case. Nothing was meshed or solved."))
        bar = self.message(constraints=[PLAIN, DRIVEN], loads=[], validation_spec={**BAR, "delta": 0})
        self.assertEqual(bar, "Validation case 'bar_prescribed_displacement': \"delta\" must not be 0 "
                              "(a zero displacement drives no reaction). Nothing was meshed or solved.")

    def test_a_check_message_equals_what_the_rule_function_raises(self):
        # the text of the rule functions that setup, copy-a-run and build_model still call directly
        from solving import analysis_options, displacement_options, gravity_options
        cases = [
            (dict(gravity_spec={"g": 1}), lambda: gravity_options.parse_gravity({"g": 1})),
            (dict(analysis_spec={"x": 1}), lambda: analysis_options.parse_analysis({"x": 1})),
            (dict(constraints=[PLAIN, DRIVEN], loads=[], analysis_spec={"nlgeom": True}),
             lambda: analysis_options.refuse_unsupported(
                 analysis_options.AnalysisOptions(nlgeom=True), [], None, None, [PLAIN, DRIVEN])),
            (dict(loads=[PRESSURE], analysis_spec={"nlgeom": True}),
             lambda: analysis_options.refuse_unsupported(
                 analysis_options.AnalysisOptions(nlgeom=True), [PRESSURE], None, None, [PLAIN])),
        ]
        for changes, legacy in cases:
            with self.assertRaises(PipelineError) as ctx:
                legacy()
            self.assertEqual(self.message(**changes), str(ctx.exception))
        self.assertEqual(
            self.message(constraints=[PLAIN, DRIVEN], loads=[], validation_spec={**BAR, "length": -1}),
            displacement_options.bar_validation_refusal(
                {**BAR, "length": -1}, [PLAIN, DRIVEN]) + " Nothing was meshed or solved.")

    def test_the_displacement_combination_stays_one_joined_message(self):
        failed = pc.check_presolve(**good(constraints=[PLAIN, DRIVEN], loads=[FORCE], gravity_spec=GRAV,
                                          symmetry_plane="XY", analysis_spec={"nlgeom": True}))
        combo = [f for f in failed if f.id == "DISPLACEMENT_COMBINATION"]
        self.assertEqual(len(combo), 1)
        for part in ("large deflection", "GRAVITY", "a load", "a symmetry plane"):
            self.assertIn(part, combo[0].message)


class MultiFaultOrderTests(unittest.TestCase):
    def test_all_failed_checks_come_back_in_legacy_order(self):
        failed = ids(gravity_spec=[1], symmetry_plane="ab", constraints=[], loads=[], material_name=None,
                     analysis_spec=3)
        self.assertEqual(failed, ["GRAVITY_NOT_DICT", "SYMMETRY_PLANE_INVALID", "NO_CONSTRAINTS_OR_LOADS",
                                  "MATERIAL_NOT_NAMED", "ANALYSIS_NOT_DICT"])

    def test_symmetry_comes_before_no_loads(self):
        self.assertEqual(ids(symmetry_plane="ab", constraints=[], loads=[])[:2],
                         ["SYMMETRY_PLANE_INVALID", "NO_CONSTRAINTS_OR_LOADS"])

    def test_pairing_comes_before_a_bad_analysis(self):
        failed = ids(loads=[], validation_spec={"case": "hanging_bar_self_weight"}, analysis_spec=3)
        self.assertEqual(failed[:2], ["GRAVITY_CASE_NEEDS_GRAVITY", "ANALYSIS_NOT_DICT"])

    def test_unknown_material_comes_before_a_bad_analysis_and_hides_the_checks_that_need_it(self):
        failed = ids(material_name="no_such_material", analysis_spec={"nlgeom": "y"})
        self.assertEqual(failed, ["MATERIAL_UNUSABLE", "ANALYSIS_NLGEOM_NOT_BOOL"])

    def test_material_plasticity_comes_before_the_unsupported_combination(self):
        failed = ids(material_name="benchmark_plastic", constraints=[PLAIN, DRIVEN], loads=[],
                     analysis_spec={"nlgeom": True})
        self.assertEqual(failed, ["MATERIAL_PLASTIC_ANALYSIS_ELASTIC", "DISPLACEMENT_COMBINATION"])

    def test_the_unsupported_checks_keep_their_order(self):
        failed = ids(loads=[PRESSURE], gravity_spec=GRAV, analysis_spec={"nlgeom": True})
        self.assertEqual(failed, ["GRAVITY_WITH_NLGEOM_OR_PLASTICITY", "GRAVITY_WITH_PRESSURE_LOAD",
                                  "NLGEOM_UNSUPPORTED_FEATURES"])

    def test_a_failed_gravity_parse_does_not_invent_a_missing_gravity_fault(self):
        failed = ids(loads=[], gravity_spec=[1], validation_spec={"case": "hanging_bar_self_weight"})
        self.assertEqual(failed, ["GRAVITY_NOT_DICT"])

    def test_the_large_deflection_case_is_last(self):
        failed = ids(material_name="benchmark_plastic", loads=[PRESSURE],
                     analysis_spec={"plasticity": True, "nlgeom": True}, validation_spec=LD)
        self.assertEqual(failed[-1], "LD_VALIDATION_CONFIG")

    def test_a_crash_after_a_first_failure_never_replaces_the_first_message(self):
        from tagging import config_patch
        with mock.patch.object(config_patch, "check_validation_matches_loads", side_effect=ValueError("boom")):
            failed = pc.check_presolve(**good(symmetry_plane="ab"))
        self.assertEqual([f.id for f in failed], ["SYMMETRY_PLANE_INVALID", pc.INTERNAL_ERROR_ID])
        with mock.patch.object(config_patch, "check_validation_matches_loads", side_effect=ValueError("boom")):
            with self.assertRaises(ValueError):          # nothing failed before it: the crash stays loud
                pc.check_presolve(**good())


class RequirePresolveTests(unittest.TestCase):
    def test_a_good_configuration_returns_the_parsed_pieces(self):
        parsed = pc.require_presolve(**good(gravity_spec=GRAV, loads=[], analysis_spec={"max_increments": 7}))
        self.assertEqual(parsed.gravity.g, 9810.0)
        self.assertEqual(parsed.analysis.max_increments, 7)
        self.assertEqual(parsed.material["name"], "ss304")

    def test_the_first_failed_check_is_raised_with_the_id_and_the_whole_list(self):
        with self.assertRaises(pc.PresolveRefusal) as ctx:
            pc.require_presolve(**good(symmetry_plane="ab", constraints=[], loads=[]))
        exc = ctx.exception
        self.assertIsInstance(exc, PipelineError)
        self.assertEqual(exc.check_id, "SYMMETRY_PLANE_INVALID")
        self.assertEqual([f.id for f in exc.failed_checks], ["SYMMETRY_PLANE_INVALID", "NO_CONSTRAINTS_OR_LOADS"])
        self.assertEqual(str(exc), exc.failed_checks[0].message)
        self.assertNotIn("SYMMETRY_PLANE_INVALID", str(exc))      # the id never enters the text

    def test_the_gravity_is_reported_to_the_caller_before_a_later_refusal(self):
        seen = []
        with self.assertRaises(pc.PresolveRefusal):
            pc.require_presolve(**good(gravity_spec=GRAV, loads=[PRESSURE], analysis_spec=None),
                                on_gravity=seen.append)
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0].g, 9810.0)
        seen.clear()
        with self.assertRaises(pc.PresolveRefusal):
            pc.require_presolve(**good(gravity_spec=[1]), on_gravity=seen.append)
        self.assertEqual(seen, [])                                  # a gravity that failed to parse is not recorded


class RunPyWiringTests(unittest.TestCase):
    LEGACY_NAMES = ("parse_gravity", "refuse_unsupported", "gravity_validation_refusal",
                    "bar_validation_refusal", "check_validation_matches_loads", "parse_analysis",
                    "check_material_matches_analysis", "require_density", "refuse_bad_configuration",
                    "neither constraints nor loads", "is not valid. It must be")

    def test_the_legacy_inline_checks_are_gone_from_run_py(self):
        source = inspect.getsource(run_module._run_core)
        for name in self.LEGACY_NAMES:
            self.assertNotIn(name, source, f"{name} still appears in _run_core: a second source of truth")
        self.assertIn("presolve_checks.require_presolve(", source)

    def _run_process(self, text):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run_text(project, "r1", text)
            return subprocess.run([sys.executable, "run.py", str(project), "r1"], cwd=REPO,
                                  capture_output=True, text=True)

    def test_the_main_handler_prints_the_legacy_block_then_one_check_id_line(self):
        result = self._run_process('MATERIAL = "ss304"\nCONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]\n'
                                   'LOADS = []\nSYMMETRY_PLANE = "ab"\n')
        self.assertEqual(result.returncode, 1)
        legacy = ("\n" + "=" * 70 + "\nPIPELINE ERROR\n" + "=" * 70 + "\n"
                  "SYMMETRY_PLANE 'ab' in run_config.py is not valid. It must be exactly one of XY, XZ, YZ "
                  "(upper case). Nothing was meshed or solved.\n\n")
        self.assertEqual(result.stderr, legacy + "Check id: SYMMETRY_PLANE_INVALID\n")

    def test_a_pipeline_error_that_is_not_a_presolve_check_gets_no_id_line(self):
        result = self._run_process('MATERIAL = "ss304"\nCONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]\n'
                                   'LOADS = [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -5.0, 0.0]}]\n')
        self.assertEqual(result.returncode, 1)
        self.assertIn("No mesh has been built", result.stderr)
        self.assertNotIn("Check id:", result.stderr)

    def test_a_refused_run_still_writes_its_summary_with_the_legacy_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run_text(project, "r1", 'MATERIAL = "ss304"\nCONSTRAINTS = []\nLOADS = []\n')
            subprocess.run([sys.executable, "run.py", str(project), "r1"], cwd=REPO, capture_output=True, text=True)
            summary = (project / "runs" / "r1" / "run_summary.txt").read_text()
        self.assertIn("The run configuration defines neither constraints nor loads.", summary)
        self.assertNotIn("NO_CONSTRAINTS_OR_LOADS", summary)


class NonDictValidationAfterAnEarlierFaultTests(unittest.TestCase):
    """Round 2 (F1): a truthy non-dict VALIDATION must never replace the legacy message of an EARLIER
    fault by a crash, and the run summary keeps its Gravity line where the old code wrote it."""

    SYMMETRY = ("SYMMETRY_PLANE 'XQ' in run_config.py is not valid. It must be exactly one of XY, XZ, YZ "
                "(upper case). Nothing was meshed or solved.")
    NO_TAGS = "The run configuration defines neither constraints nor loads."
    FAULTS = {
        "symmetry": ('CONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]\n'
                     'LOADS = [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -5.0, 0.0]}]\n'
                     'SYMMETRY_PLANE = "XQ"\n', SYMMETRY, "SYMMETRY_PLANE_INVALID"),
        "no constraints or loads": ("CONSTRAINTS = []\nLOADS = []\n", NO_TAGS, "NO_CONSTRAINTS_OR_LOADS"),
    }
    VALIDATIONS = {"str": "'abc'", "list": "[1]", "int": "5"}

    def _process(self, text):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run_text(project, "r1", text)
            result = subprocess.run([sys.executable, "run.py", str(project), "r1"], cwd=REPO,
                                    capture_output=True, text=True)
            summary = (project / "runs" / "r1" / "run_summary.txt").read_text()
        return result, summary

    def test_the_legacy_message_survives_every_type_and_fault_with_and_without_gravity(self):
        for vname, vtext in self.VALIDATIONS.items():
            for fname, (fault, message, check_id) in self.FAULTS.items():
                for gravity in (False, True):
                    with self.subTest(validation=vname, fault=fname, gravity=gravity):
                        text = ('MATERIAL = "ss304"\n' + fault + f"VALIDATION = {vtext}\n"
                                + ('GRAVITY = {"direction": [0, 0, -1]}\n' if gravity else ""))
                        result, summary = self._process(text)
                        legacy = ("\n" + "=" * 70 + "\nPIPELINE ERROR\n" + "=" * 70 + "\n"
                                  + message + "\n\n")
                        self.assertEqual(result.returncode, 1)
                        self.assertEqual(result.stderr, legacy + f"Check id: {check_id}\n")
                        self.assertNotIn("UNEXPECTED ERROR", result.stderr)
                        self.assertIn(message, summary)
                        self.assertEqual("Gravity" in summary, gravity, summary)

    def test_in_process_the_first_failure_stays_first_and_the_gravity_is_reported_before_the_raise(self):
        for validation in ("abc", [1], 5):
            seen = []
            with self.subTest(validation=validation):
                with self.assertRaises(pc.PresolveRefusal) as caught:
                    pc.require_presolve(**good(symmetry_plane="XQ", validation_spec=validation,
                                               gravity_spec=GRAV), on_gravity=seen.append)
                self.assertEqual(caught.exception.check_id, "SYMMETRY_PLANE_INVALID")
                self.assertEqual(len(seen), 1)

    def test_a_pipeline_error_from_a_later_unnamed_check_does_not_replace_the_first_message(self):
        with mock.patch.object(pc, "gravity_validation_branch", side_effect=PipelineError("late")):
            failed = pc.check_presolve(**good(symmetry_plane="XQ"))
        self.assertEqual([f.id for f in failed], ["SYMMETRY_PLANE_INVALID", pc.INTERNAL_ERROR_ID])


class LaterBranchCrashDoesNotReplaceTheFoundProblemTests(unittest.TestCase):
    """Round 3 (F9/F9b): a malformed load "offset" must not replace an unsupported-combination refusal
    that was already found. The legacy refuse_unsupported raised the first problem and never evaluated
    the branches after it, so EVERY caller of it (run.py, build_model, headless setup_config, copy_run,
    the guided setup_run) raised a PipelineError for these inputs; a later branch crashing with
    nothing found yet still crashes, as before."""

    BAD_LOAD = dict(FORCE, offset=["a"])
    DISPLACEMENT = 'A prescribed displacement (constraint "value" on LOAD_FACE) is not supported together with '
    GRAVITY_NL = "GRAVITY is not supported together with large deflection (nlgeom)"
    # name -> (constraints, analysis, gravity, first message start, check id, material)
    CASES = {
        "valued + nlgeom": ([PLAIN, DRIVEN], {"nlgeom": True}, None,
                            DISPLACEMENT + "large deflection", "DISPLACEMENT_COMBINATION", "ss304"),
        "valued + plasticity": ([PLAIN, DRIVEN], {"plasticity": True}, None,
                                DISPLACEMENT + "plasticity", "DISPLACEMENT_COMBINATION", "benchmark_plastic"),
        "GRAVITY + nlgeom": ([PLAIN], {"nlgeom": True}, GRAV,
                             GRAVITY_NL, "GRAVITY_WITH_NLGEOM_OR_PLASTICITY", "ss304"),
    }

    def _options(self, analysis):
        from solving.analysis_options import parse_analysis
        return parse_analysis(analysis)

    # ---- the shared function, in (branch, message) form and raised
    def test_unsupported_problems_keeps_the_found_problem_first(self):
        from solving.analysis_options import unsupported_problems
        from solving.gravity_options import parse_gravity
        for name, (cons, analysis, grav, start, _id, _mat) in self.CASES.items():
            with self.subTest(case=name):
                found = unsupported_problems(self._options(analysis), [self.BAD_LOAD], None,
                                             parse_gravity(grav) if grav else None, cons)
                self.assertTrue(found[0][1].startswith(start), found[0][1])

    def test_a_crash_with_nothing_found_yet_still_crashes(self):
        from solving.analysis_options import refuse_unsupported, unsupported_problems
        for analysis in ({"nlgeom": True}, {"plasticity": True}):
            with self.subTest(analysis=analysis):
                for call in (refuse_unsupported, unsupported_problems):
                    with self.assertRaises(ValueError):
                        call(self._options(analysis), [self.BAD_LOAD], None, None, [PLAIN])

    def test_a_good_offset_gives_the_same_first_entry_as_the_malformed_one(self):
        from solving.analysis_options import unsupported_problems
        good_load = dict(FORCE, offset=[0.0, 0.0, 5.0])
        for name, (cons, analysis, grav, _start, _id, _mat) in self.CASES.items():
            from solving.gravity_options import parse_gravity
            g = parse_gravity(grav) if grav else None
            with self.subTest(case=name):
                a = unsupported_problems(self._options(analysis), [good_load], None, g, cons)[0]
                b = unsupported_problems(self._options(analysis), [self.BAD_LOAD], None, g, cons)[0]
                self.assertEqual(a, b)

    # ---- every caller measured in BUILD_3 step 1
    def test_refuse_unsupported_raises_the_pipeline_error(self):
        from solving.analysis_options import refuse_unsupported
        from solving.gravity_options import parse_gravity
        for name, (cons, analysis, grav, start, _id, _mat) in self.CASES.items():
            with self.subTest(case=name):
                with self.assertRaises(PipelineError) as caught:
                    refuse_unsupported(self._options(analysis), [self.BAD_LOAD], None,
                                       parse_gravity(grav) if grav else None, cons)
                self.assertTrue(str(caught.exception).startswith(start))

    def test_build_model_raises_the_pipeline_error(self):
        from solving import pygccx_builder
        from solving.gravity_options import parse_gravity
        for name, (cons, analysis, grav, start, _id, mat) in self.CASES.items():
            with self.subTest(case=name):
                model = mock.MagicMock()
                material = {"name": "unit_plain", "unit_system": "mm-N-MPa-t", "youngs_modulus": 210000.0,
                            "poissons_ratio": 0.3, "density": 7.9e-9}
                if analysis.get("plasticity"):
                    material["plasticity"] = {"model": "von_mises_isotropic", "stress_measure": "true",
                                              "strain_measure": "equivalent_plastic_logarithmic",
                                              "hardening_curve": [{"plastic_strain": 0.0, "true_stress": 24.0}]}
                with mock.patch.object(pygccx_builder, "mk"), mock.patch.object(pygccx_builder, "sk"):
                    with self.assertRaises(PipelineError) as caught:
                        pygccx_builder.build_model(
                            model, material, cons, [self.BAD_LOAD],
                            face_centroids={"LOAD_FACE": [0.0, 0.0, 0.0]},
                            analysis=self._options(analysis), gravity=parse_gravity(grav) if grav else None)
                self.assertTrue(str(caught.exception).startswith(start))

    def test_headless_setup_config_lists_the_refusal_and_the_offset_problem(self):
        from tagging import setup_config
        for name, (cons, analysis, grav, start, _id, mat) in self.CASES.items():
            with self.subTest(case=name), tempfile.TemporaryDirectory() as tmp:
                project = beam.make_project(Path(tmp), previous_run="base")
                cfg = {"material": mat, "constraints": cons, "loads": [self.BAD_LOAD], "analysis": analysis}
                if grav:
                    cfg["gravity"] = grav
                problems = setup_config.validate_config(project, "r1", cfg)
                self.assertTrue(any(p.startswith(start) for p in problems), problems)
                self.assertTrue(any("'offset' must be three finite numbers" in p for p in problems), problems)

    def test_copy_run_validate_new_analysis_returns_the_refusal(self):
        from tagging import copy_run
        for name, (cons, analysis, grav, start, _id, _mat) in self.CASES.items():
            with self.subTest(case=name):
                text = copy_run.validate_new_analysis([self.BAD_LOAD], None, analysis, grav, cons)
                self.assertIsNotNone(text)
                self.assertTrue(text.startswith(start), text)

    # ---- run.py as a process
    def _process(self, text):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run_text(project, "r1", text)
            result = subprocess.run([sys.executable, "run.py", str(project), "r1"], cwd=REPO,
                                    capture_output=True, text=True)
            summary = (project / "runs" / "r1" / "run_summary.txt").read_text()
        return result, summary

    def _config(self, cons, analysis, grav, mat, load):
        return (f"MATERIAL = {mat!r}\nCONSTRAINTS = {cons!r}\nLOADS = [{load!r}]\n"
                f"ANALYSIS = {analysis!r}\n" + (f"GRAVITY = {grav!r}\n" if grav else ""))

    def test_run_py_keeps_the_legacy_refusal_with_a_malformed_offset(self):
        for name, (cons, analysis, grav, start, check_id, mat) in self.CASES.items():
            with self.subTest(case=name):
                result, summary = self._process(self._config(cons, analysis, grav, mat, self.BAD_LOAD))
                self.assertEqual(result.returncode, 1)
                self.assertIn("PIPELINE ERROR", result.stderr)
                self.assertNotIn("UNEXPECTED ERROR", result.stderr)
                self.assertIn(start, result.stderr)
                self.assertIn(f"Check id: {check_id}", result.stderr)
                self.assertIn(start, summary)
                self.assertNotIn("could not convert", summary)

    def test_run_py_the_same_message_with_a_good_offset(self):
        for name, (cons, analysis, grav, start, check_id, mat) in self.CASES.items():
            with self.subTest(case=name):
                result, _ = self._process(self._config(cons, analysis, grav, mat,
                                                       dict(FORCE, offset=[0.0, 0.0, 5.0])))
                self.assertEqual(result.returncode, 1)
                self.assertIn(start, result.stderr)
                self.assertIn(f"Check id: {check_id}", result.stderr)

    def test_run_py_a_malformed_offset_alone_still_crashes_as_before(self):
        result, _ = self._process(self._config([PLAIN], {"nlgeom": True}, None, "ss304", self.BAD_LOAD))
        self.assertEqual(result.returncode, 1)
        self.assertIn("UNEXPECTED ERROR", result.stderr)


class NonDictLoadEntryDoesNotReplaceTheGravityRefusalTests(unittest.TestCase):
    """Round 4 (F14, F15): GRAVITY with nlgeom or plasticity and a load list holding a non-dict entry.
    The legacy code raised the GRAVITY refusal BEFORE it looked at the loads; the first version of the
    gravity branch lost that entry when its pressure scan crashed. Also pins the gravity guard in
    unsupported_problems (four mutants of it survived round 3)."""

    NON_DICT = ("x", None, 5)
    GRAVITY_TEXT = {"nlgeom": "GRAVITY is not supported together with large deflection (nlgeom)",
                    "plasticity": "GRAVITY is not supported together with plasticity"}
    DISPLACEMENT = 'A prescribed displacement (constraint "value" on LOAD_FACE) is not supported together with '

    def _loads(self):
        for bad in self.NON_DICT:
            yield [bad]
            yield [FORCE, bad]

    def _options(self, key):
        from solving.analysis_options import parse_analysis
        return parse_analysis({key: True})

    def _gravity(self):
        from solving.gravity_options import parse_gravity
        return parse_gravity(GRAV)

    def test_unsupported_problems_keeps_the_gravity_entry(self):
        from solving.analysis_options import unsupported_problems
        for key, text in self.GRAVITY_TEXT.items():
            for loads in self._loads():
                with self.subTest(analysis=key, loads=loads):
                    found = unsupported_problems(self._options(key), loads, None, self._gravity(), [PLAIN])
                    self.assertEqual(len(found), 1)
                    self.assertEqual(found[0][0], "gravity_with_nlgeom_or_plasticity")
                    self.assertTrue(found[0][1].startswith(text), found[0][1])

    def test_refuse_unsupported_raises_the_gravity_pipeline_error(self):
        from solving.analysis_options import refuse_unsupported
        for key, text in self.GRAVITY_TEXT.items():
            for loads in self._loads():
                with self.subTest(analysis=key, loads=loads):
                    with self.assertRaises(PipelineError) as caught:
                        refuse_unsupported(self._options(key), loads, None, self._gravity(), [PLAIN])
                    self.assertTrue(str(caught.exception).startswith(text))

    def test_build_model_raises_the_gravity_pipeline_error(self):
        from solving import pygccx_builder
        material = {"name": "unit_plain", "unit_system": "mm-N-MPa-t", "youngs_modulus": 210000.0,
                    "poissons_ratio": 0.3, "density": 7.9e-9}
        for key, text in self.GRAVITY_TEXT.items():
            for loads in self._loads():
                with self.subTest(analysis=key, loads=loads):
                    mat = dict(material)
                    if key == "plasticity":
                        mat["plasticity"] = {"model": "von_mises_isotropic", "stress_measure": "true",
                                             "strain_measure": "equivalent_plastic_logarithmic",
                                             "hardening_curve": [{"plastic_strain": 0.0, "true_stress": 24.0}]}
                    with mock.patch.object(pygccx_builder, "mk"), mock.patch.object(pygccx_builder, "sk"):
                        with self.assertRaises(PipelineError) as caught:
                            pygccx_builder.build_model(
                                mock.MagicMock(), mat, [PLAIN], loads,
                                face_centroids={"LOAD_FACE": [0.0, 0.0, 0.0]},
                                analysis=self._options(key), gravity=self._gravity())
                    self.assertTrue(str(caught.exception).startswith(text))

    def test_copy_run_validate_new_analysis_returns_the_gravity_refusal(self):
        from tagging import copy_run
        for key, text in self.GRAVITY_TEXT.items():
            for loads in self._loads():
                with self.subTest(analysis=key, loads=loads):
                    result = copy_run.validate_new_analysis(loads, None, {key: True}, GRAV, [PLAIN])
                    self.assertIsNotNone(result)
                    self.assertTrue(result.startswith(text), result)

    def test_headless_validate_config_and_run_py_are_unchanged_by_the_fix(self):
        # Not affected by F14 (TEST_3): the config check reports the non-dict load itself, run.py stops
        # earlier on it. Pinned so the fix cannot change either.
        from tagging import setup_config
        for loads in ([FORCE, "x"],):
            with tempfile.TemporaryDirectory() as tmp:
                project = beam.make_project(Path(tmp), previous_run="base")
                cfg = {"material": "ss304", "constraints": [PLAIN], "loads": loads,
                       "analysis": {"nlgeom": True}, "gravity": GRAV}
                try:
                    problems = setup_config.validate_config(project, "r1", cfg)
                except Exception as err:  # the old tree: whatever it did, it must not be a new crash type
                    self.fail(f"validate_config crashed: {err!r}")
                self.assertIn("loads[1] must be an object.", problems)
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run_text(project, "r1", "MATERIAL = 'ss304'\nCONSTRAINTS = [%r]\nLOADS = ['x']\n"
                                "ANALYSIS = {'nlgeom': True}\nGRAVITY = %r\n" % (PLAIN, GRAV))
            result = subprocess.run([sys.executable, "run.py", str(project), "r1"], cwd=REPO,
                                    capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn("UNEXPECTED ERROR", result.stderr)

    # ---- the gravity guard itself (F15): each of the four mutants must make one of these fail
    def test_valued_constraint_displacement_refusal_survives_a_gravity_branch_crash(self):
        # Valued constraint + GRAVITY, linear (no nlgeom): the displacement entry is found first, then the
        # gravity branch crashes on the non-dict load with nothing found INSIDE it, so only the guard in
        # unsupported_problems keeps the entry. Kills "guard removed" (AttributeError escapes), "always
        # re-raises" and "returns []" (empty list).
        from solving.analysis_options import refuse_unsupported, unsupported_problems
        for bad in self.NON_DICT:
            with self.subTest(load=bad):
                args = (self._plain_options(), [bad], None, self._gravity(), [PLAIN, DRIVEN])
                found = unsupported_problems(*args)
                self.assertEqual([b for b, _ in found], ["displacement_combination"])
                self.assertTrue(found[0][1].startswith(self.DISPLACEMENT))
                with self.assertRaises(PipelineError) as caught:
                    refuse_unsupported(*args)
                self.assertTrue(str(caught.exception).startswith(self.DISPLACEMENT))

    def test_valued_constraint_with_gravity_and_nlgeom_keeps_both_entries_in_order(self):
        from solving.analysis_options import unsupported_problems
        for bad in self.NON_DICT:
            with self.subTest(load=bad):
                found = unsupported_problems(self._options("nlgeom"), [bad], None, self._gravity(),
                                             [PLAIN, DRIVEN])
                self.assertEqual([b for b, _ in found],
                                 ["displacement_combination", "gravity_with_nlgeom_or_plasticity"])

    def test_a_gravity_branch_crash_with_nothing_found_still_crashes(self):
        # kills "swallows with nothing found": GRAVITY alone, a non-dict load, nothing refused first.
        from solving.analysis_options import refuse_unsupported, unsupported_problems
        for bad in self.NON_DICT:
            with self.subTest(load=bad):
                for call in (unsupported_problems, refuse_unsupported):
                    with self.assertRaises(AttributeError):
                        call(self._plain_options(), [bad], None,
                             self._gravity(), [PLAIN])

    def _plain_options(self):
        from solving.analysis_options import parse_analysis
        return parse_analysis(None)


class NoSolverNeededTests(unittest.TestCase):
    def test_importing_and_running_every_path_needs_neither_calculix_nor_gmsh(self):
        code = (
            "import sys\n"
            "from solving import presolve_checks as pc\n"
            "good = dict(constraints=[{'target': 'A', 'dof': [1]}], loads=[{'target': 'B', 'type': 'force',"
            " 'vector': [0, -1, 0]}], material_name='ss304')\n"
            "pc.check_presolve(**good, symmetry_plane='ab', validation_spec={'case': "
            "'cantilever_plastic_large_deflection', 'role': 'zzz'}, analysis_spec={'plasticity': True})\n"
            "bad = [m for m in ('gmsh', 'pygccx') if m in sys.modules]\n"
            "assert not bad, bad\n"
            "print('ok')\n")
        result = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True)
        self.assertEqual(result.stdout.strip(), "ok", result.stderr)


if __name__ == "__main__":
    unittest.main()
