"""
Global pipeline configuration.

Single source of truth for the unit system, solver executable locations and the
tolerances used by fingerprint resolution and analytical validation.

UNIT SYSTEM
-----------
CalculiX is unit-agnostic: it performs no unit conversion and no unit checking.
Consistency is entirely the responsibility of the input. This pipeline is locked
to the standard mechanical convention:

    length        mm
    force         N
    stress        MPa  (N/mm^2)
    mass          t    (tonne)
    density       t/mm^3
    time          s

Every material file must declare `unit_system` matching UNIT_SYSTEM below, and
every imported STEP file is force-converted to millimetres at import time. A
mismatch is a hard failure, never a warning.
"""

import os

# --------------------------------------------------------------------------- #
# Unit system
# --------------------------------------------------------------------------- #

UNIT_SYSTEM = "mm-N-MPa-t"
"""Identifier for the locked unit system. Material files must declare this."""

OCC_TARGET_UNIT = "MM"
"""Gmsh `Geometry.OCCTargetUnit`. Applied before every STEP import so that
geometry authored in metres or inches is converted to millimetres."""

# --------------------------------------------------------------------------- #
# Solver executables
# --------------------------------------------------------------------------- #

CCX_PATH = os.environ.get("CCX_PATH", "ccx")
"""Path to the CalculiX CrunchiX executable. Defaults to `ccx` on PATH.
Override with the CCX_PATH environment variable if the binary is elsewhere."""

CGX_PATH = os.environ.get("CGX_PATH", "cgx")
"""Path to CalculiX GraphiX. Not used by this pipeline - pygccx requires the
argument to exist, but no GUI call is ever made. CGX does not need to be
installed."""

CCX_NUM_THREADS = int(os.environ.get("CCX_NUM_THREADS", "4"))
"""Number of threads passed to the solver via OMP_NUM_THREADS."""

# --------------------------------------------------------------------------- #
# Fingerprint resolution tolerances (see tagging/fingerprint.py)
# --------------------------------------------------------------------------- #

FP_CENTROID_TOL = 1.0
"""Maximum allowed distance (mm) between a stored fingerprint centroid and a
candidate face centroid."""

FP_AREA_REL_TOL = 0.05
"""Maximum allowed relative difference in face area (5%)."""

FP_NORMAL_ANGLE_TOL_DEG = 5.0
"""Maximum allowed angle (degrees) between stored and candidate face normals.
Comparison is unsigned - see tagging/fingerprint.py for why."""

# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #

VALIDATION_REL_TOL = 0.05
"""Relative tolerance used when comparing a solved result against an analytical
closed-form solution. 5% accommodates the shear deflection that Euler-Bernoulli
beam theory omits, provided the beam is reasonably slender (L/h >= 20)."""
