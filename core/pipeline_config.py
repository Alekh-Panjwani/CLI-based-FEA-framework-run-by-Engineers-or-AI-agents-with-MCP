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

CCX_NUM_THREADS = int(os.environ.get("CCX_NUM_THREADS", "1"))
"""Number of threads passed to the solver via OMP_NUM_THREADS.

DEFAULTS TO 1 DELIBERATELY. DO NOT RAISE IT WITHOUT TESTING FIRST.

Multi-threaded direct solvers can contain data races. A race in the solver
does not crash and does not warn: CalculiX exits with status zero, writes a
complete result file, and the numbers in it are wrong - differently wrong on
every run. This has been observed in practice on CalculiX 2.23 built with
multi-threaded SPOOLES, where four threads produced peak displacements
scattered across roughly -0.02 to -4.05 mm against a correct -4.138 mm.

The analytical validation gate catches this on the commissioning case. It
cannot catch it anywhere else, because a real part has no closed-form answer
to compare against. Every production run is therefore unprotected, which is
why the safe value is the default rather than the fast one.

Before raising this, prove the solver is deterministic at the higher count on
your machine:

    python -m tools.check_solver_determinism <project> <run> --sweep

and set the highest reproducible value via the CCX_NUM_THREADS environment
variable. On meshes of the size this pipeline currently handles the solve
takes seconds either way, so the speed traded away is negligible."""

# --------------------------------------------------------------------------- #
# Fingerprint resolution tolerances (see tagging/fingerprint.py)
# --------------------------------------------------------------------------- #

# WINDOWS-UNTESTED [W-019]: the threaded equation-solver race (wrong answer, exit 0, no warning) is avoided by CCX_NPROC_EQUATION_SOLVER=1: measured on macOS arm64 (Homebrew CalculiX 2.23, SPOOLES solver) and on Windows with Guido Dhondt's CalculiX 2.23 build, which solves with PaStiX (T11, run 6, both Windows versions): with the pin the sweep at 1, 2, 4 and 8 threads reproduced exactly (6 trials each) and with the pin removed the same model at 4 threads was NON-DETERMINISTIC (recorded, not asserted); the pipeline pins the variable on every solve; other Windows builds and other or larger models are untested | RISK: HIGH | VERIFY: on any other Windows CalculiX build, or for a larger model, run python -m tools.check_solver_determinism <project_dir> <run_name> --sweep; results must reproduce exactly (tolerance 1e-12) at every thread count the pipeline uses
CCX_EQUATION_SOLVER_THREADS = int(os.environ.get("CCX_EQUATION_SOLVER_THREADS", "1"))
"""Threads for CalculiX's equation solver, passed as CCX_NPROC_EQUATION_SOLVER.

PINNED TO 1. This is the layer that was shown to be defective.

Isolation testing on CalculiX 2.23 (arm64, Homebrew tap build, linked against
both libgomp and Apple Accelerate) localised the non-determinism precisely:

    CCX_NPROC_EQUATION_SOLVER=1   determinism fully restored at 4 OpenMP threads
    VECLIB_MAXIMUM_THREADS=1      no effect

So the defect is in the SPOOLES threaded factorisation, not in nested
parallelism between OpenMP and Accelerate. Unpinned at four threads, the same
model returned peak displacements of 0.536 mm and 4.141 mm on different runs
against a correct 4.141 mm - an 87% error, with CalculiX exiting cleanly and
logging nothing either time.

solve_runner.py sets this on every solve, overwriting whatever is in the
environment. That is deliberate: a fix that lives in a shell export is one
forgotten terminal away from being absent, and its absence is silent.

With this pinned, raising CCX_NUM_THREADS parallelises element assembly while
leaving factorisation serial. Prove any higher value on your own machine with
the determinism self-test before relying on it."""

FP_CENTROID_TOL = 1.0
"""Maximum allowed distance (mm) between a stored fingerprint centroid and a
candidate face centroid."""

FP_AREA_REL_TOL = 0.05
"""Maximum allowed relative difference in face area (5%)."""

FP_LENGTH_REL_TOL = 0.05
"""Maximum allowed relative difference in edge length (5%)."""

FP_NORMAL_ANGLE_TOL_DEG = 5.0
"""Maximum allowed angle (degrees) between stored and candidate directions -
face normals or edge tangents. Comparison is unsigned; see
tagging/fingerprint.py for why."""

# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #

VALIDATION_REL_TOL = 0.05
"""Relative tolerance used when comparing a solved result against an analytical
closed-form solution. 5% accommodates the shear deflection that Euler-Bernoulli
beam theory omits, provided the beam is reasonably slender (L/h >= 20)."""

# --------------------------------------------------------------------------- #
# Geometric nonlinearity (large deflection), v1
# --------------------------------------------------------------------------- #

STEP_TIME_PERIOD = 1.0
"""Duration of the *STATIC step. The full load is always applied over this one
time period - there is no multi-stage loading in v1."""

NL_INITIAL_INCREMENT = 0.1
"""Size of the first time increment for a geometrically nonlinear step."""

NL_MIN_INCREMENT = 1e-5
"""Smallest increment CalculiX may subdivide down to before giving up."""

NL_MAX_INCREMENT = 1.0
"""Largest increment CalculiX may take in a single step."""

# --------------------------------------------------------------------------- #
# Plasticity together with geometric nonlinearity (D12), v1
# --------------------------------------------------------------------------- #

NL_PLASTIC_INITIAL_INCREMENT = 0.05
"""PROVISIONAL (D12, 2026-10-05). Size of the first time increment, used ONLY
when ANALYSIS switches on both nlgeom and plasticity (solving/pygccx_builder.py
selects this schedule exclusively for that combination; the nlgeom-only,
plasticity-only and linear schedules are untouched).

WHY A DEDICATED SCHEDULE: measured on the plasticity_bar finite-strain
benchmark (N1/N2, CalculiX 2.23), the DEFAULT schedule (NL_INITIAL_INCREMENT
above, which settles at 6 increments for this combination) leaves the
loaded-face engineering strain about 0.9 percent low at an applied e=0.10 and
about 1.9 percent low at e=0.20, against the increment-converged limit (the
same bar re-solved at 6, 20, 50 and 200 increments). 20 increments (this
schedule) leave about 0.2 and 0.45 percent low at the same two strain levels -
roughly 4x tighter than the default - while 50 increments narrow that further
to about 0.09 and 0.33 percent, and 200 (fully converged, for reference only)
to about 0.08 and 0.31 percent.

Equal to NL_PLASTIC_MAX_INCREMENT so the step takes a FIXED increment size
(1.0 / 0.05 = 20 increments over STEP_TIME_PERIOD, no cutback needed for the
N1/N2 benchmark loads) rather than ramping up from a smaller first increment -
deliberately simpler than the nlgeom-only schedule's adaptive start, because
the combined physics (path-dependent plasticity AND a changing shape) was
measured to need every increment roughly equally sized, not a small first step
that then grows.

COST TRADE-OFF: 50 increments would cost roughly 2.5x the solve time of 20
for about 0.1 to 0.15 percentage points less strain error (e.g. 0.2% to 0.09%
at e=0.10); 200 increments cost roughly 10x for a further ~0.02 points. 20 was
chosen as the schedule default because it brings the deficit from "visible at
the second significant figure" (default, 6 increments) to "sub-0.5 percent",
without the much larger wall-clock cost of 50 or 200 - see the plasticity_bar
_finite_strain benchmark's own run notes for the per-run solve times measured
during N2.

PROVISIONAL: calibrated from these observed deficits, not tuned to make any
gate pass - the gates compare against the independent closed form H1, not
against the increment-converged FE limit used only to justify this choice."""

NL_PLASTIC_MAX_INCREMENT = 0.05
"""PROVISIONAL (D12, 2026-10-05). Equal to NL_PLASTIC_INITIAL_INCREMENT so the
combined nlgeom+plasticity step takes a fixed 20 increments
(1.0 / 0.05) over STEP_TIME_PERIOD. See NL_PLASTIC_INITIAL_INCREMENT's
docstring for the measured justification. NL_MIN_INCREMENT (unchanged) still
bounds how far CalculiX may subdivide a cutback, if one ever occurs."""


VALIDATION_LARGE_DEFLECTION_REL_TOL = 0.01
"""Relative tolerance for the large-deflection validation case, against the
closed-form elastica solution. Provisional - see Gate 5 of the nonlinear v1
implementation prompt: justified only if the Phase B benchmark runs stay
inside it, not tuned to make them pass."""

# --------------------------------------------------------------------------- #
# Plasticity validation (force-driven uniaxial bar), v1
# --------------------------------------------------------------------------- #

VALIDATION_PLASTIC_CONTROL_REL_TOL = 0.0005
"""PROVISIONAL, calibrated from observed errors (decision D10, 2026-10-04), not
tuned to make a run pass. Relative tolerance on the loaded-face displacement of
the plastic bar's ELASTIC CONTROL (applied stress at or below yield): it sizes
any boundary-condition or coupling error before a plasticity result is
believed. If the control misses this, the boundary conditions are fixed before
any plastic result is read.

The original placeholder was 0.005 (0.5 percent), chosen before any run with no
derivation. The plasticity_bar benchmark's elastic_control run measured a real
relative error of about -1.0e-6; this tolerance (0.0005, 0.05 percent) is about
500 times that observed error - tolerant of another solver build or mesh, while
no longer three orders of magnitude looser than what was actually measured.
Still provisional until the benchmark has run on a second platform and a
different mesh."""

VALIDATION_PLASTIC_REL_TOL = 0.001
"""PROVISIONAL, calibrated from observed errors (decision D10, 2026-10-04), not
tuned to make a run pass. Relative tolerance on the loaded-face displacement of
the plastic bar's plastic cases (applied stress above yield).

The original placeholder was 0.01 (1 percent), matching the large-deflection
benchmark's own provisional value with no derivation of its own. The
plasticity_bar benchmark's three plastic runs measured real relative errors
between about -1.2e-6 and -4.1e-6 (worst case: p129); this tolerance (0.001,
0.1 percent) is about 244 times that worst observed error - tolerant of
another solver build or mesh, while no longer three to four orders of
magnitude looser than what was actually measured. Still provisional until the
benchmark has run on a second platform and a different mesh."""

# --------------------------------------------------------------------------- #
# Plasticity validation (cantilever under a transverse tip load), v1
# --------------------------------------------------------------------------- #

VALIDATION_PLASTIC_CANTILEVER_CONTROL_REL_TOL = 0.01
"""PROVISIONAL, calibrated from observed errors (decision D11, 2026-10-04), not
tuned to make a run pass. Relative tolerance on the elastic control's own
D_FE(x1) (loaded-face deflection minus the slab-measured w(x1) and
theta(x1)*(L-x1), i.e. the deflection beyond a station x1=20mm) against beam
theory with the Timoshenko shear term, for the plasticity_cantilever
benchmark's 3.5mm tetrahedral mesh.

Measured during this benchmark's own design (Phase 1c measurements, before
any committed code): the slab-averaged elastic control's error against beam
theory with shear, at x1=20/30/40mm on the 3.5mm mesh, stayed within about
+0.19 / -0.12 percent (worst observed magnitude about 0.19 percent, slab
half-width = element size). This tolerance (0.01, 1 percent) is about 5 times
that worst observed magnitude - tolerant of another solver build or mesh,
while much tighter than an untested guess would be. Mesh-specific (3.5mm);
still provisional until the benchmark has run on a second platform."""

VALIDATION_PLASTIC_CANTILEVER_INCREMENT_REL_TOL = 0.05
"""PROVISIONAL, calibrated from observed errors (decision D11, 2026-10-04), not
tuned to make a run pass. Relative tolerance on the plastic increment of tip
deflection BEYOND a station x1=20mm (FE increment, scaled-control-subtracted,
against the beam-theory plastic increment derived from a perfectly-plastic
rectangular-section curvature law), for the plasticity_cantilever benchmark's
3.5mm tetrahedral mesh.

Measured during this benchmark's own design (Phase 1c measurements, before
any committed code): on the 4.0, 3.5 and 2.5mm meshes, at x1=20mm, 1x slab
half-width (slab half-width = mesh element size, the width this benchmark
uses), the worst observed relative error against the POINT reference (beam
theory evaluated exactly at x1) at 104N and 112N was about 1.64 percent (the
5mm mesh is noisier - up to 4.6 percent - and is deliberately not part of
this benchmark's gated mesh). This tolerance (0.05, 5 percent) is about 3
times that worst observed error on the meshes this benchmark actually uses -
tolerant of another solver build or mesh, while not three or more times
looser than what was actually measured.

The point reference itself carries a small, measured slab-averaging bias
(see validate_cantilever_plastic_increment's own docstring). Checked against
a LIKE-FOR-LIKE reference (beam theory passed through the same slab
averaging the FE measurement uses, removing that bias), the worst observed
error over the same three meshes and both slab widths (1x and 2x) was about
1.9451 percent - a margin of about 2.6 times under this same 5 percent
tolerance, close to but slightly tighter than the roughly 3x point-reference
margin above. The whole-tip plastic
increment (no station exclusion) is 17 to 43 percent below beam theory on
every mesh tried, because the clamp constrains a boundary layer of material
near the root; that quantity is reported, never gated. Mesh-specific
(3.5mm); still provisional until the benchmark has run on a second platform."""
