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

# --------------------------------------------------------------------------- #
# Finite-strain bar: plasticity together with geometric nonlinearity (D12), v1
# --------------------------------------------------------------------------- #
#
# validate_bar_plastic_finite_strain (postprocessing/validation.py) applies
# ONLY to a run with both ANALYSIS["nlgeom"] and ANALYSIS["plasticity"] True;
# every number below is read from the N1/N2 measurement JSON
# (scratchpad/nlpl_output/step4_identity_checks.json,
# step3_bar_schedule_sweep.json, step2_increment_sweep.json), re-verified by
# an independent re-computation from the plasticity_bar_finite_strain
# benchmark's own saved results during this task's A9 acceptance solves - see
# that benchmark's run notes. H1 is the closed Hencky form: ln(lambda) =
# sigma/E + ep, sigma = table(ep), lateral log strain = -nu*sigma/E - ep/2,
# F = sigma * A (A the CURRENT, deformed cross-section).

VALIDATION_FINITE_STRAIN_FORCE_REL_TOL = 1e-4
"""PROVISIONAL (D12), calibrated from observed values, not tuned to pass.
Relative tolerance on identity (i): |F_applied - mean(S11) * A_current| /
F_applied, A_current from the extreme displaced node coordinates of the
section (N1 step4 method). Measured across every N1/N2 bar run (elastic
control through e0p20, default/sched_a/sched_b schedules): worst observed
magnitude about 1.388e-5 (e0p02, default schedule). This tolerance is about
7.2 times that worst observed value."""

VALIDATION_FINITE_STRAIN_TABLE_REL_TOL = 5e-5
"""PROVISIONAL (D12), calibrated from observed values, not tuned to pass.
Relative tolerance on identity (ii): |mean S11 - table(mean PEEQ)| /
table(mean PEEQ), for YIELDED runs only (the elastic control has no table
value to compare against - identity (ii) is skipped for it, not gated; its
own raw ratio against the FIRST curve point, reported only, is about -48
percent and is expected to be large and uninformative, not a near-miss).
Measured across every N1/N2 yielded bar run: worst observed magnitude about
4.885e-6 (e0p02, default schedule). This tolerance is about 10.2 times that
worst observed value."""

VALIDATION_FINITE_STRAIN_VOLUME_REL_TOL = 1e-5
"""PROVISIONAL (D12), calibrated from observed values, not tuned to pass.
Relative tolerance on identity (iii): |J - exp((1 - 2*nu) * mean(S11) / E)| /
J, J = (1 + e) * area_ratio (kinematic volume ratio against the elastic-law
volume check). Measured across every N1/N2 bar run, elastic and plastic:
worst observed magnitude about 2.884e-7 (e0p20, sched_b). This tolerance is
about 35 times that worst observed value - looser than (i)/(ii)'s margins
because this identity is, by construction, an elastic-volume check and is
expected to hold far tighter than the other two; the wider margin leaves
room for a different platform's floating-point summation order without
narrowing below what was actually observed."""

VALIDATION_FINITE_STRAIN_DEVIATION_REL_TOL = 0.05
"""PROVISIONAL (D12), calibrated from observed values, not tuned to pass.
Relative tolerance on identity (v): |e_FE / e_H1 - 1|, the loaded-face
engineering strain against H1 solved for the APPLIED FORCE (never from the
FE-measured stress - that would be circular). H1 is a CLOSED FORM of the
Hencky finite-strain law; CalculiX's own finite-strain plasticity formulation
deviates from it by a measured, strain-dependent amount that GROWS with
strain (not time-step noise - N1/N2 found it converges with increment count
to a stable value): about +0.16, +0.72, +1.37 percent in STRESS at e=0.02,
0.10, 0.20 (single element, N=400 increments).

RE-VERIFIED DURING THIS TASK on the real plasticity_bar_finite_strain mesh at
20 increments (the NL_PLASTIC schedule, N1/N2's sched_a): solving H1 properly
for the applied force (not reading it off the FE stress) gives e_H1 =
0.099999... and 0.19999... at the e0p10 and e0p20 loads (confirming the N1
loads were sized correctly), against the FE-measured e_FE = 0.098924 and
0.195465 - a STRAIN deviation of about -1.08 percent at e0p10 and -2.27
percent at e0p20, combining the stress-law deviation above with the
schedule's own ~0.2/0.45 percent increment deficit (NL_PLASTIC_INITIAL_
INCREMENT's docstring). This is the worst-case margin check for this
tolerance: 5 percent is about 2.2x the worst observed combined deviation
(e0p20), not the much larger margin a stress-only comparison would suggest -
stated plainly here because the strain deviation at e0p20 is closer to this
tolerance than the stress numbers alone implied. This gate protects against a
GROSS error (for example a hardening curve read as engineering rather than
true stress-strain, which would be wrong by tens of percent at these
strains), not against the known, measured H1-vs-CalculiX model deviation
itself, which this gate is not trying to close out."""

VALIDATION_FINITE_STRAIN_UNIFORMITY_REL_TOL = 1e-5
"""PROVISIONAL (D12), calibrated from observed values, not tuned to pass.
Relative tolerance on identity (iv) (uniformity): (max - min) of S11, and
separately of PEEQ, over the body's nodes, relative to their own means.

OBSERVED VALUE, STATED PLAINLY: every N1/N2 bar run measured (elastic
control through e0p20, every schedule) showed a body-wide S11 and PEEQ
spread of EXACTLY 0.0 - re-verified directly from the raw .frd results
during this task (not merely the rounded JSON), confirmed down to full
float64 precision: every node in the uniaxial bar's body reports the
identical stress and plastic-strain value for a given run. This is physically
expected (uniform uniaxial stress state, no free-surface effects in a
prismatic bar loaded on its end faces) and is NOT an artefact to paper over.

The task's own instruction ("ten times the worst value you read... rounded up
to one significant digit") assumed a nonzero worst value would be read; the
real worst value read is 0.0, and ten times zero is still zero - a threshold
of exactly 0.0 would fail on ANY nonzero floating-point noise on a different
platform or mesh, which is not the gate's intent (it exists to catch a
genuinely NON-uniform field - for example a bent or twisted bar from a
boundary-condition mistake - not to demand bit-for-bit uniformity). This
tolerance is instead set from the smallest principled nonzero floor
available: the .frd result file's own output precision (6 significant
figures per field value, i.e. a relative quantisation floor of about 1e-6),
rounded up to one significant digit as the task's own rule asks, applied to
that floor rather than to the literal zero observed. This is reported as a
finding, not silently substituted: see validate_bar_plastic_finite_strain's
own docstring and the task's acceptance report for the exact re-verification."""

VALIDATION_FINITE_STRAIN_UNYIELDED_DEVIATION_REL_TOL = VALIDATION_FINITE_STRAIN_DEVIATION_REL_TOL
"""Same provisional tolerance as VALIDATION_FINITE_STRAIN_DEVIATION_REL_TOL,
applied to an UNYIELDED (elastic) control run's strain deviation against H1
reduced to its own elastic form (lambda = exp(sigma/E), no plastic term) -
see validate_bar_plastic_finite_strain's docstring for why the elastic
control skips identity (ii) (no table value exists below yield)."""


# --------------------------------------------------------------------------- #
# Plasticity + large deflection on a cantilever: validation case
# "cantilever_plastic_large_deflection" (plastic-cantilever-gate-and-tolerances loop)
# --------------------------------------------------------------------------- #
#
# The clauses, the tolerance rule and the verdict order are fixed by the Tester's PREREG_1
# (agent loop 2026-10-17_plastic-cantilever-gate-and-tolerances; development record outside this
# repository, no longer kept) and PREREG_2.
# THE FOUR CALIBRATED TOLERANCES BELOW ARE SET, PROVISIONAL, exactly as PREREG_2 section 4 states
# them (tol = ceil_to_0.05_percent(max(3 W, floor)); k = 3 is a convention, not a statistical bound).
# W is the largest error over the two round-1 cells (4.0 and 3.5 mm at 350 N), which were SPENT as
# the development set for the twin observable; three of the four values are the ASSUMED FLOOR (3 W is
# smaller), only d(sin) is 3 W (measured). They were then VERIFIED OUT OF SAMPLE (TEST_2, round 2) on
# V1 3.0 mm / 350 N (mesh only), V2 3.5 mm / 400 N (load only, 400 N is a seen load), V3 3.0 mm /
# 400 N (mesh and load): PASS, PASS, PASS with errors 5 to 20 times inside the tolerances. That is
# consistency with the reference, not accuracy. Each value must still not exceed the discrimination
# ceiling the validator computes at run time (at 250 N it does, so the validator is INCONCLUSIVE there).
# STATUS: round-1 calibration ended INCONCLUSIVE (stop rule S8): the linear-twin d(sin) observable was wrong (sin versus theta); round 2 fixed the observable (theta); verification passed V1, V2, V3 on out-of-sample cells; tolerances are PROVISIONAL; the case is still without a menu path (INCOMPLETE, PENDING: menu path)
# CURRENT (2026-12-17): the 'PENDING: menu path' above is dated; the case now has a menu path (guided setup, known-answer entry, tagging/setup_run.py). It stays tet-only with PROVISIONAL tolerances.
# PROVISIONAL. Do not change these values by hand; a change needs a new pre-registered calibration.
# PROVISIONAL: one platform (macOS arm64, CalculiX 2.23), one geometry.

VALIDATION_PLASTIC_LD_DY_REL_TOL = 0.006
"""PROVISIONAL. 0.006 = 0.60 percent: the ASSUMED FLOOR (not measured; 3 W = 0.37 percent from
W 0.12354 percent is below it). Relative tolerance of the beyond-station tip displacement dy against
the reference, clause C2. A fraction (0.01 = 1 percent)."""

VALIDATION_PLASTIC_LD_DSIN_REL_TOL = 0.004
"""PROVISIONAL. 0.004 = 0.40 percent: 3 W, measured (W 0.12094 percent, 3 W 0.363 rounded up to 0.05).
Relative tolerance of d(sin theta) between station and tip, clause C2."""

VALIDATION_PLASTIC_LD_R_PP_TOL = 0.006
"""PROVISIONAL. 0.006 = 0.60 percentage points: the ASSUMED FLOOR (not measured; W 0.02068 pp).
Tolerance of the within-pair nlgeom effect, clause C3, in absolute
FRACTION points (0.006 = 0.6 percentage points); shared by e_R (dy) and e_Rs (d(theta), PREREG_2)."""

VALIDATION_PLASTIC_LD_C4_REL_TOL = 0.003
"""PROVISIONAL. 0.003 = 0.30 percent: the ASSUMED FLOOR (not measured; W 0.01668 percent).
Relative tolerance of the elastic control against beam theory with shear, clause C4. Must not exceed VALIDATION_PLASTIC_LD_C4_CAP."""

VALIDATION_PLASTIC_LD_C4_CAP = 0.01
"""PREREG 4.1: the control tolerance is never looser than the existing D11 control constant
(VALIDATION_PLASTIC_CANTILEVER_CONTROL_REL_TOL, 1 percent). A larger C4 tolerance is refused."""

VALIDATION_PLASTIC_LD_FORCE_REL_TOL = 1e-4
"""Clause C1F, | |sum RF_y| - F_cfg | / F_cfg. An ASSUMED floor, not measured for this case: the
D12 force constant (VALIDATION_FINITE_STRAIN_FORCE_REL_TOL, worst bar value 1.388e-5), and the
existing equilibrium residuals of solved runs (<= 2.3e-6). PROVISIONAL."""

VALIDATION_PLASTIC_LD_C1_FRACTION = 1.0 / 3.0
"""Clause C1 tolerance = this fraction of the lever-arm effect (L - x_tip_ref)/x_tip_ref, with the
reference x_tip at the run's load (PREREG 2.5; 0.24 to 1.09 percent at 250 to 400 N)."""

VALIDATION_PLASTIC_LD_C1_MIN_TOL = 1e-4
"""A C1 tolerance below this cannot be resolved (the .frd quantisation and the face-mean scatter):
the clause is not gateable and the verdict is INCONCLUSIVE."""

VALIDATION_PLASTIC_LD_MIN_REACTION_FRACTION = 0.5
"""|sum RF_y| below this fraction of the configured force: the reaction data cannot support C1."""

VALIDATION_PLASTIC_LD_STATION_MM = 20.0
"""The gating station x1 (PREREG 2.2). Stations 30, 40 and 60 mm are reported only."""

VALIDATION_PLASTIC_LD_MIN_NODES = 30
"""Minimum node count of the slab and of the end face for the estimator (PREREG C0)."""

VALIDATION_PLASTIC_LD_CONTROL_MAX_MOMENT_FRACTION = 0.8
"""The elastic control's reference moment at the station, F Lrem, must not exceed this fraction of
the yield moment My (C0)."""

VALIDATION_PLASTIC_LD_CONTROL_MAX_PEEQ = 1e-6
"""The elastic control's FE maximum PEEQ must stay below this (C0)."""

VALIDATION_PLASTIC_LD_YIELD_MOMENT_FACTOR = 1.2
"""The nlgeom run counts as yielded when the reference moment at x1 is at least this multiple
of My (C0)."""

VALIDATION_PLASTIC_LD_DISCRIMINATION_K = 3.0
"""A gated tolerance must not exceed min(nlgeom effect, smallest break) / K at the run's load
(PREREG 4.3), computed at run time by the validator."""


# --------------------------------------------------------------------------- #
# Self-weight (gravity) validation cases (L1.2 Session B)
# --------------------------------------------------------------------------- #
# All PROVISIONAL: chosen by the Lead before any Session B solve (TOLERANCES_B.txt),
# informed by exploratory Session A measurements, not tuned to make a check pass.
# Coarse-mesh results are DIRECTION ONLY and never "validated" (rulebook 2.12).

VALIDATION_SELF_WEIGHT_TIP_REL_TOL = 0.01
"""PROVISIONAL. Cantilever self-weight: relative tolerance of the mean tip deflection
against Euler-Bernoulli rho*g*A*L^4/(8*E*I). This is the quantity that GATES. The
shear-corrected closed form (cantilever_udl_tip_deflection) is reported beside it and
does not gate."""

VALIDATION_SELF_WEIGHT_REACTION_REL_TOL = 0.001
"""PROVISIONAL. Hanging bar: relative tolerance of the corrected end reaction (a vector
residual against -rho*g*A*L along gravity, sign included), as a fraction of rho*g*A*L."""

VALIDATION_SELF_WEIGHT_STRESS_REL_TOL = 0.01
"""PROVISIONAL, POST-HOC (owner decision 2026-11-02, after the per-node and
one-element-station readings failed on the clamp end effect): hanging bar, every
slab-mean axial stress against rho*g*(distance from the free end)."""

VALIDATION_SELF_WEIGHT_SLAB_START_WIDTHS = 1.0
"""PROVISIONAL, POST-HOC. The first stress slab starts this many slab widths from the
clamp plane. The slab width is the MEASURED cross-section extent (the larger transverse
extent), never a typed number: 20 mm on the 400x20x20 beam."""

VALIDATION_SELF_WEIGHT_SLAB_END_FRACTION = 0.9
"""PROVISIONAL. The last stress slab ends no further than this fraction of the length
from the clamp (the free end has its own end effect)."""

VALIDATION_SELF_WEIGHT_AXIS_AMBIGUITY_REL = 0.05
"""PROVISIONAL. If the two largest extents of the result coordinates are within this
relative difference, the long axis is ambiguous and the validator refuses."""

VALIDATION_SELF_WEIGHT_ALIGN_DEGREES = 1.0
"""PROVISIONAL. The gravity direction must lie within this many degrees of a coordinate
axis, or the validator refuses (the closed forms need an axis-aligned load)."""

VALIDATION_SELF_WEIGHT_END_FRACTION = 0.01
"""PROVISIONAL. The nodes held along the long axis (and the cantilever tip tag) must sit
within this fraction of the length from an end of the part, or the validator refuses."""


# --------------------------------------------------------------------------- #
# Prescribed-displacement validation case "bar_prescribed_displacement" (D1)
# --------------------------------------------------------------------------- #

VALIDATION_PRESCRIBED_REACTION_REL_TOL = 0.01
"""PROVISIONAL (1.0 %, set 2026-11-03 from the Tester's TOLERANCES_2.txt, not from the Builder's runs; was 0.03).
Relative tolerance of each gated reaction (driven entry, plain supports) against E A delta / L, as a fraction
of E A delta / L. Basis (MEASURED, DIRECTION ONLY, Smoke tier): the all-dof clamp end effect of CORRECT runs
was at most 0.61 % (1.5e-3 to 1.7e-3 on 400 x 20 x 20 bars, up to 6.1e-3 on a 100 x 20 x 20 bar), for ss304 and
le10_steel, L/h from 5 to 20, tet and hex. Rule: 1.5 x the worst measured correct error (0.918 %), rounded up
to 0.01 because the validator prints the tolerance with "{:.1%}" and 1.0 % is the smallest value at or above
the rule that prints exactly. SCOPE: valid for the measured set only. A stocky bar with Poisson's ratio near
0.45 measured 1.6 to 1.7 % correct error, so a CORRECT run outside the measured set can FAIL. What it
catches: a value error of about 2 % and more, and about 1 % in one sign only (x0.99 on these bars gives about
-0.4 to -0.85 % and is NOT caught); it does NOT catch 0.25 %. Coarse results are DIRECTION ONLY."""
