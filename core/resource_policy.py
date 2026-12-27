"""
Resource policy: ceilings, limits and the guard that enforces them.

One module holds every provisional number of the run-mode resource policy
(OPERATOR_MANUAL.txt, section 9) so that the agent no longer has to follow
manual text to stay inside it: the code refuses.

EVERY VALUE BELOW IS PROVISIONAL. The node ceilings, the time limits and the
per-node memory figures were set from a small calibration (a 400 x 20 x 20 mm
beam on an 8 GiB machine, 2026-10-08) and may be lowered as calibration shows;
lower is always acceptable. They are not derived from theory.

The guard has three jobs:

  1. Preflight (before a solve): read the installed RAM, compute the solver
     budget, count the nodes of the BUILT mesh, and refuse to solve above the
     node ceiling or above the memory estimate.
  2. Time limit (during a solve): solving/solve_runner.py terminates the solver
     process when the limit for the analysis kind is exceeded and reports it as
     a clean stop.
  3. Prediction (before a mesh is built): a requested element size is converted
     to a predicted node count so that a size that would exceed a ceiling can be
     refused without meshing.

A refusal raises ResourceStop (a PipelineError). run.py reports it as a clean
stop with exit code 3 ("stopped by the resource policy"), never as
a crash and never as a completed run.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from core import run_layout
from core.logging_setup import PipelineError, get_logger

log = get_logger(__name__)

GIB = 1024 ** 3
KIB = 1024

# --------------------------------------------------------------------------- #
# Provisional limits (all PROVISIONAL; lower is acceptable)
# --------------------------------------------------------------------------- #

NODE_CEILING_LINEAR = 100_000
"""PROVISIONAL. Hard node ceiling for a linear run (measured: 100,636 nodes took
2.5 GB and 37 s on the calibration beam)."""

NODE_CEILING_NONLINEAR = 300_000
"""PROVISIONAL. Hard node ceiling for a nonlinear (large deflection) or plastic
run. The owner raised it from 50,000 to 300,000 on 2026-11-25. Still provisional:
only 11,000-48,000-node nonlinear solves have been measured. The memory budget
(check_nodes) still applies on top of this ceiling."""

TARGET_NODES_LINEAR = 20_000
"""PROVISIONAL. Target node count of the 'easy' density, linear runs."""

TARGET_NODES_NONLINEAR = 10_000
"""PROVISIONAL. Target node count of the 'easy' density, nonlinear or plastic."""

TARGET_NODES_MODAL = TARGET_NODES_LINEAR
"""PROVISIONAL until G5.1.2.i measures a modal solve. Target node count of the 'easy' density of a
modal run (ANALYSIS "type": "modal"): the linear target, 20,000, with no measured basis of its own.
The ONE value of it (G5.1.2.d3): the tet sizing loop, the hex target and the menu read it only
through target_nodes(KIND_MODAL); no other file holds a number for it."""

TARGET_NODES_BUCKLING = TARGET_NODES_LINEAR
"""PROVISIONAL until G5.2.2.k measures a buckling solve. Target node count of the 'easy' density of
a buckling run (ANALYSIS "type": "buckling"): the linear target, 20,000, with no measured basis of
its own. The ONE value of it (G5.2.2.e): the tet sizing loop, the hex target and the menu read it
only through target_nodes(KIND_BUCKLING); no other file holds a number for it."""

TIME_LIMIT_LINEAR_S = 5 * 60
"""PROVISIONAL. Per-solve time limit, linear runs (5 minutes)."""

TIME_LIMIT_NONLINEAR_S = 30 * 60
"""PROVISIONAL, pending a larger nonlinear measurement. Per-solve time limit,
nonlinear or plastic runs (30 minutes)."""

BUDGET_FRACTION = 0.7
"""PROVISIONAL, owner raised 2026-11-25 from 0.5 to 0.7. The solver memory budget
is this fraction of installed RAM (5.6 GiB on an 8 GiB machine; it applies to
every machine, it is a fraction and not a local value). RISK: on 8 GiB machines
the 2026-10 measurements showed a 2.0 mm tet solve needing 4.0 GB resident plus
8.2 GB swap, so a 70 percent budget leaves little for the operating system. The
memory guard of the solve (solving/solve_runner.py: it ends a solver whose
memory passes this budget) and the time limits still apply and are not affected."""

OVERRIDABLE_REASONS = ("memory_budget", "node_ceiling")
"""The only stops the user may knowingly accept for ONE run (run.py
--accept-resource-risk REASON). NEVER overridable: ram_minimum (checked before
any other limit, in solver_budget_bytes), the per-solve time limit and the
memory guard of the solve (both in solving/solve_runner.py, which has no access
to this override)."""

REASON_MESH_STOPPED = "mesh_stopped"
"""Reason of the exit-3 refusal in run.py of a mesh that a sizing check (thickness,
target_unreachable, memory_budget, node_ceiling) rejected and that has not been replaced. Never overridable."""

MINIMUM_RAM_BYTES = 8 * GIB
"""PROVISIONAL. Registered minimum installed RAM. Below it nothing is run."""

RAM_MINIMUM_TOLERANCE = 0.9
"""PROVISIONAL. The installed-RAM minimum is compared with this fraction of
MINIMUM_RAM_BYTES, because some systems report slightly less than the installed
amount (Windows excludes hardware-reserved memory, so an 8 GB machine can read
about 7.8 GiB). macOS reports exactly 8 GiB for an 8 GB machine."""

MEMORY_BASE_BYTES = int(0.25 * GIB)
"""PROVISIONAL. Fixed part of the memory estimate (Python and the solver's own
baseline)."""

KIB_PER_NODE_TET = 30
"""PROVISIONAL. Memory estimate per node, tetrahedra (measured: 16 to 28 KiB per
node total, 28 KiB marginal; earlier measurements up to 29 KiB)."""

KIB_PER_NODE_HEX = 50
"""PROVISIONAL. Memory estimate per node, hexahedra (earlier measurements up to
47 KiB per node; not re-measured)."""

MODAL_BYTES_PER_NODE_PER_MODE = 144
"""PROVISIONAL (no measured basis; G5.1.2.i measures a modal solve). The term a modal run adds
to the memory estimate, per node and per requested mode: 3 degrees of freedom x 8 bytes x
(5 x modes Lanczos vectors, the solver's ncv = 5 x modes, + the modes kept) = 144 bytes. The
mass matrix and ARPACK's work array of ncv squared are NOT counted.
A buckling run (G5.2.2.c) takes the same 144 bytes per node per buckling factor: CalculiX *BUCKLE
uses 4 x factors Lanczos vectors plus the factors (SCOUT G5.2.1.a line 17, buckles.f read in the
development source, not 2.23), + the factors kept; the geometric stiffness matrix and the
factorisation of the static solve that the step makes first are NOT counted. PROVISIONAL until
G5.2.2.k."""

SIZING_C = 2.08
"""PROVISIONAL. Calibration constant of the mesh-sizing procedure,
h = C * (V / N_target)^(1/3). Fitted on a prismatic beam; parts with curvature
or thin walls depart from it and rely on the iteration."""

ACCEPT_WINDOW = 0.30
"""PROVISIONAL. A mesh within this fraction of the target node count is accepted."""

FLOOR_DIVISOR = 8
"""PROVISIONAL. Never mesh finer than (thinnest dimension) / FLOOR_DIVISOR."""

MAX_ITERATIONS = 5
"""PROVISIONAL. Maximum remesh iterations of the sizing procedure."""

MIN_ELEMENTS_ACROSS = 2
"""PROVISIONAL. At least this many elements across the thinnest dimension."""

TEST_NODE_CEILING_ENV = "FEA_TEST_NODE_CEILING"
"""Environment variable for TESTS ONLY: a whole number >= 1 that LOWERS the node ceiling of every
analysis kind to min(the pipeline's ceiling, the value). It never raises a limit. It lets a test show a
node-ceiling stop on a tiny mesh instead of building a mesh above the real ceiling (owner, 2026-12-27:
light testing). Unset or empty: no effect. Any other value: PipelineError naming the variable."""

TEST_MEMORY_BUDGET_ENV = "FEA_TEST_MEMORY_BUDGET_MB"
"""Environment variable for TESTS ONLY: a whole number >= 1 (MiB) that LOWERS the solver memory budget to
min(the pipeline's budget, the value). It never raises the budget, and it also lowers the memory guard of
the solve, which reads the same budget. Unset or empty: no effect. Any other value: PipelineError."""


def env_test_limit(name: str) -> int | None:
    """The value of the test-limit variable `name` (TEST_NODE_CEILING_ENV or TEST_MEMORY_BUDGET_ENV), or
    None when it is unset or empty. A value that is not a whole number >= 1 raises PipelineError: a typo
    must never leave the real limit in force while the caller believes a lower one is."""
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return None
    text = raw.strip()
    if not (text.isascii() and text.isdigit()) or int(text) < 1:
        raise PipelineError(
            f"{name}={raw!r} is not a whole number of 1 or more. This variable is for tests only and "
            f"can only lower a limit; unset it to use the pipeline's own limit. Nothing was meshed or "
            f"solved because of it.")
    return int(text)


def env_test_limit_lines() -> list[str]:
    """One line per test limit in force (empty when none is set), for the resource-check line."""
    lines = []
    ceiling = env_test_limit(TEST_NODE_CEILING_ENV)
    if ceiling is not None:
        lines.append(f"TEST LIMIT in force: {TEST_NODE_CEILING_ENV}={ceiling} (the pipeline's own node "
                     f"ceiling: {NODE_CEILING_LINEAR:,} linear, {NODE_CEILING_NONLINEAR:,} nonlinear)")
    budget = env_test_limit(TEST_MEMORY_BUDGET_ENV)
    if budget is not None:
        lines.append(f"TEST LIMIT in force: {TEST_MEMORY_BUDGET_ENV}={budget} (the pipeline's own budget: "
                     f"{BUDGET_FRACTION * 100:.0f} percent of the installed RAM)")
    return lines


KIND_LINEAR = "linear"
KIND_NONLINEAR = "nonlinear"
KIND_MODAL = "modal"
"""G5.1.2.b: the kind of a modal run (ANALYSIS "type": "modal"). It takes the LINEAR node ceiling
and time limit, and the node target TARGET_NODES_MODAL (G5.1.2.d3; equal to the linear one): all
PROVISIONAL for a modal run until G5.1.2.i."""
KIND_BUCKLING = "buckling"
"""G5.2.2.c: the kind of a buckling run (ANALYSIS "type": "buckling") in the resource check before a
solve. It takes the LINEAR node ceiling (NODE_CEILING_LINEAR) and time limit (TIME_LIMIT_LINEAR_S),
the node target TARGET_NODES_BUCKLING (G5.2.2.e; equal to the linear one), and the memory term of
MODAL_BYTES_PER_NODE_PER_MODE per buckling factor: all PROVISIONAL for a buckling run until
G5.2.2.k. Since G5.2.2.e the mesh sizing reads a buckling run as this kind too
(meshing.mesh_sizing.run_kind), so `fea mesh` names it ("buckling run")."""
KINDS = (KIND_LINEAR, KIND_NONLINEAR, KIND_MODAL, KIND_BUCKLING)
"""Every analysis kind the resource policy knows. Any other word is refused, never sized as
linear in silence."""

EXIT_CODE_RESOURCE_STOP = 3
"""run.py exit code for a clean stop by the resource policy (a refusal that is
reported to the user, or a time/memory stop). Distinct from 1 (error) and 2 (untrusted
result)."""


def override_command(project_dir, run_name: str, reason: str) -> str | None:
    """The command a USER types to accept one overridable stop for one run, or None.

    None when the project is not directly under the workspace projects folder (the
    `fea` command takes a project NAME and rebuilds the path, so any other location
    would print a command that fails) or when a name is empty: no placeholder is ever
    printed. Names with spaces are double-quoted.
    """
    from core import workspace

    if not project_dir or not run_name:
        return None
    project_dir = Path(project_dir)
    if project_dir.resolve().parent != workspace.projects_dir().resolve() or not project_dir.name:
        return None

    def quoted(text: str) -> str:
        return f'"{text}"' if any(c.isspace() for c in text) else text

    # WINDOWS-UNTESTED [W-001]: "./fea" is the macOS/Linux launcher form; on Windows the
    # launcher is fea.bat | RISK: LOW | VERIFY: the printed command form must be the one a
    # Windows user types (not checked: fea.bat not read)
    return f"./fea run {quoted(project_dir.name)} {quoted(run_name)} --accept-resource-risk {reason}"


STEP_RUN = "run"    # default: the stop belongs to a solve ("NOT SOLVED")
STEP_MESH = "mesh"  # the `fea mesh` command: nothing was solved, the mesh was not accepted


def stop_message(headline: str, measured: str, limit: str, options: list[str],
                 step: str = STEP_RUN) -> str:
    """The one format of every exit-3 message: the cause, the measured and the
    limiting value, the choices open to the user, and one short footer: the stop is not
    solved (or the mesh not accepted) and the choice is the user's (true for stops with and
    without an accept path).

    step: STEP_RUN (default, text unchanged) or STEP_MESH, whose footer says the mesh was
    not accepted. Both footers start with "\n  Exit code 3" (the stored mesh stop text is
    cut at that prefix)."""
    if step not in (STEP_RUN, STEP_MESH):
        raise ValueError(f"unknown stop step {step!r}")
    verdict = "mesh NOT accepted." if step == STEP_MESH else "NOT SOLVED."
    lettered = "\n".join(f"    ({chr(ord('a') + i)}) {text}" for i, text in enumerate(options))
    return (
        f"{headline}\n"
        f"  Measured : {measured}\n"
        f"  Limit    : {limit}\n"
        f"  Options for the user:\n{lettered}\n"
        f"  Exit code 3: {verdict} The choice is the user's."
    )


class ResourceStop(PipelineError):
    """The resource policy stopped the run (or a mesh size) cleanly.

    Attributes:
        reason: short machine-readable code, one of "ram_minimum",
            "node_ceiling", "memory_budget", "time_limit", "memory_exceeded",
            "thickness", "target_unreachable", "mesh_stopped" (run.py only: the mesh
            on disk was rejected by a sizing check and has not been replaced; its detail names the
            stored reason and the stored numbers).
    """

    def __init__(self, message: str, reason: str = "resource_policy", detail: dict | None = None):
        super().__init__(message)
        self.reason = reason
        self.detail = detail or {}
        """Machine-readable numbers of the stop (nodes, estimate_bytes, budget_bytes,
        ram_bytes, ceiling, mesher, kind), used by the menu's question."""
        self.before_build = None
        self.record_written = None
        """Two facts of a MESH request (GM.1.2.e), None = not established. They are set only by
        meshing.mesh_sizing.size_tet_mesh / size_hex_mesh, on the stop they re-raise:
        before_build = the stop came before this request's mesh was built; record_written = the
        record of THIS stop was stored in the run's mesh_state.json (True only after
        mesh_run_state.set_stop returned in that call). A stop raised anywhere else keeps None."""


# --------------------------------------------------------------------------- #
# Analysis kind
# --------------------------------------------------------------------------- #

def analysis_kind(analysis_options) -> str:
    """'modal' when the parsed settings' type is "modal"; 'buckling' when it is "buckling"
    (G5.2.2.c); for type "static" (or no type, or no settings) 'nonlinear' when large deflection or
    plasticity is on, else 'linear', exactly as before G5.1.2.b.

    Args:
        analysis_options: a solving.analysis_options.AnalysisOptions (or None).

    Raises:
        PipelineError: for any other type word (one line that names it): a kind this policy does
            not know is never sized as a linear run in silence.
    """
    from solving.analysis_options import BUCKLING, MODAL, STATIC

    type_word = getattr(analysis_options, "type", STATIC) if analysis_options is not None else STATIC
    if type_word == MODAL:
        return KIND_MODAL
    if type_word == BUCKLING:
        return KIND_BUCKLING
    if type_word != STATIC:
        raise PipelineError(
            f"The analysis type {type_word!r} has no resource limits in this version (known: "
            f"\"{STATIC}\", \"{MODAL}\" and \"{BUCKLING}\"), so the run is not sized or solved.")
    if analysis_options is not None and (
        getattr(analysis_options, "nlgeom", False)
        or getattr(analysis_options, "plasticity", False)
    ):
        return KIND_NONLINEAR
    return KIND_LINEAR


def _known_kind(kind: str) -> str:
    """`kind` itself when it is one of KINDS; else PipelineError naming the word."""
    if kind not in KINDS:
        raise PipelineError(
            f"The analysis kind {kind!r} has no resource limits in this version (known: "
            f"{', '.join(KINDS)}), so nothing is sized or solved for it.")
    return kind


def own_node_ceiling(kind: str) -> int:
    """The pipeline's own node ceiling of `kind`, before any test lowering; a modal and a buckling
    run take the linear one (PROVISIONAL for them)."""
    return NODE_CEILING_NONLINEAR if _known_kind(kind) == KIND_NONLINEAR else NODE_CEILING_LINEAR


def node_ceiling(kind: str) -> int:
    """The node ceiling of `kind` in force: own_node_ceiling, lowered by FEA_TEST_NODE_CEILING (tests
    only) when that is set and lower; it is never raised."""
    ceiling = own_node_ceiling(kind)
    lowered = env_test_limit(TEST_NODE_CEILING_ENV)
    return ceiling if lowered is None else min(ceiling, lowered)


def target_nodes(kind: str) -> int:
    """The default node target of `kind`: TARGET_NODES_LINEAR, TARGET_NODES_NONLINEAR or, for a
    modal run, TARGET_NODES_MODAL (equal to the linear one, PROVISIONAL until G5.1.2.i), and for a
    buckling run TARGET_NODES_BUCKLING (equal to the linear one, PROVISIONAL until G5.2.2.k;
    G5.2.2.e). Any other word: PipelineError (_known_kind)."""
    kind = _known_kind(kind)
    if kind == KIND_NONLINEAR:
        return TARGET_NODES_NONLINEAR
    if kind == KIND_MODAL:
        return TARGET_NODES_MODAL
    if kind == KIND_BUCKLING:
        return TARGET_NODES_BUCKLING
    return TARGET_NODES_LINEAR


def time_limit_seconds(kind: str) -> int:
    """The per-solve time limit of `kind`; a modal and a buckling run take the linear one
    (PROVISIONAL for them)."""
    return TIME_LIMIT_NONLINEAR_S if _known_kind(kind) == KIND_NONLINEAR else TIME_LIMIT_LINEAR_S


# --------------------------------------------------------------------------- #
# Installed RAM and budget (OS dependent)
# --------------------------------------------------------------------------- #

def installed_ram_bytes() -> int:
    """Installed physical RAM in bytes.

    macOS: `sysctl -n hw.memsize`. Linux: /proc/meminfo MemTotal. Windows:
    GlobalMemoryStatusEx through ctypes.

    Raises:
        PipelineError: if the amount cannot be read. The pipeline never guesses.
    """
    try:
        if sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True,
                                 text=True, timeout=10, check=True).stdout
            return int(out.strip())
        if sys.platform == "win32":
            # WINDOWS-UNTESTED [W-036]: installed RAM is read with GlobalMemoryStatusEx through ctypes (kernel32): the structure layout and the call follow the Win32 documentation and are exercised only through a stub on the Mac | RISK: MEDIUM | VERIFY: on a real Windows machine run python -c "from core import resource_policy as r; print(r.installed_ram_bytes())" and compare with Settings > System > About (installed RAM)
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                raise OSError("GlobalMemoryStatusEx failed")
            return int(status.ullTotalPhys)
        # Linux and other POSIX systems.
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) * 1024
        raise OSError("MemTotal not found in /proc/meminfo")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise PipelineError(
            f"Installed RAM could not be read ({type(exc).__name__}: {exc}). The "
            f"resource policy needs it to set the solver memory budget, so the run "
            f"is stopped rather than guessing."
        ) from exc


def solver_budget_bytes(ram_bytes: int | None = None, step: str = STEP_RUN) -> int:
    """The solver memory budget: BUDGET_FRACTION of the installed RAM.

    Raises:
        ResourceStop: if the installed RAM is below the registered minimum.
    """
    ram = installed_ram_bytes() if ram_bytes is None else int(ram_bytes)
    if ram < MINIMUM_RAM_BYTES * RAM_MINIMUM_TOLERANCE:
        raise ResourceStop(
            stop_message(
                "RAM BELOW THE REGISTERED MINIMUM.",
                f"{ram / GIB:.1f} GiB installed",
                f"at least {MINIMUM_RAM_BYTES / GIB:.0f} GiB",
                ["move to a machine with enough memory (raise the budget)",
                 "the RAM minimum is fixed in the pipeline (provisional); no setting or "
                 "flag of any command lowers it"],
                step=step),
            reason="ram_minimum",
        )
    budget = int(ram * BUDGET_FRACTION)
    lowered = env_test_limit(TEST_MEMORY_BUDGET_ENV)
    return budget if lowered is None else min(budget, lowered * 1024 * 1024)


def memory_estimate_bytes(nodes: int, mesher: str, modes: int = 0) -> int:
    """Estimated solver memory: 0.25 GiB plus 30 KiB per node (tet) or 50 KiB (hex), plus, for a
    modal run, nodes x modes x MODAL_BYTES_PER_NODE_PER_MODE (144 bytes), and for a buckling run
    (G5.2.2.c) the same with `modes` = the number of buckling factors. The term is PROVISIONAL (no
    measured basis; G5.1.2.i, G5.2.2.k): the mass matrix, the geometric stiffness matrix, the
    static solve of a buckling step and ARPACK's work array of ncv squared are not counted. modes=0
    (the default, every caller but the preflight of a modal or a buckling solve) gives exactly the
    estimate of before G5.1.2.b."""
    per_node = KIB_PER_NODE_HEX if mesher == "hex" else KIB_PER_NODE_TET
    return (MEMORY_BASE_BYTES + int(nodes) * per_node * KIB
            + int(nodes) * int(modes) * MODAL_BYTES_PER_NODE_PER_MODE)


# --------------------------------------------------------------------------- #
# Counting nodes of a built mesh
# --------------------------------------------------------------------------- #

def count_mesh_nodes(mesh_path: Path) -> int:
    """Number of nodes of a Gmsh .msh file, read from its $Nodes header.

    Supports format 4.x (header: entityBlocks numNodes minTag maxTag) and 2.x
    (header: numNodes). Only the header is read, so the call is instant.

    Raises:
        PipelineError: if the file is missing or has no readable $Nodes header.
    """
    mesh_path = Path(mesh_path)
    if not mesh_path.is_file():
        raise PipelineError(f"Mesh file not found: {mesh_path}")
    version = None
    with open(mesh_path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            text = line.strip()
            if text == "$MeshFormat":
                version = handle.readline().split()[0]
            elif text == "$Nodes":
                fields = handle.readline().split()
                if version is not None and version.startswith("4"):
                    return int(fields[1])
                return int(fields[0])
    raise PipelineError(f"No $Nodes section found in {mesh_path}; cannot count its nodes.")


# --------------------------------------------------------------------------- #
# The guard
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Preflight:
    """What the guard established before a solve."""
    kind: str
    nodes: int
    mesher: str
    ceiling: int
    ram_bytes: int
    budget_bytes: int
    estimate_bytes: int
    time_limit_s: int
    overrides: tuple = ()
    """Human-readable lines for each limit the user knowingly accepted."""
    modes: int = 0
    """G5.1.2.b: the mode count of a modal run (G5.2.2.c: the number of buckling factors of a
    buckling run), whose memory term the estimate holds; 0 otherwise."""

    def summary(self) -> str:
        text = (
            f"Resource check: {self.nodes:,} nodes ({self.mesher}, {self.kind}); "
            f"ceiling {self.ceiling:,}; memory estimate {self.estimate_bytes / GIB:.2f} GiB "
            f"of a {self.budget_bytes / GIB:.1f} GiB budget (installed "
            f"{self.ram_bytes / GIB:.1f} GiB); time limit {self.time_limit_s // 60} min."
            + "".join(f"\n  {line}" for line in self.overrides)
            + "".join(f"\n  {line}" for line in env_test_limit_lines())
        )
        if self.kind == KIND_MODAL:
            term = self.nodes * self.modes * MODAL_BYTES_PER_NODE_PER_MODE
            text += (f"\n  Modal run: the ceiling, the time limit and the term of {self.modes} "
                     f"modes ({term / GIB:.2f} GiB) are PROVISIONAL (not measured for a modal run).")
        elif self.kind == KIND_BUCKLING:
            term = self.nodes * self.modes * MODAL_BYTES_PER_NODE_PER_MODE
            text += (f"\n  Buckling run: the ceiling, the time limit and the term of {self.modes} "
                     f"buckling factors ({term / GIB:.2f} GiB) are PROVISIONAL (not measured for a "
                     f"buckling run).")
        return text


def check_nodes(nodes: int, mesher: str, kind: str, ram_bytes: int | None = None,
                what: str = "The mesh", accepted: tuple = (),
                project_dir=None, run_name: str | None = None,
                offer_override: bool = False, command: str | None = None,
                step: str = STEP_RUN, size_given: bool | None = None,
                modes: int = 0) -> Preflight:
    """Refuse a node count above the ceiling or above the memory budget.

    Args:
        nodes: node count (actual, or predicted for a size not yet built).
        project_dir, run_name: only the caller that knows them (run.py) passes them; they
            put the user's override command into option (c). Without them no command is shown.
        offer_override: True only for the caller that can apply an override (run.py's
            preflight_for_run). Predicted-size callers leave it False: their stop shows no
            solve-anyway option, because nothing there can accept it.
        command: the command of the caller when offer_override is False, as the user types it
            (for example `fea mesh`); the stop then says that no setting or flag OF THAT COMMAND
            changes the limit. None makes no claim about any command.
        step: STEP_RUN (default) or STEP_MESH. STEP_MESH is passed only by `fea mesh`: the
            headline says "NOT accepted for solving", the footer says the mesh was not accepted,
            and for a hex mesh option (b) names a larger --size. Default texts are unchanged.
        size_given: only with STEP_MESH. True: the user typed --size, so option (b) names a larger
            --size. False: the pipeline chose the size from the node target, so (b) names a lower
            --target-nodes. None: the old text (hex names --size, tet the generic phrase).
        mesher: 'tet' or 'hex'.
        kind: KIND_LINEAR, KIND_NONLINEAR, KIND_MODAL or KIND_BUCKLING (any other word:
            PipelineError).
        ram_bytes: installed RAM (read from the machine when None).
        what: the subject of the message ("The mesh", "A size of 2 mm" ...).
        accepted: reasons (subset of OVERRIDABLE_REASONS) the user knowingly
            accepted for this one run. Only those checks are skipped, and each
            skip is recorded in Preflight.overrides. The RAM minimum is checked
            first and can never be accepted.
        modes: the mode count of a modal run (G5.1.2.b) or the number of buckling factors of a
            buckling run (G5.2.2.c); only preflight_for_run passes it, so `fea mesh` and every
            other caller check such a mesh without that memory term.

    Raises:
        ResourceStop: above the registered RAM minimum check, the ceiling, or the
            budget. Never solves, never guesses; the message says what to ask.
    """
    ram = installed_ram_bytes() if ram_bytes is None else int(ram_bytes)
    budget = solver_budget_bytes(ram, step)
    ceiling = node_ceiling(kind)
    estimate = memory_estimate_bytes(nodes, mesher, modes)
    accepted = tuple(accepted)
    unknown = [a for a in accepted if a not in OVERRIDABLE_REASONS]
    if unknown:
        raise PipelineError(f"These resource stops cannot be overridden: {', '.join(unknown)}. "
                            f"Only {', '.join(OVERRIDABLE_REASONS)} can.")
    detail = {"nodes": int(nodes), "mesher": mesher, "kind": kind, "ceiling": ceiling,
              "ram_bytes": ram, "budget_bytes": budget, "estimate_bytes": estimate}
    # What option (a) may say about overrides when offer_override is False: only what is true of
    # the named command, and nothing when no command is named (hard rule 13).
    mesh_step = step == STEP_MESH
    verdict = "NOT accepted for solving" if mesh_step else "NOT solved"
    if mesh_step and size_given is False:
        coarser = "use a lower node target (`fea mesh --target-nodes <lower>`)"
    elif mesh_step and (size_given is True or mesher == "hex"):
        coarser = "use a coarser element size (`fea mesh --size <larger>`)"
    else:
        coarser = "use a coarser mesh or a smaller model"
    scope = f" of {command}" if command else ""
    no_flag = f"; no setting or flag{scope} " if command else ""

    def option_c(reason: str, text: str) -> list[str]:
        if not offer_override:
            return []
        command = override_command(project_dir, run_name, reason)
        return [f"{text} ({command}); the override is recorded" if command
                else f"{text}; the override is recorded"]

    overrides = []
    if nodes > ceiling and "node_ceiling" in accepted:
        overrides.append(f"RESOURCE LIMIT OVERRIDDEN BY USER: node ceiling {nodes:,} nodes "
                         f"vs {ceiling:,} allowed")
    if estimate > budget and "memory_budget" in accepted:
        overrides.append(f"RESOURCE LIMIT OVERRIDDEN BY USER: memory budget "
                         f"{estimate / GIB:.2f} GiB estimated vs {budget / GIB:.2f} GiB budget")
    if nodes > ceiling and "node_ceiling" not in accepted:
        own = own_node_ceiling(kind)
        limit_text = (f"{ceiling:,}-node ceiling (provisional)" if ceiling >= own
                      else f"{ceiling:,}-node ceiling, lowered for a test by {TEST_NODE_CEILING_ENV} "
                           f"(the pipeline's own: {own:,})")
        raise ResourceStop(
            stop_message(
                f"NODE CEILING EXCEEDED. {what} is {verdict}.",
                f"{nodes:,} nodes ({mesher}, {kind} run)",
                limit_text,
                (([coarser] + option_c("node_ceiling",
                                       "solve anyway, this one run only, at the risk of swapping to disk, "
                                       "running very slowly or crashing"))
                 if offer_override else
                 ["the node ceiling is fixed in the pipeline (provisional)"
                  + (no_flag + "raises it" if command else ""),
                  coarser]),
                step=step),
            reason="node_ceiling", detail=detail,
        )
    if estimate > budget and "memory_budget" not in accepted:
        raise ResourceStop(
            stop_message(
                f"MEMORY BUDGET EXCEEDED. {what} is {verdict}.",
                f"{nodes:,} nodes ({mesher}); estimated {estimate / GIB:.2f} GiB",
                (f"{budget / GIB:.2f} GiB solver budget ({BUDGET_FRACTION * 100:.0f} percent of "
                 f"{ram / GIB:.1f} GiB installed)" if budget >= int(ram * BUDGET_FRACTION) else
                 f"{budget / GIB:.2f} GiB solver budget, lowered for a test by {TEST_MEMORY_BUDGET_ENV} "
                 f"(the pipeline's own: {int(ram * BUDGET_FRACTION) / GIB:.2f} GiB, "
                 f"{BUDGET_FRACTION * 100:.0f} percent of {ram / GIB:.1f} GiB installed)"),
                (([coarser] + option_c("memory_budget",
                                       "solve anyway, this one run only, at the risk of swapping or a crash"))
                 if offer_override else
                 ["use a machine with more RAM (the budget fraction is fixed in the pipeline"
                  + (no_flag + "changes it)" if command else ")"),
                  coarser]),
                step=step),
            reason="memory_budget", detail=detail,
        )
    return Preflight(kind=kind, nodes=int(nodes), mesher=mesher, ceiling=ceiling,
                     ram_bytes=ram, budget_bytes=budget, estimate_bytes=estimate,
                     time_limit_s=time_limit_seconds(kind), overrides=tuple(overrides),
                     modes=int(modes))


def preflight_for_run(run_dir: Path, analysis_options, ram_bytes: int | None = None,
                      accepted: tuple = (), project_dir=None,
                      run_name: str | None = None) -> Preflight:
    """The preflight run.py calls before solving: count the BUILT mesh's nodes and
    apply check_nodes with the run's mesher type and analysis kind (and, for a modal run, its
    mode count, G5.1.2.b; for a buckling run, its number of buckling factors, G5.2.2.c)."""
    from meshing import mesh_run_state

    run_dir = Path(run_dir)
    state = mesh_run_state.load_built_state(run_dir)
    mesher = state["mesher_type"] if state else "tet"
    nodes = count_mesh_nodes(run_layout.mesh_file(run_dir))
    kind = analysis_kind(analysis_options)
    modes = ((getattr(analysis_options, "modes", None) or 0)
             if kind in (KIND_MODAL, KIND_BUCKLING) else 0)
    return check_nodes(nodes, mesher, kind, ram_bytes,
                       accepted=accepted, project_dir=project_dir, run_name=run_name,
                       offer_override=True, modes=modes)


def predicted_nodes_from_size(volume_mm3: float, size_mm: float, c: float = SIZING_C) -> float:
    """Predicted tet node count of element size h: V * C^3 / h^3 (the calibration
    relation of the sizing procedure)."""
    return volume_mm3 * c ** 3 / size_mm ** 3


def predicted_nodes_from_base(base_nodes: int, base_size: float, size: float) -> float:
    """Predicted node count at `size`, scaled from a measured mesh: nodes grow with
    the cube of the refinement."""
    return base_nodes * (base_size / size) ** 3
