"""
Mesh sizing driver: the procedure of OPERATOR_MANUAL.txt section 9.3.

It chooses an element size from the part's volume and thinnest dimension so that
the mesh has about the target number of nodes, and stops (reports to the user) when
the mesh would be too big or too coarse. Every numeric constant comes from
core/resource_policy.py and is PROVISIONAL there.

The procedure, exactly:

  1. MEASURE the part: volume V and thinnest dimension t.
  2. CHOOSE the target node count N_target (20,000 linear; 10,000 nonlinear or
     plastic; modal as linear, PROVISIONAL: core.resource_policy.target_nodes)
     unless the caller gives a size or a node count.
  3. COMPUTE the opening size h = C * (V / N_target)^(1/3), never below t/8.
  4. BUILD the mesh and COUNT the actual nodes.
  5. ITERATE: within 30 percent of the target accept; otherwise rescale h by
     (N / N_target)^(1/3) (up if too many nodes, down if too few) but never
     finer than t/8; at most five iterations.
  6. HARD STOP: a final mesh above the node ceiling, or above the memory budget,
     is not solved: ResourceStop (reason node_ceiling / memory_budget), which the
     caller turns into a resource stop (exit 3).
  7. THICKNESS CHECK: at least two elements across the thinnest dimension
     (t / h >= 2); otherwise ResourceStop (reason thickness) naming the node
     count that would be needed and whether it fits the ceiling.
  8. REPORT one line: size, nodes, iterations (report_line()).

For hexahedra a node target is met by an EXACT search and not by the loop (GM.3.2.b1):
the node count of a structured HEX20 mesh is known exactly from its division counts, so
every mesh the size rule can give is counted by arithmetic and the one nearest to the
target is taken (hex_target_plan). A target that decides no single mesh (none within
the window, or two equally near) stops with TargetUndecided before anything is built.

A size given by the caller bypasses the loop (step 3 to 5) but not the guard
(steps 6 and 7), and a size whose predicted node count is far above the ceiling
is refused before any meshing.
"""

from __future__ import annotations

import decimal
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from core import resource_policy as policy, run_layout
from core.logging_setup import PipelineError, get_logger
from meshing import mesh_run_state

log = get_logger(__name__)

PREDICTION_REFUSAL_FACTOR = 1.5
"""PROVISIONAL. A requested size is refused without meshing when its PREDICTED
node count exceeds this multiple of the ceiling (the prediction is only
accurate to about 20 percent; the actual count is checked after meshing)."""


# --------------------------------------------------------------------------- #
# Result types
# --------------------------------------------------------------------------- #

@dataclass
class SizingResult:
    """Outcome of a sizing run."""
    size: float                      # element size (tet) or representative size (hex), mm
    nodes: int
    iterations: int
    kind: str
    mesher: str
    thinnest: float
    volume: float
    elements_across: float
    history: list[tuple[int, float, int]] = field(default_factory=list)  # (iteration, size, nodes)
    note: str = ""
    divisions: tuple[int, int, int] | None = None   # hex: (axial, across_a, across_b)

    def report_line(self) -> str:
        """Step 8: the one-line report."""
        label = "Mesh" if self.mesher == "tet" else "Mesh (hex)"
        extra = ""
        if self.divisions is not None:
            extra = f" ({self.divisions[0]} x {self.divisions[1]} x {self.divisions[2]} divisions)"
        return (f"{label}: element size {self.size:g} mm, {self.nodes:,} nodes, "
                f"{self.iterations} iteration(s){extra}.")


@dataclass
class PartMeasure:
    """Step 1: what is measured from the STEP file."""
    volume: float
    area: float
    spans: list[float]               # sorted bounding-box spans, smallest first
    thinnest: float
    sweepable: bool
    axis_index: int | None = None


# --------------------------------------------------------------------------- #
# Step 1: measurement
# --------------------------------------------------------------------------- #

def thinnest_dimension(volume: float, area: float, spans: list[float], sweepable: bool,
                       cross_spans: list[float] | None) -> float:
    """The thinnest dimension t of the sizing procedure.

    A SWEEPABLE part whose axis is aligned with a global axis (a prism: a beam,
    a plate with or without a hole): the smallest of its three bounding-box spans
    (the two cross-section spans and the axial length - a thick plate's thinnest
    dimension is its thickness, a beam's is its section). Otherwise: the smaller
    of the smallest bounding-box span and 2V/A (V volume, A total surface area).
    """
    if sweepable and cross_spans:
        return float(min(cross_spans))
    return float(min(spans[0], 2.0 * volume / area))


def measure_part(step_path: Path) -> PartMeasure:
    """Measure volume, surface area, bounding-box spans and the thinnest
    dimension of a single-solid STEP file. Read-only; uses its own Gmsh session.

    Raises:
        PipelineError: a STEP file that is missing, has no solid or several
            solids (from the classifier and the importer).
    """
    from meshing import gmsh_import
    from tools.sweep_classifier import classify_sweepability

    step_path = Path(step_path)
    verdict = classify_sweepability(str(step_path))      # manages its own Gmsh session
    gmsh = gmsh_import.import_step(step_path)
    try:
        x0, y0, z0, x1, y1, z1 = gmsh.model.getBoundingBox(-1, -1)
        volume = sum(gmsh.model.occ.getMass(3, tag) for _, tag in gmsh.model.getEntities(3))
        area = sum(gmsh.model.occ.getMass(2, tag) for _, tag in gmsh.model.getEntities(2))
    finally:
        gmsh_import.finalize_gmsh()
    raw = [x1 - x0, y1 - y0, z1 - z0]
    spans = sorted(raw)
    sweepable = verdict.status == "SWEEPABLE"
    axis_index = None
    cross_spans = None
    if sweepable and verdict.axis is not None:
        axis = [abs(float(c)) for c in verdict.axis]
        index = max(range(3), key=lambda i: axis[i])
        if axis[index] >= math.cos(math.radians(1.0)):
            axis_index = index
            cross_spans = list(raw)         # two cross-section spans and the axial length
    thinnest = thinnest_dimension(volume, area, spans, sweepable, cross_spans)
    return PartMeasure(volume=volume, area=area, spans=spans, thinnest=thinnest,
                       sweepable=sweepable, axis_index=axis_index)


# --------------------------------------------------------------------------- #
# Steps 3 to 5: the loop (pure; the mesh builder is injected)
# --------------------------------------------------------------------------- #

def opening_size(volume: float, target_nodes: int, thinnest: float,
                 c: float = policy.SIZING_C) -> float:
    """Step 3: h = C (V / N_target)^(1/3), at least t/8, rounded to 0.001 mm."""
    floor = round(thinnest / policy.FLOOR_DIVISOR, 3)
    return max(round(c * (volume / target_nodes) ** (1.0 / 3.0), 3), floor)


FLAT_EXPONENT = 0.05
"""PROVISIONAL. A fitted exponent at or below this means the node count does not
respond to the element size (a smooth solid has about 3): treated as flat."""


def fit_power_law(history: list[tuple[int, float, int]],
                  target_nodes: int) -> tuple[float, float] | None:
    """Fit nodes = a * h**(-p) through the two measured points nearest the target
    (nearest in log of the node count) and return (p, a). None when the fit is
    degenerate: fewer than two points, equal sizes, or a non-positive count."""
    pts = [(h, n) for _, h, n in history if h > 0 and n > 0]
    if len(pts) < 2:
        return None
    pts.sort(key=lambda hn: abs(math.log(hn[1] / target_nodes)))
    (h1, n1), (h2, n2) = pts[0], pts[1]
    if h1 == h2:
        return None
    p = math.log(n2 / n1) / math.log(h1 / h2)          # n = a h^-p
    a = n1 * h1 ** p
    if not (math.isfinite(p) and math.isfinite(a)):
        return None
    return p, a


def next_size(history: list[tuple[int, float, int]], target_nodes: int, h: float,
              nodes: int) -> tuple[float, float | None]:
    """The size to try next and the fitted exponent p (None when the cube-root
    rule was used). Iteration 2 has one point: cube-root rule. From two points on:
    the power law through the two points nearest the target, solved for the target
    count; a degenerate fit falls back to the cube-root rule. The result is NOT
    clamped here (the caller checks it against the bounds and stops early)."""
    fit = fit_power_law(history, target_nodes)
    if fit is not None:
        p, a = fit
        if p > FLAT_EXPONENT:
            try:
                return (a / target_nodes) ** (1.0 / p), p
            except OverflowError:
                pass
        return float("inf"), p              # flat or inverted: no finite size reaches it
    return h * (nodes / target_nodes) ** (1.0 / 3.0), None


def _unreachable(history, target_nodes, thinnest, floor, max_size, h_needed, p,
                 mesher: str = "tet") -> policy.ResourceStop:
    nearest_h, nearest_n = min(((h, n) for _, h, n in history),
                               key=lambda hn: abs(math.log(max(hn[1], 1) / target_nodes)))
    if math.isfinite(h_needed):
        need = f"{h_needed:.4g} mm"
    else:
        need = "no finite size (the node count does not fall as the size grows)"
    side = "finer than" if h_needed < floor else "coarser than"
    bound = floor if h_needed < floor else max_size
    bound_name = ("the finest allowed size (thickness / 8)" if h_needed < floor
                  else "the largest sensible size (half the part's longest dimension)")
    steps = ", ".join(f"{h:g} mm -> {n:,}" for _, h, n in history)
    return policy.ResourceStop(
        policy.stop_message(
            f"SIZING TARGET UNREACHABLE: node count is almost insensitive to element "
            f"size here (fitted exponent p = {p:.2f}; a smooth solid has p near 3), so "
            f"the {target_nodes:,}-node target would need a size {side} {bound_name} "
            f"({bound:g} mm). The sizing loop stopped after {len(history)} iteration(s) "
            f"instead of spending the rest.",
            f"nearest achievable {nearest_n:,} nodes at {nearest_h:g} mm "
            f"(measured: {steps}); size needed for the target: {need}",
            f"{target_nodes:,}-node target, size within [{floor:g}, {max_size:g}] mm",
            [f"choose another node target (--target-nodes) or element size (--size) "
             f"within the allowed range",
             f"no setting or flag of `fea mesh` accepts the nearest achievable mesh "
             f"({nearest_n:,} nodes); only option (a) changes the outcome"],
            step=policy.STEP_MESH),
        reason="target_unreachable",
    )


def sizing_loop(build: Callable[[float], int], target_nodes: int, volume: float,
                thinnest: float, c: float = policy.SIZING_C,
                first_size: float | None = None,
                max_size: float | None = None,
                mesher: str = "tet") -> tuple[float, int, list[tuple[int, float, int]], str]:
    """Steps 3 to 5. `build(h)` meshes at size h and returns the node count.

    Iteration 1 uses the cube-root opening size; iteration 2 the cube-root update
    (one point only); from two measured points on, the update is a power-law fit
    through the two points nearest the target (fit_power_law, next_size). Every
    size is clamped to [t/8, max_size]. If the fit says the target needs a size
    outside those bounds the loop stops AT ONCE with a ResourceStop
    (reason "target_unreachable", exit 3).

    Returns:
        (size, nodes, history, note) for the LAST mesh built (the one on disk).
        note says why the loop stopped: "within 30 percent of the target",
        "at the finest allowed size (thickness / 8)", "no change in size" or
        "iteration limit".

    Raises:
        ResourceStop: the target is unreachable within the bounds.
    """
    floor = round(thinnest / policy.FLOOR_DIVISOR, 3)
    ceiling_size = float("inf") if max_size is None else max(round(max_size, 3), floor)
    h = first_size if first_size is not None else opening_size(volume, target_nodes, thinnest, c)
    history: list[tuple[int, float, int]] = []
    note = "iteration limit"
    for iteration in range(1, policy.MAX_ITERATIONS + 1):
        h = min(max(round(h, 3), floor), ceiling_size)
        nodes = int(build(h))
        history.append((iteration, h, nodes))
        log.info("Sizing iteration %d: %g mm -> %d nodes (target %d)", iteration, h, nodes, target_nodes)
        low = (1.0 - policy.ACCEPT_WINDOW) * target_nodes
        high = (1.0 + policy.ACCEPT_WINDOW) * target_nodes
        if low <= nodes <= high:
            note = "within 30 percent of the target"
            break
        if h <= floor and nodes < low:
            note = "at the finest allowed size (thickness / 8)"
            break
        if iteration == policy.MAX_ITERATIONS:
            break
        h_new, p = next_size(history, target_nodes, h, nodes)
        if p is not None and not (floor <= h_new <= ceiling_size):
            raise _unreachable(history, target_nodes, thinnest, floor, ceiling_size, h_new, p, mesher)
        h_new = min(max(round(h_new, 3), floor), ceiling_size)
        if h_new == h:
            note = "no change in size"
            break
        h = h_new
    size, nodes = history[-1][1], history[-1][2]
    return size, nodes, history, note


# --------------------------------------------------------------------------- #
# Steps 6 and 7: the stops
# --------------------------------------------------------------------------- #

def _size_rounded_down(size: float) -> float:
    """`size` rounded DOWN to the 6 significant digits that `:g` prints, so the printed
    size is never coarser than the size needed and cannot hit the thickness check again."""
    return float(decimal.Context(prec=6, rounding=decimal.ROUND_DOWN).create_decimal(size))


def thickness_stop(volume: float, thinnest: float, size: float, kind: str, mesher: str,
                   c: float = policy.SIZING_C) -> None:
    """Step 7: raise ResourceStop (reason 'thickness') if fewer than two elements
    span the thinnest dimension. The message lists the options."""
    across = thinnest / size
    if across >= policy.MIN_ELEMENTS_ACROSS:
        return
    needed_size = _size_rounded_down(thinnest / policy.MIN_ELEMENTS_ACROSS)
    needed_nodes = int(policy.predicted_nodes_from_size(volume, needed_size, c))
    ceiling = policy.node_ceiling(kind)
    fits = "fits within" if needed_nodes <= ceiling else "EXCEEDS"
    raise policy.ResourceStop(
        policy.stop_message(
            f"THICKNESS CHECK FAILED: too few elements across the thinnest dimension "
            f"({thinnest:g} mm) at an element size of {size:g} mm. The mesh is NOT "
            f"accepted for solving.",
            f"{across:.2f} elements across",
            f"at least {policy.MIN_ELEMENTS_ACROSS} elements across (element size "
            f"{needed_size:g} mm or finer)",
            [f"mesh finer with `fea mesh --size {needed_size:g}` (or smaller): about "
             f"{needed_nodes:,} nodes would be needed, which {fits} the "
             f"{ceiling:,}-node ceiling for a {kind} run",
             "no setting or flag of `fea mesh` accepts a mesh that fails this check "
             "(every element size, including --size, is checked)"],
            step=policy.STEP_MESH),
        reason="thickness",
        # The numbers of this stop as computed, for `fea mesh --json` (GM.1.2.e); the text above
        # and the stop record on disk are unchanged. elements_across is thinnest / size, unrounded.
        # needed_nodes is the forecast of the TET relation (policy.predicted_nodes_from_size): on
        # hex it is not the node count of the hex mesh of needed_size, so the machine key is None
        # there (not established). The TEXT above still prints the tet number on hex (known
        # defect, queued; the human text is not changed in GM.1.2.e).
        detail={"size": float(size), "thinnest": float(thinnest), "elements_across": float(across),
                "needed_size": float(needed_size),
                "needed_nodes": None if mesher == "hex" else int(needed_nodes),
                "ceiling": int(ceiling), "kind": kind, "mesher": mesher},
    )


# --------------------------------------------------------------------------- #
# Helpers shared by the tet and hex paths
# --------------------------------------------------------------------------- #

def _find_step(project_dir: Path) -> Path:
    geometry = Path(project_dir) / "geometry"
    files = sorted(p for p in geometry.glob("*") if p.suffix.lower() in (".step", ".stp"))
    if not files:
        raise PipelineError(f"No STEP file in {geometry}.")
    if len(files) > 1:
        raise PipelineError(
            f"Multiple STEP files in {geometry}: {[p.name for p in files]}. "
            f"A project holds exactly one geometry."
        )
    return files[0]


MISSING_RUN_HINT = ("Write the run configuration first (fea setup <project> <run> --config <file>); the mesher "
                    "never invents physical inputs.")


def run_kind(project_dir: Path, run_name: str) -> str:
    """Linear, nonlinear or modal (G5.1.2.b; core.resource_policy.analysis_kind), read from the
    run's ANALYSIS block WITHOUT executing run_config.py (a plain literal parse, so the
    bytecode-cache hazard cannot apply). G5.2.2.a: a buckling run is sized as linear (PROVISIONAL)."""
    from solving.analysis_options import BUCKLING, parse_analysis
    from tagging import copy_run

    config = run_layout.config_file(run_layout.require_existing_run(project_dir, run_name, MISSING_RUN_HINT))
    snapshot = copy_run.read_snapshot(config)
    analysis = snapshot.analysis
    if analysis is copy_run._UNREADABLE:
        raise PipelineError(f"ANALYSIS in {config} is not a plain literal; cannot size the mesh.")
    options = parse_analysis(analysis)
    if options.type == BUCKLING:
        # G5.2.2.a: PROVISIONAL until G5.2.2.k measures a buckling solve: meshed with the density of a
        # linear run. Only the MESH sizing maps it here; core.resource_policy.analysis_kind gives the
        # kind "buckling" (G5.2.2.c) to the resource check before a solve only (the linear numbers and
        # the memory term per buckling factor), so `fea mesh` keeps the kind word "linear".
        return policy.KIND_LINEAR
    return policy.analysis_kind(options)


def hex_node_count(nx: int, ny: int, nz: int) -> int:
    """Exact node count of a structured HEX20 (second-order incomplete) mesh with
    nx x ny x nz elements: corner nodes plus edge mid-nodes (20x2x2 gives 621)."""
    corners = (nx + 1) * (ny + 1) * (nz + 1)
    mids = nx * (ny + 1) * (nz + 1) + ny * (nx + 1) * (nz + 1) + nz * (nx + 1) * (ny + 1)
    return corners + mids


def hex_divisions_for_size(h: float, axial: float, side_a: float, side_b: float) -> tuple[int, int, int]:
    """Division counts for element size h: axial = round(L/h); across counts EVEN
    and at least 4 (provisional rule: odd counts read low in plasticity)."""
    def across(length: float) -> int:
        return max(4, 2 * round(length / (2.0 * h)))
    return max(1, round(axial / h)), across(side_a), across(side_b)


# --------------------------------------------------------------------------- #
# The exact search of a hex node target (GM.3.2.b1)
# --------------------------------------------------------------------------- #

SIZES_PER_MM = 1000
"""A size found by a search is stored with 3 decimals (round(h, 3) in sizing_loop): the sizes a
search can hand on are the whole multiples of 0.001 mm."""

UNDECIDED_GAP = "gap"
UNDECIDED_TIE = "tie"
TARGET_NOTE = "within 30 percent of the target"


@dataclass(frozen=True)
class HexCandidate:
    """One hex mesh the search may hand on: its exact node count, its division counts and the
    size that hex_divisions_for_size maps back to those counts."""
    nodes: int
    divisions: tuple[int, int, int]
    size: float

    def text(self) -> str:
        a, b, c = self.divisions
        return f"{self.nodes:,} nodes ({a} x {b} x {c} divisions, --size {size_text(self.size)})"


@dataclass(frozen=True)
class HexTargetPlan:
    """What hex_target_plan established, read only, before anything is built or written."""
    kind: str
    geometry: dict
    measure: PartMeasure
    target: int
    chosen: HexCandidate


class TargetUndecided(PipelineError):
    """A hex node target that does not decide ONE mesh: no acceptable mesh has a node count
    inside the window of the target (reason "gap"), or two are equally near it (reason "tie").
    Nothing was built and nothing of the run was written. It is NOT a ResourceStop: no resource
    limit was reached; the request has to change.

    Attributes:
        reason: UNDECIDED_GAP or UNDECIDED_TIE.
        target: the node target; default_target: True when no flag gave it.
        nearest_below, nearest_above: HexCandidate or None. gap: the nearest acceptable mesh
            with fewer / with more nodes than the target (None: there is none on that side).
            tie: the two meshes that tie, the lower count under nearest_below.
    """

    def __init__(self, message: str, reason: str, target: int, default_target: bool,
                 nearest_below: HexCandidate | None, nearest_above: HexCandidate | None):
        super().__init__(message)
        self.reason = reason
        self.target = int(target)
        self.default_target = bool(default_target)
        self.nearest_below = nearest_below
        self.nearest_above = nearest_above


def size_text(size: float) -> str:
    """A search size as it is printed: its 3 stored decimals, no trailing zeros (4.01, 5.195)."""
    return f"{size:.3f}".rstrip("0").rstrip(".")


def target_window(target: int) -> tuple[int, int]:
    """The lowest and the highest whole node count inside the window of a target, both ends
    inside: (100 - w) N <= 100 M <= (100 + w) N with w = policy.ACCEPT_WINDOW in percent
    (30: 7 N <= 10 M <= 13 N). Whole-number arithmetic, no float comparison."""
    percent = round(policy.ACCEPT_WINDOW * 100)
    return -((percent - 100) * target // 100), (100 + percent) * target // 100


def hex_candidates(axial: float, side_a: float, side_b: float, floor: float, top: float,
                   size_ok: Callable[[float], bool]) -> tuple[list[HexCandidate], int]:
    """Every hex mesh the ONE size rule gives for the sizes floor..top (mm, both ends inside),
    by arithmetic alone: no mesh is built and no check refuses a mesh here.

    The ONE size rule (hex_divisions_for_size) is asked, never restated: it is evaluated on the
    sizes a search can store (whole multiples of 0.001 mm). The counts it gives never rise with
    the size, so the sizes that give one division set stand side by side: each such interval is
    found by bisection on the rule itself. size_ok(size) is the thickness check (true for the
    finer sizes of an interval, false for the coarser ones); it only places the size INSIDE a
    division set: the size of a candidate is the MIDDLE of the part of its interval that
    size_ok accepts, so that a mesh the door can build is not refused for the size number
    alone; when size_ok accepts no size of the interval, the middle of the whole interval (the
    thickness check then stops that mesh with its own stop, should the target choose it). A
    candidate is kept only when the rule maps its size back to the same divisions.

    Returns:
        (candidates in order of rising size, narrow): narrow counts the division sets that have
        no storable size at all (an interval narrower than 0.001 mm: never built, never named).
    """
    first, last = round(floor * SIZES_PER_MM), round(top * SIZES_PER_MM)

    def divisions_at(index: int) -> tuple[int, int, int]:
        return hex_divisions_for_size(index / SIZES_PER_MM, axial, side_a, side_b)

    def last_true(low: int, high: int, holds: Callable[[int], bool]) -> int:
        """The last index of low..high for which holds() is true; holds(low) is true and it is
        true up to one index, false after it."""
        if holds(high):
            return high
        while high - low > 1:
            middle = (low + high) // 2
            if holds(middle):
                low = middle
            else:
                high = middle
        return low

    found: list[HexCandidate] = []
    narrow = 0
    start = first
    while start <= last:
        divisions = divisions_at(start)
        end = last_true(start, last, lambda index: divisions_at(index) == divisions)
        nodes = hex_node_count(*divisions)
        if end < last:
            narrow += max(0, divisions[0] - divisions_at(end + 1)[0] - 1)
        accepted_end = end
        if size_ok(start / SIZES_PER_MM):
            accepted_end = last_true(start, end, lambda index: size_ok(index / SIZES_PER_MM))
        size = ((start + accepted_end) // 2) / SIZES_PER_MM
        if hex_divisions_for_size(size, axial, side_a, side_b) == divisions:
            found.append(HexCandidate(nodes=nodes, divisions=divisions, size=size))
        else:
            narrow += 1
        start = end + 1
    log.debug("Hex target search: %d candidate meshes for sizes %g to %g mm; %d division sets "
              "with no storable size", len(found), floor, top, narrow)
    return found, narrow


def choose_hex_candidate(target: int, candidates: list[HexCandidate],
                         named: Callable[[HexCandidate], bool] | None = None
                         ) -> tuple[HexCandidate | None, str | None,
                                    HexCandidate | None, HexCandidate | None]:
    """The candidate a node target decides, or why it decides none. Pure whole-number arithmetic.

    Nearest = the smallest |nodes - target| among the candidates INSIDE the window
    (target_window, both ends inside). The choice is made among ALL candidates: whether the
    thickness check and the node ceiling accept the chosen mesh is theirs to say, after the
    choice, with their own stops. `named(candidate)` (None: every candidate) only says which
    meshes a stop may NAME: one those two checks accept (amendment A9).

    Returns (chosen, None, None, None), or (None, reason, below, above):
        UNDECIDED_GAP: no candidate inside the window; below / above = the nameable candidate
            with the highest count under the target / the lowest count over it (None: none on
            that side; of two with one count the finer size is named).
        UNDECIDED_TIE: two or more candidates inside the window are equally near; below / above
            = the tying one with the lowest / the highest count, None in the place of one that
            is not nameable. Never broken here (hard rule 13).
    """
    if named is None:
        def named(candidate: HexCandidate) -> bool:
            return True
    low, high = target_window(target)
    inside = [c for c in candidates if low <= c.nodes <= high]
    if not inside:
        under = [c for c in candidates if c.nodes < target and named(c)]
        over = [c for c in candidates if c.nodes > target and named(c)]
        below = max(under, key=lambda c: (c.nodes, -c.size)) if under else None
        above = min(over, key=lambda c: (c.nodes, c.size)) if over else None
        return None, UNDECIDED_GAP, below, above
    best = min(abs(c.nodes - target) for c in inside)
    nearest = sorted((c for c in inside if abs(c.nodes - target) == best),
                     key=lambda c: (c.nodes, c.size))
    if len(nearest) > 1:
        return (None, UNDECIDED_TIE, nearest[0] if named(nearest[0]) else None,
                nearest[-1] if named(nearest[-1]) else None)
    return nearest[0], None, None, None


def _undecided(reason: str, target: int, default_target: bool, kind: str,
               below: HexCandidate | None, above: HexCandidate | None, refused: dict,
               floor: float, top: float, ceiling: int) -> TargetUndecided:
    """The stop of a hex node target that decides no single mesh: ONE line of text. A mesh the
    thickness check or the node ceiling refuses is not named; the line says so in its place
    (refused: the node counts those checks refuse, under "node_ceiling" and "thickness")."""
    said = (f"the default target of {target:,} nodes for a {kind} run (no --target-nodes and no "
            f"--size was given)" if default_target else f"the target of {target:,} nodes")
    remedy = ("Nothing was built. Repeat with `fea mesh --hex --size <S>` for one of the sizes "
              "named, or with another --target-nodes." if below or above else
              "Nothing was built. Repeat with another --target-nodes.")

    def refused_on(side: str, key: str) -> bool:
        return any((count > target) == (side == "above") and count != target
                   for count in refused[key])

    def none_on(side: str) -> str:
        if refused_on(side, "node_ceiling"):
            return f"no mesh {side} the target inside the node ceiling ({ceiling:,} nodes)"
        if refused_on(side, "thickness"):
            return (f"no mesh {side} the target that passes the thickness check (at least "
                    f"{policy.MIN_ELEMENTS_ACROSS} elements across the thinnest dimension)")
        return (f"no mesh {side} the target within the allowed element sizes "
                f"({size_text(floor)} to {size_text(top)} mm)")

    def one_refused(side: str) -> str:
        by = (f"the node ceiling ({ceiling:,} nodes)" if refused_on(side, "node_ceiling")
              else "the thickness check")
        return f"one {side} the target that {by} refuses (not named)"

    if reason == UNDECIDED_TIE:
        text = (f"HEX NODE TARGET UNDECIDED: two meshes equally near {said}: "
                f"{below.text() if below else one_refused('below')} and "
                f"{above.text() if above else one_refused('above')}. {remedy}")
    else:
        low, high = target_window(target)
        percent = round(policy.ACCEPT_WINDOW * 100)
        text = (f"HEX NODE TARGET UNDECIDED: no hex mesh of this part has a node count within "
                f"{percent} percent of {said} ({low:,} to {high:,} nodes). Nearest below: "
                f"{below.text() if below else none_on('below')}; nearest above: "
                f"{above.text() if above else none_on('above')}. {remedy}")
    return TargetUndecided(text, reason, target, default_target, below, above)


def _thickness_accepts(volume: float, thinnest: float, size: float, kind: str) -> bool:
    """Whether the ONE thickness check (thickness_stop) accepts this hex size."""
    try:
        thickness_stop(volume, thinnest, size, kind, "hex")
    except policy.ResourceStop:
        return False
    return True


def hex_target_plan(project_dir: Path, run_name: str, target_nodes: int | None = None,
                    geometry: dict | None = None, measure: PartMeasure | None = None
                    ) -> HexTargetPlan:
    """The hex mesh a node target decides, found BEFORE anything is built: read only (the run's
    configuration, the STEP file), nothing of the run is written or removed.

    Buildable = what hex_divisions_for_size gives over the sizes the search has always had
    (thinnest / 8, 3 decimals, up to half the longest span). The mesh nearest to the target
    inside the window is taken (choose_hex_candidate). The thickness check and the node ceiling
    do NOT take part in the choice: they act on the chosen mesh afterwards, in size_hex_mesh,
    with their own stops, exactly as on a mesh the sizing loop found before GM.3.2.b1 (a
    target of 7,000 under a ceiling of 6,000 stops on the ceiling). They decide only which
    meshes a TargetUndecided may NAME: a size named there is one both accept; a neighbour
    they refuse is not named and the line says so in its place (amendment A9).
    target_nodes None or 0: the default target of the kind.

    Raises:
        TargetUndecided: no buildable mesh inside the window, or two equally near.
        PipelineError: the run, the geometry or the classifier refuses.
    """
    project_dir = Path(project_dir)
    kind = run_kind(project_dir, run_name)
    step = _find_step(project_dir)
    if geometry is None:
        geometry = hex_geometry(step)
    if measure is None:
        measure = measure_part(step)
    axial, la, lb = geometry["axial_length"], geometry["side_a_length"], geometry["side_b_length"]
    thinnest = min(la, lb)
    default_target = not target_nodes
    target = policy.target_nodes(kind) if default_target else int(target_nodes)
    floor = round(thinnest / policy.FLOOR_DIVISOR, 3)
    top = max(round(measure.spans[-1] / 2.0, 3), floor)
    ceiling = policy.node_ceiling(kind)

    def thickness_ok(h: float) -> bool:
        return _thickness_accepts(measure.volume, thinnest, h, kind)

    candidates, _ = hex_candidates(axial, la, lb, floor, top, size_ok=thickness_ok)
    chosen, reason, below, above = choose_hex_candidate(
        target, candidates, named=lambda c: c.nodes <= ceiling and thickness_ok(c.size))
    if chosen is None:
        refused = {"node_ceiling": [c.nodes for c in candidates if c.nodes > ceiling],
                   "thickness": [c.nodes for c in candidates
                                 if c.nodes <= ceiling and not thickness_ok(c.size)]}
        raise _undecided(reason, target, default_target, kind, below, above, refused,
                         floor, top, ceiling)
    return HexTargetPlan(kind=kind, geometry=geometry, measure=measure, target=target, chosen=chosen)


# --------------------------------------------------------------------------- #
# Public entry points
# --------------------------------------------------------------------------- #

RECORDED_RESOURCE_REASONS = ("memory_budget", "node_ceiling")


def _record_resource_stop(project_dir: Path, run_name: str, exc: "policy.ResourceStop",
                          before_build: bool) -> bool:
    """Store a memory_budget / node_ceiling stop (predicted or measured, tet or hex) in the
    run's mesh_state.json, so an older mesh on disk is refused until a later build passes
    (G2.23.2.a, decision D-r-20261217-2152-s06-01). A run with no mesh state has no mesh to
    refuse; for it a stop-only mesh_state.json is created (round 2, decision
    D-r-20261217-2152-s06-04), so `fea run` can quote the stored numbers. before_build says the
    stop came before this request's mesh was built. A failing write is raised, never ignored
    (hard rule 13).

    Returns whether the record of this stop was stored: True only after set_stop returned, False
    for a reason that is not recorded (nothing is written then)."""
    if exc.reason not in RECORDED_RESOURCE_REASONS:
        return False
    run_dir = run_layout.require_existing_run(project_dir, run_name, MISSING_RUN_HINT)
    mesh_run_state.set_stop(run_dir, exc.reason, str(exc).split("\n  Exit code 3")[0],
                            before_build=before_build, create=True)
    return True


def size_tet_mesh(project_dir: Path, run_name: str, target_nodes: int | None = None,
                  size: float | None = None, ram_bytes: int | None = None,
                  build: Callable[[float], int] | None = None,
                  measure: PartMeasure | None = None) -> SizingResult:
    """Size and build the tetrahedral mesh of a run (the procedure of 9.3).

    Args:
        target_nodes: overrides the default target of the analysis kind.
        size: a caller-chosen element size; bypasses the loop but not the guard.
        build / measure: injection points for tests.

    Raises:
        ResourceStop: ceiling, memory budget, or thickness (exit code 3, resource stop).
        PipelineError: anything the run, the geometry or the mesher refuses.
    """
    from tools import mesh_menu

    project_dir = Path(project_dir)
    kind = run_kind(project_dir, run_name)
    if measure is None:
        measure = measure_part(_find_step(project_dir))
    # The real build saves the mesh state WITH a pending stop record (one write, no crash
    # window); the checks below then replace it with the real stop or remove it. An injected
    # `build` (tests) writes no state and is not gated.
    gated_run_dir = None
    built = []
    if build is None:
        gated_run_dir = run_layout.require_existing_run(project_dir, run_name, MISSING_RUN_HINT)

        def build(h: float) -> int:
            nodes = int(mesh_menu.build_run_mesh(
                project_dir, run_name, "tet", h,
                stop={"reason": mesh_run_state.STOP_PENDING,
                      "message": "the sizing checks of this mesh did not finish"})["nodes"])
            built.append(h)
            return nodes
    ceiling = policy.node_ceiling(kind)

    try:
        if size is not None:
            if size <= 0:
                raise PipelineError(f"element size must be positive, got {size}")
            predicted = policy.predicted_nodes_from_size(measure.volume, size)
            if predicted > PREDICTION_REFUSAL_FACTOR * ceiling:
                raise policy.ResourceStop(
                    policy.stop_message(
                        f"NODE CEILING EXCEEDED (predicted). An element size of {size:g} mm "
                        f"was NOT meshed.",
                        f"about {predicted:,.0f} nodes predicted (tet, {kind} run)",
                        f"{ceiling:,}-node ceiling (provisional)",
                        ["the node ceiling is fixed in the pipeline (provisional); no setting or flag of "
                         "`fea mesh` raises it",
                         "use a coarser element size (`fea mesh --size <larger>`)"],
                        step=policy.STEP_MESH),
                    reason="node_ceiling",
                    # nodes is the FORECAST as computed (a float, not rounded): no mesh exists.
                    detail={"mesher": "tet", "kind": kind, "nodes": predicted, "ceiling": ceiling},
                )
            nodes = build(round(size, 6))
            history = [(1, size, nodes)]
            final_size, note, iterations = size, "size given by the caller", 1
        else:
            target = int(target_nodes) if target_nodes else policy.target_nodes(kind)
            final_size, nodes, history, note = sizing_loop(
                build, target, measure.volume, measure.thinnest, max_size=measure.spans[-1] / 2.0)
            iterations = len(history)

        # Step 6 (and the memory estimate), then step 7.
        policy.check_nodes(nodes, "tet", kind, ram_bytes, command="`fea mesh`",
                           step=policy.STEP_MESH, size_given=size is not None)
        thickness_stop(measure.volume, measure.thinnest, final_size, kind, "tet")
        # Only here, with every check complete and passed, is the pending stop removed. Any
        # exception before this line (ResourceStop of another reason, PipelineError,
        # KeyboardInterrupt, a failing set_stop) leaves the mesh refused (hard rule 13).
        if built and gated_run_dir is not None:
            mesh_run_state.clear_stop(gated_run_dir)
        return SizingResult(size=final_size, nodes=nodes, iterations=iterations, kind=kind,
                            mesher="tet", thinnest=measure.thinnest, volume=measure.volume,
                            elements_across=measure.thinnest / final_size, history=history, note=note)
    except policy.ResourceStop as exc:
        # The two facts `fea mesh --json` reports go out ON the exception (GM.1.2.e): they are
        # known only here, and no reader has to work them out from mesh_state.json afterwards.
        exc.before_build = not built
        exc.record_written = False
        if built and exc.reason in ("thickness", "target_unreachable"):
            mesh_run_state.set_stop(gated_run_dir, exc.reason,
                                    str(exc).split("\n  Exit code 3")[0])
            exc.record_written = True
        else:
            exc.record_written = _record_resource_stop(project_dir, run_name, exc,
                                                       before_build=not built)
        raise


def hex_geometry(step_path: Path) -> dict:
    """Headless replacement for the hex menu's click-tagging: classify the part,
    detect the rectangular cross-section, and return its side lengths, the axial
    length, and one curve tag per cross-section direction.

    Raises:
        PipelineError: not SWEEPABLE, or not a rectangular cross-section.
    """
    from meshing import gmsh_import
    from meshing import rectangular_cross_section as rcs
    from tools.sweep_classifier import classify_sweepability

    verdict = classify_sweepability(str(step_path))
    if verdict.status != "SWEEPABLE":
        raise PipelineError(
            f"Hex meshing needs a simple prismatic sweep; the classifier reported "
            f"{verdict.status}: {verdict.reason}"
        )
    gmsh_import.import_step(step_path)
    try:
        rect = rcs.detect_rectangle(verdict.cap_faces[0])
        axial = rcs.axial_length_of(list(verdict.cap_faces))
    finally:
        gmsh_import.finalize_gmsh()
    return {
        "side_a_length": rect.side_a_length, "side_b_length": rect.side_b_length,
        "side_a_tag": rect.side_a_tags[0], "side_b_tag": rect.side_b_tags[0],
        "axial_length": axial,
    }


def size_hex_mesh(project_dir: Path, run_name: str, target_nodes: int | None = None,
                  size: float | None = None, ram_bytes: int | None = None,
                  geometry: dict | None = None, build_hex: Callable[..., dict] | None = None,
                  measure: PartMeasure | None = None,
                  plan: HexTargetPlan | None = None) -> SizingResult:
    """Size and build the hexahedral mesh of a run (only when hex is requested).

    With a size: the divisions of that size, checked and built. Without one: the mesh the node
    target decides (hex_target_plan; `plan` hands in the one a caller already made, so that it
    is not worked out twice), then the same checks and ONE build. Known hex defects
    (OPERATOR_MANUAL.txt Appendix D) are handled elsewhere: the hex builder replaces mesh.msh
    only after its own check.

    Raises:
        TargetUndecided: the node target decides no single mesh; nothing was built or written.
        ResourceStop: ceiling, memory budget, or thickness (exit code 3, resource stop).
        PipelineError: anything the run, the geometry or the mesher refuses.
    """
    from tools import mesh_menu

    project_dir = Path(project_dir)
    if size is None:
        if plan is None:
            plan = hex_target_plan(project_dir, run_name, target_nodes, geometry, measure)
        kind, geometry, measure = plan.kind, plan.geometry, plan.measure
    else:
        kind = run_kind(project_dir, run_name)
        step = _find_step(project_dir)
        if geometry is None:
            geometry = hex_geometry(step)
        if measure is None:
            measure = measure_part(step)
    if build_hex is None:
        def build_hex(nx, na, nb, tag_a, tag_b):
            return mesh_menu.build_run_hex_mesh(project_dir, run_name, nx, na, nb, tag_a, tag_b)

    axial, la, lb = geometry["axial_length"], geometry["side_a_length"], geometry["side_b_length"]
    thinnest = min(la, lb)
    ceiling = policy.node_ceiling(kind)

    def nodes_for(h: float) -> int:
        return hex_node_count(*hex_divisions_for_size(h, axial, la, lb))

    try:
        if size is not None:
            if size <= 0:
                raise PipelineError(f"element size must be positive, got {size}")
            if nodes_for(size) > PREDICTION_REFUSAL_FACTOR * ceiling:
                raise policy.ResourceStop(
                    policy.stop_message(
                        f"NODE CEILING EXCEEDED (predicted). An element size of {size:g} mm "
                        f"was NOT meshed.",
                        f"{nodes_for(size):,} hex nodes ({kind} run)",
                        f"{ceiling:,}-node ceiling (provisional)",
                        ["the node ceiling is fixed in the pipeline (provisional); no setting or flag of "
                         "`fea mesh` raises it",
                         "use a coarser element size (`fea mesh --size <larger>`)"],
                        step=policy.STEP_MESH),
                    reason="node_ceiling",
                    # nodes is the exact count the divisions of this size would give (not built).
                    detail={"mesher": "hex", "kind": kind, "nodes": int(nodes_for(size)),
                            "ceiling": ceiling},
                )
            final_size, history, note = size, [(1, size, nodes_for(size))], "size given by the caller"
        else:
            final_size = plan.chosen.size
            history, note = [(1, final_size, plan.chosen.nodes)], TARGET_NOTE

        divisions = hex_divisions_for_size(final_size, axial, la, lb)
        predicted = hex_node_count(*divisions)
        if size is None and (divisions != plan.chosen.divisions or predicted != plan.chosen.nodes):
            # The size handed on must give back the mesh the search chose (GM.3.2.b1, A4).
            raise PipelineError(
                f"Hex target search: the size {final_size!r} mm gives {divisions} divisions "
                f"({predicted:,} nodes), not the {plan.chosen.divisions} ({plan.chosen.nodes:,} "
                f"nodes) the search chose. Nothing was built.")
        # Guard BEFORE meshing: the count is exact for a structured mesh.
        policy.check_nodes(predicted, "hex", kind, ram_bytes, command="`fea mesh`",
                           step=policy.STEP_MESH, size_given=size is not None)
        thickness_stop(measure.volume, thinnest, final_size, kind, "hex")
    except policy.ResourceStop as exc:
        # A hex stop always comes before the build (GM.1.2.e: the two facts go out on the exception).
        exc.before_build = True
        exc.record_written = False
        exc.record_written = _record_resource_stop(project_dir, run_name, exc, before_build=True)
        raise

    stats = build_hex(divisions[0], divisions[1], divisions[2],
                      geometry["side_a_tag"], geometry["side_b_tag"])
    nodes = int(stats["nodes"])
    if nodes != predicted:
        log.warning("Hex node count %d differs from the predicted %d", nodes, predicted)
    return SizingResult(size=final_size, nodes=nodes, iterations=len(history), kind=kind,
                        mesher="hex", thinnest=thinnest, volume=measure.volume,
                        elements_across=thinnest / final_size, history=history, note=note,
                        divisions=divisions)
