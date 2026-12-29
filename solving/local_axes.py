"""
Local axes (G7.2.2.b; feature G7.2, FreeCAD row C08): the frame of a node for a rectangular or a
cylindrical CalculiX *TRANSFORM, vectors from global to local axes and back, and the node rules that
keep a node-DOF from being written in the wrong frame. Pure: no I/O, no solver, no mesher, and no
import of the deck builder, tagging or viewing code (numpy, and PipelineError from core.logging_setup,
only). Its callers: the run settings (G7.2.2.a, the frame of a rectangular system) and the deck writer
(G7.2.2.c, solving/pygccx_builder.py: the node rules before the first keyword of a run with local axes).

THE SOURCE: the CalculiX manual, keyword *TRANSFORM (CalculiX CrunchiX User's Manual, version 2.18,
https://www.feacluster.com/CalculiX/ccx_2.18/doc/ccx/node342.html, read 2026-12-30), word for word:

    "This option may be used to specify a local axis system X'-Y'-Z' to be used for defining SPC's,
    MPC's and nodal forces. For now, rectangular and cylindrical systems can be defined, triggered by
    the parameter TYPE=R (default) and TYPE=C."

    TYPE=R: "A rectangular system is defined by specifying a point a on the local X' axis and a point
    b belonging to the X'-Y' plane but not on the X' axis. A right hand system is assumed (Figure
    152)."

    TYPE=C: "When using a cylindrical system two points a and b on the axis must be given. The X'
    axis is in radial direction, the Z' axis in axial direction from point a to point b, and Y' is
    in tangential direction such that X'-Y'-Z' is a right hand system (Figure 153)."

    "If several transformations are defined for one and the same node, the last transformation
    takes effect."

    Example: "*TRANSFORM,NSET=No1,TYPE=R / 0.,1.,0.,0.,0.,1. assigns a new rectangular coordinate
    system to the nodes belonging to (node) set No1. The x- and the y-axes in the local system are
    the y- and z-axes in the global system."

  The pipeline also looks for a solver named ccx_2.23 (solving/solve_runner.py); the 2.23 text of the
  manual was not read here. That the solver turns Y' this way is measured by G7.2.1.b; a mismatch is
  corrected by a leaf of its own.

THE RULES (PLAN.md E2 to E4 of G7.2.2.b, with its Amendment A):

  Rectangular (TYPE=R), a and b as CalculiX reads them, each a point seen from the global origin:
      x' = a / |a|
      y' = the part of b at right angles to x', normalised: (b - (b.x') x') / |b - (b.x') x'|
      z' = x' x y'
    Refused, one message each: a is zero, a is not finite, b is zero, b is not finite, b parallel
    (or antiparallel) to a, that is the angle between them within PARALLEL_LIMIT_RAD (1e-9 rad) of
    0 or 180 degrees (tested as |a x b| <= 1e-9 |a| |b|, so a zero b could never pass it either).

  Cylindrical (TYPE=C), a and b two points on the axis, for a node at p:
      e  = (b - a) / |b - a|
      t  = (p - a).e          signed, never clamped to the segment a-b: a node beyond b or behind a
                              has the same kind of frame
      r  = (p - a) - t e      the vector from the axis to the node, at right angles to the axis
      x' = r / |r|            radial
      z' = e                  axial, from a to b
      y' = z' x x'            tangential: a right-hand turn about the direction a -> b
    so that x' x y' = z' (a right hand system). Refused: a == b; a, b or p not finite; a node closer
    to the axis than tau (below), where the radial direction is not defined.

  One frame type: a 3 x 3 matrix Q whose ROWS are x', y', z' in global components (det Q = +1).
  to_local(Q, v) = Q v and to_global(Q, w) = Q^T w, for one vector (shape (3,)) and for many (shape
  (n, 3), one vector per row); a stack of frames, one per node (shape (n, 3, 3), as
  cylindrical_frames gives), takes one vector per frame (shape (n, 3)).

ON-AXIS TOLERANCE tau (DECISIONS D-designer-20261230-0025-14, which amends -13; PROVISIONAL):
    tau = ON_AXIS_RELATIVE x S = 1e-4 x S,   S = max(1 mm, the largest absolute coordinate of a, b and
    the node), in mm. Basis (PLAN.md Amendment A1): the solver input carries node coordinates and the
    axis points at 8 significant digits, a rounding of up to 5e-8 x S, so the solver's radial
    direction differs from this module's by about that rounding / r; r >= tau keeps it below 5e-4
    rad. A node with r < tau is refused by the frame functions and is a named conflict of
    node_conflicts, never a silent frame. r == tau is not refused.

NODE RULES (node_conflicts; PLAN.md E5 with Amendment A4, D-designer-20261230-0025-13):
  Inputs: the node sets of the tags {tag: node ids}; the node coordinates {node id: (x, y, z)} (only
  the nodes of cylindrical entries are read); the systems {name: (type, a, b)}, type "R" or "C"; and
  the entries [(tag, system name, or None for global axes, held dofs)], dofs from 1 (x) to 3 (z). An
  entry may carry a fourth member, driven: True when the entry prescribes a value (a "value" of a
  CONSTRAINTS entry); a three-member entry is a plain support, held at zero.
  Tags are matched EXACTLY as given (case included: the tag manifest's names). A tag that an entry
  names and that is not a key of the node sets is REFUSED (LocalAxesError), never read as empty;
  so is an entry that names a system not in `systems`, a system that is itself refused, and a node
  of a cylindrical entry that has no coordinates.
  Returned: a list of NodeConflict, each naming its kind, the tags, their systems and the node count:
    two_systems   a node in entries of two different systems (by name). CalculiX applies only the
                  last *TRANSFORM of a node (the manual, above), so the dofs of the other system would
                  be read in the wrong axes.
    on_axis       a node of a cylindrical entry closer to the axis than tau (radial direction not
                  defined).
    mixed_global  a node of a local entry that is also in a GLOBAL entry that holds fewer than three
                  dofs, or in a driven global entry: on such a node the solver reads the global
                  entry's dofs in the local axes (the *TRANSFORM sets the axes of the SPCs of its
                  nodes). NOTHING IS CONVERTED (D-13): a global dof parallel to a local axis is still a
                  conflict; the user puts that tag in the local system too. A plain global entry that
                  holds all three dofs is no conflict: held at zero in all three is the same in every
                  frame.
    coupling_face (G7.2.2.c, PLAN.md E4 with Amendment A2 N-3) a node of a local entry that is also a
                  node of the face of a force, given as coupling_faces {force tag: node ids}, the
                  force tag's WHOLE node set: the deck writer applies every force through a
                  distributing coupling of its face, and CalculiX does not allow a *TRANSFORM on the
                  nodes of a distributing coupling (G7.2.2.a Amendment A1).
  Entries are compared in pairs, never grouped by tag first, so one tag in two systems, or one tag in
  a local and in a global entry, is found too. One conflict per kind and pair of (tag, system), with
  the union of the shared nodes (for coupling_face: per local (tag, system) and force tag); conflicts
  come in the order two_systems, on_axis, mixed_global, coupling_face, each in the order of the
  entries. This module checks frames only: two entries on one node-DOF are
  displacement_options.node_dof_conflicts' rule.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from core.logging_setup import PipelineError

RECTANGULAR = "R"
CYLINDRICAL = "C"
SYSTEM_TYPES = (RECTANGULAR, CYLINDRICAL)
"""The two CalculiX *TRANSFORM types this module builds (TYPE=R and TYPE=C); spherical is not built."""

PARALLEL_LIMIT_RAD = 1e-9
"""Rectangular: b is refused as parallel to a when the angle between them is within this many radians
of 0 or 180 degrees (|a x b| <= 1e-9 |a| |b|). PLAN.md E2 and Amendment A3."""

ON_AXIS_RELATIVE = 1e-4
"""PROVISIONAL (D-designer-20261230-0025-14): tau = ON_AXIS_RELATIVE x S, S = max(ON_AXIS_SCALE_FLOOR_MM,
the largest absolute coordinate of a, b and the node). Basis in the module docstring."""

ON_AXIS_SCALE_FLOOR_MM = 1.0
"""PROVISIONAL, same decision: the smallest coordinate size S (mm) the on-axis tolerance is taken from."""

TWO_SYSTEMS = "two_systems"
ON_AXIS = "on_axis"
MIXED_GLOBAL = "mixed_global"
COUPLING_FACE = "coupling_face"
CONFLICT_KINDS = (TWO_SYSTEMS, ON_AXIS, MIXED_GLOBAL, COUPLING_FACE)
"""The kinds of NodeConflict, in the order node_conflicts returns them."""

_SHOWN_MAX = 80     # characters of a refused value shown in a message


class LocalAxesError(PipelineError):
    """An input this module refuses, with one message per cause. No frame with a NaN or an undefined
    axis ever leaves the module: every such case raises this error instead."""


@dataclass(frozen=True)
class NodeConflict:
    """One finding of node_conflicts.

    kind: one of CONFLICT_KINDS. tags: the tags concerned, two for two_systems and mixed_global (for
    mixed_global the local tag first, then the global one; for coupling_face the local tag first, then
    the force tag), one for on_axis. systems: the system name of each tag, in the same order (None =
    global axes; None for the force tag). entries: the indexes, in the given entry list, of every entry
    that contributed (a force tag is no entry). node_count: the number of nodes concerned (shared
    nodes, or nodes too close to the axis). example_node: the smallest of their ids. message: the
    refusal sentence.
    """

    kind: str
    tags: tuple
    systems: tuple
    entries: tuple
    node_count: int
    example_node: int
    message: str


# ---------------------------------------------------------------------- refusal texts
R_A_ZERO_TEXT = ("point a is the global origin (0, 0, 0): x' is the direction from the origin to a, "
                 "so a must be a point of the x' axis other than the origin.")
R_B_ZERO_TEXT = ("point b is the global origin (0, 0, 0): b must lie in the x'-y' plane off the x' "
                 "axis, and the origin lies on the x' axis.")
R_PARALLEL_TEXT = ("point b lies on the x' axis: the angle between a and b is within 1e-9 rad of 0 or "
                   "180 degrees, so the x'-y' plane is not defined. Give a point b off the line through "
                   "the origin and a.")
C_SAME_TEXT = ("the two axis points a and b are the same point, so the direction of the cylinder axis "
               "is not defined.")
C_SPAN_TEXT = "the two axis points a and b are too far apart to compute the axis direction."


def _shown(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= _SHOWN_MAX else text[:_SHOWN_MAX] + "..."


def _is_real(value: Any) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))


def _point(value: Any, what: str) -> np.ndarray:
    """Three real numbers as a float array; refused when not three numbers or not finite."""
    if isinstance(value, np.ndarray):
        items = value.tolist() if value.shape == (3,) else None
    elif isinstance(value, (list, tuple)):
        items = list(value) if len(value) == 3 else None
    else:
        items = None
    if items is None or not all(_is_real(c) for c in items):
        raise LocalAxesError(f"{what} must be three numbers [x, y, z] in mm, got {_shown(value)}.")
    values = []
    for c in items:
        try:
            values.append(float(c))
        except OverflowError:
            values.append(math.inf)
    point = np.array(values, dtype=float)
    if not np.all(np.isfinite(point)):
        raise LocalAxesError(f"{what} is not finite (NaN or infinity): {_shown(value)}.")
    return point


def _unit(vector: np.ndarray) -> np.ndarray | None:
    """vector / |vector| without overflow for any finite vector; None for the zero vector."""
    size = float(np.max(np.abs(vector)))
    if size == 0.0:
        return None
    scaled = vector / size
    return scaled / math.sqrt(float(scaled @ scaled))


def _row_norms(rows: np.ndarray) -> np.ndarray:
    """|row| of every row of an (n, 3) array, without overflow for finite rows."""
    size = np.max(np.abs(rows), axis=1)
    safe = np.where(size > 0.0, size, 1.0)
    scaled = rows / safe[:, None]
    return size * np.sqrt(np.einsum("ij,ij->i", scaled, scaled))


# ---------------------------------------------------------------------- rectangular
def rectangular_frame(a: Any, b: Any) -> np.ndarray:
    """The frame Q (rows x', y', z' in global components) of a rectangular *TRANSFORM (TYPE=R) with
    the points a and b (module docstring). Raises LocalAxesError: a or b not three numbers, a zero, a
    not finite, b zero, b not finite, b parallel or antiparallel to a (each its own message)."""
    pa = _point(a, "point a")
    if not pa.any():
        raise LocalAxesError(R_A_ZERO_TEXT)
    pb = _point(b, "point b")
    if not pb.any():
        raise LocalAxesError(R_B_ZERO_TEXT)
    x = _unit(pa)
    bn = _unit(pb)
    if float(np.linalg.norm(np.cross(x, bn))) <= PARALLEL_LIMIT_RAD:
        raise LocalAxesError(R_PARALLEL_TEXT)
    y = _unit(bn - (bn @ x) * x)
    y = _unit(y - (y @ x) * x)          # a second pass keeps y' at right angles to x' to rounding
    z = np.cross(x, y)
    return np.array([x, y, z])


# ---------------------------------------------------------------------- cylindrical
def _axis(a: Any, b: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pa = _point(a, "axis point a")
    pb = _point(b, "axis point b")
    with np.errstate(over="ignore", invalid="ignore"):     # an overflow is refused just below
        span = pb - pa
    if not np.all(np.isfinite(span)):
        raise LocalAxesError(C_SPAN_TEXT)
    e = _unit(span)
    if e is None:
        raise LocalAxesError(C_SAME_TEXT)
    return pa, pb, e


def _points(points: Any, what: str) -> np.ndarray:
    """An (n, 3) float array of finite points (n >= 0)."""
    if isinstance(points, np.ndarray) and points.ndim == 2 and points.shape[1] == 3:
        rows = list(points)
    elif isinstance(points, (list, tuple)):
        rows = list(points)
    else:
        raise LocalAxesError(f"{what}s must be a list of points [x, y, z], got {_shown(points)}.")
    if not rows:
        return np.zeros((0, 3))
    return np.array([_point(row, f"{what} {i}") for i, row in enumerate(rows)])


def _radial(pa: np.ndarray, pb: np.ndarray, e: np.ndarray, P: np.ndarray):
    """For points P (n, 3) about the axis through pa with unit direction e: the radial vectors R (n, 3),
    their lengths r (n,) and the on-axis tolerance tau (n,) of each point."""
    with np.errstate(over="ignore", invalid="ignore"):     # an overflow is refused just below
        D = P - pa
        t = D @ e
        R = D - t[:, None] * e
        r = _row_norms(R)
    if not (np.all(np.isfinite(R)) and np.all(np.isfinite(r))):
        raise LocalAxesError("a node lies too far from axis point a to compute its distance to the axis.")
    size = np.maximum(np.max(np.abs(P), axis=1), max(float(np.max(np.abs(pa))), float(np.max(np.abs(pb)))))
    tau = ON_AXIS_RELATIVE * np.maximum(size, ON_AXIS_SCALE_FLOOR_MM)
    return R, r, tau


def _on_axis_text(point: np.ndarray, r: float, tau: float) -> str:
    return (f"the node at ({point[0]:.10g}, {point[1]:.10g}, {point[2]:.10g}) is {r:.3g} mm from the "
            f"cylinder axis, closer than the tolerance {tau:.3g} mm (1e-4 x the largest coordinate "
            f"size, at least 1 mm), so its radial direction is not defined.")


def cylindrical_frames(a: Any, b: Any, points: Any) -> np.ndarray:
    """The frames (n, 3, 3) of a cylindrical *TRANSFORM (TYPE=C) with axis points a and b at the n
    nodes `points` (n, 3): frame k has the rows x', y', z' of node k (module docstring). Raises
    LocalAxesError: a == b, a point not finite, or any node closer to the axis than tau (the message
    names the first such node and how many there are)."""
    pa, pb, e = _axis(a, b)
    P = _points(points, "node")
    R, r, tau = _radial(pa, pb, e, P)
    close = np.nonzero(r < tau)[0]
    if close.size:
        k = int(close[0])
        raise LocalAxesError(f"{_on_axis_text(P[k], float(r[k]), float(tau[k]))} "
                             f"({close.size} of the {len(P)} node(s) given are this close.)")
    X = R / r[:, None]
    Z = np.broadcast_to(e, X.shape)
    Y = np.cross(Z, X)
    return np.stack([X, Y, Z], axis=1)


def cylindrical_frame(a: Any, b: Any, point: Any) -> np.ndarray:
    """The frame Q (rows x', y', z') of a cylindrical *TRANSFORM with axis points a and b at the node
    `point`. Raises LocalAxesError: a == b, a point not finite, the node closer to the axis than tau."""
    pa, pb, e = _axis(a, b)
    p = _point(point, "node")
    R, r, tau = _radial(pa, pb, e, p[None, :])
    if r[0] < tau[0]:
        raise LocalAxesError(_on_axis_text(p, float(r[0]), float(tau[0])))
    x = R[0] / r[0]
    y = np.cross(e, x)
    return np.array([x, y, e])


def axis_distance(a: Any, b: Any, point: Any) -> float:
    """|r|: the distance (mm) of `point` from the axis through a and b (the whole line, not the
    segment). Raises LocalAxesError for a == b or a point that is not finite."""
    pa, pb, e = _axis(a, b)
    _, r, _ = _radial(pa, pb, e, _point(point, "node")[None, :])
    return float(r[0])


def on_axis_tolerance(a: Any, b: Any, point: Any) -> float:
    """tau (mm) at `point` for the axis through a and b: 1e-4 x max(1 mm, the largest absolute
    coordinate of a, b and the point). PROVISIONAL (module docstring)."""
    pa, pb, e = _axis(a, b)
    _, _, tau = _radial(pa, pb, e, _point(point, "node")[None, :])
    return float(tau[0])


# ---------------------------------------------------------------------- systems
def _system(spec: Any) -> tuple[str, np.ndarray, np.ndarray]:
    """(type, a, b) checked: type "R" or "C"; R: rectangular_frame's refusals; C: _axis's."""
    if not isinstance(spec, (list, tuple)) or len(spec) != 3:
        raise LocalAxesError(f"a system must be (type, a, b) with type \"R\" or \"C\", got {_shown(spec)}.")
    kind, a, b = spec
    if kind == RECTANGULAR:
        rectangular_frame(a, b)
        return kind, _point(a, "point a"), _point(b, "point b")
    if kind == CYLINDRICAL:
        pa, pb, _ = _axis(a, b)
        return kind, pa, pb
    raise LocalAxesError(f"the system type must be \"R\" (rectangular) or \"C\" (cylindrical), the "
                         f"letters of CalculiX's *TRANSFORM, got {_shown(kind)}.")


def frame(system: Any, point: Any = None) -> np.ndarray:
    """The frame Q of `system` = (type, a, b): rectangular_frame(a, b) for "R" (the point is not
    needed), cylindrical_frame(a, b, point) for "C" (the point is required)."""
    kind, a, b = _system(system)
    if kind == RECTANGULAR:
        return rectangular_frame(a, b)
    if point is None:
        raise LocalAxesError("a cylindrical system has a frame at a node only: give the node's point.")
    return cylindrical_frame(a, b, point)


# ---------------------------------------------------------------------- vectors
def _frames_and_vectors(Q: Any, v: Any) -> tuple[np.ndarray, np.ndarray]:
    Q = np.asarray(Q, dtype=float)
    V = np.asarray(v, dtype=float)
    if Q.shape == (3, 3) and (V.shape == (3,) or (V.ndim == 2 and V.shape[1] == 3)):
        return Q, V
    if Q.ndim == 3 and Q.shape[1:] == (3, 3) and V.shape == (Q.shape[0], 3):
        return Q, V
    raise LocalAxesError(f"frames and vectors do not fit: a frame (3, 3) takes a vector (3,) or vectors "
                         f"(n, 3); frames (n, 3, 3) take vectors (n, 3); got {Q.shape} and {V.shape}.")


def to_local(Q: Any, v: Any) -> np.ndarray:
    """The local components of global vector(s): Q v. Q (3, 3) with v (3,) or (n, 3) (each row one
    vector); or Q (n, 3, 3), one frame per node, with v (n, 3), row k in frame k."""
    Q, V = _frames_and_vectors(Q, v)
    if Q.ndim == 3:
        return np.einsum("nij,nj->ni", Q, V)
    return Q @ V if V.ndim == 1 else V @ Q.T


def to_global(Q: Any, w: Any) -> np.ndarray:
    """The global components of local vector(s): Q^T w. Same shapes as to_local."""
    Q, W = _frames_and_vectors(Q, w)
    if Q.ndim == 3:
        return np.einsum("nji,nj->ni", Q, W)
    return Q.T @ W if W.ndim == 1 else W @ Q


# ---------------------------------------------------------------------- node rules
@dataclass(frozen=True)
class _Entry:
    index: int
    tag: str
    system: str | None
    dofs: frozenset
    driven: bool
    nodes: frozenset


def _entry(index: int, entry: Any, systems: Mapping[str, Any], nodes_by_tag: Mapping[str, Any]) -> _Entry:
    where = f"local axes entry {index}"
    if not isinstance(entry, (list, tuple)) or len(entry) not in (3, 4):
        raise LocalAxesError(f"{where} must be (tag, system or None, dofs) or (tag, system or None, dofs, "
                             f"driven), got {_shown(entry)}.")
    tag, system, dofs = entry[0], entry[1], entry[2]
    driven = entry[3] if len(entry) == 4 else False
    if not isinstance(tag, str) or not tag:
        raise LocalAxesError(f"{where}: the tag must be a non-empty name, got {_shown(tag)}.")
    if system is not None and (not isinstance(system, str) or system not in systems):
        known = ", ".join(repr(name) for name in systems) or "none"
        raise LocalAxesError(f"{where} (tag {tag!r}) names the system {_shown(system)}, which is not "
                             f"defined (defined: {known}).")
    if (not isinstance(dofs, (list, tuple, set, frozenset)) or not dofs
            or not all(isinstance(d, numbers.Integral) and not isinstance(d, (bool, np.bool_)) for d in dofs)
            or not all(1 <= int(d) <= 3 for d in dofs)):
        raise LocalAxesError(f"{where} (tag {tag!r}): dofs must be a non-empty list of 1 (x), 2 (y), "
                             f"3 (z), got {_shown(dofs)}.")
    if not isinstance(driven, (bool, np.bool_)):
        raise LocalAxesError(f"{where} (tag {tag!r}): driven must be true or false, got {_shown(driven)}.")
    if tag not in nodes_by_tag:
        raise LocalAxesError(f"{where} names the tag {tag!r}, which has no node set (tags are matched "
                             f"exactly, case included). It is refused, not read as empty.")
    ids = _node_ids(nodes_by_tag[tag], f"the node set of tag {tag!r}")
    return _Entry(index, tag, system, frozenset(int(d) for d in dofs), bool(driven), frozenset(ids))


def _node_ids(raw: Any, what: str) -> list[int]:
    """The node ids of a node set given as an iterable of integers; refused otherwise."""
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Iterable):
        raise LocalAxesError(f"{what} must be a list of node ids, got {_shown(raw)}.")
    ids = []
    for n in raw:
        if not isinstance(n, numbers.Integral) or isinstance(n, (bool, np.bool_)):
            raise LocalAxesError(f"{what} holds {_shown(n)}, which is not a node id.")
        ids.append(int(n))
    return ids


def _faces(coupling_faces: Any) -> list[tuple[str, frozenset]]:
    """(force tag, node ids) of every coupling face given, in the order given; [] for None."""
    if coupling_faces is None:
        return []
    if not isinstance(coupling_faces, Mapping):
        raise LocalAxesError(f"the coupling faces must be a mapping {{force tag: node ids}}, got "
                             f"{_shown(coupling_faces)}.")
    faces = []
    for tag, raw in coupling_faces.items():
        if not isinstance(tag, str) or not tag:
            raise LocalAxesError(f"a coupling face must be named by its force tag, got {_shown(tag)}.")
        faces.append((tag, frozenset(_node_ids(raw, f"the coupling face of tag {tag!r}"))))
    return faces


def _dof_words(dofs: frozenset) -> str:
    return f"dof {sorted(dofs)}"


def node_conflicts(nodes_by_tag: Mapping[str, Any], coordinates: Mapping[int, Any],
                   systems: Mapping[str, Any], entries: Sequence[Any],
                   coupling_faces: Mapping[str, Any] | None = None) -> list[NodeConflict]:
    """The node rules (module docstring, NODE RULES): every conflict of the entries, as NodeConflict
    items (empty when there is none). Raises LocalAxesError for an input it cannot judge: a system
    that is refused, an entry that is malformed, names an unknown system or a tag with no node set,
    a node of a cylindrical entry without usable coordinates, and coupling faces that are not
    {force tag: node ids}. `coupling_faces` (G7.2.2.c): the node set of the tag of every force, the
    whole set; None (the default) checks no coupling face."""
    if not isinstance(systems, Mapping):
        raise LocalAxesError(f"the systems must be a mapping {{name: (type, a, b)}}, got {_shown(systems)}.")
    checked: dict[str, tuple[str, np.ndarray, np.ndarray]] = {}
    for name, spec in systems.items():
        if not isinstance(name, str) or not name:
            raise LocalAxesError(f"a system name must be a non-empty text, got {_shown(name)}.")
        try:
            checked[name] = _system(spec)
        except LocalAxesError as error:
            raise LocalAxesError(f"local axes system {name!r}: {error}") from error
    if not isinstance(nodes_by_tag, Mapping):
        raise LocalAxesError(f"the node sets must be a mapping {{tag: node ids}}, got {_shown(nodes_by_tag)}.")
    if not isinstance(coordinates, Mapping):
        raise LocalAxesError(f"the coordinates must be a mapping {{node id: (x, y, z)}}, got "
                             f"{_shown(coordinates)}.")
    if not isinstance(entries, (list, tuple)):
        raise LocalAxesError(f"the entries must be a list, got {_shown(entries)}.")
    rows = [_entry(i, entry, systems, nodes_by_tag) for i, entry in enumerate(entries)]
    faces = _faces(coupling_faces)

    groups: dict[tuple, dict] = {}

    def add(key: tuple, tags: tuple, names: tuple, indexes: tuple, nodes: Iterable[int], **extra) -> None:
        """Merge one finding into the conflict of `key` (kind first); the tags and systems are kept
        as the first finding of the key gives them."""
        group = groups.setdefault(key, {"tags": tags, "names": names, "entries": set(), "nodes": set(),
                                        "extra": []})
        group["entries"].update(indexes)
        group["nodes"].update(nodes)
        group["extra"].append(extra)

    # (i) a node in two systems
    local = [row for row in rows if row.system is not None]
    for x in range(len(local)):
        for y in range(x + 1, len(local)):
            first, second = local[x], local[y]
            if first.system == second.system:
                continue
            shared = first.nodes & second.nodes
            if shared:
                key = (TWO_SYSTEMS, frozenset({(first.tag, first.system), (second.tag, second.system)}))
                add(key, (first.tag, second.tag), (first.system, second.system),
                    (first.index, second.index), shared)

    # (ii) a node of a cylindrical system closer to its axis than tau
    for row in local:
        kind, pa, pb = checked[row.system]
        if kind != CYLINDRICAL or not row.nodes:
            continue
        ids = sorted(row.nodes)
        points = []
        for n in ids:
            if n not in coordinates:
                raise LocalAxesError(f"node {n} of tag {row.tag!r} (cylindrical system {row.system!r}) has "
                                     f"no coordinates.")
            points.append(_point(coordinates[n], f"the coordinates of node {n}"))
        _, _, e = _axis(pa, pb)
        _, r, tau = _radial(pa, pb, e, np.array(points))
        close = [(ids[k], float(r[k]), float(tau[k])) for k in np.nonzero(r < tau)[0]]
        if close:
            add((ON_AXIS, row.tag, row.system), (row.tag,), (row.system,), (row.index,),
                [c[0] for c in close], close={c[0]: c for c in close})

    # (iii) a node in a local entry and in a global entry that holds fewer than three dofs, or is driven
    for glob in (row for row in rows if row.system is None):
        if len(glob.dofs) == 3 and not glob.driven:
            continue
        for row in local:
            shared = row.nodes & glob.nodes
            if shared:
                add((MIXED_GLOBAL, row.tag, row.system, glob.tag), (row.tag, glob.tag), (row.system, None),
                    (row.index, glob.index), shared, glob=glob)

    # (iv) a node of a local entry on the face of a force (its distributing coupling)
    for face_tag, face_nodes in faces:
        for row in local:
            shared = row.nodes & face_nodes
            if shared:
                add((COUPLING_FACE, row.tag, row.system, face_tag), (row.tag, face_tag), (row.system, None),
                    (row.index,), shared)

    found: list[NodeConflict] = []
    order = {kind: k for k, kind in enumerate(CONFLICT_KINDS)}
    keyed = sorted(groups.items(), key=lambda item: (order[item[0][0]], min(item[1]["entries"])))
    for key, group in keyed:
        kind, tags, names = key[0], group["tags"], group["names"]
        nodes = sorted(group["nodes"])
        count, example = len(nodes), nodes[0]
        if kind == TWO_SYSTEMS:
            text = (f"Tag {tags[0]!r} (local axes {names[0]!r}) and tag {tags[1]!r} (local axes "
                    f"{names[1]!r}) share {count} node(s) (for example node {example}). A node takes one "
                    f"system of local axes: CalculiX applies only the last *TRANSFORM given for a node, "
                    f"so the dofs of the other system would be read in the wrong axes. Give these tags "
                    f"one system, or keep their nodes apart.")
        elif kind == ON_AXIS:
            closest = {}
            for extra in group["extra"]:
                closest.update(extra["close"])
            _, r, tau = closest[example]
            text = (f"Tag {tags[0]!r} (cylindrical local axes {names[0]!r}): {count} node(s) lie closer "
                    f"to the axis than the tolerance (for example node {example}, {r:.3g} mm from the "
                    f"axis where the tolerance is {tau:.3g} mm: 1e-4 x the largest coordinate size, at "
                    f"least 1 mm). The radial direction is not defined at the axis. Leave the axis out "
                    f"of this tag.")
        elif kind == MIXED_GLOBAL:
            globs = {extra["glob"].index: extra["glob"] for extra in group["extra"]}
            held = "; ".join(f"{_dof_words(g.dofs)}{' with a value' if g.driven else ''}"
                             for _, g in sorted(globs.items()))
            text = (f"Tag {tags[0]!r} is in local axes {names[0]!r} and tag {tags[1]!r} holds {held} in "
                    f"GLOBAL axes; they share {count} node(s) (for example node {example}). On a node in "
                    f"local axes the solver reads every dof in those axes, so the global dof would act "
                    f"along a local axis. Nothing is converted: put tag {tags[1]!r} in local axes "
                    f"{names[0]!r} too, or hold all three of its dofs without a value.")
        else:
            text = (f"Tag {tags[0]!r} (local axes {names[0]!r}) shares {count} node(s) with tag "
                    f"{tags[1]!r}, the face of a force (for example node {example}). The solver applies a "
                    f"force through a distributing coupling of its face, and CalculiX does not allow local "
                    f"axes on the nodes of such a coupling. Put the force on another face, or hold tag "
                    f"{tags[0]!r} in global axes.")
        found.append(NodeConflict(kind=kind, tags=tags, systems=names,
                                  entries=tuple(sorted(group["entries"])), node_count=count,
                                  example_node=example, message=text))
    return found
