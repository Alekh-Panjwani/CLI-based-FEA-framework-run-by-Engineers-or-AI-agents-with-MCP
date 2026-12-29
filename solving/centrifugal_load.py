"""
Centrifugal (spinning-body) load mathematics (G7.1.2.e): pure, no I/O, no solver or mesher, and no
import of the deck builder, tagging or viewing code. numpy, solving.body_force (its element list,
node counts and shape functions in CalculiX node order, and its held-DOF sum) and
solving.centrifugal_options (THE one normalisation of an axis direction, unit_direction) only.

A part spinning at the angular velocity omega about a fixed axis (a point p on it, unit direction d)
carries, in the frame that turns with it, the body force density

    b(x) = rho omega^2 r(x),    r(x) = (x - p) - ((x - p) . d) d,

r being the vector from the axis to x, perpendicular to the axis. Given the elements of a mesh
(CalculiX element type, node ids in CalculiX node order), the node coordinates (mm), the density rho
(tonne/mm^3), omega^2 ((rad/s)^2; a speed is converted only by centrifugal_options.omega_squared),
the axis point p (mm) and the axis direction (any vector along the axis that is not zero; its unit
vector is taken by centrifugal_options.unit_direction, sign kept), centrifugal_load computes,
independently of anything read back from the solver:

  * the consistent nodal loads f_n = rho omega^2 integral(N_n r dV), in newtons;
  * the resultant F = sum_n f_n = rho omega^2 integral(r dV);
  * the moment of the nodal loads about the axis point, about the global origin (the frame of the
    equilibrium check, postprocessing/equilibrium.py) and, by CentrifugalLoad.moment_about, about any
    stated point q: M_q = sum_n (x_n - q) x f_n. For a spinning body this is NOT (c - q) x F with c
    the centroid: M_p = (c - p) x F + rho omega^2 d x (S_c d), S_c the second moment of volume about
    the centroid (zero only when d is a principal direction of S_c);
  * the volume, mass and centroid, the element types used and the number of elements;
  * given held node-DOFs, the share of the load that sits on them (held_share; whether the balance
    subtracts it is the equilibrium check's question, not this module's).

Units: rho [t/mm^3] * omega^2 [(rad/s)^2] * r [mm] * volume [mm^3] = t mm/s^2 = newtons.

QUADRATURE (the table QUADRATURE holds the same rows, and the tests read it). The rules here are
EXACT for N_n r detJ on straight-sided elements; they are NOT CalculiX's own rules for the type
(decision D-designer-20261230-0025-05: the consistent load, integrated exactly, as the done_test asks;
which rule CalculiX itself uses for a centrifugal load is not known here and is measured elsewhere):

    type     rule                        exact to degree        N_n r detJ is of degree
    C3D4     tetrahedron, 10 points      3 (total)              2 (total)
    C3D10    tetrahedron, 10 points      3 (total)              3 (total)
    C3D8     brick, 3 x 3 x 3 Gauss      5 (per coordinate)     4 (per coordinate)
    C3D8R    as C3D8                     5 (per coordinate)     4 (per coordinate)
    C3D20    brick, 3 x 3 x 3 Gauss      5 (per coordinate)     5 (per coordinate)
    C3D20R   as C3D20                    5 (per coordinate)     5 (per coordinate)

  Why these degrees. A straight-sided tetrahedron is an affine map (detJ constant, r of degree 1,
  N_n of degree 1 for C3D4 and 2 for C3D10). A brick whose mid-side nodes (C3D20) lie at the
  midpoints of its edges is a trilinear map, and so is every 8-node brick: r is then of degree 1 and
  detJ of degree at most 2 in each reference coordinate, N_n of degree 1 (C3D8) or 2 (C3D20) in each.
  The reduced types C3D8R and C3D20R get the same exact integral as their full twins (the load of
  the field does not depend on how the stiffness is integrated).

  The tetrahedron rule: four points at the barycentric coordinates (a, a, a, b) and their
  permutations, a = (1 - t)/4, b = (1 + 3t)/4, with total weight W, and the six edge midpoints with
  total weight 1 - W (as fractions of the volume). A rule with the symmetry of the tetrahedron is
  exact to degree 3 when it is exact for 1, sum L_i^2 and sum L_i^3 (means 1, 2/5 and 1/5 over the
  tetrahedron); that gives W = 0.4 / (1 - 3 t^2) and 6 t^3 + 3 t^2 - 1 = 0, whose one real root
  t = 0.42457... is computed below (a = 0.14385..., b = 0.56843..., W = 0.87106...; all weights
  positive, all points inside). A rule of this form is Keast's 10-point rule of degree 3 (P. Keast,
  Comput. Methods Appl. Mech. Engrg. 55 (1986) 339-348; cited from memory, not checked against the
  paper: the tests check the stated degree on every monomial directly).

LIMITATION (curved elements). The mesher writes second-order elements with their mid-side nodes on
the geometry, so the elements at curved faces are curved. There N_n r detJ is of higher degree, and
neither these rules nor CalculiX's are exact: the result is an approximation. On affine elements
(straight-sided tetrahedra, parallelepiped bricks) r detJ is linear and the N_n sum to one, so the
RESULTANT is the same under any rule of degree 1 or more and only the per-node split can differ from
the solver's; on curved (and on non-affine) elements the resultants of two rules can differ slightly
too. The tolerance of a balance on real meshes is the equilibrium check's (G7.1.2.g), not this
module's.

DOF convention: a held node-DOF is given as (node id, dof) with dof 1, 2 or 3 (x, y, z), as in a
constraint entry; inside, as in solving/body_force.py and postprocessing/equilibrium.py, 0-based.
"""

from __future__ import annotations

import math
import numbers
import operator
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from core.logging_setup import PipelineError
from solving import body_force
from solving.centrifugal_options import DIRECTION_ZERO_TEXT, unit_direction

_SHOWN_MAX = 80     # characters of a refused value shown in a message
_CHUNK = 2048       # elements integrated together (bounds the temporary arrays)


# ---------------------------------------------------------------------- quadrature
@dataclass(frozen=True)
class Quadrature:
    """The rule used for one element type and what it integrates exactly.

    rule: its name; points: number of points; exact_degree: the polynomial degree it integrates
    exactly, in the sense of degree_kind ("total" for the tetrahedron rule, "per coordinate" for
    the tensor Gauss rule on the brick [-1, 1]^3); needed_degree: the degree, in the same sense, of
    N_n * r * detJ on a straight-sided element of the type (module docstring).
    """

    rule: str
    points: int
    exact_degree: int
    degree_kind: str
    needed_degree: int


TET_RULE_NAME = "tetrahedron, 10 points (symmetric, positive weights)"
BRICK_RULE_NAME = "brick, 3 x 3 x 3 Gauss"

QUADRATURE: dict[str, Quadrature] = {
    "C3D4": Quadrature(TET_RULE_NAME, 10, 3, "total", 2),
    "C3D10": Quadrature(TET_RULE_NAME, 10, 3, "total", 3),
    "C3D8": Quadrature(BRICK_RULE_NAME, 27, 5, "per coordinate", 4),
    "C3D8R": Quadrature(BRICK_RULE_NAME, 27, 5, "per coordinate", 4),
    "C3D20": Quadrature(BRICK_RULE_NAME, 27, 5, "per coordinate", 5),
    "C3D20R": Quadrature(BRICK_RULE_NAME, 27, 5, "per coordinate", 5),
}
"""Element type -> the rule this module uses for it (one row per type of body_force.SUPPORTED_TYPES)."""


def _tet_rule() -> tuple[np.ndarray, np.ndarray]:
    """The 10-point rule of degree 3 on the reference tetrahedron x, y, z >= 0, x + y + z <= 1
    (volume 1/6; barycentric L1 = 1 - x - y - z, L2 = x, L3 = y, L4 = z, as body_force)."""
    t = 0.5
    for _ in range(100):      # Newton on 6 t^3 + 3 t^2 - 1 = 0 (one real root, in (0, 1))
        step = (6.0 * t ** 3 + 3.0 * t ** 2 - 1.0) / (18.0 * t ** 2 + 6.0 * t)
        t -= step
        if abs(step) <= 1e-16:
            break
    a, b = (1.0 - t) / 4.0, (1.0 + 3.0 * t) / 4.0
    inner = 0.4 / (1.0 - 3.0 * t * t)
    points = [(a, a, a), (b, a, a), (a, b, a), (a, a, b),
              (0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5),
              (0.5, 0.5, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5)]
    weights = [inner / 4.0 / 6.0] * 4 + [(1.0 - inner) / 6.0 / 6.0] * 6
    return np.array(points), np.array(weights)


def _brick_rule() -> tuple[np.ndarray, np.ndarray]:
    rule = body_force._brick_rule(3)
    return np.array([point for point, _ in rule]), np.array([weight for _, weight in rule])


_TET_RULE = _tet_rule()
_BRICK_RULE = _brick_rule()
_RULES = {name: (_TET_RULE if row.rule == TET_RULE_NAME else _BRICK_RULE) for name, row in QUADRATURE.items()}


def quadrature_rule(element_type: str) -> tuple[np.ndarray, np.ndarray]:
    """(points, weights) of the rule used for `element_type` (copies), on the reference element of
    body_force's shape functions: the tetrahedron of volume 1/6 or the brick [-1, 1]^3."""
    points, weights = _RULES[check_element_type(element_type)]
    return points.copy(), weights.copy()


def _tables() -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Per type: N (points x nodes), dN (points x nodes x 3) from body_force's shape functions (THE
    shape functions, CalculiX node order), and the weights."""
    out = {}
    for name in QUADRATURE:
        shape = body_force._ELEMENTS[name][0]
        points, weights = _RULES[name]
        values = [shape(point) for point in points]
        out[name] = (np.array([n for n, _ in values]), np.array([dn for _, dn in values]), weights)
    return out


_TABLES = _tables()


# ------------------------------------------------------------------------ refusals
def _shown(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= _SHOWN_MAX else f"{text[:_SHOWN_MAX - 20]}... ({len(text)} characters)"


def _is_integer(value: Any) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _density_text(value: Any) -> str:
    return (f"The centrifugal load needs a density that is a finite number greater than zero "
            f"(tonne/mm^3), got {_shown(value)}.")


def _omega_squared_text(value: Any) -> str:
    return (f"The centrifugal load needs omega^2, the square of the angular velocity, as a finite number "
            f"greater than zero ((rad/s)^2), got {_shown(value)}.")


AXIS_ZERO_TEXT = "The centrifugal load's axis direction is the zero vector: it needs a direction along the axis."


def _axis_direction_text(value: Any) -> str:
    return (f"The centrifugal load needs its axis direction as a list of three finite numbers [a, b, c], "
            f"got {_shown(value)}.")


def _axis_point_text(value: Any) -> str:
    return (f"The centrifugal load needs its axis point as a list of three finite numbers [x, y, z] in mm, "
            f"got {_shown(value)}.")


def _point_text(value: Any) -> str:
    return (f"The point for the moment of the centrifugal load must be a list of three finite numbers "
            f"[x, y, z] in mm, got {_shown(value)}.")


def _type_text(element_type: Any) -> str:
    return (f"The centrifugal load cannot be applied to element type {_shown(element_type)}: its consistent "
            f"nodal load is computed for {', '.join(body_force.SUPPORTED_TYPES)} only. Refusing rather "
            f"than approximating.")


def _held_text(item: Any) -> str:
    return (f"A held node-DOF of the centrifugal load must be a pair (node id, dof) with an integer node id "
            f"and dof 1, 2 or 3 (x, y, z), got {_shown(item)}.")


def _positive(value: Any, text) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PipelineError(text(value))
    try:
        number = float(value)
    except OverflowError:
        raise PipelineError(text(value)) from None
    if not math.isfinite(number) or not number > 0.0:
        raise PipelineError(text(value))
    return number


def _three(value: Any) -> np.ndarray | None:
    """Three finite int or float values (a list or tuple, never a bool) as an array, else None."""
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    if any(isinstance(c, bool) or not isinstance(c, (int, float)) for c in value):
        return None
    try:
        values = np.array([float(c) for c in value])
    except OverflowError:
        return None
    return values if np.all(np.isfinite(values)) else None


def _axis_unit(axis_direction: Any) -> np.ndarray:
    """The unit axis direction by centrifugal_options.unit_direction (the one normalisation), its
    refusals given in this module's words."""
    try:
        return np.array(unit_direction(axis_direction))
    except PipelineError as exc:
        if str(exc) == DIRECTION_ZERO_TEXT:
            raise PipelineError(AXIS_ZERO_TEXT) from None
        raise PipelineError(_axis_direction_text(axis_direction)) from None


def check_element_type(element_type: Any) -> str:
    """The upper-case type name if this module computes a centrifugal load for it (a type of
    body_force.SUPPORTED_TYPES, each with a row of QUADRATURE), else a loud refusal in this module's
    own words."""
    name = str(element_type).upper()
    if name in body_force.SUPPORTED_TYPES and name in QUADRATURE:
        return name
    raise PipelineError(_type_text(element_type))


# ------------------------------------------------------------------------- results
@dataclass(frozen=True)
class HeldShare:
    """The part of the nodal loads that sits on held node-DOFs.

    total: sum, over the held node-DOFs (each counted once), of that node's load component (N).
    node_loads: str(node id) -> [fx, fy, fz] (N), all three components of every held node that
        carries a load, in the shape of the gravity record's constrained_node_loads
        (solving/pygccx_builder.py, read by postprocessing/equilibrium.py, which applies its own
        node-DOF mask to it).
    """

    total: tuple[float, float, float]
    node_loads: dict[str, list[float]]


@dataclass(frozen=True)
class CentrifugalLoad:
    """Result for the whole body (all elements given).

    rho, omega_squared, axis_point: as given (tonne/mm^3, (rad/s)^2, mm).
    axis_direction: the unit direction used (unit_direction of the one given, sign kept).
    volume (mm^3), mass = rho * volume (tonne), centroid (mm): by this module's rules.
    nodal_loads: node id -> consistent centrifugal load (N); they sum to `resultant`.
    resultant: F = sum of the nodal loads (N).
    moment_about_axis_point: sum (x_n - p) x f_n (N mm).
    moment_about_origin: sum x_n x f_n (N mm), the frame of the equilibrium check.
    element_types: the types used, sorted; n_elements: how many elements.
    held: the share on the held node-DOFs given to centrifugal_load, or None when none were given.
    """

    rho: float
    omega_squared: float
    axis_point: tuple[float, float, float]
    axis_direction: tuple[float, float, float]
    volume: float
    mass: float
    centroid: tuple[float, float, float]
    nodal_loads: dict[int, tuple[float, float, float]]
    resultant: tuple[float, float, float]
    moment_about_axis_point: tuple[float, float, float]
    moment_about_origin: tuple[float, float, float]
    element_types: tuple[str, ...]
    n_elements: int
    held: HeldShare | None

    def moment_about(self, point: Sequence[float]) -> tuple[float, float, float]:
        """The moment of the nodal loads about `point` q (N mm): sum (x_n - q) x f_n, computed as
        moment_about_axis_point + (p - q) x resultant (the same sum, regrouped).

        Raises:
            PipelineError: For a point that is not a list or tuple of three finite numbers.
        """
        q = _three(point)
        if q is None:
            raise PipelineError(_point_text(point))
        moment = np.array(self.moment_about_axis_point) + np.cross(np.array(self.axis_point) - q,
                                                                   np.array(self.resultant))
        return _tuple3(moment)


def _tuple3(vector: np.ndarray) -> tuple[float, float, float]:
    return (float(vector[0]), float(vector[1]), float(vector[2]))


# ------------------------------------------------------------------------ held share
def held_share(nodal_loads: Mapping[int, Sequence[float]],
               held: Iterable[Sequence[int]]) -> HeldShare:
    """
    The share of `nodal_loads` on the held node-DOFs `held`, given as (node id, dof) pairs with dof
    1, 2 or 3 (x, y, z): a support that holds different DOFs on different nodes is given pair by
    pair. A pair given twice counts once (the pairs form a set). The sum is body_force's
    masked_correction (the one held-DOF sum). A held node that carries no load (it is in no element)
    adds nothing and has no entry in node_loads, as in the gravity record.

    Raises:
        PipelineError: For an item that is not such a pair.
    """
    mask: set[tuple[int, int]] = set()
    for item in held:
        try:
            node, dof = item
        except (TypeError, ValueError):
            raise PipelineError(_held_text(item)) from None
        if not _is_integer(node) or not _is_integer(dof) or int(dof) not in (1, 2, 3):
            raise PipelineError(_held_text(item))
        mask.add((int(node), int(dof) - 1))
    total = body_force.masked_correction(nodal_loads, mask)
    nodes = sorted({node for node, _ in mask})
    return HeldShare(total=total,
                     node_loads={str(node): [float(c) for c in nodal_loads[node]]
                                 for node in nodes if node in nodal_loads})


# ------------------------------------------------------------------------- the body
def _element(entry: Any, index: int, node_coordinates: Mapping[int, Sequence[float]]) -> tuple[str, tuple[int, ...]]:
    try:
        element_type, node_ids = entry
    except (TypeError, ValueError):
        raise PipelineError(
            f"The centrifugal load cannot be computed: element {index} is not a pair (element type, node "
            f"ids), got {_shown(entry)}.") from None
    name = check_element_type(element_type)
    try:
        ids = tuple(operator.index(n) for n in node_ids)
    except TypeError:
        raise PipelineError(
            f"The centrifugal load cannot be computed: the node ids of element {index} (type {name}) "
            f"must be integers, got {_shown(node_ids)}.") from None
    count = body_force._NODES_PER_TYPE[name]
    if len(ids) != count:
        raise PipelineError(
            f"The centrifugal load cannot be computed: element {index} (type {name}) needs {count} node "
            f"ids, got {len(ids)}.")
    for node in ids:
        if node not in node_coordinates:
            raise PipelineError(
                f"The centrifugal load cannot be computed: node {node} of element {index} (type {name}) "
                f"has no coordinates.")
    return name, ids


def _coordinates(node: int, value: Any) -> np.ndarray:
    try:
        xyz = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError):
        xyz = None
    if xyz is None or xyz.shape != (3,) or not np.all(np.isfinite(xyz)):
        raise PipelineError(
            f"The centrifugal load cannot be computed: node {node} has coordinates that are not three "
            f"finite numbers, got {_shown(value)}.")
    return xyz


def centrifugal_load(elements: Iterable[tuple[str, Sequence[int]]],
                     node_coordinates: Mapping[int, Sequence[float]],
                     rho: float, omega_squared: float,
                     axis_point: Sequence[float], axis_direction: Sequence[float],
                     held: Iterable[Sequence[int]] | None = None) -> CentrifugalLoad:
    """
    The consistent nodal centrifugal loads of a body and their resultant and moments (module
    docstring).

    Args:
        elements: (CalculiX element type, node ids in CalculiX node order) per element.
        node_coordinates: node id -> (x, y, z) in mm.
        rho: density, tonne/mm^3.
        omega_squared: the square of the angular velocity, (rad/s)^2
            (centrifugal_options.omega_squared converts a speed).
        axis_point: [x, y, z] in mm, a point of the rotation axis.
        axis_direction: [a, b, c], any vector along the axis that is not zero.
        held: optional (node id, dof) pairs, dof 1-3, of the held node-DOFs; their share is returned
            in CentrifugalLoad.held (held_share).

    Raises:
        PipelineError: One message each: a density, or an omega^2, that is not a finite number
            greater than zero; an axis direction that is zero, or not three finite numbers; an axis
            point that is not three finite numbers; no elements; an element that is not a pair, of a
            type this module does not compute, with non-integer node ids or the wrong number of
            them; a node without coordinates or with coordinates that are not three finite numbers;
            a Jacobian determinant that is not positive at a quadrature point (an inverted or
            degenerate element); a held item that is not a (node id, dof 1-3) pair.
    """
    rho_value = _positive(rho, _density_text)
    omega2 = _positive(omega_squared, _omega_squared_text)
    point = _three(axis_point)
    if point is None:
        raise PipelineError(_axis_point_text(axis_point))
    direction = _axis_unit(axis_direction)

    groups: dict[str, list[tuple[int, tuple[int, ...]]]] = {}
    count = 0
    for index, entry in enumerate(elements, 1):
        name, ids = _element(entry, index, node_coordinates)
        groups.setdefault(name, []).append((index, ids))
        count = index
    if count == 0:
        raise PipelineError("No elements were given: there is no body for the centrifugal load to act on.")

    node_ids = sorted({node for items in groups.values() for _, ids in items for node in ids})
    row = {node: i for i, node in enumerate(node_ids)}
    xyz = np.array([_coordinates(node, node_coordinates[node]) for node in node_ids])

    loads = np.zeros((len(node_ids), 3))
    volume = 0.0
    first_moment = np.zeros(3)
    for name in sorted(groups):
        shape_n, shape_dn, weights = _TABLES[name]
        items = groups[name]
        for start in range(0, len(items), _CHUNK):
            chunk = items[start:start + _CHUNK]
            rows = np.array([[row[node] for node in ids] for _, ids in chunk])
            coords = xyz[rows]                                              # (e, k, 3)
            jac = np.einsum("qka,ekb->eqab", shape_dn, coords)               # d x_b / d xi_a
            det = np.linalg.det(jac)                                         # (e, q)
            bad = np.argwhere(~(det > 0.0))
            if len(bad):
                e, q = bad[0]
                index, ids = chunk[e]
                raise PipelineError(
                    f"The centrifugal load cannot be computed: element {index} (type {name}, nodes "
                    f"{_shown(list(ids))}) has a Jacobian determinant that is not positive "
                    f"({float(det[e, q]):g}) at a quadrature point: it is inverted or degenerate.")
            x = np.einsum("qk,ekb->eqb", shape_n, coords)                   # (e, q, 3)
            y = x - point
            r = y - (y @ direction)[..., None] * direction
            w = weights[None, :] * det                                       # (e, q)
            volume += float(w.sum())
            first_moment += np.einsum("eq,eqb->b", w, x)
            f = np.einsum("eq,qk,eqb->ekb", w, shape_n, r)                  # (e, k, 3)
            np.add.at(loads, rows.reshape(-1), f.reshape(-1, 3))
    loads *= rho_value * omega2

    nodal_loads = {node: _tuple3(loads[i]) for node, i in row.items()}
    return CentrifugalLoad(
        rho=rho_value,
        omega_squared=omega2,
        axis_point=_tuple3(point),
        axis_direction=_tuple3(direction),
        volume=volume,
        mass=rho_value * volume,
        centroid=_tuple3(first_moment / volume),
        nodal_loads=nodal_loads,
        resultant=_tuple3(loads.sum(axis=0)),
        moment_about_axis_point=_tuple3(np.cross(xyz - point, loads).sum(axis=0)),
        moment_about_origin=_tuple3(np.cross(xyz, loads).sum(axis=0)),
        element_types=tuple(sorted(groups)),
        n_elements=count,
        held=None if held is None else held_share(nodal_loads, held),
    )
