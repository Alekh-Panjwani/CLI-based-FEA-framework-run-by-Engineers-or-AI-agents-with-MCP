"""
Body-force (self-weight) mathematics for L1.2: pure, no I/O, no solver, mesher
or pygccx import. numpy only.

Given the elements of a mesh (CalculiX element type, node ids in CalculiX node
order), the node coordinates, the density rho (tonne/mm^3) and the gravity
acceleration vector (mm/s^2), this module computes, INDEPENDENTLY of anything
read back from the solver:

  * each element's volume and centroid, the body's total volume V and centroid;
  * the total weight W = rho * g * V along the gravity direction (newtons);
  * the consistent nodal gravity load f_n = rho * integral(N_n dV) * g_vector,
    the load CalculiX itself applies for *DLOAD ... GRAV;
  * the part of that load carried by constrained node-DOFs (masked_correction),
    which CalculiX does NOT include in the reaction it prints at those nodes
    (MEASURED, L1_1_CONSUMERS.txt section 3.3: the printed reaction falls short
    of W by exactly this load).

Shape functions and quadrature follow CalculiX (element-library rules):

    C3D4    linear tetrahedron      1 point
    C3D10   quadratic tetrahedron   4 points (exact for a straight-sided element)
    C3D8    linear brick            2x2x2 Gauss
    C3D8R   linear brick, reduced   1 point (CalculiX's reduced rule; the load
                                    is V_1pt/8 per node, standard trilinear N)
    C3D20   quadratic brick         3x3x3 Gauss
    C3D20R  quadratic brick         2x2x2 Gauss

Anything else is refused loudly, never approximated: C3D6 and C3D15 wedges,
and C3D8I (incompatible modes: its effective nodal load for a distorted brick
was not verified here; the pipeline's mesher writes C3D10 and C3D20R).

VALIDITY RANGE: straight-sided elements (mid-side nodes at the edge midpoints,
plane faces). For such elements the quadratures above integrate N_i * detJ
exactly (box and affine-mapped bricks, straight tets). For curved or
strongly distorted elements the same formula is still evaluated with the same
rule CalculiX uses, but agreement with the solver was not checked.

The volume used here is the one the SAME rule gives, so the sum of the nodal
loads equals W exactly by construction (the shape functions sum to one).

DOF convention: 0-based (0 = x, 1 = y, 2 = z), as in postprocessing/equilibrium.py.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from core.logging_setup import PipelineError

SUPPORTED_TYPES = ("C3D4", "C3D10", "C3D8", "C3D8R", "C3D20", "C3D20R")

_NODES_PER_TYPE = {"C3D4": 4, "C3D10": 10, "C3D8": 8, "C3D8R": 8, "C3D20": 20, "C3D20R": 20}


# ------------------------------------------------------------------ shape functions
def _tet4(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x, y, z = p
    n = np.array([1.0 - x - y - z, x, y, z])
    dn = np.array([[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    return n, dn


def _tet10(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Barycentric L1 = 1-x-y-z, L2 = x, L3 = y, L4 = z. CalculiX node order:
    # 1-4 corners; 5: 1-2, 6: 2-3, 7: 3-1, 8: 1-4, 9: 2-4, 10: 3-4.
    x, y, z = p
    lam = np.array([1.0 - x - y - z, x, y, z])
    dlam = np.array([[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    n = np.empty(10)
    dn = np.empty((10, 3))
    for i in range(4):
        n[i] = lam[i] * (2.0 * lam[i] - 1.0)
        dn[i] = (4.0 * lam[i] - 1.0) * dlam[i]
    for k, (a, b) in enumerate(((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))):
        n[4 + k] = 4.0 * lam[a] * lam[b]
        dn[4 + k] = 4.0 * (lam[a] * dlam[b] + lam[b] * dlam[a])
    return n, dn


_HEX8_REF = np.array([
    (-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
    (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)], dtype=float)

# CalculiX/Abaqus order: 9-12 mid-sides of the bottom face edges 1-2, 2-3, 3-4, 4-1;
# 13-16 the same on the top face (5-6, 6-7, 7-8, 8-5); 17-20 the vertical edges 1-5 .. 4-8.
_HEX20_REF = np.vstack([_HEX8_REF, np.array([
    (0, -1, -1), (1, 0, -1), (0, 1, -1), (-1, 0, -1),
    (0, -1, 1), (1, 0, 1), (0, 1, 1), (-1, 0, 1),
    (-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], dtype=float)])


def _hex8(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ref = _HEX8_REF
    a = 1.0 + ref[:, 0] * p[0]
    b = 1.0 + ref[:, 1] * p[1]
    c = 1.0 + ref[:, 2] * p[2]
    n = a * b * c / 8.0
    dn = np.stack([ref[:, 0] * b * c, ref[:, 1] * a * c, ref[:, 2] * a * b], axis=1) / 8.0
    return n, dn


def _hex20(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x, y, z = p
    n = np.empty(20)
    dn = np.empty((20, 3))
    for i, (xi, yi, zi) in enumerate(_HEX20_REF):
        if i < 8:       # corner: (1/8)(1+x xi)(1+y yi)(1+z zi)(x xi + y yi + z zi - 2)
            a, b, c = 1 + x * xi, 1 + y * yi, 1 + z * zi
            s = x * xi + y * yi + z * zi - 2.0
            n[i] = a * b * c * s / 8.0
            dn[i, 0] = xi * (b * c * s + a * b * c) / 8.0
            dn[i, 1] = yi * (a * c * s + a * b * c) / 8.0
            dn[i, 2] = zi * (a * b * s + a * b * c) / 8.0
        elif xi == 0:   # mid-side on an x-edge: (1/4)(1-x^2)(1+y yi)(1+z zi)
            b, c = 1 + y * yi, 1 + z * zi
            n[i] = (1 - x * x) * b * c / 4.0
            dn[i] = (-2 * x * b * c / 4.0, (1 - x * x) * yi * c / 4.0, (1 - x * x) * b * zi / 4.0)
        elif yi == 0:
            a, c = 1 + x * xi, 1 + z * zi
            n[i] = (1 - y * y) * a * c / 4.0
            dn[i] = ((1 - y * y) * xi * c / 4.0, -2 * y * a * c / 4.0, (1 - y * y) * a * zi / 4.0)
        else:
            a, b = 1 + x * xi, 1 + y * yi
            n[i] = (1 - z * z) * a * b / 4.0
            dn[i] = ((1 - z * z) * xi * b / 4.0, (1 - z * z) * a * yi / 4.0, -2 * z * a * b / 4.0)
    return n, dn


# ---------------------------------------------------------------------- quadrature
def _gauss_1d(count: int) -> list[tuple[float, float]]:
    if count == 1:
        return [(0.0, 2.0)]
    if count == 2:
        g = 1.0 / math.sqrt(3.0)
        return [(-g, 1.0), (g, 1.0)]
    if count == 3:
        g = math.sqrt(0.6)
        return [(-g, 5.0 / 9.0), (0.0, 8.0 / 9.0), (g, 5.0 / 9.0)]
    raise ValueError(count)


def _brick_rule(count: int) -> list[tuple[np.ndarray, float]]:
    line = _gauss_1d(count)
    return [(np.array([a, b, c]), wa * wb * wc)
            for (a, wa), (b, wb), (c, wc) in itertools.product(line, line, line)]


_TET4_RULE = [(np.array([0.25, 0.25, 0.25]), 1.0 / 6.0)]
_A, _B = 0.1381966011250105, 0.5854101966249685      # (5 - sqrt 5)/20, (5 + 3 sqrt 5)/20
_TET10_RULE = [(np.array(p), 1.0 / 24.0) for p in
               ((_A, _A, _A), (_B, _A, _A), (_A, _B, _A), (_A, _A, _B))]

_ELEMENTS = {
    "C3D4": (_tet4, _TET4_RULE),
    "C3D10": (_tet10, _TET10_RULE),
    "C3D8": (_hex8, _brick_rule(2)),
    "C3D8R": (_hex8, _brick_rule(1)),
    "C3D20": (_hex20, _brick_rule(3)),
    "C3D20R": (_hex20, _brick_rule(2)),
}


def check_supported(element_type: str) -> str:
    """The upper-case type name if supported, else a loud refusal."""
    name = str(element_type).upper()
    if name in _ELEMENTS:
        return name
    if name in ("C3D6", "C3D15"):
        why = "wedge elements are not supported for gravity"
    elif name == "C3D8I":
        why = ("C3D8I (incompatible modes) is not supported for gravity: its effective "
               "nodal load for a distorted brick was not verified")
    else:
        why = "this element type is not supported for gravity"
    raise PipelineError(
        f"Gravity cannot be applied to element type {element_type!r}: {why}. "
        f"Supported: {', '.join(SUPPORTED_TYPES)}. Refusing rather than approximating."
    )


# ----------------------------------------------------------------- element level
@dataclass(frozen=True)
class ElementIntegrals:
    """Integrals over one element: volume, centroid and the nodal shares
    s_i = integral(N_i dV) (they sum to the volume)."""

    volume: float
    centroid: tuple[float, float, float]
    shares: tuple[float, ...]


def element_integrals(element_type: str, node_coords: Sequence[Sequence[float]]) -> ElementIntegrals:
    """
    Volume, centroid and consistent nodal shares of ONE element, with the rule
    CalculiX uses for its type. Straight-sided elements only (module docstring).

    Args:
        element_type: CalculiX type name, e.g. "C3D10".
        node_coords: One xyz row per node, in CalculiX node order.

    Raises:
        PipelineError: Unsupported type, wrong node count, non-finite
            coordinates, or an inverted or degenerate element (detJ <= 0).
    """
    name = check_supported(element_type)
    coords = np.asarray(node_coords, dtype=float)
    if coords.shape != (_NODES_PER_TYPE[name], 3):
        raise PipelineError(
            f"Element type {name} needs {_NODES_PER_TYPE[name]} nodes of three "
            f"coordinates each, got an array of shape {coords.shape}."
        )
    if not np.all(np.isfinite(coords)):
        raise PipelineError(f"Element type {name} has non-finite node coordinates.")
    shape, rule = _ELEMENTS[name]
    volume = 0.0
    first_moment = np.zeros(3)
    shares = np.zeros(len(coords))
    for point, weight in rule:
        n, dn = shape(point)
        jac = dn.T @ coords                  # d x / d xi, rows = x, y, z derivative per xi
        det = float(np.linalg.det(jac))
        if not det > 0.0:
            raise PipelineError(
                f"Element type {name} has a non-positive Jacobian determinant ({det:g}): "
                f"the element is inverted or degenerate, so its weight cannot be computed."
            )
        w = weight * det
        volume += w
        shares += w * n
        first_moment += w * (n @ coords)
    return ElementIntegrals(volume=volume,
                            centroid=tuple(float(c) for c in first_moment / volume),
                            shares=tuple(float(s) for s in shares))


# ------------------------------------------------------------------- body level
@dataclass(frozen=True)
class BodyForce:
    """Result for the whole body (all elements given).

    volume: total volume V (mm^3), by the CalculiX rules.
    centroid: (x, y, z) of the body (mm).
    weight: W = rho * g * V * direction, as a vector (N).
    nodal_loads: node id -> consistent gravity load vector (N); sums to `weight`.
    """

    volume: float
    centroid: tuple[float, float, float]
    weight: tuple[float, float, float]
    nodal_loads: dict[int, tuple[float, float, float]]


def _check_density_and_g(rho: float, g_vector: Sequence[float]) -> np.ndarray:
    if not isinstance(rho, (int, float)) or isinstance(rho, bool) or not math.isfinite(rho) or not rho > 0:
        raise PipelineError(f"Density must be a finite positive number (tonne/mm^3), got {rho!r}.")
    gv = np.asarray(g_vector, dtype=float)
    if gv.shape != (3,) or not np.all(np.isfinite(gv)):
        raise PipelineError(f"The gravity vector must be three finite numbers (mm/s^2), got {g_vector!r}.")
    if not np.any(gv != 0.0):
        raise PipelineError("The gravity vector is zero.")
    return gv


def body_force(elements: Iterable[tuple[str, Sequence[int]]],
               node_coordinates: Mapping[int, Sequence[float]],
               rho: float, g_vector: Sequence[float]) -> BodyForce:
    """
    Total volume, centroid, weight and consistent nodal gravity loads of a body.

    Args:
        elements: (CalculiX element type, node ids in CalculiX node order) per element.
        node_coordinates: node id -> (x, y, z) in mm.
        rho: density, tonne/mm^3.
        g_vector: gravity acceleration vector, mm/s^2 (g * unit direction).

    Units: rho [t/mm^3] * volume [mm^3] * g [mm/s^2] = newtons.
    """
    gv = _check_density_and_g(rho, g_vector)
    volume = 0.0
    moment = np.zeros(3)
    shares: dict[int, float] = {}
    count = 0
    for element_type, node_ids in elements:
        count += 1
        try:
            xyz = [node_coordinates[int(n)] for n in node_ids]
        except KeyError as exc:
            raise PipelineError(f"Element node {exc.args[0]} has no coordinates.") from exc
        item = element_integrals(element_type, xyz)
        volume += item.volume
        moment += item.volume * np.array(item.centroid)
        for node, share in zip(node_ids, item.shares):
            shares[int(node)] = shares.get(int(node), 0.0) + share
    if count == 0:
        raise PipelineError("No elements were given: there is no body to weigh.")
    loads = {n: tuple(float(c) for c in rho * s * gv) for n, s in shares.items()}
    return BodyForce(
        volume=volume,
        centroid=tuple(float(c) for c in moment / volume),
        weight=tuple(float(c) for c in rho * volume * gv),
        nodal_loads=loads,
    )


# ------------------------------------------------------------ constrained correction
def constrained_dof_mask(constraints: Iterable[Mapping[str, Any]],
                         node_sets: Mapping[str, Iterable[int]],
                         known_nodes: Iterable[int] | None = None) -> set[tuple[int, int]]:
    """
    The set of constrained (node id, 0-based dof) pairs, built exactly as the
    reaction sum of postprocessing/equilibrium.py builds its mask (lines
    209-229): every constraint entry marks, for each node of its (upper-case)
    node set, each of its DOFs (entry "dof" is 1-based). A node-DOF in two
    entries, or twice in one, is ONE member of the set.

    known_nodes: if given, nodes not in it are skipped (equilibrium.py skips
    nodes absent from the result file).
    """
    known = None if known_nodes is None else {int(n) for n in known_nodes}
    mask: set[tuple[int, int]] = set()
    for entry in constraints:
        name = str(entry["target"]).upper()
        dofs = [int(d) - 1 for d in entry["dof"]]
        for node in node_sets.get(name, []):
            node = int(node)
            if known is not None and node not in known:
                continue
            for dof in dofs:
                mask.add((node, dof))
    return mask


def masked_correction(nodal_loads: Mapping[int, Sequence[float]],
                      mask: Iterable[tuple[int, int]]) -> tuple[float, float, float]:
    """
    The gravity load on the constrained node-DOFs: for each (node, dof) of the
    mask, that node's load component, each node-DOF counted once (the mask is
    a set). A node with a load but no mask entry contributes nothing.

    This is the part of the applied gravity load that sits directly on held
    nodes, which CalculiX leaves out of the reaction it prints there (MEASURED).
    Returned as a force vector in newtons in the gravity direction; how it is
    added to the printed reaction (and its sign) is the equilibrium check's
    concern, not this module's.
    """
    total = np.zeros(3)
    for node, dof in set(mask):
        load = nodal_loads.get(int(node))
        if load is not None:
            total[int(dof)] += load[int(dof)]
    return (float(total[0]), float(total[1]), float(total[2]))
