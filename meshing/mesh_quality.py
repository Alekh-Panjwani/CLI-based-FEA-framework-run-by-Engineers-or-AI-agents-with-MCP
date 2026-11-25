"""
Independent quality check of a C3D10 (Gmsh type 11) mesh.

Gmsh's own high-order optimiser decides when it is "done"; this module does
NOT trust it. It recomputes the Jacobian determinant of every quadratic tet
from the node coordinates alone (numpy, no Gmsh) at the ten element nodes, and
reports

    min_det               smallest determinant anywhere (<= 0 means inverted)
    n_inverted            elements with any determinant <= 0
    min_scaled_jacobian   min over elements of (min det / max det) over the ten
                          sample points; 1 = undistorted, 0 = degenerate,
                          negative = inverted (Gmsh's "ScaledJac" definition)
    min_edge_mm           shortest corner-to-corner edge

An inverted element, or one below MIN_SCALED_JACOBIAN, is refused loudly: a
mesh that "looks fine" but contains a folded element gives a wrong result with
no solver error.

MIN_SCALED_JACOBIAN is PROVISIONAL (0.01). Measured on the spoiler part at
30 mm: HighOrderOptimize 2 gave 0.077, mode 3 gave 0.0026 and unoptimised
mesh 0.0022 - the last two are refused. Tighten once more parts are measured.
"""

import numpy as np

from core.logging_setup import PipelineError

MIN_SCALED_JACOBIAN = 0.01

# Local (r, s, t) of the ten nodes of Gmsh's 10-node tetrahedron.
_NODE_LOCAL = np.array([
    [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
    [.5, 0, 0], [.5, .5, 0], [0, .5, 0], [0, 0, .5], [0, .5, .5], [.5, 0, .5],
])
_EDGE_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def _shape_gradients(r: float, s: float, t: float) -> np.ndarray:
    """d N_i / d(r,s,t) for the 10 shape functions, Gmsh node order."""
    u = 1.0 - r - s - t
    d = np.zeros((10, 3))
    d[0] = [-(4 * u - 1)] * 3
    d[1] = [4 * r - 1, 0, 0]
    d[2] = [0, 4 * s - 1, 0]
    d[3] = [0, 0, 4 * t - 1]
    d[4] = [4 * (u - r), -4 * r, -4 * r]
    d[5] = [4 * s, 4 * r, 0]
    d[6] = [-4 * s, 4 * (u - s), -4 * s]
    d[7] = [-4 * t, -4 * t, 4 * (u - t)]
    d[8] = [0, 4 * t, 4 * s]
    d[9] = [4 * t, 0, 4 * r]
    return d


def tet10_quality(element_coords: np.ndarray) -> dict:
    """
    Args:
        element_coords: array (n_elements, 10, 3) of node coordinates in mm,
            Gmsh node order.
    """
    p = np.asarray(element_coords, dtype=float)
    if p.ndim != 3 or p.shape[1:] != (10, 3):
        raise PipelineError(f"tet10_quality expects an (n, 10, 3) array, got {p.shape}")
    if p.shape[0] == 0:
        raise PipelineError("tet10_quality: the mesh has no elements.")
    dets = np.empty((len(_NODE_LOCAL), p.shape[0]))
    for i, loc in enumerate(_NODE_LOCAL):
        jac = np.einsum("na,eni->eai", _shape_gradients(*loc), p)
        dets[i] = np.linalg.det(jac)
    per_element_min = dets.min(axis=0)
    per_element_max = dets.max(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled = np.where(per_element_max > 0, per_element_min / per_element_max, -1.0)
    edges = np.linalg.norm(
        p[:, [a for a, _ in _EDGE_PAIRS]] - p[:, [b for _, b in _EDGE_PAIRS]], axis=2)
    return {
        "n_elements": int(p.shape[0]),
        "min_det": float(per_element_min.min()),
        "n_inverted": int((per_element_min <= 0).sum()),
        "min_scaled_jacobian": float(scaled.min()),
        "min_edge_mm": float(edges.min()),
    }


def check_quality(quality: dict, threshold: float = MIN_SCALED_JACOBIAN) -> None:
    """Raise PipelineError if the mesh has an inverted or too-distorted element."""
    if quality["n_inverted"] > 0 or quality["min_det"] <= 0:
        raise PipelineError(
            f"The mesh contains {quality['n_inverted']} inverted quadratic "
            f"tetrahedra (non-positive Jacobian). It is refused: a folded element "
            f"gives a wrong result without any solver error. Use a smaller "
            f"element size.")
    if quality["min_scaled_jacobian"] < threshold:
        raise PipelineError(
            f"The mesh's worst element has a scaled Jacobian of "
            f"{quality['min_scaled_jacobian']:.4f}, below the minimum "
            f"{threshold} (meshing/mesh_quality.py). It is refused. Use a "
            f"smaller element size.")
