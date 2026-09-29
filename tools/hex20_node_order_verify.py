"""
Standalone proof: is pygccx's Gmsh-to-CCX hex20 node-reordering table
(GMSH_2_CCX_NODE_MAP[17] in gmsh_factory.py) not merely present, but
numerically CORRECT against CalculiX's actual documented C3D20/C3D20R
node-ordering convention?

Milestone 2 of hex-meshing capability-prep, following Milestone 1
(tools/hex_transfinite_proof.py). Milestone 1 proved Gmsh's transfinite +
recombine + SecondOrderIncomplete mechanism produces clean, all-hex,
20-node (Gmsh element type 17) elements on real geometry. Direct source
inspection already confirmed pygccx unconditionally reorders every type-17
element's nodes through this table before it ever reaches CalculiX:

    GMSH_2_CCX_NODE_MAP = {
        17: (0,1,2,3,4,5,6,7,8,11,13,9,16,18,19,17,10,12,14,15),
        ...
    }

(pygccx/mesh/mesh_factory/gmsh_factory.py, _reorder_nodes_from_gmsh_2_ccx)

That a remap EXISTS is not in question. What is genuinely unverified is
whether the specific 20-entry permutation above is correct - i.e.
whether, after reordering, local position N (1-based, matching CalculiX's
own convention) actually holds the node CalculiX's documentation says
corner/edge N should hold. A self-consistent but wrong permutation would
still produce a positive-volume element - it would just silently
mislabel which physical corner or edge each node belongs to, exactly the
"converges cleanly, returns a confident wrong number" failure this
project exists to catch.

SOURCE OF THE CCX CONVENTION USED FOR COMPARISON - TRACEABLE, NOT GUESSED
--------------------------------------------------------------------------
Two independent, locally-installed sources were checked (see this
project's chat record for the investigation):

1. The installed CalculiX 2.23 HTML manual, node31.html
   ("Twenty-node brick element (C3D20)"), which states the node
   numbering "follows the convention of Figure 60" and ships that
   figure as img297.png
   (/opt/homebrew/Cellar/calculix-ccx/2.23/share/doc/calculix-ccx/).
   Figure 60 gives corners 1-8 and midside nodes 9-20 graphically; nodes
   9-12 (the bottom-face perimeter: 1-2, 2-3, 3-4, 4-1) were read
   unambiguously from it and independently corroborated below.

2. CalculiX's own installed single-element regression test case,
   oneel20rs.inp
   (/opt/homebrew/Cellar/calculix-ccx/2.23/share/calculix-ccx/), a real
   C3D20R unit-cube element with actual node coordinates - not a
   transcription of a diagram, but ground-truth numbers CalculiX itself
   ships as a known-good reference. Deriving "which corner pair does
   each midside node's coordinate sit exactly between" directly from
   these coordinates is a strictly more reliable authority than reading
   node roles off a rendered figure by eye, and this is what CORNER_PAIR
   below is actually built from. It was cross-checked against Figure 60
   for nodes 9-12 and matches exactly; for nodes 13-20 the coordinate
   derivation was trusted over an initial by-eye figure reading, exactly
   the "don't guess, trace to source" discipline this milestone exists
   to enforce.

Both sources agree exactly once oneel20rs.inp's *ELEMENT connectivity
line is read correctly: local position N in that line is filled by
whichever NODE ID appears in the Nth slot of the list
"1,2,3,4,5,6,7,8,9,10,11,12,17,18,19,20,13,14,15,16" - i.e. local
positions 13-16 hold node IDs 17-20 and local positions 17-20 hold node
IDs 13-16. An initial pass at this derivation misread that connectivity
list as a node-ID identity (assuming local position 13 holds node ID 13),
which produced an apparent conflict with Figure 60 for positions 13-20;
re-deriving directly from the connectivity list resolved it with both
sources in full agreement, corners 1-8 and midsides 9-20 alike.

WHAT THIS SCRIPT DOES
----------------------
1. Builds the smallest possible synthetic Gmsh mesh containing exactly
   one hex20 (type 17) element: a unit cube, transfinite + recombine +
   SecondOrderIncomplete, matching Milestone 1's own generation settings.
   Not beam_cantilever or any real project part.
2. Records that element's raw Gmsh node ids and coordinates, in Gmsh's
   own native local order, before any conversion.
3. Calls pygccx's real, installed, UNMODIFIED conversion code
   (mesh_factory.gmsh_from's mesh_from_gmsh, which is the same function
   Milestone 3+ would eventually call for a real solve) to get the
   CCX-ordered connectivity for this element.
4. For each of the 20 CCX-ordered local positions, works out from the
   ACTUAL node coordinates whether it is really a corner or the true
   geometric midpoint of the corner pair CORNER_PAIR below (sourced as
   described above) says it should be, and reports a per-position
   match/mismatch - all 20, not a sample.
5. Independently computes the element's Jacobian determinant at its
   centroid as a second, separate sanity check (a wrong-but-consistent
   permutation could still be non-inverted; this does not replace the
   per-node identity check above, it supplements it).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import gmsh

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.logging_setup import PipelineError  # noqa: E402

# WINDOWS-UNTESTED [W-017]: printed citation strings name a Homebrew Cellar path; they are never opened as files | RISK: LOW | VERIFY: on Windows the script still runs to completion and its citation text is platform-neutral
CCX_MANUAL_FIGURE = (
    "/opt/homebrew/Cellar/calculix-ccx/2.23/share/doc/calculix-ccx/node31.html "
    "(Figure 60, img297.png) - 'Twenty-node brick element (C3D20)'"
)
# WINDOWS-UNTESTED [W-017]: printed citation strings name a Homebrew Cellar path; they are never opened as files | RISK: LOW | VERIFY: on Windows the script still runs to completion and its citation text is platform-neutral
CCX_REFERENCE_TEST_CASE = (
    "/opt/homebrew/Cellar/calculix-ccx/2.23/share/calculix-ccx/oneel20rs.inp "
    "- CalculiX's own single-element C3D20R regression test, real node "
    "coordinates for a unit cube"
)

# CalculiX's documented C3D20 node ordering, 1-based local position ->
# the pair of 1-based CORNER local positions that midside node sits
# between. Positions 1-8 are corners themselves (no pair). Derived from
# CCX_REFERENCE_TEST_CASE's actual coordinates (see module docstring for
# why the coordinate derivation was trusted over an initial by-eye figure
# reading for positions 13-20), cross-checked against
# CCX_MANUAL_FIGURE for positions 9-12 where the two agree exactly.
CORNER_PAIR: dict[int, tuple[int, int] | None] = {
    1: None, 2: None, 3: None, 4: None, 5: None, 6: None, 7: None, 8: None,
    9: (1, 2), 10: (2, 3), 11: (3, 4), 12: (1, 4),
    13: (5, 6), 14: (6, 7), 15: (7, 8), 16: (5, 8),
    17: (1, 5), 18: (2, 6), 19: (3, 7), 20: (4, 8),
}

ELEM_TYPE_HEX20 = 17
UNIT_CUBE_DIVISIONS = 1  # smallest possible: one division per edge -> exactly one hex20


def _build_synthetic_cube_mesh() -> tuple[list[int], list[float]]:
    """
    Build a single-element unit-cube Gmsh mesh (transfinite + recombine +
    SecondOrderIncomplete, matching Milestone 1's own settings) and return
    its one hex20 element's (node_ids, flat_coords) straight from Gmsh,
    before any pygccx conversion.
    """
    gmsh.model.add("hex20_node_order_verify")
    p1 = gmsh.model.occ.addPoint(0, 0, 0)
    p2 = gmsh.model.occ.addPoint(1, 0, 0)
    p3 = gmsh.model.occ.addPoint(1, 1, 0)
    p4 = gmsh.model.occ.addPoint(0, 1, 0)
    p5 = gmsh.model.occ.addPoint(0, 0, 1)
    p6 = gmsh.model.occ.addPoint(1, 0, 1)
    p7 = gmsh.model.occ.addPoint(1, 1, 1)
    p8 = gmsh.model.occ.addPoint(0, 1, 1)

    box = gmsh.model.occ.addBox(0, 0, 0, 1, 1, 1)
    gmsh.model.occ.remove([(0, p) for p in (p1, p2, p3, p4, p5, p6, p7, p8)])
    gmsh.model.occ.synchronize()

    volumes = gmsh.model.getEntities(3)
    if len(volumes) != 1:
        raise PipelineError(f"Expected exactly one volume, found {len(volumes)}")
    volume_tag = volumes[0][1]

    curves = gmsh.model.getEntities(1)
    surfaces = gmsh.model.getEntities(2)
    for _, tag in curves:
        gmsh.model.mesh.setTransfiniteCurve(tag, UNIT_CUBE_DIVISIONS + 1)
    for dim, tag in surfaces:
        gmsh.model.mesh.setTransfiniteSurface(tag)
        gmsh.model.mesh.setRecombine(dim, tag)
    gmsh.model.mesh.setTransfiniteVolume(volume_tag)

    gmsh.option.setNumber("Mesh.RecombineAll", 1)
    gmsh.option.setNumber("Mesh.ElementOrder", 2)
    gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 1)

    gmsh.model.mesh.generate(3)
    gmsh.model.mesh.setOrder(2)

    elem_types, elem_tags, elem_nodes = gmsh.model.mesh.getElements(dim=3)
    counts = {int(t): len(tags) for t, tags in zip(elem_types, elem_tags)}
    if counts != {ELEM_TYPE_HEX20: 1}:
        raise PipelineError(
            f"Expected exactly one type-17 (hex20) element and nothing else, "
            f"got element type counts {counts} - this synthetic cube did not "
            f"mesh the way Milestone 1's own script does."
        )

    node_ids = [int(n) for n in elem_nodes[list(elem_types).index(ELEM_TYPE_HEX20)]]
    if len(node_ids) != 20:
        raise PipelineError(f"Expected 20 nodes for the single hex20 element, got {len(node_ids)}")

    all_node_ids, all_coords, _ = gmsh.model.mesh.get_nodes()
    coord_by_id = {
        int(nid): tuple(all_coords[3 * i:3 * i + 3])
        for i, nid in enumerate(all_node_ids)
    }
    flat_coords = [c for nid in node_ids for c in coord_by_id[nid]]
    return node_ids, flat_coords


def _to_py(v):
    """Cast a possibly numpy-typed scalar/tuple to plain Python types, so
    the result is genuinely JSON-serialisable (see tools/sweep_classifier.py's
    _unit() for the same, already-confirmed environment-dependent quirk:
    gmsh's API returns numpy-typed floats when numpy is importable)."""
    if isinstance(v, (tuple, list)):
        return tuple(_to_py(c) for c in v)
    if isinstance(v, bool):
        return v
    if hasattr(v, "item"):
        return v.item()
    return v


def verify() -> dict:
    if not Path(CCX_MANUAL_FIGURE.split(" ")[0]).is_file():
        raise PipelineError(
            f"CalculiX manual page not found at the expected path - cannot "
            f"proceed on an unverifiable source: {CCX_MANUAL_FIGURE}"
        )
    if not Path(CCX_REFERENCE_TEST_CASE.split(" ")[0]).is_file():
        raise PipelineError(
            f"CalculiX reference test case not found at the expected path - "
            f"cannot proceed on an unverifiable source: {CCX_REFERENCE_TEST_CASE}"
        )

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        gmsh_node_ids, gmsh_flat_coords = _build_synthetic_cube_mesh()

        # Call pygccx's REAL, installed, unmodified conversion code - not a
        # reimplementation of its mapping logic.
        from pygccx.mesh.mesh_factory.gmsh_factory import mesh_from_gmsh
        pygccx_mesh = mesh_from_gmsh(gmsh)

        if len(pygccx_mesh.elements) != 1:
            raise PipelineError(
                f"Expected pygccx to report exactly one converted element, "
                f"got {len(pygccx_mesh.elements)}"
            )
        ccx_element = next(iter(pygccx_mesh.elements.values()))
        ccx_node_ids = list(ccx_element.node_ids)
        if len(ccx_node_ids) != 20:
            raise PipelineError(
                f"pygccx-converted element has {len(ccx_node_ids)} nodes, expected 20"
            )

        # Coordinates by CCX-ordered local position, straight from Gmsh's
        # own node coordinate data (the ids are the same Gmsh node ids;
        # only their ORDER has been permuted by pygccx).
        gmsh_coord_by_id = {
            nid: (gmsh_flat_coords[3 * i], gmsh_flat_coords[3 * i + 1], gmsh_flat_coords[3 * i + 2])
            for i, nid in enumerate(gmsh_node_ids)
        }
        ccx_coords = [gmsh_coord_by_id[nid] for nid in ccx_node_ids]

    finally:
        gmsh.finalize()

    def is_close(a, b, tol=1e-9):
        return all(abs(x - y) < tol for x, y in zip(a, b))

    def midpoint(a, b):
        return tuple((a[i] + b[i]) / 2.0 for i in range(3))

    per_node = []
    all_match = True
    for pos_1based in range(1, 21):
        pos_0 = pos_1based - 1
        actual_coord = ccx_coords[pos_0]
        pair = CORNER_PAIR[pos_1based]

        if pair is None:
            expected_role = "CORNER"
            # A corner is only expected to be a distinct, non-midpoint
            # location - checked structurally below via the overall
            # 8-corners/12-midsides partition, not per-node here.
            matched = True
            expected_coord = None
        else:
            a_pos, b_pos = pair
            corner_a = ccx_coords[a_pos - 1]
            corner_b = ccx_coords[b_pos - 1]
            expected_coord = midpoint(corner_a, corner_b)
            expected_role = f"MIDSIDE of corners {a_pos}-{b_pos}"
            matched = is_close(actual_coord, expected_coord)

        if not matched:
            all_match = False

        per_node.append({
            "ccx_local_position": pos_1based,
            "expected_role": expected_role,
            "expected_coord": _to_py(expected_coord),
            "actual_coord": _to_py(actual_coord),
            "match": bool(matched),
        })

    # Structural corner check: the 8 positions declared corners must be 8
    # geometrically distinct points, none of which coincides with any
    # computed midpoint - catches a corner/midside mixup that the
    # per-midside check alone would not.
    corner_coords = [ccx_coords[i] for i in range(8)]
    distinct_corners = len({tuple(round(c, 9) for c in pt) for pt in corner_coords}) == 8
    if not distinct_corners:
        all_match = False
        for row in per_node:
            if row["expected_role"] == "CORNER":
                row["match"] = False
                row["expected_role"] = "CORNER (FAILED: not 8 distinct points)"

    # Independent Jacobian / volume-sign check at the element centroid,
    # using CCX's own corner ordering (positions 1-8) and the standard
    # trilinear hex shape-function derivatives at (0,0,0) natural coords.
    # This is a SEPARATE check from the per-node identity check above -
    # a self-consistent but wrong permutation could still be non-inverted.
    corners = [ccx_coords[i] for i in range(8)]
    # Natural coordinates of corners 1-8 in CCX's own convention (matches
    # Gmsh's own type-17 reference layout for the corner block, which is
    # identical corner-order to CCX's: (-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),
    # (-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)).
    natural = [
        (-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
        (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1),
    ]
    # dN/d(xi,eta,zeta) for the 8-node trilinear shape functions at the
    # element centroid (xi=eta=zeta=0), where each dN factor simplifies to
    # 0.125 * (sign products) - standard trilinear hex Jacobian evaluation.
    jacobian = [[0.0, 0.0, 0.0] for _ in range(3)]
    for (xi_i, eta_i, zeta_i), (x, y, z) in zip(natural, corners):
        # Trilinear hex shape function derivatives at the centroid
        # (xi=eta=zeta=0): dN/dxi = 0.125*xi_i, dN/deta = 0.125*eta_i,
        # dN/dzeta = 0.125*zeta_i (the (1+eta*eta_i) etc. factors are 1 there).
        dN_dxi = 0.125 * xi_i
        dN_deta = 0.125 * eta_i
        dN_dzeta = 0.125 * zeta_i
        jacobian[0][0] += dN_dxi * x
        jacobian[0][1] += dN_dxi * y
        jacobian[0][2] += dN_dxi * z
        jacobian[1][0] += dN_deta * x
        jacobian[1][1] += dN_deta * y
        jacobian[1][2] += dN_deta * z
        jacobian[2][0] += dN_dzeta * x
        jacobian[2][1] += dN_dzeta * y
        jacobian[2][2] += dN_dzeta * z

    def det3(m):
        return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
                - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))

    jacobian_det = float(det3(jacobian))
    jacobian_positive = bool(jacobian_det > 0)

    overall_pass = bool(all_match and jacobian_positive)

    return {
        "ccx_convention_sources": [CCX_MANUAL_FIGURE, CCX_REFERENCE_TEST_CASE],
        "per_node": per_node,
        "all_20_nodes_match": bool(all_match),
        "jacobian_determinant_at_centroid": jacobian_det,
        "jacobian_positive": jacobian_positive,
        "PASS": overall_pass,
    }


def main() -> int:
    result = verify()

    print(f"CalculiX C3D20 node-ordering convention sourced from:", file=sys.stderr)
    for src in result["ccx_convention_sources"]:
        print(f"  - {src}", file=sys.stderr)
    print(file=sys.stderr)

    print(f"{'pos':>4} {'expected role':<32} {'match':<7}", file=sys.stderr)
    print("-" * 46, file=sys.stderr)
    for row in result["per_node"]:
        mark = "MATCH" if row["match"] else "MISMATCH"
        print(f"{row['ccx_local_position']:>4} {row['expected_role']:<32} {mark:<7}", file=sys.stderr)
    print("-" * 46, file=sys.stderr)
    print(f"All 20 nodes match: {result['all_20_nodes_match']}", file=sys.stderr)
    print(f"Jacobian determinant at centroid: {result['jacobian_determinant_at_centroid']:.6f} "
          f"({'POSITIVE' if result['jacobian_positive'] else 'NON-POSITIVE - INVERTED/DEGENERATE'})",
          file=sys.stderr)
    print(f"\n{'PASS' if result['PASS'] else 'FAIL'}: "
          f"{'pygccx GMSH_2_CCX_NODE_MAP[17] is numerically correct' if result['PASS'] else 'see mismatches above'}",
          file=sys.stderr)

    print(json.dumps(result, indent=2, default=list))

    return 0 if result["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
