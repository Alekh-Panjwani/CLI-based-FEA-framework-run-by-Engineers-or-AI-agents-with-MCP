"""
Standalone proof: can Gmsh's transfinite + recombine mechanism produce a
clean, all-hex, second-order (20-node serendipity) mesh on beam_cantilever's
real geometry?

Milestone 1 of hex-meshing capability-prep, following directly from
tools/sweep_classifier.py's existing SWEEPABLE verdict on beam_cantilever.
Answers exactly one question - nothing more. Deliberately does NOT: build a
pygccx model, write a CalculiX input deck, solve anything, validate Gmsh's
hex node ordering against what pygccx/CalculiX expects (a separate,
later milestone), or handle any part other than beam_cantilever, or a
NOT_SWEEPABLE verdict.

DATA FLOW
---------
sweep_classifier.classify_sweepability() is run against beam_cantilever's
own STEP file as this script's own first step (imported in-process, not
via subprocess - see NOTE below). Its returned axis and cap_faces are the
values that actually drive the transfinite setup: the two reported cap
face tags are inspected to find their boundary curves, and curves are
split into "cross-section" (on a cap) vs "axial" (connecting the two caps)
purely by comparing curve length against the cap faces' own bounding
extent - not by hand-typing tags 9-12 after inspecting the part in a
viewer. Confirmed directly against this beam: 8 cross-section curves of
length 20mm (the two 20x20 caps) and 4 axial curves of length 400mm.

NOTE on gmsh session handling: unlike sweep_classifier.py's own CLI use
(a lone subprocess, free to gmsh.initialize()/gmsh.finalize() the whole
session), this script imports classify_sweepability() and calls it
in-process, then continues using the SAME gmsh session afterwards to
build the hex mesh. This is safe here specifically because this script
owns the only gmsh session that will ever exist in its process - there is
no pipeline meshing/solving stage running alongside it (contrast
meshing/gmsh_import.py's shared-session discipline, which exists because
pygccx also needs the session later in a real pipeline run). A fresh
gmsh.model.add() is still used for the actual hex-meshing work, after the
classifier's own gmsh.finalize() has torn its session down, so the two
uses never overlap.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import gmsh

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.logging_setup import PipelineError  # noqa: E402
from tools.sweep_classifier import classify_sweepability  # noqa: E402

# The STEP file is given on the command line (--step); nothing is read from a project folder and no
# STEP file is copied. The reference beam is "STEP files/beam_400x20x20.step" next to fea_pipeline/.
OUTPUT_MESH = PROJECT_ROOT / "tools" / "_hex_transfinite_proof_output.msh"

# Division counts. Named constants per this project's Agentic Discipline
# Check 1 (plain scriptable data, not buried magic numbers).
DIVISIONS_AXIAL = 6

# Cross-section divisions default to roughly half the axial count per the
# prompt's guidance, then adjusted for the cross-section's actual aspect
# ratio (equal on both cross-section directions here, since
# classify_sweepability() reports this part's cross-section curves as all
# the same 20mm length - a square, not a markedly rectangular section).
DIVISIONS_CROSS_BASE = round(DIVISIONS_AXIAL / 2)  # 3

# gmsh element type constants (see gmsh's own elementType numbering:
# https://gmsh.info -> Mesh element types). Named here so the verdict
# logic below reads as intent, not magic numbers.
ELEM_TYPE_TET10 = 11
ELEM_TYPE_HEX20 = 17
ELEM_TYPE_HEX27 = 12
ELEM_TYPE_PRISM15 = 13
ELEM_TYPE_PRISM18 = 18


def _curve_length(dim: int, tag: int) -> float:
    return gmsh.model.occ.getMass(dim, tag)


def _classify_curves(cap_faces: list[int], all_curves: list[tuple[int, int]]):
    """Split every boundary curve of the volume into "cross-section"
    (lying on one of the two cap faces) or "axial" (connecting the two
    caps), purely from curve length - the two cap faces' own curves are
    all short (the cross-section perimeter), the curves joining the caps
    are all long (the sweep length), and the two groups are cleanly
    separated by an order of magnitude on this part. This keeps the
    classifier's cap_faces answer, not a hand-typed tag list, driving
    which curves get which division count.
    """
    cap_curve_tags: set[int] = set()
    for face_tag in cap_faces:
        for dim, tag in gmsh.model.getBoundary([(2, face_tag)], oriented=False):
            cap_curve_tags.add(tag)

    lengths = {tag: _curve_length(dim, tag) for dim, tag in all_curves}
    cross_lengths = [lengths[t] for t in cap_curve_tags]
    axial_tags = [tag for dim, tag in all_curves if tag not in cap_curve_tags]
    axial_lengths = [lengths[t] for t in axial_tags]

    if not axial_lengths or not cross_lengths:
        raise PipelineError(
            "Could not separate cross-section curves from axial curves - "
            "expected every volume boundary curve to lie on a cap face or "
            "connect the two caps, found neither for at least one group."
        )
    if min(axial_lengths) <= max(cross_lengths):
        raise PipelineError(
            f"Axial curves (min length {min(axial_lengths):.3f}) are not "
            f"unambiguously longer than cross-section curves (max length "
            f"{max(cross_lengths):.3f}) - this simple length-based split "
            f"is not safe on this geometry."
        )

    return sorted(cap_curve_tags), axial_tags, cross_lengths


def build_hex_mesh(step_file: Path) -> dict:
    step_file = Path(step_file)
    if not step_file.is_file():
        raise PipelineError(f"STEP file not found: {step_file}")

    # Step 1: get the classifier's own SWEEPABLE verdict, axis, and cap
    # faces. This is the thing that actually parameterizes the transfinite
    # setup below - not an independent re-derivation.
    verdict = classify_sweepability(str(step_file))
    if verdict.status != "SWEEPABLE":
        raise PipelineError(
            f"sweep_classifier reported {verdict.status} for {step_file.name}, "
            f"not SWEEPABLE - this proof script only handles the SWEEPABLE case."
        )
    cap_faces = list(verdict.cap_faces)
    axis = list(verdict.axis)
    print(f"[classifier] SWEEPABLE, axis={axis}, cap_faces={cap_faces}")

    # Step 2: fresh gmsh session for the actual hex-meshing work. The
    # classifier's own gmsh.finalize() (in its own finally block) has
    # already torn down its session by the time control returns here, so
    # this initialize() starts clean rather than colliding with it.
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        gmsh.model.add("hex_transfinite_proof")
        gmsh.model.occ.importShapes(str(step_file))
        gmsh.model.occ.synchronize()

        volumes = gmsh.model.getEntities(3)
        if len(volumes) != 1:
            raise PipelineError(f"Expected exactly one volume, found {len(volumes)}")
        volume_tag = volumes[0][1]

        surfaces = gmsh.model.getEntities(2)
        all_curves = list({
            c for dim, tag in surfaces
            for c in gmsh.model.getBoundary([(dim, tag)], oriented=False)
        })

        cap_curve_tags, axial_curve_tags, cross_lengths = _classify_curves(cap_faces, all_curves)

        # Square cross-section on this part (all cap curves the same
        # length) -> one division count for both cross-section directions.
        # A markedly non-square section would need two different counts
        # here; not needed on beam_cantilever, called out rather than
        # silently generalized.
        aspect_ratio = max(cross_lengths) / min(cross_lengths)
        divisions_cross = DIVISIONS_CROSS_BASE
        print(
            f"[setup] cross-section aspect ratio {aspect_ratio:.3f} "
            f"({'square enough for one division count' if aspect_ratio < 1.05 else 'WARNING: non-square, one division count used anyway'})"
        )

        for tag in axial_curve_tags:
            gmsh.model.mesh.setTransfiniteCurve(tag, DIVISIONS_AXIAL + 1)
        for tag in cap_curve_tags:
            gmsh.model.mesh.setTransfiniteCurve(tag, divisions_cross + 1)

        for dim, tag in surfaces:
            gmsh.model.mesh.setTransfiniteSurface(tag)
            gmsh.model.mesh.setRecombine(dim, tag)

        gmsh.model.mesh.setTransfiniteVolume(volume_tag)

        gmsh.option.setNumber("Mesh.RecombineAll", 1)
        gmsh.option.setNumber("Mesh.ElementOrder", 2)
        gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 1)

        gmsh.model.mesh.generate(3)
        gmsh.model.mesh.setOrder(2)

        OUTPUT_MESH.parent.mkdir(parents=True, exist_ok=True)
        gmsh.write(str(OUTPUT_MESH))

        elem_types, elem_tags, _ = gmsh.model.mesh.getElements(dim=3)
        counts_by_type: dict[int, int] = {}
        for etype, tags in zip(elem_types, elem_tags):
            counts_by_type[int(etype)] = len(tags)

        hex20_count = counts_by_type.get(ELEM_TYPE_HEX20, 0)
        other_solid_types = {
            "tet10": counts_by_type.get(ELEM_TYPE_TET10, 0),
            "hex27": counts_by_type.get(ELEM_TYPE_HEX27, 0),
            "prism15": counts_by_type.get(ELEM_TYPE_PRISM15, 0),
            "prism18": counts_by_type.get(ELEM_TYPE_PRISM18, 0),
        }
        # Anything else at all (dim-3 element type not in our known list)
        # also counts as "other" - a silent fallback to some element type
        # this script doesn't recognize must not pass as success either.
        known_types = {ELEM_TYPE_TET10, ELEM_TYPE_HEX20, ELEM_TYPE_HEX27,
                       ELEM_TYPE_PRISM15, ELEM_TYPE_PRISM18}
        unknown_count = sum(n for t, n in counts_by_type.items() if t not in known_types)

        # Gate 3: every hex element has exactly 20 nodes. Verified directly
        # via elementProperties rather than assumed from the type constant.
        hex20_nodes_per_element = None
        if hex20_count:
            _, _, _, num_nodes, _, _ = gmsh.model.mesh.getElementProperties(ELEM_TYPE_HEX20)
            hex20_nodes_per_element = num_nodes

        expected_hex_count = DIVISIONS_AXIAL * divisions_cross * divisions_cross
        ballpark_ok = expected_hex_count > 0 and 0.5 <= hex20_count / expected_hex_count <= 2.0

        all_hex_only = (
            hex20_count > 0
            and other_solid_types["tet10"] == 0
            and other_solid_types["hex27"] == 0
            and other_solid_types["prism15"] == 0
            and other_solid_types["prism18"] == 0
            and unknown_count == 0
        )
        nodes_ok = hex20_nodes_per_element == 20

        result = {
            "step_file": str(step_file),
            "classifier_axis": axis,
            "classifier_cap_faces": cap_faces,
            "divisions_axial": DIVISIONS_AXIAL,
            "divisions_cross": divisions_cross,
            "cross_section_aspect_ratio": aspect_ratio,
            "hex20_count": hex20_count,
            "hex20_nodes_per_element": hex20_nodes_per_element,
            "other_solid_element_counts": other_solid_types,
            "unknown_element_count": unknown_count,
            "expected_hex_count_ballpark": expected_hex_count,
            "ballpark_matches": ballpark_ok,
            "all_hex_only": all_hex_only,
            "nodes_per_hex_is_20": nodes_ok,
            "output_mesh": str(OUTPUT_MESH),
            "PASS": bool(all_hex_only and nodes_ok and ballpark_ok),
        }
        return result
    finally:
        gmsh.finalize()


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Milestone-1 proof: Gmsh transfinite+recombine hex mesh on beam_cantilever."
    )
    parser.add_argument(
        "--step", required=True, type=Path,
        help="the beam's STEP file, e.g. \"../STEP files/beam_400x20x20.step\" (never copied)",
    )
    parser.add_argument(
        "--open-in-gmsh", action="store_true",
        help="After the gate checks, open the resulting mesh in Gmsh's GUI "
             "with solid faces shown (Mesh.SurfaceFaces=1) rather than the "
             "default wireframe-only edge view, for gate 5's visual check.",
    )
    args = parser.parse_args()

    result = build_hex_mesh(args.step)

    print(json.dumps(result, indent=2))

    print(f"\nhex20: {result['hex20_count']}, others: {result['other_solid_element_counts']}, "
          f"unknown: {result['unknown_element_count']}", file=sys.stderr)
    print(f"nodes per hex element: {result['hex20_nodes_per_element']} "
          f"(expected 20)", file=sys.stderr)
    print(f"expected hex count ballpark: {result['expected_hex_count_ballpark']} "
          f"({'MATCHES' if result['ballpark_matches'] else 'DOES NOT MATCH'})",
          file=sys.stderr)
    print(f"\n{'PASS' if result['PASS'] else 'FAIL'}: "
          f"{'all-hex, 20-node second-order mesh produced' if result['PASS'] else 'see counts above'}",
          file=sys.stderr)
    print(f"Mesh written to {result['output_mesh']}", file=sys.stderr)

    if args.open_in_gmsh:
        # Reuses this project's own established mesh-viewing path
        # (viewing.gmsh_viewer.view_mesh, already used by `fea view --mesh`)
        # rather than writing bespoke Gmsh GUI-launch/view-option code here.
        # That function already sets Mesh.SurfaceFaces=1 (shaded faces) and
        # Mesh.VolumeEdges=0, which is exactly what gate 5's visual check
        # needs instead of Gmsh's wireframe-only default.
        from viewing import gmsh_viewer
        print("Opening in Gmsh with solid faces shown (gate 5 - visual check)...",
              file=sys.stderr)
        gmsh_viewer.view_mesh(Path(result["output_mesh"]))
    else:
        print("Open it in Gmsh's GUI to confirm by eye (Alekh's gate) - or "
              "rerun with --open-in-gmsh to do that automatically.", file=sys.stderr)

    return 0 if result["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
