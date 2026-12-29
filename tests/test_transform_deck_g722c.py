"""
G7.2.2.c: the *TRANSFORM cards of local axes in the solver input. No mesher and no solver: the decks
are written by the pipeline's own builder on the hand-made meshes of tests/_g712d_decks.py (a
2 x 1.5 x 1 mm box with its corner at the origin: 6 C3D10 tetrahedra, or one C3D20R brick) and read
back as text.

Rows (PLAN.md with its Amendment A, CRITIC_PLAN.md of AGENTS/runs/designer-20261230-0025/G7.2.2.c/):
  C1  tet and hex: one *TRANSFORM per local tag, the floats handed to pygccx within 1e-12 of the hand
      values and the text at 8 significant digits; the card after the material, before *BOUNDARY.
  C2  the *BOUNDARY lines of local tags keep their form and dof numbers: the deck less its *TRANSFORM
      cards is the golden deck of the same run in global axes (tests/fixtures/g712d_decks).
  C3  MUST FAIL: a node in two systems, a node on a cylinder axis, a local tag sharing nodes with a
      global entry of fewer than three dofs, a local tag sharing nodes with a force's coupling face:
      each refused before the first keyword in the rule's words, no file written; each twin builds.
  C4  the 16 goldens: tests.test_centrifugal_deck_g712d GoldenDeckTests (the helper passes
      `local_axes` only when a test gives it); here: a block no entry names writes no card.
  C5  metadata["local_axes"]: every E6 key, with the a and b written on the cards.
  C6  the builder's own guard (Amendment A1, A2): `system` on a constraint without local axes, on a
      force, on a pressure; local axes with modal, buckling, nlgeom, plasticity, centrifugal; also with
      local_axes=None on static, modal and buckling; also with the set-up and analysis rules patched out.

HAND VALUES (worked here, not read from the code under test):
  FRAME, rectangular, x_direction (1, 1, 0), xy_direction (0, 1, 0):
      x' = (1, 1, 0)/sqrt2; xy - (xy.x') x' = (0, 1, 0) - (1/2)(1, 1, 0) = (-1/2, 1/2, 0), so
      y' = (-1, 1, 0)/sqrt2. Card: a = x', b = y' (never the directions as entered).
  BORE, cylindrical, axis_point (5, -3, 2), axis_direction (7, 4, 12), |d|^2 = 209:
      the tag FIXED_END (x = 0, y in [0, 1.5], z in [0, 1]) spans (4 x 1.5 + 12 x 1)/sqrt209 = 1.245 mm
      along the axis, so L = max(1, 5, 1.245) = 5 and b = (5, -3, 2) + 5 (7, 4, 12)/sqrt209.
  SHAFT, cylindrical, axis_point (0.3, -0.5, 0.2), axis_direction (0, 3, 4), unit (0, 0.6, 0.8):
      FIXED_END spans 0.6 x 1.5 + 0.8 x 1 = 1.7 mm along the axis, above the floor and above
      max|point| = 0.5, so L = 1.7 (the extent term, Amendment A2 N-5) and
      b = (0.3, -0.5 + 1.02, 0.2 + 1.36) = (0.3, 0.52, 1.56). The edge LOWER (x = 0, z = 0) alone
      spans 0.6 x 1.5 = 0.9 mm (its own L would be the floor, 1 mm): ONE L per system gives its card
      the same b as FIXED_END's (Amendment A2 N-1).
  Node counts: FIXED_END 9 on C3D10 (4 corners, 4 edge middles, the face diagonal's middle) and 8 on
  C3D20R (4 corners, 4 edge middles); LOWER 3 (2 corners, 1 middle) and the x = 2, y = 0 edge 3, on
  both. Node 1 is the corner (0, 0, 0) and node 2 the corner (2, 0, 0) on both meshes.

Run with:
    python -m unittest tests.test_transform_deck_g722c -v
"""

import json
import math
import unittest
from unittest import mock

from core.logging_setup import PipelineError
from solving import local_axes_options as lo
from solving import pygccx_builder
from solving.analysis_options import AnalysisOptions, parse_analysis
from solving.centrifugal_options import parse_centrifugal
from solving.gravity_options import parse_gravity
from tests import _g712d_decks as decks
from tests._g712d_decks import DRIVEN, FIXED, FORCE, MATERIAL, PLASTIC, PRESSURE, PUSH, build_deck
from tests.test_plasticity_solver import StubModel

TET, HEX = "C3D10", "C3D20R"
TOL = 1e-12

H = 1.0 / math.sqrt(2.0)
S209 = math.sqrt(209.0)
RECT = {"type": "rectangular", "x_direction": [1, 1, 0], "xy_direction": [0, 1, 0]}
BORE = {"type": "cylindrical", "axis_point": [5, -3, 2], "axis_direction": [7, 4, 12]}
SHAFT = {"type": "cylindrical", "axis_point": [0.3, -0.5, 0.2], "axis_direction": [0, 3, 4]}
AXIS_X = {"type": "cylindrical", "axis_point": [0, 0, 0], "axis_direction": [1, 0, 0]}

HAND = {
    "FRAME": ("R", (H, H, 0.0), (-H, H, 0.0)),
    "BORE": ("C", (5.0, -3.0, 2.0), (5.0 + 5.0 * 7.0 / S209, -3.0 + 5.0 * 4.0 / S209, 2.0 + 5.0 * 12.0 / S209)),
    "SHAFT": ("C", (0.3, -0.5, 0.2), (0.3, 0.52, 1.56)),
}
FRAME_TEXT = "7.0710678e-01,7.0710678e-01,0.0000000e+00,-7.0710678e-01,7.0710678e-01,0.0000000e+00"
FIXED_END_NODES = {TET: 9, HEX: 8}

EXTRA = {"LOWER": lambda x, y, z: x == 0.0 and z == 0.0, "BOTTOM": lambda x, y, z: y == 0.0}
E6_KEYS = {"type", "a", "b", "tags", "node_counts"}


def axes(**systems):
    return lo.parse_local_axes(systems)


def local(target, dof, system, **more):
    return {"target": target, "dof": list(dof), "system": system, **more}


def lines(text):
    return [line.strip() for line in text.splitlines()]


def without_cards(text):
    """The deck text less every *TRANSFORM card: its keyword line, its data line and the empty line
    pygccx writes after every model keyword."""
    out, skip = [], 0
    for line in text.splitlines(keepends=True):
        if skip:
            if skip == 1 and line.strip():
                raise AssertionError(f"no empty line after a *TRANSFORM card: {line!r}")
            skip -= 1
            continue
        if line.startswith("*TRANSFORM"):
            skip = 2
            continue
        out.append(line)
    return "".join(out)


def golden(kind, type_name):
    return (decks.GOLDEN_DIR / decks.golden_name(kind, type_name)).read_text()


def close(got, want, tol=TOL):
    return all(abs(g - w) <= tol * max(1.0, abs(w)) for g, w in zip(got, want)) and len(got) == len(want)


def nothing_written(test, deck):
    test.assertEqual((deck.left, deck.text, deck.steps, deck.keywords), ([], "", 0, 0))


class CardTests(unittest.TestCase):
    """C1 (E2): the card on tet and hex, its floats and its text."""

    def check_card(self, deck, tag, name):
        letter, a, b = HAND[name]
        self.assertIsNone(deck.error)
        self.assertEqual(deck.left, ["t.inp"])
        self.assertEqual(len(deck.transforms), 1)
        nset, got_a, got_b, got_letter = deck.transforms[0]
        self.assertEqual((nset, got_letter), (tag, letter))
        self.assertTrue(close(got_a, a), (got_a, a))
        self.assertTrue(close(got_b, b), (got_b, b))
        found = lines(deck.text)
        at = found.index(f"*TRANSFORM,NSET={tag},TYPE={letter}")
        self.assertEqual(found[at + 1], ",".join(format(c, ".7e") for c in a + b))
        self.assertEqual(sum(1 for line in found if line.startswith("*TRANSFORM")), 1)
        # after the material, before the first *BOUNDARY and before the step
        self.assertLess(found.index("*SOLID SECTION,MATERIAL=G712D_STEEL,ELSET=BODY"), at)
        self.assertLess(at, found.index("*BOUNDARY"))
        self.assertLess(at, next(i for i, line in enumerate(found) if line.startswith("*STEP")))
        return found[at + 1]

    def test_c1_rectangular_writes_the_unit_x_and_y_rows(self):
        for type_name in (TET, HEX):
            with self.subTest(type=type_name):
                deck = build_deck(type_name, constraints=[local("FIXED_END", [1, 2, 3], "frame")],
                                  loads=[FORCE], local_axes=axes(frame=RECT))
                self.assertEqual(self.check_card(deck, "FIXED_END", "FRAME"), FRAME_TEXT)
                self.assertNotIn("1.0000000e+00,1.0000000e+00,0.0000000e+00", deck.text)  # never x_direction

    def test_c1_cylindrical_bore_length_from_the_point(self):
        for type_name in (TET, HEX):
            with self.subTest(type=type_name):
                deck = build_deck(type_name, constraints=[local("FIXED_END", [1, 2, 3], "BORE")],
                                  loads=[FORCE], local_axes=axes(BORE=BORE))
                text = self.check_card(deck, "FIXED_END", "BORE")
                self.assertTrue(text.startswith("5.0000000e+00,-3.0000000e+00,2.0000000e+00,"), text)

    def test_c1_cylindrical_shaft_length_from_the_tag_extent(self):
        for type_name in (TET, HEX):
            with self.subTest(type=type_name):
                deck = build_deck(type_name, constraints=[local("FIXED_END", [1, 2, 3], "SHAFT")],
                                  loads=[FORCE], local_axes=axes(SHAFT=SHAFT))
                self.assertEqual(self.check_card(deck, "FIXED_END", "SHAFT"),
                                 "3.0000000e-01,-5.0000000e-01,2.0000000e-01,3.0000000e-01,5.2000000e-01,"
                                 "1.5600000e+00")

    def test_c1_the_hand_b_is_not_the_floor_or_the_point_length(self):
        """The check can fail: L = 1 (floor) or L = |point| would give another b."""
        deck = build_deck(HEX, constraints=[local("FIXED_END", [1, 2, 3], "SHAFT")], loads=[FORCE],
                          local_axes=axes(SHAFT=SHAFT))
        b = deck.transforms[0][2]
        for wrong_length in (1.0, 0.5):
            wrong = (0.3, -0.5 + 0.6 * wrong_length, 0.2 + 0.8 * wrong_length)
            self.assertGreater(max(abs(g - w) for g, w in zip(b, wrong)), 0.5)

    def test_c1_one_length_per_system_on_every_card(self):
        for type_name in (TET, HEX):
            with self.subTest(type=type_name):
                deck = build_deck(type_name, constraints=[local("FIXED_END", [1, 2, 3], "SHAFT"),
                                                          local("LOWER", [1], "SHAFT")],
                                  loads=[FORCE], local_axes=axes(SHAFT=SHAFT), extra_sets=EXTRA)
                self.assertIsNone(deck.error)
                self.assertEqual([t[0] for t in deck.transforms], ["FIXED_END", "LOWER"])
                for _, a, b, letter in deck.transforms:
                    self.assertEqual(letter, "C")
                    self.assertTrue(close(a, HAND["SHAFT"][1]))
                    self.assertTrue(close(b, HAND["SHAFT"][2]), b)
                record = deck.metadata["local_axes"]["SHAFT"]
                self.assertEqual(record["tags"], ["FIXED_END", "LOWER"])
                self.assertEqual(record["node_counts"], {"FIXED_END": FIXED_END_NODES[type_name], "LOWER": 3})
                self.assertEqual(record["b"], list(deck.transforms[0][2]))

    def test_c1_two_tags_of_one_system_get_one_card_each(self):
        """A tag named by two entries of its system gets one card; a second tag its own."""
        constraints = [local("FIXED_END", [1, 2, 3], "FRAME"), local("LOAD_FACE", [1], "FRAME", value=0.1),
                       local("FIXED_END", [1], "FRAME")]
        for type_name in (TET, HEX):
            with self.subTest(type=type_name):
                deck = build_deck(type_name, constraints=constraints, local_axes=axes(FRAME=RECT))
                self.assertIsNone(deck.error)
                self.assertEqual([(t[0], t[3]) for t in deck.transforms], [("FIXED_END", "R"), ("LOAD_FACE", "R")])
                self.assertEqual(lines(deck.text).count("*TRANSFORM,NSET=FIXED_END,TYPE=R"), 1)


class BoundaryTests(unittest.TestCase):
    """C2 (E3): the *BOUNDARY lines of local tags keep their form and their dof numbers."""

    def test_c2_support_in_local_axes_is_the_golden_force_deck_plus_the_card(self):
        for type_name in (TET, HEX):
            with self.subTest(type=type_name):
                deck = build_deck(type_name, constraints=[local("FIXED_END", [1, 2, 3], "FRAME")],
                                  loads=[FORCE], local_axes=axes(FRAME=RECT))
                self.assertIn("*BOUNDARY\nFIXED_END,1,3\n", deck.text)
                self.assertEqual(without_cards(deck.text), golden("force", type_name))
                self.assertNotEqual(deck.text, golden("force", type_name))

    def test_c2_driven_local_dof_is_the_golden_driven_deck_plus_two_cards(self):
        constraints = [local("FIXED_END", [1, 2, 3], "FRAME"), local("LOAD_FACE", [1], "FRAME", value=0.1)]
        for type_name in (TET, HEX):
            with self.subTest(type=type_name):
                deck = build_deck(type_name, constraints=constraints, local_axes=axes(FRAME=RECT))
                self.assertIsNone(deck.error)
                self.assertIn("LOAD_FACE,1,,1.0000000e-01", lines(deck.text))
                self.assertEqual(without_cards(deck.text), golden("driven", type_name))
                self.assertEqual(len(deck.transforms), 2)

    def test_c2_single_local_dofs_keep_their_numbers(self):
        constraints = [local("FIXED_END", [1], "BORE"), local("FIXED_END", [3], "BORE")]
        deck = build_deck(HEX, constraints=constraints, loads=[FORCE], local_axes=axes(BORE=BORE))
        self.assertIsNone(deck.error)
        found = lines(deck.text)
        self.assertIn("FIXED_END,1", found)
        self.assertIn("FIXED_END,3", found)

    def test_c2_a_global_three_dof_hold_beside_a_local_tag_is_frame_free(self):
        constraints = [FIXED, local("LOWER", [2], "FRAME")]
        deck = build_deck(TET, constraints=constraints, loads=[FORCE], local_axes=axes(FRAME=RECT),
                          extra_sets=EXTRA)
        self.assertIsNone(deck.error)
        self.assertEqual([t[0] for t in deck.transforms], ["LOWER"])


class MustFailTests(unittest.TestCase):
    """C3 (E4): node rules before the first keyword, in the rule's words; each twin builds."""

    def refused(self, words, twin, **kwargs):
        for type_name in (TET, HEX):
            with self.subTest(type=type_name):
                deck = build_deck(type_name, extra_sets=EXTRA, **kwargs)
                self.assertIsInstance(deck.error, PipelineError)
                self.assertEqual(str(deck.error), words)
                nothing_written(self, deck)
                self.assertEqual(deck.transforms, [])
                fixed = build_deck(type_name, extra_sets=EXTRA, **{**kwargs, **twin})
                self.assertIsNone(fixed.error, fixed.error)

    def test_c3_a_node_in_two_systems(self):
        self.refused(
            "Tag 'FIXED_END' (local axes 'FRAME') and tag 'LOWER' (local axes 'SHAFT') share 3 node(s) (for "
            "example node 1). A node takes one system of local axes: CalculiX applies only the last "
            "*TRANSFORM given for a node, so the dofs of the other system would be read in the wrong axes. "
            "Give these tags one system, or keep their nodes apart. Nothing was written.",
            {"constraints": [local("FIXED_END", [1, 2, 3], "FRAME"), local("LOWER", [1], "FRAME")]},
            constraints=[local("FIXED_END", [1, 2, 3], "FRAME"), local("LOWER", [1], "SHAFT")],
            loads=[FORCE], local_axes=axes(FRAME=RECT, SHAFT=SHAFT))

    def test_c3_a_node_on_the_cylinder_axis(self):
        # AXIS_X: L = max(1, 0, extent 0) = 1, b = (1, 0, 0); at node 1 (the origin) tau = 1e-4 x 1
        self.refused(
            "Tag 'FIXED_END' (cylindrical local axes 'AXIS_X'): 1 node(s) lie closer to the axis than the "
            "tolerance (for example node 1, 0 mm from the axis where the tolerance is 0.0001 mm: 1e-4 x the "
            "largest coordinate size, at least 1 mm). The radial direction is not defined at the axis. Leave "
            "the axis out of this tag. Nothing was written.",
            {"local_axes": axes(AXIS_X=dict(AXIS_X, axis_point=[0, -1, -1]))},
            constraints=[local("FIXED_END", [1, 2, 3], "AXIS_X")], loads=[FORCE], local_axes=axes(AXIS_X=AXIS_X))

    def test_c3_a_global_entry_of_fewer_than_three_dofs(self):
        self.refused(
            "Tag 'FIXED_END' is in local axes 'FRAME' and tag 'LOWER' holds dof [3] in GLOBAL axes; they share "
            "3 node(s) (for example node 1). On a node in local axes the solver reads every dof in those "
            "axes, so the global dof would act along a local axis. Nothing is converted: put tag 'LOWER' in "
            "local axes 'FRAME' too, or hold all three of its dofs without a value. Nothing was written.",
            {"constraints": [local("FIXED_END", [1, 2, 3], "FRAME"), {"target": "LOWER", "dof": [1, 2, 3]}]},
            constraints=[local("FIXED_END", [1, 2, 3], "FRAME"), {"target": "LOWER", "dof": [3]}],
            loads=[FORCE], local_axes=axes(FRAME=RECT))

    def test_c3_a_node_of_a_force_coupling_face(self):
        self.refused(
            "Tag 'BOTTOM' (local axes 'FRAME') shares 3 node(s) with tag 'LOAD_FACE', the face of a force (for "
            "example node 2). The solver applies a force through a distributing coupling of its face, and "
            "CalculiX does not allow local axes on the nodes of such a coupling. Put the force on another "
            "face, or hold tag 'BOTTOM' in global axes. Nothing was written.",
            {"constraints": [FIXED, {"target": "BOTTOM", "dof": [2]}]},
            constraints=[FIXED, local("BOTTOM", [2], "FRAME")], loads=[FORCE], local_axes=axes(FRAME=RECT))

    def test_c3_a_pressure_face_is_no_coupling_face(self):
        deck = build_deck(HEX, constraints=[FIXED, local("BOTTOM", [2], "FRAME")], loads=[PRESSURE],
                          local_axes=axes(FRAME=RECT), extra_sets=EXTRA)
        self.assertIsNone(deck.error)

    def test_c3_every_conflict_in_one_refusal(self):
        deck = build_deck(HEX, constraints=[local("FIXED_END", [1, 2, 3], "FRAME"), local("LOWER", [1], "SHAFT"),
                                            {"target": "BOTTOM", "dof": [3]}],
                          loads=[FORCE], local_axes=axes(FRAME=RECT, SHAFT=SHAFT), extra_sets=EXTRA)
        message = str(deck.error)
        order = [message.index(words) for words in ("share 3 node(s)", "holds dof [3] in GLOBAL axes")]
        self.assertEqual(order, sorted(order))
        self.assertTrue(message.endswith(" Nothing was written."))
        nothing_written(self, deck)

    def test_c3_a_local_tag_without_a_node_set_is_refused(self):
        deck = build_deck(HEX, constraints=[FIXED, local("NOWHERE", [1], "FRAME")], loads=[FORCE],
                          local_axes=axes(FRAME=RECT))
        self.assertIn("names the tag 'NOWHERE', which has no node set", str(deck.error))
        nothing_written(self, deck)

    def test_c3_a_local_tag_with_no_node_is_refused(self):
        deck = build_deck(HEX, constraints=[FIXED, local("EMPTY", [1], "FRAME")], loads=[FORCE],
                          local_axes=axes(FRAME=RECT), extra_sets={"EMPTY": lambda x, y, z: False})
        self.assertEqual(str(deck.error), pygccx_builder.LOCAL_AXES_EMPTY_TAG_TEXT.format(tag="EMPTY", system="FRAME"))
        nothing_written(self, deck)


class UnusedBlockTests(unittest.TestCase):
    """C4 (E1, E7): a block that no entry names writes no card: the deck is the golden one."""

    def test_c4_an_unused_block_writes_the_golden_deck(self):
        for type_name in (TET, HEX):
            with self.subTest(type=type_name):
                deck = build_deck(type_name, loads=[FORCE], local_axes=axes(FRAME=RECT, BORE=BORE))
                self.assertIsNone(deck.error)
                self.assertEqual(deck.text, golden("force", type_name))
                self.assertEqual(deck.transforms, [])
                self.assertEqual({name: record["tags"] for name, record in deck.metadata["local_axes"].items()},
                                 {"FRAME": [], "BORE": []})

    def test_c4_no_record_without_local_axes(self):
        deck = build_deck(HEX, loads=[FORCE])
        self.assertNotIn("local_axes", deck.metadata)
        self.assertEqual(deck.transforms, [])
        self.assertNotIn("system", deck.metadata["constraints"][0])


class MetadataTests(unittest.TestCase):
    """C5 (E6): the record of each system, with the a and b written on its cards."""

    def test_c5_every_key_with_the_written_points(self):
        constraints = [local("FIXED_END", [1, 2, 3], "FRAME"), local("LOAD_FACE", [1], "FRAME", value=0.1)]
        for type_name in (TET, HEX):
            with self.subTest(type=type_name):
                deck = build_deck(type_name, constraints=constraints, local_axes=axes(FRAME=RECT, bore=BORE))
                record = deck.metadata["local_axes"]
                self.assertEqual(list(record), ["FRAME", "BORE"])
                frame = record["FRAME"]
                self.assertEqual(set(frame), E6_KEYS)
                self.assertEqual(frame["type"], "R")
                self.assertTrue(close(frame["a"], HAND["FRAME"][1]))
                self.assertTrue(close(frame["b"], HAND["FRAME"][2]))
                for _, a, b, _ in deck.transforms:
                    self.assertEqual((frame["a"], frame["b"]), (list(a), list(b)))
                self.assertEqual(frame["tags"], ["FIXED_END", "LOAD_FACE"])
                self.assertEqual(frame["node_counts"], {"FIXED_END": FIXED_END_NODES[type_name],
                                                        "LOAD_FACE": FIXED_END_NODES[type_name]})
                bore = record["BORE"]
                self.assertEqual((bore["type"], bore["tags"], bore["node_counts"]), ("C", [], {}))
                self.assertTrue(close(bore["a"], HAND["BORE"][1]))
                self.assertEqual([c["system"] for c in deck.metadata["constraints"]], ["FRAME", "FRAME"])
                self.assertEqual(deck.metadata["constraints"][1]["value"], 0.1)
                json.dumps(deck.metadata)

    def test_c5_the_cylindrical_record(self):
        deck = build_deck(TET, constraints=[local("FIXED_END", [1], "SHAFT")], loads=[FORCE],
                          local_axes=axes(SHAFT=SHAFT))
        shaft = deck.metadata["local_axes"]["SHAFT"]
        self.assertEqual((shaft["type"], shaft["tags"], shaft["node_counts"]), ("C", ["FIXED_END"], {"FIXED_END": 9}))
        self.assertTrue(close(shaft["a"], HAND["SHAFT"][1]))
        self.assertTrue(close(shaft["b"], HAND["SHAFT"][2]))


class PointsTests(unittest.TestCase):
    """E2 at the one source (local_axes_options.LocalSystem.calculix_points with the extent)."""

    def test_points_and_extent(self):
        shaft = axes(SHAFT=SHAFT).get("SHAFT")
        self.assertAlmostEqual(shaft.axial_extent([(0, 0, 0), (0, 1.5, 1), (0, 0.75, 0.5)]), 1.7, delta=TOL)
        self.assertEqual(shaft.axial_extent([]), 0.0)
        letter, a, b = shaft.calculix_points(extent=1.7)
        self.assertEqual((letter, a), ("C", (0.3, -0.5, 0.2)))
        self.assertTrue(close(b, (0.3, 0.52, 1.56)))
        self.assertTrue(close(shaft.calculix_points()[2], (0.3, 0.1, 1.0)))          # floor 1 mm
        self.assertTrue(close(axes(BORE=BORE).get("BORE").calculix_points(extent=1.245)[2], HAND["BORE"][2]))

    def test_refusals(self):
        shaft = axes(SHAFT=SHAFT).get("SHAFT")
        for extent in (-1.0, math.nan, math.inf, "2"):
            with self.subTest(extent=extent):
                with self.assertRaises(PipelineError):
                    shaft.calculix_points(extent=extent)
        with self.assertRaises(PipelineError):
            axes(FRAME=RECT).get("FRAME").axial_extent([(0, 0, 0)])


class GuardTests(unittest.TestCase):
    """C6 (E5 with Amendment A1, A2): the builder's own guard of a run with local axes."""

    NO_BLOCK = ("constraints[0] (tag 'FIXED_END') names the system 'FRAME', but the run has no LOCAL_AXES "
                "block that defines it.")
    FORCE_WORDS = ("loads[0] (tag 'LOAD_FACE'): a force may not name a system of local axes in this version. Its "
                   "\"vector\" (and \"offset\") are read in global axes by every check and report, and the "
                   "solver applies a force through a distributing coupling of its face, where CalculiX does not "
                   "allow local axes. Remove \"system\" and give the vector in global axes.")
    PRESSURE_WORDS = ("loads[0] (tag 'LOAD_FACE'): a pressure may not name a system of local axes: it acts normal "
                      "to its face in every frame, so a system adds nothing. Remove \"system\".")
    MODAL_WORDS = ("A modal run with local axes is refused: local axes are checked for a linear static run only "
                   "(no modal run with local supports has been validated).")
    BUCKLING_WORDS = ("A buckling run with local axes is refused: local axes are checked for a linear static run "
                      "only (no buckling run with local supports has been validated).")
    END = " Nothing was written."
    MODAL = {"type": "modal", "modes": 5}
    BUCKLING = {"type": "buckling", "modes": 3}

    def cases(self):
        """(name, build_deck keyword arguments, the exact refusal)."""
        frame = axes(FRAME=RECT)
        local_fixed = local("FIXED_END", [1, 2, 3], "FRAME")
        spin = parse_centrifugal({"speed": 3000, "unit": "rpm", "axis_point": [0, 0, 0], "axis_direction": [0, 0, 1]})
        texts = lo.RUN_TEXTS
        return (
            ("static, system without a block", {"constraints": [local_fixed], "loads": [FORCE]},
             self.NO_BLOCK + self.END),
            ("force with a system", {"loads": [dict(FORCE, system="FRAME")], "local_axes": frame},
             self.FORCE_WORDS + self.END),
            ("force with a system, no block", {"loads": [dict(FORCE, system="FRAME")]}, self.FORCE_WORDS + self.END),
            ("pressure with a system", {"loads": [dict(PRESSURE, system="FRAME")], "local_axes": frame},
             self.PRESSURE_WORDS + self.END),
            ("unknown system", {"constraints": [local("FIXED_END", [1], "OTHER")], "loads": [FORCE],
                                "local_axes": axes(FRAME=RECT, BORE=BORE)},
             "constraints[0] (tag 'FIXED_END') names the system 'OTHER', which LOCAL_AXES does not define "
             "(defined: BORE, FRAME)." + self.END),
            ("system not a name", {"constraints": [local("FIXED_END", [1], 7)], "loads": [FORCE], "local_axes": frame},
             "constraints[0] (tag 'FIXED_END'): \"system\" must be the name of a system of LOCAL_AXES (a text), got "
             "7; an entry in global axes has no \"system\"." + self.END),
            ("modal, no block", {"analysis": parse_analysis(self.MODAL), "constraints": [local_fixed]},
             self.NO_BLOCK + " " + self.MODAL_WORDS + self.END),
            ("buckling, no block", {"analysis": parse_analysis(self.BUCKLING), "constraints": [local_fixed],
                                    "loads": [PUSH]},
             self.NO_BLOCK + " " + self.BUCKLING_WORDS + self.END),
            ("modal", {"analysis": parse_analysis(self.MODAL), "constraints": [local_fixed], "local_axes": frame},
             self.MODAL_WORDS + self.END),
            ("modal, block only", {"analysis": parse_analysis(self.MODAL), "local_axes": frame},
             self.MODAL_WORDS + self.END),
            ("buckling", {"analysis": parse_analysis(self.BUCKLING), "constraints": [local_fixed], "loads": [PUSH],
                          "local_axes": frame},
             self.BUCKLING_WORDS + self.END),
            ("nlgeom", {"analysis": AnalysisOptions(nlgeom=True), "constraints": [local_fixed], "loads": [FORCE],
                        "local_axes": frame},
             texts["with_nlgeom"] + self.END),
            ("plasticity", {"analysis": AnalysisOptions(plasticity=True), "material": PLASTIC,
                            "constraints": [local_fixed], "loads": [FORCE], "local_axes": frame},
             texts["with_plasticity"] + self.END),
            ("centrifugal", {"constraints": [local_fixed], "centrifugal": spin, "local_axes": frame},
             texts["with_centrifugal"] + self.END),
        )

    def test_c6_each_refusal_on_tet_and_hex(self):
        for name, kwargs, words in self.cases():
            for type_name in (TET, HEX):
                with self.subTest(case=name, type=type_name):
                    deck = build_deck(type_name, **kwargs)
                    self.assertIsInstance(deck.error, PipelineError)
                    self.assertEqual(str(deck.error), words)
                    nothing_written(self, deck)

    def test_c6_the_guard_fires_with_the_rules_patched_out(self):
        with mock.patch.object(pygccx_builder, "analysis_problems", return_value=[]), \
                mock.patch.object(pygccx_builder, "modal_problems", return_value=[]), \
                mock.patch.object(pygccx_builder, "buckling_problems", return_value=[]), \
                mock.patch.object(pygccx_builder, "refuse_unsupported", return_value=None), \
                mock.patch.object(lo, "local_axes_problems", return_value=[]), \
                mock.patch.object(lo, "_entry_problems", return_value=[]), \
                mock.patch.object(lo, "_tag_problems", return_value=[]), \
                mock.patch.object(lo, "_run_problems", return_value=[]):
            for name, kwargs, words in self.cases():
                for type_name in (TET, HEX):
                    with self.subTest(case=name, type=type_name):
                        deck = build_deck(type_name, **kwargs)
                        self.assertEqual(str(deck.error), words)
                        nothing_written(self, deck)

    def test_c6_the_guard_fires_before_the_first_keyword(self):
        """On a stand-in model whose mesh is no mesh and whose keywords may not be added (run.py's modal
        and buckling calls pass no local_axes)."""
        for name, kwargs, words in self.cases():
            if "centrifugal" in kwargs or "material" in kwargs:
                continue
            with self.subTest(case=name):
                with self.assertRaises(PipelineError) as ctx:
                    pygccx_builder.build_model(StubModel(), MATERIAL, kwargs.get("constraints", [FIXED]),
                                               list(kwargs.get("loads", [])), face_centroids={},
                                               analysis=kwargs.get("analysis"), local_axes=kwargs.get("local_axes"))
                self.assertEqual(str(ctx.exception), words)

    def test_c6_a_raw_block_is_refused(self):
        with self.assertRaises(PipelineError) as ctx:
            pygccx_builder.build_model(StubModel(), MATERIAL, [FIXED], [FORCE], face_centroids={},
                                       local_axes={"FRAME": RECT})
        self.assertEqual(str(ctx.exception), pygccx_builder.LOCAL_AXES_NOT_PARSED_TEXT.format(kind="dict"))

    def test_c6_the_twins_without_local_axes_build(self):
        """The refusals are the local axes': the same runs in global axes build (modal and buckling too)."""
        for kwargs in ({"analysis": parse_analysis(self.MODAL)},
                       {"analysis": parse_analysis(self.BUCKLING), "loads": [PUSH]},
                       {"analysis": AnalysisOptions(nlgeom=True), "loads": [FORCE]},
                       {"loads": [FORCE], "gravity": parse_gravity({"direction": [0, -1, 0]})}):
            deck = build_deck(HEX, **kwargs)
            self.assertIsNone(deck.error, kwargs)

    def test_c6_gravity_stays_allowed_with_local_axes(self):
        deck = build_deck(HEX, constraints=[local("FIXED_END", [1, 2, 3], "FRAME")], loads=[FORCE],
                          gravity=parse_gravity({"direction": [0, -1, 0]}), local_axes=axes(FRAME=RECT))
        self.assertIsNone(deck.error)
        self.assertIn("BODY,GRAV,", deck.text)
        self.assertEqual(len(deck.transforms), 1)


if __name__ == "__main__":
    unittest.main()
