"""
G7.2.2.e: the balance and the driven-value check of supports held in local axes
(postprocessing/equilibrium.py, module docstring SUPPORTS HELD IN LOCAL AXES), and every reader of
a held-DOF mask or of a constraint entry's "dof" in postprocessing/ and tools/, converted or refusing
a run with local axes in one line.

NO SOLVER, NO MESHER: every input is a made-up parsed result (node ids, coordinates, RF and U in
GLOBAL axes, as frd_parser gives them) and a made-up metadata["local_axes"] in the form
solving/pygccx_builder.py writes ({SYSTEM: {"type", "a", "b", "tags", "node_counts"}}).

Hand values are written here from the geometry, never read from the code under test:

  The ring (PLAN.md C1 with Amendment A3): 8 nodes on a circle of radius R = 10 mm at z = H = 5 mm,
  at 0, 45, ..., 315 degrees, about the z axis (cylindrical system BORE, a = origin, b = (0, 0, 20)).
  At angle t: e_r = (cos t, sin t, 0), e_t = (-sin t, cos t, 0) (CalculiX: y' = z' x x'). Every node
  has RF = -10 e_r + 3 e_t (the 3 N tangential part an internal force, not a reaction); held in r.
  * full ring: sum of -10 e_r = 0;
  * the 3 nodes at 0, 45, 90 degrees (tag ARC): -10 (1 + cos 45, sin 45 + 1, 0)
    = (-17.0710678118655, -17.0710678118655, 0) N. The global mask (x) would give (-22.19, 0, 0),
    all of RF (-22.19, -11.95, 0);
  * their moment about the origin: r x (-10 e_r) = (R e_r + H e_z) x (-10 e_r) = -10 H e_t, summed:
    (10 H (1 + sin 45), -10 H (1 + cos 45), 0) = (85.3553390593274, -85.3553390593274, 0) N*mm;
  * the gravity share (g = (0, -1, 0) N on each ARC node): (g . e_r) e_r summed =
    0 + (-0.5, -0.5, 0) + (0, -1, 0) = (-0.5, -1.5, 0) N.
  Reaction scale of an entry in local axes (ROUND2.md, R2-1 and R2-2, replacing Amendment A2's sum
  of magnitudes): the norm of its summed held LOCAL components. The ring held radially as ONE
  driven entry: local r sums to 8 x (-10) = -80 N, scale 80 N (its vector sum in global axes is 0);
  its row prints "local sums: r = -80 N".
  R2-1 (CRITIC_WORK C-1, the Critic's numbers): system F of type R with a = (1, 0, 0), b = (0, 1, 0),
  so its frame IS the global axes; CLAMP (2 nodes) held in dofs 1-3 of F with RF (100, -0.5, 0) and
  (-100, -0.5, 0) N; TIP driven in global y with RF (0, 1.02, 0) N. Local sums of CLAMP
  (0, -1, 0), scale 1 N; TIP 1.02 N; reaction scale max = 1.02 N, tolerance 0.5 % = 0.0051 N; net
  force (0, 0.02, 0) N, residual 0.02 N > 0.0051 N: "*** DOES NOT BALANCE ***", as the global twin
  (no "system"). The sum of magnitudes (200.0025 N, tolerance 1.0 N) called it BALANCED.
  Amendment A1: the node at 90 degrees, (0, 10, 5), with RF (3, -10, 7): local r = -10, t = -3,
  z = 7; held in r by BORE_FACE and in z by END_FACE (one system): P = e_r e_r^T + e_z e_z^T =
  diag(0, 1, 1) in global axes, held force (0, -10, 7), counted once.

DELIBERATE FAILURES (must fail): the same reactions read with a GLOBAL entry do not give the hand
vector and do not balance; the same U judged in global axes misses the driven value (C2).

Run with:
    python -m unittest tests.test_local_balance_g722e -v
"""

import ast
import io
import json
import math
import tempfile
import tokenize
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from core import run_layout
from core.logging_setup import PipelineError
from postprocessing import displacement_validation, plastic_ld_validation, validation
from postprocessing import equilibrium as eq
from solving import local_axes_options
from tools import convergence, reaction_probe
from viewing import report_writer

ROOT = Path(__file__).resolve().parent.parent

R = 10.0                      # radius of the ring, mm
H = 5.0                       # height of the ring, mm (Amendment A3: not 0)
ANGLES = [45.0 * k for k in range(8)]
IDS = [101 + k for k in range(8)]
ARC = IDS[:3]                 # the nodes at 0, 45 and 90 degrees
SQRT_HALF = math.sqrt(0.5)
ARC_HAND = np.array([-10.0 * (1.0 + SQRT_HALF), -10.0 * (SQRT_HALF + 1.0), 0.0])
ARC_LITERAL = np.array([-17.0710678118655, -17.0710678118655, 0.0])
ARC_MOMENT_HAND = np.array([10.0 * H * (1.0 + SQRT_HALF), -10.0 * H * (1.0 + SQRT_HALF), 0.0])
E_Z = np.array([0.0, 0.0, 1.0])


def e_r(degrees):
    t = math.radians(degrees)
    return np.array([math.cos(t), math.sin(t), 0.0])


def e_t(degrees):
    t = math.radians(degrees)
    return np.array([-math.sin(t), math.cos(t), 0.0])


def ring(radial=-10.0, tangential=3.0):
    """The parsed result of the ring: RF = radial e_r + tangential e_t at every node."""
    coordinates = np.array([R * e_r(a) + H * E_Z for a in ANGLES])
    forces = np.array([radial * e_r(a) + tangential * e_t(a) for a in ANGLES])
    return {"node_ids": np.array(IDS), "coordinates": coordinates, "nodal_force": forces}


def bore(*tags, extra=None):
    """metadata["local_axes"] with the cylindrical system BORE about the z axis holding `tags`."""
    record = {"BORE": {"type": "C", "a": [0.0, 0.0, 0.0], "b": [0.0, 0.0, 20.0], "tags": list(tags),
                       "node_counts": {tag: 0 for tag in tags}}}
    record.update(extra or {})
    return record


SETS = {"RING": IDS, "ARC": ARC}
ARC_LOCAL = [{"target": "ARC", "dof": [1], "system": "BORE"}]
ARC_GLOBAL = [{"target": "ARC", "dof": [1]}]


def one_line(test, error):
    test.assertNotIn("\n", str(error))
    test.assertTrue(str(error).strip())


# ------------------------------------------------------------------------------------------ C1
class RingReactionTests(unittest.TestCase):
    """C1 (done_test 1): the held components in each node's own frame, back to global."""

    def test_the_full_ring_sums_to_zero(self):
        held = eq.constrained_reaction(ring(), SETS, [{"target": "RING", "dof": [1], "system": "BORE"}],
                                       local_axes=bore("RING"))
        np.testing.assert_allclose(held.reaction, [0.0, 0.0, 0.0], atol=1e-12)

    def test_three_nodes_sum_to_the_radial_parts_only(self):
        held = eq.constrained_reaction(ring(), SETS, ARC_LOCAL, local_axes=bore("ARC"))
        np.testing.assert_allclose(held.reaction, ARC_HAND, rtol=0, atol=1e-12)
        np.testing.assert_allclose(held.reaction, ARC_LITERAL, rtol=0, atol=1e-12)
        self.assertEqual([(name, count) for name, _, count in held.per_constraint], [("ARC", 3)])
        np.testing.assert_allclose(held.per_constraint[0][1], ARC_HAND, atol=1e-12)

    def test_the_held_part_is_given_per_node_in_global_axes(self):
        held = eq.constrained_reaction(ring(), SETS, ARC_LOCAL, local_axes=bore("ARC"))
        self.assertIsNone(held.mask)
        self.assertTrue(held.local_axes)
        for k, angle in enumerate(ANGLES):
            expected = -10.0 * e_r(angle) if IDS[k] in ARC else np.zeros(3)
            np.testing.assert_allclose(held.held_force[k], expected, atol=1e-12)

    def test_global_reading_gives_other_numbers_must_fail(self):
        held = eq.constrained_reaction(ring(), SETS, ARC_GLOBAL)
        x_only = sum(-10.0 * math.cos(math.radians(a)) - 3.0 * math.sin(math.radians(a)) for a in ANGLES[:3])
        np.testing.assert_allclose(held.reaction, [x_only, 0.0, 0.0], atol=1e-12)
        self.assertGreater(np.linalg.norm(held.reaction - ARC_HAND), 1.0)
        self.assertIsNotNone(held.mask)

    def test_a_rectangular_system_keeps_the_part_along_x_prime(self):
        # x' = (0.6, 0.8, 0), y' = (-0.8, 0.6, 0): RF (3, 4, 5) held in x' only -> (f . x') x' = 5 x'
        parsed = {"node_ids": np.array([1]), "coordinates": np.zeros((1, 3)),
                  "nodal_force": np.array([[3.0, 4.0, 5.0]])}
        meta = {"FRAME": {"type": "R", "a": [0.6, 0.8, 0.0], "b": [-0.8, 0.6, 0.0], "tags": ["F"]}}
        held = eq.constrained_reaction(parsed, {"F": [1]}, [{"target": "F", "dof": [1], "system": "FRAME"}],
                                       local_axes=meta)
        np.testing.assert_allclose(held.reaction, [3.0, 4.0, 0.0], atol=1e-12)

    def test_a_run_whose_entries_name_no_system_is_unchanged(self):
        from tests import equilibrium_cases as ec

        for name, args in ec.golden_cases().items():
            with self.subTest(case=name):
                self.assertEqual(eq.check_equilibrium(*args, local_axes=bore("X")),
                                 eq.check_equilibrium(*args))
        held = eq.constrained_reaction(ring(), SETS, ARC_GLOBAL)
        self.assertFalse(held.local_axes)
        np.testing.assert_array_equal(held.held_force, ring()["nodal_force"] * held.mask)


# ------------------------------------------------------------------------------------------ A1
class SharedNodeTests(unittest.TestCase):
    """Amendment A1: a node held by two entries counts once; one projector per node."""

    def parsed(self):
        parsed = ring()
        parsed["nodal_force"][2] = [3.0, -10.0, 7.0]          # the node at 90 degrees, (0, 10, 5)
        return parsed

    def held(self, constraints, meta):
        return eq.constrained_reaction(self.parsed(), {"BORE_FACE": [103], "END_FACE": [103], "ALL": [103]},
                                       constraints, local_axes=meta)

    def test_radial_and_axial_entries_of_one_system_give_diag_1_0_1_once(self):
        held = self.held([{"target": "BORE_FACE", "dof": [1], "system": "BORE"},
                          {"target": "END_FACE", "dof": [3], "system": "BORE"}], bore("BORE_FACE", "END_FACE"))
        np.testing.assert_allclose(held.reaction, [0.0, -10.0, 7.0], atol=1e-12)
        rows = list(held.projector_rows)
        self.assertEqual(rows, [2])
        np.testing.assert_allclose(held.projectors[0], [[0, 0, 0], [0, 1, 0], [0, 0, 1]], atol=1e-12)
        np.testing.assert_allclose(held.per_constraint[0][1], [0.0, -10.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(held.per_constraint[1][1], [0.0, 0.0, 7.0], atol=1e-12)

    def test_an_overlapping_dof_is_counted_once(self):
        # BORE_FACE r, t and END_FACE t, z: the union is every dof, P = I, the total is RF once
        held = self.held([{"target": "BORE_FACE", "dof": [1, 2], "system": "BORE"},
                          {"target": "END_FACE", "dof": [2, 3], "system": "BORE"}], bore("BORE_FACE", "END_FACE"))
        np.testing.assert_allclose(held.reaction, [3.0, -10.0, 7.0], atol=1e-12)
        np.testing.assert_allclose(held.per_constraint[0][1], [3.0, -10.0, 0.0], atol=1e-12)   # -10 e_r - 3 e_t
        np.testing.assert_allclose(held.per_constraint[1][1], [3.0, 0.0, 7.0], atol=1e-12)     # -3 e_t + 7 e_z

    def test_a_node_also_held_in_three_global_dofs_has_p_identity(self):
        held = self.held([{"target": "BORE_FACE", "dof": [1], "system": "BORE"},
                          {"target": "ALL", "dof": [1, 2, 3]}], bore("BORE_FACE"))
        np.testing.assert_allclose(held.reaction, [3.0, -10.0, 7.0], atol=1e-12)
        np.testing.assert_allclose(held.projectors[0], np.eye(3), atol=1e-12)

    def test_two_systems_on_one_node_are_refused_in_one_line(self):
        meta = bore("BORE_FACE", extra={"FRAME": {"type": "R", "a": [1.0, 0.0, 0.0], "b": [0.0, 1.0, 0.0],
                                                  "tags": ["END_FACE"]}})
        with self.assertRaises(eq.LocalAxesRefused) as caught:
            self.held([{"target": "BORE_FACE", "dof": [1], "system": "BORE"},
                       {"target": "END_FACE", "dof": [3], "system": "FRAME"}], meta)
        one_line(self, caught.exception)
        self.assertIn("one system", str(caught.exception))

    def test_a_global_entry_of_fewer_dofs_on_a_local_node_is_refused(self):
        with self.assertRaises(eq.LocalAxesRefused) as caught:
            self.held([{"target": "BORE_FACE", "dof": [1], "system": "BORE"},
                       {"target": "ALL", "dof": [1]}], bore("BORE_FACE"))
        one_line(self, caught.exception)
        self.assertIn("GLOBAL axes", str(caught.exception))


# ------------------------------------------------------------------------------------------ A2
def tube():
    """The ring (bore, z = 5) and two end rings of 4 nodes at z = 0 and z = 10 (radius 10, at 0, 90,
    180, 270 degrees): RF +5 e_z + 2 e_r at z = 0 and -5 e_z + 2 e_r at z = 10."""
    parsed = ring()
    ends = [(201 + k, a, z) for k, (a, z) in enumerate([(a, 0.0) for a in (0, 90, 180, 270)]
                                                         + [(a, 10.0) for a in (0, 90, 180, 270)])]
    ids = list(parsed["node_ids"]) + [n for n, _, _ in ends]
    coords = np.vstack([parsed["coordinates"]] + [R * e_r(a) + z * E_Z for _, a, z in ends])
    forces = np.vstack([parsed["nodal_force"]] + [(5.0 if z == 0.0 else -5.0) * E_Z + 2.0 * e_r(a)
                                                  for _, a, z in ends])
    sets = {"BORE_FACE": IDS, "ENDS": [n for n, _, _ in ends]}
    return {"node_ids": np.array(ids), "coordinates": coords, "nodal_force": forces}, sets


DRIVEN_TUBE = [{"target": "BORE_FACE", "dof": [1], "value": 0.05, "system": "BORE"},
               {"target": "ENDS", "dof": [3], "system": "BORE"}]


class ReactionScaleTests(unittest.TestCase):
    """ROUND2.md (R2-1, R2-2; replaces Amendment A2): the scale of a local entry is the norm of its
    summed held LOCAL components: 80 N for the ring, the global rule for a frame equal to the
    global axes."""

    def test_the_driven_ring_has_scale_80_and_balances(self):
        constraints = [{"target": "RING", "dof": [1], "value": 0.05, "system": "BORE"}]
        held = eq.constrained_reaction(ring(), SETS, constraints, local_axes=bore("RING"))
        self.assertAlmostEqual(eq._reaction_scale(held), 80.0, delta=1e-12)
        self.assertLess(np.linalg.norm(held.per_constraint[0][1]), 1e-12)     # its vector sum cancels
        text = eq.check_equilibrium(ring(), SETS, constraints, [], {}, local_axes=bore("RING"))
        self.assertNotIn("DOES NOT BALANCE", text)
        self.assertIn("BALANCED - residual is", text)
        self.assertRegex(text, r"Reaction scale\s+80 N")
        self.assertIn("prescribed 0.05 mm in r in local axes BORE", text)

    def test_a_tube_with_both_ends_in_one_tag_balances_on_exact_reactions(self):
        parsed, sets = tube()
        held = eq.constrained_reaction(parsed, sets, DRIVEN_TUBE, local_axes=bore("BORE_FACE", "ENDS"))
        # BORE_FACE: local r sums to -80 N; ENDS (held in z): +5 N at 4 nodes and -5 N at 4 nodes
        # sum to 0 in z, as a global entry in z would (round 2; the sum of magnitudes gave 40 N)
        np.testing.assert_allclose(held.per_constraint_scale, [80.0, 0.0], atol=1e-12)
        self.assertLess(np.linalg.norm(held.per_constraint[1][1]), 1e-12)
        text = eq.check_equilibrium(parsed, sets, DRIVEN_TUBE, [], {}, local_axes=bore("BORE_FACE", "ENDS"))
        self.assertNotIn("DOES NOT BALANCE", text)
        self.assertIn("in local axes BORE", text)

    def test_a_real_imbalance_is_still_seen(self):
        parsed, sets = tube()
        parsed["nodal_force"][-1] = -4.0 * E_Z + 2.0 * e_r(270)               # 1 N left over in z
        text = eq.check_equilibrium(parsed, sets, DRIVEN_TUBE, [], {}, local_axes=bore("BORE_FACE", "ENDS"))
        self.assertIn("*** DOES NOT BALANCE ***", text)
        self.assertIn("of the reaction scale, above", text)


# ------------------------------------------------------------------------------------------ R2-1
def clamp_case():
    """ROUND2.md R2-1 (CRITIC_WORK C-1): two CLAMP nodes and one TIP node; RF in global axes."""
    parsed = {"node_ids": np.array([1, 2, 3]),
              "coordinates": np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [100.0, 0.0, 0.0]]),
              "nodal_force": np.array([[100.0, -0.5, 0.0], [-100.0, -0.5, 0.0], [0.0, 1.02, 0.0]])}
    sets = {"CLAMP": [1, 2], "TIP": [3]}
    return parsed, sets


IDENTITY_FRAME = {"F": {"type": "R", "a": [1.0, 0.0, 0.0], "b": [0.0, 1.0, 0.0], "tags": ["CLAMP"]}}
CLAMP_LOCAL = [{"target": "CLAMP", "dof": [1, 2, 3], "system": "F"},
               {"target": "TIP", "dof": [2], "value": 0.1}]
CLAMP_GLOBAL = [{"target": "CLAMP", "dof": [1, 2, 3]}, {"target": "TIP", "dof": [2], "value": 0.1}]


class IdentityFrameTests(unittest.TestCase):
    """R2-1: a frame equal to the global axes gives the verdict of the global twin (hand values in
    the module docstring: scale 1.02 N, tolerance 0.0051 N, residual 0.02 N)."""

    def test_the_clamp_in_an_identity_frame_does_not_balance_like_its_global_twin(self):
        parsed, sets = clamp_case()
        texts = {}
        for label, constraints, meta in (("local", CLAMP_LOCAL, IDENTITY_FRAME), ("global", CLAMP_GLOBAL, None)):
            facts: dict = {}
            texts[label] = eq.check_equilibrium(parsed, sets, constraints, [], {}, local_axes=meta)
            with self.subTest(run=label):
                self.assertIn("*** DOES NOT BALANCE ***", texts[label])
                self.assertNotIn("BALANCED - residual is", texts[label])
                self.assertRegex(texts[label], r"Reaction scale\s+1\.02 N")
                self.assertRegex(texts[label], r"Tolerance\s+0\.0051 N")
                eq._displacement_report(eq.constrained_reaction(parsed, sets, constraints, local_axes=meta),
                                        facts=facts)
                self.assertAlmostEqual(facts["reaction_scale"], 1.02, delta=1e-12)
                self.assertAlmostEqual(facts["force_residual"], 0.02, delta=1e-12)
                self.assertFalse(facts["force_balanced"])
        self.assertTrue(eq.equilibrium_failed(texts["local"]))
        self.assertEqual(eq.equilibrium_failed(texts["local"]), eq.equilibrium_failed(texts["global"]))
        held = eq.constrained_reaction(parsed, sets, CLAMP_LOCAL, local_axes=IDENTITY_FRAME)
        self.assertTrue(held.local_axes)
        np.testing.assert_allclose(held.per_constraint_scale, [1.0, 1.02], atol=1e-12)
        self.assertAlmostEqual(eq._reaction_scale(held), 1.02, delta=1e-12)
        np.testing.assert_allclose(held.reaction, [0.0, 0.02, 0.0], atol=1e-12)

    def test_a_frame_equal_to_the_global_axes_gives_the_global_scales(self):
        parsed, sets = clamp_case()
        local = eq.constrained_reaction(parsed, sets, CLAMP_LOCAL, local_axes=IDENTITY_FRAME)
        plain = eq.constrained_reaction(parsed, sets, CLAMP_GLOBAL)
        np.testing.assert_allclose(local.per_constraint_scale, plain.per_constraint_scale, atol=1e-12)
        np.testing.assert_allclose(local.reaction, plain.reaction, atol=1e-12)


class DrivenRowTests(unittest.TestCase):
    """ROUND2.md (CRITIC_WORK N-1): the row of a driven entry in local axes gives its local sums in
    its system's letters beside its sum in global axes; other rows are unchanged."""

    @staticmethod
    def row(text, words):
        lines = [line for line in text.splitlines() if words in line]
        return lines[0] if len(lines) == 1 else lines

    def test_the_driven_ring_row_gives_r_beside_its_global_sum(self):
        constraints = [{"target": "RING", "dof": [1], "value": 0.05, "system": "BORE"}]
        held = eq.constrained_reaction(ring(), SETS, constraints, local_axes=bore("RING"))
        dofs, sums = held.per_constraint_local[0]
        self.assertEqual(dofs, (0,))
        np.testing.assert_allclose(sums, [-80.0, 0.0, 0.0], atol=1e-12)
        text = eq.check_equilibrium(ring(), SETS, constraints, [], {}, local_axes=bore("RING"))
        line = self.row(text, "prescribed 0.05 mm in r in local axes BORE")
        self.assertIsInstance(line, str)
        self.assertTrue(line.endswith("N   over 8 nodes   local sums: r = -80 N"), line)
        self.assertIn("(an entry in local axes: the norm of the sums of its held local components)", text)

    def test_a_rectangular_driven_entry_in_two_dofs_uses_its_letters(self):
        # x' = (0.6, 0.8, 0), y' = (-0.8, 0.6, 0): RF (1, 7, 0) -> x' 0.6 + 5.6 = 6.2, y' -0.8 + 4.2 = 3.4
        parsed = {"node_ids": np.array([1]), "coordinates": np.zeros((1, 3)),
                  "nodal_force": np.array([[1.0, 7.0, 0.0]])}
        meta = {"FRAME": {"type": "R", "a": [0.6, 0.8, 0.0], "b": [-0.8, 0.6, 0.0], "tags": ["F"]}}
        constraints = [{"target": "F", "dof": [1, 2], "value": 0.1, "system": "FRAME"}]
        text = eq.check_equilibrium(parsed, {"F": [1]}, constraints, [], {}, local_axes=meta)
        line = self.row(text, "in local axes FRAME")
        self.assertTrue(line.endswith("local sums: x' = 6.2, y' = 3.4 N"), line)

    def test_supports_and_global_driven_rows_carry_no_local_sums(self):
        parsed, sets = tube()
        text = eq.check_equilibrium(parsed, sets, DRIVEN_TUBE, [], {}, local_axes=bore("BORE_FACE", "ENDS"))
        self.assertEqual(text.count("local sums:"), 1)
        self.assertTrue(self.row(text, "  ENDS ").endswith("over 8 nodes   in local axes BORE"))
        parsed, sets = clamp_case()
        for constraints, meta in ((CLAMP_LOCAL, IDENTITY_FRAME), (CLAMP_GLOBAL, None)):
            with self.subTest(local=meta is not None):
                self.assertNotIn("local sums", eq.check_equilibrium(parsed, sets, constraints, [], {},
                                                                    local_axes=meta))


# ------------------------------------------------------------------------------------------ C3 (3)
ECCENTRIC = [{"target": "LOAD", "type": "force",
              "vector": [10.0 * (1.0 + SQRT_HALF), 10.0 * (1.0 + SQRT_HALF), 0.0],
              "pilot_position": [0.0, 0.0, H], "offset": [0.0, 0.0, 1.0]}]


class MomentTests(unittest.TestCase):
    """C3 (3): the moment about the origin from the same held components."""

    def test_the_moment_of_the_three_nodes_is_the_hand_value(self):
        held = eq.constrained_reaction(ring(), SETS, ARC_LOCAL, local_axes=bore("ARC"))
        moment = eq.reaction_moment_about_origin(ring(), SETS, ARC_LOCAL, held_force=held.held_force)
        np.testing.assert_allclose(moment, ARC_MOMENT_HAND, rtol=0, atol=1e-9)
        self.assertGreater(np.linalg.norm(moment), 100.0)

    def test_the_function_refuses_to_build_its_own_mask_on_a_local_run(self):
        for mask in (None, np.ones((8, 3))):
            with self.subTest(mask=mask is not None), self.assertRaises(eq.LocalAxesRefused) as caught:
                eq.reaction_moment_about_origin(ring(), SETS, ARC_LOCAL, mask)
            one_line(self, caught.exception)

    def test_an_eccentric_load_balances_force_and_moment(self):
        text = eq.check_equilibrium(ring(), SETS, ARC_LOCAL, ECCENTRIC, {}, local_axes=bore("ARC"))
        self.assertNotIn("DOES NOT BALANCE", text)
        self.assertIn("MOMENT BALANCED", text)
        self.assertIn("85.36", text)
        parsed = report_writer._parse_equilibrium_force(text)["data"]
        np.testing.assert_allclose(parsed["reaction"], ARC_HAND, rtol=1e-3)
        moment = report_writer._parse_equilibrium_moment(text)["data"]
        np.testing.assert_allclose(moment["reaction_moment_Nmm"], ARC_MOMENT_HAND, rtol=1e-3, atol=1e-9)

    def test_the_same_reactions_read_globally_do_not_balance_must_fail(self):
        text = eq.check_equilibrium(ring(), SETS, ARC_GLOBAL, ECCENTRIC, {})
        self.assertIn("*** DOES NOT BALANCE ***", text)
        self.assertIn("*** MOMENT DOES NOT BALANCE ***", text)


# ------------------------------------------------------------------------------------------ C3 (4)
def gravity_case():
    """The ARC held radially with g = (0, -1, 0) N on each held node; W and the centroid chosen by
    hand so that the run balances in force and moment (module docstring)."""
    a = [-10.0 + math.sin(math.radians(t)) for t in ANGLES[:3]]     # (f - g) . e_r per node
    reaction = sum(ak * e_r(t) for ak, t in zip(a, ANGLES[:3]))
    moment = sum(ak * H * e_t(t) for ak, t in zip(a, ANGLES[:3]))  # (R e_r + H e_z) x a e_r
    weight = -reaction
    centroid = np.cross(moment, weight) / float(weight @ weight)    # centroid x W = -moment
    meta = {"weight": list(weight), "centroid": list(centroid),
            "constrained_node_loads": {str(n): [0.0, -1.0, 0.0] for n in ARC}}
    return meta, moment


class GravityTests(unittest.TestCase):
    """C3 (4) and Amendment A3: the gravity share on held node-DOFs by the same selection, and the
    gravity block's moment."""

    def test_the_gravity_share_is_the_radial_part_of_g(self):
        meta, _ = gravity_case()
        held = eq.constrained_reaction(ring(), SETS, ARC_LOCAL, meta, local_axes=bore("ARC"))
        np.testing.assert_allclose(held.gravity_correction, [-0.5, -1.5, 0.0], atol=1e-12)
        np.testing.assert_allclose(held.reaction_for_balance, held.reaction - [-0.5, -1.5, 0.0], atol=1e-12)

    def test_the_gravity_moment_hand_case_balances(self):
        meta, moment = gravity_case()
        self.assertAlmostEqual(float(moment @ np.asarray(meta["weight"])), 0.0, delta=1e-9)
        self.assertGreater(np.linalg.norm(moment), 100.0)
        text = eq.check_equilibrium(ring(), SETS, ARC_LOCAL, [], {}, meta, local_axes=bore("ARC"))
        self.assertNotIn("DOES NOT BALANCE", text)
        self.assertIn("MOMENT BALANCED", text)
        held = eq.constrained_reaction(ring(), SETS, ARC_LOCAL, meta, local_axes=bore("ARC"))
        correction = np.zeros((8, 3))
        correction[:3] = [0.0, -1.0, 0.0]
        got = np.cross(ring()["coordinates"], held.held_part(ring()["nodal_force"] - correction)).sum(axis=0)
        np.testing.assert_allclose(got, moment, atol=1e-9)

    def test_the_same_gravity_run_read_globally_does_not_balance_must_fail(self):
        meta, _ = gravity_case()
        text = eq.check_equilibrium(ring(), SETS, ARC_GLOBAL, [], {}, meta)
        self.assertIn("*** DOES NOT BALANCE ***", text)


# ------------------------------------------------------------------------------------------ C2
def ring_frame(u_r=0.1, u_t=0.05, u_z=0.02):
    frame = ring()
    frame["displacement"] = np.array([u_r * e_r(a) + u_t * e_t(a) + u_z * E_Z for a in ANGLES])
    return frame


class DrivenValueTests(unittest.TestCase):
    """C2 (done_test 2) with Amendment A4: the function is tested directly (its only production
    caller, the load-history balance, refuses a run with local axes)."""

    DRIVEN = {"target": "RING", "dof": [1], "value": 0.1, "system": "BORE"}

    def check(self, entry, frame=None, meta=None, factor=1.0):
        return eq._driven_value_check(frame if frame is not None else ring_frame(), SETS, [(0, entry)],
                                      [0.1], (factor,), [1.0], local_axes=meta)

    def test_the_local_component_follows_the_value(self):
        worst = self.check(self.DRIVEN, meta=bore("RING"))
        self.assertTrue(worst["ok"])
        self.assertLess(worst["difference"], 1e-15)
        line = eq._value_line(1.0, worst)
        self.assertIn("dof r of local axes BORE", line)
        self.assertNotIn(eq.DRIVEN_VALUE_WRONG, line)

    def test_the_same_u_judged_in_global_axes_misses_the_value_must_fail(self):
        entry = {key: value for key, value in self.DRIVEN.items() if key != "system"}
        worst = self.check(entry)
        self.assertFalse(worst["ok"])
        line = eq._value_line(1.0, worst)
        self.assertTrue(line.startswith(eq.DRIVEN_VALUE_WRONG))
        self.assertIn(f"dof {worst['dof']} moved", line)

    def test_a_wrong_local_value_is_seen(self):
        worst = self.check(self.DRIVEN, frame=ring_frame(u_r=0.09), meta=bore("RING"))
        self.assertFalse(worst["ok"])
        self.assertIn("dof r of local axes BORE moved 0.09 mm", eq._value_line(1.0, worst))

    def test_a_rectangular_driven_dof(self):
        x, y = np.array([0.6, 0.8, 0.0]), np.array([-0.8, 0.6, 0.0])
        frame = {"node_ids": np.array([1]), "coordinates": np.zeros((1, 3)),
                 "displacement": np.array([0.1 * x + 0.3 * y])}
        meta = {"FRAME": {"type": "R", "a": list(x), "b": list(y), "tags": ["F"]}}
        entry = {"target": "F", "dof": [1], "value": 0.1, "system": "FRAME"}
        local = eq._driven_value_check(frame, {"F": [1]}, [(0, entry)], [0.1], (1.0,), [1.0], local_axes=meta)
        self.assertTrue(local["ok"])
        self.assertIn("dof x' of local axes FRAME", eq._value_line(1.0, local))
        glob = eq._driven_value_check(frame, {"F": [1]}, [(0, {"target": "F", "dof": [1], "value": 0.1})],
                                      [0.1], (1.0,), [1.0])
        self.assertFalse(glob["ok"])

    def test_without_the_metadata_it_is_refused_never_judged_globally(self):
        with self.assertRaises(eq.LocalAxesRefused) as caught:
            self.check(self.DRIVEN)
        one_line(self, caught.exception)

    def test_the_history_balance_refuses_a_run_with_local_axes(self):
        with self.assertRaises(eq.LocalAxesRefused) as caught:
            eq.check_history_equilibrium([ring_frame()], node_sets=SETS, constraints=[self.DRIVEN], loads=[],
                                         metadata_loads=[], curves={}, history={"duration": 1.0,
                                                                                  "output_count": 1})
        self.assertEqual(str(caught.exception), local_axes_options.RUN_TEXTS["with_history"])


# ------------------------------------------------------------------------------------------ C3 (5), E5
class MetadataRefusalTests(unittest.TestCase):
    """C3 (5): a run whose metadata lacks what an entry names is refused in one line."""

    def refused(self, parsed=None, constraints=ARC_LOCAL, meta=None):
        with self.assertRaises(eq.LocalAxesRefused) as caught:
            eq.constrained_reaction(parsed if parsed is not None else ring(), SETS, constraints, local_axes=meta)
        one_line(self, caught.exception)
        return str(caught.exception)

    def test_no_metadata(self):
        self.assertIn("BORE", self.refused(meta=None))

    def test_metadata_without_the_named_system(self):
        message = self.refused(meta={"OTHER": {"type": "C", "a": [0, 0, 0], "b": [0, 0, 1], "tags": ["ARC"]}})
        self.assertIn("no system BORE", message)

    def test_a_tag_the_system_has_no_transform_for(self):
        self.assertIn("lists no *TRANSFORM for the tag ARC", self.refused(meta=bore("RING")))

    def test_a_type_that_is_not_r_or_c(self):
        meta = bore("ARC")
        meta["BORE"]["type"] = "S"
        self.refused(meta=meta)

    def test_a_cylindrical_system_without_coordinates(self):
        parsed = ring()
        del parsed["coordinates"]
        self.assertIn("no node coordinates", self.refused(parsed=parsed, meta=bore("ARC")))

    def test_a_node_on_the_axis(self):
        parsed = ring()
        parsed["coordinates"][0] = [0.0, 0.0, H]
        self.refused(parsed=parsed, meta=bore("ARC"))

    def test_a_system_word_that_is_no_name(self):
        self.refused(constraints=[{"target": "ARC", "dof": [1], "system": ""}], meta=bore("ARC"))

    def test_check_equilibrium_refuses_too(self):
        with self.assertRaises(eq.LocalAxesRefused) as caught:
            eq.check_equilibrium(ring(), SETS, ARC_LOCAL, ECCENTRIC, {})
        one_line(self, caught.exception)


# ------------------------------------------------------------------------------------------ C4, E6
class ReaderTests(unittest.TestCase):
    """C4 (done_test 6): mask None on a local run; each reader converted or refusing in one line."""

    def test_mask_is_none_on_a_local_run_only(self):
        self.assertIsNone(eq.constrained_reaction(ring(), SETS, ARC_LOCAL, local_axes=bore("ARC")).mask)
        self.assertIsNotNone(eq.constrained_reaction(ring(), SETS, ARC_GLOBAL).mask)

    def test_tag_resultant_refuses_a_local_tag_and_sums_a_global_one(self):
        constraints = ARC_LOCAL + [{"target": "FAR", "dof": [1, 2, 3]}]
        sets = {**SETS, "FAR": [106]}
        with self.assertRaises(eq.LocalAxesRefused) as caught:
            eq.tag_resultant(ring(), sets, constraints, "ARC")
        one_line(self, caught.exception)
        far = eq.tag_resultant(ring(), sets, constraints, "FAR", (0, 0, 0))
        np.testing.assert_allclose(far.force, ring()["nodal_force"][5], atol=1e-12)

    def test_the_validation_readers_refuse(self):
        with self.assertRaises(PipelineError) as caught:
            validation._self_weight_common(ring(), SETS, {"gravity": {"g": 1}, "constraints": ARC_LOCAL}, {})
        self.assertEqual(str(caught.exception), local_axes_options.RUN_TEXTS["with_validation"])
        held = eq.constrained_reaction(ring(), SETS, ARC_LOCAL, local_axes=bore("ARC"))
        with self.assertRaises(PipelineError) as caught:
            validation._held_axial_plane(held, ring(), {"long_axis_index": 0, "long_axis": "x"})
        one_line(self, caught.exception)
        with self.assertRaises(PipelineError) as caught:
            displacement_validation.validate_bar_prescribed_displacement(
                ring(), SETS, {"constraints": [{"target": "ARC", "dof": [1], "value": 0.1, "system": "BORE"}]}, {})
        self.assertEqual(str(caught.exception), local_axes_options.RUN_TEXTS["with_validation"])
        with self.assertRaises(PipelineError) as caught:
            plastic_ld_validation.complete_spec({"target": "LOAD", "clamp_target": "ARC"}, ARC_LOCAL, [],
                                                False, False, ROOT)
        self.assertEqual(str(caught.exception), local_axes_options.RUN_TEXTS["with_validation"])

    def test_the_convergence_guard_reader_refuses_with_the_study_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = run_layout.run_root(Path(tmp) / "p", "r1")
            run_dir.mkdir(parents=True)
            run_layout.config_file(run_dir).write_text(
                f"CONSTRAINTS = {ARC_LOCAL!r}\nLOADS = []\n", encoding="utf-8")
            with self.assertRaises(convergence.StudyRefused) as caught:
                convergence._guarded_conditions(run_dir, "p/r1", {})
        self.assertEqual(str(caught.exception), local_axes_options.study_line("p/r1"))

    def test_the_reaction_probe_answers_local_axes_run(self):
        from tests.test_reaction_probe import make_run, run_probe

        constraints = ARC_LOCAL + [{"target": "FAR", "dof": [1, 2, 3]}]
        sets = {"ARC": ARC, "FAR": [106]}
        with tempfile.TemporaryDirectory() as tmp:
            project = make_run(tmp, constraints=constraints, loads=[], parsed=ring(), sets=sets)
            code, out = run_probe(project, "ARC")
            self.assertEqual((code, json.loads(out)["reason"]), (1, "local_axes_run"))
            one_line(self, json.loads(out)["message"])
            # the arithmetic refuses too, and is never read as no_nodes_in_result
            with mock.patch.object(reaction_probe, "tag_refusal", lambda *args: None):
                code, out = run_probe(project, "ARC")
            self.assertEqual((code, json.loads(out)["reason"]), (1, "local_axes_run"))
            code, out = run_probe(project, "FAR")
            self.assertEqual((code, json.loads(out)["status"]), (0, "ok"))
            config = run_layout.config_file(run_layout.run_root(project, "r1"))
            self.assertEqual(reaction_probe.config_refusal(config, "arc")[0], "local_axes_run")

    def test_new_lines_never_start_like_the_parsed_labels(self):
        """E6: the lines a run with local axes adds start with none of the labels the report parses,
        and every text has as many lines with each label as the text of the same run in global axes."""
        parsed, sets = tube()
        texts = [eq.check_equilibrium(ring(), SETS, ARC_LOCAL, ECCENTRIC, {}, local_axes=bore("ARC")),
                 eq.check_equilibrium(parsed, sets, DRIVEN_TUBE, [], {}, local_axes=bore("BORE_FACE", "ENDS"))]
        plain = [eq.check_equilibrium(ring(), SETS, ARC_GLOBAL, ECCENTRIC, {}),
                 eq.check_equilibrium(parsed, sets, [{"target": "BORE_FACE", "dof": [1], "value": 0.05},
                                                     {"target": "ENDS", "dof": [3]}], [], {})]
        labels = ("Applied load", "Residual", "Reaction at constraints")
        added = [line for line in texts[1].splitlines() if "local axes" in line] + list(eq.LOCAL_HELD_LINES)
        self.assertGreaterEqual(len(added), 5)
        for line in added:
            self.assertFalse(line.lstrip().startswith(labels), line)
        for text, old in zip(texts, plain):
            for line in eq.LOCAL_HELD_LINES:
                self.assertIn(line, text.splitlines())
            for label in labels:
                self.assertEqual(sum(line.startswith(label) for line in text.splitlines()),
                                 sum(line.startswith(label) for line in old.splitlines()), label)
        read = report_writer._parse_equilibrium_force(texts[0])["data"]
        np.testing.assert_allclose(read["reaction"], ARC_HAND, rtol=1e-3)
        np.testing.assert_allclose(read["applied_load"], -ARC_HAND, rtol=1e-3)


# The readers of a held-DOF mask and of the key "dof" in postprocessing/ and tools/ (C4 with Critic
# N-3): every `.mask`, every name `mask` in code (the alias included) and every subscript ['dof'] or
# .get('dof') in either quote style, by file, enclosing function and kind, with how it stands on a
# run with local axes. A reader that is not in this table fails the test.
CONVERTED = "converted"
REFUSES = "refuses a run with local axes in one line"
GLOBAL_ONLY = "reached on the global path only"
NOT_HELD = "not a held-DOF mask or a constraint entry"
EQ, PROBE = "postprocessing/equilibrium.py", "tools/reaction_probe.py"
READERS = {
    # (file, function, kind): (count, disposition, the test that shows it, or None)
    ("postprocessing/displacement_validation.py", "validate_bar_prescribed_displacement", ".get('dof')"):
        (1, f"{REFUSES}: refuse_local_entries first", "ReaderTests.test_the_validation_readers_refuse"),
    ("postprocessing/displacement_validation.py", "validate_bar_prescribed_displacement", "['dof']"):
        (1, f"{REFUSES}: refuse_local_entries first", "ReaderTests.test_the_validation_readers_refuse"),
    (EQ, "ConstrainedReaction", "mask"):
        (1, f"{CONVERTED}: the field is None on a run with local axes", "ReaderTests.test_mask_is_none_on_a_local_run_only"),
    (EQ, "ConstrainedReaction.held_part", ".mask"):
        (2, f"{CONVERTED}: the mask on a global run, the per-node projectors otherwise",
         "GravityTests.test_the_gravity_moment_hand_case_balances"),
    (EQ, "_driven_value_check", "['dof']"):
        (2, f"{CONVERTED}: the local component (Q u)[dof] of an entry in local axes",
         "DrivenValueTests.test_the_local_component_follows_the_value"),
    (EQ, "_entry_words", ".get('dof')"):
        (1, f"{CONVERTED}: the dofs in the system's letters", "ReactionScaleTests.test_the_driven_ring_has_scale_80_and_balances"),
    (EQ, "_equilibrium_state", ".mask"):
        (2, f"{CONVERTED}: the moment from held_force when the mask is None",
         "MomentTests.test_an_eccentric_load_balances_force_and_moment"),
    (EQ, "_local_reaction", "['dof']"):
        (3, f"{CONVERTED}: the local path itself", "RingReactionTests.test_three_nodes_sum_to_the_radial_parts_only"),
    (EQ, "_local_reaction", "mask"):
        (1, f"{CONVERTED}: mask=None of a run with local axes", "ReaderTests.test_mask_is_none_on_a_local_run_only"),
    (EQ, "_value_line", "['dof']"):
        (1, f"{NOT_HELD}: the worst node and dof of the value check, named by dof_words", None),
    (EQ, "check_history_equilibrium", "['dof']"):
        (1, f"{NOT_HELD}: the worst dof of the value check; the function refuses local axes first",
         "DrivenValueTests.test_the_history_balance_refuses_a_run_with_local_axes"),
    (EQ, "constrained_reaction", "['dof']"):
        (1, f"{GLOBAL_ONLY}: a run with local axes goes to _local_reaction first", None),
    (EQ, "constrained_reaction", "mask"):
        (6, f"{GLOBAL_ONLY}: a run with local axes goes to _local_reaction first", None),
    (EQ, "reaction_moment_about_origin", "['dof']"):
        (1, f"{REFUSES}: never builds its own mask on such a run",
         "MomentTests.test_the_function_refuses_to_build_its_own_mask_on_a_local_run"),
    (EQ, "reaction_moment_about_origin", "mask"):
        (5, f"{REFUSES}: never builds or takes a mask on such a run (held_force instead)",
         "MomentTests.test_the_function_refuses_to_build_its_own_mask_on_a_local_run"),
    (EQ, "tag_resultant", ".mask"):
        (1, f"{REFUSES}: a tag in local axes is refused before the sum",
         "ReaderTests.test_tag_resultant_refuses_a_local_tag_and_sums_a_global_one"),
    (EQ, "tag_resultant", "['dof']"):
        (1, f"{REFUSES}: a tag in local axes is refused before the sum",
         "ReaderTests.test_tag_resultant_refuses_a_local_tag_and_sums_a_global_one"),
    ("postprocessing/plastic_ld_validation.py", "complete_spec", "['dof']"):
        (1, f"{REFUSES}: refuse_local_entries first (reaction_summary takes its dofs from here)",
         "ReaderTests.test_the_validation_readers_refuse"),
    ("postprocessing/plastic_ld_validation.py", "fit_station_pose", "mask"):
        (9, f"{NOT_HELD}: the nodes of one station", None),
    ("postprocessing/run_summary.py", "_describe_constraint", ".get('dof')"):
        (1, f"{CONVERTED} by G7.2.2.a: an entry with a system is told in its own letters", None),
    ("postprocessing/validation.py", "_held_axial_plane", ".mask"):
        (2, f"{REFUSES}: a mask that is None is refused", "ReaderTests.test_the_validation_readers_refuse"),
    ("postprocessing/validation.py", "slab_station_kinematics", "mask"):
        (7, f"{NOT_HELD}: the nodes of one slab", None),
    ("postprocessing/validation.py", "validate_bar_bilinear_plastic", "mask"):
        (5, f"{NOT_HELD}: the central nodes of the bar", None),
    ("tools/convergence.py", "_guarded_conditions", "['dof']"):
        (1, f"{REFUSES}: the study's own line before any dof is read",
         "ReaderTests.test_the_convergence_guard_reader_refuses_with_the_study_line"),
    (PROBE, "_doubly_held", "['dof']"):
        (2, f"{GLOBAL_ONLY}: a tag in local axes is answered local_axes_run first; on a node it shares with "
            f"a local tag every dof is read in that node's local axes, so the numbers meet in one frame",
         "ReaderTests.test_the_reaction_probe_answers_local_axes_run"),
    (PROBE, "_shared_nodes", "['dof']"):
        (2, f"{GLOBAL_ONLY}: after local_axes_run and dof_held_twice", "ReaderTests.test_the_reaction_probe_answers_local_axes_run"),
    (PROBE, "format_text", "['dof']"):
        (1, f"{NOT_HELD}: the probe's own answer of a tag in global axes", None),
    (PROBE, "probe", "['dof']"):
        (1, f"{GLOBAL_ONLY}: an ok answer is of a tag in global axes (local_axes_run before)",
         "ReaderTests.test_the_reaction_probe_answers_local_axes_run"),
}


def _functions(tree):
    spans = []

    def walk(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = f"{prefix}{child.name}"
                spans.append((child.lineno, child.end_lineno, name))
                walk(child, name + ".")
            else:
                walk(child, prefix)
    walk(tree, "")
    return spans


def reader_sites() -> dict:
    """{(file, function, kind): count} of every reader in postprocessing/ and tools/."""
    found: dict = {}
    for folder in ("postprocessing", "tools"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            source = path.read_text(encoding="utf-8")
            spans = _functions(ast.parse(source))
            tokens = [t for t in tokenize.generate_tokens(io.StringIO(source).readline)
                      if t.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.COMMENT, tokenize.INDENT,
                                        tokenize.DEDENT)]
            for i, tok in enumerate(tokens):
                kind = None
                if tok.type == tokenize.NAME and tok.string == "mask":
                    kind = ".mask" if i and tokens[i - 1].string == "." else "mask"
                elif tok.type == tokenize.STRING and tok.string in ('"dof"', "'dof'"):
                    if tokens[i - 1].string == "[":
                        kind = "['dof']"
                    elif tokens[i - 1].string == "(" and tokens[i - 2].string == "get":
                        kind = ".get('dof')"
                if kind is None:
                    continue
                line = tok.start[0]
                inside = [s for s in spans if s[0] <= line <= s[1]]
                where = max(inside, key=lambda s: s[0])[2] if inside else "<module>"
                key = (path.relative_to(ROOT).as_posix(), where, kind)
                found[key] = found.get(key, 0) + 1
    return found


class ReaderListTests(unittest.TestCase):
    def test_every_reader_is_listed_with_its_count(self):
        found = reader_sites()
        listed = {key: count for key, (count, _, _) in READERS.items()}
        self.assertEqual(sorted(set(found) - set(listed)), [], "a reader not in the list")
        self.assertEqual(sorted(set(listed) - set(found)), [], "a listed reader no longer found")
        for key, count in found.items():
            self.assertEqual(count, listed[key], key)

    def test_each_reader_named_converted_or_refusing_has_its_test(self):
        for key, (_, disposition, shown_by) in READERS.items():
            with self.subTest(reader=key):
                self.assertTrue(disposition.startswith((CONVERTED, REFUSES, GLOBAL_ONLY, NOT_HELD)))
                if disposition.startswith((CONVERTED, REFUSES)) and "G7.2.2.a" not in disposition:
                    self.assertIsNotNone(shown_by)
                if shown_by is not None:
                    owner, method = shown_by.split(".")
                    self.assertTrue(callable(getattr(globals()[owner], method, None)), shown_by)

    def test_the_search_finds_both_quote_styles_get_and_the_alias(self):
        found = reader_sites()
        kinds = {kind for _, _, kind in found}
        self.assertTrue({".mask", "mask", "['dof']", ".get('dof')"} <= kinds)


if __name__ == "__main__":
    unittest.main()
