"""
Tests for the gravity part of postprocessing.equilibrium.check_equilibrium
(L1.2 chunk C4): W as its own term in the applied load, the printed reaction
corrected by the gravity load on the held node-DOFs (same mask as the reaction
sum, each node-DOF once), the moment check whenever gravity is present, the
"not checked" text for gravity with a pressure load, malformed metadata refused,
and the text read by viewing/report_writer's parsers.

The synthetic bar is the two-cube C2 mesh (tests/equilibrium_cases.py). Expected
values are analytic and independent of solving/body_force.py: for two unit C3D8
cubes V = 2, centroid (1, .5, .5), and a node on the x = 0 or x = 2 face carries
rho*g/8 of the weight, a node on the middle face rho*g/4. The "printed" reaction
of each test is built as (true reaction) + (gravity load) on the held node-DOFs,
which is what CalculiX prints (MEASURED, MEASURE_0); the true reaction is solved
here so that force and moment balance exactly. The density RHO_T is scaled up
so that W is far above the 1e-3 N floor; metadata here is hand-built, so this
is only a number.

Run with:
    python -m unittest tests.test_equilibrium_gravity -v
"""

import copy
import json
import unittest

import numpy as np

from core.logging_setup import PipelineError
from postprocessing import equilibrium
from tests import equilibrium_cases as ec
from viewing import report_writer

RHO_T = 7.9e-3
G = 9810.0
V = 2.0
CENTROID = [1.0, 0.5, 0.5]


def unit(direction):
    d = np.asarray(direction, float)
    return d / np.linalg.norm(d)


def node_load(node, d):
    share = 1.0 / 8.0 if ec.COORDS[node][0] in (0, 2) else 1.0 / 4.0
    return RHO_T * G * share * unit(d)


def gravity_meta(d, held_nodes, scale=1.0):
    return {
        "direction": list(unit(d)), "g": G, "rho": RHO_T, "volume": V, "centroid": list(CENTROID),
        "weight": list(scale * RHO_T * G * V * unit(d)),
        "constrained_node_loads": {str(n): list(node_load(n, d)) for n in held_nodes},
    }


def mask_pairs(constraints, node_sets=None):
    node_sets = node_sets or ec.NODE_SETS
    pairs = set()
    for entry in constraints:
        for n in node_sets[entry["target"]]:
            for dof in entry["dof"]:
                pairs.add((n, dof - 1))
    return sorted(pairs)


def true_reaction(pairs, loads_force_pos, d):
    """Forces on the masked node-DOFs that balance W (at the centroid) and the given
    (force, position) loads in force and in moment about the origin, exactly."""
    w = RHO_T * G * V * unit(d)
    rhs_f = -(w + sum((np.array(f, float) for f, _ in loads_force_pos), np.zeros(3)))
    m = np.cross(CENTROID, w) + sum((np.cross(p, f) for f, p in loads_force_pos), np.zeros(3))
    a = np.zeros((6, len(pairs)))
    for k, (node, dof) in enumerate(pairs):
        r = np.array(ec.COORDS[node], float)
        e = np.zeros(3)
        e[dof] = 1.0
        a[:3, k] = e
        a[3:, k] = np.cross(r, e)
    sol = np.linalg.lstsq(a, np.concatenate([rhs_f, -m]), rcond=None)[0]
    assert np.allclose(a @ sol, np.concatenate([rhs_f, -m]), atol=1e-8 * max(1.0, np.abs(w).max())), \
        "the synthetic support cannot balance the load; fix the test"
    return {p: float(v) for p, v in zip(pairs, sol)}


def printed(pairs, true, d, junk=0.0):
    """What CalculiX prints: true reaction + the gravity load on each held node-DOF; unheld
    components of the nodes of every constraint set carry `junk` (an internal force)."""
    arr = {n: np.full(3, junk) for n in ec.NODE_IDS}
    for (node, dof), val in true.items():
        arr[node][dof] = val + node_load(node, d)[dof]
    return ec.parsed_with_forces({n: tuple(v) for n, v in arr.items()})


def run(d, constraints, loads=(), scale=1.0, junk=0.0, node_sets=None, parsed_override=None):
    node_sets = node_sets or ec.NODE_SETS
    pairs = mask_pairs(constraints, node_sets)
    held = sorted({n for n, _ in pairs})
    lf = [(l["vector"], l["pilot_position"]) for l in loads]
    true = true_reaction(pairs, lf, d)
    parsed = parsed_override or printed(pairs, true, d, junk)
    # `junk` fills only nodes that are held somewhere; others stay zero as printed in the real file
    return equilibrium.check_equilibrium(
        parsed, node_sets, constraints, list(loads), ec.TAGS, gravity=gravity_meta(d, held, scale))


HANG = [{"target": "FIXED_END", "dof": [1, 2, 3]}]
D_AXIAL = (1.0, 0.0, 0.0)
D_OBLIQUE = (1.0, 1.0, 0.0)


class GravityBalanceTests(unittest.TestCase):
    def test_correct_gravity_only_run_balances_in_force_and_moment(self):
        text = run(D_AXIAL, HANG)
        self.assertIn("BALANCED - residual is", text)
        self.assertIn("MOMENT BALANCED", text)
        self.assertNotIn("DOES NOT BALANCE", text)
        self.assertFalse(equilibrium.equilibrium_failed(text))

    def test_w_scaled_by_zero_and_by_point_nine_fail(self):
        for scale in (0.0, 0.9):
            with self.subTest(scale=scale):
                text = run(D_AXIAL, HANG, scale=scale)
                self.assertIn("DOES NOT BALANCE", text)
                self.assertTrue(equilibrium.equilibrium_failed(text))
                self.assertIn("*** EQUILIBRIUM CHECK FAILED ***", equilibrium.equilibrium_banner(text))

    def test_w_scale_one_passes_deliberate_failure_twin(self):
        self.assertFalse(equilibrium.equilibrium_failed(run(D_AXIAL, HANG, scale=1.0)))

    def test_w_scaled_to_the_edge_of_the_tolerance_is_not_a_fail_case(self):
        # 0.5% rule: a scale within it (here 0.999) still balances; stated so nobody uses it as a fail case
        self.assertFalse(equilibrium.equilibrium_failed(run(D_AXIAL, HANG, scale=0.999)))

    def test_without_the_correction_the_same_run_fails(self):
        pairs = mask_pairs(HANG)
        true = true_reaction(pairs, [], D_AXIAL)
        meta = gravity_meta(D_AXIAL, [], 1.0)          # no held-node loads -> no correction
        text = equilibrium.check_equilibrium(printed(pairs, true, D_AXIAL), ec.NODE_SETS, HANG, [],
                                             ec.TAGS, gravity=meta)
        self.assertIn("DOES NOT BALANCE", text)

    def test_correction_with_unheld_junk_components_is_masked(self):
        text = run(D_OBLIQUE, [{"target": "FIXED_END", "dof": [1]}, {"target": "FIXED_END", "dof": [2, 3]}],
                   junk=5.0)
        self.assertFalse(equilibrium.equilibrium_failed(text))

    def test_gravity_plus_a_plain_force_checks_the_moment_of_both(self):
        force = ec.force_load((0.0, -40.0, 0.0), pilot_position=(2.0, 0.5, 0.5))
        text = run(D_AXIAL, HANG, loads=[force])
        self.assertIn("MOMENT BALANCED", text)
        self.assertFalse(equilibrium.equilibrium_failed(text))

    def test_moment_fails_when_a_force_is_applied_at_the_wrong_place(self):
        force = ec.force_load((0.0, -40.0, 0.0), pilot_position=(2.0, 0.5, 0.5))
        pairs = mask_pairs(HANG)
        true = true_reaction(pairs, [(force["vector"], force["pilot_position"])], D_AXIAL)
        moved = dict(force, pilot_position=[2.0, 0.5, 1.5])         # 1 mm off the force line: 40 N*mm
        text = equilibrium.check_equilibrium(printed(pairs, true, D_AXIAL), ec.NODE_SETS, HANG, [moved],
                                             ec.TAGS, gravity=gravity_meta(D_AXIAL, [1, 2, 3, 4]))
        self.assertIn("*** MOMENT DOES NOT BALANCE ***", text)
        self.assertIn("\n  BALANCED - residual is", text)          # the force check itself is fine
        self.assertTrue(equilibrium.equilibrium_failed(text))

    def test_eccentric_force_with_gravity_is_in_the_moment_check(self):
        force = ec.force_load((0.0, 0.0, -30.0), pilot_position=(2.0, 0.7, 0.5), offset=(0.0, 0.2, 0.0))
        text = run(D_AXIAL, HANG, loads=[force])
        self.assertIn("MOMENT BALANCED", text)
        self.assertIn("off-centroid pilot node", text)       # an eccentric load really is present

    def test_oblique_gravity_with_single_dof_constraints(self):
        # x held on all four x=0 nodes, y held on nodes 1 and 2 only (a symmetry-style support)
        cons = [{"target": "FIXED_END", "dof": [1]}, {"target": "Y_NODES", "dof": [2]},
                {"target": "Z_NODES", "dof": [3]}]
        sets = dict(ec.NODE_SETS, Y_NODES=[1, 2], Z_NODES=[1, 3])
        text = run(D_OBLIQUE, cons, junk=3.0, node_sets=sets)
        self.assertFalse(equilibrium.equilibrium_failed(text), text)
        self.assertIn("MOMENT BALANCED", text)

    def test_a_node_in_two_entries_is_corrected_once(self):
        cons = [{"target": "FIXED_END", "dof": [1, 2, 3]}, {"target": "FIXED_END", "dof": [1]}]
        text = run(D_AXIAL, cons)
        self.assertFalse(equilibrium.equilibrium_failed(text), text)
        value = report_writer._find_vector("Gravity load on held DOFs", text)
        self.assertAlmostEqual(value[0], RHO_T * G * 4 / 8.0, delta=1e-3)     # (4 sig. figs printed) not twice that

    def test_node_in_a_constrained_and_a_loaded_face_counts_only_its_held_dofs(self):
        # LOAD_FACE (x=2) nodes are held in y only AND carry the force load; gravity along y:
        # the held y share of the x=2 face (4 * rho g/8) joins the x=0 face's (4 * rho g/8).
        cons = [{"target": "FIXED_END", "dof": [1, 2, 3]}, {"target": "LOAD_FACE", "dof": [2]}]
        force = ec.force_load((0.0, -3.0, 0.0), pilot_position=(2.0, 0.5, 0.5))
        text = run((0.0, 1.0, 0.0), cons, loads=[force], junk=2.0)
        self.assertFalse(equilibrium.equilibrium_failed(text), text)
        value = report_writer._find_vector("Gravity load on held DOFs", text)
        self.assertAlmostEqual(value[1], RHO_T * G * 8 / 8.0, delta=2e-3)
        self.assertAlmostEqual(value[0], 0.0, places=12)
        self.assertAlmostEqual(value[2], 0.0, places=12)


class GravityMalformedTests(unittest.TestCase):
    def check(self, meta):
        pairs = mask_pairs(HANG)
        parsed = printed(pairs, true_reaction(pairs, [], D_AXIAL), D_AXIAL)
        return equilibrium.check_equilibrium(parsed, ec.NODE_SETS, HANG, [], ec.TAGS, gravity=meta)

    def good(self):
        return gravity_meta(D_AXIAL, [1, 2, 3, 4])

    def test_good_metadata_passes_the_twin(self):
        self.assertFalse(equilibrium.equilibrium_failed(self.check(self.good())))

    def test_each_malformation_is_a_loud_error(self):
        bad = []
        for key in ("weight", "centroid", "constrained_node_loads"):
            m = self.good()
            del m[key]
            bad.append(m)
        m = self.good(); m["weight"] = [float("nan"), 0, 0]; bad.append(m)
        m = self.good(); m["weight"] = [1.0, 2.0]; bad.append(m)
        m = self.good(); m["centroid"] = "x"; bad.append(m)
        m = self.good(); m["constrained_node_loads"] = [1, 2]; bad.append(m)
        m = self.good(); m["constrained_node_loads"]["abc"] = [0, 0, 0]; bad.append(m)
        m = self.good(); m["constrained_node_loads"]["1"] = [0, 0]; bad.append(m)
        bad.append("not a dict")
        for meta in bad:
            with self.subTest(meta=str(meta)[:60]):
                with self.assertRaises(PipelineError) as ctx:
                    self.check(meta)
                self.assertIn("Gravity metadata is malformed", str(ctx.exception))

    def test_gravity_run_without_nodal_forces_is_refused_not_skipped(self):
        with self.assertRaises(PipelineError):
            equilibrium.check_equilibrium({"node_ids": [1]}, ec.NODE_SETS, HANG, [], ec.TAGS,
                                          gravity=self.good())
        # twin: without gravity the same input is silently "not checked" (existing behaviour)
        self.assertEqual(equilibrium.check_equilibrium({"node_ids": [1]}, ec.NODE_SETS, HANG, [], ec.TAGS), "")

    def test_unknown_load_kind_refused_with_gravity(self):
        with self.assertRaises(PipelineError):
            pairs = mask_pairs(HANG)
            parsed = printed(pairs, true_reaction(pairs, [], D_AXIAL), D_AXIAL)
            equilibrium.check_equilibrium(parsed, ec.NODE_SETS, HANG,
                                          [{"target": "LOAD_FACE", "type": "torque", "vector": [0, 0, 1]}],
                                          ec.TAGS, gravity=self.good())

    def test_metadata_survives_json(self):
        meta = json.loads(json.dumps(self.good()))
        self.assertFalse(equilibrium.equilibrium_failed(self.check(meta)))


class GravityPressureTests(unittest.TestCase):
    def test_gravity_with_a_pressure_load_is_not_checked_and_says_neither_verdict(self):
        pairs = mask_pairs(HANG)
        parsed = printed(pairs, true_reaction(pairs, [], D_AXIAL), D_AXIAL)
        text = equilibrium.check_equilibrium(
            parsed, ec.NODE_SETS, HANG,
            [{"target": "LOAD_FACE", "type": "pressure", "magnitude": 2.0}], ec.TAGS,
            gravity=gravity_meta(D_AXIAL, [1, 2, 3, 4]))
        self.assertIn("not checked", text)
        for phrase in ("DOES NOT BALANCE", "MOMENT BALANCED", "BALANCED"):
            self.assertNotIn(phrase, text)
        self.assertFalse(equilibrium.equilibrium_failed(text))
        self.assertNotIn("Applied load", text)


class GravityTextTests(unittest.TestCase):
    def test_existing_lines_come_first_and_gravity_lines_are_appended(self):
        text = run(D_AXIAL, HANG)
        golden_head = ["EQUILIBRIUM", "Reaction at constraints", "  Each node contributes only the directions",
                       "Applied load", "Residual", "  BALANCED - residual is", "Gravity (body force)",
                       "Body force W", "Printed reaction", "Gravity load on held DOFs",
                       "Corrected reaction", "Applied moment (about origin)", "Reaction moment",
                       "Moment residual", "  MOMENT BALANCED"]
        position = -1
        for needle in golden_head:
            idx = text.find(needle, position + 1)
            self.assertGreater(idx, position, needle)
            position = idx

    def test_new_lines_never_start_like_the_parsed_ones(self):
        text = run(D_AXIAL, HANG)
        starts = [ln for ln in text.splitlines() if ln.startswith("Applied load")]
        self.assertEqual(len(starts), 1)
        self.assertEqual(len([ln for ln in text.splitlines() if ln.startswith("Residual")]), 1)
        self.assertEqual(len([ln for ln in text.splitlines() if ln.startswith("Reaction at constraints")]), 1)

    def test_gravity_only_run_has_no_off_centroid_sentence(self):
        self.assertNotIn("off-centroid pilot node", run(D_AXIAL, HANG))

    def test_applied_load_is_the_total_including_w(self):
        text = run(D_AXIAL, HANG)
        applied = report_writer._find_vector("Applied load", text)
        self.assertAlmostEqual(applied[0], RHO_T * G * V, delta=abs(RHO_T * G * V) * 1e-3)

    def test_printed_reaction_line_is_the_uncorrected_one(self):
        text = run(D_AXIAL, HANG)
        first = report_writer._find_vector("Reaction at constraints", text)
        printed_again = report_writer._find_vector("Printed reaction", text)
        corrected = report_writer._find_vector("Corrected reaction", text)
        self.assertEqual(first, printed_again)
        self.assertNotAlmostEqual(first[0], corrected[0], places=3)


class ReportWriterParsesGravityTextTests(unittest.TestCase):
    def test_gravity_only(self):
        text = run(D_AXIAL, HANG)
        force = report_writer._parse_equilibrium_force(text)
        moment = report_writer._parse_equilibrium_moment(text)
        self.assertTrue(force["data"]["passed"])
        self.assertIsNotNone(force["data"]["reaction"])
        self.assertAlmostEqual(force["data"]["applied_load"][0], RHO_T * G * V, delta=1.0)
        self.assertIsNotNone(force["data"]["residual"])
        self.assertTrue(force["narrative"]["headline"].startswith("BALANCED - residual is"))
        self.assertFalse(force["data"]["compared_by_magnitude_only"])
        self.assertTrue(moment["data"]["passed"])
        self.assertIsNotNone(moment["data"]["applied_moment_Nmm"])
        self.assertIsNotNone(moment["data"]["reaction_moment_Nmm"])
        self.assertIsNotNone(moment["data"]["moment_residual_Nmm"])
        self.assertTrue(moment["narrative"]["headline"].startswith("MOMENT BALANCED"))

    def test_gravity_plus_force(self):
        text = run(D_AXIAL, HANG, loads=[ec.force_load((0.0, -40.0, 0.0))])
        force = report_writer._parse_equilibrium_force(text)
        moment = report_writer._parse_equilibrium_moment(text)
        self.assertTrue(force["data"]["passed"])
        self.assertAlmostEqual(force["data"]["applied_load"][1], -40.0, delta=1e-3)
        self.assertTrue(moment["data"]["passed"])

    def test_failing_text_is_read_as_failed(self):
        text = run(D_AXIAL, HANG, scale=0.9)
        force = report_writer._parse_equilibrium_force(text)
        self.assertIs(force["data"]["passed"], False)
        self.assertIn("DOES NOT BALANCE", force["narrative"]["headline"])
        moment = report_writer._parse_equilibrium_moment(text)
        self.assertIsNotNone(moment)
        self.assertIs(moment["data"]["passed"], False)

    def test_not_checked_text_is_read_as_no_verdict(self):
        pairs = mask_pairs(HANG)
        parsed = printed(pairs, true_reaction(pairs, [], D_AXIAL), D_AXIAL)
        text = equilibrium.check_equilibrium(
            parsed, ec.NODE_SETS, HANG, [{"target": "LOAD_FACE", "type": "pressure", "magnitude": 2.0}],
            ec.TAGS, gravity=gravity_meta(D_AXIAL, [1, 2, 3, 4]))
        force = report_writer._parse_equilibrium_force(text)
        self.assertIsNone(force["data"]["passed"])
        self.assertIsNone(report_writer._parse_equilibrium_moment(text))


class ConstrainedReactionHelperTests(unittest.TestCase):
    """The public helper that check_equilibrium and the gravity validators share
    (L1.2 Session B, chunk B1)."""

    def _setup(self, d, constraints):
        pairs = mask_pairs(constraints)
        held = sorted({n for n, _ in pairs})
        true = true_reaction(pairs, [], d)
        return printed(pairs, true, d), gravity_meta(d, held), pairs

    def test_mask_is_each_held_node_dof_once(self):
        # two entries naming the same node-DOFs: the mask still counts them once
        cons = [{"target": "FIXED_END", "dof": [1, 2, 3]}, {"target": "FIXED_END", "dof": [1]}]
        parsed, meta, pairs = self._setup(D_AXIAL, cons)
        held = equilibrium.constrained_reaction(parsed, ec.NODE_SETS, cons, meta)
        got = sorted((ec.NODE_IDS[r], c) for r, c in zip(*np.nonzero(held.mask)))
        self.assertEqual(got, pairs)

    def test_reaction_for_balance_is_minus_weight_for_a_hanging_bar(self):
        parsed, meta, _ = self._setup(D_AXIAL, HANG)
        held = equilibrium.constrained_reaction(parsed, ec.NODE_SETS, HANG, meta)
        np.testing.assert_allclose(held.reaction_for_balance, -np.array(meta["weight"]), atol=1e-9)
        self.assertGreater(np.linalg.norm(held.gravity_correction), 0.0)

    def test_without_gravity_no_correction_and_reaction_equal(self):
        parsed, _, _ = self._setup(D_AXIAL, HANG)
        held = equilibrium.constrained_reaction(parsed, ec.NODE_SETS, HANG, None)
        self.assertIsNone(held.gravity_correction)
        np.testing.assert_array_equal(held.reaction, held.reaction_for_balance)

    def test_helper_values_are_the_ones_printed_by_check_equilibrium(self):
        parsed, meta, _ = self._setup(D_OBLIQUE, HANG)
        held = equilibrium.constrained_reaction(parsed, ec.NODE_SETS, HANG, meta)
        text = equilibrium.check_equilibrium(parsed, ec.NODE_SETS, HANG, [], ec.TAGS, gravity=meta)
        line = equilibrium._vector_line("Corrected reaction", held.reaction_for_balance, "N", 30)
        self.assertIn(line.split("(")[1], text)

    def test_malformed_gravity_is_refused_by_the_helper(self):
        parsed, meta, _ = self._setup(D_AXIAL, HANG)
        del meta["weight"]
        with self.assertRaises(PipelineError):
            equilibrium.constrained_reaction(parsed, ec.NODE_SETS, HANG, meta)


class BuilderMetadataFeedsTheCheckTests(unittest.TestCase):
    def test_metadata_from_build_model_is_accepted_and_balances(self):
        from pygccx import enums
        from tests import test_gravity_builder as tb
        from solving.gravity_options import parse_gravity

        material = dict(tb.MATERIAL, density=RHO_T)
        # the builder's own metadata on the same two-cube mesh, the held face x = 0
        meta = _build_meta(material, parse_gravity({"direction": [2, 0, 0]}))
        self.assertAlmostEqual(meta["weight"][0], RHO_T * G * V, delta=1e-9 * RHO_T * G * V)
        pairs = mask_pairs(HANG)
        parsed = printed(pairs, true_reaction(pairs, [], D_AXIAL), D_AXIAL)
        text = equilibrium.check_equilibrium(parsed, ec.NODE_SETS, HANG, [], ec.TAGS, gravity=meta)
        self.assertFalse(equilibrium.equilibrium_failed(text), text)
        self.assertIn("MOMENT BALANCED", text)


def _build_meta(material, gravity):
    from unittest import mock
    from core.materials import material_loader
    from tests import test_gravity_builder as tb
    # RHO_T (7.9e-3) is a scaled-up value for the synthetic balance tests and is outside the
    # PROVISIONAL density range that build_model now enforces (F1); lift only the upper bound here.
    with mock.patch.object(material_loader, "DENSITY_MAX", 1.0):
        metadata, _ = tb.build(gravity, material=material)
    return json.loads(json.dumps(metadata["gravity"]))


if __name__ == "__main__":
    unittest.main()
