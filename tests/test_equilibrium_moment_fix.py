"""
G2.13.2.a - the non-gravity equilibrium check: moment of EVERY force load, unknown load kinds
refused, each held node-DOF counted once, no silent zero moment. The expected numbers are the
hand derivation in the leaf BENCHMARK (two-cube bar, held nodes 1..4 at x = 0, N and N*mm):

  U1  F2 = (0,0,-10) at (2,.7,.5) offset (0,.2,0);  F1 = (0,-4,0) at (2,.5,.5)
      M = (-7,20,0) + (2,0,-8) = (-5,20,-8);  reactions n1(28,1,1.5) n2(-20,1,1.5)
      n3(-8,1,3.5) n4(0,1,3.5) carry the moment (5,-20,8).

Run with:
    python -m unittest tests.test_equilibrium_moment_fix -v
"""

import unittest

import numpy as np

from core.logging_setup import PipelineError
from postprocessing import equilibrium as eq
from tests import equilibrium_cases as ec
from viewing import report_writer

POS2 = (2.0, 0.7, 0.5)
POS1 = (2.0, 0.5, 0.5)
U1_REACTIONS = {1: (28.0, 1.0, 1.5), 2: (-20.0, 1.0, 1.5), 3: (-8.0, 1.0, 3.5), 4: (0.0, 1.0, 3.5)}


def u1_loads():
    return [ec.force_load((0.0, 0.0, -10.0), POS2, offset=(0.0, 0.2, 0.0)),
            ec.force_load((0.0, -4.0, 0.0), POS1)]


def run(reactions, loads, node_sets=None, constraints=None, parsed=None):
    return eq.check_equilibrium(parsed or ec.parsed_with_forces(reactions),
                                node_sets or ec.NODE_SETS, constraints or ec.CONSTRAINTS,
                                loads, ec.TAGS)


def vec_after(text, label):
    line = next(l for l in text.splitlines() if l.startswith(label))
    inside = line[line.rindex("(") + 1:line.rindex(")")]
    return np.array([float(v) for v in inside.split(",")])


class MomentSumsEveryForceLoadTests(unittest.TestCase):
    def test_u1_plain_plus_eccentric_balances(self):
        text = run(U1_REACTIONS, u1_loads())
        self.assertIn("MOMENT BALANCED", text)
        self.assertNotIn("DOES NOT BALANCE", text)
        np.testing.assert_allclose(vec_after(text, "Applied moment"), (-5, 20, -8), atol=1e-9)
        np.testing.assert_allclose(vec_after(text, "Reaction moment"), (5, -20, 8), atol=1e-9)

    def test_applied_moment_function_u1_and_u4(self):
        total, ecc = eq.applied_moment_about_origin(u1_loads())
        self.assertTrue(ecc)
        np.testing.assert_allclose(total, (-5, 20, -8), atol=1e-9)
        # U4: identical vectors, one plain and one eccentric
        loads = [ec.force_load((0.0, 0.0, -10.0), POS1),
                 ec.force_load((0.0, 0.0, -10.0), POS2, offset=(0.0, 0.2, 0.0))]
        total, _ = eq.applied_moment_about_origin(loads)
        np.testing.assert_allclose(total, (-12, 40, 0), atol=1e-9)
        reactions = {1: (40.0, 0.0, 4.0), 2: (-40.0, 0.0, 4.0), 3: (0.0, 0.0, 6.0), 4: (0.0, 0.0, 6.0)}
        text = run(reactions, loads)
        self.assertIn("MOMENT BALANCED", text)
        self.assertNotIn("DOES NOT BALANCE", text)
        np.testing.assert_allclose(vec_after(text, "Applied moment"), (-12, 40, 0), atol=1e-9)

    def test_df1_moment_only_failure_is_caught(self):
        bad = dict(U1_REACTIONS)
        bad[1] = (18.0, 1.0, 1.5)
        bad[2] = (-10.0, 1.0, 1.5)           # sum fx still 0: force balances, moment does not
        text = run(bad, u1_loads())
        self.assertIn("*** MOMENT DOES NOT BALANCE ***", text)
        self.assertIn("  BALANCED - residual", text)     # the force verdict
        np.testing.assert_allclose(vec_after(text, "Moment residual"), (0, 10, 0), atol=1e-9)
        self.assertTrue(eq.equilibrium_failed(text))

    def test_eccentric_load_with_plain_force_lacking_pilot_position_is_refused(self):
        loads = u1_loads()
        del loads[1]["pilot_position"]
        with self.assertRaises(PipelineError) as ctx:
            run(U1_REACTIONS, loads)
        self.assertIn("pilot_position", str(ctx.exception))
        self.assertIn("LOAD_FACE", str(ctx.exception))

    def test_hex_solve_benchmark_shaped_call_is_unchanged(self):
        # config loads: no pilot_position, no offset; parsed without coordinates (as tools/
        # hex_solve_benchmark.py and test_exit_codes pass them): no moment check, no raise
        loads = [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -10.0, 0.0]}]
        parsed = ec.parsed_with_forces(ec.spread((0.0, 10.0, 0.0)))
        del parsed["coordinates"]
        text = run(None, loads, parsed=parsed)
        golden = eq.check_equilibrium(ec.parsed_with_forces(ec.spread((0.0, 10.0, 0.0))),
                                      ec.NODE_SETS, ec.CONSTRAINTS, [ec.force_load((0.0, -10.0, 0.0))],
                                      ec.TAGS)
        self.assertEqual(text, golden)
        self.assertNotIn("moment", text.lower())


class UnknownAndMalformedLoadTests(unittest.TestCase):
    def test_u2_unknown_kind_refused_in_both_entry_points(self):
        loads = u1_loads() + [{"target": "LOAD_FACE", "type": "torque", "vector": [0, 0, 1]}]
        with self.assertRaises(PipelineError) as ctx:
            eq.applied_resultant(loads, ec.TAGS)
        self.assertIn("torque", str(ctx.exception))
        with self.assertRaises(PipelineError) as ctx:
            run(U1_REACTIONS, loads)
        self.assertIn("torque", str(ctx.exception))
        self.assertNotIn("could not be determined", str(ctx.exception))

    def test_empty_type_refused_force_and_missing_type_accepted(self):
        vec = [0.0, -4.0, 0.0]
        with self.assertRaises(PipelineError):
            eq.applied_resultant([{"target": "L", "type": "", "vector": vec}], ec.TAGS)
        for entry in ({"target": "L", "type": "Force", "vector": vec}, {"target": "L", "vector": vec}):
            total, how = eq.applied_resultant([entry], ec.TAGS)
            self.assertEqual(how, "exact")
            np.testing.assert_allclose(total, vec)

    def test_malformed_entries_name_the_key(self):
        with self.assertRaises(PipelineError) as ctx:
            eq.applied_resultant([{"target": "L", "type": "force"}], ec.TAGS)
        self.assertIn("'vector'", str(ctx.exception))
        with self.assertRaises(PipelineError) as ctx:
            eq.applied_resultant([{"target": "LOAD_FACE", "type": "pressure"}], ec.TAGS)
        self.assertIn("magnitude", str(ctx.exception))


class ReactionMomentCountsEachNodeDofOnceTests(unittest.TestCase):
    EDGE = {"target": "EDGE_Z1", "dof": [1]}

    def node_sets(self):
        return {**ec.NODE_SETS, "EDGE_Z1": [2, 4]}

    def test_u3_overlapping_entries_before_and_after(self):
        parsed = ec.parsed_with_forces(U1_REACTIONS)
        for constraints in ([ec.CONSTRAINTS[0], self.EDGE], [self.EDGE, ec.CONSTRAINTS[0]]):
            moment = eq.reaction_moment_about_origin(parsed, self.node_sets(), constraints)
            np.testing.assert_allclose(moment, (5, -20, 8), atol=1e-9)

    def test_u3_through_check_equilibrium_with_the_held_mask(self):
        text = run(U1_REACTIONS, u1_loads(), self.node_sets(), [ec.CONSTRAINTS[0], self.EDGE])
        np.testing.assert_allclose(vec_after(text, "Reaction moment"), (5, -20, 8), atol=1e-9)
        self.assertIn("MOMENT BALANCED", text)

    def test_p8_missing_coordinates_is_an_error_not_zero(self):
        parsed = ec.parsed_with_forces(U1_REACTIONS)
        del parsed["coordinates"]
        with self.assertRaises(PipelineError):
            eq.reaction_moment_about_origin(parsed, ec.NODE_SETS, ec.CONSTRAINTS)
        with self.assertRaises(PipelineError):
            run(None, u1_loads(), parsed=parsed)


class PressureWithEccentricForceTests(unittest.TestCase):
    PRESSURE = {"target": "LOAD_FACE", "type": "pressure", "magnitude": 2.0}     # builder shape

    def loads(self):
        return [self.PRESSURE, ec.force_load((0.0, 0.0, -10.0), POS2, offset=(0.0, 0.2, 0.0))]

    def text(self):
        return run({n: (0.0, 0.0, 2.5) for n in ec.FIXED}, self.loads())

    def test_p7_no_moment_verdict_and_a_visible_line(self):
        text = self.text()
        self.assertIn("Moment check: not done", text)
        self.assertNotIn("MOMENT BALANCED", text)
        self.assertNotIn("MOMENT DOES NOT BALANCE", text)
        self.assertNotIn("Applied moment", text)

    def test_p7_force_block_equals_the_same_input_without_the_moment_part(self):
        text = self.text()
        force_block = text.split("\nMoment check: not done")[0]
        self.assertTrue(force_block.startswith("\nEQUILIBRIUM"))
        self.assertIn("magnitude only", force_block)

    def test_p10_report_writer_shows_the_not_checked_line(self):
        section = report_writer._parse_equilibrium_moment(self.text())
        self.assertEqual(section["narrative"]["headline"], "Moment not checked")
        self.assertIn("not done", section["narrative"]["detail"])
        self.assertIsNone(section["data"]["passed"])
        html_text = report_writer._html_checks({"equilibrium_moment": section})
        self.assertIn("Moment not checked", html_text)
        self.assertIn("WARN", html_text)

    def test_p10_balanced_text_still_parses_as_balanced(self):
        section = report_writer._parse_equilibrium_moment(run(U1_REACTIONS, u1_loads()))
        self.assertIs(section["data"]["passed"], True)
        self.assertTrue(section["narrative"]["headline"].startswith("MOMENT BALANCED"))
        np.testing.assert_allclose(section["data"]["applied_moment_Nmm"], (-5, 20, -8))


if __name__ == "__main__":
    unittest.main()
