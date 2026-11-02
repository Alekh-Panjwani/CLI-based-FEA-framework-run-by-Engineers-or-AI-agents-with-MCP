"""
Tests for the two self-weight validators (L1.2 Session B, chunk B1):
hanging_bar_self_weight and cantilever_self_weight in postprocessing/validation.py.

The "parsed results" are SYNTHETIC: a 400 x 20 x 20 mm bar on a regular grid with
fields written from the closed forms (no solver). The expected values here are
computed in the tests from the formulas, not by calling the validators' own code.
What a pass here shows is that the validators compute what they say on data of a
known answer; it is not evidence about a solver result.

POST-HOC: the stress criterion tested here (slab means from one section width past
the clamp, 1%) was written after the per-node readings failed on the clamp end
effect (owner decision 2026-11-02). These tests do not make it a validation.

Run with:
    python -m unittest tests.test_self_weight_validation -v
"""

import copy
import json
import unittest

import numpy as np

from core import pipeline_config as cfg
from core.logging_setup import PipelineError
from postprocessing import equilibrium, validation
from viewing import report_writer

RHO = 7.9e-9
G = 9810.0
E = 200000.0
NU = 0.3
L = 400.0
W = 20.0
H = 20.0
MATERIAL = {"density": RHO, "youngs_modulus": E, "poissons_ratio": NU}
WEIGHT = RHO * G * W * H * L                      # 12.4 N (kN-free: tonne mm/s^2 = N)
I = W * H**3 / 12.0
TIP_EULER = RHO * G * W * H * L**4 / (8.0 * E * I)

XS = np.arange(0.0, 400.0 + 1e-9, 10.0)
YS = (0.0, 20.0)
ZS = (0.0, 20.0)


def make_bar(extents=(L, W, H)):
    """Nodes of a regular grid; returns (node_ids, coordinates)."""
    xs = np.linspace(0.0, extents[0], 41)
    ys = np.linspace(0.0, extents[1], 3)
    zs = np.linspace(0.0, extents[2], 3)
    coords = np.array([[x, y, z] for x in xs for y in ys for z in zs])
    return np.arange(1, len(coords) + 1), coords


def unit(d):
    d = np.asarray(d, float)
    return d / np.linalg.norm(d)


def gravity_meta(direction, clamp_nodes, parsed_ids, scale_weight=1.0, rho=RHO, weight=WEIGHT):
    """Metadata as pygccx_builder._gravity_metadata would give: every clamp node carries an equal
    share of 2% of the weight (an arbitrary but nonzero held-node gravity load)."""
    d = unit(direction)
    share = 0.02 * weight / len(clamp_nodes)
    return {
        "direction": list(d), "g": G, "rho": rho, "volume": W * H * L,
        "centroid": [L / 2, W / 2, H / 2],
        "weight": list(scale_weight * weight * d),
        "constrained_node_loads": {str(int(n)): list(share * d) for n in clamp_nodes},
    }


def build_case(direction, clamp_axis_plane=0.0, stress_scale=1.0, reaction_scale=1.0,
               disp_scale=1.0, extents=(L, W, H), constraints_dofs=(1, 2, 3), clamp_at="low"):
    """A synthetic hanging-bar / cantilever result. Returns (parsed, node_sets, spec)."""
    ids, coords = make_bar(extents)
    d = unit(direction)
    axis = int(np.argmax(extents))
    length = extents[axis]
    clamp_value = 0.0 if clamp_at == "low" else length
    tip_value = length - clamp_value
    clamp_nodes = ids[np.isclose(coords[:, axis], clamp_value)]
    tip_nodes = ids[np.isclose(coords[:, axis], tip_value)]
    weight = RHO * G * extents[0] * extents[1] * extents[2]
    meta = gravity_meta(d, clamp_nodes, ids, weight=weight)
    away = 1.0 if clamp_at == "low" else -1.0

    n = len(ids)
    stress = np.zeros((n, 6))
    # hanging bar: tension rho g (distance from the free end) along the axis, when gravity is axial
    if int(np.argmax(np.abs(d))) == axis:
        stress[:, axis] = stress_scale * RHO * G * (tip_value - coords[:, axis]) * away
    # printed nodal force: the true reaction (-W spread over the clamp node-DOFs) plus the gravity
    # load on each clamp node (what CalculiX prints), only on the held components.
    forces = np.zeros((n, 3))
    share = meta["constrained_node_loads"]
    for node in clamp_nodes:
        row = int(node) - 1
        forces[row] = reaction_scale * (-weight * d / len(clamp_nodes)) + np.array(share[str(int(node))])
    # displacement: a smooth cantilever shape along the gravity direction, tip value = -scale * tip
    disp = np.zeros((n, 3))
    s = np.clip(np.abs(coords[:, axis] - clamp_value) / length, 0, 1)
    tip = disp_scale * TIP_EULER
    disp += np.outer(s**2, d) * tip
    parsed = {"node_ids": ids, "coordinates": coords, "stress": stress, "nodal_force": forces,
              "displacement": disp}
    dofs = list(constraints_dofs)
    node_sets = {"FIXED": [int(x) for x in clamp_nodes], "TIP": [int(x) for x in tip_nodes]}
    spec = {"case": "x", "target": "TIP", "gravity": meta,
            "constraints": [{"target": "FIXED", "dof": dofs}], "loads": []}
    return parsed, node_sets, spec


def hanging(**kwargs):
    direction = kwargs.pop("direction", (1, 0, 0))
    parsed, sets, spec = build_case(direction, **kwargs)
    spec["case"] = "hanging_bar_self_weight"
    return parsed, sets, spec


def cantilever(**kwargs):
    direction = kwargs.pop("direction", (0, -1, 0))
    parsed, sets, spec = build_case(direction, **kwargs)
    spec["case"] = "cantilever_self_weight"
    return parsed, sets, spec


def run_hanging(parsed, sets, spec, material=MATERIAL):
    return validation.validate_hanging_bar_self_weight(parsed, sets, spec, material)


def run_cantilever(parsed, sets, spec, material=MATERIAL):
    return validation.validate_cantilever_self_weight(parsed, sets, spec, material)


class HangingBarTests(unittest.TestCase):
    def test_exact_synthetic_result_passes_both_gating_quantities(self):
        result = run_hanging(*hanging())
        self.assertEqual(result.status, "PASS")
        self.assertTrue(result.passed)
        self.assertEqual(len(result.gating), 2)
        reaction, stress = result.checks
        self.assertAlmostEqual(reaction.simulated, -WEIGHT, places=9)
        self.assertAlmostEqual(reaction.expected, -WEIGHT, places=9)
        self.assertLess(reaction.relative_error, 1e-12)
        self.assertEqual(len(result.slabs), 17)            # 20..360 mm in 20 mm slabs
        self.assertEqual(result.slabs[0]["from_mm"], 20.0)
        self.assertEqual(result.slabs[-1]["to_mm"], 360.0)
        self.assertLess(abs(stress.relative_error), 1e-9)

    def test_scaled_by_point_nine_fails_both(self):
        # the deliberate-failure twin of the passing case above (a 10% error, far outside 1%)
        result = run_hanging(*hanging(stress_scale=0.9, reaction_scale=0.9))
        self.assertEqual(result.status, "FAIL")
        self.assertFalse(result.passed)
        self.assertFalse(result.checks[0].passed)
        self.assertFalse(result.checks[1].passed)
        self.assertAlmostEqual(result.checks[0].relative_error, 0.1, places=6)

    def test_reaction_alone_wrong_fails_and_stress_alone_wrong_fails(self):
        self.assertEqual(run_hanging(*hanging(reaction_scale=0.9)).status, "FAIL")
        self.assertEqual(run_hanging(*hanging(stress_scale=0.9)).status, "FAIL")

    def test_reversed_sign_fails(self):
        # BC-2: a solver that applied the body force the wrong way gives the reaction +W and a
        # compressive stress; the config still says gravity points away from the clamp.
        result = run_hanging(*hanging(stress_scale=-1.0, reaction_scale=-1.0))
        self.assertEqual(result.status, "FAIL")
        self.assertGreater(result.checks[0].simulated, 0.0)         # +W where -W is expected
        self.assertAlmostEqual(result.checks[0].relative_error, 2.0, places=6)
        self.assertAlmostEqual(result.checks[1].relative_error, -2.0, places=6)

    def test_clamp_end_effect_inside_the_first_section_width_does_not_gate(self):
        parsed, sets, spec = hanging()
        near = parsed["coordinates"][:, 0] < 20.0 - 1e-6
        parsed["stress"][near, 0] *= 1.08                   # an 8% clamp end effect, as on the tet mesh
        self.assertEqual(run_hanging(parsed, sets, spec).status, "PASS")

    def test_the_slab_boundaries_are_half_open_and_cover_20_to_360(self):
        # nodes at x = 20 belong to the first slab, nodes at x = 380 to none
        parsed, sets, spec = hanging()
        for x, expect in ((20.0, "FAIL"), (40.0, "FAIL"), (350.0, "FAIL"), (380.0, "PASS"), (10.0, "PASS")):
            with self.subTest(x=x):
                p = copy.deepcopy(parsed)
                p["stress"][np.isclose(p["coordinates"][:, 0], x), 0] *= 1.5
                self.assertEqual(run_hanging(p, sets, spec).status, expect)

    def test_a_two_percent_error_in_one_slab_fails_the_slab_gate(self):
        parsed, sets, spec = hanging()
        parsed["stress"][(parsed["coordinates"][:, 0] > 99) & (parsed["coordinates"][:, 0] < 121), 0] *= 1.02
        result = run_hanging(parsed, sets, spec)
        self.assertEqual(result.status, "FAIL")
        self.assertTrue(result.checks[0].passed)                # reaction still fine
        self.assertFalse(result.checks[1].passed)

    def test_clamp_at_the_high_end_with_gravity_toward_minus_x(self):
        result = run_hanging(*hanging(direction=(-1, 0, 0), clamp_at="high"))
        self.assertEqual(result.status, "PASS")

    def test_long_axis_comes_from_the_coordinates_not_from_x(self):
        # the same bar laid along y, gravity +y
        ids, coords = make_bar()
        swapped = coords[:, [1, 0, 2]]
        parsed, sets, spec = hanging(direction=(1, 0, 0))
        parsed = copy.deepcopy(parsed)
        parsed["coordinates"] = swapped
        parsed["stress"] = parsed["stress"][:, [1, 0, 2, 3, 4, 5]]
        parsed["nodal_force"] = parsed["nodal_force"][:, [1, 0, 2]]
        spec = copy.deepcopy(spec)
        meta = spec["gravity"]
        for key in ("direction", "weight"):
            meta[key] = [meta[key][1], meta[key][0], meta[key][2]]
        meta["constrained_node_loads"] = {k: [v[1], v[0], v[2]] for k, v in meta["constrained_node_loads"].items()}
        spec["constraints"] = [{"target": "FIXED", "dof": [2, 1, 3]}]
        result = run_hanging(parsed, sets, spec)
        self.assertEqual(result.status, "PASS")
        self.assertEqual(result.geometry["long_axis"], "y")

    def test_single_dof_clamp_uses_the_held_node_dof_correction(self):
        # only the axial DOF held at the clamp: the correction acts on that DOF only. The printed force
        # on the unheld DOFs is junk and must not enter.
        parsed, sets, spec = hanging(constraints_dofs=(1,))
        parsed["nodal_force"][:, 1:] += 3.0
        result = run_hanging(parsed, sets, spec)
        self.assertEqual(result.status, "PASS")

    def test_reaction_comes_from_the_shared_helper(self):
        parsed, sets, spec = hanging()
        held = equilibrium.constrained_reaction(parsed, sets, spec["constraints"], spec["gravity"])
        np.testing.assert_allclose(held.reaction_for_balance, [-WEIGHT, 0, 0], atol=1e-9)
        self.assertEqual(run_hanging(parsed, sets, spec).checks[0].simulated,
                         float(np.dot(held.reaction_for_balance, [1, 0, 0])))

    def test_gravity_slightly_off_axis_within_one_degree_is_accepted(self):
        direction = (1.0, 0.0, 0.01)                        # 0.57 degree
        parsed, sets, spec = hanging(direction=direction)
        self.assertEqual(run_hanging(parsed, sets, spec).checks[0].passed, True)


class HangingBarRefusalTests(unittest.TestCase):
    def assertRefused(self, parsed, sets, spec, text, material=MATERIAL, post_solve=True):
        with self.assertRaises(PipelineError) as ctx:
            run_hanging(parsed, sets, spec, material)
        self.assertIn(text, str(ctx.exception))
        if post_solve:
            self.assertIn("refused after the solve", str(ctx.exception))

    def test_gravity_transverse_to_the_long_axis_is_refused(self):
        self.assertRefused(*hanging(direction=(0, -1, 0)), "needs gravity along the long axis")

    def test_oblique_gravity_is_refused(self):
        self.assertRefused(*hanging(direction=(1, 0.1, 0)), "not within 1 degree of a coordinate axis")

    def test_gravity_toward_the_clamp_is_refused(self):
        self.assertRefused(*hanging(direction=(-1, 0, 0)), "gravity points toward the clamp")

    def test_ambiguous_extents_are_refused(self):
        self.assertRefused(*hanging(extents=(100.0, 98.0, 20.0)), "ambiguous")

    def test_clamp_not_at_an_end_is_refused(self):
        parsed, sets, spec = hanging()
        sets["FIXED"] = [int(n) for n in parsed["node_ids"][np.isclose(parsed["coordinates"][:, 0], 200.0)]]
        self.assertRefused(parsed, sets, spec, "not at an end of the part")

    def test_no_node_held_along_the_axis_is_refused(self):
        self.assertRefused(*hanging(constraints_dofs=(2, 3)), "no node is held along the long axis")

    def test_no_gravity_in_the_spec_is_refused(self):
        parsed, sets, spec = hanging()
        del spec["gravity"]
        with self.assertRaises(PipelineError) as ctx:
            run_hanging(parsed, sets, spec)
        self.assertIn("'gravity'", str(ctx.exception))

    def test_loads_present_is_refused(self):
        parsed, sets, spec = hanging()
        spec["loads"] = [{"target": "TIP", "type": "force", "vector": [0, 1, 0]}]
        with self.assertRaises(PipelineError) as ctx:
            run_hanging(parsed, sets, spec)
        self.assertIn("no LOADS", str(ctx.exception))

    def test_material_without_density_is_refused(self):
        material = {k: v for k, v in MATERIAL.items() if k != "density"}
        with self.assertRaises(PipelineError) as ctx:
            run_hanging(*hanging(), material=material)
        self.assertIn("density", str(ctx.exception))

    def test_density_that_differs_from_the_metadata_is_refused(self):
        with self.assertRaises(PipelineError) as ctx:
            run_hanging(*hanging(), material=dict(MATERIAL, density=RHO * 1.1))
        self.assertIn("differs from the material's density", str(ctx.exception))

    def test_bar_too_short_for_the_slabs_is_refused(self):
        parsed, sets, spec = hanging(extents=(30.0, 20.0, 20.0))
        self.assertRefused(parsed, sets, spec, "too short for the stress slabs")

    def test_missing_stress_is_refused(self):
        parsed, sets, spec = hanging()
        del parsed["stress"]
        with self.assertRaises(PipelineError):
            run_hanging(parsed, sets, spec)


class CantileverTests(unittest.TestCase):
    def test_exact_synthetic_result_passes(self):
        result = run_cantilever(*cantilever())
        self.assertEqual(result.status, "PASS")
        gate, shear = result.checks
        self.assertTrue(gate.gates)
        self.assertFalse(shear.gates)
        self.assertAlmostEqual(gate.simulated, TIP_EULER, places=9)
        self.assertAlmostEqual(gate.expected, TIP_EULER, places=12)
        # shear-corrected is reported, larger than Euler-Bernoulli, and the tip is 0.5% below it
        self.assertGreater(shear.expected, gate.expected)

    def test_expected_value_is_the_independent_formula(self):
        # rho g A L^4 / (8 E I), written here, vs the validator's expected (via cantilever_udl_tip_deflection)
        result = run_cantilever(*cantilever())
        self.assertAlmostEqual(result.checks[0].expected / (RHO * G * W * H * L**4 / (8 * E * W * H**3 / 12)),
                               1.0, places=12)

    def test_scaled_by_point_nine_fails(self):
        result = run_cantilever(*cantilever(disp_scale=0.9))
        self.assertEqual(result.status, "FAIL")
        self.assertAlmostEqual(result.checks[0].relative_error, -0.1, places=6)

    def test_reversed_sign_fails(self):
        result = run_cantilever(*cantilever(disp_scale=-1.0))
        self.assertEqual(result.status, "FAIL")
        self.assertLess(result.checks[0].simulated, 0.0)
        self.assertAlmostEqual(result.checks[0].relative_error, -2.0, places=6)

    def test_shear_corrected_does_not_gate(self):
        # a tip exactly at the shear-corrected value is 0.5% above Euler: still passes the EB gate
        _, shear = run_cantilever(*cantilever()).checks
        parsed, sets, spec = cantilever(disp_scale=shear.expected / TIP_EULER)
        result = run_cantilever(parsed, sets, spec)
        self.assertEqual(result.status, "PASS")
        self.assertLess(abs(result.checks[1].relative_error), 1e-9)

    def test_gravity_along_z_uses_the_other_extent_as_height(self):
        result = run_cantilever(*cantilever(direction=(0, 0, -1), extents=(L, 20.0, 20.0)))
        self.assertEqual(result.status, "PASS")
        # a rectangular section: height along gravity, width the other
        parsed, sets, spec = cantilever(direction=(0, -1, 0), extents=(L, 10.0, 30.0))
        result = run_cantilever(parsed, sets, spec)
        self.assertEqual(result.geometry["height_mm"], 10.0)
        self.assertEqual(result.geometry["width_mm"], 30.0)

    def test_tip_is_the_unweighted_node_mean(self):
        parsed, sets, spec = cantilever()
        tip_rows = [n - 1 for n in sets["TIP"]]
        parsed["displacement"][tip_rows[0]] += np.array([0.0, -0.001, 0.0])
        mean_before = np.mean(parsed["displacement"][tip_rows] @ np.array([0, -1.0, 0]))
        result = run_cantilever(parsed, sets, spec)
        self.assertAlmostEqual(result.checks[0].simulated, mean_before, places=12)

    def test_report_asks_for_no_gating_on_the_reported_value(self):
        text = run_cantilever(*cantilever(disp_scale=1.003)).report()
        self.assertIn("Reported only", text)
        self.assertIn("does not gate", text)


class CantileverRefusalTests(unittest.TestCase):
    def assertRefused(self, parsed, sets, spec, text, post_solve=True):
        with self.assertRaises(PipelineError) as ctx:
            run_cantilever(parsed, sets, spec)
        self.assertIn(text, str(ctx.exception))
        if post_solve:
            self.assertIn("refused after the solve", str(ctx.exception))

    def test_gravity_along_the_long_axis_is_refused(self):
        self.assertRefused(*cantilever(direction=(1, 0, 0)), "perpendicular to the long axis")

    def test_oblique_gravity_is_refused(self):
        self.assertRefused(*cantilever(direction=(0, -1, 0.1)), "not within 1 degree of a coordinate axis")

    def test_ambiguous_extents_are_refused(self):
        self.assertRefused(*cantilever(extents=(100.0, 98.0, 20.0)), "ambiguous")

    def test_tip_tag_at_the_clamp_end_is_refused(self):
        parsed, sets, spec = cantilever()
        spec["target"] = "FIXED"
        self.assertRefused(parsed, sets, spec, "not at the end opposite the clamp")

    def test_missing_or_unknown_tip_tag_is_refused(self):
        parsed, sets, spec = cantilever()
        spec["target"] = "NOPE"
        with self.assertRaises(PipelineError) as ctx:
            run_cantilever(parsed, sets, spec)
        self.assertIn("tip tag", str(ctx.exception))
        spec["target"] = None
        with self.assertRaises(PipelineError):
            run_cantilever(parsed, sets, spec)

    def test_no_gravity_loads_present_and_no_density_are_refused(self):
        parsed, sets, spec = cantilever()
        bad = copy.deepcopy(spec)
        del bad["gravity"]
        with self.assertRaises(PipelineError):
            run_cantilever(parsed, sets, bad)
        bad = copy.deepcopy(spec)
        bad["loads"] = [{"target": "TIP", "type": "pressure", "magnitude": 1.0}]
        with self.assertRaises(PipelineError):
            run_cantilever(parsed, sets, bad)
        with self.assertRaises(PipelineError):
            run_cantilever(parsed, sets, spec, {k: v for k, v in MATERIAL.items() if k != "density"})

    def test_no_node_held_along_the_axis_is_refused(self):
        self.assertRefused(*cantilever(constraints_dofs=(2, 3)), "no node is held along the long axis")


class ResultShapeTests(unittest.TestCase):
    """The explicit status field, the text shape read by report_writer, and keys that the
    config_patch pairing rules would misread."""

    def test_as_data_carries_an_explicit_status_and_is_json(self):
        for result, status in ((run_hanging(*hanging()), "PASS"),
                               (run_hanging(*hanging(stress_scale=0.9)), "FAIL"),
                               (run_cantilever(*cantilever()), "PASS"),
                               (run_cantilever(*cantilever(disp_scale=0.9)), "FAIL")):
            data = result.as_data()
            self.assertEqual(data["status"], status)
            self.assertEqual(data["passed"], status == "PASS")
            json.dumps(data)                               # plain types only
            for forbidden in ("force", "direction", "pressure"):
                self.assertNotIn(forbidden, data)
            self.assertTrue(all("within_tolerance" in c for c in data["checks"]))

    def test_the_hanging_bar_data_marks_the_stress_criterion_post_hoc(self):
        data = run_hanging(*hanging()).as_data()
        self.assertTrue(data["post_hoc_stress_criterion"])
        self.assertEqual(len(data["stress_slabs"]), 17)
        self.assertFalse(run_cantilever(*cantilever()).as_data()["post_hoc_stress_criterion"])

    def test_text_says_post_hoc_and_direction_only_where_it_applies(self):
        text = run_hanging(*hanging()).report()
        self.assertIn("POST-HOC", text)
        self.assertIn("DIRECTION ONLY", text)
        self.assertNotIn("validated'", text.replace("'validated'", ""))   # never claims validated
        self.assertIn("PROVISIONAL", run_cantilever(*cantilever()).report())

    # --- golden: what report_writer._parse_validation reads out of the text
    def test_golden_parse_of_a_passing_hanging_bar(self):
        parsed = report_writer._parse_validation(run_hanging(*hanging()).report())
        data = parsed["data"]
        self.assertEqual(data["case"], "hanging_bar_self_weight")
        self.assertTrue(data["passed"])
        self.assertEqual(data["tolerance_percent"], 0.1)
        self.assertAlmostEqual(data["simulated"], -WEIGHT, places=4)
        self.assertEqual(data["quantity"].split(" (")[0], "corrected end reaction along gravity")
        self.assertEqual(parsed["narrative"]["headline"], "hanging_bar_self_weight: PASS")
        # the second block (the stress slabs) is in the detail text
        self.assertIn("slab-mean axial stress", parsed["narrative"]["detail"])
        self.assertIn("Overall status     : PASS", parsed["narrative"]["detail"])

    def test_a_failing_second_quantity_still_gives_a_fail_banner(self):
        # only the stress is wrong; the FAILING block is written first, so the parse sees FAIL
        text = run_hanging(*hanging(stress_scale=0.9)).report()
        parsed = report_writer._parse_validation(text)
        self.assertIs(parsed["data"]["passed"], False)
        self.assertEqual(parsed["data"]["tolerance_percent"], 1.0)
        self.assertEqual(parsed["narrative"]["headline"], "hanging_bar_self_weight: FAIL")
        self.assertIn("slab-mean axial stress", parsed["data"]["quantity"])
        # and only the reaction wrong
        parsed = report_writer._parse_validation(run_hanging(*hanging(reaction_scale=0.9)).report())
        self.assertIs(parsed["data"]["passed"], False)
        self.assertIn("corrected end reaction", parsed["data"]["quantity"])

    def test_golden_parse_of_the_cantilever(self):
        text = run_cantilever(*cantilever()).report()
        parsed = report_writer._parse_validation(text)
        self.assertEqual(parsed["data"]["case"], "cantilever_self_weight")
        self.assertTrue(parsed["data"]["passed"])
        self.assertEqual(parsed["data"]["tolerance_percent"], 1.0)
        self.assertAlmostEqual(parsed["data"]["simulated"], TIP_EULER, places=4)
        parsed = report_writer._parse_validation(run_cantilever(*cantilever(disp_scale=-1)).report())
        self.assertIs(parsed["data"]["passed"], False)

    def test_golden_text_shape(self):
        # the exact line labels one Case/Quantity/Simulated/Tolerance/Result block uses
        lines = run_cantilever(*cantilever()).report().splitlines()
        self.assertEqual(lines[0], "ANALYTICAL VALIDATION (self-weight)")
        labels = [line.split(":")[0].strip() for line in lines[2:8]]
        self.assertEqual(labels, ["Case", "Quantity", "Simulated", "Expected", "Tolerance", "Basis"])
        self.assertTrue(lines[8].startswith("Result             : PASS"))

    def test_constants_are_labelled_provisional_in_pipeline_config(self):
        import inspect
        source = inspect.getsource(cfg)
        block = source.split("Self-weight (gravity) validation cases", 1)[1]
        self.assertIn("PROVISIONAL", block)
        for name in ("VALIDATION_SELF_WEIGHT_TIP_REL_TOL", "VALIDATION_SELF_WEIGHT_REACTION_REL_TOL",
                     "VALIDATION_SELF_WEIGHT_STRESS_REL_TOL", "VALIDATION_SELF_WEIGHT_SLAB_START_WIDTHS"):
            self.assertIn(name, block)
        self.assertEqual(cfg.VALIDATION_SELF_WEIGHT_STRESS_REL_TOL, 0.01)


if __name__ == "__main__":
    unittest.main()
