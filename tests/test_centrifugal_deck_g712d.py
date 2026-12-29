"""
G7.1.2.d: the CENTRIF card in the solver input. No mesher and no solver: the decks are written by the
pipeline's own builder on the hand-made meshes of tests/_g712d_decks.py (a 2 x 1.5 x 1 mm box: 6 C3D10
tetrahedra, or one C3D20R brick, and the other element types) and read back as text.

Rows (PLAN.md with its Amendment A, CRITIC_PLAN.md of AGENTS/runs/designer-20261230-0025/G7.1.2.d/):
  C1  tet and hex decks of a centrifugal load ALONE (no force): one CENTRIF line in the static step;
      for rpm, Hz and rad/s the omega^2 handed to Dload equals the hand value within 1e-12 relative
      (3000 rpm and 50 Hz: (100 pi)^2 = 98,696.0440108936; 100 rad/s: 10,000) and the deck text is that
      value at 8 significant digits; the axis point (-5, 4, -3) as stored, the direction (0, 3, 4)
      written as the unit (0, 0.6, 0.8); *DENSITY in the material (A3: a swap or a missing
      normalisation shows).
  C2  every type of body_force.SUPPORTED_TYPES builds; C3D8I and a wedge are refused in the words of
      the centrifugal load (never "Gravity"); a material without density is refused, naming the load.
  C3  MUST FAIL: on a modal and on a buckling run the builder raises its own words
      (pygccx_builder.CENTRIFUGAL_STEP_TEXT) before the first keyword, and nothing is written; with the
      rules of G7.1.2.b patched out the guard still fires; with the guard patched out the rule
      (modal_with_centrifugal, buckling_with_centrifugal) fires (A1).
  C4  forces + centrifugal, and gravity + centrifugal (GRAV then CENTRIF on BODY), each write their lines.
  MR-1 centrifugal + nlgeom, + plasticity, + a pressure load, + a prescribed displacement: each refused
      (G7.1.2.b's words), no CENTRIF Dload in any step, no deck.
  C5  the eight golden decks of runs WITHOUT a centrifugal load, on C3D10 and C3D20R (16 files, written
      at the parent commit ca9f657: tests/_g712d_decks.py), equal the decks of this code as text.
  C6  metadata["centrifugal"]: every key of the plan's E6, checked against hand values on the box
      (A4: resultant = rho omega^2 V r(centroid), moment about the origin from the box's second moments
      of volume), and constrained_node_loads keyed by exactly the nodes of the support.

Run with:
    python -m unittest tests.test_centrifugal_deck_g712d -v
"""

import json
import math
import unittest
from unittest import mock

import numpy as np

from core.logging_setup import PipelineError
from solving import analysis_options as ao, body_force, pygccx_builder
from solving.analysis_options import AnalysisOptions, parse_analysis
from solving.centrifugal_options import parse_centrifugal
from solving.gravity_options import parse_gravity
from tests import _g712d_decks as decks
from tests._g712d_decks import (BOX_CENTROID, BOX_SIZE, BOX_VOLUME, DRIVEN, FIXED, FORCE, MATERIAL,
                                NO_DENSITY, PLASTIC, PRESSURE, PUSH, build_deck)
from tests.test_plasticity_solver import StubModel

TET, HEX = "C3D10", "C3D20R"
RHO = MATERIAL["density"]

AXIS_POINT = [-5, 4, -3]
AXIS_DIRECTION = [0, 3, 4]                    # not unit on purpose: written as (0, 0.6, 0.8)
UNIT_AXIS = (0.0, 0.6, 0.8)

# Hand values (PLAN.md C1): 3000 rpm = 50 Hz = 100 pi rad/s.
OMEGA2_100PI = 98696.0440108936
OMEGA2_100 = 10000.0
UNITS = (("rpm", 3000, OMEGA2_100PI, "9.8696044e+04"),
         ("Hz", 50, OMEGA2_100PI, "9.8696044e+04"),
         ("rad/s", 100, OMEGA2_100, "1.0000000e+04"))
POINT_TEXT = "-5.0000000e+00,4.0000000e+00,-3.0000000e+00"
AXIS_TEXT = "0.0000000e+00,6.0000000e-01,8.0000000e-01"

GUARD_WORDS = ("A centrifugal load cannot be written into a {step} step: this version solves a "
               "centrifugal load in a linear static step only. Nothing was written.")

E6_KEYS = {"speed", "unit", "omega_rad_s", "omega_squared", "axis_point", "axis_direction", "rho",
           "element_types", "n_elements", "volume", "mass", "resultant", "moment_about_origin",
           "constrained_node_loads"}


def spin(unit="rpm", speed=3000):
    return parse_centrifugal({"speed": speed, "unit": unit, "axis_point": AXIS_POINT,
                              "axis_direction": AXIS_DIRECTION})


def lines(text):
    return [line.strip() for line in text.splitlines()]


def step_lines(text):
    """The lines from *STEP to *END STEP (one step in every deck here)."""
    found = lines(text)
    start = next(i for i, line in enumerate(found) if line.startswith("*STEP"))
    return found[start:found.index("*END STEP") + 1]


def centrif_lines(text):
    return [line for line in lines(text) if "CENTRIF" in line.upper()]


def data_line(text, card):
    found = lines(text)
    return found[found.index(card) + 1]


def relative(a, b):
    return abs(a - b) / abs(b)


class CentrifCardTests(unittest.TestCase):
    """C1 on tet and hex, the centrifugal load alone (no force: the no-loads refusal does not fire)."""

    def test_c1_each_unit_on_tet_and_hex(self):
        for type_name in (TET, HEX):
            for unit, speed, hand, hand_text in UNITS:
                with self.subTest(type=type_name, unit=unit):
                    deck = build_deck(type_name, centrifugal=spin(unit, speed))
                    self.assertIsNone(deck.error)
                    self.assertEqual(deck.left, ["t.inp"])
                    # the Dload handed to pygccx: one, CENTRIF, unrounded
                    self.assertEqual([name for name, _ in deck.dloads], ["CENTRIF"])
                    params = deck.dloads[0][1]
                    self.assertEqual(len(params), 7)
                    self.assertLessEqual(relative(params[0], hand), 1e-12)
                    self.assertEqual(params[1:4], (-5.0, 4.0, -3.0))
                    for got, want in zip(params[4:], UNIT_AXIS):
                        self.assertLessEqual(abs(got - want), 1e-12)
                    self.assertLessEqual(abs(math.sqrt(sum(c * c for c in params[4:])) - 1.0), 1e-12)
                    # the deck text: one CENTRIF line, in the static step, under *DLOAD
                    self.assertEqual(centrif_lines(deck.text),
                                     [f"BODY,CENTRIF,{hand_text},{POINT_TEXT},{AXIS_TEXT}"])
                    self.assertEqual(format(params[0], ".7e"), hand_text)
                    step = step_lines(deck.text)
                    self.assertEqual(step[0], "*STEP,NLGEOM=NO")
                    at = step.index(centrif_lines(deck.text)[0])
                    self.assertEqual(step[at - 1], "*DLOAD")
                    self.assertLess(step.index("*STATIC"), at)
                    self.assertEqual(data_line(deck.text, "*DENSITY"), "7.8500000e-09,2.9400000e+02")
                    self.assertEqual(data_line(deck.text, "*HEADING"), "FEA_pipeline_linear_static")
                    for word in ("*CLOAD", "*COUPLING", "GRAV", "*FREQUENCY", "*BUCKLE"):
                        self.assertNotIn(word, deck.text)
                    self.assertEqual(lines(deck.text).count("*DLOAD"), 1)

    def test_c1_a_unit_mix_up_gives_another_number(self):
        """The check can fail: 3000 read as Hz, or 100 read as rpm, is not the hand value."""
        wrong = build_deck(HEX, centrifugal=spin("Hz", 3000)).dloads[0][1][0]
        self.assertGreater(relative(wrong, OMEGA2_100PI), 1.0)
        wrong = build_deck(HEX, centrifugal=spin("rpm", 100)).dloads[0][1][0]
        self.assertGreater(relative(wrong, OMEGA2_100), 0.5)

    def test_c1_the_log_names_the_load_and_the_assembled_line_is_unchanged(self):
        with self.assertLogs(pygccx_builder.log, "INFO") as logs:
            build_deck(HEX, centrifugal=spin())
        assembled = [line for line in logs.output if "Model assembled" in line]
        self.assertEqual(len(assembled), 1)
        self.assertIn("Model assembled: linear static, nlgeom off, unit system ", assembled[0])
        spun = [line for line in logs.output if "Load: centrifugal" in line]
        self.assertEqual(len(spun), 1)
        self.assertIn("3000.0 rpm", spun[0])


class ElementTypeTests(unittest.TestCase):
    """C2 (E2, E3)."""

    def test_c2_every_supported_type_builds(self):
        self.assertEqual(set(body_force.SUPPORTED_TYPES), {"C3D4", "C3D10", "C3D8", "C3D8R", "C3D20", "C3D20R"})
        for type_name in body_force.SUPPORTED_TYPES:
            with self.subTest(type=type_name):
                deck = build_deck(type_name, centrifugal=spin())
                self.assertIsNone(deck.error)
                self.assertEqual(deck.left, ["t.inp"])
                self.assertEqual(len(centrif_lines(deck.text)), 1)
                self.assertEqual(deck.metadata["centrifugal"]["element_types"], [type_name])
                self.assertIn(f"*ELEMENT,TYPE={type_name}", lines(deck.text))

    def test_c2_c3d8i_and_the_wedge_are_refused_in_the_words_of_the_centrifugal_load(self):
        for type_name in ("C3D8I", "C3D6"):
            with self.subTest(type=type_name):
                deck = build_deck(type_name, centrifugal=spin())
                self.assertIsInstance(deck.error, PipelineError)
                message = str(deck.error)
                self.assertTrue(message.startswith(
                    f"The centrifugal load cannot be applied to element type '{type_name}'"), message)
                self.assertIn("Refusing rather than approximating", message)
                self.assertNotIn("Gravity", message)
                self.assertEqual((deck.left, deck.dloads, deck.steps, deck.keywords), ([], [], 0, 0))

    def test_c2_the_twin_without_the_load_builds_on_c3d8i(self):
        """The refusal is the load's: C3D8I with a force and no centrifugal load still builds."""
        deck = build_deck("C3D8I", loads=[FORCE])
        self.assertIsNone(deck.error)
        self.assertNotIn("*DENSITY", deck.text)

    def test_c2_a_material_without_density_is_refused_naming_the_load(self):
        for type_name in (TET, HEX):
            deck = build_deck(type_name, material=NO_DENSITY, centrifugal=spin())
            self.assertIsInstance(deck.error, PipelineError)
            message = str(deck.error)
            self.assertTrue(message.startswith("The centrifugal load needs the material's density: "), message)
            self.assertIn("has no density", message)
            self.assertEqual((deck.left, deck.steps, deck.keywords), ([], 0, 0))


class MustFailTests(unittest.TestCase):
    """C3 (A1): the builder's own guard on a frequency and a buckle step, then the rules of G7.1.2.b."""

    CASES = (({"type": "modal", "modes": 5}, (), "frequency"),
             ({"type": "buckling", "modes": 3}, (PUSH,), "buckling"))

    def check_nothing_written(self, deck):
        self.assertEqual(deck.left, [])
        self.assertEqual(deck.text, "")
        self.assertEqual(deck.dloads, [])
        self.assertEqual((deck.steps, deck.keywords), (0, 0))

    def test_c3_the_guard_words_on_a_modal_and_a_buckling_run(self):
        for spec, loads, step in self.CASES:
            for type_name in (TET, HEX):
                with self.subTest(type=type_name, step=step):
                    deck = build_deck(type_name, analysis=parse_analysis(spec), loads=loads,
                                      centrifugal=spin())
                    self.assertIsInstance(deck.error, PipelineError)
                    self.assertEqual(str(deck.error), GUARD_WORDS.format(step=step))
                    self.assertEqual(pygccx_builder.CENTRIFUGAL_STEP_TEXT.format(step=step), str(deck.error))
                    self.check_nothing_written(deck)

    def test_c3_the_guard_fires_before_the_first_keyword(self):
        for spec, loads, step in self.CASES:
            with self.assertRaises(PipelineError) as ctx:
                pygccx_builder.build_model(StubModel(), MATERIAL, [FIXED], list(loads), face_centroids={},
                                           analysis=parse_analysis(spec), centrifugal=spin())
            self.assertEqual(str(ctx.exception), GUARD_WORDS.format(step=step))

    def test_c3_the_guard_fires_with_the_rules_patched_out(self):
        with mock.patch.object(pygccx_builder, "analysis_problems", return_value=[]), \
                mock.patch.object(pygccx_builder, "modal_problems", return_value=[]), \
                mock.patch.object(pygccx_builder, "buckling_problems", return_value=[]), \
                mock.patch.object(pygccx_builder, "refuse_unsupported", return_value=None):
            for spec, loads, step in self.CASES:
                for type_name in (TET, HEX):
                    with self.subTest(type=type_name, step=step):
                        deck = build_deck(type_name, analysis=parse_analysis(spec), loads=loads,
                                          centrifugal=spin())
                        self.assertEqual(str(deck.error), GUARD_WORDS.format(step=step))
                        self.check_nothing_written(deck)

    def test_c3_the_rule_fires_with_the_guard_patched_out(self):
        expected = {
            "frequency": [m for b, m in ao.modal_problems(
                constraints=[FIXED], loads=[], symmetry_plane=None, gravity_present=False, validation=None,
                material_name=MATERIAL["name"], has_density=True, is_plastic=False,
                centrifugal_present=True)],
            "buckling": [m for b, m in ao.buckling_problems(
                constraints=[FIXED], loads=[PUSH], symmetry_plane=None, gravity_present=False,
                validation=None, material_name=MATERIAL["name"], is_plastic=False,
                centrifugal_present=True)],
        }
        self.assertTrue(expected["frequency"][0].startswith("A modal analysis with a centrifugal load"))
        self.assertTrue(expected["buckling"][0].startswith("A centrifugal load cannot be part of a buckling run"))
        with mock.patch.object(pygccx_builder, "_refuse_centrifugal_step", return_value=None):
            for spec, loads, step in self.CASES:
                for type_name in (TET, HEX):
                    with self.subTest(type=type_name, step=step):
                        deck = build_deck(type_name, analysis=parse_analysis(spec), loads=loads,
                                          centrifugal=spin())
                        self.assertIsInstance(deck.error, PipelineError)
                        self.assertEqual([str(deck.error)], expected[step])
                        self.check_nothing_written(deck)


class CombinationTests(unittest.TestCase):
    """C4 (E5): the combinations G7.1.2.b allows, each writing its own lines."""

    def test_c4_forces_and_the_centrifugal_load(self):
        for type_name in (TET, HEX):
            with self.subTest(type=type_name):
                deck = build_deck(type_name, loads=[FORCE], centrifugal=spin())
                self.assertIsNone(deck.error)
                step = step_lines(deck.text)
                pilot = deck.metadata["pilot_nodes"]["LOAD_FACE"]
                self.assertIn(f"{pilot},2,-5.0000000e+02", step)
                centrif = f"BODY,CENTRIF,9.8696044e+04,{POINT_TEXT},{AXIS_TEXT}"
                self.assertEqual(centrif_lines(deck.text), [centrif])
                self.assertLess(step.index(centrif), step.index("*CLOAD"))
                self.assertEqual([load["target"] for load in deck.metadata["loads"]], ["LOAD_FACE"])
                self.assertNotIn(str(pilot), deck.metadata["centrifugal"]["constrained_node_loads"])

    def test_c4_gravity_and_the_centrifugal_load_on_the_same_set(self):
        gravity = parse_gravity({"direction": [0, -1, 0]})
        for type_name in (TET, HEX):
            with self.subTest(type=type_name):
                deck = build_deck(type_name, gravity=gravity, centrifugal=spin())
                self.assertIsNone(deck.error)
                body_lines = [line for line in step_lines(deck.text) if line.startswith("BODY,")]
                self.assertEqual(body_lines, [
                    "BODY,GRAV,9.8100000e+03,0.0000000e+00,-1.0000000e+00,0.0000000e+00",
                    f"BODY,CENTRIF,9.8696044e+04,{POINT_TEXT},{AXIS_TEXT}"])
                self.assertEqual([name for name, _ in deck.dloads], ["GRAV", "CENTRIF"])
                # the line after the first *DLOAD stays the GRAV line (test_gravity_builder.py:86-89)
                self.assertTrue(data_line(deck.text, "*DLOAD").startswith("BODY,GRAV,"))
                self.assertEqual(lines(deck.text).count("*DENSITY"), 1)
                # metadata["gravity"] keeps its shape beside metadata["centrifugal"]
                alone = build_deck(type_name, gravity=gravity, loads=[FORCE])
                self.assertEqual(set(deck.metadata["gravity"]), set(alone.metadata["gravity"]))
                self.assertEqual(deck.metadata["gravity"]["weight"], alone.metadata["gravity"]["weight"])
                self.assertEqual(set(deck.metadata["centrifugal"]), E6_KEYS)


class RefusedCombinationTests(unittest.TestCase):
    """MR-1 of CRITIC_PLAN.md: the centrifugal value reaches G7.1.2.b's rules through the builder's
    scope check, so none of these builds and no CENTRIF Dload stands in a step."""

    def test_mr1_each_combination_is_refused_on_tet_and_hex(self):
        cases = (
            ("nlgeom", {"analysis": AnalysisOptions(nlgeom=True), "loads": [FORCE]},
             "A centrifugal load is not validated with large deflection (nlgeom)"),
            ("plasticity", {"analysis": AnalysisOptions(plasticity=True), "material": PLASTIC,
                            "loads": [FORCE]},
             "A centrifugal load is not validated with plasticity"),
            ("pressure", {"loads": [PRESSURE]},
             "A centrifugal load together with a pressure load is not supported yet"),
            ("driven", {"constraints": [FIXED, DRIVEN]},
             "A prescribed displacement (the constraint \"value\" on 'LOAD_FACE') is not validated "
             "together with a centrifugal load"),
        )
        for name, kwargs, words in cases:
            for type_name in (TET, HEX):
                with self.subTest(case=name, type=type_name):
                    deck = build_deck(type_name, centrifugal=spin(), **kwargs)
                    self.assertIsInstance(deck.error, PipelineError)
                    self.assertTrue(str(deck.error).startswith(words), str(deck.error))
                    self.assertEqual((deck.left, deck.dloads, deck.steps, deck.keywords), ([], [], 0, 0))
                    twin = build_deck(type_name, **kwargs)      # the same run without the load builds
                    self.assertIsNone(twin.error)


class GoldenDeckTests(unittest.TestCase):
    """C5 (E7, A5): a run without a centrifugal load writes the deck of the parent commit, byte for
    byte as text, for the eight kinds on C3D10 and C3D20R."""

    def test_c5_the_golden_folder_holds_the_sixteen_decks(self):
        names = sorted(p.name for p in decks.GOLDEN_DIR.glob("*.inp"))
        self.assertEqual(names, sorted(decks.golden_name(kind, type_name) for kind in decks.GOLDEN_KINDS
                                       for type_name in decks.GOLDEN_TYPES))
        self.assertEqual(len(names), 16)

    def test_c5_each_deck_equals_its_golden(self):
        cases = decks.golden_cases()
        for kind in decks.GOLDEN_KINDS:
            for type_name in decks.GOLDEN_TYPES:
                with self.subTest(kind=kind, type=type_name):
                    deck = build_deck(type_name, **cases[kind])
                    self.assertIsNone(deck.error)
                    self.assertEqual(deck.left, ["t.inp"])
                    golden = (decks.GOLDEN_DIR / decks.golden_name(kind, type_name)).read_text()
                    self.assertEqual(deck.text, golden)
                    self.assertNotIn("CENTRIF", deck.text)
                    self.assertNotIn("centrifugal", deck.metadata)

    def test_c5_the_goldens_are_the_kinds_they_name(self):
        """The compare can fail: each golden holds the card of its kind, and two kinds differ."""
        def golden(kind):
            return (decks.GOLDEN_DIR / decks.golden_name(kind, HEX)).read_text()
        self.assertIn("*CLOAD", golden("force"))
        self.assertIn(",P,", golden("pressure"))
        self.assertIn("BODY,GRAV,", golden("gravity"))
        self.assertIn("LOAD_FACE,1,,1.0000000e-01", golden("driven"))
        self.assertIn("*STEP,NLGEOM\n", golden("nlgeom"))
        self.assertIn("*STEP,NLGEOM=NO\n", golden("force"))
        self.assertIn("*PLASTIC", golden("plastic"))
        self.assertIn("*FREQUENCY", golden("modal"))
        self.assertIn("*BUCKLE", golden("buckling"))
        self.assertNotEqual(golden("force"), golden("nlgeom"))


def box_moment_about_origin(k, point, axis):
    """K integral over the box [0, a] x [0, b] x [0, c] of x cross P (x - p) dV, P = I - d d^T: by the
    box's second moments of volume about the origin, J_jj = V L_j^2 / 3 and J_jl = V L_j L_l / 4."""
    size = np.array(BOX_SIZE)
    second = BOX_VOLUME * np.outer(size, size) / 4.0
    np.fill_diagonal(second, BOX_VOLUME * size ** 2 / 3.0)
    d = np.array(axis)
    project = np.eye(3) - np.outer(d, d)
    eps = np.zeros((3, 3, 3))
    for i, j, l in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        eps[i, j, l], eps[i, l, j] = 1.0, -1.0
    first = np.einsum("ijk,kl,jl->i", eps, project, second)
    return k * (first - np.cross(BOX_VOLUME * np.array(BOX_CENTROID), project @ np.array(point)))


class MetadataTests(unittest.TestCase):
    """C6 (E6, A4): hand values on the box (V = 3 mm^3, centroid (1, 0.75, 0.5))."""

    # r at the centroid: y = c - p = (6, -3.25, 3.5), y . d = -1.95 + 2.8 = 0.85,
    # r = y - 0.85 d = (6, -3.25 - 0.51, 3.5 - 0.68) = (6, -3.76, 2.82)
    R_CENTROID = (6.0, -3.76, 2.82)

    def check_record(self, record, type_name, n_elements):
        k = RHO * OMEGA2_100PI
        self.assertEqual(set(record), E6_KEYS)
        self.assertEqual(record["speed"], 3000.0)
        self.assertEqual(record["unit"], "rpm")
        self.assertLessEqual(relative(record["omega_rad_s"], 100.0 * math.pi), 1e-12)
        self.assertLessEqual(relative(record["omega_squared"], OMEGA2_100PI), 1e-12)
        self.assertEqual(record["axis_point"], [-5.0, 4.0, -3.0])
        for got, want in zip(record["axis_direction"], UNIT_AXIS):
            self.assertLessEqual(abs(got - want), 1e-12)
        self.assertEqual(record["rho"], RHO)
        self.assertEqual(record["element_types"], [type_name])
        self.assertEqual(record["n_elements"], n_elements)
        self.assertLessEqual(relative(record["volume"], BOX_VOLUME), 1e-12)
        self.assertLessEqual(relative(record["mass"], RHO * BOX_VOLUME), 1e-12)
        want = np.array(self.R_CENTROID) * k * BOX_VOLUME
        scale = np.linalg.norm(want)
        self.assertLessEqual(np.linalg.norm(np.array(record["resultant"]) - want) / scale, 1e-10)
        moment = box_moment_about_origin(k, AXIS_POINT, UNIT_AXIS)
        self.assertLessEqual(np.linalg.norm(np.array(record["moment_about_origin"]) - moment)
                             / np.linalg.norm(moment), 1e-10)
        json.dumps(record)

    def test_c6_hex_record_against_hand_values(self):
        deck = build_deck(HEX, centrifugal=spin())
        self.check_record(deck.metadata["centrifugal"], HEX, 1)

    def test_c6_tet_record_against_the_same_hand_values(self):
        deck = build_deck(TET, centrifugal=spin())
        self.check_record(deck.metadata["centrifugal"], TET, 6)

    def test_c6_the_moment_is_not_the_resultant_at_the_centroid(self):
        """The check can fail: c x F (a gravity-style record) differs from the moment of the load."""
        record = build_deck(HEX, centrifugal=spin()).metadata["centrifugal"]
        at_centroid = np.cross(np.array(BOX_CENTROID), np.array(record["resultant"]))
        self.assertGreater(np.linalg.norm(at_centroid - np.array(record["moment_about_origin"])),
                           1e-3 * np.linalg.norm(at_centroid))

    def test_c6_constrained_node_loads_are_keyed_by_the_support_nodes_exactly(self):
        for type_name in (TET, HEX):
            with self.subTest(type=type_name):
                nodes, _ = decks.MESHES[type_name]()
                support = sorted(str(n) for n, p in nodes.items() if p[0] == 0.0)
                deck = build_deck(type_name, loads=[FORCE], centrifugal=spin())
                held = deck.metadata["centrifugal"]["constrained_node_loads"]
                self.assertEqual(sorted(held), support)
                for value in held.values():
                    self.assertEqual(len(value), 3)
                    self.assertTrue(all(isinstance(c, float) for c in value))
                    self.assertGreater(max(abs(c) for c in value), 0.0)

    def test_c6_one_held_dof_still_lists_every_node_of_the_set(self):
        deck = build_deck(HEX, constraints=[{"target": "FIXED_END", "dof": [1]}], centrifugal=spin())
        self.assertIsNone(deck.error)
        nodes, _ = decks.MESHES[HEX]()
        self.assertEqual(sorted(deck.metadata["centrifugal"]["constrained_node_loads"]),
                         sorted(str(n) for n, p in nodes.items() if p[0] == 0.0))

    def test_c6_no_record_without_the_load(self):
        deck = build_deck(HEX, loads=[FORCE])
        self.assertNotIn("centrifugal", deck.metadata)
        self.assertNotIn("*DENSITY", deck.text)


if __name__ == "__main__":
    unittest.main()
