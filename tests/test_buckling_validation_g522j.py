"""G5.2.2.j: the buckling validation case `buckling_euler_column` (postprocessing/buckling_validation.py),
its set-up rule (solving.analysis_options.buckling_case_problems, ids BUCKLING_CASE_* of
solving.presolve_checks) at every door, and its place on the buckling path of run.py. NO mesher and NO
CalculiX is started: every factor and shape set is built by formula (BENCHMARK.md of the leaf, as
PLAN_CASES.md copies it, "Deliberate-failure case": the unit sets), the tags are hand-made manifest
entries, and the run path uses the stand-in solver of tests/test_modal_run_g512e with a formula-built
BucklingResult in place of the completion rule (as tests/test_modal_validation_g512g.py does).

Rows (PLAN.md J1 to J6 with PLAN_AMENDMENT_A B1 to B6):
  UNIT  on node set HEX (corner and mid-edge nodes of a 40x4x4 HEX20 grid: 3,665 nodes) and node set TET
        (4,000 uniform random points, seed 20261227, + 8 corners; both IMPORTED from
        tests/test_modal_validation_g512g.py): R, R4, R-swap, R-rot and R held at x = 400 PASS; X-E+,
        X-E-, X-neg, X-rev, X-skip, X-skip1 FAIL; U-noise (seed 1), U-mix, U-axial, U-few, U-plane
        INCONCLUSIVE, never PASS; the state word asserted, the names (order, plane) and the rows with
        their deviations typed from the benchmark.
  FILES the case on written files: ONE result node that is not a mesh node is left out and said, two
        are INCONCLUSIVE (B5); a mesh node the shapes lack, other modes, another applied load, a
        bounding box that is not the beam's: INCONCLUSIVE.
  RULE  every branch of buckling_case_problems: one accepted and one refused row per id (B1 to B3, B6),
        the side-face pair and a part of an end face refused (B2), every member of a split tag tested
        (B1), no geometry refused (B1); the other doors (MODAL_WITH_VALIDATION names a buckling
        result, BUCKLING_WITH_VALIDATION names the case).
  DOORS `fea setup --config` with "replicate" and with new tags (the entries it builds, pick mocked),
        `fea presolve-check` (the run's manifest), the edit recheck of copy-run / edit-run.
  RUN   the buckling path of run.py on HEX and TET: PASS exit 0 "COMPLETED - result trusted" (the run
        screen's line too); FAIL and INCONCLUSIVE exit 2, untrusted, the state word in the reason; X-rev
        with both reasons; a static and a modal run naming the case refused before any solve.

Run with:
    FEA_NO_GUI=1 python -m unittest tests.test_buckling_validation_g522j -v
"""

import contextlib
import copy
import json
import math
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import cli
import run as run_module
from core import run_layout
from postprocessing import buckling_validation as bv
from postprocessing import modal_results, run_summary
from postprocessing.modal_validation import held_end
from solving import analysis_options as ao
from solving import presolve_checks as pc
from tagging import copy_run, fingerprint, run_record, setup_config
from tools import presolve_check

from tests import _project_builder as beam
from tests import test_buckling_run_g522f as g522f
from tests import test_modal_run_g512e as g512e
from tests.test_modal_validation_g512g import hex_nodes, tet_nodes

L = 400.0
CASE = {"case": "buckling_euler_column"}
# BENCHMARK.md (PLAN_CASES.md:28, :12-14), typed: the factors of set R (Engesser estimates) and the Euler loads
R_FACTORS = {1: 43.1117, 2: 383.191, 3: 1038.64}
EULER_FACTOR = {1: 43.1795, 2: 388.616, 3: 1079.49}
EULER_N = {1: 43179.5, 2: 388615.7}
FORCE = {"target": "LOAD_FACE", "type": "force", "vector": [-1000.0, 0.0, 0.0]}
NODE_SETS = {"hex": hex_nodes(), "tet": tet_nodes()}


# --------------------------------------------------------------------------- the shapes (PLAN_CASES.md:28-31)
def bend(p: np.ndarray, n: int, plane: str, held: float = 0.0) -> np.ndarray:
    """B_n^y or B_n^z: u = (-y' w', w, 0) or (-z' w', 0, w), w = 1 - cos(k_n s), s the distance from the
    held face (x = held), w' = dw/dx."""
    s = np.abs(p[:, 0] - held)
    k = (2 * n - 1) * math.pi / (2 * L)
    w = 1.0 - np.cos(k * s)
    dw = k * np.sin(k * s) * (1.0 if held == 0.0 else -1.0)
    u = np.zeros_like(p)
    column = 1 if plane == "y" else 2
    u[:, 0] = -(p[:, column] - 10.0) * dw
    u[:, column] = w
    return u


def table_of(factors, force=None) -> dict:
    return {"factors_asked": len(factors), "factors_found": len(factors),
            "factors": [{"number": i + 1, "factor": float(f)} for i, f in enumerate(factors)],
            "applied_loads": [copy.deepcopy(force or FORCE)]}


def unit_sets(p: np.ndarray, held: float = 0.0) -> dict:
    """name -> list of (shape, factor) in file order."""
    b = {(n, pl): bend(p, n, pl, held) for n in (1, 2, 3) for pl in "yz"}
    r = [(b[(n, pl)], R_FACTORS[n]) for n in (1, 2, 3) for pl in "yz"]
    swapped = [r[1], r[0], r[3], r[2], r[5], r[4]]
    c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
    rot = [((b[1, "y"] + b[1, "z"]) / math.sqrt(2), R_FACTORS[1]), ((b[1, "y"] - b[1, "z"]) / math.sqrt(2), R_FACTORS[1]),
           (c * b[2, "y"] + s * b[2, "z"], R_FACTORS[2]), (-s * b[2, "y"] + c * b[2, "z"], R_FACTORS[2]), r[4], r[5]]
    axial = np.zeros_like(p)
    axial[:, 0] = np.sin(math.pi * np.abs(p[:, 0] - held) / (2 * L))
    noise = np.random.default_rng(1).normal(size=p.shape)
    return {
        "R": r, "R4": r[:4], "R-swap": swapped[::-1], "R-rot": rot,
        "X-E+": [(u, f * 1.1) for u, f in r], "X-E-": [(u, f * 0.9) for u, f in r],
        "X-neg": r + [(b[1, "y"], -50.0)], "X-rev": [(u, -f) for u, f in r],
        "X-skip": [r[0]] + r[2:], "X-skip1": r[2:],
        "U-noise": [(noise, R_FACTORS[1])] + r[1:],
        "U-mix": [(b[1, "y"] + b[2, "y"] / 3.0, R_FACTORS[1])] + r[1:],     # equal slope energy: k1 / k2 = 1/3
        "U-axial": [(axial, R_FACTORS[1])] + r[1:],
        "U-few": r[:3], "U-plane": [r[0], r[0]] + r[2:],
    }


PASSES = ("R", "R4", "R-swap", "R-rot")
FAILS = ("X-E+", "X-E-", "X-neg", "X-rev", "X-skip", "X-skip1")
INCONCLUSIVES = ("U-noise", "U-mix", "U-axial", "U-few", "U-plane")


def judged(p, rows, held=0.0, force=None):
    x_held = held_end(p, p[p[:, 0] == held])
    return bv.judge(p, x_held, table_of([f for _, f in rows], force), np.stack([u for u, _ in rows]))


# --------------------------------------------------------------------------- UNIT
class Reference(unittest.TestCase):
    def test_the_case_constants_give_the_benchmark_numbers(self):
        ref = bv.reference_factors()
        for n in (1, 2, 3):
            self.assertAlmostEqual(ref["euler"][n] / EULER_FACTOR[n], 1.0, delta=1e-5)
            self.assertAlmostEqual(ref["engesser"][n] / R_FACTORS[n], 1.0, delta=1e-5)
        self.assertEqual((bv.FACTOR_GATES["P1"], bv.FACTOR_GATES["P2"]), (0.010, 0.025))


class UnitSets(unittest.TestCase):
    def setUp(self):
        self.sets = {name: unit_sets(p) for name, p in NODE_SETS.items()}

    def test_every_set_on_hex_and_tet(self):
        for node_set, p in NODE_SETS.items():
            for name, rows in self.sets[node_set].items():
                with self.subTest(node_set=node_set, set=name):
                    want = bv.PASS if name in PASSES else bv.FAIL if name in FAILS else bv.INCONCLUSIVE
                    result = judged(p, rows)
                    self.assertEqual(result.state, want, result.reasons)
                    self.assertEqual(result.passed, want == bv.PASS)
                    self.assertEqual(bool(result.reasons), want != bv.PASS)

    def test_r_is_named_from_the_shape_with_its_rows(self):
        for node_set, p in NODE_SETS.items():
            with self.subTest(node_set=node_set):
                result = judged(p, self.sets[node_set]["R"])
                self.assertEqual([n.order for n in result.names], [1, 1, 2, 2, 3, 3])
                self.assertEqual([round(n.plane_deg) % 180 for n in result.names], [0, 90, 0, 90, 0, 90])
                self.assertTrue(all(n.mac >= 0.99 for n in result.names), [n.mac for n in result.names])
                rows = {(r.id, r.modes[0]): r for r in result.rows}
                for (row_id, mode), order in ((("P1", 1), 1), (("P1", 2), 1), (("P2", 3), 2), (("P2", 4), 2)):
                    row = rows[(row_id, mode)]
                    self.assertAlmostEqual(row.deviation, R_FACTORS[order] * 1000.0 / EULER_N[order] - 1.0, delta=2e-6)
                    self.assertAlmostEqual(row.reference, EULER_FACTOR[order], delta=1e-3)
                    self.assertTrue(row.within)
                self.assertEqual(sorted(k for k in rows if k[0] == "R1"), [("R1", 5), ("R1", 6)])
                self.assertEqual(len([r for r in result.rows if r.id == "R2"]), 3)

    def test_r_swap_and_r_rot_name_by_shape_never_by_place(self):
        for node_set, p in NODE_SETS.items():
            with self.subTest(node_set=node_set):
                swap = judged(p, self.sets[node_set]["R-swap"])
                self.assertEqual([n.order for n in swap.names], [3, 3, 2, 2, 1, 1])
                rot = judged(p, self.sets[node_set]["R-rot"])
                self.assertEqual([round(n.plane_deg) for n in rot.names[:4]], [45, 135, 30, 120])

    def test_held_at_the_other_end(self):
        for node_set, p in NODE_SETS.items():
            with self.subTest(node_set=node_set):
                result = judged(p, unit_sets(p, held=400.0)["R"], held=400.0)
                self.assertEqual(result.state, bv.PASS, result.reasons)
                self.assertEqual(result.frame["x_held_mm"], 400.0)

    def test_the_failures_say_why(self):
        for node_set, p in NODE_SETS.items():
            sets = self.sets[node_set]
            with self.subTest(node_set=node_set):
                for name, typed in (("X-E+", {"P1": 9.83, "P2": 8.46}), ("X-E-", {"P1": -10.14, "P2": -11.26})):
                    result = judged(p, sets[name])
                    for row in result.rows:
                        if row.id in typed:
                            self.assertAlmostEqual(row.deviation * 100, typed[row.id], delta=0.01)
                            self.assertFalse(row.within)
                self.assertIn("-50 of mode 7 is not positive", judged(p, sets["X-neg"]).reasons[0])
                self.assertEqual(len(judged(p, sets["X-rev"]).reasons), 6)
                self.assertIn("bending pair 1 is not complete (1 mode(s)", judged(p, sets["X-skip"]).reasons[0])
                self.assertIn("bending pair 1 is not complete (0 mode(s)", judged(p, sets["X-skip1"]).reasons[0])

    def test_the_inconclusive_reasons(self):
        p = NODE_SETS["hex"]
        sets = self.sets["hex"]
        self.assertIn("mode 1 could not be named", judged(p, sets["U-noise"]).reasons[0])
        mix = judged(p, sets["U-mix"])
        self.assertIn("best MAC", mix.names[0].why)
        self.assertLess(mix.names[0].mac, 0.9)
        self.assertIn("not a bending shape", judged(p, sets["U-axial"]).names[0].why)
        self.assertIn("only 3 factors", judged(p, sets["U-few"]).reasons[0])
        self.assertIn("bend in one plane", judged(p, sets["U-plane"]).reasons[0])

    def test_report_and_data(self):
        p = NODE_SETS["tet"]
        result = judged(p, self.sets["tet"]["R"])
        text = result.report()
        self.assertIn("Overall status     : PASS", text)
        self.assertIn("critical load      43111.7 N", text)
        data = json.loads(json.dumps(result.as_data(), allow_nan=False))
        self.assertEqual((data["case"], data["state"], data["passed"]), ("buckling_euler_column", "pass", True))
        self.assertEqual([m["order"] for m in data["modes"]], [1, 1, 2, 2, 3, 3])
        self.assertAlmostEqual(data["modes"][0]["critical_load_n"], 43111.7, delta=1e-6)
        fail = judged(p, self.sets["tet"]["X-E+"])
        self.assertIn("Why fail           : P1 bending pair 1 (Euler), mode 1", fail.report())


# --------------------------------------------------------------------------- FILES
class Files(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="g522j_")
        self.addCleanup(self._tmp.cleanup)
        self.folder = Path(self._tmp.name)
        self.p = NODE_SETS["hex"]
        self.ids = np.arange(1, len(self.p) + 1, dtype=np.int64)
        self.rows = unit_sets(self.p)["R"]

    def validate(self, extra_ids=(), drop=0, numbers=None, force=None, coords=None):
        shape_ids = np.concatenate([self.ids[drop:], np.asarray(extra_ids, dtype=np.int64)])
        displacement = np.stack([np.vstack([u[drop:], np.zeros((len(extra_ids), 3))]) for u, _ in self.rows])
        factors = [f for _, f in self.rows]
        table = table_of(factors, force)
        table_path, shapes_path = self.folder / "factors.json", self.folder / "shapes.npz"
        table_path.write_text(json.dumps(table), encoding="utf-8")
        np.savez(shapes_path, modes=np.asarray(numbers or list(range(1, len(factors) + 1)), dtype=np.int64),
                 factors=np.asarray(factors), node_ids=shape_ids, displacement=displacement)
        held = [int(i) for i, xyz in zip(self.ids, self.p) if xyz[0] == 0.0]
        return bv.validate_buckling_euler_column(table_path=table_path, shapes_path=shapes_path, node_ids=self.ids,
                                                 coordinates=self.p if coords is None else coords,
                                                 held_node_ids=held)

    def test_one_pilot_node_is_left_out_and_said(self):
        result = self.validate(extra_ids=[999999])
        self.assertEqual((result.state, result.left_out), (bv.PASS, [999999]))
        self.assertIn("Left out           : 1 result node(s) that are not mesh nodes left out (999999;", result.report())
        self.assertEqual(result.as_data()["left_out_nodes"], [999999])

    def test_what_cannot_be_established_is_inconclusive(self):
        rows = {"two pilots": (dict(extra_ids=[999998, 999999]), "2 nodes that are not mesh nodes"),
                "a mesh node lacking": (dict(drop=1), "1 of the 3665 mesh nodes are not in the buckled shapes"),
                "other modes": (dict(numbers=[1, 2, 3, 4, 6, 5]), "the buckled shapes hold modes"),
                "another load": (dict(force=dict(FORCE, vector=[-2000.0, 0.0, 0.0])), "the size 2000 N"),
                "another box": (dict(coords=self.p * np.array([1.0, 1.01, 1.0])), "bounding box is 400 x 20.2 x 20")}
        for row, (changes, words) in rows.items():
            with self.subTest(row=row):
                result = self.validate(**changes)
                self.assertEqual(result.state, bv.INCONCLUSIVE)
                self.assertIn(words, " ".join(result.reasons))


# --------------------------------------------------------------------------- RULE
def face(centroid, normal, size=400.0, dim=2):
    return {"dim": dim, "members": [{"centroid": list(centroid), "size": size, "direction": list(normal)}]}


TAGS = {"FIXED_END": face([0, 10, 10], [-1, 0, 0]), "LOAD_FACE": face([400, 10, 10], [1, 0, 0]),
        "SIDE_Y0": face([200, 0, 10], [0, -1, 0], 8000.0), "SIDE_Y20": face([200, 20, 10], [0, 1, 0], 8000.0)}
HELD = [{"target": "FIXED_END", "dof": [1, 2, 3]}]
BUCK4 = {"type": "buckling", "modes": 4}


def rule(validation=CASE, analysis=BUCK4, constraints=HELD, loads=(FORCE,), geometry=TAGS):
    return [branch for branch, _ in ao.buckling_case_problems(
        validation, analysis_spec=analysis, constraints=list(constraints), loads=list(loads), geometry=geometry)]


def tags_with(**entries):
    return {**TAGS, **entries}


# id -> (accepted changes, refused changes): one accepted and one refused row per new id
ROWS = {
    "buckling_case_on_static_run": (dict(analysis={"type": "buckling", "modes": 6}), dict(analysis=None)),
    "buckling_case_few_factors": (dict(analysis=BUCK4), dict(analysis={"type": "buckling", "modes": 3})),
    "buckling_case_many_factors": (dict(analysis={"type": "buckling", "modes": 8}),
                                   dict(analysis={"type": "buckling", "modes": 9})),
    "buckling_case_keys": (dict(validation={"case": "Buckling_Euler_Column"}),
                           dict(validation={**CASE, "youngs_modulus": 231000})),
    "buckling_case_support": (dict(constraints=[{"target": "fixed_end", "dof": [3, 2, 1]}]),
                              dict(constraints=[{"target": "FIXED_END", "dof": [1, 2]}])),
    "buckling_case_load_count": (dict(loads=[FORCE]), dict(loads=[FORCE, FORCE])),
    "buckling_case_load_type": (dict(loads=[dict(FORCE, type="Force")]),
                                dict(loads=[{"target": "LOAD_FACE", "type": "pressure", "magnitude": 2.5}])),
    "buckling_case_force_size": (dict(loads=[dict(FORCE, vector=[-1000, 0, 0])]),
                                 dict(loads=[dict(FORCE, vector=[-2000.0, 0.0, 0.0])])),
    "buckling_case_geometry": (dict(geometry={k.lower(): v for k, v in TAGS.items()}), dict(geometry=None)),
    "buckling_case_not_face": (dict(geometry=TAGS), dict(geometry=tags_with(FIXED_END=face([0, 10, 10], [-1, 0, 0],
                                                                                            dim=1)))),
    "buckling_case_axis_length": (dict(geometry=tags_with(LOAD_FACE=face([400.009, 10, 10], [1, 0, 0]))),
                                  dict(geometry=tags_with(LOAD_FACE=face([400.02, 10, 10], [1, 0, 0])))),
    "buckling_case_face_size": (dict(geometry=tags_with(LOAD_FACE=face([400, 10, 10], [1, 0, 0], 401.9))),
                                dict(geometry=tags_with(LOAD_FACE=face([400, 10, 10], [1, 0, 0], 402.1)))),
    "buckling_case_face_normal": (dict(geometry=tags_with(FIXED_END=face([0, 10, 10], [-1, 0.04, 0]))),
                                  dict(geometry=tags_with(FIXED_END=face([0, 10, 10], [-1, 0.05, 0])))),
    "buckling_case_force_axis": (dict(loads=[FORCE]), dict(loads=[dict(FORCE, vector=[-800.0, 600.0, 0.0])])),
    "buckling_case_tensile": (dict(loads=[FORCE]), dict(loads=[dict(FORCE, vector=[1000.0, 0.0, 0.0])])),
}


class Rule(unittest.TestCase):
    def test_the_accepted_case(self):
        self.assertEqual(rule(), [])
        self.assertEqual(rule(validation={"case": "cantilever_end_load"}), [])
        self.assertEqual(rule(validation=None), [])

    def test_one_accepted_and_one_refused_row_per_id(self):
        self.assertEqual(set(ROWS), set(pc._BUCKLING_CASE_IDS))
        for branch, (accepted, refused) in ROWS.items():
            with self.subTest(branch=branch):
                self.assertEqual(rule(**accepted), [])
                self.assertEqual(rule(**refused), [branch])
                check_id = pc._BUCKLING_CASE_IDS[branch]
                self.assertEqual(dict(pc.CHECKS)[check_id], pc.G522J)

    def test_the_side_face_pair_and_a_part_of_an_end_face_are_refused(self):
        side = rule(constraints=[{"target": "SIDE_Y0", "dof": [1, 2, 3]}],
                    loads=[{"target": "SIDE_Y20", "type": "force", "vector": [0.0, -1000.0, 0.0]}])
        self.assertEqual(side, ["buckling_case_axis_length", "buckling_case_face_size"])
        part = rule(geometry=tags_with(FIXED_END=face([0, 5, 10], [-1, 0, 0], 200.0)))
        # the axis then runs from (0, 5, 10) to (400, 10, 10): the force along x is 12.5 N across it too
        self.assertEqual(part, ["buckling_case_axis_length", "buckling_case_face_size", "buckling_case_force_axis"])

    def test_every_member_of_a_split_tag_is_tested(self):
        halves = {"dim": 2, "members": [{"centroid": [0, 5, 10], "size": 200.0, "direction": [-1, 0, 0]},
                                        {"centroid": [0, 15, 10], "size": 200.0, "direction": [1, 0, 0]}]}
        self.assertEqual(rule(geometry=tags_with(FIXED_END=halves)), [])
        tilted = copy.deepcopy(halves)
        tilted["members"][1]["direction"] = [0, 1, 0]
        self.assertEqual(rule(geometry=tags_with(FIXED_END=tilted)), ["buckling_case_face_normal"])
        lacking = copy.deepcopy(halves)
        del lacking["members"][1]["direction"]
        found = ao.buckling_case_problems(CASE, analysis_spec=BUCK4, constraints=HELD, loads=[FORCE],
                                          geometry=tags_with(FIXED_END=lacking))
        self.assertEqual([b for b, _ in found], ["buckling_case_geometry"])
        self.assertIn("member 2: normal", found[0][1])
        self.assertEqual(rule(geometry={"LOAD_FACE": TAGS["LOAD_FACE"]}), ["buckling_case_geometry"])

    def test_the_messages_name_the_numbers(self):
        def text(**changes):
            return ao.buckling_case_problems(
                changes.get("validation", CASE), analysis_spec=changes.get("analysis", BUCK4),
                constraints=HELD, loads=changes.get("loads", [FORCE]), geometry=TAGS)[0][1]
        self.assertIn("4 to 8", text(analysis={"type": "buckling", "modes": 9}))
        self.assertIn("'modes' 3", text(analysis={"type": "buckling", "modes": 3}))
        self.assertIn("2000 N", text(loads=[dict(FORCE, vector=[-2000.0, 0.0, 0.0])]))
        self.assertIn("not a buckling run", text(analysis=None))

    def test_the_other_rules_name_the_case(self):
        modal = ao.modal_problems(constraints=HELD, loads=[], symmetry_plane=None, gravity_present=False,
                                  validation=CASE)
        self.assertEqual([b for b, _ in modal], ["modal_with_validation"])
        self.assertIn("'buckling_euler_column' checks a buckling result", modal[0][1])
        self.assertEqual(ao.buckling_problems(constraints=HELD, loads=[FORCE], symmetry_plane=None,
                                              gravity_present=False, validation=CASE), [])
        other = ao.buckling_problems(constraints=HELD, loads=[FORCE], symmetry_plane=None, gravity_present=False,
                                     validation={"case": "modal_cantilever"})
        self.assertEqual([b for b, _ in other], ["buckling_with_validation"])
        self.assertIn("is 'buckling_euler_column'", other[0][1])

    def test_presolve_ids_accept_and_refuse(self):
        base = dict(constraints=HELD, loads=[FORCE], material_name="ss304", validation_spec=CASE,
                    analysis_spec=BUCK4, tag_geometry=TAGS)
        self.assertEqual(pc.check_presolve(**base), [])
        static = pc.check_presolve(**dict(base, analysis_spec=None))
        self.assertEqual([f.id for f in static], ["BUCKLING_CASE_ON_STATIC_RUN"])
        modal = [f.id for f in pc.check_presolve(**dict(base, loads=[], analysis_spec={"type": "modal", "modes": 10}))]
        self.assertIn("MODAL_WITH_VALIDATION", modal)
        self.assertFalse([i for i in modal if i.startswith("BUCKLING_CASE")])
        self.assertEqual([f.id for f in pc.check_presolve(**dict(base, tag_geometry=None))], ["BUCKLING_CASE_GEOMETRY"])


# --------------------------------------------------------------------------- DOORS
def render(config: dict, project: Path, run: str) -> str:
    return setup_config.render_from_config(project, run, config)


ACCEPTED = {"material": "ss304", "constraints": HELD, "loads": [FORCE], "analysis": BUCK4, "validation": CASE}


class Doors(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="g522j_")
        self.addCleanup(self._tmp.cleanup)
        self.project = beam.bare_project(Path(self._tmp.name), "proj", step_key="beam")
        self.base = self.hand_run("base", render(ACCEPTED, self.project, "base"))

    def hand_run(self, run: str, text: str, tags: dict | None = None) -> Path:
        run_dir = beam.write_run_text(self.project, run, text, tags=None)
        fingerprint.save_manifest(run_layout.manifest_file(run_dir), tags or TAGS, geometry_file="beam_400x20x20.step")
        run_record.write_record(run_dir, run_record.KIND_NORMAL, tags_source=run_record.TAGS_NEW)
        return run_dir

    def test_setup_with_replicate_writes_the_case_and_presolve_check_passes_it(self):
        self.assertEqual(setup_config.validate_config(self.project, "e1", ACCEPTED), [])
        setup_config.write_run_from_config(self.project, "e1", ACCEPTED, notes=[])
        checked = presolve_check.check_run(self.project, "e1")
        self.assertEqual((checked["status"], checked["failed_checks"]), ("PRESOLVE_CHECKS_PASSED", []))

    def test_setup_refuses_with_one_line_and_presolve_check_names_the_same_id(self):
        rows = {
            "a static run": (dict(ACCEPTED, analysis=None), "BUCKLING_CASE_ON_STATIC_RUN"),
            "a pressure": (dict(ACCEPTED, loads=[{"target": "LOAD_FACE", "type": "pressure", "magnitude": 2.5}]),
                           "BUCKLING_CASE_LOAD_TYPE"),
            "nine factors": (dict(ACCEPTED, analysis={"type": "buckling", "modes": 9}), "BUCKLING_CASE_MANY_FACTORS"),
            "a tensile force": (dict(ACCEPTED, loads=[dict(FORCE, vector=[1000.0, 0.0, 0.0])]), "BUCKLING_CASE_TENSILE"),
            "the side faces": (dict(ACCEPTED, constraints=[{"target": "SIDE_Y0", "dof": [1, 2, 3]}],
                                    loads=[{"target": "SIDE_Y20", "type": "force", "vector": [0.0, -1000.0, 0.0]}]),
                               "BUCKLING_CASE_AXIS_LENGTH"),
        }
        for index, (row, (config, check_id)) in enumerate(rows.items()):
            with self.subTest(row=row):
                with self.assertRaises(setup_config.ConfigRefused) as caught:
                    setup_config.write_run_from_config(self.project, f"r{index}", config, notes=[])
                self.assertFalse(run_layout.run_root(self.project, f"r{index}").exists())
                hits = [p for p in caught.exception.problems if "'buckling_euler_column'" in p]
                self.hand_run(f"hand_{index}", render(config, self.project, f"hand_{index}"))
                checked = presolve_check.check_run(self.project, f"hand_{index}")
                by_id = {c["id"]: c["message"] for c in checked["failed_checks"]}
                self.assertIn(check_id, by_id, checked["failed_checks"])
                self.assertIn(by_id[check_id], hits)

    def test_a_modal_run_naming_the_case_is_refused_at_setup(self):
        config = dict(ACCEPTED, loads=[], analysis={"type": "modal", "modes": 10})
        problems = setup_config.validate_config(self.project, "m1", config)
        self.assertTrue(any("checks a buckling result" in p for p in problems), problems)

    def test_setup_with_new_tags_tests_the_entries_it_builds(self):
        new = dict(ACCEPTED, tags={"new": {"faces": {"FIXED_END": [1], "LOAD_FACE": [2]}}})
        from tagging import pick
        with mock.patch.object(pick, "entries_for_project", return_value=(
                {"FIXED_END": TAGS["FIXED_END"], "LOAD_FACE": TAGS["LOAD_FACE"]}, "beam_400x20x20.step")):
            self.assertEqual(setup_config.validate_config(self.project, "n1", new), [])
        with mock.patch.object(pick, "entries_for_project", return_value=(
                {"FIXED_END": TAGS["SIDE_Y0"], "LOAD_FACE": TAGS["SIDE_Y20"]}, "beam_400x20x20.step")):
            problems = setup_config.validate_config(self.project, "n1", new)
        self.assertTrue(any("they lie 20 mm apart" in p for p in problems), problems)

    def test_presolve_check_without_a_readable_manifest_refuses_the_case(self):
        run_dir = self.hand_run("nomani", render(ACCEPTED, self.project, "nomani"))
        run_layout.manifest_file(run_dir).write_text("{not json", encoding="utf-8")
        checked = presolve_check.check_run(self.project, "nomani")
        self.assertEqual([c["id"] for c in checked["failed_checks"]], ["BUCKLING_CASE_GEOMETRY"])

    def test_the_edit_recheck_holds_the_case_on_the_run_s_own_tags(self):
        text = render(ACCEPTED, self.project, "base")
        self.assertIsNone(copy_run.buckling_edit_refusal(text, self.base))
        edited = text.replace('"vector": [-1000, 0, 0]', '"vector": [-2000, 0, 0]')
        self.assertNotEqual(edited, text)
        self.assertIn("the size 2000 N", copy_run.buckling_edit_refusal(edited, self.base))
        self.assertIn("no tag geometry was given", copy_run.buckling_edit_refusal(text))


# --------------------------------------------------------------------------- RUN
CASE_TEXT = ('MATERIAL = "ss304"\n'
             'CONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]\n'
             'LOADS = [{"target": "LOAD_FACE", "type": "force", "vector": [-1000, 0, 0]}]\n'
             'ANALYSIS = {"type": "buckling", "modes": 6}\n'
             'VALIDATION = {"case": "buckling_euler_column"}\n')


def buckling_result(rows, ids: np.ndarray, pilot: int):
    """A BucklingResult (G5.2.2.d) holding a formula-built set, every field with one more node id (the
    pilot node of the force, which is not a mesh node) carrying zero displacement."""
    all_ids = np.append(ids, pilot).astype(np.int64)
    factors = [float(f) for _, f in rows]
    table = modal_results.BucklingTable(numbers=list(range(1, len(rows) + 1)), factors=np.asarray(factors),
                                        printed=[repr(f) for f in factors], lines=list(range(len(rows))))
    static = modal_results.StaticField(value=0.0, code=4, node_ids=all_ids.copy(),
                                       displacement=np.zeros((len(all_ids), 3)), line=0)
    shapes = [modal_results.BucklingShape(i + 1, f, all_ids.copy(), np.vstack([u, np.zeros((1, 3))]), 0, f)
              for i, (u, f) in enumerate(rows)]
    return modal_results.BucklingResult(table, static, shapes)


class RunPath(g522f._Buckling):
    def setUp(self):
        super().setUp()
        self.sets = {name: unit_sets(p) for name, p in NODE_SETS.items()}

    def run_set(self, node_set: str, name: str):
        from solving import pygccx_builder

        run = f"e_{node_set}_{name.replace('+', 'p').replace('-', '_')}"
        g512e.beam.write_run_text(self.project, run, CASE_TEXT)
        p = NODE_SETS[node_set]
        ids = np.arange(1, len(p) + 1, dtype=np.int64)
        result = buckling_result(self.sets[node_set][name], ids, pilot=len(p) + 1)
        solver = g512e.script_copying(self.root / f"solver_{run}", g522f.buckle_text("tet", "dat"),
                                      g522f.buckle_text("tet", "frd"))
        res, job = self.results(run), self.job(run)
        model = mock.MagicMock()
        model.ccx_path = str(solver)
        model.write_ccx_input_file.side_effect = lambda: run_layout.ensure_parent(
            run_layout.inp_file(res, job)).write_text("*NODE\n", encoding="utf-8")
        model.mesh.nodes = {int(i): tuple(map(float, xyz)) for i, xyz in zip(ids, p)}
        held = [int(i) for i, xyz in zip(ids, p) if xyz[0] == 0.0]
        model.mesh.get_node_set_by_name.side_effect = lambda tag: types.SimpleNamespace(
            ids=held if tag == "FIXED_END" else [])

        @contextlib.contextmanager
        def create_model(**kwargs):
            yield model

        with self.buckling_core(run, node_set, solver) as seen, \
                mock.patch.object(pygccx_builder, "create_model", side_effect=create_model), \
                mock.patch.object(run_module, "buckling_completion", return_value=result):
            code, exc, out, err = self.start(run)
        self.assertEqual(seen["calls"], [])
        return run, code, exc, out, err

    def report_data(self, run):
        return json.loads(run_layout.validation_report_file(self.results(run)).read_text(encoding="utf-8"))

    def test_pass_fail_inconclusive_on_hex_and_tet(self):
        for node_set in NODE_SETS:
            with self.subTest(node_set=node_set, set="R"):
                run, code, exc, out, err = self.run_set(node_set, "R")
                self.assertEqual((code, exc), (0, None), err)
                summary = self.summary(run)
                self.assertIn("Status      : COMPLETED - result trusted", summary)
                self.assertIn("VALIDATION\n" + "-" * 70 + "\nBUCKLING VALIDATION (buckling_euler_column", summary)
                self.assertIn("Overall status     : PASS", summary)
                self.assertNotIn("Not trusted", summary)
                data = self.report_data(run)
                self.assertEqual((data["state"], data["left_out_nodes"]), ("pass", [len(NODE_SETS[node_set]) + 1]))
                self.assertIn("Overall status     : PASS",
                              run_layout.validation_file(self.results(run)).read_text(encoding="utf-8"))
                self.assertIn("Overall status     : PASS", out)
                phrase = run_summary.buckling_status_phrase(self.results(run))
                self.assertEqual(phrase, run_summary.STATUS_TRUSTED)
                with mock.patch.object(cli, "PROJECTS_DIR", self.project.parent):
                    self.assertEqual(cli.job_buckling_phrase(self.project.name, run), run_summary.STATUS_TRUSTED)
                self.assertEqual(cli.job_ended_lines(g522f.ended_job("ok", ""), buckling=phrase),
                                 ["Background run finished: COMPLETED - result trusted."])
            for name, word in (("X-E+", "fail"), ("U-plane", "inconclusive")):
                with self.subTest(node_set=node_set, set=name):
                    run, code, exc, out, err = self.run_set(node_set, name)
                    self.assertEqual((code, exc), (2, None), err)
                    summary = self.summary(run)
                    self.assertIn("Status      : COMPLETED - RESULT NOT TRUSTED", summary)
                    line = run_module.BUCKLING_CASE_LINES[word]
                    self.assertIn(f"Not trusted : {line}", summary)
                    self.assertIn(f"buckling_euler_column: {word} (", line)
                    self.assertEqual(self.report_data(run)["state"], word)
                    self.assertIn(f"EXIT CODE 2 - RESULT NOT TRUSTED: {line}.", out)
                    self.assertTrue(run_layout.buckling_factors_file(self.results(run)).is_file())
                    self.assertFalse(self.marker(run).exists())

    def test_no_positive_factor_gives_both_reasons(self):
        run, code, exc, out, err = self.run_set("hex", "X-rev")
        self.assertEqual((code, exc), (2, None), err)
        reasons = [run_summary.NO_POSITIVE_TEXT, run_module.BUCKLING_CASE_LINES["fail"]]
        self.assertIn(f"EXIT CODE 2 - RESULT NOT TRUSTED: {'; '.join(reasons)}.", out)
        summary = self.summary(run)
        self.assertLess(summary.index(f"Not trusted : {reasons[0]}"), summary.index(f"Not trusted : {reasons[1]}"))

    def test_a_static_or_a_modal_run_naming_the_case_is_refused_before_any_solve(self):
        for run, text, check_id in (
                ("s_case", CASE_TEXT.replace('ANALYSIS = {"type": "buckling", "modes": 6}\n', ""),
                 "BUCKLING_CASE_ON_STATIC_RUN"),
                ("m_case", CASE_TEXT.replace('{"type": "buckling", "modes": 6}', '{"type": "modal", "modes": 10}')
                 .replace('LOADS = [{"target": "LOAD_FACE", "type": "force", "vector": [-1000, 0, 0]}]', "LOADS = []"),
                 "MODAL_WITH_VALIDATION")):
            with self.subTest(run=run):
                g512e.beam.write_run_text(self.project, run, text)
                code, exc, out, err = self.start(run)
                self.assertEqual(code, 1, err)
                self.assertEqual(getattr(exc, "check_id", None), check_id)
                self.assertFalse(run_layout.buckling_factors_file(self.results(run)).exists())

    def test_a_run_without_the_case_reads_no_mesh_node(self):
        self.assertIsNone(run_module._buckling_case_of(None))
        self.assertEqual(run_module._buckling_case_of({"case": "Buckling_Euler_Column"}), "buckling_euler_column")
        self.assertIsNone(run_module._buckling_case_of({"case": "modal_cantilever"}))
        self.assertIsNone(run_module._buckling_case_tags(Path("/nonexistent"), None))


if __name__ == "__main__":
    unittest.main()
