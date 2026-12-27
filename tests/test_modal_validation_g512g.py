"""G5.1.2.g: the modal validation case `modal_cantilever` (postprocessing/modal_validation.py), its
set-up rule (solving.analysis_options.modal_case_problems) and its place on the modal path of run.py.
NO mesher and NO CalculiX is started: every mode set is built by formula (PLAN_CASES.md of the leaf,
BENCHMARK.md lines 29 and 30), and the run path uses the stand-in solver of tests/test_modal_run_g512e.

Rows (PLAN.md W1 to W3 with PLAN_AMENDMENT_A J1 to J6):
  W1  on node set HEX (corner and mid-edge nodes of a 40x4x4 HEX20 grid: 3,665 nodes) and node set TET
      (4,000 uniform random points, seed 20261227, + 8 corners): R, R-rot, R-swap PASS; X-rho+, X-rho-,
      X-share FAIL; U-mix, U-noise (seed 1), U-half and the 10-mode set with B1z replaced by T2
      (CRITIC_PLAN N-4) INCONCLUSIVE, never PASS; the state word asserted, never the exit code alone.
      Round 2 (CRITIC_WORK C-1): R with T1 replaced by T2 (a gap in the orders of the torsion family)
      INCONCLUSIVE, never PASS, as data and on the run path (exit 2, untrusted, the state word).
  W2  the modes are named from the shape (R-swap: the torsion mode before the third bending pair is
      still named torsion 1), each row carries value, reference and deviation, as text and as data;
      the references are those of the case's own constants (typed from BENCHMARK.md lines 19 to 24).
  W3  the set-up rule, each branch alone; every static case is still refused on a modal run; setup
      writes a modal run with the case and refuses the six faults, each also listed by presolve-check.
  RUN the modal path of run.py (stand-in solver; the mode result built by formula on the HEX and TET
      node sets): PASS exit 0 "COMPLETED - result trusted"; FAIL (density 10 % off) and INCONCLUSIVE
      (a pair incomplete) exit 2, untrusted, the state word in the reason, validation.txt and
      validation_report.json written.

Run with:
    FEA_NO_GUI=1 python -m unittest tests.test_modal_validation_g512g -v
"""

import contextlib
import copy
import json
import math
import types
import unittest
from unittest import mock

import numpy as np

import run as run_module
from core import run_layout
from postprocessing import modal_results
from postprocessing import modal_validation as mv
from solving import analysis_options as ao
from solving import presolve_checks as pc
from tagging import setup_config

from tests.test_modal_config_g512a import _Project, m1, K
from tests.test_modal_run_g512e import _Base, fixture_text, script_copying

L = 400.0
CASE = {"case": "modal_cantilever"}
STATIC_CASES = tuple(c for c in setup_config.VALIDATION_CASES if c != "modal_cantilever")


# --------------------------------------------------------------------------- the node sets
def hex_nodes() -> np.ndarray:
    """Corner + mid-edge nodes of a 40x4x4 HEX20 grid on the box 400 x 20 x 20: 1025+1000+820+820."""
    xs, ys = np.arange(0, 401, 10.0), np.arange(0, 21, 5.0)
    xm, ym = np.arange(5, 400, 10.0), np.arange(2.5, 20, 5.0)
    blocks = [np.array(np.meshgrid(xs, ys, ys, indexing="ij")).reshape(3, -1).T,
              np.array(np.meshgrid(xm, ys, ys, indexing="ij")).reshape(3, -1).T,
              np.array(np.meshgrid(xs, ym, ys, indexing="ij")).reshape(3, -1).T,
              np.array(np.meshgrid(xs, ys, ym, indexing="ij")).reshape(3, -1).T]
    return np.vstack(blocks)


def tet_nodes() -> np.ndarray:
    """4,000 uniform random points in the box (seed 20261227) + its 8 corners."""
    rng = np.random.default_rng(20261227)
    points = rng.uniform([0.0, 0.0, 0.0], [400.0, 20.0, 20.0], size=(4000, 3))
    corners = np.array([[x, y, z] for x in (0.0, 400.0) for y in (0.0, 20.0) for z in (0.0, 20.0)])
    return np.vstack([points, corners])


NODE_SETS = {"hex": hex_nodes(), "tet": tet_nodes()}


# --------------------------------------------------------------------------- the shapes (BENCHMARK.md :29)
def lam(n):
    return mv.cantilever_root(n)


def phi(n, xi):
    k, s = lam(n), mv.cantilever_sigma(n)
    return np.cosh(k * xi) - np.cos(k * xi) - s * (np.sinh(k * xi) - np.sin(k * xi))


def dphi(n, xi):
    """d phi_n / d xi."""
    k, s = lam(n), mv.cantilever_sigma(n)
    return k * (np.sinh(k * xi) + np.sin(k * xi) - s * (np.cosh(k * xi) - np.cos(k * xi)))


def shape(p: np.ndarray, kind: str, n: int) -> np.ndarray:
    xi, yp, zp = p[:, 0] / L, p[:, 1] - 10.0, p[:, 2] - 10.0
    u = np.zeros_like(p)
    if kind == "By":
        u[:, 0], u[:, 1] = -yp * dphi(n, xi) / L, phi(n, xi)
    elif kind == "Bz":
        u[:, 0], u[:, 2] = -zp * dphi(n, xi) / L, phi(n, xi)
    elif kind == "A":
        u[:, 0] = np.sin((2 * n - 1) * math.pi * xi / 2)
    elif kind == "T":
        theta = np.sin((2 * n - 1) * math.pi * xi / 2)
        u[:, 1], u[:, 2] = -zp * theta, yp * theta
    return u


# (label, kind, n, frequency Hz, share X, Y, Z): set R of BENCHMARK.md :29
R = [("B1y", "By", 1, 104.568, (0, 0.61308, 0)), ("B1z", "Bz", 1, 104.568, (0, 0, 0.61308)),
     ("B2y", "By", 2, 647.604, (0, 0.18830, 0)), ("B2z", "Bz", 2, 647.604, (0, 0, 0.18830)),
     ("B3y", "By", 3, 1778.41, (0, 0.06473, 0)), ("B3z", "Bz", 3, 1778.41, (0, 0, 0.06473)),
     ("T1", "T", 1, 1847.10, (0, 0, 0)), ("A1", "A", 1, 3242.97, (0.81057, 0, 0)),
     ("B4y", "By", 4, 3385.0, (0, 0.03309, 0)), ("B4z", "Bz", 4, 3385.0, (0, 0, 0.03309))]


def mode_set(p, entries, override=None):
    """(table, displacement) of a list of entries (label, kind, n, f, shares); override label -> (n, 3)."""
    override = override or {}
    modes, shapes = [], []
    for i, (label, kind, n, f, share) in enumerate(entries):
        modes.append({"mode": i + 1, "frequency_hz": float(f), "share_of_total": [*map(float, share), 0.0, 0.0, 0.0]})
        shapes.append(override[label] if label in override else shape(p, kind, n))
    return {"modes": modes}, np.stack(shapes)


def scaled(entries, factor):
    return [(l, k, n, f * factor, s) for l, k, n, f, s in entries]


def energies(p, u):
    """(A, T) of one shape through the module's own slice fit (N3, N4)."""
    frame, _ = mv.frame_of(p, 0.0)
    t, theta, _, _ = mv.slice_fits(p, frame, u[None])
    rho_p = mv.SECTION_SIDE_MM / math.sqrt(6.0)
    return float((t[0][:, 0] ** 2).sum()), float(((rho_p * theta[0][:, 0]) ** 2).sum())


def sets(p):
    """Every set of BENCHMARK.md :30 (and CRITIC_PLAN N-4) on node set p: name -> (table, displacement)."""
    out = {"R": mode_set(p, R)}
    rot = [("P1", "", 1, 104.568, (0, 0.30654, 0.30654)), ("P2", "", 1, 104.568, (0, 0.30654, 0.30654))] + R[2:]
    by, bz = shape(p, "By", 1), shape(p, "Bz", 1)
    out["R-rot"] = mode_set(p, rot, {"P1": (by + bz) / math.sqrt(2), "P2": (by - bz) / math.sqrt(2)})
    swap = [R[1], R[0], R[2], R[3], R[6], R[4], R[5], R[8], R[9], R[7]]
    out["R-swap"] = mode_set(p, swap)
    out["X-rho+"] = mode_set(p, scaled(R, 0.953463))
    out["X-rho-"] = mode_set(p, scaled(R, 1.054093))
    share = [("B1y", "By", 1, 104.568, (0, 0.55, 0)), ("B1z", "Bz", 1, 104.568, (0, 0, 0.55))] + R[2:]
    out["X-share"] = mode_set(p, share)
    a_part, t_part = shape(p, "A", 1), shape(p, "T", 1)
    a_energy, _ = energies(p, a_part)
    _, t_energy = energies(p, t_part)
    out["U-mix"] = mode_set(p, R, {"A1": a_part + math.sqrt(a_energy / t_energy) * t_part})
    out["U-noise"] = mode_set(p, R, {"A1": np.random.default_rng(1).standard_normal(p.shape)})
    out["U-half"] = mode_set(p, [R[0]] + R[2:])
    out["N-4 T2"] = mode_set(p, [R[0], ("T2", "T", 2, 5541.3, (0, 0, 0))] + R[2:])
    out["C-1 T1->T2"] = mode_set(p, R[:6] + [("T2", "T", 2, 5541.3, (0, 0, 0))] + R[7:])
    return out


EXPECTED = {"R": mv.PASS, "R-rot": mv.PASS, "R-swap": mv.PASS, "X-rho+": mv.FAIL, "X-rho-": mv.FAIL,
            "X-share": mv.FAIL, "U-mix": mv.INCONCLUSIVE, "U-noise": mv.INCONCLUSIVE,
            "U-half": mv.INCONCLUSIVE, "N-4 T2": mv.INCONCLUSIVE, "C-1 T1->T2": mv.INCONCLUSIVE}


# --------------------------------------------------------------------------- W1, W2: the pure case
class NodeSets(unittest.TestCase):
    def test_the_node_sets_hold_the_counts_of_the_annex(self):
        self.assertEqual(len(NODE_SETS["hex"]), 1025 + 1000 + 820 + 820)
        self.assertEqual(len(np.unique(NODE_SETS["hex"], axis=0)), 3665)
        self.assertEqual(len(NODE_SETS["tet"]), 4008)


class References(unittest.TestCase):
    def test_the_references_are_the_closed_forms_of_the_benchmark(self):
        """Typed from BENCHMARK.md lines 19 to 24 (annex PLAN_CASES.md); computed by the case from its own
        constants only."""
        ref = mv.reference_values()
        for key, typed, tol in (("F1", 104.774, 1e-5), ("F2", 656.606, 1e-5), ("F3", 3242.97, 1e-5),
                                ("R1", 1847.10, 1e-4), ("R2", 1838.52, 1e-5), ("R3", 3602.76, 1e-5)):
            with self.subTest(row=key):
                self.assertAlmostEqual(ref[key] / typed, 1.0, delta=tol)
        for key, typed in (("M1", 0.613), ("M2", 0.811), ("R4", 0.188)):
            with self.subTest(row=key):
                self.assertAlmostEqual(ref[key], typed, delta=5e-4)
        self.assertEqual((mv.YOUNGS_MODULUS_MPA, mv.POISSON_RATIO, mv.DENSITY_T_PER_MM3, mv.LENGTH_MM,
                          mv.SECTION_SIDE_MM), (210000.0, 0.3, 7.8e-9, 400.0, 20.0))
        self.assertEqual((mv.FREQUENCY_GATES, mv.SHARE_GATE, mv.NAME_THRESHOLD, mv.MIN_MODES),
                         ({"F1": 0.010, "F2": 0.025, "F3": 0.010}, 0.020, 0.90, 10))


class Sets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sets = {name: sets(p) for name, p in NODE_SETS.items()}

    def judge(self, node_set, name):
        table, displacement = self.sets[node_set][name]
        return mv.judge(NODE_SETS[node_set], 0.0, table, displacement)

    def test_w1_every_set_gives_its_state_on_hex_and_tet(self):
        for node_set in NODE_SETS:
            for name, state in EXPECTED.items():
                with self.subTest(node_set=node_set, set=name):
                    result = self.judge(node_set, name)
                    self.assertEqual(result.state, state, result.report())
                    self.assertEqual(result.passed, state == mv.PASS)
                    if state == mv.INCONCLUSIVE:
                        self.assertTrue(result.reasons)
                    else:
                        self.assertEqual(result.reasons, [])

    def test_w2_the_modes_are_named_from_the_shape_not_from_their_place(self):
        names = {"R": ["bending 1"] * 2 + ["bending 2"] * 2 + ["bending 3"] * 2 + ["torsion 1", "axial 1"]
                 + ["bending 4"] * 2,
                 "R-swap": ["bending 1", "bending 1", "bending 2", "bending 2", "torsion 1",
                            "bending 3", "bending 3", "bending 4", "bending 4", "axial 1"]}
        for node_set in NODE_SETS:
            for name, labels in names.items():
                with self.subTest(node_set=node_set, set=name):
                    self.assertEqual([n.label for n in self.judge(node_set, name).names], labels)

    def test_w1_why_each_must_fail_set_fails(self):
        for node_set in NODE_SETS:
            with self.subTest(node_set=node_set):
                outside = {r.id for r in self.judge(node_set, "X-rho+").rows if r.gates and not r.within}
                self.assertEqual(outside, {"F1", "F2", "F3"})
                outside = {r.id for r in self.judge(node_set, "X-rho-").rows if r.gates and not r.within}
                self.assertEqual(outside, {"F1", "F2", "F3"})
                outside = [r for r in self.judge(node_set, "X-share").rows if r.gates and not r.within]
                self.assertEqual([r.id for r in outside], ["M1", "M1"])
                mix = self.judge(node_set, "U-mix")
                a1 = mix.names[7]
                self.assertEqual(a1.family, mv.UNNAMED)
                self.assertAlmostEqual(a1.axial, 0.5, delta=2e-3)
                self.assertAlmostEqual(a1.torsion, 0.5, delta=2e-3)
                self.assertEqual(self.judge(node_set, "U-noise").names[7].family, mv.UNNAMED)
                half = self.judge(node_set, "U-half")
                self.assertTrue(any("only 9 modes" in r for r in half.reasons), half.reasons)
                self.assertTrue(any(r.startswith("bending 1: 1 mode") for r in half.reasons), half.reasons)
                t2 = self.judge(node_set, "N-4 T2")
                self.assertEqual([r for r in t2.reasons if "modes were found" in r], [])
                self.assertTrue(any(r.startswith("bending 1: 1 mode") for r in t2.reasons), t2.reasons)
                self.assertIn("torsion 2", [n.label for n in t2.names])

    def test_c1_a_gap_in_the_orders_of_a_family_is_inconclusive(self):
        """CRITIC_WORK C-1: torsion 2 named with no torsion 1 means a mode below the highest one listed
        was not returned: INCONCLUSIVE with its reason, never PASS; the gated rows alone are all inside."""
        for node_set in NODE_SETS:
            with self.subTest(node_set=node_set):
                gap = self.judge(node_set, "C-1 T1->T2")
                self.assertEqual(gap.state, mv.INCONCLUSIVE, gap.report())
                self.assertFalse(gap.passed)
                self.assertIn("torsion 2", [n.label for n in gap.names])
                self.assertNotIn("torsion 1", [n.label for n in gap.names])
                self.assertEqual(gap.reasons, ["torsion 1 is missing below torsion 2: a mode below the "
                                               "highest listed was not returned"])
                self.assertTrue(all(r.within for r in gap.rows if r.gates))
                self.assertEqual(gap.as_data()["state"], "inconclusive")
                self.assertEqual(self.judge(node_set, "R").state, mv.PASS)

    def test_w2_rows_as_text_and_as_data(self):
        result = self.judge("hex", "R")
        data = json.loads(json.dumps(result.as_data(), allow_nan=False))
        self.assertEqual((data["case"], data["state"], data["status"], data["passed"]),
                         ("modal_cantilever", "pass", "PASS", True))
        gated = [(r["id"], r["modes"]) for r in data["rows"] if r["gates"]]
        self.assertEqual(gated, [("F1", [1]), ("F1", [2]), ("F2", [3]), ("F2", [4]), ("F3", [8]),
                                 ("M1", [1, 2]), ("M1", [1, 2]), ("M2", [8])])
        reported = sorted({r["id"] for r in data["rows"] if not r["gates"]})
        self.assertEqual(reported, ["R1", "R2", "R3", "R4"])
        f1 = data["rows"][0]
        self.assertAlmostEqual(f1["value"], 104.568)
        self.assertAlmostEqual(f1["reference"], 104.774, delta=1e-3)
        self.assertAlmostEqual(f1["deviation"], 104.568 / f1["reference"] - 1)
        self.assertEqual([m["family"] for m in data["modes"]][6:8], ["torsion", "axial"])
        self.assertEqual(data["frame"]["long_axis"], "X")
        text = result.report()
        self.assertIn("Overall status     : PASS", text)
        self.assertIn("F1  bending pair 1 (mode 1): 104.568 Hz, reference 104.774 Hz, deviation -0.19", text)
        self.assertIn("gate +-1.0%: within", text)
        self.assertIn("3242.97 Hz  axial 1 ", text)
        inconclusive = self.judge("tet", "U-half")
        self.assertEqual(inconclusive.as_data()["state"], "inconclusive")
        self.assertIn("Overall status     : INCONCLUSIVE", inconclusive.report())
        self.assertIn("Why inconclusive   :", inconclusive.report())

    def test_the_held_end_and_the_frame_follow_the_mesh(self):
        """The beam mirrored (held at x = 400): the same verdict; the held end from the held nodes."""
        p = NODE_SETS["tet"]
        table, displacement = self.sets["tet"]["R"]
        mirrored = p.copy()
        mirrored[:, 0] = L - p[:, 0]
        moved = displacement.copy()
        moved[:, :, 0] *= -1.0                       # the shapes mirrored with the beam
        held = mirrored[mirrored[:, 0] >= L - 1e-9]
        self.assertEqual(mv.held_end(mirrored, held), L)
        self.assertEqual(mv.judge(mirrored, L, table, moved).state, mv.PASS)
        self.assertIsNone(mv.held_end(np.array([[0, 0, 0], [1, 1, 0.5]], dtype=float), [[0, 0, 0]]))


# --------------------------------------------------------------------------- the files of a run
class Files(unittest.TestCase):
    def setUp(self):
        import tempfile
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        from pathlib import Path
        self.folder = Path(tmp.name)

    def write(self, p, ids):
        table, displacement = mode_set(p, R)
        table_path, shapes_path = self.folder / "mode_table.json", self.folder / "mode_shapes.npz"
        table_path.write_text(json.dumps(table), encoding="utf-8")
        with open(shapes_path, "wb") as handle:
            np.savez(handle, modes=np.array([m["mode"] for m in table["modes"]], dtype=np.int64),
                     frequency_hz=np.array([m["frequency_hz"] for m in table["modes"]]),
                     node_ids=np.asarray(ids, dtype=np.int64), displacement=displacement)
        return table_path, shapes_path

    def test_the_case_reads_the_two_files_and_the_mesh_by_node_id(self):
        p = NODE_SETS["hex"]
        ids = np.arange(1, len(p) + 1) * 3
        table_path, shapes_path = self.write(p, ids)
        order = np.random.default_rng(5).permutation(len(p))          # the mesh lists its nodes in another order
        held = ids[p[:, 0] == 0.0]
        result = mv.validate_modal_cantilever(table_path=table_path, shapes_path=shapes_path,
                                              node_ids=ids[order], coordinates=p[order], held_node_ids=held)
        self.assertEqual(result.state, mv.PASS, result.report())

    def test_nodes_the_mesh_does_not_hold_and_other_mismatches_are_inconclusive(self):
        p = NODE_SETS["hex"]
        ids = np.arange(1, len(p) + 1)
        table_path, shapes_path = self.write(p, ids)
        held = ids[p[:, 0] == 0.0]
        result = mv.validate_modal_cantilever(table_path=table_path, shapes_path=shapes_path,
                                              node_ids=ids[1:], coordinates=p[1:], held_node_ids=held)
        self.assertEqual(result.state, mv.INCONCLUSIVE)
        self.assertTrue(result.reasons[0].startswith(mv.NODES_NOT_IN_MESH_LINE), result.reasons)
        result = mv.validate_modal_cantilever(table_path=table_path, shapes_path=shapes_path,
                                              node_ids=ids, coordinates=p, held_node_ids=[10 ** 9])
        self.assertEqual(result.state, mv.INCONCLUSIVE)
        table = json.loads(table_path.read_text(encoding="utf-8"))
        table["modes"][0]["share_of_total"][1] = None                  # a gated share that is null
        table_path.write_text(json.dumps(table), encoding="utf-8")
        result = mv.validate_modal_cantilever(table_path=table_path, shapes_path=shapes_path,
                                              node_ids=ids, coordinates=p, held_node_ids=held)
        self.assertEqual(result.state, mv.INCONCLUSIVE)
        self.assertTrue(any("(null)" in r for r in result.reasons), result.reasons)


# --------------------------------------------------------------------------- W3: the set-up rule
class Rule(unittest.TestCase):
    FIXED = [{"target": "FIXED_END", "dof": [1, 2, 3]}]
    MODAL = {"type": "modal", "modes": 10}

    def branches(self, validation=CASE, analysis=None, constraints=None, tag_dims=None):
        return [b for b, _ in ao.modal_case_problems(
            validation, analysis_spec=self.MODAL if analysis is None else analysis,
            constraints=self.FIXED if constraints is None else constraints, tag_dims=tag_dims)]

    def test_each_branch_alone(self):
        self.assertEqual(self.branches(), [])
        self.assertEqual(self.branches({"case": "Modal_Cantilever"}), [])
        self.assertEqual(self.branches(tag_dims={"FIXED_END": 2}), [])
        rows = {"modal_case_on_static_run": dict(analysis={"nlgeom": False}),
                "modal_case_modes": dict(analysis={"type": "modal", "modes": 9}),
                "modal_case_range": dict(analysis={"type": "modal", "modes": 10, "frequency_range": [0, 9e3]}),
                "modal_case_keys": dict(validation={"case": "modal_cantilever", "density": 7.8e-9})}
        for branch, changes in rows.items():
            with self.subTest(branch=branch):
                self.assertEqual(self.branches(**changes), [branch])
        for constraints in ([], self.FIXED * 2, [{"target": "FIXED_END", "dof": [1, 2]}],
                            [{"target": "FIXED_END", "dof": [1, 2, 3], "value": 0.0}], ["FIXED_END"]):
            with self.subTest(constraints=constraints):
                self.assertEqual(self.branches(constraints=constraints), ["modal_case_support"])
        self.assertEqual(self.branches(tag_dims={"FIXED_END": 1}), ["modal_case_support"])
        self.assertEqual(self.branches(validation={"case": "cantilever_end_load"}), [])
        self.assertEqual(ao.modal_case_problems(None, analysis_spec=self.MODAL, constraints=self.FIXED), [])

    def test_every_static_case_is_still_refused_on_a_modal_run(self):
        for case in STATIC_CASES:
            with self.subTest(case=case):
                found = ao.modal_problems(constraints=self.FIXED, loads=[], symmetry_plane=None,
                                          gravity_present=False, validation={"case": case})
                self.assertEqual([b for b, _ in found], ["modal_with_validation"])
                self.assertIn(f"'{case}'", found[0][1])
                self.assertIn("'modal_cantilever'", found[0][1])
                ids = [f.id for f in pc.check_presolve(constraints=self.FIXED, loads=[], material_name="ss304",
                                                       validation_spec={"case": case}, analysis_spec=self.MODAL)]
                self.assertIn("MODAL_WITH_VALIDATION", ids)
        for block in ({"x": 1}, "text", {"case": 3}):
            with self.subTest(block=block):
                found = ao.modal_problems(constraints=self.FIXED, loads=[], symmetry_plane=None,
                                          gravity_present=False, validation=block)
                self.assertEqual([b for b, _ in found], ["modal_with_validation"])
        self.assertEqual(ao.modal_problems(constraints=self.FIXED, loads=[], symmetry_plane=None,
                                           gravity_present=False, validation=CASE), [])
        self.assertEqual(pc.check_presolve(constraints=self.FIXED, loads=[], material_name="ss304",
                                           validation_spec=CASE, analysis_spec=self.MODAL), [])

    def test_the_presolve_face_test_uses_the_tag_dims_it_is_given(self):
        ids = [f.id for f in pc.check_presolve(constraints=self.FIXED, loads=[], material_name="ss304",
                                               validation_spec=CASE, analysis_spec=self.MODAL,
                                               tag_dims={"FIXED_END": 1})]
        self.assertEqual(ids, ["MODAL_CASE_SUPPORT"])


class Setup(_Project):
    def test_setup_writes_a_modal_run_with_the_case(self):
        path = self.write(m1(validation=CASE))
        text = path.read_text(encoding="utf-8")
        self.assertIn("modal_cantilever", text)
        checked = self.presolve(m1(validation=CASE))
        self.assertEqual((checked["status"], checked["failed_checks"]), ("PRESOLVE_CHECKS_PASSED", []))

    def test_setup_refuses_the_case_otherwise_with_one_line_and_presolve_names_it(self):
        rows = {
            "fewer modes": (m1(validation=CASE, analysis={"type": "modal", "modes": 9}), "MODAL_CASE_MODES",
                            ("at least 10 modes", "'modes' 9")),
            "a range": (m1(validation=CASE, analysis={"type": "modal", "modes": 10, "frequency_range": [0, 5000]}),
                        "MODAL_CASE_RANGE", ("'frequency_range'",)),
            "no held face": (m1(validation=CASE, constraints=[{"target": "FIXED_END", "dof": [1, 2]}]),
                             "MODAL_CASE_SUPPORT", ("ONE end face", "FIXED_END")),
            "two supports": (m1(validation=CASE, constraints=[{"target": "FIXED_END", "dof": [1, 2, 3]},
                                                              {"target": "LOAD_FACE", "dof": [1]}]),
                             "MODAL_CASE_SUPPORT", ("2 constraint entries",)),
            "a key": (m1(validation={"case": "modal_cantilever", "density": 8.58e-9}), "MODAL_CASE_KEYS",
                      ("'density'",)),
            "a static run": (dict(K, validation=CASE), "MODAL_CASE_ON_STATIC_RUN", ("not modal",)),
        }
        for index, (row, (config, check_id, words)) in enumerate(rows.items()):
            with self.subTest(row=row):
                problems = self.refused(config)
                hits = [p for p in problems if "modal_cantilever" in p]
                self.assertEqual(len(hits), 1, problems)
                for word in words:
                    self.assertIn(word, hits[0])
                checked = self.presolve(config, run=f"hand_{index}")
                by_id = {c["id"]: c["message"] for c in checked["failed_checks"]}
                self.assertIn(check_id, by_id, checked["failed_checks"])
                self.assertEqual(by_id[check_id], hits[0])

    def test_the_available_cases_line_names_the_modal_case(self):
        problems = self.refused(m1(validation={"case": "magic"}))
        self.assertTrue(any("modal_cantilever (a modal run only" in p for p in problems), problems)


# --------------------------------------------------------------------------- RUN: the modal path of run.py
VALIDATED_TEXT = ('MATERIAL = "ss304"\n'
                  'CONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]\n'
                  'LOADS = []\n'
                  'ANALYSIS = {"type": "modal", "modes": 10}\n'
                  'VALIDATION = {"case": "modal_cantilever"}\n')


def modal_result(table: dict, displacement: np.ndarray, ids: np.ndarray):
    """A ModalResult (G5.1.2.c) holding a formula-built set: total mass 1 in every column, so each
    mode's share_of_total equals the effective mass written here."""
    rows = table["modes"]
    f = np.array([r["frequency_hz"] for r in rows])
    omega = 2 * math.pi * f
    effective = np.array([r["share_of_total"] for r in rows])
    built = modal_results.ModalTable(
        modes=[r["mode"] for r in rows], eigenvalue=omega ** 2, omega=omega, frequency=f,
        imaginary=np.zeros(len(rows)), participation=np.zeros((len(rows), 6)), effective_mass=effective,
        effective_mass_total=effective.sum(axis=0), total_mass=np.ones(6), fraction=None)
    shapes = [modal_results.ModeShape(r["mode"], r["frequency_hz"], ids.copy(), displacement[i], 0)
              for i, r in enumerate(rows)]
    return modal_results.ModalResult(built, shapes)


class RunPath(_Base):
    def setUp(self):
        super().setUp()
        self.sets = {name: sets(p) for name, p in NODE_SETS.items()}

    def run_set(self, node_set: str, name: str):
        from tests import _project_builder as beam
        from solving import pygccx_builder

        run = f"v_{node_set}_{name.replace('+', 'p').replace('-', '_').replace(' ', '_').replace('>', '')}"
        beam.write_run_text(self.project, run, VALIDATED_TEXT)
        p = NODE_SETS[node_set]
        ids = np.arange(1, len(p) + 1, dtype=np.int64)
        table, displacement = self.sets[node_set][name]
        result = modal_result(table, displacement, ids)
        solver = script_copying(self.root / f"solver_{run}", fixture_text("tet", "dat"), fixture_text("tet", "frd"))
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

        with self.modal_core(run, node_set, solver) as seen, \
                mock.patch.object(pygccx_builder, "create_model", side_effect=create_model), \
                mock.patch.object(run_module, "modal_completion", return_value=result):
            code, exc, out, err = self.start(run)
        self.assertEqual(seen["calls"], [])
        return run, code, exc, out, err

    def report_data(self, run):
        path = run_layout.validation_report_file(self.results(run))
        return json.loads(path.read_text(encoding="utf-8"))

    def test_run_pass_fail_inconclusive_on_hex_and_tet(self):
        for node_set in NODE_SETS:
            with self.subTest(node_set=node_set, set="R"):
                run, code, exc, out, err = self.run_set(node_set, "R")
                self.assertEqual((code, exc), (0, None), err)
                summary = self.summary(run)
                self.assertIn("Status      : COMPLETED - result trusted", summary)
                self.assertIn("VALIDATION\n" + "-" * 70 + "\nMODAL VALIDATION (modal_cantilever", summary)
                self.assertIn("Overall status     : PASS", summary)
                self.assertNotIn("Not trusted", summary)
                self.assertEqual(self.report_data(run)["state"], "pass")
                self.assertIn("Overall status     : PASS",
                              run_layout.validation_file(self.results(run)).read_text(encoding="utf-8"))
                self.assertIn("Overall status     : PASS", out)
            for name, word in (("X-rho+", "fail"), ("U-half", "inconclusive"), ("C-1 T1->T2", "inconclusive")):
                with self.subTest(node_set=node_set, set=name):
                    run, code, exc, out, err = self.run_set(node_set, name)
                    self.assertEqual((code, exc), (2, None), err)
                    summary = self.summary(run)
                    self.assertIn("Status      : COMPLETED - RESULT NOT TRUSTED", summary)
                    line = run_module.MODAL_CASE_LINES[word]
                    self.assertIn(f"Not trusted : {line}", summary)
                    self.assertIn(f"modal_cantilever: {word} (", line)
                    self.assertEqual(self.report_data(run)["state"], word)
                    self.assertIn(f"EXIT CODE 2 - RESULT NOT TRUSTED: {line}.", out)
                    self.assertTrue(run_layout.mode_table_file(self.results(run)).is_file())
                    self.assertFalse(self.marker(run).exists())

    def test_a_modal_run_without_the_case_reads_no_mesh_node_and_says_so(self):
        self.assertEqual(run_module._modal_case_of(None), None)
        self.assertEqual(run_module._modal_case_of({"case": "Modal_Cantilever"}), "modal_cantilever")
        self.assertEqual(run_module._modal_case_of({"case": "cantilever_end_load"}), None)
        self.assertNotIn("validation", run_module.NO_MODAL_CASE_LINE.lower())


if __name__ == "__main__":
    unittest.main()
