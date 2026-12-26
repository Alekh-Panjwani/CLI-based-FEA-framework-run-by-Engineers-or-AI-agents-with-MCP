"""
Unit tests for the validation case "cantilever_plastic_large_deflection"
(postprocessing/plastic_ld_validation.py): the verdict logic and the break tests of the Tester's
PREREG_1 that can be done at unit level.

Run with:
    python -m unittest tests.test_plastic_ld_validation -v

All inputs are SYNTHETIC: displacement fields manufactured from the first-principles reference
itself (plane sections on a regular node cloud), a hand-made reaction field, and minimal solved-input
files. No finite-element solve is run. A PASS here shows that the code agrees with its own reference on
an exact field, not that CalculiX is right; the real links (the twin's and control's config read in
run.py, the real solved .inp, the real reactions) are covered only by real solves.
"""

import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from core import pipeline_config as cfg, run_layout
from core.logging_setup import PipelineError
from postprocessing import plastic_ld_reference as ref
from postprocessing import plastic_ld_validation as pv

REPO = Path(__file__).resolve().parent.parent
MATERIAL = json.loads((REPO / "core/materials/library/benchmark_plastic_finite_strain.json")
                      .read_text(encoding="utf-8"))
MATERIAL = dict(MATERIAL)
MATERIAL.setdefault("name", "benchmark_plastic_finite_strain")

L, B, H = 400.0, 20.0, 20.0
E_MOD, NU = 21000.0, 0.3
KGA = ref.shear_stiffness(E_MOD, NU, B, H)
LAW = ref.SectionLaw.from_material(MATERIAL, B, H)
ELEMENT_SIZE = 4.0
YC = ZC = 10.0
TOL_UNSET = {"dy": None, "ds": None, "R": None, "C4": None}     # what the constants were before they were set
TOL_OK = {"dy": 0.006, "ds": 0.003, "R": 0.006, "C4": 0.003}   # the PREREG floors: inside the 350 N window

# the layers of the synthetic node cloud: the clamp, the slabs at 20 and 30 mm, the tip
LAYERS = [0.0] + [20.0 + d for d in (-4.0, -2.0, 0.0, 2.0, 4.0)] + [30.0 + d for d in (-4.0, -2.0, 0.0, 2.0, 4.0)] + [L]
GRID = np.linspace(0.0, 20.0, 7)


def _cloud():
    xyz = []
    for x in LAYERS:
        for y in GRID:
            for z in GRID:
                xyz.append((x, y, z))
    return np.array(xyz)


XYZ = _cloud()
N_NODES = len(XYZ)
IDS = np.arange(1, N_NODES + 1)
CLAMP_IDS = [int(i) for i, p in zip(IDS, XYZ) if p[0] == 0.0]
FACE_IDS = [int(i) for i, p in zip(IDS, XYZ) if p[0] == L]
NODE_SETS = {"FIXED_END": CLAMP_IDS, "LOAD_FACE": FACE_IDS}


def _pose_nl(p, x):
    """(x_axis_advance, y, phi) of the large-deflection reference at arclength x, in the load direction."""
    if x == 0.0:
        return 0.0, 0.0, 0.0
    if x == L:
        r = ref.large_deflection_from_clamp(p, L, 0.0, LAW, KGA, 200)
        return r["x_tip"], r["y_tip"], r["phi_tip"]
    r = ref.large_deflection_from_clamp(p, L, x, LAW, KGA, 200)
    return (r["M0"] - r["moment_station"]) / p, r["y_station"], r["phi_station"]


def _pose_lin(p, x):
    if x == 0.0:
        return 0.0, 0.0, 0.0
    phi = ref.linear_twin_station_angle(p, L, x, LAW)
    y = ref._gauss_panels(lambda xi: ref.linear_twin_station_angle(p, L, xi, LAW), 0.0, x, 8) + p * x / KGA
    return x, y, phi


def _pose_control(p, x):
    ei = E_MOD * B * H ** 3 / 12.0
    phi = p / ei * (L * x - x * x / 2.0)
    y = p / ei * (L * x * x / 2.0 - x ** 3 / 6.0) + p * x / KGA
    return x, y, phi


def parsed_from_poses(pose, p, sign=-1.0, with_reactions=True, tip_moment_x=None, linear=False):
    """A parsed-results dict whose displacement field is plane sections placed by `pose(x)`. `sign`
    is the load direction along y (-1 = down). The reaction field of the clamp (if asked) carries
    sum RF_y = +P (opposite to the load) and a moment about the origin of P times `tip_moment_x`.
    linear=True builds a GEOMETRICALLY LINEAR field (PREREG_2): u_x = -sign eta theta and u_y has no
    cos term, i.e. the eta coefficient of u_x is theta itself, not sin(theta); this is what a
    linear-twin solve carries. (Round 1's fixture put sin(phi) into the twin, the defect PREREG_2 fixes.)"""
    disp = np.zeros((N_NODES, 3))
    cache = {x: pose(p, x) for x in sorted(set(LAYERS))}
    for k, (x, y, z) in enumerate(XYZ):
        adv, yax, phi = cache[x]
        eta = y - YC
        if linear:
            disp[k, 0] = adv - x + (-sign) * eta * phi
            disp[k, 1] = sign * yax
        else:
            disp[k, 0] = adv - x + (-sign) * eta * math.sin(phi)
            disp[k, 1] = sign * yax + eta * (math.cos(phi) - 1.0)
    nodal_force = np.zeros((N_NODES, 3))
    if with_reactions:
        m_arm = cache[L][0] if tip_moment_x is None else tip_moment_x
        clamp = [i for i, pt in enumerate(XYZ) if pt[0] == 0.0]
        eta_c = XYZ[clamp, 1] - YC
        nodal_force[clamp, 1] = -sign * p / len(clamp)
        nodal_force[clamp, 0] = (p * m_arm / np.sum(eta_c ** 2)) * eta_c
    peeq = np.zeros(N_NODES)
    mises = np.zeros(N_NODES)
    return {"node_ids": IDS.copy(), "coordinates": XYZ.copy(), "displacement": disp,
            "nodal_force": nodal_force, "peeq": peeq, "mises": mises}


_FIELD_CACHE: dict = {}


def fields(p):
    """(nl, lin) parsed dicts at load p, cached (the construction is the slow part)."""
    if p not in _FIELD_CACHE:
        nl = parsed_from_poses(_pose_nl, p)
        nl["peeq"][0] = 0.012
        _FIELD_CACHE[p] = (nl, parsed_from_poses(_pose_lin, p, linear=True))
    return _FIELD_CACHE[p]


def control_fields(p=40.0):
    key = ("c", p)
    if key not in _FIELD_CACHE:
        _FIELD_CACHE[key] = parsed_from_poses(_pose_control, p)
    return _FIELD_CACHE[key]


def inp_text(element_type="C3D10", nlgeom=False, n_nodes=N_NODES, plastic_rows=None, static=None):
    rows = plastic_rows or [(float(r["true_stress"]), float(r["plastic_strain"]))
                            for r in MATERIAL["plasticity"]["hardening_curve"]]
    lines = ["*HEADING", "** MODEL KEYWORDS", "*NODE"]
    lines += [f"{i}, 0., 0., 0." for i in range(1, n_nodes + 1)]
    lines += [f"*ELEMENT, TYPE={element_type}, ELSET=BODY", "1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10", "2, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10",
              "*MATERIAL, NAME=BENCHMARK_PLASTIC_FINITE_STRAIN", "*ELASTIC,TYPE=ISO", "2.1e4,0.3,294.",
              "*PLASTIC"]
    lines += [f"{s:.7e},{e:.7e},2.94e+02" for s, e in rows]
    lines += ["*STEP,NLGEOM" if nlgeom else "*STEP,NLGEOM=NO", "*STATIC",
              static or "5.0000000e-02,1.0000000e+00,1.0000000e-05,5.0000000e-02", "*CLOAD", "999,2,-350.", "*END STEP"]
    return "\n".join(lines) + "\n"


def write_run(project: Path, name: str, parsed, *, element_size=ELEMENT_SIZE, inp=None, results=True):
    root = run_layout.run_root(project, name)
    (root / "mesh").mkdir(parents=True, exist_ok=True)
    (root / "mesh" / "mesh_state.json").write_text(json.dumps(
        {"state_version": 1, "built": True, "mesher_type": "tet", "element_size": element_size, "stats": {}}),
        encoding="utf-8")
    raw = run_layout.raw_dir(root)
    raw.mkdir(parents=True, exist_ok=True)
    if inp is not None:
        (raw / f"proj_{name}.inp").write_text(inp, encoding="utf-8")
    if results and parsed is not None:
        np.savez(run_layout.parsed_results_file(run_layout.results_dir(root)), **parsed)
    return root


def sibling_config(force, material="benchmark_plastic_finite_strain", plasticity=True, nlgeom=False):
    return {"force_n": force, "material": material, "plasticity": plasticity, "nlgeom": nlgeom}


def spec_for(p, role="plastic_nlgeom", **override):
    s = {"role": role, "target": "LOAD_FACE", "clamp_target": "FIXED_END", "direction": 1,
         "force": -p, "length": L, "width": B, "height": H, "station": 20.0, "slab_half_width": ELEMENT_SIZE,
         "control_run": "ctl", "twin_run": "lin", "force_n": -p, "clamp_dofs": [1, 2, 3],
         "plasticity": True, "nlgeom": role == "plastic_nlgeom",
         "twin_config": sibling_config(-p), "control_config": sibling_config(-40.0)}
    s.update(override)
    return s


class Project:
    """A throw-away project holding the nl run, its twin and its control."""

    def __init__(self, p=350.0, **kw):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "proj"
        self.p = p
        nl, lin = fields(p)
        self.nl = nl
        self.run_dir = write_run(self.dir, "nl", nl, inp=kw.get("nl_inp", inp_text(nlgeom=True)))
        write_run(self.dir, "lin", lin, inp=kw.get("lin_inp", inp_text()),
                  element_size=kw.get("lin_size", ELEMENT_SIZE), results=kw.get("lin_results", True))
        write_run(self.dir, "ctl", control_fields(), inp=kw.get("ctl_inp", inp_text()),
                  results=kw.get("ctl_results", True))

    def close(self):
        self.tmp.cleanup()

    def validate(self, parsed=None, spec=None, tolerances=TOL_OK, material=MATERIAL):
        return pv.validate_cantilever_plastic_large_deflection(
            parsed if parsed is not None else self.nl, NODE_SETS,
            spec if spec is not None else spec_for(self.p), material,
            project_dir=self.dir, run_dir=self.run_dir, tolerances=tolerances)


def checks_by_name(result):
    return {c.name: c for c in result.checks}


class ProjectCase(unittest.TestCase):
    P = 350.0
    project_kwargs: dict = {}

    @classmethod
    def setUpClass(cls):
        cls.project = Project(cls.P, **cls.project_kwargs)

    @classmethod
    def tearDownClass(cls):
        cls.project.close()


# --------------------------------------------------------------------------- #
# The verdict function on its own
# --------------------------------------------------------------------------- #

class VerdictOrderTests(unittest.TestCase):
    def check(self, status, name="X"):
        return pv.Check(name, "gated", status, "detail")

    def test_pass_needs_every_check_met(self):
        self.assertEqual(pv._verdict([self.check("met"), self.check("met")])[0], "pass")
        self.assertEqual(pv._verdict([self.check("met"), self.check("not_gateable")])[0], "inconclusive")

    def test_inconclusive_data_comes_before_a_miss(self):
        self.assertEqual(pv._verdict([self.check("missed"), self.check("inconclusive")])[0], "inconclusive")

    def test_a_gated_miss_beats_a_clause_that_is_not_gateable(self):
        state, reason = pv._verdict([self.check("missed", "C1"), self.check("not_gateable", "C2")])
        self.assertEqual(state, "fail")
        self.assertIn("C1", reason)

    def test_classify_never_compares_with_an_unset_or_nonfinite_value(self):
        for error in (None, float("nan"), float("inf")):
            self.assertEqual(pv._classify("C2", error, 0.01, None, None).status, "inconclusive")
        unset = pv._classify("C2", 0.0001, None, "tolerance X UNSET - NO VERDICT", None)
        self.assertEqual(unset.status, "not_gateable")
        self.assertIn("UNSET", unset.detail)
        self.assertEqual(pv._classify("C2", 0.0001, 0.01, None, 0.005).status, "not_gateable")   # above ceiling
        self.assertEqual(pv._classify("C2", 0.0001, 0.004, None, 0.005).status, "met")
        self.assertEqual(pv._classify("C2", -0.02, 0.01, None, None).status, "missed")

    def test_the_tolerance_resolver_names_every_unusable_value(self):
        usable, problems = pv._resolve_tolerances(TOL_UNSET)
        self.assertEqual(set(problems), {"dy", "ds", "R", "C4"})          # all ship unset
        self.assertTrue(all("UNSET - NO VERDICT" in p for p in problems.values()))
        for bad, word in ((float("nan"), "not finite"), (float("inf"), "not finite"), (0.0, "not positive"),
                          (-0.01, "not positive"), ("0.01", "not a number"), (True, "not a number")):
            _, problems = pv._resolve_tolerances({"dy": bad, "ds": 0.003, "R": 0.006, "C4": 0.003})
            self.assertIn(word, problems["dy"], msg=repr(bad))
        _, problems = pv._resolve_tolerances({"dy": 0.01, "ds": 0.003, "R": 0.006, "C4": 0.02})
        self.assertIn("above its cap", problems["C4"])
        with self.assertRaises(PipelineError):
            pv._resolve_tolerances({"nonsense": 1.0})

    def test_the_f1_status_note_is_at_the_case_constants_verbatim(self):
        """Amendment A10.1, checked by grep: the exact line, and the old 'filled in only from ... CALIBRATION_RESULT'."""
        CURRENT = ("CURRENT (2026-12-17): the 'PENDING: menu path' above is dated; the case now has a menu path "
                   "(guided setup, known-answer entry, tagging/setup_run.py). It stays tet-only with PROVISIONAL tolerances.")
        note = ("STATUS: round-1 calibration ended INCONCLUSIVE (stop rule S8): the linear-twin d(sin) observable was "
                "wrong (sin versus theta); round 2 fixed the observable (theta); verification passed V1, V2, V3 on "
                "out-of-sample cells; tolerances are PROVISIONAL; the case is still without a menu path "
                "(INCOMPLETE, PENDING: menu path)")
        source = (REPO / "core/pipeline_config.py").read_text(encoding="utf-8")
        self.assertIn("# " + note + "\n", source)
        self.assertIn("# " + note + "\n# " + CURRENT + "\n", source)      # G2.8.3.a: current line right after
        self.assertNotIn("filled in only from the Tester's CALIBRATION_RESULT", source)

    def test_the_shipped_tolerances_are_the_prereg_2_section_4_values(self):
        """PROVISIONAL constants, exactly as PREREG_2 section 4.2 states them (fractions)."""
        want = {"VALIDATION_PLASTIC_LD_DY_REL_TOL": 0.006, "VALIDATION_PLASTIC_LD_DSIN_REL_TOL": 0.004,
                "VALIDATION_PLASTIC_LD_R_PP_TOL": 0.006, "VALIDATION_PLASTIC_LD_C4_REL_TOL": 0.003}
        for name, value in want.items():
            self.assertEqual(getattr(cfg, name), value, name)
        self.assertLessEqual(cfg.VALIDATION_PLASTIC_LD_C4_REL_TOL, cfg.VALIDATION_PLASTIC_LD_C4_CAP)
        source = (REPO / "core/pipeline_config.py").read_text(encoding="utf-8")
        for name in want:                                            # each carries a PROVISIONAL, source-naming docstring
            self.assertRegex(source, name + r" = [0-9.]+\n\"\"\"PROVISIONAL\.", msg=name)
        self.assertIn("ASSUMED FLOOR", source)

    def test_the_shipped_pass_sentence_quotes_the_shipped_tolerances(self):
        """PASS_SENTENCE says 0.6 / 0.4 / 0.6 / 0.3: it must follow the constants."""
        quoted = " / ".join(f"{100.0 * v:g}" for v in (
            cfg.VALIDATION_PLASTIC_LD_DY_REL_TOL, cfg.VALIDATION_PLASTIC_LD_DSIN_REL_TOL,
            cfg.VALIDATION_PLASTIC_LD_R_PP_TOL, cfg.VALIDATION_PLASTIC_LD_C4_REL_TOL))
        self.assertEqual(quoted, "0.6 / 0.4 / 0.6 / 0.3")
        self.assertIn("consistency within " + quoted, pv.PASS_SENTENCE)


# --------------------------------------------------------------------------- #
# The nlgeom role on an exact synthetic field
# --------------------------------------------------------------------------- #

class NlgeomRoleAt350(ProjectCase):
    def test_exact_field_with_all_tolerances_set_passes_and_says_consistency_only(self):
        r = self.project.validate()
        self.assertEqual(r.state, "pass", msg=r.reason + "\n" + r.report())
        self.assertTrue(r.passed)
        text = r.report()
        self.assertIn(pv.SCOPE_SENTENCE, text)
        self.assertIn("on the calibration cells this is consistency only", text)
        self.assertIn(pv.PASS_SENTENCE, text)
        self.assertIn("PROVISIONAL", text)
        by = checks_by_name(r)
        for name in ("C1.lever_arm", "C1F.force_sum", "C2.e_dy", "C2.e_dsin", "C3.e_R", "C3.e_Rs", "C4.e_control"):
            self.assertEqual(by[name].status, "met", msg=name)
        # the estimator is exact on an exact plane-section field to a small fraction of any tolerance
        for key in ("e_dy", "e_dsin", "e_R", "e_Rs", "e_C4"):
            self.assertLess(abs(r.numbers[key]), 6e-4, msg=key)

    def test_the_report_json_is_strict_json(self):
        for tolerances in (TOL_OK, TOL_UNSET):
            data = self.project.validate(tolerances=tolerances).as_data()
            text = json.dumps(data, allow_nan=False)           # raises on NaN or infinity
            self.assertEqual(json.loads(text)["case"], pv.CASE)

    def test_the_report_text_is_read_correctly_by_the_html_report_writer(self):
        """The one consumer of validation.txt that parses the text (viewing/report_writer.py): a PASS, a
        FAIL and an INCONCLUSIVE result must come out as passed True, False and None (no verdict)."""
        from viewing import report_writer
        wrong = parsed_from_poses(_pose_nl, self.P, tip_moment_x=L)
        wrong["peeq"][0] = 0.012
        for result, expected in ((self.project.validate(), True), (self.project.validate(parsed=wrong), False),
                                 (self.project.validate(tolerances=TOL_UNSET), None)):
            parsed = report_writer._parse_validation(result.report())
            self.assertIs(parsed["data"]["passed"], expected, msg=result.state)
            self.assertEqual(parsed["data"]["case"], pv.CASE)

    def test_all_tolerances_unset_is_inconclusive_with_every_error_still_printed(self):
        r = self.project.validate(tolerances=TOL_UNSET)
        self.assertEqual(r.state, "inconclusive")
        self.assertFalse(r.passed)
        text = r.report()
        for name in ("VALIDATION_PLASTIC_LD_DY_REL_TOL", "VALIDATION_PLASTIC_LD_DSIN_REL_TOL",
                     "VALIDATION_PLASTIC_LD_R_PP_TOL", "VALIDATION_PLASTIC_LD_C4_REL_TOL"):
            self.assertIn(f"tolerance {name} UNSET - NO VERDICT", text)
        by = checks_by_name(r)
        for name in ("C2.e_dy", "C2.e_dsin", "C3.e_R", "C3.e_Rs", "C4.e_control"):
            self.assertEqual(by[name].status, "not_gateable", msg=name)
            self.assertIsNotNone(by[name].error, msg=name)          # computed and carried
            self.assertIsNone(by[name].tolerance, msg=name)
        self.assertIn("UNSET", text)
        self.assertEqual(r.as_data()["tolerances"]["VALIDATION_PLASTIC_LD_DY_REL_TOL"], None)

    def test_one_unset_tolerance_alone_blocks_a_pass(self):
        for key in ("dy", "ds", "R", "C4"):
            tol = dict(TOL_OK)
            tol[key] = None
            r = self.project.validate(tolerances=tol)
            self.assertEqual(r.state, "inconclusive", msg=key)
            self.assertFalse(r.passed)

    def test_nan_tolerance_or_error_gives_inconclusive(self):
        tol = dict(TOL_OK)
        tol["dy"] = float("nan")
        r = self.project.validate(tolerances=tol)
        self.assertEqual(r.state, "inconclusive")
        self.assertIn("not finite", r.report())
        # a NaN error (poisoned displacement): the fit fails or the error is not finite, never a pass
        poisoned = copy.deepcopy(self.project.nl)
        slab_rows = [i for i, pt in enumerate(XYZ) if pt[0] == 20.0][:3]
        poisoned["displacement"][slab_rows, 0] = np.nan
        r = self.project.validate(parsed=poisoned)
        self.assertEqual(r.state, "inconclusive")
        self.assertEqual(checks_by_name(r)["C0.fe_fit"].status, "inconclusive")
        self.assertFalse(r.passed)

    def test_ceilings_are_computed_at_run_time_and_printed(self):
        r = self.project.validate()
        self.assertAlmostEqual(100 * r.ceilings["d_sin"], 1.537, delta=0.003)
        self.assertAlmostEqual(100 * r.ceilings["dy"], 1.267, delta=0.004)
        self.assertIn("Discrimination ceilings", r.report())

    def test_a_tolerance_above_the_ceiling_is_not_gateable(self):
        tol = dict(TOL_OK)
        tol["dy"] = 0.0135                      # above the 1.267 percent ceiling at 350 N
        r = self.project.validate(tolerances=tol)
        self.assertEqual(r.state, "inconclusive")
        self.assertEqual(checks_by_name(r)["C2.e_dy"].status, "not_gateable")

    def test_reported_items_are_present(self):
        r = self.project.validate()
        text = r.report()
        for word in ("atan2", "whole-tip y vs from-clamp", "station 30 mm", "finite-strain", "Et = H", "max PEEQ",
                     "twin's own e_dy", "plastic zone length"):
            self.assertIn(word, text)
        self.assertEqual(r.numbers["stations"][0]["station_mm"], 30.0)

    # ---- C1 and C1F --------------------------------------------------------------------
    def test_c1_undeformed_lever_arm_fails(self):                # B9 (N-5): M0 = P L instead of P x_tip
        wrong = parsed_from_poses(_pose_nl, self.P, tip_moment_x=L)
        wrong["peeq"][0] = 0.012
        r = self.project.validate(parsed=wrong)
        self.assertEqual(checks_by_name(r)["C1.lever_arm"].status, "missed")
        self.assertEqual(r.state, "fail")
        self.assertAlmostEqual(100 * checks_by_name(r)["C1.lever_arm"].error, 2.2138, delta=0.01)

    def test_c1_miss_is_a_fail_even_when_another_clause_is_not_gateable(self):
        wrong = parsed_from_poses(_pose_nl, self.P, tip_moment_x=L)
        wrong["peeq"][0] = 0.012
        r = self.project.validate(parsed=wrong, tolerances=TOL_UNSET)
        self.assertEqual(r.state, "fail")

    def test_c1f_force_sum_break_fails(self):                    # B10: reactions x 1.001
        scaled = copy.deepcopy(self.project.nl)
        scaled["nodal_force"] = scaled["nodal_force"] * 1.001
        r = self.project.validate(parsed=scaled)
        self.assertEqual(checks_by_name(r)["C1F.force_sum"].status, "missed")
        self.assertEqual(r.state, "fail")

    def test_missing_reactions_or_an_empty_clamp_mask_is_inconclusive(self):
        no_rf = {k: v for k, v in self.project.nl.items() if k != "nodal_force"}
        r = self.project.validate(parsed=no_rf)
        self.assertEqual(r.state, "inconclusive")
        self.assertEqual(checks_by_name(r)["C1.lever_arm"].status, "inconclusive")
        r = pv.validate_cantilever_plastic_large_deflection(
            self.project.nl, {"LOAD_FACE": FACE_IDS, "FIXED_END": []}, spec_for(self.P), MATERIAL,
            project_dir=self.project.dir, run_dir=self.project.run_dir, tolerances=TOL_OK)
        self.assertEqual(r.state, "inconclusive")

    # ---- B1, B8: wrong data in the nl role -------------------------------------------------
    def test_b1_lin_twin_results_in_the_nl_role_fail_c2_and_c3(self):
        lin = fields(self.P)[1]
        r = self.project.validate(parsed=lin)
        by = checks_by_name(r)
        for name in ("C2.e_dy", "C2.e_dsin", "C3.e_R", "C3.e_Rs"):
            self.assertEqual(by[name].status, "missed", msg=name)
        self.assertEqual(r.state, "fail")

    def test_b8_the_elastic_control_in_the_plastic_role_is_inconclusive(self):
        r = self.project.validate(parsed=control_fields())
        self.assertEqual(r.state, "inconclusive")
        self.assertEqual(checks_by_name(r)["C1.lever_arm"].status, "inconclusive")

    # ---- B2 to B7: broken reference, edited in a scratch way (monkeypatch) --------------------
    def _with_reference(self, patch_law=None, wrong_lever=False):
        original_from_material = ref.SectionLaw.from_material
        original_station = ref.large_deflection_from_station
        patches = []
        if patch_law is not None:
            patches.append(mock.patch.object(ref.SectionLaw, "from_material",
                                             classmethod(lambda cls, m, w, h: patch_law(original_from_material(m, w, h)))))
        if wrong_lever:
            # the reference function as the validator's gate calls it is edited; the ceilings, which
            # the reference module computes by itself, are left alone (as in a scratch edit of one function)
            def broken(force, remaining, start_angle, law, kga, n_steps=ref.N_STEPS_GATE):
                real = dict(original_station(force, remaining, start_angle, law, kga, n_steps))
                wl = ref.wrong_lever_arm(force, L, L - remaining, start_angle, law, kga, n_steps)
                real.update(dy=wl["dy"], d_sin=wl["d_sin"])
                return real

            class Proxy:
                def __getattr__(self, name):
                    return broken if name == "large_deflection_from_station" else getattr(ref, name)

            patches.append(mock.patch.object(pv, "ref", Proxy()))
        for p in patches:
            p.start()
        try:
            return self.project.validate()
        finally:
            for p in patches:
                p.stop()

    def test_b2_to_b6_wrong_material_in_the_reference_fail_c2(self):
        variants = {
            "B2": lambda lw: lw.scaled(1.2, 1.2),
            "B3": lambda lw: ref.SectionLaw.from_tangent(lw.E, lw.sy, lw.H, lw.b, lw.h, lw.limit),
            "B4": lambda lw: lw.scaled(1.2, 1.0),
            "B5": lambda lw: lw.scaled(1.0, 1.2),
            "B6": lambda lw: lw.scaled(0.8, 1.0),
        }
        for name, patch in variants.items():
            r = self._with_reference(patch_law=patch)
            self.assertEqual(checks_by_name(r)["C2.e_dy"].status, "missed", msg=name)
            self.assertEqual(checks_by_name(r)["C2.e_dsin"].status, "missed", msg=name)
            self.assertEqual(r.state, "fail", msg=name)

    def test_b7_wrong_lever_arm_in_the_reference_fails_c2(self):
        r = self._with_reference(wrong_lever=True)
        self.assertEqual(checks_by_name(r)["C2.e_dy"].status, "missed")
        self.assertEqual(checks_by_name(r)["C2.e_dsin"].status, "missed")
        self.assertEqual(r.state, "fail")

    def test_the_unbroken_code_still_passes_where_the_breaks_fail(self):
        self.assertEqual(self.project.validate().state, "pass")

    # ---- C0 -------------------------------------------------------------------------------
    def test_station_other_than_20_is_inconclusive(self):
        r = self.project.validate(spec=spec_for(self.P, station=30.0))
        self.assertEqual(r.state, "inconclusive")
        self.assertIn("C0.station", checks_by_name(r))
        self.assertEqual(checks_by_name(r)["C0.station"].status, "inconclusive")

    def test_slab_half_width_other_than_the_element_size_is_inconclusive(self):
        r = self.project.validate(spec=spec_for(self.P, slab_half_width=3.0))
        self.assertEqual(checks_by_name(r)["C0.slab"].status, "inconclusive")
        self.assertEqual(r.state, "inconclusive")

    def test_unusable_run_roles_and_keys_raise(self):
        with self.assertRaises(PipelineError):
            self.project.validate(spec=spec_for(self.P, role="plastic_lin"))
        broken = spec_for(self.P)
        del broken["clamp_target"]
        with self.assertRaises(PipelineError):
            self.project.validate(spec=broken)

    def test_missing_sibling_configs_are_inconclusive_not_a_pass(self):
        r = self.project.validate(spec=spec_for(self.P, twin_config=None))
        self.assertEqual(r.state, "inconclusive")
        self.assertEqual(checks_by_name(r)["C0.twin_config"].status, "inconclusive")
        r = self.project.validate(spec=spec_for(self.P, control_config=None))
        self.assertEqual(checks_by_name(r)["C0.control_config"].status, "inconclusive")
        self.assertEqual(r.state, "inconclusive")

    def test_twin_material_or_analysis_or_force_mismatch_is_inconclusive(self):
        cases = {
            "C0.twin_material": spec_for(self.P, twin_config=sibling_config(-self.P, material="ss304")),
            "C0.twin_analysis": spec_for(self.P, twin_config=sibling_config(-self.P, nlgeom=True)),
            "C0.twin_force": spec_for(self.P, twin_config=sibling_config(-self.P * 1.01)),
            "C0.twin_direction": spec_for(self.P, twin_config=sibling_config(self.P)),
        }
        for name, spec in cases.items():
            r = self.project.validate(spec=spec)
            self.assertEqual(r.state, "inconclusive", msg=name)
            self.assertEqual(checks_by_name(r)[name].status, "inconclusive", msg=name)

    def test_this_run_with_nlgeom_off_or_plasticity_off_is_inconclusive(self):
        for key in ("nlgeom", "plasticity"):
            r = self.project.validate(spec=spec_for(self.P, **{key: False}))
            self.assertEqual(r.state, "inconclusive", msg=key)
            self.assertEqual(checks_by_name(r)["C0.analysis"].status, "inconclusive")

    def test_hex_fixture_is_inconclusive_with_no_numbers(self):                  # B13
        with tempfile.TemporaryDirectory() as tmp:
            hex_dir = Path(tmp) / "p"
            nl = self.project.nl
            run_dir = write_run(hex_dir, "nl", nl, inp=inp_text(element_type="C3D20R", nlgeom=True))
            r = pv.validate_cantilever_plastic_large_deflection(
                nl, NODE_SETS, spec_for(self.P), MATERIAL, project_dir=hex_dir, run_dir=run_dir, tolerances=TOL_OK)
        self.assertEqual(r.state, "inconclusive")
        self.assertTrue(r.no_numbers)
        self.assertEqual(r.numbers.get("e_dy"), None)
        self.assertIn("Not measured for this element type", r.reason)
        self.assertIn("No numbers are given", r.report())

    def test_first_order_tet_fixtures_are_inconclusive_with_no_numbers(self):    # G6.4.2.a
        plain = inp_text(nlgeom=True)
        mixed = plain.replace("*ELEMENT, TYPE=C3D10",
                              "*ELEMENT, TYPE=C3D4, ELSET=BODY\n99, 1, 2, 3, 4\n*ELEMENT, TYPE=C3D10", 1)
        for inp, types in ((inp_text(element_type="C3D4", nlgeom=True), "(C3D4)"), (mixed, "(C3D10, C3D4)")):
            with self.subTest(types=types), tempfile.TemporaryDirectory() as tmp:
                project = Path(tmp) / "p"
                run_dir = write_run(project, "nl", self.project.nl, inp=inp)
                r = pv.validate_cantilever_plastic_large_deflection(
                    self.project.nl, NODE_SETS, spec_for(self.P), MATERIAL, project_dir=project,
                    run_dir=run_dir, tolerances=TOL_OK)
                self.assertEqual(r.state, "inconclusive")
                self.assertEqual(checks_by_name(r)["C0.element_type"].status, "inconclusive")
                self.assertTrue(r.no_numbers)
                self.assertIsNone(r.numbers.get("e_dy"))
                self.assertIn(f"Not measured for this element type {types}", r.reason)
                self.assertIn("(C3D10) only", r.reason)

    def test_missing_solved_input_is_inconclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = write_run(Path(tmp) / "p", "nl", self.project.nl, inp=None)
            r = pv.validate_cantilever_plastic_large_deflection(
                self.project.nl, NODE_SETS, spec_for(self.P), MATERIAL, project_dir=Path(tmp) / "p",
                run_dir=run_dir, tolerances=TOL_OK)
        self.assertEqual(r.state, "inconclusive")
        self.assertTrue(r.no_numbers)

    def test_the_run_without_an_nlgeom_keyword_or_the_20_increment_schedule_is_inconclusive(self):
        for kwargs, name in (({"nlgeom": False}, "C0.nlgeom_inp"),
                             ({"nlgeom": True, "static": "1.0e-01,1.0,1e-5,1.0e-01"}, "C0.increments")):
            with tempfile.TemporaryDirectory() as tmp:
                project = Path(tmp) / "p"
                run_dir = write_run(project, "nl", self.project.nl, inp=inp_text(**kwargs))
                write_run(project, "lin", fields(self.P)[1], inp=inp_text())
                write_run(project, "ctl", control_fields(), inp=inp_text())
                r = pv.validate_cantilever_plastic_large_deflection(
                    self.project.nl, NODE_SETS, spec_for(self.P), MATERIAL, project_dir=project,
                    run_dir=run_dir, tolerances=TOL_OK)
            self.assertEqual(r.state, "inconclusive", msg=name)
            self.assertEqual(checks_by_name(r)[name].status, "inconclusive", msg=name)

    def test_a_different_plastic_table_in_the_inp_is_inconclusive(self):
        rows = [(24.0, 0.0), (80.0, 0.01), (130.0, 0.02), (290.0, 0.05), (550.0, 0.1), (1075.0, 0.2),
                (1600.0, 0.3), (2125.0, 0.4)]
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "p"
            run_dir = write_run(project, "nl", self.project.nl, inp=inp_text(nlgeom=True, plastic_rows=rows))
            write_run(project, "lin", fields(self.P)[1], inp=inp_text())
            write_run(project, "ctl", control_fields(), inp=inp_text())
            r = pv.validate_cantilever_plastic_large_deflection(
                self.project.nl, NODE_SETS, spec_for(self.P), MATERIAL, project_dir=project, run_dir=run_dir,
                tolerances=TOL_OK)
        self.assertEqual(checks_by_name(r)["C0.plastic_table"].status, "inconclusive")
        self.assertEqual(r.state, "inconclusive")


# --------------------------------------------------------------------------- #
# PREREG_2: the twin rotation observable is theta. Validator-level numeric oracle
# (amendment A8.4; the expected digits are HARD-CODED, computed by scalar arithmetic
# from the PREREG_2 8.1 oracle d_theta values, never by this code), the spy that pins
# the twin start angle (A8.1), the mutation checks and the labelling of the defective
# d(sin) quantities (A1.4).
# --------------------------------------------------------------------------- #

def parsed_from_coefficients(c_station, c_tip, tip_dy, sign=-1.0):
    """A parsed dict whose eta coefficient of u_x is `c_station` on every layer except the tip layer
    (`c_tip`): the validator reads these numbers directly. u_y is 0 except on the tip layer (`tip_dy`
    down-positive), so no ratio has a zero denominator. The clamp reactions are the usual ones."""
    disp = np.zeros((N_NODES, 3))
    for k, (x, y, z) in enumerate(XYZ):
        c = c_tip if x == L else c_station
        disp[k, 0] = (-sign) * (y - YC) * c
        if x == L:
            disp[k, 1] = sign * tip_dy
    nodal_force = np.zeros((N_NODES, 3))
    clamp = [i for i, pt in enumerate(XYZ) if pt[0] == 0.0]
    eta_c = XYZ[clamp, 1] - YC
    nodal_force[clamp, 1] = -sign * 350.0 / len(clamp)
    nodal_force[clamp, 0] = (350.0 * L / np.sum(eta_c ** 2)) * eta_c
    peeq = np.zeros(N_NODES)
    peeq[0] = 0.012
    return {"node_ids": IDS.copy(), "coordinates": XYZ.copy(), "displacement": disp,
            "nodal_force": nodal_force, "peeq": peeq, "mises": np.zeros(N_NODES)}


# (nl station coefficient, nl tip coefficient, twin station coefficient = theta1, twin tip coefficient)
FIXTURE_A = (0.02999550020249566, 0.2568249085618003, 0.035, 0.275671273499)
FIXTURE_B = (0.02999550020249566, 0.25615942413561776, 0.035, 0.276032099996)
# hard-coded expected values (amendment A8.4): dtheta_fe_nl, dtheta_fe_lin, Rs_fe, Rs_ref, e_Rs
EXPECTED_A = (0.229735474969, 0.240671273499, -0.04543873629374, -0.04591554012177, +0.00047680382802)
EXPECTED_B = (0.229046957062, 0.241032099996, -0.04972426052048, -0.04591554012177, -0.00380872039872)
DTHETA_REF_NL, DTHETA_REF_LIN = 0.229505969, 0.240550998


class CoefficientProject(Project):
    """Project whose nl and twin runs hold coefficient fixtures (the control is the usual exact one)."""

    def __init__(self, fixture, module=None):
        super().__init__(350.0)
        c1_nl, ct_nl, c1_lin, ct_lin = fixture
        self.nl = parsed_from_coefficients(c1_nl, ct_nl, 75.3254382)
        write_run(self.dir, "nl", self.nl, inp=inp_text(nlgeom=True))
        write_run(self.dir, "lin", parsed_from_coefficients(c1_lin, ct_lin, 80.79075422), inp=inp_text())
        self.module = module or pv

    def validate(self, parsed=None, spec=None, tolerances=TOL_OK, material=MATERIAL):
        return self.module.validate_cantilever_plastic_large_deflection(
            parsed if parsed is not None else self.nl, NODE_SETS, spec if spec is not None else spec_for(self.p),
            material, project_dir=self.dir, run_dir=self.run_dir, tolerances=tolerances)


def oracle_failures(result, expected):
    """The oracle comparisons as a list of the names that DISAGREE (empty = the oracle is satisfied)."""
    fe_nl, fe_lin, rs_fe, rs_ref, e_rs = expected
    n = result.numbers
    bad = []
    for name, want, tol in (("dtheta_fe_nl", fe_nl, 1e-9), ("dtheta_fe_lin", fe_lin, 1e-9),
                            ("Rs_fe", rs_fe, 1e-9), ("Rs_ref", rs_ref, 5e-6), ("e_Rs", e_rs, 5e-6),
                            ("dtheta_ref_nl", DTHETA_REF_NL, 1e-6), ("dtheta_ref_lin", DTHETA_REF_LIN, 1e-6),
                            ("theta1_fe_lin", 0.035, 1e-12)):
        got = n.get(name)
        if got is None or not abs(got - want) <= tol:
            bad.append(name)
    return bad


def mutant_module(*replacements):
    """A copy of plastic_ld_validation compiled from its source with exact text replacements (each must
    occur exactly once): a scratch mutant, the repository is never edited."""
    import types
    source = Path(pv.__file__).read_text(encoding="utf-8")
    for old, new in replacements:
        assert source.count(old) == 1, f"mutation anchor not found exactly once: {old!r}"
        source = source.replace(old, new)
    module = types.ModuleType("plastic_ld_validation_mutant")
    module.__file__ = pv.__file__
    import sys
    sys.modules[module.__name__] = module          # dataclasses look the defining module up by name
    try:
        exec(compile(source, "plastic_ld_validation_mutant", "exec"), module.__dict__)
    finally:
        pass
    return module


class RefProxy:
    """Stands in for the `ref` name INSIDE a validator module only: calls of linear_twin_from_station made by the
    validator pass through `hook(real_result, args)`; the reference module's own internal calls (the ceilings)
    are untouched."""

    def __init__(self, hook):
        self._hook = hook

    def __getattr__(self, name):
        real = getattr(ref, name)
        if name != "linear_twin_from_station":
            return real

        def wrapped(*args, **kw):
            return self._hook(real(*args, **kw), args)
        return wrapped


class ValidatorNumericOracle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = CoefficientProject(FIXTURE_A)
        cls.b = CoefficientProject(FIXTURE_B)

    @classmethod
    def tearDownClass(cls):
        cls.a.close()
        cls.b.close()

    def test_fixture_a_and_b_reproduce_the_hard_coded_numbers(self):
        for project, expected in ((self.a, EXPECTED_A), (self.b, EXPECTED_B)):
            r = project.validate()
            self.assertEqual(oracle_failures(r, expected), [], msg=json.dumps(r.numbers, default=str))
        self.assertAlmostEqual(self.a.validate().numbers["e_Rs"], 0.00047680382802, delta=5e-6)
        self.assertAlmostEqual(self.b.validate().numbers["e_Rs"], -0.00380872039872, delta=5e-6)

    def test_the_twin_station_coefficient_is_theta_one_with_no_asin_and_the_report_says_theta(self):
        for tolerances in (TOL_OK, TOL_UNSET):          # also an INCONCLUSIVE report carries the field
            r = self.a.validate(tolerances=tolerances)
            self.assertAlmostEqual(r.numbers["theta1_fe_lin"], 0.035, delta=1e-12)
            data = r.as_data()
            self.assertEqual(data["c3_rotation_observable"], "theta")
            self.assertIn("R(theta) FE", r.report())
            self.assertNotIn("R(sin)", r.report())

    def test_the_control_role_report_has_no_c3_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "p"
            run_dir = write_run(project, "ctl", control_fields(40.0), inp=inp_text())
            spec = spec_for(40.0, role="control", force_n=-40.0, force=-40.0)
            r = pv.validate_cantilever_plastic_large_deflection(
                control_fields(40.0), NODE_SETS, spec, MATERIAL, project_dir=project, run_dir=run_dir,
                tolerances=TOL_OK)
        self.assertNotIn("c3_rotation_observable", r.as_data())

    def test_twin_reference_start_is_theta(self):
        """Spy on linear_twin_from_station (kills the mutant 'twin started at asin(c1)'): the recorded
        start angle is the twin's station coefficient c1_lin itself (asin(0.035) - 0.035 = 7.2e-6 is
        far above the 1e-12 limit); and the report's dy_ref_lin is the PREREG_2 8.1 oracle."""
        calls = []

        def hook(result, args):
            calls.append((args[0], args[1], args[2]))
            return result

        with mock.patch.object(pv, "ref", RefProxy(hook)):
            r = self.a.validate()
        self.assertEqual(len(calls), 1)             # the validator calls it once, for the twin
        for force, lrem, start in calls:
            self.assertAlmostEqual(force, 350.0, places=9)
            self.assertAlmostEqual(lrem, 380.0, places=9)
            self.assertLess(abs(start - FIXTURE_A[2]), 1e-12, msg="the twin start angle is not theta1 = c1_lin")
        self.assertAlmostEqual(r.numbers["dy_ref_lin_mm"] / 80.79075422, 1.0, delta=5e-6)

    def test_e_rs_does_not_read_the_twin_d_sin(self):
        """PREREG_2 8.3 (v): poison the reference-only d_sin of the twin; every gated number is unchanged."""
        def poisoned(result, args):
            out = dict(result)
            out["d_sin"] = 9.99
            return out

        base = self.a.validate()
        with mock.patch.object(pv, "ref", RefProxy(poisoned)):
            r = self.a.validate()
        for key in ("e_dy", "e_dsin", "e_R", "e_Rs", "Rs_fe", "Rs_ref", "R_fe", "R_ref"):
            self.assertEqual(r.numbers[key], base.numbers[key], msg=key)
        self.assertEqual({c.name: (c.status, c.error) for c in r.checks},
                         {c.name: (c.status, c.error) for c in base.checks})

    # ---- mutations: each must break the oracle (a scratch copy of the module, never the repository) --------
    def run_mutant(self, *replacements):
        module = mutant_module(*replacements)
        mutant = CoefficientProject(FIXTURE_A, module=module)
        try:
            return mutant.validate()
        finally:
            mutant.close()

    def test_mutation_asin_applied_to_the_twin_is_killed(self):
        r = self.run_mutant(("dth_fe_lin = coef_tip_lin - coef_st_lin",
                             "dth_fe_lin = math.asin(coef_tip_lin) - math.asin(coef_st_lin)"))
        self.assertNotEqual(oracle_failures(r, EXPECTED_A), [])
        self.assertAlmostEqual(r.numbers["e_Rs"], -0.01362798269955, delta=1e-6)     # as computed in A8.4

    def test_mutation_nl_theta_without_asin_is_killed(self):
        r = self.run_mutant(("dth_fe_nl = (math.asin(max(-1.0, min(1.0, tip[\"sin_theta\"])))\n"
                             "                     - math.asin(max(-1.0, min(1.0, st[\"sin_theta\"]))))",
                             "dth_fe_nl = tip[\"sin_theta\"] - st[\"sin_theta\"]"))
        self.assertNotEqual(oracle_failures(r, EXPECTED_A), [])
        self.assertAlmostEqual(r.numbers["e_Rs"], -0.01159803405123, delta=1e-6)

    def test_mutation_e_rs_reads_the_d_sin_is_killed(self):
        r = self.run_mutant(("rs_ref = _safe_ratio_error(ref_nl[\"d_theta\"], ref_lin[\"d_theta\"])",
                             "rs_ref = _safe_ratio_error(ref_nl[\"d_sin\"], ref_lin[\"d_sin\"])"))
        self.assertNotEqual(oracle_failures(r, EXPECTED_A), [])

    def test_mutation_twin_started_at_asin_is_killed_by_the_spy_condition(self):
        calls = []

        def hook(result, args):
            calls.append(args[2])
            return result

        module = mutant_module(("ref_lin = ref.linear_twin_from_station(abs(float(twin[\"config_force\"])), lrem, theta1_lin, law, kga)",
                             "ref_lin = ref.linear_twin_from_station(abs(float(twin[\"config_force\"])), lrem, math.asin(theta1_lin), law, kga)"))
        mutant = CoefficientProject(FIXTURE_A, module=module)
        try:
            with mock.patch.object(module, "ref", RefProxy(hook)):
                mutant.validate()
        finally:
            mutant.close()
        self.assertEqual(len(calls), 1)
        self.assertGreaterEqual(abs(calls[0] - FIXTURE_A[2]), 1e-12)            # the spy test would fail

    def test_the_unmutated_module_satisfies_the_oracle(self):
        r = self.run_mutant()                       # no replacement: the copy equals the repository module
        self.assertEqual(oracle_failures(r, EXPECTED_A), [])

    # ---- the defective d(sin) of the twin (amendment A1.4, choice (a) + one labelled number) --------------
    def test_no_twin_d_sin_key_is_printed_as_an_error_or_consumed_by_a_check(self):
        r = self.a.validate()
        text, data = r.report(), r.as_data()
        for gone in ("twin_e_dsin", "dsin_ref_lin", "dsin_fe_lin", "sin_theta1_fe_lin"):
            self.assertNotIn(gone, text)
            self.assertNotIn(gone, json.dumps(data), msg=gone)
            self.assertNotIn(gone, r.numbers)
        # the one remaining use of the PREREG_1 formula is labelled and is not a check
        self.assertIn("e_Rs_sin_defective", r.numbers)
        self.assertEqual(r.numbers["e_Rs_sin_defective_label"], "defective for a linear twin, reported only")
        lines = [ln for ln in text.splitlines() if "d(sin) R-difference" in ln]
        self.assertEqual(len(lines), 1)
        self.assertIn("defective for a linear twin, reported only", lines[0])
        for word in ("error", "miss"):
            self.assertNotIn(word, lines[0].lower())
        self.assertFalse(any("defective" in c.name for c in r.checks))
        # no check named *dsin* depends on a twin quantity: change only the twin, C2.e_dsin does not move
        other = CoefficientProject((FIXTURE_A[0], FIXTURE_A[1], 0.034, 0.2791))
        try:
            r2 = other.validate()
        finally:
            other.close()
        self.assertEqual(checks_by_name(r)["C2.e_dsin"].error, checks_by_name(r2)["C2.e_dsin"].error)
        self.assertNotEqual(checks_by_name(r)["C3.e_Rs"].error, checks_by_name(r2)["C3.e_Rs"].error)


class LinearTwinFieldChecks(unittest.TestCase):
    """PREREG_2 8.3 (ii), (iii): a geometrically linear plane-section twin field (theta in the eta coefficient
    of u_x, built from linear_twin_station_angle): the twin's own d(theta) error and e_Rs are below 0.05 pp, and
    the PREREG_1 formula (reported-only e_Rs_sin_defective) shows the defect: >= 1.0 pp at 350 N, >= 1.5 pp at
    400 N. No FE number."""

    def check_load(self, p, defect_pp):
        project = Project(p)
        try:
            r = project.validate()
            n = r.numbers
            self.assertLess(abs(n["twin_e_dtheta"]), 5e-4, msg=f"{p} N twin_e_dtheta")
            self.assertLess(abs(n["e_Rs"]), 5e-4, msg=f"{p} N e_Rs")
            self.assertGreaterEqual(abs(n["e_Rs_sin_defective"]), defect_pp / 100.0, msg=f"{p} N old formula")
        finally:
            project.close()

    def test_350_n(self):
        self.check_load(350.0, 1.0)

    def test_400_n(self):
        self.check_load(400.0, 1.5)


class PassSentenceWording(unittest.TestCase):
    """PREREG_2 amendment A3.2: the PASS text of the plastic nlgeom role says what a PASS is not."""

    def test_the_pass_sentence_carries_the_a3_2_statements(self):
        s = pv.PASS_SENTENCE
        for needle in ("consistency within 0.6 / 0.4 / 0.6 / 0.3", "assumed floors for three of four", "not accuracy",
                       "400 N is a seen load", "V1, mesh only", "V2, load only", "V3, mesh and load",
                       "partly seen", "PROVISIONAL", "macOS arm64", "one platform", "one geometry",
                       "beyond-station quantities", "not the clamp layer or the whole-tip deflection"):
            self.assertIn(needle, s, msg=needle)

    def test_the_sentence_is_printed_for_a_pass_and_only_for_a_pass(self):
        project = Project(350.0)
        self.addCleanup(project.close)
        self.assertIn(pv.PASS_SENTENCE, project.validate().report())
        self.assertNotIn(pv.PASS_SENTENCE, project.validate(tolerances=TOL_UNSET).report())      # INCONCLUSIVE: no PASS sentence


class RsToleranceSharingPins(unittest.TestCase):
    """PREREG_2 section 4.1: e_R and e_Rs SHARE ONE tolerance (tol R, 0.6 pp) and ONE ceiling (the R
    ceiling); e_dsin has its own tolerance and its own d(sin) ceiling. Kills the mutant 'tolerance
    sharing split' (C3.e_Rs gated with tol['ds'] and the d(sin) ceiling). The tolerance constants are
    patched INSIDE each test (the shipped values are not what is pinned here)."""

    PATCH = {"VALIDATION_PLASTIC_LD_DY_REL_TOL": 0.006, "VALIDATION_PLASTIC_LD_DSIN_REL_TOL": 0.004,
             "VALIDATION_PLASTIC_LD_R_PP_TOL": 0.006, "VALIDATION_PLASTIC_LD_C4_REL_TOL": 0.003}

    @staticmethod
    def project_with_twin_tip_scaled(p, factor):
        """A project whose linear twin's tip rotation is scaled by `factor`: only the twin's d(theta)
        changes, so only e_Rs moves (e_R reads dy, e_dsin reads the nl run)."""
        project = Project(p)
        _, lin = fields(p)
        lin2 = {k: v.copy() for k, v in lin.items()}
        tip = lin2["coordinates"][:, 0] == L
        lin2["displacement"][tip, 0] *= factor
        write_run(project.dir, "lin", lin2, inp=inp_text())
        return project

    def run_patched(self, project, **patch):
        values = dict(self.PATCH)
        values.update({f"VALIDATION_PLASTIC_LD_{k}": v for k, v in patch.items()})
        with mock.patch.multiple(cfg, **values):
            return project.validate(tolerances=None)               # None: the validator reads cfg

    def test_e_rs_between_04_and_06_pp_is_judged_against_tol_r_not_the_dsin_tolerance(self):
        project = self.project_with_twin_tip_scaled(350.0, 0.995)
        self.addCleanup(project.close)
        r = self.run_patched(project)
        c = checks_by_name(r)
        self.assertTrue(0.004 < abs(c["C3.e_Rs"].error) < 0.006, msg=c["C3.e_Rs"].error)   # 0.4 to 0.6 pp
        self.assertAlmostEqual(c["C3.e_Rs"].tolerance, 0.006)          # tol R, not tol dsin (0.004)
        self.assertEqual(c["C3.e_Rs"].status, "met")
        self.assertEqual(c["C3.e_R"].status, "met")                    # e_R is not moved by the twin tip
        self.assertEqual(c["C2.e_dsin"].status, "met")
        self.assertAlmostEqual(c["C2.e_dsin"].tolerance, 0.004)
        self.assertEqual(r.state, "pass", msg=r.reason)
        # moving the d(sin) tolerance alone leaves e_Rs untouched; moving tol R to the dsin value changes it
        other = checks_by_name(self.run_patched(project, DSIN_REL_TOL=0.0035))["C3.e_Rs"]
        self.assertEqual((other.status, other.tolerance), ("met", 0.006))
        moved = checks_by_name(self.run_patched(project, R_PP_TOL=0.004))
        self.assertEqual(moved["C3.e_Rs"].status, "missed")
        self.assertAlmostEqual(moved["C3.e_Rs"].tolerance, 0.004)
        self.assertEqual(moved["C3.e_R"].tolerance, 0.004)             # e_R and e_Rs share the one tolerance

    def test_e_rs_above_tol_r_is_a_miss_whatever_the_dsin_tolerance_is(self):
        project = self.project_with_twin_tip_scaled(350.0, 0.995)
        self.addCleanup(project.close)
        c = checks_by_name(self.run_patched(project, R_PP_TOL=0.0045, DSIN_REL_TOL=0.0065))
        self.assertEqual(c["C3.e_Rs"].status, "missed")                # 0.55 pp > 0.45 pp, a loose dsin tolerance does not help
        self.assertAlmostEqual(c["C3.e_Rs"].tolerance, 0.0045)

    def test_e_rs_uses_the_r_ceiling_not_the_dsin_ceiling(self):
        """At 250 N the ceilings are R 0.4750 percent and d(sin) 0.5814 percent: a tolerance between them is
        above the R ceiling (not gateable, with the R value in the text) and must not be accepted for e_Rs."""
        project = Project(250.0)
        self.addCleanup(project.close)
        r = self.run_patched(project, R_PP_TOL=0.0050, DSIN_REL_TOL=0.0040)
        self.assertAlmostEqual(r.ceilings["R"], 0.00474993, places=7)
        self.assertAlmostEqual(r.ceilings["d_sin"], 0.00581402, places=7)
        c = checks_by_name(r)
        self.assertEqual(c["C3.e_Rs"].status, "not_gateable")
        self.assertIn("0.4750", c["C3.e_Rs"].detail)
        self.assertNotIn("0.5814", c["C3.e_Rs"].detail)
        self.assertEqual(c["C3.e_R"].status, "not_gateable")
        self.assertEqual(c["C2.e_dsin"].status, "met")                 # its own ceiling is open
        inside = checks_by_name(self.run_patched(project, R_PP_TOL=0.0045, DSIN_REL_TOL=0.0040))
        self.assertEqual(inside["C3.e_Rs"].status, "met")              # below the R ceiling: gateable


class TwinAndControlFiles(unittest.TestCase):
    """Real-file C0 checks on the twin and control (their saved results and solved .inp)."""

    def run_case(self, **kw):
        project = Project(350.0, **kw)
        try:
            return project.validate()
        finally:
            project.close()

    def test_twin_with_nlgeom_in_its_inp_is_inconclusive(self):
        r = self.run_case(lin_inp=inp_text(nlgeom=True))
        self.assertEqual(checks_by_name(r)["C0.twin_nlgeom_inp"].status, "inconclusive")
        self.assertEqual(r.state, "inconclusive")

    def test_twin_with_another_element_size_is_inconclusive(self):
        r = self.run_case(lin_size=3.5)
        self.assertEqual(checks_by_name(r)["C0.twin_mesh"].status, "inconclusive")
        self.assertEqual(r.state, "inconclusive")

    def test_twin_with_another_node_count_is_inconclusive(self):
        r = self.run_case(lin_inp=inp_text(n_nodes=N_NODES - 7))
        self.assertEqual(checks_by_name(r)["C0.twin_counts"].status, "inconclusive")

    def test_twin_with_a_different_plastic_table_text_is_inconclusive(self):
        rows = [(24.0, 0.0), (76.5, 0.01), (129.0, 0.02), (286.5, 0.05), (549.0, 0.1), (1074.0, 0.2),
                (1599.0, 0.3), (2125.0, 0.4)]
        r = self.run_case(lin_inp=inp_text(plastic_rows=rows))
        self.assertEqual(checks_by_name(r)["C0.twin_plastic_table"].status, "inconclusive")

    def test_missing_control_results_or_twin_results_are_inconclusive(self):
        r = self.run_case(ctl_results=False)
        self.assertEqual(checks_by_name(r)["C0.control_results"].status, "inconclusive")
        self.assertEqual(r.state, "inconclusive")
        r = self.run_case(lin_results=False)
        self.assertEqual(checks_by_name(r)["C0.twin_results"].status, "inconclusive")
        self.assertEqual(r.state, "inconclusive")

    def test_control_with_nlgeom_in_its_inp_is_inconclusive(self):
        r = self.run_case(ctl_inp=inp_text(nlgeom=True))
        self.assertEqual(checks_by_name(r)["C0.control_nlgeom_inp"].status, "inconclusive")


class NotYieldedAndLoads(unittest.TestCase):
    def test_a_run_that_did_not_yield_is_inconclusive(self):
        project = Project(60.0)
        try:
            r = project.validate()
            self.assertEqual(r.state, "inconclusive")
            self.assertEqual(checks_by_name(r)["C0.yielded"].status, "inconclusive")
        finally:
            project.close()

    def test_a_non_gateable_load_with_every_other_clause_good_is_inconclusive(self):    # P-1 and B14
        project = Project(250.0)
        try:
            r = project.validate(tolerances=TOL_OK)            # 0.6 percent against a 0.475 percent ceiling
            by = checks_by_name(r)
            self.assertEqual(by["C2.e_dy"].status, "not_gateable")
            self.assertEqual(by["C1.lever_arm"].status, "met")
            self.assertEqual(by["C1F.force_sum"].status, "met")
            self.assertEqual(r.state, "inconclusive")
            self.assertFalse(r.passed)
            self.assertIn("discrimination ceiling", r.reason)
        finally:
            project.close()

    def test_a_gated_miss_with_another_clause_not_gateable_is_a_fail(self):
        project = Project(250.0)
        try:
            wrong = parsed_from_poses(_pose_nl, 250.0, tip_moment_x=L)
            wrong["peeq"][0] = 0.01
            self.assertEqual(project.validate(parsed=wrong).state, "fail")      # C1 missed; C2 not gateable
        finally:
            project.close()


# --------------------------------------------------------------------------- #
# The control role
# --------------------------------------------------------------------------- #

class ControlRole(unittest.TestCase):
    def run_control(self, parsed=None, tolerances=TOL_OK, force=-40.0, **spec_over):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "p"
            run_dir = write_run(project, "ctl", parsed if parsed is not None else control_fields(abs(force)),
                                inp=inp_text())
            spec = spec_for(abs(force), role="control", force_n=force, force=force, **spec_over)
            return pv.validate_cantilever_plastic_large_deflection(
                parsed if parsed is not None else control_fields(abs(force)), NODE_SETS, spec, MATERIAL,
                project_dir=project, run_dir=run_dir, tolerances=tolerances)

    def test_exact_control_passes_with_a_tolerance_and_is_inconclusive_without(self):
        r = self.run_control()
        self.assertEqual(r.state, "pass", msg=r.reason)
        self.assertIn("measurement chain", r.report())
        self.assertLess(abs(r.numbers["e_C4"]), 6e-4)
        r = self.run_control(tolerances=TOL_UNSET)
        self.assertEqual(r.state, "inconclusive")
        self.assertIn("UNSET - NO VERDICT", r.report())
        self.assertIsNotNone(r.numbers["e_C4"])

    def test_a_wrong_control_measurement_fails(self):
        bad = copy.deepcopy(control_fields())
        bad["displacement"][:, 1] *= 1.02
        r = self.run_control(parsed=bad)
        self.assertEqual(r.state, "fail")

    def test_a_control_that_yielded_or_is_too_loaded_is_inconclusive(self):
        yielded = copy.deepcopy(control_fields())
        yielded["peeq"][3] = 1e-3
        self.assertEqual(self.run_control(parsed=yielded).state, "inconclusive")
        heavy = self.run_control(force=-100.0)
        self.assertEqual(heavy.state, "inconclusive")
        self.assertEqual(checks_by_name(heavy)["C0.control_elastic"].status, "inconclusive")

    def test_a_control_with_nlgeom_on_is_inconclusive(self):
        self.assertEqual(self.run_control(nlgeom=True).state, "inconclusive")

    def test_the_signed_load_direction_is_handled(self):
        up = parsed_from_poses(_pose_control, 40.0, sign=+1.0)
        r = self.run_control(parsed=up, force=+40.0)
        self.assertEqual(r.state, "pass", msg=r.reason)


class SignedLoadDirection(unittest.TestCase):
    def test_an_upward_load_gives_the_same_errors(self):
        up = parsed_from_poses(_pose_nl, 350.0, sign=+1.0)
        up["peeq"][0] = 0.012
        yc, zc = pv.section_centre(up, FACE_IDS)
        st = pv.fit_station_pose(up, 20.0, ELEMENT_SIZE, yc, zc, +1.0)
        nl = fields(350.0)[0]
        st_down = pv.fit_station_pose(nl, 20.0, ELEMENT_SIZE, yc, zc, -1.0)
        self.assertAlmostEqual(st["sin_theta"], st_down["sin_theta"], places=12)
        self.assertAlmostEqual(st["uy0"], -st_down["uy0"], places=12)


class InpReader(unittest.TestCase):
    def test_facts_of_a_solved_input_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.inp"
            path.write_text(inp_text(nlgeom=True, n_nodes=11), encoding="utf-8")
            f = pv.read_inp_facts(path)
        self.assertEqual(f["element_types"], {"C3D10"})
        self.assertEqual((f["n_nodes"], f["n_elements"], f["nlgeom"], f["n_steps"]), (11, 2, True, 1))
        self.assertEqual(len(f["plastic_rows"]), 8)
        self.assertEqual(f["static_row"][0], 0.05)

    def test_nlgeom_no_is_not_nlgeom(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.inp"
            path.write_text(inp_text(nlgeom=False, n_nodes=3), encoding="utf-8")
            self.assertFalse(pv.read_inp_facts(path)["nlgeom"])


# --------------------------------------------------------------------------- #
# The wiring helpers run.py calls
# --------------------------------------------------------------------------- #

CONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]


def loads_for(force):
    return [{"target": "LOAD_FACE", "type": "force", "vector": [0, force, 0]}]


def write_config(project, name, force, nlgeom, material="benchmark_plastic_finite_strain", plasticity=True):
    root = run_layout.run_root(project, name)
    root.mkdir(parents=True, exist_ok=True)
    analysis = {"plasticity": plasticity, "nlgeom": nlgeom}
    run_layout.config_file(root).write_text(
        f"MATERIAL = {material!r}\nCONSTRAINTS = {CONSTRAINTS!r}\nLOADS = {loads_for(force)!r}\n"
        f"ANALYSIS = {analysis!r}\n", encoding="utf-8")


class WiringHelpers(unittest.TestCase):
    def spec(self, **over):
        s = {"case": pv.CASE, "role": "plastic_nlgeom", "target": "LOAD_FACE", "clamp_target": "FIXED_END",
             "direction": 1, "force": -350.0, "length": L, "width": B, "height": H, "station": 20.0,
             "slab_half_width": 4.0, "control_run": "ctl", "twin_run": "lin"}
        s.update(over)
        return s

    def test_refusals_before_any_solve(self):
        ok = (self.spec(), CONSTRAINTS, loads_for(-350.0), True, True)
        pv.refuse_bad_configuration(*ok)                                         # fine
        for kwargs, word in (
                ({"spec": self.spec(role="plastic_lin")}, "role"),
                ({"nlgeom": False}, "BOTH plasticity and large deflection"),
                ({"plasticity": False}, "plasticity switched on"),
                ({"spec": self.spec(clamp_target="ELSEWHERE")}, "clamp_target"),
                ({"loads": loads_for(0.0)}, "non-zero force"),
                ({"spec": self.spec(role="control"), "nlgeom": True}, "ELASTIC")):
            args = {"spec": ok[0], "constraints": ok[1], "loads": ok[2], "nlgeom": ok[3], "plasticity": ok[4]}
            args.update(kwargs)
            with self.assertRaises(PipelineError, msg=word) as ctx:
                pv.refuse_bad_configuration(**args)
            self.assertIn(word, str(ctx.exception))

    def test_complete_spec_reads_twin_and_control_from_their_own_run_configs(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "p"
            write_config(project, "nl", -350.0, True)
            write_config(project, "lin", -350.0, False)
            write_config(project, "ctl", -40.0, False)
            spec = pv.complete_spec(self.spec(), CONSTRAINTS, loads_for(-350.0), True, True, project)
            self.assertEqual(spec["force_n"], -350.0)
            self.assertEqual(spec["clamp_dofs"], [1, 2, 3])
            self.assertEqual(spec["twin_config"], {"force_n": -350.0, "material": "benchmark_plastic_finite_strain",
                                                   "plasticity": True, "nlgeom": False})
            self.assertEqual(spec["control_config"]["force_n"], -40.0)
            # a missing or unreadable sibling leaves None, never a made-up value
            (run_layout.config_file(run_layout.run_root(project, "lin"))).write_text("this is not python (", encoding="utf-8")
            spec = pv.complete_spec(self.spec(), CONSTRAINTS, loads_for(-350.0), True, True, project)
            self.assertIsNone(spec["twin_config"])
            spec = pv.complete_spec(self.spec(twin_run="gone"), CONSTRAINTS, loads_for(-350.0), True, True, project)
            self.assertIsNone(spec["twin_config"])

    def test_the_whole_chain_from_config_files_to_the_report_files_content(self):
        """run_config files -> complete_spec -> validator -> report text and strict JSON (the same
        calls run.py makes), on synthetic fields. The solved files and the exit code are not reached."""
        project = Project(350.0)
        try:
            write_config(project.dir, "nl", -350.0, True)
            write_config(project.dir, "lin", -350.0, False)
            write_config(project.dir, "ctl", -40.0, False)
            spec = pv.complete_spec(self.spec(slab_half_width=ELEMENT_SIZE), CONSTRAINTS, loads_for(-350.0), True,
                                    True, project.dir)
            result = pv.validate_cantilever_plastic_large_deflection(
                project.nl, NODE_SETS, spec, MATERIAL, project_dir=project.dir, run_dir=project.run_dir,
                tolerances=TOL_OK)
            self.assertEqual(result.state, "pass", msg=result.reason)
            json.dumps(result.as_data(), allow_nan=False)
            self.assertTrue(result.report().strip())
            # with the tolerances UNSET the same run gives no verdict and a non-passing result
            unset = pv.validate_cantilever_plastic_large_deflection(
                project.nl, NODE_SETS, spec, MATERIAL, project_dir=project.dir, run_dir=project.run_dir,
                tolerances=TOL_UNSET)
            self.assertEqual(unset.state, "inconclusive")
            self.assertFalse(unset.passed)
            # as shipped (the four PROVISIONAL constants of PREREG_2 section 4) the synthetic exact field passes
            shipped = pv.validate_cantilever_plastic_large_deflection(
                project.nl, NODE_SETS, spec, MATERIAL, project_dir=project.dir, run_dir=project.run_dir)
            self.assertEqual(shipped.state, "pass", msg=shipped.reason)
        finally:
            project.close()


if __name__ == "__main__":
    unittest.main()
