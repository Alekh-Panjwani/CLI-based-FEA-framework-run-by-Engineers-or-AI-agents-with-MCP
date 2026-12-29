"""
G6.5.2.j: the extrapolated value and the GCI band of a HEX convergence study, with
h = (V/N)^(1/3) (Celik et al. 2008 eq. (1)) from each mesh's own element counts
(tools/convergence.py: hex_cell_size, estimate_h, hex_estimate_reason, hex_direction_line,
hex_reason_lines, _estimate_with_reason, peeq_extrapolation, read_study_record, _solve_size, _study,
build_report; viewing/report_writer.py: _data_convergence).

NO mesher and NO solver. The two build doors, run.run, the base run's mesh state, the hex geometry
reader, the STEP lookup and the clean-stress figure are stand-ins that fail closed (a tet build, or
a solve of a size run that was not built, raises). The stand-in solver gives the closed forms of
PLAN_CASES.md (G6.5.2.j), from the counts of its OWN build call: h = (160000 / (nx ny nz))^(1/3) mm;
the largest displacement U = 4.2 - C h^2 mm (C 0.0036 in H1, MF1, MF2; 0.0049 in H2, MF4); the
watched mises:MID = 60 + c h^2 MPa (c 0.09; 0.049); mises:FIXED (the tag is the support FIXED)
= 90 - 0.36 h^2 MPa; the peak stress 25 U MPa with peak_on_boundaries []. The beam 400 x 20 x 20 mm.

Cases of PLAN_CASES.md and PLAN.md (Amendment A): H1, H2, MF1, MF2, MF3 (mises:FIXED in H1), MF4,
F1 (proof against the table), the mixed case of A1 (an --auto study and a --sizes call), the
four-size case, the tet controls. Units U1-U8 of PLAN.md.

Run with:
    python -m unittest tests.test_hex_gci_g652j -v
"""

import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from core import resource_policy as policy
from core import run_layout
from meshing import mesh_sizing
from tests import test_converge_auto_g652f as g652f
from tests import test_converge_watch_g652a as g652a
from tests import test_gci_band_g652e as g652e
from tools import convergence
from viewing import report_writer

GIB = 1024 ** 3
BEAM = {"axial_length": 400.0, "side_a_length": 20.0, "side_b_length": 20.0,
        "side_a_tag": 1, "side_b_tag": 2}
VOLUME = 400.0 * 20.0 * 20.0
EXACT = 1e-7                      # PLAN_CASES "Tolerance and its basis"
R_HEX = "r_hex"
SETS = {"FIXED": (1, 2, 3), "LOAD": (6, 7, 8), "MID": (11, 12, 13)}
CONFIG = ('MATERIAL = "ss304"\n'
          'CONSTRAINTS = [{"target": "FIXED", "dof": [1, 2, 3]}]\n'
          'LOADS = [{"target": "LOAD", "type": "force", "vector": [0.0, -500.0, 0.0]}]\n')
WATCH_H1 = "mises:MID,mises:FIXED"
H1_BASE = {"element_size": 8.0, "mesher_type": "hex",
           "stats": {"nodes": mesh_sizing.hex_node_count(50, 4, 4), "divisions_axial": 50,
                     "divisions_cross_a": 4, "divisions_cross_b": 4}}
# A9: H2's base is a stand-in mesh record with the counts 10, 4, 4 (never built by size_hex_mesh).
H2_BASE = {"element_size": 40.0, "mesher_type": "hex",
           "stats": {"nodes": 965, "divisions_axial": 10, "divisions_cross_a": 4,
                     "divisions_cross_b": 4}}
H1_LAW, H2_LAW = (0.0036, 0.09), (0.0049, 0.049)

BAND = "Discretisation band (GCI, Celik et al. 2008) of "
H1_U_LINE = (BAND + "the max displacement: 4.1775 mm +/- 0.0281 mm (0.673 %), "
             "discretisation only.")
H1_MID_LINE = BAND + "mises:MID: 60.5625 MPa +/- 0.703 MPa (1.16 %), discretisation only."
H2_U_LINE = BAND + "the max displacement: 4.16 mm +/- 0.0500 mm (1.20 %), discretisation only."
H2_MID_LINE = BAND + "mises:MID: 60.4 MPa +/- 0.500 MPa (0.828 %), discretisation only."


def direction_text(meshes: str) -> str:
    return ("No extrapolated value or band: the last two refinements did not each raise all three "
            f"element counts ({meshes}); a hex study is extrapolated only then "
            "(h = (V/N)^(1/3), Celik et al. 2008).")


def h_of(counts) -> float:
    return math.cbrt(VOLUME / (counts[0] * counts[1] * counts[2]))


class Law:
    """The closed forms of the stand-in solver; `override` {counts: U} changes one value (F1)."""

    def __init__(self, law=H1_LAW, override=None):
        self.c_u, self.c_mid = law
        self.override = override or {}

    def values(self, counts):
        h = h_of(counts)
        u = self.override.get(tuple(counts), 4.2 - self.c_u * h * h)
        return u, 60.0 + self.c_mid * h * h, 90.0 - 0.36 * h * h


def clean_peak(run_dir, results_dir, element_size):
    """The clean-stress figure of a size run: 25 U, away from every condition."""
    with np.load(run_layout.parsed_results_file(results_dir)) as data:
        u = float(np.max(data["disp_magnitude"]))
    return {"peak_clean": 25.0 * u, "peak_clean_node": 7, "all_excluded": False}


class Doors:
    """The stand-ins of one study call and their call log (fail closed)."""

    def __init__(self, base=H1_BASE, law=None):
        self.base, self.law = base, law or Law()
        self.calls: list[tuple] = []
        self.counts_of: dict[str, tuple] = {}
        self.geometry = mock.Mock(name="hex_geometry", side_effect=lambda path: dict(BEAM))

    def tet(self, *args, **kwargs):
        raise AssertionError("stand-in: no tet build is planned in a hex study")

    def hex(self, project_dir, run_name, along, across_a, across_b, tag_a, tag_b):
        if (tag_a, tag_b) != (1, 2):
            raise AssertionError(f"stand-in: curve tags {tag_a}, {tag_b} are not the beam's")
        self.calls.append(("hex", run_name, [along, across_a, across_b]))
        self.counts_of[run_name] = (along, across_a, across_b)

    def solve(self, project_dir, run_name, export_vtu=True, verbose=False, quiet=False):
        if run_name not in self.counts_of:
            raise AssertionError(f"stand-in: {run_name} was not built")
        counts = self.counts_of[run_name]
        self.calls.append(("solve", run_name, list(counts)))
        u, mid, fixed = self.law.values(counts)
        ids = np.arange(1, 19)
        disp = np.zeros((18, 3))
        disp[6] = (0.0, -u, 0.0)                       # node 7 (LOAD) holds the largest value
        mises = np.zeros(18)
        for k in SETS["FIXED"]:
            mises[k - 1] = fixed
        for k in SETS["MID"]:
            mises[k - 1] = mid
        results = run_layout.results_dir(run_layout.run_root(Path(project_dir), run_name))
        g652a.write_results(results, ids, disp, mises, g652a.deck_text(lambda k: k, SETS),
                            run_layout.jobname(project_dir, run_name))
        return 0

    def builds(self):
        return [call[2] for call in self.calls if call[0] == "hex"]

    def solves(self):
        return [call for call in self.calls if call[0] == "solve"]

    @contextlib.contextmanager
    def active(self):
        with mock.patch("run.run", self.solve), \
             mock.patch("tools.mesh_menu.build_run_mesh", self.tet), \
             mock.patch("tools.mesh_menu.build_run_hex_mesh", self.hex), \
             mock.patch("meshing.mesh_sizing.hex_geometry", self.geometry), \
             mock.patch("meshing.mesh_state.current_fingerprint_for_run",
                        return_value={"step_path": Path("beam.step")}), \
             mock.patch("meshing.mesh_run_state.load_state", return_value=dict(self.base)), \
             mock.patch("tools.convergence._clean_peak_stress", side_effect=clean_peak), \
             mock.patch.object(policy, "installed_ram_bytes", return_value=16 * GIB), \
             mock.patch("core.logging_setup.setup_logging"):
            yield self


def json_door(project: Path, words: list[str], doors: Doors) -> dict:
    out, err = io.StringIO(), io.StringIO()
    with doors.active(), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = convergence.main([str(project), R_HEX, *words, "--json"])
    body = json.loads(out.getvalue())
    assert body["exit_code"] == code
    body["_stderr"] = err.getvalue()
    return body


def human_door(project: Path, words: list[str], doors: Doors) -> tuple[int, str]:
    out = io.StringIO()
    with doors.active(), contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        code = convergence.main([str(project), R_HEX, *words])
    return code, out.getvalue()


def meets_p1(estimate, extrapolated, gci, finest) -> bool:
    """P1 of PLAN_CASES.md on one estimate: p within 1e-7 of 2, the value, gci_fine and
    finest_size within 1e-7 relative of the table."""
    if estimate is None or estimate.get("gci_fine") is None:
        return False
    return (abs(estimate["apparent_order"] - 2.0) <= EXACT
            and abs(estimate["extrapolated_value"] - extrapolated) <= EXACT * abs(extrapolated)
            and abs(estimate["gci_fine"] - gci) <= EXACT * abs(gci)
            and abs(estimate["finest_size"] - finest) <= EXACT * abs(finest))


def by_name(watched):
    return {entry["quantity"]: entry for entry in watched}


def hex_record(counts, value, size=None, cell=True, **extra):
    """A hex study record written by hand (counts along x across x across)."""
    record = {"element_size": size if size is not None else 400.0 / counts[0],
              "run_name": f"r/{counts[0]}", "nodes": 100, "max_displacement": value,
              "peak_mises": None, "peak_node": None, "peak_on_boundaries": None,
              "mesher_type": "hex", "divisions": list(counts)}
    if cell:
        record["cell_size"] = convergence.hex_cell_size(BEAM, counts)
    record.update(extra)
    return record


def lines_with(text: str, start: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip().startswith(start)]


class Workspace(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(dir=g652a._scratch())
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def base(self, label: str) -> Path:
        return g652a.make_base(self.root / label, R_HEX, CONFIG, sets=SETS)

    def base_dir(self, project: Path) -> Path:
        return run_layout.run_root(project, R_HEX)

    def file_manifest(self, project: Path) -> dict:
        return json.loads(run_layout.study_manifest_file(self.base_dir(project)).read_text())


# --------------------------------------------------------------------------- #
# The stand-in cases of PLAN_CASES.md
# --------------------------------------------------------------------------- #

class H1Sizes(Workspace):
    """H1 (P1, P2) and MF3 (P5): hex --sizes 5,3.33,2.5 on r_hex (50 x 4 x 4)."""

    def test_h1_manifest_and_body(self):
        project = self.base("h1")
        doors = Doors(H1_BASE, Law(H1_LAW))
        body = json_door(project, ["--sizes", "5,3.33,2.5", "--watch", WATCH_H1], doors)
        self.assertEqual((body["status"], body["exit_code"]), ("ok", 0), body["message"])
        self.assertEqual(doors.builds(), [[80, 4, 4], [120, 6, 6], [160, 8, 8]])
        self.assertEqual(len(doors.solves()), 3)
        manifest = body["manifest"]
        self.assertEqual(manifest, self.file_manifest(project))       # the body is the file
        for key, extrapolated, gci in (("displacement", 4.2, 15 / 2228),
                                       ("stress", 105.0, 15 / 2228)):
            with self.subTest(series=key):
                self.assertIsNone(manifest[f"{key}_extrapolation_reason"])
                self.assertTrue(meets_p1(manifest[f"{key}_extrapolation"], extrapolated, gci, 2.5),
                                manifest[f"{key}_extrapolation"])
        watched = by_name(body["watched"])
        self.assertEqual(body["watched"], manifest["watched"])
        mid = watched["mises:MID"]
        self.assertIsNone(mid["extrapolation_reason"])
        self.assertTrue(meets_p1(mid["extrapolation"], 60.0, 15 / 1292, 2.5), mid["extrapolation"])
        # MF3 (P5): the stress at the support FIXED, all directions refined: no value, no band
        fixed = watched["mises:FIXED"]
        self.assertEqual((fixed["verdict"], fixed["reason"]), ("not_judged", "touches_condition"))
        self.assertEqual((fixed["extrapolation"], fixed["extrapolation_reason"]),
                         (None, "touches_condition"))
        self.assertNotIn(BAND + "mises:FIXED", body["_stderr"])

    def test_h1_human_lines(self):
        project = self.base("h1h")
        code, text = human_door(project, ["--sizes", "5,3.33,2.5", "--watch", WATCH_H1],
                                Doors(H1_BASE, Law(H1_LAW)))
        self.assertEqual(code, 0)
        self.assertEqual(lines_with(text, BAND + "the max displacement"), [H1_U_LINE])
        self.assertEqual(lines_with(text, BAND + "mises:MID"), [H1_MID_LINE])
        self.assertEqual(lines_with(text, BAND + "mises:FIXED"), [])
        for line in lines_with(text, BAND):
            self.assertNotIn("converg", line.lower())
            self.assertTrue(line.endswith("discretisation only."), line)
        self.assertNotIn(convergence.HEX_NO_ESTIMATE_LINE, text)
        self.assertNotIn("No extrapolated value or band", text)
        self.assertIn("Estimated true converged displacement: 4.2 mm", text)

    def test_f1_fails_p1(self):
        """F1: one stand-in value moved (U at 160x8x8 4.1775 -> 4.1776 mm), the table unchanged:
        H1's U row must fail P1 (the check can fail)."""
        project = self.base("f1")
        body = json_door(project, ["--sizes", "5,3.33,2.5"],
                         Doors(H1_BASE, Law(H1_LAW, override={(160, 8, 8): 4.1776})))
        estimate = body["manifest"]["displacement_extrapolation"]
        self.assertIsNotNone(estimate)
        self.assertGreater(abs(estimate["apparent_order"] - 2.0), 0.01)
        self.assertFalse(meets_p1(estimate, 4.2, 15 / 2228, 2.5))


class H2Auto(Workspace):
    """H2 (P1, P2, P3): hex --auto --ratio 1.5 --max-steps 3 --watch mises:MID on 10 x 4 x 4;
    MF4 (P6): the same with --max-steps 2."""

    WORDS = ["--auto", "--ratio", "1.5", "--max-steps", "3", "--watch", "mises:MID"]

    def test_h2(self):
        project = self.base("h2")
        doors = Doors(H2_BASE, Law(H2_LAW))
        body = json_door(project, self.WORDS, doors)
        self.assertEqual((body["status"], body["exit_code"]), ("ok", 0), body["message"])
        auto = body["auto"]
        self.assertEqual((auto["stop"], auto["steps"], auto["held_by"]), ("settled", 3, []))
        self.assertEqual(auto["predicted_nodes"], [2863, 9020, 31095])
        self.assertEqual(doors.builds(), [[15, 6, 6], [23, 9, 9], [35, 14, 14]])
        self.assertEqual([call[2] for call in doors.solves()],
                         [[15, 6, 6], [23, 9, 9], [35, 14, 14]])
        manifest = body["manifest"]
        self.assertEqual(manifest, self.file_manifest(project))
        for key, extrapolated, gci in (("displacement", 4.2, 5 / 416), ("stress", 105.0, 5 / 416)):
            with self.subTest(series=key):
                self.assertIsNone(manifest[f"{key}_extrapolation_reason"])
                self.assertTrue(meets_p1(manifest[f"{key}_extrapolation"], extrapolated, gci,
                                         20 / 7), manifest[f"{key}_extrapolation"])
        mid = by_name(body["watched"])["mises:MID"]
        self.assertIsNone(mid["extrapolation_reason"])
        self.assertTrue(meets_p1(mid["extrapolation"], 60.0, 5 / 604, 20 / 7), mid["extrapolation"])
        report = body["_stderr"]
        self.assertEqual(lines_with(report, BAND + "the max displacement"), [H2_U_LINE])
        self.assertEqual(lines_with(report, BAND + "mises:MID"), [H2_MID_LINE])
        for line in lines_with(report, BAND):
            self.assertNotIn("converg", line.lower())
        self.assertFalse([line for line in report.splitlines() if "typed sizes" in line])

    def test_mf4_two_steps(self):
        project = self.base("mf4")
        words = list(self.WORDS)
        words[words.index("3")] = "2"
        body = json_door(project, words, Doors(H2_BASE, Law(H2_LAW)))
        self.assertEqual((body["status"], body["auto"]["stop"], body["auto"]["steps"]),
                         ("ok", "max_steps", 2))
        manifest = body["manifest"]
        for key in ("displacement", "stress"):
            self.assertIsNone(manifest[f"{key}_extrapolation"])
            self.assertEqual(manifest[f"{key}_extrapolation_reason"], "fewer_than_three")
        mid = by_name(body["watched"])["mises:MID"]
        self.assertEqual((mid["extrapolation"], mid["extrapolation_reason"]),
                         (None, "fewer_than_three"))
        self.assertFalse([line for line in body["_stderr"].splitlines() if "typed sizes" in line])
        self.assertNotIn(BAND, body["_stderr"])


class MustFail(Workspace):
    """MF1, MF2 (P4): every quantity null with hex_not_all_directions (mises:FIXED keeps
    touches_condition, A2), one line naming the meshes; the exact law would give the table's
    unguarded numbers (so the rule, not the values, withholds them)."""

    def check(self, sizes, builds, meshes, unguarded_gci):
        project = self.base("mf_" + sizes.replace(",", "_").replace(".", "p"))
        doors = Doors(H1_BASE, Law(H1_LAW))
        body = json_door(project, ["--sizes", sizes, "--watch", WATCH_H1], doors)
        self.assertEqual((body["status"], body["exit_code"]), ("ok", 0), body["message"])
        self.assertEqual(doors.builds(), builds)
        manifest = body["manifest"]
        for key in ("displacement", "stress"):
            with self.subTest(series=key):
                self.assertIsNone(manifest[f"{key}_extrapolation"])
                self.assertEqual(manifest[f"{key}_extrapolation_reason"], "hex_not_all_directions")
        watched = by_name(body["watched"])
        self.assertEqual((watched["mises:MID"]["extrapolation"],
                          watched["mises:MID"]["extrapolation_reason"]),
                         (None, "hex_not_all_directions"))
        self.assertEqual(watched["mises:FIXED"]["extrapolation_reason"], "touches_condition")
        line = direction_text(meshes)
        report = body["_stderr"]
        self.assertEqual([text for text in report.splitlines() if "No extrapolated value" in text],
                         [f"  {line}"])
        self.assertNotIn(BAND, report)
        self.assertNotIn("discretisation only", report)
        self.assertFalse([text for text in report.splitlines() if "typed sizes" in text])
        # unguarded: the same values through the arithmetic alone give the table's numbers
        records = manifest["records"]
        unguarded, reason = convergence.extrapolate_with_reason(
            [r["cell_size"] for r in records], [r["max_displacement"] for r in records])
        self.assertIsNone(reason)
        self.assertTrue(meets_p1(unguarded, 4.2, unguarded_gci, unguarded["finest_size"]))
        return project

    def test_mf1_length_only_at_both_steps(self):
        self.check("40,12.5,5", [[10, 4, 4], [32, 4, 4], [80, 4, 4]],
                   "10x4x4 -> 32x4x4 -> 80x4x4", 15 / 548)

    def test_mf2_all_three_only_at_the_last_step(self):
        self.check("20,5,3.33", [[20, 4, 4], [80, 4, 4], [120, 6, 6]],
                   "20x4x4 -> 80x4x4 -> 120x6x6", 5 / 416)


class MixedAndFourSizes(Workspace):
    """A1: the mixed case (an --auto study, then --sizes 4.5,3.9,2.6: the finest three by h are
    103x6x6 -> 35x14x14 -> 154x8x8, no value) and a four-size case whose finest three pass."""

    def test_mixed_auto_then_sizes(self):
        project = self.base("mixed")
        first = json_door(project, ["--auto", "--ratio", "1.5", "--max-steps", "3", "--watch",
                                    "mises:MID"], Doors(H2_BASE, Law(H2_LAW)))
        self.assertEqual(first["auto"]["stop"], "settled")
        doors = Doors(H2_BASE, Law(H2_LAW))
        body = json_door(project, ["--sizes", "4.5,3.9,2.6", "--watch", "mises:MID"], doors)
        self.assertEqual((body["status"], body["exit_code"]), ("ok", 0), body["message"])
        self.assertEqual(doors.builds(), [[89, 4, 4], [103, 6, 6], [154, 8, 8]])
        manifest = body["manifest"]
        records = manifest["records"]
        self.assertEqual([r["divisions"] for r in records],
                         [[15, 6, 6], [23, 9, 9], [35, 14, 14], [89, 4, 4], [103, 6, 6],
                          [154, 8, 8]])
        # records[-3:] of the study's order raise all three counts at both steps: not the test
        self.assertIsNone(convergence.hex_estimate_reason(records[-3:]))
        for key in ("displacement", "stress"):
            with self.subTest(series=key):
                self.assertIsNone(manifest[f"{key}_extrapolation"])
                self.assertEqual(manifest[f"{key}_extrapolation_reason"], "hex_not_all_directions")
        mid = by_name(body["watched"])["mises:MID"]
        self.assertEqual((mid["extrapolation"], mid["extrapolation_reason"]),
                         (None, "hex_not_all_directions"))
        self.assertIn(direction_text("103x6x6 -> 35x14x14 -> 154x8x8"), body["_stderr"])
        self.assertNotIn(BAND, body["_stderr"])

    def test_four_sizes_whose_finest_three_pass(self):
        project = self.base("four")
        doors = Doors(H1_BASE, Law(H1_LAW))
        body = json_door(project, ["--sizes", "10,5,3.33,2.5"], doors)
        self.assertEqual(doors.builds(), [[40, 4, 4], [80, 4, 4], [120, 6, 6], [160, 8, 8]])
        manifest = body["manifest"]
        self.assertIsNone(manifest["displacement_extrapolation_reason"])
        self.assertTrue(meets_p1(manifest["displacement_extrapolation"], 4.2, 15 / 2228, 2.5))
        self.assertTrue(meets_p1(manifest["stress_extrapolation"], 105.0, 15 / 2228, 2.5))


class TetControls(Workspace):
    """TC: a tet study is unchanged: no cell_size, h = the typed size, G6.5.2.e T1's band."""

    def test_t1_records_and_band(self):
        records = g652e.records_of(g652e.T1_SIZES, [g652e.t1_disp(h) for h in g652e.T1_SIZES])
        with mock.patch("tools.convergence.extrapolate_with_reason",
                        wraps=convergence.extrapolate_with_reason) as arithmetic:
            estimate, reason = convergence._estimate_with_reason(
                records, None, [r["max_displacement"] for r in records], points=records)
        self.assertIsNone(reason)
        g652e.close(self, estimate["gci_fine"], 0.00478011472)
        self.assertEqual(arithmetic.call_args.args[0], [16.0, 9.0, 4.0])
        self.assertEqual([convergence.estimate_h(r) for r in records], [16.0, 9.0, 4.0])

    def test_t0a_auto_records_hold_no_cell_size(self):
        project = g652f._make_project(self.root)
        base_dir = run_layout.run_root(project, g652f.BASE_RUN)
        results = run_layout.results_dir(base_dir)
        run_layout.parsed_results_file(results).parent.mkdir(parents=True, exist_ok=True)
        np.savez(run_layout.parsed_results_file(results), node_ids=np.arange(100))
        body = g652f.json_door(project, ["--auto", "--max-steps", "10"], g652f.Auto())
        self.assertEqual(body["auto"]["stop"], "settled")
        records = body["manifest"]["records"]
        for record in records:
            self.assertNotIn("cell_size", record)
            self.assertNotIn("mesher_type", record)
        self.assertEqual(body["manifest"]["displacement_extrapolation"],
                         convergence.richardson_extrapolate(
                             [r["element_size"] for r in records],
                             [r["max_displacement"] for r in records]))


# --------------------------------------------------------------------------- #
# The units U1-U8 of PLAN.md (with Amendment A)
# --------------------------------------------------------------------------- #

class U1CellSize(Workspace):
    """cell_size = (L a b / (nx ny nz))^(1/3) on hex records, absent on tet."""

    def test_formula_and_records(self):
        self.assertAlmostEqual(convergence.hex_cell_size(BEAM, [160, 8, 8]), 2.5, delta=1e-12)
        self.assertAlmostEqual(convergence.hex_cell_size(BEAM, [35, 14, 14]), 20 / 7,
                               delta=1e-12)
        self.assertAlmostEqual(convergence.hex_cell_size(BEAM, [120, 6, 6]), 10 / 3, delta=1e-12)
        project = self.base("u1")
        body = json_door(project, ["--sizes", "5,3.33,2.5"], Doors(H1_BASE, Law(H1_LAW)))
        for record in body["manifest"]["records"]:
            nx, ny, nz = record["divisions"]
            self.assertAlmostEqual(record["cell_size"], (400 * 20 * 20 / (nx * ny * nz)) ** (1 / 3),
                                   delta=1e-12)
        tet = g652e.records_of(g652e.T1_SIZES, [1.0, 2.0, 3.0])
        self.assertTrue(all("cell_size" not in r for r in tet))
        self.assertIsNone(convergence.estimate_h(hex_record([10, 4, 4], 1.0, cell=False)))


class U2OneH(Workspace):
    """estimate_h at every site: every extrapolate_with_reason and richardson_extrapolate call of a
    whole hex study (manifest, watched, plots, report) receives cell sizes, never the typed or
    nominal size (A5)."""

    def spy(self, words, doors, project):
        with mock.patch("tools.convergence.extrapolate_with_reason",
                        wraps=convergence.extrapolate_with_reason) as arithmetic, \
             mock.patch("tools.convergence.richardson_extrapolate",
                        wraps=convergence.richardson_extrapolate) as richardson:
            body = json_door(project, words, doors)
        records = body["manifest"]["records"]
        cells = {r["cell_size"] for r in records}
        sizes = {r["element_size"] for r in records}
        calls = arithmetic.call_args_list + richardson.call_args_list
        self.assertGreater(arithmetic.call_count, 0)
        for call in calls:
            for h in call.args[0]:
                self.assertIn(h, cells)
        return calls, cells, sizes

    def test_h2_every_call_gets_cell_sizes(self):
        calls, cells, sizes = self.spy(H2Auto.WORDS, Doors(H2_BASE, Law(H2_LAW)),
                                       self.base("u2a"))
        self.assertFalse(cells & sizes)
        for call in calls:
            self.assertFalse(set(call.args[0]) & sizes)

    def test_h1_never_the_typed_3_33(self):
        calls, _, _ = self.spy(["--sizes", "5,3.33,2.5", "--watch", "mises:MID"],
                               Doors(H1_BASE, Law(H1_LAW)), self.base("u2b"))
        passed = [h for call in calls for h in call.args[0]]
        self.assertNotIn(3.33, passed)
        self.assertIn(convergence.hex_cell_size(BEAM, [120, 6, 6]), passed)


class U3Order(unittest.TestCase):
    """E3 with Amendment A1/A2, each branch alone, on records written by hand."""

    def reason(self, records, withheld=None):
        return convergence._estimate_with_reason(
            records, None, [r["max_displacement"] for r in records], withheld=withheld,
            points=records)

    def law(self, counts_list, sizes=None):
        return [hex_record(c, 4.2 - 0.0036 * h_of(c) ** 2, None if sizes is None else sizes[i])
                for i, c in enumerate(counts_list)]

    def test_old_record_gives_hex_study(self):
        records = self.law([(80, 4, 4), (120, 6, 6), (160, 8, 8)])
        del records[1]["cell_size"]
        self.assertEqual(self.reason(records), (None, "hex_study"))
        records = self.law([(80, 4, 4), (120, 6, 6), (160, 8, 8)])
        del records[0]["divisions"]
        self.assertEqual(self.reason(records), (None, "hex_study"))

    def test_two_points(self):
        self.assertEqual(self.reason(self.law([(120, 6, 6), (160, 8, 8)])),
                         (None, "fewer_than_three"))

    def test_x_only_and_last_only_and_first_only(self):
        for counts in ([(10, 4, 4), (32, 4, 4), (80, 4, 4)],
                       [(20, 4, 4), (80, 4, 4), (120, 6, 6)],
                       [(80, 4, 4), (120, 6, 6), (200, 6, 6)]):
            with self.subTest(counts=counts):
                self.assertEqual(self.reason(self.law(counts)), (None, "hex_not_all_directions"))

    def test_withheld_word_comes_first(self):
        records = self.law([(10, 4, 4), (32, 4, 4), (80, 4, 4)])
        self.assertEqual(self.reason(records, withheld="touches_condition"),
                         (None, "touches_condition"))
        old = [hex_record(c, 1.0, cell=False) for c in ((10, 4, 4), (32, 4, 4))]
        self.assertEqual(self.reason(old, withheld="boundary_status_unknown"),
                         (None, "boundary_status_unknown"))

    def test_all_three_at_both_steps_gives_a_value(self):
        estimate, reason = self.reason(self.law([(80, 4, 4), (120, 6, 6), (160, 8, 8)]))
        self.assertIsNone(reason)
        self.assertTrue(meets_p1(estimate, 4.2, 15 / 2228, 2.5))

    def test_mixed_records_and_four_sizes(self):
        mixed = self.law([(15, 6, 6), (23, 9, 9), (35, 14, 14), (89, 4, 4), (103, 6, 6),
                          (154, 8, 8)], sizes=[80 / 3, 160 / 9, 320 / 27, 4.5, 3.9, 2.6])
        self.assertEqual(self.reason(mixed), (None, "hex_not_all_directions"))
        self.assertEqual(convergence.hex_direction_line(mixed),
                         direction_text("103x6x6 -> 35x14x14 -> 154x8x8"))
        four = self.law([(40, 4, 4), (80, 4, 4), (120, 6, 6), (160, 8, 8)])
        estimate, reason = self.reason(four)
        self.assertIsNone(reason)
        self.assertTrue(meets_p1(estimate, 4.2, 15 / 2228, 2.5))

    def test_the_words_and_their_order(self):
        words = convergence.EXTRAPOLATION_REASONS
        self.assertEqual(len(words), 14)
        self.assertEqual(len(set(words)), 14)
        self.assertEqual(words[:7], ("touches_condition", "no_value", "near_zero",
                                     "boundary_status_unknown", "hex_study", "fewer_than_three",
                                     "hex_not_all_directions"))


class U4AddPath(Workspace):
    """The add path (--watch without --sizes) carries cell_size and reads no geometry; a study
    recorded before this leaf (no cell_size) gives hex_study with its line there (C7), and a
    --sizes call on it records cell_size for every size it keeps (A6)."""

    def test_add_carries_cell_size(self):
        project = self.base("u4")
        made = json_door(project, ["--sizes", "5,3.33,2.5", "--watch", WATCH_H1],
                         Doors(H1_BASE, Law(H1_LAW)))
        doors = Doors(H1_BASE, Law(H1_LAW))
        body = json_door(project, ["--watch", "mises:MID"], doors)
        self.assertEqual((body["status"], body["added_from_stored"]), ("ok", True), body["message"])
        self.assertEqual(doors.geometry.call_count, 0)
        self.assertEqual(doors.calls, [])
        self.assertEqual([r["cell_size"] for r in body["manifest"]["records"]],
                         [r["cell_size"] for r in made["manifest"]["records"]])
        self.assertEqual(body["manifest"]["displacement_extrapolation"],
                         made["manifest"]["displacement_extrapolation"])
        self.assertEqual(by_name(body["watched"])["mises:MID"]["extrapolation"],
                         by_name(made["watched"])["mises:MID"]["extrapolation"])

    def test_a_study_recorded_before_this_leaf(self):
        project = self.base("old")
        json_door(project, ["--sizes", "5,3.33,2.5", "--watch", "mises:MID"],
                  Doors(H1_BASE, Law(H1_LAW)))
        path = run_layout.study_manifest_file(self.base_dir(project))
        manifest = json.loads(path.read_text())
        for record in manifest["records"]:
            del record["cell_size"]
        path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        doors = Doors(H1_BASE, Law(H1_LAW))
        body = json_door(project, ["--watch", "mises:MID"], doors)
        self.assertEqual(doors.geometry.call_count, 0)
        for key in ("displacement", "stress"):
            self.assertEqual(body["manifest"][f"{key}_extrapolation_reason"], "hex_study")
        self.assertEqual(by_name(body["watched"])["mises:MID"]["extrapolation_reason"],
                         "hex_study")
        self.assertEqual(body["_stderr"].count(convergence.HEX_NO_ESTIMATE_LINE), 1)
        # A6: a --sizes call (2.5 solved again) writes cell_size on the sizes it keeps
        again = json_door(project, ["--sizes", "2.5"], Doors(H1_BASE, Law(H1_LAW)))
        self.assertTrue(all("cell_size" in r for r in again["manifest"]["records"]))
        self.assertTrue(meets_p1(again["manifest"]["displacement_extrapolation"], 4.2,
                                 15 / 2228, 2.5))
        self.assertNotIn(convergence.HEX_NO_ESTIMATE_LINE, again["_stderr"])


class U5Lines(unittest.TestCase):
    """The hex_study line says what is true for every hex study (no 'typed sizes', no --force);
    the direction line names the three meshes; the code names the rule and its source (C7)."""

    def test_lines(self):
        line = convergence.HEX_NO_ESTIMATE_LINE
        self.assertNotIn("typed sizes", line)
        self.assertNotIn("--force", line)
        self.assertIn("--sizes", line)
        records = [hex_record(c, 1.0) for c in ((10, 4, 4), (32, 4, 4), (80, 4, 4))]
        self.assertEqual(convergence.hex_direction_line(records),
                         direction_text("10x4x4 -> 32x4x4 -> 80x4x4"))
        self.assertEqual(convergence.hex_reason_lines([("hex_study", records),
                                                       ("hex_study", records[:2]),
                                                       ("not_monotone", records)]), [line])

    def test_the_code_names_the_rule(self):
        doc = " ".join(convergence.hex_cell_size.__doc__.split())
        self.assertIn("h = (V / N)^(1/3), Celik et al. 2008 eq. (1)", doc)
        self.assertIn("h = (V/N)^(1/3), Celik et al. 2008", convergence.HEX_NOT_ALL_DIRECTIONS_LINE)
        self.assertEqual(convergence.GCI_SAFETY_FACTOR, 1.25)
        rule = " ".join(convergence.hex_estimate_reason.__doc__.split())
        self.assertIn("did not raise ALL THREE counts strictly", rule)


class U6Report(Workspace):
    """report_writer: a hex manifest with values is shown, not nulled; no 'C3D10' and no tet
    range on hex (*_apparent_order_reasonable null); the hex words get their line and never the
    flat/trend sentences (A3, M-2)."""

    FORBIDDEN = ("good outcome", "already converged", "one or two more mesh sizes")

    def test_h1_report_shows_the_values(self):
        project = self.base("u6")
        json_door(project, ["--sizes", "5,3.33,2.5"], Doors(H1_BASE, Law(H1_LAW)))
        section = report_writer._data_convergence(self.base_dir(project))
        data, detail = section["data"], section["narrative"]["detail"]
        g652e.close(self, data["displacement_extrapolated_mm"], 4.2)
        g652e.close(self, data["stress_extrapolated_mpa"], 105.0)
        self.assertIsNone(data["displacement_apparent_order_reasonable"])
        self.assertIsNone(data["stress_apparent_order_reasonable"])
        self.assertIsNone(data["extrapolation_note"])
        self.assertIn("(4.2 mm)", detail)
        self.assertNotIn("C3D10", detail)
        self.assertNotIn(convergence.HEX_NO_ESTIMATE_LINE, detail)
        self.assertNotIn("No extrapolated value or band", detail)
        self.assertIn("4.2", report_writer._html_convergence(section))

    def test_mf1_report_names_the_direction_rule(self):
        project = self.base("u6mf1")
        json_door(project, ["--sizes", "40,12.5,5"], Doors(H1_BASE, Law(H1_LAW)))
        section = report_writer._data_convergence(self.base_dir(project))
        line = direction_text("10x4x4 -> 32x4x4 -> 80x4x4")
        self.assertEqual(section["data"]["stress_extrapolation_null_reason"],
                         "hex_not_all_directions")
        self.assertEqual(section["data"]["extrapolation_note"], line)
        self.assertEqual(section["narrative"]["detail"].count(line), 1)
        for phrase in self.FORBIDDEN:
            self.assertNotIn(phrase, section["narrative"]["detail"])

    def test_m2_flat_stress_length_only(self):
        """A stand-in hex manifest, last refinement along the length only, peak-stress spread
        <= 2 %, peak_on_boundaries []: none of the three sentences, with three or two records."""
        for counts in (((80, 4, 4), (120, 6, 6), (240, 6, 6)), ((80, 4, 4), (160, 4, 4))):
            with self.subTest(records=len(counts)):
                records = [hex_record(c, 4.0 + 0.001 * i, peak_mises=100.0 + 0.1 * i,
                                      peak_on_boundaries=[]) for i, c in enumerate(counts)]
                base = self.root / f"m2_{len(counts)}"
                base.mkdir()
                convergence.write_study_record(base, R_HEX, 8.0, records,
                                               [(r["element_size"], r["run_name"]) for r in records],
                                               "2026-12-29T00:00:00+00:00", [])
                with mock.patch("tools.convergence._point_holds", return_value=True):
                    section = report_writer._data_convergence(base)
                detail = section["narrative"]["detail"]
                self.assertLessEqual(section["data"]["stress_percent_spread"], 0.02)
                for phrase in self.FORBIDDEN:
                    self.assertNotIn(phrase, detail)
                html = report_writer._html_convergence(section)
                for phrase in self.FORBIDDEN:
                    self.assertNotIn(phrase, html)


class U7Plastic(unittest.TestCase):
    """peeq_extrapolation on hex by the same rule and the same h."""

    def plastic(self, counts_list, cell=True):
        return [hex_record(c, 4.0, cell=cell, max_peeq=0.03,
                           peeq_clean=0.02 + 0.00001 * h_of(c) ** 2, peeq_clean_status="ok")
                for c in counts_list]

    def test_all_three_gives_the_estimate_with_cell_sizes(self):
        records = self.plastic([(80, 4, 4), (120, 6, 6), (160, 8, 8)])
        with mock.patch("tools.convergence.richardson_extrapolate",
                        wraps=convergence.richardson_extrapolate) as richardson:
            estimate, reason = convergence.peeq_extrapolation(records)
        self.assertIsNone(reason)
        self.assertEqual(richardson.call_args.args[0], [r["cell_size"] for r in records])
        g652e.close(self, estimate["extrapolated_value"], 0.02)

    def test_hex_words(self):
        self.assertEqual(convergence.peeq_extrapolation(
            self.plastic([(10, 4, 4), (32, 4, 4), (80, 4, 4)])), (None, "hex_not_all_directions"))
        self.assertEqual(convergence.peeq_extrapolation(
            self.plastic([(80, 4, 4), (120, 6, 6), (160, 8, 8)], cell=False)), (None, "hex_study"))
        self.assertEqual(convergence.peeq_extrapolation(
            self.plastic([(120, 6, 6), (160, 8, 8)])), (None, "fewer_than_three"))
        mixed = self.plastic([(80, 4, 4), (120, 6, 6), (160, 8, 8)], cell=False)
        del mixed[0]["max_peeq"]
        self.assertEqual(convergence.peeq_extrapolation(mixed),
                         (None, "mixed_plastic_and_non_plastic_records"))


class U8DroppedPoint(Workspace):
    """read_study_record after a dropped hex point: the plastic reason is null, as on tet (A4);
    nothing is computed in the read."""

    def test_reason_null_after_a_drop(self):
        records = U7Plastic.plastic(None, [(10, 4, 4), (32, 4, 4), (80, 4, 4)])
        base = self.root / "u8"
        base.mkdir()
        convergence.write_study_record(base, R_HEX, 8.0, records,
                                       [(r["element_size"], r["run_name"]) for r in records],
                                       "2026-12-29T00:00:00+00:00", [])
        written = json.loads(run_layout.study_manifest_file(base).read_text())
        self.assertEqual(written["peeq_extrapolation_null_reason"], "hex_not_all_directions")
        dropped = records[0]["element_size"]
        with mock.patch("tools.convergence._point_holds",
                        side_effect=lambda b, record, u: record["element_size"] != dropped), \
             mock.patch("tools.convergence.hex_estimate_reason") as computed:
            read = convergence.read_study_record(base)
        self.assertEqual(computed.call_count, 0)
        self.assertIsNone(read["peeq_extrapolation_null_reason"])
        self.assertIsNone(read["peeq_extrapolation"])
        self.assertEqual(read["replaced_not_completed"], [dropped])
        self.assertTrue(all("cell_size" in r for r in read["records"]))


if __name__ == "__main__":
    unittest.main()
