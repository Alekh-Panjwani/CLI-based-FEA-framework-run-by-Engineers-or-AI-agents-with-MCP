"""
G6.5.2.b: `fea converge <project> [run] --sizes a,b,c --watch reaction:TAG[,...] [--json]`: the
study watches the resultant reaction force at a support tag, by the arithmetic of `fea reaction`
(tools/convergence.py: watch_plan, _refuse_reaction, _reaction_value, watched_record_values,
_assess; tools/reaction_probe.py: read_config_terms, run_refusal, tag_refusal, config_refusal,
probe, which sums through postprocessing.equilibrium.tag_resultant).

NO mesher and NO solver. The fail-closed stand-ins of tests/test_converge_watch_g652a.py (the two
mesh build doors, run.run, the hex geometry reader and the STEP lookup accept only the size runs of
the case and raise an AssertionError for anything else; every call is written to a call list),
with the solve of each size run writing the case of PLAN_CASES.md (G6.5.2.b) by hand: its parsed
results (node_ids, coordinates, nodal_force, and displacement and disp_magnitude, which every
record of a study reads; mises only where a row asks for it) and its ONE solver input with the node
sets CLAMP (k1-k3), ROLLER (k4-k6), LOAD (k7-k9) and MID (k10, k11), node id = 100 s + k at the
s-th size (coarsest first), 12, 14 and 16 nodes. run_config.py: CLAMP held in 1, 2, 3, ROLLER in 2,
one force [252, -616, 336] N on LOAD. Rows C1-C4 and U1-U6 of PLAN.md (G6.5.2.b), Amendment A1-A4.

Run with:
    python -m unittest tests.test_converge_watch_g652b -v
"""

import dataclasses
import json
import math
import os
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from core import run_layout
from postprocessing import equilibrium
from tagging import fingerprint
from tests import test_converge_watch_g652a as g652a
from tests import test_reaction_probe as rp
from tools import convergence, reaction_probe

R_TET, R_HEX = g652a.R_TET, g652a.R_HEX
NJ = "not_judged"

SETS = {"CLAMP": (1, 2, 3), "ROLLER": (4, 5, 6), "LOAD": (7, 8, 9), "MID": (10, 11)}
NODES = {1: 12, 2: 14, 3: 16}
ZERO3 = [(0.0, 0.0, 0.0)] * 3
# k: the printed nodal force (x, y, z) in N at s1, s2, s3 (PLAN_CASES.md, the table of the case)
FORCES = {1: [(-100, 150, -150), (-100, 160, -150), (-100, 165, -150)],
          2: [(-90, 100, -120), (-90, 110, -120), (-90, 112, -120)],
          3: [(-62, 65, -66), (-62, 71, -66), (-62, 75, -66)],
          4: [(40, 120, 30), (40, 110, 30), (40, 106, 30)],
          5: [(0, 101, 0), (0, 92, 0), (0, 88, 0)],
          6: [(20, 80, -15), (20, 73, -15), (20, 70, -15)],
          7: [(84, -200, 112)] * 3, 8: [(84, -216, 112)] * 3, 9: [(84, -200, 112)] * 3,
          10: [(0, 7, 0)] * 3, 11: [(0, 5, 0)] * 3, 12: [(0, 999, 0)] * 3}

CONFIG = ('MATERIAL = "ss304"\n'
          'CONSTRAINTS = [{"target": "CLAMP", "dof": [1, 2, 3]}, {"target": "ROLLER", "dof": [2]}]\n'
          'LOADS = [{"target": "LOAD", "type": "force", "vector": [252.0, -616.0, 336.0]}]\n')
GRAVITY = 'GRAVITY = {"direction": [0, 0, -1], "g": 9810.0}\n'
NLGEOM = 'ANALYSIS = {"type": "static", "nlgeom": True}\n'
WATCH = "reaction:CLAMP,reaction:ROLLER"

# quantity: (magnitudes s1..s3 N, components s1..s3 N (reading A), changes s2 and s3 as fractions,
# verdict of TET and HEX-A, verdict of HEX-B)
EXPECTED = {
    "reaction:CLAMP": ((525.0, 541.0, 548.0),
                       ((-252.0, 315.0, -336.0), (-252.0, 341.0, -336.0), (-252.0, 352.0, -336.0)),
                       (16.0 / 525.0, 7.0 / 541.0), "converged", "not_established"),
    "reaction:ROLLER": ((301.0, 275.0, 264.0),
                        ((0.0, 301.0, 0.0), (0.0, 275.0, 0.0), (0.0, 264.0, 0.0)),
                        (26.0 / 301.0, 11.0 / 275.0), "not_settled", "not_settled"),
}
HUMAN_WORDS = {"converged": "CONVERGED", "not_settled": "NOT SETTLED",
               "not_established": "CONVERGENCE NOT ESTABLISHED", "not_judged": "NOT JUDGED"}


def close(test, got, want, what=""):
    """1e-9 relative; a zero to 1e-12 absolute (PLAN_CASES.md, the tolerance)."""
    if want == 0.0:
        test.assertLessEqual(abs(got), 1e-12, what)
    else:
        test.assertAlmostEqual(got, want, delta=1e-9 * abs(want), msg=what)


def displacement_of(k: int, s: int) -> tuple:
    return (0.0, -0.1 * k * (1.0 + s / 100.0), 0.0)


def mises_of(k: int, s: int) -> float:
    return float(10 * k + s)


def deck_text(ids_of, sets) -> str:
    lines = ["** stand-in solver input of the reaction watch tests (nothing was solved)", "*NODE"]
    lines += [f"{ids_of(k)}, {25.0 * k}, 0.0, 0.0" for k in range(1, 17)]
    for name, ks in sets.items():
        lines += [f"*NSET,NSET={name}", ", ".join(str(ids_of(k)) for k in ks) + ","]
    return "\n".join(lines) + "\n"


def write_case(results: Path, s: int, ids_of, forces, sets, job: str, mises: bool) -> None:
    """The parsed results and the one solver input of the s-th size run (or the base run)."""
    count = NODES[s]
    ks = range(1, count + 1)
    arrays = {"node_ids": np.array([ids_of(k) for k in ks]),
              "coordinates": np.array([[25.0 * k, 0.0, 0.0] for k in ks]),
              "nodal_force": np.array([forces.get(k, ZERO3)[s - 1] for k in ks], dtype=float)}
    displacement = np.array([displacement_of(k, s) for k in ks])
    arrays["displacement"] = displacement
    arrays["disp_magnitude"] = np.linalg.norm(displacement, axis=1)
    if mises:
        arrays["mises"] = np.array([mises_of(k, s) for k in ks])
    run_layout.raw_of_results(results).mkdir(parents=True, exist_ok=True)
    archive = run_layout.parsed_results_file(results)
    run_layout.ensure_parent(archive)
    np.savez(archive, **arrays)
    run_layout.inp_file(results, job).write_text(deck_text(ids_of, sets), encoding="utf-8")


def make_base(root: Path, run: str, config: str = CONFIG) -> Path:
    """The project `proj` with ONE base run: run_config.py, the tag list (every tag a face), and a
    solver input and results with the s1 forces under node ids k."""
    project = Path(root) / "proj"
    run_dir = run_layout.run_root(project, run)
    run_dir.mkdir(parents=True)
    run_layout.config_file(run_dir).write_text(config, encoding="utf-8")
    entries = {name: fingerprint.make_entry(fingerprint.DIM_FACE,
                                            [{"centroid": [float(index), 0.0, 0.0], "size": 1.0,
                                              "direction": [1.0, 0.0, 0.0]}])
               for index, name in enumerate(SETS)}
    fingerprint.save_manifest(run_layout.manifest_file(run_dir), entries, geometry_file="beam.step")
    write_case(run_layout.results_dir(run_dir), 1, lambda k: k, FORCES, SETS,
               run_layout.jobname(project, run), mises=False)
    return project


class Doors(g652a.Standins):
    """The stand-ins of G6.5.2.a; the solve writes this case (forces, node sets per size)."""

    def __init__(self, sizes, mesher="tet", forces=None, sets_by_s=None, mises=False):
        super().__init__(sizes, mesher)
        self.forces = FORCES if forces is None else forces
        self.sets_by_s = sets_by_s or {}
        self.mises = mises

    def solve(self, project_dir, run_name, export_vtu=True, verbose=False, quiet=False):
        s = self.s_of[self._size(run_name)]
        self.calls.append(("solve", run_name))
        results = run_layout.results_dir(run_layout.run_root(Path(project_dir), run_name))
        write_case(results, s, lambda k: 100 * s + k, self.forces, self.sets_by_s.get(s, SETS),
                   run_layout.jobname(project_dir, run_name), self.mises)
        return 0


class Workspace(g652a.Workspace):

    def study(self, watch: str, name="TET", config=CONFIG, **doors):
        run, mesher, sizes = g652a.STUDIES[name]
        project = make_base(self.root / f"{name}_{len(os.listdir(self.root))}", run, config)
        stand = Doors(sizes, mesher, **doors)
        body = g652a.json_door(project, run, ["--sizes", g652a.sizes_word(sizes), "--watch", watch],
                               stand)
        return body, project, stand


class CaseTable(Workspace):
    """C1 (P1-P5) on TET, HEX-A and HEX-B; the human line gives the same word and names 2 %."""

    def check_study(self, name: str):
        run, mesher, sizes = g652a.STUDIES[name]
        body, project, doors = self.study(WATCH, name)
        self.assertEqual((body["status"], body["exit_code"]), ("ok", 0))
        watched = body["watched"]
        self.assertEqual([e["quantity"] for e in watched], WATCH.split(","))
        self.assertEqual(body["manifest"]["watched"], watched)
        hex_b = name == "HEX-B"
        for entry in watched:
            values, components, changes, verdict, verdict_b = EXPECTED[entry["quantity"]]
            with self.subTest(study=name, quantity=entry["quantity"]):
                self.assertEqual(sorted(entry), g652a.ENTRY_KEYS)     # no extrapolated value
                self.assertEqual((entry["kind"], entry["unit"], entry["limit"]), ("reaction", "N", 0.02))
                self.assertEqual([r["element_size"] for r in entry["rows"]], list(sizes))
                self.assertEqual([r["nodes"] for r in entry["rows"]], [12, 14, 16])
                for row, value, vector in zip(entry["rows"], values, components):
                    self.assertEqual(sorted(row), ["change", "components", "element_size", "nodes",
                                                   "value"])
                    close(self, row["value"], value, "magnitude")
                    self.assertEqual(len(row["components"]), 3)
                    for got, want in zip(row["components"], vector):
                        close(self, got, want, "component")
                self.assertIsNone(entry["rows"][0]["change"])
                for row, change in zip(entry["rows"][1:], changes):
                    close(self, row["change"], change, "change")
                self.assertEqual(entry["verdict"], verdict_b if hex_b else verdict)
                self.assertIsNone(entry["reason"])
                self.assertIsNone(entry["condition"])
                self.assertIsNone(entry["problem"])
        for s, record in enumerate(body["manifest"]["records"]):
            self.assertEqual(sorted(record["watched_values"]), sorted(WATCH.split(",")))
            self.assertEqual(sorted(record["watched_components"]), sorted(WATCH.split(",")))
            self.assertNotIn("watched_problems", record)
            for quantity, (values, components, *_rest) in EXPECTED.items():
                close(self, record["watched_values"][quantity], values[s])
                for got, want in zip(record["watched_components"][quantity], components[s]):
                    close(self, got, want)
        self.assertEqual(len(doors.solves()), 3)          # P5: through the stand-ins only
        if mesher == "hex":
            self.assertEqual([c[2] for c in doors.builds()], g652a.DIVISIONS[name])
        else:
            self.assertEqual([c[0] for c in doors.builds()], ["tet"] * 3)
        return watched

    def check_human(self, name: str, watched: list):
        run, mesher, sizes = g652a.STUDIES[name]
        project = make_base(self.root / (name + "_human"), run)
        code, text = g652a.human_door(project, run, ["--sizes", g652a.sizes_word(sizes), "--watch",
                                                     WATCH], Doors(sizes, mesher))
        self.assertEqual(code, 0)
        self.assertIn("WATCHED QUANTITIES", text)
        for entry in watched:
            with self.subTest(study=name, quantity=entry["quantity"]):
                self.assertIn(f"  {entry['quantity']}: the magnitude of the resultant reaction force",
                              text)
                lines = [line for line in text.splitlines()
                         if line.startswith(f"  {entry['quantity']}: ")
                         and not line.startswith(f"  {entry['quantity']}: the ")]
                self.assertEqual(len(lines), 1, lines)
                line = lines[0]
                self.assertTrue(line.startswith(f"  {entry['quantity']}: "
                                                f"{HUMAN_WORDS[entry['verdict']]}:"), line)
                self.assertIn("the 2% limit", line)
                self.assertIn(f"{entry['rows'][-1]['change']:.2%}", line)
                self.assertEqual(line.strip(), convergence.watch_verdict_line(entry))

    def test_tet(self):
        self.check_human("TET", self.check_study("TET"))

    def test_hex_a(self):
        self.check_human("HEX-A", self.check_study("HEX-A"))

    def test_hex_b(self):
        self.check_human("HEX-B", self.check_study("HEX-B"))

    def test_c2_f1_moves_the_5mm_clamp_row(self):
        """F1: node 202 y = 120 in place of 110: the (5 mm, reaction:CLAMP) row reads
        sqrt(299601) = 547.358 N, not 541 N; the other rows are unchanged."""
        forces = dict(FORCES)
        forces[2] = [(-90, 100, -120), (-90, 120, -120), (-90, 112, -120)]
        body, _, _ = self.study(WATCH, forces=forces)
        rows = {e["quantity"]: e["rows"] for e in body["watched"]}
        close(self, rows["reaction:CLAMP"][1]["value"], math.sqrt(299601.0))
        self.assertGreater(abs(rows["reaction:CLAMP"][1]["value"] - 541.0), 1e-9 * 541.0)
        for s in (0, 2):
            close(self, rows["reaction:CLAMP"][s]["value"], EXPECTED["reaction:CLAMP"][0][s])
        for s in range(3):
            close(self, rows["reaction:ROLLER"][s]["value"], EXPECTED["reaction:ROLLER"][0][s])


class Refusals(Workspace):
    """C3: X1-X4 on a tet and a hex base, with and without --json: the probe's reason word in the
    line (and so in `message`), status refused, exit 1, the base run unchanged by sha256, no study
    folder, no stand-in call."""

    CASES = (("X1", CONFIG, "reaction:LOAD", "loaded_tag"),
             ("X2", CONFIG, "reaction:MID", "no_held_dof"),
             ("X3", CONFIG + GRAVITY, "reaction:CLAMP", "gravity_run"),
             ("X4", CONFIG + NLGEOM, "reaction:CLAMP", "nonlinear_run"))

    def test_refused_before_anything(self):
        for run, mesher in ((R_TET, "tet"), (R_HEX, "hex")):
            for case, config, item, word in self.CASES:
                for with_json in (True, False):
                    with self.subTest(run=run, case=case, json=with_json):
                        project = make_base(self.root / f"{run}_{len(os.listdir(self.root))}", run,
                                            config)
                        base = run_layout.run_root(project, run)
                        before = g652a.sha_tree(base)
                        doors = Doors((10.0, 5.0, 2.5), mesher)
                        words = ["--sizes", "10,5,2.5", "--watch", item]
                        if with_json:
                            body = g652a.json_door(project, run, words, doors)
                            self.assertEqual((body["status"], body["exit_code"]), ("refused", 1))
                            text = body["message"]
                            self.assertNotIn("watched", body)
                        else:
                            with self.assertRaises(convergence.StudyRefused) as caught:
                                g652a.human_door(project, run, words, doors)
                            text = str(caught.exception)
                        self.assertTrue(text.startswith("No size run was built: "), text)
                        self.assertIn(f"reason {word}: ", text)
                        self.assertIn(item, text)
                        self.assertEqual(g652a.sha_tree(base), before)
                        self.assertFalse(run_layout.studies_dir(base).exists())
                        self.assertEqual(doors.calls, [])

    def test_the_tag_list_comes_first(self):
        """A2: a tag that is not in the base run's tag list is refused as unknown before the
        probe's rules are read (here on a GRAVITY base), whichever item names it."""
        for watch in ("reaction:NOPE", "reaction:CLAMP,disp:NOPE"):
            with self.subTest(watch=watch):
                project = make_base(self.root / f"order_{len(os.listdir(self.root))}", R_TET,
                                    CONFIG + GRAVITY)
                doors = Doors((10.0, 5.0, 2.5))
                body = g652a.json_door(project, R_TET, ["--sizes", "10,5,2.5", "--watch", watch], doors)
                self.assertEqual(body["status"], "refused")
                self.assertIn("'NOPE'", body["message"])
                self.assertNotIn("gravity_run", body["message"])
                self.assertEqual(doors.calls, [])

    def test_a_config_that_cannot_be_read_is_refused(self):
        """A4 (d): a watched reaction needs run_config.py: WATCH_NO_CONFIG, never 'no refusal'."""
        project = make_base(self.root / "noconfig", R_TET)
        base = run_layout.run_root(project, R_TET)
        run_layout.config_file(base).unlink()
        with self.assertRaises(convergence.StudyRefused) as caught:
            convergence.watch_plan(base, "proj/r_tet", convergence.parse_watch(["reaction:CLAMP"]))
        self.assertIn("cannot be read to find the supports and loads", str(caught.exception))
        self.assertIn("a watched reaction", str(caught.exception))

    def test_a_good_reaction_passes_the_plan(self):
        project = make_base(self.root / "plan", R_TET)
        plan = convergence.watch_plan(run_layout.run_root(project, R_TET), "proj/r_tet",
                                      convergence.parse_watch(["Reaction:clamp", "disp:LOAD"]))
        self.assertEqual([q["quantity"] for q in plan.quantities], ["reaction:CLAMP", "disp:LOAD"])
        self.assertTrue(plan.forces)
        self.assertEqual(plan.conditions, [])          # no stress watched: no guard read


class UnitRows(Workspace):
    """U1-U6 of PLAN.md (G6.5.2.b) and Amendment A1."""

    def test_u1_the_value_comes_through_tag_resultant(self):
        real = equilibrium.tag_resultant
        calls = []

        def spy(parsed, node_sets, constraints, tag, reference_point=None):
            calls.append((tuple(int(n) for n in parsed["node_ids"]), tag))
            return real(parsed, node_sets, constraints, tag, reference_point)

        with mock.patch.object(equilibrium, "tag_resultant", spy):
            body, _, _ = self.study("reaction:CLAMP")
        self.assertEqual(body["status"], "ok")
        self.assertEqual(calls, [(tuple(100 * s + k for k in range(1, NODES[s] + 1)), "CLAMP")
                                 for s in (1, 2, 3)])
        for row, value in zip(body["watched"][0]["rows"], EXPECTED["reaction:CLAMP"][0]):
            close(self, row["value"], value)

        def doubled(parsed, node_sets, constraints, tag, reference_point=None):
            result = real(parsed, node_sets, constraints, tag, reference_point)
            return dataclasses.replace(result, force=result.force * 2.0)

        with mock.patch.object(equilibrium, "tag_resultant", doubled):
            body, _, _ = self.study("reaction:CLAMP")
        for row, value in zip(body["watched"][0]["rows"], EXPECTED["reaction:CLAMP"][0]):
            close(self, row["value"], 2.0 * value)      # the study holds no second sum

    def test_u2_a_size_the_probe_refuses_gives_no_value(self):
        sets = dict(SETS, ROLLER=(4, 5, 6, 1))         # node 201 held in y by CLAMP and ROLLER
        body, _, _ = self.study("reaction:CLAMP", sets_by_s={2: sets})
        entry = body["watched"][0]
        self.assertIsNone(entry["rows"][1]["value"])
        self.assertIsNone(entry["rows"][1]["components"])
        self.assertEqual((entry["verdict"], entry["reason"]), (NJ, "no_value"))
        self.assertTrue(entry["problem"].startswith("5 mm: "), entry["problem"])
        self.assertIn("(dof_held_twice)", entry["problem"])
        record = body["manifest"]["records"][1]
        self.assertEqual(record["watched_problems"]["reaction:CLAMP"], entry["problem"])
        self.assertIsNone(record["watched_values"]["reaction:CLAMP"])
        self.assertIsNone(record["watched_components"]["reaction:CLAMP"])
        close(self, entry["rows"][0]["value"], 525.0)
        close(self, entry["rows"][2]["value"], 548.0)
        self.assertEqual(convergence.watch_verdict_line(entry),
                         f"reaction:CLAMP: NOT JUDGED: no value: {entry['problem']}.")

    def test_u3_probe_answers_as_before_the_split(self):
        """probe() gives the answers, word for word and key for key, that it gave at 88a2286 (the
        texts below are those of that commit), and in the same order of checks."""
        texts = {
            "loaded_tag": ("Tag LOAD_FACE carries a load. The nodal force at a loaded face is the load "
                           "passing through its coupling, not a support reaction (it sums to the "
                           "applied force although the face holds nothing). Probe a tag that holds "
                           "DOFs instead."),
            "no_held_dof": ("Tag YMIN holds no DOF (it carries no boundary condition). Its nodal force "
                            "is an internal-force sum, not a reaction. Probe a tag that has a "
                            "constraint."),
            "gravity_run": ("This run has GRAVITY. The per-node gravity loads (build_metadata) are not "
                            "saved with a run, so the gravity correction of the reaction cannot be "
                            "applied after the solve; the probe would print a number that looks right "
                            "and is wrong. Refused."),
            "nonlinear_run": ("The probe is for linear static runs: with large deflection or "
                              "plasticity the undeformed coordinates are not the lever arm. Refused."),
            "unknown_tag": "Tag NOPE is not in run p/r1. Tags of this run: FIXED_END, LOAD_FACE, YMIN.",
        }
        gravity = 'GRAVITY = {"direction": [0, 0, -1], "g": 9810.0}'
        nlgeom = 'ANALYSIS = {"nlgeom": True}'
        # (case, make_run arguments, tag, reason, the message, whether the deck was read)
        cases = (("unknown", {}, "NOPE", "unknown_tag", texts["unknown_tag"], True),
                 ("no_held_dof", {}, "YMIN", "no_held_dof", texts["no_held_dof"], True),
                 ("loaded", {}, "LOAD_FACE", "loaded_tag", texts["loaded_tag"], True),
                 ("gravity", {"extra": gravity, "loads": []}, "FIXED_END", "gravity_run",
                  texts["gravity_run"], False),
                 ("nonlinear", {"extra": nlgeom}, "fixed_end", "nonlinear_run", texts["nonlinear_run"],
                  False),
                 # the order of the checks: run rules before the deck, the deck before the tag rules
                 ("gravity before unknown_tag", {"extra": gravity}, "NOPE", "gravity_run",
                  texts["gravity_run"], False),
                 ("gravity before loaded_tag", {"extra": gravity}, "LOAD_FACE", "gravity_run",
                  texts["gravity_run"], False),
                 ("nonlinear before no_input", {"extra": nlgeom, "inp": False}, "YMIN",
                  "nonlinear_run", texts["nonlinear_run"], False))
        for case, make, tag, reason, message, deck in cases:
            with self.subTest(case=case):
                tmp = self.root / case.replace(" ", "_")
                project = rp.make_run(tmp, **{**rp.CANTILEVER, **make})
                run_dir = run_layout.run_root(project, "r1")
                results = run_layout.results_dir(run_dir)
                sources = {"parsed_results": str(run_layout.parsed_results_file(results)),
                           "run_config": str(run_layout.config_file(run_dir))}
                if deck:
                    sources["solver_input"] = str(run_layout.inp_files(results)[0])
                expected = {"status": "refused", "reason": reason, "message": message,
                            "tag": tag.upper(), "run": "p/r1", "source_files": sources}
                got = reaction_probe.probe(project, "r1", tag)
                self.assertEqual(json.dumps(got), json.dumps(expected))
                # config_refusal: the same word and text from run_config.py alone (one copy)
                alone = reaction_probe.config_refusal(run_layout.config_file(run_dir), tag)
                if reason == "unknown_tag":
                    # the config alone cannot tell a tag that is no node set from one with no
                    # condition: hence watch_plan checks the tag list first (A2)
                    self.assertEqual(alone[0], "no_held_dof")
                else:
                    self.assertEqual(alone, (reason, message))
        tmp = self.root / "no_input_first"
        project = rp.make_run(tmp, inp=False, **rp.CANTILEVER)
        self.assertEqual(reaction_probe.probe(project, "r1", "YMIN")["reason"], "no_input")
        self.assertEqual(reaction_probe.config_refusal(
            run_layout.config_file(run_layout.run_root(project, "r1")), "YMIN")[0], "no_held_dof")
        tmp = self.root / "unreadable"
        project = rp.make_run(tmp, extra="raise RuntimeError('boom')", **rp.CANTILEVER)
        reason, text = reaction_probe.config_refusal(
            run_layout.config_file(run_layout.run_root(project, "r1")), "FIXED_END")
        self.assertEqual(reason, "no_config")
        self.assertIn("boom", text)
        tmp = self.root / "ok"
        project = rp.make_run(tmp, **rp.CANTILEVER)
        self.assertIsNone(reaction_probe.config_refusal(
            run_layout.config_file(run_layout.run_root(project, "r1")), "fixed_end"))
        ok = reaction_probe.probe(project, "r1", "FIXED_END")
        self.assertEqual(list(ok), ["status", "reason", "tag", "run", "force", "force_magnitude",
                                    "moment", "moment_magnitude", "reference_point",
                                    "reference_method", "reference_note", "dofs_held", "node_count",
                                    "nodes_in_set", "entries", "shared_nodes", "sign_convention",
                                    "disclaimer", "source_files"])
        np.testing.assert_allclose(ok["force"], [0.0, rp.P, 0.0], atol=1e-9)

    def test_u4_near_zero_at_the_middle_size(self):
        forces = dict(FORCES)
        for k in (1, 2, 3):
            forces[k] = [FORCES[k][0], (0.0, 0.0, 0.0), FORCES[k][2]]
        body, _, _ = self.study("reaction:CLAMP", forces=forces)
        entry = body["watched"][0]
        self.assertEqual(entry["rows"][1]["value"], 0.0)
        self.assertEqual(entry["rows"][1]["components"], [0.0, 0.0, 0.0])
        close(self, entry["rows"][1]["change"], 1.0)
        self.assertIsNone(entry["rows"][2]["change"])
        self.assertEqual((entry["verdict"], entry["reason"]), (NJ, "near_zero"))
        line = convergence.watch_verdict_line(entry)
        self.assertIn("zero to a millionth of the largest nodal force magnitude of that size", line)
        self.assertIn("(limit 2%)", line)

    def test_u5_reaction_beside_mises_and_disp(self):
        body, _, _ = self.study("reaction:CLAMP,mises:MID,disp:LOAD", mises=True)
        self.assertEqual(body["status"], "ok")
        clamp, mid, load = body["watched"]
        self.assertEqual([clamp["quantity"], mid["quantity"], load["quantity"]],
                         ["reaction:CLAMP", "mises:MID", "disp:LOAD"])
        for row, value in zip(clamp["rows"], EXPECTED["reaction:CLAMP"][0]):
            close(self, row["value"], value)
        self.assertEqual(clamp["verdict"], "converged")
        for entry, values, limit in ((mid, [mises_of(11, s) for s in (1, 2, 3)], 0.05),
                                     (load, [0.9 * (1.0 + s / 100.0) for s in (1, 2, 3)], 0.02)):
            with self.subTest(quantity=entry["quantity"]):
                self.assertEqual(entry["limit"], limit)
                for row, value in zip(entry["rows"], values):
                    self.assertNotIn("components", row)
                    close(self, row["value"], value)
                self.assertEqual((entry["verdict"], entry["condition"]), ("converged", None))
        for record in body["manifest"]["records"]:
            self.assertEqual(sorted(record["watched_values"]),
                             ["disp:LOAD", "mises:MID", "reaction:CLAMP"])
            self.assertEqual(sorted(record["watched_components"]), ["reaction:CLAMP"])

    def test_u6_a_force_that_is_not_finite_gives_no_value(self):
        forces = dict(FORCES)
        forces[1] = [FORCES[1][0], FORCES[1][1], (float("nan"), 165.0, -150.0)]
        body, _, _ = self.study("reaction:CLAMP", forces=forces)
        entry = body["watched"][0]
        self.assertIsNone(entry["rows"][2]["value"])
        self.assertIsNone(entry["rows"][2]["components"])
        self.assertIsNone(entry["rows"][2]["change"])
        self.assertEqual((entry["verdict"], entry["reason"]), (NJ, "no_value"))
        self.assertTrue(entry["problem"].startswith("2.5 mm: "), entry["problem"])
        self.assertIn("not finite", entry["problem"])
        record = body["manifest"]["records"][2]
        self.assertIsNone(record["watched_values"]["reaction:CLAMP"])
        self.assertIsNone(record["watched_components"]["reaction:CLAMP"])

    def test_a_nan_magnitude_is_never_a_change(self):
        """A1 at the function: a probe answer whose force is not finite gives no value."""
        answer = {"status": "ok", "force": [1.0, float("inf"), 0.0], "force_magnitude": float("inf")}
        with mock.patch.object(reaction_probe, "probe", return_value=answer):
            value, vector, cause = convergence._reaction_value(self.root, "r/5mm",
                                                               {"tag": "CLAMP", "kind": "reaction"})
        self.assertEqual((value, vector), (None, None))
        self.assertIn("not finite", cause)


class WithoutReaction(Workspace):
    """E5: a study that watches no reaction keeps its shape: no watched_components, no
    components in a row, and its readings load no nodal forces."""

    def test_no_reaction_no_new_key(self):
        body, project, _ = self.study("disp:LOAD")
        entry = body["watched"][0]
        for row in entry["rows"]:
            self.assertEqual(sorted(row), ["change", "element_size", "nodes", "value"])
        for record in body["manifest"]["records"]:
            self.assertNotIn("watched_components", record)
        plan = convergence.watch_plan(run_layout.run_root(project, R_TET), "proj/r_tet",
                                      convergence.parse_watch(["disp:LOAD"]))
        self.assertFalse(plan.forces)
        child = run_layout.run_root(project, run_layout.child_ref(R_TET, 5.0))
        self.assertNotIn("nodal_force", plan.reading(child)["arrays"])
        self.assertIn("nodal_force", convergence._read_size_run(child, forces=True)["arrays"])


if __name__ == "__main__":
    unittest.main()
