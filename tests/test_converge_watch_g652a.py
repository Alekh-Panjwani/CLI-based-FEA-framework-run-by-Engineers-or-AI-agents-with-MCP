"""
G6.5.2.a: `fea converge <project> [run] --sizes a,b,c --watch KIND:TAG[,KIND:TAG...] [--json]`:
the study watches chosen quantities at a tag (tools/convergence.py: parse_watch, watch_plan,
watch_assessment, watch_report; core/study_json.py: WATCH_VERDICT_WORDS, WATCH_REASONS, the key
`watched` of build_body).

NO mesher and NO solver. The size runs are stand-ins that FAIL CLOSED: the two mesh build doors,
run.run, the hex geometry reader and the STEP lookup accept only the size runs of the case and raise
an AssertionError for anything else; every call is written to a call list. Each stand-in solve
writes the size run's parsed results (node_ids, displacement, disp_magnitude, mises) and its solver
input with the node sets of the case, by hand: the beam 400 x 20 x 20 mm, node id = 100 s + k at the
s-th size (coarsest first), 18, 20 and 22 nodes. The tag list of the base run gives every tag of the
case the face dimension (2), so the guard reads them as faces; one row adds an edge tag (1).

Run with:
    python -m unittest tests.test_converge_watch_g652a -v
"""

import contextlib
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from core import resource_policy as policy
from core import run_layout, study_json
from tagging import fingerprint
from tools import convergence

GIB = 1024 ** 3
BEAM = {"axial_length": 400.0, "side_a_length": 20.0, "side_b_length": 20.0,
        "side_a_tag": 1, "side_b_tag": 2}
TET_STATE = {"element_size": 8.0, "mesher_type": "tet"}
HEX_STATE = {"element_size": 8.0, "mesher_type": "hex", "stats": {"nodes": 3665}}
R_TET, R_HEX = "r_tet", "r_hex"

SETS = {"FIXED": (1, 2, 3), "ROOT": (3, 4, 5), "LOAD": (6, 7, 8), "NEAR_L": (8, 9, 10),
        "SYM": (11, 12, 13), "PRESS": (14, 15, 16)}
NODES = {1: 18, 2: 20, 3: 22}
ZERO3 = [(0.0, 0.0, 0.0)] * 3
DISP = {6: [(2.4, -3.2, 0.0), (2.472, -3.296, 0.0), (2.49, -3.32, 0.0)],
        7: [(0.0, -3.5, 0.0), (0.0, -3.8, 0.0), (0.0, -3.9, 0.0)],
        8: [(0.0, 1.0, -0.004), (0.0, 1.0, 0.0), (0.0, 1.0, -0.002)],
        17: [(0.0, -9.0, 0.0)] * 3}
MISES = {1: (190, 200, 206), 2: (150, 160, 165), 3: (80, 82, 83), 4: (90, 94, 95),
         5: (100, 105, 106), 6: (40, 40, 40), 7: (40, 40, 40), 8: (50, 50, 50), 9: (60, 62, 62.5),
         10: (70, 74, 75), 11: (48, 50, 50.5), 12: (40, 41, 41.5), 13: (30, 31, 31.2),
         14: (20, 22, 22.5), 15: (15, 16, 16.2), 16: (10, 11, 11.1), 17: (999, 999, 999)}

CONFIG = ('MATERIAL = "ss304"\n'
          'CONSTRAINTS = [{"target": "FIXED", "dof": [1, 2, 3]}, {"target": "SYM", "dof": [3]}]\n'
          'LOADS = [{"target": "LOAD", "type": "force", "vector": [0.0, -500.0, 0.0]},\n'
          '         {"target": "PRESS", "type": "pressure", "magnitude": 1.0}]\n')
WATCH = "disp:LOAD,uy:LOAD,uz:LOAD,mises:ROOT,mises:NEAR_L,mises:SYM,mises:PRESS,mises:FIXED"
STUDIES = {"TET": (R_TET, "tet", (10.0, 5.0, 2.5)), "HEX-A": (R_HEX, "hex", (10.0, 5.0, 2.5)),
           "HEX-B": (R_HEX, "hex", (20.0, 10.0, 5.0))}
DIVISIONS = {"HEX-A": [[40, 4, 4], [80, 4, 4], [160, 8, 8]],
             "HEX-B": [[20, 4, 4], [40, 4, 4], [80, 4, 4]]}

NJ, TC = "not_judged", "touches_condition"
# quantity: (values s1..s3, change s2 and s3 as fractions (the table's percent / 100), verdict of
# TET and HEX-A, verdict of HEX-B, reason, the condition named)
EXPECTED = {
    "disp:LOAD": ((4.0, 4.12, 4.15), (0.03, 0.00728155), "converged", "not_established", None, None),
    "uy:LOAD": ((-3.5, -3.8, -3.9), (0.08571429, 0.02631579), "not_settled", "not_settled", None, None),
    "uz:LOAD": ((-0.004, 0.0, -0.002), (1.0, None), NJ, NJ, "near_zero", None),
    "mises:ROOT": ((100.0, 105.0, 106.0), (0.05, 0.00952381), NJ, NJ, TC, "FIXED"),
    "mises:NEAR_L": ((70.0, 74.0, 75.0), (0.05714286, 0.01351351), NJ, NJ, TC, "LOAD"),
    "mises:SYM": ((48.0, 50.0, 50.5), (0.04166667, 0.01), "converged", "not_established", None, None),
    "mises:PRESS": ((20.0, 22.0, 22.5), (0.1, 0.02272727), "converged", "not_established", None, None),
    "mises:FIXED": ((190.0, 200.0, 206.0), (0.05263158, 0.03), NJ, NJ, TC, "FIXED"),
}
HUMAN_WORDS = {"converged": "CONVERGED", "not_settled": "NOT SETTLED",
               "not_established": "CONVERGENCE NOT ESTABLISHED", "not_judged": "NOT JUDGED"}
ENTRY_KEYS = ["condition", "extrapolation", "extrapolation_reason", "kind", "limit", "problem",
              "quantity", "reason", "rows", "tag", "unit", "verdict"]     # G6.5.2.e: + 2


def _scratch() -> str | None:
    folder = os.environ.get("FEA_TEST_SCRATCH")
    if folder:
        os.makedirs(folder, exist_ok=True)
    return folder or None


def node_values(s: int, disp=None):
    """(node ids, displacement (n, 3), nodal von Mises) of the s-th size run of the case."""
    disp = DISP if disp is None else disp
    ids = [100 * s + k for k in range(1, NODES[s] + 1)]
    vectors = [disp.get(k, ZERO3)[s - 1] for k in range(1, NODES[s] + 1)]
    mises = [float(MISES.get(k, (0.0, 0.0, 0.0))[s - 1]) for k in range(1, NODES[s] + 1)]
    return np.array(ids), np.array(vectors, dtype=float), np.array(mises, dtype=float)


def deck_text(ids_of, sets=None, generate=()) -> str:
    """A stand-in solver input: the nodes and the node sets (ids_of(k) gives the node id of k)."""
    sets = SETS if sets is None else sets
    lines = ["** stand-in solver input of the watch tests (nothing was solved)", "*NODE"]
    lines += [f"{ids_of(k)}, 0.0, 0.0, 0.0" for k in range(1, 19)]
    for name, ks in sets.items():
        ids = [ids_of(k) for k in ks]
        if name in generate:
            lines += [f"*NSET,NSET={name},GENERATE", f"{ids[0]},{ids[-1]},1"]
        else:
            lines += [f"*NSET,NSET={name}", ", ".join(str(n) for n in ids) + ","]
    return "\n".join(lines) + "\n"


def write_results(results: Path, ids, disp, mises, deck: str, job: str) -> None:
    run_layout.raw_of_results(results).mkdir(parents=True, exist_ok=True)
    archive = run_layout.parsed_results_file(results)
    run_layout.ensure_parent(archive)
    np.savez(archive, node_ids=ids, displacement=disp, disp_magnitude=np.linalg.norm(disp, axis=1),
             mises=mises)
    run_layout.inp_file(results, job).write_text(deck, encoding="utf-8")


def make_base(root: Path, run: str, config: str = CONFIG, dims=None, sets=None) -> Path:
    """The project `proj` with ONE base run: run_config.py, the tag list (every tag of the case a
    face unless `dims` says otherwise), and a solver input and results with the s1 values under node
    ids k (the base run is a reference, not a point of the study)."""
    project = Path(root) / "proj"
    run_dir = run_layout.run_root(project, run)
    run_dir.mkdir(parents=True)
    run_layout.config_file(run_dir).write_text(config, encoding="utf-8")
    sets = SETS if sets is None else sets
    entries = {name: fingerprint.make_entry((dims or {}).get(name, fingerprint.DIM_FACE),
                                            [{"centroid": [float(index), 0.0, 0.0], "size": 1.0,
                                              "direction": [1.0, 0.0, 0.0]}])
               for index, name in enumerate(sets)}
    fingerprint.save_manifest(run_layout.manifest_file(run_dir), entries, geometry_file="beam.step")
    ids, disp, mises = node_values(1)
    write_results(run_layout.results_dir(run_dir), ids - 100, disp, mises,
                  deck_text(lambda k: k, sets), run_layout.jobname(project, run))
    return project


def sha_tree(folder: Path) -> dict:
    return {path.relative_to(folder).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(Path(folder).rglob("*")) if path.is_file()}


class Standins:
    """The stand-ins of one or more study calls. They accept only the size runs of `sizes`
    (s = 1, 2, 3 in that order) and raise for anything else (fail closed)."""

    def __init__(self, sizes, mesher="tet", disp=None, sets=None, generate=None):
        self.s_of = {float(size): index + 1 for index, size in enumerate(sizes)}
        self.mesher = mesher
        self.disp = disp
        self.sets = sets or {}             # s -> the node sets of that size run's solver input
        self.generate = generate or {}     # s -> the sets written with GENERATE
        self.calls: list[tuple] = []

    def _size(self, run_name: str) -> float:
        size = run_layout.child_size(run_name)
        if size not in self.s_of:
            raise AssertionError(f"stand-in: no size run {run_name} is planned")
        return size

    def solve(self, project_dir, run_name, export_vtu=True, verbose=False, quiet=False):
        s = self.s_of[self._size(run_name)]
        self.calls.append(("solve", run_name))
        ids, disp, mises = node_values(s, self.disp)
        results = run_layout.results_dir(run_layout.run_root(Path(project_dir), run_name))
        write_results(results, ids, disp, mises,
                      deck_text(lambda k: 100 * s + k, self.sets.get(s), self.generate.get(s, ())),
                      run_layout.jobname(project_dir, run_name))
        return 0

    def tet(self, project_dir, run_name, mesher, size, *args, **kwargs):
        if self.mesher != "tet" or mesher != "tet" or float(size) != self._size(run_name):
            raise AssertionError(f"stand-in: no tet build of {run_name} at {size} is planned")
        self.calls.append(("tet", run_name))

    def hex(self, project_dir, run_name, along, across_a, across_b, tag_a, tag_b):
        if self.mesher != "hex" or (tag_a, tag_b) != (1, 2):
            raise AssertionError(f"stand-in: no hex build of {run_name} is planned")
        self._size(run_name)
        self.calls.append(("hex", run_name, [along, across_a, across_b]))

    def geometry(self, step_path):
        if self.mesher != "hex":
            raise AssertionError("stand-in: no geometry read is planned")
        self.calls.append(("geometry",))
        return dict(BEAM)

    def step(self, project_dir, run_name):
        if self.mesher != "hex":
            raise AssertionError("stand-in: no STEP lookup is planned")
        return {"step_path": Path("beam.step")}

    @contextlib.contextmanager
    def active(self):
        state = HEX_STATE if self.mesher == "hex" else TET_STATE
        with mock.patch("run.run", self.solve), \
             mock.patch("tools.mesh_menu.build_run_mesh", self.tet), \
             mock.patch("tools.mesh_menu.build_run_hex_mesh", self.hex), \
             mock.patch("meshing.mesh_sizing.hex_geometry", self.geometry), \
             mock.patch("meshing.mesh_state.current_fingerprint_for_run", self.step), \
             mock.patch("meshing.mesh_run_state.load_state", return_value=dict(state)), \
             mock.patch.object(policy, "installed_ram_bytes", return_value=16 * GIB), \
             mock.patch("core.logging_setup.setup_logging"):
            yield self

    def builds(self):
        return [c for c in self.calls if c[0] in ("tet", "hex")]

    def solves(self):
        return [c for c in self.calls if c[0] == "solve"]


def json_door(project: Path, run: str, words: list[str], standins: Standins) -> dict:
    out, err = io.StringIO(), io.StringIO()
    with standins.active(), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = convergence.main([str(project), run, *words, "--json"])
    body = json.loads(out.getvalue())
    assert out.getvalue() == study_json.dumps(body), "stdout is not one body and one newline"
    assert body["exit_code"] == code
    return body


def human_door(project: Path, run: str, words: list[str], standins: Standins) -> tuple[int, str]:
    out = io.StringIO()
    with standins.active(), contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        code = convergence.main([str(project), run, *words])
    return code, out.getvalue()


def sizes_word(sizes) -> str:
    return ",".join(f"{size:g}" for size in sizes)


def by_name(watched: list[dict]) -> dict:
    return {entry["quantity"]: entry for entry in watched}


class Workspace(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(dir=_scratch())
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def tet_study(self, watch: list[str], config=CONFIG, dims=None, sets_of_base=None, **standins):
        project = make_base(self.root / f"study{len(os.listdir(self.root))}", R_TET, config, dims,
                            sets_of_base)
        doors = Standins((10.0, 5.0, 2.5), **standins)
        words = ["--sizes", "10,5,2.5"]
        for text in watch:
            words += ["--watch", text]
        return json_door(project, R_TET, words, doors), project, doors


class CaseTable(Workspace):
    """C1 (P1-P6) on TET, HEX-A and HEX-B; U6 the --json and the human line give the same word."""

    def check_study(self, name: str):
        run, mesher, sizes = STUDIES[name]
        project = make_base(self.root / name, run)
        doors = Standins(sizes, mesher)
        body = json_door(project, run, ["--sizes", sizes_word(sizes), "--watch", WATCH], doors)
        self.assertEqual((body["status"], body["exit_code"]), ("ok", 0))
        watched = body["watched"]
        self.assertEqual([e["quantity"] for e in watched], WATCH.split(","))
        self.assertEqual(body["manifest"]["watched"], watched)
        hex_b = name == "HEX-B"
        for entry in watched:
            values, changes, verdict, verdict_b, reason, condition = EXPECTED[entry["quantity"]]
            with self.subTest(study=name, quantity=entry["quantity"]):
                self.assertEqual(sorted(entry), ENTRY_KEYS)      # no extrapolated value (P4)
                self.assertEqual([r["element_size"] for r in entry["rows"]], list(sizes))
                self.assertEqual([r["nodes"] for r in entry["rows"]], [18, 20, 22])
                for row, value in zip(entry["rows"], values):
                    if value == 0.0:
                        self.assertLessEqual(abs(row["value"]), 1e-12)
                    else:
                        self.assertAlmostEqual(row["value"], value, delta=1e-9 * abs(value))
                self.assertIsNone(entry["rows"][0]["change"])
                for row, change in zip(entry["rows"][1:], changes):
                    if change is None:
                        self.assertIsNone(row["change"])
                    else:
                        self.assertAlmostEqual(row["change"], change, delta=1e-8)
                self.assertEqual(entry["verdict"], verdict_b if hex_b else verdict)
                self.assertEqual(entry["reason"], reason)
                self.assertEqual(entry["condition"] and entry["condition"]["tag"], condition)
                self.assertEqual(entry["limit"], 0.05 if entry["kind"] == "mises" else 0.02)
        # every record holds the values of this call, none null
        for record in body["manifest"]["records"]:
            self.assertEqual(sorted(record["watched_values"]), sorted(WATCH.split(",")))
            self.assertNotIn("watched_problems", record)
        # P5: three builds and three solves, through the stand-ins only
        self.assertEqual(len(doors.solves()), 3)
        if mesher == "hex":
            self.assertEqual([c[2] for c in doors.builds()], DIVISIONS[name])
        else:
            self.assertEqual([c[0] for c in doors.builds()], ["tet"] * 3)
        return watched, sizes, run, mesher

    def check_human(self, name: str, watched: list[dict]):
        run, mesher, sizes = STUDIES[name]
        project = make_base(self.root / (name + "_human"), run)
        code, text = human_door(project, run, ["--sizes", sizes_word(sizes), "--watch", WATCH],
                                Standins(sizes, mesher))
        self.assertEqual(code, 0)
        self.assertIn("WATCHED QUANTITIES", text)
        for entry in watched:
            with self.subTest(study=name, quantity=entry["quantity"]):
                lines = [line for line in text.splitlines()
                         if line.startswith(f"  {entry['quantity']}: ")
                         and not line.startswith(f"  {entry['quantity']}: the ")]
                self.assertEqual(len(lines), 1, lines)
                line = lines[0]
                self.assertTrue(line.startswith(f"  {entry['quantity']}: "
                                                f"{HUMAN_WORDS[entry['verdict']]}:"), line)
                if entry["condition"]:
                    self.assertIn(f"shares a node with {entry['condition']['tag']},", line)
                else:
                    self.assertNotIn("shares a node", line)
                self.assertEqual(line.strip(), convergence.watch_verdict_line(entry))

    def test_tet(self):
        watched = self.check_study("TET")[0]
        self.check_human("TET", watched)

    def test_hex_a(self):
        watched = self.check_study("HEX-A")[0]
        self.check_human("HEX-A", watched)

    def test_hex_b(self):
        watched = self.check_study("HEX-B")[0]
        self.check_human("HEX-B", watched)

    def test_guard_names_what_the_condition_is(self):
        watched = by_name(self.check_study("TET")[0])
        # with and rule since G6.5.2.b1 (PLAN A3): these stand-ins write no face ids, so the node rule
        self.assertEqual(watched["mises:ROOT"]["condition"],
                         {"tag": "FIXED", "what": "a support held in x, y and z", "with": [],
                          "rule": "node"})
        self.assertIn("concentrated force", watched["mises:NEAR_L"]["condition"]["what"])

    def test_f1_the_stand_in_value_moves_the_row(self):
        """F1: node 207 uy = -3.7 in place of -3.8: the (5 mm, uy:LOAD) row reads -3.7, so a checker
        that holds it against -3.8 fails; disp:LOAD at 5 mm still reads 4.12."""
        disp = dict(DISP)
        disp[7] = [(0.0, -3.5, 0.0), (0.0, -3.7, 0.0), (0.0, -3.9, 0.0)]
        body, _, _ = self.tet_study([WATCH], disp=disp)
        rows = {e["quantity"]: e["rows"] for e in body["watched"]}
        self.assertAlmostEqual(rows["uy:LOAD"][1]["value"], -3.7, delta=1e-12)
        self.assertNotAlmostEqual(rows["uy:LOAD"][1]["value"], -3.8, delta=1e-3)
        self.assertAlmostEqual(rows["disp:LOAD"][1]["value"], 4.12, delta=1e-9)


class Refusals(Workspace):
    """R1-R3 and the malformed item, on r_tet and r_hex, with and without --json."""

    CASES = (("BOGUS:LOAD", "'BOGUS'"), ("disp:NOPE", "'NOPE'"), ("disp:LOAD,disp:LOAD", "disp:LOAD"),
             ("disp", "'disp'"))

    def test_refused_before_anything(self):
        for run, mesher in ((R_TET, "tet"), (R_HEX, "hex")):
            for item, named in self.CASES:
                for with_json in (True, False):
                    with self.subTest(run=run, item=item, json=with_json):
                        project = make_base(self.root / f"{run}_{len(os.listdir(self.root))}", run)
                        base = run_layout.run_root(project, run)
                        before = sha_tree(base)
                        doors = Standins((10.0, 5.0, 2.5), mesher)
                        words = ["--sizes", "10,5,2.5", "--watch", item]
                        if with_json:
                            body = json_door(project, run, words, doors)
                            self.assertEqual((body["status"], body["exit_code"]), ("refused", 1))
                            self.assertIn(named, body["message"])
                            self.assertNotIn("watched", body)
                        else:
                            with self.assertRaises(convergence.StudyRefused) as caught:
                                human_door(project, run, words, doors)
                            self.assertIn(named, str(caught.exception))
                        self.assertEqual(sha_tree(base), before)
                        self.assertFalse(run_layout.studies_dir(base).exists())
                        self.assertEqual(doors.calls, [])

    def test_a_tag_is_found_whatever_its_case(self):
        body, _, _ = self.tet_study(["DISP:load"])
        self.assertEqual(body["status"], "ok")
        self.assertEqual([e["quantity"] for e in body["watched"]], ["disp:LOAD"])


class ParseWatch(unittest.TestCase):
    def test_items(self):
        self.assertIsNone(convergence.parse_watch(None))
        self.assertEqual(convergence.parse_watch(["UY:Load, mises:SYM"]),
                         [{"kind": "uy", "typed_tag": "Load", "item": "UY:Load"},
                          {"kind": "mises", "typed_tag": "SYM", "item": " mises:SYM"}])

    def test_refusals(self):
        for texts, named in ((["disp:LOAD:x"], "'disp:LOAD:x'"), ([":LOAD"], "':LOAD'"),
                             (["disp:"], "'disp:'"), ([""], "''"), (["disp:LOAD,,uy:LOAD"], "''"),
                             (["UX:load", "ux:LOAD"], "ux:LOAD"), (["vm:LOAD"], "'vm'")):
            with self.subTest(texts=texts):
                with self.assertRaises(convergence.StudyRefused) as caught:
                    convergence.parse_watch(texts)
                self.assertIn(named, str(caught.exception))
                self.assertTrue(str(caught.exception).startswith("No size run was built: "))


class UnitRows(Workspace):

    def conditions(self, config: str, dims=None, sets=None) -> list:
        project = make_base(self.root / "plan", R_TET, config, dims, sets)
        plan = convergence.watch_plan(run_layout.run_root(project, R_TET), "proj/r_tet",
                                      convergence.parse_watch(["mises:ROOT"]))
        return [(c["tag"], c["what"]) for c in plan.conditions]

    def test_u1_two_directions_guard_a_stress(self):
        config = 'CONSTRAINTS = [{"target": "FIXED", "dof": [1, 2]}]\nLOADS = []\n'
        self.assertEqual(self.conditions(config), [("FIXED", "a support held in x and y")])
        body, _, _ = self.tet_study(["mises:ROOT"], config=config)
        entry = body["watched"][0]
        self.assertEqual((entry["verdict"], entry["reason"], entry["condition"]["tag"]),
                         (NJ, TC, "FIXED"))

    def test_u7_entries_of_one_tag_are_one_support(self):
        for dofs in (([1], [3]), ([1], [2], [3])):
            entries = ", ".join(f'{{"target": "{"FIXED" if i % 2 == 0 else "fixed"}", "dof": {d}}}'
                                for i, d in enumerate(dofs))
            config = f"CONSTRAINTS = [{entries}]\nLOADS = []\n"
            with self.subTest(dofs=dofs):
                found = convergence.watch_plan(
                    run_layout.run_root(make_base(self.root / str(len(dofs)), R_TET, config), R_TET),
                    "proj/r_tet", convergence.parse_watch(["mises:ROOT"])).conditions
                self.assertEqual([c["tag"] for c in found], ["FIXED"])
                self.assertIn("x and z" if len(dofs) == 2 else "x, y and z", found[0]["what"])
        body, _, _ = self.tet_study(
            ["mises:ROOT"], config='CONSTRAINTS = [{"target": "FIXED", "dof": [1]}, '
                                   '{"target": "FIXED", "dof": [3]}]\nLOADS = []\n')
        self.assertEqual((body["watched"][0]["reason"], body["watched"][0]["condition"]["tag"]),
                         (TC, "FIXED"))

    def test_two_tags_held_in_one_direction_each_stay_judged(self):
        config = ('CONSTRAINTS = [{"target": "FIXED", "dof": [1]}, {"target": "SYM", "dof": [3]}]\n'
                  'LOADS = [{"target": "PRESS", "type": "pressure", "magnitude": 1.0}]\n')
        self.assertEqual(self.conditions(config), [])

    def test_u8_an_edge_held_in_one_direction_guards(self):
        sets = dict(SETS, EDGE1=(5,))
        config = ('CONSTRAINTS = [{"target": "EDGE1", "dof": [2]}, {"target": "SYM", "dof": [3]}]\n'
                  'LOADS = [{"target": "PRESS", "type": "pressure", "magnitude": 1.0}]\n')
        dims = {"EDGE1": fingerprint.DIM_EDGE}
        self.assertEqual(self.conditions(config, dims, sets),
                         [("EDGE1", "a support held in y on an edge")])
        sets_by_s = {s: sets for s in (1, 2, 3)}
        body, _, _ = self.tet_study(["mises:ROOT,mises:SYM"], config=config, dims=dims,
                                    sets_of_base=sets, sets=sets_by_s)
        root, sym = body["watched"]
        self.assertEqual((root["verdict"], root["reason"], root["condition"]["tag"]), (NJ, TC, "EDGE1"))
        self.assertEqual((sym["verdict"], sym["condition"]), ("converged", None))

    def test_guarded_and_judged_loads_and_unreadable_tags(self):
        config = ('CONSTRAINTS = [{"target": "GHOST", "dof": [3]}]\n'
                  'LOADS = [{"target": "PRESS", "type": "pressure", "magnitude": 1.0},\n'
                  '         {"target": "LOAD", "vector": [0.0, 1.0, 0.0]},\n'
                  '         {"target": "SYM", "type": "pressure", "magnitude": 1.0}]\n')
        found = self.conditions(config, dims={"SYM": fingerprint.DIM_EDGE})
        self.assertEqual([tag for tag, _ in found], ["GHOST", "LOAD", "SYM"])
        self.assertIn("cannot be read", found[0][1])
        self.assertIn("concentrated force", found[1][1])
        self.assertEqual(found[2][1], "a pressure on an edge")

    def test_u2_a_sign_tie_gives_no_value(self):
        disp = dict(DISP)
        disp[6] = [DISP[6][0], DISP[6][1], (0.0, 3.9, 0.0)]       # +3.9 beside -3.9 at 2.5 mm
        body, _, _ = self.tet_study(["uy:LOAD"], disp=disp)
        entry = body["watched"][0]
        self.assertIsNone(entry["rows"][2]["value"])
        self.assertEqual((entry["verdict"], entry["reason"]), (NJ, "no_value"))
        self.assertTrue(entry["problem"].startswith("2.5 mm: "), entry["problem"])
        self.assertIn("both signs", entry["problem"])
        self.assertEqual(body["manifest"]["records"][2]["watched_problems"]["uy:LOAD"], entry["problem"])

    def test_u3_a_deck_without_the_set_gives_no_value(self):
        without_load = {k: v for k, v in SETS.items() if k != "LOAD"}
        body, _, _ = self.tet_study(["disp:LOAD,mises:SYM,mises:NEAR_L"], sets={2: without_load})
        disp, sym, near = body["watched"]
        self.assertIsNone(disp["rows"][1]["value"])
        self.assertEqual((disp["verdict"], disp["reason"]), (NJ, "no_value"))
        self.assertEqual(disp["problem"], "5 mm: its solver input has no node set LOAD")
        # the guard of a stress cannot be decided at 5 mm (no set LOAD there): no_value
        self.assertEqual((sym["verdict"], sym["reason"]), (NJ, "no_value"))
        self.assertTrue(sym["problem"].startswith("5 mm: its solver input has no node set LOAD"))
        # a node shared at 10 mm decides it: touches_condition
        self.assertEqual((near["reason"], near["condition"]["tag"]), (TC, "LOAD"))

    def test_u4_a_kept_size_without_the_value(self):
        project = make_base(self.root, R_TET)
        doors = Standins((10.0, 5.0, 2.5))
        first = json_door(project, R_TET, ["--sizes", "10,5"], doors)
        self.assertNotIn("watched", first)
        body = json_door(project, R_TET, ["--sizes", "2.5", "--watch", "disp:LOAD"], doors)
        entry = body["watched"][0]
        self.assertEqual([r["value"] is None for r in entry["rows"]], [True, True, False])
        self.assertEqual((entry["verdict"], entry["reason"]), (NJ, "no_value"))
        self.assertTrue(entry["problem"].startswith("5 mm: "), entry["problem"])
        self.assertIn("earlier call", entry["problem"])

    def test_u5_watch_twice_joins_both(self):
        body, _, _ = self.tet_study(["disp:LOAD", "mises:SYM,uy:LOAD"])
        self.assertEqual([e["quantity"] for e in body["watched"]], ["disp:LOAD", "mises:SYM", "uy:LOAD"])

    def test_u9_generate_fails_closed(self):
        body, _, _ = self.tet_study(["disp:LOAD"], generate={3: ("LOAD",)})
        entry = body["watched"][0]
        self.assertIsNone(entry["rows"][2]["value"])
        self.assertEqual(entry["reason"], "no_value")
        self.assertIn("GENERATE", entry["problem"])
        self.assertTrue(entry["problem"].startswith("2.5 mm: "))
        body, _, _ = self.tet_study(["mises:SYM,mises:ROOT"], generate={1: ("FIXED",)})
        sym, root = body["watched"]
        self.assertEqual((sym["reason"], sym["problem"][:7]), ("no_value", "10 mm: "))
        self.assertIn("GENERATE", sym["problem"])
        self.assertEqual((root["reason"], root["condition"]["tag"]), (TC, "FIXED"))

    def test_generated_sets_reader(self):
        deck = self.root / "deck.inp"
        deck.write_text("*NSET,NSET=A,GENERATE\n1,10,1\n*NSET, NSET=b\n1,2,3\n*nset,nset=C, generate\n"
                        "4,8,2\n", encoding="utf-8")
        self.assertEqual(convergence._generated_node_sets(deck), {"A", "C"})
        self.assertEqual(convergence._node_sets_from_input(deck)["A"], {1, 10})   # unchanged reader


class WithoutWatch(Workspace):
    def test_no_new_key_without_watch(self):
        project = make_base(self.root, R_TET)
        body = json_door(project, R_TET, ["--sizes", "10,5,2.5"], Standins((10.0, 5.0, 2.5)))
        self.assertEqual(body["status"], "ok")
        self.assertNotIn("watched", body)
        self.assertNotIn("watched", body["manifest"])
        for record in body["manifest"]["records"]:
            self.assertFalse({"watched_values", "watched_problems"} & set(record))
        code, text = human_door(make_base(self.root / "h", R_TET), R_TET, ["--sizes", "10,5,2.5"],
                                Standins((10.0, 5.0, 2.5)))
        self.assertEqual(code, 0)
        self.assertNotIn("WATCHED", text)

    def test_a_dropped_point_withholds_watched(self):
        body, project, _ = self.tet_study(["disp:LOAD"])
        self.assertIsNotNone(body["manifest"]["watched"])
        base = run_layout.run_root(project, R_TET)
        child = run_layout.run_root(project, run_layout.child_ref(R_TET, 5.0))
        run_layout.parsed_results_file(run_layout.results_dir(child)).unlink()
        record = convergence.read_study_record(base)
        self.assertIsNone(record["watched"])
        self.assertEqual(record[convergence.REPLACED_NOT_COMPLETED], [5.0])


class BodySchema(unittest.TestCase):
    ENTRY = {"quantity": "disp:LOAD", "kind": "disp", "tag": "LOAD", "unit": "mm", "limit": 0.02,
             "rows": [], "verdict": None, "reason": None, "condition": None, "problem": None}

    def body(self, status="ok", code=0, message="", **keys):
        study = dict(sizes=[5.0, 4.0], failed=[], manifest_path="m.json", manifest={},
                     displacement_verdict=None, stress_verdict=None)
        study.update(keys)
        return study_json.build_body(status, code, message, **study)

    def test_watched_is_carried_and_checked(self):
        self.assertEqual(self.body(watched=[self.ENTRY])["watched"], [self.ENTRY])
        self.assertNotIn("watched", self.body())
        judged = dict(self.ENTRY, verdict="not_judged", reason="near_zero")
        self.assertEqual(self.body(watched=[judged])["watched"][0]["reason"], "near_zero")
        for bad in (dict(self.ENTRY, verdict="banana"), dict(self.ENTRY, verdict="not_judged"),
                    dict(self.ENTRY, verdict="converged", reason="no_value"),
                    dict(self.ENTRY, verdict="not_judged", reason="banana")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.body(watched=[bad])
        with self.assertRaises(ValueError):
            self.body(watched=None)                     # null only in the second resource_stop shape
        with self.assertRaises(ValueError):
            study_json.build_body("refused", 1, "x", watched=[])
        stop = study_json.build_body("resource_stop", 3, "x", sizes=[5.0], failed=None,
                                     manifest_path=None, manifest=None, displacement_verdict=None,
                                     stress_verdict=None, watched=None)
        self.assertIsNone(stop["watched"])
        self.assertEqual(study_json.WATCH_VERDICT_WORDS,
                         ("converged", "not_settled", "not_established", "not_judged"))
        self.assertEqual(study_json.VERDICT_WORDS, ("converged", "not_settled", "not_established"))


if __name__ == "__main__":
    unittest.main()
