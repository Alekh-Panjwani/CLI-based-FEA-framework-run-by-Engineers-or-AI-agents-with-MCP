"""
G6.5.2.b1: the stress guard of `fea converge ... --watch` sees a clamp split over two tags of one
face (tools/convergence.py: _guarded_conditions, _entity_ids, _support_faces, _support_rule,
_condition_named, _guard; the condition of a watched entry is {tag, what, with, rule}).

NO mesher and NO solver: the fail-closed stand-ins of tests/test_converge_watch_g652a.py (the same
node values: the beam 400 x 20 x 20 mm, node id = 100 s + k at the s-th size, coarsest first), with
ONE addition: the mesh record of each size run (meshing.mesh_run_state.load_state) is a stand-in
that holds stats.entity_tags (the face ids of the tags) only for the sizes a case names, and raises
for a size run the case does not plan. Rows K1-K6 of PLAN.md (G6.5.2.b1), Amendment A; rows K7,
K7b, K7c of ROUND2.md (R2-1: only the supports on FACE tags decide the face rule; an edge
support's entry is not read).

Run with:
    python -m unittest tests.test_converge_watch_g652b1 -v
"""

import contextlib
import json
import os
import unittest
from pathlib import Path
from unittest import mock

from core.logging_setup import PipelineError
from tagging import fingerprint
from tests import test_converge_watch_g652a as g652a
from tools import convergence

NJ, TC, NV = "not_judged", "touches_condition", "no_value"

# K1/K2: the clamp of G6.5.2.a's FIXED split over two tags of ONE face (face 7): x on one, z on
# the other; SYM, LOAD, PRESS as in G6.5.2.a, each its own face.
SETS_K1 = {"CLAMP_X": (1, 2, 3), "CLAMP_Z": (1, 2, 3), "ROOT": (3, 4, 5), "LOAD": (6, 7, 8),
           "NEAR_L": (8, 9, 10), "SYM": (11, 12, 13), "PRESS": (14, 15, 16)}
CONFIG_K1 = ('MATERIAL = "ss304"\n'
             'CONSTRAINTS = [{"target": "CLAMP_X", "dof": [1]}, {"target": "CLAMP_Z", "dof": [3]},\n'
             '               {"target": "SYM", "dof": [3]}]\n'
             'LOADS = [{"target": "LOAD", "type": "force", "vector": [0.0, -500.0, 0.0]},\n'
             '         {"target": "PRESS", "type": "pressure", "magnitude": 1.0}]\n')
FACES_K1 = {"CLAMP_X": [2, [7]], "CLAMP_Z": [2, [7]], "ROOT": [2, [2]], "LOAD": [2, [3]],
            "NEAR_L": [2, [4]], "SYM": [2, [5]], "PRESS": [2, [6]]}
WATCH_K1 = "mises:ROOT,mises:CLAMP_X,mises:SYM,mises:PRESS"

# K3/K4: two planes held in one direction each that meet at an edge (node 13 on both faces).
SETS_K3 = {"FIXED": (1, 2, 3), "ROOT": (3, 4, 5), "LOAD": (6, 7, 8), "SYMA": (11, 12, 13),
           "SYMB": (13, 18), "PRESS": (14, 15, 16)}
CONFIG_K3 = ('MATERIAL = "ss304"\n'
             'CONSTRAINTS = [{"target": "FIXED", "dof": [1, 2, 3]}, {"target": "SYMA", "dof": [3]},\n'
             '               {"target": "SYMB", "dof": [2]}]\n'
             'LOADS = [{"target": "LOAD", "type": "force", "vector": [0.0, -500.0, 0.0]},\n'
             '         {"target": "PRESS", "type": "pressure", "magnitude": 1.0}]\n')
FACES_K3 = {"FIXED": [2, [1]], "ROOT": [2, [2]], "LOAD": [2, [3]], "SYMA": [2, [8]],
            "SYMB": [2, [9]], "PRESS": [2, [6]]}

# K5: the tags of G6.5.2.a, each its own face
FACES_A = {"FIXED": [2, [1]], "ROOT": [2, [2]], "LOAD": [2, [3]], "NEAR_L": [2, [4]],
           "SYM": [2, [5]], "PRESS": [2, [6]]}

# K7 (ROUND2 R2-1): K3 plus a support on an EDGE tag, EDGE1 = (k17) held in y, tag dimension 1,
# its entity entry [1, [5]] (K7b: malformed, [1, []]; K7c: no entity_tags at all).
SETS_K7 = dict(SETS_K3, EDGE1=(17,))
CONFIG_K7 = ('MATERIAL = "ss304"\n'
             'CONSTRAINTS = [{"target": "FIXED", "dof": [1, 2, 3]}, {"target": "SYMA", "dof": [3]},\n'
             '               {"target": "SYMB", "dof": [2]}, {"target": "EDGE1", "dof": [2]}]\n'
             'LOADS = [{"target": "LOAD", "type": "force", "vector": [0.0, -500.0, 0.0]},\n'
             '         {"target": "PRESS", "type": "pressure", "magnitude": 1.0}]\n')
FACES_K7 = dict(FACES_K3, EDGE1=[1, [5]])
DIMS_K7 = {"EDGE1": fingerprint.DIM_EDGE}

NODE_RULE = "by the node rule (at {size} mm "
NOT_TOLD = "so the faces could not be told apart"
REMEDY = ("solving that size again writes a mesh record with face ids, so the faces can then be "
          "told apart")


def every(faces: dict) -> dict:
    return {s: faces for s in (1, 2, 3)}


class Doors(g652a.Standins):
    """The stand-ins of G6.5.2.a, and a stand-in mesh record per run: the base run and every size
    run get the record of the case's mesher; a size run s gets stats.entity_tags = faces[s] only
    when the case names s; a size run that is not planned raises (fail closed)."""

    def __init__(self, sizes, mesher="tet", faces=None, **standins):
        super().__init__(sizes, mesher, **standins)
        self.faces = faces or {}

    def state(self, run_dir):
        state = json.loads(json.dumps(g652a.HEX_STATE if self.mesher == "hex" else g652a.TET_STATE))
        name = Path(run_dir).name
        if name.endswith("mm"):
            s = self.s_of.get(float(name[:-2]))
            if s is None:
                raise AssertionError(f"stand-in: no mesh record of {run_dir} is planned")
            if s in self.faces:
                state.setdefault("stats", {})["entity_tags"] = json.loads(json.dumps(self.faces[s]))
            self.calls.append(("state", name))
        return state

    @contextlib.contextmanager
    def active(self):
        with super().active(), mock.patch("meshing.mesh_run_state.load_state", self.state):
            yield self


def verdict_line(text: str, quantity: str) -> str:
    lines = [line for line in text.splitlines()
             if line.startswith(f"  {quantity}: ") and not line.startswith(f"  {quantity}: the ")]
    assert len(lines) == 1, lines
    return lines[0]


class Cases(g652a.Workspace):

    def study(self, name, config, sets, watch, faces=None, sets_by_s=None, dims=None):
        run, mesher, sizes = g652a.STUDIES[name]
        project = g652a.make_base(self.root / f"{name}_{len(os.listdir(self.root))}", run, config,
                                  dims, sets)
        doors = Doors(sizes, mesher, faces=faces, sets=sets_by_s or every(sets))
        body = g652a.json_door(project, run, ["--sizes", g652a.sizes_word(sizes), "--watch", watch],
                               doors)
        self.assertEqual((body["status"], body["exit_code"]), ("ok", 0))
        self.assertEqual(body["manifest"]["watched"], body["watched"])
        self.assertEqual(len(doors.solves()), 3)
        return g652a.by_name(body["watched"]), doors

    def human(self, name, config, sets, watch, faces=None) -> str:
        run, mesher, sizes = g652a.STUDIES[name]
        project = g652a.make_base(self.root / f"{name}_h{len(os.listdir(self.root))}", run, config,
                                  None, sets)
        code, text = g652a.human_door(project, run, ["--sizes", g652a.sizes_word(sizes),
                                                     "--watch", watch],
                                      Doors(sizes, mesher, faces=faces, sets=every(sets)))
        self.assertEqual(code, 0)
        return text

    def values(self, entry, expected):
        for row, value in zip(entry["rows"], expected):
            self.assertAlmostEqual(row["value"], value, delta=1e-9 * abs(value))

    def check_split_clamp(self, faces, rule):
        for name in ("TET", "HEX-A"):
            with self.subTest(study=name):
                watched, doors = self.study(name, CONFIG_K1, SETS_K1, WATCH_K1, faces=faces)
                self.assertTrue([c for c in doors.calls if c[0] == "state"])
                for quantity, values in (("mises:ROOT", (100.0, 105.0, 106.0)),
                                         ("mises:CLAMP_X", (190.0, 200.0, 206.0))):
                    entry = watched[quantity]
                    self.values(entry, values)
                    self.assertEqual((entry["verdict"], entry["reason"]), (NJ, TC), quantity)
                    condition = entry["condition"]
                    self.assertEqual(sorted(condition), ["rule", "tag", "what", "with"])
                    self.assertEqual((condition["tag"], condition["with"], condition["rule"]),
                                     ("CLAMP_X", ["CLAMP_Z"], rule))
                    self.assertTrue(condition["what"].startswith(
                        "a support held in x, which with CLAMP_Z holds "), condition["what"])
                    self.assertIn(" in x and z: a clamp", condition["what"])
                    self.assertIsNone(entry["problem"])
                for quantity in ("mises:SYM", "mises:PRESS"):
                    entry = watched[quantity]
                    self.assertEqual((entry["verdict"], entry["reason"], entry["condition"]),
                                     ("converged", None, None), quantity)
                return_what = watched["mises:ROOT"]["condition"]["what"]
        return return_what

    def test_k1_split_clamp_by_face_ids(self):
        what = self.check_split_clamp(every(FACES_K1), "face")
        self.assertEqual(what, "a support held in x, which with CLAMP_Z holds one face in x and z: "
                               "a clamp")
        line = verdict_line(self.human("TET", CONFIG_K1, SETS_K1, WATCH_K1, every(FACES_K1)),
                            "mises:ROOT")
        self.assertTrue(line.startswith("  mises:ROOT: NOT JUDGED: the tag ROOT shares a node with "
                                        "CLAMP_X, "), line)
        self.assertIn("CLAMP_Z", line)
        self.assertIn("x and z", line)

    def test_k2_split_clamp_without_face_ids(self):
        what = self.check_split_clamp(None, "node")
        self.assertIn("holds 3 nodes in x and z: a clamp at those nodes", what)
        self.assertIn(NODE_RULE.format(size="10") + "its mesh record holds no face ids", what)
        self.assertIn(NOT_TOLD, what)
        self.assertIn(REMEDY, what)
        line = verdict_line(self.human("HEX-A", CONFIG_K1, SETS_K1, WATCH_K1), "mises:CLAMP_X")
        self.assertIn("shares a node with CLAMP_X, ", line)
        for words in ("CLAMP_Z", "x and z", NOT_TOLD, "10 mm", REMEDY):
            self.assertIn(words, line)

    def test_k3_two_planes_at_an_edge_are_judged_by_face_ids(self):
        for name, verdict in (("TET", "converged"), ("HEX-A", "converged"),
                              ("HEX-B", "not_established")):
            with self.subTest(study=name):
                watched, _ = self.study(name, CONFIG_K3, SETS_K3, "mises:SYMA", faces=every(FACES_K3))
                entry = watched["mises:SYMA"]
                self.values(entry, (48.0, 50.0, 50.5))
                self.assertAlmostEqual(entry["rows"][2]["change"], 0.01, delta=1e-8)
                self.assertEqual((entry["verdict"], entry["reason"], entry["condition"]),
                                 (verdict, None, None))

    def test_k4_two_planes_without_face_ids_are_not_judged(self):
        watched, _ = self.study("TET", CONFIG_K3, SETS_K3, "mises:SYMA")
        entry = watched["mises:SYMA"]
        self.assertEqual((entry["verdict"], entry["reason"]), (NJ, TC))
        condition = entry["condition"]
        self.assertEqual((condition["tag"], condition["with"], condition["rule"]),
                         ("SYMA", ["SYMB"], "node"))
        self.assertIn("which with SYMB holds one node in y and z: a clamp at that node", condition["what"])
        line = verdict_line(self.human("TET", CONFIG_K3, SETS_K3, "mises:SYMA"), "mises:SYMA")
        for words in (NOT_TOLD, "10 mm", REMEDY, "SYMB"):
            self.assertIn(words, line)

    def test_k5_g652a_rows_with_face_ids(self):
        """The table of G6.5.2.a, unchanged with every tag its own face (the rule is face)."""
        for name in ("TET", "HEX-A", "HEX-B"):
            with self.subTest(study=name):
                watched, _ = self.study(name, g652a.CONFIG, g652a.SETS, g652a.WATCH,
                                        faces=every(FACES_A))
                hex_b = name == "HEX-B"
                for quantity, (values, changes, verdict, verdict_b, reason, condition) in \
                        g652a.EXPECTED.items():
                    entry = watched[quantity]
                    self.assertEqual(entry["verdict"], verdict_b if hex_b else verdict, quantity)
                    self.assertEqual(entry["reason"], reason, quantity)
                    self.assertEqual(entry["condition"] and entry["condition"]["tag"], condition)
                    for row, change in zip(entry["rows"][1:], changes):
                        if change is None:
                            self.assertIsNone(row["change"])
                        else:
                            self.assertAlmostEqual(row["change"], change, delta=1e-8)
                self.assertEqual(watched["mises:ROOT"]["condition"],
                                 {"tag": "FIXED", "what": "a support held in x, y and z",
                                  "with": [], "rule": "face"})
                self.assertEqual((watched["mises:NEAR_L"]["condition"]["with"],
                                  watched["mises:NEAR_L"]["condition"]["rule"]), ([], None))

    # K6 -----------------------------------------------------------------------------------------

    def test_k6a_two_tags_sharing_one_of_their_faces_are_both_guarded(self):
        sets = {"A": (1, 2), "B": (4, 5), "LOAD": (6, 7, 8), "PRESS": (14, 15, 16)}
        config = ('CONSTRAINTS = [{"target": "A", "dof": [1]}, {"target": "B", "dof": [3]}]\n'
                  'LOADS = [{"target": "LOAD", "type": "force", "vector": [0.0, -500.0, 0.0]}]\n')
        shared = {"A": [2, [1, 2]], "B": [2, [1, 3]], "LOAD": [2, [4]], "PRESS": [2, [5]]}
        watched, _ = self.study("TET", config, sets, "mises:A,mises:B", faces=every(shared))
        for quantity, tag, other in (("mises:A", "A", "B"), ("mises:B", "B", "A")):
            condition = watched[quantity]["condition"]
            self.assertEqual(watched[quantity]["reason"], TC)
            self.assertEqual((condition["tag"], condition["with"], condition["rule"]),
                             (tag, [other], "face"))
            self.assertIn(f"which with {other} holds one face in x and z: a clamp", condition["what"])
        # the control: no face in common, both judged
        apart = dict(shared, B=[2, [3]])
        watched, _ = self.study("TET", config, sets, "mises:A,mises:B", faces=every(apart))
        self.assertEqual([(e["verdict"], e["condition"]) for e in watched.values()],
                         [("converged", None), ("converged", None)])

    def test_k6b_a_malformed_entry_gives_the_node_rule_and_is_named(self):
        for entry_z, words in (([2, []], "[2, []], holds no face id"),
                               ("seven", "\"seven\", is not [dimension, [ids]]"),
                               ([1, [7]], "[1, [7]], holds no face id")):
            with self.subTest(entry=entry_z):
                watched, _ = self.study("TET", CONFIG_K1, SETS_K1, "mises:ROOT",
                                        faces=every(dict(FACES_K1, CLAMP_Z=entry_z)))
                condition = watched["mises:ROOT"]["condition"]
                self.assertEqual((condition["tag"], condition["with"], condition["rule"]),
                                 ("CLAMP_X", ["CLAMP_Z"], "node"))
                self.assertIn(f"at 10 mm the entry of CLAMP_Z in its mesh record, {words}",
                              condition["what"])
                self.assertIn(NOT_TOLD, condition["what"])
                self.assertNotIn(REMEDY, condition["what"])      # solving again would not mend it

    def test_k6c_each_size_by_its_own_rule_guarded_if_either_says_so(self):
        for faces, size in (({1: FACES_K3, 3: FACES_K3}, "5"), ({2: FACES_K3}, "10")):
            with self.subTest(sizes_with_face_ids=sorted(faces)):
                watched, _ = self.study("TET", CONFIG_K3, SETS_K3, "mises:SYMA", faces=faces)
                entry = watched["mises:SYMA"]
                self.assertEqual((entry["verdict"], entry["reason"]), (NJ, TC))
                self.assertEqual((entry["condition"]["with"], entry["condition"]["rule"]),
                                 (["SYMB"], "node"))
                self.assertIn(NODE_RULE.format(size=size) + "its mesh record holds no face ids",
                              entry["condition"]["what"])

    def test_k6d_a_support_set_missing_at_a_size_gives_no_value(self):
        without_z = {k: v for k, v in SETS_K1.items() if k != "CLAMP_Z"}
        for faces in (every(FACES_K1), None):
            with self.subTest(face_ids=faces is not None):
                watched, _ = self.study("TET", CONFIG_K1, SETS_K1, "mises:ROOT,mises:NEAR_L",
                                        faces=faces, sets_by_s={1: SETS_K1, 2: without_z,
                                                                3: SETS_K1})
                root = watched["mises:ROOT"]
                self.assertEqual((root["verdict"], root["reason"], root["condition"]), (NJ, NV, None))
                self.assertTrue(root["problem"].startswith(
                    "5 mm: its solver input has no node set CLAMP_Z, so the directions the support "
                    "CLAMP_Z holds at that size are not known"), root["problem"])
                # a condition guarded by itself (the force on LOAD) is still named
                near = watched["mises:NEAR_L"]
                self.assertEqual((near["reason"], near["condition"]["tag"], near["condition"]["rule"]),
                                 (TC, "LOAD", None))

    def test_k6e_split_clamp_with_an_empty_entry(self):
        watched, _ = self.study("HEX-A", CONFIG_K1, SETS_K1, "mises:ROOT",
                                faces=every(dict(FACES_K1, CLAMP_Z=[2, []])))
        entry = watched["mises:ROOT"]
        self.assertEqual((entry["verdict"], entry["reason"]), (NJ, TC))
        self.assertEqual((entry["condition"]["tag"], entry["condition"]["rule"]), ("CLAMP_X", "node"))

    def test_k6f_a_one_tag_clamp_is_guarded_whatever_its_entry(self):
        watched, _ = self.study("TET", g652a.CONFIG, g652a.SETS, "mises:ROOT,mises:SYM",
                                faces=every(dict(FACES_A, FIXED=[1, [4]])))
        self.assertEqual(watched["mises:ROOT"]["condition"],
                         {"tag": "FIXED", "what": "a support held in x, y and z", "with": [],
                          "rule": "node"})
        self.assertEqual((watched["mises:SYM"]["verdict"], watched["mises:SYM"]["condition"]),
                         ("converged", None))

    # K7 (ROUND2 R2-1) ---------------------------------------------------------------------------

    def test_k7_an_edge_support_leaves_the_two_planes_judged(self):
        """K7 (entry [1, [5]]) and K7b (entry [1, []]): the edge support is left out of the face
        rule, well formed or not, so SYMA reads converged on TET and HEX-A, as K3."""
        for edge_entry in ([1, [5]], [1, []]):
            for name in ("TET", "HEX-A"):
                with self.subTest(edge_entry=edge_entry, study=name):
                    watched, doors = self.study(name, CONFIG_K7, SETS_K7, "mises:SYMA",
                                                faces=every(dict(FACES_K7, EDGE1=edge_entry)),
                                                dims=DIMS_K7)
                    self.assertTrue([c for c in doors.calls if c[0] == "state"])
                    entry = watched["mises:SYMA"]
                    self.values(entry, (48.0, 50.0, 50.5))
                    self.assertAlmostEqual(entry["rows"][2]["change"], 0.01, delta=1e-8)
                    self.assertEqual((entry["verdict"], entry["reason"], entry["condition"],
                                      entry["problem"]), ("converged", None, None, None))

    def test_k7c_without_face_ids_the_node_rule_as_k4(self):
        for name in ("TET", "HEX-A"):
            with self.subTest(study=name):
                watched, _ = self.study(name, CONFIG_K7, SETS_K7, "mises:SYMA", dims=DIMS_K7)
                entry = watched["mises:SYMA"]
                self.assertEqual((entry["verdict"], entry["reason"]), (NJ, TC))
                condition = entry["condition"]
                self.assertEqual((condition["tag"], condition["with"], condition["rule"]),
                                 ("SYMA", ["SYMB"], "node"))
                self.assertIn("which with SYMB holds one node in y and z: a clamp at that node",
                              condition["what"])
                self.assertIn(NODE_RULE.format(size="10") + "its mesh record holds no face ids",
                              condition["what"])
                self.assertIn(REMEDY, condition["what"])

    def test_k7_the_edge_support_stays_guarded_by_itself(self):
        """B3 unchanged: a watched tag that shares the edge support's node is not judged, with the
        edge support named for what it is (with [], rule null), also when its entry is not read."""
        sets = dict(SETS_K7, NEAR_E=(17,))
        watched, _ = self.study("TET", CONFIG_K7, sets, "mises:SYMA,mises:NEAR_E",
                                faces=every(FACES_K7), dims=DIMS_K7)
        self.assertEqual(watched["mises:SYMA"]["verdict"], "converged")
        near = watched["mises:NEAR_E"]
        self.assertEqual((near["verdict"], near["reason"], near["condition"]),
                         (NJ, TC, {"tag": "EDGE1", "what": "a support held in y on an edge",
                                   "with": [], "rule": None}))


class SupportFaces(unittest.TestCase):
    """_support_faces and _entity_ids on records made by hand (no study)."""

    SUPPORTS = [{"tag": "CLAMP_X", "nset": "CLAMP_X", "dim": 2},
                {"tag": "CLAMP_Z", "nset": "CLAMP_Z", "dim": 2}]

    def faces(self, entity, supports=None):
        return convergence._support_faces({"dir": Path("nowhere"), "entity": (entity, None, False)},
                                          self.SUPPORTS if supports is None else supports)

    def test_well_formed_entries(self):
        self.assertEqual(self.faces({"CLAMP_X": [2, [7]], "clamp_z": [2, [7, 8]], "ROOT": "x"}),
                         ({"CLAMP_X": {7}, "CLAMP_Z": {7, 8}}, None, False))

    def test_entries_that_give_the_node_rule(self):
        for entry_z, words, remedy in (
                (None, "its mesh record has no face ids of CLAMP_Z", True),
                ([2, []], "holds no face id", False),
                ([1, [7]], "holds no face id", False),
                ([2, [True]], "is not [dimension, [ids]]", False),
                ([2, [7], 3], "is not [dimension, [ids]]", False),
                ([2.0, [7]], "is not [dimension, [ids]]", False),
                ("seven", "is not [dimension, [ids]]", False)):
            with self.subTest(entry=entry_z):
                entity = {"CLAMP_X": [2, [7]]}
                if entry_z is not None:
                    entity["CLAMP_Z"] = entry_z
                faces, why, again = self.faces(entity)
                self.assertIsNone(faces)
                self.assertIn(words, why)
                self.assertEqual(again, remedy)
        faces, why, again = self.faces({"CLAMP_X": [2, [7]], "CLAMP_Z": [2, [7]], "clamp_z": [2, [7]]})
        self.assertEqual((faces, again), (None, False))
        self.assertIn("2 entries for CLAMP_Z", why)

    def test_an_edge_support_entry_is_not_read(self):
        """R2-1: well formed, malformed or missing, the entry of a support on an edge tag decides
        nothing; the face supports alone give the face rule."""
        supports = self.SUPPORTS + [{"tag": "EDGE1", "nset": "EDGE1", "dim": 1}]
        for entry in ([1, [5]], [1, []], [2, [7]], "seven", None):
            with self.subTest(entry=entry):
                entity = {"CLAMP_X": [2, [7]], "CLAMP_Z": [2, [8]]}
                if entry is not None:
                    entity["EDGE1"] = entry
                self.assertEqual(self.faces(entity, supports),
                                 ({"CLAMP_X": {7}, "CLAMP_Z": {8}}, None, False))

    def test_a_support_whose_dimension_cannot_be_read_gives_the_node_rule(self):
        """R2-1: fail safe, named, no remedy, and the mesh record is not read."""
        supports = self.SUPPORTS + [{"tag": "LOST", "nset": "LOST", "dim": None}]
        with mock.patch("meshing.mesh_run_state.load_state") as load:
            faces, why, again = convergence._support_faces({"dir": Path("size_run")}, supports)
        load.assert_not_called()
        self.assertEqual((faces, again), (None, False))
        self.assertEqual(why, "the dimension of LOST in the run's tag list cannot be read")

    def test_mesh_records_without_face_ids(self):
        for loaded, words in (({"element_size": 5.0, "mesher_type": "tet"}, "holds no face ids"),
                              ({"stats": {"nodes": 3}}, "holds no face ids"),
                              (None, "it has no mesh record"),
                              (PipelineError("bad record"), "cannot be read (bad record)")):
            with self.subTest(loaded=loaded):
                kwargs = ({"side_effect": loaded} if isinstance(loaded, Exception)
                          else {"return_value": loaded})
                with mock.patch("meshing.mesh_run_state.load_state", **kwargs) as load:
                    reading = {"dir": Path("size_run")}
                    self.assertEqual(convergence._support_faces(reading, self.SUPPORTS)[1:],
                                     (convergence._entity_ids(reading)[1], True))
                    self.assertIn(words, convergence._entity_ids(reading)[1])
                    load.assert_called_once_with(Path("size_run"))      # read once per reading


if __name__ == "__main__":
    unittest.main()
