"""GM.1.2.d, tagging side: --json on `tagging.pick --list / --list-edges` (door `fea tag`) and on
`tagging.resolve`. (The `fea mesh --json` side of the leaf was split off and is not in this file.)

Every case is a REAL child process on a throw-away workspace (tests/_gm12d_cases.py), stdout and
stderr on separate pipes; only the safety net of cli.py is tested with a faked child. The expected
geometry (box x 0..400, y 0..20, z 0..20 mm) is written out here, not read from the code under test.
"""

import contextlib
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests import _gm12d_cases as cases
from tests import _project_builder as beam

PICK_KEYS = {"command", "status", "exit_code", "read_only", "project_dir", "geometry_file", "units",
             "faces", "edges", "child_exit_code", "message", "error"}
RESOLVE_KEYS = {"command", "status", "exit_code", "read_only", "project_dir", "geometry_file",
                "units", "dim", "criteria", "match", "candidates", "checked", "message", "error"}
PICK_EXIT = {"ok": 0, "unknown_project": 1, "error": 1, "usage_error": 2}
RESOLVE_EXIT = {"ok": 0, "ambiguous": 1, "no_match": 1, "unknown_project": 1, "error": 1,
                "usage_error": 2}
FACE_CRITERIA = "normal, tolerance_deg, size_min, size_max, centroid_near, radius"
EDGE_CRITERIA = "direction, tolerance_deg, size_min, size_max, centroid_near, radius"

# (centroid, size, axis): the six faces and the twelve edges of the box.
F6 = [((0, 10, 10), 400, (1, 0, 0)), ((400, 10, 10), 400, (1, 0, 0)),
      ((200, 0, 10), 8000, (0, 1, 0)), ((200, 20, 10), 8000, (0, 1, 0)),
      ((200, 10, 0), 8000, (0, 0, 1)), ((200, 10, 20), 8000, (0, 0, 1))]
E12 = ([((200, y, z), 400, (1, 0, 0)) for y in (0, 20) for z in (0, 20)]
       + [((x, 10, z), 20, (0, 1, 0)) for x in (0, 400) for z in (0, 20)]
       + [((x, y, 10), 20, (0, 0, 1)) for x in (0, 400) for y in (0, 20)])

_state: dict = {}


def setUpModule():
    tmp = tempfile.TemporaryDirectory()
    workspace = cases.new_workspace(tmp.name)
    projects = cases.build_fixture(workspace)
    _state.update(tmp=tmp, workspace=workspace, projects=projects, done={},
                  before=tree(projects))


def tearDownModule():
    _state["tmp"].cleanup()
    _state.clear()


def tree(folder: Path) -> dict:
    """Every file under a folder with the sha256 of its bytes."""
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(folder).rglob("*")) if p.is_file()}


def run(door: str, words: list[str], fresh: bool = False):
    """One real process; a command already run is not run again (every command here is read-only,
    which the tests assert on the tree)."""
    key = (door, tuple(words))
    if fresh or key not in _state["done"]:
        _state["done"][key] = cases.start(_state["workspace"], door,
                                          cases.words_for(_state["projects"], words))
    return _state["done"][key]


def close(got, expected) -> bool:
    return abs(got - expected) <= 1e-6 * max(1.0, abs(expected))


def close3(got, expected) -> bool:
    return len(got) == 3 and all(close(a, b) for a, b in zip(got, expected))


class _Case(unittest.TestCase):
    maxDiff = None

    def body_of(self, done, keys: set, table: dict, command: str) -> dict:
        """The WHOLE of stdout is one JSON object and one newline (parsed, then compared byte for
        byte with the text of what was parsed), with the full key set and the rules of every body."""
        text = done.stdout.decode("utf-8")
        try:
            body = json.loads(text)
        except ValueError:
            self.fail(f"stdout is not one JSON object: {text[:300]!r}")
        self.assertIsInstance(body, dict)
        self.assertEqual(text, json.dumps(body, indent=2) + "\n")
        self.assertEqual(set(body), keys)
        self.assertEqual(body["command"], command)
        self.assertIs(body["read_only"], True)
        self.assertEqual(body["units"], "mm")
        self.assertIn(body["status"], table)
        self.assertIs(type(body["exit_code"]), int)
        self.assertEqual(body["exit_code"], done.returncode)
        self.assertEqual(body["exit_code"], table[body["status"]])
        if body["status"] == "ok":
            self.assertEqual(body["message"], "")
            self.assertIsNone(body["error"])
        else:
            self.assertTrue(body["message"])
            self.assertEqual(body["error"], body["message"])
        self.assertNotIn("Traceback", done.stderr.decode("utf-8"))
        return body

    def pick(self, done, status: str) -> dict:
        body = self.body_of(done, PICK_KEYS, PICK_EXIT, "tagging.pick")
        self.assertEqual(body["status"], status, body["message"])
        self.assertIsNone(body["child_exit_code"])
        if status != "ok":
            self.assertIsNone(body["faces"])
            self.assertIsNone(body["edges"])
        return body

    def resolve(self, done, status: str) -> dict:
        body = self.body_of(done, RESOLVE_KEYS, RESOLVE_EXIT, "tagging.resolve")
        self.assertEqual(body["status"], status, body["message"])
        if status != "ok":
            self.assertIsNone(body["match"])
        if status in ("error", "usage_error", "unknown_project"):
            self.assertIsNone(body["candidates"])
            self.assertIsNone(body["checked"])
        return body

    def assert_entities(self, got: list, expected: list) -> None:
        """Exactly the expected entities, each found by its centroid: size, direction along the axis
        (either sign), distinct tags, and nothing else in the list."""
        self.assertEqual(len(got), len(expected))
        self.assertEqual(len({e["tag"] for e in got}), len(expected))
        for centroid, size, axis in expected:
            found = [e for e in got if close3(e["centroid"], centroid)]
            self.assertEqual(len(found), 1, f"entity at {centroid}")
            self.assertTrue(close(found[0]["size"], size), found[0])
            self.assertTrue(close3([abs(v) for v in found[0]["direction"]], axis), found[0])
            self.assertIs(type(found[0]["tag"]), int)
        self.assertTrue(close(sum(e["size"] for e in got), sum(size for _, size, _ in expected)))

    def assert_nothing_written(self) -> None:
        self.assertEqual(tree(_state["projects"]), _state["before"])

    def same_exit_without_json(self, door: str, words: list[str]) -> None:
        human = [w for w in words if w != "--json"]
        self.assertEqual(run(door, human).returncode, run(door, words).returncode, (door, words))


class SchemaTests(unittest.TestCase):
    """The schema objects are the two body functions: the tests read exactly their __doc__."""

    def test_pick_docstring_is_the_schema(self):
        from core import tagging_json
        doc = tagging_json.build_pick_body.__doc__
        self.assertIn("--json", doc)
        for key in PICK_KEYS | {"tag", "centroid", "size", "direction"}:
            self.assertRegex(doc, rf"(?m)^\s+{key}\s", key)
        for word, code in PICK_EXIT.items():
            self.assertRegex(doc, rf"(?m)^\s+{word}\s+\({code}\)", word)
        self.assertEqual(tagging_json.PICK_EXIT_CODES, PICK_EXIT)
        # A face direction of the pick list is an axis with an arbitrary sign, never "outward".
        self.assertIn("ARBITRARY sign", doc)
        self.assertNotIn("outward", doc.replace("outward_normal", "").lower())

    def test_resolve_docstring_is_the_schema(self):
        from core import tagging_json
        from tagging import fingerprint, resolve
        doc = tagging_json.build_resolve_body.__doc__
        self.assertIn("--json", doc)
        for key in RESOLVE_KEYS | {"outward_normal"}:
            self.assertRegex(doc, rf"(?m)^\s+{key}\s", key)
        for word, code in RESOLVE_EXIT.items():
            self.assertRegex(doc, rf"(?m)^\s+{word}\s+\({code}\)", word)
        self.assertEqual(tagging_json.RESOLVE_EXIT_CODES, RESOLVE_EXIT)
        # The two key sets come from the matcher code and stand in the docstring.
        self.assertEqual(", ".join(resolve.criteria_keys(fingerprint.DIM_FACE)), FACE_CRITERIA)
        self.assertEqual(", ".join(resolve.criteria_keys(fingerprint.DIM_EDGE)), EDGE_CRITERIA)
        self.assertRegex(doc, rf"(?m)^\s+face:\s+{FACE_CRITERIA}$")
        self.assertRegex(doc, rf"(?m)^\s+edge:\s+{EDGE_CRITERIA}$")

    def test_a_body_cannot_contradict_itself(self):
        from core import tagging_json as tj
        one = {"tag": 1, "centroid": [0.0, 0.0, 0.0], "size": 1.0, "direction": [1.0, 0.0, 0.0]}
        two = dict(one, tag=2)
        facts = {"project_dir": "/p", "geometry_file": "g.step"}
        search = dict(facts, dim="face", criteria={"size_min": 1})
        refused = [
            lambda: tj.build_pick_body("ok", 1, "", faces=[one], **facts),
            lambda: tj.build_pick_body("done", 0, ""),
            lambda: tj.build_pick_body("ok", 0, "text", faces=[one], **facts),
            lambda: tj.build_pick_body("ok", 0, "", **facts),
            lambda: tj.build_pick_body("error", 1, ""),
            lambda: tj.build_pick_body("error", 1, "m", faces=[one]),
            lambda: tj.build_pick_body("usage_error", 2, "m", child_exit_code=2),
            lambda: tj.build_pick_body("ambiguous", 1, "m"),
            lambda: tj.build_resolve_body("ok", 0, "", match=one, candidates=[one, two], checked=6, **search),
            lambda: tj.build_resolve_body("ok", 0, "", match=one, candidates=[two], checked=6, **search),
            lambda: tj.build_resolve_body("ambiguous", 1, "m", candidates=[one], checked=6, **search),
            lambda: tj.build_resolve_body("no_match", 1, "m", candidates=[one], checked=6, **search),
            lambda: tj.build_resolve_body("error", 1, "m", candidates=[], checked=6, **search),
            lambda: tj.build_resolve_body("no_match", 1, "m", match=one, candidates=[], checked=6, **search),
            lambda: tj.build_resolve_body("no_match", 0, "m", candidates=[], checked=6, **search),
        ]
        for number, call in enumerate(refused):
            with self.subTest(number=number), self.assertRaises(ValueError):
                call()
        ok = tj.build_resolve_body("ok", 0, "", match=one, candidates=[one], checked=6, **search)
        self.assertEqual(set(ok), RESOLVE_KEYS)
        self.assertEqual(set(tj.build_pick_body("error", 1, "m")), PICK_KEYS)

    def test_a_number_that_is_not_finite_is_never_written(self):
        from core import tagging_json as tj
        bad = {"tag": 1, "centroid": [float("nan"), 0.0, 0.0], "size": float("inf"),
               "direction": [1.0, 0.0, 0.0]}
        body = tj.build_pick_body("ok", 0, "", project_dir="/p", geometry_file="g.step", faces=[bad])
        with self.assertRaises(ValueError):
            tj.dumps(body)


class PickJsonTests(_Case):
    T1 = ["<P>", "--list", "--json"]
    T2 = ["tag", cases.P_NAME, "--list", "--list-edges", "--json"]

    def test_t1_list_gives_exactly_the_six_faces_and_writes_nothing(self):
        body = self.pick(run(cases.PICK, self.T1), "ok")
        self.assertEqual(body["geometry_file"], "beam_400x20x20.step")
        self.assertEqual(body["project_dir"], str(_state["projects"] / cases.P_NAME))
        self.assert_entities(body["faces"], F6)
        self.assertEqual(sorted(round(f["size"]) for f in body["faces"]),
                         [400, 400, 8000, 8000, 8000, 8000])
        for found in body["faces"]:
            self.assertEqual(set(found), {"tag", "centroid", "size", "direction"})
        self.assertIsNone(body["edges"])
        self.assert_nothing_written()

    def test_t2_fea_door_gives_one_object_with_six_faces_and_twelve_edges(self):
        done = run(cases.FEA, self.T2)
        body = self.pick(done, "ok")     # one banner or Gmsh line on stdout fails here
        self.assert_entities(body["faces"], F6)
        self.assert_entities(body["edges"], E12)
        self.assertEqual(sorted(round(e["size"]) for e in body["edges"]), [20] * 8 + [400] * 4)
        self.assertNotIn(b"$ python", done.stdout)
        self.assertEqual(body["faces"], self.pick(run(cases.PICK, self.T1), "ok")["faces"])
        self.assert_nothing_written()

    def test_t3_unknown_project_at_both_doors(self):
        for door, words in ((cases.PICK, ["<P>/nosuch", "--list", "--json"]),
                            (cases.FEA, ["tag", "nosuch", "--list", "--json"])):
            with self.subTest(door=door):
                body = self.pick(run(door, words), "unknown_project")
                self.assertIn("nosuch", body["error"])
                self.assertIsNone(body["project_dir"])
                self.same_exit_without_json(door, words)
        body = self.pick(run(cases.FEA, ["tag", "--list", "--json"]), "unknown_project")
        self.assertIn("no project was given", body["error"])

    def test_help_with_json_is_usage_error_with_the_help_on_stderr(self):
        done = run(cases.PICK, ["--help", "--json"])
        self.pick(done, "usage_error")
        self.assertIn(b"usage: ", done.stderr)
        self.assertNotIn(b"--json", done.stderr.split(b"\n\n")[0])     # not in the usage line
        done = run(cases.RESOLVE, ["--help", "--json"])
        self.resolve(done, "usage_error")
        self.assertIn(b"usage: ", done.stderr)

    def test_t4_no_step_file_is_error_and_an_unknown_flag_is_usage_error(self):
        body = self.pick(run(cases.PICK, ["<Q>", "--list", "--json"]), "error")
        self.assertIn("No .step or .stp file found", body["error"])
        self.assertIsNone(body["geometry_file"])
        body = self.pick(run(cases.PICK, [*self.T1, "--bogus"]), "usage_error")
        self.assertIn("--bogus", body["error"])
        self.same_exit_without_json(cases.PICK, ["<Q>", "--list", "--json"])
        self.same_exit_without_json(cases.PICK, [*self.T1, "--bogus"])
        self.assert_nothing_written()

    def test_t1_t2_exit_code_is_the_same_without_json(self):
        self.same_exit_without_json(cases.PICK, self.T1)
        self.same_exit_without_json(cases.FEA, self.T2)

    def test_t5_fea_tag_json_without_a_list_flag_is_usage_error(self):
        body = self.pick(run(cases.FEA, ["tag", cases.P_NAME, "--json"]), "usage_error")
        self.assertIn("--list", body["message"])
        self.assertIn("--list-edges", body["message"])
        self.assert_nothing_written()

    def test_t5_the_click_tool_is_never_started(self):
        import cli
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", _state["projects"]), \
                mock.patch.object(cli, "execute_module") as started, \
                contextlib.redirect_stdout(out):
            code = cli.main(["tag", cases.P_NAME, "--json"])
            self.assertEqual(code, 2)
            started.assert_not_called()
            self.assertEqual(json.loads(out.getvalue())["status"], "usage_error")
            # with a list flag the ONE child is tagging.pick with --json, never tagging.interactive
            started.return_value = 0
            cli.main(["tag", cases.P_NAME, "--json", "--list"])
            started.assert_called_once_with(
                "tagging.pick", [cli.project_path(cases.P_NAME), "--list", "--json"])

    def test_t6_writing_forms_are_refused_in_every_spelling(self):
        from core import run_layout
        manifest = run_layout.manifest_file(beam.run_dir_of(_state["projects"] / cases.P_NAME, "r1"))
        self.assertTrue(manifest.is_file())
        listed = self.pick(run(cases.FEA, PickJsonTests.T2), "ok")
        face_tag, edge_tag = listed["faces"][0]["tag"], listed["edges"][0]["tag"]
        spellings = (["--tag", f"A={face_tag}"], [f"--tag=A={face_tag}"],
                     ["--tag-e", f"B={edge_tag}"])
        for spelling in spellings:
            with self.subTest(spelling=spelling):
                before = hashlib.sha256(manifest.read_bytes()).hexdigest()
                done = run(cases.PICK, [*self.T1, *spelling, "--run", "r1"], fresh=True)
                body = self.pick(done, "usage_error")
                self.assertIn("--tag", body["message"])
                self.assertEqual(hashlib.sha256(manifest.read_bytes()).hexdigest(), before)
        self.assert_nothing_written()

    def test_t7_pick_json_without_a_list_flag_is_usage_error(self):
        body = self.pick(run(cases.PICK, ["<P>", "--json"]), "usage_error")
        self.assertIn("--list", body["message"])
        self.assertIn("--list-edges", body["message"])
        self.assert_nothing_written()

    def test_no_abbreviation_of_json_is_accepted(self):
        done = run(cases.PICK, ["<P>", "--list", "--js"])
        self.assertEqual(done.returncode, 2)
        self.assertEqual(done.stdout, b"")
        self.assertIn(b"unrecognized arguments: --js", done.stderr)


class PickNetTests(unittest.TestCase):
    """The safety net of cli.py around the tagging.pick child (the child is faked here)."""

    def relay(self, returncode: int, stdout: bytes):
        import cli
        out, err = io.StringIO(), io.StringIO()
        child = mock.Mock(returncode=returncode, stdout=stdout)
        with mock.patch.object(cli.subprocess, "run", return_value=child) as started, \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.execute_module("tagging.pick", ["/p", "--list", "--json"])
        self.assertEqual(started.call_count, 1)
        return code, out.getvalue(), err.getvalue()

    def good(self) -> bytes:
        from core import tagging_json as tj
        one = {"tag": 1, "centroid": [0.0, 0.0, 0.0], "size": 1.0, "direction": [1.0, 0.0, 0.0]}
        return tj.dumps(tj.build_pick_body("ok", 0, "", project_dir="/p", geometry_file="g.step",
                                           faces=[one])).encode("ascii")

    def test_a_matching_body_is_passed_on_byte_for_byte_without_a_banner(self):
        code, out, err = self.relay(0, self.good())
        self.assertEqual((code, out, err), (0, self.good().decode("ascii"), ""))

    def test_anything_else_is_status_error_with_child_exit_code(self):
        stray = b"\n  $ python -m tagging.pick\n" + self.good()
        for returncode, stdout in ((0, b""), (1, self.good()), (0, stray), (-9, b""),
                                   (0, self.good() + self.good())):
            with self.subTest(returncode=returncode, stdout=stdout[:20]):
                code, out, err = self.relay(returncode, stdout)
                body = json.loads(out)
                self.assertEqual(out, json.dumps(body, indent=2) + "\n")
                self.assertEqual(set(body), PICK_KEYS)
                self.assertEqual((code, body["status"], body["exit_code"]), (1, "error", 1))
                self.assertEqual(body["child_exit_code"], returncode)
                self.assertIsNone(body["faces"])
                self.assertEqual(body["error"], body["message"])
                self.assertEqual(err, stdout.decode("ascii"))


class ProcessHelperTests(unittest.TestCase):
    """core/json_stdout.run_process in a REAL process with a stand-in body builder: whatever the
    process writes to descriptor 1 lands on stderr, and every ending is one status-error body."""

    HEAD = ("import os, sys\n"
            "from core import json_stdout, tagging_json as tj\n"
            "err = lambda m: tj.build_pick_body('error', 1, m)\n"
            "bad = {'tag': 1, 'centroid': [float('nan'), 0.0, 0.0], 'size': 1.0, 'direction': [1.0, 0.0, 0.0]}\n")

    def child(self, make_body: str):
        code = self.HEAD + make_body + "\nsys.exit(json_stdout.run_process(make, err, tj.dumps))\n"
        env = dict(os.environ, FEA_NO_GUI="1", PYTHONDONTWRITEBYTECODE="1")
        done = subprocess.run([sys.executable, "-c", code], cwd=str(cases.ROOT), env=env,
                              stdin=subprocess.DEVNULL, capture_output=True, timeout=120)
        text = done.stdout.decode("utf-8")
        body = json.loads(text)
        self.assertEqual(text, json.dumps(body, indent=2) + "\n")
        self.assertEqual(set(body), PICK_KEYS)
        self.assertEqual(body["exit_code"], done.returncode)
        return body, done.stderr.decode("utf-8")

    def test_python_and_descriptor_level_text_goes_to_stderr(self):
        body, err = self.child(
            "def make():\n"
            "    print('python text')\n"
            "    sys.stdout.flush()\n"
            "    os.write(1, b'descriptor text\\n')\n"
            "    return err('refused')\n")
        self.assertEqual((body["status"], body["exit_code"], body["message"]), ("error", 1, "refused"))
        self.assertIn("python text", err)
        self.assertIn("descriptor text", err)

    def test_an_unforeseen_failure_is_one_error_body_and_a_traceback_on_stderr(self):
        body, err = self.child("def make():\n    return 1 / 0\n")
        self.assertEqual((body["status"], body["exit_code"]), ("error", 1))
        self.assertIn("INTERNAL ERROR", body["message"])
        self.assertIn("ZeroDivisionError", body["message"])
        self.assertIn("Traceback", err)

    def test_a_number_that_is_not_finite_ends_as_status_error(self):
        body, _ = self.child(
            "def make():\n"
            "    return tj.build_pick_body('ok', 0, '', project_dir='/p', geometry_file='g.step', faces=[bad])\n")
        self.assertEqual((body["status"], body["exit_code"]), ("error", 1))
        self.assertIn("not finite", body["message"])
        self.assertIsNone(body["faces"])


class ResolveJsonTests(_Case):
    R1 = [*cases.face(cases.C_R1), "--json"]

    def test_r1_r2_signed_normal_gives_exactly_one_face(self):
        listed = self.pick(run(cases.PICK, PickJsonTests.T1), "ok")["faces"]
        for criteria, centroid, outward in ((cases.C_R1, (400, 10, 10), (1, 0, 0)),
                                            (cases.C_R2, (0, 10, 10), (-1, 0, 0))):
            with self.subTest(criteria=criteria):
                words = [*cases.face(criteria), "--json"]
                body = self.resolve(run(cases.RESOLVE, words), "ok")
                self.assertEqual(body["checked"], 6)
                self.assertEqual(len(body["candidates"]), 1)    # 2 when the normal is unsigned
                self.assertEqual(body["candidates"], [body["match"]])
                match = body["match"]
                self.assertTrue(close3(match["centroid"], centroid), match)
                self.assertTrue(close(match["size"], 400), match)
                self.assertTrue(close3(match["outward_normal"], outward), match)
                at = [f for f in listed if close3(f["centroid"], centroid)]
                self.assertEqual([f["tag"] for f in at], [match["tag"]])
                self.assertEqual(body["dim"], "face")
                self.assertEqual(body["criteria"], json.loads(criteria))
                self.assertEqual(body["geometry_file"], "beam_400x20x20.step")
                self.same_exit_without_json(cases.RESOLVE, words)
        self.assert_nothing_written()

    def test_r3_r4_ambiguous_and_no_match_come_from_the_count(self):
        words = [*cases.face(cases.C_R3), "--json"]
        body = self.resolve(run(cases.RESOLVE, words), "ambiguous")
        self.assertEqual(body["checked"], 6)
        self.assert_entities(body["candidates"], F6[2:])
        self.same_exit_without_json(cases.RESOLVE, words)
        words = [*cases.face(cases.C_R4), "--json"]
        body = self.resolve(run(cases.RESOLVE, words), "no_match")
        self.assertEqual((body["checked"], body["candidates"]), (6, []))
        self.same_exit_without_json(cases.RESOLVE, words)

    def test_r5_edge_search(self):
        words = [*cases.edge(cases.C_R5_ONE), "--json"]
        body = self.resolve(run(cases.RESOLVE, words), "ok")
        self.assertEqual((body["checked"], len(body["candidates"])), (12, 1))
        self.assertTrue(close3(body["match"]["centroid"], (200, 20, 20)), body["match"])
        self.assertTrue(close(body["match"]["size"], 400), body["match"])
        self.assertNotIn("outward_normal", body["match"])
        self.same_exit_without_json(cases.RESOLVE, words)
        words = [*cases.edge(cases.C_R5_FOUR), "--json"]
        body = self.resolve(run(cases.RESOLVE, words), "ambiguous")
        self.assertEqual(body["checked"], 12)
        self.assert_entities(body["candidates"], E12[:4])
        self.same_exit_without_json(cases.RESOLVE, words)

    def test_r6_refusals(self):
        rows = (([*cases.face("not json"), "--json"], "error", "not valid JSON"),
                ([*cases.face('{"normal":[1,0,0]}'), "--json"], "error", "tolerance_deg"),
                (["<P>", "--dim", "solid", "--criteria", cases.C_R1, "--json"], "usage_error", "solid"),
                ([*cases.face(cases.C_R1, "<P>/nosuch"), "--json"], "unknown_project", "nosuch"))
        for words, status, named in rows:
            with self.subTest(status=status, named=named):
                body = self.resolve(run(cases.RESOLVE, words), status)
                self.assertIn(named, body["error"])
                self.same_exit_without_json(cases.RESOLVE, words)
        self.assert_nothing_written()

    def test_r7_writing_form_is_refused_in_every_spelling(self):
        from core import run_layout
        manifest = run_layout.manifest_file(beam.run_dir_of(_state["projects"] / cases.P_NAME, "r1"))
        self.assertTrue(manifest.is_file())
        for spelling in (["--tag", "A"], ["--tag=A"], ["--ta", "A"]):
            with self.subTest(spelling=spelling):
                before = hashlib.sha256(manifest.read_bytes()).hexdigest()
                done = run(cases.RESOLVE, [*self.R1, *spelling, "--run", "r1"], fresh=True)
                body = self.resolve(done, "usage_error")
                self.assertIn("--tag", body["message"])
                self.assertEqual(hashlib.sha256(manifest.read_bytes()).hexdigest(), before)
        self.assert_nothing_written()

    def test_r8_r9_r10_strict_criteria(self):
        wrong_key = '{"direction":[0,1,0],"tolerance_deg":5,"centroid_near":[0,10,10],"radius":1}'
        rows = ((wrong_key, "'direction'"),                          # never the x = 0 face with ok
                ("[1,2]", "JSON object"),
                ('{"normal":[1,0],"tolerance_deg":5}', "3"),
                ('{"size_min":1,"tolerance_deg":5}', "tolerance_deg"),     # a companion alone
                ('{"size_min":"big"}', "size_min"))
        for criteria, named in rows:
            with self.subTest(criteria=criteria):
                body = self.resolve(run(cases.RESOLVE, [*cases.face(criteria), "--json"]), "error")
                self.assertIn(named, body["error"])
                self.assertEqual(body["project_dir"], str(_state["projects"] / cases.P_NAME))
        self.assert_nothing_written()

    def test_no_abbreviation_of_json_is_accepted(self):
        done = run(cases.RESOLVE, [*cases.face(cases.C_R1), "--js"])
        self.assertEqual(done.returncode, 2)
        self.assertEqual(done.stdout, b"")
        self.assertIn(b"unrecognized arguments: --js", done.stderr)


class HumanGoldenTests(unittest.TestCase):
    """The human commands (no --json) give what they gave at 0246a41, byte for byte after the one
    replacement of the projects folder by <PROJ>."""
    maxDiff = None

    @classmethod
    def setUpClass(cls):
        cls.golden = json.loads(cases.GOLDEN_FILE.read_text(encoding="utf-8"))

    def test_golden_is_the_record_of_the_parent_commit(self):
        self.assertEqual(self.golden["commit"], "0246a41261ae74c40d4c8c0f8efbaf833a3636ec")
        self.assertEqual(set(self.golden["cases"]), set(cases.CASES))
        for name, saved in self.golden["cases"].items():
            self.assertEqual(saved["stdout_sha256"], cases.digest(saved["stdout"]), name)
            self.assertEqual(saved["stderr_sha256"], cases.digest(saved["stderr"]), name)
            self.assertEqual((saved["door"], saved["words"]), (cases.CASES[name][0], cases.CASES[name][1]))
            self.assertNotIn("--json", saved["stdout"] + saved["stderr"])

    def test_every_human_case_is_unchanged(self):
        for name, (door, words) in cases.CASES.items():
            if name in cases.ARGPARSE_CASES and not cases.same_python(self.golden):
                continue
            with self.subTest(case=name):
                done = run(door, words)
                saved = self.golden["cases"][name]
                self.assertEqual(done.returncode, saved["code"])
                self.assertEqual(cases.normalised(done.stdout, _state["projects"]), saved["stdout"])
                self.assertEqual(cases.normalised(done.stderr, _state["projects"]), saved["stderr"])
        self.assertEqual(tree(_state["projects"]), _state["before"])


if __name__ == "__main__":
    unittest.main()
