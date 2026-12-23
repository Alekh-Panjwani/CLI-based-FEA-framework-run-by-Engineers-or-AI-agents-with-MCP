"""G-H.20.2.a: ONE depth rule for the criteria of tagging.resolve, read by the door (with and without
--json) and by the MCP runner.

The rule lives in core/tagging_json.py (CRITERIA_MAX_DEPTH, CriteriaTooDeep, check_criteria_depth,
read_criteria_text). Levels: a number, a text, true, false and null count 0; an object or a list
counts 1 + its deepest member, 1 when empty. A valid criteria is one object whose values are numbers
or [x, y, z] lists: 2 levels.

How the cases are built:
  - A criteria TEXT is made by string arithmetic; a criteria VALUE in memory is made by a loop, never
    by a function that calls itself and never by json.loads.
  - A deep value is never handed to an assertion or a message that would print it (repr itself fails
    from about 10,000 levels): the assertions compare short words and lengths.
  - The names of the rule are taken inside the tests (depth_rule), so that on a tree without the
    rule a test FAILS by an assertion and does not end in an error.
  - The door is always a REAL child process of this tree (`python -m tagging.resolve`), on the
    throw-away beam project of tests/_gm12d_cases.py (a box x 0..400, y 0..20, z 0..20 mm).
  - The MCP runner is called under a launch spy (subprocess.Popen is counted). A row that must
    start NO process runs on a stand-in pipeline folder whose tagging.resolve only writes a marker
    file; a row that must start exactly one runs the shipped tagging.resolve of this tree.

Run with:
    python -m unittest tests.test_criteria_depth_gh202a -v
"""

import collections
import json
import logging
import os
import re
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from mcp_server import runner
from tests import _gm12d_cases as cases

ROOT = Path(__file__).resolve().parent.parent

L = "the criteria is nested too deep"       # every depth answer holds these words, whole
LIMIT_NAME = "CRITERIA_MAX_DEPTH"
RULE_NAMES = (LIMIT_NAME, "CriteriaTooDeep", "check_criteria_depth", "read_criteria_text")
TRACE_WORDS = ("Traceback (most recent call last)", "RecursionError")
RESOLVE_KEYS = {"command", "status", "exit_code", "read_only", "project_dir", "geometry_file",
                "units", "dim", "criteria", "match", "candidates", "checked", "message", "error"}
RESOLVE_EXIT = {"ok": 0, "ambiguous": 1, "no_match": 1, "unknown_project": 1, "error": 1,
                "usage_error": 2}
ENVELOPE_KEYS = ("ok", "exit_code", "status", "summary", "data", "paths", "stdout_tail", "next")
COMMAND = "tagging.resolve"
MARKER_ENV = "GH202A_MARKER"
# The stand-in tagging.resolve: it proves that a process ran (the marker) and prints an empty object.
FAKE_CHILD = (
    "import os, sys\n"
    f"with open(os.environ[{MARKER_ENV!r}], 'w', encoding='utf-8') as handle:\n"
    "    handle.write('started')\n"
    "sys.stdout.write('{}\\n')\n")
N_BE2 = 5001        # {} wrapped 5,000 times as {"a": <it>}: row E2 of GM.2.2.a
LADDER = (995, 996, 9997, 9998, 100000)     # both sides of the interpreter's own limits
LADDER_OBJ_ONLY = (4, 10, 900, 1000, 1100, 20000)


# ---- the four families: a text by string arithmetic, the same value in memory by a loop -----------

def obj_text(n: int) -> str:
    """OBJ(n): {} wrapped n - 1 times as {"a": <it>}; n objects, 7n - 5 characters."""
    return '{"a": ' * (n - 1) + "{}" + "}" * (n - 1)


def lst_text(n: int) -> str:
    """LST(n): n lists, one inside the other."""
    return "[" * n + "]" * n


def val_text(n: int) -> str:
    """VAL(n): a VALID key that holds LST(n - 1)."""
    return '{"tolerance_deg": 5, "normal": ' + lst_text(n - 1) + "}"


def unk_text(n: int) -> str:
    """UNK(n): an UNKNOWN key that holds OBJ(n - 1)."""
    return '{"bogus": ' + obj_text(n - 1) + "}"


def obj_value(n: int, kind=dict):
    value = kind()
    for _ in range(n - 1):
        outer = kind()
        outer["a"] = value
        value = outer
    return value


def lst_value(n: int, kind=list):
    value = kind()
    for _ in range(n - 1):
        value = kind([value])
    return value


def val_value(n: int) -> dict:
    return {"tolerance_deg": 5, "normal": lst_value(n - 1)}


def unk_value(n: int) -> dict:
    return {"bogus": obj_value(n - 1)}


FAMILIES = {"OBJ": (obj_text, obj_value), "LST": (lst_text, lst_value),
            "VAL": (val_text, val_value), "UNK": (unk_text, unk_value)}
LADDER_ROWS = ([(family, n) for n in LADDER for family in FAMILIES]
               + [("OBJ", n) for n in LADDER_OBJ_ONLY])

# The small rows above the limit: (name, dim, text, value).
D_ROWS = (
    ("D3 valid key", "face", '{"normal": [[1,0,0]], "tolerance_deg": 5}',
     {"normal": [[1, 0, 0]], "tolerance_deg": 5}),
    ("D3 OBJ(3)", "face", obj_text(3), obj_value(3)),
    ("D3 LST(3)", "face", lst_text(3), lst_value(3)),
    ("D3 UNK(3)", "face", unk_text(3), unk_value(3)),
    ("D3 edge", "edge", '{"direction": [[1,0,0]], "tolerance_deg": 5}',
     {"direction": [[1, 0, 0]], "tolerance_deg": 5}),
    ("D4 mixed", "face", '{"normal": [{"a": [1]}], "tolerance_deg": 5}',
     {"normal": [{"a": [1]}], "tolerance_deg": 5}),
    # the text under size_min is ONE backslash, written in JSON as two, just before the closing quote
    ("D4 backslash", "face", r'{"size_min": "\\", "size_max": [[[1]]]}',
     {"size_min": "\\", "size_max": [[[1]]]}),
)
D_DEPTHS = (3, 3, 3, 3, 3, 4, 4)

# Valid criteria, depth 1 or 2: (name, dim, value, status, exit code, candidates, checked). The beam
# of the fixture is a box x 0..400, y 0..20, z 0..20 mm: 6 faces, 12 edges.
K2 = {"centroid_near": [0, 0, 0], "radius": 1e6}
K_ROWS = (
    ("K1", "face", {"normal": [1, 0, 0], "tolerance_deg": 5, "size_min": 1, "size_max": 1e6,
                    "centroid_near": [0, 0, 0], "radius": 1e6}, "ok", 0, 1, 6),
    ("K2", "face", K2, "ambiguous", 1, 6, 6),
    ("K3", "face", dict(K2, size_min=9000), "no_match", 1, 0, 6),
    ("K4", "edge", {"direction": [1, 0, 0], "tolerance_deg": 5}, "ambiguous", 1, 4, 12),
    ("K5", "edge", {"size_min": 100}, "ambiguous", 1, 4, 12),
)

# At or under the limit and refused for ANOTHER reason: (name, text, value, words of that reason).
W3_ZEROS = 50000
W_ROWS = (
    ("W1 brackets inside a text", r'{"size_min": "[[[[{{{{\"[[[["}', {"size_min": '[[[[{{{{"[[[['},
     "must be a finite number"),
    ("W2 unknown key", '{"bogus": [1,2,3]}', {"bogus": [1, 2, 3]}, "'bogus' is not a criterion"),
    ("W2 object under a number key", '{"size_min": {"a": 1}}', {"size_min": {"a": 1}},
     "must be a finite number"),
    ("W3 long and shallow", '{"tolerance_deg": 5, "normal": [' + ", ".join(["0"] * W3_ZEROS) + "]}",
     {"tolerance_deg": 5, "normal": [0] * W3_ZEROS}, "exactly 3 finite numbers"),
)
# Not an object at all: (text, value).
T_ROWS = (("[1,0,0]", [1, 0, 0]), ("5", 5), ('"x"', "x"), ("null", None))


def own_depth(value) -> int:
    """The levels of objects and lists of a value, by THIS file's own loop (not the pipeline's)."""
    deepest, todo = 0, [(value, 1)]
    while todo:
        item, level = todo.pop()
        if isinstance(item, (dict, list, tuple)):
            deepest = max(deepest, level)
            members = item.values() if isinstance(item, dict) else item
            todo.extend((member, level + 1) for member in members)
    return deepest


def depth_rule(case):
    """core.tagging_json of the tree under test. A tree without the names of the rule FAILS the
    test (an assertion); it does not end in an AttributeError."""
    from core import tagging_json
    for name in RULE_NAMES:
        if not hasattr(tagging_json, name):
            case.fail(f"core.tagging_json has no {name}: this tree has no depth rule")
    return tagging_json


def sentence(case) -> str:
    """The one sentence of a depth answer, taken from the tree under test."""
    return str(depth_rule(case).CriteriaTooDeep())


def verdict(rule, value) -> str:
    """'refused' / 'passed' by check_criteria_depth, or the class name of anything else it raised.
    The value is never printed."""
    try:
        rule.check_criteria_depth(value)
    except rule.CriteriaTooDeep:
        return "refused"
    except Exception as error:      # noqa: BLE001 - a RecursionError here is a failed row, not an error
        return type(error).__name__
    return "passed"


def read_verdict(rule, text: str) -> str:
    """'refused' / 'read' by read_criteria_text, or the class name of anything else it raised."""
    try:
        rule.read_criteria_text(text)
    except rule.CriteriaTooDeep:
        return "refused"
    except Exception as error:      # noqa: BLE001
        return type(error).__name__
    return "read"


class Listed(list):
    """A list subclass: json.dumps writes it as a list, so the rule must count it as one."""


# ---- the fixture and the door ----------------------------------------------------------------------

_state: dict = {}


def setUpModule():
    tmp = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(tmp.cleanup)
    workspace = cases.new_workspace(tmp.name)
    projects = cases.build_fixture(workspace)
    base = Path(tmp.name).resolve()
    fake_root = base / "fake_root"
    (fake_root / "tagging").mkdir(parents=True)
    (fake_root / "tagging" / "__init__.py").write_text("", encoding="utf-8")
    (fake_root / "tagging" / "resolve.py").write_text(FAKE_CHILD, encoding="utf-8")
    env = {key: value for key, value in os.environ.items() if key != "FEA_WORKSPACE"}
    env["FEA_WORKSPACE"] = str(workspace)
    _state.update(base=base, workspace=workspace, projects=projects, project=projects / cases.P_NAME,
                  bodies={}, fake_root=fake_root, env=env, count=0)
    unittest.addModuleCleanup(_state.clear)


def door(dim: str, text: str, as_json: bool, project: str | None = None):
    """`python -m tagging.resolve <project> --dim <dim> --criteria <text> [--json]` as ONE real
    process of this tree; stdout and stderr as bytes on separate pipes."""
    words = [project or str(_state["project"]), "--dim", dim, "--criteria", text]
    return cases.start(_state["workspace"], cases.RESOLVE, [*words, "--json"] if as_json else words)


def tail(text: str, length: int = 160) -> str:
    return repr(text[-length:])


def through(case, params, real: bool = False):
    """runner.run_command("tagging.resolve", params) under a launch spy. Returns (the envelope, how
    often the launch call was made, whether a stand-in child wrote its marker). real=True runs the
    shipped tagging.resolve of this tree, else the stand-in. A raise is a FAILED row (an assertion
    that names only the class), never an error of the test."""
    _state["count"] += 1
    marker = _state["base"] / f"marker_{_state['count']}.txt"
    env = dict(_state["env"], **{MARKER_ENV: str(marker)})
    real_popen = subprocess.Popen
    launches = []

    def spy(*args, **kwargs):
        launches.append(1)
        return real_popen(*args, **kwargs)

    options = {} if real else {"root": _state["fake_root"]}
    result, raised = None, None
    try:
        with mock.patch.object(runner.subprocess, "Popen", spy):
            result = runner.run_command(COMMAND, params, environ=env, **options)
    except Exception as error:      # noqa: BLE001 - whatever leaves run_command is a failed row
        raised = type(error).__name__
    if raised is not None:
        case.fail(f"run_command raised {raised}")
    return result, len(launches), marker.is_file()


def request(dim: str, value, project: str = cases.P_NAME) -> dict:
    return {"project": project, "dim": dim, "criteria": value}


class _Door(unittest.TestCase):
    """What a row of the door is judged by. No assertion here prints a criteria."""

    def body_of(self, done) -> dict:
        """The body: stdout is ONE JSON object with exactly the 14 keys, its exit code is the return
        code and belongs to its status, and stderr holds no traceback. An empty or unreadable stdout
        is a FAILED row (an assertion), never an error of the test."""
        text = done.stdout.decode("utf-8", errors="replace")
        err = done.stderr.decode("utf-8", errors="replace")
        if not text.strip():
            self.fail(f"stdout is empty: no JSON body (return code {done.returncode}; stderr "
                      f"ends {tail(err)})")
        body, problem = None, None
        try:
            body = json.loads(text)
        except (ValueError, RecursionError) as error:
            problem = type(error).__name__
        if problem is not None:
            self.fail(f"stdout is not one JSON object ({problem}; {len(text)} characters)")
        self.assertTrue(isinstance(body, dict), "stdout is JSON but not an object")
        self.assertEqual(set(body), RESOLVE_KEYS)
        self.assertEqual(body["command"], "tagging.resolve")
        self.assertIn(body["status"], RESOLVE_EXIT)
        self.assertIs(type(body["exit_code"]), int)
        self.assertEqual((body["exit_code"], RESOLVE_EXIT[body["status"]]),
                         (done.returncode, done.returncode))
        for word in TRACE_WORDS:
            self.assertTrue(word not in err, f"{word!r} on stderr, which ends {tail(err)}")
        return body

    def assert_exact_text(self, done, body: dict) -> None:
        """The whole stdout is that object and ONE newline. Called only after the body is known to
        hold no deep value."""
        self.assertTrue(done.stdout.decode("utf-8") == json.dumps(body, indent=2) + "\n",
                        "stdout is not the object and one newline")

    def assert_over_json(self, done, dim: str) -> dict:
        """Class OVER at the door with --json. Judged by L first, then by the sentence of this tree."""
        body = self.body_of(done)
        self.assertTrue(body["criteria"] is None, "criteria is not null")
        self.assertEqual((body["status"], body["exit_code"], done.returncode), ("error", 1, 1))
        message = body["message"]
        self.assertTrue(isinstance(message, str) and L in message,
                        f"L is absent from the message, which starts {str(message)[:200]!r}")
        self.assertTrue(message == sentence(self),
                        f"the message is not the sentence; it starts {message[:300]!r}")
        self.assertTrue(body["error"] == message, "error is not equal to message")
        for key in ("match", "candidates", "checked", "geometry_file"):
            self.assertTrue(body[key] is None, f"{key} is not null")
        self.assertEqual((body["project_dir"], body["dim"]), (str(_state["project"]), dim))
        self.assert_exact_text(done, body)
        return body

    def assert_over_human(self, done) -> None:
        """Class OVER at the door without --json. Judged by L first, then by the sentence."""
        err = done.stderr.decode("utf-8", errors="replace")
        self.assertEqual(done.returncode, 1)
        self.assertTrue(done.stdout == b"", f"stdout holds {len(done.stdout)} bytes")
        self.assertTrue("PIPELINE ERROR" in err, f"no PIPELINE ERROR on stderr, which ends {tail(err)}")
        self.assertTrue(L in err, f"L is absent from stderr ({len(err)} characters), which ends {tail(err)}")
        for word in TRACE_WORDS:
            self.assertTrue(word not in err, f"{word!r} on stderr, which ends {tail(err)}")
        self.assertLess(len(err), 1000)         # the criteria is not printed
        # exactly what the __main__ block of resolve.py prints for a PipelineError: the sentence on
        # one line after PIPELINE ERROR
        self.assertTrue(err == f"\nPIPELINE ERROR\n{sentence(self)}\n\n",
                        f"stderr is not PIPELINE ERROR and the sentence: {err[:300]!r}")


class DoorOverTests(_Door):
    """Class OVER (more than 2 levels) at the door: surfaces (a) with --json and (b) without."""

    def test_be2_with_json_is_one_body_with_the_depth_answer(self):
        # Row E2 of GM.2.2.a at the door: only names that exist before this leaf, judged by L.
        for dim in ("face", "edge"):
            with self.subTest(dim=dim):
                self.assert_over_json(door(dim, obj_text(N_BE2), True), dim)

    def test_be2_without_json_stops_with_pipeline_error_and_the_depth_answer(self):
        for dim in ("face", "edge"):
            with self.subTest(dim=dim):
                self.assert_over_human(door(dim, obj_text(N_BE2), False))

    def test_d3_d4_the_first_depths_above_the_limit(self):
        for name, dim, text, _ in D_ROWS:
            with self.subTest(row=name, form="--json"):
                self.assert_over_json(door(dim, text, True), dim)
            with self.subTest(row=name, form="human"):
                self.assert_over_human(door(dim, text, False))

    def test_lad_with_json_the_same_answer_on_both_sides_of_the_interpreters_limits(self):
        for family, n in LADDER_ROWS:
            with self.subTest(row=f"{family}({n})"):
                self.assert_over_json(door("face", FAMILIES[family][0](n), True), "face")

    def test_lad_without_json_the_same_answer_on_both_sides_of_the_interpreters_limits(self):
        for family, n in LADDER_ROWS:
            with self.subTest(row=f"{family}({n})"):
                self.assert_over_human(door("face", FAMILIES[family][0](n), False))

    def test_x1_x2_usage_and_unknown_project_come_before_the_criteria_is_read(self):
        deep = obj_text(N_BE2)
        done = cases.start(_state["workspace"], cases.RESOLVE,
                           [str(_state["project"]), "--dim", "volume", "--criteria", deep, "--json"])
        body = self.body_of(done)
        self.assertEqual((body["status"], body["exit_code"]), ("usage_error", 2))
        self.assertTrue(body["criteria"] is None, "criteria is not null")
        self.assertTrue(L not in body["message"], "the depth answer on a usage error")
        body = self.body_of(door("face", deep, True, project=str(_state["projects"] / "nosuch")))
        self.assertEqual((body["status"], body["exit_code"]), ("unknown_project", 1))
        self.assertTrue(body["criteria"] is None, "criteria is not null")
        self.assertTrue(L not in body["message"], "the depth answer for a project that does not exist")


def direct_body(case, dim: str, value) -> dict:
    """The --json body of the door for a criteria VALUE of at most 2 levels (its text is the one the
    MCP runner writes: json.dumps). Run once per value and kept."""
    text = json.dumps(value, allow_nan=False)
    if (dim, text) not in _state["bodies"]:
        _state["bodies"][dim, text] = case.body_of(door(dim, text, True))
    return _state["bodies"][dim, text]


class DoorKeepTests(_Door):
    """Class KEEP: a valid criteria (1 or 2 levels) is answered as before."""

    def test_k_rows_with_json(self):
        for name, dim, value, status, code, count, checked in K_ROWS:
            with self.subTest(row=name):
                body = direct_body(self, dim, value)
                self.assertEqual((body["status"], body["exit_code"]), (status, code), body["message"][:300])
                self.assertEqual((len(body["candidates"]), body["checked"]), (count, checked))
                self.assertEqual(body["criteria"], value)
                self.assertEqual(body["dim"], dim)
                self.assertNotIn(L, body["message"])
                if status == "ok":
                    self.assertEqual(body["candidates"], [body["match"]])
                    self.assertEqual([round(v) for v in body["match"]["centroid"]], [400, 10, 10])

    def test_k_rows_without_json(self):
        step = "beam_400x20x20.step"
        for name, dim, value, status, code, count, checked in K_ROWS:
            with self.subTest(row=name):
                done = door(dim, json.dumps(value), False)
                out, err = done.stdout.decode("utf-8"), done.stderr.decode("utf-8")
                self.assertEqual(done.returncode, code, err[:300])
                self.assertNotIn(L, out + err)
                self.assertNotIn("Traceback", err)
                if status == "ok":
                    self.assertEqual(err, "")
                    self.assertTrue(out.startswith("\nMatched: tag="), out[:200])
                    self.assertIn("centroid=[400.0, 10.0, 10.0]", out)
                    continue
                self.assertEqual(out, "")
                if status == "ambiguous":
                    start = f"\nPIPELINE ERROR\n{count} {dim}(s) matched criteria {value} - refusing to guess"
                else:
                    start = (f"\nPIPELINE ERROR\nNo {dim} matched criteria {value}.\n"
                             f"{checked} {dim}(s) were checked in {step}")
                self.assertTrue(err.startswith(start), err[:300])


class DoorShallowTests(_Door):
    """Class SHALLOW: 2 levels at most and refused for ANOTHER reason: never the depth answer."""

    def test_w_rows_are_refused_by_check_criteria_not_by_the_depth_rule(self):
        for name, text, value, reason in W_ROWS:
            with self.subTest(row=name):
                done = door("face", text, True)
                body = self.body_of(done)
                message = body["message"]
                self.assertEqual((body["status"], body["exit_code"]), ("error", 1), message[:200])
                self.assertTrue(L not in message, "the depth answer for a criteria of 2 levels")
                self.assertTrue(reason in message, f"{reason!r} is absent from: {message[:200]!r}")
                self.assertTrue(body["criteria"] == value, "the criteria is not echoed as it was read")
                self.assert_exact_text(done, body)

    def test_t1_a_criteria_that_is_not_an_object(self):
        for text, _ in T_ROWS:
            with self.subTest(criteria=text):
                done = door("face", text, True)
                body = self.body_of(done)
                self.assertEqual((body["status"], body["exit_code"]), ("error", 1))
                self.assertIn("must be a JSON object", body["message"])
                self.assertNotIn(L, body["message"])
                self.assertIsNone(body["criteria"])
                self.assert_exact_text(done, body)

    def test_u6_a_text_that_is_not_json_is_answered_as_before(self):
        body = self.body_of(door("face", "not json", True))
        self.assertEqual((body["status"], body["exit_code"]), ("error", 1))
        self.assertTrue(body["message"].startswith("--criteria is not valid JSON: "), body["message"])
        self.assertNotIn(L, body["message"])
        done = door("face", "not json", False)
        self.assertEqual((done.returncode, done.stdout), (1, b""))
        self.assertEqual(done.stderr.decode("utf-8"),
                         "\nPIPELINE ERROR\n--criteria is not valid JSON: Expecting value: line 1 "
                         "column 1 (char 0)\n\n")


class _Runner(_Door):
    """What a row of the MCP runner is judged by. No assertion here prints a criteria."""

    def assert_envelope(self, result) -> str:
        """Exactly the eight keys, writable as JSON, no traceback inside. Returns that JSON text."""
        self.assertEqual(tuple(result), ENVELOPE_KEYS)
        dumped, problem = "", None
        try:
            dumped = json.dumps(result)
        except (TypeError, ValueError, RecursionError) as error:
            problem = type(error).__name__
        self.assertIsNone(problem, "the envelope cannot be written as JSON")
        self.assertTrue("Traceback" not in dumped, "a traceback inside the envelope")
        return dumped

    def assert_refused(self, outcome) -> dict:
        """Refused before any process: status refused, ok false, exit_code null, data and paths {},
        the `next` of a refused request, the launch call never made, no marker written."""
        result, launches, marker = outcome
        self.assert_envelope(result)
        self.assertEqual((result["status"], result["ok"], result["exit_code"]), ("refused", False, None),
                         result["summary"][:300])
        self.assertEqual((launches, marker), (0, False))
        self.assertTrue(result["data"] == {} and result["paths"] == {}, "data or paths is not {}")
        self.assertEqual(result["stdout_tail"], "")
        self.assertEqual(result["next"], runner.run_command("no.such.command", {})["next"])
        return result

    def assert_over_runner(self, params) -> None:
        """Class OVER at the runner. Judged by L first, then by the sentence of this tree."""
        result = self.assert_refused(through(self, params))
        summary = result["summary"]
        self.assertTrue(L in summary, f"L is absent from the summary: {summary[:300]!r}")
        self.assertTrue(sentence(self) in summary,
                        f"the sentence does not stand whole in the summary: {summary[:400]!r}")


class RunnerOverTests(_Runner):
    """Class OVER at the MCP runner, surface (c): refused before any process, nothing raised."""

    def test_be2_is_refused_before_any_process(self):
        # Row E2 of GM.2.2.a as it was written: {} wrapped 5,000 times as {"a": <it>}, built by a
        # loop: refused, exit_code null, the launch never called, nothing raised. Only names that
        # exist before this leaf, judged by L.
        for dim in ("face", "edge"):
            with self.subTest(dim=dim):
                self.assert_over_runner(request(dim, obj_value(N_BE2)))

    def test_d3_d4_the_first_depths_above_the_limit(self):
        for name, dim, _, value in D_ROWS:
            with self.subTest(row=name):
                self.assert_over_runner(request(dim, value))

    def test_lad_the_same_answer_on_both_sides_of_the_interpreters_limits(self):
        for family, n in LADDER_ROWS:
            with self.subTest(row=f"{family}({n})"):
                self.assert_over_runner(request("face", FAMILIES[family][1](n)))

    def test_far_a_million_levels_which_no_argv_word_could_carry(self):
        self.assert_over_runner(request("face", obj_value(1000000)))

    def test_containers_that_are_subclasses_are_refused_too(self):
        rows = (("OBJ(5,001) of OrderedDict", obj_value(N_BE2, collections.OrderedDict)),
                ("a list subclass 3 deep under a valid key",
                 {"normal": lst_value(3, Listed), "tolerance_deg": 5}),
                ("a tuple 2 deep under a valid key", {"normal": ((1, 0, 0),), "tolerance_deg": 5}))
        for name, value in rows:
            with self.subTest(row=name):
                self.assert_over_runner(request("face", value))

    def test_str_x1_x2_are_refused_without_a_process(self):
        deep = obj_value(N_BE2)
        # STR: the TEXT of the object, passed as a str: refused for its type (a text has no levels)
        result = self.assert_refused(through(self, request("face", obj_text(N_BE2))))
        self.assertIn("must be a JSON object", result["summary"])
        # X1: a dim outside the choices, in either order of the two parameters
        self.assert_refused(through(self, request("volume", deep)))
        self.assert_refused(through(self, {"criteria": deep, "dim": "volume", "project": cases.P_NAME}))
        # X2: a project that does not exist
        self.assert_refused(through(self, request("face", deep, project="nosuch")))


class RunnerKeepAndShallowTests(_Runner):
    """Classes KEEP and SHALLOW at the runner: 2 levels at most is never the depth answer."""

    def test_k_rows_start_exactly_one_process_and_pass_its_body_on(self):
        for name, dim, value, status, code, _, _ in K_ROWS:
            with self.subTest(row=name):
                result, launches, _ = through(self, request(dim, value), real=True)
                self.assert_envelope(result)
                word = "ok" if status == "ok" else "error"
                self.assertEqual((result["status"], result["ok"], result["exit_code"]),
                                 (word, status == "ok", code), result["summary"][:300])
                self.assertEqual(launches, 1)
                self.assertEqual(result["data"], direct_body(self, dim, value))
                self.assertEqual(result["data"]["status"], status)
                self.assertNotIn(L, result["summary"])

    def test_w_rows_are_passed_on_and_refused_by_the_command_itself(self):
        for name, _, value, reason in W_ROWS:
            with self.subTest(row=name):
                result, launches, _ = through(self, request("face", value), real=True)
                dumped = self.assert_envelope(result)
                self.assertEqual((result["status"], result["ok"], result["exit_code"]), ("error", False, 1),
                                 result["summary"][:300])
                self.assertEqual(launches, 1)
                self.assertTrue(L not in dumped, "the depth answer for a criteria of 2 levels")
                self.assertTrue(reason in result["summary"],
                                f"{reason!r} is absent from: {result['summary'][:300]!r}")

    def test_t1_a_value_that_is_not_an_object_is_refused_for_its_type(self):
        for text, value in T_ROWS:
            with self.subTest(criteria=text):
                result = self.assert_refused(through(self, request("face", value)))
                self.assertIn("must be a JSON object", result["summary"])
                self.assertNotIn(L, result["summary"])


class OneRuleTests(_Runner):
    """U3: ONE rule, read by both sides: moving the one constant moves the door and the runner."""

    def json_body(self, dim: str, text: str) -> dict:
        """resolve.json_body in THIS process, so that it sees the patched constant. The logging
        set-up of the process is put back afterwards."""
        from tagging import resolve
        root = logging.getLogger()
        level, handlers = root.level, list(root.handlers)
        try:
            return resolve.json_body([str(_state["project"]), "--dim", dim, "--criteria", text, "--json"])
        finally:
            root.handlers[:] = handlers
            root.setLevel(level)

    def test_u3_with_the_limit_at_3_both_sides_let_three_levels_past(self):
        rule = depth_rule(self)
        three = [row for row, depth in zip(D_ROWS, D_DEPTHS) if depth == 3]
        four = [row for row, depth in zip(D_ROWS, D_DEPTHS) if depth == 4]
        self.assertEqual((len(three), len(four)), (5, 2))
        with mock.patch.object(rule, LIMIT_NAME, 3):
            for name, dim, text, value in three:
                with self.subTest(row=name, side="door"):
                    body = self.json_body(dim, text)
                    self.assertEqual((body["status"], body["exit_code"]), ("error", 1))
                    self.assertNotIn(L, body["message"])        # refused, but not for its depth
                with self.subTest(row=name, side="runner"):
                    result, launches, marker = through(self, request(dim, value))
                    dumped = self.assert_envelope(result)
                    self.assertTrue(L not in dumped, "the depth answer for 3 levels under a limit of 3")
                    if isinstance(value, dict):
                        # past the rule: the launch is made, once
                        self.assertEqual((launches, marker), (1, True))
                        self.assertNotEqual(result["status"], "refused")
                    else:
                        # LST(3) is a list: refused for its type, on both sides
                        self.assertEqual((result["status"], launches, marker), ("refused", 0, False))
                        self.assertIn("must be a JSON object", result["summary"])
            still = str(rule.CriteriaTooDeep())
            self.assertRegex(still, r"\b3\b")
            for name, dim, text, value in four:
                with self.subTest(row=name, side="door, 4 levels"):
                    body = self.json_body(dim, text)
                    self.assertTrue(body["criteria"] is None, "criteria is not null")
                    self.assertEqual(body["message"], still)
                with self.subTest(row=name, side="runner, 4 levels"):
                    result = self.assert_refused(through(self, request(dim, value)))
                    self.assertIn(still, result["summary"])

    def test_u3_with_the_limit_at_1_both_sides_refuse_a_valid_criteria_of_2_levels(self):
        rule = depth_rule(self)
        _, dim, value, *_ = K_ROWS[0]
        _, dim5, value5, *_ = K_ROWS[4]
        self.assertEqual((own_depth(value), own_depth(value5)), (2, 1))
        with mock.patch.object(rule, LIMIT_NAME, 1):
            expected = str(rule.CriteriaTooDeep())
            self.assertRegex(expected, r"\b1\b")
            body = self.json_body(dim, json.dumps(value))
            self.assertEqual((body["status"], body["exit_code"], body["criteria"]), ("error", 1, None))
            self.assertEqual(body["message"], expected)
            result = self.assert_refused(through(self, request(dim, value)))
            self.assertIn(expected, result["summary"])
            # K5 has ONE level: still past the rule (the launch is made, once)
            result, launches, marker = through(self, request(dim5, value5))
            self.assertEqual((launches, marker), (1, True))
            self.assertNotIn(L, result["summary"])


class RunnerFaultClassTests(unittest.TestCase):
    """U4 and U5: which exception leaves runner._plain_text, and for which parameter."""

    def test_u4_the_depth_fault_leaves_plain_text_as_the_rules_own_value_error(self):
        # WHY this is pinned. Criterion Q3 of GM.2.2.a needs its row E2 (this file's BE2) to depend
        # on the ONE net of run_command: with that net narrowed to Refusal and CoverageError (its
        # mutant R2a) the fault must LEAVE the call. That holds only while the fault is the rule's
        # own CriteriaTooDeep, a ValueError that is caught nowhere in the runner but by that net.
        # A later tidy-up that turns it into a Refusal inside _plain_text (`_refuse(str(error))`)
        # would keep the row green under R2a: such a change must turn THIS test red.
        rule = depth_rule(self)
        from mcp_server import coverage, names_guard
        spec = {"type": "json_object", "required": True}
        rows = (("BE2", obj_value(N_BE2)), ("LST(3)", lst_value(3)), ("D3 valid key", D_ROWS[0][3]))
        for name, value in rows:
            raised = None
            try:
                runner._plain_text("criteria", spec, value)
            except Exception as error:      # noqa: BLE001 - the class is what is judged
                raised = error
            with self.subTest(row=name):
                self.assertTrue(raised is not None, "nothing was raised")
                self.assertIs(type(raised), rule.CriteriaTooDeep)
                self.assertEqual(str(raised), sentence(self))
        self.assertTrue(issubclass(rule.CriteriaTooDeep, ValueError))
        self.assertFalse(issubclass(rule.CriteriaTooDeep, names_guard.Refusal))
        self.assertFalse(issubclass(rule.CriteriaTooDeep, coverage.CoverageError))
        self.assertFalse(issubclass(names_guard.Refusal, ValueError))
        # at the limit the text is written as before
        self.assertEqual(runner._plain_text("criteria", spec, {"size_min": 1}), '{"size_min": 1}')

    def test_u5_criteria_of_tagging_resolve_is_the_only_json_object_parameter(self):
        from mcp_server import coverage
        found = [(command, name) for command, entry in coverage.load().items()
                 for name, spec in entry["parameters"].items() if spec["type"] == "json_object"]
        self.assertEqual(found, [(COMMAND, "criteria")],
                         "runner._plain_text applies the depth rule of a CRITERIA to every json_object "
                         "parameter: a second parameter of that type needs its own rule")


class FamilyTests(unittest.TestCase):
    """The cases are what they say: text and value of a family agree, and the depths are the rows'."""

    def test_texts_and_values_of_the_families_agree(self):
        for family, (text_of, value_of) in FAMILIES.items():
            for n in (2, 3, 4, 10):
                with self.subTest(family=family, n=n):
                    self.assertEqual(json.loads(text_of(n)), value_of(n))
                    self.assertEqual(own_depth(value_of(n)), n)
        self.assertEqual(len(obj_text(N_BE2)), 35002)
        self.assertEqual(len(obj_text(N_BE2)), 7 * N_BE2 - 5)
        self.assertEqual(own_depth(obj_value(N_BE2)), N_BE2)
        self.assertEqual(len(LADDER_ROWS), 26)

    def test_the_small_rows_have_the_depth_the_plan_names(self):
        for (name, _, text, value), depth in zip(D_ROWS, D_DEPTHS, strict=True):
            with self.subTest(row=name):
                self.assertEqual(json.loads(text), value)
                self.assertEqual(own_depth(value), depth)
        self.assertEqual(D_ROWS[-1][3]["size_min"], "\\")
        self.assertEqual(len(D_ROWS[-1][3]["size_min"]), 1)
        for name, _, value, *_ in K_ROWS:
            self.assertEqual(own_depth(value), 1 if name == "K5" else 2, name)
        for name, text, value, _ in W_ROWS:
            self.assertTrue(json.loads(text) == value, name)
            self.assertEqual(own_depth(value), 1 if name.startswith("W1") else 2, name)
        self.assertEqual([own_depth(value) for _, value in T_ROWS], [1, 0, 0, 0])


class RuleTests(unittest.TestCase):
    """U1: check_criteria_depth in process."""

    def test_u1_refused_exactly_when_the_depth_is_above_the_limit(self):
        rule = depth_rule(self)
        limit = getattr(rule, LIMIT_NAME)
        rows = [(name, value) for name, _, _, value in D_ROWS]
        rows += [(name, value) for name, _, value, *_ in K_ROWS]
        rows += [(name, value) for name, _, value, _ in W_ROWS]
        rows += [(f"T1 {text}", value) for text, value in T_ROWS]
        rows += [(f"{family}({n})", FAMILIES[family][1](n)) for family, n in LADDER_ROWS]
        rows += [(f"{family}({n})", FAMILIES[family][1](n)) for family in FAMILIES for n in (1, 2, 3)]
        rows += [("BE2", obj_value(N_BE2)), ("empty object", {}), ("empty list", []),
                 ("a number in a list", {"size_min": [1]}),
                 ("a list as the first component", {"normal": [[0, 0, 1], 0, 0]})]
        self.assertGreater(len(rows), 50)
        for name, value in rows:
            with self.subTest(row=name):
                expected = "refused" if own_depth(value) > limit else "passed"
                self.assertEqual(verdict(rule, value), expected)

    def test_u1_a_tuple_and_the_subclasses_of_dict_and_list_are_containers(self):
        rule = depth_rule(self)
        ordered = collections.OrderedDict
        rows = (
            ("tuple, 2 levels", ((1, 2, 3),), "passed"),
            ("tuple, 3 levels", (((),),), "refused"),
            ("tuple under a key, 3 levels", {"normal": ((1, 0, 0),)}, "refused"),
            ("OrderedDict, 1 level", ordered(size_min=1), "passed"),
            ("OrderedDict, 2 levels", ordered(normal=[1, 0, 0], tolerance_deg=5), "passed"),
            ("OBJ(3) of OrderedDict", obj_value(3, ordered), "refused"),
            ("OBJ(5,001) of OrderedDict", obj_value(N_BE2, ordered), "refused"),
            ("list subclass, 2 levels", {"normal": Listed([1, 0, 0])}, "passed"),
            ("LST(3) of a list subclass", lst_value(3, Listed), "refused"),
            ("list subclass 3 deep under a valid key", {"normal": lst_value(3, Listed), "tolerance_deg": 5},
             "refused"),
        )
        for name, value, expected in rows:
            with self.subTest(row=name):
                self.assertEqual(verdict(rule, value), expected)

    def test_u1_100000_levels_are_refused_fast_and_a_wide_value_passes(self):
        rule = depth_rule(self)
        for name, value in (("OBJ(100,000)", obj_value(100000)), ("LST(100,000)", lst_value(100000))):
            with self.subTest(row=name):
                start = time.perf_counter()
                answer = verdict(rule, value)
                seconds = time.perf_counter() - start
                self.assertEqual(answer, "refused")     # "RecursionError" here = the walk called itself
                self.assertLess(seconds, 1.0)
        wide = {f"k{number}": [0.0, 0.0, 1.0] for number in range(100000)}
        self.assertEqual(verdict(rule, wide), "passed")

    def test_u1_a_value_that_holds_itself_is_refused(self):
        rule = depth_rule(self)
        ring = {}
        ring["a"] = ring
        self.assertEqual(verdict(rule, ring), "refused")
        ring.clear()

    def test_the_sentence_is_one_fixed_line_with_the_limit_from_the_constant(self):
        rule = depth_rule(self)
        limit = getattr(rule, LIMIT_NAME)
        text = sentence(self)
        self.assertIn(L, text)
        self.assertEqual(len(L), 31)
        self.assertEqual(text.count(L), 1)
        self.assertLessEqual(len(text), 200)
        self.assertEqual(text, " ".join(text.split()))      # one line, single blanks: the runner keeps it whole
        self.assertRegex(text, rf"\b{limit}\b")
        self.assertIn("ONE JSON object", text)
        self.assertIn("[x, y, z]", text)
        for word in (*TRACE_WORDS, "Traceback", "CriteriaTooDeep", "ValueError"):
            self.assertNotIn(word, text)
        # the number is read from the constant when the answer is made
        with mock.patch.object(rule, LIMIT_NAME, limit + 5):
            moved = str(rule.CriteriaTooDeep())
        self.assertRegex(moved, rf"\b{limit + 5}\b")
        self.assertNotRegex(moved, rf"\b{limit}\b")
        self.assertEqual(re.sub(r"\d+", "N", moved), re.sub(r"\d+", "N", text))
        self.assertEqual(sentence(self), text)
        # the same sentence for every value: it holds no part of what was refused
        for value in (obj_value(3), lst_value(7), {"normal": [["SECRET"]]}):
            try:
                rule.check_criteria_depth(value)
            except rule.CriteriaTooDeep as error:
                self.assertEqual(str(error), text)
            else:
                self.fail("a value above the limit passed")

    def test_the_fault_is_a_value_error(self):
        rule = depth_rule(self)
        self.assertTrue(issubclass(rule.CriteriaTooDeep, ValueError))
        self.assertFalse(issubclass(rule.CriteriaTooDeep, json.JSONDecodeError))


class SourceTieTests(unittest.TestCase):
    """U2: the limit is the deepest shape check_criteria accepts, for a face and for an edge."""

    def fullest(self, resolve, dim: int) -> dict:
        """Every key of the dim: a list of 3 numbers under a vector key, a number under the others."""
        return {key: ([1.0, 0.0, 0.0] if key in resolve._VECTOR_KEYS else 1.0)
                for key in resolve.criteria_keys(dim)}

    def test_u2_the_fullest_valid_criteria_is_exactly_at_the_limit(self):
        rule = depth_rule(self)
        from tagging import fingerprint, resolve
        from core.logging_setup import PipelineError
        for dim in (fingerprint.DIM_FACE, fingerprint.DIM_EDGE):
            full = self.fullest(resolve, dim)
            self.assertEqual(len(full), 6)
            vectors = [key for key in full if key in resolve._VECTOR_KEYS]
            numbers = [key for key in full if key not in resolve._VECTOR_KEYS]
            self.assertEqual((len(vectors), len(numbers)), (2, 4))
            with self.subTest(dim=dim):
                resolve.check_criteria(dim, full)                      # valid: nothing raised
                self.assertEqual(verdict(rule, full), "passed")
                self.assertEqual(own_depth(full), getattr(rule, LIMIT_NAME))
            for key in vectors:
                with self.subTest(dim=dim, wrapped_vector=key):
                    self.assertEqual(verdict(rule, dict(full, **{key: [full[key]]})), "refused")
            for key in numbers:
                # a number in a list stays at 2 levels: not the depth rule's, check_criteria refuses it
                with self.subTest(dim=dim, wrapped_number=key):
                    wrapped = dict(full, **{key: [full[key]]})
                    self.assertEqual(verdict(rule, wrapped), "passed")
                    with self.assertRaises(PipelineError):
                        resolve.check_criteria(dim, wrapped)


class ReadTextTests(unittest.TestCase):
    """U6: read_criteria_text in process."""

    def test_u6_a_text_that_is_not_json_still_raises_the_decode_error(self):
        rule = depth_rule(self)
        for text in ("not json", "{", '{"a": }', ""):
            with self.subTest(text=text), self.assertRaises(json.JSONDecodeError):
                rule.read_criteria_text(text)

    def test_u6_a_readable_text_gives_its_value_and_is_refused_above_the_limit(self):
        rule = depth_rule(self)
        for name, _, value, *_ in K_ROWS:
            self.assertEqual(rule.read_criteria_text(json.dumps(value)), value, name)
        for text, value in T_ROWS:
            self.assertEqual(rule.read_criteria_text(text), value, text)
        for name, _, text, _ in D_ROWS:
            self.assertEqual(read_verdict(rule, text), "refused", name)
        self.assertEqual(read_verdict(rule, obj_text(N_BE2)), "refused")

    def test_u6_a_text_that_cannot_be_read_for_its_nesting_is_refused_never_a_recursion_error(self):
        rule = depth_rule(self)
        rows = (("LST(9,998)", lst_text(9998)), ("OBJ(100,000)", obj_text(100000)),
                ("VAL(100,000)", val_text(100000)), ("UNK(100,000)", unk_text(100000)),
                ("100,000 '[' never closed", "[" * 100000))
        for name, text in rows:
            with self.subTest(row=name):
                self.assertEqual(read_verdict(rule, text), "refused")
        try:
            rule.read_criteria_text("[" * 100000)
        except rule.CriteriaTooDeep as error:
            self.assertEqual(str(error), sentence(self))
            self.assertIsNone(error.__cause__)
            self.assertTrue(error.__suppress_context__)     # no RecursionError in a printed chain


class SchemaTests(unittest.TestCase):
    """U7: the schema object is build_resolve_body: the test reads exactly its __doc__."""

    def test_u7_the_docstring_states_the_limit_the_counting_and_criteria_null(self):
        rule = depth_rule(self)
        doc = rule.build_resolve_body.__doc__
        stated = re.findall(r"at most (\d+) levels of objects and lists", doc)
        self.assertEqual(stated, [str(getattr(rule, LIMIT_NAME))])
        self.assertNotIn(LIMIT_NAME, doc)                   # the number stands there, not its name
        self.assertIn(f'"{L}"', doc)
        for words in ("count 0", "1 + its deepest member", "1 when empty",
                      "keys and the characters inside a text", "never count"):
            self.assertIn(words, " ".join(doc.split()), words)
        flat = " ".join(doc.split())
        self.assertIn("`criteria` is null in that body", flat)
        self.assertRegex(doc, r"(?m)^\s+criteria\s.*\n(?:.*\n){1,3}.*null when it is nested too deep")
        self.assertIn("NOT established for such a text: its depth was not counted, and it may not be "
                      "valid JSON at all", flat)
        self.assertIn("Without --json the same criteria stops with PIPELINE ERROR", flat)
        self.assertRegex(doc, r"(?m)^\s+error\s+\(1\)\s.*is nested too deep")


class OneBindingTests(unittest.TestCase):
    """U3, source side: the limit is bound at exactly ONE line of the pipeline."""

    def test_u3_the_limit_is_bound_at_exactly_one_line(self):
        binding = re.compile(rf"\b{LIMIT_NAME}\b\s*(?::[^=\n]*)?=(?!=)")
        found = []
        files = 0
        for folder, names, file_names in os.walk(ROOT):
            names[:] = sorted(name for name in names if not name.startswith(".") and name != "__pycache__")
            for file_name in sorted(file_names):
                if not file_name.endswith(".py"):
                    continue
                files += 1
                path = Path(folder) / file_name
                text = path.read_text(encoding="utf-8", errors="replace")
                for number, line in enumerate(text.splitlines(), 1):
                    if binding.search(line):
                        found.append((path.relative_to(ROOT).as_posix(), number, line.strip()))
        self.assertGreater(files, 200)      # the whole pipeline was read, not an empty folder
        self.assertEqual(len(found), 1, found)
        self.assertEqual(found[0][0], "core/tagging_json.py")
        self.assertRegex(found[0][2], rf"^{LIMIT_NAME} = \d+$")
        rule = depth_rule(self)
        self.assertEqual(found[0][2], f"{LIMIT_NAME} = {getattr(rule, LIMIT_NAME)}")

    def test_u3_the_door_reads_the_criteria_through_the_one_reader_and_holds_no_rule_of_its_own(self):
        source = (ROOT / "tagging" / "resolve.py").read_text(encoding="utf-8")
        # main() and json_body(): the two places a criteria text is read
        self.assertEqual(source.count("tagging_json.read_criteria_text(args.criteria)"), 2)
        self.assertNotIn("json.loads", source)
        self.assertNotIn(LIMIT_NAME, source)
        self.assertNotIn("check_criteria_depth", source)

    def test_u3_the_runner_calls_the_one_rule_and_holds_no_rule_of_its_own(self):
        source = (ROOT / "mcp_server" / "runner.py").read_text(encoding="utf-8")
        self.assertEqual(source.count("tagging_json.check_criteria_depth(value)"), 1)
        self.assertNotIn(LIMIT_NAME, source)
        # the call stands in the json_object branch, ABOVE the test of the type
        branch = source.index('if kind == "json_object":')
        call = source.index("tagging_json.check_criteria_depth(value)")
        self.assertLess(branch, call)
        self.assertLess(call, source.index("if type(value) is not dict:"))
        # the pipeline module is imported inside the function, and the fault is caught nowhere here
        self.assertNotRegex(source, r"(?m)^(?:from|import) core\b")
        self.assertNotRegex(source, r"except[^\n]*CriteriaTooDeep")


if __name__ == "__main__":
    unittest.main()
