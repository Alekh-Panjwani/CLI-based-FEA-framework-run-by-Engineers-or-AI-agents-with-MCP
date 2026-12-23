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

Run with:
    python -m unittest tests.test_criteria_depth_gh202a -v
"""

import collections
import json
import os
import re
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent

L = "the criteria is nested too deep"       # every depth answer holds these words, whole
LIMIT_NAME = "CRITERIA_MAX_DEPTH"
RULE_NAMES = (LIMIT_NAME, "CriteriaTooDeep", "check_criteria_depth", "read_criteria_text")
TRACE_WORDS = ("Traceback (most recent call last)", "RecursionError")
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


if __name__ == "__main__":
    unittest.main()
