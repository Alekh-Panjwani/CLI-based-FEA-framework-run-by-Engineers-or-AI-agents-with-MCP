"""G5.2.2.g: what a buckling run tells the analyst. NO mesher and NO CalculiX is started.

The ONE builder postprocessing.run_summary.buckling_block takes the content of
results/buckling_factors.json and gives the object `buckling` of `fea run --json` and of
`fea summary --json`; run_summary.txt and the screen of `fea run` show it as text
(buckling_block_lines). The rules are PLAN.md F1 to F6 with PLAN_AMENDMENT_A A1 to A4:
  F1 first positive factor = the smallest factor > 0 (never file order); on equal values the lower number.
  F2 (as A2) the note at_or_below_one when that factor is <= 1.0 (1.0 set, 1.0000001 not set).
  F3 the note equal_first when the two smallest positive factors f1 <= f2 have (f2 - f1) <= 0.01 x f1
     (PROVISIONAL 0.01: run_summary.EQUAL_FIRST_REL).
  F4 applied value per load as the solver-input builder reads it (force: resultant in N; pressure: the
     magnitude as written, sign kept, in MPa); a type that is neither, or a value or product that is not
     finite, is refused (BucklingTableError, one line; in a run a PipelineError: exit 1, marker kept).
  F5 (a) a first positive factor exists: exit 0, ok, phrase unchanged; (b) none: exit 2, untrusted, the
     one reason NO_POSITIVE_TEXT, the files and the table kept, the marker gone.
  A1 the analysis line "Linear buckling, M factors asked".
  A4 `fea summary --json` on a stored table the builder refuses: status error, exit 1, the builder's line.

Rows:
  Units       U1 to U4 of PLAN_CASES.md (factors in file order, asked count, LOADS: rows, critical loads,
              first positive factor, note flags S and -), the F1 tie and file-order rows, the F2 and F3
              edges, the F4 readings and refusals, the A4 refusals of a stored file, the note texts, the
              body function (core.run_json.build_body) and its docstring.
  UnitDoors   U1 to U4 through the doors: run._outcome_body, run_summary.build_text and cli.summary_json on
              a hand-made run folder (no solve).
  Runs        R1 to R5 with the stand-in solver of tests/test_buckling_run_g522f.py (its _Buckling, the
              harness of tests/test_modal_run_g512e.py: the REAL run.run with a shell script that copies
              the hand-made fixtures tests/fixtures/{tet,hex}_buckle.{dat,frd}, or a variant of one):
              run --json body == summary --json block == the summary text (P3), the screen, A1, F5 (a)
              and (b); the F4 refusal inside a run (exit 1, marker kept, one Reason line); A4; the key
              null while the marker stands; static and modal bodies carry no key `buckling`.
Expected values are typed from PLAN_CASES.md "Derivation" (factor x applied value), never taken from the
code under test; products within 5e-7 relative (PLAN_CASES.md tolerance), printed numbers within half a
unit of their last printed digit.

Run with:
    FEA_NO_GUI=1 python -m unittest tests.test_buckling_block_g522g -v
"""

import contextlib
import io
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cli
import run as run_module
from core import run_json, run_layout
from core.logging_setup import PipelineError
from postprocessing import run_summary

from tests import test_buckling_run_g522f as g522f
from tests import test_modal_run_g512e as g512e

REL = 5e-7
ALWAYS = ["upper_bound", "lowest_not_proven", "loads_scaled_together"]
TABLE_IN_RUN = "results/buckling_factors.json"
FORCE_Z = {"target": "LOAD_FACE", "type": "force", "vector": [0, 0, -1000]}
PRESSURE_2 = {"target": "LOAD_FACE", "type": "pressure", "magnitude": 2}
FORCE_Y500 = '[{"target": "LOAD_FACE", "type": "force", "vector": [0, -500, 0]}]'
R2_LOADS = ('[{"target": "LOAD_FACE", "type": "force", "vector": [0, 300, -400]}, '
            '{"target": "LOAD_FACE", "type": "pressure", "magnitude": 2.5}]')
PRESSURE_4 = '[{"target": "LOAD_FACE", "type": "pressure", "magnitude": 4}]'
HUGE_FORCE = '[{"target": "LOAD_FACE", "type": "force", "vector": [1e308, 1e308, 0]}]'
LEAF_ID = re.compile(r"\bG\d+\.\d")


def table(factors, asked, loads, numbers=None) -> dict:
    """A results/buckling_factors.json content: factors in FILE order, numbered 1.. unless given."""
    numbers = numbers or list(range(1, len(factors) + 1))
    return {"factors_asked": asked, "factors_found": len(factors),
            "factors": [{"number": n, "factor": f} for n, f in zip(numbers, factors)],
            "applied_loads": loads}


def ids(block) -> list:
    return [note["id"] for note in block["notes"]]


def note(block, note_id) -> str:
    return next(n["text"] for n in block["notes"] if n["id"] == note_id)


def result_block(text: str) -> list:
    """The lines of the RESULT block of a run_summary.txt."""
    return text.split("RESULT\n" + "-" * 70 + "\n", 1)[1].split("\n\nEQUILIBRIUM", 1)[0].splitlines()


class _Checks:
    def assert_block(self, block, asked, applied, rows, first, note_ids):
        """applied: [(type, value, unit)] exact; rows: [(number, factor, [critical...])], the factor exact,
        a critical load within REL; first: (number, factor, [critical]) or None; note_ids in order."""
        self.assertEqual(sorted(block), ["applied_loads", "factors", "factors_asked", "factors_found",
                                         "first_positive", "notes", "table_path"])
        self.assertEqual((block["factors_asked"], block["factors_found"]), (asked, len(rows)))
        self.assertEqual(block["table_path"], TABLE_IN_RUN)
        self.assertEqual([(a["type"], a["value"], a["unit"]) for a in block["applied_loads"]], applied)
        self.assertEqual(len(block["factors"]), len(rows))
        for got, (number, factor, critical) in zip(block["factors"], rows):
            self.assertEqual(sorted(got), ["critical_loads", "factor", "number"])
            self.assertEqual((got["number"], got["factor"]), (number, factor))
            self.assert_products(got["critical_loads"], critical)
        if first is None:
            self.assertIsNone(block["first_positive"])
        else:
            got = block["first_positive"]
            self.assertEqual(sorted(got), ["critical_loads", "factor", "number"])
            self.assertEqual((got["number"], got["factor"]), first[:2])
            self.assert_products(got["critical_loads"], first[2])
        self.assertEqual(ids(block), note_ids)

    def assert_products(self, got, want):
        self.assertEqual(len(got), len(want))
        for g, w in zip(got, want):
            self.assertIs(type(g), float)
            self.assertLessEqual(abs(g - w), REL * abs(w), (got, want))

    def assert_printed(self, token: str, value: float):
        """A printed number lies within half a unit of its last printed digit (PLAN_CASES tolerance)."""
        self.assertNotIn("e", token.lower(), token)
        decimals = len(token.split(".")[1]) if "." in token else 0
        self.assertLessEqual(abs(float(token) - value), 0.5 * 10 ** -decimals * (1 + 1e-9), (token, value))

    def assert_text_shows(self, lines: list, block: dict):
        """The text block (buckling_block_lines as written into a summary) shows the block's numbers."""
        loads = block["applied_loads"]
        self.assertEqual(lines[0], f"Buckling factors: {block['factors_found']} found of "
                                   f"{block['factors_asked']} asked ({TABLE_IN_RUN})")
        for index, load in enumerate(loads, start=1):
            head, value, unit = lines[index].rsplit(" ", 2)
            self.assertEqual(head, f"Applied load {index}: {load['target']}, {load['type']},")
            self.assertEqual(unit, load["unit"])
            self.assert_printed(value, load["value"])
        table_at = 1 + len(loads)
        self.assertEqual(lines[table_at].split()[:2], ["No.", "Factor"])
        for line, row in zip(lines[table_at + 1:], block["factors"]):
            tokens = line.split()
            self.assertEqual(int(tokens[0]), row["number"])
            self.assert_printed(tokens[1], row["factor"])
            for token, value in zip(tokens[2:], row["critical_loads"]):
                self.assert_printed(token, value)
            self.assertEqual(len(tokens), 2 + len(loads))
        after = table_at + 1 + len(block["factors"])
        first = block["first_positive"]
        if first is None:
            self.assertEqual(lines[after], "First positive factor: none")
        else:
            self.assertTrue(lines[after].startswith(f"First positive factor: no. {first['number']}, "), lines[after])
        self.assertEqual(lines[after + 1:], [f"Note        : {n['text']}" for n in block["notes"]])


# --------------------------------------------------------------------------- units
class Units(_Checks, unittest.TestCase):
    def test_u1_to_u4(self):
        """PLAN_CASES.md U1 to U4: rows in file order, critical loads, first positive factor, the flags."""
        block = run_summary.buckling_block(table([0.86, 4.3], 2, [FORCE_Z]))
        self.assert_block(block, 2, [("force", 1000.0, "N")], [(1, 0.86, [860.0]), (2, 4.3, [4300.0])],
                          (1, 0.86, [860.0]), ALWAYS + ["at_or_below_one"])
        block = run_summary.buckling_block(table([-3, 2], 2, [FORCE_Z]))
        self.assert_block(block, 2, [("force", 1000.0, "N")], [(1, -3.0, [-3000.0]), (2, 2.0, [2000.0])],
                          (2, 2.0, [2000.0]), ALWAYS + ["reversed_load"])
        self.assertIn("no. 1 (-3)", note(block, "reversed_load"))
        block = run_summary.buckling_block(table([-3, -1.5], 2, [FORCE_Z]))
        self.assert_block(block, 2, [("force", 1000.0, "N")], [(1, -3.0, [-3000.0]), (2, -1.5, [-1500.0])],
                          None, ALWAYS + ["reversed_load", "no_positive"])
        self.assertIn("no. 1 (-3), no. 2 (-1.5)", note(block, "reversed_load"))
        self.assertEqual(note(block, "no_positive"), run_summary.NO_POSITIVE_TEXT)
        for remedy in ("more factors", "direction of the loads"):
            self.assertIn(remedy, run_summary.NO_POSITIVE_TEXT)
        block = run_summary.buckling_block(table([1.5, 1.5, 6], 3, [PRESSURE_2]))
        self.assert_block(block, 3, [("pressure", 2.0, "MPa")],
                          [(1, 1.5, [3.0]), (2, 1.5, [3.0]), (3, 6.0, [12.0])],
                          (1, 1.5, [3.0]), ALWAYS + ["equal_first", "pressure_fixed_direction"])
        self.assertIn("no. 1 (1.5) and no. 2 (1.5)", note(block, "equal_first"))

    def test_f1_the_smallest_positive_factor_never_the_file_order(self):
        """X1: hex order 24, 24, 0.6: the first positive factor is 0.6 (no. 3), never 24; no equal pair."""
        block = run_summary.buckling_block(table([24.0, 24.0, 0.6], 3, [FORCE_Z]))
        self.assertEqual((block["first_positive"]["number"], block["first_positive"]["factor"]), (3, 0.6))
        self.assertNotIn("equal_first", ids(block))
        self.assertIn("at_or_below_one", ids(block))
        self.assertEqual([r["factor"] for r in block["factors"]], [24.0, 24.0, 0.6])      # never sorted
        # equal values: the lower number, also when it stands later in the file
        block = run_summary.buckling_block(table([5.0, 5.0], 2, [FORCE_Z], numbers=[2, 1]))
        self.assertEqual(block["first_positive"]["number"], 1)
        self.assertEqual([r["number"] for r in block["factors"]], [2, 1])
        # a negative factor is never the first positive factor (X2)
        block = run_summary.buckling_block(table([-2.5, 0.8, 12.5], 3, [FORCE_Z]))
        self.assertEqual(block["first_positive"]["factor"], 0.8)

    def test_f2_at_or_below_one_edges(self):
        for factor, flagged in ((1.0, True), (1.0000001, False), (0.9999999, True), (0.86, True)):
            with self.subTest(factor=factor):
                block = run_summary.buckling_block(table([factor], 1, [FORCE_Z]))
                self.assertIs("at_or_below_one" in ids(block), flagged)

    def test_f3_equal_first_edges(self):
        self.assertEqual(run_summary.EQUAL_FIRST_REL, 0.01)
        source = Path(run_summary.__file__).read_text(encoding="utf-8")
        self.assertIn("PROVISIONAL", source.split("EQUAL_FIRST_REL = 0.01\n", 1)[1].split('"""', 2)[1])
        rows = {(100.0, 101.0): True, (100.0, 101.0000001): False, (101.0, 100.0): True,
                (1.5, 1.5): True, (24.0, 0.6): False, (-5.0, -5.0): False}
        for (a, b), flagged in rows.items():
            with self.subTest(pair=(a, b)):
                block = run_summary.buckling_block(table([a, b], 2, [FORCE_Z]))
                self.assertIs("equal_first" in ids(block), flagged)
        block = run_summary.buckling_block(table([101.0, 100.0], 2, [FORCE_Z]))
        self.assertIn("no. 2 (100) and no. 1 (101)", note(block, "equal_first"))
        # the pair is the two SMALLEST positive factors, whatever stands after them in the file
        block = run_summary.buckling_block(table([2.0, 2.01, 2.015, -1.0], 4, [FORCE_Z]))
        self.assertIn("no. 1 (2) and no. 2 (2.01)", note(block, "equal_first"))

    def test_f4_the_applied_value_as_the_solver_input_builder_reads_it(self):
        readings = [({"target": "A", "vector": [0, -500, 0]}, ("force", 500.0, "N")),          # no type
                    ({"target": "A", "type": "Force", "vector": [0, 300, -400]}, ("force", 500.0, "N")),
                    ({"target": "A", "type": "force", "vector": ["0", "-500", "0"]}, ("force", 500.0, "N")),
                    ({"target": "A", "type": "PRESSURE", "magnitude": -4}, ("pressure", -4.0, "MPa")),
                    ({"target": "A", "type": "pressure", "magnitude": "2.5"}, ("pressure", 2.5, "MPa"))]
        for load, want in readings:
            with self.subTest(load=load):
                block = run_summary.buckling_block(table([2.0], 1, [load]))
                self.assertEqual([(a["type"], a["value"], a["unit"]) for a in block["applied_loads"]], [want])
                self.assertEqual(block["factors"][0]["critical_loads"], [2.0 * want[1]])
        block = run_summary.buckling_block(table([2.0], 1, [{"target": "A", "type": "pressure", "magnitude": 1}]))
        self.assertIn("pressure_fixed_direction", ids(block))

    def test_f4_refusals(self):
        refused = {
            "torque": [{"target": "A", "type": "torque", "vector": [1, 0, 0]}],
            "gravity word": [{"target": "A", "type": "gravity", "magnitude": 1}],
            "text value": [{"target": "A", "type": "force", "vector": ["a", 0, 0]}],
            "two components": [{"target": "A", "type": "force", "vector": [1, 2]}],
            "NaN magnitude": [{"target": "A", "type": "pressure", "magnitude": "nan"}],
            "infinite magnitude": [{"target": "A", "type": "pressure", "magnitude": "inf"}],
            "product overflows": [{"target": "A", "type": "force", "vector": [1e308, 1e308, 0]}],
            "no target": [{"type": "force", "vector": [1, 0, 0]}],
            "not an object": ["force"],
        }
        for name, loads in refused.items():
            with self.subTest(name):
                with self.assertRaises(run_summary.BucklingTableError) as caught:
                    run_summary.buckling_block(table([12.5], 1, loads))
                text = str(caught.exception)
                self.assertTrue(text.startswith("The buckling factor table cannot be shown: "), text)
                self.assertNotIn("\n", text)
        with self.assertRaises(run_summary.BucklingTableError) as caught:
            run_summary.buckling_block(table([12.5], 1, refused["torque"]))
        self.assertIn("'torque', neither 'force' nor 'pressure'", str(caught.exception))
        with self.assertRaises(run_summary.BucklingTableError) as caught:
            run_summary.buckling_block(table([12.5], 1, refused["product overflows"]))
        self.assertIn("critical load of factor no. 1 on applied load 1 is not a finite number", str(caught.exception))

    def test_a4_refusals_of_a_stored_file(self):
        good = table([0.8, 12.5], 2, [FORCE_Z])
        broken = {
            "factor is text": (lambda t: t["factors"][0].update(factor="0.8"), "factor no. 1 is not a finite number ('0.8')"),
            "factor key missing": (lambda t: t["factors"][1].pop("factor"), "the key 'factor' is missing"),
            "applied_loads missing": (lambda t: t.pop("applied_loads"), "the key 'applied_loads' is missing"),
            "count does not match": (lambda t: t.update(factors_found=3), "factors_found is 3 but the table holds 2"),
            "number is text": (lambda t: t["factors"][0].update(number="1"), "is not a whole number ('1')"),
            "asked is true": (lambda t: t.update(factors_asked=True), "factors_asked is not a whole number"),
            "factor is null": (lambda t: t["factors"][0].update(factor=None), "factor no. 1 is not a finite number"),
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "buckling_factors.json"
            path.write_text(json.dumps(good), encoding="utf-8")
            self.assertEqual(run_summary.buckling_block_of_file(path), run_summary.buckling_block(good))
            for name, (edit, words) in broken.items():
                with self.subTest(name):
                    content = json.loads(json.dumps(good))
                    edit(content)
                    path.write_text(json.dumps(content), encoding="utf-8")
                    with self.assertRaises(run_summary.BucklingTableError) as caught:
                        run_summary.buckling_block_of_file(path)
                    text = str(caught.exception)
                    self.assertTrue(text.startswith(f"{path}: The buckling factor table cannot be shown: "), text)
                    self.assertIn(words, text)
                    self.assertNotIn("\n", text)
            path.write_text("{not json", encoding="utf-8")
            with self.assertRaises(run_summary.BucklingTableError) as caught:
                run_summary.buckling_block_of_file(path)
            self.assertIn("could not be read as a buckling factor table (JSONDecodeError", str(caught.exception))
            path.unlink()
            with self.assertRaises(run_summary.BucklingTableError) as caught:
                run_summary.buckling_block_of_file(path)
            self.assertIn("(FileNotFoundError", str(caught.exception))

    def test_the_note_texts(self):
        """Plain, one line each, no word of a static check (g512e.STATIC_WORDS), no "trusted", no
        "modal", no leaf id; upper_bound says the substance of PLAN.md:32."""
        blocks = [run_summary.buckling_block(table(f, a, loads)) for f, a, loads in (
            ([0.86, 4.3], 5, [FORCE_Z, PRESSURE_2]), ([-3, -1.5], 2, [FORCE_Z]), ([1.5, 1.5, 6], 3, [PRESSURE_2]))]
        seen = set()
        for block in blocks:
            for item in block["notes"]:
                seen.add(item["id"])
                text = item["text"]
                self.assertNotIn("\n", text)
                for word in g512e.STATIC_WORDS + ("trusted", "modal"):
                    self.assertNotIn(word, text.lower(), (item["id"], word))
                self.assertIsNone(LEAF_ID.search(text), text)
        self.assertEqual(seen, set(run_summary.BUCKLING_NOTE_IDS))
        self.assertEqual(run_summary.UPPER_BOUND_TEXT,
                         "a linear buckling factor is an upper bound: imperfections, and material that stops "
                         "behaving elastically, make a real part buckle at a lower load")
        self.assertEqual([n["id"] for n in blocks[0]["notes"]],
                         [i for i in run_summary.BUCKLING_NOTE_IDS if i in ids(blocks[0])])

    def test_the_lines(self):
        block = run_summary.buckling_block(table([-3, -1.5], 2, [FORCE_Z]))
        lines = run_summary.buckling_block_lines(block)
        self.assert_text_shows(lines, block)
        self.assertEqual(lines[1], "Applied load 1: LOAD_FACE, force, 1000 N")
        self.assertEqual(lines[2].split(), ["No.", "Factor", "Critical", "load", "1", "(N)"])
        block = run_summary.buckling_block(table([24.0, 24.0, 0.6], 3, [FORCE_Z, PRESSURE_2]))
        lines = run_summary.buckling_block_lines(block)
        self.assert_text_shows(lines, block)
        self.assertEqual(lines[7], "First positive factor: no. 3, 0.6 (critical loads: 600 N, 1.2 MPa)")

    def test_the_body_function_takes_the_key(self):
        block = run_summary.buckling_block(table([0.8], 1, [FORCE_Z]))
        body = run_json.build_body("ok", 0, "", buckling=block)
        self.assertEqual(body["buckling"], block)
        self.assertEqual(list(body)[-3:], ["buckling", "message", "error"])
        body = run_json.build_body("untrusted", 2, "m", untrusted_reasons=["r"], buckling=block)
        self.assertEqual(body["buckling"], block)
        self.assertNotIn("buckling", run_json.build_body("ok", 0, ""))
        for kwargs in (dict(status="error", exit_code=1, message="m", buckling=block),
                       dict(status="resource_stop", exit_code=3, message="m", stop_reason="x", buckling=block),
                       dict(status="ok", exit_code=0, message="", buckling=[]),
                       dict(status="ok", exit_code=0, message="", buckling=block, modes={"rows": []})):
            with self.subTest(kwargs=sorted(kwargs)):
                with self.assertRaises(ValueError):
                    run_json.build_body(**kwargs)
        doc = run_json.build_body.__doc__
        self.assertEqual(len(re.findall(r"^ +buckling  +[^\s(]", doc, re.MULTILINE)), 1)
        self.assertIn("`buckling` of a buckling run", doc)


# --------------------------------------------------------------------------- U1 to U4 through the doors
U_SETS = {"U1": ([0.86, 4.3], 2, [FORCE_Z]), "U2": ([-3, 2], 2, [FORCE_Z]), "U3": ([-3, -1.5], 2, [FORCE_Z]),
          "U4": ([1.5, 1.5, 6], 3, [PRESSURE_2])}


class UnitDoors(_Checks, unittest.TestCase):
    def test_the_run_body_the_summary_text_and_the_summary_body(self):
        for name, (factors, asked, loads) in U_SETS.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                content = table(factors, asked, loads)
                block = run_summary.buckling_block(content)
                untrusted = block["first_positive"] is None
                self.assertIs(untrusted, name == "U3")
                code = 2 if untrusted else 0
                record = {"project": "p", "run": "r", "exit_code": code,
                          "status": run_summary.STATUS_UNTRUSTED if untrusted else run_summary.STATUS_BUCKLING,
                          "analysis": run_module.buckling_label(asked),
                          "buckling_result": {"block": block}}
                if untrusted:
                    record["untrusted"] = [run_summary.NO_POSITIVE_TEXT]
                body = run_module._outcome_body(record, {"project": "p"}, code, None)
                self.assertEqual((body["status"], body["exit_code"]), ("untrusted" if untrusted else "ok", code))
                self.assertEqual(body["buckling"], block)
                if untrusted:
                    self.assertEqual(body["untrusted_reasons"], [run_summary.NO_POSITIVE_TEXT])
                json.loads(run_json.dumps(body))                                      # strict JSON
                # a hand-made run folder: run_config.py, the table, the summary the run would write
                project = Path(tmp) / "projects" / "p"
                run_dir = run_layout.run_root(project, "r")
                run_layout.ensure_parent(run_layout.config_file(run_dir)).write_text(
                    f'ANALYSIS = {{"type": "buckling", "modes": {asked}}}\n', encoding="utf-8")
                run_layout.ensure_parent(run_layout.buckling_factors_file(run_layout.results_dir(run_dir))).write_text(
                    json.dumps(content, indent=2), encoding="utf-8")
                run_summary.write_run_summary(record, run_dir)
                text = run_layout.summary_file(run_dir).read_text(encoding="utf-8")
                self.assertIn(f"Analysis type : Linear buckling, {asked} factors asked\n", text)
                self.assert_text_shows(result_block(text), block)
                out = io.StringIO()
                with mock.patch.object(cli, "PROJECTS_DIR", project.parent), contextlib.redirect_stdout(out):
                    self.assertEqual(cli.summary_json("p", "r", []), 0)
                summary = json.loads(out.getvalue())
                self.assertEqual(summary["status"], "ok")
                self.assertEqual(summary["buckling"], block)

    def test_the_analysis_label(self):
        self.assertEqual(run_module.buckling_label(3), "Linear buckling, 3 factors asked")
        self.assertEqual(run_module.buckling_label(1), "Linear buckling, 1 factor asked")
        self.assertEqual(cli.SUMMARY_BUCKLING_LINE, f"\nAnalysis type : {run_module.BUCKLING_LABEL}")


# --------------------------------------------------------------------------- R1 to R5 (stand-in solver)
def negated_tet(suffix: str) -> str:
    """R5: tests/fixtures/tet_buckle.{dat,frd} with every factor negative: -2.5, -0.8, -12.5 (the
    columns of each changed field kept)."""
    text = g522f.buckle_text("tet", suffix)
    pairs = ((("   0.8000000E+00", "  -0.8000000E+00"), ("   0.1250000E+02", "  -0.1250000E+02")) if suffix == "dat"
             else (("103 8.00000E-01", "103-8.00000E-01"), ("104 12.50000000", "104-12.50000000")))
    for old, new in pairs:
        assert text.count(old) == 1, (suffix, old)
        text = text.replace(old, new)
    return text


class Runs(_Checks, g522f._Buckling):
    def configure(self, run: str, loads: str, modes: int = 3) -> None:
        run_layout.config_file(run_layout.run_root(self.project, run)).write_text(
            'MATERIAL = "ss304"\n'
            'CONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]\n'
            f'LOADS = {loads}\n'
            f'ANALYSIS = {{"type": "buckling", "modes": {modes}}}\n', encoding="utf-8")

    def run_json(self, mesher: str, dat: str | None = None, frd: str | None = None, name: str = "r"):
        """The stand-in run of b_<mesher> through run.json_body: (run, body, screen)."""
        run = f"b_{mesher}"
        solver = g512e.script_copying(self.root / f"{name}_{mesher}", dat or g522f.buckle_text(mesher, "dat"),
                                      frd or g522f.buckle_text(mesher, "frd"))
        out, err = io.StringIO(), io.StringIO()
        with self.buckling_core(run, mesher, solver) as seen, contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            body = run_module.json_body([str(self.project), run, "--json"])
        self.assertEqual(seen["calls"], [])
        return run, body, out.getvalue() + err.getvalue()

    def summary_body(self, run: str) -> tuple:
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", self.project.parent), contextlib.redirect_stdout(out):
            code = cli.summary_json(self.project.name, run, [])
        return code, json.loads(out.getvalue())

    def assert_doors_agree(self, run: str, body: dict, screen: str) -> str:
        """P3: the run --json block == the summary --json block; the summary text and the screen show it."""
        code, summary = self.summary_body(run)
        self.assertEqual((code, summary["status"]), (0, "ok"))
        self.assertEqual(summary["buckling"], body["buckling"])
        self.assertNotIn("modes", summary)
        text = summary["summary_text"]
        self.assert_text_shows(result_block(text), body["buckling"])
        for line in run_summary.buckling_block_lines(body["buckling"]):
            self.assertIn(f"  {line}\n", screen)
        return text

    def test_r1_tet_force(self):
        self.configure("b_tet", FORCE_Y500)
        run, body, screen = self.run_json("tet")
        self.assertEqual((body["status"], body["exit_code"], body["message"]), ("ok", 0, ""), body)
        self.assert_block(body["buckling"], 3, [("force", 500.0, "N")],
                          [(1, -2.5, [-1250.0]), (2, 0.8, [400.0]), (3, 12.5, [6250.0])],
                          (2, 0.8, [400.0]), ALWAYS + ["at_or_below_one", "reversed_load"])
        self.assertIn("no. 1 (-2.5)", note(body["buckling"], "reversed_load"))
        self.assertIn("no. 2 (0.8)", note(body["buckling"], "at_or_below_one"))
        text = self.assert_doors_agree(run, body, screen)
        self.assertIn(g522f.STATUS_LINE, text)
        self.assertIn("Analysis type : Linear buckling, 3 factors asked\n", text)
        self.assertNotIn("Not trusted", text)
        self.assertFalse(self.marker(run).exists())

    def test_r2_hex_force_and_pressure(self):
        self.configure("b_hex", R2_LOADS)
        run, body, screen = self.run_json("hex")
        self.assertEqual((body["status"], body["exit_code"]), ("ok", 0), body)
        self.assert_block(body["buckling"], 3, [("force", 500.0, "N"), ("pressure", 2.5, "MPa")],
                          [(1, 24.0, [12000.0, 60.0]), (2, 24.0, [12000.0, 60.0]), (3, 0.6, [300.0, 1.5])],
                          (3, 0.6, [300.0, 1.5]), ALWAYS + ["at_or_below_one", "pressure_fixed_direction"])
        text = self.assert_doors_agree(run, body, screen)
        self.assertIn("First positive factor: no. 3, 0.6 (critical loads: 300 N, 1.5 MPa)", text)

    def test_r3_tet_pressure(self):
        self.configure("b_tet", PRESSURE_4)
        run, body, screen = self.run_json("tet")
        self.assertEqual((body["status"], body["exit_code"]), ("ok", 0), body)
        self.assert_block(body["buckling"], 3, [("pressure", 4.0, "MPa")],
                          [(1, -2.5, [-10.0]), (2, 0.8, [3.2]), (3, 12.5, [50.0])],
                          (2, 0.8, [3.2]), ALWAYS + ["at_or_below_one", "reversed_load", "pressure_fixed_direction"])
        self.assert_doors_agree(run, body, screen)

    def test_r4_tet_fewer_found_than_asked(self):
        self.configure("b_tet", FORCE_Y500, modes=5)
        run, body, screen = self.run_json("tet")
        self.assertEqual((body["status"], body["exit_code"]), ("ok", 0), body)
        self.assert_block(body["buckling"], 5, [("force", 500.0, "N")],
                          [(1, -2.5, [-1250.0]), (2, 0.8, [400.0]), (3, 12.5, [6250.0])],
                          (2, 0.8, [400.0]), ALWAYS + ["at_or_below_one", "reversed_load", "fewer_found"])
        self.assertEqual(note(body["buckling"], "fewer_found"), "fewer factors were found than asked: 3 of 5")
        text = self.assert_doors_agree(run, body, screen)
        self.assertIn("Analysis type : Linear buckling, 5 factors asked\n", text)
        self.assertIn("Buckling factors: 3 found of 5 asked (results/buckling_factors.json)", text)

    def test_r5_no_positive_factor_is_untrusted(self):
        """F5 (b): exit 2, untrusted, the one reason; the three files, the table and the summary kept;
        the marker gone."""
        self.configure("b_tet", FORCE_Y500)
        run, body, screen = self.run_json("tet", negated_tet("dat"), negated_tet("frd"), name="r5")
        self.assertEqual((body["status"], body["exit_code"]), ("untrusted", 2), body)
        self.assertEqual(body["untrusted_reasons"], [run_summary.NO_POSITIVE_TEXT])
        self.assertEqual(body["message"], f"{run_summary.STATUS_UNTRUSTED}: {run_summary.NO_POSITIVE_TEXT}")
        self.assert_block(body["buckling"], 3, [("force", 500.0, "N")],
                          [(1, -2.5, [-1250.0]), (2, -0.8, [-400.0]), (3, -12.5, [-6250.0])],
                          None, ALWAYS + ["reversed_load", "no_positive"])
        for name in g522f.THREE_FILES:
            self.assertTrue((self.results(run) / name).is_file(), name)
        self.assertFalse(self.marker(run).exists())
        text = self.assert_doors_agree(run, body, screen)
        self.assertIn("Status      : COMPLETED - RESULT NOT TRUSTED\n", text)
        self.assertIn("Exit code   : 2\n", text)
        self.assertIn(f"Not trusted : {run_summary.NO_POSITIVE_TEXT}\n", text)
        self.assertNotIn("a validation or plastic-result check failed", text)
        self.assertIn("First positive factor: none", text)
        self.assertIn(f"EXIT CODE 2 - RESULT NOT TRUSTED: {run_summary.NO_POSITIVE_TEXT}.", screen)

    def test_f4_a_table_the_builder_refuses_ends_the_run(self):
        """F4 inside a run (A4: the summary text says it in one line): exit 1, error, the marker kept with
        the builder's line, none of the three files."""
        self.configure("b_tet", HUGE_FORCE)
        run, body, screen = self.run_json("tet")
        self.assertEqual((body["status"], body["exit_code"]), ("error", 1), body)
        self.assertNotIn("buckling", body)
        words = "critical load of factor no. 1 on applied load 1 is not a finite number"
        self.assertIn(words, body["message"])
        self.assertNotIn("UNEXPECTED ERROR", body["message"])
        self.assertNotIn("\n", body["message"])
        self.assertTrue(self.marker(run).is_file())
        self.assertEqual(self.marker(run).read_text(encoding="utf-8"), body["message"] + "\n")
        self.assert_no_buckling_file(run)
        text = self.summary(run)
        self.assertIn("Status      : ERROR - run NOT completed\n", text)
        reason = [line for line in text.splitlines() if line.startswith("Reason      : ")]
        self.assertEqual(reason, [f"Reason      : {body['message']}"])
        self.assertNotIn("Buckling factors:", text)
        code, summary = self.summary_body(run)
        self.assertEqual((code, summary["status"], summary["buckling"]), (0, "ok", None))

    def test_a4_summary_json_on_a_stored_table_the_builder_refuses(self):
        self.configure("b_tet", FORCE_Y500)
        run, body, screen = self.run_json("tet")
        self.assertEqual(body["status"], "ok", body)
        path = run_layout.buckling_factors_file(self.results(run))
        good = path.read_text(encoding="utf-8")
        for name, edit, words in (("a factor that is text", lambda t: t["factors"][1].update(factor="0.8"),
                                   "factor no. 2 is not a finite number ('0.8')"),
                                  ("a missing key", lambda t: t.pop("factors"), "the key 'factors' is missing")):
            with self.subTest(name):
                content = json.loads(good)
                edit(content)
                path.write_text(json.dumps(content, indent=2), encoding="utf-8")
                code, summary = self.summary_body(run)
                self.assertEqual((code, summary["status"], summary["exit_code"]), (1, "error", 1))
                self.assertTrue(summary["message"].startswith(f"{path}: The buckling factor table cannot be shown: "),
                                summary["message"])
                self.assertIn(words, summary["message"])
                self.assertNotIn("\n", summary["message"])
                self.assertEqual(summary["error"], summary["message"])
                self.assertIsNone(summary["summary_text"])
                self.assertNotIn("buckling", summary)

    def test_the_key_is_null_while_the_marker_stands(self):
        self.configure("b_tet", FORCE_Y500)
        run, body, screen = self.run_json("tet")
        self.assertEqual(body["status"], "ok", body)
        run_layout.ensure_parent(self.marker(run)).write_text("RUN NOT COMPLETED: stand-in\n", encoding="utf-8")
        code, summary = self.summary_body(run)
        self.assertEqual((code, summary["status"], summary["buckling"]), (0, "ok", None))
        # no marker and no table, the summary names a buckling analysis: null; nothing at all: absent
        self.marker(run).unlink()
        run_layout.buckling_factors_file(self.results(run)).unlink()
        code, summary = self.summary_body(run)
        self.assertEqual((code, summary["buckling"]), (0, None))

    def test_a_failed_buckling_run_gives_null(self):
        solver = g512e.script_copying(self.root / "failed", g522f.buckle_text("tet", "dat"),
                                      g522f.buckle_text("tet", "frd"), status=7)
        with self.buckling_core("b_tet", "tet", solver):
            code, exc, out, err = self.start("b_tet")
        self.assertEqual(code, 1, err)
        self.assertIsInstance(exc, PipelineError)
        code, summary = self.summary_body("b_tet")
        self.assertEqual((code, summary["status"], summary["buckling"]), (0, "ok", None))
        self.assertIn("Analysis type : Linear buckling, 3 factors asked\n", summary["summary_text"])

    def test_static_and_modal_bodies_carry_no_key_buckling(self):
        solver = g512e.static_script(self.root / "static", sta=True)
        with self.modal_core("s_tet", "tet", solver, static=True), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            # --no-report: the harness holds the report step as a recorder that fails when entered
            body = run_module.json_body([str(self.project), "s_tet", "--json", "--no-report"])
        self.assertEqual(body["status"], "ok", body)
        self.assertNotIn("buckling", body)
        code, summary = self.summary_body("s_tet")
        self.assertEqual(code, 0)
        self.assertNotIn("buckling", summary)
        self.assertNotIn("modes", summary)
        solver = g512e.script_copying(self.root / "modal", g512e.fixture_text("tet", "dat"),
                                      g512e.fixture_text("tet", "frd"))
        with self.modal_core("m_tet", "tet", solver), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            body = run_module.json_body([str(self.project), "m_tet", "--json"])
        self.assertIn("modes", body)
        self.assertNotIn("buckling", body)
        code, summary = self.summary_body("m_tet")
        self.assertIn("modes", summary)
        self.assertNotIn("buckling", summary)


if __name__ == "__main__":
    unittest.main()
