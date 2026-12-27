"""G5.1.2.f: what a modal run tells the analyst (stand-in solver; NO mesher and NO CalculiX is started).

The table of a modal run, in run_summary.txt, on the screen of `fea run`, and as data under ONE key
`modes` of `fea run --json` and `fea summary --json` (both read results/mode_table.json through the one
reader postprocessing.run_summary.modes_of_table): per mode the frequency in Hz, the effective-mass share
in X, Y and Z (divided by the .dat's TOTAL EFFECTIVE MASS, CRITIC_PLAN C-1) and the running total; the
notes (fewer modes than asked, the range may hold more modes, rigid-body modes), each only when the files
show it; a rigid-body mode (eigenvalue < 1.0 (rad/s)^2 or imaginary part not 0, PROVISIONAL, C-2) makes
the run untrusted, exit 2, with ONE reason (C-3).

The harness is the one of tests/test_modal_run_g512e.py (its _Base: the REAL run.run with a stand-in
solver script copying the hand-made fixtures of G5.1.2.c, tests/fixtures/{tet,hex}_modal.{dat,frd}).
The expected values below are typed from the fixture text (printed digits), not taken from the code.

Run with:
    FEA_NO_GUI=1 python -m unittest tests.test_modal_table_g512f -v
"""

import contextlib
import io
import json
import unittest
from unittest import mock

import cli
import run as run_module
from core import run_json, run_layout
from postprocessing import modal_results, run_summary

from tests.test_modal_run_g512e import FIXTURES, MESHERS, MODAL_TEXT, _Base, fixture_text, script_copying

REL = 1e-12          # CRITIC_PLAN N-4: equal within 1e-12 relative (a summation order cannot fail a row)

# Typed from tests/fixtures/{tet,hex}_modal.dat: frequency (cycles/time), share and running total in X, Y, Z
# (effective mass / TOTAL EFFECTIVE MASS), rigid-body mark.
EXPECTED = {
    "tet": [(1, 15.91549, [0.001, 0.4, 0.0], [0.001, 0.4, 0.0], False),
            (2, 39.78874, [0.0, 0.0, 0.225], [0.001, 0.4, 0.225], False),
            (3, 95.49297, [0.9, 0.0, 0.0], [0.901, 0.4, 0.225], False)],
    "hex": [(1, 0.0, [0.8, 0.0, 0.0], [0.8, 0.0, 0.0], True),
            (2, 63.66198, [0.0, 0.2, 0.008], [0.8, 0.2, 0.008], False)],
}
RIGID = "some modes are rigid-body modes: a support is missing in some direction"
WARNING = ("*WARNING: not all frequencies in the requested interval might be found; increase the number "
           "of requested frequencies")


def ranged(low, high) -> str:
    return MODAL_TEXT.replace('"modes": 3}', f'"modes": 3, "frequency_range": [{low}, {high}]}}')


class Units(unittest.TestCase):
    """The pieces of run.py, one row each (CRITIC_PLAN C-1, C-2)."""

    def test_shares_divide_by_the_total_effective_mass(self):
        tet = modal_results.read_dat_modes(FIXTURES / "tet_modal.dat")
        shares, running = run_module.mass_shares([list(r) for r in tet.effective_mass], list(tet.total_mass))
        for d, fraction in enumerate((0.901, 0.400, 0.225)):          # the fixture's FRACTION OF TOTALS row
            self.assertAlmostEqual(running[-1][d], fraction, delta=1e-6)
        hex_ = modal_results.read_dat_modes(FIXTURES / "hex_modal.dat")
        shares, running = run_module.mass_shares([list(r) for r in hex_.effective_mass], list(hex_.total_mass))
        self.assertAlmostEqual(running[0][0], 0.8, delta=1e-12)       # after mode 1 (rigid)
        self.assertAlmostEqual(running[1][0], 0.8, delta=1e-12)       # and after mode 2
        # never the TOTAL row of the listed modes: with it every running total would end at 1
        self.assertNotAlmostEqual(running[-1][1], 1.0, delta=1e-3)

    def test_a_column_whose_total_is_zero_gives_null(self):
        shares, running = run_module.mass_shares([[1.0, 2.0], [3.0, 0.0]], [4.0, 0.0])
        self.assertEqual(shares, [[0.25, None], [0.75, None]])
        self.assertEqual(running, [[0.25, None], [1.0, None]])
        run_json.dumps({"x": shares})                                   # strict JSON: no NaN anywhere

    def test_the_rigid_body_rule(self):
        rows = {(-1e-6, 1e-3): True, (0.0, 0.0): True, (0.99, 0.0): True, (1.01, 0.0): False,
                (1.0, 0.0): False, (1.0e4, 1e-9): True}
        for (eigenvalue, imaginary), flagged in rows.items():
            with self.subTest(eigenvalue=eigenvalue, imaginary=imaginary):
                self.assertIs(run_module.is_rigid_body(eigenvalue, imaginary), flagged)
        tet = modal_results.read_dat_modes(FIXTURES / "tet_modal.dat")
        self.assertEqual([run_module.is_rigid_body(e, i) for e, i in zip(tet.eigenvalue, tet.imaginary)],
                         [False, False, False])
        self.assertEqual(run_module.RIGID_BODY_EIGENVALUE, 1.0)

    def test_the_notes(self):
        notes = run_module.modal_notes
        self.assertEqual(notes(3, None, [10.0, 20.0, 30.0], [False] * 3, ""), [])
        self.assertEqual([n["id"] for n in notes(3, None, [0.0, 20.0], [True, False], "")],
                         ["fewer_modes_than_asked", "rigid_body_modes"])
        self.assertEqual(notes(3, None, [0.0, 20.0], [True, False], "")[1]["text"], RIGID)
        self.assertEqual(notes(3, None, [10.0, 20.0], [False] * 2, "")[0]["text"],
                         "fewer modes were found than asked: 2 of 3")
        # the solver's warning: any case, any run of white space
        for text in (WARNING, "x\n *warning: NOT ALL frequencies  in the\n requested\tinterval might be found\n"):
            self.assertEqual([n["id"] for n in notes(3, None, [10.0, 20.0, 30.0], [False] * 3, text)],
                             ["range_may_hold_more"])
        self.assertEqual(notes(3, None, [1.0, 2.0, 3.0], [False] * 3, "all frequencies were found"), [])
        # the belt (CRITIC_PLAN N-5): a range, every mode asked found, the highest below the upper value
        self.assertEqual([n["id"] for n in notes(3, [0.0, 100.0], [10.0, 20.0, 30.0], [False] * 3, "")],
                         ["range_may_hold_more"])
        self.assertEqual(notes(3, [0.0, 25.0], [10.0, 20.0, 30.0], [False] * 3, ""), [])
        self.assertEqual([n["id"] for n in notes(3, [0.0, 100.0], [10.0, 20.0], [False] * 2, "")],
                         ["fewer_modes_than_asked"])


class _Runs(_Base):
    def configure(self, run: str, text: str) -> None:
        """The run's run_config.py replaced by `text` (the run exists: _Base wrote it)."""
        run_layout.config_file(run_layout.run_root(self.project, run)).write_text(text, encoding="utf-8")

    def solve(self, mesher: str, run: str, echo: str = "", status: int = 0, config: str | None = None):
        """The stand-in run of `run` on the fixture of `mesher`: (exit code, exception, stdout, stderr)."""
        if config is not None:
            self.configure(run, config)
        solver = script_copying(self.root / f"solver_{run}_{mesher}", fixture_text(mesher, "dat"),
                                fixture_text(mesher, "frd"), echo=echo, status=status)
        with self.modal_core(run, mesher, solver):
            return self.start(run)

    def run_body(self, mesher: str, run: str, echo: str = "", config: str | None = None) -> dict:
        if config is not None:
            self.configure(run, config)
        solver = script_copying(self.root / f"jsolver_{run}_{mesher}", fixture_text(mesher, "dat"),
                                fixture_text(mesher, "frd"), echo=echo)
        with self.modal_core(run, mesher, solver), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            return run_module.json_body([str(self.project), run, "--json"])

    def summary_body(self, run: str) -> tuple[int, dict]:
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", self.project.parent), contextlib.redirect_stdout(out):
            code = cli.summary_json(self.project.name, run, [])
        return code, json.loads(out.getvalue())

    def assert_rows(self, mesher: str, modes: dict) -> None:
        self.assertEqual(sorted(modes), ["asked", "found", "mode_table_path", "notes", "range_hz", "rows"])
        self.assertEqual(modes["found"], len(EXPECTED[mesher]))
        self.assertEqual(len(modes["rows"]), len(EXPECTED[mesher]))
        for row, (mode, frequency, share, running, rigid) in zip(modes["rows"], EXPECTED[mesher]):
            self.assertEqual(sorted(row), ["frequency_hz", "mode", "rigid_body", "running_total", "share"])
            self.assertEqual(row["mode"], mode)
            self.assertAlmostEqual(row["frequency_hz"], frequency, delta=REL * max(1.0, frequency))
            for got, want in zip(row["share"] + row["running_total"], share + running):
                self.assertIs(type(got), float)
                self.assertAlmostEqual(got, want, delta=REL * max(1.0, abs(want)))
            self.assertIs(row["rigid_body"], rigid)

    def table_rows(self, text: str) -> list:
        """The data rows of the mode table in a text (a line whose first word is a mode number)."""
        lines = text.split("Frequency (Hz)", 1)[1].splitlines()[1:]
        rows = []
        for line in lines:
            words = line.split()
            if not words or not words[0].isdigit():
                break
            rows.append(words)
        return rows


class TableAndBody(_Runs):
    """V1, V2 (clauses (1), (2)) and V4 (clauses (4), (5)) on the tet and hex fixtures."""

    def test_the_summary_the_screen_and_both_bodies(self):
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                run = f"m_{mesher}"
                code, exc, out, err = self.solve(mesher, run)
                self.assertIsNone(exc, err)
                self.assertEqual(code, {"tet": 0, "hex": 2}[mesher])
                text = self.summary(run)
                self.assertIn("Analysis type : modal (frequency step), 3 modes asked\n", text)
                for where in (text, out):
                    rows = self.table_rows(where)
                    self.assertEqual(len(rows), len(EXPECTED[mesher]), where)
                    for words, (mode, frequency, share, running, rigid) in zip(rows, EXPECTED[mesher]):
                        self.assertEqual(words[:8], [str(mode), f"{frequency:.6g}",
                                                     *(f"{v:.3f}" for v in share + running)])
                        self.assertEqual(words[8:], ["rigid-body", "mode"] if rigid else [])
                    self.assertIn("counts only the mass on DOFs that are not held", where)
                    self.assertIn("what it lacks of 1 is carried by the modes not", where)
                    self.assertNotIn("does not reach 1", where)
                # the body of `fea run --json` and of `fea summary --json`: ONE object, equal
                body = self.run_body(mesher, run)
                self.assert_rows(mesher, body["modes"])
                self.assertEqual(body["modes"]["mode_table_path"],
                                 str(run_layout.mode_table_file(self.results(run))))
                self.assertEqual((body["modes"]["asked"], body["modes"]["range_hz"]), (3, None))
                code, summary = self.summary_body(run)
                self.assertEqual((code, summary["status"]), (0, "ok"))
                self.assertEqual(summary["modes"], body["modes"])
                # the strict text form carries it, and cli.py's net passes such a child body on
                self.assertEqual(run_json.read_child_body(run_json.dumps(body).encode("ascii"), body["exit_code"]), body)

    def test_tet_ends_ok_and_hex_with_its_rigid_body_mode_untrusted(self):
        """V4: the case that must fail. HEX mode 1 (eigenvalue -1e-6, frequency 0, imaginary 1e-3) is a
        rigid-body mode: exit 2, untrusted, the ONE reason the rigid-body line; TET: exit 0, ok."""
        tet = self.run_body("tet", "m_tet")
        self.assertEqual((tet["status"], tet["exit_code"], tet["message"]), ("ok", 0, ""))
        self.assertNotIn("untrusted_reasons", tet)
        self.assertEqual(tet["modes"]["notes"], [])
        self.assertNotIn("Note        :", self.summary("m_tet"))
        hex_ = self.run_body("hex", "m_hex")
        self.assertEqual((hex_["status"], hex_["exit_code"]), ("untrusted", 2))
        self.assertEqual(hex_["untrusted_reasons"], [RIGID])
        self.assertEqual(hex_["message"], f"COMPLETED - RESULT NOT TRUSTED: {RIGID}")
        self.assertEqual([n["id"] for n in hex_["modes"]["notes"]], ["fewer_modes_than_asked", "rigid_body_modes"])
        self.assertIs(hex_["modes"]["rows"][0]["rigid_body"], True)
        text = self.summary("m_hex")
        self.assertIn("Exit code   : 2\nStatus      : COMPLETED - RESULT NOT TRUSTED\n", text)
        self.assertIn(f"Not trusted : {RIGID}\n", text)
        self.assertEqual(text.count("Not trusted :"), 1)
        self.assertNotIn("validation or plastic", text)
        self.assertIn(f"Note        : {RIGID}\n", text)
        self.assertIn("Note        : fewer modes were found than asked: 2 of 3\n", text)
        self.assertIn(run_module.MODAL_REPORT_NOTE, text)
        # written as for exit 0: the table, the shapes; the marker of a run not completed is gone
        res = self.results("m_hex")
        self.assertTrue(run_layout.mode_table_file(res).is_file())
        self.assertTrue(run_layout.mode_shapes_file(res).is_file())
        self.assertFalse(run_layout.solve_failed_file(res).exists())

    def test_the_stored_table(self):
        """mode_table.json holds share_of_total and running_total in all six columns, rigid_body, asked,
        range_hz and notes (CRITIC_PLAN C-5)."""
        self.solve("hex", "m_hex")
        table = json.loads(run_layout.mode_table_file(self.results("m_hex")).read_text(encoding="utf-8"))
        self.assertEqual((table["asked"], table["range_hz"]), (3, None))
        self.assertEqual([m["rigid_body"] for m in table["modes"]], [True, False])
        for m in table["modes"]:
            self.assertEqual((len(m["share_of_total"]), len(m["running_total"])), (6, 6))
        # RX of the hex fixture: 0.49 / 1.0 after mode 2; RY: total 2.0, effective mass 0
        self.assertAlmostEqual(table["modes"][1]["running_total"][3], 0.49, delta=1e-12)
        self.assertEqual(table["modes"][1]["running_total"][4], 0.0)
        self.assertEqual([n["id"] for n in table["notes"]], ["fewer_modes_than_asked", "rigid_body_modes"])


class Notes(_Runs):
    """V3 (clause (3)): each note in the summary AND in both bodies exactly when its files show it."""

    def notes_everywhere(self, run: str, body: dict) -> list:
        ids = [n["id"] for n in body["modes"]["notes"]]
        code, summary = self.summary_body(run)
        self.assertEqual(summary["modes"]["notes"], body["modes"]["notes"])
        text = self.summary(run)
        self.assertEqual([line[len("Note        : "):] for line in text.splitlines() if line.startswith("Note        : ")],
                         [n["text"] for n in body["modes"]["notes"]])
        return ids

    def test_the_plain_fixture_has_no_note(self):
        body = self.run_body("tet", "m_tet")
        self.assertEqual(self.notes_everywhere("m_tet", body), [])

    def test_the_solver_warning_of_the_range(self):
        body = self.run_body("tet", "m_tet", echo=WARNING)
        self.assertEqual(self.notes_everywhere("m_tet", body), ["range_may_hold_more"])
        self.assertEqual((body["status"], body["exit_code"]), ("ok", 0))
        self.assertIn("ask for more modes", body["modes"]["notes"][0]["text"])

    def test_a_range_whose_upper_value_lies_above_every_mode_found(self):
        body = self.run_body("tet", "m_tet", config=ranged(0, 1000))
        self.assertEqual(self.notes_everywhere("m_tet", body), ["range_may_hold_more"])
        self.assertEqual(body["modes"]["range_hz"], [0.0, 1000.0])
        self.assertIn("Analysis type : modal (frequency step), 3 modes asked, range 0 to 1000 Hz\n",
                      self.summary("m_tet"))
        body = self.run_body("tet", "m_tet", config=ranged(0, 90))
        self.assertEqual(self.notes_everywhere("m_tet", body), [])

    def test_fewer_modes_than_asked(self):
        text = MODAL_TEXT.replace('"modes": 3', '"modes": 2')
        body = self.run_body("hex", "m_hex", config=text)
        self.assertEqual(self.notes_everywhere("m_hex", body), ["rigid_body_modes"])
        body = self.run_body("hex", "m_hex", config=MODAL_TEXT)
        self.assertEqual(self.notes_everywhere("m_hex", body), ["fewer_modes_than_asked", "rigid_body_modes"])


class OtherBodies(_Runs):
    """`modes` is absent from every other body (CRITIC_PLAN C-5)."""

    def test_a_static_run_has_no_modes_key(self):
        from tests.test_modal_run_g512e import static_script
        solver = static_script(self.root / "static_tet", sta=True)
        with self.modal_core("s_tet", "tet", solver, static=True), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            # --no-report: the harness holds the report step to a recorder
            body = run_module.json_body([str(self.project), "s_tet", "--no-report", "--json"])
        self.assertEqual(body["status"], "ok", body)
        self.assertNotIn("modes", body)
        code, summary = self.summary_body("s_tet")
        self.assertEqual(code, 0)
        self.assertNotIn("modes", summary)

    def test_a_failed_modal_run(self):
        code, exc, out, err = self.solve("tet", "m_tet", status=7)
        self.assertEqual(code, 1)
        code, summary = self.summary_body("m_tet")
        self.assertEqual(summary["status"], "ok")
        self.assertIsNone(summary["modes"])

    def test_a_mode_table_that_cannot_be_read(self):
        self.solve("tet", "m_tet")
        run_layout.mode_table_file(self.results("m_tet")).write_text("{", encoding="utf-8")
        code, summary = self.summary_body("m_tet")
        self.assertEqual((code, summary["status"]), (1, "error"))
        self.assertIn("could not be read as a mode table", summary["message"])

    def test_no_modes_while_the_run_is_marked_not_completed(self):
        """CRITIC_WORK C-2: the mode table on disk and the marker of a run not completed written back
        beside it: `fea summary --json` is ok with `modes` null (the table is not shown as a result)."""
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                run = f"m_{mesher}"
                self.solve(mesher, run)
                res = self.results(run)
                self.assertTrue(run_layout.mode_table_file(res).is_file())
                code, summary = self.summary_body(run)
                self.assertIsNotNone(summary["modes"])                   # without the marker: the table
                run_layout.solve_failed_file(res).write_text("not completed\n", encoding="utf-8")
                code, summary = self.summary_body(run)
                self.assertEqual((code, summary["status"]), (0, "ok"))
                self.assertIn("modes", summary)
                self.assertIsNone(summary["modes"])


if __name__ == "__main__":
    unittest.main()
