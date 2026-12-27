"""G5.2.2.f: `fea run` on a buckling run solves it (stand-in solver), applies the completion rule of a
buckling step, saves results/buckling_factors.json, results/buckled_shapes.npz and
results/buckling_static.npz, and enters none of the static and none of the modal checks. NO mesher and
NO CalculiX is started.

The harness is the one of G5.1.2.e, IMPORTED (tests/test_modal_run_g512e.py: _Base.modal_core, start,
script_copying, static_script; never copied): the REAL run.run / run._run_core / solve_runner.solve run
with a shell script in place of the CalculiX binary that copies the hand-made files of G5.2.2.d
(tests/fixtures/{tet,hex}_buckle.{dat,frd}, or a variant of one) into the raw folder; the mesh record,
the mesh test, the resource check, create_model, load_mesh_into_model and build_model are its stand-ins,
and every static check function is a recorder that fails the test when called. This file adds recorders
on the modal path (_run_modal, modal_completion, save_modal_result, read_modal_result).

Rows (PLAN.md with PLAN_AMENDMENT_A; the rows cut by A9 are not here):
  completes   tet and hex: exit 0, status ok, the three files with the names, keys, dtypes and values of
              amendment A1 (the factors in FILE ORDER with their sign: tet -2.5, 0.8, 12.5; hex 24, 24,
              0.6), the summary lines of A1, the --json body ok / 0 with no key modes, the report not
              started (one note), solve() called with buckle_step=True and the resource check's limits.
  pin (D5)    with CCX_EQUATION_SOLVER_THREADS = 4 a buckling solve gets CCX_NPROC_EQUATION_SOLVER=1
              (the solver's own environment and the solver log line), one warning in the summary; a
              static solve keeps 4. Round 2 (R2-3, CRITIC_WORK C-5): a run that is NOT quiet writes
              the info lines into its pipeline log: there "Running CalculiX: <n> assembly thread(s),
              1 equation-solver thread(s)" and the warning stand.
  fails (D6)  a .dat cut inside its table; no factor table; *ERROR in the solver's output; a missing
              factor field; a solver exit status 7; a modal result in place of a buckling one; a
              read-back that differs (A1, C5): exit 1, the marker stays and holds the reason, none of the
              three files stands (also none of an earlier solve).
  guard (K1)  a solved buckling run is refused by the one guard (refuse_unless_static) by its files, with
              the type word "buckling", whatever run_config.py says; when the files are gone the type
              word decides; on tet and hex, after a hand edit to static, view --export-vtu, view
              --results --screenshot and view --report --no-open --fields U --json refuse with
              not_static, nothing is converted and the run folder is byte-identical.
  menu (R2-1) round 2 (CRITIC_WORK C-1 b): after a background job whose run answered ok, the run screen
              of a run whose results folder holds a file of a buckling result shows "Background run
              finished: COMPLETED - buckling factors not checked yet.", never "every check passed";
              any other run keeps its line. The job is the stand-in of tests/test_run_job_gm42b.py
              through the harness of tests/test_menu_background_run_gm43b1.py (_Menu, IMPORTED).

Run with:
    FEA_NO_GUI=1 python -m unittest tests.test_buckling_run_g522f -v
"""

import contextlib
import io
import json
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import cli
import run as run_module
from core import pipeline_config as cfg
from core import run_layout
from core.logging_setup import PipelineError
from postprocessing import modal_results, run_summary
from solving import analysis_options as ao

from tests import test_modal_run_g512e as g512e
from tests import test_menu_background_run_gm43b1 as menu_bg

FIXTURES = g512e.FIXTURES
MESHERS = g512e.MESHERS
LOADS_TEXT = '[{"target": "LOAD_FACE", "type": "force", "vector": [-1000, 0, 0]}]'
BUCKLING_TEXT = ('MATERIAL = "ss304"\n'
                 'CONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]\n'
                 f'LOADS = {LOADS_TEXT}\n'
                 'ANALYSIS = {"type": "buckling", "modes": 3}\n')
STATIC_EDIT = 'ANALYSIS = {"type": "static"}\n'
# typed from the fixture text (tests/fixtures/*_buckle.dat), file order, sign kept
FACTORS = {"tet": [(1, -2.5), (2, 0.8), (3, 12.5)], "hex": [(1, 24.0), (2, 24.0), (3, 0.6)]}
STATUS_LINE = "Status      : COMPLETED - buckling factors not checked yet"
RESULT_LINE = "Buckling factors: 3 found of 3 asked (results/buckling_factors.json)"
# G5.2.2.g (PLAN.md "Pins that move"): the RESULT block is no longer one line. Typed: factor x 1000 N
# (the resultant of LOADS_TEXT), file order; the first positive factor = the smallest factor > 0.
APPLIED_LINE = "Applied load 1: LOAD_FACE, force, 1000 N"
CRITICAL = {"tet": [-2500.0, 800.0, 12500.0], "hex": [24000.0, 24000.0, 600.0]}
FIRST_LINE = {"tet": "First positive factor: no. 2, 0.8 (critical loads: 800 N)",
              "hex": "First positive factor: no. 3, 0.6 (critical loads: 600 N)"}
NOTE_COUNT = {"tet": 5, "hex": 4}      # the three always + at_or_below_one (+ reversed_load on tet)
THREE_FILES = ("buckling_factors.json", "buckled_shapes.npz", "buckling_static.npz")
BUCKLING_ENDED_LINE = "Background run finished: COMPLETED - buckling factors not checked yet."
STATIC_ENDED_LINE = "Background run finished: every check passed."


def buckle_text(mesher: str, suffix: str) -> str:
    return (FIXTURES / f"{mesher}_buckle.{suffix}").read_text(encoding="utf-8")


def script_echoing_threads(folder: Path, dat_text: str, frd_text: str) -> Path:
    """A stand-in solver like g512e.script_copying that also prints the CCX_NPROC_EQUATION_SOLVER of
    its own environment (it lands in the solver log's STDOUT block)."""
    script = g512e.script_copying(folder, dat_text, frd_text)
    lines = script.read_text(encoding="utf-8").splitlines()
    lines.insert(-1, 'echo "NPROC=$CCX_NPROC_EQUATION_SOLVER"')
    script.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return script


def cut_inside_second_row(dat_text: str) -> str:
    """The .dat cut in the middle of its second factor row (no line end at the end)."""
    lines = dat_text.splitlines(keepends=True)
    second = next(i for i, line in enumerate(lines) if line.split()[:1] == ["2"])
    return "".join(lines[:second]) + lines[second][:12]


def without_last_factor_field(frd_text: str) -> str:
    """The .frd with its last DISP block (from its last 1PSTEP line to the line before ` 9999`) cut."""
    return g512e.without_last_mode(frd_text)


class _Buckling(g512e._Base):
    def setUp(self):
        super().setUp()
        for mesher in MESHERS:
            g512e.beam.write_run_text(self.project, f"b_{mesher}", BUCKLING_TEXT)

    @contextlib.contextmanager
    def buckling_core(self, run: str, mesher: str, solver: Path):
        """g512e's modal_core, plus a recorder on every step of the MODAL path."""
        with self.modal_core(run, mesher, solver) as seen:
            def recorder(name):
                def call(*args, **kwargs):
                    seen["calls"].append(name)
                    raise AssertionError(f"a modal step was entered on a buckling run: {name}")
                return call
            with contextlib.ExitStack() as stack:
                for owner, name in ((run_module, "_run_modal"), (run_module, "modal_completion"),
                                    (run_module, "save_modal_result"), (run_module, "mode_table"),
                                    (run_module, "mode_shapes"), (modal_results, "read_modal_result")):
                    stack.enter_context(mock.patch.object(owner, name, side_effect=recorder(name)))
                yield seen

    def solve(self, mesher: str, solver: Path | None = None):
        run = f"b_{mesher}"
        solver = solver or g512e.script_copying(self.root / f"solver_{mesher}", buckle_text(mesher, "dat"),
                                                buckle_text(mesher, "frd"))
        with self.buckling_core(run, mesher, solver) as seen:
            code, exc, out, err = self.start(run)
        return run, seen, code, exc, out, err

    def assert_no_buckling_file(self, run: str) -> None:
        res = self.results(run)
        for path in (run_layout.buckling_factors_file(res), run_layout.buckled_shapes_file(res),
                     run_layout.buckling_static_file(res)):
            self.assertFalse(path.exists(), path)


# --------------------------------------------------------------------------- completes (T1, T2)
class BucklingCompletes(_Buckling):
    def test_the_three_files_the_summary_and_the_solve_call(self):
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                run, seen, code, exc, out, err = self.solve(mesher)
                self.assertEqual((code, exc), (0, None), err)
                self.assertEqual(seen["calls"], [])
                ref = modal_results.read_buckling_result(FIXTURES / f"{mesher}_buckle.dat",
                                                         FIXTURES / f"{mesher}_buckle.frd")
                res = self.results(run)
                job = self.job(run)
                self.assertEqual(self.files_under_results(run), sorted([
                    *THREE_FILES, f"raw/{job}.dat", f"raw/{job}.frd", f"raw/{job}.inp", f"raw/{job}_solver.log",
                    f"raw/pipeline_{run}.log"]))
                self.assertFalse(run_layout.mode_table_file(res).exists())
                self.assertFalse(run_layout.mode_shapes_file(res).exists())
                self.assertFalse(self.marker(run).exists())
                # buckling_factors.json (A1)
                table = json.loads(run_layout.buckling_factors_file(res).read_text(encoding="utf-8"))
                self.assertEqual(sorted(table), ["applied_loads", "factors", "factors_asked", "factors_found"])
                self.assertEqual((table["factors_asked"], table["factors_found"]), (3, 3))
                self.assertEqual([(entry["number"], entry["factor"]) for entry in table["factors"]],
                                 FACTORS[mesher])
                self.assertEqual(table["applied_loads"], json.loads(LOADS_TEXT))
                # buckled_shapes.npz (A1), read back with allow_pickle=False
                ids = np.sort(ref.shapes[0].node_ids)
                with np.load(run_layout.buckled_shapes_file(res), allow_pickle=False) as stored:
                    self.assertEqual(sorted(stored.files), ["displacement", "factors", "modes", "node_ids"])
                    self.assertEqual((stored["modes"].dtype, stored["factors"].dtype, stored["node_ids"].dtype,
                                      stored["displacement"].dtype),
                                     (np.dtype(np.int64), np.dtype(np.float64), np.dtype(np.int64),
                                      np.dtype(np.float64)))
                    self.assertEqual(stored["modes"].tolist(), [1, 2, 3])
                    self.assertEqual(stored["factors"].tolist(), [f for _, f in FACTORS[mesher]])
                    self.assertTrue(np.array_equal(stored["node_ids"], ids))
                    self.assertEqual(stored["displacement"].shape, (3, len(ids), 3))
                    for j, shape in enumerate(ref.shapes):
                        order = np.argsort(shape.node_ids)
                        self.assertTrue(np.array_equal(stored["displacement"][j], shape.displacement[order]))
                # buckling_static.npz (A1): the static answer apart, value 0.0
                with np.load(run_layout.buckling_static_file(res), allow_pickle=False) as stored:
                    self.assertEqual(sorted(stored.files), ["displacement", "node_ids", "value"])
                    self.assertEqual((stored["value"].shape, float(stored["value"])), ((), 0.0))
                    self.assertTrue(np.array_equal(stored["node_ids"], ids))
                    order = np.argsort(ref.static.node_ids)
                    self.assertTrue(np.array_equal(stored["displacement"], ref.static.displacement[order]))
                    if mesher == "tet":        # typed from the fixture's static block, node 1
                        self.assertEqual(stored["displacement"][0].tolist(), [1e-05, -2e-05, -1e-03])
                # the summary (A1)
                text = self.summary(run)
                self.assertIn(STATUS_LINE, text)
                self.assertIn("Exit code   : 0", text)
                self.assertIn("Analysis type : Linear buckling, 3 factors asked\n", text)
                block = text.split("RESULT\n" + "-" * 70 + "\n", 1)[1].split("\n\nEQUILIBRIUM", 1)[0].splitlines()
                self.assertEqual(block[:2], [RESULT_LINE, APPLIED_LINE])
                self.assertEqual(block[2].split(), ["No.", "Factor", "Critical", "load", "1", "(N)"])
                self.assertEqual([[int(r.split()[0]), float(r.split()[1]), float(r.split()[2])] for r in block[3:6]],
                                 [[n, f, c] for (n, f), c in zip(FACTORS[mesher], CRITICAL[mesher])])
                self.assertEqual(block[6], FIRST_LINE[mesher])
                self.assertEqual(len(block), 7 + NOTE_COUNT[mesher])
                self.assertTrue(all(line.startswith("Note        : ") for line in block[7:]), block)
                self.assertIn("EQUILIBRIUM\n" + "-" * 70 + "\nnot applicable: buckling run", text)
                self.assertIn("VALIDATION\n" + "-" * 70 + "\nnot applicable: buckling run", text)
                for word in ("trusted", "no result was produced", "Modes found", "modal"):
                    self.assertNotIn(word, text)
                # the screen: the block (G5.2.2.g), nothing static
                self.assertIn(RESULT_LINE, out)
                self.assertIn(f"  {FIRST_LINE[mesher]}\n", out)
                said = (out + err).lower()
                for word in g512e.STATIC_WORDS + ("mode table",):
                    self.assertNotIn(word, said)
                # the deck from LISTS as a buckling run; the solve without the .sta gate, with the limits
                self.assertEqual(len(seen["build"]), 1)
                build = seen["build"][0]
                self.assertIs(type(build["constraints"]), list)
                self.assertIs(type(build["loads"]), list)
                self.assertEqual(build["loads"], json.loads(LOADS_TEXT))
                self.assertEqual((build["analysis"].type, build["analysis"].modes), ("buckling", 3))
                kwargs = seen["solve"].call_args.kwargs
                self.assertEqual((kwargs["buckle_step"], kwargs["time_limit_s"], kwargs["memory_limit_bytes"]),
                                 (True, 123.0, g512e.BUDGET))
                self.assertNotIn("frequency_step", kwargs)
                log_text = run_layout.solver_log_file(res, job).read_text(encoding="utf-8")
                self.assertIn("\nCCX_NPROC_EQUATION_SOLVER: 1\n", log_text)

    def test_the_json_body_and_the_report_note(self):
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                run = f"b_{mesher}"
                solver = g512e.script_copying(self.root / f"solver_{mesher}", buckle_text(mesher, "dat"),
                                              buckle_text(mesher, "frd"))
                with self.buckling_core(run, mesher, solver) as seen, \
                        contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    body = run_module.json_body([str(self.project), run, "--json"])
                self.assertEqual(seen["calls"], [])
                self.assertEqual((body["status"], body["exit_code"], body["message"]), ("ok", 0, ""), body)
                self.assertNotIn("modes", body)
                # G5.2.2.g: the block of the one builder, as numbers (tests/test_buckling_block_g522g.py)
                self.assertEqual([(row["number"], row["factor"]) for row in body["buckling"]["factors"]],
                                 FACTORS[mesher])
                text = self.summary(run)
                self.assertIn(run_module.BUCKLING_REPORT_NOTE, text)
                self.assertIn(STATUS_LINE, text)
                self.assertEqual(run_summary.STATUS_WORD[run_summary.STATUS_BUCKLING], "ok")

    def test_fewer_factors_than_asked_are_stored_with_both_counts(self):
        """D7: a table of fewer factors than the run asked for is no failure; both counts stand."""
        config = run_layout.config_file(run_layout.run_root(self.project, "b_tet"))
        config.write_text(BUCKLING_TEXT.replace('"modes": 3', '"modes": 5'), encoding="utf-8")
        run, seen, code, exc, out, err = self.solve("tet")
        self.assertEqual((code, exc), (0, None), err)
        table = json.loads(run_layout.buckling_factors_file(self.results(run)).read_text(encoding="utf-8"))
        self.assertEqual((table["factors_asked"], table["factors_found"]), (5, 3))
        self.assertIn("Buckling factors: 3 found of 5 asked (results/buckling_factors.json)", self.summary(run))


# --------------------------------------------------------------------------- the equation-solver pin (D5)
class EquationSolverPin(_Buckling):
    def test_a_buckling_solve_gets_one_thread_whatever_the_override(self):
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                solver = script_echoing_threads(self.root / f"pin_{mesher}", buckle_text(mesher, "dat"),
                                                buckle_text(mesher, "frd"))
                with mock.patch.object(cfg, "CCX_EQUATION_SOLVER_THREADS", 4):
                    run, seen, code, exc, out, err = self.solve(mesher, solver)
                self.assertEqual((code, exc), (0, None), err)
                log_text = run_layout.solver_log_file(self.results(run), self.job(run)).read_text(encoding="utf-8")
                self.assertIn("\nCCX_NPROC_EQUATION_SOLVER: 1\n", log_text)
                self.assertIn("NPROC=1", log_text)              # the solver's own environment
                self.assertNotIn("NPROC=4", log_text)
                warning = "CCX_EQUATION_SOLVER_THREADS=4 is ignored for this buckling solve"
                # a log.warning (A4): it reaches the WARNINGS of run_summary.txt (the harness runs quiet,
                # whose pipeline log holds errors only)
                self.assertIn(warning, self.summary(run).split("\nWARNINGS\n", 1)[1])

    def test_the_pipeline_log_line_names_one_equation_solver_thread(self):
        """R2-3 (CRITIC_WORK C-5): with the override 4, a buckling run that is NOT quiet (its pipeline
        log then holds the info lines) logs exactly one "Running CalculiX" line, which names 1
        equation-solver thread, and the warning of the ignored override."""
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                run = f"b_{mesher}"
                solver = g512e.script_copying(self.root / f"loud_{mesher}", buckle_text(mesher, "dat"),
                                              buckle_text(mesher, "frd"))
                out, err = io.StringIO(), io.StringIO()
                with mock.patch.object(cfg, "CCX_EQUATION_SOLVER_THREADS", 4), \
                        self.buckling_core(run, mesher, solver) as seen, \
                        contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    code, exc = run_module._handled(
                        lambda: run_module.run(self.project, run, export_vtu=True, quiet=False, report=False))
                self.assertEqual((code, exc), (0, None), err.getvalue())
                self.assertEqual(seen["calls"], [])
                log_text = run_layout.pipeline_log_file(run_layout.run_root(self.project, run), run).read_text(
                    encoding="utf-8")
                lines = [line for line in log_text.splitlines() if "Running CalculiX:" in line]
                self.assertEqual(len(lines), 1, log_text)
                self.assertRegex(lines[0], r"Running CalculiX: \d+ assembly thread\(s\), "
                                           r"1 equation-solver thread\(s\)$")
                self.assertIn("CCX_EQUATION_SOLVER_THREADS=4 is ignored for this buckling solve", log_text)

    def test_a_static_solve_keeps_the_override(self):
        run = "s_tet"
        solver = g512e.static_script(self.root / "static_pin", sta=True)
        with mock.patch.object(cfg, "CCX_EQUATION_SOLVER_THREADS", 4), \
                self.modal_core(run, "tet", solver, static=True):
            code, exc, out, err = self.start(run)
        self.assertEqual((code, exc), (0, None), err)
        log_text = run_layout.solver_log_file(self.results(run), self.job(run)).read_text(encoding="utf-8")
        self.assertIn("\nCCX_NPROC_EQUATION_SOLVER: 4\n", log_text)
        self.assertNotIn("is ignored for this buckling solve", self.summary(run))


# --------------------------------------------------------------------------- failed solves (D6)
class BucklingFails(_Buckling):
    def assert_failed(self, mesher: str, solver: Path, *words: str) -> str:
        run, seen, code, exc, out, err = self.solve(mesher, solver)
        self.assertEqual(code, 1, err)
        self.assertIsInstance(exc, PipelineError)
        self.assertNotIn("UNEXPECTED ERROR", err)
        self.assertEqual(seen["calls"], [])
        self.assertTrue(self.marker(run).is_file(), "the marker of a run not completed was removed")
        marker_text = self.marker(run).read_text(encoding="utf-8")
        for word in words:
            self.assertIn(word, str(exc))
            self.assertIn(word, marker_text)
        self.assert_no_buckling_file(run)
        text = self.summary(run)
        self.assertIn("Status      : ERROR - run NOT completed", text)
        self.assertNotIn("Buckling factors:", text)
        self.assertIn("EQUILIBRIUM\n" + "-" * 70 + "\nnot applicable: buckling run", text)
        return str(exc)

    def case(self, mesher: str, name: str, dat, frd, **script) -> Path:
        return g512e.script_copying(self.root / f"{name}_{mesher}", dat, frd, **script)

    def test_the_dat_cut_inside_its_factor_table(self):
        """The case that must fail: the .dat ends in the middle of its second factor row."""
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                dat = cut_inside_second_row(buckle_text(mesher, "dat"))
                self.assertFalse(dat.endswith("\n"))
                self.assert_failed(mesher, self.case(mesher, "cut", dat, buckle_text(mesher, "frd")),
                                   "The buckling step of beamcopy/b_", "did not complete", "cut .dat")

    def test_no_factor_table(self):
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                dat = "\n".join(line for line in buckle_text(mesher, "dat").splitlines()
                                if "B U C K L I N G" not in line) + "\n"
                self.assert_failed(mesher, self.case(mesher, "notable", dat, buckle_text(mesher, "frd")),
                                   "did not complete", "cannot be read as a complete buckling result")

    def test_an_error_text_in_the_solver_output(self):
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                solver = self.case(mesher, "outerr", buckle_text(mesher, "dat"), buckle_text(mesher, "frd"),
                                   echo="*ERROR reading *BUCKLE")
                self.assert_failed(mesher, solver, "reported '*ERROR' despite exiting cleanly")

    def test_a_factor_without_its_field(self):
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                frd = without_last_factor_field(buckle_text(mesher, "frd"))
                self.assert_failed(mesher, self.case(mesher, "fewer", buckle_text(mesher, "dat"), frd),
                                   "did not complete", "has no field in")

    def test_the_solver_ends_with_status_7(self):
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                solver = self.case(mesher, "status7", buckle_text(mesher, "dat"), buckle_text(mesher, "frd"),
                                   status=7)
                self.assert_failed(mesher, solver, "exited with status 7")

    def test_a_modal_result_is_no_buckling_result(self):
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                solver = self.case(mesher, "modal", g512e.fixture_text(mesher, "dat"),
                                   g512e.fixture_text(mesher, "frd"))
                self.assert_failed(mesher, solver, "did not complete", "frequency result, not buckling")

    def test_a_read_back_that_differs_removes_the_three_files(self):
        """A1 (C5): the files were written, one did not read back equal: all three are removed."""
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                solver = self.case(mesher, "readback", buckle_text(mesher, "dat"), buckle_text(mesher, "frd"))
                real = run_module._same_npz
                written = []

                def same_npz(path, arrays):
                    written.append(path.name)
                    return False if path.name == "buckling_static.npz" else real(path, arrays)

                with mock.patch.object(run_module, "_same_npz", side_effect=same_npz):
                    self.assert_failed(mesher, solver, "did not read back equal", "buckling_static.npz",
                                       "were removed")
                self.assertEqual(written, ["buckled_shapes.npz", "buckling_static.npz"])

    def test_no_file_of_an_earlier_solve_is_left(self):
        """X7: a completed solve, then a failed one: none of the three files stands, the marker does."""
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                run, seen, code, exc, out, err = self.solve(mesher)
                self.assertEqual((code, exc), (0, None), err)
                self.assertTrue(run_layout.buckling_factors_file(self.results(run)).is_file())
                solver = self.case(mesher, "second", buckle_text(mesher, "dat"),
                                   without_last_factor_field(buckle_text(mesher, "frd")))
                self.assert_failed(mesher, solver, "did not complete")


# --------------------------------------------------------------------------- the one guard (D3, K1)
class GuardOnBucklingFiles(_Buckling):
    # the steps after the guard and the run-folder listing: g512e's own methods, taken by reference
    blocked = g512e.HandEditedBackToStatic.blocked
    listing = g512e.HandEditedBackToStatic.listing
    door = g512e.HandEditedBackToStatic.door

    def solved(self, mesher: str) -> tuple[str, Path]:
        run, seen, code, exc, out, err = self.solve(mesher)
        self.assertEqual((code, exc), (0, None), err)
        return run, run_layout.run_root(self.project, run)

    def test_k1a_the_guard_refuses_by_the_files_then_the_type_word_decides(self):
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                run, folder = self.solved(mesher)
                res = self.results(run)
                config = run_layout.config_file(folder)
                for text in (BUCKLING_TEXT, BUCKLING_TEXT.replace('ANALYSIS = {"type": "buckling", "modes": 3}\n',
                                                                   STATIC_EDIT),
                             BUCKLING_TEXT.replace('ANALYSIS = {"type": "buckling", "modes": 3}\n', ""),
                             "ANALYSIS = (\n"):
                    config.write_text(text, encoding="utf-8")
                    with self.assertRaises(ao.NotStaticRun) as caught:
                        ao.refuse_unless_static(folder, "the door", "p/r")
                    self.assertEqual(str(caught.exception), ao.buckling_results_line(
                        "p/r", run_layout.buckling_factors_file(res), "the door"))
                    self.assertEqual(ao.refused_type_word(caught.exception), "buckling")
                    self.assertNotIn("modal", str(caught.exception))
                run_layout.buckling_factors_file(res).unlink()
                self.assertEqual(ao.buckling_result_file(folder), run_layout.buckled_shapes_file(res))
                run_layout.buckled_shapes_file(res).unlink()
                self.assertEqual(ao.buckling_result_file(folder), run_layout.buckling_static_file(res))
                run_layout.buckling_static_file(res).unlink()
                self.assertIsNone(ao.buckling_result_file(folder))
                config.write_text(BUCKLING_TEXT.replace('ANALYSIS = {"type": "buckling", "modes": 3}\n',
                                                        STATIC_EDIT), encoding="utf-8")
                self.assertIsNone(ao.refuse_unless_static(folder, "the door", "p/r"))
                config.write_text(BUCKLING_TEXT, encoding="utf-8")
                with self.assertRaises(ao.NotStaticRun) as caught:
                    ao.refuse_unless_static(folder, "the door", "p/r")
                self.assertEqual(str(caught.exception), ao.not_static_line("p/r", "buckling", "the door"))

    def test_k1b_three_doors_refuse_a_solved_run_edited_to_static(self):
        import view
        project = str(self.project)
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                run, folder = self.solved(mesher)
                run_layout.config_file(folder).write_text(
                    BUCKLING_TEXT.replace('ANALYSIS = {"type": "buckling", "modes": 3}\n', STATIC_EDIT),
                    encoding="utf-8")
                self.assertEqual(ao.run_analysis_type(folder), "static")
                table = str(run_layout.buckling_factors_file(self.results(run)))
                shot = self.root / f"shot_{run}.png"
                for words, door in ((("--export-vtu",), view.DOOR_EXPORT_VTU),
                                    (("--results", "--screenshot", str(shot)), view.DOOR_SCREENSHOT)):
                    fault, text = self.door(run, lambda: view.main([project, run, *words]))
                    self.assertIsInstance(fault, ao.NotStaticRun, (words, fault))
                    flat = " ".join(str(fault).split())
                    self.assertIn(f"Run {self.project.name}/{run}: its results are a buckling result ({table} stands)",
                                  flat)
                    self.assertIn(" ".join(door.split()), flat)
                self.assertFalse(shot.exists())
                body, text = self.door(run, lambda: view.json_body([project, run, "--report", "--no-open",
                                                                    "--fields", "U"]))
                self.assertEqual((body["status"], body["exit_code"], body["report_path"]), ("not_static", 1, None))
                self.assertNotIn("increment", body)
                self.assertIn("its results are a buckling result", body["message"])
                self.assertEqual(run_layout.vtu_files(self.results(run)), [])


# --------------------------------------------------------------------------- the run screen after a job (R2-1)
def ended_job(word: str, message: str = "m") -> dict:
    """An ended job as `fea run-status` gives it, reduced to the keys job_ended_lines reads."""
    return {"status": word, "result": {"status": word, "message": message}, "message": ""}


class BackgroundJobEndedLine(menu_bg._Menu):
    """R2-1: the run screen's line after a background job whose run answered ok. The harness of
    tests/test_menu_background_run_gm43b1.py (hand-made project "proj" with meshed runs run1, run2;
    the job is a stand-in process, no solver and no mesher)."""

    def test_the_line_of_each_answer_with_and_without_a_buckling_result(self):
        self.assertEqual(BUCKLING_ENDED_LINE, f"Background run finished: {run_summary.STATUS_BUCKLING}.")
        self.assertEqual(cli.job_ended_lines(ended_job("ok", ""), buckling=True), [BUCKLING_ENDED_LINE])
        self.assertEqual(cli.job_ended_lines(ended_job("ok", "")), [STATIC_ENDED_LINE])
        self.assertEqual(cli.job_ended_lines(ended_job("ok", ""), None, False, False), [STATIC_ENDED_LINE])
        for word in ("error", "untrusted", "resource_stop"):
            with self.subTest(word=word):
                self.assertEqual(cli.job_ended_lines(ended_job(word), buckling=True),
                                 cli.job_ended_lines(ended_job(word)))

    def test_the_run_screen_after_an_ok_job_of_a_buckling_run(self):
        self.start(standin="ok")
        self.assertEqual(self.ended()["status"], "ok")
        results = run_layout.results_dir(self.run_dir())
        self.assertFalse(cli.job_is_buckling("proj", "run1"))
        text = self.run_screen()[0]
        self.assertIn(f"\n  {STATIC_ENDED_LINE}\n", text)              # no buckling file: as before
        for path in (run_layout.buckling_factors_file(results), run_layout.buckled_shapes_file(results),
                     run_layout.buckling_static_file(results)):
            with self.subTest(file=path.name):
                run_layout.ensure_parent(path).write_text("stand-in: never opened\n", encoding="utf-8")
                self.assertTrue(cli.job_is_buckling("proj", "run1"))
                text = self.run_screen()[0]
                self.assertIn(f"\n  {BUCKLING_ENDED_LINE}\n", text)
                self.assertNotIn("every check passed", text)
                path.unlink()
        self.assertIn(f"\n  {STATIC_ENDED_LINE}\n", self.run_screen()[0])


if __name__ == "__main__":
    unittest.main()
