"""G5.1.2.e: `fea run` on a modal run solves it (stand-in solver), applies the completion rule of a
frequency step, saves results/mode_table.json and results/mode_shapes.npz, and enters none of the
static checks. NO mesher and NO CalculiX is started.

The harness (modal_core) runs the REAL run.run / run._run_core / solving.solve_runner.solve with:
  * the solver = a small shell script in model.ccx_path (as tests/test_restart_gh142b1.stand_in_core
    places it): it copies the hand-made files of G5.1.2.c (tests/fixtures/{tet,hex}_modal.{dat,frd},
    or a variant of one) to <job>.dat and <job>.frd in the raw folder and exits 0 (or as the case asks);
  * the mesh record (mesher_type tet or hex), check_mesh_current, preflight_for_run, create_model,
    load_mesh_into_model and build_model as stand-ins; a hand-made mesh.msh that nothing reads;
  * a RECORDER on every static check function (parse_frd, save_results, clean stress, equilibrium,
    yield, symmetry, plasticity, every validator, the .vtu export, parse_sta, the report): on the modal
    path a call of any of them fails the test.

Rows of the plan (PLAN.md U1 to U5 with PLAN_AMENDMENT_A / CRITIC_PLAN C-1 to C-5):
  U1  ModalCompletes: exit 0 (HEX: exit 2, untrusted, since G5.1.2.f: its mode 1 is a rigid-body mode;
      EXIT_OF, also in U3 and C-1); the mode table holds the fixture's values as the reader of G5.1.2.c
      gives them; the mode shapes read back equal (allow_pickle=False); the summary lines of C-4; the
      --json body ok / 0; build_model is handed LISTS (G5.1.2.b CRITIC_WORK C-1); solve() is called
      with frequency_step=True and the resource check's limits.
  U2  ModalFails: no eigenvalue block; fewer mode fields than table rows; *ERROR in the .dat; *ERROR
      in the solver's output; a reader error (a participation row removed); a solver exit status 7:
      each exit 1, the marker stays and holds the reason, neither file of the modal result is written.
  U3  NoStaticCheck: no recorder was called, nothing static printed, the results folder holds only the
      modal files and the solver files.
  U4  CutOff (the case that must fail): the .dat cut inside its eigenvalue block is a failed solve.
  U5  StaticTwins: a static tet and hex run with a stand-in that writes a .sta row at the step time
      and a stand-in .frd: exit 0 and the file list; with no .sta row the static .sta gate still
      refuses (the static rule is unchanged).
  C-1 HandEditedBackToStatic (round 2, CRITIC_WORK C-1): a solved modal run whose ANALYSIS is
      then edited by hand to static or removed is refused by the one guard at every door that calls
      it (view routes, view-picture, report, open-report, reaction, converge, check): nothing shown.
Tet and hex: every row on both mesh records.

Run with:
    FEA_NO_GUI=1 python -m unittest tests.test_modal_run_g512e -v
"""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import run as run_module
from core import pipeline_config as cfg
from core import resource_policy, run_layout
from core.logging_setup import PipelineError
from postprocessing import modal_results, run_summary
from solving import solve_runner

from tests import _project_builder as beam

FIXTURES = Path(__file__).resolve().parent / "fixtures"
MESHERS = ("tet", "hex")
BUDGET = 8 * 1024 ** 3      # the stand-in resource check's memory limit (the stand-in solver holds a few MB)
MODAL_TEXT = ('MATERIAL = "ss304"\n'
              'CONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]\n'
              'LOADS = []\n'
              'ANALYSIS = {"type": "modal", "modes": 3}\n')
STATIC_TEXT = ('MATERIAL = "ss304"\n'
               'CONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]\n'
               'LOADS = [{"target": "LOAD_FACE", "type": "force", "vector": [0, -500, 0]}]\n')
STATUS_LINE = "Status      : COMPLETED - modal result (no check of a modal result is built yet)"
# G5.1.2.f (CRITIC_PLAN C-6): mode 1 of the HEX fixture is a rigid-body mode (eigenvalue -1e-6, imaginary
# 1e-3), so the HEX run ends exit 2, untrusted; the TET run exit 0, ok.
EXIT_OF = {"tet": 0, "hex": 2}
STATUS_OF = {"tet": STATUS_LINE, "hex": "Status      : COMPLETED - RESULT NOT TRUSTED"}
WORD_OF = {"tet": "ok", "hex": "untrusted"}
# What the summary's RESULT block says, from the fixture text (frequencies as %.6g of the printed values)
MODES_LINE = {"tet": "Modes found : 3 (15.9155 to 95.493 Hz)",
              "hex": "Modes found : 2 (0 to 63.662 Hz)"}
STATIC_WORDS = ("equilibrium", "yield", "mises", "symmetry", "plastic", "validation", "clean stress",
                "view the results", "paraview")


def fixture_text(mesher: str, suffix: str) -> str:
    return (FIXTURES / f"{mesher}_modal.{suffix}").read_text(encoding="utf-8")


def script_copying(folder: Path, dat_text: str | None, frd_text: str, name: str = "standin_ccx",
                   status: int = 0, echo: str = "") -> Path:
    """A stand-in solver: called as `<script> -i <job>` in the raw folder, it writes <job>.dat (unless
    dat_text is None) and <job>.frd from copies kept beside it, prints `echo`, and exits `status`."""
    folder.mkdir(parents=True, exist_ok=True)
    frd = folder / f"{name}.frd"
    frd.write_text(frd_text, encoding="utf-8")
    lines = ["#!/bin/sh", f"cp '{frd}' \"$2.frd\""]
    if dat_text is not None:
        dat = folder / f"{name}.dat"
        dat.write_text(dat_text, encoding="utf-8")
        lines.append(f"cp '{dat}' \"$2.dat\"")
    if echo:
        lines.append(f"echo '{echo}'")
    lines.append(f"exit {status}")
    script = folder / name
    script.write_text("\n".join(lines) + "\n", encoding="utf-8")
    script.chmod(0o755)
    return script


def without_last_mode(frd_text: str) -> str:
    """The .frd with its last mode block (from its last 1PSTEP line to the end of its DISP block) cut."""
    lines = frd_text.splitlines(keepends=True)
    start = max(i for i, line in enumerate(lines) if line.strip().startswith("1PSTEP"))
    end = next(i for i, line in enumerate(lines) if line.strip() == "9999")
    return "".join(lines[:start] + lines[end:])


def without_block(dat_text: str, title_words: str) -> str:
    """The .dat with one block (its spaced title and every line up to the next spaced title) cut."""
    lines = dat_text.splitlines(keepends=True)
    names = {"EIGENVALUEOUTPUT", "PARTICIPATIONFACTORS", "EFFECTIVEMODALMASS", "TOTALEFFECTIVEMASS",
             "FRACTIONOFTOTALS"}
    titles = [i for i, line in enumerate(lines) if "".join(line.split()) in names]
    start = next(i for i in titles if "".join(lines[i].split()) == title_words)
    following = [i for i in titles if i > start]
    end = following[0] if following else len(lines)
    return "".join(lines[:start] + lines[end:])


def cut_in_eigenvalue_block(dat_text: str) -> str:
    """The .dat cut right after the FIRST row of its eigenvalue table (the line end kept)."""
    lines = dat_text.splitlines(keepends=True)
    first = next(i for i, line in enumerate(lines) if line.split()[:1] == ["1"])
    return "".join(lines[:first + 1])


def without_participation_row(dat_text: str, mode: int) -> str:
    """The .dat with the row of `mode` removed from its PARTICIPATION FACTORS block only."""
    lines = dat_text.splitlines(keepends=True)
    start = next(i for i, line in enumerate(lines) if "".join(line.split()) == "PARTICIPATIONFACTORS")
    row = next(i for i in range(start, len(lines)) if lines[i].split()[:1] == [str(mode)])
    return "".join(lines[:row] + lines[row + 1:])


class _Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="g512e_")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name).resolve()
        self.project = beam.make_project(self.root / "projects")                # "beamcopy"
        for mesher in MESHERS:
            beam.write_run_text(self.project, f"m_{mesher}", MODAL_TEXT)
            beam.write_run_text(self.project, f"s_{mesher}", STATIC_TEXT)

    # ------------------------------------------------------------------ the harness
    def results(self, run: str) -> Path:
        return run_layout.results_dir(run_layout.run_root(self.project, run))

    def job(self, run: str) -> str:
        return run_layout.jobname(self.project, run)

    @contextlib.contextmanager
    def modal_core(self, run: str, mesher: str, solver: Path, static: bool = False):
        """The REAL run path with the stand-ins of the module docstring. Yields a dict: calls (the
        recorders that were called), build (the keyword arguments build_model was given), solve (the
        spy on solve_runner.solve)."""
        from meshing import mesh_run_state, mesh_state
        from postprocessing import (clean_peeq, clean_stress, displacement_validation, equilibrium,
                                    frd_parser, plastic_ld_validation, symmetry, validation)
        from solving import pygccx_builder, solve_status
        from viewing import vtu_export

        run_dir = run_layout.run_root(self.project, run)
        run_layout.ensure_parent(run_layout.mesh_file(run_dir)).write_text(
            "stand-in mesh: never read (load_mesh_into_model is a stand-in)\n", encoding="utf-8")
        res, job = self.results(run), self.job(run)
        model = mock.MagicMock()
        model.ccx_path = str(solver)
        model.write_ccx_input_file.side_effect = lambda: run_layout.ensure_parent(
            run_layout.inp_file(res, job)).write_text("*NODE\n", encoding="utf-8")
        model.mesh.get_node_set_by_name.return_value.ids = [1, 2]

        @contextlib.contextmanager
        def create_model(**kwargs):
            yield model

        preflight = mock.Mock(nodes=10, overrides=[], time_limit_s=123.0, budget_bytes=BUDGET)
        preflight.summary.return_value = "Resource check: stand-in"
        seen = {"calls": [], "build": []}

        def build_model(*args, **kwargs):
            seen["build"].append(kwargs)
            return {"loads": kwargs.get("loads"), "gravity": None}

        def recorder(name):
            def call(*args, **kwargs):
                seen["calls"].append(name)
                raise AssertionError(f"a static step was entered on a modal run: {name}")
            return call

        recorded = [(frd_parser, "parse_frd"), (frd_parser, "save_results"), (frd_parser, "build_summary"),
                    (frd_parser, "yield_exceeded"), (frd_parser, "yield_artefact"), (frd_parser, "yield_banner"),
                    (frd_parser, "write_plasticity_report"), (frd_parser, "plastic_status"),
                    (clean_stress, "compute_clean_stress"), (clean_stress, "clean_stress_report"),
                    (clean_peeq, "compute_and_write_boundary_peeq"),
                    (equilibrium, "check_equilibrium"), (equilibrium, "equilibrium_failed"),
                    (equilibrium, "equilibrium_banner"),
                    (symmetry, "check_symmetry"), (symmetry, "symmetry_report"), (symmetry, "symmetry_failed"),
                    (symmetry, "symmetry_banner"),
                    (displacement_validation, "validate_bar_prescribed_displacement"),
                    (plastic_ld_validation, "validate_cantilever_plastic_large_deflection"),
                    (vtu_export, "frd_to_vtu"), (solve_status, "parse_sta"), (solve_status, "parse_cvg"),
                    (run_module, "_result_facts"), (run_module, "_report_after_run"), (run_module, "_write_report")]
        recorded += [(validation, name) for name in dir(validation) if name.startswith("validate_")]
        stand_ins = {}
        if static:
            # U5: the static twin's checks stand in (as in test_restart_gh142b1.stand_in_core), the
            # .sta reader stays REAL (the static gate is what U5 holds unchanged)
            def save_results(parsed, results_dir, **kwargs):
                run_layout.ensure_parent(run_layout.parsed_results_file(results_dir)).write_text(
                    "stand-in npz\n", encoding="utf-8")
            stand_ins = {"parse_frd": {}, "compute_clean_stress": None, "clean_stress_report": "clean: stand-in",
                         "_result_facts": None, "save_results": save_results, "build_summary": "summary: stand-in",
                         "check_equilibrium": "", "equilibrium_failed": False, "equilibrium_banner": None,
                         "symmetry_failed": False, "symmetry_banner": None, "yield_exceeded": False,
                         "yield_artefact": False, "yield_banner": None, "plastic_status": None,
                         "symmetry_report": "", "frd_to_vtu": None}
            recorded = [(m, n) for m, n in recorded if n not in ("parse_sta",)]
        patches = [
            mock.patch.object(mesh_run_state, "load_state",
                              return_value={"element_size": 5.0, "mesher_type": mesher}),
            mock.patch.object(run_module, "log_sweep_classification"),       # hex: no Gmsh child here
            mock.patch.object(mesh_state, "check_mesh_current", return_value=(True, "")),
            mock.patch.object(resource_policy, "preflight_for_run", return_value=preflight),
            mock.patch.object(pygccx_builder, "create_model", side_effect=create_model),
            mock.patch.object(pygccx_builder, "load_mesh_into_model"),
            mock.patch.object(pygccx_builder, "build_model", side_effect=build_model),
        ]
        for module, name in recorded:
            if name in stand_ins:
                value = stand_ins[name]
                patches.append(mock.patch.object(module, name, side_effect=value) if callable(value)
                               else mock.patch.object(module, name, return_value=value))
            else:
                patches.append(mock.patch.object(module, name, side_effect=recorder(name)))
        spy = mock.patch.object(solve_runner, "solve", wraps=solve_runner.solve)
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            seen["solve"] = stack.enter_context(spy)
            yield seen

    def start(self, run: str):
        """run.run as the process runs it (run.py's handlers): (exit code, exception, stdout, stderr)."""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code, exc = run_module._handled(
                lambda: run_module.run(self.project, run, export_vtu=True, quiet=True, report=False))
        return code, exc, out.getvalue(), err.getvalue()

    def files_under_results(self, run: str) -> list:
        res = self.results(run)
        return sorted(str(p.relative_to(res)) for p in res.rglob("*") if p.is_file())

    def summary(self, run: str) -> str:
        return run_layout.summary_file(run_layout.run_root(self.project, run)).read_text(encoding="utf-8")

    def marker(self, run: str) -> Path:
        return run_layout.solve_failed_file(self.results(run))


# --------------------------------------------------------------------------- U1
class ModalCompletes(_Base):
    def test_u1_mode_table_mode_shapes_summary_and_body(self):
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                run = f"m_{mesher}"
                solver = script_copying(self.root / f"solver_{mesher}", fixture_text(mesher, "dat"),
                                        fixture_text(mesher, "frd"))
                with self.modal_core(run, mesher, solver) as seen:
                    code, exc, out, err = self.start(run)
                self.assertEqual((code, exc), (EXIT_OF[mesher], None), err)
                self.assertEqual(seen["calls"], [])
                # the reference: the reader of G5.1.2.c on the fixture files themselves
                ref = modal_results.read_modal_result(FIXTURES / f"{mesher}_modal.dat",
                                                      FIXTURES / f"{mesher}_modal.frd")
                res = self.results(run)
                table = json.loads(run_layout.mode_table_file(res).read_text(encoding="utf-8"))
                self.assertEqual(sorted(table), ["asked", "columns", "effective_mass_total", "fraction_of_totals",
                                                 "modes", "notes", "range_hz", "total_mass", "units"])
                self.assertEqual(table["columns"], ["X", "Y", "Z", "RX", "RY", "RZ"])
                self.assertIn("PROVISIONAL", table["units"]["note"])
                self.assertEqual([m["mode"] for m in table["modes"]], list(ref.table.modes))
                for i, entry in enumerate(table["modes"]):
                    self.assertEqual(sorted(entry), ["effective_mass", "eigenvalue", "frequency_hz", "imaginary",
                                                     "mode", "participation", "rigid_body", "running_total",
                                                     "share_of_total"])
                    self.assertEqual(entry["eigenvalue"], float(ref.table.eigenvalue[i]))
                    self.assertEqual(entry["frequency_hz"], float(ref.table.frequency[i]))
                    self.assertEqual(entry["imaginary"], float(ref.table.imaginary[i]))
                    self.assertEqual(entry["participation"], [float(v) for v in ref.table.participation[i]])
                    self.assertEqual(entry["effective_mass"], [float(v) for v in ref.table.effective_mass[i]])
                    # G5.1.2.f: the share of each mode (tests/test_modal_table_g512f.py holds its values)
                    self.assertEqual(len(entry["share_of_total"]), 6)
                self.assertEqual(table["effective_mass_total"], [float(v) for v in ref.table.effective_mass_total])
                self.assertEqual(table["total_mass"], [float(v) for v in ref.table.total_mass])
                # values typed from the fixture text (not from the reader)
                if mesher == "tet":
                    self.assertEqual((table["modes"][0]["eigenvalue"], table["modes"][0]["frequency_hz"]),
                                     (10000.0, 15.91549))
                    self.assertEqual(table["fraction_of_totals"], [0.901, 0.4, 0.225, 0.45, 0.5, 0.872])
                else:
                    self.assertEqual((table["modes"][0]["frequency_hz"], table["modes"][0]["imaginary"]),
                                     (0.0, 0.001))
                    self.assertIsNone(table["fraction_of_totals"])
                # the mode shapes, read back with allow_pickle=False
                with np.load(run_layout.mode_shapes_file(res), allow_pickle=False) as stored:
                    self.assertEqual(sorted(stored.files), ["displacement", "frequency_hz", "modes", "node_ids"])
                    ids = np.sort(ref.shapes[0].node_ids)
                    self.assertTrue(np.array_equal(stored["node_ids"], ids))
                    self.assertTrue(np.array_equal(stored["modes"], np.asarray(ref.table.modes)))
                    self.assertTrue(np.array_equal(stored["frequency_hz"], ref.table.frequency))
                    self.assertEqual(stored["displacement"].shape, (len(ref.shapes), len(ids), 3))
                    for m, shape in enumerate(ref.shapes):
                        order = np.argsort(shape.node_ids)
                        self.assertTrue(np.array_equal(stored["displacement"][m], shape.displacement[order]))
                # the marker is gone; the summary (CRITIC_PLAN C-4)
                self.assertFalse(self.marker(run).exists())
                text = self.summary(run)
                self.assertIn(STATUS_OF[mesher], text)
                self.assertIn(f"Exit code   : {EXIT_OF[mesher]}", text)
                self.assertIn(MODES_LINE[mesher], text)
                self.assertIn(f"Mode table  : {run_layout.mode_table_file(res)}", text)
                self.assertIn("EQUILIBRIUM\n" + "-" * 70 + "\nnot applicable: modal run", text)
                self.assertIn("VALIDATION\n" + "-" * 70 + "\nnot applicable: modal run", text)
                self.assertIn("Analysis type : modal (frequency step), 3 modes asked", text)
                self.assertNotIn("no result was produced", text)
                self.assertNotIn("result trusted", text)
                # the deck was built from LISTS, as a modal run; the solve without the .sta gate
                self.assertEqual(len(seen["build"]), 1)
                build = seen["build"][0]
                self.assertIs(type(build["constraints"]), list)
                self.assertIs(type(build["loads"]), list)
                self.assertEqual(build["loads"], [])
                self.assertEqual(build["analysis"].type, "modal")
                kwargs = seen["solve"].call_args.kwargs
                self.assertEqual((kwargs["frequency_step"], kwargs["time_limit_s"], kwargs["memory_limit_bytes"]),
                                 (True, 123.0, BUDGET))

    def test_u1_the_json_body_and_the_status_word(self):
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                run = f"m_{mesher}"
                solver = script_copying(self.root / f"solver_{mesher}", fixture_text(mesher, "dat"),
                                        fixture_text(mesher, "frd"))
                with self.modal_core(run, mesher, solver), contextlib.redirect_stdout(io.StringIO()), \
                        contextlib.redirect_stderr(io.StringIO()):
                    body = run_module.json_body([str(self.project), run, "--json"])
                if mesher == "tet":
                    self.assertEqual((body["status"], body["exit_code"], body["message"]), ("ok", 0, ""), body)
                else:
                    self.assertEqual((body["status"], body["exit_code"]), ("untrusted", 2), body)
                self.assertIn(run_module.MODAL_REPORT_NOTE, self.summary(run))
                self.assertEqual(run_summary.STATUS_WORD[run_summary.STATUS_MODAL], "ok")


# --------------------------------------------------------------------------- U2 and U4
class ModalFails(_Base):
    def assert_failed(self, run: str, mesher: str, solver: Path, *words: str):
        with self.modal_core(run, mesher, solver) as seen:
            code, exc, out, err = self.start(run)
        self.assertEqual(code, 1, err)
        self.assertIsInstance(exc, PipelineError)
        self.assertNotIn("UNEXPECTED ERROR", err)
        self.assertEqual(seen["calls"], [])
        self.assertTrue(self.marker(run).is_file(), "the marker of a run not completed was removed")
        marker_text = self.marker(run).read_text(encoding="utf-8")
        for word in words:
            self.assertIn(word, str(exc))
            self.assertIn(word, marker_text)
        res = self.results(run)
        self.assertFalse(run_layout.mode_table_file(res).exists())
        self.assertFalse(run_layout.mode_shapes_file(res).exists())
        text = self.summary(run)
        self.assertIn("Status      : ERROR - run NOT completed", text)
        self.assertNotIn("Modes found", text)
        return str(exc)

    def case(self, mesher: str, name: str, dat, frd, **script):
        return script_copying(self.root / f"{name}_{mesher}", dat, frd, **script)

    def test_u2_no_eigenvalue_block(self):
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                dat = without_block(fixture_text(mesher, "dat"), "EIGENVALUEOUTPUT")
                self.assertNotIn("E I G E N V A L U E", dat)
                self.assert_failed(f"m_{mesher}", mesher, self.case(mesher, "noeig", dat, fixture_text(mesher, "frd")),
                                   "did not complete", "EIGENVALUE OUTPUT")

    def test_u2_fewer_mode_fields_than_table_rows(self):
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                frd = without_last_mode(fixture_text(mesher, "frd"))
                self.assert_failed(f"m_{mesher}", mesher, self.case(mesher, "fewer", fixture_text(mesher, "dat"), frd),
                                   "did not complete", "cannot be read as a complete modal result")

    def test_u2_an_error_line_in_the_dat(self):
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                dat = fixture_text(mesher, "dat") + " *ERROR in arpack: no convergence\n"
                self.assert_failed(f"m_{mesher}", mesher, self.case(mesher, "daterr", dat, fixture_text(mesher, "frd")),
                                   "did not complete", "*ERROR in arpack: no convergence")

    def test_u2_an_error_text_in_the_solver_output(self):
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                solver = self.case(mesher, "outerr", fixture_text(mesher, "dat"), fixture_text(mesher, "frd"),
                                   echo="*ERROR reading *FREQUENCY")
                self.assert_failed(f"m_{mesher}", mesher, solver, "reported '*ERROR' despite exiting cleanly")

    def test_u2_a_reader_error(self):
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                dat = without_participation_row(fixture_text(mesher, "dat"), 2)
                self.assert_failed(f"m_{mesher}", mesher, self.case(mesher, "reader", dat, fixture_text(mesher, "frd")),
                                   "did not complete", "PARTICIPATION FACTORS")

    def test_u2_the_solver_ends_with_status_7(self):
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                solver = self.case(mesher, "status7", fixture_text(mesher, "dat"), fixture_text(mesher, "frd"),
                                   status=7)
                self.assert_failed(f"m_{mesher}", mesher, solver, "exited with status 7")

    def test_u4_the_eigenvalue_block_cut_off(self):
        """The case that must fail: the .dat ends inside its eigenvalue table (after its first row)."""
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                dat = cut_in_eigenvalue_block(fixture_text(mesher, "dat"))
                self.assertEqual(dat.splitlines()[-1].split()[0], "1", dat[-80:])
                self.assertNotIn("P A R T I C I P A T I O N", dat)
                self.assert_failed(f"m_{mesher}", mesher, self.case(mesher, "cut", dat, fixture_text(mesher, "frd")),
                                   "did not complete")


# --------------------------------------------------------------------------- U3
class NoStaticCheck(_Base):
    def test_u3_nothing_static_runs_prints_or_is_written(self):
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                run = f"m_{mesher}"
                solver = script_copying(self.root / f"solver_{mesher}", fixture_text(mesher, "dat"),
                                        fixture_text(mesher, "frd"))
                with self.modal_core(run, mesher, solver) as seen:
                    code, exc, out, err = self.start(run)
                self.assertEqual(code, EXIT_OF[mesher], err)
                self.assertEqual(seen["calls"], [])
                said = (out + err).lower()
                for word in STATIC_WORDS:
                    self.assertNotIn(word, said)
                job = self.job(run)
                self.assertEqual(self.files_under_results(run), sorted([
                    "mode_shapes.npz", "mode_table.json", f"raw/{job}.dat", f"raw/{job}.frd", f"raw/{job}.inp",
                    f"raw/{job}_solver.log", f"raw/pipeline_{run}.log"]))
                self.assertEqual(run_layout.vtu_files(self.results(run)), [])


# --------------------------------------------------------------------------- U5
STA_ROW = f"  1  1  1  1  {cfg.STEP_TIME_PERIOD:.6E}  {cfg.STEP_TIME_PERIOD:.6E}  {cfg.STEP_TIME_PERIOD:.6E}\n"


def static_script(folder: Path, sta: bool) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    lines = ["#!/bin/sh", "echo 'stand-in frd' > \"$2.frd\""]
    if sta:
        row = folder / "row.sta"
        row.write_text(" SUMMARY OF JOB INFORMATION\n" + STA_ROW, encoding="utf-8")
        lines.append(f"cp '{row}' \"$2.sta\"")
    lines.append("exit 0")
    script = folder / "standin_ccx"
    script.write_text("\n".join(lines) + "\n", encoding="utf-8")
    script.chmod(0o755)
    return script


class StaticTwins(_Base):
    def test_u5_a_static_run_still_takes_the_static_path(self):
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                run = f"s_{mesher}"
                solver = static_script(self.root / f"static_{mesher}", sta=True)
                with self.modal_core(run, mesher, solver, static=True) as seen:
                    code, exc, out, err = self.start(run)
                self.assertEqual((code, exc), (0, None), err)
                job = self.job(run)
                self.assertEqual(self.files_under_results(run), sorted([
                    f"raw/{job}.frd", f"raw/{job}.inp", f"raw/{job}.sta", f"raw/{job}_solver.log",
                    "raw/parsed_results.npz", f"raw/pipeline_{run}.log"]))
                self.assertFalse(self.marker(run).exists())
                self.assertNotIn("frequency_step", seen["solve"].call_args.kwargs)
                self.assertIn("Status      : COMPLETED - result trusted", self.summary(run))

    def test_u5_the_static_sta_gate_is_unchanged(self):
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                run = f"s_{mesher}"
                solver = static_script(self.root / f"nosta_{mesher}", sta=False)
                with self.modal_core(run, mesher, solver, static=True):
                    code, exc, out, err = self.start(run)
                self.assertEqual(code, 1, err)
                self.assertIn("is missing or has no completed increments", str(exc))
                self.assertTrue(self.marker(run).is_file())


# --------------------------------------------------------------------------- round 2: C-1
HAND_EDITS = {"type static": 'ANALYSIS = {"type": "static"}\n', "ANALYSIS removed": ""}
MODAL_WORDS = ("15.915", "39.788", "95.49", "63.66")     # the fixture frequencies: never shown


class HandEditedBackToStatic(_Base):
    """CRITIC_WORK C-1 (round 2): a SOLVED modal run (stand-in solver, tet and hex) whose ANALYSIS
    is then edited by hand back to static (or removed) is refused by the one guard of G5.1.2.d at
    every door that calls it, because its results folder holds the modal result files: the view
    routes, view-picture, the report, open-report, reaction, converge and check. No result reader,
    lock, mesh build or solve is reached, nothing is shown, the run folder is byte-identical."""

    def solved_then_edited(self, mesher: str, edit: str) -> str:
        run = f"m_{mesher}"
        config = run_layout.config_file(run_layout.run_root(self.project, run))
        config.write_text(MODAL_TEXT, encoding="utf-8")
        solver = script_copying(self.root / f"solver_{mesher}", fixture_text(mesher, "dat"),
                                fixture_text(mesher, "frd"))
        with self.modal_core(run, mesher, solver):
            code, exc, out, err = self.start(run)
        self.assertEqual((code, exc), (EXIT_OF[mesher], None), err)
        self.assertTrue(run_layout.mode_table_file(self.results(run)).is_file())
        config.write_text(MODAL_TEXT.replace('ANALYSIS = {"type": "modal", "modes": 3}\n', edit),
                          encoding="utf-8")
        from solving import analysis_options as ao
        self.assertEqual(ao.run_analysis_type(run_layout.run_root(self.project, run)), "static")
        return run

    def listing(self, run: str) -> dict:
        folder = run_layout.run_root(self.project, run)
        return {str(p.relative_to(folder)): (p.read_bytes() if p.is_file() else None)
                for p in sorted(folder.rglob("*"))}

    @contextlib.contextmanager
    def blocked(self, calls: list):
        """Every step a door takes after the guard, replaced by a recorder that fails."""
        import cli
        import view
        from postprocessing import frd_parser
        from tagging import run_record
        from tools import check_solver_determinism as tool
        from tools import reaction_probe
        from viewing import report_writer, vtu_export
        from core import run_job, run_lock

        def stop(name):
            def recorder(*args, **kwargs):
                calls.append(name)
                raise AssertionError(f"{name} was reached after the guard")
            return recorder

        targets = [(vtu_export, "find_vtu"), (vtu_export, "frd_to_vtu"), (view, "find_frd"),
                   (frd_parser, "parse_frd"), (report_writer, "build_report"), (report_writer, "write_report"),
                   (run_job, "clear_ended"), (run_lock, "held"), (run_lock, "take"),
                   (cli, "_vtu_field_choices"), (cli, "_ensure_vtu"), (cli, "_increment_choices"),
                   (np, "load"), (run_record, "not_completed_first_line"), (run_record, "not_completed_text"),
                   (reaction_probe, "load_config_module"), (tool, "check_solver_available"),
                   (tool, "_solve_once"), (run_module, "run")]
        with contextlib.ExitStack() as stack:
            for owner, name in targets:
                stack.enter_context(mock.patch.object(owner, name, stop(f"{owner.__name__}.{name}")))
            for name in ("tools.mesh_menu.build_run_mesh", "tools.mesh_menu.build_run_hex_mesh",
                         "meshing.mesh_sizing.hex_geometry", "meshing.mesh_state.current_fingerprint_for_run"):
                stack.enter_context(mock.patch(name, stop(name)))
            stack.enter_context(mock.patch.object(cli, "PROJECTS_DIR", self.root / "projects"))
            yield

    def door(self, run: str, call):
        """call() with every later step blocked and stdout/stderr captured: (value or the
        PipelineError, the text printed; self.stdout keeps stdout alone). The run folder is
        byte-identical, nothing was reached."""
        before, calls = self.listing(run), []
        out, err = io.StringIO(), io.StringIO()
        with self.blocked(calls), mock.patch("sys.stdout", out), mock.patch("sys.stderr", err):
            try:
                value = call()
            except PipelineError as fault:
                value = fault
        self.assertEqual(calls, [], "a step after the guard was reached")
        self.assertEqual(self.listing(run), before, "a file of the run folder was written")
        self.stdout = out.getvalue()
        return value, out.getvalue() + err.getvalue()

    def assert_line(self, text, run: str, door: str) -> None:
        flat = " ".join(str(text).split())
        self.assertIn(f"Run {self.project.name}/{run}: its results are modal (", flat)
        self.assertIn(str(run_layout.mode_table_file(self.results(run))), flat)
        self.assertIn(" ".join(door.split()), flat)
        self.assertIn("whatever the run's run_config.py says now", flat)
        self.assertIn("Nothing was read, opened or written.", flat)
        self.assert_nothing_shown(text)

    def assert_nothing_shown(self, text) -> None:
        for word in MODAL_WORDS:
            self.assertNotIn(word, str(text), "a modal result value was shown")
        self.assertNotRegex(str(text), r"(?i)increment \d+ of \d+")

    def test_c1_every_door_refuses_the_modal_result(self):
        import cli
        import view
        from solving import analysis_options as ao
        from tools import check_solver_determinism as tool
        from tools import convergence, reaction_probe

        routes = ((("--results",), view.DOOR_RESULTS), (("--results", "--report-only"), view.DOOR_REPORT),
                  (("--results", "--field", "U", "--increment", "2"), view.DOOR_RESULTS),
                  (("--report",), view.DOOR_REPORT), (("--report", "--fields", "U", "--no-open"), view.DOOR_REPORT),
                  (("--paraview",), view.DOOR_PARAVIEW), (("--export-vtu",), view.DOOR_EXPORT_VTU))
        project = str(self.project)
        for mesher in MESHERS:
            for form, edit in HAND_EDITS.items():
                run = self.solved_then_edited(mesher, edit)
                with self.subTest(mesher=mesher, form=form, door="view routes"):
                    shot = self.root / f"shot_{run}.png"
                    for words, door in (*routes, (("--results", "--screenshot", str(shot)), view.DOOR_SCREENSHOT)):
                        fault, text = self.door(run, lambda: view.main([project, run, *words]))
                        self.assertIsInstance(fault, ao.NotStaticRun, (words, fault))
                        self.assert_line(fault, run, door)
                        self.assert_nothing_shown(text)
                    self.assertFalse(shot.exists())
                with self.subTest(mesher=mesher, form=form, door="report --json"):
                    body, text = self.door(run, lambda: view.json_body([project, run, "--report"]))
                    self.assertEqual((body["status"], body["exit_code"], body["report_path"]), ("not_static", 1, None))
                    self.assert_line(body["message"], run, view.DOOR_REPORT)
                with self.subTest(mesher=mesher, form=form, door="view-picture"):
                    body, text = self.door(run, lambda: view.json_picture_body(
                        [project, run, "--results", "--field", "U", "--picture"]))
                    self.assertEqual((body["status"], body["exit_code"], body["picture_path"]), ("not_static", 1, None))
                    self.assert_line(body["message"], run, view.DOOR_PICTURE)
                with self.subTest(mesher=mesher, form=form, door="open-report"):
                    opened = []
                    value, text = self.door(run, lambda: cli.open_saved_report(self.project.name, run,
                                                                               opener=opened.append))
                    self.assertIsNone(value)
                    self.assert_line(text, run, cli.DOOR_OPEN_REPORT)
                    code, text = self.door(run, lambda: cli.open_report_command(self.project.name, run, []))
                    self.assertEqual(code, 1)
                    self.assert_line(text, run, cli.DOOR_OPEN_REPORT)
                    self.assertEqual(opened, [])
                with self.subTest(mesher=mesher, form=form, door="reaction"):
                    code, text = self.door(run, lambda: reaction_probe.main([project, run, "FIXED_END", "--json"]))
                    body = json.loads(self.stdout)
                    self.assertEqual((code, body["status"], body["reason"]), (1, "refused", "not_static"))
                    self.assertNotIn("force", body)
                    self.assert_line(body["message"], run, reaction_probe.DOOR_REACTION)
                with self.subTest(mesher=mesher, form=form, door="converge"):
                    body, text = self.door(run, lambda: convergence._study_body(
                        [project, run, "--sizes", "6,5", "--json"]))
                    self.assertEqual((body["status"], body["exit_code"]), ("refused", 1))
                    self.assert_line(body["message"], run, convergence.DOOR_CONVERGE)
                    fault, text = self.door(run, lambda: convergence.run_convergence_study(self.project, run, [6.0, 5.0]))
                    self.assertIsInstance(fault, convergence.StudyRefused, fault)
                    self.assert_line(fault, run, convergence.DOOR_CONVERGE)
                    self.assertFalse(run_layout.studies_dir(run_layout.run_root(self.project, run)).exists())
                with self.subTest(mesher=mesher, form=form, door="check"):
                    code, text = self.door(run, lambda: tool.main([project, run, "--trials", "2", "--json"]))
                    body = json.loads(self.stdout)
                    self.assertEqual((code, body["status"], body["solves_run"]), (1, "not_static", 0))
                    self.assert_line(body["message"], run, tool.DOOR_CHECK)
                    self.assert_nothing_shown(text)
                    fault, text = self.door(run, lambda: tool.main([project, run, "--trials", "2"]))
                    self.assertIsInstance(fault, ao.NotStaticRun, fault)
                    self.assert_line(fault, run, tool.DOOR_CHECK)

    def test_c1_the_guard_itself(self):
        """The guard on the solved run: refused with the line of the result files while ANALYSIS is
        modal, static, removed or unreadable; once the modal files are gone, the file of now is
        read again (static passes, modal gets the line of G5.1.2.d)."""
        from solving import analysis_options as ao
        for mesher in MESHERS:
            with self.subTest(mesher=mesher):
                run = self.solved_then_edited(mesher, "")
                folder = run_layout.run_root(self.project, run)
                config = run_layout.config_file(folder)
                for text in (MODAL_TEXT, STATIC_TEXT, "ANALYSIS = (\n"):
                    config.write_text(text, encoding="utf-8")
                    with self.assertRaises(ao.NotStaticRun) as caught:
                        ao.refuse_unless_static(folder, "the door", "p/r")
                    self.assertEqual(str(caught.exception), ao.modal_results_line(
                        "p/r", run_layout.mode_table_file(self.results(run)), "the door"))
                run_layout.mode_table_file(self.results(run)).unlink()
                self.assertEqual(ao.modal_result_file(folder), run_layout.mode_shapes_file(self.results(run)))
                run_layout.mode_shapes_file(self.results(run)).unlink()
                self.assertIsNone(ao.modal_result_file(folder))
                config.write_text(STATIC_TEXT, encoding="utf-8")
                self.assertIsNone(ao.refuse_unless_static(folder, "the door", "p/r"))
                config.write_text(MODAL_TEXT, encoding="utf-8")
                with self.assertRaises(ao.NotStaticRun) as caught:
                    ao.refuse_unless_static(folder, "the door", "p/r")
                self.assertEqual(str(caught.exception), ao.not_static_line("p/r", "modal", "the door"))


# --------------------------------------------------------------------------- the stored form, unit level
class StoredForm(unittest.TestCase):
    def test_a_mode_whose_node_ids_differ_is_refused(self):
        ref = modal_results.read_modal_result(FIXTURES / "tet_modal.dat", FIXTURES / "tet_modal.frd")
        ref.shapes[1].node_ids = ref.shapes[1].node_ids + 1000
        with self.assertRaises(PipelineError) as caught:
            run_module.mode_shapes(ref)
        self.assertIn("does not carry the node ids", str(caught.exception))

    def test_the_layout_names(self):
        res = Path("/w/p/runs/r/results")
        self.assertEqual(run_layout.mode_table_file(res), res / "mode_table.json")
        self.assertEqual(run_layout.mode_shapes_file(res), res / "mode_shapes.npz")
        self.assertNotEqual(run_layout.mode_shapes_file(res).name, run_layout.parsed_results_file(res).name)


if __name__ == "__main__":
    unittest.main()
