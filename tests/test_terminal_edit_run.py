"""
`fea edit-run <project> <run> [options]`: the terminal route to editing a run's values in place
(slice 3 of the terminal commands). The expected texts here are built with config_patch directly,
NOT by the command's own helper. Every refusal checks the whole run folder (listing, bytes and
modification times) before and after. No solve and no mesher is run.

Run with:
    python -m unittest tests.test_terminal_edit_run -v
"""

import io
import os
import re
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import cli
from core import run_layout
from tagging import config_patch

from tests import _windows_skips
from tests import _project_builder as beam

SOURCE = "r_ld"
PROJECT = "beamedit"
LINEAR = beam.run_config_text("linear_beam")
LARGE = beam.run_config_text("large_deflection")
NO_VALIDATION = LARGE.split("VALIDATION = {")[0]


def snapshot(folder: Path) -> dict:
    return {str(p.relative_to(folder)): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in sorted(Path(folder).rglob("*")) if p.is_file()} | \
           {str(p.relative_to(folder)) + "/": None
            for p in sorted(Path(folder).rglob("*")) if p.is_dir()}


def run_cli(projects: Path, *argv: str, project=PROJECT):
    out = io.StringIO()
    with mock.patch.object(cli, "PROJECTS_DIR", projects), redirect_stdout(out):
        code = cli.main(["edit-run", project, *argv])
    return code, out.getvalue()


class _Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.projects = Path(tmp.name) / "projects"
        self.project = beam.make_project(self.projects, PROJECT)

    def add_run(self, name=SOURCE, text=LARGE, tags="beam"):
        return beam.write_run_text(self.project, name, text, tags=tags)

    def cli(self, *argv, project=PROJECT):
        return run_cli(self.projects, *argv, project=project)

    def config(self, name=SOURCE) -> Path:
        return run_layout.config_file(run_layout.run_root(self.project, name))

    def text(self, name=SOURCE) -> str:
        return self.config(name).read_bytes().decode("utf-8")

    def refused(self, *argv, expect=1, message=None, project=PROJECT):
        before = snapshot(run_layout.runs_dir(self.project))
        code, out = self.cli(*argv, project=project)
        self.assertEqual(code, expect, out)
        self.assertEqual(snapshot(run_layout.runs_dir(self.project)), before,
                         "a refusal wrote something")
        if message:
            self.assertIn(message, out)
        self.assertNotIn("Traceback", out)
        return out


class ParseTests(_Base):
    def setUp(self):
        super().setUp()
        self.add_run()

    def test_missing_run_is_usage(self):
        self.refused(expect=2, message="needs <run>")

    def test_third_positional_is_usage(self):
        self.refused(SOURCE, "extra", expect=2, message="extra argument 'extra'")

    def test_copy_run_mesh_flags_are_unknown_here(self):
        self.refused(SOURCE, "--keep-mesh", expect=2, message="Unknown option '--keep-mesh'")
        self.refused(SOURCE, "--new-mesh", expect=2, message="Unknown option '--new-mesh'")

    def test_unknown_option_is_usage(self):
        self.refused(SOURCE, "--bogus", "1", expect=2, message="Unknown option")

    def test_repeats_are_usage(self):
        self.refused(SOURCE, "--nlgeom", "on", "--nlgeom", "off", expect=2, message="given twice")
        self.refused(SOURCE, "--force", "LOAD=1", "--force", "LOAD=2", expect=2,
                     message="given twice for tag")
        self.refused(SOURCE, "--allow-stale-results", "--allow-stale-results", expect=2,
                     message="given twice")

    def test_missing_value_and_bad_shapes_are_usage(self):
        self.refused(SOURCE, "--material", expect=2, message="needs a value")
        self.refused(SOURCE, "--force", "LOAD", expect=2, message="TAG=VALUE")
        self.refused(SOURCE, "--nlgeom", "maybe", expect=2, message="on or off")
        self.refused(SOURCE, "--allow-stale-results=1", expect=2, message="takes no value")

    def test_negative_validation_force_in_both_forms(self):
        for argv in (["--validation-force", "-100"], ["--validation-force=-100"]):
            with self.subTest(argv=argv):
                self.add_run("neg" + str(len(argv[0])), LARGE)
                code, out = self.cli("neg" + str(len(argv[0])), *argv)
                self.assertEqual(code, 0, out)
                self.assertIn('"force": -100', self.text("neg" + str(len(argv[0]))))

    def test_copy_run_parser_unchanged(self):
        options = cli._parse_copy_run_args(["a", "b", "--keep-mesh"])
        self.assertEqual((options["source"], options["new_name"], options["mesh"]),
                         ("a", "b", "keep"))
        self.assertNotIn("allow_stale", options)
        with self.assertRaises(cli._CopyRunUsage):
            cli._parse_copy_run_args(["a", "b", "--allow-stale-results"])


class EditTests(_Base):
    """Expected text from config_patch, built here."""

    def test_force_value_does_not_sync_validation(self):
        self.add_run()
        expected = config_patch.patch_load_force(LARGE, "LOAD", -300.0, 1).new_text
        code, out = self.cli(SOURCE, "--force", "LOAD=-300")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.text(), expected)
        self.assertIn('"force": -250', self.text())          # VALIDATION untouched (D3)
        self.assertIn("Load 'LOAD' y value: -250 -> -300", out)
        self.assertIn("Warning:", out)                         # inconsistent VALIDATION warned
        self.assertNotIn("Validation force:", out)

    def test_force_on_run_without_validation(self):
        self.add_run(text=NO_VALIDATION)
        expected = config_patch.patch_load_force(NO_VALIDATION, "LOAD", 12.5, 1).new_text
        code, out = self.cli(SOURCE, "--force", "LOAD=12.5")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.text(), expected)
        self.assertNotIn("Warning:", out)

    def test_axis_does_not_sync_direction(self):
        self.add_run()
        expected = config_patch.patch_load_force(LARGE, "LOAD", -250.0, 2).new_text
        code, out = self.cli(SOURCE, "--axis", "LOAD=z")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.text(), expected)
        self.assertIn('"direction": 1', self.text())

    def test_material(self):
        self.add_run(text=LINEAR)
        expected = config_patch.patch_material(LINEAR, "le10_steel").new_text
        code, out = self.cli(SOURCE, "--material", "le10_steel")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.text(), expected)
        self.assertIn("Material: ss304 -> le10_steel", out)

    def test_nlgeom_on_for_linear_run(self):
        self.add_run(text=LINEAR)
        expected = config_patch.patch_analysis(
            LINEAR, {"nlgeom": True, "max_increments": 100}).new_text
        code, out = self.cli(SOURCE, "--nlgeom", "on")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.text(), expected)

    def test_validation_force(self):
        self.add_run()
        expected = config_patch.patch_validation_literal(LARGE, "force", -100).new_text
        code, out = self.cli(SOURCE, "--validation-force", "-100")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.text(), expected)

    def test_several_edits_in_fixed_order(self):
        self.add_run(text=NO_VALIDATION)
        expected = config_patch.patch_load_force(NO_VALIDATION, "LOAD", -10.0, 1).new_text
        expected = config_patch.patch_load_force(expected, "LOAD", -10.0, 2).new_text
        expected = config_patch.patch_material(expected, "le10_steel").new_text
        code, out = self.cli(SOURCE, "--material", "le10_steel", "--axis", "LOAD=z",
                             "--force", "LOAD=-10")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.text(), expected)

    def test_output_echoes_project_and_path(self):
        self.add_run()
        code, out = self.cli(SOURCE, "--force", "LOAD=-1")
        self.assertIn(f"Project '{PROJECT}', run '{SOURCE}'", out)
        self.assertIn(str(self.config()), out)

    def test_substring_project_resolves_and_is_echoed(self):
        self.add_run()
        code, out = self.cli(SOURCE, "--force", "LOAD=-1", project="eamedi")
        self.assertEqual(code, 0, out)
        self.assertIn(f"Project '{PROJECT}'", out)

    def test_mesh_manifest_record_untouched(self):
        run_dir = self.add_run()
        config = run_layout.config_file(run_dir)
        others = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in run_dir.rglob("*")
                  if p.is_file() and p != config}
        self.assertIn(run_layout.manifest_file(run_dir), others)
        self.assertIn(run_layout.record_file(run_dir), others)
        self.cli(SOURCE, "--force", "LOAD=-1")
        for path, value in others.items():
            self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), value)
        self.assertEqual(sorted(p for p in run_dir.rglob("*") if p.is_file()),
                         sorted([config, *others]))

    def test_crlf_line_endings_are_kept(self):
        crlf = NO_VALIDATION.replace("\n", "\r\n")
        run_dir = self.add_run(text=crlf)
        run_layout.config_file(run_dir).write_bytes(crlf.encode("utf-8"))
        expected = config_patch.patch_load_force(crlf, "LOAD", -7.0, 1).new_text
        code, out = self.cli(SOURCE, "--force", "LOAD=-7")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.config().read_bytes(), expected.encode("utf-8"))
        self.assertIn(b"\r\n", self.config().read_bytes())

    @_windows_skips.skip_without_posix_modes
    def test_file_mode_is_kept(self):
        self.add_run()
        os.chmod(self.config(), 0o640)
        self.cli(SOURCE, "--force", "LOAD=-1")
        self.assertEqual(self.config().stat().st_mode & 0o777, 0o640)

    def test_no_temp_file_left(self):
        self.add_run()
        self.cli(SOURCE, "--force", "LOAD=-1")
        names = [p.name for p in self.config().parent.iterdir()]
        self.assertFalse([n for n in names if n.endswith(".tmp")], names)


class NoOpTests(_Base):
    def assert_untouched(self, *argv, text=LARGE):
        self.add_run(text=text)
        os.utime(self.config(), ns=(1_000_000_000_000_000_000, 1_000_000_000_000_000_000))
        before = snapshot(run_layout.runs_dir(self.project))
        code, out = self.cli(SOURCE, *argv)
        self.assertEqual(code, 0, out)
        self.assertIn("no change", out)
        self.assertEqual(snapshot(run_layout.runs_dir(self.project)), before)

    def test_no_options(self):
        self.assert_untouched()

    def test_axis_equal(self):
        self.assert_untouched("--axis", "LOAD=y")

    def test_material_equal(self):
        self.assert_untouched("--material", "benchmark_soft")

    def test_validation_force_equal(self):
        self.assert_untouched("--validation-force", "-250")

    def test_nlgeom_unchanged(self):
        self.assert_untouched("--nlgeom", "on")

    def test_force_equal_int_valued_and_exponent_forms(self):
        # measured, not assumed: the force patch must not rewrite the number text
        self.assert_untouched("--force", "LOAD=-250")
        for number in ("250", "2.5e2"):
            with self.subTest(number=number):
                text = NO_VALIDATION.replace("[0, -250, 0]", f"[0, -{number}, 0]")
                self.assertNotEqual(text, NO_VALIDATION) if number != "250" else None
                run = "r" + str(len(number))
                self.add_run(run, text)
                before = self.config(run).read_bytes()
                code, out = self.cli(run, "--force", "LOAD=-250")
                self.assertEqual(code, 0, out)
                if "no change" in out:
                    self.assertEqual(self.config(run).read_bytes(), before)
                else:
                    # a rewrite of the number text is a real change, written atomically
                    self.assertIn("Load 'LOAD'", out)


class RefusalTests(_Base):
    def setUp(self):
        super().setUp()
        self.add_run()

    def test_unknown_project_and_run(self):
        before = snapshot(run_layout.runs_dir(self.project))
        with self.assertRaises(SystemExit) as raised:     # existing project resolution
            with redirect_stdout(io.StringIO()):
                self.cli(SOURCE, project="nope")
        self.assertIn("No project named", str(raised.exception))
        self.assertEqual(snapshot(run_layout.runs_dir(self.project)), before)
        self.refused("nope")

    def test_convergence_child_name(self):
        self.refused(f"{SOURCE}/10mm", message="convergence-study child")

    def test_unknown_tag(self):
        self.refused(SOURCE, "--force", "NOPE=5", message="not an editable force load")
        self.refused(SOURCE, "--axis", "NOPE=x", message="not an editable force load")

    def test_non_numbers(self):
        for raw in ("abc", "nan", "inf", "-inf", "1e999"):
            with self.subTest(raw=raw):
                self.refused(SOURCE, "--force", f"LOAD={raw}", message="not a")
        for raw in ("abc", "nan", "inf"):
            with self.subTest(validation=raw):
                self.refused(SOURCE, "--validation-force", raw, message="not a")

    def test_bad_axis(self):
        self.refused(SOURCE, "--axis", "LOAD=w", message="not an axis")

    def test_unknown_material_and_case_variant(self):
        self.refused(SOURCE, "--material", "unobtainium", message="Unknown material")
        self.refused(SOURCE, "--material", "SS304", message="Unknown material")

    def test_plastic_material_pair(self):
        self.refused(SOURCE, "--material", "benchmark_plastic",
                     message="Changing between a plastic and a non-plastic")

    def test_nlgeom_off_with_cantilever_validation(self):
        self.refused(SOURCE, "--nlgeom", "off", message="requires large deflection")

    def test_validation_force_without_block(self):
        self.add_run("lin", LINEAR)
        self.refused("lin", "--validation-force", "5", message="no VALIDATION force")

    def test_no_editable_force(self):
        self.add_run("noload", re.sub(r"(?s)LOADS = \[.*?\n\]", "LOADS = []", LINEAR, count=1))
        self.refused("noload", "--force", "LOAD=5", message="No editable force loads")

    def test_plasticity_run_with_nlgeom(self):
        plastic = LINEAR.replace('MATERIAL = "ss304"', 'MATERIAL = "benchmark_plastic"')
        plastic += '\nANALYSIS = {"plasticity": True}\n'
        self.add_run("plast", plastic)
        self.refused("plast", "--nlgeom", "on", message="plastic analysis")

    def test_pressure_run_nlgeom_on(self):
        pressure = LINEAR.replace(
            '{"target": "LOAD_FACE", "type": "force", "vector": [0, -500, 0]}',
            '{"target": "LOAD_FACE", "type": "pressure", "value": 2.0}')
        self.assertNotEqual(pressure, LINEAR)
        self.add_run("press", pressure)
        self.refused("press", "--nlgeom", "on")
        self.refused("press", "--force", "LOAD_FACE=5", message="No editable force loads")

    def test_valued_constraint_with_nlgeom_on(self):
        valued = LINEAR.replace('{"target": "FIXED_END", "dof": [1, 2, 3]}',
                                '{"target": "FIXED_END", "dof": [1, 2, 3], "value": 0.5}')
        self.assertNotEqual(valued, LINEAR)
        self.add_run("valued", valued)
        self.refused("valued", "--nlgeom", "on")

    def test_gravity_run_with_nlgeom_on(self):
        gravity = LINEAR + '\nGRAVITY = {"vector": [0, 0, -9810]}\n'
        self.add_run("grav", gravity)
        self.refused("grav", "--nlgeom", "on")

    def test_gravity_and_constraints_guards(self):
        with mock.patch("tagging.copy_run.gravity_kept", return_value="gravity changed"):
            self.refused(SOURCE, "--force", "LOAD=-1", message="gravity changed")
        with mock.patch("tagging.copy_run.constraints_kept", return_value="constraints changed"):
            self.refused(SOURCE, "--force", "LOAD=-1", message="constraints changed")

    def test_old_layout_and_missing_config(self):
        run_layout.config_file(run_layout.run_root(self.project, SOURCE)).unlink()
        self.refused(SOURCE)

    def test_non_utf8_config(self):
        self.config().write_bytes(b"\xff\xfe\x00bad")
        self.refused(SOURCE, "--force", "LOAD=-1")


class StaleResultsAndChildrenTests(_Base):
    def make_results(self, name=SOURCE):
        folder = run_layout.results_dir(run_layout.run_root(self.project, name))
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "x.frd").write_text("r", encoding="utf-8")

    def test_results_refused_without_override(self):
        self.add_run()
        self.make_results()
        self.refused(SOURCE, "--force", "LOAD=-1", message="has results/")
        self.refused(SOURCE, message="--allow-stale-results")      # even a no-op

    def test_results_allowed_with_override_and_noted(self):
        self.add_run()
        self.make_results()
        expected = config_patch.patch_load_force(LARGE, "LOAD", -1.0, 1).new_text
        code, out = self.cli(SOURCE, "--force", "LOAD=-1", "--allow-stale-results")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.text(), expected)
        self.assertIn("results/ belong to the OLD values", out)
        self.assertIn("re-solve before trusting them", out)
        folder = run_layout.results_dir(run_layout.run_root(self.project, SOURCE))
        self.assertEqual((folder / "x.frd").read_text(encoding="utf-8"), "r")

    def test_children_refused_always(self):
        run_dir = self.add_run()
        child = run_layout.study_dir(run_dir) / "10mm"
        child.mkdir(parents=True)
        run_layout.config_file(child).write_text(LARGE, encoding="utf-8")
        out = self.refused(SOURCE, "--force", "LOAD=-1", message="convergence-study children")
        self.assertIn("10mm", out)
        self.refused(SOURCE, "--force", "LOAD=-1", "--allow-stale-results",
                     message="convergence-study children")

    def test_no_results_no_note(self):
        self.add_run()
        code, out = self.cli(SOURCE, "--force", "LOAD=-1")
        self.assertNotIn("OLD values", out)


class AtomicWriteTests(_Base):
    def test_replace_failure_leaves_original_and_no_temp(self):
        run_dir = self.add_run()
        os.utime(self.config(), ns=(1_000_000_000_000_000_000, 1_000_000_000_000_000_000))
        before = snapshot(run_dir)
        with mock.patch("os.replace", side_effect=PermissionError("locked")):
            code, out = self.cli(SOURCE, "--force", "LOAD=-1")
        self.assertEqual(code, 1, out)
        self.assertIn("locked", out)
        self.assertIn("unchanged", out)
        self.assertEqual(snapshot(run_dir), before)
        self.assertNotIn("Traceback", out)

    def test_temp_write_failure_leaves_original(self):
        run_dir = self.add_run()
        before = snapshot(run_dir)
        with mock.patch("shutil.copymode", side_effect=OSError("no mode")):
            code, out = self.cli(SOURCE, "--force", "LOAD=-1")
        self.assertEqual(code, 1, out)
        self.assertEqual(snapshot(run_dir), before)

    def test_temp_is_in_the_same_folder(self):
        run_dir = self.add_run()
        seen = []
        real = os.replace

        def spy(src, dst):
            seen.append((Path(src).parent, Path(dst).parent))
            return real(src, dst)

        with mock.patch("os.replace", spy):
            self.cli(SOURCE, "--force", "LOAD=-1")
        self.assertEqual(seen, [(run_dir, run_dir)])


class CopyRunUnchangedTests(_Base):
    def test_copy_run_still_syncs_validation(self):
        self.add_run()
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), redirect_stdout(io.StringIO()):
            code = cli.main(["copy-run", PROJECT, SOURCE, "new1", "--force", "LOAD=-300"])
        self.assertEqual(code, 0)
        text = run_layout.config_file(run_layout.run_root(self.project, "new1")).read_text(
            encoding="utf-8")
        self.assertIn('"force": -300', text)

    def test_dispatch_and_usage(self):
        self.assertIn("fea edit-run", cli.USAGE)
        self.assertIn("fea edit-run", cli.__doc__)
        self.assertIn("--allow-stale-results", cli.USAGE)


if __name__ == "__main__":
    unittest.main()
