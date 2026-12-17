"""
`fea copy-run <project> <source_run> <new_name> [options]`: the terminal route to the menu's
"Copy a run" (slice 2 of the terminal commands). The edits are options; the command shares
tagging/copy_run.py and tagging/config_patch.py with the menu and duplicates only the
sequencing of the edit steps (the menu is untouched), so the PARITY tests drive the real
cli.copy_run_menu with scripted answers on a second scratch copy of the same project and
compare the files byte for byte. Every refusal has its own test and checks the runs folder
listing before and after. No solve and no mesher is run.

Run with:
    python -m unittest tests.test_terminal_copy_run -v
"""

import io
import json
import re
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import cli
from core import run_layout
from core.materials import material_loader
from tagging import run_record

from tests import _project_builder as beam
from tests._scripted import typed

SOURCE = "r_ld"
PROJECT = "beamcopy"
LINEAR = beam.run_config_text("linear_beam")
LARGE = beam.run_config_text("large_deflection")


def listing(folder: Path) -> list[str]:
    return sorted(str(p.relative_to(folder)) for p in Path(folder).rglob("*"))


def runs_listing(project: Path) -> list[str]:
    return listing(run_layout.runs_dir(project))


def run_cli(projects: Path, *argv: str):
    out = io.StringIO()
    with mock.patch.object(cli, "PROJECTS_DIR", projects), redirect_stdout(out):
        code = cli.main(["copy-run", PROJECT, *argv])
    return code, out.getvalue()


class _Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.projects = Path(tmp.name) / "projects"
        self.project = beam.make_project(self.projects, PROJECT)

    def add_run(self, name=SOURCE, text=LARGE, mesh=False, tags="beam"):
        run_dir = beam.write_run_text(self.project, name, text, tags=tags)
        if mesh:
            run_layout.mesh_dir(run_dir).mkdir(parents=True, exist_ok=True)
            for path in run_layout.mesh_files(run_dir):
                path.write_text("mesh " + path.name, encoding="utf-8")
        return run_dir

    def cli(self, *argv):
        return run_cli(self.projects, *argv)

    def new_dir(self, name="new1"):
        return run_layout.run_root(self.project, name)

    def new_text(self, name="new1"):
        return run_layout.config_file(self.new_dir(name)).read_text(encoding="utf-8")

    def refused(self, *argv, expect=1, message=None):
        before = runs_listing(self.project)
        code, out = self.cli(*argv)
        self.assertEqual(code, expect, out)
        self.assertEqual(runs_listing(self.project), before, "a refusal wrote something")
        if message:
            self.assertIn(message, out)
        self.assertNotIn("Traceback", out)
        return out


class ParseTests(_Base):
    def setUp(self):
        super().setUp()
        self.add_run()

    def test_missing_new_name_is_usage(self):
        self.refused(SOURCE, expect=2, message="needs <source_run> and <new_name>")

    def test_no_positionals_is_usage(self):
        self.refused(expect=2)

    def test_extra_positional_is_usage(self):
        self.refused(SOURCE, "a", "b", expect=2, message="extra argument 'b'")

    def test_unknown_option_is_usage(self):
        self.refused(SOURCE, "a", "--bogus", "1", expect=2, message="Unknown option '--bogus'")

    def test_missing_value_is_usage(self):
        self.refused(SOURCE, "a", "--material", expect=2, message="needs a value")

    def test_bad_force_shape_is_usage(self):
        self.refused(SOURCE, "a", "--force", "LOAD", expect=2, message="TAG=VALUE")

    def test_repeated_option_is_usage(self):
        self.refused(SOURCE, "a", "--nlgeom", "on", "--nlgeom", "off", expect=2,
                     message="given twice")

    def test_same_tag_twice_is_usage(self):
        self.refused(SOURCE, "a", "--force", "LOAD=1", "--force", "LOAD=2", expect=2,
                     message="given twice for tag 'LOAD'")

    def test_both_mesh_flags_are_usage(self):
        self.refused(SOURCE, "a", "--keep-mesh", "--new-mesh", expect=2, message="cannot be combined")

    def test_nlgeom_value_is_usage(self):
        self.refused(SOURCE, "a", "--nlgeom", "maybe", expect=2, message="on or off")

    def test_negative_validation_force_in_both_forms(self):
        for argv in (["--validation-force", "-100"], ["--validation-force=-100"]):
            with self.subTest(argv=argv):
                code, out = self.cli(SOURCE, "neg", *argv)
                self.assertEqual(code, 0, out)
                self.assertIn('"force": -100', self.new_text("neg"))
                shutil.rmtree(self.new_dir("neg"))


class RefusalTests(_Base):
    def setUp(self):
        super().setUp()
        self.add_run()

    def test_bad_name(self):
        self.refused(SOURCE, "bad name!", message="cannot be used as a run name")

    def test_existing_name_and_case_twin(self):
        self.refused(SOURCE, SOURCE, message="already exists")
        self.refused(SOURCE, SOURCE.upper(), message="already exists")

    def test_unknown_source(self):
        self.refused("nope", "new1")

    def test_convergence_child_source(self):
        self.refused(f"{SOURCE}/10mm", "new1", message="convergence-study child")

    def test_unknown_tag(self):
        self.refused(SOURCE, "new1", "--force", "NOPE=5", message="not an editable force load")
        self.refused(SOURCE, "new1", "--axis", "NOPE=x", message="not an editable force load")

    def test_non_numbers(self):
        for raw in ("abc", "nan", "inf", "-inf", "1e999"):
            with self.subTest(raw=raw):
                out = self.refused(SOURCE, "new1", "--force", f"LOAD={raw}")
                self.assertIn("not a", out)
        for raw in ("abc", "nan", "inf", "1e999"):
            with self.subTest(validation=raw):
                self.refused(SOURCE, "new1", "--validation-force", raw, message="not a")

    def test_bad_axis(self):
        self.refused(SOURCE, "new1", "--axis", "LOAD=w", message="not an axis")

    def test_unknown_material_and_case_variant(self):
        self.refused(SOURCE, "new1", "--material", "unobtainium", message="Unknown material")
        self.refused(SOURCE, "new1", "--material", "SS304", message="Unknown material")

    def test_nlgeom_off_refused_with_cantilever_validation(self):
        self.refused(SOURCE, "new1", "--nlgeom", "off", message="requires large deflection")

    def test_validation_force_without_validation_block(self):
        self.add_run("lin", LINEAR)
        self.refused("lin", "new1", "--validation-force", "5", message="no VALIDATION force")

    def test_no_editable_force(self):
        self.add_run("noload", re.sub(r"(?s)LOADS = \[.*?\n\]", "LOADS = []", LINEAR, count=1))
        self.assertIn("LOADS = []", run_layout.config_file(
            self.new_dir("noload")).read_text(encoding="utf-8"))
        self.refused("noload", "new1", "--force", "LOAD=5", message="No editable force loads")

    def test_plastic_material_pair_refused(self):
        self.refused(SOURCE, "new1", "--material", "benchmark_plastic",
                     message="Changing between a plastic and a non-plastic")

    def test_nlgeom_on_with_plasticity_refused(self):
        plastic = LINEAR.replace('MATERIAL = "benchmark_soft"', 'MATERIAL = "benchmark_plastic"')
        plastic += '\nANALYSIS = {"plasticity": True}\n'
        self.add_run("plast", plastic)
        self.refused("plast", "new1", "--nlgeom", "on", message="plastic analysis")

    def test_no_tag_manifest(self):
        self.add_run("notags", LARGE, tags=None)
        self.refused("notags", "new1", message="no tag manifest")

    def test_keep_mesh_without_a_mesh(self):
        self.refused(SOURCE, "new1", "--keep-mesh", message="no built mesh")

    def test_gravity_guard_refuses_and_writes_nothing(self):
        with mock.patch("tagging.copy_run.gravity_kept", return_value="gravity changed"):
            self.refused(SOURCE, "new1", message="gravity changed")

    def test_constraints_guard_refuses_and_writes_nothing(self):
        with mock.patch("tagging.copy_run.constraints_kept", return_value="constraints changed"):
            self.refused(SOURCE, "new1", message="constraints changed")

    def test_write_failure_removes_only_the_new_folder(self):
        before = runs_listing(self.project)
        with mock.patch.object(cli, "_write_new_run_config", side_effect=OSError("disk full")):
            code, out = self.cli(SOURCE, "new1")
        self.assertEqual(code, 1)
        self.assertIn("disk full", out)
        self.assertEqual(runs_listing(self.project), before)
        self.assertTrue(run_layout.config_file(run_layout.run_root(self.project, SOURCE)).is_file())


class OutputAndMeshTests(_Base):
    def test_no_change_copy_echoes_project_and_path_and_notes_missing_mesh(self):
        src = self.add_run()
        code, out = self.cli(SOURCE, "new1")
        self.assertEqual(code, 0, out)
        self.assertIn("No setting changes.", out)
        self.assertIn(f"Created run 'new1' in project '{PROJECT}'", out)
        self.assertIn(str(self.new_dir()), out)
        self.assertIn("mesh: none (build one via Mesh)", out)
        self.assertEqual(self.new_text(), run_layout.config_file(src).read_text(encoding="utf-8"))

    def test_g2212_a_created_run_never_says_no_changes_made(self):
        self.add_run(mesh=True)
        for argv in ((SOURCE, "new1"), (SOURCE, "new2", "--new-mesh")):
            code, out = self.cli(*argv)
            self.assertEqual(code, 0, out)
            self.assertNotIn("No changes made", out)
            self.assertIn("No setting changes.", out)
            self.assertIn(f"Created run '{argv[1]}' in project '{PROJECT}'", out)

    def test_g2212_setting_changes_are_still_listed(self):
        self.add_run()
        code, out = self.cli(SOURCE, "new1", "--force", "LOAD=-300")
        self.assertEqual(code, 0, out)
        self.assertNotIn("No changes made", out)
        self.assertNotIn("No setting changes", out)
        self.assertIn("Changes from the source run", out)

    def test_default_keeps_a_built_mesh(self):
        src = self.add_run(mesh=True)
        code, out = self.cli(SOURCE, "new1")
        self.assertEqual(code, 0, out)
        self.assertIn("mesh: copied", out)
        for source_file, new_file in zip(run_layout.mesh_files(src),
                                         run_layout.mesh_files(self.new_dir())):
            self.assertEqual(new_file.read_bytes(), source_file.read_bytes())

    def test_new_mesh_copies_no_mesh(self):
        self.add_run(mesh=True)
        code, out = self.cli(SOURCE, "new1", "--new-mesh")
        self.assertEqual(code, 0, out)
        self.assertIn("mesh: none (build one via Mesh)", out)
        self.assertFalse(any(p.exists() for p in run_layout.mesh_files(self.new_dir())))

    def test_results_and_jobname_files_are_not_carried(self):
        src = self.add_run()
        run_layout.results_dir(src).mkdir(parents=True, exist_ok=True)
        (run_layout.results_dir(src) / "x.frd").write_text("r", encoding="utf-8")
        code, out = self.cli(SOURCE, "new1")
        self.assertEqual(code, 0, out)
        self.assertFalse((run_layout.results_dir(self.new_dir()) / "x.frd").exists())


class ParityTests(_Base):
    """Command vs the real menu, on two scratch copies of one project, same edits."""

    def parity(self, argv, answers, text=LARGE, name="new1", mesh=False):
        self.add_run(text=text, mesh=mesh)
        twin = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, twin, True)
        twin_projects = twin / "projects"
        shutil.copytree(self.projects, twin_projects)

        code, out = self.cli(SOURCE, name, *argv)
        self.assertEqual(code, 0, out)

        with mock.patch.object(cli, "PROJECTS_DIR", twin_projects), \
                mock.patch.object(cli, "mesh_menu_run", lambda *a, **k: None):
            with typed(*answers) as (scripted, menu_out):
                cli.copy_run_menu(PROJECT)
            self.assertEqual(scripted.remaining, [], "the script was not fully consumed")

        mine = run_layout.run_root(self.project, name)
        theirs = run_layout.run_root(twin_projects / PROJECT, name)
        self.assertEqual(listing(mine), listing(theirs))
        for path in (run_layout.config_file, run_layout.manifest_file):
            self.assertEqual(path(mine).read_bytes(), path(theirs).read_bytes())
        keys_mine = run_record.read_record(mine)
        keys_theirs = run_record.read_record(theirs)
        self.assertEqual(sorted(keys_mine), sorted(keys_theirs))
        self.assertEqual(keys_mine.get("kind"), keys_theirs.get("kind"))
        # the change lines of the menu's summary appear, in order, in the command's output
        menu_changes = re.findall(r"^    - (.+)$", menu_out.getvalue(), re.M)
        cli_changes = re.findall(r"^    - (.+)$", out, re.M)
        self.assertEqual(cli_changes, menu_changes)
        return out

    # Menu: name, [mesh choice if a mesh], edit actions, done, create. With a VALIDATION force
    # the edit list is 1 force, 2 axis, 3 material, 4 nlgeom, 5 validation force, 6 done.
    # Enter on "Update the validation force to match?" accepts Yes.
    def test_force_value_with_validation_sync(self):
        self.parity(["--force", "LOAD=-300"], ["new1", "1", "-300", "", "6", "1"])

    def test_force_axis_with_validation_sync(self):
        self.parity(["--axis", "LOAD=z"], ["new1", "2", "3", "", "6", "1"])

    def test_axis_equal_to_current_is_a_no_op(self):
        self.parity(["--axis", "LOAD=y"], ["new1", "2", "2", "6", "1"])

    def test_material_change(self):
        index = str(material_loader.available_materials().index("le10_steel") + 1)
        self.parity(["--material", "le10_steel"], ["new1", "3", index, "6", "1"])

    def test_material_equal_to_current_is_a_no_op(self):
        index = str(material_loader.available_materials().index("benchmark_soft") + 1)
        self.parity(["--material", "benchmark_soft"], ["new1", "3", index, "6", "1"])

    def test_validation_force(self):
        self.parity(["--validation-force", "-100"], ["new1", "5", "-100", "6", "1"])

    def test_validation_force_equal_is_a_no_op(self):
        self.parity(["--validation-force", "-250"], ["new1", "5", "-250", "6", "1"])

    def test_nlgeom_unchanged_on_is_a_no_op(self):
        self.parity(["--nlgeom", "on"], ["new1", "4", "2", "100", "6", "1"])

    def test_nlgeom_on_for_a_linear_run_uses_the_default_increments(self):
        self.parity(["--nlgeom", "on"], ["new1", "4", "2", "", "5", "1"],
                    text=LINEAR)

    def test_nlgeom_off_for_a_large_deflection_run_without_validation(self):
        text = LARGE.split("VALIDATION = {")[0]
        self.parity(["--nlgeom", "off"], ["new1", "4", "1", "5", "1"], text=text)

    def test_several_edits_in_the_fixed_order(self):
        # force, axis, material, then validation force last (the command's fixed order)
        index = str(material_loader.available_materials().index("le10_steel") + 1)
        self.parity(
            ["--validation-force", "-90", "--material", "le10_steel", "--axis", "LOAD=x",
             "--force", "LOAD=-400"],
            ["new1", "1", "-400", "", "2", "1", "", "3", index, "5", "-90", "6", "1"])

    def test_default_mesh_with_a_built_mesh(self):
        self.parity([], ["new1", "", "6", "1"], mesh=True)

    def test_new_mesh_flag(self):
        self.parity(["--new-mesh"], ["new1", "2", "6", "1"], mesh=True)

    def test_validation_warning_is_printed_when_force_and_validation_disagree(self):
        # no VALIDATION force key to sync is not this case; a validation edit that disagrees is
        out = self.parity(["--validation-force", "-100"], ["new1", "5", "-100", "6", "1"])
        self.assertIn("Warning: VALIDATION force", out)


class DispatchTests(unittest.TestCase):
    def test_usage_and_docstring_list_the_command(self):
        self.assertIn("fea copy-run <project> <source_run> <new_name>", cli.USAGE)
        self.assertIn("fea copy-run <project> <source_run> <new_name>", cli.__doc__)

    def test_other_commands_still_known(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(cli.main(["frobnicate"]), 1)
        self.assertIn("Unknown command", out.getvalue())


if __name__ == "__main__":
    unittest.main()
