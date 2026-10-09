"""Convergence-study children live inside their base run: <run>/studies/convergence/<size>mm.

They are not listed as runs, are never a previous run, go with their base run when it is deleted,
are never copied, and "Delete study" removes everything the study created.

Run with:
    python -m unittest tests.test_convergence_nesting -v
"""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import cli
from core import run_layout
from core.fs_safety import remove_tree
from solving import solve_runner
from tagging import copy_run, run_record
from tests import _project_builder as builder
from tests.test_convergence_exit_code import BASE_RUN, _study
from tools import convergence


def _project_with_study(root: Path):
    project = builder.make_project(root, "proj", previous_run=BASE_RUN)
    with contextlib.redirect_stdout(io.StringIO()):
        _study(project, [5.0, 4.0], {})
    return project


class NestedStudyTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project = _project_with_study(Path(self._tmp.name))
        self.base = run_layout.run_root(self.project, BASE_RUN)

    def test_the_children_are_inside_the_base_run(self):
        for size in ("5mm", "4mm"):
            child = run_layout.study_dir(self.base) / size
            self.assertTrue(run_layout.config_file(child).is_file(), size)
            self.assertTrue(run_layout.manifest_file(child).is_file(), size)
            self.assertEqual(run_record.read_record(child)["kind"], run_record.KIND_CONVERGENCE_CHILD)
            self.assertEqual(run_record.read_record(child)["parent"], BASE_RUN)
        self.assertTrue(run_layout.study_manifest_file(self.base).is_file())
        self.assertEqual(sorted(p.name for p in run_layout.run_folders(self.project)), [BASE_RUN])

    def test_the_manifest_names_the_children_by_reference(self):
        manifest = convergence.json.loads(run_layout.study_manifest_file(self.base).read_text())
        self.assertEqual([e["run_name"] for e in manifest["sizes"]], [f"{BASE_RUN}/5mm", f"{BASE_RUN}/4mm"])
        self.assertTrue(all(run_layout.run_root(self.project, e["run_name"]).is_dir() for e in manifest["sizes"]))

    def test_children_are_not_listed_and_never_a_previous_run(self):
        self.assertEqual(run_layout.list_runs(self.project), [BASE_RUN])
        with mock.patch.object(cli, "PROJECTS_DIR", self.project.parent):
            self.assertEqual(cli.list_runs("proj"), [BASE_RUN])
        self.assertEqual(run_record.previous_run(self.project), BASE_RUN)
        self.assertEqual(run_record.taken_run_names(self.project), [BASE_RUN])

    def test_delete_a_run_takes_its_studies_with_it(self):
        with mock.patch.object(cli, "PROJECTS_DIR", self.project.parent), \
                mock.patch("builtins.input", side_effect=["1", "y"]), contextlib.redirect_stdout(io.StringIO()):
            cli.delete_run_menu("proj")
        self.assertFalse(self.base.exists())
        self.assertEqual(list(run_layout.runs_dir(self.project).iterdir()), [])

    def test_delete_study_removes_children_manifest_and_plots(self):
        study = run_layout.study_dir(self.base)
        study.mkdir(parents=True, exist_ok=True)
        (study / "convergence_displacement.png").write_bytes(b"x")
        convergence.delete_convergence_study(self.project, BASE_RUN)
        self.assertFalse(run_layout.studies_dir(self.base).exists())
        self.assertTrue(run_layout.config_file(self.base).is_file())      # the base run itself stays

    def test_a_copy_never_carries_studies(self):
        result = copy_run.copy_run_files(self.project, BASE_RUN, "copy", keep_mesh=False)
        self.assertTrue(result.ok, result.reason)
        self.assertFalse(run_layout.studies_dir(result.new_run_dir).exists())

    def test_the_time_estimate_sees_children_and_the_project_of_a_child(self):
        child = run_layout.run_root(self.project, f"{BASE_RUN}/5mm")
        logs = run_layout.all_solver_logs(self.project.parent)
        self.assertEqual(run_layout.project_dir_of(child), self.project)
        for c in (child, ):
            log = run_layout.solver_log_file(run_layout.results_dir(c), "x")
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text("elapsed seconds: 1\n")
        self.assertIn(log, run_layout.all_solver_logs(self.project.parent))

    def test_the_report_links_the_study_plots_from_the_report_folder(self):
        from viewing import report_writer
        study = run_layout.study_dir(self.base)
        (study / "convergence_displacement.png").write_bytes(b"x")
        manifest = run_layout.study_manifest_file(self.base)
        data = convergence.json.loads(manifest.read_text())
        data["plots"] = {"displacement": "studies/convergence/convergence_displacement.png"}
        manifest.write_text(convergence.json.dumps(data))
        link = report_writer._data_convergence(self.base)["data"]["displacement_plot_path"]
        self.assertEqual(link, "../studies/convergence/convergence_displacement.png")
        self.assertTrue((run_layout.report_dir(self.base) / link).resolve().is_file())

    def test_the_jobname_of_a_child_is_what_it_always_was(self):
        self.assertEqual(run_layout.jobname(self.project, f"{BASE_RUN}/5mm"), f"proj_{BASE_RUN}_converge_5mm")


if __name__ == "__main__":
    unittest.main()
