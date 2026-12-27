"""core/run_layout.py pinned with LITERAL paths: a wrong table or function fails here.

Every path function of the helper appears in EXPECTED (checked by a test that lists the module's
functions), so a new function cannot be added without a pinned expectation.

Run with:
    python -m unittest tests.test_run_layout -v
"""

import inspect
import unittest
from pathlib import Path

from core import run_layout as L

P = Path("/w/projects/beam")
R = P / "runs" / "r1"
RES = R / "results"
RAW = RES / "raw"

# function name -> (call, expected literal path); the expected side is typed out, never computed
EXPECTED = {
    "runs_dir": (lambda: L.runs_dir(P), "/w/projects/beam/runs"),
    "run_root": (lambda: L.run_root(P, "r1"), "/w/projects/beam/runs/r1"),
    "setup_log_file": (lambda: L.setup_log_file(R), "/w/projects/beam/runs/r1/setup/setup.log"),
    "setup_dir": (lambda: L.setup_dir(R), "/w/projects/beam/runs/r1/setup"),
    "mesh_dir": (lambda: L.mesh_dir(R), "/w/projects/beam/runs/r1/mesh"),
    "results_dir": (lambda: L.results_dir(R), "/w/projects/beam/runs/r1/results"),
    "studies_dir": (lambda: L.studies_dir(R), "/w/projects/beam/runs/r1/studies"),
    "config_file": (lambda: L.config_file(R), "/w/projects/beam/runs/r1/run_config.py"),
    "summary_file": (lambda: L.summary_file(R), "/w/projects/beam/runs/r1/run_summary.txt"),
    "resource_stop_file": (lambda: L.resource_stop_file(R), "/w/projects/beam/runs/r1/resource_stop.json"),
    "raw_dir": (lambda: L.raw_dir(R), "/w/projects/beam/runs/r1/results/raw"),
    "report_dir": (lambda: L.report_dir(R), "/w/projects/beam/runs/r1/report"),
    "report_file": (lambda: L.report_file(R), "/w/projects/beam/runs/r1/report/report_r1.html"),
    "report_data_file": (lambda: L.report_data_file(R), "/w/projects/beam/runs/r1/report/report_data_r1.json"),
    "pipeline_log_file": (lambda: L.pipeline_log_file(R), "/w/projects/beam/runs/r1/results/raw/pipeline_r1.log"),
    "render_file": (lambda: L.render_file(R, "S_Mises"), "/w/projects/beam/runs/r1/report/render_r1_S_Mises.png"),
    "render_whole_file": (lambda: L.render_whole_file(R), "/w/projects/beam/runs/r1/report/render_r1.png"),
    "view_settings_file": (lambda: L.view_settings_file(R), "/w/projects/beam/runs/r1/results/raw/view_settings.json"),
    "record_file": (lambda: L.record_file(R), "/w/projects/beam/runs/r1/setup/run_meta.json"),
    "manifest_file": (lambda: L.manifest_file(R), "/w/projects/beam/runs/r1/setup/tag_manifest.json"),
    "tagging_geo_file": (lambda: L.tagging_geo_file(R), "/w/projects/beam/runs/r1/setup/_tagging.geo"),
    "hex_geo_file": (lambda: L.hex_geo_file(R), "/w/projects/beam/runs/r1/mesh/_hex_cross_section.geo"),
    "mesh_file": (lambda: L.mesh_file(R), "/w/projects/beam/runs/r1/mesh/mesh.msh"),
    "mesh_inputs_file": (lambda: L.mesh_inputs_file(R), "/w/projects/beam/runs/r1/mesh/mesh.mesh_inputs.json"),
    "mesh_state_file": (lambda: L.mesh_state_file(R), "/w/projects/beam/runs/r1/mesh/mesh_state.json"),
    "mesh_building_file": (lambda: L.mesh_building_file(R), "/w/projects/beam/runs/r1/mesh/mesh.building.msh"),
    "mesh_view_geo_file": (lambda: L.mesh_view_geo_file(R), "/w/projects/beam/runs/r1/mesh/_view_mesh.geo"),
    "mesh_inputs_for_mesh": (lambda: L.mesh_inputs_for_mesh(R / "mesh" / "mesh.msh"), "/w/projects/beam/runs/r1/mesh/mesh.mesh_inputs.json"),
    "mesh_building_for_mesh": (lambda: L.mesh_building_for_mesh(R / "mesh" / "mesh.msh"), "/w/projects/beam/runs/r1/mesh/mesh.building.msh"),
    "mesh_view_geo_for_mesh": (lambda: L.mesh_view_geo_for_mesh(R / "mesh" / "mesh.msh"), "/w/projects/beam/runs/r1/mesh/_view_mesh.geo"),
    "study_dir": (lambda: L.study_dir(R), "/w/projects/beam/runs/r1/studies/convergence"),
    "study_manifest_file": (lambda: L.study_manifest_file(R), "/w/projects/beam/runs/r1/studies/convergence/convergence_study.json"),
    "solve_failed_file": (lambda: L.solve_failed_file(RES), "/w/projects/beam/runs/r1/results/SOLVE_FAILED.txt"),
    "parsed_results_file": (lambda: L.parsed_results_file(RES), "/w/projects/beam/runs/r1/results/raw/parsed_results.npz"),
    "solve_report_file": (lambda: L.solve_report_file(RES), "/w/projects/beam/runs/r1/results/solve_report.json"),
    "plasticity_report_file": (lambda: L.plasticity_report_file(RES), "/w/projects/beam/runs/r1/results/plasticity_report.json"),
    "plasticity_boundary_report_file": (lambda: L.plasticity_boundary_report_file(RES), "/w/projects/beam/runs/r1/results/plasticity_boundary_report.json"),
    "results_summary_file": (lambda: L.results_summary_file(RES), "/w/projects/beam/runs/r1/results/summary.txt"),
    "equilibrium_file": (lambda: L.equilibrium_file(RES), "/w/projects/beam/runs/r1/results/equilibrium.txt"),
    "symmetry_file": (lambda: L.symmetry_file(RES), "/w/projects/beam/runs/r1/results/symmetry.txt"),
    "validation_file": (lambda: L.validation_file(RES), "/w/projects/beam/runs/r1/results/validation.txt"),
    "validation_report_file": (lambda: L.validation_report_file(RES), "/w/projects/beam/runs/r1/results/validation_report.json"),
    "mode_table_file": (lambda: L.mode_table_file(RES), "/w/projects/beam/runs/r1/results/mode_table.json"),     # G5.1.2.e
    "mode_shapes_file": (lambda: L.mode_shapes_file(RES), "/w/projects/beam/runs/r1/results/mode_shapes.npz"),  # G5.1.2.e
    "buckling_factors_file": (lambda: L.buckling_factors_file(RES), "/w/projects/beam/runs/r1/results/buckling_factors.json"),  # G5.2.2.f
    "buckled_shapes_file": (lambda: L.buckled_shapes_file(RES), "/w/projects/beam/runs/r1/results/buckled_shapes.npz"),        # G5.2.2.f
    "buckling_static_file": (lambda: L.buckling_static_file(RES), "/w/projects/beam/runs/r1/results/buckling_static.npz"),     # G5.2.2.f
    "misplaced_equilibrium_file": (lambda: L.misplaced_equilibrium_file(R), "/w/projects/beam/runs/r1/equilibrium.txt"),
    "inp_file": (lambda: L.inp_file(RES, "beam_r1"), "/w/projects/beam/runs/r1/results/raw/beam_r1.inp"),
    "frd_file": (lambda: L.frd_file(RES, "beam_r1"), "/w/projects/beam/runs/r1/results/raw/beam_r1.frd"),
    "frd_in_raw": (lambda: L.frd_in_raw(RES / "raw", "beam_r1"), "/w/projects/beam/runs/r1/results/raw/beam_r1.frd"),
    "dat_file": (lambda: L.dat_file(RES, "beam_r1"), "/w/projects/beam/runs/r1/results/raw/beam_r1.dat"),     # G5.1.2.c
    "sta_file": (lambda: L.sta_file(RES, "beam_r1"), "/w/projects/beam/runs/r1/results/raw/beam_r1.sta"),
    "cvg_file": (lambda: L.cvg_file(RES, "beam_r1"), "/w/projects/beam/runs/r1/results/raw/beam_r1.cvg"),
    "solver_log_file": (lambda: L.solver_log_file(RES, "beam_r1"), "/w/projects/beam/runs/r1/results/raw/beam_r1_solver.log"),
    "vtu_for_frd": (lambda: L.vtu_for_frd(RAW / "beam_r1.frd"), "/w/projects/beam/runs/r1/results/raw/beam_r1.vtu"),
    "inp_for_frd": (lambda: L.inp_for_frd(RAW / "beam_r1.frd"), "/w/projects/beam/runs/r1/results/raw/beam_r1.inp"),
    "project_dir_of": (lambda: L.project_dir_of(R), "/w/projects/beam"),
    "projects_root_of": (lambda: L.projects_root_of(R), "/w/projects"),
    "run_of_raw": (lambda: L.run_of_raw(RAW), "/w/projects/beam/runs/r1"),
    "run_of_results": (lambda: L.run_of_results(RES), "/w/projects/beam/runs/r1"),
    "picture_file": (lambda: L.picture_file(R, "U"), "/w/projects/beam/runs/r1/results/pictures/U.png"),     # GM.20.2.c1
    "job_dir": (lambda: L.job_dir(R), "/w/projects/beam/runs/r1/.job"),
    "lock_file": (lambda: L.lock_file(R), "/w/projects/beam/runs/r1/.job/lock.json"),
    "lock_guard_file": (lambda: L.lock_guard_file(R), "/w/projects/beam/runs/r1/.job/lock.guard"),
    "job_record_file": (lambda: L.job_record_file(R), "/w/projects/beam/runs/r1/.job/job.json"),
    "job_result_file": (lambda: L.job_result_file(R), "/w/projects/beam/runs/r1/.job/result.json"),
    "job_log_file": (lambda: L.job_log_file(R), "/w/projects/beam/runs/r1/.job/job.log"),
    "job_record_temp_file": (lambda: L.job_record_temp_file(R, "x"), "/w/projects/beam/runs/r1/.job/write.x.json"),
    "lock_moved_file": (lambda: L.lock_moved_file(R, "x"), "/w/projects/beam/runs/r1/.job/lock.stale.x.json"),
}
# helpers that return something other than one path: pinned below or by their own tests
OTHER = {"list_runs", "run_folders", "all_solver_logs", "mesh_files", "solver_log_files", "frd_files",
         "inp_files", "vtu_files", "vtu_siblings", "vtu_pattern", "ref_of", "child_ref", "child_size",
         "file_stem", "jobname", "stem_of", "link_from_report", "setup_folder_name",
         "manifest_exists", "require_manifest", "is_child_root", "ensure_stage_dirs", "ensure_parent", "is_old_layout",
         "old_layout_message", "require_current_layout", "raw_of_results",
         "study_sizes", "require_existing_run"}


class PinnedPaths(unittest.TestCase):
    def test_every_path_function_has_a_pinned_expectation(self):
        public = {name for name, fn in inspect.getmembers(L, inspect.isfunction)
                  if not name.startswith("_") and fn.__module__ == L.__name__}
        self.assertEqual(public - set(EXPECTED) - OTHER, set(), "a helper function is not pinned")

    def test_literal_paths(self):
        for name, (call, expected) in EXPECTED.items():
            with self.subTest(name):
                self.assertEqual(call(), Path(expected))

    def test_names_and_references(self):
        self.assertEqual(L.ref_of(R), "r1")
        self.assertEqual(L.jobname(P, "r1"), "beam_r1")
        self.assertEqual(L.file_stem("r1"), "r1")
        self.assertEqual(L.child_ref("r1", 10), "r1/10mm")
        self.assertEqual(L.child_ref("r1", 2.5), "r1/2.5mm")
        self.assertEqual(L.child_size("r1/2.5mm"), 2.5)
        self.assertEqual(L.link_from_report(R, L.render_file(R, "U")), "render_r1_U.png")
        self.assertEqual(L.link_from_report(R, RES / "x.png"), "../results/x.png")
        self.assertEqual(L.link_from_report(R, L.study_dir(R) / "p.png"), "../studies/convergence/p.png")
        self.assertEqual(L.setup_folder_name(), "setup")
        self.assertEqual(L.mesh_files(R), [R / "mesh" / "mesh.msh", R / "mesh" / "mesh.mesh_inputs.json",
                                           R / "mesh" / "mesh_state.json"])
        self.assertEqual([p.name for p in L.mesh_files(R)],
                         ["mesh.msh", "mesh.mesh_inputs.json", "mesh_state.json"])

    def test_child_references(self):
        child = P / "runs" / "r1" / "studies" / "convergence" / "10mm"
        self.assertEqual(L.run_root(P, "r1/10mm"), child)
        self.assertEqual(L.ref_of(child), "r1/10mm")
        self.assertEqual(L.project_dir_of(child), P)
        self.assertEqual(L.projects_root_of(child), P.parent)
        self.assertEqual(L.file_stem("r1/10mm"), "r1_converge_10mm")
        self.assertEqual(L.jobname(P, "r1/10mm"), "beam_r1_converge_10mm")
        self.assertEqual(L.report_file(child, "r1/10mm"), child / "report" / "report_r1_converge_10mm.html")
        self.assertEqual(L.run_of_results(L.results_dir(child)), child)
        self.assertEqual(L.run_of_raw(L.raw_dir(child)), child)
        self.assertTrue(L.is_child_root(child))
        self.assertFalse(L.is_child_root(R))

    def test_vtu_pattern(self):
        pattern = L.vtu_pattern("beam_r1")
        self.assertTrue(pattern.match("beam_r1.vtu"))
        self.assertEqual(pattern.match("beam_r1.12.vtu").group(1), "12")
        self.assertIsNone(pattern.match("beam_r10.vtu"))


if __name__ == "__main__":
    unittest.main()
