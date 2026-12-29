"""
G6.8.2.a: a convergence study on a HEX base run builds hex size runs.

No mesher and no solver: the two build doors (tools.mesh_menu.build_run_mesh and
build_run_hex_mesh), run.run, the base run's mesh state, the geometry reader
(meshing.mesh_sizing.hex_geometry) and the STEP lookup are recorded stand-ins. The part of
the stand-in geometry is the beam 400 x 20 x 20 mm with curve tags 1 and 2.

Run with:
    python -m unittest tests.test_convergence_hex_g682a -v
"""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core import resource_policy as policy
from core import run_layout
from core.logging_setup import PipelineError
from tests.test_convergence_exit_code import BASE_RUN, _fake_run, _make_project
from tools import convergence
from viewing import report_writer

GIB = 1024 ** 3
BEAM = {"axial_length": 400.0, "side_a_length": 20.0, "side_b_length": 20.0,
        "side_a_tag": 1, "side_b_tag": 2}
HEX_STATE = {"element_size": 20.0 / 3.0, "mesher_type": "hex", "stats": {"nodes": 3665}}
TET_STATE = {"element_size": 3.5, "mesher_type": "tet"}
# G6.5.2.j: the line of the reason hex_study only (records with no cell_size, as _hex_record).
NO_ESTIMATE = ("This hex study was recorded before hex studies stored their element counts, so "
               "it gives no extrapolated value; any new `fea converge ... --sizes` call on it "
               "records them for every size.")


class Doors:
    """The stand-ins of one study call and what each recorded."""

    def __init__(self, state, geometry=BEAM, geometry_error=None, exit_codes=None):
        self.out = io.StringIO()
        self.printed_at_first_hex_build = None
        self.tet = mock.Mock(name="build_run_mesh")
        self.hex = mock.Mock(name="build_run_hex_mesh", side_effect=self._hex_called)
        self.run = mock.Mock(name="run.run", side_effect=_fake_run(exit_codes or {}))
        self.geometry = mock.Mock(name="hex_geometry", return_value=dict(geometry),
                                  side_effect=geometry_error)
        self.step = mock.Mock(name="current_fingerprint_for_run",
                              return_value={"step_path": Path("beam.step")})
        self.state = state

    def _hex_called(self, *args, **kwargs):
        if self.printed_at_first_hex_build is None:
            self.printed_at_first_hex_build = self.out.getvalue()

    def study(self, project, sizes, force=False):
        with mock.patch("run.run", self.run), \
             mock.patch("tools.mesh_menu.build_run_mesh", self.tet), \
             mock.patch("tools.mesh_menu.build_run_hex_mesh", self.hex), \
             mock.patch("meshing.mesh_sizing.hex_geometry", self.geometry), \
             mock.patch("meshing.mesh_state.current_fingerprint_for_run", self.step), \
             mock.patch("meshing.mesh_run_state.load_state", return_value=self.state), \
             mock.patch.object(policy, "installed_ram_bytes", return_value=16 * GIB), \
             contextlib.redirect_stdout(self.out):
            return convergence.run_convergence_study(project, BASE_RUN, sizes, force=force)


def _manifest_file(project: Path) -> Path:
    return run_layout.study_manifest_file(run_layout.run_root(project, BASE_RUN))


def _study_folder(project: Path) -> Path:
    return run_layout.studies_dir(run_layout.run_root(project, BASE_RUN))


def _hex_record(size, divisions, disp):
    return {"element_size": size, "run_name": run_layout.child_ref(BASE_RUN, size), "nodes": 100,
            "max_displacement": disp, "mesher_type": "hex", "divisions": divisions,
            "peak_mises": None, "peak_node": None, "peak_on_boundaries": None}


def _tet_record(size, disp):
    record = _hex_record(size, None, disp)
    del record["mesher_type"], record["divisions"]
    return record


class ProjectCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project = _make_project(Path(self._tmp.name))


class T1HexBaseBuildsHexChildren(ProjectCase):

    def test_two_sizes_go_through_the_hex_door_with_the_planned_divisions(self):
        doors = Doors(HEX_STATE)
        outcome = doors.study(self.project, [10.0, 5.0])
        self.assertEqual(doors.tet.call_count, 0)
        self.assertEqual(doors.geometry.call_count, 1)          # the geometry is read ONCE
        project = self.project.resolve()
        self.assertEqual(doors.hex.call_args_list, [
            mock.call(project, run_layout.child_ref(BASE_RUN, 10.0), 40, 4, 4, 1, 2),
            mock.call(project, run_layout.child_ref(BASE_RUN, 5.0), 80, 4, 4, 1, 2)])
        # 10 mm gives the base run's own divisions (40 x 4 x 4) and is built: the base is no point.
        self.assertEqual(outcome["hex_plan"], [
            {"size": 10.0, "divisions": [40, 4, 4], "nodes": 3665},
            {"size": 5.0, "divisions": [80, 4, 4], "nodes": 7265}])
        self.assertLess(outcome["hex_plan"][0]["nodes"], outcome["hex_plan"][1]["nodes"])
        # The plan was printed before the first build.
        before = doors.printed_at_first_hex_build
        self.assertIn("10 mm: 40 x 4 x 4, 3,665 nodes", before)
        self.assertIn("5 mm: 80 x 4 x 4, 7,265 nodes", before)
        self.assertNotIn("ELEMENT_SIZE", doors.out.getvalue())

    def test_hex_records_and_manifest(self):
        doors = Doors(HEX_STATE)
        outcome = doors.study(self.project, [10.0, 5.0])
        manifest = json.loads(_manifest_file(self.project).read_text())
        self.assertEqual(sorted(manifest), ["base_element_size", "created_at",
                                            "displacement_extrapolation",
                                            "displacement_extrapolation_reason", "plots", "records",
                                            "refinement_note", "run_name", "sizes",
                                            "stress_extrapolation", "stress_extrapolation_reason",
                                            "updated_at"])
        self.assertEqual([sorted(r) for r in manifest["records"]], [
            ["cell_size", "divisions", "element_size", "max_displacement", "mesher_type", "nodes",
             "peak_mises", "peak_node", "peak_on_boundaries", "run_name"]] * 2)   # G6.5.2.j: + 1
        self.assertEqual([(r["element_size"], r["mesher_type"], r["divisions"])
                          for r in manifest["records"]],
                         [(10.0, "hex", [40, 4, 4]), (5.0, "hex", [80, 4, 4])])
        self.assertIn("Refined along the length only (40 -> 80 elements, 4 x 4 across in both)",
                      manifest["refinement_note"])
        self.assertEqual(outcome["report"], convergence.build_report(manifest["records"]))
        self.assertIn("20-node hexahedra", outcome["report"])

    def test_a_planned_count_above_the_resource_guard_leaves_no_folder(self):
        doors = Doors(HEX_STATE)
        outcome = doors.study(self.project, [10.0, 5.0, 1.0], force=True)   # 1 mm: 400 x 20 x 20
        self.assertEqual(doors.hex.call_count, 2)
        self.assertEqual([(f["element_size"], f["run_name"], f["exit_code"]) for f in outcome["failed"]],
                         [(1.0, "(not created)", policy.EXIT_CODE_RESOURCE_STOP)])
        self.assertIn("`fea converge`", outcome["failed"][0]["reason"])
        self.assertNotIn("`fea mesh`", outcome["failed"][0]["reason"])
        self.assertFalse(run_layout.run_root(self.project, run_layout.child_ref(BASE_RUN, 1)).exists())

    def test_the_precheck_takes_the_exact_planned_count(self):
        doors = Doors(HEX_STATE)
        with self.assertRaises(PipelineError) as caught:
            doors.study(self.project, [10.0, 1.0])
        exact = convergence.plan_hex_children(BEAM, [1.0])[0]["nodes"]
        self.assertGreater(exact, convergence.NODE_CEILING)
        self.assertIn(f"{exact:,} nodes", str(caught.exception))
        self.assertIn("--force", str(caught.exception))
        self.assertEqual(doors.hex.call_count + doors.run.call_count, 0)


class T2TetBaseAsBefore(ProjectCase):

    def test_two_sizes_go_through_the_tet_door_in_order(self):
        doors = Doors(TET_STATE)
        outcome = doors.study(self.project, [5.0, 4.0])
        project = self.project.resolve()
        self.assertEqual(doors.tet.call_args_list, [
            mock.call(project, run_layout.child_ref(BASE_RUN, 5.0), "tet", 5.0),
            mock.call(project, run_layout.child_ref(BASE_RUN, 4.0), "tet", 4.0)])
        self.assertEqual(doors.hex.call_count, 0)
        self.assertEqual(doors.geometry.call_count, 0)
        self.assertEqual(doors.step.call_count, 0)
        self.assertNotIn("hex_plan", outcome)
        self.assertIn("this run's own current ELEMENT_SIZE is 3.5 mm", doors.out.getvalue())


class T3OneMeshUnderTwoSizes(ProjectCase):

    def test_two_sizes_of_one_call(self):
        doors = Doors(HEX_STATE)
        with self.assertRaises(PipelineError) as caught:
            doors.study(self.project, [9.95, 9.9])
        self.assertNotIsInstance(caught.exception, policy.ResourceStop)
        text = str(caught.exception)
        self.assertEqual(len(text.splitlines()), 1)
        for word in ("9.95 mm", "9.9 mm", "40 x 4 x 4", "No size run was built"):
            self.assertIn(word, text)
        self.assertEqual(doors.hex.call_count + doors.tet.call_count + doors.run.call_count, 0)
        self.assertFalse(_manifest_file(self.project).exists())
        self.assertFalse(_study_folder(self.project).exists())
        printed = doors.out.getvalue()
        self.assertIn("9.95 mm: 40 x 4 x 4, 3,665 nodes", printed)      # the plan is shown
        for word in ("RESULT", "CONVERGED", "SETTLED", "%"):
            self.assertNotIn(word, printed)

    def test_a_later_call_that_repeats_a_child_on_record(self):
        Doors(HEX_STATE).study(self.project, [10.0, 5.0])
        on_record = _manifest_file(self.project).read_bytes()
        doors = Doors(HEX_STATE)
        with self.assertRaises(PipelineError) as caught:
            doors.study(self.project, [9.9])
        for word in ("9.9 mm", "10 mm", "40 x 4 x 4", "No size run was built"):
            self.assertIn(word, str(caught.exception))
        self.assertEqual(doors.hex.call_count + doors.run.call_count, 0)
        self.assertEqual(_manifest_file(self.project).read_bytes(), on_record)
        self.assertFalse(run_layout.run_root(self.project, run_layout.child_ref(BASE_RUN, 9.9)).exists())

    def test_a_size_on_record_may_be_solved_again_and_a_typed_value_twice_is_one(self):
        Doors(HEX_STATE).study(self.project, [10.0, 5.0])
        doors = Doors(HEX_STATE)
        doors.study(self.project, [10.0, 10.0])        # 10 replaces its own entry: no repeat
        self.assertEqual(doors.hex.call_count, 1)
        self.assertIn("10mm was entered twice", doors.out.getvalue())


class T4NoMesherType(ProjectCase):

    def test_a_record_without_or_with_an_unknown_mesher_type_is_refused(self):
        for state, found in (({"element_size": 3.5}, "missing"),
                             ({"element_size": 3.5, "mesher_type": "banana"}, "'banana'"),
                             ({"element_size": 3.5, "mesher_type": None}, "None")):
            with self.subTest(state=state):
                doors = Doors(state)
                with self.assertRaises(PipelineError) as caught:
                    doors.study(self.project, [5.0, 4.0])
                text = str(caught.exception)
                self.assertIn("mesher_type", text)
                self.assertIn(f"(found: {found})", text)
                self.assertIn("does not guess", text)
                self.assertNotIn("the hex mesher refuses", text)
                self.assertEqual(doors.hex.call_count + doors.tet.call_count + doors.run.call_count, 0)
                self.assertFalse(_study_folder(self.project).exists())


class T5HexMesherRefusesThePart(ProjectCase):

    def test_one_line_with_the_meshers_reason_and_nothing_on_disk(self):
        reason = ("Hex meshing needs a simple prismatic sweep; the classifier reported "
                  "NOT_SWEEPABLE: the part has a hole")
        doors = Doors(HEX_STATE, geometry_error=PipelineError(reason))
        with self.assertRaises(PipelineError) as caught:
            doors.study(self.project, [10.0, 5.0])
        text = str(caught.exception)
        self.assertEqual(text, f"No size run was built: the hex mesher refuses this part: {reason}")
        self.assertNotIn("NODE CEILING", text)
        self.assertNotIn("THICKNESS", text)
        self.assertEqual(doors.geometry.call_count, 1)
        self.assertEqual(doors.hex.call_count + doors.tet.call_count + doors.run.call_count, 0)
        self.assertFalse(_study_folder(self.project).exists())
        self.assertFalse(_manifest_file(self.project).exists())


class T6TetManifestKeepsItsKeys(ProjectCase):

    def test_keys_of_a_tet_manifest_and_of_its_records(self):
        Doors(TET_STATE).study(self.project, [5.0, 4.0, 3.0])
        manifest = json.loads(_manifest_file(self.project).read_text())
        self.assertEqual(sorted(manifest), ["base_element_size", "created_at",
                                            "displacement_extrapolation",
                                            "displacement_extrapolation_reason", "plots", "records",
                                            "run_name", "sizes", "stress_extrapolation",
                                            "stress_extrapolation_reason", "updated_at"])
        for record in manifest["records"]:
            self.assertEqual(sorted(record), ["element_size", "max_displacement", "nodes",
                                              "peak_mises", "peak_node", "peak_on_boundaries",
                                              "run_name"])
        section = report_writer._data_convergence(run_layout.run_root(self.project, BASE_RUN))
        for key in ("mesher_type", "element_type", "divisions", "refinement_note", "extrapolation_note"):
            self.assertNotIn(key, section["data"])
        self.assertNotIn("hexahedra", section["narrative"]["detail"])


class T7VerdictAndEstimate(ProjectCase):
    # 10.16, 10.04, 10.01 at 4, 2, 1 mm: a second-order series, so Richardson gives an estimate.
    VALUES = ((4.0, 10.16), (2.0, 10.04), (1.0, 10.01))

    def test_length_only_refinement_is_named_and_not_called_adequate(self):
        report = convergence.build_report([_hex_record(10.0, [40, 4, 4], 10.10),
                                           _hex_record(5.0, [80, 4, 4], 10.11)])
        self.assertIn("DISPLACEMENT: CONVERGENCE NOT ESTABLISHED. The last refinement moved it by "
                      "0.10%, within the 2% threshold, but did not refine all three directions.",
                      report)
        self.assertNotIn("HAS CONVERGED", report)
        self.assertIn("Refined along the length only (40 -> 80 elements, 4 x 4 across in both): "
                      "convergence is shown along the length only; the cross-section was not refined.",
                      report)
        self.assertNotIn("adequate", report)
        self.assertEqual(report.count(NO_ESTIMATE), 1)
        self.assertIn("20-node hexahedra", report)

    def test_adequate_only_when_all_three_counts_rose(self):
        report = convergence.build_report([_hex_record(5.0, [80, 4, 4], 10.10),
                                           _hex_record(2.5, [160, 8, 8], 10.11)])
        self.assertIn("adequate for displacement", report)
        self.assertIn("DISPLACEMENT HAS CONVERGED. The last refinement moved it by 0.10%,", report)
        self.assertIn("Refined in all three directions (80 x 4 x 4 -> 160 x 8 x 8 elements", report)
        self.assertEqual(report.count(NO_ESTIMATE), 1)

    def test_stress_and_plastic_strain_carry_the_limit_of_the_last_refinement(self):
        def records(last_divisions, mesher="hex"):
            out = []
            for size, divisions, v in ((10.0, [40, 4, 4], 10.00), (5.0, [80, 4, 4], 10.05),
                                       (2.5, last_divisions, 10.06)):
                record = dict(_hex_record(size, divisions, v), peak_mises=10 * v, max_peeq=0.01 * v,
                              peeq_clean=0.01 * v, peeq_clean_status="ok")
                if mesher == "tet":
                    del record["mesher_type"], record["divisions"]
                out.append(record)
            return out

        length_only = records([160, 4, 4])
        report = convergence.build_report(length_only)
        self.assertIn("PEAK STRESS: CONVERGENCE NOT ESTABLISHED, moving 0.10% on the last "
                      "refinement (not all three directions were refined).", report)
        self.assertNotIn("HAS CONVERGED", report)
        verdict = convergence.peeq_clean_assessment(length_only)
        self.assertEqual(verdict["state"], "provisional")
        self.assertEqual(verdict["why"], ["the last refinement did not refine all three directions"])
        self.assertIn("convergence is NOT established (PROVISIONAL): the last refinement did not "
                      "refine all three directions.", report)
        self.assertIs(convergence.refined_all_directions(length_only), False)

        all_three = records([160, 8, 8])
        report = convergence.build_report(all_three)
        self.assertIn("PEAK STRESS HAS CONVERGED, moving 0.10% on the last refinement.", report)
        self.assertEqual(convergence.peeq_clean_assessment(all_three)["state"], "converged")
        self.assertIs(convergence.refined_all_directions(all_three), True)

        tet = records(None, mesher="tet")
        report = convergence.build_report(tet)
        self.assertIn("DISPLACEMENT HAS CONVERGED", report)
        self.assertIn("PEAK STRESS HAS CONVERGED, moving 0.10% on the last refinement.", report)
        self.assertEqual(convergence.peeq_clean_assessment(tet)["state"], "converged")
        self.assertIsNone(convergence.refined_all_directions(tet))
        self.assertIsNone(convergence.refined_all_directions(length_only[:1]))

    def test_three_hex_records_give_no_estimate_and_the_same_values_as_tet_do(self):
        hex_records = [_hex_record(s, [int(400 / s), 4, 4], v) for s, v in self.VALUES]
        tet_records = [_tet_record(s, v) for s, v in self.VALUES]
        tet_report = convergence.build_report(tet_records)
        self.assertIn("Estimated true converged displacement", tet_report)
        self.assertNotIn(NO_ESTIMATE, tet_report)
        self.assertNotIn("hexahedra", tet_report)
        hex_report = convergence.build_report(hex_records)
        self.assertNotIn("Estimated true converged", hex_report)
        self.assertEqual(hex_report.count(NO_ESTIMATE), 1)
        self.assertEqual(convergence.HEX_NO_ESTIMATE_LINE, NO_ESTIMATE)

    def test_plastic_strain_of_a_hex_study_has_the_reason_hex_study(self):
        records = [dict(_hex_record(s, [int(400 / s), 4, 4], v), max_peeq=0.01 * v, peeq_clean=0.01 * v,
                        peeq_clean_status="ok") for s, v in self.VALUES]
        self.assertEqual(convergence.peeq_extrapolation(records), (None, "hex_study"))
        self.assertEqual(convergence.peeq_extrapolation(
            [_hex_record(s, [int(400 / s), 4, 4], v) for s, v in self.VALUES]), (None, None))

    def test_a_three_size_hex_study_never_extrapolates_and_the_report_says_the_line(self):
        doors = Doors(HEX_STATE)
        with mock.patch("tools.convergence.richardson_extrapolate") as richardson:
            outcome = doors.study(self.project, [10.0, 5.0, 4.0])
        self.assertEqual(richardson.call_count, 0)       # manifest, summary and both plots
        manifest = json.loads(_manifest_file(self.project).read_text())
        self.assertIsNone(manifest["displacement_extrapolation"])
        self.assertIsNone(manifest["stress_extrapolation"])
        self.assertEqual([r["divisions"] for r in manifest["records"]],
                         [[40, 4, 4], [80, 4, 4], [100, 4, 4]])
        # G6.5.2.j: these records carry cell_size; the finest three are refined along the length
        # only, so the reason is hex_not_all_directions and its line stands, not the hex_study one.
        direction = convergence.hex_direction_line(manifest["records"])
        self.assertIn("(40x4x4 -> 80x4x4 -> 100x4x4)", direction)
        self.assertEqual(manifest["displacement_extrapolation_reason"], "hex_not_all_directions")
        self.assertEqual(outcome["report"].count(NO_ESTIMATE), 0)
        self.assertEqual(outcome["report"].count(direction), 1)
        section = report_writer._data_convergence(run_layout.run_root(self.project, BASE_RUN))
        detail = section["narrative"]["detail"]
        self.assertEqual(detail.count(NO_ESTIMATE), 0)
        self.assertEqual(detail.count(direction), 1)
        self.assertIn("20-node hexahedra", detail)
        self.assertIn("Refined along the length only (80 -> 100 elements", detail)
        self.assertNotIn("true converged", detail)
        self.assertNotIn("good outcome", detail)
        self.assertNotIn("one or two more mesh sizes", detail)
        # G6.5.2.j: the stand-in solves give no stress (peak_on_boundaries null): the withheld word
        self.assertEqual(section["data"]["stress_extrapolation_null_reason"],
                         "boundary_status_unknown")
        self.assertIsNone(section["data"]["displacement_extrapolated_mm"])
        self.assertEqual(section["data"]["divisions"], [[40, 4, 4], [80, 4, 4], [100, 4, 4]])
        # the last refinement (80 -> 100 along the length only): the flag and the headline
        self.assertIs(section["data"]["refined_all_directions"], False)
        self.assertIsNot(section["data"]["displacement_converged"], True)
        self.assertNotEqual(section["narrative"]["headline"], "Displacement has converged")
        self.assertIn("40 x 4 x 4", report_writer._html_convergence(section))


class StressSizeOfAChild(ProjectCase):
    """The element size handed to the stress figure: the size stored in a hex child's mesh
    record (the stand-in state holds 20/3 mm), the typed size for a tet child."""

    def _sizes_handed(self, state, sizes):
        import numpy as np

        def fake_run(project_dir, run_name, export_vtu=True, verbose=False, quiet=False):
            results = run_layout.results_dir(run_layout.run_root(Path(project_dir), run_name))
            run_layout.raw_of_results(results).mkdir(parents=True, exist_ok=True)
            np.savez(run_layout.parsed_results_file(results), node_ids=np.arange(10),
                     disp_magnitude=np.full(10, 10.0), mises=np.full(10, 5.0))
            return 0

        doors = Doors(state)
        doors.run = mock.Mock(side_effect=fake_run)
        with mock.patch("tools.convergence._clean_peak_stress", return_value=None) as clean:
            doors.study(self.project, sizes)
        return [call.args[2] for call in clean.call_args_list]

    def test_hex_child_uses_the_stored_size(self):
        self.assertEqual(self._sizes_handed(HEX_STATE, [10.0, 5.0]), [20.0 / 3.0, 20.0 / 3.0])

    def test_tet_child_uses_the_typed_size(self):
        self.assertEqual(self._sizes_handed(TET_STATE, [5.0, 4.0]), [5.0, 4.0])


class T8OneStudyOneMesher(ProjectCase):

    def test_a_tet_study_on_record_under_a_hex_base_is_refused(self):
        Doors(TET_STATE).study(self.project, [5.0, 4.0])        # records with today's keys
        on_record = _manifest_file(self.project).read_bytes()
        doors = Doors(HEX_STATE)
        with self.assertRaises(PipelineError) as caught:
            doors.study(self.project, [2.5])
        self.assertEqual(str(caught.exception),
                         "The study on record was made with tet meshes and the base run is hex: "
                         f"delete the study (`fea delete-study {self.project.name} {BASE_RUN} --yes`) "
                         "and run it again.")
        self.assertEqual(doors.hex.call_count + doors.tet.call_count + doors.run.call_count, 0)
        self.assertEqual(doors.geometry.call_count, 0)
        self.assertEqual(_manifest_file(self.project).read_bytes(), on_record)

    def test_a_hex_study_on_record_under_a_tet_base_is_refused(self):
        Doors(HEX_STATE).study(self.project, [10.0, 5.0])
        on_record = _manifest_file(self.project).read_bytes()
        doors = Doors(TET_STATE)
        with self.assertRaises(PipelineError) as caught:
            doors.study(self.project, [4.0])
        self.assertIn("was made with hex meshes and the base run is tet", str(caught.exception))
        self.assertIn("fea delete-study", str(caught.exception))
        self.assertEqual(doors.hex.call_count + doors.tet.call_count + doors.run.call_count, 0)
        self.assertEqual(_manifest_file(self.project).read_bytes(), on_record)

    def test_a_call_that_solves_every_size_on_record_again_is_not_refused(self):
        Doors(TET_STATE).study(self.project, [5.0, 4.0])
        doors = Doors(HEX_STATE)
        doors.study(self.project, [5.0, 4.0])                   # nothing of the tet study is kept
        self.assertEqual(doors.hex.call_count, 2)
        manifest = json.loads(_manifest_file(self.project).read_text())
        self.assertEqual({r["mesher_type"] for r in manifest["records"]}, {"hex"})


if __name__ == "__main__":
    unittest.main()
