"""
O2.1 (chunk C3): the per-tag reaction force and moment probe.

  postprocessing.equilibrium.tag_resultant / tag_bounding_box_centre   (the arithmetic)
  tools.reaction_probe                                                 (the post-run command)
  cli.py                                                               (the `fea reaction` dispatch)

The synthetic cantilever face is a 3 x 3 grid of nodes (corners, mid-sides, centre) on x = 0, 20 x 20 mm,
centre (0, 10, 10). The reaction pattern is built from numbers written down here, with the answers worked
out by hand (never by reading the code under test): F_y = P / 9 per node (P = 500 N), F_x = -k (y - 10)
with k chosen so that the couple about the face centre is P L = 500 * 400 = 200000 N*mm, as in the
cantilever of the Tester's independent numbers. About the origin the x moment is -P * 10 = -5000 N*mm
(sign: M_x = r_y F_z - r_z F_y = -10 * 500).

DELIBERATE FAILURES: a mutant that drops the tag restriction of the mask, and one that uses the node mean
as the reference, are patched in and the same expected numbers must then NOT hold.

Run with:
    python -m unittest tests.test_reaction_probe -v
"""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

import cli
from core import run_layout
from core.logging_setup import PipelineError
from postprocessing import equilibrium
from tools import reaction_probe

P = 500.0
L = 400.0
GRID = [(y, z) for y in (0.0, 10.0, 20.0) for z in (0.0, 10.0, 20.0)]
IDS = list(range(1, 10))
K = P * L / sum((y - 10.0) ** 2 for y, _ in GRID)       # couple P L about the face centre


def cantilever_parsed():
    coordinates = np.array([[0.0, y, z] for y, z in GRID])
    force = np.zeros((9, 3))
    force[:, 1] = P / 9.0
    force[:, 0] = [-K * (y - 10.0) for y, _ in GRID]
    return {"node_ids": np.array(IDS), "coordinates": coordinates, "nodal_force": force}


class ArithmeticTests(unittest.TestCase):
    def setUp(self):
        self.parsed = cantilever_parsed()
        self.sets = {"FIXED_END": IDS}
        self.constraints = [{"target": "FIXED_END", "dof": [1, 2, 3]}]

    def test_force_and_moment_about_the_geometric_centre(self):
        r = equilibrium.tag_resultant(self.parsed, self.sets, self.constraints, "FIXED_END")
        np.testing.assert_allclose(r.force, [0.0, P, 0.0], atol=1e-9)
        np.testing.assert_allclose(r.moment, [0.0, 0.0, P * L], atol=1e-6)
        np.testing.assert_allclose(r.reference_point, [0.0, 10.0, 10.0])
        self.assertEqual(r.reference_method, "bounding_box_centre")
        self.assertEqual((r.node_count, r.nodes_in_set, r.dofs_held), (9, 9, [1, 2, 3]))

    def test_about_the_origin_the_x_moment_is_minus_5000(self):
        r = equilibrium.tag_resultant(self.parsed, self.sets, self.constraints, "FIXED_END", (0, 0, 0))
        self.assertAlmostEqual(r.moment[0], -P * 10.0, places=6)
        self.assertAlmostEqual(r.moment[2], P * L, places=4)
        self.assertEqual(r.reference_method, "user_supplied")

    def test_about_changes_the_moment_as_r_cross_F_says(self):
        centre = equilibrium.tag_resultant(self.parsed, self.sets, self.constraints, "FIXED_END")
        point = np.array([30.0, -7.0, 12.5])
        moved = equilibrium.tag_resultant(self.parsed, self.sets, self.constraints, "FIXED_END", point)
        # sum (r - p) x F = sum (r - c) x F - (p - c) x F_total
        expected = centre.moment - np.cross(point - centre.reference_point, centre.force)
        np.testing.assert_allclose(moved.moment, expected, atol=1e-6)
        self.assertGreater(np.linalg.norm(moved.moment - centre.moment), 1000.0)

    def test_bounding_box_centre_is_not_the_node_mean(self):
        parsed = cantilever_parsed()
        # three more nodes crowded at one edge, as the mid-side nodes of a quadratic face crowd the mean
        parsed["node_ids"] = np.array(IDS + [10, 11, 12])
        parsed["coordinates"] = np.vstack([parsed["coordinates"], [[0, 0, 5], [0, 0, 10], [0, 0, 15]]])
        parsed["nodal_force"] = np.vstack([parsed["nodal_force"], np.zeros((3, 3))])
        sets = {"FIXED_END": IDS + [10, 11, 12]}
        centre = equilibrium.tag_bounding_box_centre(parsed, sets, "FIXED_END")
        np.testing.assert_allclose(centre, [0.0, 10.0, 10.0])
        self.assertGreater(np.linalg.norm(parsed["coordinates"].mean(axis=0) - centre), 1.0)

    def test_the_mask_is_the_tags_own_entries_only(self):
        # node 3 is shared: tag A holds dof 1 there, tag B holds dof 2. B's y force must not enter A.
        parsed = {"node_ids": np.array([1, 2, 3, 4]),
                  "coordinates": np.array([[0, 0, 0], [0, 1, 0], [0, 2, 0], [0, 3, 0.0]]),
                  "nodal_force": np.array([[10, 99, 99], [20, 99, 99], [30, 7, 99], [99, 40, 99.0]])}
        sets = {"A": [1, 2, 3], "B": [3, 4]}
        constraints = [{"target": "A", "dof": [1]}, {"target": "B", "dof": [2]}]
        a = equilibrium.tag_resultant(parsed, sets, constraints, "A", (0, 0, 0))
        b = equilibrium.tag_resultant(parsed, sets, constraints, "B", (0, 0, 0))
        np.testing.assert_allclose(a.force, [60.0, 0.0, 0.0])      # not 7 added in y
        np.testing.assert_allclose(b.force, [0.0, 47.0, 0.0])      # node 3 counted here too
        # the sums overlap on the shared node's own DOFs only if both hold the SAME dof (not here)
        self.assertEqual(a.node_count, 3)

    def test_a_mutant_without_the_tag_restriction_fails_the_same_expectation(self):
        parsed = {"node_ids": np.array([1, 2, 3, 4]), "coordinates": np.zeros((4, 3)),
                  "nodal_force": np.array([[10, 99, 99], [20, 99, 99], [30, 7, 99], [99, 40, 99.0]])}
        sets = {"A": [1, 2, 3], "B": [3, 4]}
        constraints = [{"target": "A", "dof": [1]}, {"target": "B", "dof": [2]}]
        real = equilibrium.constrained_reaction

        def union_mask(parsed_, sets_, constraints_, gravity=None):      # the mutant: ignores the restriction
            return real(parsed_, sets_, constraints, gravity)

        with mock.patch.object(equilibrium, "constrained_reaction", union_mask):
            mutated = equilibrium.tag_resultant(parsed, sets, constraints, "A", (0, 0, 0))
        self.assertFalse(np.allclose(mutated.force, [60.0, 0.0, 0.0]),
                         "dropping the tag restriction must change the answer: this test has teeth")
        self.assertAlmostEqual(mutated.force[1], 47.0)

    def test_a_wrong_reference_mutant_fails(self):
        real = equilibrium.tag_resultant(self.parsed, self.sets, self.constraints, "FIXED_END", None)
        node_mean = lambda parsed, sets, tag: np.asarray(parsed["coordinates"]).mean(axis=0) + 1.0
        with mock.patch.object(equilibrium, "tag_bounding_box_centre", node_mean):
            wrong = equilibrium.tag_resultant(self.parsed, self.sets, self.constraints, "FIXED_END", None)
        self.assertFalse(np.allclose(wrong.moment, real.moment, atol=1.0))
        np.testing.assert_allclose(real.moment, [0.0, 0.0, P * L], atol=1e-6)

    def test_refusals_of_the_function(self):
        with self.assertRaises(PipelineError):
            equilibrium.tag_resultant(self.parsed, self.sets, self.constraints, "NOPE")
        with self.assertRaises(PipelineError):
            equilibrium.tag_resultant(self.parsed, {"FIXED_END": []}, self.constraints, "FIXED_END")
        with self.assertRaises(PipelineError):
            equilibrium.tag_resultant(self.parsed, self.sets, self.constraints, "FIXED_END", (0, 0))
        with self.assertRaises(PipelineError):
            equilibrium.tag_resultant(self.parsed, self.sets, self.constraints, "FIXED_END",
                                      (0, float("nan"), 0))


class NodeSetReaderTests(unittest.TestCase):
    def test_reads_lists_generate_and_ignores_other_keywords(self):
        with tempfile.TemporaryDirectory() as tmp:
            inp = Path(tmp) / "a.inp"
            inp.write_text("** comment\n*NODE\n1,0,0,0\n*NSET,NSET=fixed_end\n1,2,3,\n4\n"
                           "*NSET,NSET=GEN,GENERATE\n10,20,5\n*ELEMENT,TYPE=C3D10\n5,6,7\n",
                           encoding="utf-8")
            sets = reaction_probe.read_node_sets(inp)
        self.assertEqual(sets["FIXED_END"], [1, 2, 3, 4])
        self.assertEqual(sets["GEN"], [10, 15, 20])
        self.assertEqual(set(sets), {"FIXED_END", "GEN"})


CONFIG = """MATERIAL = "ss304"
CONSTRAINTS = {constraints}
LOADS = {loads}
{extra}
"""


def make_run(tmp, constraints, loads, extra="", parsed=None, sets=None, results=True, inp=True):
    """A synthetic solved run on disk: run_config.py, results/raw/<job>.inp, parsed_results.npz."""
    project = Path(tmp) / "projects" / "p"
    run_dir = run_layout.run_root(project, "r1")
    run_dir.mkdir(parents=True)
    run_layout.config_file(run_dir).write_text(
        CONFIG.format(constraints=repr(constraints), loads=repr(loads), extra=extra), encoding="utf-8")
    raw = run_layout.raw_dir(run_dir)
    raw.mkdir(parents=True)
    sets = sets if sets is not None else {"FIXED_END": IDS, "LOAD_FACE": [20, 21], "YMIN": [1, 4, 7]}
    if inp:
        text = "".join(f"*NSET,NSET={n}\n" + ",".join(map(str, ids)) + "\n" for n, ids in sets.items())
        (raw / "p_r1.inp").write_text(text, encoding="utf-8")
    if results:
        parsed = parsed if parsed is not None else cantilever_parsed()
        np.savez(run_layout.parsed_results_file(run_layout.results_dir(run_dir)), **parsed)
    return project


def run_probe(project, tag, *extra, as_json=True):
    argv = [str(project), "r1", tag, *extra] + (["--json"] if as_json else [])
    out = io.StringIO()
    with redirect_stdout(out):
        code = reaction_probe.main(argv)
    return code, out.getvalue()


CANTILEVER = dict(constraints=[{"target": "FIXED_END", "dof": [1, 2, 3]}],
                  loads=[{"target": "LOAD_FACE", "type": "force", "vector": [0, -P, 0]}])


class ProbeCommandTests(unittest.TestCase):
    def test_ok_cantilever_result_is_structured(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = make_run(tmp, **CANTILEVER)
            code, out = run_probe(project, "fixed_end", "--about", "0,10,10")
        self.assertEqual(code, 0)
        res = json.loads(out)
        self.assertEqual(res["status"], "ok")
        self.assertIsNone(res["reason"])
        np.testing.assert_allclose(res["force"], [0, P, 0], atol=1e-9)
        np.testing.assert_allclose(res["moment"], [0, 0, P * L], atol=1e-6)
        self.assertAlmostEqual(res["force_magnitude"], P)
        self.assertEqual(res["reference_method"], "user_supplied")
        self.assertEqual(res["dofs_held"], [1, 2, 3])
        self.assertEqual(res["node_count"], 9)
        self.assertEqual(res["tag"], "FIXED_END")
        self.assertEqual(res["run"], "p/r1")
        for key in ("run_config", "parsed_results", "solver_input"):
            self.assertIn(key, res["source_files"])
        self.assertIn("RF is the force the support exerts on the body", res["sign_convention"])
        self.assertTrue(res["disclaimer"])
        self.assertEqual(res["shared_nodes"]["count"], 3)      # YMIN shares 3 nodes, LOAD_FACE none

    def test_default_reference_is_named_and_geometric(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = make_run(tmp, **CANTILEVER)
            code, out = run_probe(project, "FIXED_END")
        res = json.loads(out)
        self.assertEqual(res["reference_method"], "bounding_box_centre")
        np.testing.assert_allclose(res["reference_point"], [0, 10, 10])
        np.testing.assert_allclose(res["moment"], [0, 0, P * L], atol=1e-6)

    def test_about_the_origin_gives_minus_5000_in_x(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = make_run(tmp, **CANTILEVER)
            code, out = run_probe(project, "FIXED_END", "--about", "0,0,0")
        self.assertAlmostEqual(json.loads(out)["moment"][0], -5000.0, places=6)

    def test_text_is_printed_from_the_same_dict(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = make_run(tmp, **CANTILEVER)
            code, text = run_probe(project, "FIXED_END", as_json=False)
        self.assertEqual(code, 0)
        for fragment in ("status: ok", "bounding_box_centre", "Force  (N)", "Moment (N*mm)",
                         "Shared nodes with YMIN", "DIRECTION ONLY"):
            self.assertIn(fragment, text)

    def refused(self, tag, code_expected="reason", **make):
        with tempfile.TemporaryDirectory() as tmp:
            project = make_run(tmp, **{**CANTILEVER, **make})
            code, out = run_probe(project, tag)
        res = json.loads(out)
        self.assertEqual(code, 1)
        self.assertEqual(res["status"], "refused")
        return res

    def test_unknown_tag_is_refused(self):
        res = self.refused("NOPE")
        self.assertEqual(res["reason"], "unknown_tag")
        self.assertIn("NOPE", res["message"])

    def test_tag_without_held_dof_is_refused(self):
        res = self.refused("YMIN")           # in the run, no boundary condition
        self.assertEqual(res["reason"], "no_held_dof")
        self.assertIn("internal-force sum", res["message"])

    def test_loaded_face_is_refused(self):
        res = self.refused("LOAD_FACE")
        self.assertEqual(res["reason"], "loaded_tag")
        self.assertIn("not a support reaction", res["message"])

    def test_the_three_refusals_have_distinct_codes_and_messages(self):
        results = [self.refused(t) for t in ("NOPE", "YMIN", "LOAD_FACE")]
        self.assertEqual(len({r["reason"] for r in results}), 3)
        self.assertEqual(len({r["message"] for r in results}), 3)

    def test_run_without_results_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = make_run(tmp, results=False, **CANTILEVER)
            code, out = run_probe(project, "FIXED_END")
        self.assertEqual((code, json.loads(out)["reason"]), (1, "no_results"))

    def test_missing_run_and_missing_input_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = make_run(tmp, inp=False, **CANTILEVER)
            code, out = run_probe(project, "FIXED_END")
            self.assertEqual((code, json.loads(out)["reason"]), (1, "no_input"))
            out = io.StringIO()
            with redirect_stdout(out):
                code = reaction_probe.main([str(project), "nope", "FIXED_END", "--json"])
            self.assertEqual((code, json.loads(out.getvalue())["reason"]), (1, "run_not_found"))

    def test_gravity_run_is_refused_loudly(self):
        extra = 'GRAVITY = {"direction": [0, 0, -1], "g": 9810.0}'
        with tempfile.TemporaryDirectory() as tmp:
            project = make_run(tmp, constraints=CANTILEVER["constraints"], loads=[], extra=extra)
            code, out = run_probe(project, "FIXED_END")
        res = json.loads(out)
        self.assertEqual((code, res["reason"]), (1, "gravity_run"))
        self.assertIn("build_metadata", res["message"].replace("(build_metadata)", "build_metadata"))

    def test_nonlinear_run_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = make_run(tmp, extra='ANALYSIS = {"nlgeom": True}', **CANTILEVER)
            code, out = run_probe(project, "FIXED_END")
        self.assertEqual((code, json.loads(out)["reason"]), (1, "nonlinear_run"))

    def test_unreadable_config_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = make_run(tmp, extra="raise RuntimeError('boom')", **CANTILEVER)
            code, out = run_probe(project, "FIXED_END")
        res = json.loads(out)
        self.assertEqual((code, res["reason"]), (1, "no_config"))
        self.assertIn("boom", res["message"])

    def test_valued_entry_is_not_refused_and_says_so(self):
        # bar driven by a prescribed displacement: LOAD_FACE holds dof 1 with a value, no loads
        coordinates = np.array([[400.0, y, z] for y, z in GRID])
        force = np.zeros((9, 3))
        force[:, 0] = 19300.0 / 9.0
        parsed = {"node_ids": np.array(IDS), "coordinates": coordinates, "nodal_force": force}
        constraints = [{"target": "LOAD_FACE", "dof": [1], "value": 0.1}]
        with tempfile.TemporaryDirectory() as tmp:
            project = make_run(tmp, constraints=constraints, loads=[], parsed=parsed,
                               sets={"LOAD_FACE": IDS})
            code, out = run_probe(project, "LOAD_FACE")
            _, text = run_probe(project, "LOAD_FACE", as_json=False)
        res = json.loads(out)
        self.assertEqual(code, 0)
        np.testing.assert_allclose(res["force"], [19300.0, 0, 0], atol=1e-6)
        self.assertEqual(res["entries"], [{"dof": [1], "value_mm": 0.1}])
        self.assertTrue(any("prescribed displacement" in d for d in res["disclaimer"]))
        self.assertIn("prescribed displacement 0.1 mm", text)

    def test_shared_node_with_a_different_dof_is_allowed_and_noted(self):
        # A holds dof 1, B holds dof 2 on the shared node 3: no node-DOF is held twice, so both are ok.
        constraints = [{"target": "A", "dof": [1]}, {"target": "B", "dof": [2]}]
        parsed = {"node_ids": np.array([1, 2, 3]), "coordinates": np.zeros((3, 3)),
                  "nodal_force": np.array([[1.0, 0, 0], [2.0, 0, 0], [4.0, 5, 0]])}
        with tempfile.TemporaryDirectory() as tmp:
            project = make_run(tmp, constraints=constraints, loads=[], parsed=parsed,
                               sets={"A": [1, 2, 3], "B": [3]})
            code_a, out_a = run_probe(project, "A")
            code_b, out_b = run_probe(project, "B")
        a, b = json.loads(out_a), json.loads(out_b)
        self.assertEqual((code_a, code_b), (0, 0))
        self.assertEqual(a["shared_nodes"]["count"], 1)
        np.testing.assert_allclose(a["force"], [7.0, 0, 0])
        np.testing.assert_allclose(b["force"], [0, 5.0, 0])

    def test_a_node_dof_held_by_two_entries_is_refused_dof_held_twice(self):
        # The YMIN / FIXED_END case: CalculiX prints RF = 0 at a doubly held node-DOF, so any sum is
        # an undercount. Both tags are refused, each naming the other, the dof and the node count.
        constraints = [{"target": "A", "dof": [1]}, {"target": "B", "dof": [1, 2]}]
        parsed = {"node_ids": np.array([1, 2, 3]), "coordinates": np.zeros((3, 3)),
                  "nodal_force": np.array([[1.0, 0, 0], [2.0, 0, 0], [0.0, 0, 0]])}
        with tempfile.TemporaryDirectory() as tmp:
            project = make_run(tmp, constraints=constraints, loads=[], parsed=parsed,
                               sets={"A": [1, 2, 3], "B": [3]})
            code_a, out_a = run_probe(project, "A")
            code_b, out_b = run_probe(project, "B")
            _, text_a = run_probe(project, "A", as_json=False)
        a, b = json.loads(out_a), json.loads(out_b)
        for res, other, code in ((a, "B", code_a), (b, "A", code_b)):
            self.assertEqual(code, 1)
            self.assertEqual((res["status"], res["reason"]), ("refused", "dof_held_twice"))
            self.assertNotIn("force", res)
            self.assertIn(other, res["message"])
            self.assertIn("zero reaction", res["message"])
            self.assertEqual(res["held_twice"], [{"other_tag": other, "dof": 1, "nodes": 1}])
        self.assertIn("1 nodes", a["message"])
        self.assertIn("dof_held_twice", text_a)

    def test_a_valued_entry_on_a_shared_dof_is_refused_too(self):
        constraints = [{"target": "A", "dof": [1]}, {"target": "B", "dof": [1], "value": 0.1}]
        with tempfile.TemporaryDirectory() as tmp:
            project = make_run(tmp, constraints=constraints, loads=[], sets={"A": [1, 2, 3], "B": [3]})
            code, out = run_probe(project, "A")
        self.assertEqual((code, json.loads(out)["reason"]), (1, "dof_held_twice"))

    def test_a_mutant_without_the_dof_held_twice_check_fails_the_refusal_test(self):
        constraints = [{"target": "A", "dof": [1]}, {"target": "B", "dof": [1, 2]}]
        with tempfile.TemporaryDirectory() as tmp:
            project = make_run(tmp, constraints=constraints, loads=[], sets={"A": [1, 2, 3], "B": [3]})
            with mock.patch.object(reaction_probe, "_doubly_held", lambda *a, **k: {}):
                code, out = run_probe(project, "A")
        # the mutant returns a number again, which the refusal test above forbids
        self.assertEqual(code, 0)
        self.assertNotEqual(json.loads(out)["reason"], "dof_held_twice")

    def test_bad_about_is_a_usage_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = make_run(tmp, **CANTILEVER)
            with self.assertRaises(SystemExit) as caught, redirect_stdout(io.StringIO()), \
                    mock.patch("sys.stderr", io.StringIO()):
                reaction_probe.main([str(project), "r1", "FIXED_END", "--about", "1,2"])
        self.assertEqual(caught.exception.code, 2)

    def test_exit_code_zero_only_for_ok(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = make_run(tmp, **CANTILEVER)
            self.assertEqual(run_probe(project, "FIXED_END")[0], 0)
            self.assertNotEqual(run_probe(project, "YMIN")[0], 0)


class CommandWiringTests(unittest.TestCase):
    def test_usage_lists_the_command(self):
        self.assertIn("fea reaction <project> <run> <TAG>", cli.USAGE)

    def test_dispatch_calls_the_module_with_the_arguments(self):
        calls = []
        with mock.patch.object(cli, "execute_module", lambda m, a: calls.append((m, a)) or 0), \
                mock.patch.object(cli, "resolve_project", lambda n: n):
            code = cli.main(["reaction", "p", "r1", "FIXED_END", "--about", "0,10,10", "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(calls, [("tools.reaction_probe",
                                  [cli.project_path("p"), "r1", "FIXED_END", "--about", "0,10,10", "--json"])])

    def test_missing_run_or_tag_is_a_usage_error_not_a_guess(self):
        with mock.patch.object(cli, "execute_module", lambda m, a: self.fail("must not run")), \
                mock.patch.object(cli, "resolve_project", lambda n: n), redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["reaction", "p"]), 2)
            self.assertEqual(cli.main(["reaction", "p", "r1"]), 2)
            self.assertEqual(cli.main(["reaction", "p", "r1", "--json"]), 2)


class BannerTests(unittest.TestCase):
    """`fea reaction ... --json` is PURE JSON on stdout; other commands keep their banner."""

    HARNESS = (
        "import subprocess, sys\n"
        "import cli\n"
        "real = subprocess.run\n"
        "tmp = sys.argv[1]\n"
        "cli.resolve_project = lambda name: name\n"
        "cli.subprocess.run = lambda cmd, **kw: real([tmp if c == cli.project_path('p') else c for c in cmd], **kw)\n"
        "sys.exit(cli.main(sys.argv[2:]))\n")

    def _run_cli_through_pipe(self, project, argv):
        """The real cli.main -> execute_module -> child path with stdout a pipe (capture_output).
        Only the project folder is redirected to a temp folder, nothing is written in the repo."""
        import subprocess
        import sys
        return subprocess.run([sys.executable, "-c", self.HARNESS, str(project), *argv],
                              capture_output=True, text=True, cwd=str(cli.PROJECT_ROOT))

    def test_json_stdout_through_a_real_pipe_is_pure_json_for_ok_and_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = make_run(tmp, **CANTILEVER)
            for tag, status in (("FIXED_END", "ok"), ("YMIN", "refused")):
                done = self._run_cli_through_pipe(project, ["reaction", "p", "r1", tag, "--json"])
                self.assertEqual(json.loads(done.stdout)["status"], status, done.stdout + done.stderr)
                self.assertTrue(done.stdout.lstrip().startswith("{"), done.stdout[:80])
            text = self._run_cli_through_pipe(project, ["reaction", "p", "r1", "FIXED_END"])
            self.assertIn("$ python -m tools.reaction_probe", text.stdout)   # no --json: banner kept

    def test_the_reaction_banner_is_kept_without_json_and_for_other_modules(self):
        for module, args, banner in (("tools.reaction_probe", ["projects/p", "r1", "T"], True),
                                     ("tools.convergence", ["projects/p", "r1", "--sizes", "5,4"], True),
                                     ("tools.reaction_probe", [cli.project_path("p"), "r1", "T", "--json"], False)):
            out = io.StringIO()
            with mock.patch.object(cli.subprocess, "run", return_value=mock.Mock(returncode=0)), \
                    redirect_stdout(out):
                cli.execute_module(module, args)
            expected = "\n  $ " + " ".join(["python", "-m", module, *args]) + "\n\n"
            self.assertEqual(out.getvalue(), expected if banner else "")

    def test_a_mutant_restoring_the_json_banner_fails_the_pure_json_check(self):
        # The same pure-JSON check run against a cli whose execute_module always prints the banner.
        mutant = self.HARNESS.replace(
            "sys.exit(", "import re\nsrc = open(cli.__file__).read()\n"
            "assert 'module == \"tools.reaction_probe\" and \"--json\" in arguments' in src\n"
            "orig = cli.execute_module\n"
            "cli.execute_module = lambda m, a: (print('\\n  $ x\\n'), orig(m, a))[1]\n"
            "sys.exit(")
        with tempfile.TemporaryDirectory() as tmp:
            project = make_run(tmp, **CANTILEVER)
            import subprocess
            import sys
            done = subprocess.run([sys.executable, "-c", mutant, str(project),
                                   "reaction", "p", "r1", "FIXED_END", "--json"],
                                  capture_output=True, text=True, cwd=str(cli.PROJECT_ROOT))
        with self.assertRaises(ValueError):
            json.loads(done.stdout)


class ModuleCouplingTests(unittest.TestCase):
    def test_the_probe_imports_neither_run_py_nor_convergence(self):
        source = Path(reaction_probe.__file__).read_text(encoding="utf-8")
        for line in source.splitlines():
            if line.startswith(("import ", "from ")):
                self.assertNotIn("convergence", line)
                self.assertFalse(line.startswith(("import run", "from run ")), line)
        self.assertIn("load_config_module", source)
        self.assertNotIn("reaction_moment_about_origin", source)


if __name__ == "__main__":
    unittest.main()
