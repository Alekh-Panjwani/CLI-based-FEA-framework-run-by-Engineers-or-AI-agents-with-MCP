"""GM.3.2.b1: a hex node target is met by an exact search, or stops before anything is built.

Beam 400 x 20 x 20 mm, 20-node bricks. Node count of nx x n x n elements (closed form, written
here by hand and not taken from the code): n = 4: 90 nx + 65; n = 6: 182 nx + 133; n = 8:
306 nx + 225. No test of this file starts a mesher: (a) is arithmetic, (b) replaces the hex
build by a stand-in, (c) gives the tool a child that prints the terminal's body.
"""

import contextlib
import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core import mesh_json, resource_policy as policy, run_layout
from meshing import mesh_sizing as sizing
from tools import mesh_cli

from tests import _project_builder as beam
from tests.test_stop_wording_g2182 import _measure
from tests.test_wording_g2212 import GEOMETRY

L, SIDE = 400.0, 20.0


def n4(nx):
    return 90 * nx + 65


def n6(nx):
    return 182 * nx + 133


def n8(nx):
    return 306 * nx + 225


def thick(h):
    """The thickness check of this beam, by hand: at least two elements across 20 mm."""
    return SIDE / h >= 2


def candidates():
    return sizing.hex_candidates(L, SIDE, SIDE, 2.5, 200.0, size_ok=thick)


def choose(target, ceiling=None):
    """The choice; with a ceiling, a stop names only what the ceiling and the thickness check accept."""
    named = None if ceiling is None else (lambda c: c.nodes <= ceiling and thick(c.size))
    return sizing.choose_hex_candidate(target, candidates()[0], named)


def rebuilt(mesh):
    """The count the ONE size rule gives when the size named is given back as a size."""
    return sizing.hex_node_count(*sizing.hex_divisions_for_size(mesh.size, L, SIDE, SIDE))


class Search(unittest.TestCase):
    """(a) the search alone."""

    def test_13000_stops_and_names_the_two_neighbours(self):
        chosen, reason, below, above = choose(13_000)
        self.assertIsNone(chosen)
        self.assertEqual(reason, "gap")
        self.assertEqual((below.nodes, below.divisions), (9_065, (100, 4, 4)))
        self.assertEqual((above.nodes, above.divisions), (18_333, (100, 6, 6)))
        self.assertEqual((n4(100), n6(100)), (9_065, 18_333))
        self.assertEqual((below.size, above.size), (4.01, 3.99))
        self.assertEqual((rebuilt(below), rebuilt(above)), (9_065, 18_333))

    def test_targets_inside_a_family_give_the_nearest_mesh(self):
        for target, nodes, divisions, size in ((7_000, 6_995, (77, 4, 4), 5.195),
                                               (22_000, 21_973, (120, 6, 6), 3.333)):
            chosen, reason, below, above = choose(target)
            self.assertEqual((reason, below, above), (None, None, None), target)
            self.assertEqual((chosen.nodes, chosen.divisions, chosen.size), (nodes, divisions, size))
            self.assertEqual(rebuilt(chosen), nodes)
        self.assertEqual((n4(77), n6(120)), (6_995, 21_973))

    def test_two_meshes_equally_near_are_a_tie_and_nothing_is_chosen(self):
        chosen, reason, below, above = choose(7_040)       # 6,995 and 7,085 are both 45 away
        self.assertIsNone(chosen)
        self.assertEqual(reason, "tie")
        self.assertEqual((below.nodes, above.nodes), (6_995, 7_085))
        self.assertEqual((below.divisions, above.divisions), ((77, 4, 4), (78, 4, 4)))
        self.assertEqual((rebuilt(below), rebuilt(above)), (6_995, 7_085))

    def test_the_ends_of_the_window_are_inside(self):
        self.assertEqual(sizing.target_window(12_950), (9_065, 16_835))
        self.assertEqual(sizing.target_window(13_000), (9_100, 16_900))
        for target, nodes in ((12_949, 9_065), (12_950, 9_065), (14_103, 18_333)):
            chosen = choose(target)[0]
            self.assertIsNotNone(chosen, target)
            self.assertEqual(chosen.nodes, nodes, target)
        for target in (12_951, 14_102):
            chosen, reason, below, above = choose(target)
            self.assertEqual((chosen, reason), (None, "gap"), target)
            self.assertEqual((below.nodes, above.nodes), (9_065, 18_333), target)

    def test_every_whole_target_ends_inside_its_window_or_stops(self):
        found = candidates()[0]
        counts = sorted(c.nodes for c in found)
        gaps, ties = [], 0
        for target in range(5_000, 50_001):
            chosen, reason, below, above = sizing.choose_hex_candidate(target, found)
            if reason == "gap":
                gaps.append(target)
                continue
            if reason == "tie":
                ties += 1
                self.assertEqual(target - below.nodes, above.nodes - target)
                continue
            self.assertTrue(7 * target <= 10 * chosen.nodes <= 13 * target, target)
            self.assertEqual(abs(chosen.nodes - target), min(abs(c - target) for c in counts), target)
        self.assertEqual(gaps, list(range(12_951, 14_103)))
        self.assertGreater(ties, 0)

    def test_every_candidate_maps_back_and_the_checks_take_no_part_in_the_choice(self):
        found, narrow = candidates()
        self.assertEqual(narrow, 0)
        for mesh in found:
            self.assertEqual(rebuilt(mesh), mesh.nodes)
            self.assertEqual(mesh.size, round(mesh.size, 3))
        self.assertEqual(max(c.nodes for c in found), n8(160))          # 49,185, the finest size 2.5 mm
        coarse = next(c for c in found if c.divisions == (40, 4, 4))     # its interval runs over 10 mm:
        self.assertEqual((coarse.nodes, coarse.size), (3_665, 9.938))    # the size comes from the part up to 10 mm
        self.assertLessEqual(coarse.size, 10.0)
        thin = next(c for c in found if c.divisions == (39, 4, 4))       # every size of it is above 10 mm:
        self.assertEqual(thin.nodes, n4(39))                             # still a mesh of the rule; the
        self.assertFalse(thick(thin.size))                               # thickness check stops it later
        # a ceiling does not move the choice: 6,995 stays the mesh of 7,000 under a ceiling of 6,000
        self.assertEqual(choose(7_000, ceiling=6_000)[0].nodes, 6_995)
        self.assertEqual(choose(n4(39))[0].divisions, (39, 4, 4))

    def test_a_stop_names_only_what_the_checks_accept(self):
        chosen, reason, below, above = choose(13_000, ceiling=15_000)
        self.assertEqual((chosen, reason, below.nodes, above), (None, "gap", 9_065, None))
        chosen, reason, below, above = choose(7_040, ceiling=7_000)      # 7,085 ties and is above the ceiling
        self.assertEqual((chosen, reason, below.nodes, above), (None, "tie", 6_995, None))


class _Door(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.project = beam.make_project(Path(holder.name).resolve())
        beam.write_run(self.project, "r1")
        self.run_dir = run_layout.run_root(self.project, "r1")
        self.built = []

        def stand_in(project_dir, run_name, nx, na, nb, tag_a, tag_b):
            self.built.append((nx, na, nb))
            return {"nodes": sizing.hex_node_count(nx, na, nb)}

        for target, attribute, value in (
                (sizing, "hex_geometry", mock.Mock(return_value=dict(GEOMETRY))),
                (sizing, "measure_part", mock.Mock(return_value=_measure())),
                (policy, "installed_ram_bytes", mock.Mock(return_value=8 * 1024 ** 3))):
            patcher = mock.patch.object(target, attribute, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch("tools.mesh_menu.build_run_hex_mesh", side_effect=stand_in)
        patcher.start()
        self.addCleanup(patcher.stop)

    def files(self):
        return {str(path.relative_to(self.project)): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted(self.project.rglob("*")) if path.is_file()}

    def human(self, *words):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = mesh_cli.main([str(self.project), "r1", *words])
        return code, out.getvalue(), err.getvalue()

    def body(self, *words):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return mesh_cli.json_body([str(self.project), "r1", *words])

    def hold_a_mesh(self):
        mesh = run_layout.mesh_file(self.run_dir)
        mesh.parent.mkdir(parents=True, exist_ok=True)
        mesh.write_bytes(b"an older mesh\n")
        run_layout.mesh_state_file(self.run_dir).write_text('{"older": true}\n', encoding="utf-8")


class Door(_Door):
    """(b) `fea mesh --hex --target-nodes`, human and --json, with the build replaced."""

    def assert_stop_line(self, line):
        self.assertEqual(line.count("\n"), 0)
        for part in ("9,065 nodes (100 x 4 x 4 divisions, --size 4.01)",
                     "18,333 nodes (100 x 6 x 6 divisions, --size 3.99)", "13,000", "Nothing was built"):
            self.assertIn(part, line)

    def test_gap_stops_before_the_build_and_changes_no_file(self):
        for prepare in (lambda: None, self.hold_a_mesh):
            prepare()
            before = self.files()
            code, out, err = self.human("--hex", "--target-nodes", "13000")
            self.assertEqual((code, out), (3, ""))
            self.assertIn("NODE TARGET UNDECIDED", err)
            self.assertNotIn("RESOURCE STOP", err)
            body = self.body("--hex", "--target-nodes", "13000")
            self.assertEqual(self.files(), before)
            self.assertEqual(self.built, [])
            self.assertEqual((body["status"], body["exit_code"]), ("target_undecided", 3))
            self.assertEqual(set(body), set(mesh_json.KEYS))
            self.assert_stop_line(body["message"])
            self.assertIn(body["message"], err)
            self.assertEqual(body["error"], body["message"])
            self.assertEqual(body["reason"], "gap")
            self.assertEqual(body["nearest_below"], {"nodes": 9_065, "divisions": [100, 4, 4], "size": 4.01})
            self.assertEqual(body["nearest_above"], {"nodes": 18_333, "divisions": [100, 6, 6], "size": 3.99})
            self.assertEqual((body["stop"], body["stop_reason"], body["mesh_path"], body["mesh_state_path"],
                              body["nodes"]), (None, None, None, None, None))
            self.assertEqual((body["project"], body["run"], body["run_folder"]),
                             (self.project.name, "r1", str(self.run_dir)))

    def test_tie_stops_and_names_both(self):
        before = self.files()
        code, _, err = self.human("--hex", "--target-nodes", "7040")
        body = self.body("--hex", "--target-nodes", "7040")
        self.assertEqual((code, body["status"], body["exit_code"], body["reason"]),
                         (3, "target_undecided", 3, "tie"))
        self.assertIn("two meshes equally near", body["message"])
        self.assertIn(body["message"], err)
        self.assertEqual((body["nearest_below"]["nodes"], body["nearest_above"]["nodes"]), (6_995, 7_085))
        self.assertEqual((self.built, self.files()), ([], before))

    def test_a_target_inside_the_window_builds_once(self):
        body = self.body("--hex", "--target-nodes", "7000")
        self.assertEqual((body["status"], body["exit_code"]), ("ok", 0), body["message"])
        self.assertEqual(self.built, [(77, 4, 4)])
        self.assertEqual((body["nodes"], body["divisions"], body["size"], body["iterations"]),
                         (6_995, [77, 4, 4], 5.195, 1))
        self.assertEqual((body["reason"], body["nearest_below"], body["nearest_above"]), (None, None, None))
        code, out, _ = self.human("--hex", "--target-nodes", "12950")
        self.assertEqual(code, 0)
        self.assertIn("9,065 nodes", out)
        self.assertEqual(self.built, [(77, 4, 4), (100, 4, 4)])

    def test_the_default_target_stops_too_and_says_it_is_the_default(self):
        with mock.patch.object(policy, "TARGET_NODES_LINEAR", 13_000):
            body = self.body("--hex")
        self.assertEqual((body["status"], body["reason"]), ("target_undecided", "gap"))
        self.assertIn("the default target of 13,000 nodes for a linear run", body["message"])
        self.assertEqual(self.built, [])
        body = self.body("--hex")                                   # the real default, 20,000
        self.assertEqual((body["status"], body["nodes"], body["divisions"]), ("ok", n6(109), [109, 6, 6]))

    def test_a_neighbour_the_node_ceiling_refuses_is_not_named(self):
        with mock.patch.object(policy, "node_ceiling", return_value=15_000):
            body = self.body("--hex", "--target-nodes", "13000")
        self.assertEqual((body["status"], body["reason"]), ("target_undecided", "gap"))
        self.assertEqual(body["nearest_below"]["nodes"], 9_065)
        self.assertIsNone(body["nearest_above"])
        self.assertIn("no mesh above the target inside the node ceiling (15,000 nodes)", body["message"])
        self.assertNotIn("18,333", body["message"])
        self.assertEqual(self.built, [])

    def test_the_chosen_mesh_meets_the_node_ceiling_and_the_thickness_check_with_their_own_stops(self):
        with mock.patch.object(policy, "NODE_CEILING_LINEAR", 6_000):
            body = self.body("--hex", "--target-nodes", "7000")     # 6,995 is chosen; the ceiling stops it
        self.assertEqual((body["status"], body["exit_code"], body["stop_reason"]),
                         ("resource_stop", 3, "node_ceiling"), body["message"])
        self.assertIn("6,995", body["message"])
        self.assertEqual((body["reason"], body["nearest_below"], body["nearest_above"]), (None, None, None))
        body = self.body("--hex", "--target-nodes", str(n4(39)))    # 39 x 4 x 4: every size above 10 mm
        self.assertEqual((body["status"], body["stop_reason"]), ("resource_stop", "thickness"), body["message"])
        self.assertEqual(self.built, [])

    def test_a_tie_with_a_mesh_the_ceiling_refuses_names_the_other_alone(self):
        with mock.patch.object(policy, "NODE_CEILING_LINEAR", 7_000):
            body = self.body("--hex", "--target-nodes", "7040")
        self.assertEqual((body["status"], body["reason"]), ("target_undecided", "tie"))
        self.assertEqual((body["nearest_below"]["nodes"], body["nearest_above"]), (6_995, None))
        self.assertIn("one above the target that the node ceiling (7,000 nodes) refuses", body["message"])
        self.assertNotIn("7,085", body["message"])
        self.assertEqual(self.built, [])

    def test_size_and_tet_do_not_come_here(self):
        with mock.patch.object(sizing, "hex_target_plan") as plan:
            body = self.body("--hex", "--size", "4")
        plan.assert_not_called()
        self.assertEqual((body["status"], body["nodes"], body["note"]), ("ok", 9_065, "size given by the caller"))

    def test_build_body_refuses_what_is_outside_the_schema(self):
        known = dict(project="p", run="r", run_folder="/x/r")
        mesh = {"nodes": 1, "divisions": [1, 4, 4], "size": 1.0}
        good = {"reason": "gap", "nearest_below": mesh, "nearest_above": None}
        self.assertEqual(mesh_json.build_body("target_undecided", 3, "m", target=good, **known)["reason"], "gap")
        for status, code, target in (("target_undecided", 3, None), ("target_undecided", 1, good),
                                     ("error", 1, good), ("resource_stop", 3, good),
                                     ("target_undecided", 3, {**good, "reason": "other"}),
                                     ("target_undecided", 3, {**good, "nearest_below": {"nodes": 1}})):
            with self.assertRaises(ValueError, msg=(status, code, target)):
                mesh_json.build_body(status, code, "m", target=target, **known)


class Tool(_Door):
    """(c) the tool mesh_run on the stop: the child prints the terminal's body and ends with 3."""

    def test_the_envelope_is_error_and_data_is_the_terminals_body(self):
        from tests import test_mcp_runner_gm22a as rows        # its fake root and its fake child
        if not hasattr(rows.FX, "base"):
            rows.setUpModule()
        body = self.body("--hex", "--target-nodes", "13000")
        result, launches, seen = rows.call(
            "mesh", {"project": "mbeam", "run": "r1", "hex": True, "target_nodes": 13000},
            {"stdout": mesh_json.dumps(body), "stderr": "", "code": 3, "kill_self": False})
        self.assertEqual(len(launches), 1)
        self.assertEqual((result["status"], result["ok"], result["exit_code"]), ("error", False, 3))
        self.assertNotIn(result["status"], ("ok", "refused", "resource_stop"))
        self.assertEqual(result["data"], body)
        self.assertEqual(result["data"]["nearest_above"]["nodes"], 18_333)


if __name__ == "__main__":
    unittest.main()
