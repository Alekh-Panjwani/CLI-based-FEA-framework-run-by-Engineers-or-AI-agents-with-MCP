"""GM.1.2.e round 2: --json on `fea mesh` WITHOUT --size (the sizing loop), rows M19 and M20.

Each row is ONE real child process (stdout and stderr on separate pipes) on a never-meshed run of
the beam fixture (box 400 x 20 x 20 mm), on a workspace of this file's own with the runs d1 and d2
(the runs of tests/_gm12e_cases.RUNS are not touched: a human golden names them).

M19  `fea mesh mbeam d1 --json`                              tet, the loop with the default target
M20  `fea mesh mbeam d2 --hex --target-nodes 7000 --json`    hex, the loop on division counts

No expected node number exists for a loop result. The gates are the node count of the mesh file by
this file's OWN reader (_gm12e_cases.read_msh, a text parse; never a pipeline function) and, on hex,
the node count of a structured mesh of 20-node bricks, written out in hex20() below. Both node
targets are below the 100,000-node ceiling (20,000 default linear target; 7,000).
"""

import json
import math
import tempfile
import time
import unittest

from core import run_layout
from tests import _gm12e_cases as cases
from tests import _project_builder as beam

MESH_FIELDS = ("mesher", "kind", "size", "nodes", "iterations", "thinnest", "volume",
               "elements_across", "divisions", "note")
KEYS = {"command", "status", "exit_code", "read_only", "project", "run", "run_folder", "mesh_path",
        "mesh_state_path", "message", "error", *MESH_FIELDS, "stop", "stop_reason", "child_exit_code",
        "reason", "nearest_below", "nearest_above"}
RUNS = ("d1", "d2")

_state: dict = {}


def setUpModule():
    tmp = tempfile.TemporaryDirectory()
    workspace = cases.new_workspace(tmp.name)
    projects = cases.build_fixture(workspace, runs=RUNS)
    _state.update(tmp=tmp, workspace=workspace, projects=projects)


def tearDownModule():
    _state["tmp"].cleanup()
    _state.clear()


def hex20(a: int, b: int, c: int) -> int:
    """Nodes of a structured a x b x c mesh of 20-node bricks (corners and edge mid-points)."""
    return 4 * a * b * c + 3 * (a * b + b * c + c * a) + 2 * (a + b + c) + 1


def close(got, expected) -> bool:
    return abs(got - expected) <= 1e-6 * max(1.0, abs(expected))


class SizingLoopTests(unittest.TestCase):
    """The command without --size: the body of a mesh the sizing loop chose."""

    maxDiff = None

    def loop_row(self, run: str, *flags: str):
        """Start the real command on the never-meshed `run`; return (body, the mesh as read by this
        file's own reader). Every clause the two rows share is asserted here."""
        folder = beam.run_dir_of(_state["projects"] / cases.P_NAME, run)
        mesh, state = run_layout.mesh_file(folder), run_layout.mesh_state_file(folder)
        self.assertFalse(mesh.exists() or state.exists(), f"starting state: {run} was never meshed")
        self.assertNotIn("--size", flags)
        before = time.time()
        done = cases.start(_state["workspace"], cases.FEA,
                           ["mesh", cases.P_NAME, run, *flags, "--json"])
        stderr = done.stderr.decode("utf-8")
        # The WHOLE stdout is one JSON object and one newline: no line of the loop is on it.
        text = done.stdout.decode("ascii")
        body = json.loads(text)
        self.assertEqual(text, json.dumps(body, indent=2) + "\n")
        self.assertEqual(set(body), KEYS)
        self.assertEqual((body["command"], body["read_only"]), ("mesh", False))
        self.assertEqual(body["status"], "ok", body["message"])
        self.assertEqual((body["exit_code"], done.returncode), (0, 0))
        self.assertEqual((body["message"], body["error"]), ("", None))
        self.assertNotIn("Traceback", stderr)
        self.assertEqual((body["stop"], body["stop_reason"], body["child_exit_code"]),
                         (None, None, None))
        self.assertEqual((body["project"], body["run"], body["run_folder"]),
                         (cases.P_NAME, run, str(folder)))
        self.assertEqual((body["mesh_path"], body["mesh_state_path"]), (str(mesh), str(state)))
        self.assertIs(type(body["iterations"]), int)
        self.assertGreaterEqual(body["iterations"], 1)
        self.assertIsInstance(body["note"], str)
        self.assertTrue(body["note"].strip(), "note is a non-empty string")
        for key in ("size", "thinnest", "elements_across"):
            self.assertIn(type(body[key]), (int, float), key)
            self.assertTrue(math.isfinite(body[key]), key)
        self.assertGreater(body["size"], 0)
        self.assertTrue(close(body["elements_across"], body["thinnest"] / body["size"]),
                        (body["elements_across"], body["thinnest"], body["size"]))
        # The files named in the body, opened by this test itself.
        self.assertGreaterEqual(mesh.stat().st_mtime, before)
        self.assertGreaterEqual(state.stat().st_mtime, before)
        self.assertNotIn("stop", json.loads(state.read_text(encoding="utf-8")))
        read = cases.read_msh(mesh)
        self.assertIs(type(body["nodes"]), int)
        self.assertEqual(body["nodes"], read["nodes"])
        return body, read

    def test_m19_tet_sizing_loop_with_the_default_target_is_one_object(self):
        body, read = self.loop_row("d1")
        self.assertEqual((body["mesher"], body["divisions"]), ("tet", None))
        self.assertEqual(set(cases.solid_elements(read)), {11})

    def test_m20_hex_sizing_loop_on_division_counts_is_one_object(self):
        body, read = self.loop_row("d2", "--hex", "--target-nodes", "7000")
        self.assertEqual(body["mesher"], "hex")
        divisions = body["divisions"]
        self.assertIsInstance(divisions, list)
        self.assertEqual(len(divisions), 3)
        for count in divisions:
            self.assertIs(type(count), int)
            self.assertGreaterEqual(count, 1)
        a, b, c = divisions
        self.assertEqual(body["nodes"], hex20(a, b, c))
        self.assertEqual(cases.solid_elements(read), {17: a * b * c})


if __name__ == "__main__":
    unittest.main()
