"""GM.3.2.b: the MCP tools mesh_run and render_report, and the `--json` answer of
`fea view <project> <run> --report` that render_report stands on.

Cases T1 to T8 of the leaf's plan and W4 of its amendment. NO solver, NO mesher and NO real render
is started anywhere in this file:
  - the tool rows (T1 to T4, T7) go through mcp_server.tools.call with a FAKE child in place of
    cli.py (a script that records its words and prints the planned body);
  - the door rows that end before any render (T5: no_results, solve_failed, unknown_project,
    unknown_run, usage_error, the stray result file of W4) are REAL processes of cli.py on
    name-only projects of a throw-away workspace;
  - the rows that would render (T5 ok and the unknown field key, T6) call view.json_body and
    view.main in process with the render, the result reader and the report builder stubbed.

Run with:
    python -m unittest tests.test_mcp_mesh_report_gm32b -v
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cli
import view
from core import project_files, run_layout, view_json
from core.logging_setup import PipelineError
from mcp_server import coverage, envelope, runner, tools

ROOT = Path(__file__).resolve().parent.parent
LIMIT = 120.0        # PROVISIONAL (no measured basis; generous on purpose): seconds a child may take

FAKE_CHILD = r'''
import json, os, sys, time
plan = json.loads(open(os.environ["GM32B_PLAN"], encoding="utf-8").read())
with open(plan["marker"], "w", encoding="utf-8") as handle:
    json.dump({"argv": sys.argv, "no_gui": os.environ.get("FEA_NO_GUI")}, handle)
sys.stdout.write(plan.get("stdout", ""))
sys.stdout.flush()
if plan.get("sleep"):
    time.sleep(plan["sleep"])
sys.exit(plan.get("code", 0))
'''

ENVELOPE_KEYS = ["ok", "exit_code", "status", "summary", "data", "paths", "stdout_tail", "next"]
VIEW_KEYS = ["command", "status", "exit_code", "project", "run", "report_path", "report_data_path",
             "images", "fields", "increment", "message"]
TWELVE = ["list_projects", "list_geometry", "find_entity", "presolve_check", "run_summary", "reaction",
          "project_status", "list_materials", "new_project", "setup_run", "mesh_run", "render_report",
          "start_run", "run_status", "stop_run",     # these three since GM.4.2.b (tests/test_mcp_job_tools_gm42b.py)
          "copy_run", "rename_run", "rename_project",     # GM.20.2.a (tests/test_mcp_copy_rename_gm202a.py)
          "edit_run", "untag",                            # GM.20.2.b1 (tests/test_mcp_edit_untag_gm202b1.py)
          "start_convergence_study",                      # GM.20.2.b3 (tests/test_mcp_study_tool_gm202b3.py)
          "render_picture",                               # GM.20.2.c1 (tests/test_picture_door_gm202c1.py)
          "start_determinism_check"]                      # GM.20.2.c (tests/test_mcp_check_tool_gm202c.py)
STOP_TEXT = "RESOURCE STOP: the mesh would have 13200000 nodes, above the node ceiling."


def name_only_project(projects: Path, name: str, runs=("r1",)) -> Path:
    """A project the fea door lists (it holds the project configuration) with name-only runs."""
    folder = projects / name
    folder.mkdir(parents=True)
    folder.joinpath(project_files.PROJECT_CONFIG_NAME).write_text("# fake\n", encoding="utf-8")
    for run in runs:
        run_folder = run_layout.run_root(folder, run)
        run_folder.mkdir(parents=True)
        run_layout.config_file(run_folder).write_text("# fake\n", encoding="utf-8")
    return folder


class _Case(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="gm32b_")
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(os.path.realpath(self._tmp.name))
        self.workspace = self.tmp / "ws"
        self.project = name_only_project(self.workspace / "projects", "beam", ("r1", "h1"))
        self.fake_root = self.tmp / "root"
        self.fake_root.mkdir()
        (self.fake_root / "cli.py").write_text(FAKE_CHILD, encoding="utf-8")
        self.count = 0

    def tool(self, name: str, arguments, plan=None, coverage_file=None):
        """(envelope, what the fake child recorded or None when no child ran)."""
        self.count += 1
        marker = self.tmp / f"marker_{self.count}.json"
        plan_file = self.tmp / f"plan_{self.count}.json"
        plan_file.write_text(json.dumps(dict(plan or {}, marker=str(marker))), encoding="utf-8")
        with mock.patch.dict(os.environ, {"FEA_WORKSPACE": str(self.workspace), "GM32B_PLAN": str(plan_file)}), \
                mock.patch.object(runner, "default_root", return_value=self.fake_root):
            answer = tools.call(name, arguments, coverage_file=coverage_file)
        self.assertEqual(list(answer), ENVELOPE_KEYS)
        seen = json.loads(marker.read_text(encoding="utf-8")) if marker.is_file() else None
        return answer, seen

    def words(self, name: str, arguments, body: dict) -> list:
        """The words the fake child was started with (after the script), for an answer that is ok."""
        answer, seen = self.tool(name, arguments, {"stdout": json.dumps(body) + "\n", "code": body["exit_code"]})
        self.assertIsNotNone(seen, answer)
        self.assertEqual(seen["no_gui"], "1")
        self.assertEqual(seen["argv"][0], str(self.fake_root / "cli.py"))
        return seen["argv"][1:]

    def refused(self, name: str, arguments, *words) -> dict:
        """Refused before launch: status refused, exit_code null, data {}, NO process started."""
        with mock.patch.object(runner, "_start_and_wait",
                               side_effect=AssertionError("a process was started")) as launch:
            answer, seen = self.tool(name, arguments)
        self.assertEqual((answer["status"], answer["exit_code"], answer["ok"], answer["data"]),
                         ("refused", None, False, {}), answer)
        launch.assert_not_called()
        self.assertIsNone(seen)
        for word in words:
            self.assertIn(word, answer["summary"])
        return answer


MESH_OK = {"command": "mesh", "status": "ok", "exit_code": 0, "nodes": 13155, "mesher": "tet",
           "run_folder": "/w/r1", "mesh_path": "/w/r1/mesh.msh", "mesh_state_path": "/w/r1/mesh_state.json"}
VIEW_OK = {"command": "view", "status": "ok", "exit_code": 0, "report_path": "/w/r1/report/report_r1.html",
           "report_data_path": "/w/r1/report/report_data_r1.json"}


class T1ToolTable(_Case):
    def test_t1_twelve_tools_and_the_two_new_ones_write(self):
        table = tools.tool_table()
        self.assertEqual(list(table), TWELVE)
        self.assertIn("mesh_run", tools.WRITING_TOOLS)
        self.assertIn("render_report", tools.WRITING_TOOLS)
        self.assertEqual((table["mesh_run"]["command"], table["render_report"]["command"]), ("mesh", "view"))
        commands = coverage.load()
        self.assertEqual((commands["mesh"]["writes"], commands["view"]["writes"]), (True, True))
        self.assertEqual((commands["mesh"]["timeout_s"], commands["view"]["timeout_s"]), (3600, 900))
        self.assertEqual(table["mesh_run"]["inputSchema"], {
            "type": "object",
            "properties": {"project": {"type": "string"}, "run": {"type": "string"}, "hex": {"type": "boolean"},
                           "size": {"type": "number"}, "target_nodes": {"type": "integer"}},
            "required": ["project", "run", "hex"], "additionalProperties": False})
        self.assertEqual(table["render_report"]["inputSchema"], {
            "type": "object",
            "properties": {"project": {"type": "string"}, "run": {"type": "string"}, "fields": {"type": "string"},
                           "increment": {"type": "integer"}, "scale": {"type": ["string", "number"]},
                           "no_undeformed": {"type": "boolean"}},
            "required": ["project", "run"], "additionalProperties": False})

    def test_t1_taken_out_of_the_writing_tuple_the_table_is_an_error(self):
        for name, command in (("mesh_run", "mesh"), ("render_report", "view")):
            with self.subTest(tool=name):
                rest = tuple(tool for tool in tools.WRITING_TOOLS if tool != name)
                with mock.patch.object(tools, "WRITING_TOOLS", rest):
                    with self.assertRaises(tools.ToolTableError) as caught:
                        tools.tool_table()
                self.assertIn(f"the tool slot {name!r} stands on the command {command!r}, which writes",
                              str(caught.exception))

    def test_t1_the_descriptions_say_what_is_written_and_what_stops(self):
        table = tools.tool_table()
        mesh, report = table["mesh_run"]["description"], table["render_report"]["description"]
        for text in (mesh, report):
            self.assertTrue(text.startswith("WRITES. "))
            self.assertIn("REPLACES without a question", text)
            self.assertNotIn("Read-only: the tool changes no file", text)
            self.assertIn("The call WAITS until the command ends", text)
            self.assertIn("interrupted writer", text)
        for words in ("hex (REQUIRED, true or false", "there is no default", "20,000 nodes for a linear run",
                      "10,000 for a nonlinear run", "Give size or target_nodes, not both",
                      "stay on disk beside the new mesh", "NO override of a resource stop", "time limit 3600 s",
                      "data.divisions", "'resource_stop', exit_code 3"):
            self.assertIn(words, mesh)
        for words in ("without a web browser", "It changes no mesh and no result",
                      "does not check that they belong to the mesh on disk: after mesh_run, solve again "
                      "before a report", "time limit 900 s, PROVISIONAL", "'no_results'", "'solve_failed'",
                      "left out = S_Mises,U", "render_report never does"):
            self.assertIn(words, report)


class T2MeshRunWords(_Case):
    def test_t2_the_words_handed_to_the_command(self):
        rows = (({"hex": True, "target_nodes": 13000}, ["mesh", "beam", "h1", "--hex", "--target-nodes", "13000", "--json"]),
                ({"hex": False, "size": 5}, ["mesh", "beam", "h1", "--size", "5", "--json"]),
                ({"hex": False, "size": 2.5}, ["mesh", "beam", "h1", "--size", "2.5", "--json"]),
                ({"hex": False}, ["mesh", "beam", "h1", "--json"]))
        for arguments, expected in rows:
            with self.subTest(arguments=arguments):
                self.assertEqual(self.words("mesh_run", {"project": "beam", "run": "h1", **arguments}, MESH_OK),
                                 expected)


class T3MeshRunRefused(_Case):
    def test_t3_refused_before_any_process(self):
        base = {"project": "beam", "run": "r1", "hex": False}
        nan, inf = float("nan"), float("inf")
        rows = (
            ({"project": "beam", "run": "r1"}, "required parameter 'hex' is missing"),
            (dict(base, hex="yes"), "'hex' must be true or false"),
            (dict(base, hex=1), "'hex' must be true or false"),
            (dict(base, size=5, target_nodes=9000), "give only one of"),
            (dict(base, size=0), "'size' must be a positive finite number"),
            (dict(base, size=-1), "'size' must be a positive finite number"),
            (dict(base, size=nan), "'size' must be a positive finite number"),
            (dict(base, size=inf), "'size' must be a positive finite number"),
            (dict(base, size="5"), "'size' must be a positive finite number"),
            (dict(base, target_nodes=0), "'target_nodes' must be a positive whole number"),
            (dict(base, target_nodes=1.5), "'target_nodes' must be a positive whole number"),
            (dict(base, target_nodes=True), "'target_nodes' must be a positive whole number"),
            (dict(base, project="nosuch"), "is not a project of"),
            (dict(base, project="bea"), "is not a project of"),
            (dict(base, run="nope"), "is not a run of beam"),
            (dict(base, accept_resource_risk=True), "unknown parameter 'accept_resource_risk'"),
            (dict(base, extra=["--accept-resource-risk"]), "unknown parameter 'extra'"),
        )
        for arguments, words in rows:
            with self.subTest(arguments=repr(arguments)):
                self.refused("mesh_run", arguments, words)


class T4MeshRunAnswers(_Case):
    ARGUMENTS = {"project": "beam", "run": "r1", "hex": False, "size": 5}

    def answer(self, body: dict):
        answer, seen = self.tool("mesh_run", self.ARGUMENTS, {"stdout": json.dumps(body) + "\n", "code": body["exit_code"]})
        self.assertIsNotNone(seen)
        return answer

    def test_t4_ok_carries_the_node_count(self):
        answer = self.answer(MESH_OK)
        self.assertEqual((answer["ok"], answer["status"], answer["exit_code"]), (True, "ok", 0))
        self.assertEqual(answer["data"]["nodes"], 13155)
        self.assertEqual(answer["paths"], {"run_folder": "/w/r1", "mesh_path": "/w/r1/mesh.msh",
                                           "mesh_state_path": "/w/r1/mesh_state.json"})

    def test_t4_resource_stop_carries_the_stop_text(self):
        stop = {"reason": "node_ceiling", "message": STOP_TEXT, "before_build": True, "record_written": True,
                "detail": {}}
        answer = self.answer({"command": "mesh", "status": "resource_stop", "exit_code": 3, "message": STOP_TEXT,
                              "stop": stop, "stop_reason": "node_ceiling"})
        self.assertEqual((answer["ok"], answer["status"], answer["exit_code"]), (False, "resource_stop", 3))
        self.assertEqual(answer["data"]["stop"], stop)
        self.assertEqual(answer["data"]["message"], STOP_TEXT)
        self.assertIn(STOP_TEXT, answer["summary"])
        self.assertEqual(answer["next"], envelope.NEXT["resource_stop"])

    def test_t4_error_is_error(self):
        answer = self.answer({"command": "mesh", "status": "error", "exit_code": 1, "message": "No STEP file."})
        self.assertEqual((answer["ok"], answer["status"], answer["exit_code"]), (False, "error", 1))
        self.assertEqual(answer["data"]["status"], "error")

    def test_t4_a_call_the_time_limit_ends_is_an_interrupted_writer(self):
        document = json.loads(coverage.default_file().read_text(encoding="utf-8"))
        document["runner"]["commands"]["mesh"]["timeout_s"] = 1
        document["runner"]["commands"]["view"]["timeout_s"] = 1
        short = self.tmp / "coverage_short.json"
        short.write_text(json.dumps(document), encoding="utf-8")
        for name, arguments in (("mesh_run", self.ARGUMENTS), ("render_report", {"project": "beam", "run": "r1"})):
            with self.subTest(tool=name):
                answer, seen = self.tool(name, arguments, {"sleep": 60}, coverage_file=short)
                self.assertIsNotNone(seen, "the fake child did not run")
                self.assertEqual((answer["ok"], answer["status"], answer["exit_code"], answer["data"]),
                                 (False, "error", None, {}))
                self.assertIn("timed out after 1 s", answer["summary"])
                self.assertEqual(answer["next"], envelope.NEXT_WRITER_INTERRUPTED)


class T7RenderReport(_Case):
    def test_t7_the_words_handed_to_the_command(self):
        rows = (
            ({}, ["view", "beam", "r1", "--report", "--no-open", "--json"]),
            ({"fields": "S_Mises,U", "increment": 2, "scale": "auto", "no_undeformed": True},
             ["view", "beam", "r1", "--report", "--no-open", "--fields", "S_Mises,U", "--increment", "2",
              "--scale", "auto", "--no-undeformed", "--json"]),
            ({"fields": "all", "scale": 2.5, "no_undeformed": False},
             ["view", "beam", "r1", "--report", "--no-open", "--fields", "all", "--scale", "2.5", "--json"]),
            ({"scale": 3}, ["view", "beam", "r1", "--report", "--no-open", "--scale", "3", "--json"]),
        )
        for arguments, expected in rows:
            with self.subTest(arguments=arguments):
                self.assertEqual(self.words("render_report", {"project": "beam", "run": "r1", **arguments}, VIEW_OK),
                                 expected)

    def test_t7_refused_before_any_process(self):
        base = {"project": "beam", "run": "r1"}
        rows = (
            (dict(base, fields="a b"), "'fields' must be ONE text of field keys"),
            (dict(base, fields="--x"), "'fields' must be ONE text of field keys"),
            (dict(base, fields=""), "'fields' must be ONE text of field keys"),
            (dict(base, fields="S_Mises,"), "'fields' must be ONE text of field keys"),
            (dict(base, fields=["S_Mises"]), "'fields' must be ONE text of field keys"),
            (dict(base, increment=0), "'increment' must be a positive whole number"),
            (dict(base, increment="last"), "'increment' must be a positive whole number"),
            (dict(base, scale=0), "'scale' must be one of"),
            (dict(base, scale="big"), "'scale' must be one of"),
            (dict(base, scale=float("inf")), "'scale' must be one of"),
            (dict(base, scale=True), "'scale' must be one of"),
            (dict(base, no_undeformed="true"), "'no_undeformed' must be true or false"),
            (dict(base, run="nope"), "is not a run of beam"),
            (dict(base, no_open=False), "unknown parameter 'no_open'"),
            ({"project": "beam"}, "required parameter 'run' is missing"),
        )
        for arguments, words in rows:
            with self.subTest(arguments=repr(arguments)):
                self.refused("render_report", arguments, words)

    def test_t7_the_status_words_of_the_door_reach_the_envelope(self):
        commands = coverage.load()
        self.assertEqual({word: spec["exit_code"] for word, spec in commands["view"]["statuses"].items()},
                         view_json.EXIT_CODES)
        for word, code in view_json.EXIT_CODES.items():
            with self.subTest(word=word):
                body = view_json.build_body(word, "a text") if word != "ok" else view_json.build_body(
                    "ok", "Report written", project="beam", run="r1", report_path="/w/r.html",
                    report_data_path="/w/r.json", images=["/w/a.png"], fields=["U"], increment=1)
                answer, seen = self.tool("render_report", {"project": "beam", "run": "r1"},
                                         {"stdout": view_json.dumps(body), "code": code})
                self.assertIsNotNone(seen)
                self.assertEqual((answer["status"], answer["exit_code"]), ("ok" if word == "ok" else "error", code))
                self.assertEqual(answer["data"], body)
        self.assertEqual(answer["status"], "error")


def fea(workspace: Path, words: list, no_gui="1"):
    """The terminal command `fea <words>` as a real process: (exit code, stdout, stderr)."""
    env = dict(os.environ, FEA_WORKSPACE=str(workspace), PYTHONIOENCODING="utf-8")
    env.pop("FEA_NO_GUI", None)
    if no_gui is not None:
        env["FEA_NO_GUI"] = no_gui
    done = subprocess.run([sys.executable, str(ROOT / "cli.py"), *words], cwd=str(ROOT), env=env,
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=LIMIT)
    return done.returncode, done.stdout, done.stderr


class T5DoorAsAProcess(_Case):
    """`fea view <project> <run> --report --json` on name-only projects: every row ends before any
    result file is read, so nothing is rendered. stdout is exactly ONE JSON object in each."""

    def body(self, words: list, status: str, code: int) -> dict:
        returncode, stdout, stderr = fea(self.workspace, words)
        try:
            body = json.loads(stdout)
        except ValueError:
            self.fail(f"stdout is not exactly one JSON object:\n{stdout[-1500:]}\n--- stderr\n{stderr[-1500:]}")
        self.assertEqual(list(body), VIEW_KEYS)
        self.assertEqual((body["command"], body["status"], body["exit_code"], returncode),
                         ("view", status, code, code), body)
        self.assertEqual((body["report_path"], body["report_data_path"], body["images"], body["fields"],
                          body["increment"]), (None, None, [], [], None))
        self.assertNotIn("$ python", stdout)
        self.assertFalse(run_layout.report_dir(run_layout.run_root(self.project, "r1")).exists())
        return body

    def test_t5_a_run_without_results_is_no_results(self):
        body = self.body(["view", "beam", "r1", "--report", "--json"], "no_results", 1)
        self.assertEqual((body["project"], body["run"]), ("beam", "r1"))
        self.assertIn("Run the analysis first", body["message"])
        # the word --json may stand anywhere
        self.body(["view", "beam", "--json", "r1", "--report", "--fields", "U"], "no_results", 1)

    def test_t5_an_empty_raw_folder_is_no_results(self):
        results = run_layout.results_dir(run_layout.run_root(self.project, "r1"))
        run_layout.raw_of_results(results).mkdir(parents=True)
        body = self.body(["view", "beam", "r1", "--report", "--json"], "no_results", 1)
        self.assertIn("beam_r1.frd", body["message"])

    def test_t5_the_marker_of_a_failed_solve_is_solve_failed(self):
        results = run_layout.results_dir(run_layout.run_root(self.project, "r1"))
        marker = run_layout.solve_failed_file(results)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text("the solver ended with exit code 201\n", encoding="utf-8")
        body = self.body(["view", "beam", "r1", "--report", "--json"], "solve_failed", 1)
        # G-H.14.2.b1: the door prints the marker's OWN text, then the one fixed line
        self.assertTrue(body["message"].startswith("the solver ended with exit code 201"), body["message"])
        self.assertIn("Nothing of this run is shown or converted until a solve completes.", body["message"])

    def test_w4_a_result_file_of_another_job_name_is_error_and_names_the_file(self):
        results = run_layout.results_dir(run_layout.run_root(self.project, "r1"))
        stray = run_layout.frd_file(results, "oldname_r1")
        stray.parent.mkdir(parents=True)
        stray.write_text("not a result\n", encoding="utf-8")
        body = self.body(["view", "beam", "r1", "--report", "--json"], "error", 1)
        self.assertIn("oldname_r1.frd", body["message"])
        self.assertIn("STRAY RESULT FILE", body["message"])
        self.assertEqual(stray.read_text(encoding="utf-8"), "not a result\n")

    def test_t5_unknown_project_and_unknown_run(self):
        body = self.body(["view", "nosuch", "r1", "--report", "--json"], "unknown_project", 1)
        self.assertIn("nosuch", body["message"])
        self.assertEqual((body["project"], body["run"]), (None, None))
        self.body(["view", "--report", "--json"], "unknown_project", 1)
        body = self.body(["view", "beam", "nope", "--report", "--json"], "unknown_run", 1)
        self.assertIn("'nope'", body["message"])
        self.assertEqual((body["project"], body["run"]), ("beam", None))

    def test_t5_json_without_report_is_usage_error_and_opens_nothing(self):
        for words in (["view", "beam", "r1", "--json"], ["view", "beam", "r1", "--results", "--json"],
                      ["view", "beam", "--geometry", "--json"], ["view", "beam", "r1", "--report", "--frob", "--json"]):
            with self.subTest(words=words):
                self.body(words, "usage_error", 2)

    def test_t5_no_run_word_is_error(self):
        body = self.body(["view", "beam", "--report", "--json"], "error", 1)
        self.assertIn("A run name is required", body["message"])


class _Stubbed(_Case):
    """view.main with everything that reads a result file or renders replaced."""

    def setUp(self):
        super().setUp()
        from viewing import fields as catalogue
        from viewing import increments, quick_view, report_writer, view_settings, vtu_export
        self.run_dir = run_layout.run_root(self.project, "r1")
        results = run_layout.results_dir(self.run_dir)
        run_layout.raw_of_results(results).mkdir(parents=True)
        self.report_writer = report_writer
        self.renders = []
        point_data = dict.fromkeys(spec.source for spec in catalogue.FIELD_CATALOGUE)

        def render(**options):
            self.renders.append(options["field"])
            Path(options["png_path"]).write_bytes(b"png")
            return {}

        for target, name, value in (
                (vtu_export, "find_vtu", mock.Mock(return_value=results / "raw" / "beam_r1.vtu")),
                (increments, "resolve_increment", mock.Mock(return_value=3)),
                (increments, "increment_caption", mock.Mock(return_value="")),
                (quick_view, "run_is_nlgeom", mock.Mock(return_value=False)),
                (quick_view, "render_isometric_png", render),
                (view_settings, "field_settings_status", mock.Mock(return_value=(None, False))),
                (view, "load_run_material", mock.Mock(return_value=None)),
                (view, "setup_logging", mock.Mock())):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        import pyvista
        patcher = mock.patch.object(pyvista, "read", mock.Mock(return_value=mock.Mock(point_data=point_data)))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.argv = [str(self.project), "r1", "--report"]


class T5DoorStubbed(_Stubbed):
    def writer(self, **options):
        """The stub of report_writer.write_report: it writes the two files and records auto_open."""
        self.auto_open = options["auto_open"]
        html = run_layout.ensure_parent(run_layout.report_file(self.run_dir, "r1"))
        data = run_layout.ensure_parent(run_layout.report_data_file(self.run_dir, "r1"))
        html.write_text("<html></html>", encoding="utf-8")
        data.write_text("{}", encoding="utf-8")
        return html, data

    def test_t5_ok_carries_every_key_and_a_report_inside_the_run_folder(self):
        with mock.patch.object(self.report_writer, "write_report", self.writer):
            body = view.json_body([*self.argv, "--fields", "S_Mises,U"])
        self.assertEqual(list(body), VIEW_KEYS)
        self.assertEqual(tuple(VIEW_KEYS), view_json.KEYS)
        self.assertEqual((body["command"], body["status"], body["exit_code"], body["project"], body["run"]),
                         ("view", "ok", 0, "beam", "r1"))
        self.assertEqual((body["fields"], body["increment"]), (["S_Mises", "U"], 3))
        self.assertEqual(self.renders, ["S_Mises", "U"])
        report, data = Path(body["report_path"]), Path(body["report_data_path"])
        for path in (report, data, *map(Path, body["images"])):
            self.assertTrue(path.is_absolute() and path.is_file(), path)
            self.assertEqual(os.path.commonpath([str(path), str(self.run_dir)]), str(self.run_dir))
        self.assertEqual(len(body["images"]), 2)
        self.assertIn(str(report), body["message"])
        self.assertIs(self.auto_open, False)
        self.assertEqual(json.loads(view_json.dumps(body)), body)     # the text of stdout is one strict object

    def test_t5_the_default_fields_are_s_mises_and_u(self):
        with mock.patch.object(self.report_writer, "write_report", self.writer):
            body = view.json_body(self.argv)
        self.assertEqual((body["status"], body["fields"]), ("ok", ["S_Mises", "U"]))

    def test_t5_an_unknown_field_key_is_error_and_names_the_key(self):
        with mock.patch.object(self.report_writer, "write_report", self.writer) as writer:
            body = view.json_body([*self.argv, "--fields", "S_Mises,NOPE_KEY"])
        self.assertEqual((body["status"], body["exit_code"]), ("error", 1))
        self.assertIn("NOPE_KEY", body["message"])
        self.assertIn("Available:", body["message"])
        self.assertEqual((body["report_path"], body["images"], body["fields"], self.renders), (None, [], [], []))
        self.assertFalse(run_layout.report_file(self.run_dir, "r1").exists())

    def test_a2_the_status_word_comes_from_the_class_of_the_fault_not_from_its_text(self):
        """A PipelineError of no named class whose TEXT holds the words of two named faults is
        status error; the named classes give their word whatever the text says."""
        texts = "Run the analysis first. The last solve for this run failed."
        for fault, word in ((PipelineError(texts), "error"), (view.NoResults("x"), "no_results"),
                            (view.SolveFailed("Run the analysis first."), "solve_failed"),
                            (view.UnknownRun("x"), "unknown_run"), (view.UnknownProject("x"), "unknown_project"),
                            (view.UsageFault("x"), "usage_error")):
            with self.subTest(word=word):
                with mock.patch.object(view, "main", side_effect=fault):
                    body = view.json_body(self.argv)
                self.assertEqual((body["status"], body["exit_code"]), (word, view_json.EXIT_CODES[word]))
        for name in ("UnknownProject", "UnknownRun", "NoResults", "SolveFailed"):
            self.assertTrue(issubclass(getattr(view, name), PipelineError), name)


class T6NoBrowser(_Stubbed):
    def test_t6_json_never_opens_a_browser_and_the_form_without_json_does(self):
        import webbrowser
        environ = {key: value for key, value in os.environ.items() if key != "FEA_NO_GUI"}
        with mock.patch.dict(os.environ, environ, clear=True), \
                mock.patch.object(self.report_writer, "build_report", return_value=("<html></html>", {})), \
                mock.patch.object(webbrowser, "open") as opened:
            self.assertNotIn("FEA_NO_GUI", os.environ)
            self.assertNotIn("--no-open", self.argv)
            body = view.json_body(self.argv)
            self.assertEqual(body["status"], "ok", body)
            self.assertTrue(Path(body["report_path"]).is_file())
            self.assertEqual(opened.call_count, 0)
            # the same call without --json opens it once: the row can fail
            self.assertEqual(view.main(self.argv), 0)
            self.assertEqual(opened.call_count, 1)
            self.assertEqual(view.main([*self.argv, "--no-open"]), 0)
            self.assertEqual(opened.call_count, 1)


class T8WithoutJson(_Case):
    def test_t8_without_json_the_faults_keep_their_class_and_text(self):
        with mock.patch.object(view, "setup_logging"):
            with self.assertRaises(PipelineError) as caught:
                view.main([str(self.project), "r1", "--report", "--no-open"])
            self.assertEqual(str(caught.exception),
                             f"No results directory at {run_layout.results_dir(run_layout.run_root(self.project, 'r1'))}. "
                             f"Run the analysis first.")
            with self.assertRaises(PipelineError) as caught:
                view.main([str(self.tmp / "absent"), "r1", "--report"])
            self.assertEqual(str(caught.exception), f"Project directory does not exist: {self.tmp / 'absent'}")
            with self.assertRaises(SystemExit) as stopped, mock.patch.object(sys, "stderr"):
                view.main([str(self.project), "r1"])
            self.assertEqual(stopped.exception.code, 2)

    def test_t8_fea_view_without_json_starts_view_py_as_before(self):
        with mock.patch.dict(os.environ, {"FEA_WORKSPACE": str(self.workspace)}), \
                mock.patch.object(cli, "PROJECTS_DIR", self.workspace / "projects"), \
                mock.patch.object(cli, "execute", return_value=0) as started, \
                mock.patch.object(cli, "view_json_command") as json_door:
            self.assertEqual(cli.main(["view", "beam", "r1", "--report", "--no-open"]), 0)
            started.assert_called_once_with("view.py", [str(self.workspace / "projects" / "beam"), "r1",
                                                        "--report", "--no-open"])
            json_door.assert_not_called()

    def test_t8_the_usage_text_names_the_json_form(self):
        self.assertIn("  fea view <project> <run> --report --json [--fields F] [--increment N] [--scale S] "
                      "[--no-undeformed]\n", cli.USAGE)
        self.assertIn("  fea view <project> [run]     view geometry, mesh or results\n", cli.USAGE)


if __name__ == "__main__":
    unittest.main()
