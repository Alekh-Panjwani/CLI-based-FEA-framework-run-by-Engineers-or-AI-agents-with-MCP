"""GM.3.2.a: the two WRITING tools of the MCP door, new_project and setup_run, and the `--json`
answers of `fea new --step` and `fea setup --config` they stand on.

Cases T1 to T10 of the leaf's plan and its amendment, one class per case. Every tool call goes
through mcp_server.tools.call (the tool door) and starts the REAL command as a child process, on a
throw-away workspace of the test; the terminal commands are real processes of cli.py and of
`python -m tagging.setup_run`. NO mesher run and NO solver is started anywhere in this file (a
set-up with new tags reads the STEP file through Gmsh to check the entity numbers, as the command
does). The STEP file is the beam fixture of tests/fixtures/step.

A refusal row asserts: status "refused", exit_code null, data {}, the branch's own words in the
summary, that no process was started (the launch is spied on) and that no file changed.

Run with:
    python -m unittest tests.test_mcp_write_tools_gm32a -v
"""

import contextlib
import copy
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cli
from mcp_server import coverage, runner, tools
from tagging import setup_config
from tests import _project_builder as beam

ROOT = Path(__file__).resolve().parent.parent
STEP = beam.step_file("beam")
LIMIT = 300.0        # PROVISIONAL (no measured basis; generous on purpose): seconds a child may take

CONFIG = {
    "material": "ss304",
    "constraints": [{"target": "FIXED_END", "dof": [1, 2, 3]}],
    "loads": [{"target": "LOAD_FACE", "type": "force", "vector": [0, -200, 0]}],
    "tags": {"new": {"faces": {"FIXED_END": [1], "LOAD_FACE": [2]}}},
}
GRAVITY_NO_G = {
    "material": "ss304",
    "constraints": [{"target": "FIXED_END", "dof": [1, 2, 3]}],
    "gravity": {"direction": [0, 0, -1]},
    "tags": {"new": {"faces": {"FIXED_END": [1]}}},
}
ENVELOPE_KEYS = ["ok", "exit_code", "status", "summary", "data", "paths", "stdout_tail", "next"]
NEW_KEYS = ["command", "status", "exit_code", "project", "project_path", "step_file", "message"]
SETUP_KEYS = ["command", "status", "exit_code", "project", "run", "run_config", "problems", "notes", "message"]


def listing(folder: Path) -> dict:
    """{relative path: sha256 of a file, "<dir>" or "<link>"} of everything under folder."""
    found = {}
    for path in sorted(Path(folder).rglob("*")):
        key = str(path.relative_to(folder))
        if path.is_symlink():
            found[key] = "<link>"
        elif path.is_dir():
            found[key] = "<dir>"
        else:
            found[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    return found


def child_env(workspace: Path) -> dict:
    env = dict(os.environ)
    env.update(FEA_WORKSPACE=str(workspace), FEA_NO_GUI="1", PYTHONIOENCODING="utf-8")
    return env


def fea(workspace: Path, words: list, stdin_text=None):
    """The terminal command `fea <words>` as a real process: (exit code, stdout, stderr)."""
    done = subprocess.run([sys.executable, str(ROOT / "cli.py"), *words], cwd=str(ROOT),
                          env=child_env(workspace), input=stdin_text, capture_output=True, text=True,
                          timeout=LIMIT, **({} if stdin_text is not None else {"stdin": subprocess.DEVNULL}))
    return done.returncode, done.stdout, done.stderr


def module_setup(workspace: Path, words: list, stdin_text=None):
    """`python -m tagging.setup_run <words>` as a real process: (exit code, stdout, stderr)."""
    done = subprocess.run([sys.executable, "-m", "tagging.setup_run", *words], cwd=str(ROOT),
                          env=child_env(workspace), input=stdin_text, capture_output=True, text=True,
                          timeout=LIMIT, **({} if stdin_text is not None else {"stdin": subprocess.DEVNULL}))
    return done.returncode, done.stdout, done.stderr


def one_object(test, stdout: str) -> dict:
    """The body when the WHOLE stdout is one JSON object; a failed assertion otherwise."""
    try:
        body = json.loads(stdout)
    except ValueError:
        test.fail(f"stdout is not exactly one JSON object:\n{stdout[-1500:]}")
    test.assertIsInstance(body, dict)
    return body


class _Case(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="gm32a_")
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(os.path.realpath(self._tmp.name))

    def workspace(self, name: str = "ws") -> Path:
        folder = self.tmp / name
        (folder / "projects").mkdir(parents=True)
        return folder

    def tool(self, workspace: Path, name: str, arguments) -> dict:
        with mock.patch.dict(os.environ, {"FEA_WORKSPACE": str(workspace)}):
            answer = tools.call(name, arguments)
        self.assertEqual(list(answer), ENVELOPE_KEYS)
        return answer

    def refused(self, workspace: Path, name: str, arguments, *words) -> dict:
        """A refusal row: refused, exit_code null, data {}, the words, no process, nothing changed."""
        before = listing(workspace)
        with mock.patch.object(runner, "_start_and_wait",
                               side_effect=AssertionError("a process was started")) as launch:
            answer = self.tool(workspace, name, arguments)
        self.assertEqual((answer["status"], answer["exit_code"], answer["ok"], answer["data"]),
                         ("refused", None, False, {}), answer)
        launch.assert_not_called()
        for word in words:
            self.assertIn(word, answer["summary"])
        self.assertEqual(listing(workspace), before)
        return answer

    def project(self, workspace: Path, name: str = "beam") -> Path:
        """A project made by the tool new_project (asserted ok)."""
        answer = self.tool(workspace, "new_project", {"name": name, "step_path": str(STEP)})
        self.assertEqual((answer["status"], answer["exit_code"]), ("ok", 0), answer)
        return workspace / "projects" / answer["data"]["project"]


class T1NewProject(_Case):
    def test_t1_new_project_creates_the_project_and_copies_the_step_file(self):
        workspace = self.workspace()
        source = (hashlib.sha256(STEP.read_bytes()).hexdigest(), STEP.stat().st_mtime_ns)
        answer = self.tool(workspace, "new_project", {"name": "My_Beam", "step_path": str(STEP)})
        self.assertEqual((answer["ok"], answer["status"], answer["exit_code"]), (True, "ok", 0), answer)
        data = answer["data"]
        self.assertEqual(list(data), NEW_KEYS)
        self.assertEqual((data["command"], data["status"], data["exit_code"]), ("new", "created", 0))
        # data.project is the folder name AS CREATED (lower case), not the word given
        self.assertEqual(data["project"], "my_beam")
        self.assertEqual(sorted(p.name for p in (workspace / "projects").iterdir()), [data["project"]])
        project = workspace / "projects" / data["project"]
        self.assertEqual(Path(data["project_path"]), project)
        copy_path = project / "geometry" / STEP.name
        self.assertEqual(Path(data["step_file"]), copy_path)
        self.assertEqual(copy_path.read_bytes(), STEP.read_bytes())
        self.assertEqual((hashlib.sha256(STEP.read_bytes()).hexdigest(), STEP.stat().st_mtime_ns), source)
        self.assertEqual(answer["paths"], {"project_path": data["project_path"], "step_file": data["step_file"]})
        self.assertTrue((project / "project_config.py").is_file())
        self.assertTrue((project / "runs").is_dir())


class T2SetupRun(_Case):
    def test_t2_setup_run_writes_what_the_terminal_writes(self):
        by_tool, by_terminal = self.workspace("tool"), self.workspace("terminal")
        project = self.project(by_tool)
        answer = self.tool(by_tool, "setup_run", {"project": "beam", "run": "r1", "config": CONFIG})
        self.assertEqual((answer["ok"], answer["status"], answer["exit_code"]), (True, "ok", 0), answer)
        data = answer["data"]
        self.assertEqual(list(data), SETUP_KEYS)
        self.assertEqual((data["command"], data["status"], data["project"], data["run"], data["problems"],
                          data["notes"]), ("setup", "written", "beam", "r1", [], []))
        written = project / "runs" / "r1" / "run_config.py"
        self.assertTrue(written.is_file())
        self.assertEqual(Path(data["run_config"]), written)
        self.assertEqual(answer["paths"], {"run_config": data["run_config"]})

        code, out, err = fea(by_terminal, ["new", "beam", "--step", str(STEP)])
        self.assertEqual(code, 0, out + err)
        config_file = self.tmp / "config.json"
        config_file.write_text(json.dumps(CONFIG), encoding="utf-8")
        code, out, err = fea(by_terminal, ["setup", "beam", "r1", "--config", str(config_file)])
        self.assertEqual(code, 0, out + err)
        twin = by_terminal / "projects" / "beam"
        self.assertEqual(written.read_bytes(), (twin / "runs" / "r1" / "run_config.py").read_bytes())
        self.assertEqual(sorted(listing(project)), sorted(listing(twin)))

    def test_t2_the_config_reaches_the_child_on_stdin_and_never_in_the_argv(self):
        workspace = self.workspace()
        self.project(workspace)
        seen = {}
        real = runner._start_and_wait

        def spy(argv, cwd, env, limit, stdin_data=None):
            seen.update(argv=list(argv), stdin=stdin_data)
            return real(argv, cwd, env, limit, stdin_data=stdin_data)

        with mock.patch.object(runner, "_start_and_wait", side_effect=spy):
            answer = self.tool(workspace, "setup_run", {"project": "beam", "run": "r1", "config": CONFIG})
        self.assertEqual(answer["status"], "ok", answer)
        project = workspace / "projects" / "beam"
        self.assertEqual(seen["argv"][1:], [str(ROOT / "cli.py"), "setup", str(project), "r1", "--config", "-",
                                            "--no-physical-defaults", "--json"])
        self.assertEqual(json.loads(seen["stdin"].decode("utf-8")), CONFIG)
        self.assertFalse(any("ss304" in word for word in seen["argv"]))


class T3RefusedConfig(_Case):
    def test_t3_a_refused_config_names_every_problem_and_writes_nothing(self):
        workspace = self.workspace()
        project = self.project(workspace)
        before = listing(project)

        def without(key):
            config = copy.deepcopy(CONFIG)
            del config[key]
            return config

        unknown = dict(copy.deepcopy(CONFIG), colour="red")
        material = dict(copy.deepcopy(CONFIG), material="unobtainium")
        dof = copy.deepcopy(CONFIG)
        dof["constraints"][0]["dof"] = [1, 3]
        two = dict(copy.deepcopy(dof), material="unobtainium")
        rows = (
            ("no material", without("material"), ["Missing required field(s): material"]),
            ("no constraints", without("constraints"), ["Missing required field(s): constraints"]),
            ("unknown key", unknown, ["Unknown top-level key(s): colour"]),
            ("unknown material", material, ["material 'unobtainium'"]),
            ("dof", dof, ["is not contiguous"]),
            ("two faults", two, ["material 'unobtainium'", "is not contiguous"]),
        )
        for label, config, words in rows:
            with self.subTest(label):
                answer = self.tool(workspace, "setup_run", {"project": "beam", "run": "r1", "config": config})
                self.assertEqual((answer["ok"], answer["status"], answer["exit_code"]), (False, "error", 1), answer)
                data = answer["data"]
                self.assertEqual((data["status"], data["run_config"]), ("refused", None))
                self.assertEqual(len(data["problems"]), len(words), data["problems"])
                for word in words:
                    self.assertTrue(any(word in problem for problem in data["problems"]), (word, data["problems"]))
                self.assertEqual(listing(project), before)
                self.assertFalse((project / "runs" / "r1").exists())
                self.assertEqual([p.name for p in project.iterdir() if p.name.startswith(".creating_")], [])


class T4NoPhysicalDefaults(_Case):
    def test_t4_gravity_without_g_is_refused_by_the_tool_and_filled_at_the_terminal(self):
        workspace = self.workspace()
        project = self.project(workspace)
        before = listing(project)
        answer = self.tool(workspace, "setup_run", {"project": "beam", "run": "rg", "config": GRAVITY_NO_G})
        self.assertEqual((answer["status"], answer["exit_code"], answer["data"]["status"]), ("error", 1, "refused"),
                         answer)
        problems = answer["data"]["problems"]
        self.assertEqual(len(problems), 1, problems)
        self.assertIn('gravity: "g" is missing', problems[0])
        self.assertIn("--no-physical-defaults", problems[0])
        self.assertEqual(listing(project), before)
        # the same configuration with g is written by the tool
        with_g = copy.deepcopy(GRAVITY_NO_G)
        with_g["gravity"]["g"] = 9810.0
        answer = self.tool(workspace, "setup_run", {"project": "beam", "run": "rg", "config": with_g})
        self.assertEqual((answer["status"], answer["data"]["status"]), ("ok", "written"), answer)
        # the terminal without the new word fills g in, as before
        config_file = self.tmp / "gravity.json"
        config_file.write_text(json.dumps(GRAVITY_NO_G), encoding="utf-8")
        code, out, err = fea(workspace, ["setup", "beam", "rt", "--config", str(config_file)])
        self.assertEqual(code, 0, out + err)
        text = (project / "runs" / "rt" / "run_config.py").read_text(encoding="utf-8")
        self.assertIn("GRAVITY", text)
        self.assertIn("9810", text)
        self.assertEqual(text.replace('"rt"', '"rg"').replace("rt", "rg"),
                         (project / "runs" / "rg" / "run_config.py").read_text(encoding="utf-8")
                         .replace('"rt"', '"rg"').replace("rt", "rg"))
        # and the terminal WITH the word refuses it, exit 1, nothing written
        code, out, err = fea(workspace, ["setup", "beam", "rn", "--config", str(config_file),
                                         "--no-physical-defaults"])
        self.assertEqual(code, 1, out + err)
        self.assertIn('gravity: "g" is missing', out)
        self.assertFalse((project / "runs" / "rn").exists())

    def test_t4_the_check_reads_the_one_table(self):
        self.assertEqual(setup_config.PHYSICAL_DEFAULTS, (("gravity", "g", 9810.0, "mm/s^2"),))
        self.assertEqual(setup_config.physical_default_problems({"gravity": {"direction": [0, 0, -1], "g": 1.0}}), [])
        self.assertEqual(setup_config.physical_default_problems({"material": "ss304"}), [])
        with mock.patch.object(setup_config, "PHYSICAL_DEFAULTS", (("analysis", "zz", 2.5, "unit"),)):
            self.assertEqual(setup_config.physical_default_problems({"gravity": {"direction": [0, 0, -1]}}), [])
            (problem,) = setup_config.physical_default_problems({"analysis": {}})
            self.assertIn('analysis: "zz" is missing', problem)
            self.assertIn("2.5 unit", problem)


class T5RefusedBeforeLaunch(_Case):
    BAD_NAMES = (("../x", "not allowed"), ("a/b", "not allowed"), ("", "the name is empty"),
                 (" x", "white space"), ("-x", "must not start with a hyphen"), ("x;touch y", "not allowed"),
                 ("x\ny", "not allowed"))

    def test_t5_new_project_names(self):
        workspace = self.workspace()
        for name, word in self.BAD_NAMES:
            with self.subTest(name=name):
                self.refused(workspace, "new_project", {"name": name, "step_path": str(STEP)},
                             "parameter 'name'", "cannot be the name of a new project", word)
        self.refused(workspace, "new_project", {"name": 7, "step_path": str(STEP)}, "parameter 'name' must be a text")
        self.assertEqual(self.project(workspace, "x").name, "x")      # the valid twin is accepted

    def test_t5_setup_run_names(self):
        workspace = self.workspace()
        self.project(workspace)
        for name, word in self.BAD_NAMES:
            with self.subTest(name=name):
                self.refused(workspace, "setup_run", {"project": "beam", "run": name, "config": CONFIG},
                             "parameter 'run'", "cannot be the name of a new run", word)
        for name in ("../beam", "bea", "BEAM", "nosuch"):
            with self.subTest(project=name):
                self.refused(workspace, "setup_run", {"project": name, "run": "r1", "config": CONFIG})

    def test_t5_step_paths(self):
        workspace = self.workspace()
        folder = self.tmp / "folder.step"
        folder.mkdir()
        other = self.tmp / "notes.txt"
        other.write_text("not a STEP file", encoding="utf-8")
        link = self.tmp / "x.step"
        os.symlink(other, link)
        rows = (
            (STEP.name, "must be an absolute path"),
            (os.path.relpath(STEP, ROOT), "must be an absolute path"),
            (str(self.tmp / "missing.step"), "does not exist"),
            (str(folder), "is a folder, not a STEP file"),
            (str(self.tmp), "is a folder, not a STEP file"),
            ("/etc/passwd", "is not a .step or .stp file"),
            (str(other), "is not a .step or .stp file"),
            (str(link), "is not a .step or .stp file"),
            ("", "is empty"),
            (["/a.step"], "must be a text"),
        )
        for path, word in rows:
            with self.subTest(path=path):
                self.refused(workspace, "new_project", {"name": "p", "step_path": path},
                             "parameter 'step_path'", word)
        self.assertEqual(listing(workspace), {"projects": "<dir>"})

    def test_t5_a_link_to_a_step_file_is_accepted(self):
        workspace = self.workspace()
        link = self.tmp / "linked.stp"
        os.symlink(STEP, link)
        answer = self.tool(workspace, "new_project", {"name": "p", "step_path": str(link)})
        self.assertEqual((answer["status"], answer["exit_code"]), ("ok", 0), answer)
        self.assertEqual((workspace / "projects" / "p" / "geometry" / "linked.stp").read_bytes(), STEP.read_bytes())

    def test_t5_argument_names_and_types(self):
        workspace = self.workspace()
        self.project(workspace)
        self.refused(workspace, "new_project", {"name": "p", "step_path": str(STEP), "overwrite": True},
                     "unknown parameter 'overwrite'")
        self.refused(workspace, "new_project", {"name": "p"}, "required parameter 'step_path' is missing")
        self.refused(workspace, "setup_run", {"project": "beam", "run": "r1", "config": CONFIG, "edit": True},
                     "unknown parameter 'edit'")
        self.refused(workspace, "setup_run", {"project": "beam", "run": "r1"},
                     "required parameter 'config' is missing")
        self.refused(workspace, "setup_run", {"project": "beam", "run": "r1", "config": json.dumps(CONFIG)},
                     "parameter 'config' must be a JSON object, not a str")
        self.refused(workspace, "setup_run", {"project": "beam", "run": "r1", "config": [CONFIG]},
                     "parameter 'config' must be a JSON object, not a list")
        self.refused(workspace, "setup_run",
                     {"project": "beam", "run": "r1", "config": dict(CONFIG, extra=float("nan"))},
                     "parameter 'config' cannot be written as strict JSON")

    def test_t5_a_config_deeper_than_the_criteria_rule_is_not_refused_by_the_door(self):
        # the criteria depth rule of json_object does not apply to a configuration: CONFIG is
        # nested deeper than a criteria may be, and it is written (T2); here only the door's check
        words = runner._plain_text("config", {"type": "stdin_json", "required": True}, CONFIG)
        self.assertEqual(json.loads(words), CONFIG)


class T6NeverOverwritten(_Case):
    def test_t6_an_existing_run_is_never_overwritten(self):
        workspace = self.workspace()
        project = self.project(workspace)
        answer = self.tool(workspace, "setup_run", {"project": "beam", "run": "r1", "config": CONFIG})
        self.assertEqual(answer["status"], "ok", answer)
        before = listing(project)
        other = copy.deepcopy(CONFIG)
        other["loads"][0]["vector"] = [0, -999, 0]
        # the tool: refused before launch (amendment A1 a), the run's files unchanged
        self.refused(workspace, "setup_run", {"project": "beam", "run": "r1", "config": other},
                     "parameter 'run'", "a folder named 'r1' already stands in the runs folder",
                     "never overwritten", "Take another run name")
        self.refused(workspace, "setup_run", {"project": "beam", "run": "R1", "config": other},
                     "already stands in the runs folder")
        # the terminal: ONE JSON object, status refused, exit 1, the same words, nothing changed
        code, out, err = fea(workspace, ["setup", "beam", "r1", "--config", "-", "--json"], json.dumps(other))
        body = one_object(self, out)
        self.assertEqual((code, body["status"], body["exit_code"]), (1, "refused", 1))
        self.assertTrue(any("never overwritten" in problem for problem in body["problems"]), body)
        self.assertEqual(listing(project), before)

    def test_t6_a_taken_project_name_is_exit_7(self):
        workspace = self.workspace()
        project = self.project(workspace)
        before = listing(workspace)
        for name in ("beam", "BEAM"):
            with self.subTest(name=name):
                answer = self.tool(workspace, "new_project", {"name": name, "step_path": str(STEP)})
                self.assertEqual((answer["ok"], answer["status"], answer["exit_code"]), (False, "error", 7), answer)
                data = answer["data"]
                self.assertEqual((data["status"], data["project"], data["project_path"], data["step_file"]),
                                 ("name_taken", None, None, None))
                self.assertIn("already exists", data["message"])
                self.assertEqual(listing(workspace), before)
        self.assertTrue(project.is_dir())


class T7ToolTable(_Case):
    def test_t7_twelve_tools_and_four_of_them_write(self):
        table = tools.tool_table()
        self.assertEqual(list(table), ["list_projects", "list_geometry", "find_entity", "presolve_check",
                                       "run_summary", "reaction", "project_status", "list_materials",
                                       "new_project", "setup_run", "mesh_run", "render_report",
                                       "start_run", "run_status", "stop_run",
                                       "copy_run", "rename_run", "rename_project", "edit_run", "untag",
                                       "start_convergence_study", "render_picture", "start_determinism_check"])
        self.assertEqual(tools.WRITING_TOOLS,("new_project", "setup_run", "mesh_run", "render_report",
                                               "start_run", "stop_run", "copy_run", "rename_run", "rename_project",
                                               "edit_run", "untag", "start_convergence_study", "render_picture",
                                               "start_determinism_check"))
        commands = coverage.load()
        writing = sorted(entry["tool"] for entry in commands.values() if entry["tool"] and entry["writes"])
        self.assertEqual(writing, ["copy_run", "edit_run", "mesh_run", "new_project", "rename_project", "rename_run",
                                   "render_picture", "render_report", "setup_run", "start_convergence_study", "start_determinism_check", "start_run", "stop_run", "untag"])
        self.assertEqual((table["new_project"]["command"], table["setup_run"]["command"]), ("new", "setup"))
        read_only = "Read-only: the tool changes no file"
        for name, tool in table.items():
            self.assertEqual(read_only in tool["description"], name not in tools.WRITING_TOOLS, name)
        for name in tools.WRITING_TOOLS:
            self.assertTrue(table[name]["description"].startswith("WRITES. "), name)
            self.assertIn("What it writes", table[name]["description"], name)
        # the two tools of GM.3.2.a (mesh_run and render_report REPLACE files: tests/test_mcp_mesh_report_gm32b.py)
        for name in ("new_project", "setup_run"):
            text = table[name]["description"]
            for words in ("WRITES.", "What it writes", "What it never does", "deletes nothing"):
                self.assertIn(words, text, name)
        self.assertIn("data.project is the name of the folder AS CREATED", table["new_project"]["description"])
        self.assertIn("'copy_failed' (11)", table["new_project"]["description"])
        self.assertIn("take a new name", table["new_project"]["description"])
        self.assertIn("freed at the terminal only", table["setup_run"]["description"])
        self.assertEqual(table["new_project"]["inputSchema"], {
            "type": "object", "properties": {"name": {"type": "string"}, "step_path": {"type": "string"}},
            "required": ["name", "step_path"], "additionalProperties": False})
        self.assertEqual(table["setup_run"]["inputSchema"], {
            "type": "object",
            "properties": {"project": {"type": "string"}, "run": {"type": "string"}, "config": {"type": "object"}},
            "required": ["project", "run", "config"], "additionalProperties": False})

    def test_t7_a_writing_command_whose_tool_is_not_in_the_tuple_is_a_table_error(self):
        # ONE fault: the real table, with setup_run taken out of the tuple of writing tools.
        with mock.patch.object(tools, "WRITING_TOOLS", ("new_project", "mesh_run", "render_report", "start_run",
                                                      "stop_run", "copy_run", "rename_run", "rename_project", "edit_run", "untag",
                                                      "start_convergence_study", "render_picture",
                                                      "start_determinism_check")):
            with self.assertRaises(tools.ToolTableError) as caught:
                tools.tool_table()
            self.assertIn("the tool slot 'setup_run' stands on the command 'setup', which writes", str(caught.exception))
            workspace = self.workspace()
            before = listing(workspace)
            with mock.patch.object(runner, "_start_and_wait") as launch:
                answer = self.tool(workspace, "new_project", {"name": "p", "step_path": str(STEP)})
            launch.assert_not_called()
            self.assertEqual((answer["status"], answer["exit_code"], answer["data"]),
                             ("refused", None, {"reason": "ToolTableError"}))
            self.assertEqual(listing(workspace), before)
        with mock.patch.object(tools, "WRITING_TOOLS", ()):
            with self.assertRaises(tools.ToolTableError):
                tools.tool_table()

    def test_t7_a_tool_slot_on_another_writing_command_stays_an_error(self):
        document = json.loads(coverage.default_file().read_text(encoding="utf-8"))
        # A tool name that stands in no tuple of writing tools, on the writing command `run`.
        document["runner"]["commands"]["run"]["tool"] = "solve_run"
        fault = self.tmp / "coverage.json"
        fault.write_text(json.dumps(document), encoding="utf-8")
        with self.assertRaises(tools.ToolTableError) as caught:
            tools.tool_table(fault)
        self.assertIn("the tool slot 'solve_run' stands on the command 'run', which writes", str(caught.exception))
        # Since GM.4.2.b start_run IS a writing tool, on the command start-run: put on `run` too, it
        # is one name in two slots (`fea run` itself keeps no tool: it waits for the solve).
        document["runner"]["commands"]["run"]["tool"] = "start_run"
        fault.write_text(json.dumps(document), encoding="utf-8")
        with self.assertRaises(tools.ToolTableError) as caught:
            tools.tool_table(fault)
        self.assertIn("the tool name 'start_run' stands in two slots, on the commands 'run' and 'start-run'",
                      str(caught.exception))

    def test_t7_a_writing_tool_on_a_command_that_does_not_write_is_an_error(self):
        document = json.loads(coverage.default_file().read_text(encoding="utf-8"))
        document["runner"]["commands"]["setup"]["writes"] = False
        fault = self.tmp / "coverage.json"
        fault.write_text(json.dumps(document), encoding="utf-8")
        with self.assertRaises(tools.ToolTableError) as caught:
            tools.tool_table(fault)
        self.assertIn("the two must agree", str(caught.exception))

    def test_t7_the_stdin_slot_of_the_coverage_file(self):
        def with_setup(change) -> Path:
            document = json.loads(coverage.default_file().read_text(encoding="utf-8"))
            change(document["runner"]["commands"]["setup"])
            path = self.tmp / "coverage.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            return path

        self.assertEqual(coverage.load()["setup"]["stdin"], "config")
        self.assertEqual([name for name, entry in coverage.load().items() if "stdin" in entry], ["setup"])
        with self.assertRaisesRegex(coverage.CoverageError, "would reach nothing"):
            coverage.load(with_setup(lambda entry: entry.pop("stdin")))
        with self.assertRaisesRegex(coverage.CoverageError, "must name a declared parameter of the type stdin_json"):
            coverage.load(with_setup(lambda entry: entry.update(stdin="run")))
        with self.assertRaisesRegex(coverage.CoverageError, "never stands in the argv"):
            coverage.load(with_setup(lambda entry: entry["argv"].append({"value": "config"})))


class T8JsonBodies(_Case):
    def test_t8_new_json_is_one_object_at_exit_0_and_at_each_refusal(self):
        workspace = self.workspace()
        folder = self.tmp / "d"
        folder.mkdir()
        text = self.tmp / "a.txt"
        text.write_text("x", encoding="utf-8")
        rows = (
            (["new", "Beam", "--step", str(STEP), "--json"], 0, "created"),
            (["new", "beam", "--json", f"--step={STEP}"], 7, "name_taken"),
            (["new", "p2", "--step", str(self.tmp / "none.step"), "--json"], 4, "step_missing"),
            (["new", "p2", "--step", str(text), "--json"], 5, "not_a_step_file"),
            (["new", "p2", "--step", str(folder), "--json"], 6, "step_is_folder"),
            (["new", "p2", "--step", "--json"], 9, "usage_error"),
            (["new", "p2", "p3", "--step", str(STEP), "--json"], 9, "usage_error"),
            (["new", "p2", "--json"], 9, "usage_error"),
            (["new", "--json"], 9, "usage_error"),
            (["new", "a/b", "--step", str(STEP), "--json"], 10, "bad_name"),
        )
        for words, code, status in rows:
            with self.subTest(words=words):
                before = listing(workspace)
                got, out, err = fea(workspace, words)
                body = one_object(self, out)
                self.assertEqual(list(body), NEW_KEYS)
                self.assertEqual((got, body["command"], body["status"], body["exit_code"]),
                                 (code, "new", status, code), body)
                if code == 0:
                    self.assertEqual(body["project"], "beam")
                    self.assertEqual(Path(body["step_file"]).read_bytes(), STEP.read_bytes())
                else:
                    self.assertEqual((body["project"], body["project_path"], body["step_file"]), (None, None, None))
                    self.assertEqual(listing(workspace), before)
                self.assertTrue(body["message"])

    def test_t8_the_table_of_new_holds_the_codes_of_the_command(self):
        self.assertEqual(cli.NEW_EXIT_CODES, {
            "created": 0, "error": 1, "step_missing": cli.STEP_EXIT_MISSING,
            "not_a_step_file": cli.STEP_EXIT_SUFFIX, "step_is_folder": cli.STEP_EXIT_DIRECTORY,
            "name_taken": cli.STEP_EXIT_NAME_TAKEN, "usage_error": cli.STEP_EXIT_USAGE,
            "bad_name": cli.STEP_EXIT_BAD_NAME, "copy_failed": cli.STEP_EXIT_COPY_FAILED})
        self.assertEqual(len(set(cli.NEW_EXIT_CODES.values())), len(cli.NEW_EXIT_CODES))
        table = coverage.load()
        self.assertEqual({word: spec["exit_code"] for word, spec in table["new"]["statuses"].items()},
                         cli.NEW_EXIT_CODES)
        self.assertEqual({word: spec["exit_code"] for word, spec in table["setup"]["statuses"].items()},
                         setup_config.SETUP_EXIT_CODES)
        self.assertEqual(setup_config.SETUP_EXIT_CODES,
                         {"written": 0, "refused": 1, "resource_stop": 3, "error": 1, "usage_error": 2})

    def _in_process_new(self, words, **patches):
        """cli.main(["new", ...]) in this process on a scratch projects folder: (code, stdout)."""
        projects = self.tmp / "inproc" / "projects"
        projects.mkdir(parents=True, exist_ok=True)
        out = io.StringIO()
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(cli, "PROJECTS_DIR", projects))
            for name, value in patches.items():
                stack.enter_context(mock.patch.object(cli, name, value))
            stack.enter_context(contextlib.redirect_stdout(out))
            code = cli.main(["new", *words])
        return code, out.getvalue(), projects

    def test_t8_the_two_further_answers_of_new_are_one_object_too(self):
        # (a) the name is taken between the two checks: new_project answers 1
        calls = []
        real = cli._new_project_slug

        def taken_late(name):
            calls.append(name)
            return real(name) if len(calls) == 1 else ("late", "exists", "A project called late already exists.")

        code, out, projects = self._in_process_new(["late", "--step", str(STEP), "--json"],
                                                   _new_project_slug=taken_late)
        body = one_object(self, out)
        self.assertEqual((code, body["status"], body["exit_code"], body["project"]), (1, "error", 1, None), body)
        self.assertIn("already exists", body["message"])
        self.assertEqual(list(projects.iterdir()), [])
        # (b) a folder name that raises
        calls.clear()

        def raises_late(name):
            calls.append(name)
            return real(name) if len(calls) == 1 else ("con", "bad_dir_name", "Invalid project name 'con': reserved.")

        code, out, projects = self._in_process_new(["con2", "--step", str(STEP), "--json"],
                                                   _new_project_slug=raises_late)
        body = one_object(self, out)
        self.assertEqual((code, body["status"], body["exit_code"]), (1, "error", 1), body)
        self.assertIn("Invalid project name 'con'", body["message"])
        self.assertEqual(list(projects.iterdir()), [])

    def test_t8_a_failed_copy_is_exit_11_and_the_project_stands_without_geometry(self):
        failed = cli.StepOutcome(cli.STEP_EXIT_COPY_FAILED, "Could not copy 'x.step' into geometry: disk full")
        code, out, projects = self._in_process_new(["pc", "--step", str(STEP), "--json"],
                                                   copy_step_into=lambda source, folder: failed)
        body = one_object(self, out)
        self.assertEqual((code, body["status"], body["exit_code"], body["project"], body["step_file"]),
                         (11, "copy_failed", 11, "pc", None), body)
        self.assertEqual(Path(body["project_path"]), projects / "pc")
        self.assertEqual(list((projects / "pc" / "geometry").iterdir()), [])

    def test_t8_without_json_the_texts_are_as_before(self):
        workspace = self.workspace()
        code, out, err = fea(workspace, ["new", "beam", "--step", str(STEP)])
        self.assertEqual(code, 0, out + err)
        project = workspace / "projects" / "beam"
        self.assertIn(f"  Created {project}", out)
        self.assertIn(f"  Copied {STEP.name} into {project / 'geometry'}", out)
        self.assertIn("  Next: put ONE STEP file in the geometry folder.", out)
        self.assertNotIn("{", out)
        code, out, err = fea(workspace, ["new", "beam", "--step", str(STEP)])
        self.assertEqual(code, 7)
        self.assertEqual(out, "\n  A project called beam already exists.\n  No project was created.\n\n")
        config_file = self.tmp / "config.json"
        config_file.write_text(json.dumps(CONFIG), encoding="utf-8")
        code, out, err = fea(workspace, ["setup", "beam", "r1", "--config", str(config_file)])
        self.assertEqual(code, 0, out + err)
        written = project / "runs" / "r1" / "run_config.py"
        self.assertEqual(out, f"\n  $ python -m tagging.setup_run {project} r1 --config {config_file}\n\n"
                              f"  Written: {written}\n")
        code, out, err = fea(workspace, ["setup", "beam", "r1", "--config", str(config_file)])
        self.assertEqual(code, 1)
        self.assertIn("The run configuration was REFUSED (1 problem); nothing was written:", out)
        self.assertIn("  1. Run 'r1' already exists; a run is never overwritten. Choose a new name.", out)

    def test_t8_setup_json_is_one_object_on_every_path_the_test_reaches(self):
        workspace = self.workspace()
        code, out, err = fea(workspace, ["new", "beam", "--step", str(STEP)])
        self.assertEqual(code, 0, out + err)
        project = workspace / "projects" / "beam"
        config_file = self.tmp / "config.json"
        config_file.write_text(json.dumps(CONFIG), encoding="utf-8")
        bad_file = self.tmp / "bad.json"
        bad_file.write_text(json.dumps(dict(CONFIG, material="unobtainium", colour=1)), encoding="utf-8")
        not_json = self.tmp / "not.json"
        not_json.write_text("{not json", encoding="utf-8")
        rows = (
            (["setup", "beam", "r1", "--config", str(config_file), "--json"], None, 0, "written"),
            (["setup", "beam", "--json", "r2", "--config", "-"], json.dumps(CONFIG), 0, "written"),
            (["setup", "beam", "r3", "--config", str(bad_file), "--json"], None, 1, "refused"),
            (["setup", "beam", "r3", "--config", str(not_json), "--json"], None, 1, "refused"),
            (["setup", "beam", "r3", "--config", str(self.tmp / "none.json"), "--json"], None, 1, "refused"),
            (["setup", "beam", "r3", "--config", "-", "--json"], "", 1, "refused"),
            (["setup", "beam", "r3", "--config", "-", "--json"], "[1, 2", 1, "refused"),
            (["setup", "beam", "r1", "--config", str(config_file), "--json"], None, 1, "refused"),
            (["setup", "beam", "--config", str(config_file), "--json"], None, 1, "error"),
            (["setup", "beam", "r3", "--config", str(config_file), "--edit", "--json"], None, 1, "error"),
            (["setup", "nosuch", "r3", "--config", str(config_file), "--json"], None, 1, "error"),
            # with --json the project word is taken exactly: no prefix, no part, no other folder
            (["setup", "bea", "r3", "--config", str(config_file), "--json"], None, 1, "error"),
            (["setup", "eam", "r3", "--config", str(config_file), "--json"], None, 1, "error"),
            (["setup", str(self.tmp / "beam"), "r3", "--config", str(config_file), "--json"], None, 1, "error"),
            (["setup", str(project), "r4", "--config", str(config_file), "--json"], None, 0, "written"),
            (["setup", "beam", "r3", "--json"], None, 2, "usage_error"),
            (["setup", "beam", "r3", "--config", str(config_file), "--nosuch", "--json"], None, 2, "usage_error"),
            (["setup", "--json"], None, 2, "usage_error"),
        )
        for words, stdin_text, code, status in rows:
            with self.subTest(words=words, stdin=stdin_text):
                before = listing(project)
                got, out, err = fea(workspace, words, stdin_text)
                body = one_object(self, out)
                self.assertEqual(list(body), SETUP_KEYS)
                self.assertEqual((got, body["command"], body["status"], body["exit_code"]),
                                 (code, "setup", status, code), body)
                self.assertEqual(body["problems"] != [], status == "refused")
                if status == "written":
                    self.assertTrue(Path(body["run_config"]).is_file())
                    self.assertEqual((body["project"], body["notes"]), ("beam", []))
                else:
                    self.assertIsNone(body["run_config"])
                    self.assertEqual(listing(project), before)
        # every problem stands in the list, one text each
        got, out, err = fea(workspace, ["setup", "beam", "r3", "--config", str(bad_file), "--json"])
        problems = one_object(self, out)["problems"]
        self.assertEqual(len(problems), 2, problems)
        self.assertTrue(any("Unknown top-level key(s): colour" in problem for problem in problems))
        self.assertTrue(any("material 'unobtainium'" in problem for problem in problems))
        # the two runs written from a file and from standard input hold the same bytes but the name
        first = (project / "runs" / "r1" / "run_config.py").read_text(encoding="utf-8")
        second = (project / "runs" / "r2" / "run_config.py").read_text(encoding="utf-8")
        self.assertEqual(first.replace("r1", "r2"), second)


class T9LeftoverRefused(_Case):
    def test_t9_the_tool_refuses_a_run_name_with_a_leftover_and_removes_nothing(self):
        workspace = self.workspace()
        project = self.project(workspace)
        kept = project / "runs" / "rx" / "setup" / "notes.txt"
        kept.parent.mkdir(parents=True)
        kept.write_text("kept", encoding="utf-8")
        staged = project / ".creating_ry" / "half.txt"
        staged.parent.mkdir()
        staged.write_text("half", encoding="utf-8")
        (project / "runs" / "rf").write_text("a file", encoding="utf-8")
        os.symlink(project / "geometry", project / "runs" / "rl")
        (project / "runs" / "re").mkdir()
        self.refused(workspace, "setup_run", {"project": "beam", "run": "rx", "config": CONFIG},
                     "a folder named 'rx' already stands in the runs folder", "this tool removes nothing",
                     "freed at the terminal only")
        self.refused(workspace, "setup_run", {"project": "beam", "run": "ry", "config": CONFIG},
                     "the staging entry '.creating_ry' of an interrupted set-up", "this tool removes nothing",
                     "freed at the terminal only")
        self.refused(workspace, "setup_run", {"project": "beam", "run": "rf", "config": CONFIG},
                     "a file named 'rf' already stands in the runs folder")
        self.refused(workspace, "setup_run", {"project": "beam", "run": "rl", "config": CONFIG},
                     "a link named 'rl' already stands in the runs folder")
        self.refused(workspace, "setup_run", {"project": "beam", "run": "re", "config": CONFIG},
                     "a folder named 're' already stands in the runs folder")
        self.assertEqual((kept.read_text(encoding="utf-8"), staged.read_text(encoding="utf-8")), ("kept", "half"))


class T10TerminalNotes(_Case):
    def test_t10_the_terminal_json_names_each_removal_and_creation_in_notes(self):
        workspace = self.workspace()
        code, out, err = fea(workspace, ["new", "beam", "--step", str(STEP)])
        self.assertEqual(code, 0, out + err)
        project = workspace / "projects" / "beam"
        config_file = self.tmp / "config.json"
        config_file.write_text(json.dumps(CONFIG), encoding="utf-8")
        # (1) a leftover folder of the run name: only setup/ with one file in it
        kept = project / "runs" / "rx" / "setup" / "notes.txt"
        kept.parent.mkdir(parents=True)
        kept.write_text("kept", encoding="utf-8")
        code, out, err = fea(workspace, ["setup", "beam", "rx", "--config", str(config_file), "--json"])
        body = one_object(self, out)
        self.assertEqual((code, body["status"], body["exit_code"]), (0, "written", 0), body)
        self.assertEqual(len(body["notes"]), 1, body)
        self.assertTrue(body["notes"][0].startswith("Removed the leftover folder runs/rx"), body)
        self.assertFalse(kept.exists())
        self.assertTrue((project / "runs" / "rx" / "run_config.py").is_file())
        # (2) a staging folder of an interrupted attempt
        staged = project / ".creating_ry" / "half.txt"
        staged.parent.mkdir()
        staged.write_text("half", encoding="utf-8")
        code, out, err = fea(workspace, ["setup", "beam", "ry", "--config", str(config_file), "--json"])
        body = one_object(self, out)
        self.assertEqual((code, body["status"]), (0, "written"), body)
        self.assertEqual(len(body["notes"]), 1, body)
        self.assertTrue(body["notes"][0].startswith("Removed the staging folder .creating_ry"), body)
        self.assertFalse(staged.parent.exists())
        # (3) a project without project_config.py: cli.py does not list such a folder as a
        # project, so this state is reached at the module's own door (the entry the tool starts)
        (project / "project_config.py").unlink()
        code, out, err = module_setup(workspace, [str(project), "rz", "--config", str(config_file), "--json"])
        body = one_object(self, out)
        self.assertEqual((code, body["status"], body["project"], body["run"]), (0, "written", "beam", "rz"), body)
        self.assertEqual(len(body["notes"]), 1, body)
        self.assertTrue(body["notes"][0].startswith("Created project_config.py in beam"), body)
        self.assertTrue((project / "project_config.py").is_file())

    def test_t10_without_json_the_terminal_prints_these_lines_as_before(self):
        workspace = self.workspace()
        code, out, err = fea(workspace, ["new", "beam", "--step", str(STEP)])
        self.assertEqual(code, 0, out + err)
        project = workspace / "projects" / "beam"
        config_file = self.tmp / "config.json"
        config_file.write_text(json.dumps(CONFIG), encoding="utf-8")
        (project / "runs" / "rx" / "setup").mkdir(parents=True)
        (project / ".creating_rx").mkdir()
        (project / "project_config.py").unlink()
        code, out, err = module_setup(workspace, [str(project), "rx", "--config", str(config_file)])
        self.assertEqual(code, 0, out + err)
        self.assertEqual(out, (
            "  Created project_config.py in beam (needed for ./fea list and the menu).\n"
            "  Removed the leftover folder runs/rx: it held only a setup folder or nothing, the remains of an "
            "unfinished setup, so the name can be used.\n"
            f"  Written: {project / 'runs' / 'rx' / 'run_config.py'}\n"))


if __name__ == "__main__":
    unittest.main()
