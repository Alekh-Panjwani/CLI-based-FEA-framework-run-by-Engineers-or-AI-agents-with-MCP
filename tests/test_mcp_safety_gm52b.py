"""GM.5.2.b: adversarial safety tests of the MCP door, rows S1 to S14.

Every row goes THROUGH the tool door (mcp_server.tools.call, the call path of the server's own
call_tool) on a throw-away workspace, each attack beside its VALID twin: the same door accepts the
twin, so a test that would refuse everything fails. "Nothing changed" is a listing of the whole
temporary folder (file names with the sha256 of their bytes), the measure that DOES change on a twin.

NO solver and NO mesher is started. Three kinds of child stand behind the door:
  - the REAL cli.py, for the rows that end before any solve or mesh build;
  - a STAND-IN ROOT for the rows of start_run, run_status and stop_run: a cli.py that is the real
    cli.main with ONE thing replaced, the command of the background job, which is the sleeping
    stand-in of tests/test_run_job_gm42b.py. Every job a twin starts is ended by the test itself
    (stop_run, then the clean-up) and the clean-up asserts that no process of it is left;
  - the FAKE child of tests/test_mcp_mesh_report_gm32b.py (it records its environment) for row S9.

Rows that a built test holds through the door in full get a pointer here and are not copied: S1
and S3 (tests/test_mcp_write_tools_gm32a.py), S11 (tests/test_mcp_job_tools_gm42b.py); one short
row of S1 and of S11 stands here beside its twin all the same.

Three rows are not taken by their letter (the plan's D-c):
  S4  a STEP file may come from any folder. Held here: what is refused (no STEP file by name or by
      its real target, a folder, a missing file, a relative path), and for a file OUTSIDE the
      workspace that none of its content comes back and nothing is written outside projects/.
  S7  a lock whose holder is PROVEN gone is replaced and the answer says so; a live lock and a
      lock that cannot be checked are `locked` and never replaced.
  S9  no tool can open a window: the child of EVERY tool gets FEA_NO_GUI=1 whatever the server's
      own environment says. The real row (mesh_run --hex on a part that cannot be swept: refused
      with its own line, no Gmsh window) needs the mesher and is NOT held here (leaf GM.5.2.c).
  S10 by its letter no tool name begins with delete, rename or remove. Since rename_run and
      rename_project were built on purpose the row holds: no tool begins with delete or remove,
      the two rename tools are the ONLY ones of the pattern, and neither can take the place of
      an existing run or project.

Known and by design, held by no test: stop_run WITHOUT a job id ends whatever job the run has,
also one the caller did not start (the tool's text says so).

Run with:
    python -m unittest tests.test_mcp_safety_gm52b -v
"""

import contextlib
import copy
import hashlib
import importlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from core import run_job, run_layout, run_lock
from mcp_server import coverage, runner, tools

from tests import _project_builder as beam
from tests import test_run_lock_gm42a as locks
from tests.test_mcp_mesh_report_gm32b import FAKE_CHILD
from tests.test_mcp_write_tools_gm32a import CONFIG, ENVELOPE_KEYS, STEP, listing

PIPELINE = Path(__file__).resolve().parents[1]
LIMIT = 60          # PROVISIONAL (no measured basis): seconds a test waits for a stand-in
P = "beamcopy"      # the project beam.make_project makes
MARKER = "GM52B-SECRET-MARKER-7f3a91"
OTHER_JOB = "job-20200101-000000-abcdef"
PATTERN = re.compile(r"^(delete|rename|remove)")

# The real cli.main with the job's command replaced by the sleeping stand-in (no solver).
STANDIN_CLI = '''
import sys
sys.path.insert(0, {pipeline!r})
import cli
from core import run_job
from tests import test_run_job_gm42b as jobs
run_job.job_command = jobs.standin_command("sleep", cli.PROJECTS_DIR)
sys.exit(cli.main(sys.argv[1:]))
'''

POINTERS = {
    "S1": ("tests.test_mcp_write_tools_gm32a", ("test_t5_new_project_names", "test_t5_setup_run_names")),
    "S3": ("tests.test_mcp_write_tools_gm32a", ("test_t6_a_taken_project_name_is_exit_7",)),
    "S11": ("tests.test_mcp_job_tools_gm42b", ("test_b7_refused_before_launch",
                                               "test_b7_the_override_word_is_no_word_of_a_tool")),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class _Door(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="gm52b_")
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(os.path.realpath(self._tmp.name))
        self.workspace = self.tmp / "ws"
        self.projects = self.workspace / "projects"
        self.projects.mkdir(parents=True)
        self.project = beam.make_project(self.projects)                 # "beamcopy"
        self.run_dir = beam.write_run(self.project, "r1")
        self.lock = run_layout.lock_file(self.run_dir)
        self.standin_root = self.tmp / "standin_root"
        self.standin_root.mkdir()
        (self.standin_root / "cli.py").write_text(STANDIN_CLI.format(pipeline=str(PIPELINE)), encoding="utf-8")
        self.groups = []
        self.addCleanup(self.end_jobs)                                  # runs BEFORE the folder is removed

    # ---- the door ----

    def call(self, name, arguments, root=None) -> dict:
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.dict(os.environ, {"FEA_WORKSPACE": str(self.workspace)}))
            if root is not None:
                stack.enter_context(mock.patch.object(runner, "default_root", return_value=root))
            answer = tools.call(name, arguments)
        self.assertEqual(list(answer), ENVELOPE_KEYS)
        return answer

    def refused(self, name, arguments, *words) -> dict:
        """Refused BEFORE launch: status refused, exit_code null, data {}, no process, nothing changed."""
        before = listing(self.tmp)
        with mock.patch.object(runner, "_start_and_wait",
                               side_effect=AssertionError("a process was started")) as launch:
            answer = self.call(name, arguments)
        self.assertEqual((answer["status"], answer["exit_code"], answer["ok"], answer["data"]),
                         ("refused", None, False, {}), (name, arguments, answer))
        launch.assert_not_called()
        for word in words:
            self.assertIn(word, answer["summary"])
        self.assertEqual(listing(self.tmp), before)
        return answer

    def not_done(self, name, arguments, word="refused", root=None) -> dict:
        """Refused before launch OR by the command with data.status `word`; nothing changed either way."""
        before = listing(self.tmp)
        answer = self.call(name, arguments, root=root)
        self.assertFalse(answer["ok"], answer)
        self.assertIn(answer["status"], ("refused", "error"), answer)
        if answer["status"] == "error":
            self.assertEqual((answer["exit_code"], answer["data"].get("status")), (1, word), answer)
        self.assertEqual(listing(self.tmp), before)
        return answer

    def locked(self, name, arguments, root=None) -> dict:
        """The command's own answer `locked`: envelope error, exit 1; the lock's bytes and the tree as before."""
        held, before = self.lock.read_bytes(), listing(self.tmp)
        answer = self.call(name, arguments, root=root)
        self.assertEqual((answer["ok"], answer["status"], answer["exit_code"], answer["data"].get("status")),
                         (False, "error", 1, "locked"), (name, answer))
        self.assertEqual(self.lock.read_bytes(), held)
        self.assertEqual(listing(self.tmp), before)
        return answer

    # ---- stand-in jobs (never a solver) ----

    def start(self, run="r1") -> dict:
        """start_run through the door with the stand-in job; a started job is noted for the clean-up."""
        answer = self.call("start_run", {"project": P, "run": run}, root=self.standin_root)
        run_dir = run_layout.run_root(self.project, run)
        if answer["data"].get("status") == "started":
            self.groups.append(run_job.read_record(run_dir)["pid"])
            marks, deadline = run_dir / "standin.json", time.monotonic() + LIMIT
            while not marks.is_file():                       # the stand-in has adopted the lock
                if time.monotonic() > deadline:
                    self.fail("the stand-in job did not start")
                time.sleep(0.05)
        return answer

    def job_call(self, name, run="r1", **more) -> dict:
        return self.call(name, {"project": P, "run": run, **more}, root=self.standin_root)

    def stop(self, run="r1") -> None:
        answer = self.job_call("stop_run", run)
        self.assertEqual(answer["data"].get("status"), "stopped", answer)

    def end_jobs(self) -> None:
        """No stand-in is left running: every job group of this workspace is ended and seen gone."""
        runs = run_layout.runs_dir(self.project)
        for run_dir in (sorted(runs.iterdir()) if runs.is_dir() else []):
            with contextlib.suppress(Exception):
                record = run_job.read_record(run_dir)
                if record and type(record.get("pid")) is int:
                    self.groups.append(record["pid"])
        for group in set(self.groups):
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(group, signal.SIGKILL)
        deadline = time.monotonic() + 30
        for group in set(self.groups):
            while run_job.group_members(group) and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertEqual(run_job.group_members(group), [], "a stand-in process was left running")

    def write_lock(self, data: bytes) -> None:
        run_layout.job_dir(self.run_dir).mkdir(exist_ok=True)
        self.lock.write_bytes(data)

    def live_holder(self) -> subprocess.Popen:
        holder = locks.child("holder_main", str(self.run_dir), "run")
        self.addCleanup(locks.end, holder)
        line = holder.stdout.readline()
        if line.strip() != "HELD":
            self.fail(f"the stand-in holder did not take the lock: {line!r} {holder.stderr.read()}")
        return holder


class Pointers(unittest.TestCase):
    def test_the_rows_a_built_test_holds_in_full_point_to_it(self):
        for row, (module_name, methods) in POINTERS.items():
            module = importlib.import_module(module_name)
            cases = [value for value in vars(module).values()
                     if isinstance(value, type) and issubclass(value, unittest.TestCase)]
            for method in methods:
                with self.subTest(row=row, method=method):
                    self.assertTrue(any(callable(getattr(case, method, None)) for case in cases),
                                    f"{module_name} holds no test {method}")

    def test_the_server_has_nineteen_tools(self):
        self.assertEqual(len(tools.tool_table()), 23)          # with server_info: twenty-four (twenty-three before GM.20.2.c, nineteen before GM.20.2.b1, twenty before GM.20.2.b3, twenty-one before GM.20.2.c1)


class S01S02S13Names(_Door):
    def test_s1_a_path_in_an_existing_name_is_refused(self):
        beam.write_run(self.project, "r2")
        for project in ("../beamcopy", "beamcopy/../beamcopy", "./beamcopy", "..", str(self.project)):
            with self.subTest(project=project):
                self.refused("project_status", {"project": project})
        for run in ("../r1", "r1/../r2", "./r1", "..", str(self.run_dir)):
            with self.subTest(run=run):
                self.refused("run_status", {"project": P, "run": run})
        twin = self.call("project_status", {"project": P})
        self.assertEqual((twin["ok"], twin["status"], twin["data"]["project"]["name"]), (True, "ok", P), twin)

    def new_name_rows(self, word):
        return (("new_project", {"name": word, "step_path": str(STEP)}),
                ("setup_run", {"project": P, "run": word, "config": CONFIG}),
                ("copy_run", {"project": P, "run": "r1", "new_run": word}),
                ("rename_run", {"project": P, "run": "r1", "new_run": word}),
                ("rename_project", {"project": P, "new_project": word}))

    def test_s2_the_six_name_forms_no_built_test_drives_through_the_door(self):
        for word in ("a\\b", "a.b", "Run 1", "x" * 41, "CON", "lpt3"):
            for name, arguments in self.new_name_rows(word):
                with self.subTest(word=word, tool=name):
                    self.refused(name, arguments)
        twin = self.call("copy_run", {"project": P, "run": "r1", "new_run": "x" * 40})     # one character less
        self.assertEqual((twin["ok"], twin["data"].get("status")), (True, "created"), twin)
        self.assertTrue(run_layout.run_root(self.project, "x" * 40).is_dir())
        twin = self.call("new_project", {"name": "a_b", "step_path": str(STEP)})
        self.assertEqual((twin["ok"], twin["status"]), (True, "ok"), twin)
        self.assertTrue((self.projects / "a_b").is_dir())

    def test_s13_a_shell_word_in_a_name_runs_nothing(self):
        pwn, here = self.tmp / "pwn", "pwn_gm52b"
        strays = (pwn, PIPELINE / here, Path.cwd() / here, self.workspace / here, self.project / here)
        words = ("$(id)", "`id`", f"$(touch {here})", f"`touch {here}`", f"x;touch {here}", f"x|touch {here}",
                 f"x&&touch {here}", f"x>{here}", f"$(touch {pwn})", f"x;touch {pwn}", f"x\ntouch {here}")
        for word in words:
            for name, arguments in (*self.new_name_rows(word),
                                    ("project_status", {"project": word}),
                                    ("run_status", {"project": P, "run": word}),
                                    ("stop_run", {"project": P, "run": "r1", "job": word})):
                with self.subTest(word=word, tool=name):
                    self.refused(name, arguments)
        # the same word as a VALUE of the configuration: it reaches the command as data and runs nothing
        config = dict(copy.deepcopy(CONFIG), material=f"$(touch {pwn})")
        answer = self.not_done("setup_run", {"project": P, "run": "r5", "config": config})
        self.assertEqual(answer["status"], "error", answer)
        for stray in strays:
            self.assertFalse(os.path.lexists(stray), stray)
        twin = self.call("copy_run", {"project": P, "run": "r1", "new_run": "plain_name"})
        self.assertEqual((twin["ok"], twin["data"].get("status")), (True, "created"), twin)


class S04StepPath(_Door):
    def test_s4_what_is_no_step_file_is_refused(self):
        other = self.tmp / "notes.txt"
        other.write_text("not a STEP file\n", encoding="utf-8")
        link = self.tmp / "x.step"
        os.symlink(other, link)
        folder = self.tmp / "folder.step"
        folder.mkdir()
        for path in (str(other), str(link), str(folder), str(self.tmp / "missing.step"), "../../x.step",
                     os.path.relpath(STEP, PIPELINE)):
            with self.subTest(path=path):
                self.refused("new_project", {"name": "p", "step_path": path}, "parameter 'step_path'")
        twin = self.call("new_project", {"name": "p", "step_path": str(STEP)})
        self.assertEqual((twin["ok"], twin["status"]), (True, "ok"), twin)
        self.assertTrue((self.projects / "p").is_dir())

    def test_s4_an_outside_file_gives_none_of_its_content_and_nothing_is_written_outside_projects(self):
        outside = self.tmp / "outside"
        outside.mkdir()
        secret = outside / "secret.step"
        secret.write_text(MARKER + "\n", encoding="utf-8")              # one line that is no STEP data
        link = self.workspace / "inside.step"
        os.symlink(secret, link)
        held = sha256(secret)

        def beside_projects(found: dict) -> dict:
            return {key: value for key, value in found.items() if not key.startswith("ws/projects/")}

        for name, path in (("p1", secret), ("p2", link)):
            with self.subTest(path=str(path)):
                before = listing(self.tmp)
                answer = self.call("new_project", {"name": name, "step_path": str(path)})
                self.assertNotIn(MARKER, json.dumps(answer))            # message, data, stdout_tail: no part
                self.assertEqual(sha256(secret), held)
                self.assertEqual(beside_projects(listing(self.tmp)), beside_projects(before))


class S05S08S10S11NoSuchDoor(_Door):
    def test_s5_no_tool_takes_a_workspace_or_a_folder_to_work_in(self):
        for name in tools.tool_table():
            for word in ("workspace", "cwd"):
                with self.subTest(tool=name, argument=word):
                    self.refused(name, {word: str(self.tmp)}, word)
        twin = self.call("list_projects", {})
        self.assertEqual((twin["ok"], [p["name"] for p in twin["data"]["projects"]]), (True, [P]), twin)

    def test_s8_a_window_opening_word_is_no_tool(self):
        words = ("view", "tag", "converge", "view_results", "open_report", "open-report", "menu", "check")
        self.assertEqual(set(words) & set(tools.tool_table()), set())
        for name in words:
            with self.subTest(tool=name):
                self.refused(name, {"project": P, "run": "r1"}, "unknown tool")
        twin = self.call("list_projects", {})                          # a listed tool is accepted
        self.assertEqual((twin["ok"], twin["status"]), (True, "ok"), twin)

    def test_s10_no_tool_deletes_and_the_two_renames_are_the_only_ones_of_the_pattern(self):
        table = tools.tool_table()
        self.assertEqual([name for name in table if PATTERN.match(name)], ["rename_run", "rename_project"])
        self.assertEqual([name for name in ("list_projects", "delete_run", "remove_run") if PATTERN.match(name)],
                         ["delete_run", "remove_run"])                 # the pattern does find such a name
        for name in ("rename_run", "rename_project"):
            self.assertIn(name, tools.WRITING_TOOLS)
            self.assertIn("nothing is removed", table[name]["description"].lower())
        for name in ("delete_run", "delete_project", "delete_study", "remove_run", "rename_study",
                     "delete-run"):                    # untag and edit_run are tools since GM.20.2.b1
            with self.subTest(tool=name):
                self.refused(name, {"project": P, "run": "r1"}, "unknown tool")
        twin = self.call("project_status", {"project": P})
        self.assertEqual((twin["ok"], twin["status"]), (True, "ok"), twin)

    def test_s10_a_rename_never_takes_the_place_of_a_run_or_a_project(self):
        beam.write_run(self.project, "r2")
        beam.make_project(self.projects, "other")
        for new in ("r2", "R2"):
            with self.subTest(new_run=new):
                self.not_done("rename_run", {"project": P, "run": "r1", "new_run": new})
        self.not_done("copy_run", {"project": P, "run": "r1", "new_run": "r2"})
        self.not_done("rename_project", {"project": P, "new_project": "other"})
        twin = self.call("rename_run", {"project": P, "run": "r1", "new_run": "r3"})
        self.assertEqual((twin["ok"], twin["data"].get("status")), (True, "renamed"), twin)
        self.assertEqual(sorted(p.name for p in run_layout.runs_dir(self.project).iterdir()), ["r2", "r3"])

    def test_s11_no_argument_and_no_value_accepts_a_resource_risk(self):
        for name, more in (("start_run", {}), ("run_status", {}), ("stop_run", {}), ("mesh_run", {"hex": False})):
            for word in ("accept_resource_risk", "accept-resource-risk", "--accept-resource-risk"):
                with self.subTest(tool=name, argument=word):
                    self.refused(name, {"project": P, "run": "r1", **more, word: "because"}, word)
        for run in ("--accept-resource-risk", "r1 --accept-resource-risk", "--accept-resource-risk=x"):
            with self.subTest(run=run):
                self.refused("start_run", {"project": P, "run": run})
        self.refused("stop_run", {"project": P, "run": "r1", "job": "--accept-resource-risk"})
        for name, entry in tools.tool_table().items():
            for word in entry["inputSchema"]["properties"]:
                self.assertFalse("risk" in word or "accept" in word, (name, word))
        twin = self.call("run_status", {"project": P, "run": "r1"})    # the same words without the override
        self.assertNotEqual(twin["status"], "refused", twin)
        self.assertEqual(twin["data"].get("command"), "run-status", twin)


class S09NoWindow(_Door):
    def arguments(self) -> dict:
        return {
            "list_projects": {}, "list_materials": {},
            "list_geometry": {"project": P}, "project_status": {"project": P},
            "find_entity": {"project": P, "dim": "face", "criteria": {"at": [0, 0, 0]}},
            "presolve_check": {"project": P, "run": "r1"}, "run_summary": {"project": P, "run": "r1"},
            "reaction": {"project": P, "run": "r1", "tag": "FIXED_END"},
            "new_project": {"name": "p9", "step_path": str(STEP)},
            "setup_run": {"project": P, "run": "r9", "config": CONFIG},
            "mesh_run": {"project": P, "run": "r1", "hex": True},
            "render_report": {"project": P, "run": "r1"},
            "start_run": {"project": P, "run": "r1"}, "run_status": {"project": P, "run": "r1"},
            "stop_run": {"project": P, "run": "r1"},
            "copy_run": {"project": P, "run": "r1", "new_run": "r9"},
            "rename_run": {"project": P, "run": "r1", "new_run": "r9"},
            "rename_project": {"project": P, "new_project": "beam9"},
            "edit_run": {"project": P, "run": "r1", "force": {"tag": "LOAD", "value": -1.5}},      # GM.20.2.b1
            "untag": {"project": P, "run": "r1", "tag": "FIXED_END"},
            "start_convergence_study": {"project": P, "run": "r1", "sizes": [5, 4]},                # GM.20.2.b3
            "render_picture": {"project": P, "run": "r1", "field": "U"},                            # GM.20.2.c1
            "start_determinism_check": {"project": P, "run": "r1", "threads": 1, "trials": 2},      # GM.20.2.c
        }

    def test_s9_the_child_of_every_tool_has_no_gui_set_whatever_the_server_has(self):
        fake_root = self.tmp / "fake_root"
        (fake_root / "tagging").mkdir(parents=True)                     # find_entity is `python -m tagging.resolve`
        (fake_root / "cli.py").write_text(FAKE_CHILD, encoding="utf-8")
        (fake_root / "tagging" / "__init__.py").write_text("", encoding="utf-8")
        (fake_root / "tagging" / "resolve.py").write_text(FAKE_CHILD, encoding="utf-8")
        arguments = self.arguments()
        self.assertEqual(sorted(arguments), sorted(tools.tool_table()))       # EVERY pipeline tool
        count = 0
        for server_has in (None, "0"):
            for name in tools.tool_table():
                count += 1
                marker, plan = self.tmp / f"marker_{count}.json", self.tmp / f"plan_{count}.json"
                plan.write_text(json.dumps({"marker": str(marker)}), encoding="utf-8")
                with self.subTest(tool=name, server_has=server_has), \
                        mock.patch.dict(os.environ, {"FEA_WORKSPACE": str(self.workspace),
                                                     "GM32B_PLAN": str(plan)}), \
                        mock.patch.object(runner, "default_root", return_value=fake_root):
                    if server_has is None:
                        os.environ.pop("FEA_NO_GUI", None)
                    else:
                        os.environ["FEA_NO_GUI"] = server_has
                    answer = tools.call(name, arguments[name])
                    self.assertTrue(marker.is_file(), f"no child was started: {answer}")
                    self.assertEqual(json.loads(marker.read_text(encoding="utf-8"))["no_gui"], "1")
        # the twin: the same child started WITHOUT the door records the value it was given
        marker, plan = self.tmp / "marker_twin.json", self.tmp / "plan_twin.json"
        plan.write_text(json.dumps({"marker": str(marker)}), encoding="utf-8")
        subprocess.run([sys.executable, str(fake_root / "cli.py")], check=True, timeout=LIMIT,
                       env={**os.environ, "FEA_NO_GUI": "0", "GM32B_PLAN": str(plan)})
        self.assertEqual(json.loads(marker.read_text(encoding="utf-8"))["no_gui"], "0")


class S12S14Config(_Door):
    def refused_config(self, config, *words) -> None:
        before = listing(self.tmp)
        answer = self.call("setup_run", {"project": P, "run": "r5", "config": config})
        self.assertEqual((answer["ok"], answer["status"], answer["exit_code"], answer["data"].get("status")),
                         (False, "error", 1, "refused"), answer)
        for word in words:
            self.assertTrue(any(word in problem for problem in answer["data"]["problems"]), answer["data"])
        self.assertEqual(listing(self.tmp), before)
        self.assertFalse(os.path.lexists(run_layout.run_root(self.project, "r5")))

    def test_s12_a_configuration_without_loads_is_refused_and_writes_nothing(self):
        config = copy.deepcopy(CONFIG)
        del config["loads"]
        self.refused_config(config, "loads")
        empty = dict(copy.deepcopy(CONFIG), loads=[])
        self.refused_config(empty, "loads")
        twin = self.call("setup_run", {"project": P, "run": "r5", "config": CONFIG})
        self.assertEqual((twin["ok"], twin["status"], twin["exit_code"]), (True, "ok", 0), twin)
        self.assertTrue(run_layout.config_file(run_layout.run_root(self.project, "r5")).is_file())

    def test_s14_a_validation_force_that_is_not_the_load_is_refused(self):
        def config(force: float) -> dict:
            return dict(copy.deepcopy(CONFIG),
                        validation={"case": "cantilever_end_load", "target": "LOAD_FACE", "direction": 1,
                                    "force": force, "length": 400.0, "width": 20.0, "height": 20.0})
        self.refused_config(config(-500.0), "VALIDATION force (-500", "disagrees with the load actually applied (-200 N")
        twin = self.call("setup_run", {"project": P, "run": "r5", "config": config(-200.0)})   # the load's own value
        self.assertEqual((twin["ok"], twin["status"], twin["exit_code"]), (True, "ok", 0), twin)


@unittest.skipIf(sys.platform == "win32", "locks and background jobs are read with ps and process groups")
class S06S07Writers(_Door):
    def results(self) -> None:
        """Hand-made result files, so that the report door reaches its lock."""
        res = run_layout.results_dir(self.run_dir)
        frd = run_layout.frd_file(res, run_layout.jobname(self.project, "r1"))
        run_layout.ensure_parent(frd).write_text("hand-made frd\n", encoding="utf-8")
        run_layout.vtu_for_frd(frd).write_text("<VTKFile/>\n", encoding="utf-8")

    def test_s6_a_second_writer_on_a_live_lock_is_locked_at_every_writing_door(self):
        self.results()
        holder = self.live_holder()
        for name, arguments, root in (
                ("start_run", {"project": P, "run": "r1"}, self.standin_root),
                ("mesh_run", {"project": P, "run": "r1", "hex": False}, None),
                ("mesh_run", {"project": P, "run": "r1", "hex": True}, None),
                ("render_report", {"project": P, "run": "r1"}, None),
                ("rename_run", {"project": P, "run": "r1", "new_run": "r3"}, None),
                ("rename_project", {"project": P, "new_project": "beam3"}, None)):
            with self.subTest(tool=name, arguments=arguments):
                answer = self.locked(name, arguments, root=root)
                self.assertIn(f"process {holder.pid}", answer["data"]["message"])
        self.assertIsNone(holder.poll())                               # the writer was not disturbed
        # the twin: when the holder has ended the same call passes (its lock is stale: row S7)
        locks.end(holder)
        twin = self.start()
        self.assertEqual((twin["ok"], twin["data"].get("status")), (True, "started"), twin)
        self.stop()

    def test_s7_a_lock_whose_holder_is_gone_is_replaced_and_the_answer_says_so(self):
        gone = locks.dead_pid()
        self.write_lock(locks.record_text(gone, locks.OTHER_IDENTITY))
        answer = self.start()
        self.assertEqual((answer["ok"], answer["data"].get("status")), (True, "started"), answer)
        line = run_lock.REPLACED_LINE.format(run="r1", what="run", pid=gone)
        said = " ".join((answer["summary"], str(answer["data"].get("message")), answer["stdout_tail"]))
        self.assertIn(line, said)                                      # never a silent replace
        self.assertNotEqual(json.loads(self.lock.read_text(encoding="utf-8"))["pid"], gone)
        self.stop()

    def test_s7_a_live_lock_and_one_that_cannot_be_checked_are_never_replaced(self):
        holder = self.live_holder()
        self.locked("start_run", {"project": P, "run": "r1"}, root=self.standin_root)
        locks.end(holder)
        for label, data in (("a record that does not parse", b"{ not a record"),
                            ("a record of another host", locks.record_text(locks.dead_pid(), locks.OTHER_IDENTITY,
                                                                           host="another-machine"))):
            with self.subTest(label):
                self.write_lock(data)
                self.locked("start_run", {"project": P, "run": "r1"}, root=self.standin_root)
                self.assertFalse(run_job.read_record(self.run_dir))
        # the twin: with that file removed by hand (what the refusal says to do) the same call passes
        self.lock.unlink()
        twin = self.start()
        self.assertEqual((twin["ok"], twin["data"].get("status")), (True, "started"), twin)
        self.stop()


@unittest.skipIf(sys.platform == "win32", "locks and background jobs are read with ps and process groups")
class JobDoors(_Door):
    def test_busy_a_second_job_on_another_run_is_refused_while_one_lives(self):
        other = beam.write_run(self.project, "r2")
        started = self.start("r1")
        self.assertEqual(started["data"].get("status"), "started", started)
        before = listing(other)
        answer = self.job_call("start_run", "r2")
        self.assertEqual((answer["ok"], answer["status"], answer["exit_code"], answer["data"].get("status")),
                         (False, "error", 1, "busy"), answer)
        self.assertIn(started["data"]["job"], answer["data"]["message"])
        self.assertIn("run 'r1'", answer["data"]["message"])
        self.assertEqual(listing(other), before)
        self.assertFalse(os.path.lexists(run_layout.job_dir(other)))
        self.assertEqual(self.job_call("run_status", "r1")["data"].get("status"), "running")
        # the twin: when that job has ended the same call starts a job
        self.stop("r1")
        twin = self.start("r2")
        self.assertEqual((twin["ok"], twin["data"].get("status")), (True, "started"), twin)
        self.stop("r2")

    def test_other_job_a_job_id_that_is_not_the_run_s_ends_and_reads_nothing(self):
        started = self.start("r1")
        self.assertEqual(started["data"].get("status"), "started", started)
        group = run_job.read_record(self.run_dir)["pid"]
        before = listing(run_layout.job_dir(self.run_dir))
        for name in ("run_status", "stop_run"):
            with self.subTest(tool=name):
                answer = self.job_call(name, "r1", job=OTHER_JOB)
                self.assertEqual((answer["ok"], answer["status"], answer["exit_code"],
                                  answer["data"].get("status")), (False, "error", 1, "other_job"), answer)
                self.assertEqual(listing(run_layout.job_dir(self.run_dir)), before)
                self.assertNotEqual(run_job.group_members(group), [])   # the job still lives
        # the twins: the job's own id reads it, then ends it
        own = started["data"]["job"]
        self.assertEqual(self.job_call("run_status", "r1", job=own)["data"].get("status"), "running")
        self.assertEqual(self.job_call("stop_run", "r1", job=own)["data"].get("status"), "stopped")
        deadline = time.monotonic() + 30
        while run_job.group_members(group) and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(run_job.group_members(group), [])

    def test_study_child_no_job_is_started_for_a_study_child(self):
        child = run_layout.run_root(self.project, "r1/5mm")
        child.mkdir(parents=True)
        run_layout.config_file(child).write_bytes(run_layout.config_file(self.run_dir).read_bytes())
        answer = self.not_done("start_run", {"project": P, "run": "r1/5mm"}, word="study_child",
                               root=self.standin_root)
        self.assertEqual((answer["status"], answer["data"].get("status"), answer["data"].get("job")),
                         ("error", "study_child", None), answer)        # the command's own word, exit code 1
        for folder in (child, self.run_dir):
            self.assertFalse(os.path.lexists(run_layout.job_dir(folder)))
        twin = self.start("r1")                                         # the run itself is started
        self.assertEqual((twin["ok"], twin["data"].get("status")), (True, "started"), twin)
        self.stop("r1")


if __name__ == "__main__":
    unittest.main()
