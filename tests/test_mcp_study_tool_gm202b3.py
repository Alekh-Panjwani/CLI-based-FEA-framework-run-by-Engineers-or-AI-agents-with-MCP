"""
GM.20.2.b3: the convergence study through the MCP door. The tool start_convergence_study is a thin
wrapper of `fea start-study <project> <run> --sizes=<text> [--force] --json`; the study is followed
with the EXISTING tool run_status and ended with the EXISTING tool stop_run.

Every row goes through mcp_server.tools.call, so the tool's own path is the shipped one: the
runner's checks, ONE real door process per call, the envelope. NO mesher and NO solver is started.
The stand-ins are placed as tests/test_study_job_gm202b2.py places them, one process further out
(no switch in shipped code):
  - the door process of a call is a small script (written into the test's own folder and put in
    the place of cli.py through runner.default_root) that runs the REAL cli.main with the job's
    command replaced (shim_door);
  - the job's command is a small leading process whose child is the REAL `--json` door of
    tools.convergence with stand-ins for the two mesh build doors, run.run, the base run's mesh
    state, the hex geometry reader and the STEP lookup; each call is written to a call log;
  - FAIL CLOSED: without a mode word in the environment the job's command is one that ends with
    exit code 9 and starts nothing.
ONE row (a base run with no built mesh) uses the REAL job command, `cli.py converge ... --json`,
with no stand-in: the study refuses before anything is built, so nothing can be meshed or solved.
What no test here reaches: a real study that builds and solves through the tool (the Tester's
rows BT and BH), and a real `python -m mcp_server` (the calls here are tools.call).

Scratch: the folder named by FEA_TEST_SCRATCH when it is set, else the system's temporary folder.

Run with:
    python -m unittest tests.test_mcp_study_tool_gm202b3 -v
"""

import contextlib
import copy
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from core import job_json, run_job, run_layout
from core import resource_policy as policy
from mcp_server import coverage, runner, tools
from tests.test_converge_json_gm202b import Door
from tests.test_convergence_exit_code import BASE_RUN, _fake_run, _make_project
from tests.test_convergence_hex_g682a import BEAM, GIB, HEX_STATE, TET_STATE
from tools import convergence

PIPELINE = Path(__file__).resolve().parents[1]
PROJECT = "proj"
TOOL = "start_convergence_study"
LIMIT = 60          # PROVISIONAL: seconds a test waits for a stand-in before it fails
MODE_ENV = "FEA_GM202B3_STANDIN_MODE"       # read by the stand-in door of THIS file only
MODES = ("ok", "hex", "fail4", "hold")
ME = "import sys; from tests import test_mcp_study_tool_gm202b3 as t; "
SHIM = ("import os, sys\n"
        "sys.path.insert(0, {pipeline!r})\n"
        "os.chdir({pipeline!r})\n"
        "from tests import test_mcp_study_tool_gm202b3 as t\n"
        "sys.exit(t.shim_door(sys.argv[1:]))\n")
SCHEMA = {"type": "object",
          "properties": {"project": {"type": "string"}, "run": {"type": "string"},
                         "sizes": {"type": "array", "items": {"type": "number"}, "minItems": 1},
                         "force": {"type": "boolean"},
                         # G6.5.6.a: the five words of G6.5.2.g; sizes no longer required
                         "watch": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                         "change_limits": {"type": "object", "additionalProperties": {"type": "number"},
                                           "minProperties": 1},      # handed on as --allow (round 2 name)
                         "auto": {"type": "boolean"}, "ratio": {"type": "number"},
                         "max_steps": {"type": "integer"}},
          "required": ["project", "run"], "additionalProperties": False}


def _scratch() -> str | None:
    folder = os.environ.get("FEA_TEST_SCRATCH")
    if folder:
        os.makedirs(folder, exist_ok=True)
    return folder or None


# --------------------------------------------------------------------------- #
# The stand-ins (three processes: the door, the job's leader, the study).
# --------------------------------------------------------------------------- #

def shim_door(argv: list) -> int:
    """The door process of ONE tool call: the real cli.main with these words. Only the command of
    a job it starts is replaced; the mode word `real` leaves even that as shipped."""
    import cli
    mode = os.environ.get(MODE_ENV, "")
    with open(Path(os.environ["FEA_WORKSPACE"]) / "doors.log", "a", encoding="utf-8") as log:
        log.write(json.dumps(argv) + "\n")
    command = run_job.job_command if mode == "real" else standin_command(mode, cli.PROJECTS_DIR)
    with mock.patch.object(run_job, "job_command", command):
        return cli.main(argv)


def standin_command(mode: str, projects):
    """In the place of run_job.job_command. Fail closed: a job that is no study, or a mode word
    this file does not know, gets a command that starts nothing and ends with exit code 9."""
    def command(words):
        if words[0] != "converge" or mode not in MODES:
            return [sys.executable, "-c", "import sys; sys.exit(9)"]
        assert words[3].startswith("--sizes=") and words[-1] == "--json", words
        return [sys.executable, "-c", ME + "t.standin_leader(*sys.argv[1:])",
                str(Path(projects) / words[1]), words[2], words[3], mode,
                "force" if "--force" in words else ""]
    return command


def standin_leader(*words: str) -> None:
    """The job's leading process: starts the study process and relays its stdout (as cli.py's
    relay of `fea converge --json` does)."""
    done = subprocess.run([sys.executable, "-c", ME + "t.standin_study(*sys.argv[1:])", *words],
                          stdout=subprocess.PIPE)
    sys.stdout.buffer.write(done.stdout)
    sys.stdout.flush()
    sys.exit(done.returncode)


def standin_study(project_dir: str, run: str, sizes_word: str, mode: str, force: str = "") -> None:
    """The study process of the job: the real `--json` door of tools.convergence with stand-ins,
    given the sizes as the ONE word the job's command holds (`--sizes=<text>`).
    mode: ok | hex | fail4 (size 4 ends with exit code 2) | hold (the first solve waits for the
    file `release`)."""
    project = Path(project_dir)
    calls = project / "calls.log"
    plain = _fake_run({4.0: 2} if mode == "fail4" else {})

    def note(word: str, name) -> None:
        with open(calls, "a", encoding="utf-8") as log:
            log.write(f"{word} {name}\n")

    def solve(project_dir, run_name, export_vtu=True, verbose=False, quiet=False):
        note("solve", run_name)
        if mode == "hold":
            while not (project / "release").exists():
                time.sleep(0.05)
        return plain(project_dir, run_name, export_vtu, verbose, quiet)

    def lengths(step_path):
        note("lengths", step_path)
        return dict(BEAM)

    words = [str(project), run, sizes_word] + (["--force"] if force else []) + ["--json"]
    with mock.patch("run.run", solve), \
            mock.patch("tools.mesh_menu.build_run_mesh", lambda *a, **k: note("tet", a[1])), \
            mock.patch("tools.mesh_menu.build_run_hex_mesh", lambda *a, **k: note("hex", a[1])), \
            mock.patch("meshing.mesh_sizing.hex_geometry", lengths), \
            mock.patch("meshing.mesh_state.current_fingerprint_for_run",
                       return_value={"step_path": Path("beam.step")}), \
            mock.patch("meshing.mesh_run_state.load_state",
                       return_value=HEX_STATE if mode == "hex" else TET_STATE), \
            mock.patch.object(policy, "installed_ram_bytes", return_value=16 * GIB), \
            mock.patch("core.logging_setup.setup_logging"):
        code = convergence.main(words)
    sys.stdout.flush()
    sys.exit(code)


def sha_tree(folder: Path, skip=()) -> dict:
    found = {}
    for path in sorted(Path(folder).rglob("*")):
        relative = path.relative_to(folder)
        if relative.parts[0] in skip or not path.is_file():
            continue
        found[relative.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return found


# --------------------------------------------------------------------------- #
# The equality check of two study bodies, key for key.
# --------------------------------------------------------------------------- #

def differences(mine, theirs, where: str = "") -> list:
    """Every place where two JSON values differ, one line each. A member of a list that carries
    an element size is named by it ("size 4"), so a line names the size and the field."""
    if type(mine) is not type(theirs):
        return [f"{where}: {mine!r} != {theirs!r}"]
    if isinstance(mine, dict):
        lines = [f"{where}: key {key!r} stands on one side only" for key in sorted(set(mine) ^ set(theirs))]
        for key in mine:
            if key in theirs:
                lines += differences(mine[key], theirs[key], f"{where}.{key}" if where else str(key))
        return lines
    if isinstance(mine, list):
        if len(mine) != len(theirs):
            return [f"{where}: {len(mine)} members != {len(theirs)} members"]
        lines = []
        for index, (a, b) in enumerate(zip(mine, theirs)):
            size = next((a[key] for key in ("element_size", "size") if isinstance(a, dict) and key in a), None)
            name = f"[{index}]" if size is None else f"[size {size:g}]"
            lines += differences(a, b, where + name)
        return lines
    return [] if mine == theirs else [f"{where}: {mine!r} != {theirs!r}"]


# The two clock times of a study's record: two studies made at two times never hold the same.
# They are the ONLY keys the equality check leaves out, named here, and each must be a text.
CLOCK_KEYS = ("manifest.created_at", "manifest.updated_at")


def unequal(mine, theirs) -> list:
    """differences() without the lines of CLOCK_KEYS."""
    for body in (mine, theirs):
        assert all(type(body["manifest"][key.split(".")[1]]) is str for key in CLOCK_KEYS)
    return [line for line in differences(mine, theirs) if line.split(":")[0] not in CLOCK_KEYS]


def with_folder(value, old: str, new: str):
    """The value with every text's `old` folder written as `new` (the twin project's folder)."""
    if isinstance(value, str):
        return value.replace(old, new)
    if isinstance(value, list):
        return [with_folder(item, old, new) for item in value]
    if isinstance(value, dict):
        return {key: with_folder(item, old, new) for key, item in value.items()}
    return value


@unittest.skipIf(sys.platform == "win32", "a background job needs a POSIX process group")
class _Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(dir=_scratch())
        self.addCleanup(self._tmp.cleanup)
        self.workspace = Path(self._tmp.name).resolve()
        self.projects = self.workspace / "projects"
        self.projects.mkdir()
        self.project = _make_project(self.projects)
        (self.project / "project_config.py").write_text("", encoding="utf-8")   # cli.py lists it as a project
        self.run_dir = run_layout.run_root(self.project, BASE_RUN)
        results = run_layout.results_dir(self.run_dir)
        results.mkdir(parents=True, exist_ok=True)
        (results / "kept_result.txt").write_text("a result of the base run itself\n", encoding="utf-8")
        self.lock = run_layout.lock_file(self.run_dir)
        self.door = self.workspace / "door"
        self.door.mkdir()
        (self.door / runner.CLI_SCRIPT_NAME).write_text(SHIM.format(pipeline=str(PIPELINE)), encoding="utf-8")
        self.groups = []
        self.addCleanup(self.end_all)

    def end_all(self):
        record = run_job.read_record(self.run_dir)
        if record is not None and record["pid"] not in self.groups:
            self.groups.append(record["pid"])
        for group in self.groups:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(group, signal.SIGKILL)
        deadline = time.monotonic() + 30
        for group in self.groups:
            while run_job.group_members(group) and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertEqual(run_job.group_members(group), [], "a stand-in process was left running")

    def tool(self, name: str, arguments: dict, mode: str = "") -> dict:
        """One tool call as the server makes it (tools.call), in this test's workspace."""
        environ = {"FEA_WORKSPACE": str(self.workspace), MODE_ENV: mode}
        with mock.patch.dict(os.environ, environ), \
                mock.patch.object(runner, "default_root", return_value=self.door):
            answer = tools.call(name, arguments)
        self.assertEqual(list(answer), ["ok", "exit_code", "status", "summary", "data", "paths", "stdout_tail", "next"])
        json.dumps(answer, allow_nan=False)
        return answer

    def start(self, sizes, mode: str, **more) -> dict:
        answer = self.tool(TOOL, {"project": PROJECT, "run": BASE_RUN, "sizes": sizes, **more}, mode)
        record = run_job.read_record(self.run_dir)
        if record is not None and record["pid"] not in self.groups:
            self.groups.append(record["pid"])
        return answer

    def started(self, sizes, mode: str, **more) -> str:
        """The job id of a start the tool answered `started` (never refused before launch)."""
        answer = self.start(sizes, mode, **more)
        self.assertEqual((answer["status"], answer["exit_code"], answer["data"].get("status")),
                         ("ok", 0, "started"), answer)
        self.assertEqual(answer["data"]["command"], "start-study")
        self.assertRegex(answer["data"]["job"], runner.JOB_ID)
        return answer["data"]["job"]

    def status(self, job=None) -> dict:
        arguments = {"project": PROJECT, "run": BASE_RUN}
        return self.tool("run_status", arguments if job is None else dict(arguments, job=job))

    def ended(self, job: str, seen=None) -> dict:
        """The first run_status answer that no longer says `running`; every answer before it is
        put into `seen`."""
        deadline = time.monotonic() + LIMIT
        while time.monotonic() < deadline:
            answer = self.status(job)
            if answer["data"].get("status") != "running":
                return answer
            if seen is not None:
                seen.append(answer)
            time.sleep(0.1)
        self.fail(f"the study job did not end within {LIMIT} s")

    def until(self, test, what: str):
        deadline = time.monotonic() + LIMIT
        while time.monotonic() < deadline:
            value = test()
            if value:
                return value
            time.sleep(0.1)
        self.fail(f"not within {LIMIT} s: {what}")

    def calls(self) -> list:
        log = self.project / "calls.log"
        return log.read_text(encoding="utf-8").split("\n")[:-1] if log.is_file() else []

    def counts(self) -> list:
        calls = self.calls()
        return [sum(line.startswith(word) for line in calls) for word in ("tet ", "hex ", "solve ")]

    def doors(self) -> list:
        log = self.workspace / "doors.log"
        return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.is_file() else []

    def base_sha(self) -> dict:
        return sha_tree(self.run_dir, skip=(run_layout.job_dir(self.run_dir).name,
                                            run_layout.studies_dir(self.run_dir).name))

    def children(self) -> list:
        studies = run_layout.studies_dir(self.run_dir)
        return sorted(p.name for p in studies.rglob("*mm")) if studies.is_dir() else []

    def terminal(self, words, state=TET_STATE, exit_codes=None):
        """`fea converge W2 <run> <words> --json` on a twin project of its own (the terminal door
        with the same stand-ins): (the body with the twin's folder written as this project's,
        the Door)."""
        with tempfile.TemporaryDirectory(dir=_scratch()) as twin:
            project = _make_project(Path(twin).resolve())
            door = Door(state=state, exit_codes=exit_codes)
            body = door.call(project, words)
            return with_folder(body, str(project), str(self.project)), door


class TetAndHexStudies(_Base):

    def test_tet_study_started_polled_ended_and_equal_to_the_terminal(self):
        before = self.base_sha()
        clock = time.monotonic()
        answer = self.start([5, 4], "hold")
        self.assertLess(time.monotonic() - clock, 30)                    # a job id at once: the tool does not wait
        self.assertEqual((answer["ok"], answer["status"], answer["exit_code"]), (True, "ok", 0), answer)
        data = answer["data"]
        self.assertEqual((data["command"], data["status"], data["project"], data["run"]),
                         ("start-study", "started", PROJECT, BASE_RUN))
        job = data["job"]
        record = run_job.read_record(self.run_dir)
        self.assertEqual((record["job"], record["kind"], record["sizes"]), (job, "study", "5,4"))
        self.assertEqual(self.doors(), [["start-study", PROJECT, BASE_RUN, "--sizes=5,4", "--json"]])
        # Before the release: running, never `lost`, never the words of a plain run.
        self.until(lambda: any(line.startswith("solve ") for line in self.calls()), "the first solve to wait")
        running = self.status(job)
        self.assertEqual((running["status"], running["exit_code"], running["data"]["status"],
                          running["data"]["result"]), ("ok", 4, "running", None), running)
        self.assertIn("convergence study", running["data"]["message"])
        self.assertIn("5,4", running["data"]["message"])
        # A second start while the first is held: answered by the start itself, nothing started.
        second = self.start([3, 2], "ok")
        self.assertEqual((second["status"], second["exit_code"], second["data"]["status"]),
                         ("error", 1, "locked"), second)
        self.assertIn(BASE_RUN, second["data"]["message"])
        self.assertIn("job (process", second["data"]["message"])
        self.assertEqual(run_job.read_record(self.run_dir)["job"], job)
        self.assertEqual(self.counts(), [1, 0, 1])
        # The end.
        (self.project / "release").write_text("go", encoding="utf-8")
        seen = []
        ended = self.ended(job, seen)
        self.assertTrue(all(one["data"]["status"] == "running" for one in seen))
        self.assertEqual((ended["ok"], ended["status"], ended["exit_code"], ended["data"]["status"],
                          ended["data"]["job"]), (True, "ok", 0, "ok", job), ended)
        result = ended["data"]["result"]
        self.assertEqual((result["command"], result["status"], result["exit_code"], result["sizes"],
                          result["failed"]), ("converge", "ok", 0, [5.0, 4.0], []))
        self.assertEqual([r["element_size"] for r in result["manifest"]["records"]], [5.0, 4.0])
        self.assertNotIn("divisions", result["manifest"]["records"][0])
        self.assertEqual(self.counts(), [2, 0, 2])
        self.assertFalse(os.path.lexists(self.lock), "the lock of the base run was left")
        self.assertEqual(self.base_sha(), before)
        # Equal to `fea converge W2 base --sizes 5,4 --json`, key for key (but the two clock times).
        terminal, _ = self.terminal(["--sizes", "5,4"])
        self.assertEqual(unequal(result, terminal), [])
        # MUST FAIL: one told value changed on one side; the check names the size and the field.
        changed = copy.deepcopy(terminal)
        row = next(r for r in changed["manifest"]["records"] if r["element_size"] == 4.0)
        row["max_displacement"] += 0.001
        lines = unequal(result, changed)
        self.assertEqual(len(lines), 1, lines)
        self.assertIn("size 4", lines[0])
        self.assertIn("max_displacement", lines[0])

    def test_hex_study_with_no_call_of_the_tet_build_door(self):
        job = self.started([10, 5], "hex")
        ended = self.ended(job)
        self.assertEqual((ended["status"], ended["exit_code"], ended["data"]["status"]), ("ok", 0, "ok"), ended)
        result = ended["data"]["result"]
        self.assertEqual([entry["size"] for entry in result["hex_plan"]], [10.0, 5.0])
        records = result["manifest"]["records"]
        self.assertTrue(all(r["mesher_type"] == "hex" and "divisions" in r for r in records))
        self.assertEqual(self.counts(), [0, 2, 2])                       # 0 calls of the tet build door
        self.assertFalse(os.path.lexists(self.lock))
        terminal, door = self.terminal(["--sizes", "10,5"], state=HEX_STATE)
        self.assertEqual(door.tet.call_count, 0)
        self.assertEqual(unequal(result, terminal), [])
        changed = copy.deepcopy(terminal)
        changed["manifest"]["records"][-1]["divisions"] = "changed"
        self.assertTrue(any("divisions" in line for line in unequal(result, changed)))

    def test_a_failed_size_is_never_polled_to_a_success(self):
        job = self.started([5, 4], "fail4")
        seen = []
        ended = self.ended(job, seen)
        self.assertTrue(all(one["data"]["status"] == "running" and one["exit_code"] == 4 for one in seen))
        self.assertEqual((ended["ok"], ended["status"], ended["exit_code"], ended["data"]["status"]),
                         (False, "error", 2, "size_failed"), ended)
        self.assertEqual([entry["element_size"] for entry in ended["data"]["result"]["failed"]], [4.0])
        again = self.status(job)                                         # and it stays so
        self.assertEqual((again["status"], again["exit_code"], again["data"]["status"]), ("error", 2, "size_failed"))
        self.assertFalse(os.path.lexists(self.lock))

    def test_force_reaches_the_study(self):
        job = self.started([5, 4], "ok", force=True)
        self.assertEqual(self.doors()[-1], ["start-study", PROJECT, BASE_RUN, "--sizes=5,4", "--force", "--json"])
        self.assertEqual(self.ended(job)["data"]["status"], "ok")
        job = self.started([3], "ok", force=False)                       # one size ADDS to the record
        self.assertEqual(self.doors()[-1], ["start-study", PROJECT, BASE_RUN, "--sizes=3", "--json"])
        ended = self.ended(job)
        self.assertEqual(ended["data"]["status"], "ok", ended)
        self.assertEqual(sorted(r["element_size"] for r in ended["data"]["result"]["manifest"]["records"]),
                         [3.0, 4.0, 5.0])


class RefusedByThePipeline(_Base):
    """What passes the type and is refused by the study: the tool answers `started`, and the first
    ended run_status answer holds the reason, equal to the terminal's, with nothing built."""

    def refusal(self, sizes, mode, words, state=TET_STATE, **more) -> dict:
        before = self.base_sha()
        at = len(self.doors())
        job = self.started(sizes, mode, **more)                          # not refused before launch
        self.assertEqual(self.doors()[at][0], "start-study")
        seen = []
        ended = self.ended(job, seen)
        self.assertTrue(all(one["data"]["status"] == "running" for one in seen))
        self.assertEqual((ended["ok"], ended["status"], ended["exit_code"], ended["data"]["status"]),
                         (False, "error", 1, "refused"), ended)            # never `error`, never `lost`
        result = ended["data"]["result"]
        self.assertEqual((result["command"], result["status"], result["exit_code"]), ("converge", "refused", 1))
        self.assertIn(result["message"], ended["data"]["message"])
        if words is not None:
            terminal, _ = self.terminal(words, state=state)
            self.assertEqual(terminal["status"], "refused")
            self.assertEqual(result["message"], terminal["message"])
        self.assertEqual((self.counts(), self.children(), self.base_sha()), ([0, 0, 0], [], before))
        self.assertFalse(run_layout.study_manifest_file(self.run_dir).exists())
        self.assertFalse(os.path.lexists(self.lock), "the lock of the base run was left")
        self.assertEqual(run_job.group_members(run_job.read_record(self.run_dir)["pid"]), [])
        return result

    def test_tet_refusals(self):
        for sizes, words, said in (
                ([5], ["--sizes", "5"], "at least two distinct mesh densities"),          # a FIRST study
                ([5, 0], ["--sizes", "5,0"], "must be positive"),
                ([5, -4], ["--sizes", "5,-4"], "must be positive"),
                ([-4, 5], ["--sizes=-4,5"], "must be positive"),                          # A1: begins with "-"
                ([-0.5, 5.25], ["--sizes=-0.5,5.25"], "must be positive")):
            with self.subTest(sizes=sizes):
                result = self.refusal(sizes, "ok", words)
                self.assertIn(said, result["message"])
        self.assertEqual([words[3] for words in self.doors() if words[0] == "start-study"],
                         ["--sizes=5", "--sizes=5,0", "--sizes=5,-4", "--sizes=-4,5", "--sizes=-0.5,5.25"])

    def test_hex_refusals(self):
        same = self.refusal([9.95, 9.9], "hex", ["--sizes", "9.95,9.9"], state=HEX_STATE)
        self.assertIn("ONE mesh", same["message"])
        big = self.refusal([5, 1], "hex", ["--sizes", "5,1"], state=HEX_STATE, force=False)
        self.assertIn("ceiling", big["message"])
        self.assertIn("--force", big["message"])

    def test_a_run_with_no_built_mesh_through_the_real_job_command(self):
        # No stand-in at all in the job: cli.py converge ... --json and the real tools.convergence.
        result = self.refusal([5, 4], "real", None)
        self.assertIn("has no mesh built yet", result["message"])
        self.assertEqual((result["project"], result["run"]), (PROJECT, BASE_RUN))

    def test_fail_closed_without_a_mode_word(self):
        job = self.started([5, 4], "")
        ended = self.ended(job)
        self.assertEqual((ended["status"], ended["exit_code"], ended["data"]["status"]), ("error", 1, "lost"), ended)
        self.assertEqual((self.counts(), self.children()), ([0, 0, 0], []))


class StopRun(_Base):

    def test_stop_run_on_a_held_study(self):
        before = self.base_sha()
        job = self.started([5, 4], "hold")
        self.until(lambda: any(line.startswith("solve ") for line in self.calls()), "the first solve to wait")
        group = run_job.read_record(self.run_dir)["pid"]
        stopped = self.tool("stop_run", {"project": PROJECT, "run": BASE_RUN, "job": job})
        self.assertEqual((stopped["ok"], stopped["status"], stopped["exit_code"], stopped["data"]["status"]),
                         (True, "ok", 0, "stopped"), stopped)
        self.assertIn("convergence study", stopped["data"]["message"])
        self.assertEqual(run_job.group_members(group), [])
        self.assertEqual(self.base_sha(), before)                         # the results of the BASE run, by sha256
        self.assertFalse(run_layout.solve_failed_file(run_layout.results_dir(self.run_dir)).exists())
        self.assertFalse(os.path.lexists(self.lock), "a lock stayed")
        self.assertFalse(run_layout.study_manifest_file(self.run_dir).exists())
        after = self.status(job)
        self.assertEqual((after["status"], after["exit_code"], after["data"]["status"]), ("error", 1, "stopped"), after)
        self.assertIn("convergence study", after["data"]["message"])
        again = self.tool("stop_run", {"project": PROJECT, "run": BASE_RUN, "job": job})
        self.assertEqual((again["status"], again["data"]["status"]), ("error", "not_running"))
        # It can be started again.
        (self.project / "release").write_text("go", encoding="utf-8")
        job = self.started([5, 4], "ok")
        self.assertEqual(self.ended(job)["data"]["status"], "ok")


class RefusedBeforeLaunch(_Base):
    """The type number_list and the tool's other arguments: refused by the tool, 0 processes."""

    def refused(self, arguments: dict, said: str) -> None:
        with mock.patch.object(runner, "_start_and_wait") as launch:
            answer = self.tool(TOOL, arguments, "ok")
        self.assertEqual((answer["ok"], answer["status"], answer["exit_code"], answer["data"]),
                         (False, "refused", None, {}), answer)
        self.assertIn(said, answer["summary"])
        self.assertEqual(launch.call_count, 0)

    def test_sizes_of_the_wrong_form(self):
        base = {"project": PROJECT, "run": BASE_RUN}
        for sizes in ("5,4", "5", "", [], [5, True], [False], [5, None], [5, "4"], [5, [4]], [[5, 4]],
                      [5, float("nan")], [float("inf"), 4], [5, float("-inf")], [5, 10 ** 400],
                      {"a": 5}, 5, 5.5, None, True):
            with self.subTest(sizes=repr(sizes)[:40]):
                self.refused(dict(base, sizes=sizes), "parameter 'sizes' must be a list of one or more finite numbers")
        # G6.5.6.a: sizes is optional; {project, run} alone reaches the command, which answers
        # usage_error (tests/test_mcp_study_words_g656a.py, E4).
        for force in ("true", 1, 0, None, "--force"):
            with self.subTest(force=force):
                self.refused(dict(base, sizes=[5, 4], force=force), "parameter 'force' must be true or false")
        for name in ("accept_resource_risk", "job", "verbose", "size"):
            with self.subTest(name=name):
                self.refused(dict(base, sizes=[5, 4], **{name: True}), f"unknown parameter {name!r}")
        self.refused({"project": PROJECT, "run": "nosuchrun", "sizes": [5, 4]}, "is not a run of")
        self.refused({"project": "nosuchproject", "run": BASE_RUN, "sizes": [5, 4]}, "is not a project of")
        self.refused({"project": PROJECT, "sizes": [5, 4]}, "required parameter 'run' is missing")
        # Nothing was started and nothing was written by any of them.
        self.assertEqual(self.doors(), [])
        self.assertIsNone(run_job.read_record(self.run_dir))
        self.assertEqual((self.calls(), self.children()), ([], []))
        self.assertFalse(os.path.lexists(self.lock))


class TextSchemaAndDescription(unittest.TestCase):

    LISTS = ([5, 4], [5], [5.0, 4.5], [-4, 5], [5, -4], [5, 0], [-0.0, 5], [0.1 + 0.2, 1 / 3], [1e-05, 2.5e+20],
             [10 ** 20, 7], [3, 2.5, 2, 1.75])

    def test_the_one_text_function_and_the_study_s_reader(self):
        self.assertEqual([runner.number_list_text(values) for values in self.LISTS[:6]],
                         ["5,4", "5", "5.0,4.5", "-4,5", "5,-4", "5,0"])
        entry = coverage.load()["start-study"]
        for values in self.LISTS:
            with self.subTest(values=values):
                text = runner._plain_text("sizes", entry["parameters"]["sizes"], values)
                self.assertEqual(text, runner.number_list_text(values))
                read = convergence._parse_sizes(text)                    # the pipeline's own reader of --sizes
                self.assertEqual(read, [float(value) for value in values])
                self.assertEqual([repr(value) for value in read], [repr(float(value)) for value in values])

    def test_the_words_of_the_door(self):
        entry = coverage.load()["start-study"]
        self.assertEqual(entry["argv"], ["start-study", {"value": "project"}, {"value": "run"},
                                         {"joined": "--sizes=", "value": "sizes"},
                                         {"flag": "force", "word": "--force"},
                                         {"joined": "--watch=", "value": "watch"},          # G6.5.6.a
                                         {"joined": "--allow=", "value": "change_limits"},
                                         {"flag": "auto", "word": "--auto"},
                                         {"joined": "--ratio=", "value": "ratio"},
                                         {"joined": "--max-steps=", "value": "max_steps"}, "--json"])
        self.assertEqual(entry["parameters"], {"project": {"type": "project", "required": True},
                                               "run": {"type": "run", "required": True},
                                               "sizes": {"type": "number_list", "required": False},
                                               "force": {"type": "flag", "required": False},
                                               "watch": {"type": "watch_list", "required": False},
                                               "change_limits": {"type": "allow_object", "required": False},
                                               "auto": {"type": "flag", "required": False},
                                               "ratio": {"type": "number", "required": False},
                                               "max_steps": {"type": "positive_int", "required": False}})
        self.assertEqual(entry["precheck"], "convergence_words")
        text = repr(entry["argv"]) + repr(sorted(entry["parameters"]))    # no override word is a tool word
        self.assertNotIn("accept", text)
        self.assertNotIn("risk", text)

    def test_the_table_the_schema_and_the_statuses(self):
        table = tools.tool_table()
        self.assertEqual(list(table)[-3], TOOL)     # [-2] before GM.20.2.c: two tools stand after it
        self.assertEqual((tools.TOOL_ORDER[-3], tools.WRITING_TOOLS[-3]), (TOOL, TOOL))
        self.assertEqual((table[TOOL]["command"], table[TOOL]["inputSchema"]), ("start-study", SCHEMA))
        self.assertIn("number_list", coverage.PARAMETER_TYPES)
        entry = coverage.load()["start-study"]
        self.assertEqual((entry["tool"], entry["entry"], entry["writes"], entry["timeout_s"]), (TOOL, "cli", True, 120))
        self.assertEqual({word: spec["exit_code"] for word, spec in entry["statuses"].items()},
                         dict(job_json.START_STUDY_EXIT_CODES))
        self.assertEqual({word: spec["envelope"] for word, spec in entry["statuses"].items()},
                         {word: "ok" if word == job_json.STARTED else "error" for word in job_json.START_STUDY_EXIT_CODES})
        self.assertEqual(entry["body"], {"command": "start-study", "status_key": "status", "exit_code_key": "exit_code"})

    def test_the_description_is_an_instruction_for_an_agent(self):
        text = tools.DESCRIPTIONS[TOOL]
        self.assertTrue(text.startswith("WRITES. "))
        self.assertNotIn("Read-only", text)
        self.assertNotIn("<study child>", text)
        for words in ("BACKGROUND JOB", "`fea start-study <project> <run> [--sizes=", "it must have a BUILT MESH, else "
                      "the study is 'refused'; the study does NOT check that the run was solved", "run_status", "stop_run", "does NOT wait", "data.job",
                      "data.result of that run_status answer is the whole answer of `fea converge --json`",
                      "manifest", "is the lasting record", "ONE background job per run and ONE per workspace",
                      "The FIRST study of a run needs at least two different sizes", "ADDS", "REPLACES",
                      "force true lets ONE thing through", "A REFUSAL OF THE STUDY ARRIVES IN run_status, NOT IN "
                      "THIS TOOL'S ANSWER", "data.result.message", "What it writes", "'refused' before any process",
                      "never to a convergence-study child", "Time limit of this call: 120 s, PROVISIONAL"):
            self.assertIn(words, text)
        # The sentences that were untrue once the tool exists (plan review C-7) are gone.
        for name, description in tools.DESCRIPTIONS.items():
            self.assertNotIn("no tool starts one yet", description, name)
        for name in ("start_run", "run_status"):
            self.assertIn("started with the tool start_convergence_study or at the terminal",
                          tools.DESCRIPTIONS[name])
        self.assertNotIn("GM.20.2.b3", coverage.default_file().read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
