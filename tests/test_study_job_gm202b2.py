"""
GM.20.2.b2: the convergence study as a background job. `fea start-study` starts it (cli.job_command,
core/run_job.py kind "study"), `fea run-status` reads it, `fea stop-run` ends it; the lock of the
BASE run for the whole study (tools.convergence.run_convergence_study, core/run_lock.py); the
menu's texts for a study job; delete-study refused under a live lock. And G-H.59.2.a: a size that
is not finite is refused before anything is built or written.

NO mesher and NO solver is started. The job's command is replaced by a small leading process whose
child is the REAL door `tools.convergence.main([... "--json"])` with stand-ins placed in that
process from here (the two mesh build doors, run.run, the base run's mesh state, the hex geometry
reader and the STEP lookup: those of tests/test_converge_json_gm202b.py), each call written to a
call log in the project folder. So the study's own code (the adoption of the job's lock, the lock
of the base run, the refusals, the body) is the shipped code.
ONE case (RealJobCommand) starts the REAL job command, `cli.py converge ... --json`, with no stand-in
at all, on a base run that has NO built mesh: the study refuses before anything is built, so no
mesher and no solver can start (fail closed: with no mesh record there is nothing to build from).
What no test here reaches: the real run.run and the real mesh doors inside a study job (the lock
of a CHILD taken by run.run after the base lock was adopted), and a real study that goes on to
build and solve as a job.
Round 2 (LockAfterEveryEnding): a job whose child ends BEFORE it adopted the job's lock leaves no
lock on the run. Each case starts the REAL leading process (cli.py as the job's command); its
child is the real one where that child is refused before anything is built (a size that is not
finite, a sizes word a parser rejects, an option `fea run` rejects), or is replaced by a child
that fails at once (real_leader below: an import error, a kill). And delete-study on a HELD base
run that has no study answers with the lock's line.

Scratch: the folder named by FEA_TEST_SCRATCH when it is set, else the system's temporary folder.

Run with:
    python -m unittest tests.test_study_job_gm202b2 -v
"""

import contextlib
import hashlib
import io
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

import cli
import view
from core import job_json, run_job, run_layout, run_lock
from core import resource_policy as policy
from core.logging_setup import PipelineError
from tests.test_converge_json_gm202b import Door
from tests.test_convergence_exit_code import BASE_RUN, _fake_run, _make_project
from tests.test_convergence_hex_g682a import BEAM, GIB, HEX_STATE, TET_STATE
from tools import convergence

PIPELINE = Path(__file__).resolve().parents[1]
PROJECT = "proj"
LIMIT = 60          # PROVISIONAL: seconds a test waits for a stand-in before it fails
ME = "import sys; from tests import test_study_job_gm202b2 as t; "


def _scratch() -> str | None:
    folder = os.environ.get("FEA_TEST_SCRATCH")
    if folder:
        os.makedirs(folder, exist_ok=True)
    return folder or None


# --------------------------------------------------------------------------- #
# The stand-ins, placed in the job's own process (no switch in shipped code).
# --------------------------------------------------------------------------- #

def standin_study(project_dir: str, run: str, sizes: str, mode: str, force: str = "") -> None:
    """The study process of the job: the real `--json` door of tools.convergence with stand-ins.
    mode: ok | hex | fail4 (size 4 ends with exit code 2) | hold (the first solve waits for the
    file `release`) | sleep (the first solve takes its child's lock as run.run does, then sleeps)
    | nobody (ends without a body)."""
    project = Path(project_dir)
    calls = project / "calls.log"
    if mode == "nobody":
        sys.exit(0)
    plain = _fake_run({4.0: 2} if mode == "fail4" else {})

    def note(word: str, name) -> None:
        with open(calls, "a", encoding="utf-8") as log:
            log.write(f"{word} {name}\n")

    def solve(project_dir, run_name, export_vtu=True, verbose=False, quiet=False):
        note("solve", run_name)
        if mode == "hold":
            while not (project / "release").exists():
                time.sleep(0.05)
        if mode == "sleep":
            run_lock.take(run_layout.run_root(Path(project_dir), run_name), run_lock.WHAT_RUN)
            (project / "asleep").write_text(str(os.getpid()), encoding="utf-8")
            time.sleep(600)
        return plain(project_dir, run_name, export_vtu, verbose, quiet)

    def lengths(step_path):
        note("lengths", step_path)
        return dict(BEAM)

    words = [str(project), run, "--sizes", sizes] + (["--force"] if force else []) + ["--json"]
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


def standin_leader(*words: str) -> None:
    """The job's leading process: starts the study process and relays its stdout (as cli.py's
    relay of `fea converge --json` does)."""
    done = subprocess.run([sys.executable, "-c", ME + "t.standin_study(*sys.argv[1:])", *words],
                          stdout=subprocess.PIPE)
    sys.stdout.buffer.write(done.stdout)
    sys.stdout.flush()
    sys.exit(done.returncode)


def real_leader(mode: str, *words: str) -> None:
    """The REAL leading process of a job: cli.py run as `__main__` with the job's words (its
    relay, its exit and its last act are the shipped code). mode: import_error (the child ends
    with an ImportError, no body) | killed (the child ends itself with SIGKILL): only the study
    child it starts is replaced, in this process, by one that ends before it touches the run.
    mode two_words: the study child is NOT replaced (the real tools.convergence runs); the one
    word of the job that begins with `--sizes=` is handed to cli.py as the two words `--sizes`,
    `<text>`, the job form of 92c8868, so that the study's own option parser rejects a text that
    begins with "-" (since GM.20.2.b3, A1, the shipped job hands ONE joined word)."""
    import runpy
    if mode == "two_words":
        joined = [word for word in words if word.startswith("--sizes=")]
        assert len(joined) == 1, words
        at = words.index(joined[0])
        words = (*words[:at], "--sizes", joined[0][len("--sizes="):], *words[at + 1:])
        sys.argv = [str(PIPELINE / "cli.py"), *words]
        runpy.run_path(sys.argv[0], run_name="__main__")
        return
    child = {"import_error": "raise ImportError('stand-in: the study module could not be imported')",
             "killed": "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"}[mode]
    real = subprocess.run

    def run(command, *args, **kwargs):
        if "tools.convergence" in command:
            command = [sys.executable, "-c", child]
        return real(command, *args, **kwargs)

    subprocess.run = run
    sys.argv = [str(PIPELINE / "cli.py"), *words]
    runpy.run_path(sys.argv[0], run_name="__main__")


def standin_command(mode: str, projects):
    """In the place of run_job.job_command: the words of the study give the stand-in its folder."""
    def command(words):
        if words[0] != "converge":                # no plain run job is ever started by these tests
            return [sys.executable, "-c", "import sys; sys.exit(9)"]
        assert words[3].startswith("--sizes=") and words[-1] == "--json", words     # ONE joined word (GM.20.2.b3, A1)
        return [sys.executable, "-c", ME + "t.standin_leader(*sys.argv[1:])",
                str(Path(projects) / words[1]), words[2], words[3][len("--sizes="):], mode,
                "force" if "--force" in words else ""]
    return command


def lock_sleeper(run_dir: str, ready: str) -> None:
    """Another live process that holds the lock of a run folder (a mesh build that goes on)."""
    run_lock.take(run_dir, run_lock.WHAT_MESH)
    Path(ready).write_text("ready", encoding="utf-8")
    time.sleep(600)


def sha_tree(folder: Path, skip=()) -> dict:
    found = {}
    for path in sorted(Path(folder).rglob("*")):
        relative = path.relative_to(folder)
        if relative.parts[0] in skip or not path.is_file():
            continue
        found[relative.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return found


@unittest.skipIf(sys.platform == "win32", "a background job needs a POSIX process group")
class _Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(dir=_scratch())
        self.addCleanup(self._tmp.cleanup)
        self.projects = Path(self._tmp.name).resolve()
        self.project = _make_project(self.projects)
        (self.project / "project_config.py").write_text("", encoding="utf-8")   # cli.py lists it as a project
        self.run_dir = run_layout.run_root(self.project, BASE_RUN)
        results = run_layout.results_dir(self.run_dir)
        results.mkdir(parents=True, exist_ok=True)
        (results / "kept_result.txt").write_text("a result of the base run itself\n", encoding="utf-8")
        self.lock = run_layout.lock_file(self.run_dir)
        self.groups, self.others = [], []
        self.addCleanup(self.end_all)

    def end_all(self):
        for process in self.others:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, signal.SIGKILL)
            with contextlib.suppress(Exception):
                process.wait(timeout=30)
        for group in self.groups:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(group, signal.SIGKILL)
        for process in list(run_job._STARTED):
            with contextlib.suppress(Exception):
                process.wait(timeout=30)
            run_job._STARTED.remove(process)
        deadline = time.monotonic() + 30
        for group in self.groups:
            while run_job.group_members(group) and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertEqual(run_job.group_members(group), [], "a stand-in process was left running")

    def until(self, test, what: str):
        deadline = time.monotonic() + LIMIT
        while time.monotonic() < deadline:
            value = test()
            if value:
                return value
            time.sleep(0.1)
        self.fail(f"not within {LIMIT} s: {what}")

    def fea(self, argv, mode="ok"):
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), \
                mock.patch.object(run_job, "job_command", standin_command(mode, self.projects)), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = cli.main(argv)
        return code, out.getvalue()

    def body(self, argv, mode="ok"):
        code, text = self.fea([*argv, "--json"], mode)
        body = json.loads(text)                                  # ONE JSON object, nothing else
        self.assertEqual(tuple(body), job_json.KEYS)
        self.assertEqual((body["exit_code"], body["command"]), (code, argv[0]))
        return body

    def start(self, sizes: str, mode: str, more=()):
        body = self.body(["start-study", PROJECT, BASE_RUN, "--sizes", sizes, *more], mode)
        record = run_job.read_record(self.run_dir)
        if record is not None:
            self.groups.append(record["pid"])
        return body, record

    def ended(self):
        return self.until(lambda: (lambda b: b if b["status"] != "running" else None)(
            self.body(["run-status", PROJECT, BASE_RUN])), "the study job to end")

    def calls(self) -> list:
        log = self.project / "calls.log"
        return log.read_text(encoding="utf-8").split("\n")[:-1] if log.is_file() else []

    def base_sha(self) -> dict:
        return sha_tree(self.run_dir, skip=(run_layout.job_dir(self.run_dir).name,
                                            run_layout.studies_dir(self.run_dir).name))

    def other(self, code: str, *words: str):
        """A process of its own (its own session), ended at the end of the test."""
        env = {key: value for key, value in os.environ.items() if key != run_lock.TOKEN_ENV}
        process = subprocess.Popen([sys.executable, "-c", ME + code, *words], cwd=str(PIPELINE), env=env,
                                   stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, start_new_session=True)
        self.others.append(process)
        return process

    def holder(self, folder: Path):
        ready = self.projects / f"ready_{len(self.others)}"
        process = self.other("t.lock_sleeper(*sys.argv[1:])", str(folder), str(ready))
        self.until(ready.exists, "the lock sleeper")
        return process

    def end(self, process) -> None:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=30)

    def children(self) -> list:
        studies = run_layout.studies_dir(self.run_dir)
        return sorted(p.name for p in studies.rglob("*mm")) if studies.is_dir() else []


class J1J2J5StartRunningEnd(_Base):

    def test_tet_study_started_polled_refusals_while_live_and_the_end(self):
        before = self.base_sha()
        start, record = self.start("5,4", "hold")
        self.assertEqual((start["command"], start["status"], start["exit_code"]), ("start-study", "started", 0))
        self.assertEqual(start["job"], record["job"])
        self.assertIn("convergence study", start["message"])
        self.assertEqual((record["kind"], record["sizes"]), ("study", "5,4"))
        self.until(lambda: any(line.startswith("solve ") for line in self.calls()), "the first solve to wait")
        running = self.body(["run-status", PROJECT, BASE_RUN])
        self.assertEqual((running["status"], running["exit_code"], running["result"]), ("running", 4, None))
        self.assertIn("convergence study", running["message"])
        self.assertIn("5,4", running["message"])
        self.assertTrue(any("5 mm" in line for line in running["log_tail"]), running["log_tail"])   # the JOB's log
        # The lock of the base run is the job's, adopted by the STUDY process (not by the leader).
        held = run_lock.record_of(self.run_dir)
        self.assertEqual((held["what"], held["token"]), (run_lock.WHAT_JOB, record["token"]))
        self.assertNotEqual(held["pid"], record["pid"])
        self.assertIn(held["pid"], run_job.group_members(record["pid"]))
        # J5 / R6 / LOCK: every other writer of the base run is refused while the job lives.
        second = self.body(["start-study", PROJECT, BASE_RUN, "--sizes", "3,2"], "ok")
        self.assertIn(second["status"], ("locked", "busy"))
        self.assertEqual(second["exit_code"], 1)
        self.assertIn(BASE_RUN, second["message"])
        plain = self.body(["start-run", PROJECT, BASE_RUN], "ok")
        self.assertIn(plain["status"], ("locked", "busy"))
        for what in (run_lock.WHAT_RUN, run_lock.WHAT_MESH):          # the lock call of `fea run`, `fea mesh`
            with self.assertRaises(run_lock.RunLocked) as refused:
                run_lock.take(self.run_dir, what)
            self.assertIn("is in use", str(refused.exception))
        door = Door()
        locked = door.call(self.project, ["--sizes", "5,4"])        # `fea converge --json` (J8)
        self.assertEqual((locked["status"], locked["exit_code"]), ("locked", 1))
        self.assertEqual(locked["message"], str(refused.exception))    # the lock's own line
        self.assertEqual((door.tet.call_count, door.hex.call_count, door.run.call_count), (0, 0, 0))
        self.assertEqual(run_job.read_record(self.run_dir)["job"], record["job"])
        self.assertEqual(len([line for line in self.calls() if line.startswith("solve ")]), 1)
        # The end.
        (self.project / "release").write_text("go", encoding="utf-8")
        ended = self.ended()
        self.assertEqual((ended["status"], ended["exit_code"], ended["job"]), ("ok", 0, record["job"]))
        result = ended["result"]
        self.assertEqual((result["command"], result["status"], result["sizes"], result["failed"]),
                         ("converge", "ok", [5.0, 4.0], []))
        self.assertEqual([r["element_size"] for r in result["manifest"]["records"]], [5.0, 4.0])
        self.assertNotIn("divisions", result["manifest"]["records"][0])
        self.assertNotIn("hex_plan", result)
        calls = self.calls()
        self.assertEqual([sum(line.startswith(word) for line in calls) for word in ("tet ", "hex ", "solve ")],
                         [2, 0, 2])
        self.assertFalse(os.path.lexists(self.lock), "the lock of the base run was left")
        self.assertEqual(self.base_sha(), before)
        # The same study at the terminal door on a twin project: the same sizes and values.
        with tempfile.TemporaryDirectory(dir=_scratch()) as twin:
            body = Door().call(_make_project(Path(twin).resolve()), ["--sizes", "5,4"])
        values = lambda found: [(r["element_size"], r["max_displacement"]) for r in found["manifest"]["records"]]
        self.assertEqual(values(result), values(body))
        self.assertEqual((result["displacement_verdict"], result["stress_verdict"]),
                         (body["displacement_verdict"], body["stress_verdict"]))

    def test_hex_study(self):
        start, record = self.start("10,5", "hex")
        self.assertEqual(start["status"], "started")
        ended = self.ended()
        self.assertEqual((ended["status"], ended["exit_code"]), ("ok", 0))
        result = ended["result"]
        self.assertEqual([entry["size"] for entry in result["hex_plan"]], [10.0, 5.0])
        records = result["manifest"]["records"]
        self.assertTrue(all(r["mesher_type"] == "hex" and "divisions" in r for r in records))
        calls = self.calls()
        self.assertEqual([sum(line.startswith(word) for line in calls) for word in ("tet ", "hex ", "solve ")],
                         [0, 2, 2])
        self.assertFalse(os.path.lexists(self.lock))


class J3EndedWords(_Base):

    def test_failed_size_is_size_failed_2(self):
        self.start("5,4", "fail4")
        ended = self.ended()
        self.assertEqual((ended["status"], ended["exit_code"]), ("size_failed", 2))
        self.assertEqual([entry["element_size"] for entry in ended["result"]["failed"]], [4.0])
        self.assertIn(ended["result"]["message"], ended["message"])
        self.assertFalse(os.path.lexists(self.lock))

    def test_refusal_is_refused_1_with_the_reason_of_the_terminal_door(self):
        before = self.base_sha()
        start, _ = self.start("5", "ok")                          # a first study needs two sizes
        self.assertEqual(start["status"], "started")
        ended = self.ended()
        self.assertEqual((ended["status"], ended["exit_code"]), ("refused", 1))
        with tempfile.TemporaryDirectory(dir=_scratch()) as twin:
            terminal = Door().call(_make_project(Path(twin).resolve()), ["--sizes", "5"])
        self.assertEqual(ended["result"]["message"], terminal["message"])
        self.assertIn(ended["result"]["message"], ended["message"])
        self.assertEqual((self.children(), self.calls(), self.base_sha()), ([], [], before))
        self.assertFalse(run_layout.study_manifest_file(self.run_dir).exists())
        self.assertFalse(os.path.lexists(self.lock))
        self.assertEqual(run_job.job_alive(run_job.read_record(self.run_dir), self.run_dir), "gone")

    def test_a_size_that_is_not_finite_is_refused_through_the_job(self):
        self.start("5,inf", "ok")
        ended = self.ended()
        self.assertEqual((ended["status"], ended["exit_code"]), ("refused", 1))
        self.assertEqual(ended["result"]["message"], convergence.NOT_FINITE_SIZE.format(size=float("inf")))
        self.assertEqual((self.children(), self.calls()), ([], []))
        self.assertFalse(os.path.lexists(self.lock), "the lock of the base run was left")

    def test_no_study_body_is_lost(self):
        self.start("5,4", "nobody")
        ended = self.ended()
        self.assertEqual((ended["status"], ended["exit_code"], ended["result"]), ("lost", 1, None))
        self.assertIn("convergence study", ended["message"])


class J4Stop(_Base):

    def test_stop_of_a_study_job(self):
        kept_child = run_layout.study_dir(self.run_dir) / "9mm"     # a size run another process works on
        kept_child.mkdir(parents=True)
        run_layout.config_file(kept_child).write_text('MATERIAL = "ss304"\n', encoding="utf-8")
        self.holder(kept_child)
        before = self.base_sha()
        start, record = self.start("5,4", "sleep")
        self.assertEqual(start["status"], "started")
        self.until((self.project / "asleep").exists, "the first solve of the study")
        child = run_layout.run_root(self.project, run_layout.child_ref(BASE_RUN, 5.0))
        self.assertTrue(run_layout.lock_file(child).exists())
        stopped = self.body(["stop-run", PROJECT, BASE_RUN])
        self.assertEqual((stopped["status"], stopped["exit_code"]), ("stopped", 0))
        self.assertIn("convergence study", stopped["message"])
        self.assertIn("5mm", stopped["message"])                    # the lock it removed
        self.assertIn("9mm", stopped["message"])                    # the live one it left, named
        self.assertNotIn("incomplete or of an earlier solve", stopped["message"])
        self.assertEqual(run_job.group_members(record["pid"]), [])
        self.assertFalse(run_layout.solve_failed_file(run_layout.results_dir(self.run_dir)).exists())
        self.assertEqual(self.base_sha(), before)
        self.assertFalse(os.path.lexists(self.lock))
        self.assertFalse(os.path.lexists(run_layout.lock_file(child)))
        self.assertTrue(run_layout.lock_file(kept_child).exists())
        self.assertFalse(run_layout.study_manifest_file(self.run_dir).exists())
        after = self.body(["run-status", PROJECT, BASE_RUN])
        self.assertEqual((after["status"], after["exit_code"]), ("stopped", 1))
        self.assertIn("convergence study", after["message"])
        self.assertNotIn("marker of a run not completed", after["message"])
        again = self.body(["stop-run", PROJECT, BASE_RUN])
        self.assertEqual(again["status"], "not_running")
        # It can be started again.
        (self.project / "asleep").unlink()
        start, _ = self.start("5,4", "ok")
        self.assertEqual(start["status"], "started")
        self.assertEqual(self.ended()["status"], "ok")


class J6Door(_Base):

    def test_the_door_of_start_study(self):
        for words, status, code in (
                ([PROJECT, BASE_RUN], "usage_error", 2),
                ([PROJECT, BASE_RUN, "--sizes"], "usage_error", 2),
                ([PROJECT, BASE_RUN, "--sizes", "5,4", "--job", "job-20261226-000000-abcdef"], "usage_error", 2),
                ([PROJECT, BASE_RUN, "--sizes", "5,4", "--accept-resource-risk", "x"], "usage_error", 2),
                ([PROJECT, "--sizes", "5,4"], "usage_error", 2),
                (["nosuchproject", BASE_RUN, "--sizes", "5,4"], "unknown_project", 1),
                ([PROJECT, "nosuchrun", "--sizes", "5,4"], "unknown_run", 1)):
            with self.subTest(words=words):
                body = self.body(["start-study", *words])
                self.assertEqual((body["status"], body["exit_code"]), (status, code))
        child = self.body(["start-study", PROJECT, f"{BASE_RUN}/5mm", "--sizes", "5,4"])
        self.assertIn(child["status"], ("study_child", "unknown_run"))
        self.assertEqual(child["exit_code"], 1)
        self.assertIsNone(run_job.read_record(self.run_dir))
        self.assertEqual(self.calls(), [])
        code, text = self.fea(["start-study", PROJECT, BASE_RUN])          # the human form
        self.assertEqual(code, 2)
        self.assertIn("fea start-study <project> <run> [--sizes", text)       # G6.5.2.g: --sizes is one of three

    def test_the_other_doors_do_not_take_the_words_of_start_study(self):
        for door in ("start-run", "run-status", "stop-run"):
            for word in (["--sizes", "5,4"], ["--force"]):
                with self.subTest(door=door, word=word):
                    body = self.body([door, PROJECT, BASE_RUN, *word])
                    self.assertEqual((body["status"], body["exit_code"]), ("usage_error", 2))

    def test_an_unknown_door_is_an_error_and_stops_nothing(self):
        start, record = self.start("5,4", "hold")
        self.assertEqual(start["status"], "started")
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects):
            with self.assertRaises(ValueError):
                cli.job_command("halt-run", [PROJECT, BASE_RUN])
        self.assertTrue(run_job.group_members(record["pid"]))
        self.assertIsNone(run_job.read_record(self.run_dir)["stopped_at"])
        self.assertEqual(self.body(["run-status", PROJECT, BASE_RUN])["status"], "running")

    def test_force_and_the_sizes_text_go_to_the_job_unchanged(self):
        seen = []

        def command(words):
            seen.append(list(words))
            return [sys.executable, "-c", "import sys; sys.exit(0)"]

        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), \
                mock.patch.object(run_job, "job_command", command), \
                contextlib.redirect_stdout(io.StringIO()):
            cli.main(["start-study", PROJECT, BASE_RUN, "--sizes= 5, 4 ", "--force", "--json"])
        self.groups.append(run_job.read_record(self.run_dir)["pid"])
        self.assertEqual(seen, [["converge", PROJECT, BASE_RUN, "--sizes= 5, 4 ", "--force", "--json"]])


class J7TerminalLock(_Base):

    def test_a_terminal_study_holds_the_base_run_and_releases_it(self):
        study = self.other("t.standin_study(*sys.argv[1:])", str(self.project), BASE_RUN, "5,4", "hold")
        self.until(lambda: (run_lock.record_of(self.run_dir) or {}).get("what") == run_lock.WHAT_STUDY,
                   "the study to hold its base run")
        with self.assertRaises(run_lock.RunLocked) as refused:
            run_lock.take(self.run_dir, run_lock.WHAT_RUN)
        self.assertIn("study (process", str(refused.exception))
        door = Door()
        second = door.call(self.project, ["--sizes", "3,2"])
        self.assertEqual((second["status"], second["exit_code"]), ("locked", 1))
        self.assertIn("study (process", second["message"])
        self.assertEqual((door.tet.call_count, door.run.call_count), (0, 0))
        with self.assertRaises(convergence.StudyLocked):                   # the menu and the human door
            convergence.run_convergence_study(self.project, BASE_RUN, [3.0, 2.0])
        job = self.body(["start-run", PROJECT, BASE_RUN])
        self.assertEqual((job["status"], job["exit_code"]), ("locked", 1))
        self.assertIn("study (process", job["message"])
        report = view.json_body([str(self.project), BASE_RUN, "--report", "--no-open"])
        self.assertEqual(report["status"], "locked")
        (self.project / "release").write_text("go", encoding="utf-8")
        out, _ = study.communicate(timeout=LIMIT)
        self.assertEqual((study.returncode, json.loads(out)["status"]), (0, "ok"))
        self.assertFalse(os.path.lexists(self.lock))

    def test_the_lock_is_gone_after_every_end_in_one_process(self):
        for words, state, kwargs, status in (
                (["--sizes", "5,4"], TET_STATE, {}, "ok"),
                (["--sizes", "3,2"], TET_STATE, {"exit_codes": {2.0: 2}}, "size_failed"),
                (["--sizes", "7,7"], TET_STATE, {}, None),
                (["--sizes", "8,6"], TET_STATE, {"tet_effect": PipelineError("stand-in fault")}, "error")):
            with self.subTest(words=words):
                body = Door(state=state, **kwargs).call(self.project, words)
                if status is not None:
                    self.assertEqual(body["status"], status)
                self.assertFalse(os.path.lexists(self.lock))

    def test_a_locked_child_is_not_removed(self):
        Door().call(self.project, ["--sizes", "5,4"])
        child = run_layout.run_root(self.project, run_layout.child_ref(BASE_RUN, 4.0))
        self.holder(child)
        before = sha_tree(child, skip=(run_layout.job_dir(child).name,))
        door = Door()
        body = door.call(self.project, ["--sizes", "4"])
        self.assertEqual((body["status"], body["exit_code"]), ("error", 1))
        self.assertIn("is in use", body["message"])
        self.assertEqual(sha_tree(child, skip=(run_layout.job_dir(child).name,)), before)
        self.assertEqual(door.run.call_count, 0)
        self.assertFalse(os.path.lexists(self.lock))


class J9DeleteStudy(_Base):

    def delete(self, *more):
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), contextlib.redirect_stdout(out):
            code = cli.main(["delete-study", PROJECT, BASE_RUN, *more])
        return code, out.getvalue()

    def test_delete_study_under_a_live_lock(self):
        Door().call(self.project, ["--sizes", "5,4"])
        studies = run_layout.studies_dir(self.run_dir)
        child = run_layout.run_root(self.project, run_layout.child_ref(BASE_RUN, 4.0))
        for folder, what in ((child, "a child's lock"), (self.run_dir, "the base run's lock")):
            with self.subTest(what=what):
                process = self.holder(folder)
                before = sha_tree(studies)
                for more in (("--yes",), ()):
                    code, text = self.delete(*more)
                    self.assertEqual(code, 1)
                    self.assertIn("REFUSED", text)
                    self.assertIn("is in use", text)
                    self.assertIn(str(run_layout.lock_file(folder)), text)
                with self.assertRaises(run_lock.RunLocked):                 # the menu's delete
                    convergence.delete_convergence_study(self.project, BASE_RUN)
                self.assertEqual(sha_tree(studies), before)
                self.end(process)
        code, text = self.delete("--yes")                                    # the holders are gone
        self.assertEqual(code, 0, text)
        self.assertFalse(run_layout.study_dir(self.run_dir).exists())

    def test_a_held_base_run_with_no_study_answers_with_the_lock(self):
        # Round 2 (row D1): the lock is read BEFORE the refusal for a missing manifest.
        process = self.holder(self.run_dir)
        before = sha_tree(self.run_dir)
        for more in (("--yes",), ()):
            code, text = self.delete(*more)
            self.assertEqual(code, 1)
            self.assertIn("REFUSED", text)
            self.assertIn("is in use", text)
            self.assertIn(str(self.lock), text)
            self.assertNotIn("No convergence study exists", text)
        with self.assertRaises(run_lock.RunLocked) as refused:                # the menu's delete
            convergence.delete_convergence_study(self.project, BASE_RUN)
        self.assertIn("is in use", str(refused.exception))
        self.assertEqual(sha_tree(self.run_dir), before)
        self.end(process)
        code, text = self.delete("--yes")                    # the holder is gone: the line as before
        self.assertEqual(code, 1)
        self.assertIn("No convergence study exists", text)
        with self.assertRaises(PipelineError) as none:
            convergence.delete_convergence_study(self.project, BASE_RUN)
        self.assertIn("No convergence study exists", str(none.exception))


class J10MenuTexts(_Base):

    @staticmethod
    def job(status, result=None, **more):
        return job_json.build_body("run-status", status, "the command's own line", project=PROJECT,
                                   run=BASE_RUN, job="job-20261226-000000-abcdef",
                                   started_at="2026-12-26 00:00:00", result=result, **more)

    def test_the_lines_of_a_study_job(self):
        failed = {"status": "size_failed", "message": "One size failed.",
                  "failed": [{"element_size": 4.0, "run_name": "x", "exit_code": 2}]}
        rows = {"stopped": self.job("stopped"), "lost": self.job("lost"),
                "ok": self.job("ok", {"status": "ok", "message": ""}),
                "size_failed": self.job("size_failed", failed),
                "refused": self.job("refused", {"status": "refused", "message": "No mesh."}),
                "error": self.job("error", {"status": "error", "message": "A fault."}),
                "resource_stop": self.job("resource_stop", {"status": "resource_stop", "message": "Stop."})}
        for word, job in rows.items():
            with self.subTest(word=word):
                lines = cli.job_ended_lines(job, "5,4")
                text = " ".join(lines)
                self.assertIn("study (sizes 5,4)", text)
                self.assertNotIn("no usable results", text)
                self.assertNotIn("Background run", text)
                mark = cli.job_project_mark(job, "5,4")
                self.assertTrue(mark is None or "study" in mark, mark)
        self.assertIn("4 mm", cli.job_ended_lines(rows["size_failed"], "5,4")[0])
        self.assertIn("did not finish", cli.job_ended_lines(rows["lost"], "5,4")[0])
        self.assertNotIn("did not finish", " ".join(cli.job_ended_lines(rows["stopped"], "5,4")
                                                    + cli.job_ended_lines(rows["ok"], "5,4")))
        self.assertIsNone(cli.job_project_mark(rows["ok"], "5,4"))
        running = self.job("running", seconds=5, log_tail=[])
        self.assertTrue(cli.job_project_mark(running, "5,4").startswith("convergence study running"))
        # A plain run: every text as before.
        self.assertEqual(cli.job_project_mark(self.job("stopped")), "background run stopped")
        self.assertEqual(cli.job_ended_lines(self.job("stopped")),
                         ["Background run was stopped. The run has no usable results (the files on disk are "
                          "incomplete or of an earlier solve); solve it again when needed."])
        self.assertEqual(cli.job_ended_lines(self.job("ok", {"status": "ok"})),
                         ["Background run finished: every check passed."])

    def test_the_screens_of_a_live_study_job(self):
        start, record = self.start("5,4", "hold")
        self.assertEqual(start["status"], "started")
        self.until(lambda: any(line.startswith("solve ") for line in self.calls()), "the first solve to wait")
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), \
                mock.patch.object(cli.prompts, "ask_yes_no", return_value=False) as ask, \
                mock.patch.object(cli, "choose", side_effect=["stop", None]) as choose, \
                contextlib.redirect_stdout(out):
            self.assertEqual(cli.job_study(PROJECT, BASE_RUN), "5,4")
            cli.follow_background_run(PROJECT, BASE_RUN)
        text = out.getvalue()
        question = ask.call_args[0][0]
        self.assertIn("background convergence study, sizes 5,4", text)
        self.assertIn(str(run_layout.job_log_file(self.run_dir)), text)
        self.assertIn(("stop", "Stop the background study"), choose.call_args[0][1])
        self.assertIn("convergence study of base (sizes 5,4)", question)
        for said in (text, question):
            self.assertNotIn("no usable results", said)
            self.assertNotIn("background run", said)
        self.assertEqual(self.body(["run-status", PROJECT, BASE_RUN])["status"], "running")   # not stopped
        (self.project / "release").write_text("go", encoding="utf-8")
        self.assertEqual(self.ended()["status"], "ok")
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects):
            lines = cli.job_ended_lines(cli.job_state(PROJECT, BASE_RUN), cli.job_study(PROJECT, BASE_RUN))
        self.assertIn("Background study (sizes 5,4) finished", lines[0])


class NotFiniteSize(_Base):
    """G-H.59.2.a: inf, -inf and nan, in the forms float() takes, on a tet and on a hex base."""

    TEXTS = ("5,inf", "5,-inf", "nan,5", "5,Infinity", "1e999,4", "5,+INF", "5,NaN")

    def test_refused_before_anything_is_built_or_written(self):
        before = sha_tree(self.run_dir)
        for state, name in ((TET_STATE, "tet"), (HEX_STATE, "hex")):
            for text in self.TEXTS:
                with self.subTest(base=name, sizes=text):
                    door = Door(state=state)
                    body = door.call(self.project, ["--sizes", text])
                    self.assertEqual((body["status"], body["exit_code"], door.code), ("refused", 1, 1))
                    self.assertIn("a finite positive number", body["message"])
                    self.assertTrue(any(word in body["message"] for word in ("inf mm", "nan mm")), body["message"])
                    self.assertNotIn("\n", body["message"])
                    self.assertEqual((door.tet.call_count, door.hex.call_count, door.run.call_count), (0, 0, 0))
                    self.assertEqual(sha_tree(self.run_dir), before)
                    self.assertEqual(self.children(), [])
                    self.assertFalse(run_layout.study_manifest_file(self.run_dir).exists())

    def test_the_human_door_one_line_exit_1(self):
        done = subprocess.run([sys.executable, "-m", "tools.convergence", str(self.project), BASE_RUN,
                               "--sizes", "5,inf"], cwd=str(PIPELINE), capture_output=True, text=True,
                              stdin=subprocess.DEVNULL, timeout=LIMIT)
        line = convergence.NOT_FINITE_SIZE.format(size=float("inf"))
        self.assertEqual((done.returncode, done.stdout), (1, ""))
        self.assertEqual([text for text in done.stderr.splitlines() if "size" in text], [line])
        self.assertEqual(self.children(), [])

    def test_a_size_that_is_not_positive_keeps_its_line(self):
        body = Door().call(self.project, ["--sizes", "5,0"])
        self.assertEqual((body["status"], body["message"]),
                         ("refused", convergence.NOT_POSITIVE_SIZE.format(size=0.0)))


@unittest.skipIf(sys.platform == "win32", "a background job needs a POSIX process group")
class RealJobCommand(unittest.TestCase):
    """The REAL job command (cli.py converge ... --json: the real leading process, its relay and
    the real tools.convergence child, which inherits the job's token), no stand-in. The base run
    has no built mesh, so the study is refused after it took the lock and before anything is built."""

    def test_the_job_of_start_study_is_fea_converge_json_and_its_refusal_arrives(self):
        tmp = tempfile.TemporaryDirectory(dir=_scratch())
        self.addCleanup(tmp.cleanup)
        workspace = Path(tmp.name).resolve()
        projects = workspace / "projects"
        projects.mkdir()
        project = _make_project(projects)
        (project / "project_config.py").write_text("", encoding="utf-8")
        run_dir = run_layout.run_root(project, BASE_RUN)
        before = sha_tree(run_dir)

        def fea(*words):
            out = io.StringIO()
            with mock.patch.dict(os.environ, {"FEA_WORKSPACE": str(workspace)}), \
                    mock.patch.object(cli, "PROJECTS_DIR", projects), contextlib.redirect_stdout(out):
                cli.main([*words, "--json"])
            return json.loads(out.getvalue())

        start = fea("start-study", PROJECT, BASE_RUN, "--sizes", "5,4")
        self.assertEqual((start["status"], start["exit_code"]), ("started", 0))
        group = run_job.read_record(run_dir)["pid"]

        def end_job():
            record = run_job.read_record(run_dir)
            if record is not None and run_job.job_alive(record, run_dir) == "alive":     # proven the job's
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(group, signal.SIGKILL)        # nothing is left when the case held
            for process in [p for p in run_job._STARTED if p.pid == group]:
                with contextlib.suppress(Exception):
                    process.wait(timeout=30)
                run_job._STARTED.remove(process)

        self.addCleanup(end_job)
        deadline = time.monotonic() + LIMIT
        ended = fea("run-status", PROJECT, BASE_RUN)
        while ended["status"] == "running" and time.monotonic() < deadline:
            time.sleep(0.2)
            ended = fea("run-status", PROJECT, BASE_RUN)
        self.assertEqual((ended["status"], ended["exit_code"]), ("refused", 1), ended)
        result = ended["result"]
        self.assertEqual((result["command"], result["status"], result["project"], result["run"]),
                         ("converge", "refused", PROJECT, BASE_RUN))
        self.assertIn("has no mesh built yet", result["message"])
        self.assertIn(result["message"], ended["message"])
        self.assertFalse(os.path.lexists(run_layout.lock_file(run_dir)), "the lock of the base run was left")
        self.assertFalse(run_layout.studies_dir(run_dir).exists())
        self.assertEqual(sha_tree(run_dir, skip=(run_layout.job_dir(run_dir).name,)), before)
        self.assertEqual(run_job.group_members(group), [])


@unittest.skipIf(sys.platform == "win32", "a background job needs a POSIX process group")
class LockAfterEveryEnding(unittest.TestCase):
    """Round 2 (R2-1): a job whose child ends BEFORE it adopted the job's lock. After each such
    ending no lock file stands on the run, and the next start is taken with no notice of a
    replaced lock. The leading process is the REAL one in every case; no mesher, no solver."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=_scratch())
        self.addCleanup(tmp.cleanup)
        self.workspace = Path(tmp.name).resolve()
        self.projects = self.workspace / "projects"
        self.projects.mkdir()
        self.project = _make_project(self.projects)
        (self.project / "project_config.py").write_text("", encoding="utf-8")
        self.run_dir = run_layout.run_root(self.project, BASE_RUN)
        self.lock = run_layout.lock_file(self.run_dir)
        self.addCleanup(self.end_job)

    def end_job(self):
        record = run_job.read_record(self.run_dir)
        if record is not None and run_job.job_alive(record, self.run_dir) == "alive":   # proven the job's
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(record["pid"], signal.SIGKILL)       # nothing is left when the case held
        for process in list(run_job._STARTED):
            with contextlib.suppress(Exception):
                process.wait(timeout=30)
            run_job._STARTED.remove(process)

    def fea(self, words, leader=None):
        """(the body, what the command wrote on stderr). leader: a mode of real_leader, or None
        for the job command as shipped."""
        command = run_job.job_command if leader is None else (
            lambda job_words: [sys.executable, "-c", ME + "t.real_leader(*sys.argv[1:])", leader, *job_words])
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, {"FEA_WORKSPACE": str(self.workspace)}), \
                mock.patch.object(cli, "PROJECTS_DIR", self.projects), \
                mock.patch.object(run_job, "job_command", command), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            cli.main([*words, "--json"])
        return json.loads(out.getvalue()), err.getvalue()

    def ending(self, words, status, leader=None):
        before = sha_tree(self.run_dir)
        for attempt in ("the first start", "the start after it"):
            with self.subTest(words=words, leader=leader, attempt=attempt):
                start, said = self.fea(words, leader)
                self.assertEqual((start["status"], start["exit_code"]), ("started", 0), start)
                self.assertNotIn("was replaced", said)          # no lock was left by the job before
                group = run_job.read_record(self.run_dir)["pid"]
                deadline = time.monotonic() + LIMIT
                ended, _ = self.fea(["run-status", PROJECT, BASE_RUN])
                while ended["status"] == "running" and time.monotonic() < deadline:
                    time.sleep(0.2)
                    ended, _ = self.fea(["run-status", PROJECT, BASE_RUN])
                self.assertEqual((ended["status"], ended["exit_code"]), (status, 1), ended)
                self.assertEqual(run_job.group_members(group), [])
                self.assertFalse(os.path.lexists(self.lock), "the lock of the run was left")
                self.assertFalse(run_layout.studies_dir(self.run_dir).exists())
                self.assertEqual(sha_tree(self.run_dir, skip=(run_layout.job_dir(self.run_dir).name,)), before)

    def test_a_size_that_is_not_finite(self):                  # refused by the study, real child
        self.ending(["start-study", PROJECT, BASE_RUN, "--sizes", "5,inf"], "refused")

    def test_a_sizes_word_that_is_no_list_of_numbers(self):    # the study's reading of --sizes, real child
        self.ending(["start-study", PROJECT, BASE_RUN, "--sizes", "abc"], "refused")

    def test_a_sizes_word_the_parser_of_the_study_rejects(self):
        # usage_error of the real child; since GM.20.2.b3 (A1) no sizes text reaches the study's parser
        # through the door, so the real leader gets the job's words in the two-word form of 92c8868
        self.ending(["start-study", PROJECT, BASE_RUN, "--sizes=-inf,5"], "error", leader="two_words")

    def test_a_sizes_text_that_begins_with_a_minus_sign(self):     # the shipped job command (GM.20.2.b3, A1)
        self.ending(["start-study", PROJECT, BASE_RUN, "--sizes=-inf,5"], "refused")

    def test_an_import_error_of_the_study_module(self):
        self.ending(["start-study", PROJECT, BASE_RUN, "--sizes", "5,4"], "error", leader="import_error")

    def test_the_child_killed_before_it_adopts(self):
        self.ending(["start-study", PROJECT, BASE_RUN, "--sizes", "5,4"], "error", leader="killed")

    def test_a_run_job_with_an_option_fea_run_rejects(self):   # usage_error of the real run.py
        self.ending(["start-run", PROJECT, BASE_RUN, "--accept-resource-risk", "bogus"], "error")


if __name__ == "__main__":
    unittest.main()
