"""
G6.5.2.g: `fea start-study <project> <run>` takes the words of `fea converge` (--watch, --allow,
--auto, --ratio, --max-steps beside --sizes and --force) and hands them to the study job
(cli.job_command, core/run_job.py: start, study_description, study_restart).

NO mesher and NO solver is started. Two kinds of job command:

THE STAND-IN JOB (E5): run_job.job_command is replaced by `leader` below, which runs the REAL
leading process (cli.py as __main__ with ALL the job's words: its resolve, its relay of `fea
converge --json` and its last act release_job_lock are the shipped code). Only the study child
that cli.py starts (`python -m tools.convergence <project> <run> <words> --json`) is replaced by
`standin_study`, which gets the child's own arguments and runs the real door
tools.convergence.main in its own process under the stand-ins of tests/test_study_job_gm202b2.py
(run.run, the two mesh build doors, the hex geometry reader, the STEP lookup, the base run's mesh
state, the installed RAM, setup_logging). The tet stand-ins are those of
tests/test_converge_watch_g652a.py (Standins: three sizes 10, 5, 2.5, parsed results and node
sets), the hex ones those of tests/test_converge_auto_g652f.py (Auto on HEX_A). Every call is
written to the call log `calls.log` of the project folder (a FILE: the study runs in another
process). FAIL CLOSED: a stand-in raises for a call it does not plan, Gmsh cannot be imported in
the study process, and the study process may start no process but `ps` (the lock's identity).
A gate file holds a chosen solve: the stand-in writes `held` and waits for `release`.

THE REAL JOB (Amendment A1): run_job.job_command as shipped, with no stand-in, on a base run that
has NO built mesh: each word is refused by the study's own line before anything is built, and a
word the door dropped would end at "has no mesh built yet" instead (fail closed).

The TWIN of each case is `fea converge --json` with the same joined words, run in this process
on a twin project with the same stand-ins; its body is compared with the job's data.result after
N1 (n1 below: time stamps and the workspace roots masked, nothing else).

Scratch: the folder named by FEA_TEST_SCRATCH when it is set, else the system's temporary folder.

Run with:
    python -m unittest tests.test_study_job_words_g652g -v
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
from core import job_json, run_job, run_layout, run_lock, study_json
from core import resource_policy as policy
from tests import test_converge_auto_g652f as g652f
from tests import test_converge_watch_g652a as g652a
from tests.test_convergence_exit_code import BASE_RUN, _make_project
from tools import convergence

PIPELINE = Path(__file__).resolve().parents[1]
PROJECT = "proj"
LIMIT = 90          # PROVISIONAL: seconds a test waits for a job before it fails
HOLD_LIMIT = 300    # PROVISIONAL: seconds a held stand-in solve waits for `release` before it raises
ME = "import sys; from tests import test_study_job_words_g652g as t; "
GIB = 1024 ** 3

TET_WORDS = ["--sizes", "10,5,2.5", "--watch", "disp:LOAD,uy:LOAD@4", "--watch", "mises:SYM",
             "--allow", "disp=1"]
TET_JOINED = ["--sizes=10,5,2.5", "--watch=disp:LOAD,uy:LOAD@4", "--watch=mises:SYM", "--allow=disp=1"]
TET_ITEMS = ("disp:LOAD", "uy:LOAD@4", "mises:SYM")
HEX_WORDS = ["--auto", "--ratio", "1.3", "--max-steps", "2"]
HEX_JOINED = ["--auto", "--ratio=1.3", "--max-steps=2"]
REFINE = "refining until settled (ratio 1.3, at most 2 steps)"
NO_SIZES = "(sizes )"


def _scratch() -> str | None:
    folder = os.environ.get("FEA_TEST_SCRATCH")
    if folder:
        os.makedirs(folder, exist_ok=True)
    return folder or None


# --------------------------------------------------------------------------- #
# The stand-in job (E5): the real leader, a stand-in study child in its own process.
# --------------------------------------------------------------------------- #

def _fail_closed() -> None:
    """In the study process: no Gmsh in this process, and no child process but `ps`."""
    sys.modules["gmsh"] = None
    real = subprocess.Popen

    class Guarded(real):
        def __init__(self, args, *more, **kwargs):
            program = args[0] if isinstance(args, (list, tuple)) else str(args).split()[0]
            if os.path.basename(str(program)) != "ps":
                raise AssertionError(f"stand-in study: no process may be started here: {args!r}")
            super().__init__(args, *more, **kwargs)

    subprocess.Popen = Guarded


def standin_study(mode: str, *argv: str) -> None:
    """The study process of the job: tools.convergence.main(argv) (argv = what cli.py gives its
    child: the project folder, the run, the job's words, --json) under stand-ins. mode
    "<tet|hex>:<n>": the base kind and the solve that is held (0: none)."""
    kind, hold = mode.split(":")
    hold = int(hold)
    project = Path(argv[0])
    log = project / "calls.log"
    solves = [0]

    def note(*words) -> None:
        with open(log, "a", encoding="utf-8") as handle:
            handle.write(" ".join(str(word) for word in words) + "\n")

    def gate() -> None:
        solves[0] += 1
        if solves[0] != hold:
            return
        (project / "held").write_text(str(hold), encoding="utf-8")
        deadline = time.monotonic() + HOLD_LIMIT
        while not (project / "release").exists():
            if time.monotonic() > deadline:
                raise AssertionError("stand-in study: the held solve was never released")
            time.sleep(0.05)

    if kind == "tet":
        doors = g652a.Standins((10.0, 5.0, 2.5))
        state = g652a.TET_STATE

        def solve(project_dir, run_name, export_vtu=True, verbose=False, quiet=False):
            note("solve", run_name)
            gate()
            return doors.solve(project_dir, run_name, export_vtu, verbose, quiet)

        def tet(project_dir, run_name, *more, **kwargs):
            note("tet", run_name)
            return doors.tet(project_dir, run_name, *more, **kwargs)

        def hexa(project_dir, run_name, *more):
            note("hex", run_name)
            return doors.hex(project_dir, run_name, *more)

        def geometry(step_path):
            note("geometry")
            return doors.geometry(step_path)

        def step(project_dir, run_name):
            note("step")
            return doors.step(project_dir, run_name)
    else:
        auto = g652f.Auto(base=g652f.HEX_A)
        state = g652f.HEX_A

        def solve(project_dir, run_name, export_vtu=True, verbose=False, quiet=False):
            note("solve", run_name)
            gate()
            return auto.solve(project_dir, run_name, export_vtu, verbose, quiet)

        def tet(project_dir, run_name, *more, **kwargs):
            note("tet", run_name)
            raise AssertionError(f"stand-in study: no tet build of {run_name} is planned on a hex base")

        def hexa(project_dir, run_name, along, across_a, across_b, tag_a, tag_b):
            note("hex", run_name, f"{along}x{across_a}x{across_b}")
            if (tag_a, tag_b) != (1, 2):
                raise AssertionError(f"stand-in study: no hex build of {run_name} with tags {tag_a}, {tag_b}")
            return auto.hex(project_dir, run_name, along, across_a, across_b, tag_a, tag_b)

        def geometry(step_path):
            note("geometry")
            return dict(g652f.BEAM)

        def step(project_dir, run_name):
            note("step")
            return {"step_path": Path("beam.step")}

    _fail_closed()
    with mock.patch("run.run", solve), \
            mock.patch("tools.mesh_menu.build_run_mesh", tet), \
            mock.patch("tools.mesh_menu.build_run_hex_mesh", hexa), \
            mock.patch("meshing.mesh_sizing.hex_geometry", geometry), \
            mock.patch("meshing.mesh_state.current_fingerprint_for_run", step), \
            mock.patch("meshing.mesh_run_state.load_state", return_value=dict(state)), \
            mock.patch.object(policy, "installed_ram_bytes", return_value=16 * GIB), \
            mock.patch("core.logging_setup.setup_logging"):
        code = convergence.main(list(argv))
    sys.stdout.flush()
    sys.exit(code)


def leader(mode: str, *words: str) -> None:
    """The REAL leading process of the job: cli.py run as __main__ with ALL the job's words. Only
    the tools.convergence child it starts is replaced, in this process, by standin_study with the
    child's own arguments."""
    import runpy
    real = subprocess.run

    def run(command, *args, **kwargs):
        if isinstance(command, list) and command[1:3] == ["-m", "tools.convergence"]:
            command = [sys.executable, "-c", ME + "t.standin_study(*sys.argv[1:])", mode, *command[3:]]
        return real(command, *args, **kwargs)

    subprocess.run = run
    sys.argv = [str(PIPELINE / "cli.py"), *words]
    runpy.run_path(sys.argv[0], run_name="__main__")


def standin_command(mode: str):
    """In the place of run_job.job_command: the job's words go to `leader` whole."""
    def command(words):
        assert words[0] == "converge" and words[-1] == "--json", words
        return [sys.executable, "-c", ME + "t.leader(*sys.argv[1:])", mode, *words]
    return command


def sha_tree(folder: Path, skip=()) -> dict:
    found = {}
    for path in sorted(Path(folder).rglob("*")):
        relative = path.relative_to(folder)
        if relative.parts[0] in skip or not path.is_file():
            continue
        found[relative.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return found


def _is_time_key(key: str) -> bool:
    return key.endswith("_at") or key in ("started", "ended") or "duration" in key


def n1(value, roots):
    """N1 of PLAN.md: time stamps (keys *_at, started, ended, durations) masked, each workspace root
    replaced by one token; nothing else."""
    if isinstance(value, dict):
        return {key: ("<TIME>" if _is_time_key(key) else n1(item, roots)) for key, item in value.items()}
    if isinstance(value, list):
        return [n1(item, roots) for item in value]
    if isinstance(value, str):
        for root in roots:
            value = value.replace(str(root), "<ROOT>")
        return value
    return value


def close(test, got, want, rel):
    test.assertAlmostEqual(got, want, delta=rel * abs(want), msg=f"{got} against {want}")


# --------------------------------------------------------------------------- #
# The cases
# --------------------------------------------------------------------------- #

@unittest.skipIf(sys.platform == "win32", "a background job needs a POSIX process group")
class _Jobs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=_scratch())
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.workspace = self.root / "ws"
        self.projects = self.workspace / "projects"
        self.projects.mkdir(parents=True)
        self.twins = 0
        self.run_dir = None
        self.addCleanup(self.end_job)

    def end_job(self):
        if self.run_dir is None:
            return
        with contextlib.suppress(OSError):
            (self.run_dir.parents[1] / "release").write_text("go", encoding="utf-8")
        record = run_job.read_record(self.run_dir)
        if record is not None and run_job.job_alive(record, self.run_dir) == "alive":    # proven the job's
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(record["pid"], signal.SIGKILL)
        for process in list(run_job._STARTED):
            with contextlib.suppress(Exception):
                process.wait(timeout=30)
            run_job._STARTED.remove(process)

    # the bases
    def base_tet(self):
        project = g652a.make_base(self.projects, g652a.R_TET)
        (project / "project_config.py").write_text("", encoding="utf-8")   # cli.py lists it as a project
        self.run_dir = run_layout.run_root(project, g652a.R_TET)
        return project, g652a.R_TET

    def base_hex(self):
        project = _make_project(self.projects)
        (project / "project_config.py").write_text("", encoding="utf-8")
        self.run_dir = run_layout.run_root(project, BASE_RUN)
        return project, BASE_RUN

    def twin_root(self) -> Path:
        self.twins += 1
        root = self.root / f"twin{self.twins}"
        root.mkdir()
        return root

    # the doors
    def fea(self, words, mode=None):
        """The body of `fea <words> --json` (mode: the stand-in job; None: the job command as shipped)."""
        command = run_job.job_command if mode is None else standin_command(mode)
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"FEA_WORKSPACE": str(self.workspace)}), \
                mock.patch.object(cli, "PROJECTS_DIR", self.projects), \
                mock.patch.object(run_job, "job_command", command), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = cli.main([*words, "--json"])
        body = json.loads(out.getvalue())
        self.assertEqual(tuple(body), job_json.KEYS)
        self.assertEqual(body["exit_code"], code)
        return body

    def ended(self, run):
        deadline = time.monotonic() + LIMIT
        body = self.fea(["run-status", PROJECT, run])
        while body["status"] == "running" and time.monotonic() < deadline:
            time.sleep(0.2)
            body = self.fea(["run-status", PROJECT, run])
        self.assertNotEqual(body["status"], "running", f"the job did not end within {LIMIT} s")
        return body

    def until(self, test, what: str):
        deadline = time.monotonic() + LIMIT
        while time.monotonic() < deadline:
            if test():
                return
            time.sleep(0.1)
        self.fail(f"not within {LIMIT} s: {what}")

    def calls(self, project) -> list:
        log = project / "calls.log"
        return log.read_text(encoding="utf-8").splitlines() if log.is_file() else []

    def count(self, calls, word) -> int:
        return sum(1 for line in calls if line.split()[0] == word)

    def base_sha(self) -> dict:
        return sha_tree(self.run_dir, skip=(run_layout.job_dir(self.run_dir).name,
                                            run_layout.studies_dir(self.run_dir).name))

    def no_lock_and_gone(self, record):
        self.assertFalse(os.path.lexists(run_layout.lock_file(self.run_dir)), "the lock of the base run was left")
        self.assertEqual(run_job.group_members(record["pid"]), [])
        self.assertEqual(run_job.job_alive(run_job.read_record(self.run_dir), self.run_dir), "gone")


class C1C2C4TetJob(_Jobs):
    """C1, C2 and the tet half of C4: the words of G6.5.2.a and .c, then the add form of G6.5.2.d."""

    def twin(self):
        project = g652a.make_base(self.twin_root(), g652a.R_TET)
        (project / "project_config.py").write_text("", encoding="utf-8")
        return project

    def test_watch_and_allow_through_the_job_then_the_add_form(self):
        project, run = self.base_tet()
        before = self.base_sha()
        start = self.fea(["start-study", PROJECT, run, *TET_WORDS], mode="tet:2")
        self.assertEqual((start["status"], start["exit_code"]), ("started", 0), start)
        record = run_job.read_record(self.run_dir)
        self.assertEqual({key: record[key] for key in ("kind", "sizes", "watch", "allow")},
                         {"kind": "study", "sizes": "10,5,2.5",
                          "watch": ["disp:LOAD,uy:LOAD@4", "mises:SYM"], "allow": ["disp=1"]})
        for key in ("auto", "ratio", "max_steps"):
            self.assertNotIn(key, record)
        # C4: the start answer and the running message name the watched quantities
        self.until((project / "held").exists, "the second size to be held")
        running = self.fea(["run-status", PROJECT, run])
        self.assertEqual((running["status"], running["exit_code"]), ("running", 4))
        for said in (start["message"], running["message"]):
            for item in TET_ITEMS:
                self.assertIn(item, said)
            self.assertIn("sizes 10,5,2.5", said)
            self.assertNotIn(NO_SIZES, said)
        (project / "release").write_text("go", encoding="utf-8")
        ended = self.ended(run)
        self.assertEqual((ended["status"], ended["exit_code"]), ("ok", 0), ended["message"])
        self.assertNotIn(NO_SIZES, ended["message"])
        result = ended["result"]
        # C1: the twin's body, key for key after N1
        twin = self.twin()
        body = g652a.json_door(twin, g652a.R_TET, TET_JOINED, g652a.Standins((10.0, 5.0, 2.5)))
        roots = (self.projects, twin.parent)
        self.assertEqual(n1(result, roots), n1(body, roots))
        # C1: the hand values on the JOB's own data.result (A2 b)
        watched = g652a.by_name(result["watched"])
        for name, values, verdict, limit, extrapolated in (
                ("disp:LOAD", (4.0, 4.12, 4.15), "converged", 0.02, 4.16),
                ("uy:LOAD", (-3.5, -3.8, -3.9), "converged", 0.04, -3.95),
                ("mises:SYM", (48.0, 50.0, 50.5), "converged", 0.05, 50.666667)):
            with self.subTest(quantity=name):
                entry = watched[name]
                for row, value in zip(entry["rows"], values):
                    close(self, row["value"], value, 1e-9)
                self.assertEqual((entry["verdict"], entry["limit"]), (verdict, limit))
                close(self, entry["extrapolation"]["extrapolated_value"], extrapolated, 1e-6)
        self.assertEqual(result["displacement_limit"], 0.01)
        calls = self.calls(project)
        self.assertEqual([self.count(calls, word) for word in ("tet", "hex", "solve", "geometry", "step")],
                         [3, 0, 3, 0, 0])
        self.no_lock_and_gone(record)
        self.assertEqual(self.base_sha(), before)

        # C2: the add form through the job: nothing meshed, solved or read from the geometry
        (project / "held").unlink()
        logged = len(self.calls(project))
        add = self.fea(["start-study", PROJECT, run, "--watch", "mises:PRESS"], mode="tet:0")
        self.assertEqual((add["status"], add["exit_code"]), ("started", 0), add)
        self.assertIn("adding mises:PRESS from the stored results", add["message"])
        added = self.ended(run)
        self.assertEqual((added["status"], added["exit_code"]), ("ok", 0), added["message"])
        self.assertIn("adding mises:PRESS from the stored results", added["message"])
        result = added["result"]
        self.assertIs(result["added_from_stored"], True)
        twin_doors = g652a.Standins((10.0, 5.0, 2.5))
        body = g652a.json_door(twin, g652a.R_TET, ["--watch=mises:PRESS"], twin_doors)
        self.assertEqual(twin_doors.calls, [])
        self.assertEqual(n1(result, roots), n1(body, roots))
        entry = g652a.by_name(result["watched"])["mises:PRESS"]
        for row, value in zip(entry["rows"], (20.0, 22.0, 22.5)):
            close(self, row["value"], value, 1e-9)
        close(self, entry["extrapolation"]["extrapolated_value"], 22.666667, 1e-6)
        self.assertEqual(self.calls(project)[logged:], [])          # 0 mesh, 0 solve, 0 geometry
        self.no_lock_and_gone(run_job.read_record(self.run_dir))
        self.assertEqual(self.base_sha(), before)


class C3C4C6U8HexAuto(_Jobs):
    """C3, the hex half of C4, C6 and U8: --auto --ratio 1.3 --max-steps 2 on HEX_A (Amendment A4)."""

    def twin(self) -> dict:
        project = _make_project(self.twin_root())
        (project / "project_config.py").write_text("", encoding="utf-8")
        auto = g652f.Auto(base=g652f.HEX_A)
        out = io.StringIO()
        with auto.active(), contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = convergence.main([str(project), BASE_RUN, *HEX_JOINED, "--json"])
        body = json.loads(out.getvalue())
        self.assertEqual(body["exit_code"], code)
        return body, project

    def held_job(self):
        project, run = self.base_hex()
        before = self.base_sha()
        start = self.fea(["start-study", PROJECT, run, *HEX_WORDS], mode="hex:2")
        self.assertEqual((start["status"], start["exit_code"]), ("started", 0), start)
        record = run_job.read_record(self.run_dir)
        self.assertEqual({key: record[key] for key in ("kind", "sizes", "auto", "ratio", "max_steps")},
                         {"kind": "study", "sizes": "", "auto": True, "ratio": "1.3", "max_steps": "2"})
        self.assertNotIn("watch", record)
        self.assertNotIn("allow", record)
        self.assertIn(REFINE, start["message"])
        self.assertNotIn(NO_SIZES, start["message"])
        self.until((project / "held").exists, "step 2 to be held")
        return project, run, record, before

    def test_the_job_refines_until_settled_and_its_texts_name_the_refinement(self):
        project, run, record, before = self.held_job()
        running = self.fea(["run-status", PROJECT, run])
        self.assertEqual(running["status"], "running")
        self.assertIn(REFINE, running["message"])
        self.assertNotIn(NO_SIZES, running["message"])
        # U8: the menu's screens of the live job name the refinement (the terminal started it)
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), \
                mock.patch.object(cli.prompts, "ask_yes_no", return_value=False) as ask, \
                mock.patch.object(cli, "choose", side_effect=["stop", None, None]), \
                contextlib.redirect_stdout(out):
            self.assertEqual(cli.job_study(PROJECT, run), "")          # the sizes text keeps its meaning
            self.assertEqual(cli.job_study_description(PROJECT, run), REFINE)
            cli.follow_background_run(PROJECT, run)
            cli.run_menu(PROJECT, run)
        text, question = out.getvalue(), ask.call_args[0][0]
        self.assertIn(f"background convergence study, {REFINE} (job {record['job']})", text)
        self.assertIn(f"convergence study ({REFINE}) running in the background", text)
        self.assertIn(f"convergence study of {run} ({REFINE})?", question)
        for said in (text, question):
            self.assertNotIn(NO_SIZES, said)
            self.assertNotIn("sizes ,", said)
        (project / "release").write_text("go", encoding="utf-8")
        ended = self.ended(run)
        self.assertEqual((ended["status"], ended["exit_code"]), ("ok", 0), ended["message"])
        self.assertIn(REFINE, ended["message"])
        result = ended["result"]
        # C3: the twin's body after N1, and the hand values on the job's data.result (A2 b, A4)
        body, twin = self.twin()
        roots = (self.projects, twin.parent)
        self.assertEqual(n1(result, roots), n1(body, roots))
        self.assertEqual((result["auto"]["stop"], result["auto"]["steps"]), ("max_steps", 2))
        self.assertEqual([entry["divisions"] for entry in result["hex_plan"]], [[11, 6, 6], [15, 8, 8]])
        values = [r["max_displacement"] for r in result["manifest"]["records"]]
        self.assertEqual(len(values), 2)
        close(self, values[0], 3.384120, 1e-5)
        close(self, values[1], 3.641879, 1e-5)
        self.assertAlmostEqual(abs(values[1] - values[0]) / abs(values[0]) * 100, 7.61670, delta=0.002)
        calls = self.calls(project)
        self.assertEqual([self.count(calls, word) for word in ("tet", "hex", "solve")], [0, 2, 2])
        self.assertEqual([line.split()[2] for line in calls if line.startswith("hex ")], ["11x6x6", "15x8x8"])
        self.no_lock_and_gone(record)
        self.assertEqual(self.base_sha(), before)

    def test_c6_stop_run_on_a_held_auto_study(self):
        project, run, record, before = self.held_job()
        self.assertTrue(run_layout.study_manifest_file(self.run_dir).is_file(), "step 1 is on record")
        stopped = self.fea(["stop-run", PROJECT, run])
        self.assertEqual((stopped["status"], stopped["exit_code"]), ("stopped", 0), stopped["message"])
        after = self.fea(["run-status", PROJECT, run])
        self.assertEqual((after["status"], after["exit_code"]), ("stopped", 1))
        command = f"`fea start-study {PROJECT} {run} --auto --ratio 1.3 --max-steps 2`"
        for said in (stopped["message"], after["message"]):
            self.assertIn(REFINE, said)
            self.assertNotIn(NO_SIZES, said)
            # never the bare restart, which `fea converge --auto` refuses on a run that holds a study
            self.assertIn(f"`fea delete-study {PROJECT} {run} --yes`", said)
            self.assertTrue(said.endswith(f"then {command}."), said)
            self.assertLess(said.index("fea delete-study"), said.index(command))
        self.assertEqual(run_job.group_members(record["pid"]), [])
        self.assertFalse(os.path.lexists(run_layout.lock_file(self.run_dir)))
        self.assertFalse(run_layout.solve_failed_file(run_layout.results_dir(self.run_dir)).exists())
        self.assertEqual(self.base_sha(), before)


class C5RealJobWords(_Jobs):
    """C5 (a), (b) and (d) with the REAL job command (Amendment A1), on a base with no built mesh:
    each word reaches the shipped child and is refused by converge's own line before any build."""

    def twin_message(self, joined) -> str:
        project = g652a.make_base(self.twin_root(), g652a.R_TET)
        (project / "project_config.py").write_text("", encoding="utf-8")
        doors = g652a.Standins((10.0, 5.0, 2.5))
        body = g652a.json_door(project, g652a.R_TET, joined, doors)
        self.assertEqual(doors.calls, [])
        self.assertEqual((body["status"], body["exit_code"]), ("refused", 1), body["message"])
        return n1(body["message"], (project.parent,))

    def refused(self, typed, joined, *words_in_line):
        project, run = self.base_tet()
        before = sha_tree(self.run_dir, skip=(run_layout.job_dir(self.run_dir).name,))
        start = self.fea(["start-study", PROJECT, run, *typed])
        self.assertEqual((start["status"], start["exit_code"]), ("started", 0), start)
        record = run_job.read_record(self.run_dir)
        ended = self.ended(run)
        self.assertEqual((ended["status"], ended["exit_code"]), ("refused", 1), ended["message"])
        result = ended["result"]
        self.assertEqual((result["command"], result["status"]), ("converge", "refused"))
        self.assertNotIn("has no mesh built yet", result["message"])
        self.assertEqual(n1(result["message"], (self.projects,)), self.twin_message(joined))
        self.assertIn(result["message"], ended["message"])
        for word in words_in_line:
            self.assertIn(word, result["message"])
        self.no_lock_and_gone(record)
        self.assertFalse(run_layout.studies_dir(self.run_dir).exists())
        self.assertEqual(sha_tree(self.run_dir, skip=(run_layout.job_dir(self.run_dir).name,)), before)
        return result

    def test_a_a_bad_watch_kind_three_sizes(self):
        self.refused(["--sizes", "10,5,2.5", "--watch", "bogus:LOAD"], ["--sizes=10,5,2.5", "--watch=bogus:LOAD"],
                     "bogus")

    def test_b_auto_with_sizes(self):
        self.refused(["--auto", "--sizes", "10,5"], ["--sizes=10,5", "--auto"], "--auto", "--sizes")

    def test_d_watch(self):
        self.refused(["--sizes", "10,5", "--watch", "bogus:LOAD"], ["--sizes=10,5", "--watch=bogus:LOAD"], "bogus")

    def test_d_allow(self):
        self.refused(["--sizes", "10,5", "--allow", "banana"], ["--sizes=10,5", "--allow=banana"], "banana")

    def test_d_ratio(self):
        self.refused(["--auto", "--ratio", "1"], ["--auto", "--ratio=1"], "1.3", "Celik et al. 2008")

    def test_d_max_steps(self):
        self.refused(["--auto", "--max-steps", "1"], ["--auto", "--max-steps=1"], "--max-steps", "'1'")

    def test_d_the_add_form_on_a_run_with_no_study(self):
        result = self.refused(["--watch", "disp:LOAD"], ["--watch=disp:LOAD"])
        self.assertTrue(result["message"].startswith("refused (no_study)"), result["message"])


# --------------------------------------------------------------------------- #
# Units U1 to U8 (no job process unless said)
# --------------------------------------------------------------------------- #

class _Door(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=_scratch())
        self.addCleanup(tmp.cleanup)
        self.projects = Path(tmp.name).resolve()
        self.project = _make_project(self.projects)
        (self.project / "project_config.py").write_text("", encoding="utf-8")
        self.run_dir = run_layout.run_root(self.project, BASE_RUN)

    def door(self, words, start=None, as_json=True):
        """(code, stdout) of `fea start-study proj base <words>` with run_job.start replaced."""
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), \
                mock.patch.object(run_job, "start", start or mock.Mock(side_effect=AssertionError("started"))), \
                contextlib.redirect_stdout(out):
            code = cli.main(["start-study", PROJECT, BASE_RUN, *words, *(["--json"] if as_json else [])])
        return code, out.getvalue()


class U1DoorWords(_Door):

    def test_each_word_in_both_forms_becomes_its_job_word(self):
        seen = []

        def start(project_dir, run, words, **kwargs):
            seen.append((list(words), kwargs))
            return job_json.build_body(job_json.START_STUDY, job_json.STARTED, "stand-in", project=PROJECT, run=run)

        head = ["converge", PROJECT, BASE_RUN]
        for typed, words, kwargs in (
                (["--sizes", "5,4"], ["--sizes=5,4"], {"sizes": "5,4", "study": {}}),
                (["--sizes= 5, 4 ", "--force"], ["--sizes= 5, 4 ", "--force"], {"sizes": " 5, 4 ", "study": {}}),
                (["--sizes", "5,4", "--watch", "disp:LOAD"], ["--sizes=5,4", "--watch=disp:LOAD"],
                 {"sizes": "5,4", "study": {"watch": ["disp:LOAD"]}}),
                (["--sizes=5,4", "--watch=disp:LOAD,uy:LOAD@4", "--watch", "mises:SYM"],
                 ["--sizes=5,4", "--watch=disp:LOAD,uy:LOAD@4", "--watch=mises:SYM"],
                 {"sizes": "5,4", "study": {"watch": ["disp:LOAD,uy:LOAD@4", "mises:SYM"]}}),
                (["--sizes", "5,4", "--allow", "disp=1"], ["--sizes=5,4", "--allow=disp=1"],
                 {"sizes": "5,4", "study": {"allow": ["disp=1"]}}),
                (["--sizes", "5,4", "--allow=stress=4"], ["--sizes=5,4", "--allow=stress=4"],
                 {"sizes": "5,4", "study": {"allow": ["stress=4"]}}),
                (["--auto"], ["--auto"], {"sizes": None, "study": {"auto": True}}),
                (["--auto", "--ratio", "1.3"], ["--auto", "--ratio=1.3"],
                 {"sizes": None, "study": {"auto": True, "ratio": "1.3"}}),
                (["--auto", "--ratio=1.3", "--max-steps", "2"], ["--auto", "--ratio=1.3", "--max-steps=2"],
                 {"sizes": None, "study": {"auto": True, "ratio": "1.3", "max_steps": "2"}}),
                (["--auto", "--max-steps=2"], ["--auto", "--max-steps=2"],
                 {"sizes": None, "study": {"auto": True, "max_steps": "2"}}),
                (["--watch", "mises:PRESS"], ["--watch=mises:PRESS"], {"sizes": None, "study": {"watch": ["mises:PRESS"]}}),
                # the order typed; --sizes and --force first; a value that begins with "-" joined
                (["--max-steps", "2", "--watch", "a:B", "--auto", "--ratio", "-inf", "--force", "--sizes", "5,4"],
                 ["--sizes=5,4", "--force", "--max-steps=2", "--watch=a:B", "--auto", "--ratio=-inf"],
                 {"sizes": "5,4", "study": {"max_steps": "2", "watch": ["a:B"], "auto": True, "ratio": "-inf"}}),
                (["--auto", "--ratio", "1.3", "--ratio", "1.5"], ["--auto", "--ratio=1.3", "--ratio=1.5"],
                 {"sizes": None, "study": {"auto": True, "ratio": "1.5"}})):
            with self.subTest(typed=typed):
                seen.clear()
                code, text = self.door(typed, start)
                self.assertEqual((code, json.loads(text)["status"]), (0, "started"))
                self.assertEqual(seen, [([*head, *words, "--json"], {"kind": run_job.KIND_STUDY, **kwargs})])


class U2DoorRefusals(_Door):

    def test_no_value_an_abbreviation_or_none_of_the_three(self):
        for words, said in (
                (["--watch"], "--watch needs a value"),
                (["--sizes", "5,4", "--watch"], "--watch needs a value"),
                (["--watch="], "--watch needs a value"),
                (["--sizes", "5,4", "--allow"], "--allow needs a value"),
                (["--auto", "--ratio"], "--ratio needs a value"),
                (["--auto", "--max-steps="], "--max-steps needs a value"),
                (["--wat", "x"], "does not take the option '--wat'"),
                (["--sizes", "5,4", "--aut"], "does not take the option '--aut'"),
                (["--auto", "--max-step", "2"], "does not take the option '--max-step'"),
                (["--auto=yes"], "does not take the option '--auto=yes'"),
                ([], "needs --sizes"),
                (["--allow", "disp=1"], "needs --sizes"),
                (["--force"], "needs --sizes"),
                (["--ratio", "1.3", "--max-steps", "2"], "needs --sizes")):
            with self.subTest(words=words):
                code, text = self.door(words)
                body = json.loads(text)
                self.assertEqual((code, body["status"], body["job"]), (2, "usage_error", None))
                self.assertIn(said, body["message"])
                if said == "needs --sizes":
                    for word in ("--sizes", "--watch", "--auto"):
                        self.assertIn(word, body["message"])
                self.assertIsNone(run_job.read_record(self.run_dir))
                self.assertFalse(os.path.lexists(run_layout.lock_file(self.run_dir)))
        code, text = self.door(["--watch"], as_json=False)                  # the human form
        self.assertEqual(code, 2)
        self.assertIn(cli.JOB_USAGE["start-study"], text)


@unittest.skipIf(sys.platform == "win32", "a background job needs a POSIX process group")
class U3RecordKeys(_Door):

    def start_real(self, words):
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), \
                mock.patch.object(run_job, "job_command",
                                  lambda job_words: [sys.executable, "-c", "import sys; sys.exit(0)"]), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            cli.main(["start-study", PROJECT, BASE_RUN, *words, "--json"])
        for process in list(run_job._STARTED):
            process.wait(timeout=30)
            run_job._STARTED.remove(process)
        self.assertEqual(json.loads(out.getvalue())["status"], "started")
        return run_job.read_record(self.run_dir)

    BASE_KEYS = {"job", "phase", "pid", "identity", "host", "token", "started_at", "started_epoch",
                 "stopped_at", "kind", "sizes"}

    def test_a_job_of_sizes_alone_has_the_keys_of_before(self):
        record = self.start_real(["--sizes", "5,4", "--force"])
        self.assertEqual(set(record), self.BASE_KEYS)
        self.assertEqual((record["kind"], record["sizes"]), ("study", "5,4"))

    def test_every_word_given_has_its_key(self):
        record = self.start_real(["--auto", "--ratio", "1.3", "--max-steps=2", "--watch", "disp:LOAD@4",
                                  "--watch", "mises:SYM", "--allow", "disp=1"])
        self.assertEqual(set(record), self.BASE_KEYS | set(run_job.STUDY_RECORD_KEYS))
        self.assertEqual({key: record[key] for key in ("sizes", *run_job.STUDY_RECORD_KEYS)},
                         {"sizes": "", "watch": ["disp:LOAD@4", "mises:SYM"], "allow": ["disp=1"],
                          "auto": True, "ratio": "1.3", "max_steps": "2"})

    def test_start_takes_no_other_key_and_none_for_another_kind(self):
        for kind, study in ((run_job.KIND_STUDY, {"force": True}), (run_job.KIND_RUN, {"watch": ["x:Y"]})):
            with self.subTest(kind=kind, study=study):
                with self.assertRaises(ValueError):
                    run_job.start(self.project, BASE_RUN, ["converge", "--json"], kind=kind, study=study)
                self.assertIsNone(run_job.read_record(self.run_dir))


class U4Description(unittest.TestCase):

    def test_the_description_of_each_form(self):
        default = (f"refining until settled (ratio {convergence.AUTO_RATIO_DEFAULT}, at most "
                   f"{convergence.AUTO_MAX_STEPS_DEFAULT} steps)")
        for record, text in (
                ({"sizes": "5,4"}, "sizes 5,4"),
                ({"sizes": " 5, 4 "}, "sizes  5, 4 "),
                ({"sizes": "", "auto": True}, default),
                ({"sizes": "", "auto": True, "ratio": "1.3", "max_steps": "2"}, REFINE),
                ({"sizes": "", "auto": True, "ratio": "1.3"},
                 f"refining until settled (ratio 1.3, at most {convergence.AUTO_MAX_STEPS_DEFAULT} steps)"),
                ({"sizes": "", "watch": ["mises:PRESS"]}, "adding mises:PRESS from the stored results"),
                ({"sizes": "", "watch": ["mises:PRESS", "disp:LOAD@1"], "allow": ["disp=1"]},
                 "adding mises:PRESS, disp:LOAD@1 from the stored results"),
                ({"sizes": "10,5,2.5", "watch": ["disp:LOAD,uy:LOAD@4", "mises:SYM"], "allow": ["disp=1"]},
                 "sizes 10,5,2.5; watching disp:LOAD,uy:LOAD@4, mises:SYM"),
                ({"sizes": "", "auto": True, "ratio": "1.3", "max_steps": "2", "watch": ["disp:LOAD"]},
                 f"{REFINE}; watching disp:LOAD"),
                ({"sizes": "10,5", "auto": True}, f"sizes 10,5; {default}"),
                ({"sizes": ""}, run_job.STUDY_NO_WORDS),
                ({}, run_job.STUDY_NO_WORDS)):
            with self.subTest(record=record):
                described = run_job.study_description({"kind": "study", **record})
                self.assertEqual(described, text)
                self.assertNotIn(NO_SIZES, f"({described})")


class _Records(unittest.TestCase):
    """A job record written by hand into a base run (the form run_job.start writes)."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=_scratch())
        self.addCleanup(tmp.cleanup)
        self.projects = Path(tmp.name).resolve()
        self.project = _make_project(self.projects)
        (self.project / "project_config.py").write_text("", encoding="utf-8")
        self.run_dir = run_layout.run_root(self.project, BASE_RUN)

    def record(self, stopped=True, **keys) -> dict:
        record = {"job": "job-20261229-000000-abcdef", "phase": run_job.PHASE_STARTED, "pid": 999999,
                  "identity": None, "host": "here", "token": "t", "started_at": "2026-12-29 00:00:00",
                  "started_epoch": 0.0, "stopped_at": "2026-12-29 00:01:00" if stopped else None,
                  "kind": "study", **keys}
        path = run_layout.job_record_file(self.run_dir)
        run_layout.ensure_parent(path).write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf-8")
        return record

    def status(self) -> dict:
        return run_job.status(self.project, BASE_RUN)


class U5RestartAdvice(_Records):

    def test_the_same_words_and_the_removal_only_beside_a_manifest(self):
        for keys, words in (
                ({"sizes": "5,4"}, "--sizes 5,4"),
                ({"sizes": "10,5", "watch": ["disp:LOAD,uy:LOAD@4", "mises:SYM"], "allow": ["disp=1"]},
                 "--sizes 10,5 --watch disp:LOAD,uy:LOAD@4 --watch mises:SYM --allow disp=1"),
                ({"sizes": "", "watch": ["mises:PRESS"]}, "--watch mises:PRESS"),
                ({"sizes": "", "auto": True}, "--auto"),
                ({"sizes": "", "auto": True, "ratio": "1.3", "max_steps": "2", "watch": ["disp:LOAD"]},
                 "--auto --ratio 1.3 --max-steps 2 --watch disp:LOAD")):
            with self.subTest(keys=keys):
                record = self.record(**keys)
                self.assertEqual(run_job.study_restart(record, self.run_dir), (words, False))
                said = self.status()["message"]
                self.assertTrue(said.endswith(f"Start the study again with `fea start-study {PROJECT} "
                                              f"{BASE_RUN} {words}`."), said)
                self.assertNotIn("delete-study", said)
        manifest = run_layout.study_manifest_file(self.run_dir)
        run_layout.ensure_parent(manifest).write_text("{}\n", encoding="utf-8")
        record = self.record(sizes="", auto=True, ratio="1.3", max_steps="2")
        self.assertEqual(run_job.study_restart(record, self.run_dir), ("--auto --ratio 1.3 --max-steps 2", True))
        said = self.status()["message"]
        self.assertIn(f"`fea delete-study {PROJECT} {BASE_RUN} --yes`", said)
        self.assertTrue(said.endswith(f"then `fea start-study {PROJECT} {BASE_RUN} --auto --ratio 1.3 "
                                      f"--max-steps 2`."), said)
        record = self.record(sizes="5,4")                                 # a --sizes job: as before
        self.assertEqual(run_job.study_restart(record, self.run_dir), ("--sizes 5,4", False))


class U6OldRecord(_Records):
    """A record as b528819 wrote it (no new key) gives the texts of b528819, byte for byte."""

    def test_stopped_lost_ended_and_running_texts(self):
        job, sizes, run, project = "job-20261229-000000-abcdef", "5,4", BASE_RUN, PROJECT
        record = self.record(sizes=sizes)
        self.assertEqual(self.status()["message"],
                         f"The background job {job}, the convergence study of run '{run}' (sizes "
                         f"{sizes}), was ended by `fea stop-run` at {record['stopped_at']} before the "
                         f"study completed. The study manifest holds every size the job had recorded "
                         f"by then (there is none when it had recorded no size and none was on "
                         f"record); a size that was on record and that the job had begun to solve "
                         f"again is no longer a point of the study and is named there under "
                         f"replaced_not_completed; a size run it had begun "
                         f"is incomplete. The results of run '{run}' itself were not touched. "
                         f"Start the study again with `fea start-study {project} {run} "
                         f"--sizes {sizes}`.")
        self.record(stopped=False, sizes=sizes)
        self.assertEqual(self.status()["message"],
                         f"No process of the background job {job} (the convergence study of run "
                         f"'{run}', sizes {sizes}) is left and it left no answer of a study: it "
                         f"was ended from outside, or the machine was restarted. Its size runs and its "
                         f"manifest may be incomplete. What the job wrote on standard error: "
                         f"{run_layout.job_log_file(self.run_dir)}")
        body = study_json.build_body(study_json.REFUSED, 1, "No mesh.", project=project, run=run)
        run_layout.job_result_file(self.run_dir).write_bytes(study_json.dumps(body).encode("ascii"))
        self.assertEqual(self.status()["message"],
                         f"The background job {job} has ended; its convergence study (sizes {sizes}) "
                         f"answered 'refused': No mesh.")
        old = ("The background job {job}, the convergence study of run '{run}' (sizes "
               "{sizes}), is NOT finished (started {at}, {seconds} s ago). Ask again with "
               "`fea run-status`; read no result of this study meanwhile: its size runs "
               "and its manifest are incomplete or of an earlier study.")
        self.assertEqual(run_job.STUDY_RUNNING_MESSAGE.format(
                             job=job, run=run, at="A", seconds=5,
                             described=run_job.study_description(run_job.read_record(self.run_dir))),
                         old.format(job=job, run=run, sizes=sizes, at="A", seconds=5))


class U8MenuLines(_Records):

    def lines(self):
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects):
            job = cli.job_state(PROJECT, BASE_RUN)
            return (job, cli.job_study(PROJECT, BASE_RUN), cli.job_study_description(PROJECT, BASE_RUN))

    def test_an_auto_and_an_add_form_job_named_by_the_description(self):
        default = (f"refining until settled (ratio {convergence.AUTO_RATIO_DEFAULT}, at most "
                   f"{convergence.AUTO_MAX_STEPS_DEFAULT} steps)")
        for keys, described in (({"sizes": "", "auto": True}, default),
                                ({"sizes": "", "watch": ["mises:PRESS"]},
                                 "adding mises:PRESS from the stored results")):
            with self.subTest(keys=keys):
                self.record(**keys)
                job, study, got = self.lines()
                self.assertEqual((job["status"], study, got), ("stopped", "", described))
                lines = cli.job_ended_lines(job, study, described=got)
                self.assertEqual(lines[0][:len(f"Background study ({described}) was stopped")],
                                 f"Background study ({described}) was stopped")
                self.assertEqual(cli.job_project_mark(job, study), "background study stopped")
                out = io.StringIO()
                with mock.patch.object(cli, "PROJECTS_DIR", self.projects), \
                        mock.patch.object(cli, "choose", return_value=None), contextlib.redirect_stdout(out):
                    cli.run_menu(PROJECT, BASE_RUN)
                self.assertIn(f"  Background study ({described}) was stopped", out.getvalue())
                self.assertNotIn(NO_SIZES, out.getvalue() + " ".join(lines))

    def test_a_sizes_job_keeps_the_lines_of_before(self):
        self.record(sizes="5,4")
        job, study, described = self.lines()
        self.assertEqual((study, described), ("5,4", "sizes 5,4"))
        self.assertEqual(cli.job_ended_lines(job, study, described=described), cli.job_ended_lines(job, study))
        self.assertIn("Background study (sizes 5,4) was stopped", cli.job_ended_lines(job, study)[0])


if __name__ == "__main__":
    unittest.main()
