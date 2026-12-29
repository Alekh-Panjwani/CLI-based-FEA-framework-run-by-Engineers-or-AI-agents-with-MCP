"""
G6.5.6.a: the tool start_convergence_study takes the words G6.5.2.g gave `fea start-study`: watch
(a list of texts, each ONE item KIND:TAG or KIND:TAG@PCT), change_limits (an object of percents,
handed on as the word --allow; round 2: no tool parameter name holds "allow"), auto,
ratio and max_steps, beside sizes (now optional) and force (mcp_server/coverage.json, the entry
start-study; mcp_server/runner.py, the types watch_list and allow_object and the precheck
convergence_words, which runs the study's OWN parsers before any process). The tool stays a thin
wrapper of `fea start-study --json`; no tool is added. And E7 (G6.23.2.a item 1): the run screen's
ended line of an add-form job (watch alone) on a study made by --auto is the add line, never the
stored stop "settled at step k" (cli.study_ended_lines, cli._added_ended_line).

Rows (PLAN.md of G6.5.6.a, run designer-20261230-0025):
  P1  the schema: every parameter with its type; required = project and run only
  P2  TET through the tool (sizes 10, 5, 2.5; watch disp:LOAD and mises:FIXED; change_limits disp 1):
      data.result of run_status equals `fea converge --json` with the same words on a twin
      project, key for key (time stamps and the workspace roots masked: N1 of G6.5.2.g)
  P3  HEX through the tool (auto, ratio 1.3, max_steps 2): the same
  P4  MUST FAIL with NO process started (a Popen spy): a watch item not KIND:TAG, an unknown
      kind, a ratio of 1, a list where a number is due, a watch member with a comma, an unknown
      change_limits key; each answer carries the pipeline's own line where the pipeline has one
  P5  a tag the run does not hold reaches the pipeline: run_status status error, data.status
      refused, the study's line
  P6  the calls of before (sizes, force) give the words of before; E4: none of sizes, watch and
      auto is the command's own usage_error
  P7  E7: the ended line of an add-form job on a study made by --auto is the add line
The hand values asserted on the job's own data.result are those of the benchmarks of G6.5.2.a,
G6.5.2.c and G6.5.2.f (the tables of tests/test_converge_watch_g652a.py and the values
tests/test_study_job_words_g652g.py cites), so the check is not the pipeline against itself alone.

NO mesher and NO solver is started. The stand-ins are those of tests/test_study_job_words_g652g.py,
one process further out, as tests/test_mcp_study_tool_gm202b3.py places them: the door process of
a tool call is a small script (put in the place of cli.py through runner.default_root) that runs
the REAL cli.main with only the job's command replaced by g652g.standin_command (the REAL leading
cli.py; only its tools.convergence child is the stand-in study, which fails closed: no Gmsh, no
process but `ps`, each call written to calls.log). FAIL CLOSED here too: without a known mode word
the job's command ends with exit code 9 and starts nothing.

Scratch: the folder named by FEA_TEST_SCRATCH when it is set, else the system's temporary folder.

Run with:
    python -m unittest tests.test_mcp_study_words_g656a -v
"""

import contextlib
import copy
import io
import json
import os
import signal
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import cli
from core import run_job, run_layout
from mcp_server import coverage, runner, tools
from tests import test_converge_auto_g652f as g652f
from tests import test_converge_watch_g652a as g652a
from tests import test_study_job_words_g652g as g652g
from tests.test_convergence_exit_code import BASE_RUN, _make_project
from tools import convergence

PIPELINE = Path(__file__).resolve().parents[1]
PROJECT = "proj"
TOOL = "start_convergence_study"
R_TET = g652a.R_TET
LIMIT = 90          # PROVISIONAL: seconds a test waits for a stand-in job before it fails
MODE_ENV = "FEA_G656A_STANDIN_MODE"     # read by the stand-in door of THIS file only
MODES = ("tet:0", "hex:0")              # the modes of g652g.standin_study, no solve held
SHIM = ("import os, sys\n"
        "sys.path.insert(0, {pipeline!r})\n"
        "os.chdir({pipeline!r})\n"
        "from tests import test_mcp_study_words_g656a as t\n"
        "sys.exit(t.shim_door(sys.argv[1:]))\n")
KEYS = ["ok", "exit_code", "status", "summary", "data", "paths", "stdout_tail", "next"]

TET_SIZES = [10, 5, 2.5]
TET_ARGS = {"sizes": TET_SIZES, "watch": ["disp:LOAD", "mises:FIXED"], "change_limits": {"disp": 1}}
TET_WORDS = ["--sizes=10,5,2.5", "--watch=disp:LOAD,mises:FIXED", "--allow=disp=1"]
HEX_ARGS = {"auto": True, "ratio": 1.3, "max_steps": 2}
HEX_WORDS = ["--auto", "--ratio=1.3", "--max-steps=2"]
# A study as --auto leaves it (tests/test_converge_auto_g652f.py, U7U8StoredAuto).
STORED_AUTO = {"ratio": 1.5, "max_steps": 10, "steps": 3, "stop": "settled", "predicted_nodes": [1, 2, 3],
               "judged": ["displacement", "disp:LOAD"], "held_by": [], "excluded": [],
               "limits": {"displacement": 0.02, "disp:LOAD": 0.02}, "stop_detail": None}
ADD_LINE = ("Background study (adding mises:PRESS from the stored results) finished. Added from the "
            "stored results of 3 sizes (10, 5, 2.5 mm); nothing was meshed or solved. Its verdict: "
            "\"Check mesh convergence\".")


# --------------------------------------------------------------------------- #
# The door process of a tool call
# --------------------------------------------------------------------------- #

def _closed(words):
    """Fail closed: a job command that starts nothing and ends with exit code 9."""
    return [sys.executable, "-c", "import sys; sys.exit(9)"]


def shim_door(argv: list) -> int:
    """The door process of ONE tool call: the real cli.main with these words; only the command of
    a job it starts is replaced (g652g.standin_command for a known mode word, else _closed)."""
    mode = os.environ.get(MODE_ENV, "")
    with open(Path(os.environ["FEA_WORKSPACE"]) / "doors.log", "a", encoding="utf-8") as log:
        log.write(json.dumps(argv) + "\n")
    command = g652g.standin_command(mode) if mode in MODES else _closed
    with mock.patch.object(run_job, "job_command", command):
        return cli.main(argv)


def close(test, got, want, rel):
    test.assertAlmostEqual(got, want, delta=rel * abs(want), msg=f"{got} against {want}")


@unittest.skipIf(sys.platform == "win32", "a background job needs a POSIX process group")
class _Tool(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=g652g._scratch())
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.workspace = self.root / "ws"
        self.projects = self.workspace / "projects"
        self.projects.mkdir(parents=True)
        self.door = self.root / "door"
        self.door.mkdir()
        (self.door / runner.CLI_SCRIPT_NAME).write_text(SHIM.format(pipeline=str(PIPELINE)), encoding="utf-8")
        self.run_dir = None
        self.twins = 0
        self.addCleanup(self.end_job)

    def end_job(self):
        if self.run_dir is None:
            return
        record = run_job.read_record(self.run_dir)
        if record is None:
            return
        if run_job.job_alive(record, self.run_dir) == "alive":       # proven the job's
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(record["pid"], signal.SIGKILL)
        deadline = time.monotonic() + 30
        while run_job.group_members(record["pid"]) and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(run_job.group_members(record["pid"]), [], "a stand-in process was left running")

    # the bases
    def base_tet(self) -> Path:
        project = g652a.make_base(self.projects, R_TET)
        (project / "project_config.py").write_text("", encoding="utf-8")   # cli.py lists it as a project
        self.run_dir = run_layout.run_root(project, R_TET)
        return project

    def base_hex(self) -> Path:
        project = _make_project(self.projects)
        (project / "project_config.py").write_text("", encoding="utf-8")
        self.run_dir = run_layout.run_root(project, BASE_RUN)
        return project

    def twin_root(self) -> Path:
        self.twins += 1
        root = self.root / f"twin{self.twins}"
        root.mkdir()
        return root

    # the tool door
    def tool(self, name: str, arguments: dict, mode: str = "") -> dict:
        """One tool call as the server makes it (tools.call), in this test's workspace."""
        environ = {"FEA_WORKSPACE": str(self.workspace), MODE_ENV: mode}
        with mock.patch.dict(os.environ, environ), \
                mock.patch.object(runner, "default_root", return_value=self.door):
            answer = tools.call(name, arguments)
        self.assertEqual(list(answer), KEYS)
        json.dumps(answer, allow_nan=False)
        return answer

    def started(self, run: str, arguments: dict, mode: str) -> str:
        answer = self.tool(TOOL, {"project": PROJECT, "run": run, **arguments}, mode)
        self.assertEqual((answer["status"], answer["exit_code"], answer["data"].get("status")),
                         ("ok", 0, "started"), answer)
        return answer["data"]["job"]

    def ended(self, run: str, job: str) -> dict:
        deadline = time.monotonic() + LIMIT
        while time.monotonic() < deadline:
            answer = self.tool("run_status", {"project": PROJECT, "run": run, "job": job})
            if answer["data"].get("status") != "running":
                return answer
            time.sleep(0.2)
        self.fail(f"the study job did not end within {LIMIT} s")

    def study_doors(self) -> list:
        log = self.workspace / "doors.log"
        lines = log.read_text(encoding="utf-8").splitlines() if log.is_file() else []
        return [words for words in map(json.loads, lines) if words[0] == "start-study"]

    def calls(self, project: Path) -> list:
        log = project / "calls.log"
        return log.read_text(encoding="utf-8").splitlines() if log.is_file() else []

    def counts(self, project: Path, words=("tet", "hex", "solve", "geometry", "step")) -> list:
        calls = self.calls(project)
        return [sum(1 for line in calls if line.split()[0] == word) for word in words]


# --------------------------------------------------------------------------- #
# P1: the schema; the precheck slot; the two writers and the description
# --------------------------------------------------------------------------- #

class P1Schema(unittest.TestCase):

    def test_every_parameter_with_its_type_and_only_project_and_run_required(self):
        schema = tools.tool_table()[TOOL]["inputSchema"]
        self.assertEqual(schema["required"], ["project", "run"])
        self.assertIs(schema["additionalProperties"], False)
        self.assertEqual(schema["properties"], {
            "project": {"type": "string"}, "run": {"type": "string"},
            "sizes": {"type": "array", "items": {"type": "number"}, "minItems": 1},
            "force": {"type": "boolean"},
            "watch": {"type": "array", "items": {"type": "string"}, "minItems": 1},
            "change_limits": {"type": "object", "additionalProperties": {"type": "number"}, "minProperties": 1},
            "auto": {"type": "boolean"}, "ratio": {"type": "number"}, "max_steps": {"type": "integer"}})
        entry = coverage.load()["start-study"]
        self.assertEqual(entry["precheck"], "convergence_words")
        self.assertEqual(set(entry["parameters"]),
                         {"project", "run", *coverage.PRECHECKS["convergence_words"]})
        self.assertEqual([name for name, one in coverage.load().items() if "precheck" in one], ["start-study"])

    def test_a_precheck_slot_is_checked_when_the_table_is_loaded(self):
        good = json.loads(coverage.default_file().read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory(dir=g652g._scratch()) as tmp:
            path = Path(tmp) / "c.json"
            for where, value, said in (
                    ("start-study", "nosuch", "must name one of the runner's checks"),
                    ("start-study", ["convergence_words"], "must name one of the runner's checks"),
                    ("start-study", None, "must name one of the runner's checks"),
                    ("start-check", "convergence_words", "which the entry does not declare")):
                with self.subTest(where=where, value=value):
                    broken = copy.deepcopy(good)
                    broken["runner"]["commands"][where]["precheck"] = value
                    path.write_text(json.dumps(broken), encoding="utf-8")
                    with self.assertRaisesRegex(coverage.CoverageError, said):
                        coverage.load(path)
            plain = copy.deepcopy(good)
            del plain["runner"]["commands"]["start-study"]["precheck"]
            path.write_text(json.dumps(plain), encoding="utf-8")
            self.assertNotIn("precheck", coverage.load(path)["start-study"])     # the slot is optional

    def test_the_two_texts_are_read_back_by_the_study_s_own_parsers(self):
        parameters = coverage.load()["start-study"]["parameters"]
        text = runner._plain_text("watch", parameters["watch"], ["disp:LOAD", "uy:TIP@4", "mises:HOLE"])
        self.assertEqual(text, "disp:LOAD,uy:TIP@4,mises:HOLE")
        self.assertEqual([item["item"] for item in convergence.parse_watch([text])],
                         ["disp:LOAD", "uy:TIP@4", "mises:HOLE"])
        text = runner._plain_text("change_limits", parameters["change_limits"], {"disp": 1.5, "stress": 5})
        self.assertEqual(text, "disp=1.5,stress=5")
        self.assertEqual(convergence.parse_allow([text]), {"disp": 0.015, "stress": 0.05})
        self.assertEqual(runner._plain_text("change_limits", parameters["change_limits"], {"stress": 3}),
                         "stress=3")
        self.assertEqual(runner._plain_text("ratio", parameters["ratio"], 1.35), "1.35")

    def test_the_values_the_description_names_are_the_study_s_own(self):
        """The description names the kinds, keys, floor, range and defaults for the agent; they
        are held here against the study's own constants (one source: a change there fails here)."""
        text = tools.DESCRIPTIONS[TOOL]
        kinds = text[text.index("KIND one of "):text.index("; TAG a tag of the run")]
        at = [kinds.index(f"{kind} (") if f"{kind} (" in kinds else kinds.index(f"{kind},")
              for kind in convergence.WATCH_KINDS]
        self.assertEqual(at, sorted(at))
        self.assertEqual(len(convergence.WATCH_KINDS), 6)
        self.assertEqual(convergence.ALLOW_KEYS, ("disp", "stress"))
        self.assertIn("the keys disp (the largest displacement) and stress (the peak stress)", text)
        self.assertIn("change_limits (optional, an OBJECT", text)
        self.assertIn("handed on as the ONE word --allow=disp=1.5,stress=5", text)
        floor = f"{float(convergence.AUTO_RATIO_FLOOR):g}"
        low, high = convergence.AUTO_MAX_STEPS_RANGE
        for words in (f"a number of {floor} or more; left out = {convergence.AUTO_RATIO_DEFAULT}, PROVISIONAL",
                      f"a ratio below {floor}",
                      f"a whole number from {low} to {high}; left out = {convergence.AUTO_MAX_STEPS_DEFAULT}, "
                      f"PROVISIONAL", f"a max_steps outside {low} to {high}",
                      f"its default, {convergence.DISPLACEMENT_TOLERANCE * 100:g} and "
                      f"{convergence.STRESS_TOLERANCE * 100:g}, PROVISIONAL",
                      f"else {convergence.DISPLACEMENT_TOLERANCE * 100:g} "
                      f"({convergence.STRESS_TOLERANCE * 100:g} for mises), PROVISIONAL",
                      "A REFUSAL OF THE STUDY ARRIVES IN run_status", "a watched TAG the run does not hold",
                      "THREE FORMS", "NOTHING is meshed or solved", "`fea start-study <project> <run> [--sizes="):
            self.assertIn(words, text)
        self.assertNotIn("has no parameter for it yet", json.dumps(tools.DESCRIPTIONS))
        self.assertNotIn("for a study started at the terminal with other words", tools.DESCRIPTIONS["run_status"])


# --------------------------------------------------------------------------- #
# P2, P3: a tet and a hex study through the tool, equal to the terminal
# --------------------------------------------------------------------------- #

class P2TetThroughTheTool(_Tool):

    def test_watch_and_allow_through_the_tool_equal_the_terminal(self):
        project = self.base_tet()
        job = self.started(R_TET, TET_ARGS, "tet:0")
        self.assertEqual(self.study_doors(), [["start-study", PROJECT, R_TET, *TET_WORDS, "--json"]])
        record = run_job.read_record(self.run_dir)
        self.assertEqual({key: record.get(key) for key in ("kind", "sizes", "watch", "allow", "auto")},
                         {"kind": "study", "sizes": "10,5,2.5", "watch": ["disp:LOAD,mises:FIXED"],
                          "allow": ["disp=1"], "auto": None})
        ended = self.ended(R_TET, job)
        self.assertEqual((ended["ok"], ended["status"], ended["exit_code"], ended["data"]["status"]),
                         (True, "ok", 0, "ok"), ended)
        result = ended["data"]["result"]
        # the twin: `fea converge --json` with the same words, in this process, same stand-ins
        twin_root = self.twin_root()
        twin = g652a.make_base(twin_root, R_TET)
        body = g652a.json_door(twin, R_TET, TET_WORDS, g652a.Standins((10.0, 5.0, 2.5)))
        roots = (self.projects, twin_root)
        self.assertEqual(g652g.n1(result, roots), g652g.n1(body, roots))
        # the hand values of G6.5.2.a and G6.5.2.c on the JOB's own data.result
        watched = g652a.by_name(result["watched"])
        self.assertEqual(sorted(watched), ["disp:LOAD", "mises:FIXED"])
        for row, value in zip(watched["disp:LOAD"]["rows"], (4.0, 4.12, 4.15)):
            close(self, row["value"], value, 1e-9)
        self.assertEqual((watched["disp:LOAD"]["verdict"], watched["disp:LOAD"]["limit"]), ("converged", 0.02))
        for row, value in zip(watched["mises:FIXED"]["rows"], (190.0, 200.0, 206.0)):
            close(self, row["value"], value, 1e-9)
        self.assertEqual((watched["mises:FIXED"]["verdict"], watched["mises:FIXED"]["reason"],
                          watched["mises:FIXED"]["condition"]["tag"]),
                         ("not_judged", "touches_condition", "FIXED"))
        self.assertEqual(result["displacement_limit"], 0.01)                 # allow {"disp": 1}
        self.assertEqual(self.counts(project), [3, 0, 3, 0, 0])
        self.assertFalse(os.path.lexists(run_layout.lock_file(self.run_dir)))
        # MUST FAIL: one value changed on the twin's side is seen by the comparison
        changed = copy.deepcopy(body)
        changed["displacement_limit"] = 0.02
        self.assertNotEqual(g652g.n1(result, roots), g652g.n1(changed, roots))


class P3HexAutoThroughTheTool(_Tool):

    def test_auto_ratio_and_max_steps_through_the_tool_equal_the_terminal(self):
        project = self.base_hex()
        job = self.started(BASE_RUN, HEX_ARGS, "hex:0")
        self.assertEqual(self.study_doors(), [["start-study", PROJECT, BASE_RUN, *HEX_WORDS, "--json"]])
        record = run_job.read_record(self.run_dir)
        self.assertEqual({key: record.get(key) for key in ("kind", "sizes", "auto", "ratio", "max_steps", "watch")},
                         {"kind": "study", "sizes": "", "auto": True, "ratio": "1.3", "max_steps": "2",
                          "watch": None})
        ended = self.ended(BASE_RUN, job)
        self.assertEqual((ended["ok"], ended["status"], ended["exit_code"], ended["data"]["status"]),
                         (True, "ok", 0, "ok"), ended)
        result = ended["data"]["result"]
        twin_root = self.twin_root()
        twin = _make_project(twin_root)
        out = io.StringIO()
        with g652f.Auto(base=g652f.HEX_A).active(), contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(io.StringIO()):
            code = convergence.main([str(twin), BASE_RUN, *HEX_WORDS, "--json"])
        body = json.loads(out.getvalue())
        self.assertEqual(body["exit_code"], code)
        roots = (self.projects, twin_root)
        self.assertEqual(g652g.n1(result, roots), g652g.n1(body, roots))
        # the hand values of G6.5.2.f on the JOB's own data.result (as G6.5.2.g's C3 cites them)
        self.assertEqual((result["auto"]["stop"], result["auto"]["steps"], result["auto"]["ratio"]),
                         ("max_steps", 2, 1.3))
        self.assertEqual([entry["divisions"] for entry in result["hex_plan"]], [[11, 6, 6], [15, 8, 8]])
        values = [r["max_displacement"] for r in result["manifest"]["records"]]
        self.assertEqual(len(values), 2)
        close(self, values[0], 3.384120, 1e-5)
        close(self, values[1], 3.641879, 1e-5)
        self.assertEqual(self.counts(project, ("tet", "hex", "solve")), [0, 2, 2])
        self.assertEqual([line.split()[2] for line in self.calls(project) if line.startswith("hex ")],
                         ["11x6x6", "15x8x8"])
        self.assertFalse(os.path.lexists(run_layout.lock_file(self.run_dir)))
        # MUST FAIL: one value changed on the twin's side is seen by the comparison
        changed = copy.deepcopy(body)
        changed["hex_plan"][-1]["divisions"] = [18, 9, 9]
        self.assertNotEqual(g652g.n1(result, roots), g652g.n1(changed, roots))


# --------------------------------------------------------------------------- #
# P4: refused by the tool, NO process started
# --------------------------------------------------------------------------- #

class P4RefusedBeforeAnyProcess(_Tool):

    def setUp(self):
        super().setUp()
        self.project = self.base_tet()

    def refused(self, arguments: dict, said: str) -> dict:
        with mock.patch.object(runner.subprocess, "Popen") as spy:
            answer = self.tool(TOOL, {"project": PROJECT, "run": R_TET, **arguments}, "tet:0")
        self.assertEqual((answer["ok"], answer["status"], answer["exit_code"], answer["data"], answer["paths"]),
                         (False, "refused", None, {}, {}), answer)
        self.assertIn(said, answer["summary"])
        self.assertEqual(spy.call_count, 0)
        return answer

    def line(self, call) -> str:
        """The pipeline's own line for a value its parser refuses."""
        with self.assertRaises(convergence.StudyRefused) as caught:
            call()
        return str(caught.exception)

    def nothing_happened(self):
        self.assertEqual(self.study_doors(), [])
        self.assertFalse((self.workspace / "doors.log").exists())
        self.assertIsNone(run_job.read_record(self.run_dir))
        self.assertEqual(self.calls(self.project), [])
        self.assertFalse(run_layout.study_manifest_file(self.run_dir).exists())
        self.assertFalse(os.path.lexists(run_layout.lock_file(self.run_dir)))

    def test_the_six_rows_of_the_plan(self):
        own = "refused by the study's own check of its words (tools.convergence), before any process: "
        for arguments, said, pipeline in (
                ({"sizes": TET_SIZES, "watch": ["disp-LOAD"]},
                 self.line(lambda: convergence.parse_watch(["disp-LOAD"])), True),
                ({"sizes": TET_SIZES, "watch": ["temp:LOAD"]},
                 self.line(lambda: convergence.parse_watch(["temp:LOAD"])), True),
                ({"auto": True, "ratio": 1},
                 self.line(lambda: convergence.parse_auto(True, False, False, "1", None)), True),
                ({"auto": True, "ratio": [1.5]}, "parameter 'ratio' must be a finite number", False),
                ({"sizes": TET_SIZES, "watch": ["disp:A,disp:B"]},
                 "parameter 'watch': the member 'disp:A,disp:B' holds a comma", False),
                ({"sizes": TET_SIZES, "change_limits": {"strain": 2}},
                 self.line(lambda: convergence.parse_allow(["strain=2"])), True)):
            with self.subTest(arguments=arguments):
                answer = self.refused(arguments, said)
                self.assertEqual(own in answer["summary"], pipeline, answer["summary"])
        self.assertIn("is not KIND:TAG", self.line(lambda: convergence.parse_watch(["disp-LOAD"])))
        self.assertIn("below 1.3", self.line(lambda: convergence.parse_auto(True, False, False, "1", None)))
        self.nothing_happened()

    def test_every_other_refusal_of_the_study_s_parsers(self):
        for arguments, text in (
                ({"auto": True, "max_steps": 1}, lambda: convergence.parse_auto(True, False, False, None, "1")),
                ({"auto": True, "max_steps": 11}, lambda: convergence.parse_auto(True, False, False, None, "11")),
                ({"auto": True, "ratio": -2}, lambda: convergence.parse_auto(True, False, False, "-2", None)),
                ({"auto": True, "ratio": 1.2999}, lambda: convergence.parse_auto(True, False, False, "1.2999", None)),
                ({"auto": True, "sizes": [5, 4]}, lambda: convergence.parse_auto(True, True, False, None, None)),
                ({"auto": True, "force": True}, lambda: convergence.parse_auto(True, False, True, None, None)),
                ({"sizes": [5, 4], "ratio": 1.5}, lambda: convergence.parse_auto(False, True, False, "1.5", None)),
                ({"watch": ["disp:LOAD"], "max_steps": 3},
                 lambda: convergence.parse_auto(False, False, False, None, "3")),
                ({"auto": False, "ratio": 2, "sizes": [5, 4]},
                 lambda: convergence.parse_auto(False, True, False, "2", None)),
                ({"sizes": [5, 4], "watch": ["disp:LOAD", "DISP:load"]},
                 lambda: convergence.parse_watch(["disp:LOAD,DISP:load"])),
                ({"sizes": [5, 4], "watch": ["disp:LOAD@0"]}, lambda: convergence.parse_watch(["disp:LOAD@0"])),
                ({"sizes": [5, 4], "watch": ["disp:LOAD@100"]}, lambda: convergence.parse_watch(["disp:LOAD@100"])),
                ({"sizes": [5, 4], "watch": ["disp:LOAD@1e1"]}, lambda: convergence.parse_watch(["disp:LOAD@1e1"])),
                ({"sizes": [5, 4], "watch": ["disp:LOAD@"]}, lambda: convergence.parse_watch(["disp:LOAD@"])),
                ({"sizes": [5, 4], "watch": [""]}, lambda: convergence.parse_watch([""])),
                ({"sizes": [5, 4], "watch": ["disp::LOAD"]}, lambda: convergence.parse_watch(["disp::LOAD"])),
                ({"sizes": [5, 4], "change_limits": {"disp": 0}}, lambda: convergence.parse_allow(["disp=0"])),
                ({"sizes": [5, 4], "change_limits": {"stress": 100}},
                 lambda: convergence.parse_allow(["stress=100"])),
                ({"sizes": [5, 4], "change_limits": {"disp": -1}}, lambda: convergence.parse_allow(["disp=-1"])),
                ({"sizes": [5, 4], "change_limits": {"DISP": 1, "disp": 2}},
                 lambda: convergence.parse_allow(["DISP=1,disp=2"])),
                ({"sizes": [5, 4], "change_limits": {"": 2}}, lambda: convergence.parse_allow(["=2"]))):
            with self.subTest(arguments=arguments):
                self.refused(arguments, self.line(text))
        self.nothing_happened()

    def test_the_form_of_each_new_argument(self):
        for arguments, said in (
                ({"sizes": [5, 4], "watch": "disp:LOAD"}, "parameter 'watch' must be a list of one or more texts"),
                ({"sizes": [5, 4], "watch": []}, "parameter 'watch' must be a list of one or more texts"),
                ({"sizes": [5, 4], "watch": [1]}, "parameter 'watch' must be a list of one or more texts"),
                ({"sizes": [5, 4], "watch": [None]}, "parameter 'watch' must be a list of one or more texts"),
                ({"sizes": [5, 4], "watch": [["disp:LOAD"]]}, "parameter 'watch' must be a list of one or more texts"),
                ({"sizes": [5, 4], "watch": {"disp": "LOAD"}}, "parameter 'watch' must be a list of one or more texts"),
                ({"sizes": [5, 4], "watch": ["disp: LOAD"]}, "parameter 'watch': the member 'disp: LOAD' holds"),
                ({"sizes": [5, 4], "watch": ["disp:LOAD\n"]}, "parameter 'watch': the member"),
                ({"sizes": [5, 4], "watch": ["disp:LOAD\x00"]}, "parameter 'watch': the member"),
                ({"sizes": [5, 4], "change_limits": "disp=1"},
                 "parameter 'change_limits' must be an object of one or more"),
                ({"sizes": [5, 4], "change_limits": {}}, "parameter 'change_limits' must be an object of one or more"),
                ({"sizes": [5, 4], "change_limits": [["disp", 1]]},
                 "parameter 'change_limits' must be an object of one or more"),
                ({"sizes": [5, 4], "change_limits": {"disp": "1"}},
                 "parameter 'change_limits': the value of 'disp' must be a finite"),
                ({"sizes": [5, 4], "change_limits": {"disp": True}},
                 "parameter 'change_limits': the value of 'disp' must be a finite"),
                ({"sizes": [5, 4], "change_limits": {"disp": None}},
                 "parameter 'change_limits': the value of 'disp' must be a finite"),
                ({"sizes": [5, 4], "change_limits": {"disp": float("nan")}},
                 "parameter 'change_limits': the value of 'disp' must"),
                ({"sizes": [5, 4], "change_limits": {"disp": float("inf")}},
                 "parameter 'change_limits': the value of 'disp' must"),
                ({"sizes": [5, 4], "change_limits": {"disp=1,stress": 2}},
                 "parameter 'change_limits': the key 'disp=1,stress' holds"),
                ({"sizes": [5, 4], "change_limits": {" disp": 2}}, "parameter 'change_limits': the key ' disp' holds"),
                ({"sizes": [5, 4], "allow": {"disp": 1}}, "unknown parameter 'allow'"),     # round 2: the old name
                ({"auto": "true"}, "parameter 'auto' must be true or false"),
                ({"auto": 1}, "parameter 'auto' must be true or false"),
                ({"auto": True, "ratio": "1.5"}, "parameter 'ratio' must be a finite number"),
                ({"auto": True, "ratio": True}, "parameter 'ratio' must be a finite number"),
                ({"auto": True, "ratio": float("inf")}, "parameter 'ratio' must be a finite number"),
                ({"auto": True, "max_steps": 2.0}, "parameter 'max_steps' must be a positive whole number"),
                ({"auto": True, "max_steps": "2"}, "parameter 'max_steps' must be a positive whole number"),
                ({"auto": True, "max_steps": 0}, "parameter 'max_steps' must be a positive whole number"),
                ({"auto": True, "max_steps": True}, "parameter 'max_steps' must be a positive whole number"),
                ({"auto": True, "steps": 2}, "unknown parameter 'steps'")):
            with self.subTest(arguments=repr(arguments)[:60]):
                answer = self.refused(arguments, said)
                self.assertNotIn("study's own check", answer["summary"])
        self.nothing_happened()


# --------------------------------------------------------------------------- #
# P5: what needs the run reaches the pipeline
# --------------------------------------------------------------------------- #

class P5UnknownTagReachesThePipeline(_Tool):

    def test_a_tag_the_run_does_not_hold_is_the_study_s_refusal(self):
        project = self.base_tet()
        job = self.started(R_TET, {"sizes": TET_SIZES, "watch": ["disp:NOSUCH"]}, "tet:0")
        self.assertEqual(self.study_doors(), [["start-study", PROJECT, R_TET, "--sizes=10,5,2.5",
                                               "--watch=disp:NOSUCH", "--json"]])
        ended = self.ended(R_TET, job)
        self.assertEqual((ended["ok"], ended["status"], ended["exit_code"], ended["data"]["status"]),
                         (False, "error", 1, "refused"), ended)
        result = ended["data"]["result"]
        self.assertEqual((result["command"], result["status"], result["exit_code"]), ("converge", "refused", 1))
        self.assertIn(result["message"], ended["data"]["message"])
        twin_root = self.twin_root()
        twin = g652a.make_base(twin_root, R_TET)
        body = g652a.json_door(twin, R_TET, ["--sizes=10,5,2.5", "--watch=disp:NOSUCH"],
                               g652a.Standins((10.0, 5.0, 2.5)))
        self.assertEqual(body["status"], "refused")
        roots = (self.projects, twin_root)
        self.assertEqual(g652g.n1(result["message"], roots), g652g.n1(body["message"], roots))
        self.assertIn("the --watch tag 'NOSUCH' (in 'disp:NOSUCH') is not a tag of", result["message"])
        self.assertEqual(self.counts(project), [0, 0, 0, 0, 0])
        self.assertFalse(run_layout.study_manifest_file(self.run_dir).exists())
        self.assertFalse(os.path.lexists(run_layout.lock_file(self.run_dir)))


# --------------------------------------------------------------------------- #
# P6 and E4: the calls of before; none of sizes, watch and auto
# --------------------------------------------------------------------------- #

class P6TheCallsOfBefore(_Tool):

    def test_sizes_and_force_give_the_words_of_before(self):
        self.base_tet()
        seen = []

        def capture(argv, cwd, env, limit, stdin_data=None):
            seen.append(argv[2:])
            return 1, b"", b""

        for arguments, words in (
                ({"sizes": [5, 4]}, ["--sizes=5,4"]),
                ({"sizes": [5, 4], "force": True}, ["--sizes=5,4", "--force"]),
                ({"sizes": [3], "force": False}, ["--sizes=3"]),
                ({"sizes": [-4, 5]}, ["--sizes=-4,5"]),
                ({"sizes": [5, 4], "auto": False}, ["--sizes=5,4"])):     # a false flag gives no word
            with self.subTest(arguments=arguments), \
                    mock.patch.object(runner, "_start_and_wait", side_effect=capture):
                self.tool(TOOL, {"project": PROJECT, "run": R_TET, **arguments})
                self.assertEqual(seen[-1], ["start-study", PROJECT, R_TET, *words, "--json"])
        self.assertEqual(len(seen), 5)

    def test_the_new_words_in_the_order_of_the_template(self):
        self.base_tet()
        seen = []

        def capture(argv, cwd, env, limit, stdin_data=None):
            seen.append(argv[2:])
            return 1, b"", b""

        with mock.patch.object(runner, "_start_and_wait", side_effect=capture):
            self.tool(TOOL, {"project": PROJECT, "run": R_TET, "max_steps": 3, "ratio": 1.35, "auto": True,
                             "change_limits": {"stress": 4, "disp": 0.5}, "watch": ["uy:LOAD@4", "mises:SYM"]})
            self.tool(TOOL, {"project": PROJECT, "run": R_TET, "watch": ["mises:PRESS"]})
        self.assertEqual(seen, [["start-study", PROJECT, R_TET, "--watch=uy:LOAD@4,mises:SYM",
                                 "--allow=stress=4,disp=0.5", "--auto", "--ratio=1.35", "--max-steps=3", "--json"],
                                ["start-study", PROJECT, R_TET, "--watch=mises:PRESS", "--json"]])

    def test_none_of_sizes_watch_and_auto_is_the_command_s_usage_error(self):
        self.base_tet()
        for arguments in ({}, {"auto": False}, {"force": True}):
            with self.subTest(arguments=arguments):
                answer = self.tool(TOOL, {"project": PROJECT, "run": R_TET, **arguments}, "tet:0")
                self.assertEqual((answer["status"], answer["exit_code"], answer["data"]["status"]),
                                 ("error", 2, "usage_error"), answer)
                self.assertIn("fea start-study needs --sizes", answer["data"]["message"])
        self.assertEqual(self.study_doors(), [["start-study", PROJECT, R_TET, "--json"]] * 2
                         + [["start-study", PROJECT, R_TET, "--force", "--json"]])
        self.assertIsNone(run_job.read_record(self.run_dir))


# --------------------------------------------------------------------------- #
# P7 (E7, G6.23.2.a item 1): the ended line of an add-form job on a study made by --auto
# --------------------------------------------------------------------------- #

class P7AddFormEndedLine(_Tool):

    def screen_lines(self, run: str):
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects):
            state = cli.job_state(PROJECT, run)
            study, described = cli.job_study(PROJECT, run), cli.job_study_description(PROJECT, run)
            return state, described, cli.job_ended_lines(state, study, described=described)

    def test_an_add_form_job_through_the_tool_on_an_auto_study_gives_the_add_line(self):
        project = self.base_tet()
        # a finished study of three sizes (in this process, with the stand-ins of G6.5.2.a) ...
        body = g652a.json_door(project, R_TET, ["--sizes=10,5,2.5", "--watch=disp:LOAD"],
                               g652a.Standins((10.0, 5.0, 2.5)))
        self.assertEqual(body["status"], "ok", body["message"])
        # ... as --auto leaves it (its stored auto record)
        manifest_file = run_layout.study_manifest_file(self.run_dir)
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        manifest["auto"] = STORED_AUTO
        manifest_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        # the add form through the tool: watch alone
        job = self.started(R_TET, {"watch": ["mises:PRESS"]}, "tet:0")
        self.assertEqual(self.study_doors(), [["start-study", PROJECT, R_TET, "--watch=mises:PRESS", "--json"]])
        ended = self.ended(R_TET, job)
        self.assertEqual((ended["status"], ended["exit_code"], ended["data"]["status"]), ("ok", 0, "ok"), ended)
        result = ended["data"]["result"]
        self.assertIs(result["added_from_stored"], True)
        self.assertEqual(result["auto"], STORED_AUTO)                          # the stored record, kept
        self.assertEqual(self.counts(project), [0, 0, 0, 0, 0])               # nothing meshed or solved
        state, described, lines = self.screen_lines(R_TET)
        self.assertEqual(described, "adding mises:PRESS from the stored results")
        self.assertEqual(lines, [ADD_LINE])
        self.assertNotIn("settled at step", lines[0])
        # MUST FAIL (the fault of the parent): the stored auto alone gives the stop line of the
        # earlier --auto job, which an add-form job must never show
        self.assertIn("settled at step 3", cli._auto_ended_line(result, described))

    def test_the_add_line_of_a_study_without_auto_and_the_sizes_line_of_before(self):
        def lines(result, described):
            return cli.study_ended_lines({"status": "ended", "result": result, "message": ""}, "", described)

        added = {"status": "ok", "added_from_stored": True, "sizes": [6.0, 5.0, 4.0]}
        self.assertEqual(lines(added, "adding uy:LOAD from the stored results"),
                         ["Background study (adding uy:LOAD from the stored results) finished. Added from the "
                          "stored results of 3 sizes (6, 5, 4 mm); nothing was meshed or solved. Its verdict: "
                          "\"Check mesh convergence\"."])
        self.assertEqual(lines(dict(added, sizes=None), "adding uy:LOAD from the stored results"),
                         ["Background study (adding uy:LOAD from the stored results) finished. Added from the "
                          "stored results; nothing was meshed or solved. Its verdict: \"Check mesh convergence\"."])
        self.assertEqual(cli.study_ended_lines({"status": "ended", "result": {"status": "ok", "sizes": [5, 4]},
                                                "message": ""}, "5,4"),
                         ["Background study (sizes 5,4) finished: every size was solved and recorded. "
                          "Its verdict: \"Check mesh convergence\"."])


if __name__ == "__main__":
    unittest.main()
