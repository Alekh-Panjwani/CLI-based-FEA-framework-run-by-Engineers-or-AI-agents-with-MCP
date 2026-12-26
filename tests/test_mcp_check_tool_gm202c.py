"""
GM.20.2.c: the solver determinism check through the MCP door. The tool start_determinism_check is
a thin wrapper of `fea start-check <project> <run> [--threads N] [--trials N] --json`; the check is
followed with the EXISTING tool run_status and ended with the EXISTING tool stop_run.

Every row goes through mcp_server.tools.call. NO SOLVER is started: the door process of a call is a
small script (in the place of cli.py, through runner.default_root) that runs the REAL cli.main with
the job's command replaced by the stand-in of tests/test_check_job_gm202c4.py (FAIL CLOSED: with no
mode word the job's command ends with exit code 9 and starts nothing).
What no test here reaches: the real check and the real solver inside a job started by the tool, and
a real `python -m mcp_server` (the Tester's rows).

Run with:
    python -m unittest tests.test_mcp_check_tool_gm202c -v
"""

import json
import os
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

from core import job_json, run_job
from mcp_server import coverage, runner, tools
from tests import test_check_job_gm202c4 as check
from tests import test_run_job_gm42b as job

TOOL = "start_determinism_check"
NAMES = {"project": "beamcopy", "run": "r1"}
MODE_ENV = "FEA_GM202C_STANDIN_MODE"        # read by the stand-in door of THIS file only
SHIM = ("import sys, os\n"
        "sys.path.insert(0, {pipeline!r})\n"
        "os.chdir({pipeline!r})\n"
        "from tests import test_mcp_check_tool_gm202c as t\n"
        "sys.exit(t.shim_door(sys.argv[1:]))\n")


def shim_door(argv: list) -> int:
    """The door process of ONE tool call: the real cli.main; only the job's command is replaced."""
    import cli
    mode = os.environ.get(MODE_ENV, "")
    with open(Path(os.environ["FEA_WORKSPACE"]) / "doors.log", "a", encoding="utf-8") as log:
        log.write(json.dumps(argv) + "\n")

    def closed(words):
        return [sys.executable, "-c", "import sys; sys.exit(9)"]

    command = check.standin_command(mode, cli.PROJECTS_DIR) if mode else closed
    with mock.patch.object(run_job, "job_command", command):
        return cli.main(argv)


class ToolCalls(job._Base):
    def setUp(self):
        super().setUp()
        check.solver_input(self.run_dir)
        self.door = self.workspace / "door"
        self.door.mkdir()
        (self.door / runner.CLI_SCRIPT_NAME).write_text(SHIM.format(pipeline=str(job.PIPELINE)), encoding="utf-8")

    def tool(self, name: str, arguments: dict, mode: str = "") -> dict:
        environ = {"FEA_WORKSPACE": str(self.workspace), MODE_ENV: mode}
        with mock.patch.dict(os.environ, environ), \
                mock.patch.object(runner, "default_root", return_value=self.door):
            answer = tools.call(name, arguments)
        json.dumps(answer, allow_nan=False)
        record = run_job.read_record(self.run_dir)
        if record is not None and record["pid"] not in self.groups:
            self.groups.append(record["pid"])
        return answer

    def doors(self) -> list:
        log = self.workspace / "doors.log"
        return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.is_file() else []

    def ended_answer(self) -> dict:
        deadline = time.monotonic() + job.LIMIT
        while True:
            answer = self.tool("run_status", NAMES)
            if answer["data"].get("status") != "running" or time.monotonic() > deadline:
                return answer
            time.sleep(0.1)

    def test_argv_of_each_form_of_the_parameters(self):
        rows = [({}, []),
                ({"threads": 1}, ["--threads", "1"]),
                ({"trials": 1}, ["--trials", "1"]),
                ({"trials": 2, "threads": 1}, ["--threads", "1", "--trials", "2"])]
        for extra, words in rows:
            answer = self.tool(TOOL, {**NAMES, **extra}, "deterministic")
            self.assertEqual((answer["status"], answer["exit_code"], answer["data"]["status"]),
                             ("ok", 0, "started"), answer)
            self.assertEqual(answer["data"]["command"], "start-check")
            self.assertRegex(answer["data"]["job"], runner.JOB_ID)
            self.assertEqual(self.doors()[-1], ["start-check", "beamcopy", "r1", *words, "--json"])
            self.ended_answer()

    def test_refused_before_any_process(self):
        with mock.patch.object(runner, "_start_and_wait") as launch:
            for name in ("threads", "trials"):
                for value in (0, -1, "2", True, False, 1.5, None):
                    answer = self.tool(TOOL, {**NAMES, name: value}, "deterministic")
                    self.assertEqual((answer["status"], answer["exit_code"], answer["data"]),
                                     ("refused", None, {}), (name, value))
                    self.assertIn(f"parameter '{name}' must be a positive whole number", answer["summary"])
            for name in ("sweep", "unpinned", "job", "force"):
                answer = self.tool(TOOL, {**NAMES, name: True}, "deterministic")
                self.assertEqual(answer["status"], "refused", name)
                self.assertIn(f"unknown parameter {name!r}", answer["summary"])
        self.assertEqual(launch.call_count, 0)
        self.assertEqual(self.doors(), [])
        self.assertIsNone(run_job.read_record(self.run_dir))

    def test_threads_above_the_setting_is_the_command_s_refusal(self):
        above = check.pipeline_config.CCX_NUM_THREADS + 1
        answer = self.tool(TOOL, {**NAMES, "threads": above}, "deterministic")
        self.assertEqual((answer["status"], answer["exit_code"], answer["data"]["status"]),
                         ("error", 2, "usage_error"), answer)
        self.assertIn("CCX_NUM_THREADS", answer["data"]["message"])
        self.assertIsNone(run_job.read_record(self.run_dir))

    def test_run_status_of_an_ended_check(self):
        rows = {"deterministic": ("ok", 0), "not_compared": ("ok", 0), "non_deterministic": ("untrusted", 2),
                "error": ("error", 1)}
        for mode, (status, code) in rows.items():
            started = self.tool(TOOL, NAMES, mode)
            self.assertEqual(started["data"]["status"], "started", started)
            answer = self.ended_answer()
            self.assertEqual((answer["status"], answer["exit_code"], answer["data"]["status"]),
                             (status, code, mode), answer)
            self.assertEqual(answer["data"]["result"], check.standin_body(mode))

    def test_unsolved_run(self):
        (check.run_layout.raw_dir(self.run_dir) / "job.inp").unlink()
        answer = self.tool(TOOL, NAMES, "deterministic")
        self.assertEqual((answer["status"], answer["exit_code"], answer["data"]["status"]),
                         ("error", 1, "error"), answer)
        self.assertIn("solved first", answer["data"]["message"])
        self.assertIsNone(run_job.read_record(self.run_dir))


    def test_run_whose_last_solve_did_not_complete(self):
        # the solver input of the ended solve is there (setUp); the marker tells
        marker = check.run_layout.solve_failed_file(check.run_layout.results_dir(self.run_dir))
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text("not completed\n", encoding="utf-8")
        before = sorted(str(p) for p in self.run_dir.rglob("*"))
        with mock.patch.object(run_job.run_lock, "take", side_effect=AssertionError("lock")):
            body = run_job.start(self.run_dir.parent.parent, "r1", [], kind=run_job.KIND_CHECK)
        self.assertEqual(body["status"], "error", body)      # no lock was asked for
        answer = self.tool(TOOL, NAMES, "deterministic")
        self.assertEqual((answer["status"], answer["exit_code"], answer["data"]["status"]),
                         ("error", 1, "error"), answer)
        self.assertIn("its last solve did not complete; solve it first", answer["data"]["message"])
        self.assertIsNone(run_job.read_record(self.run_dir))
        self.assertEqual(sorted(str(p) for p in self.run_dir.rglob("*")), before)


class Listing(unittest.TestCase):
    def test_listing_schema_writing_tuple_and_table(self):
        table = tools.tool_table()
        self.assertEqual(list(table)[-1], TOOL)
        self.assertEqual((tools.TOOL_ORDER[-1], tools.WRITING_TOOLS[-1]), (TOOL, TOOL))
        self.assertEqual(table[TOOL]["command"], "start-check")
        self.assertEqual(table[TOOL]["inputSchema"], {
            "type": "object",
            "properties": {"project": {"type": "string"}, "run": {"type": "string"},
                           "threads": {"type": "integer"}, "trials": {"type": "integer"}},
            "required": ["project", "run"], "additionalProperties": False})
        entry = coverage.load()["start-check"]
        self.assertEqual({word: spec["exit_code"] for word, spec in entry["statuses"].items()},
                         dict(job_json.START_CHECK_EXIT_CODES))
        self.assertEqual({word for word, spec in entry["statuses"].items() if spec["envelope"] == "ok"},
                         {job_json.STARTED})

    def test_the_description_is_an_instruction_for_an_agent(self):
        text = tools.DESCRIPTIONS[TOOL]
        self.assertTrue(text.startswith("WRITES. "))
        for words in ("REPEATABILITY ONLY", "SOLVED first", "left out = 6", "not_compared", "non_deterministic",
                      "'untrusted'", "no unpinned run", "fea check --sweep", "NO MEMORY OR TIME LIMIT",
                      "NO RESOURCE CHECK", "NOTHING about determinism", "run_status", "stop_run",
                      "ONE background job per run and ONE per workspace", "REPLACED", "What it writes"):
            self.assertIn(words, text)
        for name, description in tools.DESCRIPTIONS.items():
            self.assertNotIn("no tool starts one", description, name)


if __name__ == "__main__":
    unittest.main()
