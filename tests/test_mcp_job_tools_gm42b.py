"""GM.4.2.b, case B7: the MCP tools start_run, run_status and stop_run.

NO solver and NO mesher is started, and no job: the tool rows go through mcp_server.tools.call
with the FAKE child of tests/test_mcp_mesh_report_gm32b.py in place of cli.py (a script that
records its words and prints the planned body); one row starts the REAL cli.py for
`run-status` on a name-only run that has no job. The commands themselves, with stand-in jobs,
are tests/test_run_job_gm42b.py.

Run with:
    python -m unittest tests.test_mcp_job_tools_gm42b -v
"""

import os
import unittest
from unittest import mock

from core import job_json, run_job
from mcp_server import coverage, runner, tools

from tests.test_mcp_mesh_report_gm32b import _Case

JOB = "job-20261225-173000-0a1b2c"
FIFTEEN = ["list_projects", "list_geometry", "find_entity", "presolve_check", "run_summary", "reaction",
           "project_status", "list_materials", "new_project", "setup_run", "mesh_run", "render_report",
           "start_run", "run_status", "stop_run"]
WITH_JOB = {"type": "object",
            "properties": {"project": {"type": "string"}, "run": {"type": "string"}, "job": {"type": "string"}},
            "required": ["project", "run"], "additionalProperties": False}


def body(command: str, status: str, **more) -> dict:
    return job_json.build_body(command, status, f"planned {status}", project="beam", run="r1", **more)


class B7ToolTable(_Case):
    def test_b7_sixteen_tools_with_the_server_s_own_and_two_of_the_three_write(self):
        table = tools.tool_table()
        later = ["copy_run", "rename_run", "rename_project",                 # GM.20.2.a (tests/test_mcp_copy_rename_gm202a.py)
                 "edit_run", "untag",                                         # GM.20.2.b1 (tests/test_mcp_edit_untag_gm202b1.py)
                 "start_convergence_study",                                   # GM.20.2.b3 (tests/test_mcp_study_tool_gm202b3.py)
                 "render_picture",                                            # GM.20.2.c1 (tests/test_picture_door_gm202c1.py)
                 "start_determinism_check"]                                   # GM.20.2.c (tests/test_mcp_check_tool_gm202c.py)
        self.assertEqual(list(table), FIFTEEN + later)            # with server_info: twenty-three
        self.assertEqual(tools.TOOL_ORDER, tuple(FIFTEEN + later))
        self.assertEqual(tools.WRITING_TOOLS, ("new_project", "setup_run", "mesh_run", "render_report",
                                               "start_run", "stop_run", *later))
        self.assertEqual([table[name]["command"] for name in FIFTEEN[-3:]],
                         ["start-run", "run-status", "stop-run"])
        commands = coverage.load()
        self.assertEqual([commands[word]["writes"] for word in ("start-run", "run-status", "stop-run")],
                         [True, False, True])
        self.assertIsNone(commands["run"]["tool"])                # `fea run` waits: it keeps no tool
        self.assertEqual(table["start_run"]["inputSchema"], {
            "type": "object", "properties": {"project": {"type": "string"}, "run": {"type": "string"}},
            "required": ["project", "run"], "additionalProperties": False})
        self.assertEqual(table["run_status"]["inputSchema"], WITH_JOB)
        self.assertEqual(table["stop_run"]["inputSchema"], WITH_JOB)
        for name in ("start_run", "stop_run"):
            self.assertTrue(table[name]["description"].startswith("WRITES. "))
            self.assertIn("What it writes", table[name]["description"])
            self.assertNotIn("Read-only: the tool changes no file", table[name]["description"])
        self.assertIn("Read-only: the tool changes no file", table["run_status"]["description"])
        self.assertIn("exit_code 4", table["run_status"]["description"])

    def test_b7_the_statuses_of_the_table_are_the_tables_of_the_commands(self):
        commands = coverage.load()
        for word, codes in job_json.CODES_OF.items():
            with self.subTest(command=word):
                self.assertEqual({w: s["exit_code"] for w, s in commands[word]["statuses"].items()}, codes)
        status = commands["run-status"]["statuses"]
        self.assertEqual(status["running"], {"exit_code": 4, "envelope": "ok"})
        self.assertEqual([w for w, s in status.items() if s["envelope"] == "ok"], ["running", "ok", "deterministic", "not_compared"])
        self.assertEqual((status["untrusted"]["envelope"], status["resource_stop"]["envelope"]),
                         ("untrusted", "resource_stop"))
        self.assertEqual([w for w, s in commands["start-run"]["statuses"].items() if s["envelope"] == "ok"],
                         ["started"])
        self.assertEqual([w for w, s in commands["stop-run"]["statuses"].items() if s["envelope"] == "ok"],
                         ["stopped"])

    def test_b7_the_job_id_rule_of_the_door_is_the_command_s(self):
        self.assertEqual(runner.JOB_ID.pattern, run_job.JOB_ID.pattern)
        self.assertIsNotNone(runner.JOB_ID.fullmatch(run_job.new_job_id()))


class B7Words(_Case):
    def test_b7_the_words_handed_to_the_child(self):
        self.assertEqual(self.words("start_run", {"project": "beam", "run": "r1"},
                                    body("start-run", "started", job=JOB)),
                         ["start-run", "beam", "r1", "--json"])
        self.assertEqual(self.words("run_status", {"project": "beam", "run": "r1", "job": JOB},
                                    body("run-status", "ok")),
                         ["run-status", "beam", "r1", "--job", JOB, "--json"])
        self.assertEqual(self.words("run_status", {"project": "beam", "run": "r1"}, body("run-status", "ok")),
                         ["run-status", "beam", "r1", "--json"])
        self.assertEqual(self.words("stop_run", {"project": "beam", "run": "r1"}, body("stop-run", "stopped")),
                         ["stop-run", "beam", "r1", "--json"])
        self.assertEqual(self.words("stop_run", {"project": "beam", "run": "r1", "job": JOB},
                                    body("stop-run", "stopped")),
                         ["stop-run", "beam", "r1", "--job", JOB, "--json"])

    def test_b7_the_envelope_of_each_status(self):
        rows = (("start_run", "start-run", "started", "ok"), ("start_run", "start-run", "locked", "error"),
                ("start_run", "start-run", "busy", "error"), ("start_run", "start-run", "study_child", "error"),
                ("run_status", "run-status", "running", "ok"),
                ("run_status", "run-status", "ok", "ok"), ("run_status", "run-status", "untrusted", "untrusted"),
                ("run_status", "run-status", "resource_stop", "resource_stop"),
                ("run_status", "run-status", "error", "error"), ("run_status", "run-status", "lost", "error"),
                ("run_status", "run-status", "stopped", "error"), ("run_status", "run-status", "no_job", "error"),
                ("run_status", "run-status", "other_job", "error"), ("stop_run", "stop-run", "stopped", "ok"),
                ("stop_run", "stop-run", "not_running", "error"))
        for tool, command, word, envelope_word in rows:
            with self.subTest(tool=tool, status=word):
                planned = body(command, word)
                answer, seen = self.tool(tool, {"project": "beam", "run": "r1"},
                                         {"stdout": job_json.dumps(planned), "code": planned["exit_code"]})
                self.assertIsNotNone(seen)
                self.assertEqual((answer["status"], answer["exit_code"], answer["data"]),
                                 (envelope_word, planned["exit_code"], planned), answer)
                self.assertEqual(answer["ok"], envelope_word == "ok")
                self.assertIn(f"planned {word}", answer["summary"])   # the message stands in the summary
        running = body("run-status", "running")
        self.assertEqual(running["exit_code"], 4)

    def test_round2_the_texts_of_the_job_tools(self):
        """Work review C-32 and C-33: no job tool offers the study-child form; start_run names the
        status word of its refusal; the texts say that a job may be one the caller did not start,
        and when not to stop it."""
        for name in ("start_run", "run_status", "stop_run"):
            text = tools.DESCRIPTIONS[name]
            self.assertNotIn("<study child>", text)
            self.assertIn("never to a convergence-study child", text)
            self.assertIn("did not start" if name != "stop_run" else "did NOT start", text)
        self.assertIn("'study_child'", tools.DESCRIPTIONS["start_run"])
        self.assertIn("do NOT end it with stop_run to make room", tools.DESCRIPTIONS["start_run"])
        self.assertIn("WHEN NOT TO STOP", tools.DESCRIPTIONS["stop_run"])
        self.assertIn("Pass job whenever you have it", tools.DESCRIPTIONS["run_status"])
        self.assertIn("<study child>", tools.DESCRIPTIONS["mesh_run"])      # the other tools keep the form
        self.assertIn("you did not start", run_job.NOT_YOURS_LINE)

    def test_b7_a_running_body_with_exit_code_0_is_an_error_never_ok(self):
        planned = body("run-status", "running")
        answer, _ = self.tool("run_status", {"project": "beam", "run": "r1"},
                              {"stdout": job_json.dumps(planned), "code": 0})
        self.assertEqual((answer["status"], answer["ok"]), ("error", False))

    def test_b7_refused_before_launch(self):
        base = {"project": "beam", "run": "r1"}
        for job in ("../x", "job-1", "job-20261225-173000-0A1B2C", "", 5, None, ["job"], "--json"):
            with self.subTest(job=job):
                self.refused("run_status", dict(base, job=job), "parameter 'job' must be a job id")
                self.refused("stop_run", dict(base, job=job), "parameter 'job' must be a job id")
        self.refused("start_run", dict(base, job=JOB), "unknown parameter 'job'")
        for tool in ("start_run", "run_status", "stop_run"):
            with self.subTest(tool=tool):
                self.refused(tool, dict(base, accept_resource_risk=True), "unknown parameter 'accept_resource_risk'")
                self.refused(tool, dict(base, verbose=True), "unknown parameter 'verbose'")
                self.refused(tool, {"project": "beam"}, "required parameter 'run' is missing")
                self.refused(tool, {"project": "beam", "run": "nosuchrun"})
                self.refused(tool, {"project": "nosuchproject", "run": "r1"})

    def test_b7_the_override_word_is_no_word_of_a_tool(self):
        commands = coverage.load()
        for word in ("start-run", "run-status", "stop-run"):
            text = repr(commands[word]["argv"]) + repr(sorted(commands[word]["parameters"]))
            self.assertNotIn("accept", text)
            self.assertNotIn("risk", text)


class B7RealDoor(_Case):
    def test_b7_run_status_through_the_real_cli_on_a_run_without_a_job(self):
        with mock.patch.dict(os.environ, {"FEA_WORKSPACE": str(self.workspace)}):
            answer = tools.call("run_status", {"project": "beam", "run": "r1"})
        self.assertEqual((answer["status"], answer["exit_code"]), ("error", 1), answer)
        self.assertEqual((answer["data"]["command"], answer["data"]["status"], answer["data"]["job"]),
                         ("run-status", "no_job", None))
        self.assertEqual(tuple(answer["data"]), job_json.KEYS)
        with mock.patch.dict(os.environ, {"FEA_WORKSPACE": str(self.workspace)}):
            stopped = tools.call("stop_run", {"project": "beam", "run": "r1"})
        self.assertEqual((stopped["status"], stopped["data"]["status"]), ("error", "no_job"))


if __name__ == "__main__":
    unittest.main()
