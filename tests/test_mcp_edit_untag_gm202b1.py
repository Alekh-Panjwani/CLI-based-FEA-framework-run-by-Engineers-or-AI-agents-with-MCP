"""GM.20.2.b1: `fea edit-run` and `fea untag` with --json, and the MCP tools edit_run and untag.

NO solver and NO mesher is started. The workspaces are the temporary folders of
tests/test_mcp_copy_rename_gm202a.py (hand-made runs: r1 holds a hand-made result file, h1 holds
tags and hand-made mesh files and no result). Rows:
  T1  each tool on a workspace leaves the same files as its terminal command on a twin workspace
      (names and sha256), and its answer names what changed (the REAL cli.py as a child);
  T3  edit_run changes the one value asked for: run_config.py differs in that line alone;
  T4  refused before launch (no process, nothing changed): the wrong form of each of the four new
      parameter types, an unlisted argument, `allow_stale_results` as an argument;
  T5  refused by the command, nothing changed: a run that holds results, a tag that is not there;
  T6  --json: stdout is exactly ONE JSON object at exit 0, at each refusal and on a fault that
      no rule names; one status word per outcome; without --json the texts are as before;
  T7  the tool table holds twenty-one tools with the server's own; the two write; the override
      word of edit-run stands in no argv template;
  T8  a run whose lock a LIVE stand-in holds: edit-run and untag answer `locked`, nothing changed.
The words a tool hands over and the envelope of each status word go through the FAKE child of
tests/test_mcp_mesh_report_gm32b.py.

Run with:
    python -m unittest tests.test_mcp_edit_untag_gm202b1 -v
"""

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import cli
from core import run_layout
from mcp_server import coverage, tools

from tests import test_mcp_copy_rename_gm202a as base
from tests import test_run_lock_gm42a as locks
from tests.test_mcp_mesh_report_gm32b import _Case as _FakeCase

PIPELINE = Path(__file__).resolve().parents[1]
PROJECT = base.PROJECT
tree = base.tree
EDIT_KEYS = ["command", "status", "exit_code", "project", "run", "config_path", "changes", "warning",
             "written", "stale_results", "message"]
UNTAG_KEYS = ["command", "status", "exit_code", "project", "run", "removed", "tags", "manifest_changed",
              "message"]
TWENTY = [*base.EIGHTEEN, "edit_run", "untag"]
AFTER = ["start_convergence_study",         # GM.20.2.b3 (tests/test_mcp_study_tool_gm202b3.py): listed after the twenty
         "render_picture",                  # GM.20.2.c1 (tests/test_picture_door_gm202c1.py)
         "start_determinism_check"]         # GM.20.2.c (tests/test_mcp_check_tool_gm202c.py)
OVERRIDE = "--allow-stale-results"


class _Workspace(base._Workspace):
    def config(self, run: str, ws=None) -> Path:
        project = (ws or self.ws) / "projects" / PROJECT
        return run_layout.config_file(run_layout.run_root(project, run))

    def manifest(self, run: str) -> Path:
        return run_layout.manifest_file(run_layout.run_root(self.project, run))

    def changed_lines(self, before: str, after: str) -> list:
        old, new = before.splitlines(), after.splitlines()
        self.assertEqual(len(old), len(new))
        return [(a, b) for a, b in zip(old, new) if a != b]


class T1Twins(_Workspace):
    def test_t1_t3_edit_run_leaves_what_the_terminal_command_leaves(self):
        other = self.twin()
        before = self.config("h1").read_text(encoding="utf-8")
        whole = tree(self.ws)
        done = self.terminal(other, "edit-run", PROJECT, "h1", "--force", "LOAD=-300")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        answer = self.tool("edit_run", {"project": PROJECT, "run": "h1", "force": {"tag": "LOAD", "value": -300}})
        self.assertEqual((answer["status"], answer["exit_code"], answer["data"]["status"]), ("ok", 0, "edited"), answer)
        self.assertEqual(tree(self.ws), tree(other))
        # T3: the one value asked for, and nothing else of the workspace
        after = self.config("h1").read_text(encoding="utf-8")
        lines = self.changed_lines(before, after)
        self.assertEqual(len(lines), 1, lines)
        self.assertIn("-250", lines[0][0])
        self.assertIn("-300", lines[0][1])
        key = str(self.config("h1").relative_to(self.ws))
        now = tree(self.ws)
        self.assertEqual({k: v for k, v in now.items() if k != key}, {k: v for k, v in whole.items() if k != key})
        data = answer["data"]
        self.assertEqual(list(data), EDIT_KEYS)
        self.assertEqual((data["project"], data["run"], data["config_path"], data["written"], data["stale_results"]),
                         (PROJECT, "h1", str(self.config("h1")), True, False))
        self.assertEqual(len(data["changes"]), 1)
        self.assertIn("-250 -> -300", data["changes"][0])
        self.assertEqual(answer["paths"], {"config_path": str(self.config("h1"))})

    def test_t1_edit_run_with_force_axis_and_validation_force_in_one_call(self):
        other = self.twin()
        done = self.terminal(other, "edit-run", PROJECT, "h1", "--force", "LOAD=-300.5", "--axis", "LOAD=z",
                             "--validation-force", "-300.5")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        answer = self.tool("edit_run", {"project": PROJECT, "run": "h1", "force": {"tag": "LOAD", "value": -300.5},
                                        "axis": {"tag": "LOAD", "axis": "z"}, "validation_force": -300.5})
        self.assertEqual((answer["status"], answer["data"]["status"]), ("ok", "edited"), answer)
        self.assertEqual(tree(self.ws), tree(other))
        self.assertEqual(len(answer["data"]["changes"]), 3, answer["data"]["changes"])
        # the same values again: nothing is written, status unchanged
        whole = tree(self.ws)
        again = self.tool("edit_run", {"project": PROJECT, "run": "h1", "force": {"tag": "LOAD", "value": -300.5}})
        self.assertEqual((again["status"], again["exit_code"], again["data"]["status"]), ("ok", 0, "unchanged"), again)
        self.assertEqual((again["data"]["changes"], again["data"]["written"]), ([], False))
        self.assertEqual(tree(self.ws), whole)

    def test_t1_untag_leaves_what_the_terminal_command_leaves(self):
        other = self.twin()
        whole = tree(self.ws)
        done = self.terminal(other, "untag", PROJECT, "LOAD_FACE", "--run", "h1")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        answer = self.tool("untag", {"project": PROJECT, "run": "h1", "tag": "LOAD_FACE"})
        self.assertEqual((answer["status"], answer["exit_code"], answer["data"]["status"]), ("ok", 0, "removed"), answer)
        self.assertEqual(tree(self.ws), tree(other))
        self.assertNotEqual(tree(self.ws), whole)
        data = answer["data"]
        self.assertEqual(list(data), UNTAG_KEYS)
        self.assertEqual((data["project"], data["run"], data["removed"], data["manifest_changed"]),
                         (PROJECT, "h1", ["LOAD_FACE"], True))
        self.assertNotIn("LOAD_FACE", data["tags"])
        self.assertEqual(sorted(json.loads(self.manifest("h1").read_text(encoding="utf-8"))["tags"]), data["tags"])
        # T5: the tag is not there any more
        whole = tree(self.ws)
        again = self.tool("untag", {"project": PROJECT, "run": "h1", "tag": "LOAD_FACE"})
        self.assertEqual((again["status"], again["exit_code"], again["data"]["status"]), ("error", 1, "unknown_tag"), again)
        self.assertEqual(again["data"]["tags"], data["tags"])
        self.assertEqual(tree(self.ws), whole)


class T5RefusedByTheCommand(_Workspace):
    def test_t5_the_tools_on_a_run_that_holds_results_and_the_other_refusals(self):
        whole = tree(self.ws)
        rows = (("edit_run", {"project": PROJECT, "run": "r1", "force": {"tag": "LOAD", "value": -300}}, "has_results"),
                ("untag", {"project": PROJECT, "run": "r1", "tag": "LOAD_FACE"}, "has_results"),
                ("untag", {"project": PROJECT, "run": "h1", "tag": "NOSUCHTAG"}, "unknown_tag"),
                ("edit_run", {"project": PROJECT, "run": "h1", "material": "no_such_material"}, "refused"),
                ("edit_run", {"project": PROJECT, "run": "h1", "force": {"tag": "FIXED", "value": 5}}, "refused"),
                ("edit_run", {"project": PROJECT, "run": "h1", "nlgeom": "off"}, "refused"))
        for name, arguments, word in rows:
            with self.subTest(tool=name, word=word, arguments=arguments):
                answer = self.tool(name, arguments)
                self.assertEqual((answer["status"], answer["ok"], answer["exit_code"]), ("error", False, 1), answer)
                self.assertEqual(answer["data"]["status"], word, answer)
                self.assertEqual(tree(self.ws), whole)
        answer = self.tool("edit_run", {"project": PROJECT, "run": "r1", "force": {"tag": "LOAD", "value": -300}})
        self.assertIn("copy-run", answer["data"]["message"])
        self.assertEqual((answer["data"]["written"], answer["data"]["changes"]), (False, []))


class T6OneObject(_Workspace):
    def test_t6_edit_run_one_object_on_every_path(self):
        whole = tree(self.ws)
        rows = ((("edit-run", PROJECT, "h1", "--force", "LOAD=-250"), "unchanged", 0),
                (("edit-run", PROJECT, "h1"), "unchanged", 0),
                (("edit-run", PROJECT, "r1", "--force", "LOAD=-300"), "has_results", 1),
                (("edit-run", PROJECT, "nosuchrun", "--force", "LOAD=-300"), "refused", 1),
                (("edit-run", PROJECT, "h1/x", "--force", "LOAD=-300"), "refused", 1),
                (("edit-run", PROJECT, "h1", "--force", "LOAD=abc"), "refused", 1),
                (("edit-run", PROJECT, "h1", "--force", "LOAD=nan"), "refused", 1),
                (("edit-run", PROJECT, "h1", "--axis", "LOAD=w"), "refused", 1),
                (("edit-run", PROJECT, "h1", "--bogus"), "usage_error", 2),
                (("edit-run", PROJECT, "h1", "--nlgeom", "maybe"), "usage_error", 2),
                (("edit-run", PROJECT), "usage_error", 2),
                (("edit-run", "bea", "h1"), "unknown_project", 1),
                (("edit-run", "nosuchproject", "h1"), "unknown_project", 1),
                (("edit-run",), "unknown_project", 1))
        for argv, word, code in rows:
            with self.subTest(argv=argv):
                body = self.body(*argv)
                self.assertEqual(list(body), EDIT_KEYS)
                self.assertEqual((body["status"], body["exit_code"]), (word, code), body)
                self.assertEqual((body["written"], body["changes"]), (False, []))
                self.assertEqual(tree(self.ws), whole)
        self.assertEqual(set(cli.EDIT_RUN_EXIT_CODES), {word for _, word, _ in rows} | {"edited", "locked", "error"})

    def test_t6_edit_run_edited_and_the_override_word_at_the_terminal_only(self):
        body = self.body("edit-run", PROJECT, "h1", "--validation-force=-300")
        self.assertEqual((body["status"], body["exit_code"], body["written"], body["stale_results"]),
                         ("edited", 0, True, False), body)
        self.assertEqual(body["changes"], ["Validation force: -250 -> -300"])
        # the terminal keeps its override; the body says that the results are stale
        body = self.body("edit-run", PROJECT, "r1", "--force", "LOAD=-300", OVERRIDE)
        self.assertEqual((body["status"], body["written"], body["stale_results"]), ("edited", True, True), body)
        self.assertIn("OLD values", body["message"])
        self.assertIsInstance(body["warning"], str)        # VALIDATION still says -250

    def test_t6_edit_run_a_write_that_fails_and_a_fault_no_rule_names(self):
        whole = tree(self.ws)
        with mock.patch.object(cli, "_write_config_atomically", side_effect=OSError("disk full")):
            body = self.body("edit-run", PROJECT, "h1", "--force", "LOAD=-300")
        self.assertEqual(list(body), EDIT_KEYS)
        self.assertEqual((body["status"], body["exit_code"], body["written"]), ("error", 1, False), body)
        self.assertIn("The original run_config.py is unchanged", body["message"])
        with mock.patch.object(cli, "_copy_run_edits", side_effect=RuntimeError("boom")):
            body = self.body("edit-run", PROJECT, "h1", "--force", "LOAD=-300")
            with self.assertRaises(RuntimeError):
                self.fea("edit-run", PROJECT, "h1", "--force", "LOAD=-300")      # without --json: raised as before
        self.assertEqual(list(body), EDIT_KEYS)
        self.assertEqual((body["status"], body["exit_code"], body["written"]), ("error", 1, False), body)
        self.assertTrue(body["message"].startswith("UNEXPECTED ERROR: RuntimeError: boom"), body["message"])
        self.assertIn("the original stands", body["message"])
        self.assertEqual(tree(self.ws), whole)

    def test_t6_untag_one_object_on_every_path(self):
        whole = tree(self.ws)
        rows = ((("untag", PROJECT, "--run", "h1"), "listed", 0),
                (("untag", PROJECT, "NOSUCHTAG", "--run", "h1"), "unknown_tag", 1),
                (("untag", PROJECT, "LOAD_FACE", "--run", "r1"), "has_results", 1),
                (("untag", PROJECT, "LOAD_FACE", "FIXED_END", "--run", "h1"), "refused", 1),     # every tag
                (("untag", PROJECT, "LOAD_FACE", "--run", "nosuchrun"), "refused", 1),
                (("untag", PROJECT, "LOAD_FACE"), "refused", 1),                             # no run named
                (("untag", PROJECT, "LOAD_FACE", "--run"), "usage_error", 1),
                (("untag", "bea", "LOAD_FACE", "--run", "h1"), "unknown_project", 1),
                (("untag",), "unknown_project", 1))
        for argv, word, code in rows:
            with self.subTest(argv=argv):
                body = self.body(*argv)
                self.assertEqual(list(body), UNTAG_KEYS)
                self.assertEqual((body["status"], body["exit_code"]), (word, code), body)
                self.assertEqual((body["removed"], body["manifest_changed"]), ([], False))
                self.assertEqual(tree(self.ws), whole)
        self.assertEqual(self.body("untag", PROJECT, "--run", "h1")["tags"], ["FIXED_END", "LOAD_FACE"])
        self.assertEqual(set(cli.UNTAG_EXIT_CODES), {word for _, word, _ in rows} | {"removed", "locked"})
        body = self.body("untag", PROJECT, "load_face", "--run", "h1")          # the command reads the name in upper case
        self.assertEqual((body["status"], body["exit_code"], body["removed"], body["tags"], body["manifest_changed"]),
                         ("removed", 0, ["LOAD_FACE"], ["FIXED_END"], True), body)

    def test_t6_untag_a_fault_no_rule_names_leaves_the_manifest_as_it_stood(self):
        from tagging import fingerprint
        whole = tree(self.ws)
        manifest = self.manifest("h1")
        original = manifest.read_bytes()

        def torn(path, *args, **kwargs):
            Path(path).write_text("{ torn", encoding="utf-8")
            raise RuntimeError("boom")

        with mock.patch.object(fingerprint, "save_manifest", side_effect=torn):
            body = self.body("untag", PROJECT, "LOAD_FACE", "--run", "h1")
            self.assertEqual(tree(self.ws), whole)            # put back before the body was written
            with self.assertRaises(RuntimeError):
                self.fea("untag", PROJECT, "LOAD_FACE", "--run", "h1")        # without --json: raised as before
        self.assertEqual(list(body), UNTAG_KEYS)
        self.assertEqual((body["status"], body["exit_code"], body["removed"], body["manifest_changed"]),
                         ("refused", 1, [], False), body)
        self.assertTrue(body["message"].startswith("UNEXPECTED ERROR: RuntimeError: boom"), body["message"])
        self.assertIn("nothing was changed", body["message"])
        self.assertEqual(manifest.read_bytes(), b"{ torn")       # the form without --json has no net: put back by hand
        manifest.write_bytes(original)
        self.assertEqual(tree(self.ws), whole)
        with mock.patch.object(cli.run_record, "target_run_dir", side_effect=RuntimeError("early")):
            body = self.body("untag", PROJECT, "LOAD_FACE", "--run", "h1")
        self.assertEqual((body["status"], body["manifest_changed"]), ("refused", False), body)
        self.assertEqual(tree(self.ws), whole)

    def test_t6_without_json_the_texts_and_codes_are_as_before(self):
        code, out = self.fea("edit-run", PROJECT, "r1", "--force", "LOAD=-300")
        self.assertEqual(code, 1)
        self.assertIn("has results/", out)
        self.assertIn("Nothing was written.", out)
        code, out = self.fea("edit-run", PROJECT, "h1", "--force", "LOAD=-300")
        self.assertEqual(code, 0)
        self.assertIn("run_config.py updated (mesh, manifest and record untouched).", out)
        self.assertFalse(out.lstrip().startswith("{"))
        code, out = self.fea("edit-run", PROJECT, "h1", "--bogus")
        self.assertEqual(code, 2)
        self.assertIn(cli.EDIT_RUN_USAGE, out)
        code, out = self.fea("untag", PROJECT, "--run", "h1")
        self.assertEqual(code, 0)
        self.assertIn("Remove one with:  fea untag", out)
        code, out = self.fea("untag", PROJECT, "NOSUCHTAG", "--run", "h1")
        self.assertEqual(code, 1)
        self.assertIn("No tag named NOSUCHTAG", out)
        code, out = self.fea("untag", PROJECT, "LOAD_FACE", "--run", "h1")
        self.assertEqual(code, 0)
        self.assertIn("Removed LOAD_FACE", out)
        self.assertIn("1 tag(s) remain: FIXED_END", out)


@unittest.skipIf(sys.platform == "win32", "the identity of a process is read with ps")
class T8Locked(_Workspace):
    def setUp(self):
        super().setUp()
        self.holder = locks.child("holder_main", str(run_layout.run_root(self.project, "h1")), "run")
        self.addCleanup(locks.end, self.holder)
        line = self.holder.stdout.readline()
        if line.strip() != "HELD":
            self.fail(f"the stand-in holder did not take the lock: {line!r} {self.holder.stderr.read()}")
        self.named = f"(process {self.holder.pid} on "
        self.before = tree(self.ws)

    def test_t8_edit_run_and_untag_answer_locked_at_the_terminal(self):
        for argv, keys in ((("edit-run", PROJECT, "h1", "--force", "LOAD=-300"), EDIT_KEYS),
                           (("untag", PROJECT, "LOAD_FACE", "--run", "h1"), UNTAG_KEYS)):
            with self.subTest(argv=argv):
                body = self.body(*argv)
                self.assertEqual(list(body), keys)
                self.assertEqual((body["status"], body["exit_code"]), ("locked", 1), body)
                self.assertIn(self.named, body["message"])
                self.assertEqual(tree(self.ws), self.before)
                code, out = self.fea(*argv)
                self.assertEqual(code, 1)
                self.assertIn(self.named, out)
                self.assertIn("Nothing was", out)
                self.assertEqual(tree(self.ws), self.before)

    def test_t8_the_two_tools_answer_locked(self):
        for name, arguments in (("edit_run", {"project": PROJECT, "run": "h1", "force": {"tag": "LOAD", "value": -300}}),
                                ("untag", {"project": PROJECT, "run": "h1", "tag": "LOAD_FACE"})):
            with self.subTest(tool=name):
                answer = self.tool(name, arguments)
                self.assertEqual((answer["status"], answer["exit_code"], answer["ok"]), ("error", 1, False), answer)
                self.assertEqual(answer["data"]["status"], "locked")
                self.assertIn(self.named, answer["data"]["message"])
                self.assertEqual(tree(self.ws), self.before)

    def test_t8_listing_the_tags_takes_no_lock_and_another_run_is_judged_by_its_own_state(self):
        body = self.body("untag", PROJECT, "--run", "h1")
        self.assertEqual((body["status"], body["tags"]), ("listed", ["FIXED_END", "LOAD_FACE"]), body)
        body = self.body("untag", PROJECT, "LOAD_FACE", "--run", "r1")
        self.assertEqual(body["status"], "has_results", body)


class T7ToolTable(unittest.TestCase):
    def test_t7_twenty_one_tools_with_the_server_s_own_and_the_two_write(self):
        table = tools.tool_table()
        self.assertEqual(list(table), TWENTY + AFTER)             # with server_info: twenty-three
        self.assertEqual(tools.TOOL_ORDER, tuple(TWENTY + AFTER))
        self.assertEqual(tools.WRITING_TOOLS[-5:-3], ("edit_run", "untag"))     # [-4:-2] before GM.20.2.c (start_determinism_check stands last)
        self.assertEqual([table[name]["command"] for name in TWENTY[-2:]], ["edit-run", "untag"])
        commands = coverage.load()
        for word in ("edit-run", "untag"):
            self.assertIs(commands[word]["writes"], True)
            self.assertEqual(commands[word]["argv"][0], word)
            self.assertEqual(commands[word]["argv"][-1], "--json")
        number = {"type": "number"}
        string = {"type": "string"}
        self.assertEqual(table["edit_run"]["inputSchema"], {
            "type": "object",
            "properties": {
                "project": string, "run": string,
                "force": {"type": "object", "properties": {"tag": string, "value": number},
                          "required": ["tag", "value"], "additionalProperties": False},
                "axis": {"type": "object", "properties": {"tag": string, "axis": {"type": "string", "enum": ["x", "y", "z"]}},
                         "required": ["tag", "axis"], "additionalProperties": False},
                "material": string, "nlgeom": {"type": "string", "enum": ["on", "off"]},
                "validation_force": number},
            "required": ["project", "run"], "additionalProperties": False})
        self.assertEqual(table["untag"]["inputSchema"], {
            "type": "object", "properties": {"project": string, "run": string, "tag": string},
            "required": ["project", "run", "tag"], "additionalProperties": False})
        # a schema handed out is never the table's own object
        table["edit_run"]["inputSchema"]["properties"]["force"]["properties"]["tag"]["type"] = "changed"
        self.assertEqual(tools.tool_table()["edit_run"]["inputSchema"]["properties"]["force"]["properties"]["tag"], string)
        for name in ("edit_run", "untag"):
            text = table[name]["description"]
            self.assertTrue(text.startswith("WRITES. "), name)
            self.assertIn("What it writes", text)
            self.assertNotIn("Read-only: the tool changes no file", text)
            self.assertIn("'locked'", text)
        self.assertIn("NEVER ON A RUN THAT HOLDS RESULTS", table["edit_run"]["description"])
        self.assertIn("copy_run", table["edit_run"]["description"])
        self.assertIn("a second tag is a second call", table["edit_run"]["description"])

    def test_t7_the_status_words_are_the_code_s_tables(self):
        commands = coverage.load()
        for word, codes, done in (("edit-run", cli.EDIT_RUN_EXIT_CODES, ["edited", "unchanged"]),
                                  ("untag", cli.UNTAG_EXIT_CODES, ["removed", "listed"])):
            with self.subTest(command=word):
                statuses = commands[word]["statuses"]
                self.assertEqual({w: s["exit_code"] for w, s in statuses.items()}, codes)
                self.assertEqual([w for w, s in statuses.items() if s["envelope"] == "ok"], done)
                self.assertEqual({s["envelope"] for s in statuses.values()}, {"ok", "error"})
        self.assertEqual(set(cli.UNTAG_EXIT_CODES.values()), {0, 1})          # untag has no exit code 2

    def test_t7_the_override_word_is_no_word_of_a_tool_and_the_deletes_get_no_tool(self):
        document = json.loads((PIPELINE / "mcp_server" / "coverage.json").read_text(encoding="utf-8"))
        for command, entry in document["runner"]["commands"].items():
            with self.subTest(command=command):
                self.assertNotIn("allow-stale", json.dumps(entry["argv"]))
                self.assertEqual([name for name in entry["parameters"] if "stale" in name or "allow" in name], [])
        self.assertIn(OVERRIDE, document["manifest_hand_options"]["reasons"]["edit-run"])
        excluded = document["manifest_commands"]["excluded"]
        for word in ("delete-run", "delete-study", "delete-project", "open-report"):
            with self.subTest(word=word):
                self.assertIn(word, excluded)
                self.assertNotIn(word, document["runner"]["commands"])
        for word in ("edit-run", "untag"):
            self.assertNotIn(word, excluded)
        self.assertNotIn("untag", document["manifest_commands"]["excluded_routes"])
        tools_of = [entry["tool"] for entry in document["runner"]["commands"].values()]
        for name in ("delete_run", "delete_study", "delete_project", "open_report"):
            self.assertNotIn(name, tools_of)
            self.assertNotIn(name, tools.DESCRIPTIONS)


def planned(command: str, status: str) -> dict:
    codes = {"edit-run": cli.EDIT_RUN_EXIT_CODES, "untag": cli.UNTAG_EXIT_CODES}[command]
    return {"command": command, "status": status, "exit_code": codes[status], "message": f"planned {status}"}


class FakeChildRows(_FakeCase):
    """The workspace of the fake door: project beam with the name-only runs r1 and h1."""

    def test_the_words_handed_to_the_child(self):
        base_args = {"project": "beam", "run": "r1"}
        edited = planned("edit-run", "edited")
        self.assertEqual(self.words("edit_run", base_args, edited), ["edit-run", "beam", "r1", "--json"])
        self.assertEqual(self.words("edit_run", dict(base_args, force={"tag": "LOAD", "value": -300.5},
                                                     axis={"tag": "LOAD", "axis": "z"}, material="ss304",
                                                     nlgeom="off", validation_force=-300), edited),
                         ["edit-run", "beam", "r1", "--force=LOAD=-300.5", "--axis=LOAD=z", "--material", "ss304",
                          "--nlgeom", "off", "--validation-force=-300", "--json"])
        # a whole number stays a whole number; a negative value is never a word of its own
        self.assertEqual(self.words("edit_run", dict(base_args, force={"tag": "load_2", "value": 7},
                                                     validation_force=-0.25), edited),
                         ["edit-run", "beam", "r1", "--force=load_2=7", "--validation-force=-0.25", "--json"])
        self.assertEqual(self.words("edit_run", dict(base_args, material="al_6061-t6.v2"), edited),
                         ["edit-run", "beam", "r1", "--material", "al_6061-t6.v2", "--json"])
        self.assertEqual(self.words("untag", dict(base_args, tag="LOAD"), planned("untag", "removed")),
                         ["untag", "beam", "LOAD", "--run", "r1", "--json"])

    def test_the_envelope_of_each_status(self):
        calls = {"edit-run": ("edit_run", {"project": "beam", "run": "r1", "nlgeom": "on"}),
                 "untag": ("untag", {"project": "beam", "run": "r1", "tag": "LOAD"})}
        commands = coverage.load()
        count = 0
        for command, (tool, arguments) in calls.items():
            for word, spec in commands[command]["statuses"].items():
                with self.subTest(tool=tool, status=word):
                    body = planned(command, word)
                    answer, seen = self.tool(tool, arguments, {"stdout": json.dumps(body) + "\n",
                                                               "code": body["exit_code"]})
                    self.assertIsNotNone(seen)
                    self.assertEqual((answer["status"], answer["exit_code"], answer["data"]),
                                     (spec["envelope"], body["exit_code"], body), answer)
                    self.assertEqual(answer["ok"], word in ("edited", "unchanged", "removed", "listed"))
                    count += 1
        self.assertEqual(count, 16)
        # a body whose word says done with another exit code is an error, never ok
        body = planned("untag", "removed")
        answer, _ = self.tool("untag", calls["untag"][1], {"stdout": json.dumps(body), "code": 1})
        self.assertEqual((answer["status"], answer["ok"]), ("error", False))

    def test_t4_refused_before_launch(self):
        edit = {"project": "beam", "run": "r1"}
        untag = {"project": "beam", "run": "r1", "tag": "LOAD"}
        before = locks.tree(self.workspace)
        inf, nan = float("inf"), float("nan")
        for value in ("LOAD=-300", ["LOAD", -300], {"tag": "LOAD"}, {"value": -300}, {"tag": "LOAD", "value": "-300"},
                      {"tag": "LOAD", "value": True}, {"tag": "LOAD", "value": inf}, {"tag": "LOAD", "value": nan},
                      {"tag": "LOAD", "value": None}, {"tag": "LO AD", "value": 1}, {"tag": "--x", "value": 1},
                      {"tag": "A=B", "value": 1}, {"tag": "", "value": 1}, {"tag": 5, "value": 1},
                      {"tag": "LOAD", "value": 1, "axis": "x"}, {"tag": "LOAD", "value": 10 ** 400}, None, 5, True):
            with self.subTest(force=value):
                self.refused("edit_run", dict(edit, force=value), "parameter 'force'")
        for value in ("LOAD=x", {"tag": "LOAD"}, {"tag": "LOAD", "axis": "w"}, {"tag": "LOAD", "axis": "X"},
                      {"tag": "LOAD", "axis": 1}, {"tag": "LOAD", "axis": "x", "value": 1}, {"tag": "L/D", "axis": "x"},
                      {"tag": "LOAD", "axis": "x y"}, None, ["LOAD", "x"]):
            with self.subTest(axis=value):
                self.refused("edit_run", dict(edit, axis=value), "parameter 'axis'")
        for value in ("-x", "--allow-stale-results", "a b", "", "a/b", "../x", ".hidden", "a\nb", 5, None, ["ss304"], True):
            with self.subTest(material=value):
                self.refused("edit_run", dict(edit, material=value), "parameter 'material'")
        for value in ("ON", "yes", True, 1, None, ""):
            with self.subTest(nlgeom=value):
                self.refused("edit_run", dict(edit, nlgeom=value), "parameter 'nlgeom'")
        for value in ("5", "-5", True, inf, -inf, nan, None, [5], {"value": 5}, 10 ** 400):
            with self.subTest(validation_force=value):
                self.refused("edit_run", dict(edit, validation_force=value), "parameter 'validation_force'")
        for value in ("", "a b", "../x", "A\nB", "-x", "A=B", 5, None, ["LOAD"], True):
            with self.subTest(tag=value):
                self.refused("untag", dict(untag, tag=value), "parameter 'tag'")
        for tool, args in (("edit_run", edit), ("untag", untag)):
            with self.subTest(tool=tool):
                self.refused(tool, dict(args, allow_stale_results=True), "unknown parameter 'allow_stale_results'")
                self.refused(tool, dict(args, **{"allow-stale-results": True}), "unknown parameter")
                self.refused(tool, dict(args, **{OVERRIDE: True}), "unknown parameter")
                self.refused(tool, dict(args, json=True), "unknown parameter 'json'")
                self.refused(tool, dict(args, new_run="c1"), "unknown parameter 'new_run'")
                self.refused(tool, dict(args, project="nosuchproject"))
                self.refused(tool, dict(args, project="../beam"))
                self.refused(tool, dict(args, run="nosuchrun"))
                self.refused(tool, dict(args, run="../r1"))
                self.refused(tool, {key: value for key, value in args.items() if key != "run"},
                             "required parameter 'run' is missing")
        self.refused("untag", {"project": "beam", "run": "r1"}, "required parameter 'tag' is missing")
        self.refused("untag", dict(untag, names=["LOAD", "FIXED"]), "unknown parameter 'names'")
        self.refused("edit_run", dict(edit, forces=[{"tag": "LOAD", "value": 1}]), "unknown parameter 'forces'")
        self.assertEqual(locks.tree(self.workspace), before)


if __name__ == "__main__":
    unittest.main()
