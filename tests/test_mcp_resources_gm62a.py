"""GM.6.2.a: the MCP server offers the operator manual and the material library as resources, and
the prompt run_analysis.

No solver and no mesher is started by any test of this file. The doors:
- a REAL `python -m mcp_server` process over stdio (StdioSession of tests/_gm22b_fixture.py, used
  not copied), started IN a temporary copy of the pipeline folder (class OnACopy: the whole folder
  without .venv, .git, __pycache__ and tests) or in a copy of mcp_server/ ALONE (class NoManual: no
  manual, no cli.py). The copy of OnACopy holds a manual WRITTEN HERE (PARTS): the expected text of
  every resource is a literal of this file, never what the cutter under test returns.
- the raw JSON-RPC driver of tests/test_mcp_server_gm12c.py for what a process writes on its
  standard output (class StdoutIsTheProtocols).
- the functions of mcp_server.manual and the server object in process (class Cutter, class
  MaterialsRule, class ShippedManual).
"""

import asyncio
import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import anyio
from mcp.shared.exceptions import McpError
from pydantic import AnyUrl

from mcp_server import envelope, manual, server, tools
from tests import _gm12d_cases as cases
from tests import _gm22b_fixture as fixture
from tests import test_mcp_server_gm12c as gm12c     # its raw driver, used not copied

ROOT = Path(__file__).resolve().parent.parent
MANUAL_NAME = "OPERATOR_MANUAL_FOR_AI.md"
COPY_IGNORE = (".venv", ".git", "__pycache__", "tests")
ADDRESSES = ["fea://manual/preamble"] + [f"fea://manual/{k}" for k in range(1, 10)] + ["fea://materials"]
MANUAL_ADDRESSES = ADDRESSES[:10]
PROMPT = "run_analysis"
SIX = ["new_project", "setup_run", "mesh_run", "start_run", "run_status", "render_report"]
# The tools of the server, in the order of a listing (written here, read from no table).
TOOLS = ["server_info", "list_projects", "list_geometry", "find_entity", "presolve_check",
         "run_summary", "reaction", "project_status", "list_materials", "new_project", "setup_run",
         "mesh_run", "render_report", "start_run", "run_status", "stop_run", "copy_run", "rename_run",
         "rename_project", "edit_run", "untag", "start_convergence_study", "render_picture", "start_determinism_check"]
TITLES = ["Task index", "Command reference", "Config schemas", "Exit codes", "Refusals", "Limits",
          "Recovery", "Needs a human", "Feature entries"]
HEADING_8A = "### 8a. Ask the user, never guess"
TWO_HASHES = "#" + "# "        # what no error text may hold

# The manual of the copy: the preamble and the nine sections, each a literal. Joined = the file.
PASSAGE = HEADING_8A + "\n\n1. MARK_ASK the material, never a guess.\n2. The loads: size and direction (\u2192).\n\n"
PARTS = [
    "# A manual of the test\n\nMARK_PREAMBLE. A line with ## inside it is no heading.\n #  ## 1. not at the line start\n\n",
    "## 1. Task index\n\nMARK_ONE caf\u00e9.\n\n",
    "## 2. Command reference\n\nMARK_TWO.\n\n### 2b. Module doors\n\nMARK_DOORS.\n\n",
    "## 3. Config schemas\n\nMARK_THREE.\n\n",
    "## 4. Exit codes\n\nMARK_FOUR.\n\n",
    "## 5. Refusals\n\nMARK_FIVE.\n\n",
    "## 6. Limits\n\nMARK_SIX.\n\n",
    "## 7. Recovery\n\nMARK_SEVEN.\n\n",
    "## 8. Needs a human\n\nMARK_EIGHT.\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n" + PASSAGE,
    "## 9. Feature entries\n\nMARK_NINE, and no line end after this",
]
MARKS = ["MARK_PREAMBLE", "MARK_ONE", "MARK_TWO", "MARK_THREE", "MARK_FOUR", "MARK_FIVE", "MARK_SIX",
         "MARK_SEVEN", "MARK_EIGHT", "MARK_NINE", "MARK_DOORS", "MARK_ASK"]


class FX:
    """The module's fixture: an EMPTY workspace and a scratch folder (setUpModule)."""


def setUpModule():
    FX.tmp = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(FX.tmp.cleanup)
    FX.workspace = cases.new_workspace(FX.tmp.name)
    FX.scratch = Path(FX.tmp.name).resolve() / "scratch"
    FX.scratch.mkdir()


def write_manual(folder: Path, parts: list) -> None:
    (folder / MANUAL_NAME).write_bytes("".join(parts).encode("utf-8"))


class _Session(unittest.TestCase):
    """The calls of a client, each a plain blocking call on the class's stdio session."""
    maxDiff = None
    session = None

    @classmethod
    def open_session(cls, folder: Path, name: str) -> None:
        cls.session = fixture.StdioSession(FX.workspace, FX.scratch / f"{name}_stderr.txt", cwd=folder)
        cls.addClassCleanup(cls.session.close)

    def wait(self, coroutine):
        return self.session._wait(coroutine)

    def addresses(self) -> list:
        return [str(entry.uri) for entry in self.wait(self.session.session.list_resources()).resources]

    def read(self, address: str):
        """The ONE content of a read that succeeded."""
        contents = self.wait(self.session.session.read_resource(AnyUrl(address))).contents
        self.assertEqual(len(contents), 1, contents)
        self.assertEqual(str(contents[0].uri), address)
        return contents[0]

    def read_error(self, address: str) -> str:
        """The message of a read that is answered with a protocol error (a success FAILS the row)."""
        with self.assertRaises(McpError, msg=f"{address} was answered as a success") as caught:
            self.wait(self.session.session.read_resource(AnyUrl(address)))
        return caught.exception.error.message

    def prompt_text(self) -> str:
        result = self.wait(self.session.session.get_prompt(PROMPT))
        self.assertEqual(len(result.messages), 1, result.messages)
        self.assertEqual(result.messages[0].role, "user")
        self.assertEqual(result.messages[0].content.type, "text")
        return result.messages[0].content.text

    def prompt_error(self) -> str:
        with self.assertRaises(McpError, msg="the prompt was answered as a success") as caught:
            self.wait(self.session.session.get_prompt(PROMPT))
        return caught.exception.error.message

    def no_manual_text(self, message: str) -> None:
        for mark in MARKS:
            self.assertNotIn(mark, message)
        self.assertNotIn(TWO_HASHES, message)


class OnACopy(_Session):
    """T1, T2, T4, T5, T6 and rule A2 through ONE server process started in a copy of the pipeline
    folder. Each test writes the copy's manual into its OWN state at its start; the server is never
    started again, so every changed text a test reads was read from the file at that read."""

    @classmethod
    def setUpClass(cls):
        cls.copy = FX.scratch / "pipeline_copy"
        shutil.copytree(ROOT, cls.copy, ignore=shutil.ignore_patterns(*COPY_IGNORE))
        write_manual(cls.copy, PARTS)
        cls.library = cls.copy / "core" / "materials" / "library"
        cls.open_session(cls.copy, "on_a_copy")

    def setUp(self):
        write_manual(self.copy, PARTS)

    def test_t1_listing(self):
        self.assertEqual(self.addresses(), ADDRESSES)
        self.assertEqual(self.wait(self.session.session.list_resource_templates()).resourceTemplates, [])
        entries = self.wait(self.session.session.list_resources()).resources
        self.assertEqual([entry.name for entry in entries[1:10]],
                         [f"Operator manual, section {k}: {title}" for k, title in enumerate(TITLES, 1)])
        self.assertEqual([entry.mimeType for entry in entries], ["text/markdown"] * 10 + ["application/json"])
        prompts = self.wait(self.session.session.list_prompts()).prompts
        self.assertEqual([(entry.name, entry.arguments) for entry in prompts], [(PROMPT, [])])
        self.assertEqual([tool.name for tool in self.session.list_tools()], TOOLS)

    def test_t2_each_part_exactly_and_a_changed_file_without_restart(self):
        got = [self.read(address) for address in MANUAL_ADDRESSES]
        self.assertEqual([content.text for content in got], PARTS)
        self.assertEqual("".join(content.text for content in got).encode("utf-8"),
                         (self.copy / MANUAL_NAME).read_bytes())
        self.assertEqual({content.mimeType for content in got}, {"text/markdown"})
        changed = list(PARTS)
        changed[3] = "## 3. Config schemas\n\nMARK_THREE_CHANGED, a longer text than before.\n\n"
        write_manual(self.copy, changed)
        self.assertEqual(self.read("fea://manual/3").text, changed[3])
        self.assertEqual(self.read("fea://manual/4").text, PARTS[4])

    def test_t2_crlf_line_ends_are_kept(self):
        parts = [part.replace("\n", "\r\n") for part in PARTS]
        write_manual(self.copy, parts)
        self.assertEqual([self.read(address).text for address in MANUAL_ADDRESSES], parts)
        self.assertIn(parts[8][parts[8].index(HEADING_8A):], self.prompt_text())

    def test_t4_unknown_address(self):
        for address in ("fea://manual/10", "fea://manual/0", "fea://manual/", "fea://manual/2b",
                        "fea://manual/8a", "fea://manual", "fea://nothing", "fea://materials/ss304"):
            message = self.read_error(address)
            self.assertIn("Unknown resource", message)
            self.no_manual_text(message)

    def test_t4_heading_of_section_4_removed(self):
        parts = list(PARTS)
        parts[4] = "MARK_FOUR without its heading.\n\n"
        write_manual(self.copy, parts)
        message = self.read_error("fea://manual/4")
        self.assertIn("section 4", message)
        self.assertIn(MANUAL_NAME, message)
        self.no_manual_text(message)
        for index in (0, 1, 2, 5, 6, 7, 8, 9):
            self.assertEqual(self.read(MANUAL_ADDRESSES[index]).text, parts[index])
        self.assertEqual(self.read("fea://manual/3").text, parts[3] + parts[4])   # the lines now stand under 3
        self.assertIn(PASSAGE, self.prompt_text())

    def test_t4_heading_of_section_4_twice(self):
        write_manual(self.copy, PARTS[:5] + [PARTS[4]] + PARTS[5:])
        message = self.read_error("fea://manual/4")
        self.assertIn("section 4", message)
        self.assertIn("2 lines", message)
        self.no_manual_text(message)
        self.assertEqual(self.read("fea://manual/5").text, PARTS[5])

    def test_t4_not_utf8(self):
        (self.copy / MANUAL_NAME).write_bytes(b"# x\n\n## 1. Task index\n\nMARK_ONE \xff\xfe\n")
        message = self.read_error("fea://manual/1")
        self.assertIn(MANUAL_NAME, message)
        self.assertIn("UTF-8", message)
        self.no_manual_text(message)

    def test_t5_materials_equal_the_tool(self):
        content = self.read("fea://materials")
        self.assertEqual(content.mimeType, "application/json")
        data = json.loads(content.text, parse_constant=self.fail)
        result = self.session.call("list_materials", {})
        answer = result.structuredContent
        self.assertEqual(answer["status"], "ok", answer)
        self.assertEqual(data, answer["data"])
        self.assertEqual(data["status"], "ok")
        self.assertIsInstance(data["materials"], list)
        self.assertEqual(len(data["materials"]), len(list(self.library.glob("*.json"))))
        self.assertGreater(len(data["materials"]), 0)
        self.assertTrue(Path(data["library_dir"]).samefile(self.library), data["library_dir"])

    def test_a2_a_library_that_is_not_delivered_is_an_error(self):
        broken = self.library / "broken_text.json"
        broken.write_bytes(b"not json\n")
        self.addCleanup(broken.unlink)
        message = self.read_error("fea://materials")
        answer = self.session.call("list_materials", {}).structuredContent
        self.assertEqual(answer["status"], "error", answer)
        self.assertIsNone(answer["data"]["materials"])
        self.assertIn("status 'error'", message)
        self.assertIn(answer["summary"], message)
        self.assertNotIn('"materials"', message)
        self.assertNotIn("youngs_modulus", message)

    def test_t6_prompt(self):
        text = self.prompt_text()
        first = [text.index(name) for name in SIX]
        self.assertEqual(first, sorted(first), "the six tools are not named in their order")
        self.assertLess(first[-1], text.index(HEADING_8A))
        self.assertTrue(text.endswith(PASSAGE), text[-300:])
        self.assertEqual(text.count(HEADING_8A), 1)
        self.assertIn("Go on when", text)
        self.assertNotIn("MARK_EIGHT", text)          # the passage alone, not the rest of section 8
        self.assertNotIn("MARK_NINE", text)
        parts = list(PARTS)
        new_passage = HEADING_8A + "\n\n1. MARK_ASK_CHANGED the supports.\n"
        parts[8] = parts[8].replace(PASSAGE, new_passage)
        write_manual(self.copy, parts)
        changed = self.prompt_text()
        self.assertTrue(changed.endswith(new_passage), changed[-300:])
        self.assertNotIn("never a guess", changed)
        self.assertEqual(changed[:first[-1]], text[:first[-1]])      # the frame is fixed

    def test_t6_passage_ends_at_the_next_three_hash_heading(self):
        parts = list(PARTS)
        parts[8] = parts[8] + "### 8b. Another passage\n\nMARK_AFTER.\n\n"
        write_manual(self.copy, parts)
        text = self.prompt_text()
        self.assertTrue(text.endswith(PASSAGE), text[-300:])
        self.assertNotIn("MARK_AFTER", text)

    def test_t6_no_passage_twice_or_empty(self):
        cases_ = {
            "no line": PARTS[8].replace(HEADING_8A, "#### 8a. Ask the user, never guess"),
            "2 lines": PARTS[8] + PASSAGE,
            "no line of text below": PARTS[8].replace(PASSAGE, HEADING_8A + "\n\n"),
        }
        for words, eighth in cases_.items():
            parts = list(PARTS)
            parts[8] = eighth
            write_manual(self.copy, parts)
            message = self.prompt_error()
            self.assertIn("checklist", message)
            self.assertIn(words, message)
            self.assertIn(MANUAL_NAME, message)
            self.assertNotIn("Go on when", message)
            self.no_manual_text(message)
            self.assertEqual(self.read("fea://manual/9").text, PARTS[9])     # the resources stay


class NoManual(_Session):
    """T3: a server started in a copy of mcp_server/ ALONE (no manual, no cli.py, no library)."""

    @classmethod
    def setUpClass(cls):
        cls.copy = FX.scratch / "door_alone"
        shutil.copytree(ROOT / "mcp_server", cls.copy / "mcp_server",
                        ignore=shutil.ignore_patterns("__pycache__"))
        cls.open_session(cls.copy, "no_manual")

    def test_t3_starts_and_lists(self):
        self.assertFalse((self.copy / MANUAL_NAME).exists())
        self.assertEqual([tool.name for tool in self.session.list_tools()], TOOLS)
        self.assertEqual(self.addresses(), ADDRESSES)
        self.assertEqual([entry.name for entry in self.wait(self.session.session.list_prompts()).prompts],
                         [PROMPT])

    def test_t3_every_manual_read_names_the_file(self):
        for address in MANUAL_ADDRESSES:
            message = self.read_error(address)
            self.assertIn(MANUAL_NAME, message)
            self.assertIn("absent", message)
            self.assertIn(str(self.copy.resolve() / MANUAL_NAME), message)    # the COPY's own folder
            self.no_manual_text(message)
        shipped = (ROOT / MANUAL_NAME).read_text(encoding="utf-8").splitlines()
        self.assertNotIn(shipped[0], self.read_error("fea://manual/preamble"))

    def test_t3_prompt_is_an_error(self):
        message = self.prompt_error()
        self.assertIn(MANUAL_NAME, message)
        self.assertIn("absent", message)
        self.assertNotIn("Go on when", message)
        self.no_manual_text(message)

    def test_a2_materials_without_a_command_is_an_error(self):
        message = self.read_error("fea://materials")
        answer = self.session.call("list_materials", {}).structuredContent
        self.assertNotEqual(answer["status"], "ok", answer)
        self.assertIn(f"status {answer['status']!r}", message)


class StdoutIsTheProtocols(unittest.TestCase):
    """T7: what a server process writes on its standard output while resources and the prompt
    are read: JSON-RPC lines only, one per request, and the process ends with code 0."""

    def test_t7(self):
        copy = FX.scratch / "stdout_copy"
        shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns(*COPY_IGNORE))
        write_manual(copy, PARTS)
        requests = [("resources/list", {}), ("prompts/list", {}),
                    ("resources/read", {"uri": "fea://manual/preamble"}),
                    ("resources/read", {"uri": "fea://manual/4"}),
                    ("resources/read", {"uri": "fea://materials"}),
                    ("resources/read", {"uri": "fea://manual/10"}),
                    ("prompts/get", {"name": PROMPT})]
        with mock.patch.dict(os.environ, {"FEA_WORKSPACE": str(FX.workspace), "FEA_NO_GUI": "1"}):
            process = gm12c._Server([sys.executable, "-m", "mcp_server"], cwd=str(copy))
        try:
            process.handshake()
            answers = {}
            for number, (method, params) in enumerate(requests, 10):
                process.send({"jsonrpc": "2.0", "id": number, "method": method, "params": params})
                answer = process.recv()
                self.assertEqual(answer.get("id"), number, answer)
                answers[number] = answer
            code = process.finish()
        finally:
            process.kill()
        self.assertEqual(code, 0, process.err_lines[-20:])
        self.assertEqual(gm12c._nonjsonrpc(process.out_lines), [])
        self.assertEqual(len([line for line in process.out_lines if line.strip()]), 1 + len(requests))
        self.assertEqual(answers[12]["result"]["contents"][0]["text"], PARTS[0])
        self.assertEqual(answers[13]["result"]["contents"][0]["text"], PARTS[4])
        self.assertEqual(json.loads(answers[14]["result"]["contents"][0]["text"])["status"], "ok")
        self.assertIn("error", answers[15])
        self.assertNotIn("result", answers[15])
        self.assertTrue(answers[16]["result"]["messages"][0]["content"]["text"].endswith(PASSAGE))


class Cutter(unittest.TestCase):
    """mcp_server.manual in process, on texts written here."""

    def test_parts_join_to_the_text(self):
        text = "".join(PARTS)
        self.assertEqual(manual.preamble(text), PARTS[0])
        self.assertEqual([manual.section(text, k) for k in range(1, 10)], PARTS[1:])
        self.assertEqual(manual.checklist(text), PASSAGE)

    def test_a_number_is_matched_whole(self):
        text = "p\n## 10. Ten\nMARK_TEN\n## 1. One\nMARK_ONE\n## 11. Eleven\n"
        self.assertEqual(manual.section(text, 1), "## 1. One\nMARK_ONE\n")
        with self.assertRaises(manual.ManualError) as caught:
            manual.section("p\n## 10. Ten\nMARK_TEN\n## 1 One\n##1. One\n", 1)
        self.assertIn("section 1 ", str(caught.exception))
        self.assertNotIn(TWO_HASHES, str(caught.exception))

    def test_a_text_without_sections_is_all_preamble(self):
        self.assertEqual(manual.preamble("only this\n### 2b. x\n"), "only this\n### 2b. x\n")

    def test_root_seam_and_errors(self):
        folder = FX.scratch / "cutter"
        folder.mkdir()
        with self.assertRaises(manual.ManualError) as caught:
            manual.part(3, root=folder)
        self.assertIn("absent", str(caught.exception))
        (folder / MANUAL_NAME).mkdir()
        with self.assertRaises(manual.ManualError) as caught:
            manual.run_analysis_text(root=folder)
        self.assertIn("cannot be read", str(caught.exception))
        self.assertNotIn(TWO_HASHES, str(caught.exception))

    def test_frame_names_the_six_tools_in_order(self):
        self.assertEqual(list(manual.ANALYSIS_TOOLS), SIX)
        first = [manual.RUN_ANALYSIS_FRAME.index(name) for name in SIX]
        self.assertEqual(first, sorted(first))
        self.assertEqual(manual.RUN_ANALYSIS_FRAME.count("Go on when:") + manual.RUN_ANALYSIS_FRAME.count("Done when:"), 6)
        self.assertNotIn(HEADING_8A, manual.RUN_ANALYSIS_FRAME)


class MaterialsRule(unittest.TestCase):
    """Rules A1 and A2 on the server object in process; tools.call is replaced, no process runs."""

    def read(self, answer: dict, hold_limiter: bool = False, direct: bool = False):
        seen = {}

        def fake_call(tool, arguments, coverage_file=None):
            seen["call"] = (tool, arguments, coverage_file)
            seen["thread"] = threading.get_ident()
            return answer

        async def go():
            mcp = server.build_server()
            if direct:
                return await mcp.fea_materials_text()
            if not hold_limiter:
                return list(await mcp.read_resource("fea://materials"))[0].content
            limiter, holder = mcp.fea_call_limiter(), object()     # the holder stands for a tool call in flight
            limiter.acquire_on_behalf_of_nowait(holder)
            try:
                with anyio.move_on_after(0.5) as scope:
                    await mcp.fea_materials_text()
                seen["waited"] = scope.cancelled_caught and "call" not in seen
            finally:
                limiter.release_on_behalf_of(holder)
            return await mcp.fea_materials_text()

        with mock.patch.object(tools, "call", fake_call):
            text = asyncio.run(go())
        return text, seen

    def test_a1_worker_thread_and_the_tool_doors_limiter(self):
        data = {"status": "ok", "materials": [{"name": "m"}]}
        text, seen = self.read(envelope.build(envelope.OK, 0, "s", data, {}, "", ""))
        self.assertEqual(text, json.dumps(data))
        self.assertEqual(seen["call"], ("list_materials", {}, None))
        self.assertNotEqual(seen["thread"], threading.get_ident())
        text, seen = self.read(envelope.build(envelope.OK, 0, "s", data, {}, "", ""), hold_limiter=True)
        self.assertIs(seen["waited"], True, "the read did not wait for the limiter of the tool door")
        self.assertEqual(text, json.dumps(data))

    def test_a2_every_other_status_raises(self):
        answers = [envelope.refused("MARK_SUMMARY no workspace"),
                   envelope.build(envelope.ERROR, 1, "MARK_SUMMARY library", {"materials": None}, {}, "", "")]
        for answer in answers:
            with self.assertRaises(server.MaterialsNotRead) as caught:
                self.read(answer, direct=True)
            message = str(caught.exception)
            self.assertIn(f"status {answer['status']!r}", message)
            self.assertIn(answer["summary"], message)
            self.assertNotIn("{}", message)
            self.assertNotIn("null", message)


class ShippedManual(unittest.TestCase):
    """The words the code holds of the SHIPPED manual stand in it (the file read here, as it is)."""

    def test_titles_and_the_checklist_passage(self):
        text = (ROOT / MANUAL_NAME).read_bytes().decode("utf-8")
        self.assertEqual([(number, title) for number, title in manual.SECTIONS], list(enumerate(TITLES, 1)))
        headings = [line for line in text.split("\n") if line.startswith(TWO_HASHES)]
        self.assertEqual(headings, [f"## {number}. {title}" for number, title in manual.SECTIONS])
        parts = [manual.preamble(text)] + [manual.section(text, number) for number, _ in manual.SECTIONS]
        self.assertEqual("".join(parts), text)
        self.assertEqual(manual.CHECKLIST_HEADING, HEADING_8A)
        passage = manual.checklist(text)
        self.assertTrue(manual.section(text, 8).endswith(passage), "the passage is not the last part of section 8")
        self.assertGreater(len([line for line in passage.split("\n")[1:] if line.strip()]), 3)
        self.assertTrue(manual.run_analysis_text().endswith(passage))


if __name__ == "__main__":
    unittest.main()
