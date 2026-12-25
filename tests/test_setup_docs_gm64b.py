"""The set-up documents' part on connecting an AI program (MCP) stays true against the code.

Reads the four documents of docs/ and compares their words with cli.py and mcp_server: the command
and its option, the menu words, the shape of the example block, the mark on each client-program
line. In process only: no child process, no server, no mesher, no solver, nothing written.

Run with:
    python -m unittest tests.test_setup_docs_gm64b -v
"""

import contextlib
import io
import json
import re
import unittest
from pathlib import Path

import cli
from mcp_server import server as mcp_server_module

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
HUMAN_HEAD = "### Letting an AI program work the pipeline (MCP)"
AGENT_HEAD = "## Connecting an AI program (MCP)"
MARK = "from the program's documentation, read 2026-12-25; not run here"
STATUS = "tested here with the pipeline's own test client only"
COMMAND = "fea mcp --print-config"


def part(name: str, head: str) -> str:
    """The new part of one document: from its heading line up to the next `---` line or heading of
    the same or a higher level."""
    lines = (DOCS / name).read_text(encoding="utf-8").split("\n")
    starts = [i for i, line in enumerate(lines) if line.startswith(head)]
    if len(starts) != 1:
        raise AssertionError(f"{name}: {len(starts)} lines begin with {head!r}; exactly one is needed")
    level = len(head.split(" ")[0])
    out = [lines[starts[0]]]
    fenced = False
    for line in lines[starts[0] + 1:]:
        if line.startswith("```"):
            fenced = not fenced
        hashes = re.match(r"#+ ", line)
        if not fenced and (line == "---" or (hashes and len(hashes.group().strip()) <= level)):
            break
        out.append(line)
    return "\n".join(out)


PARTS = {"SETUP_HUMAN.md": HUMAN_HEAD, "SETUP_AGENT.md": AGENT_HEAD}


class SetupDocsMcp(unittest.TestCase):
    def parts(self):
        for name, head in PARTS.items():
            with self.subTest(document=name):
                yield name, part(name, head)

    def test_human_part_stands_under_everyday_use_and_no_heading_moved(self):
        heads = [line for line in (DOCS / "SETUP_HUMAN.md").read_text(encoding="utf-8").split("\n")
                 if line.startswith("## ") or line.startswith("### ")]
        self.assertEqual(heads[heads.index("## 5. Everyday use"):heads.index("## 6. When something goes wrong")],
                         ["## 5. Everyday use", "### Setting up a new part",
                          "### Changing the load, constraints, or material on an existing part",
                          "### Changing the mesh density", HUMAN_HEAD])
        steps = re.findall(r"^\*\*(\d)\. ", part("SETUP_HUMAN.md", HUMAN_HEAD), flags=re.M)
        self.assertEqual(steps, ["1", "2", "3", "4", "5"])

    def test_the_documented_command_exists_with_its_option(self):
        self.assertIn("--print-config", cli.MCP_USAGE)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.mcp_command(["--print-config"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out.getvalue()), cli.mcp_client_config())
        self.assertEqual(len(err.getvalue().strip().split("\n")), 1)
        for name, text in self.parts():
            self.assertIn(COMMAND, text)
        for name in ("SETUP_HUMAN_WINDOWS.md", "SETUP_AGENT_WINDOWS.md"):
            lines = [line for line in (DOCS / name).read_text(encoding="utf-8").split("\n") if "mcp" in line]
            self.assertEqual(len(lines), 1, name)
            self.assertIn("fea.bat mcp --print-config", lines[0])
            self.assertIn("ntested on Windows", lines[0])

    def test_the_menu_words_are_those_of_cli(self):
        source = (ROOT / "cli.py").read_text(encoding="utf-8")
        self.assertIn('headings={"__mcp__": "OTHERS"}', source)
        text = part("SETUP_HUMAN.md", HUMAN_HEAD)
        self.assertIn(f"`{cli.MCP_MENU_LABEL}`", text)
        self.assertIn("`OTHERS`", text)

    def test_the_example_block_has_the_shape_of_the_function(self):
        real = cli.mcp_client_config()
        entry = real["mcpServers"]["fea"]
        for name, text in self.parts():
            blocks = re.findall(r"```json\n(.*?)\n```", text, flags=re.S)
            self.assertEqual(len(blocks), 1)
            shown = json.loads(blocks[0])
            self.assertEqual(list(shown), list(real))
            self.assertEqual(list(shown["mcpServers"]), list(real["mcpServers"]))
            shown_entry = shown["mcpServers"]["fea"]
            self.assertEqual(list(shown_entry), list(entry))
            self.assertEqual(shown_entry["args"], entry["args"])
            self.assertEqual(list(shown_entry["env"]), [cli.workspace.ENV_VAR])
            self.assertLessEqual(set(entry["env"]), {cli.workspace.ENV_VAR, "CCX_PATH"})
            self.assertEqual(blocks[0], json.dumps(shown, indent=2))     # the form the command prints
            # placeholder paths, never this machine's
            self.assertTrue(shown_entry["command"].startswith("/path/to/"))
            self.assertTrue(shown_entry["env"][cli.workspace.ENV_VAR].startswith("/path/to/"))
            self.assertNotIn(str(ROOT), text)
            self.assertNotIn(str(Path.home()), text)
            self.assertIn("`CCX_PATH`", text)

    def test_every_client_program_line_carries_its_mark(self):
        for name, text in self.parts():
            lines = [line for line in text.split("\n") if "claude" in line.lower()]
            self.assertEqual(len(lines), 3)
            for line in lines:
                self.assertIn(MARK, line)
            self.assertIn("claude mcp add --env <KEY>=<value> --transport stdio <name> -- <command> [args...]",
                          text)
            self.assertIn("claude mcp add-json <name> '<json object with command, args, env>'", text)
            self.assertIn("~/Library/Application Support/Claude/claude_desktop_config.json", text)
            self.assertIn("%APPDATA%\\Claude\\claude_desktop_config.json", text)

    def test_the_status_line_and_no_claim_of_a_connected_program(self):
        for name, text in self.parts():
            flat = " ".join(text.split())
            self.assertIn(STATUS, flat)
            self.assertIn("No AI program was connected.", flat)
            self.assertIsNone(re.search(r"\b(\d+|twenty-one) tools\b", flat))

    def test_the_prompt_and_the_resources_are_those_of_the_server(self):
        for name, text in self.parts():
            self.assertIn(f"`{mcp_server_module.PROMPT_NAME}`", text)
            self.assertIn(f"`{mcp_server_module.MANUAL_ADDRESS}preamble`", text)
            self.assertIn(f"`{mcp_server_module.MANUAL_ADDRESS}1`", text)
            self.assertIn(f"`{mcp_server_module.MANUAL_ADDRESS}9`", text)
            self.assertIn(f"`{mcp_server_module.MATERIALS_ADDRESS}`", text)

    def test_the_exit_codes_of_the_agent_document_are_rows_of_the_manual(self):
        manual = (ROOT / "OPERATOR_MANUAL.md").read_text(encoding="utf-8")
        text = part("SETUP_AGENT.md", AGENT_HEAD)
        for code in ("0", "1", "2"):
            self.assertIn(f"| mcp | {code} | - |", manual)
            self.assertIn(f"- Exit code {code}:", text)


if __name__ == "__main__":
    unittest.main()