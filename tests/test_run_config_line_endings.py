"""W-044: run_config.py is written as bytes (LF stays LF) by the three producers that used
text mode, and the edit-run trailer removal tolerates a CRLF file.

Windows text mode is simulated by patching Path.write_text to turn "\\n" into "\\r\\n". That
shows the code no longer goes through write_text; it does not show what Windows does
(SANDBOX-EXERCISED at most, not Windows verification).

Run with:
    python -m unittest tests.test_run_config_line_endings -v
"""

import copy
import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import cli
from core import run_layout
from tagging import config_patch, setup_config
from tests import _project_builder as builder
from tests._scripted import typed
from tests.test_edit_run_validation import BASE_CONFIG

NEW = {"material": "ss304",
       "constraints": [{"target": "FIXED_END", "dof": [1, 2, 3]}],
       "loads": [{"target": "LOAD_FACE", "type": "force", "vector": [0, -200, 0]}],
       "tags": {"new": {"faces": {"FIXED_END": [1], "LOAD_FACE": [2]}}}}
REPLICATE = {k: v for k, v in NEW.items() if k != "tags"}

MARKER = "# ANALYSIS (above) switches on large deflection for this run. Absent,"
TRAILER = [MARKER, "# it means the standard, geometrically linear analysis - see",
           "# solving/analysis_options.py."]


def windows_text_mode():
    """write_text as Windows text mode would do it: every "\\n" becomes "\\r\\n"."""
    real = Path.write_text

    def crlf(self, data, encoding=None, errors=None, newline=None):
        return real(self, data.replace("\n", "\r\n"), encoding=encoding, errors=errors, newline=newline)
    return mock.patch.object(Path, "write_text", crlf)


def source(eol):
    lines = ["MATERIAL = 'ss304'", "", *TRAILER, "", "X = 1"]
    return eol.join(lines) + eol


class CreateRunTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def create(self, project, config):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return setup_config.write_run_from_config(project, "first", copy.deepcopy(config))

    def test_new_tags_run_bytes_are_the_rendered_text_with_no_cr(self):
        project = builder.geometry_only(self.root, "g")
        expected = setup_config.render_from_config(project, "first", copy.deepcopy(NEW)).encode("utf-8")
        with windows_text_mode():
            path = self.create(project, NEW)
        data = path.read_bytes()
        self.assertEqual(data, expected)
        self.assertNotIn(b"\r", data)

    def test_replicated_tags_run_bytes_are_the_rendered_text_with_no_cr(self):
        project = builder.make_project(self.root, "g", previous_run="prev")
        expected = setup_config.render_from_config(project, "first", copy.deepcopy(REPLICATE)).encode("utf-8")
        with windows_text_mode():
            path = self.create(project, REPLICATE)
        self.assertEqual(path.read_bytes(), expected)
        self.assertNotIn(b"\r", path.read_bytes())

    def test_a_text_with_a_cr_is_written_untouched(self):
        # the new write never translates anything, whatever the text holds
        project = builder.make_project(self.root, "g", previous_run="prev")
        text = "MATERIAL = 'x'\r\n# a\rb\n"
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            path = setup_config._create_run(project, "first", text, "prev", None, None)
        self.assertEqual(path.read_bytes(), text.encode("utf-8"))


class TerminalCopyRunWriterTests(unittest.TestCase):
    def test_write_new_run_config_writes_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run_config.py"
            with windows_text_mode():
                cli._write_new_run_config(path, "A = 1\nB = 'é'\n")
            self.assertEqual(path.read_bytes(), "A = 1\nB = 'é'\n".encode("utf-8"))


class MenuCopyRunWriterTests(unittest.TestCase):
    def test_menu_copy_run_writes_run_config_without_cr(self):
        with tempfile.TemporaryDirectory() as tmp:
            projects = Path(tmp) / "projects"
            project_dir = projects / "proj"
            run_layout.run_root(project_dir, "r1").mkdir(parents=True)
            (project_dir / "project_config.py").write_text("PROJECT_NAME='proj'\n")
            source_cfg = run_layout.config_file(run_layout.run_root(project_dir, "r1"))
            source_cfg.write_text(BASE_CONFIG, encoding="utf-8")
            builder.install_tags(run_layout.run_root(project_dir, "r1"))
            with mock.patch.object(cli, "PROJECTS_DIR", projects), \
                    mock.patch.object(cli, "mesh_menu_run", lambda *a, **k: None), \
                    windows_text_mode(), typed("my_copy", "1", "-200", "5", "1"):
                cli.copy_run_menu("proj")
            data = run_layout.config_file(run_layout.run_root(project_dir, "my_copy")).read_bytes()
            self.assertIn(b"-200", data)
            self.assertNotIn(b"\r", data)


class TrailerRemovalTests(unittest.TestCase):
    def test_lf_file_unchanged_behaviour(self):
        self.assertEqual(config_patch._remove_analysis_trailer_comment(source("\n")),
                         "MATERIAL = 'ss304'\n\nX = 1\n")

    def test_crlf_file_has_its_trailer_removed(self):
        out = config_patch._remove_analysis_trailer_comment(source("\r\n"))
        self.assertNotIn("ANALYSIS (above)", out)
        self.assertEqual(out, "MATERIAL = 'ss304'\r\n\r\nX = 1\r\n")

    def test_a_lone_cr_marker_line_now_matches(self):
        # the one macOS-visible difference: splitlines() also splits on a lone CR, so a
        # hand-made file with "<marker>\r" now has the trailer removed (it was kept before).
        # The pipeline never writes such a file.
        text = "A = 1\n" + MARKER + "\r# it means\n# solving/analysis_options.py.\nB = 2\n"
        out = config_patch._remove_analysis_trailer_comment(text)
        self.assertNotIn("ANALYSIS (above)", out)

    def test_a_file_without_the_trailer_is_returned_as_it_was(self):
        for eol in ("\n", "\r\n"):
            text = "A = 1" + eol + "B = 2" + eol
            self.assertEqual(config_patch._remove_analysis_trailer_comment(text), text)


if __name__ == "__main__":
    unittest.main()
