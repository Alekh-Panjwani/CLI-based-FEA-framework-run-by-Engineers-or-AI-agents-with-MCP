"""W-045: on Windows ParaView is also looked for under %ProgramFiles% and
%LOCALAPPDATA%\\Programs. The platform and the environment are passed in, so these run on any
machine; they are SANDBOX-EXERCISED at most, not Windows verification.

Run with:
    python -m unittest tests.test_paraview_windows_roots -v
"""

import unittest
from pathlib import Path
from unittest import mock

from viewing import paraview_launcher as pl


def _find(platform, environ, glob_applications=None):
    return pl.find_paraview(platform=platform, environ=environ, which=lambda name: None,
                            realpath=lambda p: p, home=Path("/home/u"),
                            glob_applications=glob_applications)


class RootsTests(unittest.TestCase):
    def test_default_root_alone_when_no_variable_is_set(self):
        self.assertEqual(pl._windows_roots({}), [r"C:\Program Files"])

    def test_variables_add_roots_in_order(self):
        env = {"ProgramFiles": r"D:\Programs Here", "LOCALAPPDATA": r"C:\Users\u\AppData\Local"}
        self.assertEqual(pl._windows_roots(env),
                         [r"C:\Program Files", r"D:\Programs Here", r"C:\Users\u\AppData\Local\Programs"])

    def test_a_repeat_is_listed_once_whatever_the_case(self):
        self.assertEqual(pl._windows_roots({"ProgramFiles": r"c:\program files"}), [r"C:\Program Files"])

    def test_empty_variable_is_skipped_not_turned_into_a_path(self):
        self.assertEqual(pl._windows_roots({"ProgramFiles": "", "LOCALAPPDATA": ""}), [r"C:\Program Files"])


class SearchTests(unittest.TestCase):
    ENV = {"ProgramFiles": r"D:\Apps", "LOCALAPPDATA": r"C:\Users\u\AppData\Local"}

    def test_every_root_is_globbed_and_the_newest_wins(self):
        seen = []

        def fake_glob(self_path, pattern):
            seen.append(str(self_path))
            if "Local" in str(self_path):
                return [Path(r"C:\Users\u\AppData\Local\Programs\ParaView 6.0.0\bin\paraview.exe")]
            return []

        with mock.patch.object(Path, "glob", fake_glob):
            found = _find("win32", self.ENV)
        self.assertEqual(found[1], "exe")
        self.assertIn("ParaView 6.0.0", str(found[0]))
        self.assertEqual(len(seen), 3)

    def test_not_found_lists_every_folder_and_still_says_program_files(self):
        with mock.patch.object(Path, "glob", lambda self_path, pattern: []):
            with self.assertRaises(pl.ParaViewNotFound) as ctx:
                _find("win32", self.ENV)
        text = str(ctx.exception)
        for part in ("Program Files", r"D:\Apps", r"AppData\Local\Programs", pl.ENV_VARIABLE):
            self.assertIn(part, text)

    def test_not_found_without_variables_names_only_program_files(self):
        with mock.patch.object(Path, "glob", lambda self_path, pattern: []):
            with self.assertRaises(pl.ParaViewNotFound) as ctx:
                _find("win32", {})
        self.assertIn(r"C:\Program Files\ParaView*\bin\paraview.exe", str(ctx.exception))
        self.assertNotIn("Programs\\", str(ctx.exception))
        self.assertNotIn("None", str(ctx.exception))

    def test_macos_and_linux_do_not_look_at_windows_roots(self):
        glob = mock.Mock(side_effect=AssertionError("no Windows glob off Windows"))
        with mock.patch.object(Path, "glob", glob):
            for platform, expected in (("darwin", "/Applications/ParaView*.app"), ("linux", "PATH")):
                with self.subTest(platform=platform), self.assertRaises(pl.ParaViewNotFound) as ctx:
                    _find(platform, self.ENV, glob_applications=lambda: [])
                self.assertIn(expected, str(ctx.exception))
                self.assertNotIn("AppData", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
