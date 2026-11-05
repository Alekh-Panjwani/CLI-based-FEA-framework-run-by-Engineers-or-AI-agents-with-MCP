"""
The ccx pipes are decoded with errors="replace" on Windows only (W-048). On every
other platform the Popen call has no errors argument, so an undecodable byte still
raises UnicodeDecodeError (a loud stop, as before). A decodable stream gives the
same text either way. A real child process writes the bytes; only sys.platform is
mocked. Sandbox exercises of the branch, not Windows evidence.

Run with:
    python -m unittest tests.test_solver_pipe_decoding -v
"""

import os
import subprocess
import sys
import unittest
from unittest import mock

from solving import solve_runner

GOOD = "import sys; sys.stdout.buffer.write(b' *INFO ok\\n'); sys.stderr.buffer.write(b'warn\\n')"
BAD = "import sys; sys.stdout.buffer.write(b'name \\xff end\\n')"


def run(code, platform):
    with mock.patch.object(sys, "platform", platform):
        return solve_runner._run_with_elapsed_indicator(
            [sys.executable, "-c", code], cwd=".", env=dict(os.environ), quiet=True)


class PipeDecodingTests(unittest.TestCase):
    def test_a_decodable_stream_is_identical_on_both_platforms(self):
        a, b = run(GOOD, "darwin"), run(GOOD, "win32")
        self.assertEqual((a.stdout, a.stderr, a.returncode), (b.stdout, b.stderr, b.returncode))
        self.assertEqual(a.stdout.strip(), "*INFO ok")

    def test_win32_replaces_an_undecodable_byte(self):
        result = run(BAD, "win32")
        self.assertEqual(result.stdout, "name � end\n")

    def test_other_platforms_still_raise(self):
        for platform in ("darwin", "linux"):
            with self.subTest(platform=platform):
                with self.assertRaises(UnicodeDecodeError):
                    run(BAD, platform)

    def test_the_popen_call_has_no_errors_argument_off_windows(self):
        real = subprocess.Popen
        seen = {}

        def spy(*args, **kwargs):
            seen.update(kwargs)
            return real(*args, **kwargs)

        with mock.patch.object(subprocess, "Popen", spy):
            run(GOOD, "darwin")
        self.assertNotIn("errors", seen)
        with mock.patch.object(subprocess, "Popen", spy):
            run(GOOD, "win32")
        self.assertEqual(seen["errors"], "replace")


if __name__ == "__main__":
    unittest.main()
