"""
Skip conditions for tests that need POSIX file semantics. Every condition is False on macOS and
Linux, so no test is skipped there; on Windows they skip a test whose premise does not exist
(a symbolic link needs a privilege; os.chmod cannot make a file unreadable or keep a 0o640 mode).
"""

import os
import sys
import tempfile
import unittest

# WINDOWS-UNTESTED [W-053]: on Windows os.chmod(path, 0) does not make a file unreadable and only the read-only flag of a mode survives (so a 0o640 mode is not kept); the condition is sys.platform == "win32" and is False on macOS and Linux | RISK: LOW | VERIFY: when the tests/ suite is first run on a real Windows machine, confirm the chmod-based tests report as skipped there, not failed, and that no test is skipped on macOS or Linux
POSIX_MODES_ABSENT = sys.platform == "win32"


def _symlinks_unavailable() -> bool:
    # WINDOWS-UNTESTED [W-053]: os.symlink needs the symlink privilege on Windows (Developer Mode or administrator) and raises OSError or NotImplementedError without it, so the probe tries one in a temporary folder; on macOS and Linux the probe succeeds and nothing is skipped | RISK: LOW | VERIFY: on a real Windows machine without the privilege the symlink-based tests report as skipped, with the privilege they run and pass
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            target = os.path.join(tmp, "target")
            os.mkdir(target)
            os.symlink(target, os.path.join(tmp, "link"), target_is_directory=True)
        return False
    except (OSError, NotImplementedError):
        return True


SYMLINKS_UNAVAILABLE = _symlinks_unavailable()

skip_without_symlinks = unittest.skipIf(SYMLINKS_UNAVAILABLE, "symbolic links need a privilege that is missing here")
skip_without_posix_modes = unittest.skipIf(POSIX_MODES_ABSENT, "chmod semantics differ on Windows")
