"""GM.15.1.a: one row for "`fea materials --json` creates no file" in the pipeline folder and in
the folder the command is started from.

The operator manual's cell for the command says that its code creates, changes or deletes no file.
This file holds ONE test: one call of the command as a real child process, taken between two
manifests of the pipeline folder and started from an empty working directory. ROOT is the tree this
file stands in, so a copy of the pipeline is read as the copy stands.

The call. A temporary folder, asserted to stand outside ROOT, holds `cwd/` (asserted empty before
the child starts) and beside it the workspace `ws/` with an empty `projects/`. The child is
`[sys.executable, ROOT/cli.py, "materials", "--json"]`, started by this test one time, with `cwd/`
as its working directory, stdin closed, stdout and stderr captured, and the environment of the test
process with PYTHONDONTWRITEBYTECODE=1, FEA_NO_GUI=1 and FEA_WORKSPACE = `ws/`. The wrapper `fea` is
not started.

The manifest (the function manifest of this file). ONE walk of ROOT that follows no link. Two
entries are left out, matched as the FIRST part of a name relative to ROOT and not as a text inside
a name: `.venv` and `.git` (`.gitignore` is walked). An entry the walk meets apart from these
stands in it under its name relative to ROOT: a file with (size, sha256 of its bytes); a folder with
the word "dir", whether or not it holds a file; a link with the word "link" and its target, which
is not read; an entry of another kind (a pipe, a socket) with the word "other", not read. No time
stamp is kept. Leaving out `.git` is a NAMED DEPARTURE from the letter of the leaf's done_test,
which names `.venv` alone: a git command of another process can write inside `.git` (its index),
and a red row must be the command's. Undo: take `.git` out of LEFT_OUT.

The assertions on the call, in this order; the listing of `cwd/` and the second manifest are taken
straight after the child ends, before the first of them.
(a) Four: the exit code of the child is 0; stdout is one JSON object as Python's json.loads reads
    it (the one reader one_object of this file, which ends in self.fail when it is not; it is not a
    strict reader: a bare NaN or Infinity word and a key given twice pass it, and
    tests/test_materials_json_gm22e.py has the strict one, STRICT);
    its `status` is "ok"; its `materials` is a
    list with at least one entry. Without (a), a call that fails before it does its work could
    leave both folders as they were, and the row would be green for the wrong reason.
(b) `cwd/` holds no entry (os.listdir, so a folder or a hidden file counts).
(c) The manifest after the call equals the manifest before it. The message gives the names added,
    taken away and changed, at most the first 20 of each.

Limits, each ONE sentence:
- The row holds one command and one call: `materials` with no option but `--json`, answered `ok`.
- The two entries `.venv` and `.git` of ROOT are not walked.
- A file written and taken away again inside the call is not seen.
- A write outside ROOT and outside the working directory (the home folder, the temporary folder,
  the workspace) is not seen by this row; for the workspace and the shipped library see
  tests/test_materials_json_gm22e.py, whose docstring names manifests of both around every call.
- The child runs with the byte-code cache switched off, so the row does not say that a normal call
  writes no `__pycache__` file (the manual: the cache is not the command's).
- A file written again with the same bytes, and a change of a time stamp alone or of a mode alone
  that leaves the entry readable, are not seen.
- A file that another process adds, takes away or writes with other bytes under ROOT, outside
  `.venv` and `.git`, between the two manifests turns the row red with no act of the command, and
  the message of (c) gives its name when it is among the first 20 of its kind.
- The row ends in an ERROR of the test, and not in a failed assertion, when the child runs longer
  than CHILD_TIMEOUT_S, and when an entry that one of the two walks has listed is gone, or cannot
  be read or listed, at the moment the walk comes to it.
"""

import hashlib
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# The two entries of ROOT that the manifest leaves out (matched as the first part of a name).
LEFT_OUT = (".venv", ".git")
WORDS = ["materials", "--json"]
# (c) names at most this many names of each kind (the plan of the leaf, D4).
NAMED = 20
# PROVISIONAL: the default limit that tests/_gm12d_cases.start gives a child; no measure behind it.
CHILD_TIMEOUT_S = 600
BLOCK = 1 << 20


def _raise(error):
    """os.walk skips a folder it cannot list unless it is told otherwise: the walk stops loudly."""
    raise error


def _file_entry(path: str) -> tuple:
    digest, size = hashlib.sha256(), 0
    with open(path, "rb") as handle:
        while True:
            block = handle.read(BLOCK)
            if not block:
                break
            size += len(block)
            digest.update(block)
    return (size, digest.hexdigest())


def manifest(root: Path) -> dict:
    """{name relative to root, with "/": entry} of one walk of root that follows no link and leaves
    out the entries of LEFT_OUT at the top of root. The entries: the module docstring."""
    top = str(root)
    found = {}
    for folder, dirs, files in os.walk(top, followlinks=False, onerror=_raise):
        if folder == top:
            dirs[:] = [name for name in dirs if name not in LEFT_OUT]
            files = [name for name in files if name not in LEFT_OUT]
        for name in sorted(dirs) + sorted(files):
            path = os.path.join(folder, name)
            key = Path(path).relative_to(top).as_posix()
            mode = os.lstat(path).st_mode
            if stat.S_ISLNK(mode):
                found[key] = ("link", os.readlink(path))
            elif stat.S_ISDIR(mode):
                found[key] = ("dir",)
            elif stat.S_ISREG(mode):
                found[key] = _file_entry(path)
            else:
                found[key] = ("other",)
    return found


def _first(names: list) -> str:
    more = f" and {len(names) - NAMED} more" if len(names) > NAMED else ""
    return f"{len(names)} {names[:NAMED]}{more}"


def _text(data: bytes) -> str:
    return data.decode("utf-8", errors="replace")


class MaterialsCreatesNoFile(unittest.TestCase):

    def one_object(self, stdout: bytes) -> dict:
        """The ONE reader of the child's stdout. It ends in self.fail when the bytes, decoded as
        UTF-8, are not read by json.loads as one JSON object (not a strict reader: the module
        docstring, (a)): a decode error, a JSON error and a RecursionError of the reading end
        there, not in an error of the test."""
        try:
            body = json.loads(stdout.decode("utf-8"))
        except (ValueError, RecursionError) as exc:    # a decode error and a JSON error are ValueErrors
            self.fail(f"(a) the stdout of `materials --json` was not read as one JSON object "
                      f"({type(exc).__name__}: {exc}); it holds {len(stdout)} byte(s) and starts: "
                      f"{_text(stdout[:300])!r}")
        if not isinstance(body, dict):
            self.fail(f"(a) the stdout of `materials --json` is JSON but no object: it is a "
                      f"{type(body).__name__}; it starts: {_text(stdout[:300])!r}")
        return body

    def test_materials_json_creates_no_file(self):
        with tempfile.TemporaryDirectory() as made:
            tmp = Path(made).resolve()
            self.assertTrue(ROOT != tmp and ROOT not in tmp.parents,
                            f"the temporary folder {tmp} is ROOT or stands inside ROOT {ROOT}: the "
                            f"row would walk its own scratch")
            cwd, workspace = tmp / "cwd", tmp / "ws"
            cwd.mkdir()
            (workspace / "projects").mkdir(parents=True)
            self.assertEqual(os.listdir(cwd), [],
                             "the working directory is not empty before the child starts")
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", FEA_NO_GUI="1",
                       FEA_WORKSPACE=str(workspace))
            command = [sys.executable, str(ROOT / "cli.py"), *WORDS]

            # Between the two manifests stand the ONE child and the listing of cwd/: no import and
            # no assertion (row G1 of the leaf's plan measures it on a copy with no byte-code cache).
            before = manifest(ROOT)
            done = subprocess.run(command, cwd=str(cwd), env=env, stdin=subprocess.DEVNULL,
                                  capture_output=True, timeout=CHILD_TIMEOUT_S)
            in_cwd = sorted(os.listdir(cwd))
            after = manifest(ROOT)

            # (a) the call delivered.
            self.assertEqual(done.returncode, 0,
                             f"(a) `materials --json` ended with exit code {done.returncode}, not 0. "
                             f"End of stderr: {_text(done.stderr[-1500:])!r}. "
                             f"Start of stdout: {_text(done.stdout[:300])!r}")
            body = self.one_object(done.stdout)
            self.assertEqual(body.get("status"), "ok",
                             f"(a) the status of the body is {body.get('status')!r}, not 'ok'; "
                             f"its message: {body.get('message')!r}")
            materials = body.get("materials")
            self.assertTrue(isinstance(materials, list) and len(materials) >= 1,
                            f"(a) `materials` of the body is no list with at least one entry: "
                            f"{materials!r}")

            # (b) the folder the command was started from.
            self.assertEqual(in_cwd, [],
                             f"(b) the working directory of the child holds {len(in_cwd)} "
                             f"entr(y/ies) after the call: {in_cwd}")

            # (c) the pipeline folder.
            added = sorted(set(after) - set(before))
            taken_away = sorted(set(before) - set(after))
            changed = sorted(name for name in set(before) & set(after) if before[name] != after[name])
            self.assertEqual(len(added) + len(taken_away) + len(changed), 0,
                             f"(c) the manifest of {ROOT} (without {' and '.join(LEFT_OUT)}) is not "
                             f"the same after the call ({len(before)} entries before, {len(after)} "
                             f"after). Added: {_first(added)}. Taken away: {_first(taken_away)}. "
                             f"Changed: {_first(changed)}.")


if __name__ == "__main__":
    unittest.main()
