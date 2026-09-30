"""T02 - W-011: safe folder deletion (core.fs_safety.remove_tree).

On Windows the ORIGINAL problems are reproduced for real and shown to fail with a
plain shutil.rmtree (read-only file, file held open), and then remove_tree is
checked against the same situations. The simulated-lock checks run on every OS so
the script can be validated on a Mac first.
"""

import os
import shutil
import stat
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import IS_WINDOWS, Recorder  # noqa: E402

from core import fs_safety as fs  # noqa: E402
from core.logging_setup import PipelineError  # noqa: E402

rec = Recorder("t02_safe_delete", ["W-011"])


def make_tree(base, name="victim"):
    root = Path(base) / name
    (root / "a" / "b").mkdir(parents=True)
    (root / "c").mkdir()
    for rel in ("top.txt", "a/one.txt", "a/b/two.txt", "c/three.txt"):
        (root / rel).write_text("x", encoding="utf-8")
    return root


def attempt(fn):
    try:
        return fn(), None
    except PipelineError as exc:
        return None, str(exc)


def is_gone(path) -> bool:
    return not Path(path).exists()


def force_cleanup(base):
    """Test hygiene: make everything writable, then delete (never uses fs_safety)."""
    for dirpath, dirnames, filenames in os.walk(base):
        for entry in dirnames + filenames:
            try:
                os.chmod(os.path.join(dirpath, entry), stat.S_IRWXU)
            except OSError:
                pass
    shutil.rmtree(base, ignore_errors=True)


# ---- CONTROLS: the helpers must be able to fail
base = tempfile.mkdtemp(prefix="sd_")
rec.control("is_gone(): reports False for a folder that exists", is_gone(base) is False)
force_cleanup(base)
rec.control("is_gone(): reports True for a folder that does not exist", is_gone(base) is True)

# ---- 1 plain tree, in a parent whose name contains a space (like 'Calculix project')
base = Path(tempfile.mkdtemp(prefix="sd_")) / "Calculix project"
base.mkdir()
root = make_tree(base)
ret, err = attempt(lambda: fs.remove_tree(root, allowed_root=base))
rec.check("plain tree inside a folder with a space is deleted", err is None and is_gone(root) and ret == [], err or ret)
force_cleanup(base.parent)

# ---- 2 read-only file
base = tempfile.mkdtemp(prefix="sd_")
root = make_tree(base)
os.chmod(root / "a" / "one.txt", stat.S_IREAD)
if IS_WINDOWS:
    twin = make_tree(base, "twin")
    os.chmod(twin / "a" / "one.txt", stat.S_IREAD)
    plain_failed = False
    try:
        shutil.rmtree(twin)
    except OSError:
        plain_failed = True
    rec.check("PRECONDITION (Windows): plain shutil.rmtree FAILS on a read-only file - the original bug is real", plain_failed)
else:
    rec.info("plain rmtree on a read-only file [skipped: not Windows]", "on POSIX only a read-only FOLDER blocks; see below")
ret, err = attempt(lambda: fs.remove_tree(root))
rec.check("remove_tree deletes a tree containing a read-only file", err is None and is_gone(root) and ret == [], err or ret)
force_cleanup(base)

# ---- 3 a read-only folder holding files (blocks deletion on POSIX; may on Windows)
base = tempfile.mkdtemp(prefix="sd_")
root = make_tree(base)
os.chmod(root / "a" / "b", 0o555)
ret, err = attempt(lambda: fs.remove_tree(root))
rec.check("remove_tree deletes a tree containing a read-only folder", err is None and is_gone(root) and ret == [], err or ret)
force_cleanup(base)

# ---- 4 simulated lock (every OS): error names the file, the rest is deleted, retry works
base = tempfile.mkdtemp(prefix="sd_")
root = make_tree(base)
(root / "a" / "locked.dat").write_text("held", encoding="utf-8")
real_unlink = os.unlink


def fake_unlink(p, *args, **kwargs):
    if os.path.basename(str(p)) == "locked.dat":
        raise PermissionError(13, "simulated lock")
    return real_unlink(p, *args, **kwargs)


os.unlink = fake_unlink
try:
    ret, msg = attempt(lambda: fs.remove_tree(root))
finally:
    os.unlink = real_unlink
rec.check("simulated lock: remove_tree raises PipelineError", msg is not None, msg)
rec.check("simulated lock: the message names the locked file", msg is not None and "locked.dat" in msg, msg)
rec.check("simulated lock: the folder remains and only the locked file is left in it", root.exists() and not (root / "top.txt").exists() and (root / "a" / "locked.dat").exists())
ret, err = attempt(lambda: fs.remove_tree(root))
rec.check("simulated lock: repeating the delete after release succeeds", err is None and is_gone(root), err)
force_cleanup(base)

# ---- 5 REAL lock (Windows): a file held open by this process
if IS_WINDOWS:
    base = tempfile.mkdtemp(prefix="sd_")
    twin = make_tree(base, "twin")
    handle_t = open(twin / "a" / "locked.dat", "w", encoding="utf-8")
    plain_failed = False
    try:
        shutil.rmtree(twin)
    except OSError:
        plain_failed = True
    finally:
        handle_t.close()
    rec.check("PRECONDITION (Windows): plain shutil.rmtree FAILS on a file held open - the original bug is real", plain_failed)

    root = make_tree(base)
    handle = open(root / "a" / "locked.dat", "w", encoding="utf-8")
    try:
        ret, msg = attempt(lambda: fs.remove_tree(root))
        blocked_only = root.exists() and not (root / "top.txt").exists()
    finally:
        handle.close()
    rec.check("REAL lock: remove_tree raises PipelineError naming the held-open file", msg is not None and "locked.dat" in msg, msg)
    rec.check("REAL lock: folder remains, everything else was deleted", blocked_only)
    ret, err = attempt(lambda: fs.remove_tree(root))
    rec.check("REAL lock: after the handle is closed, repeating the delete succeeds", err is None and is_gone(root), err)

    root = make_tree(base)
    handle = open(root / "a" / "locked.dat", "w", encoding="utf-8")
    try:
        ret, err = attempt(lambda: fs.remove_tree(root, best_effort=True))
    finally:
        handle.close()
    rec.check("REAL lock + best_effort: no exception and the blocked path is returned", err is None and ret and any(str(p).endswith("locked.dat") for p in ret), (err, ret))
    force_cleanup(base)

    # process working directory inside the target (a terminal sitting in the folder)
    base = tempfile.mkdtemp(prefix="sd_")
    root = make_tree(base)
    old_cwd = os.getcwd()
    os.chdir(root / "a")
    try:
        try:
            ret, err = attempt(lambda: fs.remove_tree(root))
            raw_exc = None
        except Exception as exc:  # noqa: BLE001
            ret, err, raw_exc = None, None, repr(exc)
    finally:
        os.chdir(old_cwd)
    rec.check("cwd inside the target: never a raw exception (success or PipelineError only)", raw_exc is None, raw_exc)
    rec.info("cwd inside the target: outcome", "PipelineError: " + str(err)[:200] if err else ("deleted, gone=" + str(is_gone(root))))
    force_cleanup(base)
else:
    rec.info("REAL lock scenarios [skipped: not Windows]", "reproduced only on Windows")

# ---- 6 allowed_root guard (every OS)
base = tempfile.mkdtemp(prefix="sd_")
parent = Path(base) / "runs"
parent.mkdir()
inside = make_tree(parent, "run_01")
outside = make_tree(base, "other")
_, m1 = attempt(lambda: fs.remove_tree(parent, allowed_root=parent))
rec.check("guard: deleting the allowed root itself is refused", m1 is not None and parent.exists(), m1)
_, m2 = attempt(lambda: fs.remove_tree(outside, allowed_root=parent))
rec.check("guard: a folder outside the allowed root is refused and untouched", m2 is not None and outside.exists(), m2)
_, m3 = attempt(lambda: fs.remove_tree(parent / ".." / "other", allowed_root=parent))
rec.check("guard: a path climbing out with '..' is refused", m3 is not None and outside.exists(), m3)
ret, err = attempt(lambda: fs.remove_tree(inside, allowed_root=parent))
rec.check("guard: a folder inside the allowed root is deleted", err is None and is_gone(inside), err)
force_cleanup(base)

# ---- 7 symlink refusal (needs a privilege on Windows: recorded if unavailable)
base = tempfile.mkdtemp(prefix="sd_")
real = make_tree(base, "real")
link = Path(base) / "link"
try:
    os.symlink(real, link, target_is_directory=True)
    made = True
except (OSError, NotImplementedError) as exc:
    made = False
    rec.info("symlink refusal [skipped: could not create a symlink]", repr(exc))
if made:
    _, m = attempt(lambda: fs.remove_tree(link))
    rec.check("a symbolic link is refused and its target is untouched", m is not None and (real / "top.txt").exists(), m)
force_cleanup(base)

# ---- 8 warning text
w = fs.open_files_warning()
rec.check("warning text mentions Gmsh and ParaView and is ASCII", "Gmsh" in w and "ParaView" in w and all(ord(c) < 128 for c in w), w)

sys.exit(rec.finish())
