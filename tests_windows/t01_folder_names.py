"""T01 - W-013 / W-014: folder-name rules against the real file system.

Ground truth on Windows (NTFS): every name our rules ACCEPT must create exactly
one real folder with exactly that name; the forbidden characters our rules REJECT
must really be refused (or silently altered) by Windows. Reserved device names are
only RECORDED per OS (the first CI run showed Windows Server 2025 refuses just NUL). Checks that need
Windows behaviour are skipped elsewhere (INFO) so this script can be validated on
a Mac first.
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import IS_WINDOWS, Recorder  # noqa: E402

from core.names import check_directory_name, check_project_name_input  # noqa: E402
from tagging.fingerprint import normalise_name  # noqa: E402

rec = Recorder("t01_folder_names", ["W-013", "W-014"])


def creates_single_folder(name: str) -> bool:
    """True iff mkdir of `name` yields exactly one directory with exactly that name."""
    parent = Path(tempfile.mkdtemp(prefix="nm_"))
    try:
        try:
            os.mkdir(parent / name)
        except (OSError, ValueError):
            pass
        return os.listdir(parent) == [name] and (parent / name).is_dir()
    finally:
        shutil.rmtree(parent, ignore_errors=True)


def safe(validator, name: str) -> bool:
    """A validator is SAFE for `name` if it rejects it or the OS really creates it."""
    return validator(name) is not None or creates_single_folder(name)


# ---- CONTROLS: the helpers must be able to fail (on every OS)
rec.control("helper: a nested path with a missing parent is NOT a single folder", creates_single_folder("a/b") is False)
rec.control("helper: an empty name is NOT a single folder", creates_single_folder("") is False)
rec.control("helper: an ordinary name IS a single folder", creates_single_folder("ok_name") is True)
rec.control("safe(): a validator that accepts everything is caught on 'a/b'", safe(lambda n: None, "a/b") is False)

# ---- CHECKS (every OS): every accepted name creates a real folder
ACCEPTED = ["run_01", "my_first_run", "bend_01", "A", "9lives", "_x", "a-b", "Run_01", "a" * 40,
            "con1", "console", "com10", "lpt", "nully", "name_check_tmp"]
for name in ACCEPTED:
    rec.guard(
        "accepted by our rules and really created: " + name[:20] + ("..." if len(name) > 20 else ""),
        lambda n=name: (check_directory_name(n) is None and creates_single_folder(n), "validator=" + str(check_directory_name(n))),
    )

# ---- CHECKS (Windows only): the OS agrees with what we reject
FORBIDDEN = list('<>:"/\\|?*')
for ch in FORBIDDEN:
    name = "a" + ch + "b"
    rec.windows_guard(
        "Windows refuses (and we reject) the character " + ascii(ch),
        lambda n=name: (check_directory_name(n) is not None and not creates_single_folder(n), ""),
    )
for name in ["x.", "x "]:
    rec.windows_guard(
        "Windows silently alters a trailing dot/space (and we reject): " + ascii(name),
        lambda n=name: (check_directory_name(n) is not None and not creates_single_folder(n), ""),
    )
# Reserved device names. First CI run (Windows Server 2025, build 26100): Windows refused only
# NUL and created real folders for the others, so the OS outcome is RECORDED, not asserted.
# What is asserted is our own rule: every reserved name is rejected (portable, conservative).
RESERVED = ["con", "prn", "aux", "nul", "com1", "com9", "lpt1", "lpt9", "CON", "Nul", "com0", "lpt0", "COM0", "LPT0"]
for name in RESERVED:
    rec.check("our rule rejects the reserved device name: " + name, check_directory_name(name) is not None)
for name in RESERVED:
    rec.info("reserved name on this OS: " + name, "OS creates a real single folder=" + str(creates_single_folder(name)))

# ---- case-insensitivity: the clash rule
parent = Path(tempfile.mkdtemp(prefix="nm_"))
try:
    os.mkdir(parent / "Run_01")
    folds_case = (parent / "run_01").exists()
finally:
    shutil.rmtree(parent, ignore_errors=True)
rec.info("this file system folds case (Run_01 == run_01)", str(folds_case))
rec.check("our clash rule rejects a capital-letter twin", check_directory_name("run_01", existing=["Run_01"]) is not None)
rec.windows_guard("NTFS default folds case, so the clash rule is justified", lambda: (folds_case, ""))

# ---- project-name input flow (every OS), with the project's real cleaning function
for typed in ["../x", "a/b", "x/../y", "a:b", "My Part!", "v1.2", "caf\u00e9", "..\\x"]:
    rec.check("project input refused before cleaning: " + ascii(typed), check_project_name_input(typed) is not None)
typed = "  My Part  "
slug = normalise_name(typed).lower()
rec.guard(
    "project input 'My Part' is accepted, tidied to my_part and really created",
    lambda: (check_project_name_input(typed) is None and slug == "my_part" and check_directory_name(slug) is None and creates_single_folder(slug), "slug=" + slug),
)

sys.exit(rec.finish())
