"""Validation of names that become folder names (project names and run names).

The rules are chosen to be safe on macOS, Linux and Windows at once, so a
project created on one machine can be opened on another. A name is REJECTED
with the exact reason; it is never silently changed (decision recorded with
Alekh, 2026-09-29: refuse, do not guess).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, Iterable

from core.logging_setup import PipelineError

# Longest accepted name. Keeps generated paths well under the 260-character
# Windows default even inside a deeply nested user folder.
MAX_NAME_LENGTH = 40

# First character: ASCII letter, digit or underscore (never a hyphen, which a
# command line could mistake for an option). Then letters, digits, underscore
# and hyphen only. No dot, so a name can never end in a dot or be "." or "..".
_ALLOWED_PATTERN = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]*$")
_ALLOWED_CHARACTER = re.compile(r"[A-Za-z0-9_-]")

# What a person may TYPE for a project name, before the project-name tidy-up
# (spaces and capital letters are tolerated there and announced afterwards).
# Anything else, in particular a dot or a path separator, is refused up front.
_ALLOWED_PROJECT_INPUT = re.compile(r"[A-Za-z0-9 _-]")

# WINDOWS-UNTESTED [W-014]: rejecting the reserved device names (CON, PRN, AUX, NUL, COM0 to COM9, LPT0 to LPT9, any case) is right for portability: Windows Server 2022 (build 20348) refused CON, PRN, AUX, NUL, COM1, COM9, LPT1 and LPT9 while Windows Server 2025 (build 26100) refused only NUL, and both created real folders for COM0 and LPT0; Windows 10 and 11 client editions and how Explorer and archive tools treat such folders are untested | RISK: LOW | VERIFY: repeat the reserved-name rows on a Windows 10 or 11 client and check Explorer and an archive tool; relax the rule only if every tested version accepts the names and no tool misbehaves (COM0 and LPT0 were accepted by both tested builds and could be dropped from the list)
_WINDOWS_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {"COM" + str(n) for n in range(10)}
    | {"LPT" + str(n) for n in range(10)}
)


# WINDOWS-UNTESTED [W-013]: the interactive project-name and run-name prompts refuse and accept names on Windows exactly as the rule set does, and client editions of Windows, names over 40 characters and very long paths behave like the tested Windows Server 2025 and Windows Server 2022; the rule set itself (allowed characters, forbidden characters refused or altered by Windows, 40 characters, case-insensitive clash) was verified on both builds | RISK: HIGH | VERIFY: at a real Windows console run fea and create projects and runs with names at the edge of each rule (a forbidden character, a reserved name, 41 characters, a capital-letter twin) and confirm each refusal shows its reason and each accepted name creates its folder
def check_directory_name(name: str, existing: Iterable[str] = ()) -> str | None:
    """Return None if `name` is usable as a folder name, else the reason it is not.

    `existing` is the collection of names already present in the same parent
    folder. Names are compared ignoring capital letters, because macOS and
    Windows both treat "Run_01" and "run_01" as the same folder.
    """
    if name.strip() == "":
        return "the name is empty"
    if name != name.strip():
        return "the name starts or ends with white space"
    if len(name) > MAX_NAME_LENGTH:
        return (
            "the name is " + str(len(name)) + " characters long; the limit is "
            + str(MAX_NAME_LENGTH)
        )
    if not _ALLOWED_PATTERN.match(name):
        bad = sorted({c for c in name if not _ALLOWED_CHARACTER.match(c)})
        if bad:
            shown = " ".join(ascii(c) for c in bad)
            return (
                "it contains characters that are not allowed: " + shown
                + " (allowed: ASCII letters, digits, underscore and hyphen)"
            )
        return "the name must not start with a hyphen"
    if name.upper() in _WINDOWS_RESERVED_NAMES:
        return (
            "'" + name + "' is a reserved Windows device name "
            "(CON, PRN, AUX, NUL, COM0-COM9, LPT0-LPT9)"
        )
    lowered = name.lower()
    for other in existing:
        if other.lower() == lowered:
            return (
                "a folder named " + ascii(other) + " already exists here "
                "(names are compared ignoring capital letters, because macOS "
                "and Windows treat them as the same folder)"
            )
    return None


def solver_jobname(project_dir: Path, run_name: str) -> str:
    """
    The CalculiX jobname for a run - the one shared construction run.py and
    every viewer/export caller must use, so a result file's own name and a
    caller's expectation of what it should be called can never drift apart.

    Deliberately just `f"{project_dir.name}_{run_name}"` - the exact
    expression run.py already used inline before this helper existed; this
    is a pure refactor, not a behaviour change.
    """
    return f"{Path(project_dir).name}_{run_name}"


def check_project_name_input(raw: str) -> str | None:
    """Return None if the TYPED text may be tidied into a project name, else why not.

    This runs on the raw text BEFORE any cleaning. Only ASCII letters, digits,
    plain spaces, underscore and hyphen are accepted; anything else (a dot, a
    slash, a backslash, a colon, punctuation, a non-ASCII letter, a tab) is
    refused with the offending characters named. The cleaning step must never get
    the chance to reinterpret such input (for example "../x" or "a/b").
    """
    if raw.strip() == "":
        return "the name is empty"
    bad = sorted({c for c in raw.strip() if not _ALLOWED_PROJECT_INPUT.match(c)})
    if bad:
        shown = " ".join(ascii(c) for c in bad)
        return (
            "it contains characters that are not allowed: " + shown
            + " (allowed: ASCII letters, digits, spaces, underscore and hyphen)"
        )
    return None


def ask_valid_name(
    ask: Callable[..., str],
    question: str,
    *,
    default: str = "",
    existing: Iterable[str] = (),
    transform: Callable[[str], str] | None = None,
    raw_check: Callable[[str], str | None] | None = None,
    max_attempts: int = 10,
) -> str:
    """Ask until a valid name is given; return it.

    `ask` is called as ask(question, default=current_default) and must return
    the typed text (the menu's ask_text has this shape: pressing Enter on an
    empty line returns `current_default` unchanged, not an empty string).

    `raw_check`, if given, is called on the TYPED text first; it returns None if
    the text is acceptable, else the reason it is not. `transform`, if given,
    tidies the typed text afterwards (project names use this to turn spaces into
    underscores and to lower-case). The tidied value is what is then checked by
    check_directory_name and returned; when it differs from what was typed, the
    folder name actually used is announced, so nothing is changed silently.

    A `transform` WITHOUT a `raw_check` is refused with ValueError: cleaning typed
    text before checking it is exactly how "../x" once became "x" unnoticed.

    A bad name is REJECTED WITH ITS REASON and the question is asked again -
    never silently replaced by the default. CORRECTED 2026-10-03: `ask_text`
    itself substitutes the default for an empty line BEFORE this function ever
    sees the answer, so a straightforward re-ask loop could not tell "the user
    typed the default on purpose" apart from "the user typed nothing, and the
    one invalid attempt before it got silently discarded" - exactly the
    sequence that created run 0_1_2 unannounced (typed "01 copy run tes",
    rejected correctly for its spaces, then Enter on the re-ask silently
    reused the same bracketed default with no further confirmation). Fixed:
    on a REJECTED attempt, the default offered for the next ask is changed
    (never left as the same value, so Enter can never silently repeat the
    previous situation) - to the cleaned name (spaces turned to underscores)
    when spaces were the ONLY problem, announced explicitly ("Use '...'? Press
    Enter to accept, or type another name."), so accepting it via Enter is a
    real, visible choice; or to the EMPTY string for any other problem (bad
    characters, a reserved name, a duplicate), so Enter asks again rather than
    accepting anything. The name actually used is NEVER one the user did not
    see offered and accept.

    After `max_attempts` bad answers a PipelineError is raised, so a
    non-interactive caller can never loop forever.
    """
    if transform is not None and raw_check is None:
        raise ValueError(
            "ask_valid_name: a transform needs a raw_check, otherwise typed text "
            "is cleaned before it is checked"
        )
    existing = list(existing)
    problem = ""
    current_default = default
    for _ in range(max_attempts):
        answer = ask(question, default=current_default)
        problem = None
        if raw_check is not None:
            problem = raw_check(answer)
        if problem is None:
            candidate = transform(answer) if transform is not None else answer
            problem = check_directory_name(candidate, existing=existing)
            if problem is None:
                if candidate != answer.strip():
                    print("  Using the folder name '" + candidate + "'.")
                return candidate

        allowed = "ASCII letters, digits, underscore and hyphen"
        print("  That name cannot be used: " + problem + ".")
        print("  Allowed characters: " + allowed + ".")

        spaces_only = " " in answer and not any(
            c for c in answer if not (c.isalnum() or c in "_- ")
        )
        if spaces_only:
            cleaned = answer.strip().replace(" ", "_")
            cleaned_problem = check_directory_name(cleaned, existing=existing)
            if cleaned_problem is None:
                print(
                    "  Names cannot contain spaces. Use '" + cleaned + "'? "
                    "Press Enter to accept, or type another name."
                )
                current_default = cleaned
                continue

        print("  Please try another name.")
        current_default = ""
    raise PipelineError(
        "No valid name was given after " + str(max_attempts)
        + " attempts (last problem: " + problem + ")."
    )
