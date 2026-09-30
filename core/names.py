"""Validation of names that become folder names (project names and run names).

The rules are chosen to be safe on macOS, Linux and Windows at once, so a
project created on one machine can be opened on another. A name is REJECTED
with the exact reason; it is never silently changed (decision recorded with
Alekh, 2026-09-29: refuse, do not guess).
"""

from __future__ import annotations

import re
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

# WINDOWS-UNTESTED [W-014]: the reserved Windows device names are CON, PRN, AUX, NUL, COM0 to COM9 and LPT0 to LPT9, compared ignoring case; the list follows the published Windows file-naming rules and has never been confirmed on a real Windows machine | RISK: LOW | VERIFY: on Windows, try to create projects and runs named con, nul, com1 and lpt9 and confirm each is rejected by the pipeline before any folder is made; also try com0 and lpt0 and adjust the list to what Windows actually does
_WINDOWS_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {"COM" + str(n) for n in range(10)}
    | {"LPT" + str(n) for n in range(10)}
)


# WINDOWS-UNTESTED [W-013]: folder names for projects and runs are limited to ASCII letters, digits, underscore and hyphen, must not start with a hyphen, must be at most 40 characters, must not be a reserved Windows device name and must not clash, ignoring capital letters, with an existing name; the rule set follows the documented Windows file-name restrictions and no Windows folder has ever been created to confirm it | RISK: HIGH | VERIFY: on Windows, create runs and projects with names at the edge of each rule (each forbidden character, a reserved name, 40 and 41 characters, a name differing from an existing one only by capital letters); every rejected name gives its reason, every accepted name creates a real folder, and no stray folder appears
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

    `ask` is called as ask(question, default=default) and must return the typed
    text (the menu's ask_text has this shape).

    `raw_check`, if given, is called on the TYPED text first; it returns None if
    the text is acceptable, else the reason it is not. `transform`, if given,
    tidies the typed text afterwards (project names use this to turn spaces into
    underscores and to lower-case). The tidied value is what is then checked by
    check_directory_name and returned; when it differs from what was typed, the
    folder name actually used is announced, so nothing is changed silently.

    A `transform` WITHOUT a `raw_check` is refused with ValueError: cleaning typed
    text before checking it is exactly how "../x" once became "x" unnoticed.

    A bad name is REJECTED with its reason and the question is asked again. After
    `max_attempts` bad answers a PipelineError is raised, so a non-interactive
    caller can never loop forever.
    """
    if transform is not None and raw_check is None:
        raise ValueError(
            "ask_valid_name: a transform needs a raw_check, otherwise typed text "
            "is cleaned before it is checked"
        )
    existing = list(existing)
    problem = ""
    for _ in range(max_attempts):
        answer = ask(question, default=default)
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
        print("  That name cannot be used: " + problem + ".")
        print("  Please try another name.")
    raise PipelineError(
        "No valid name was given after " + str(max_attempts)
        + " attempts (last problem: " + problem + ")."
    )
