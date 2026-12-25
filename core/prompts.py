"""
The one place where the pipeline reads a typed answer.

Commands, on every prompt served here (terminal or piped input alike):

    /b, /back   go back one step
    /q, /quit   quit

Matching ignores case and surrounding spaces. A "/" can never appear in a
run or project name (core.names allows letters, digits, "_" and "-" only), and
it cannot be a number or a menu choice, so a command can never be mistaken for
an answer.

A third command exists only where a caller turns it on (the optional `geometry`
argument of read_answer, ask_text and ask_number; off by default, so every other
prompt reads and prints exactly as before):

    /g, /geometry   open the part in the geometry viewer, wait until its window
                    is closed, then show the SAME prompt again. It is neither an
                    answer nor a step: the earlier answers, the step-back history
                    and what is finally written are not affected. The hint line
                    lists it only on the prompts where it works. Without a
                    terminal on standard input it prints a one-line refusal and
                    opens nothing; if the viewer cannot be opened it prints one
                    line and asks again - the chain is never aborted.

What a command does depends on where it is typed:

    in a chain of questions   /b raises GoBack (the chain steps back one
                              question; at its first question it cancels),
                              /q raises ChainCancelled (the chain is
                              abandoned, nothing written).
    at a menu screen          /b returns None (go back up one menu), /q leaves
                              the program with exit code 0.

Numbered menus ONLY (choose and choose_with_default) also keep the plain-word
shortcuts: b, back / q, quit, exit. They are never accepted at text, number or
yes/no prompts, where "b", "q", "quit" and "QUIT" are ordinary answers (and
valid run names).

Ctrl-C and end of input are NOT commands: the default reader turns them into a
hard exit (code 0), as the menus always did. A caller may supply its own
reader (setup_run does, to keep its PipelineError("Cancelled...") behaviour).
"""

from __future__ import annotations

import contextlib
from typing import Callable, TypeVar

T = TypeVar("T")

BACK_COMMANDS = ("/b", "/back")
QUIT_COMMANDS = ("/q", "/quit")
GEOMETRY_COMMANDS = ("/g", "/geometry")

HINT_FULL = "/b back      /q quit"
HINT_QUIT_ONLY = "/q quit"
HINT_GEOMETRY = "      /g geometry"
"""Appended to the hint line of a prompt that offers /g."""

GEOMETRY_NEEDS_TERMINAL = "The geometry viewer needs a terminal."

MENU_BACK_WORDS = ("b", "back")
MENU_QUIT_WORDS = ("q", "quit", "exit")


class GoBack(Exception):
    """The user typed /b inside a chain of questions."""


class ChainCancelled(Exception):
    """The user typed /q inside a chain of questions (or /b at its first one)."""


class BackAtStart(ChainCancelled):
    """The user typed /b at the FIRST question of a chain. It cancels the
    chain like /q does (so every handler of ChainCancelled still applies), but
    a caller that has an earlier question outside the chain can catch this
    one first and step back to it."""


Reader = Callable[[str], str]


def default_reader(prompt: str) -> str:
    """input() with end of input and Ctrl-C leaving the program."""
    try:
        return input(prompt)
    except (EOFError, KeyboardInterrupt):
        print()
        raise SystemExit(0) from None


def _reader(reader: Reader | None) -> Reader:
    return reader if reader is not None else default_reader


def hint_line(*, show_back: bool = True, show_geometry: bool = False) -> str:
    line = HINT_FULL if show_back else HINT_QUIT_ONLY
    return line + HINT_GEOMETRY if show_geometry else line


def print_hint(*, show_back: bool = True, show_geometry: bool = False) -> None:
    print(f"  {hint_line(show_back=show_back, show_geometry=show_geometry)}")


def stdin_is_terminal() -> bool:
    """True when standard input is a terminal. A closed, redirected or piped input is not one."""
    import sys

    try:
        return sys.stdin is not None and sys.stdin.isatty()
    except (ValueError, AttributeError, OSError):
        return False


def is_geometry_command(answer: str) -> bool:
    """Whether the answer is the /g command. Only asked on a prompt that offers it."""
    return answer.strip().lower() in GEOMETRY_COMMANDS


def open_geometry(opener: Callable[[], None]) -> None:
    """Carry out /g: call `opener` (it returns when the viewer window is closed). Never raises
    for a viewer that cannot be opened and never opens anything without a terminal: it prints
    one line instead, and the caller asks the same question again."""
    if not stdin_is_terminal():
        print(f"  {GEOMETRY_NEEDS_TERMINAL}")
        return
    try:
        opener()
    except Exception as exc:  # noqa: BLE001 - a viewer that fails must not end the chain
        reason = (str(exc).strip().splitlines() or [type(exc).__name__])[0]
        print(f"  The geometry viewer could not be opened: {reason}")


def command_of(answer: str) -> str | None:
    """Return "back" or "quit" if the answer is a command, else None."""
    word = answer.strip().lower()
    if word in BACK_COMMANDS:
        return "back"
    if word in QUIT_COMMANDS:
        return "quit"
    return None


def _apply_command(command: str, *, chain: bool):
    """Act on a command typed where a free answer was expected (text, number,
    yes/no). These prompts are only ever used inside a chain."""
    if command == "back":
        raise GoBack()
    raise ChainCancelled()


_active_geometry: Callable[[], None] | None = None
"""The /g opener of the setup chain that is running, or None. While it is set every prompt of this
module offers /g (hint line and command) unless the caller passes its own `geometry`."""


@contextlib.contextmanager
def geometry_offered(opener: Callable[[], None]):
    """Offer /g at every prompt asked inside the with block (the setup chains: the guided setup,
    Copy a run, the mesh questions). `opener` opens the geometry viewer and returns when its window
    is closed; the same prompt is then shown again."""
    global _active_geometry
    previous = _active_geometry
    _active_geometry = opener
    try:
        yield
    finally:
        _active_geometry = previous


def read_answer(prompt: str, *, reader: Reader | None = None,
                show_back: bool = True,
                geometry: Callable[[], None] | None = None,
                redraw: Callable[[], None] | None = None) -> str:
    """Print the permanent hint line, read one line, and raise GoBack or
    ChainCancelled if it is a command. Returns the stripped text otherwise.

    geometry (off by default): the function that opens the geometry viewer. Given, the hint
    line lists "/g geometry" and typing /g calls it (open_geometry), then asks again. redraw:
    prints the question and options that stand above this prompt, so the same prompt is shown
    again after the viewer is closed."""
    if geometry is None:
        geometry = _active_geometry
    while True:
        print_hint(show_back=show_back, show_geometry=geometry is not None)
        answer = _reader(reader)(prompt).strip()
        if geometry is not None and is_geometry_command(answer):
            open_geometry(geometry)
            if redraw is not None:
                redraw()
            continue
        command = command_of(answer)
        if command is not None:
            _apply_command(command, chain=True)
        return answer


# --------------------------------------------------------------------------- #
# Numbered menus
# --------------------------------------------------------------------------- #

def choose(prompt: str, options: list[tuple[str, str]], *,
           show_back: bool = True, chain: bool = False,
           reader: Reader | None = None,
           headings: dict[str, str] | None = None,
           geometry: Callable[[], None] | None = None) -> str | None:
    """
    Present a numbered menu and return the chosen key.

    Empty, "b", "back" and "/b" go back (return None); "q", "quit", "exit" and
    "/q" leave the program with exit code 0 - unless chain=True, in which case
    back raises GoBack and quit raises ChainCancelled.

    show_back=False (the main menu, where going back does nothing visible)
    shows only "/q quit".

    headings (off by default, so every existing menu prints exactly as before): a mapping from
    the key of an option to a group heading printed on its own line just above that option. A
    heading is not selectable and takes no number; the numbering continues across headings.

    Layout: one blank line before every heading except the first, and one between the last
    option and the hint line (here and in choose_with_default). Typed-value prompts
    (read_answer) are not menus and keep their hint directly above the prompt line.
    """
    if geometry is None:
        geometry = _active_geometry

    def show() -> None:
        print()
        print(prompt)
        print("-" * max(len(prompt), 40))
        first_heading = True
        for index, (key, label) in enumerate(options, start=1):
            if headings and key in headings:
                # a blank line above every heading but one that opens the list
                if not first_heading or index > 1:
                    print()
                first_heading = False
                print(f"  {headings[key]}")
            print(f"  {index:>2}. {label}")
        print()
        print_hint(show_back=show_back, show_geometry=geometry is not None)
        print()

    show()
    while True:
        answer = _reader(reader)("  > ").strip().lower()
        if geometry is not None and is_geometry_command(answer):
            open_geometry(geometry)
            show()
            continue
        command = command_of(answer)
        if command == "quit" or answer in MENU_QUIT_WORDS:
            if chain:
                raise ChainCancelled()
            raise SystemExit(0)
        if command == "back" or answer in MENU_BACK_WORDS or answer == "":
            if chain:
                raise GoBack()
            return None
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1][0]
        print(f"  Enter 1 to {len(options)}, or /b to go back, or /q to quit.")


def choose_with_default(prompt: str, options: list[tuple[str, str]],
                        default_index: int = 1, *, chain: bool = True,
                        show_back: bool = True,
                        reader: Reader | None = None,
                        geometry: Callable[[], None] | None = None) -> str:
    """
    Numbered menu where bare Enter accepts the shown default. Never returns
    None. "b", "back", "/b" raise GoBack and "q", "quit", "exit", "/q" raise
    ChainCancelled (chain=True, the normal use: a linear wizard). With
    chain=False, quit leaves the program and back raises GoBack.
    """
    if geometry is None:
        geometry = _active_geometry

    def show() -> None:
        print()
        print(prompt)
        print("-" * max(len(prompt), 40))
        for index, (_, label) in enumerate(options, start=1):
            marker = " (default)" if index == default_index else ""
            print(f"  {index:>2}. {label}{marker}")
        print()
        print_hint(show_back=show_back, show_geometry=geometry is not None)
        print()

    show()
    while True:
        answer = _reader(reader)(f"  > [{default_index}] ").strip().lower()
        if geometry is not None and is_geometry_command(answer):
            open_geometry(geometry)
            show()
            continue
        command = command_of(answer)
        if command == "quit" or answer in MENU_QUIT_WORDS:
            if chain:
                raise ChainCancelled()
            raise SystemExit(0)
        if command == "back" or answer in MENU_BACK_WORDS:
            raise GoBack()
        if not answer:
            return options[default_index - 1][0]
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1][0]
        print(f"  Enter 1 to {len(options)}, or press Enter for the default.")


# --------------------------------------------------------------------------- #
# Free-answer prompts (no plain-word shortcuts)
# --------------------------------------------------------------------------- #

def ask_text(question: str, default: str = "", *,
             reader: Reader | None = None, show_back: bool = True,
             geometry: Callable[[], None] | None = None) -> str:
    suffix = f" [{default}]" if default else ""
    answer = read_answer(f"  {question}{suffix} > ", reader=reader,
                         show_back=show_back, geometry=geometry)
    return answer or default


def ask_number(question: str, default: float | None = None,
               allow_negative: bool = True, *, integer: bool = False,
               reader: Reader | None = None, show_back: bool = True,
               geometry: Callable[[], None] | None = None) -> float:
    """Ask for a number until a valid one is given. integer=True returns an
    int and refuses anything that is not a whole number."""
    suffix = f" [{default:g}]" if default is not None else ""
    while True:
        answer = read_answer(f"  {question}{suffix} > ", reader=reader,
                             show_back=show_back, geometry=geometry)
        if not answer and default is not None:
            return int(default) if integer else float(default)
        try:
            value = int(answer) if integer else float(answer)
        except ValueError:
            print("      That is not " + ("a whole number." if integer else "a number."))
            continue
        if not allow_negative and value <= 0:
            print("      Must be greater than zero.")
            continue
        return value


def ask_yes_no(question: str, default: bool = False, *,
               reader: Reader | None = None, show_back: bool = True) -> bool:
    """Ask a yes/no question; Enter takes the default. Only y/yes/n/no."""
    shown = "[Y/n]" if default else "[y/N]"
    while True:
        answer = read_answer(f"  {question} {shown} > ", reader=reader,
                             show_back=show_back).lower()
        if not answer:
            return default
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("      Answer y or n.")


# --------------------------------------------------------------------------- #
# Chains of questions with an answer history
# --------------------------------------------------------------------------- #

SKIP = object()
"""Returned by a chain step that does not apply to the current answers."""


def run_chain(steps: list[Callable[[dict], None]], state: dict | None = None) -> dict:
    """
    Run questions in order. Each step is a function step(state) that asks one
    question and stores its answer in `state` (reading the earlier answer from
    `state` as the default). GoBack steps back one question - the earlier
    answer stays in `state` and is shown as the default; at the first step it
    becomes ChainCancelled. ChainCancelled propagates to the caller.

    A step that does not apply returns SKIP; stepping back then passes over
    it to the question before it.
    """
    state = {} if state is None else state
    index = 0
    visited: list[int] = []
    while index < len(steps):
        try:
            outcome = steps[index](state)
        except GoBack:
            if not visited:
                raise BackAtStart() from None
            index = visited.pop()
            continue
        if outcome is not SKIP:
            visited.append(index)
        index += 1
    return state


def cancelled_guard(action: Callable[[], T], message: str = "Cancelled.") -> T | None:
    """Run a menu action; a ChainCancelled or GoBack that escapes it is a
    normal return to the menu, not an error."""
    try:
        return action()
    except (GoBack, ChainCancelled):
        print(f"\n  {message}\n")
        return None
