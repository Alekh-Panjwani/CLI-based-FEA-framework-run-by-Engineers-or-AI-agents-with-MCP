"""Shared helpers for tests that drive menus with scripted typed answers."""

from __future__ import annotations

import contextlib
import io
from unittest import mock


class ScriptedInput:
    """A stand-in for input() that returns the scripted answers in order and
    raises EOFError (closed input) when they run out, so a test can never hang
    waiting for a keyboard. Every prompt it was asked is kept in .prompts."""

    def __init__(self, *answers: str):
        self._answers = list(answers)
        self.prompts: list[str] = []

    def __call__(self, prompt: str = "") -> str:
        self.prompts.append(prompt)
        if not self._answers:
            raise EOFError
        return self._answers.pop(0)

    @property
    def remaining(self) -> list[str]:
        return list(self._answers)


@contextlib.contextmanager
def typed(*answers: str):
    """Patch builtins.input with scripted answers and capture stdout.
    Yields (scripted_input, stdout_buffer)."""
    scripted = ScriptedInput(*answers)
    out = io.StringIO()
    with mock.patch("builtins.input", scripted), contextlib.redirect_stdout(out):
        yield scripted, out
