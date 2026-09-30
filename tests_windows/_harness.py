"""Shared harness for the Windows CI tests in tests_windows/. Not pipeline code.

Each test script records three kinds of rows:
  CHECK    a claim that must hold; a failure makes the script exit 1.
  CONTROL  a negative control: proof that the checking helper CAN fail. It passes
           only when the helper correctly rejects a deliberately bad input. A
           failing CONTROL means the CHECKs above it prove nothing.
  INFO     a fact recorded for the register (never fails).
Checks that only make sense on Windows are recorded as INFO "[skipped: not
Windows]" elsewhere, so the same scripts can be run on a Mac to validate them.
Results are printed, written to tests_windows/out/<name>.json and appended to
the GitHub job summary when GITHUB_STEP_SUMMARY is set.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

IS_WINDOWS = sys.platform == "win32"
OUT_DIR = Path(__file__).resolve().parent / "out"


def _safe(text: str) -> str:
    return text.encode("ascii", "backslashreplace").decode("ascii")


class Recorder:
    def __init__(self, name: str, wids):
        self.name = name
        self.wids = list(wids)
        self.rows = []

    def _add(self, kind: str, label: str, ok: bool, detail) -> None:
        detail = _safe(str(detail))
        self.rows.append({"kind": kind, "label": label, "ok": bool(ok), "detail": detail[:800]})
        if kind == "CHECK":
            mark = "PASS" if ok else "FAIL"
        elif kind == "CONTROL":
            mark = "CTRL-OK" if ok else "CTRL-FAIL"
        else:
            mark = "INFO"
        line = mark.ljust(9) + " " + _safe(label)
        if detail and (not ok or kind == "INFO"):
            line += "  -- " + detail.replace("\n", " | ")[:400]
        print(line, flush=True)

    def check(self, label: str, cond, detail="") -> bool:
        self._add("CHECK", label, bool(cond), detail)
        return bool(cond)

    def control(self, label: str, cond, detail="") -> bool:
        self._add("CONTROL", label, bool(cond), detail)
        return bool(cond)

    def info(self, label: str, detail="") -> None:
        self._add("INFO", label, True, detail)

    def guard(self, label: str, fn) -> bool:
        """Run fn() -> (condition, detail) on every OS; a crash counts as a FAIL."""
        try:
            cond, detail = fn()
        except Exception as exc:  # noqa: BLE001 - a crashing check is a failed check
            cond, detail = False, "exception: " + repr(exc) + " " + traceback.format_exc()[-400:]
        return self.check(label, cond, detail)

    def windows_guard(self, label: str, fn):
        """Like guard(), but only on Windows; elsewhere an INFO row is recorded."""
        if not IS_WINDOWS:
            self.info(label + " [skipped: not Windows]")
            return None
        return self.guard(label, fn)

    def finish(self) -> int:
        checks = [r for r in self.rows if r["kind"] == "CHECK"]
        controls = [r for r in self.rows if r["kind"] == "CONTROL"]
        infos = [r for r in self.rows if r["kind"] == "INFO"]
        failed = [r for r in checks + controls if not r["ok"]]
        header = {
            "name": self.name,
            "wids": self.wids,
            "sys_platform": sys.platform,
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "image_os": os.environ.get("ImageOS", ""),
            "image_version": os.environ.get("ImageVersion", ""),
        }
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        with open(OUT_DIR / (self.name + ".json"), "w", encoding="utf-8") as handle:
            json.dump({"header": header, "rows": self.rows}, handle, indent=2)
        summary = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary:
            lines = [
                "### " + self.name + "  (" + ", ".join(self.wids) + ")",
                "",
                "`" + header["platform"] + "`, Python " + header["python"],
                "",
                "| result | kind | label |",
                "|---|---|---|",
            ]
            for r in checks + controls:
                lines.append("| " + ("PASS" if r["ok"] else "**FAIL**") + " | " + r["kind"] + " | " + _safe(r["label"]).replace("|", "/") + " |")
            if infos:
                lines += ["", "INFO rows: " + str(len(infos))]
            with open(summary, "a", encoding="utf-8") as handle:
                handle.write("\n".join(lines) + "\n\n")
        print(
            "RESULT %s checks=%d passed=%d controls=%d controls_ok=%d info=%d failed=%d on %s"
            % (
                self.name,
                len(checks),
                sum(1 for r in checks if r["ok"]),
                len(controls),
                sum(1 for r in controls if r["ok"]),
                len(infos),
                len(failed),
                sys.platform,
            ),
            flush=True,
        )
        return 1 if failed else 0
