"""Shared fixture for leaf GM.1.2.a (--json on fea list / summary / check).

build_fixture() makes a throw-away projects folder; human_cases() runs the HUMAN (no --json) commands
in process and returns, per case, the exit code, stdout and stderr with the temp folder replaced by
<PROJ>. tests/golden_gm12a_human.json holds the sha256 of those outputs as captured at commit
55abf1d, BEFORE any --json code existed; tests/test_json_surface_gm12a.py compares against it.
Run `python -m tests._gm12a_cases DIR` to write the golden (and the plain text of every case) into DIR.
"""

import contextlib
import hashlib
import io
import json
import sys
import tempfile
from pathlib import Path
from unittest import mock

import cli
from core import run_layout

from tests import _project_builder as beam

SUMMARY_TEXT = "RUN SUMMARY\nCOMPLETED - result trusted\n\n\n"   # trailing blank lines on purpose


def build_fixture(root: Path) -> Path:
    """alpha: runs r1 (solved, summary, report) and r2; beta: bare, no geometry; gamma: one unsolved
    run 'only' without summary; delta: no project_config.py (not listed)."""
    root = Path(root)
    alpha = beam.make_project(root, "alpha", previous_run="r1")
    beam.write_run(alpha, "r2", tags=None)
    r1 = run_layout.run_root(alpha, "r1")
    run_layout.ensure_parent(run_layout.summary_file(r1)).write_text(SUMMARY_TEXT, encoding="utf-8")
    run_layout.ensure_parent(run_layout.report_file(r1, "r1")).write_text("<html></html>", encoding="utf-8")
    frd = run_layout.frd_file(run_layout.results_dir(r1), "job")
    run_layout.ensure_parent(frd).write_text("x", encoding="utf-8")
    beam.bare_project(root, "beta")
    beam.make_project(root, "gamma", previous_run="only")
    beam.geometry_only(root, "delta")
    return root


def _run(root: Path, argv: list[str], returncode: int = 0):
    out, err = io.StringIO(), io.StringIO()
    calls = []

    def fake_run(command, **kwargs):
        calls.append(list(command[1:]))
        return mock.Mock(returncode=returncode)

    with mock.patch.object(cli, "PROJECTS_DIR", Path(root)), \
            mock.patch.object(cli.subprocess, "run", side_effect=fake_run), \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = cli.main(argv)
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 1
            err.write(f"SystemExit: {exc.code}\n")
    if calls:
        out.write("CHILD ARGV: " + json.dumps(calls) + "\n")
    norm = lambda s: s.replace(str(root), "<PROJ>")
    return {"code": code, "stdout": norm(out.getvalue()), "stderr": norm(err.getvalue())}


CASES = {
    "list": ["list"],
    "list_typo_flag": ["list", "--josn"],
    "list_empty": None,   # special: empty projects folder
    "summary_ok": ["summary", "alpha", "r1"],
    "summary_no_summary": ["summary", "gamma"],
    "summary_unknown_run": ["summary", "alpha", "nosuch"],
    "summary_ambiguous_run": ["summary", "alpha"],
    "summary_extra_arg": ["summary", "alpha", "r1", "extra"],
    "summary_unknown_project": ["summary", "nosuchproj"],
    "check_args_and_banner": ["check", "alpha", "r1"],
    "check_run_derived": ["check", "alpha"],
    "check_no_solved_run": ["check", "gamma"],
    "check_unknown_project": ["check", "nosuchproj"],
    "check_other_flag": ["check", "alpha", "r1", "--trials", "2", "--sweep"],
    "converge_banner": ["converge", "alpha", "r1", "--sizes", "4,2"],
    "mesh_banner": ["mesh", "alpha", "r1"],
    "summary_bare_usage": ["summary"],
    "check_bare_usage": ["check"],
    "help_flag": ["--help"],
    "help_word": ["help"],
}


def human_cases() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        root = build_fixture(Path(tmp) / "projects")
        result = {}
        for name, argv in CASES.items():
            if argv is None:
                empty = Path(tmp) / "empty"
                empty.mkdir()
                result[name] = _run(empty, ["list"])
            else:
                result[name] = _run(root, argv)
        return result


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def golden_record(cases: dict) -> dict:
    return {name: {"code": c["code"], "stdout_sha256": digest(c["stdout"]),
                   "stderr_sha256": digest(c["stderr"])} for name, c in cases.items()}


if __name__ == "__main__":
    target = Path(sys.argv[1])
    target.mkdir(parents=True, exist_ok=True)
    cases = human_cases()
    (target / "golden_gm12a_human.json").write_text(
        json.dumps(golden_record(cases), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for name, c in cases.items():
        (target / f"{name}.txt").write_text(
            f"exit code: {c['code']}\n--- stdout ---\n{c['stdout']}--- stderr ---\n{c['stderr']}",
            encoding="utf-8")
    print(f"wrote {len(cases)} cases to {target}")
