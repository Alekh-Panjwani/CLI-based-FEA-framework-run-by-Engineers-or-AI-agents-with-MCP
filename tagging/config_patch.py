"""
Surgical, span-precise edits to an existing run_config.py.

tagging/setup_run.py's render_config() regenerates a whole file from
scratch - correct for a brand-new run, wrong for editing one that may
already carry a user's own hand-written comments or formatting elsewhere in
the file. This module instead finds the exact source span of just the one
assignment being changed (via the standard `ast` module's line/column
positions) and replaces only that span, leaving every other line - other
assignments, comments, blank lines, docstrings - untouched, byte for byte.

SAFETY MODEL
------------
Every patch function here:
  1. Parses the ORIGINAL source with ast, locates the target top-level
     assignment by name, and raises PatchRefused (never guesses or edits
     the nearest-looking thing) if the assignment is missing, is not a
     plain top-level `NAME = <literal>` assignment with a literal value in
     the shape this module knows how to patch (a multi-line value, a
     computed expression such as a function call or a name reference, or
     an unexpected dict/list shape all refuse rather than risk writing
     something that silently does not mean what it looks like).
  2. Builds the NEW line(s) using exactly the text render_config() itself
     would write for that value (reusing render_config()'s own per-entry
     formatting helpers where one exists, so a patched file is never
     distinguishable in style from a freshly generated one).
  3. Splices the new line(s) in at the exact byte span the old assignment
     occupied (end of the previous line's newline to the end of the
     assignment's own last line, inclusive of its own newline), leaving
     every byte before and after untouched.
  4. VERIFIES the result before ever returning it as something a caller
     should write: re-parses the new text with ast (must still be valid
     Python), re-imports it with the same importlib.util mechanism run.py
     itself uses, and checks that every intended value equals what was
     asked for AND every OTHER top-level assignment's own repr equals the
     original module's repr for that same name (nothing else moved).

Every patch function returns a PatchResult. A refused patch is a
PatchResult with ok=False and a human `reason` - never an exception the
caller has to remember to catch, since "I cannot safely patch this" is an
expected, not exceptional, outcome a caller must always handle by telling
the user which value to edit by hand.
"""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from core import run_layout
from core.logging_setup import PipelineError

AXES = {0: "x", 1: "y", 2: "z"}
"""Vector-component index to axis letter - 0-based, matching a LOADS
vector's own [vx, vy, vz] indexing (distinct from tagging/setup_run.py's
AXES, which is keyed 1-3 to match CONSTRAINTS' dof numbers)."""


@dataclass
class PatchResult:
    ok: bool
    new_text: str | None = None
    reason: str | None = None


class _TopLevelAssignments(ast.NodeVisitor):
    """Collects every top-level `NAME = <value>` assignment node, by name.
    Deliberately does not recurse into anything - the config files this
    module edits only ever assign at module level."""

    def __init__(self) -> None:
        self.by_name: dict[str, ast.Assign] = {}

    def visit_Module(self, node: ast.Module) -> None:
        for stmt in node.body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                target = stmt.targets[0]
                if isinstance(target, ast.Name):
                    self.by_name[target.id] = stmt


def _find_assignment(tree: ast.Module, name: str) -> ast.Assign | None:
    finder = _TopLevelAssignments()
    finder.visit(tree)
    return finder.by_name.get(name)


def _load_config_module(path: Path, module_name: str = "_patch_check") -> ModuleType:
    """Same importlib.util mechanism run.py/view.py/report_writer.py all
    use to load a run_config.py - used here only to VERIFY a patch, never
    to decide what to write."""
    from core.config_loader import load_config_module

    return load_config_module(path, module_name)


def _splice(source: str, start_line: int, end_line: int, new_lines: list[str]) -> str:
    """
    Replace source lines [start_line, end_line] (1-indexed, inclusive, as
    ast gives them) with new_lines, keeping every other line identical
    including its own original line ending. The file is kept LF throughout
    (render_config() itself never writes anything else), so new_lines are
    joined and terminated with "\\n".
    """
    lines = source.splitlines(keepends=True)
    before = lines[: start_line - 1]
    after = lines[end_line:]
    replacement = [line + "\n" for line in new_lines]
    return "".join(before) + "".join(replacement) + "".join(after)


def exact_number_text(value: float) -> str:
    """
    Text for a number written into run_config.py, exact (06 D16).

    Keeps the ":g" text whenever that is lossless (so every value that
    formatted exactly before is byte-identical) and otherwise uses repr(),
    the shortest string that round-trips. ":g" alone keeps six significant
    digits and silently rounds a typed 153770.266 to 153770.

    Raises:
        PipelineError: For NaN or infinity, which cannot be written as a
            valid, exact literal.
    """
    import math

    if not math.isfinite(value):
        raise PipelineError(
            f"Cannot write {value!r} into the run configuration: it is not a "
            f"finite number. Nothing was written."
        )
    text = format(value, "g")
    return text if float(text) == value else repr(value)


def _format_load_entry(entry: dict[str, Any]) -> str:
    """Exactly tagging/setup_run.py's render_config() own per-LOADS-entry
    formatting for a force entry (the only type this module ever patches -
    a pressure entry is refused upstream, before this function is called).
    Numbers inside the entry are written exactly; the trailing comment keeps
    its ":g" display text."""
    vector = entry["vector"]
    axis = next((AXES[i] for i, v in enumerate(vector) if v), "?")
    magnitude = next((v for v in vector if v), 0.0)
    offset = entry.get("offset")
    vector_text = ", ".join(exact_number_text(v) for v in vector)
    if offset and any(float(v) != 0.0 for v in offset):
        offset_text = ", ".join(exact_number_text(v) for v in offset)
        return (
            f'    {{"target": "{entry["target"]}", "type": "force", '
            f'"vector": [{vector_text}], '
            f'"offset": [{offset_text}]}},'
            f"  # {abs(magnitude):g} N along {'-' if magnitude < 0 else '+'}{axis}, "
            f"offset {[round(v, 4) for v in offset]} mm from centroid"
        )
    return (
        f'    {{"target": "{entry["target"]}", "type": "force", '
        f'"vector": [{vector_text}]}},'
        f"  # {abs(magnitude):g} N along {'-' if magnitude < 0 else '+'}{axis}"
    )


def _literal_eval_dict_entries(node: ast.List) -> list[dict[str, Any]] | None:
    """ast.literal_eval the LOADS list if every element is a plain dict
    literal with only literal values - None (refuse) for anything else
    (a computed entry, a non-dict element, a comprehension)."""
    try:
        value = ast.literal_eval(node)
    except (ValueError, TypeError):
        return None
    if not isinstance(value, list) or not all(isinstance(v, dict) for v in value):
        return None
    return value


def patch_load_force(source: str, target: str, new_vector_component: float,
                     new_axis_index: int) -> PatchResult:
    """
    Replace ONE LOADS entry's force vector - identified by its own
    "target" key - with a new signed value along new_axis_index (0=x,
    1=y, 2=z), carrying every other field of that entry (including an
    "offset", if present) across unchanged.

    Refuses (PatchResult(ok=False, reason=...)) rather than guessing, if:
      - LOADS is missing or not a plain top-level list-literal assignment
      - no entry has this target, or more than one does
      - the matching entry is not type "force", or is not a plain dict
        literal (a computed vector, a variable reference, etc.)
    """
    tree = ast.parse(source)
    node = _find_assignment(tree, "LOADS")
    if node is None:
        return PatchResult(False, reason="LOADS is not defined in this file.")
    if not isinstance(node.value, ast.List):
        return PatchResult(
            False,
            reason="LOADS is not a plain list literal - edit the force value by hand.",
        )

    entries = _literal_eval_dict_entries(node.value)
    if entries is None:
        return PatchResult(
            False,
            reason="LOADS contains a computed or non-literal entry - edit the force "
                   "value by hand.",
        )

    matches = [i for i, e in enumerate(entries) if e.get("target") == target]
    if len(matches) != 1:
        return PatchResult(
            False,
            reason=f"Expected exactly one LOADS entry with target '{target}', found "
                   f"{len(matches)} - edit the force value by hand.",
        )
    index = matches[0]
    entry = entries[index]
    if entry.get("type") != "force":
        return PatchResult(
            False, reason=f"LOADS entry '{target}' is not a force load - edit it by hand.",
        )

    new_vector = [0.0, 0.0, 0.0]
    new_vector[new_axis_index] = new_vector_component
    new_entry = dict(entry)
    new_entry["vector"] = new_vector

    new_lines_for_list = ["LOADS = ["]
    for i, e in enumerate(entries):
        new_lines_for_list.append(_format_load_entry(new_entry if i == index else e))
    new_lines_for_list.append("]")

    new_source = _splice(source, node.lineno, node.end_lineno, new_lines_for_list)
    intended = [new_entry if i == index else e for i, e in enumerate(entries)]
    return _verify_and_wrap(source, new_source, {"LOADS": intended})


def patch_validation_literal(source: str, key: str, new_value: Any) -> PatchResult:
    """
    Replace exactly the key's own literal value inside the VALIDATION
    dict - e.g. VALIDATION["force"] or VALIDATION["direction"] - without
    touching any other key, comment, or the dict's own formatting.

    Refuses if VALIDATION is missing, is not a plain dict literal, has no
    such key, or that key's current value is not a plain literal (int,
    float, str, bool, None).
    """
    tree = ast.parse(source)
    node = _find_assignment(tree, "VALIDATION")
    if node is None:
        return PatchResult(False, reason="VALIDATION is not defined in this file.")
    if not isinstance(node.value, ast.Dict):
        return PatchResult(
            False,
            reason="VALIDATION is not a plain dict literal - edit it by hand.",
        )

    key_node = None
    value_node = None
    for k_node, v_node in zip(node.value.keys, node.value.values):
        if isinstance(k_node, ast.Constant) and k_node.value == key:
            key_node, value_node = k_node, v_node
            break
    if value_node is None:
        return PatchResult(
            False, reason=f"VALIDATION has no key '{key}' - edit it by hand.",
        )
    # A negative number literal parses as UnaryOp(USub, Constant(positive)),
    # not a plain Constant - unwrap it so e.g. "force": -250 is recognised
    # as the plain numeric literal it visually is, not refused as "computed".
    patch_node = value_node
    if (isinstance(value_node, ast.UnaryOp) and isinstance(value_node.op, ast.USub)
            and isinstance(value_node.operand, ast.Constant)
            and isinstance(value_node.operand.value, (int, float))
            and not isinstance(value_node.operand.value, bool)):
        pass  # recognised negative-literal shape; patch_node stays the UnaryOp span
    elif not isinstance(value_node, ast.Constant):
        return PatchResult(
            False,
            reason=f"VALIDATION['{key}'] is not a plain literal value - edit it by hand.",
        )
    if patch_node.lineno != patch_node.end_lineno:
        return PatchResult(
            False,
            reason=f"VALIDATION['{key}'] spans multiple lines - edit it by hand.",
        )

    lines = source.splitlines(keepends=True)
    line = lines[patch_node.lineno - 1]
    new_repr = repr(new_value) if isinstance(new_value, str) else _number_repr(new_value)
    new_line = (
        line[: patch_node.col_offset] + new_repr + line[patch_node.end_col_offset:]
    )
    lines[patch_node.lineno - 1] = new_line
    new_source = "".join(lines)
    intended = ast.literal_eval(node.value)
    intended[key] = new_value
    return _verify_and_wrap(source, new_source, {"VALIDATION": intended})


def _number_repr(value: Any) -> str:
    """Matches render_config()'s own number formatting for a plain number, so
    a patched numeric literal reads the same way a freshly generated one
    would (e.g. -100 not -100.0), and is exact: a value :g would round is
    written with repr() (06 D16)."""
    if isinstance(value, bool):
        return repr(value)
    if isinstance(value, int):
        return str(value)
    return exact_number_text(value)


def patch_material(source: str, new_material: str) -> PatchResult:
    """Replace MATERIAL's own string literal, nothing else."""
    tree = ast.parse(source)
    node = _find_assignment(tree, "MATERIAL")
    if node is None:
        return PatchResult(False, reason="MATERIAL is not defined in this file.")
    if not isinstance(node.value, ast.Constant) or not isinstance(node.value.value, str):
        return PatchResult(
            False, reason="MATERIAL is not a plain string literal - edit it by hand.",
        )
    if node.value.lineno != node.value.end_lineno:
        return PatchResult(False, reason="MATERIAL's value spans multiple lines.")

    lines = source.splitlines(keepends=True)
    line = lines[node.value.lineno - 1]
    # Double-quoted, matching render_config()'s own f'MATERIAL = "{material}"'
    # exactly - repr() would use single quotes, a cosmetic style mismatch
    # against every freshly-generated run_config.py.
    new_line = (
        line[: node.value.col_offset] + f'"{new_material}"'
        + line[node.value.end_col_offset:]
    )
    lines[node.value.lineno - 1] = new_line
    new_source = "".join(lines)
    return _verify_and_wrap(source, new_source, {"MATERIAL": new_material})


def patch_analysis(source: str, analysis: dict | None) -> PatchResult:
    """
    Set, replace, or remove the whole ANALYSIS statement (its assignment
    line plus its own docstring-comment block, exactly as render_config()
    writes it) to match a new large-deflection on/off choice.

    `analysis`: None or {"nlgeom": False, ...} removes ANALYSIS entirely
    (a linear run has no ANALYSIS line, matching render_config()'s own
    behaviour exactly). {"nlgeom": True, "max_increments": N} writes or
    replaces the block with that content.

    Refuses if an existing ANALYSIS statement is not in the exact
    three-part shape render_config() itself always writes (the assignment
    line, immediately followed by its own triple-quoted docstring comment)
    - a hand-edited ANALYSIS the patcher cannot recognise safely.

    G5.1.2.a: an existing ANALYSIS whose "type" is not "static" (a modal run) is never replaced
    and never removed: PatchResult(False, reason=analysis_type_refusal(...)). Every door that
    rebuilds the block reaches this function.

    G5.1.3.c: one exception, the guided "Edit this run's values" of a modal run: when the existing
    ANALYSIS is modal AND `analysis` is a modal block, the assignment and its own docstring are
    replaced in place by setup_run.modal_block_lines(analysis) (no strain block, no "switches
    on ..." comment added or removed). A modal block for a run whose ANALYSIS is not modal is
    refused (MODAL_BLOCK_ON_STATIC_RUN); on a modal run None, nlgeom, strain or plasticity is still
    refused with analysis_type_refusal.

    G5.2.3.a2: the same exception for a buckling run (the guided edit of a buckling run): a
    buckling block over the buckling ANALYSIS of a buckling run is replaced in place by
    setup_run.buckling_block_lines(analysis), judged first by analysis_problems, with the same span
    and docstring check and no trailer; a buckling block over any other ANALYSIS (static, absent,
    modal or another type word) is refused (BUCKLING_BLOCK_ON_OTHER_RUN); any other block over a
    buckling run is still refused with analysis_type_refusal (the refusals of copy-run and edit-run
    --nlgeom are unchanged).
    """
    from solving import analysis_options
    from tagging import setup_run

    tree = ast.parse(source)
    node = _find_assignment(tree, "ANALYSIS")
    wants_modal = analysis_options.is_modal(analysis)
    wants_buckling = analysis_options.is_buckling(analysis)
    if node is not None:
        readable = True
        try:
            existing = ast.literal_eval(node.value)
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
            existing = None
            readable = False
        if wants_modal and analysis_options.is_modal(existing):
            return _replace_eigen_block(source, tree, node, analysis, setup_run.modal_block_lines)
        if wants_buckling and analysis_options.is_buckling(existing):
            return _replace_eigen_block(source, tree, node, analysis,
                                        setup_run.buckling_block_lines)
        if wants_buckling and not readable:
            # never "is not buckling" for a block that cannot be read as a literal at all
            return PatchResult(False, reason="ANALYSIS is not a plain dict literal - edit it by hand.")
        if not wants_buckling:
            refusal = analysis_type_refusal(existing)
            if refusal is not None:
                return PatchResult(False, reason=refusal)
    if wants_modal:
        return PatchResult(False, reason=MODAL_BLOCK_ON_STATIC_RUN)
    if wants_buckling:
        return PatchResult(False, reason=BUCKLING_BLOCK_ON_OTHER_RUN)
    # This patcher only knows large-deflection blocks. A plasticity setting is
    # never edited or silently dropped here: it is tied to the material, so
    # changing it is done by setting up a new run.
    if analysis and analysis.get("plasticity"):
        return PatchResult(
            False,
            reason="Writing a plasticity ANALYSIS block is not supported here - "
                   "use 'Set up a new run'.",
        )
    if node is not None and _analysis_declares_plasticity(node):
        return PatchResult(
            False,
            reason="This run's ANALYSIS carries a plasticity setting, which is tied "
                   "to its material and is not edited here - use 'Set up a new run'.",
        )
    wants_block = bool(analysis and (analysis.get("nlgeom") or analysis.get("strain")))

    if node is None:
        if not wants_block:
            return PatchResult(True, new_text=source)
        return _insert_analysis_block(source, tree, analysis)

    # An ANALYSIS statement exists - it must be followed immediately by its
    # own docstring comment (render_config()'s own fixed three-line text)
    # for this function to recognise and safely replace/remove it.
    lines = source.splitlines(keepends=True)
    doc_start, doc_end = _find_following_docstring(tree, node)
    if doc_start is None:
        return PatchResult(
            False,
            reason="ANALYSIS is not followed by its own usual docstring comment - "
                   "edit it by hand.",
        )
    if not isinstance(node.value, ast.Dict):
        return PatchResult(
            False, reason="ANALYSIS is not a plain dict literal - edit it by hand.",
        )

    block_start = node.lineno
    block_end = doc_end
    # Also consume the blank line immediately before the ANALYSIS assignment
    # and the blank line immediately after its docstring, so removal leaves
    # no double-blank gap and insertion matches render_config()'s own
    # spacing exactly.
    start = block_start - 1 if lines[block_start - 2].strip() == "" else block_start
    # The blank line AFTER the block belongs to what follows it and stays, so removing a block that
    # was inserted (or written) between two blank lines restores the layout exactly.
    end = block_end if not wants_block else (
        block_end + 1 if (block_end < len(lines) and lines[block_end].strip() == "") else block_end)

    if not wants_block:
        new_source = _splice(source, start, end, [])
        # render_config() never leaves the "ANALYSIS (above) switches on..."
        # trailing comment for a run with no ANALYSIS block - remove it too
        # if present, by re-reading the result and looking for that exact
        # fixed text immediately after the VALIDATION preamble comment.
        new_source = _remove_analysis_trailer_comment(new_source)
        return _verify_and_wrap(source, new_source, {}, allow_changed={"ANALYSIS"})

    new_block = setup_run.analysis_block_lines(analysis)
    new_source = _splice(source, block_start, block_end, new_block)
    new_source = _ensure_analysis_trailer_comment(new_source, analysis)
    return _verify_and_wrap(source, new_source, {}, allow_changed={"ANALYSIS"})


MODAL_BLOCK_ON_STATIC_RUN = (
    "A modal ANALYSIS is written here only over the modal ANALYSIS of a modal run, and this run's "
    "ANALYSIS is not modal. Write a new run with the modal analysis type instead. Nothing was "
    "written.")
"""G5.1.3.c: patch_analysis never turns a run that is not modal into a modal one."""

BUCKLING_BLOCK_ON_OTHER_RUN = (
    "A buckling ANALYSIS is written here only over the buckling ANALYSIS of a buckling run, and "
    "this run's ANALYSIS is not buckling. Write a new run with the buckling analysis type instead. "
    "Nothing was written.")
"""G5.2.3.a2: patch_analysis never turns a run that is not a buckling run into one (the words of
MODAL_BLOCK_ON_STATIC_RUN)."""


def _replace_eigen_block(source: str, tree: ast.Module, node: ast.Assign,
                         analysis: dict, block_lines) -> PatchResult:
    """G5.1.3.c: the modal ANALYSIS assignment and its following docstring (the same span and
    docstring check as patch_analysis) replaced by setup_run.modal_block_lines(analysis); the block
    is judged first by analysis_options.analysis_problems (every problem refused, nothing written).
    G5.2.3.a2: one function for both eigen types (named _replace_modal_block before): `block_lines`
    is setup_run.modal_block_lines for a modal block over a modal one, setup_run.buckling_block_lines
    for a buckling block over a buckling one. No trailer is added or removed."""
    from solving import analysis_options

    problems = analysis_options.analysis_problems(analysis)
    if problems:
        return PatchResult(False, reason=" ".join(message for _, message in problems))
    doc_start, doc_end = _find_following_docstring(tree, node)
    if doc_start is None:
        return PatchResult(
            False,
            reason="ANALYSIS is not followed by its own usual docstring comment - "
                   "edit it by hand.",
        )
    if not isinstance(node.value, ast.Dict):
        return PatchResult(
            False, reason="ANALYSIS is not a plain dict literal - edit it by hand.",
        )
    new_source = _splice(source, node.lineno, doc_end, block_lines(analysis))
    return _verify_and_wrap(source, new_source, {}, allow_changed={"ANALYSIS"})


MODAL_EDIT_REFUSAL = (
    "This run is a modal analysis: its analysis settings are not edited here yet. Change "
    "\"modes\" or \"frequency_range\" in run_config.py by hand (fea presolve-check checks the "
    "file), or use the menu's Edit this run's values, or write a new run with fea setup <project> "
    "<run> --config. Nothing was written.")
"""G5.1.2.a (CRITIC_PLAN C-3): the one line of every door that would rebuild a modal ANALYSIS
(G5.1.3.c: except the guided "Edit this run's values", which edits the modal block)."""


def analysis_type_refusal(analysis: Any) -> str | None:
    """G5.1.2.a: None when an existing ANALYSIS value is static (absent, not a dictionary, no "type",
    or "type" exactly "static"); else the line that refuses to rebuild it: MODAL_EDIT_REFUSAL for a
    modal run, and for any other type word the same refusal naming that word. Called by
    patch_analysis and, before they ask or patch anything, by `fea copy-run` / `fea edit-run
    --nlgeom` (cli._copy_run_edits), the menu action "Large deflection?" of Copy a run
    (cli._copy_run_menu) and the guided "Edit this run's values" (tagging.setup_run._setup_run;
    since G5.1.3.c it edits a modal run, so there only a type word other than "static" or "modal"
    is refused with this line; since G5.2.3.a2 it edits a buckling run too, so there only a type
    word other than "static", "modal" or "buckling" is refused with this line)."""
    if not isinstance(analysis, dict) or "type" not in analysis:
        return None
    kind = analysis["type"]
    if isinstance(kind, str) and kind == "static":
        return None
    if isinstance(kind, str) and kind == "modal":
        return MODAL_EDIT_REFUSAL
    return (f"This run's ANALYSIS has the type {kind!r}, which is not \"static\": its analysis "
            f"settings are not edited here. Correct run_config.py by hand (fea presolve-check "
            f"checks the file), or write a new run with fea setup <project> <run> --config. "
            f"Nothing was written.")


def _analysis_declares_plasticity(node: ast.Assign) -> bool:
    """True when an ANALYSIS assignment is a dict literal carrying a
    "plasticity" key."""
    if not isinstance(node.value, ast.Dict):
        return False
    return any(
        isinstance(key, ast.Constant) and key.value == "plasticity"
        for key in node.value.keys
    )


def _find_following_docstring(tree: ast.Module, node: ast.Assign) -> tuple[int | None, int | None]:
    """The (start, end) 1-indexed line span of the bare string-literal
    expression statement immediately following `node` in the module body,
    or (None, None) if the next statement is not exactly that shape."""
    body = tree.body
    for i, stmt in enumerate(body):
        if stmt is node:
            if i + 1 < len(body):
                nxt = body[i + 1]
                if (isinstance(nxt, ast.Expr) and isinstance(nxt.value, ast.Constant)
                        and isinstance(nxt.value.value, str)):
                    return nxt.lineno, nxt.end_lineno
            return None, None
    return None, None


def _remove_analysis_trailer_comment(source: str) -> str:
    """
    Remove ONLY the fixed 3-line "# ANALYSIS (above) switches on..." trailer
    comment block itself - no surrounding blank line, since whatever blank
    line precedes or follows it belongs to the VALIDATION preamble comment
    or to VALIDATION/EOF either side, not to this trailer, and must be left
    exactly as it already is (render_config() itself never emits this
    trailer without also having just emitted the ANALYSIS block whose own
    removal, in patch_analysis(), already normalised the blank line before
    the preamble comment - this function only ever needs to delete three
    specific comment lines, nothing more).
    """
    markers = (
        "# ANALYSIS (above) switches on large deflection for this run. Absent,",
        "# ANALYSIS (above) switches on the strain output for this run. Absent,",
    )
    lines = source.splitlines(keepends=True)
    for i, line in enumerate(lines):
        # WINDOWS-UNTESTED [W-044]: the marker line is compared without a trailing "\r\n" so a run_config.py that holds CRLF (written in text mode on Windows, inferred not run) still has its trailer removed; for LF files this is identical | RISK: LOW | VERIFY: on a real Windows machine create a run from a config and copy a run (terminal and menu), then check run_config.py has no "\r" byte, and that `fea edit-run` on it removes the ANALYSIS trailer and leaves LF endings
        if line.rstrip("\r\n") in markers:
            del lines[i:i + 3]
            # If this left a double blank line behind (the trailer's own
            # routine is the only thing that used to separate two blank
            # lines that now sit adjacent), collapse it to one - this is
            # the one case genuinely specific to removing an interior
            # block rather than belonging to either neighbour.
            if (i < len(lines) and i > 0
                    and lines[i - 1].strip() == "" and lines[i].strip() == ""):
                del lines[i]
            elif i == len(lines) and i > 0 and lines[i - 1].strip() == "":
                del lines[i - 1]            # the trailer was the end of the file
            break
    return "".join(lines)


def _ensure_analysis_trailer_comment(source: str, analysis: dict | None = None) -> str:
    """
    Insert the fixed 3-line "# ANALYSIS (above) switches on..." trailer
    comment, with a blank line on each side, immediately after the
    VALIDATION preamble comment's own fixed 3-line block - exactly where
    render_config() places it when ANALYSIS is present. A no-op if that
    exact trailer text is already present right there.
    """
    preamble_last_line = (
        "# so it is absent here - see the bundled example projects for how it is used.\n"
    )
    from tagging import setup_run
    trailer = [t + "\n" for t in setup_run.analysis_trailer_lines(analysis or {"nlgeom": True})]
    other = [t + "\n" for t in setup_run.analysis_trailer_lines(
        {} if (analysis or {"nlgeom": True}).get("nlgeom") else {"nlgeom": True})]
    lines = source.splitlines(keepends=True)
    for i, line in enumerate(lines):
        if line == preamble_last_line:
            insert_at = i + 1
            # The other variant is already there (large deflection switched on or off by an edit):
            # replace its three lines in place instead of adding a second trailer.
            probe_other = insert_at + 1 if (insert_at < len(lines) and lines[insert_at].strip() == "") else insert_at
            if "".join(lines[probe_other:probe_other + len(other)]) == "".join(other):
                lines[probe_other:probe_other + len(other)] = trailer
                return "".join(lines)
            # Already present immediately here (possibly after one blank
            # line) - nothing to do.
            probe = insert_at + 1 if (insert_at < len(lines) and lines[insert_at].strip() == "") else insert_at
            if "".join(lines[probe:probe + len(trailer)]) == "".join(trailer):
                return source
            leading_blank_exists = insert_at < len(lines) and lines[insert_at].strip() == ""
            after_trailer_index = insert_at + (1 if leading_blank_exists else 0)
            trailing_blank_exists = (
                after_trailer_index < len(lines) and lines[after_trailer_index].strip() == ""
            )
            to_insert = list(trailer)
            if not leading_blank_exists:
                to_insert = ["\n"] + to_insert
            if not trailing_blank_exists and after_trailer_index < len(lines):
                to_insert = to_insert + ["\n"]
            lines[insert_at:insert_at] = to_insert
            break
    return "".join(lines)


def _insert_analysis_block(source: str, tree: ast.Module, analysis: dict) -> PatchResult:
    """Insert a brand-new ANALYSIS block where render_config() would put
    one for a run that previously had none - immediately after LOADS'
    own closing bracket, before the VALIDATION preamble comment.
    G8.2.3.b1 (PLAN.md A8): on a run with a load history, after HISTORY (and its docstring), where
    render_config() writes ANALYSIS on such a run."""
    loads_node = _find_assignment(tree, "LOADS")
    if loads_node is None:
        return PatchResult(
            False, reason="LOADS is not defined in this file - cannot place ANALYSIS.",
        )
    from tagging import setup_run
    block = ["", *setup_run.analysis_block_lines(analysis)]
    lines = source.splitlines(keepends=True)
    insert_at = loads_node.end_lineno  # 0-indexed slice point = after this line
    for name in ("CURVES", "HISTORY"):
        node = _find_assignment(tree, name)
        if node is not None:
            doc_start, doc_end = _find_following_docstring(tree, node)
            insert_at = max(insert_at, doc_end if doc_start is not None else node.end_lineno)
    new_lines = [line + "\n" for line in block]
    lines[insert_at:insert_at] = new_lines
    new_source = "".join(lines)
    new_source = _ensure_analysis_trailer_comment(new_source, analysis)
    return _verify_and_wrap(source, new_source, {}, allow_changed={"ANALYSIS"})


def _verify_and_wrap(original_source: str, new_source: str,
                     expected: dict[str, Any],
                     allow_changed: set[str] = frozenset()) -> PatchResult:
    """
    The mandatory safety gate every patch function above routes its
    candidate text through before it is ever handed back as something a
    caller should write: re-parse (must still be syntactically valid),
    re-import with the same mechanism run.py uses, confirm every
    `expected` value (where given - None means "just confirm it loads and
    nothing else broke") matches, and confirm every OTHER top-level
    assignment's own repr is unchanged from the original module.

    `allow_changed`: names this specific patch is deliberately allowed to
    have changed, beyond what `expected` already names explicitly (used
    for e.g. a VALIDATION literal edit, where the whole VALIDATION dict's
    repr legitimately differs but no single top-level NAME is being
    cross-checked against a plain expected value the way MATERIAL is).
    """
    try:
        ast.parse(new_source)
    except SyntaxError as exc:
        return PatchResult(False, reason=f"Internal error: patch produced invalid Python ({exc}).")

    import tempfile
    # WINDOWS-UNTESTED [W-052]: on Windows the cleanup of a TemporaryDirectory under %TEMP% can raise PermissionError (a virus scanner or an unclosed handle on the imported run_config.py copy), and %TEMP% can hold a non-ASCII user name or an 8.3 short name; this folder is a validation throwaway, so ignore_cleanup_errors=True (Python 3.10+, the project is 3.12) lets a failed cleanup leave a stray temp folder silently instead of raising after the validation already passed (macOS and Linux differ only when a cleanup would have raised) | RISK: LOW | VERIFY: on a real Windows machine with antivirus active create, copy and edit a run and confirm no cleanup error appears and the validation result is unchanged; note any stray tmp folders left under %TEMP%
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        old_path = Path(tmp) / "_old.py"
        new_path = Path(tmp) / "_new.py"
        old_path.write_text(original_source, encoding="utf-8")
        new_path.write_text(new_source, encoding="utf-8")
        try:
            old_module = _load_config_module(old_path, "_patch_check_old")
            new_module = _load_config_module(new_path, "_patch_check_new")
        except Exception as exc:  # noqa: BLE001 - any load failure is a refusal, not a crash
            return PatchResult(False, reason=f"Internal error: patched file failed to load ({exc}).")

        for name, value in expected.items():
            if value is None:
                continue
            if getattr(new_module, name, None) != value:
                return PatchResult(
                    False,
                    reason=f"Internal error: patched {name} does not equal the intended value.",
                )

        old_names = {n for n in dir(old_module) if not n.startswith("_")}
        new_names = {n for n in dir(new_module) if not n.startswith("_")}
        # Names allowed to differ: only those this specific patch intended
        # to change - named explicitly in `expected` or `allow_changed`.
        intended_names = set(expected) | set(allow_changed)
        for name in (old_names | new_names) - intended_names:
            old_value = getattr(old_module, name, _MISSING)
            new_value = getattr(new_module, name, _MISSING)
            if repr(old_value) != repr(new_value):
                return PatchResult(
                    False,
                    reason=f"Internal error: patch unexpectedly changed '{name}'.",
                )

    return PatchResult(True, new_text=new_source)


_MISSING = object()


def _same_value(a: Any, b: Any) -> bool:
    """Exact equality, nested lists and dicts included; bool stays distinct from the numbers
    it compares equal to (True == 1)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_value(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same_value(x, y) for x, y in zip(a, b))
    return a == b


def dof_multiset(dof: Any) -> list[int] | None:
    """G5.2.2.b3 (B2): a support's dof list read as a SET of directions: the whole numbers of a list
    or a tuple, sorted (a repeat stays, so [1, 1] is never [1]); None when `dof` is not a list or
    tuple of whole numbers (true/false are not numbers here). [3, 2, 1] and (1, 2, 3) give
    [1, 2, 3], fully fixed."""
    if isinstance(dof, (list, tuple)) and all(type(d) is int for d in dof):
        return sorted(dof)
    return None


def same_entry(a: Any, b: Any) -> bool:
    """One CONSTRAINTS or LOADS entry against another: _same_value on every key, except that a
    "dof" of whole numbers is compared as a set (dof_multiset; G5.2.2.b3 A4: a support written
    [3, 2, 1] equals the [1, 2, 3] the questions write, so it is never rewritten in another order).
    Used by the guided edit's round trip (setup_run._guided_edit_problem) and by this patcher."""
    if not (isinstance(a, dict) and isinstance(b, dict)):
        return _same_value(a, b)
    if a.keys() != b.keys():
        return False
    for key in a:
        if key == "dof":
            first, second = dof_multiset(a[key]), dof_multiset(b[key])
            if first is not None and second is not None:
                if first != second:
                    return False
                continue
        if not _same_value(a[key], b[key]):
            return False
    return True


def _same_entries(old: Any, new: Any) -> bool:
    """CONSTRAINTS / LOADS: the same entries in the same order, or the same entries in another
    order (the guided questions walk the tags alphabetically; a hand-written file need not).
    Each pair through same_entry (G5.2.2.b3: a dof compared as a set)."""
    if _same_value(old, new):
        return True
    if (not isinstance(old, (list, tuple)) or not isinstance(new, (list, tuple))
            or len(old) != len(new)):
        return False
    remaining = list(new)
    for entry in old:
        for i, candidate in enumerate(remaining):
            if same_entry(entry, candidate):
                del remaining[i]
                break
        else:
            return False
    return True


_GRAVITY_UNCHANGED = object()
"""patch_setup_values default for `gravity`: the GRAVITY block is not part of this patch and is
left exactly as it is (every caller written before the guided gravity question)."""


def same_gravity(a: Any, b: Any) -> bool:
    """True when two raw GRAVITY values (dict or None) mean the same gravity: both absent, or
    the same direction (compared as unit vectors) and the same g, each read through
    parse_gravity - so a block with no "g" equals one with g = 9810, and [0, -2, 0] equals
    [0, -1, 0]. A malformed value raises PipelineError. The "curve" of a load history is not read
    here (G8.2.3.b1: patch_setup_values compares it beside this, _gravity_curve)."""
    from solving.gravity_options import parse_gravity
    first, second = parse_gravity(a), parse_gravity(b)
    if first is None or second is None:
        return first is None and second is None
    return first.unit_direction == second.unit_direction and first.g == second.g


def _gravity_curve(gravity: Any) -> Any:
    """G8.2.3.b1: the "curve" a raw GRAVITY value names (None for none or no gravity)."""
    return gravity.get("curve") if isinstance(gravity, dict) else None


def _plain_value(value: Any) -> Any:
    """`value` with every tuple made a list, so (0.0, 1.0) equals [0, 1] by value."""
    if isinstance(value, dict):
        return {key: _plain_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_value(item) for item in value]
    return value


def same_curve(a: Any, b: Any) -> bool:
    """G8.2.3.b1 (PLAN.md E5): two CURVES entries mean the same curve BY VALUE: each built by
    core.load_curves.curve_from_spec, the same shape and the same parameters, so 3 equals 3.0 and a
    parameter left out equals the module's default for it. A spec the module refuses is compared
    as written (_same_value)."""
    from core import load_curves
    try:
        first, second = load_curves.curve_from_spec(a), load_curves.curve_from_spec(b)
    except (load_curves.LoadCurveError, TypeError, ValueError, AttributeError):
        return _same_value(a, b)
    return (first.shape == second.shape
            and _same_value(_plain_value(first.parameters), _plain_value(second.parameters)))


def same_curves(a: Any, b: Any) -> bool:
    """G8.2.3.b1: two raw CURVES values hold the same names, each the same curve (same_curve);
    the order of the names is not compared. None equals only None."""
    if not (isinstance(a, dict) and isinstance(b, dict)):
        return _same_value(a, b)
    return a.keys() == b.keys() and all(same_curve(a[name], b[name]) for name in a)


_CSV_COMMENT = "# curve "
_CSV_COMMENT_WORDS = ": points read at setup from "


def csv_comment_span(text: str) -> tuple[int, int, list[str]] | None:
    """G8.2.3.b1: (first line, CURVES' last line, the comment lines) of the CURVES assignment and
    the comment lines render_config writes right above it for curves read from a CSV file
    ("# curve <name>: points read at setup from ..."), lines 1-indexed as ast gives them; None
    when the file has no CURVES assignment."""
    tree = ast.parse(text)
    node = _find_assignment(tree, "CURVES")
    if node is None:
        return None
    lines = text.splitlines()
    start = node.lineno
    while (start >= 2 and lines[start - 2].startswith(_CSV_COMMENT)
           and _CSV_COMMENT_WORDS in lines[start - 2]):
        start -= 1
    return start, node.end_lineno, lines[start - 1:node.lineno - 1]


def _patch_history_blocks(text: str, curves: Any, history: Any,
                          curve_comments: list[str] | None) -> PatchResult:
    """G8.2.3.b1 (PLAN.md E5): CURVES (with the CSV comment lines above it) and HISTORY replaced in
    place, each ONLY when it differs by value from the file's (same_curves; HISTORY by _same_value,
    3 == 3.0), or for CURVES when its comment lines differ: the assignment only, by the lines
    render_config writes (setup_run.history_block_lines); the docstrings stay. A block absent from
    the file is refused (a load history is never added or removed here)."""
    from tagging import setup_run

    module_values = {}
    tree = ast.parse(text)
    for name in ("CURVES", "HISTORY"):
        node = _find_assignment(tree, name)
        if node is None or not isinstance(node.value, ast.Dict):
            return PatchResult(False, reason=f"{name} is not a plain dictionary literal - edit it "
                                             f"by hand.")
        try:
            module_values[name] = ast.literal_eval(node.value)
        except ValueError:
            return PatchResult(False, reason=f"{name} is not a plain dictionary literal - edit it "
                                             f"by hand.")
    if curves is not _HISTORY_UNCHANGED:
        span = csv_comment_span(text)
        comments = list(curve_comments or [])
        if not same_curves(module_values["CURVES"], curves) or span[2] != comments:
            body = setup_run.history_block_lines(curves, None)
            body = body[:body.index("}") + 1]
            text = _splice(text, span[0], span[1], comments + body)
    if history is not _HISTORY_UNCHANGED and not _same_value(module_values["HISTORY"], history):
        node = _find_assignment(ast.parse(text), "HISTORY")
        text = _splice(text, node.lineno, node.end_lineno,
                       setup_run.history_block_lines(None, history)[:1])
    return PatchResult(True, new_text=text)


_HISTORY_UNCHANGED = object()
"""patch_setup_values default for `curves` and `history`: the block is not part of this patch."""


def _patch_gravity(text: str, gravity: dict | None) -> PatchResult:
    """Insert, replace or remove the GRAVITY block in `text` (the caller has checked that the
    value changes). Insert: where render_config() writes it, after SYMMETRY_PLANE and its
    docstring if there is one, else after LOADS. Replace: the assignment only. Remove: the
    assignment, its blank line before, and its docstring when that is the generated one."""
    from tagging import setup_run

    tree = ast.parse(text)
    node = _find_assignment(tree, "GRAVITY")
    if node is None:
        if gravity is None:
            return PatchResult(True, new_text=text)
        anchor = None
        plane = _find_assignment(tree, "SYMMETRY_PLANE")
        if plane is not None:
            doc_start, doc_end = _find_following_docstring(tree, plane)
            anchor = doc_end if doc_start is not None else plane.end_lineno
        else:
            loads_node = _find_assignment(tree, "LOADS")
            if loads_node is None:
                return PatchResult(False, reason="LOADS is not defined in this file.")
            anchor = loads_node.end_lineno
        if not text.endswith("\n"):
            text += "\n"
        return PatchResult(True, new_text=_splice(
            text, anchor + 1, anchor, ["", *setup_run._gravity_lines(gravity)]))
    if not isinstance(node.value, ast.Dict):
        return PatchResult(False, reason="GRAVITY is not a plain dictionary literal - edit it by hand.")
    if gravity is not None:
        return PatchResult(True, new_text=_splice(
            text, node.lineno, node.end_lineno, setup_run._gravity_lines(gravity)[:1]))
    doc_start, doc_end = _find_following_docstring(tree, node)
    generated = False
    if doc_start is not None:
        following = tree.body[tree.body.index(node) + 1]
        generated = following.value.value.startswith("Self-weight: a body load on the whole part")
    end = doc_end if generated else node.end_lineno
    lines = text.splitlines(keepends=True)
    start = node.lineno - 1 if node.lineno >= 2 and lines[node.lineno - 2].strip() == "" else node.lineno
    return PatchResult(True, new_text=_splice(text, start, end, []))


def _literal_text(value: Any) -> str:
    """G7.1.2.f: a value of a CENTRIFUGAL key as the source text render_config() style writes it: a
    number by _number_repr (exact), a text in double quotes (json.dumps), a list as [a, b, c]."""
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_literal_text(item) for item in value) + "]"
    if isinstance(value, str):
        return json.dumps(value)
    return _number_repr(value)


def _char_offset(lines: list[str], lineno: int, col: int) -> int:
    """The index in the text of (lineno, col) as ast gives them: `col` counts UTF-8 bytes of its
    line, so a line with a non-ASCII character before the place is counted right."""
    before = sum(len(line) for line in lines[:lineno - 1])
    return before + len(lines[lineno - 1].encode("utf-8")[:col].decode("utf-8"))


def patch_centrifugal(source: str, changes: dict[str, Any]) -> PatchResult:
    """
    G7.1.2.f (PLAN Amendment A2): change the values of named keys of the CENTRIFUGAL block in place,
    beside _patch_gravity. `changes`: CENTRIFUGAL key -> the value to write (from
    tagging.copy_run.centrifugal_change, already judged by the block's one parser). ONLY the source
    span of each named key's VALUE is replaced (by _literal_text); the keys, their order, the other
    values, the spacing and any comment on the line stay byte for byte. Verified by _verify_and_wrap:
    the new CENTRIFUGAL equals the old with exactly `changes` put in, and every other top-level name
    is unchanged by repr.

    Refused (ok False, nothing to write): no CENTRIFUGAL assignment; a value that is not a plain
    dictionary literal with text keys; a key to change that the literal does not hold, or holds more
    than once.
    """
    tree = ast.parse(source)
    node = _find_assignment(tree, "CENTRIFUGAL")
    if node is None:
        return PatchResult(False, reason="CENTRIFUGAL is not defined in this file.")
    plain = "CENTRIFUGAL is not a plain dictionary literal - edit it by hand."
    if not isinstance(node.value, ast.Dict):
        return PatchResult(False, reason=plain)
    try:
        old_value = ast.literal_eval(node.value)
    except (ValueError, TypeError, SyntaxError):
        return PatchResult(False, reason=plain)
    spans: list[tuple[int, int, str]] = []
    lines = source.splitlines(keepends=True)
    for key, value in changes.items():
        found = [v for k, v in zip(node.value.keys, node.value.values)
                 if isinstance(k, ast.Constant) and k.value == key]
        if len(found) != 1:
            return PatchResult(False, reason=(
                f"CENTRIFUGAL {'has no' if not found else 'names more than once the'} key '{key}' - "
                f"edit it by hand."))
        target = found[0]
        start = _char_offset(lines, target.lineno, target.col_offset)
        end = _char_offset(lines, target.end_lineno, target.end_col_offset)
        spans.append((start, end, _literal_text(value)))
    new_source = source
    for start, end, text in sorted(spans, reverse=True):
        new_source = new_source[:start] + text + new_source[end:]
    return _verify_and_wrap(source, new_source, {"CENTRIFUGAL": {**old_value, **changes}})


def patch_setup_values(source: str, material: str, constraints: list[dict], loads: list[dict],
                       symmetry_plane: str | None, analysis: dict | None,
                       gravity: Any = _GRAVITY_UNCHANGED, *, curves: Any = _HISTORY_UNCHANGED,
                       history: Any = _HISTORY_UNCHANGED,
                       curve_comments: list[str] | None = None) -> PatchResult:
    """
    The guided "Edit this run's values" writes through this: only the top-level assignments
    whose VALUE changed are replaced, each by the exact text render_config() would write for it;
    every other byte of the file (the docstring, hand-written comments, ELEMENT_SIZE, the
    VALIDATION block, spacing) is left as it is. Answering every question with its default
    changes nothing, so the file comes back byte-identical.

    A changed value whose assignment is not in the shape the patcher knows is refused, with the
    reason, and nothing is written. The result is verified by re-importing it: every intended
    value equal exactly, every other top-level name unchanged.

    gravity: the new GRAVITY value ({"direction": [...], "g": ...} or None for none). Added after
    LOADS (and after SYMMETRY_PLANE, where render_config() puts it), replaced in place (only the
    assignment: its docstring and comments stay) or removed together with its docstring when
    that is the usual generated one. Compared through parse_gravity, so a block without "g" or
    with another way of writing the same direction counts as unchanged. Left alone when not given.
    G8.2.3.b1: its "curve" (a load history) is compared beside that, and a change of it alone
    replaces the assignment.

    curves, history, curve_comments (G8.2.3.b1, the guided edit of a run with a load history): the
    new CURVES and HISTORY, each patched in place only when it differs BY VALUE (same_curves; a
    HISTORY of 3 equals one of 3.0), and the CSV comment lines above CURVES (curve_comments, as
    they are to stand; CURVES is rewritten when they differ too). Left alone when not given.
    """
    import tempfile
    from tagging import setup_run

    def load(text: str, name: str) -> ModuleType:
        # WINDOWS-UNTESTED [W-052]: on Windows the cleanup of a TemporaryDirectory under %TEMP% can raise PermissionError (a virus scanner or an unclosed handle on the imported run_config.py copy), and %TEMP% can hold a non-ASCII user name or an 8.3 short name; this folder is a validation throwaway, so ignore_cleanup_errors=True (Python 3.10+, the project is 3.12) lets a failed cleanup leave a stray temp folder silently instead of raising after the validation already passed (macOS and Linux differ only when a cleanup would have raised) | RISK: LOW | VERIFY: on a real Windows machine with antivirus active create, copy and edit a run and confirm no cleanup error appears and the validation result is unchanged; note any stray tmp folders left under %TEMP%
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            path = run_layout.config_file(Path(tmp))
            path.write_text(text, encoding="utf-8")
            return _load_config_module(path, name)

    try:
        old = load(source, "_setup_patch_old")
    except Exception as exc:  # noqa: BLE001 - an unreadable file is a refusal, not a crash
        return PatchResult(False, reason=f"The existing run_config.py cannot be read ({exc}).")

    # G5.1.3.c: a modal block is kept as well (the guided edit of a modal run); patch_analysis
    # writes it only over the modal ANALYSIS of a modal run, and the check below compares it.
    # G5.2.3.a2: a buckling block likewise (is_buckling beside is_modal; the guided edit of a
    # buckling run), written only over the buckling ANALYSIS of a buckling run.
    from solving import analysis_options
    new_analysis = (analysis if analysis and (analysis_options.is_modal(analysis)
                                              or analysis_options.is_buckling(analysis)
                                              or analysis.get("nlgeom") or analysis.get("plasticity")
                                              or analysis.get("strain")) else None)
    old_analysis = getattr(old, "ANALYSIS", None)
    old_plane = getattr(old, "SYMMETRY_PLANE", None) or None
    text = source

    def entry_patch(name: str, lines_for: Any, entries: list[dict]) -> PatchResult | None:
        node = _find_assignment(ast.parse(text), name)
        if (node is None or not isinstance(node.value, ast.List)
                or _literal_eval_dict_entries(node.value) is None):
            return PatchResult(False, reason=f"{name} is not a plain list of literal entries - "
                                             f"edit it by hand.")
        return PatchResult(True, new_text=_splice(
            text, node.lineno, node.end_lineno, [f"{name} = [", *lines_for(entries), "]"]))

    if getattr(old, "MATERIAL", None) != material:
        result = patch_material(text, material)
        if not result.ok:
            return result
        text = result.new_text

    for name, lines_for, entries in (("CONSTRAINTS", setup_run._constraint_lines, constraints),
                                     ("LOADS", setup_run._load_lines, loads)):
        if not _same_entries(getattr(old, name, None), entries):
            result = entry_patch(name, lines_for, entries)
            if not result.ok:
                return result
            text = result.new_text

    if old_plane != (symmetry_plane or None):
        tree = ast.parse(text)
        node = _find_assignment(tree, "SYMMETRY_PLANE")
        lines = text.splitlines(keepends=True)
        if node is None:                                   # absent -> declared
            loads_node = _find_assignment(tree, "LOADS")
            if loads_node is None:
                return PatchResult(False, reason="LOADS is not defined in this file.")
            text = _splice(text, loads_node.end_lineno + 1, loads_node.end_lineno,
                           ["", *setup_run._symmetry_lines(symmetry_plane)])
        else:
            doc_start, doc_end = _find_following_docstring(tree, node)
            if doc_start is None:
                return PatchResult(False, reason="SYMMETRY_PLANE is not followed by its own usual "
                                                 "docstring comment - edit it by hand.")
            if symmetry_plane:                             # declared -> another plane
                text = _splice(text, node.lineno, doc_end, setup_run._symmetry_lines(symmetry_plane))
            else:                                          # declared -> none
                start = node.lineno - 1 if lines[node.lineno - 2].strip() == "" else node.lineno
                text = _splice(text, start, doc_end, [])

    if gravity is not _GRAVITY_UNCHANGED:
        try:
            gravity_changed = (not same_gravity(getattr(old, "GRAVITY", None), gravity)
                               or _gravity_curve(getattr(old, "GRAVITY", None)) != _gravity_curve(gravity))
            if gravity is not None:
                from solving.gravity_options import parse_gravity
                parse_gravity(gravity)
        except PipelineError as exc:
            return PatchResult(False, reason=f"GRAVITY is not valid ({exc}).")
        if gravity_changed:
            result = _patch_gravity(text, gravity)
            if not result.ok:
                return result
            text = result.new_text

    if curves is not _HISTORY_UNCHANGED or history is not _HISTORY_UNCHANGED:
        result = _patch_history_blocks(text, curves, history, curve_comments)
        if not result.ok:
            return result
        text = result.new_text

    if not _same_value(old_analysis, new_analysis):
        result = patch_analysis(text, analysis)
        if not result.ok:
            return result
        text = result.new_text

    try:
        patched = load(text, "_setup_patch_new")
    except Exception as exc:  # noqa: BLE001
        return PatchResult(False, reason=f"Internal error: patched file failed to load ({exc}).")
    intended = {"MATERIAL": material, "CONSTRAINTS": constraints, "LOADS": loads,
                "SYMMETRY_PLANE": symmetry_plane or None, "ANALYSIS": new_analysis}
    if gravity is not _GRAVITY_UNCHANGED:
        intended["GRAVITY"] = gravity
    if curves is not _HISTORY_UNCHANGED:
        intended["CURVES"] = curves
    if history is not _HISTORY_UNCHANGED:
        intended["HISTORY"] = history
    for name, value in intended.items():
        got = getattr(patched, name, None)
        if name in ("CONSTRAINTS", "LOADS"):
            same = _same_entries(got, value)
        elif name == "GRAVITY":
            try:
                same = (same_gravity(got, value)        # through parse_gravity, never ==
                        and _gravity_curve(got) == _gravity_curve(value))
            except PipelineError:
                same = False
        elif name == "CURVES":
            same = same_curves(got, value)
        elif name in ("ANALYSIS", "HISTORY"):
            same = _same_value(got, value)
        else:
            same = got == value
        if not same:
            return PatchResult(False, reason=f"Internal error: patched {name} does not equal "
                                             f"the intended value. Nothing was written.")
    old_names = {n for n in dir(old) if not n.startswith("_")}
    new_names = {n for n in dir(patched) if not n.startswith("_")}
    for name in (old_names | new_names) - set(intended):
        if repr(getattr(old, name, _MISSING)) != repr(getattr(patched, name, _MISSING)):
            return PatchResult(False, reason=f"Internal error: patch unexpectedly changed '{name}'. "
                                             f"Nothing was written.")
    return PatchResult(True, new_text=text)


def check_validation_consistency(loads: list[dict], validation: dict | None) -> str | None:
    """
    Compare VALIDATION's own "force"/"direction" against the LOADS entry
    named by VALIDATION["target"], if both are present.

    Returns a plain warning string if they disagree in sign or magnitude,
    or in axis, else None (nothing to warn about - this includes the
    common case of no VALIDATION, or a VALIDATION with no "force" key,
    neither of which is an inconsistency to report).
    """
    if not validation or "force" not in validation:
        return None
    target = validation.get("target")
    direction = validation.get("direction")
    matches = [e for e in loads if e.get("target") == target and e.get("type") == "force"]
    if len(matches) != 1:
        return None
    vector = matches[0]["vector"]
    if direction is None or not (0 <= direction < len(vector)):
        return None
    load_component = vector[direction]
    validation_force = validation["force"]
    if abs(load_component - validation_force) > 1e-9:
        return (
            f"VALIDATION force ({validation_force:g}) disagrees with the LOADS "
            f"component along direction {direction} ({load_component:g}) for "
            f"target '{target}'."
        )
    return None


def check_validation_matches_loads(loads: list[dict], validation: dict | None) -> str | None:
    """
    Strict, solve-time version of the same idea as check_validation_consistency()
    above, used by run.py as a hard refusal rather than copy_run_menu's soft
    "update to match?" prompt. Deliberately a SEPARATE function rather than a
    change to check_validation_consistency(), because the two have genuinely
    different contracts that a shared implementation cannot satisfy at once:

      - check_validation_consistency() matches only when exactly ONE force-type
        LOADS entry targets VALIDATION["target"] (len(matches) != 1: return None,
        a deliberate no-op for the copy-run UI, which only ever edits a single
        force) and uses a flat absolute tolerance (1e-9).
      - This function SUMS the vector component along VALIDATION["direction"]
        over EVERY force-type entry in LOADS (not filtered by target - a run
        can validate against the combined effect of multiple loads along one
        axis) and uses a relative tolerance (1e-3, with an absolute floor of
        1e-9 for a near-zero comparison), per this feature's own task.

    For the "pressure" key: compares ABSOLUTE MAGNITUDE only against every
    pressure-type LOADS entry's own "magnitude", never signed. Checked during
    this task's own P4 read of postprocessing/validation.py: both
    validate_cantilever_udl's analytical_spec["pressure"] and
    cantilever_udl_tip_deflection() consume `abs(pressure)` internally, and the
    validator carries its own SEPARATE "expected_sign" spec key specifically
    for sign-checking the measured deflection direction - a strong signal that
    this codebase does not treat a pressure value's sign alone as trustworthy.
    Comparing magnitude only here is intentionally more lenient on sign than
    the force rule, not an oversight.

    Returns a plain, failure-ready message (naming both numbers and where each
    is defined) if they disagree. Also returns a message when VALIDATION has
    "pressure" and LOADS holds no pressure-type entry at all (the load is
    absent; the message names the VALIDATION value and the load types present).
    Returns None if there is nothing to check (no VALIDATION, VALIDATION has
    neither "force"+"direction" nor "pressure" - for example nafems_le10 - or
    VALIDATION has "force" without "direction"), or if the numbers agree.
    Also refuses a pressure VALIDATION when LOADS holds any force-type entry beside the
    pressure load (2026-11-13, D2: the udl closed form knows only the pressure).
    Not covered (known, still open): a pressure load on another tag than the one
    intended (no input names it), several pressure loads of which one matches, and a block
    carrying both "force"+"direction" and "pressure" (returns early above).
    """
    if not validation:
        return None

    if "force" in validation and "direction" in validation:
        direction = validation["direction"]
        if not isinstance(direction, int):
            return None
        total = 0.0
        for entry in loads:
            if entry.get("type") != "force":
                continue
            vector = entry.get("vector", [])
            if 0 <= direction < len(vector):
                total += float(vector[direction])
        validation_force = float(validation["force"])
        tolerance = max(1e-3 * max(abs(validation_force), abs(total)), 1e-9)
        if abs(total - validation_force) > tolerance:
            return (
                f"VALIDATION force ({validation_force:g}, run_config.py's "
                f"VALIDATION block) disagrees with the load actually applied "
                f"({total:g} N, the sum of LOADS' force component(s) along "
                f"direction {direction}) - the validation would compare "
                f"against a different load than the one applied."
            )
        return None

    if "pressure" in validation:
        validation_pressure = abs(float(validation["pressure"]))
        pressure_loads = [e for e in loads if e.get("type") == "pressure"]
        if not pressure_loads:
            # The pressure load is ABSENT (not a magnitude disagreement): without this refusal a
            # udl VALIDATION block on a run with, say, a force load passed setup and the solve
            # compared the beam against the udl closed form (a false PASS, measured 2026-11-05).
            present = sorted({str(e.get("type")) for e in loads})
            present_text = ", ".join(present) if present else "none (LOADS is empty)"
            return (
                f"VALIDATION pressure ({validation_pressure:g} MPa magnitude, "
                f"run_config.py's VALIDATION block) has no pressure load to "
                f"check against: LOADS holds no pressure-type entry (load "
                f"type(s) present: {present_text}). The pressure load is "
                f"absent - this is not a magnitude mismatch. Add a pressure "
                f"load, or remove the pressure validation."
            )
        magnitudes = [abs(float(e["magnitude"])) for e in pressure_loads]
        tolerance = max(1e-3 * max(validation_pressure, max(magnitudes)), 1e-9)
        if not any(abs(validation_pressure - m) <= tolerance for m in magnitudes):
            applied = ", ".join(f"{m:g}" for m in magnitudes)
            return (
                f"VALIDATION pressure ({validation_pressure:g} MPa magnitude, "
                f"run_config.py's VALIDATION block) disagrees with the load "
                f"actually applied ({applied} MPa magnitude, LOADS' pressure "
                f"entry/entries) - the validation would compare against a "
                f"different load than the one applied."
            )
        # An extra FORCE load beside the pressure load: the udl closed form knows only the pressure,
        # so the solve would compare a beam under pressure AND force against it (measured 2026-11-05,
        # TEST_1 item 9: a false PASS). Refused, same as the absent-pressure case above.
        force_loads = [e for e in loads if e.get("type") == "force"]
        if force_loads:
            targets = ", ".join(sorted({str(e.get("target")) for e in force_loads}))
            return (
                f"VALIDATION pressure ({validation_pressure:g} MPa magnitude, "
                f"run_config.py's VALIDATION block) is checked against the pressure "
                f"load alone, but LOADS also holds {len(force_loads)} force load(s) "
                f"(on: {targets}). The extra force would change the beam's deflection "
                f"and the check would compare a different load case against the closed "
                f"form. Remove the force load(s) from LOADS, or remove the pressure "
                f"validation."
            )
        return None

    return None
