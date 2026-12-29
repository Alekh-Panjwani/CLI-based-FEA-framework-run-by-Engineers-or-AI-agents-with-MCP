"""Loader of mcp_server/coverage.json: the ONE place of the per-command table of the MCP door.

Only the section "runner" is read and checked here (argv template, typed parameters, body keys,
status words with their exit code and envelope word, path keys, timeout, writes, and the optional
slot "stdin" that names the ONE parameter whose JSON text goes to the child's standard input, and
the optional slot "precheck" that names ONE check of the runner which judges the typed values of
the command TOGETHER before the launch, by the pipeline's own rules). Sections this
loader does not know are ignored (GM.5.2.a extends the file). A file that is not JSON, or whose
"runner" section is malformed, raises CoverageError: there is never a default table.

The file is RUN-TIME data of runner.py: an edit of it changes what the server executes.
Standard library only; importing this module prints nothing.
"""
import json
from pathlib import Path

COVERAGE_FILE_NAME = "coverage.json"
SECTION = "runner"

ENTRIES = ("cli", "module")
PARAMETER_TYPES = ("project", "run", "flag", "positive_int", "positive_number", "choice", "tag_name",
                   "vector3", "json_object", "new_project_name", "new_run_name", "step_path", "stdin_json",
                   "field_list", "report_scale", "job_id",
                   "number", "tag_number", "tag_axis", "material_name",     # the four of edit_run (GM.20.2.b1)
                   "number_list",     # the sizes of start_convergence_study (GM.20.2.b3)
                   "field_key",       # the ONE field of render_picture (GM.20.2.c1)
                   "watch_list",      # the watched quantities of start_convergence_study (G6.5.6.a)
                   "allow_object")    # its allowable changes in percent (G6.5.6.a)
# The type whose value never stands in the argv: it reaches the child as JSON text on standard
# input, named by the command's optional slot "stdin".
STDIN_TYPE = "stdin_json"
STDIN_FIELD = "stdin"
# The optional slot "precheck" (G6.5.6.a): the name of ONE check of the runner (runner._precheck)
# that judges the command's typed values together, after each value passed its type and the
# project and run passed the guard, and BEFORE the launch. Each name maps to the parameters the
# check reads: an entry that names a check must declare every one of them.
PRECHECK_FIELD = "precheck"
PRECHECKS = {
    # start-study: the study's own parsers of --auto, --watch and --allow (tools.convergence);
    # change_limits is the parameter handed on as --allow (no tool parameter name holds "allow")
    "convergence_words": ("sizes", "force", "watch", "change_limits", "auto", "ratio", "max_steps"),
}
ENVELOPE_WORDS = ("ok", "error", "untrusted", "resource_stop")   # "refused" never comes from a body
REQUIRED_FIELDS = ("tool", "entry", "module", "argv", "parameters", "exclusive", "body", "statuses",
                   "path_keys", "timeout_s", "writes")
TEMPLATE_FORMS = (("value",), ("flag", "word"), ("option", "value"), ("joined", "value"), ("project_dir",))


class CoverageError(ValueError):
    """coverage.json cannot be used as the runner's table."""


def default_file() -> Path:
    """The coverage file that ships beside this module."""
    return Path(__file__).resolve().with_name(COVERAGE_FILE_NAME)


def _fail(where: str, what: str):
    raise CoverageError(f"coverage file: {where}: {what}")


def _is_int(value) -> bool:
    return type(value) is int


def _check_template(name: str, argv, parameters: dict) -> None:
    if type(argv) is not list:
        _fail(name, "'argv' is not a list")
    for item in argv:
        if type(item) is str:
            continue
        if type(item) is not dict or tuple(sorted(item)) not in {tuple(sorted(f)) for f in TEMPLATE_FORMS}:
            _fail(name, f"argv item {item!r} is not a word or a known template form")
        referred = item.get("value", item.get("flag", item.get("project_dir")))
        if referred not in parameters:
            _fail(name, f"argv item {item!r} names a parameter that is not declared")
        if any(type(text) is not str for text in item.values()):
            _fail(name, f"argv item {item!r} holds a value that is not a text")


def _check_command(name: str, entry) -> None:
    if type(entry) is not dict:
        _fail(name, "the entry is not an object")
    for field in REQUIRED_FIELDS:
        if field not in entry:
            _fail(name, f"required field '{field}' is missing")
    if entry["tool"] is not None and type(entry["tool"]) is not str:
        _fail(name, "'tool' is neither null nor a text")
    if entry["entry"] not in ENTRIES:
        _fail(name, f"'entry' is not one of {ENTRIES}")
    if entry["entry"] == "module" and (type(entry["module"]) is not str or not entry["module"]):
        _fail(name, "'module' must name the module of a module entry")
    parameters = entry["parameters"]
    if type(parameters) is not dict:
        _fail(name, "'parameters' is not an object")
    for key, spec in parameters.items():
        if type(spec) is not dict or spec.get("type") not in PARAMETER_TYPES or type(spec.get("required")) is not bool:
            _fail(name, f"parameter '{key}' needs a known 'type' and a true / false 'required'")
        if spec["type"] == "choice":
            choices = spec.get("choices")
            if type(choices) is not list or not choices or any(type(c) is not str for c in choices):
                _fail(name, f"parameter '{key}' needs a non-empty list of 'choices'")
    _check_template(name, entry["argv"], parameters)
    on_stdin = [key for key, spec in parameters.items() if spec["type"] == STDIN_TYPE]
    if STDIN_FIELD in entry:
        if entry[STDIN_FIELD] not in parameters or parameters[entry[STDIN_FIELD]]["type"] != STDIN_TYPE:
            _fail(name, f"'{STDIN_FIELD}' must name a declared parameter of the type {STDIN_TYPE}")
        if on_stdin != [entry[STDIN_FIELD]]:
            _fail(name, f"only the parameter named by '{STDIN_FIELD}' may have the type {STDIN_TYPE}")
    elif on_stdin:
        _fail(name, f"parameter '{on_stdin[0]}' has the type {STDIN_TYPE} and the entry has no "
                    f"'{STDIN_FIELD}' slot that names it: its value would reach nothing")
    for item in entry["argv"]:
        if type(item) is dict and parameters[item.get("value", item.get("flag", item.get("project_dir")))]["type"] == STDIN_TYPE:
            _fail(name, f"argv item {item!r} names a parameter of the type {STDIN_TYPE}: it never stands in the argv")
    if PRECHECK_FIELD in entry:
        check = entry[PRECHECK_FIELD]
        if type(check) is not str or check not in PRECHECKS:
            _fail(name, f"'{PRECHECK_FIELD}' must name one of the runner's checks {sorted(PRECHECKS)}")
        missing = [key for key in PRECHECKS[check] if key not in parameters]
        if missing:
            _fail(name, f"'{PRECHECK_FIELD}' {check!r} reads the parameters {missing}, which the entry "
                        f"does not declare")
    exclusive = entry["exclusive"]
    if type(exclusive) is not list or any(
            type(group) is not list or any(key not in parameters for key in group) for group in exclusive):
        _fail(name, "'exclusive' is not a list of lists of declared parameters")
    body = entry["body"]
    if type(body) is not dict or set(body) != {"command", "status_key", "exit_code_key"}:
        _fail(name, "'body' must hold exactly command, status_key and exit_code_key")
    if body["command"] is not None and type(body["command"]) is not str:
        _fail(name, "'body.command' is neither null nor a text")
    if type(body["status_key"]) is not str:
        _fail(name, "'body.status_key' is not a text")
    if body["exit_code_key"] is not None and type(body["exit_code_key"]) is not str:
        _fail(name, "'body.exit_code_key' is neither null nor a text")
    statuses = entry["statuses"]
    if type(statuses) is not dict or not statuses:
        _fail(name, "'statuses' is not a non-empty object")
    for word, spec in statuses.items():
        if (type(spec) is not dict or set(spec) != {"exit_code", "envelope"} or not _is_int(spec["exit_code"])
                or spec["envelope"] not in ENVELOPE_WORDS):
            _fail(name, f"status '{word}' needs a whole-number 'exit_code' and an 'envelope' of {ENVELOPE_WORDS}")
    if type(entry["path_keys"]) is not list or any(type(key) is not str for key in entry["path_keys"]):
        _fail(name, "'path_keys' is not a list of texts")
    timeout = entry["timeout_s"]
    if type(timeout) not in (int, float) or not timeout > 0:
        _fail(name, "'timeout_s' is not a positive number")
    if type(entry["writes"]) is not bool:
        _fail(name, "'writes' is not true / false")


def load(path=None) -> dict:
    """The commands of the "runner" section: {command id: entry}. Raises CoverageError when the
    file cannot be read, is not JSON, or its "runner" section is not of the checked shape."""
    source = default_file() if path is None else Path(path)
    try:
        document = json.loads(source.read_text(encoding="utf-8"))
    except OSError as error:
        raise CoverageError(f"coverage file {source} cannot be read: {error}") from None
    except ValueError as error:
        raise CoverageError(f"coverage file {source} is not JSON: {error}") from None
    if type(document) is not dict or type(document.get(SECTION)) is not dict:
        _fail(str(source), f"no section '{SECTION}'")
    commands = document[SECTION].get("commands")
    if type(commands) is not dict or not commands:
        _fail(SECTION, "no 'commands' object")
    for name, entry in commands.items():
        _check_command(name, entry)
    return commands
