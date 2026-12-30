"""The shipped operator manual as the MCP door hands it out: the parts of the eleven resources
that are manual text, and the text of the prompt run_analysis (GM.6.2.a).

ONE copy, read at the time of the request. The manual is the file OPERATOR_MANUAL_FOR_AI.md of the
pipeline folder (the parent of mcp_server/, runner.default_root). Nothing of it is read when the
server starts, nothing is kept between two requests, and no other file stands in for it: a server
whose folder holds no manual starts and lists its tools and resources as ever, and a read is then
answered with ONE error (ManualError) that names the file.

How the file is cut (cut by the heading LINES, never by a line count):
  preamble      the text before the first line that begins with two hash signs and a blank
  section k     from the ONE line that begins with two hash signs, a blank, k, a full stop and a
                blank, up to (not including) the next line that begins with two hash signs and a
                blank; a line with three hash signs starts no section. That line absent, or
                standing twice, is an error that names section k: no other section's text is
                ever given in its place.
  checklist     from the ONE line that is CHECKLIST_HEADING up to (not including) the next line
                that begins with two or three hash signs and a blank. That line absent or twice,
                or a passage with no line below its heading, is an error of its own.
The preamble and the nine sections, joined in order, are the file, character for character: the
file is read as bytes and decoded as UTF-8 (strict), no line end is translated, nothing is
stripped. A line begins at the start of the file or after a line feed, nowhere else.

The error texts hold no manual text, and never the two hash signs followed by a blank.

Standard library only (no SDK, no pipeline module); importing this module prints nothing and
reads no file.
"""
import re

from mcp_server import runner

MANUAL_NAME = "OPERATOR_MANUAL_FOR_AI.md"
# The nine sections, by number: (number, title as the manual's heading line carries it). The CUT
# uses the number alone; the title is what a client is shown in the listing, where the file is
# not read. tests/test_mcp_resources_gm62a.py holds the titles against the shipped manual.
SECTIONS = (
    (1, "Task index"), (2, "Command reference"), (3, "Config schemas"), (4, "Exit codes"),
    (5, "Refusals"), (6, "Limits"), (7, "Recovery"), (8, "Needs a human"), (9, "Feature entries"),
)
PREAMBLE = "preamble"
# The heading line of the checklist passage, the LAST part of section 8 of the manual: ONE literal.
CHECKLIST_HEADING = "### 8a. Ask the user, never guess"

_SECTION_START = re.compile(r"(?m)^## ")            # (?m)^ is the file's start or after a line feed
_PASSAGE_END = re.compile(r"(?m)^#{2,3} ")
_CHECKLIST_LINE = re.compile(r"(?m)^" + re.escape(CHECKLIST_HEADING) + r"\r?$")


class ManualError(ValueError):
    """The manual, a section of it or its checklist passage cannot be given as asked. The text
    names what is missing; it is the whole answer (no partial text, no stand-in)."""


def manual_file(root=None):
    """The path of the shipped manual. root: another pipeline folder (tests only; never filled
    from a client's value)."""
    folder = runner.default_root() if root is None else root
    return folder.joinpath(MANUAL_NAME)


def read_manual(root=None) -> str:
    """The whole text of the manual as it stands on disk NOW. Raises ManualError when the file is
    absent, cannot be read or is not UTF-8."""
    path = manual_file(root)
    # WINDOWS-UNTESTED [W-MCP-006]: the manual is read as bytes and cut at line feeds only, so a checkout that writes CRLF line ends gives sections whose lines end in CR LF (the cut itself still holds) | RISK: LOW | VERIFY: a Windows run reads fea://manual/1 from a CRLF checkout and the ten parts joined equal the file's bytes
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        raise ManualError(
            f"{MANUAL_NAME}: the operator manual is absent from the pipeline folder of this server "
            f"(looked for {path}); no manual text can be given and no other file stands in for it"
        ) from None
    except OSError as error:
        raise ManualError(
            f"{MANUAL_NAME}: the operator manual cannot be read ({type(error).__name__}: "
            f"{error.strerror or 'no reason given'}; looked for {path}); no manual text can be given"
        ) from None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ManualError(
            f"{MANUAL_NAME}: the operator manual is not UTF-8 text (byte {error.start} of {path}); "
            f"no manual text can be given") from None


def preamble(text: str) -> str:
    """The manual's text before its first section (the whole text when it holds no section)."""
    first = _SECTION_START.search(text)
    return text if first is None else text[:first.start()]


def section(text: str, number: int) -> str:
    """Section `number` of the text: its heading line and everything below it up to the next
    section. Raises ManualError when its heading line is absent or stands more than once."""
    starts = [match.start() for match in _SECTION_START.finditer(text)]
    lead = f"## {number}. "
    own = [start for start in starts if text.startswith(lead, start)]
    if len(own) != 1:
        found = "no line" if not own else f"{len(own)} lines"
        raise ManualError(
            f"{MANUAL_NAME}: section {number} cannot be given: {found} of the manual on disk "
            f"begin{'s' if not own else ''} with two hash signs, a blank and '{number}. ' (exactly "
            f"one such heading line is needed); no other section is given in its place")
    later = [start for start in starts if start > own[0]]
    return text[own[0]:later[0]] if later else text[own[0]:]


def checklist(text: str) -> str:
    """The checklist passage of the text: the line CHECKLIST_HEADING and everything below it up
    to the next heading line of two or three hash signs. Raises ManualError when that line is
    absent, stands more than once, or has no line of text below it."""
    own = [match for match in _CHECKLIST_LINE.finditer(text)]
    if len(own) != 1:
        found = "no line" if not own else f"{len(own)} lines"
        raise ManualError(
            f"{MANUAL_NAME}: the checklist passage cannot be given: {found} of the manual on disk "
            f"{'is' if not own else 'are'} the heading '{CHECKLIST_HEADING[4:]}' of section 8, "
            f"written with three hash signs (exactly one such line is needed); the prompt is not "
            f"given without its checklist")
    end = _PASSAGE_END.search(text, own[0].end())
    passage = text[own[0].start():] if end is None else text[own[0].start():end.start()]
    if not passage[own[0].end() - own[0].start():].strip():
        raise ManualError(
            f"{MANUAL_NAME}: the checklist passage cannot be given: the heading "
            f"'{CHECKLIST_HEADING[4:]}' of section 8 has no line of text below it; the prompt is "
            f"not given without its checklist")
    return passage


def part(key, root=None) -> str:
    """The text of one manual resource, read from the file NOW. key: PREAMBLE or a section number
    of SECTIONS. Raises ManualError (read_manual, section)."""
    text = read_manual(root)
    if key == PREAMBLE:
        return preamble(text)
    return section(text, key)


# ---------------------------------------------------------------------------------------------
# The prompt run_analysis: a fixed frame (the tools of a whole analysis in the manual's workflow
# order, and what each answer must show before the next step), then the checklist passage of the
# manual, word for word, read at the time of the request. The frame names its six tools in THIS
# order and names none of them before its own step.
ANALYSIS_TOOLS = ("new_project", "setup_run", "mesh_run", "start_run", "run_status", "render_report")

RUN_ANALYSIS_FRAME = """\
Run one whole analysis of a part with the tools of this server: six steps, in this order. Go on to the next step ONLY when the answer of the step shows what is written for it under "Go on when". When it does not: stop, read `status`, `summary`, `data.status` and `next` of that answer, and tell the user what the answer says. Every answer is one object with the keys ok, exit_code, status, summary, data, paths, stdout_tail, next.

Before step 1: go through the checklist at the end of this text and ask the user for everything on it that the user has not told you. Never fill a gap with a guess, a default of your own or a value from an earlier analysis.

Step 1: new_project (name, step_path).
Go on when: status is 'ok' and data.status is 'created'. data.project is the name of the project folder as created; it can differ from the name you gave. Use data.project as the project in every later call.

Step 2: setup_run (project, run, config).
First read what the configuration needs: list_geometry (with list_edges true when an edge is needed) gives the faces and edges of the part with their entity numbers and centroids, and list_materials gives the names of the library materials. Which face is held and which is loaded is the user's word: show the user the faces you mean and take the tags from the answer.
Go on when: status is 'ok' and data.status is 'written'. With data.status 'refused', data.problems lists what the validator found and nothing was written: correct the configuration from what the user said, and ask where the user said nothing.

Step 3: mesh_run (project, run, hex, and size or target_nodes).
hex has no default: true (hexahedra) or false (tetrahedra) is the user's choice, and so is the size.
Go on when: status is 'ok'. data.nodes is the node count of the built mesh and data.mesher its type ('tet' or 'hex'): tell the user both. Status 'resource_stop' is a resource limit, and this tool has no override: tell the user the stop text (data.message) and ask for another size or a smaller model.

Step 4: start_run (project, run).
Go on when: status is 'ok' and data.status is 'started'. Keep data.job, the id of the background job. This answer says only that the solve was STARTED, not that it succeeded. With data.status 'busy' another background job of the workspace is alive: wait for it, and never end a job you did not start unless the user says so.

Step 5: run_status (project, run, job).
While data.status is 'running' (status 'ok' with exit_code 4) the solve is not finished: call again later, and read no result of the run meanwhile.
Go on when: status is 'ok', exit_code is 0 and data.status is 'ok': the run finished and its result is trusted. On a BUCKLING run that asked no validation case the same answer means only that the run was solved and its buckling factors were stored: NO check judged the factors (the status phrase of its summary is 'COMPLETED - buckling factors not checked yet'); tell the user so. A buckling run whose validation case buckling_euler_column passed has the status phrase 'COMPLETED - result trusted'. Status 'untrusted' (exit_code 2): the results are written and are NOT to be relied on; say so to the user with the reasons of data.result, and write a report only if the user still wants one. Status 'resource_stop' or 'error': there is no result to report; tell the user what summary and data.result say.

Step 6: render_report (project, run).
Done when: status is 'ok'. data.report_path is the HTML report and data.images are its pictures. Give the user the path of the report together with the status of step 5.

The checklist: what you ask the user and never guess. It is the passage of the operator manual of this pipeline (section 8), word for word as the manual on disk holds it now:

"""


def run_analysis_text(root=None) -> str:
    """The text of the prompt run_analysis: RUN_ANALYSIS_FRAME, then the checklist passage of the
    manual as it stands on disk NOW. Raises ManualError (read_manual, checklist): the prompt is
    never given without its checklist."""
    return RUN_ANALYSIS_FRAME + checklist(read_manual(root))
