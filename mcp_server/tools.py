"""The tools of the MCP door: one tool = one command of the runner's coverage table. Nine are
read-only; the tools named in WRITING_TOOLS write (fourteen, since GM.20.2.c), and no other tool may.

A tool call waits until its command has ended. A SOLVE is the one thing that is not waited for:
start_run (`fea start-run`) starts the run as a background job and returns at once, run_status
(`fea run-status`) reads its state and stop_run (`fea stop-run`) ends it (GM.4.2.b). The job is
a process of its own, detached by design: it goes on when the server ends. A CONVERGENCE STUDY
is started the same way by start_convergence_study (`fea start-study`, GM.20.2.b3) and is read
and ended with the same run_status and stop_run: there is no second set of job tools. The solver
DETERMINISM CHECK is started the same way by start_determinism_check (`fea start-check`,
GM.20.2.c).

Which tool is which command is written in ONE place: the `tool` slot of the commands of
mcp_server/coverage.json (section "runner"). This module holds the text a client reads for each
tool (DESCRIPTIONS), makes the input schema from the command's typed parameters (input_schema) and
hands a call to mcp_server.runner.run_command (call). It checks no argument itself: an unknown
argument name, a missing required one and a wrong type are refused by the runner's own checks, so
there is one rule set and no second copy here. The arguments reach the runner as the client sent
them: no name is dropped, no text is read as JSON, no type is converted.

Read-only is enforced, not assumed. A fault of the table is a ToolTableError (tool_table):
  (a) a tool slot on a command that writes ("writes": true) whose tool does not stand in the ONE
      explicit tuple WRITING_TOOLS,
  (b) a slot that names a tool with no description here,
  (c) a description here that no slot names,
  (d) one tool name in two slots.
A coverage file that cannot be used at all stays the loader's own coverage.CoverageError. Either
one stops the server at its start (server.build_server), and a call made after a later edit of
the file is answered with the envelope "refused" (no process is started). Nothing is skipped.

The ANSWER is strict JSON or it is an error (call, the ONE place of this check): an envelope that
holds a NaN, +Infinity or -Infinity anywhere is not passed on. The client gets status "error" with
the same exit code, data {} and paths {} instead; no value is rewritten (no NaN made null or text).

Standard library only at import time (no SDK, no pipeline module); importing this module prints
nothing.
"""
import copy
import json

from mcp_server import coverage, envelope, runner

# The fixed order of the tools in a listing (FastMCP's own tools come first, then these).
TOOL_ORDER = ("list_projects", "list_geometry", "find_entity", "presolve_check", "run_summary", "reaction",
              "project_status", "list_materials", "new_project", "setup_run", "mesh_run", "render_report",
              "start_run", "run_status", "stop_run", "copy_run", "rename_run", "rename_project",
              "edit_run", "untag", "start_convergence_study", "render_picture", "start_determinism_check")

# The ONE tuple of the tools that WRITE. A command with "writes": true is offered only when its
# tool stands here; every other tool slot on a writing command is a ToolTableError (tool_table).
# A tool named here does not carry the read-only sentence: its own text says what it writes.
WRITING_TOOLS = ("new_project", "setup_run", "mesh_run", "render_report", "start_run", "stop_run",
                 "copy_run", "rename_run", "rename_project", "edit_run", "untag",
                 "start_convergence_study", "render_picture", "start_determinism_check")

# `next` of an answer that was not passed on because it is not strict JSON (call).
NEXT_NOT_PASSED_ON = (
    "The command's answer was not passed on: it holds a value that is not finite (NaN or Infinity), "
    "which strict JSON cannot carry. Do not use a result of it. data and paths are empty on purpose; "
    "exit_code is still the code the process ended with.")

_ENVELOPE_KEYS = (
    " The answer is one object with the keys ok, exit_code, status, summary, data, paths, stdout_tail, "
    "next. status is 'ok' (the command delivered: data holds its JSON body), ")
_ENVELOPE_WORDS = "'error' or 'refused'. "
# The status words as the two WRITING tools are told them: setup_run has a fourth word.
_ENVELOPE_WORDS_WRITING = (
    "'error' or 'refused'; setup_run can also answer 'resource_stop' (a resource limit stopped "
    "the command, exit_code 3), new_project never does. ")
_ENVELOPE_REST = (
    "'error': the command did not deliver. exit_code is the return code of its process when one was "
    "read (read data.status, summary and stdout_tail for the reason); it is null when the process "
    "could not be started, ran into its time limit or the wait for it failed. An answer that holds a "
    "value that is not finite (NaN, Infinity) is not passed on: 'error' with data {} and the "
    "process's exit_code. 'refused' (the key status itself): no process was started. With data {} "
    "the request is at fault and summary names what to correct; with status 'refused' and "
    "data.reason set, the server's own set-up is at fault and the client has nothing to correct. "
    "The word 'refused' inside data.status is NOT this status: it is the command's own answer under "
    "status 'error'; read data.message (or data.reason) and correct the input.")
_ENVELOPE_HEAD = _ENVELOPE_KEYS + _ENVELOPE_WORDS + _ENVELOPE_REST
_READ_ONLY = " Read-only: the tool changes no file in the workspace folder."
_ENVELOPE_TAIL = (
    " An argument name that is not listed is refused, never ignored, and each value must have "
    "its own JSON type: a text such as \"true\" or \"[0,0,0]\" is refused, never converted.")
_ENVELOPE = _ENVELOPE_HEAD + _READ_ONLY + _ENVELOPE_TAIL
# The closing text of a WRITING tool: the same, without the read-only sentence.
_ENVELOPE_WRITING = _ENVELOPE_KEYS + _ENVELOPE_WORDS_WRITING + _ENVELOPE_REST + _ENVELOPE_TAIL
# The closing text of mesh_run and render_report (GM.3.2.b): their own sentence on resource_stop.
_ENVELOPE_WORDS_MESH_REPORT = (
    "'error' or 'refused'; mesh_run can also answer 'resource_stop' (a resource limit stopped "
    "the command, exit_code 3), render_report never does. ")
_ENVELOPE_MESH_REPORT = _ENVELOPE_KEYS + _ENVELOPE_WORDS_MESH_REPORT + _ENVELOPE_REST + _ENVELOPE_TAIL

# The closing texts of the three job tools (GM.4.2.b). start_run and stop_run answer 'ok' or
# 'error'; run_status passes on the two words of a run that ended.
_ENVELOPE_WORDS_JOB = (
    "'error' or 'refused'; no resource limit is judged by this tool itself (the run inside the "
    "job judges them, and run_status gives its answer). ")
_ENVELOPE_JOB = _ENVELOPE_KEYS + _ENVELOPE_WORDS_JOB + _ENVELOPE_REST + _ENVELOPE_TAIL
# The closing text of start_convergence_study (GM.20.2.b3): the same two words; the checks are
# the study's, inside the job.
_ENVELOPE_WORDS_STUDY = (
    "'error' or 'refused'; no resource limit and no size is judged by this tool itself (the "
    "study inside the job judges them, and run_status gives its answer). ")
_ENVELOPE_STUDY = _ENVELOPE_KEYS + _ENVELOPE_WORDS_STUDY + _ENVELOPE_REST + _ENVELOPE_TAIL
# The closing text of start_determinism_check (GM.20.2.c): the same two words; no resource limit
# is judged anywhere, the check inside the job makes no resource check.
_ENVELOPE_WORDS_CHECK = (
    "'error' or 'refused'; neither this tool nor the check inside the job judges a resource "
    "limit, and the check's verdict is given by run_status. ")
_ENVELOPE_CHECK = _ENVELOPE_KEYS + _ENVELOPE_WORDS_CHECK + _ENVELOPE_REST + _ENVELOPE_TAIL
_ENVELOPE_WORDS_STATUS = (
    "'untrusted' (the job's run finished and its result is NOT trusted, exit_code 2; "
    "for a determinism check job: the solves did NOT reproduce each other), "
    "'resource_stop' (a resource limit stopped the job's run, exit_code 3), 'error' or 'refused'. ")
_ENVELOPE_STATUS = (_ENVELOPE_KEYS + _ENVELOPE_WORDS_STATUS + _ENVELOPE_REST + _READ_ONLY
                    + _ENVELOPE_TAIL)

# The closing text of copy_run, rename_run and rename_project (GM.20.2.a), of edit_run and
# untag (GM.20.2.b1) and of render_picture (GM.20.2.c1): two words, no third.
_ENVELOPE_WORDS_COPY_RENAME = (
    "'error' or 'refused'; this tool never answers 'resource_stop' or 'untrusted'. ")
_ENVELOPE_COPY_RENAME = _ENVELOPE_KEYS + _ENVELOPE_WORDS_COPY_RENAME + _ENVELOPE_REST + _ENVELOPE_TAIL

# What the tool's own name check of a NEW run name refuses before any process is started
# (mcp_server.runner._new_run_name), said once for copy_run and rename_run.
_NEW_RUN_WORD = (
    " new_run must pass the folder-name rule (ASCII letters, digits, underscore and hyphen only, "
    "no leading hyphen, at most 40 characters) and nothing of that name may stand in the "
    "project's runs folder, letter case ignored: else the call is 'refused' and no process is "
    "started.")

# The name check of a run (mcp_server.names_guard.run_folder), said once for the tools that take one.
_RUN_WORD = (
    " A run is named by its exact name; the form \"<run>/<study child>\" passes the name check when "
    "that study child exists under the run.")

# The run word of the three job tools (GM.4.2.b round 2, work review C-32): a background job is
# started for a run only, so the study-child form is not offered there.
_RUN_WORD_JOB = (
    " A run is named by its exact name. A background job belongs to a run, never to a "
    "convergence-study child of a run.")

# The job of a run may be its convergence study (GM.20.2.b2: `fea start-study`; GM.20.2.b3: the
# tool start_convergence_study), said once for each of the three job tools.
# The values of the study's two verdicts and when null comes with a reason (G6.5.2.b2), said once
# for run_status and start_convergence_study.
_STUDY_VERDICT_VALUES = (
    " data.result.displacement_verdict and data.result.stress_verdict are each 'converged', "
    "'not_settled', 'not_established' or null (no verdict). null WITH the key "
    "data.result.displacement_verdict_reason (for the stress data.result.stress_verdict_reason) "
    "'zero_value' beside it: the older value of the last refinement is exactly 0, so no relative "
    "change can be taken; that key stands only then. null WITHOUT it: fewer than two recorded "
    "sizes (for the stress: fewer than two with a peak stress, or none on the finest size), or a "
    "resource stop that left the study with no outcome.")
_STUDY_JOB_START = (
    " The job of a run can also be its CONVERGENCE STUDY, started with the tool "
    "start_convergence_study or at the terminal with `fea start-study`: while that study runs, "
    "start_run on the same run is answered 'busy' or 'locked'.")
_STUDY_JOB_STATUS = (
    " The run's job can be a CONVERGENCE STUDY, started with the tool start_convergence_study or "
    "at the terminal with `fea start-study`. "
    "While it runs, data.message names the study and what it does (its sizes, its refinement "
    "until settled or the quantities it adds from the stored results, and the quantities it "
    "watches) and data.log_tail holds the last "
    "lines of the job's own log; no other key says that the job is a study. When it has ended "
    "the answer is the study's own: status 'ok' with data.status 'ok' (exit_code 0: every size "
    "of the call was solved and recorded; for a refinement until settled, that it stopped as "
    "planned: data.result.auto.stop says how, and only 'settled' says that it settled; for "
    "quantities added from the stored results (data.result.added_from_stored true), that they "
    "were added and nothing was solved. None of these says that the study converged: read "
    "data.result.displacement_verdict and data.result.stress_verdict), status 'resource_stop' "
    "(exit_code 3), or status 'error' with data.status 'size_failed' (exit_code 2: a size was "
    "not recorded; data.result.failed names it), 'refused' (exit_code 1: the study was refused "
    "before anything was built; data.result.message is the reason) or 'error'. data.result is "
    "then the whole answer of the job's `fea converge --json` and data.result.command is "
    "'converge'." + _STUDY_VERDICT_VALUES + " The first report, run or mesh build of the run "
    "after it removes this answer "
    "('no_job'): the study's manifest is the lasting record. data.result.manifest holds the key "
    "replaced_not_completed (a list of element sizes) ONLY when a size that was on record was "
    "begun again by a study and not recorded: such a size is not a point of the study any more.")
_STUDY_JOB_STOP = (
    " When the run's job is a CONVERGENCE STUDY (`fea start-study`), this tool ends the study: "
    "NO marker of a run not completed is written and the results of the run itself are not "
    "touched; the run's lock is removed, and the lock that a size run of the study left behind; "
    "nothing is deleted, and the study can be started again. The study's manifest then holds "
    "every size the study had recorded before it was ended (no manifest when it had recorded "
    "none and none was on record); a size that was on record and that the study had begun to "
    "solve again is no longer a point of it and is named there under replaced_not_completed.")

# The job of a run may be its determinism check (GM.20.2.c4), said for the two tools that read and
# end a job.
_CHECK_JOB_STATUS = (
    " The run's job can also be its solver DETERMINISM CHECK, started with the tool "
    "start_determinism_check or at the terminal with `fea start-check`. While it runs "
    "data.message names the check and data.log_tail holds the last lines of the job's own log. "
    "'lost' and 'stopped' of a check job say nothing about the run's results: the check does not "
    "change them. When it has ended: status 'ok' with "
    "data.status 'deterministic' (exit_code 0: the solves reproduced each other) or 'not_compared' "
    "(exit_code 0: one solve, NOTHING is established), status 'untrusted' with data.status "
    "'non_deterministic' (exit_code 2), or status 'error' (the check failed). These words speak of "
    "repeatability only, never of whether results are right. data.result is then the whole answer "
    "of the job's `fea check --json`.")
_CHECK_JOB_STOP = (
    " When the run's job is a DETERMINISM CHECK (`fea start-check`), this tool ends the check: NO "
    "marker of a run not completed is written and the results of the run are not touched; the "
    "determinism trial folders beside the run's solver input are removed (data.message names any "
    "that are left), and the run's lock.")

# What the marks 'solved' and 'report' say since G-H.14.2.b1, said once for the two tools that give marks.
_COMPLETED_WORD = (
    " 'solved' and 'report' say that a solve COMPLETED: the result file (for 'report' the saved "
    "report) is there AND the marker of a run not completed does not stand. They are absent after "
    "a solve that failed, was ended or was refused before its solve, and while a run is still "
    "solving. A run start removes the result and report files of the earlier solve.")

_TYPE_WORD = (
    " analysis_type is the run's analysis type: 'static', 'modal', or the type word its "
    "run_config.py holds, as it stands; null when the type could not be read, and then "
    "analysis_type_error holds '<ExceptionType>: <text>' (else null). A run with analysis_type null "
    "is never a static run. The command imports EVERY run's run_config.py to read its type (the code "
    "of the file runs); a file that raises or exits gives that run analysis_type null and the other "
    "runs still answer.")

DESCRIPTIONS = {
    "list_projects": (
        "List every project of the workspace with its runs (command `fea list --json`). No argument. "
        "data.projects = [{name, has_geometry, has_manifest, runs: [{name, marks, analysis_type, analysis_type_error}]}]; "
        "marks are the words 'meshed', 'solved', 'summary', 'report' ([] = not run)." + _COMPLETED_WORD + _TYPE_WORD
        + " An empty workspace is status 'error' with data.status 'no_projects'." + _ENVELOPE),
    "list_geometry": (
        "List the faces (and, with list_edges true, the edges) of a project's STEP geometry (command "
        "`fea tag <project> --list [--list-edges] --json`). Arguments: project (the exact project "
        "name), list_edges (true or false, optional). data.faces / data.edges = [{tag, centroid "
        "[x, y, z] mm, size (mm2 for a face, mm for an edge), direction}]; data.edges is null unless "
        "list_edges is true. A face's direction is the axis of its normal with an ARBITRARY sign; use "
        "find_entity with 'normal' for the outward sense. Identify an entity by its centroid, not by "
        "its tag number." + _ENVELOPE),
    "find_entity": (
        "Find the ONE face or edge of a project's geometry that meets all criteria (command "
        "`python -m tagging.resolve <project folder> --dim face|edge --criteria JSON --json`). "
        "Arguments: project, dim ('face' or 'edge'), criteria (an object). Criteria keys for a face: "
        "normal [x, y, z] with tolerance_deg, size_min, size_max, centroid_near [x, y, z] with radius; "
        "for an edge: direction [x, y, z] with tolerance_deg, size_min, size_max, centroid_near with "
        "radius. Every value is a number or a list of three numbers; a criteria nested deeper is "
        "refused. One match is status 'ok' (data.match, "
        "data.candidates, data.checked); several is 'error' with data.status 'ambiguous' and all "
        "candidates listed; none is 'error' with data.status 'no_match'." + _ENVELOPE),
    "presolve_check": (
        "Run the pre-solve checks of one run's configuration without meshing or solving (command "
        "`fea presolve-check <project> <run> --json`). Arguments: project, run (both exact names). "
        "data.status is PRESOLVE_CHECKS_PASSED (status 'ok'), PRESOLVE_CHECKS_FAILED (status 'error'; "
        "data.failed_checks lists each failed check), CONFIG_LOAD_ERROR or INTERNAL_ERROR (both status "
        "'error'). Passed "
        "means only that the configuration passed: mesh, tags, element types and solver are NOT "
        "checked. On a passed run with a load history (HISTORY in its run_config.py) data.note also "
        "carries, after that sentence, each statement of the set-up read-back on a curve that is not "
        "solved whole (a table's points after the duration; a curve whose largest factor is never "
        "solved), one sentence each: read data.note whole, since the summary holds only the first "
        "300 characters of data.note." + _RUN_WORD + _ENVELOPE),
    "run_summary": (
        "Read the summary text of a run that was solved (command `fea summary <project> [run] "
        "--json`). Arguments: project, run (optional only when the project has exactly one run). "
        "data.summary_text is the run_summary.txt file verbatim, data.summary_path its path. Read "
        "the Status line inside the text before calling a result trusted. On a BUCKLING run "
        "data.buckling holds the factor table as numbers: the applied loads, each factor in the "
        "order of the file with its critical load per applied load (factor x load), first_positive "
        "(the smallest factor above 0; null when none is positive) and the notes ([{id, text}]); "
        "it is null while the run is marked not completed, and a stored factor table that cannot "
        "be shown is status 'error' with data.status 'error'. A run with no summary is "
        "status 'error' with data.status 'no_summary'. On a run with a load history (HISTORY or "
        "CURVES in its run_config.py) a summary that is not the record of a refused or stopped "
        "start is status 'error' with data.status 'error' and data.message the one line that "
        "says so." + _RUN_WORD + _ENVELOPE),
    "reaction": (
        "Sum the support reaction of one constrained tag of a solved linear static run (command "
        "`fea reaction <project> <run> <tag> [--about=x,y,z] --json`). Arguments: project, run, tag "
        "(a tag name that holds a constraint), about ([x, y, z] in mm, optional: the point the "
        "moment is taken about; without it the command uses the point the answer names in "
        "data.reference_point). data.force [N], data.force_magnitude, data.moment [N mm], "
        "data.reference_point, data.node_count, data.nodes_in_set. A tag that carries a load, a run "
        "with no results and the other cases the probe does not answer are status 'error' with "
        "data.status 'refused' and data.reason the reason word." + _RUN_WORD + _ENVELOPE),
    "project_status": (
        "Give the runs of ONE project with their marks and their mesh state (command `fea status "
        "<project> --json`). Argument: project (the exact project name). data.project = {name, "
        "has_geometry, has_manifest, runs: [{name, marks, analysis_type, analysis_type_error, "
        "mesh_state, mesh_reason, mesh_previous, "
        "mesh_before_build, mesh_error}]}. name, has_geometry, has_manifest and each run's name, "
        "marks, analysis_type and analysis_type_error "
        "are built by the code that builds the project's entry of list_projects. marks are "
        "the words 'meshed', 'solved', 'summary', 'report', each a test that a file exists: 'meshed' "
        "is also true for a mesh whose mesh_state is STOPPED or STALE." + _COMPLETED_WORD + _TYPE_WORD
        + " mesh_state is NO_STATE, "
        "FILE_MISSING, STALE, CANNOT_CHECK, CURRENT or STOPPED, or null. Status 'ok' does NOT mean "
        "that the mesh state of every run was established: a run whose state check raised has "
        "mesh_state null and the error text in mesh_error. With mesh_state STOPPED and "
        "mesh_before_build true the stop came before the requested mesh was built, and "
        "mesh_previous is then empty or names an OLDER mesh that the stop did not judge. "
        "mesh_reason can hold an absolute path. Read-only means for this tool: the command's own "
        "code creates, changes or deletes no file. It runs configuration files: every run's "
        "run_config.py once, for its analysis type; besides, only for a run "
        "that has a mesh record with a mesh file and no stop record can it call the mesh currency "
        "check; unless that check ends earlier it imports that run's run_config.py by path (the "
        "code of the file runs), and after that, unless it ends earlier, it reads "
        "project_config.py and executes it as Python source, but only when the mesh record's "
        "mesher type is not hex and the record of the mesh's inputs holds a curvature_elements "
        "value that is not null. What an executed configuration file does is not the command's."
        + _ENVELOPE),
    "list_materials": (
        "List the materials of the pipeline's material library with their values (command `fea "
        "materials --json`). The tool takes no argument. With status 'ok', data.materials holds one "
        "object for every material file the loader lists, each object as the loader returned it "
        "for that file, under the file's own key names: name, unit_system, youngs_modulus and "
        "poissons_ratio stand in every object; density can be absent from a material; the other "
        "keys of a file (such as plasticity, yield_strength, notes) are passed on as the file has "
        "them. With status 'ok', data.unit_system is the pipeline's unit system word, "
        "'mm-N-MPa-t': lengths in mm, forces in N, stresses and moduli in MPa, mass in t, so "
        "youngs_modulus is in MPa and density is in t/mm3; the body carries this unit system "
        "word and the command adds no unit word per value. "
        "Status 'ok' means: at least one file was listed and every file the library lists was "
        "loaded by the loader (load_material) without an exception; it does NOT say that the "
        "numbers are right. When the loader raised an exception (the class Exception and below) "
        "for a listed file and no later raise ended the building of the body, or when the loader "
        "listed no file, the body the command builds has status 'library_error', and when the "
        "tool passes that body on it does so as data under status 'error': data.materials is "
        "then null, never a shorter list, and data.refused holds {name, file, error} for every "
        "file whose load raised. NAMED LIMIT, not mended: when the body the command builds has "
        "status 'ok' and holds a non-finite number the loader let through, the tool answers "
        "status 'error' with data {}. Read-only means for this "
        "tool: the command's own code creates, changes or deletes no file; the interpreter's "
        "byte-code cache is not the command's. The library needs no workspace, but the runner's "
        "workspace check runs for this tool too: when that check fails (for example FEA_WORKSPACE "
        "is not absolute, or the workspace has no projects folder) the call is refused."
        + _ENVELOPE),
    "new_project": (
        "WRITES. Create a new project and copy one STEP file into it (command `fea new <name> "
        "--step=<step_path> --json`, the same code and the same checks as at the terminal). "
        "Arguments: name (the name of the NEW project: ASCII letters, digits, underscore, hyphen, "
        "at most 40 characters), step_path (the absolute path of an existing .step or .stp file, "
        "from any folder of the disk; a link is followed, and the file it points to must be a "
        ".step or .stp file too). What it writes: the folder of the new project in the workspace's "
        "projects folder, with geometry/, runs/, project_config.py and a copy of the STEP file in "
        "geometry/. What it never does: it overwrites no existing project, it deletes nothing, and "
        "it does not change or move the STEP file it reads. With status 'ok' (data.status "
        "'created'), data.project is the name of the folder AS CREATED: the command writes the name "
        "in lower case and turns a hyphen into an underscore ('My-Part' gives 'my_part'), so it can "
        "differ from the name given; data.project is the true name in every case. Use data.project "
        "as the project name "
        "in every later call. data.project_path is that folder, data.step_file the copy. A refusal "
        "of the command is status 'error' with its exit code and data.status: 'name_taken' (7), "
        "'bad_name' (10), 'step_missing' (4), 'not_a_step_file' (5), 'step_is_folder' (6), "
        "'usage_error' (9), 'error' (1), 'copy_failed' (11). The answer shows what stands on disk: "
        "when data.project is set, the project folder WAS made and the name is now taken, possibly "
        "without geometry ('copy_failed' (11); also 'step_missing', 'not_a_step_file' or "
        "'step_is_folder' when the STEP file changed after the first check), and no "
        "tool adds the STEP file later or removes the folder: take a new name. When data.project "
        "is null no project was made, with one exception: under data.status 'error' a fault while "
        "the folders or project_config.py were being written can leave a part-made project folder. "
        "Time limit: 120 s, PROVISIONAL (measured so far: 0.11 s on a small beam file; not measured "
        "on a large STEP file). A call that the limit ends answers status 'error' with exit_code "
        "null and can leave a part-made project on disk (a folder whose STEP copy is incomplete). "
        "A name or a path "
        "that does not pass the checks of this door (a name that is a path or holds another "
        "character, a path that is relative, missing, a folder or not a STEP file) is 'refused' "
        "before any process is started." + _ENVELOPE_WRITING),
    "setup_run": (
        "WRITES. Write a NEW run of a project from a configuration object (command `fea setup "
        "<project folder> <run> --config - --no-physical-defaults --json`: the code and the "
        "validator of `fea setup <project> <run> --config FILE.json`; the configuration reaches the "
        "command on its standard input, never as a file, and the project is handed over as the "
        "folder this door checked, taken exactly). Arguments: project (the exact "
        "name of an existing project, as new_project gave it in data.project), run (the name of the "
        "NEW run: ASCII letters, digits, underscore, hyphen, at most 40 characters), config (an "
        "object). Keys of config: material (the name of a library material, see list_materials), "
        "constraints [{target, dof: [1..3], value (optional, mm)}], loads [{target, type: 'force', "
        "vector: [fx, fy, fz] in N, offset (optional, mm)} or {target, type: 'pressure', magnitude "
        "in MPa}], and optionally tags ('replicate', or {new: {faces: {NAME: [entity numbers]}, "
        "edges: {NAME: [entity numbers]}}} with the numbers list_geometry gives as tag), gravity "
        "{direction: [dx, dy, dz], g in mm/s^2}, analysis, symmetry_plane, validation, curves, "
        "history. analysis "
        "can ask for a modal analysis: {type: 'modal', modes: a whole number from 1 to 200 "
        "(required, never defaulted), frequency_range: [low, high] in Hz (optional)} or for a "
        "linear buckling analysis: {type: 'buckling', modes: the number of buckling factors, a "
        "whole number from 1 to 200 (required, never defaulted)}; type is 'static', 'modal' or "
        "'buckling' ('static' when left out), any other word is refused; a modal run takes no "
        "load, gravity, prescribed displacement, symmetry_plane or validation; a buckling run needs "
        "modes, a support and at least one force or pressure (all loads are scaled together) and "
        "takes no gravity, prescribed displacement, symmetry_plane, frequency_range, force with a "
        "non-zero offset (an eccentric force) or validation other than {case: "
        "'buckling_euler_column'}: the known-answer check of a buckling run (the Euler column of the "
        "beam 400 x 20 x 20 mm), which takes the key case only and is accepted only on a buckling run "
        "of 4 to 8 factors with exactly one support, a whole end face held in dof [1, 2, 3], and "
        "exactly one load, a force of 1000 N along the beam pressing the other end face (the faces "
        "are tested on the geometry of the run's tags); every other set-up of it is refused. "
        "A load history (written and checked; `fea run` does not solve it in this version and "
        "refuses such a run): curves {NAME: {shape, its parameters}} (NAME: 1 to 40 ASCII letters, "
        "digits, underscore or hyphen; shape 'table' with points [[time, factor], ...] or csv, the "
        "absolute path of a CSV file on the server's machine, read once and stored as points (a "
        "relative path is refused here), or 'ramp', 'step', 'sine', 'half_sine', 'rectangular' or "
        "'triangular'), history {duration, output_count, response (optional: a tag of the run)} and "
        "curve: NAME inside a force, a pressure, gravity or a constraint with a value (a load "
        "without a curve is held at its full value); a history is refused with a modal or buckling "
        "analysis, a validation case, plasticity, nlgeom or a symmetry_plane, and data.message of a "
        "written run carries its read-back (the steps to be solved, each load's peak and end "
        "factor, and one line for each curve that is not solved whole: a table's points after the "
        "duration, a curve whose largest factor is never solved). "
        "Physical "
        "inputs are required and none is defaulted: material, constraints and loads must be given "
        "(loads may be left out only with gravity or on a modal run), and the tool always passes "
        "--no-physical-defaults, so a gravity block without g is refused (the terminal command "
        "without that word would write 9810.0 mm/s^2). The configuration is validated whole before "
        "any file is written. What it writes, only when the validator found no problem: the folder "
        "runs/<run> of the project with run_config.py, the run record and the tag manifest. What it "
        "never does: it overwrites no existing run and it deletes nothing. A run name under which "
        "ANYTHING already stands in the project's runs folder, or for which a staging entry "
        ".creating_<run> of an interrupted set-up stands in the project folder, is 'refused' before "
        "any process is started: take another run name (such a name is freed at the terminal only, "
        "and only in part: the terminal command frees a run folder that is empty or holds only "
        "setup/, and a staging entry; a real run, a file or a link of that name is refused there "
        "too). With status 'ok' (data.status 'written'), "
        "data.run_config is the path of the written run_config.py and data.notes names anything "
        "else the command did. A configuration the validator refuses is status 'error', exit_code "
        "1, data.status 'refused': data.problems holds the problems the validator collected, one "
        "text each (the list need not hold every problem of the configuration: some checks stop at "
        "their first), and nothing "
        "was written. Other data.status words under status 'error': 'error' (1), 'usage_error' (2); "
        "'resource_stop' (3) is status 'resource_stop'. Time limit: 120 s, PROVISIONAL (measured so "
        "far: 0.51 s on a small beam file; not measured on a large STEP file). A call that the "
        "limit ends answers status 'error' with exit_code null and can leave on disk a staging "
        "entry .creating_<run> in the project folder, or the run itself, moved into place a moment "
        "before the limit. The run is not meshed and not solved by "
        "this tool." + _ENVELOPE_WRITING),
    "mesh_run": (
        "WRITES. Build the mesh of an existing run (command `fea mesh <project> <run> [--hex] "
        "[--size S | --target-nodes N] --json`, the same code and the same checks as at the "
        "terminal). Arguments: project, run (both exact names of an existing project and run), hex "
        "(REQUIRED, true or false: true = swept hexahedra, HEX20/C3D20R, rectangular prisms only; "
        "false = free tetrahedra, order 2, C3D10; there is no default, because the command without "
        "the word builds tetrahedra also on a run that was meshed with hexahedra), size (optional, "
        "the element size in mm, a positive number), target_nodes (optional, a positive whole "
        "number: the node count the sizing procedure aims at). Give size or target_nodes, not both. "
        "With neither, the command's own default holds: the sizing procedure aims at 20,000 nodes "
        "for a linear run and 10,000 for a nonlinear run; modal and buckling as linear (PROVISIONAL). What size means: on tet it is the size "
        "the mesh is built with; on hex it is the element size asked for or found by the sizing, "
        "the mesh is built from whole element counts (data.divisions = [axial, across side a, "
        "across side b]) and mesh_state.json stores the mean edge length of the built elements, so "
        "that number can differ from data.size. data.thinnest is on tet the smallest span of the "
        "part as the sizing measures it and on hex the smaller side of the rectangular "
        "cross-section only; data.elements_across is thinnest / size, not taken from the mesh. "
        "What it writes and REPLACES without a question: the run's mesh file and its mesh state "
        "(mesh_state.json), and project files that are missing. Results and a report of an EARLIER "
        "mesh are not removed: they stay on disk beside the new mesh and belong to the old one, so "
        "solve again before any result is read. With status 'ok', data.nodes is the node count of "
        "the built mesh, data.mesher 'tet' or 'hex', data.size, data.iterations, data.note why the "
        "sizing ended, data.mesh_path and data.mesh_state_path the files. What stops it: a "
        "resource limit (the node ceiling, the memory budget, a mesh too coarse for the part's "
        "thickness, a target that cannot be reached) is status 'resource_stop', exit_code 3: "
        "data.stop = {reason, message, before_build, record_written, detail} and data.message "
        "carry the stop text. With before_build true the stop came before the requested mesh was "
        "built; with before_build false a mesh WAS built and replaced the earlier one, and it is "
        "the refused mesh. A stop can write a stop record into mesh_state.json "
        "(data.stop.record_written). This tool has NO override of a resource stop: change the size "
        "or the model. "
        "With hex true and a node target (target_nodes, or the command's default target when size and"
        " target_nodes are both left out) the mesh built is the hex mesh whose node count is nearest "
        "to the target among the meshes the size rule can give, and only "
        "when that count is within 30 percent of the target (7 x target <= 10 x nodes <= 13 x "
        "target); the thickness check and the node ceiling then judge that mesh as any other (a "
        "'resource_stop' as above). When no such mesh exists, or two are equally near, data.status is "
        "'target_undecided', exit_code 3, status 'error' (it is NOT a resource stop): nothing was "
        "built and no file of the run was changed; data.reason is 'gap' or 'tie', data.nearest_below "
        "and data.nearest_above are each {nodes, divisions, size} or null (a mesh the thickness "
        "check or the node ceiling refuses is not named: null), and data.message is ONE "
        "line that names them. Call again with one of those sizes as size, or with another "
        "target_nodes. "
        "Other data.status words, all status 'error': 'error' (1), 'usage_error' "
        "(2), 'unknown_project' (1), 'unknown_run' (1), 'ambiguous_run' (1), 'locked' (1: another "
        "live process writes into this run and holds its lock, or the lock could not be checked; "
        "nothing was changed; data.message names the holder: wait until it has ended and call "
        "again). The call WAITS until "
        "the command ends; time limit 3600 s. A call that the limit ends answers status 'error' "
        "with exit_code null and the `next` text of an interrupted writer: the run folder may then "
        "hold a part-made or refused mesh, so check the run (project_status) before anything is "
        "read from it. The run is not solved by this tool." + _RUN_WORD + _ENVELOPE_MESH_REPORT),
    "render_report": (
        "WRITES. Write the HTML report of a solved run, with one picture per field, without a "
        "window and without a web browser (command `fea view <project> <run> --report --no-open "
        "[--fields F] [--increment N] [--scale S] [--no-undeformed] --json`, the same code as at "
        "the terminal). Arguments: project, run (both exact names), fields (optional, ONE text of "
        "field keys joined by commas, such as \"S_Mises,U\", or \"all\"; letters, digits, "
        "underscore and comma only; left out = S_Mises,U; which keys the result file holds is the "
        "command's answer), increment (optional, a positive whole number; left out = the last "
        "increment), scale (optional: one of the TEXTS \"default\", \"true\" (true scale, factor "
        "1.0) and \"auto\", or a positive number; here the text \"true\" is a scale word and is "
        "accepted, the JSON value true is refused; left "
        "out = the view saved for that field, else the default rule), no_undeformed (optional, "
        "true or false: true hides the undeformed outline). What it writes and REPLACES without a "
        "question: the run's report files (the HTML and its JSON data file) and the pictures of "
        "the fields rendered, and a VTU result file when none stands. It changes no mesh and no "
        "result. It renders the results of the last solve and does not check that they belong to "
        "the mesh on disk: after mesh_run, solve again before a report. With status 'ok', "
        "data.report_path is the HTML file, data.report_data_path its data file, data.images the "
        "pictures, data.fields the keys rendered, data.increment the increment rendered. When the "
        "run has a convergence study, the report shows the points on the study's record; a size "
        "that was on record and that a later study began to solve again without recording it is "
        "NOT shown as a point: the data file names it under convergence.data.replaced_not_completed "
        "(a key present only then) and the narrative says so in one line. Under "
        "status 'error', data.status says why: 'no_results' (the run holds no results), "
        "'solve_failed' (the marker of a run not completed stands: no solve has completed since "
        "the last start of this run (it failed, was ended, was refused before its solve, or is "
        "still running); nothing is rendered), "
        "'locked' (another live process writes into this run and holds its lock, or the lock "
        "could not be checked; nothing was changed; data.message names the holder: wait until it "
        "has ended and call again), "
        "'not_static' (the run's run_config.py asks for an analysis type other than static, such "
        "as a modal run: the report shows the result of a static analysis only; no result file "
        "was read and nothing was written; data.message names the run and its type), "
        "'load_history' (the run's run_config.py holds a load history, HISTORY or CURVES: the "
        "report reads one final state and does not read a load history in this version; no "
        "result file was read and nothing was written; data.message is that one line), "
        "'unknown_project', 'unknown_run', 'error' (everything else the command words itself: an "
        "unknown field key, which data.message names with the keys that exist; an increment the "
        "run does not hold; a result file under another job name; an old run layout), all exit "
        "code 1, and 'usage_error' (2). The call WAITS until the command ends; time limit 900 s, "
        "PROVISIONAL (not measured). A call that the limit ends answers status 'error' with "
        "exit_code null and the `next` text of an interrupted writer, and can leave a report or a "
        "picture half written." + _RUN_WORD + _ENVELOPE_MESH_REPORT),
    "start_run": (
        "WRITES. Start the solve of an existing, meshed run as a BACKGROUND JOB and return at once "
        "(command `fea start-run <project> <run> --json`). The job is `fea run <project> <run> "
        "--json`, the same code, checks, time limit and memory guard as a run at the terminal, in a "
        "process of its own. It is DETACHED: it goes on when this server ends or is restarted, and "
        "it is followed with run_status and ended with stop_run. Arguments: project, run (both "
        "exact names). This tool does NOT wait for the solve. With status 'ok' (data.status "
        "'started', exit_code 0) data.job is the id of the job and data.started_at its start "
        "time: 'ok' says only that the job was started, NOT that the run succeeded. Call "
        "run_status until it no longer says 'running', and read no result of this run before "
        "that: the result files on disk are incomplete or of an earlier solve meanwhile. ONE "
        "background job per workspace at a time (the memory budget is for one solver). What it "
        "writes: the run's lock and the job's record, result file and log in the run's job "
        "folder (.job); the job then writes everything a run writes, and REMOVES the result and "
        "report files of the run's earlier solve at its start. Under status 'error', data.status "
        "says why, all exit code 1 but the last: 'locked' (another live process writes into this "
        "run, a job of this run included, or its lock could not be checked; nothing was changed; "
        "data.message names the holder), 'busy' (a background job of this workspace is alive; "
        "data.message names its project, run and id. Wait for it with run_status. It may be a "
        "job you did not start, the user's own or another agent's: do NOT end it with stop_run "
        "to make room for this run; end it only when the user says so), 'study_child' (the run "
        "word names a convergence-study child, \"<run>/<size>\": a background job is started "
        "for a run only), 'error' (the job could not be started; nothing is left of it), "
        "'unknown_project', 'unknown_run', 'usage_error' (2). A start that is refused changes "
        "nothing of the run: the answer of the run's earlier, ended job stays readable with "
        "run_status. This tool has NO override of a resource stop: a run that a resource "
        "limit refuses ends with run_status 'resource_stop'. The job of a run can also be its "
        "DETERMINISM CHECK (tool start_determinism_check): while that check runs, start_run on the "
        "same run is answered 'busy' or 'locked'. Other tool calls can be made while "
        "the job runs; a call that writes into the SAME run (mesh_run, render_report) is then "
        "answered 'locked'. A heavy call beside the job (a mesh build of another run) shares the "
        "machine's memory with the solver: the server does not refuse it. Time limit of this "
        "call: 120 s, PROVISIONAL (it is the start alone; the job has the run's own limits)."
        + _STUDY_JOB_START + _RUN_WORD_JOB + _ENVELOPE_JOB),
    "run_status": (
        "Read the state of the background job of a run (command `fea run-status <project> <run> "
        "[--job ID] --json`). It starts nothing and writes nothing. Arguments: project, run (both "
        "exact names), job (optional: the id start_run, start_convergence_study or "
        "start_determinism_check gave; when given and the run's job is "
        "another one, data.status is 'other_job'). Pass job whenever you have it: a later job "
        "of the same run is then never read as yours. Without job the answer is for the run's "
        "current job, which may be one you did not start (the user's own, or another agent's). "
        "WHILE THE JOB RUNS the answer is status 'ok' "
        "with exit_code 4 and data.status 'running': 'ok' then means only that the question was "
        "answered. The run is NOT finished: call again later, and read no result of this run "
        "meanwhile. data.seconds is the time since the start, data.started_at the start time, "
        "data.log_tail the last lines of the run's pipeline log ([] before the log exists). "
        "'running' holds while ANY process of the job lives and the job's process group is "
        "shown to be the job's. WHEN THE JOB HAS ENDED the answer is the job's own, and its "
        "meaning depends on the job's kind: the tool that gave the job id says it (a study's "
        "answer also has data.result.command 'converge'). For a job of start_run: status 'ok' with "
        "exit_code 0 and data.status 'ok' (the run finished and its result is trusted: for a run's "
        "job exit_code 0 is given for nothing else, except on a BUCKLING run that asked no "
        "validation case: there it means only that the run was solved, its buckling factors were "
        "stored and at least one of them is positive, and NO check judged the factors; the run's "
        "summary gives the status phrase 'COMPLETED - buckling factors not checked yet'. A buckling "
        "run whose validation case buckling_euler_column passed gives the phrase 'COMPLETED - "
        "result trusted'. On a buckling run data.result.buckling holds the factor table, the first "
        "positive factor with its critical loads, and the notes; a buckling run with no positive "
        "factor, or whose validation case ended fail or inconclusive, ends 'untrusted'). For a "
        "study, 'ok' does NOT say converged, and "
        "for a check 'not_compared' (also 'ok', exit_code 0) establishes nothing: both below. For a "
        "job of start_run also: status 'untrusted' "
        "(exit_code 2), status 'resource_stop' (exit_code 3), or status 'error' with data.status "
        "'error' (exit_code 1: the run failed, or answered another word, which "
        "data.result.status names). data.result is then the whole answer of the job's `fea run "
        "--json` (status, message, run_folder, summary_path, untrusted_reasons, stop_reason; modes "
        "on a modal run, buckling on a buckling run). "
        "Other data.status words, all status 'error', exit code 1: 'lost' (no process of the job "
        "is left and it left no answer: it was ended from outside or the machine was restarted; "
        "of a run's job the results are then incomplete or of an earlier solve; a determinism "
        "check does not change them), 'stopped' (the job was ended by "
        "stop_run), 'no_job' (the run has no job: none was started, or a later command that "
        "wrote into the run, such as mesh_run or a run at the terminal, removed the record of "
        "the ended job), 'other_job', 'unknown_project', 'unknown_run'; 'usage_error' (2). Time "
        "limit: 120 s, PROVISIONAL." + _STUDY_JOB_STATUS + _CHECK_JOB_STATUS + _RUN_WORD_JOB + _ENVELOPE_STATUS),
    "stop_run": (
        "WRITES. End the background job of a run (command `fea stop-run <project> <run> [--job ID] "
        "--json`). Arguments: project, run (both exact names), job (optional: the id start_run, "
        "start_convergence_study or start_determinism_check gave; when given and the run's job is "
        "another one, nothing is ended and data.status is "
        "'other_job'). Pass job whenever you have it: a later job of the same run is then never "
        "ended as yours. Without job this tool ends the run's current job, which may be one you "
        "did NOT start (the user's own solve, or another agent's). WHEN NOT TO STOP: never end a "
        "job you did not start unless the user says so, and never to make room for another run "
        "(start_run 'busy'): wait for it with run_status instead. The job's whole process group "
        "is ended, the solver included: a request to end first, a forced end 5 s later "
        "(PROVISIONAL), and the call returns when no process of the job is left. A signal is "
        "sent only to a process group that is shown to be this job's (by the identity of the "
        "job's leading process, or by the run's lock held by the job's run), and that is shown "
        "again before the forced end. With status 'ok' (data.status 'stopped', exit_code 0) the job was ended "
        "by this call. What it writes: the stop into the job's record, and the run's marker of a "
        "run not completed; it removes the run's lock. The results of a stopped run are "
        "incomplete or of an earlier solve: no report is made from them (render_report answers "
        "'solve_failed'), and run_status then says 'stopped'. Start the run again to get "
        "results. It removes no result file. Under status 'error', data.status says why, exit "
        "code 1: 'not_running' (the job had ended already; nothing was changed: read run_status), "
        "'no_job', 'other_job', 'error' (the job could not be ended, its processes could not "
        "be read, or the processes found could not be shown to be this job's: then nothing was "
        "signalled; lock and record are left as they are; data.message says which), "
        "'unknown_project', 'unknown_run'; 'usage_error' (2). Time limit: 120 s, PROVISIONAL."
        + _STUDY_JOB_STOP + _CHECK_JOB_STOP + _RUN_WORD_JOB + _ENVELOPE_JOB),
    "copy_run": (
        "WRITES. Copy an existing run of a project under a new run name (command `fea copy-run "
        "<project> <source run> <new run> [--keep-mesh | --new-mesh] --json`, the same code and "
        "refusals as at the terminal). Arguments: project, run (the source run; both exact names), "
        "new_run (the name of the copy), keep_mesh (optional, true or false), new_mesh (optional, "
        "true or false); give at most ONE of keep_mesh and new_mesh. THE MESH: with neither flag "
        "true the command's own rule holds: the mesh of the source is copied when the source has a "
        "built mesh. So keep_mesh false or left out STILL gives a copy with the mesh; only "
        "new_mesh true gives a copy without one. keep_mesh true asks for the mesh and is refused "
        "when the source has none. data.mesh_kept (true or false) says what was done; "
        "data.mesh_note is one line on the copied mesh (a copied mesh that a sizing check stopped "
        "is still refused by a run). What it writes: ONE new run folder, with the source's "
        "run_config.py and tag manifest, the three mesh files when the mesh is kept, and a run "
        "record of kind copy that names the source run. Results, reports, logs and a convergence "
        "study of the source are NOT copied. The source run is never changed and nothing is "
        "replaced or removed; the command takes no lock on the source, so do not copy a run while "
        "a mesh build of it runs (mesh_run): the copied mesh files can then be of two builds. "
        "This tool takes no edit option: the copy holds the source's settings as they stand. "
        "With status 'ok' (data.status 'created', exit_code 0) data.new_run is the name of the "
        "copy and data.run_folder its folder; data.changes is [] and data.warning a text or null "
        "(the validation block of the settings no longer fits its loads). Under status 'error', "
        "data.status says why: 'refused' (1: the command refused and NOTHING was written: an "
        "unknown source run, a convergence-study child as the source, a source without "
        "run_config.py or tag manifest, a name that is taken or not allowed, keep_mesh without a "
        "mesh; data.message says which), 'error' (1: the copy broke off after the new folder was "
        "made; data.run_folder_left is false when that folder was removed again and true when it "
        "still stands, half made: then do not use the name), 'unknown_project' (1), 'usage_error' "
        "(2). Time limit: 120 s, PROVISIONAL (not measured for a large mesh). A call that the "
        "limit ends answers status 'error' with exit_code null and can leave a half-made run "
        "folder: check the project (project_status)." + _NEW_RUN_WORD + _RUN_WORD
        + _ENVELOPE_COPY_RENAME),
    "rename_run": (
        "WRITES. Rename ONE run of a project (command `fea rename-run <project> <run> <new run> "
        "--json`, the same code and refusals as at the terminal). Arguments: project, run (the "
        "run's name now; both exact names), new_run (its new name). What it writes: it MOVES the "
        "run folder to the new name, renames the solver, log, report and picture files inside it "
        "(and inside its convergence-study children) whose names carry the run name, and rewrites "
        "the run names in the study's record. No file content of solver output or of a written "
        "report is rewritten, and nothing is removed. After the call every tool must be given "
        "the NEW run name. What KEEPS the old name: the text inside solver output and written "
        "reports; the answer of the run's ENDED background job (run_status data.result still "
        "holds the old run folder and summary path); and the records of other runs that were "
        "copied from this run (their `parent`). With status 'ok' (data.status 'renamed', "
        "exit_code 0) data.run is the old name, data.new_run the new one and data.run_folder the "
        "folder under the new name. Under status 'error', data.status says why, exit code 1: "
        "'locked' (another live process writes into this run and holds its lock, a background "
        "job of it included, or the lock could not be checked; NOTHING was changed; data.message "
        "names the holder: wait until it has ended and call again), 'refused' (the command "
        "refused and NOTHING was changed: an unknown run, a convergence-study child (rename its "
        "base run), the same name, a name that is taken or not allowed, an old folder layout, a "
        "file that already stands under the new name; data.message says which), 'failed' (the "
        "rename BROKE OFF after it had begun: data.undone true = every change was taken back and "
        "the old name stands; data.undone false = taking back failed too, files of the run can "
        "stand under the old and the new name: use neither name, and tell the user to check the "
        "run folder by hand), 'unknown_project'; 'usage_error' (2). A rename that changes ONLY "
        "the letter case of the name (run1 to RUN1) is refused by this tool before any process "
        "is started, because the new name counts as taken; it is done at the terminal. A run "
        "that the first call renamed away is unknown to a second call under its old name "
        "('refused' before launch: no such run). 'locked' covers a solve, a mesh build, a report, "
        "a picture, a convergence study and `fea check`: do not rename while the user has it "
        "open in the menu, a viewer or a tagging session; ask the user first. Time limit: 120 s, "
        "PROVISIONAL."
        + _NEW_RUN_WORD + _RUN_WORD + _ENVELOPE_COPY_RENAME),
    "rename_project": (
        "WRITES. Rename a whole project (command `fea rename-project <project> <new project> "
        "--json`, the same code and refusals as at the terminal). Arguments: project (its exact "
        "name now), new_project (its new name). It CHANGES THE NAME EVERY LATER CALL MUST USE: "
        "after status 'ok' the old project name is unknown to every tool. What it writes: it "
        "MOVES the project folder to the new name, renames the solver files of every run and "
        "convergence-study child (their names begin with the project name) and rewrites the "
        "project name in project_config.py. Run names, meshes, results and settings are not "
        "changed; written reports and the text inside solver output keep the old name, and so "
        "does the answer of an ENDED background job of any of its runs (run_status data.result "
        "holds paths under the old project folder). Nothing is removed. new_project must pass "
        "the folder-name rule (ASCII letters, digits, underscore and hyphen only, no leading hyphen, "
        "at most 40 characters; checked by this tool before any process is started: 'refused'); "
        "every other rule is the command's answer: it allows lower-case letters, digits and "
        "underscores only, and refuses a name that is taken (data.status 'refused'). With status "
        "'ok' (data.status 'renamed', exit_code 0) data.project is the old name, "
        "data.new_project the new one and data.project_path the folder under the new name. Under "
        "status 'error', data.status says why, exit code 1: 'locked' (a live process writes into "
        "a run or a study child of this project and holds its lock, a background job included, "
        "or a lock could not be checked; NOTHING was changed; data.message names the holder), "
        "'refused' (the command refused and NOTHING was changed; data.message says why), "
        "'failed' (the rename BROKE OFF after it had begun: data.undone true = every change was "
        "taken back and the old name stands; data.undone false = taking back failed too: files "
        "can stand under the old and the new name, use neither and tell the user to check the "
        "project folder by hand), 'unknown_project'; 'usage_error' (2). 'locked' covers a solve, "
        "a mesh build, a report, a picture, a convergence study and `fea check`: do not rename "
        "while the user has it open in the menu, a viewer or a tagging session; ask the user "
        "first. Time limit: 120 s, PROVISIONAL." + _ENVELOPE_COPY_RENAME),
    "edit_run": (
        "WRITES. Change values of the set-up of an EXISTING run in place (command `fea edit-run "
        "<project> <run> [--force=TAG=VALUE] [--axis=TAG=x|y|z] [--material NAME] [--nlgeom on|off] "
        "[--validation-force=VALUE] --json`, the same code and refusals as at the terminal). "
        "Arguments: project, run (both exact names) and, each optional: force (an object {\"tag\": "
        "NAME, \"value\": NUMBER}: the new value of the force load on that tag, a finite number of "
        "either sign, along the axis the load has), axis (an object {\"tag\": NAME, \"axis\": \"x\" | "
        "\"y\" | \"z\"}: the axis of the force load on that tag; its value is carried over), material "
        "(the name of a material of the library: list_materials), nlgeom ('on' or 'off': large "
        "deflection), validation_force (a finite number: the force of the run's VALIDATION block). "
        "ONE force and ONE axis in a call: a second tag is a second call. The edits of one call are "
        "all written or none is. A force or axis edit is NOT carried into the VALIDATION block: "
        "when the run has one, give validation_force in the same call, and read data.warning (a "
        "text when the VALIDATION block no longer fits the loads, else null). NEVER ON A RUN THAT "
        "HOLDS RESULTS: a run with any file under its results folder is not edited by this tool "
        "(data.status 'has_results'), and the tool has no argument that overrides this. Copy the "
        "run (copy_run) and edit the copy. What it writes: the run's run_config.py alone, replaced "
        "in one step; the mesh, the tag manifest and the run record are not touched, and nothing "
        "is removed. Pressure loads, offsets, gravity, the centrifugal load (this tool has no argument "
        "for it yet), constraints, tags and the symmetry plane are not editable here: set up a new "
        "run (setup_run). With status 'ok', data.status is "
        "'edited' (run_config.py was replaced; data.changes lists each change as 'what: old -> "
        "new'; data.written true) or 'unchanged' (the run holds these values already, or no edit "
        "was given: nothing was written, data.changes []); data.config_path is the file. Under "
        "status 'error', data.status says why, exit code 1, and NOTHING was changed unless "
        "data.written is true: 'has_results', 'locked' (another live process writes into this run "
        "and holds its lock, a background job of it included, or the lock could not be checked; "
        "data.message names the holder: wait until it has ended and call again), 'refused' (an "
        "unknown run, a convergence-study child, a run that has convergence-study children, a tag "
        "that carries no editable force load, an unknown material, a material or large-deflection "
        "change the run's analysis does not allow, no VALIDATION force to change; data.message "
        "says which), 'error' (run_config.py could not be written, or the command met a fault it "
        "does not know; data.written false = the original stands), 'unknown_project'; "
        "'usage_error' (2). A force, axis, material, nlgeom or validation_force of the wrong form "
        "is 'refused' before any process is started. 'locked' covers a solve, a mesh build, a "
        "report, a picture, a convergence study and `fea check`: do not edit while the user has "
        "the run open in the menu. After an edit the run's mesh stands as it was; solve the "
        "run again (start_run) for results of the new values. Time limit: 120 s, PROVISIONAL."
        + _RUN_WORD + _ENVELOPE_COPY_RENAME),
    "untag": (
        "WRITES. Remove ONE tag from the tag manifest of a run (command `fea untag <project> <tag> "
        "--run <run> --json`, the same code and refusals as at the terminal). Arguments: project, "
        "run (both exact names), tag (the tag's name: letters, digits, underscore; the command "
        "reads it in upper case). What it writes: the run's tag manifest without that tag, and it "
        "removes the run's tagging session file, which is rebuilt at the next tagging. The mesh, "
        "run_config.py and the results are not touched. NOT CHECKED BY THE COMMAND: a tag that a "
        "load or a constraint of the run's run_config.py still names is removed all the same, and "
        "the run then fails its checks (presolve_check) until the set-up no longer names it: read "
        "the run's set-up before removing a tag. A removed tag is not brought back by this tool. "
        "With status 'ok' (data.status 'removed', exit_code 0) data.removed holds the name removed "
        "and data.tags the names that remain. Under status 'error', data.status says why, exit "
        "code 1, and NOTHING was changed (data.manifest_changed false): 'unknown_tag' (no tag of "
        "that name; data.tags lists the ones present), 'has_results' (the run was solved: its "
        "tags are never changed; copy the run with copy_run, or set up a new one), 'locked' "
        "(another live process writes into this run and holds its lock, a background job of it "
        "included, or the lock could not be checked; data.message names the holder: wait until it "
        "has ended and call again), 'refused' (an unknown run, a run without a tag manifest, an "
        "old folder layout, the removal of the LAST tag, or a fault the command does not know; "
        "data.message says which; only if data.manifest_changed is true under this word was the "
        "manifest left changed: then tell the user to check it by hand), 'unknown_project', "
        "'usage_error' (1). The word 'listed' (no tag named) is the terminal's and is never "
        "answered here: tag is required. 'locked' covers a solve, a mesh build and a report only: "
        "do not remove a tag while the user has the run open in a tagging session. Time limit: "
        "120 s, PROVISIONAL." + _ENVELOPE_COPY_RENAME),
    "start_convergence_study": (
        "WRITES. Start the CONVERGENCE STUDY of an existing run as a BACKGROUND JOB and return at "
        "once (command `fea start-study <project> <run> [--sizes=<a,b,...>] [--force] "
        "[--watch=<KIND:TAG,...>] [--allow=<KEY=PCT,...>] [--auto] [--ratio=<R>] [--max-steps=<N>] "
        "--json`; an argument left out gives no word, so the study's own default holds). A "
        "convergence study builds a mesh of the run's part at each element size and solves "
        "the run on it, each as a size run of its own under the run, and records the result of "
        "every size, so that the change from size to size can be read. The job is `fea converge "
        "<project> <run>` with the same words and --json, the same code, checks and limits as "
        "a study at the terminal, in a process of its own. It is DETACHED: it goes on when this "
        "server ends or is restarted, and it can take from minutes to hours. It is followed with "
        "run_status and ended with stop_run, the tools of a run's background job: there is no "
        "second set of status or stop tools. THREE FORMS, by what is given (at least one of sizes, "
        "watch and auto; with none of them the command answers 'usage_error'): (a) SIZES: the "
        "sizes given are built and solved; (b) REFINE UNTIL SETTLED, auto true, with neither sizes "
        "nor force, on a run that holds NO study yet: the study chooses its own sizes, each step "
        "finer than the one before by ratio (a tet run: the element size divided by it; a hex "
        "run: each division count multiplied by it and rounded up), and stops at the first of: "
        "the largest displacement and every judged watched quantity changed within their limits "
        "on the last refinement (data.result.auto.stop 'settled'), max_steps steps were built "
        "('max_steps'), the next step's predicted node count is above a node ceiling or the "
        "memory budget ('node_ceiling', 'memory_budget'; nothing of that step is built), or a "
        "step is stopped by a resource limit or its solve fails; the peak stress is judged but "
        "does not hold the stop (to steer by a stress, watch one away from supports and loads); "
        "(c) ADD WATCHED QUANTITIES, watch WITHOUT sizes and auto: the quantities are added to the "
        "run's FINISHED study from the stored results of every recorded size and NOTHING is "
        "meshed or solved (data.result.added_from_stored true; on a study made by refine until "
        "settled, data.result.auto is the stored record of that earlier job, NOT a stop of this "
        "one). Arguments: project, run (both exact names; run is "
        "the BASE run of the study: it must have a BUILT MESH, else the study is 'refused'; the "
        "study does NOT check that the run was solved. Solve it first: on a tet run the pre-check "
        "of the finest size is made only from the results of the base run, and refine until "
        "settled on a tet run is refused without them), sizes (optional, a "
        "LIST of numbers, the element sizes in mm, such as [5, 4]: one or more members, each a "
        "finite whole or decimal number), force (true or false, optional; false when left out; "
        "with sizes only), watch (optional, a LIST of texts, each ONE quantity to watch, KIND:TAG "
        "or KIND:TAG@PCT, such as [\"disp:LOAD\", \"mises:HOLE@3\"]: KIND one of disp (the largest "
        "displacement over the nodes of the tag, mm), ux, uy, uz (the signed component of largest "
        "size there, mm), mises (the largest nodal von Mises stress there, MPa), reaction (the "
        "resultant reaction force of a support tag, N); TAG a tag of the run; @PCT the "
        "quantity's own allowable change in percent, else 2 (5 for mises), PROVISIONAL; each "
        "quantity gets its rows and a verdict in data.result.watched), change_limits (optional, an "
        "OBJECT of the allowable changes in percent of the study's two verdicts, the keys disp (the "
        "largest displacement) and stress (the peak stress), such as {\"disp\": 1.5, \"stress\": "
        "5}, handed on as the ONE word --allow=disp=1.5,stress=5; a key left out keeps its "
        "default, 2 and 5, PROVISIONAL), auto (true or false, "
        "optional), ratio (optional, with auto only: a number of 1.3 or more; left out = 1.5, "
        "PROVISIONAL), max_steps (optional, with auto only: a whole number from 2 to 10; left out "
        "= 5, PROVISIONAL). "
        "The FIRST study of a run needs at least two different sizes. A later call may give one "
        "size alone: the study ADDS the sizes of this call to the run's record, and a size that "
        "is already recorded is built and solved again and REPLACES its record. 'refused' before "
        "any process is started (exit_code null, data {}, summary says why): the FORM of an "
        "argument (sizes: a text such as \"5,4\", an empty list, a member that is true or false, "
        "null, a text, a list or not finite; watch: a text, an empty list, a member that is no "
        "text, or that holds a comma, white space or a character that cannot be printed: give "
        "each quantity as a member of its own; change_limits: no object, an empty object, a value that is "
        "not a finite number, a key that holds a comma, '=' or white space; ratio: not a finite "
        "number; max_steps: not a whole number of 1 or more), and what the STUDY'S OWN PARSERS "
        "refuse of watch, change_limits, auto, ratio and max_steps, with the study's own line in "
        "summary (it names the command's words: --watch, --allow for change_limits, --auto, "
        "--ratio, --max-steps): a watch "
        "member that is not KIND:TAG, an unknown kind, a quantity named twice, a percent that is "
        "not a plain decimal above 0 and below 100; a change_limits key other than disp and stress; a "
        "ratio below 1.3; a max_steps outside 2 to 10; auto with sizes or with force; ratio or "
        "max_steps without auto. Of sizes this tool checks the FORM alone. "
        "This tool does NOT wait for the study. With status 'ok' "
        "(data.status 'started', exit_code 0) data.job is the id of the job and data.started_at "
        "its start time: 'ok' says only that the job was started, NOT that the study was "
        "accepted, solved or converged. A REFUSAL OF THE STUDY ARRIVES IN run_status, NOT IN THIS "
        "TOOL'S ANSWER, for everything else: one size alone on a first study, a size that is zero "
        "or negative, a run with no built mesh, two sizes of a hex run that give one and the same "
        "mesh, a finest size above the study's node ceiling (hex run: by the planned node count; "
        "tet run: only when the base run has results), a watched TAG the run does not hold, a "
        "watched reaction that the rules of the reaction probe refuse, auto on a run that already "
        "holds a study (it is removed only at the terminal, `fea delete-study <project> <run> "
        "--yes`: no tool removes a study), the first step of auto above a node ceiling, watch "
        "alone on a run with no study or with a recorded size whose stored results cannot be "
        "read, and force with watch alone: each is answered by this tool with "
        "'started' and then by run_status with data.status 'refused' (exit_code 1), the reason "
        "in data.result.message, and nothing built. Call run_status (pass data.job as job) "
        "until it no longer says 'running', and read no result of the study before that. WHEN "
        "THE STUDY HAS ENDED, data.result of that run_status answer is the whole answer of `fea "
        "converge --json`: data.result.manifest.records holds one record for every recorded "
        "size, data.result.failed the sizes of this call that were refused, stopped or failed in "
        "their solve and so not recorded (null when a resource stop left the study with no "
        "outcome). AFTER A STOP BY THE TIME LIMIT OR THE MEMORY GUARD (data.status "
        "'resource_stop', exit_code 3) the sizes of this call that were not yet started are NOT "
        "in data.result.failed and were NOT solved: a record of such a size in "
        "data.result.manifest.records, if one stands, is that of an EARLIER call. Only "
        "data.status 'ok' says that every size of this call was solved and recorded (refine until "
        "settled: that the study stopped as planned, data.result.auto.stop says how, and only "
        "'settled' says that it settled; the add form: that the quantities were added from the "
        "stored results), data.result.displacement_verdict, data.result.stress_verdict and the "
        "verdict of each entry of data.result.watched what the study says about convergence "
        "(run_status data.status 'ok' does NOT say that the study converged)."
        + _STUDY_VERDICT_VALUES + " The first report, "
        "run or mesh build of the "
        "run afterwards removes that answer from run_status: the study's manifest, the record "
        "it writes under the run, is the lasting record. ONE background job per run and ONE "
        "per workspace at a time, the solve of a run and a study alike (the memory budget is "
        "for one solver). force true lets ONE thing through: a study whose finest size of this "
        "call would have more nodes than the study's node ceiling is attempted (without force "
        "it is 'refused' before anything is built, where that pre-check is made). force switches "
        "off nothing else: the "
        "resource check of every size run stands, and a size it stops is reported in "
        "data.result.failed. Do not set force unless the user asked for it. What it writes: "
        "the run's lock and the job's record, result file and log in the run's job folder "
        "(.job); the job then writes what a study writes, the size runs and the study's record "
        "and report under the run. The mesh, the set-up and the results of the run itself are "
        "not changed. Under status 'error', data.status says why, all exit code 1 but the last: "
        "'locked' (another live process writes into this run, a job of this run included, or "
        "its lock could not be checked; nothing was changed; data.message names the holder: a "
        "second study on a run whose study still runs is answered so), 'busy' (a background "
        "job of this workspace is alive; data.message names its project, run and id. Wait for "
        "it with run_status. It may be a job you did not start: do NOT end it with stop_run to "
        "make room; end it only when the user says so), 'study_child' (the run word names a "
        "convergence-study child, \"<run>/<size>\": a study is started for a run only), 'error' "
        "(the job could not be started; nothing is left of it), 'unknown_project', "
        "'unknown_run', 'usage_error' (2). Time limit of this call: 120 s, PROVISIONAL (it is "
        "the start alone; the study has its own limits)."
        + _RUN_WORD_JOB + _ENVELOPE_STUDY),
    "render_picture": (
        "WRITES. Write ONE picture (a PNG file) of ONE result field of a solved run, without a "
        "window (command `fea view-picture <project> <run> --field F [--increment N] [--scale S] "
        "[--no-undeformed] --json`, the same code as at the terminal). The pipeline "
        "chooses the place: inside the run folder, results/pictures/<field>.png, or "
        "results/pictures/<field>_inc<N>.png when increment is given. No argument names a file or "
        "a folder: a call that gives one is refused and no process is started. One field per "
        "call, one picture per answer: call again for another field. Arguments: project, run "
        "(both exact names), field (ONE field key, such as \"U\" or \"S_Mises\"; letters, digits and "
        "underscore only, else the call is 'refused' and no process is started; which keys the "
        "result file holds is the command's answer), increment (optional, a positive whole "
        "number; left out = the last increment), scale (optional: one of the TEXTS \"default\", "
        "\"true\" (true scale, factor 1.0) and \"auto\", or a positive number; here the text \"true\" "
        "is a scale word and is accepted, the JSON value true is refused; left out = the view saved "
        "by the results window for that field, else "
        "the default rule), no_undeformed (optional, true or false: true hides the undeformed "
        "outline). NO picture without a window exists for the mesh, the tags or the geometry: "
        "this tool shows result fields only, and the pipeline shows those three in a Gmsh window "
        "only, which no tool opens. What it writes and REPLACES without a question: the picture "
        "of that field (and increment), and a VTU result file when none stands (a run solved "
        "without one); every file written beside the picture is named in data.also_written. A "
        "run start removes the pictures with the results they show. It changes no mesh, no "
        "result and no report file. It renders the results of the last solve and does not check "
        "that they belong to the mesh on disk: after mesh_run, solve again before a picture. "
        "While it works it holds the run's lock; the files of an ENDED background job of the run "
        "(what run_status reads) are removed before the picture is written, as render_report "
        "does. With status 'ok', data.picture_path (also paths.picture_path) is the PNG file, its "
        "real absolute path; data.field the field shown; data.peak the value of largest "
        "magnitude of that field, with its sign, and data.peak_unit its unit (mm for U, MPa for "
        "S_Mises); data.scale the factor the deformation is drawn with and data.scale_mode the "
        "rule that gave it; data.increment the increment shown; data.show_undeformed whether the "
        "undeformed outline is drawn; data.used_saved_view whether a view saved by the results "
        "window gave the scale and the outline switch; data.also_written the other files written "
        "([] when none). Under status 'error', data.status says why: 'no_results' (the run holds "
        "no results), 'solve_failed' (the marker of a run not completed stands: no solve has "
        "completed since the last start of this run; nothing is rendered), 'unknown_field' (the "
        "field key is no field of the pipeline or the results of this run do not hold it; "
        "data.message names it and lists the fields that can be shown; no picture is written or "
        "replaced), 'locked' (another live process writes into this run and holds its lock, or "
        "the lock could not be checked; nothing was changed; data.message names the holder: wait "
        "until it has ended and call again), 'not_static' (the run's run_config.py asks for an "
        "analysis type other than static, such as a modal run: the picture shows the result of a "
        "static analysis only; no result file was read and nothing was written; data.message "
        "names the run and its type), 'unknown_project', 'unknown_run', 'error' "
        "(everything else the command words itself: an increment the run does not hold; a result "
        "file under another job name; an old run layout), 'load_history' (the run's "
        "run_config.py holds a load history, HISTORY or CURVES: the picture reads one final state "
        "and does not read a load history in this version; no result file was read and nothing "
        "was written; data.peak is null; data.message is that one line), all exit code 1, and "
        "'usage_error' (2). "
        "The word 'no_picture_route' (exit code 1) belongs to the terminal form with --geometry, "
        "--tags or --mesh; this tool never passes those words. data.also_written is a list under "
        "every data.status. The call WAITS until the command ends; time limit 900 s, PROVISIONAL "
        "(not measured). A call that the limit ends answers status 'error' with exit_code null "
        "and the `next` text of an interrupted writer, and can leave a picture half written. The "
        "off-screen render is untested on Windows." + _RUN_WORD + _ENVELOPE_COPY_RENAME),
    "start_determinism_check": (
        "WRITES. Start the solver DETERMINISM CHECK of a solved run as a BACKGROUND JOB and return "
        "at once (command `fea start-check <project> <run> [--threads N] [--trials N] --json`). The "
        "check solves the run's solver input several times over with the same number of threads "
        "and compares the displacements. It is about REPEATABILITY ONLY, never about whether the "
        "results are right. The job is `fea check <project> <run> [--threads N] [--trials N] "
        "--json` in a process of its own. It is DETACHED: it goes on when this server ends or is "
        "restarted. It is followed with run_status and ended with stop_run: there is no second set "
        "of status or stop tools. Arguments: project, run (both exact names; the run must have "
        "been SOLVED first and its last solve must have completed (not failed, stopped or ended), "
        "else 'error' and nothing is changed), threads (optional, a whole "
        "number of 1 or more; left out = the pipeline's thread setting; a number above that "
        "setting, CCX_NUM_THREADS, is refused by the command with 'usage_error'), trials "
        "(optional, a whole number of 1 or more: the number of solves; left out = 6, so 6 solves "
        "by default). An argument that is left out is not passed on: the command's own default "
        "holds. 1 trial compares nothing: its verdict is 'not_compared', data.result.safe_threads "
        "and unsafe_threads are empty and results[].deterministic is null. There is no sweep over "
        "thread counts and no unpinned run here: to compare thread counts, call once per count, "
        "one after the other, each after the job before it has ended; the wider check is the "
        "foreground `fea check --sweep` at the terminal. NO MEMORY OR TIME LIMIT stands on these "
        "solves and NO RESOURCE CHECK is made at the start: each solve is a full solve of the "
        "run's input. This tool does NOT wait. With status 'ok' (data.status "
        "'started', exit_code 0) data.job is the id of the job and data.started_at its start "
        "time: 'ok' says only that the job was started, NOTHING about determinism. Call "
        "run_status (pass data.job as job) until it no longer says 'running'. The verdict is that "
        "answer: status 'ok' with data.status 'deterministic' (the solves reproduced each other) "
        "or 'not_compared' (one solve: nothing is established); status 'untrusted' with "
        "data.status 'non_deterministic' (exit_code 2: the solves did NOT reproduce each other, "
        "so do not trust results solved with that thread count); status 'error' (the check "
        "failed: nothing is established). data.result is then the whole answer of `fea check "
        "--json`. ONE background job per run and ONE per workspace at a time, the solve of a run, "
        "a study and a check alike. The answer of the run's earlier job is REPLACED by this one. "
        "What it writes: the run's lock and the job's record, result file and log in the run's "
        "job folder (.job), and while it works one trial folder per solve beside the run's solver "
        "input, removed after a solve that ended well. The results of the run are not changed. Under "
        "status 'error', data.status says why, all exit code 1 but the last: 'locked' (another "
        "live process writes into this run, a job of this run included, or its lock could not be "
        "checked; nothing was changed; data.message names the holder), 'busy' (a background job "
        "of this workspace is alive; data.message names its project, run and id. Wait for it "
        "with run_status. It may be a job you did not start: do NOT end it with stop_run to make "
        "room; end it only when the user says so), 'study_child' (the run word names a "
        "convergence-study child: a check job is started for a run only), 'error' (the run is "
        "not solved yet, its last solve did not complete, or the job could not be started; "
        "data.message says which), "
        "'unknown_project', 'unknown_run', 'usage_error' (2). Time limit of this call: 120 s, "
        "PROVISIONAL (it is the start alone)." + _RUN_WORD_JOB + _ENVELOPE_CHECK),
}

# Parameter type of the coverage table -> its JSON schema.
_SCHEMA_OF = {
    "project": {"type": "string"},
    "run": {"type": "string"},
    "tag_name": {"type": "string"},
    "flag": {"type": "boolean"},
    "positive_int": {"type": "integer"},
    "positive_number": {"type": "number"},
    "vector3": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
    "json_object": {"type": "object"},
    "new_project_name": {"type": "string"},
    "new_run_name": {"type": "string"},
    "step_path": {"type": "string"},
    "stdin_json": {"type": "object"},
    "field_list": {"type": "string"},
    "field_key": {"type": "string"},     # ONE field key (render_picture, GM.20.2.c1)
    "report_scale": {"type": ["string", "number"]},
    "job_id": {"type": "string"},
    # The four types of edit_run (GM.20.2.b1). The two objects take exactly their two keys.
    "number": {"type": "number"},
    "tag_number": {"type": "object", "properties": {"tag": {"type": "string"}, "value": {"type": "number"}},
                   "required": ["tag", "value"], "additionalProperties": False},
    "tag_axis": {"type": "object",
                 "properties": {"tag": {"type": "string"}, "axis": {"type": "string", "enum": ["x", "y", "z"]}},
                 "required": ["tag", "axis"], "additionalProperties": False},
    "material_name": {"type": "string"},
    # The sizes of start_convergence_study (GM.20.2.b3): one or more numbers.
    "number_list": {"type": "array", "items": {"type": "number"}, "minItems": 1},
    # The watched quantities and the allowable changes of start_convergence_study (G6.5.6.a): one
    # or more texts; an object of one or more numbers (what they say is the study's own check).
    "watch_list": {"type": "array", "items": {"type": "string"}, "minItems": 1},
    "allow_object": {"type": "object", "additionalProperties": {"type": "number"}, "minProperties": 1},
}


class ToolTableError(ValueError):
    """The tool slots of the coverage file and the descriptions of this module do not agree, or a
    tool slot stands on a command that writes and its tool is not in WRITING_TOOLS (or the
    reverse): the tools cannot be offered."""


def input_schema(entry: dict) -> dict:
    """The JSON schema of a tool's arguments, made from the typed parameters of its command's
    entry in the coverage table. The schema is what a client is SHOWN; the checks themselves are
    the runner's."""
    properties = {}
    for name, spec in entry["parameters"].items():
        if spec["type"] == "choice":
            properties[name] = {"type": "string", "enum": list(spec["choices"])}
        else:
            properties[name] = copy.deepcopy(_SCHEMA_OF[spec["type"]])     # never the table's own objects
            if "items" in properties[name]:
                properties[name]["items"] = dict(properties[name]["items"])
    return {
        "type": "object",
        "properties": properties,
        "required": [name for name, spec in entry["parameters"].items() if spec["required"]],
        "additionalProperties": False,
    }


def tool_table(coverage_file=None) -> dict:
    """{tool name: {"name", "command", "description", "inputSchema"}} in the order of TOOL_ORDER:
    one entry per command of the coverage table whose `tool` slot is a text.

    coverage_file  another coverage file (tests only; never filled from a client's value)

    Raises coverage.CoverageError when the file cannot be used at all, and ToolTableError for the
    four faults of the table (module docstring); each sentence is one line and names the fault."""
    commands = coverage.load(coverage_file)
    slots = {}
    for command, entry in commands.items():
        tool = entry["tool"]
        if tool is None:
            continue
        if entry["writes"] is not False and tool not in WRITING_TOOLS:
            raise ToolTableError(
                f"tool table: the tool slot {tool!r} stands on the command {command!r}, which writes "
                f"(\"writes\": true); only a read-only command may be offered as a tool here, or a "
                f"tool that stands in the tuple of writing tools {WRITING_TOOLS}")
        if entry["writes"] is False and tool in WRITING_TOOLS:
            raise ToolTableError(
                f"tool table: the tool {tool!r} stands in the tuple of writing tools and its command "
                f"{command!r} says \"writes\": false; the two must agree")
        if tool in slots:
            raise ToolTableError(
                f"tool table: the tool name {tool!r} stands in two slots, on the commands "
                f"{slots[tool]!r} and {command!r}; one tool is one command")
        slots[tool] = command
    for tool, command in slots.items():
        if tool not in DESCRIPTIONS:
            raise ToolTableError(
                f"tool table: the slot of the command {command!r} names the tool {tool!r}, which has "
                f"no description in mcp_server/tools.py")
    for tool in DESCRIPTIONS:
        if tool not in slots:
            raise ToolTableError(
                f"tool table: the tool {tool!r} has a description in mcp_server/tools.py and no "
                f"command of the coverage file names it in its tool slot")
    order = [tool for tool in TOOL_ORDER if tool in slots] + sorted(set(slots) - set(TOOL_ORDER))
    return {tool: {"name": tool, "command": slots[tool], "description": DESCRIPTIONS[tool],
                   "inputSchema": input_schema(commands[slots[tool]])}
            for tool in order}


def call(tool, arguments, coverage_file=None) -> dict:
    """The envelope (envelope.build) of one tool call. Never raises for a fault of the request or
    of the table: the answer is then "refused" and no process was started.

    tool           a tool name of tool_table(); any other word is refused
    arguments      the client's arguments object, handed to the runner AS IT IS; anything that is
                   not a JSON object (a list, a text, null) is refused here
    coverage_file  another coverage file (tests only; never filled from a client's value)

    Only the command and the arguments go to runner.run_command: the time limit, the pipeline
    folder, the interpreter and the environment are never taken from a client. The call BLOCKS
    until the command ends: call it from a worker thread, never from the protocol loop.

    The envelope the runner returns is written ONCE as strict JSON (allow_nan off). When that
    fails for a value that is not finite, the answer is NOT passed on: the caller gets "error"
    with the same exit code, data {} and paths {}, the stdout_tail as it was, and a `next` that
    says so. A finite envelope is returned as the runner gave it.
    """
    try:
        table = tool_table(coverage_file)
    except (coverage.CoverageError, ToolTableError) as error:
        return envelope.refused(str(error), type(error).__name__)
    if type(tool) is not str or tool not in table:
        return envelope.refused(f"unknown tool {tool!r:.80}; the tools are: {list(table)}")
    if type(arguments) is not dict:
        return envelope.refused(f"{tool}: the arguments must be a JSON object of named values, "
                                f"not a {type(arguments).__name__}")
    answer = runner.run_command(table[tool]["command"], arguments, coverage_file=coverage_file)
    try:
        json.dumps(answer, allow_nan=False)
    except ValueError as error:
        return envelope.build(
            envelope.ERROR, answer["exit_code"],
            f"{tool}: the command's answer holds a value that is not finite (NaN or Infinity) and "
            f"was not passed on ({error})",
            {}, {}, answer["stdout_tail"], NEXT_NOT_PASSED_ON)
    return answer
