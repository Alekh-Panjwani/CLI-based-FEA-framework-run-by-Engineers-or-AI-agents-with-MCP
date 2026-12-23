# Operator manual of the fea pipeline

This file is written for an AI that operates the pipeline from a terminal and cannot ask anyone.
It states only what was read in the code. A cell or a section that says "Not documented yet" is a gap
of this manual: it does NOT mean "no", "none" or "allowed". A test of the suite
(tests/test_operator_manual_g312a.py) compares sections 2 and 4 with the code.

Projects live in the workspace folder (environment variable FEA_WORKSPACE, default ../fea_workspace;
see core/workspace.py), not in the pipeline folder. A project or run is named bare (`beam`, `run_01`).
Setting FEA_NO_GUI to any non-empty value tells the pipeline that no window may open.

How to read a row of section 2:
- `command`: the command word and its route, as `fea --help` lists them.
- `synopsis`: the line `fea --help` prints for it. It is NOT the full list of options: read `more`.
- `writes`: "yes" = the command can create, change or delete a file in the project or the workspace
  (trial folders and log files count). "no" = the code read for this row writes nothing.
- `--json`: "no", or the code object that builds or documents the ONE JSON object on stdout.
- `window`: "no", or what opens, and what the code does when FEA_NO_GUI is set.
- `more`: where the code accepts something the synopsis does not show, or "none".
- `source`: the code object the row was read from, by dotted name.

Not covered yet:
- Sections 1, 3, 5, 6, 7, 8 and 9 (see each section).
- The options of the child tools view.py, tagging.pick, tools.convergence and
  tools.check_solver_determinism, and the option grammar of copy-run and edit-run beyond the synopsis.
- The tools that the `python -m mcp_server` door offers.
- What `fea <command> --help` prints for a single command.
- Every cell that says "Not documented yet".

## 1. Task index

Complete for: nothing yet. Not complete: everything.

Not documented yet.

## 2. Command reference

One row per entry of the usage text (`cli.USAGE`), plus the row `help`. The bare `fea` (no word) opens
the interactive menu and is not a row here. For run, view, tag, untag, setup, mesh, converge, check,
summary, open-report, copy-run, edit-run, reaction and presolve-check the project word may be a bare
name, a path, a unique prefix or a unique substring (cli.resolve_project).

| command | synopsis | what it does | writes | --json | window | more | source |
|---|---|---|---|---|---|---|---|
| help | none printed (three spellings: `help`, `-h`, `--help`) | prints the usage text and returns 0 | no | no | no | none | `cli.main` |
| list | `fea list` | prints each project, with the flags "no geometry" and "not tagged" where they apply, and under it each run with its marks or "not run" | no | `cli.list_json` | no | the synopsis shows no `--json`; the exact word `--json` is accepted; any other flag is ignored | `cli.main` |
| new | `fea new <n> [--step PATH]` | creates a project folder with a geometry folder, a runs folder and a project configuration file. Without `--step` the native file picker is then offered. With `--step PATH` the STEP file is checked first and copied in, and nothing is created on a refusal | yes | no | without `--step`: the native file picker; refused with exit 2, before anything is created, when FEA_NO_GUI is set or standard input is not a terminal. With `--step`: no | `--step=PATH` is accepted too; with `--step`, any other word that starts with `--` and a second name are usage errors (exit 9) | `cli.new_project`, `cli.new_project_with_step`, `cli.step_picker_refusal` |
| run | `fea run <project> [run]` | starts run.py as a child process with the project path, the run and every further word. With no run named, the project's only run is used (exit 1 when it has none or several) | yes (it solves and writes into the run folder: docstring of core.run_json.build_body) | `core.run_json.build_body` | Not documented yet for the whole run. Read: the HTML report is written without opening a browser (help text of `--no-report`) | the synopsis shows no `--json`; the exact word `--json` is accepted anywhere after `run`. Further words go to run.py unchanged; its options are `--no-vtu`, `--verbose`, `--no-report` and `--accept-resource-risk REASON` (may be repeated): `run.build_parser` | `cli.main`, `cli.execute` |
| view | `fea view <project> [run]` | starts view.py as a child process. With no further word it passes `--results` when a run is named and `--geometry` when none is | Not documented yet | Not documented yet | `--paraview`, and the results window without `--screenshot`: refused with exit 1 when FEA_NO_GUI is set. `--tags` and `--mesh`: a Gmsh window; when FEA_NO_GUI is set nothing is opened, one line says so, exit 0. `--geometry`: Not documented yet | further words go to view.py unchanged; its options: Not documented yet | `cli.main`, `view.main`, `viewing.gmsh_viewer.view_geometry`, `viewing.gmsh_viewer.view_mesh` |
| tag --run | `fea tag <project> --run R` | starts `python -m tagging.interactive` (click faces and edges in Gmsh) as a child process. This route is taken when none of `--list`, `--list-edges`, `--tag`, `--tag-edge` is given | Not documented yet | no (with `--json` and neither `--list` nor `--list-edges`: one JSON object, status `usage_error`, exit 2, the click tool is not started: `cli.tag_json_command`) | the native Gmsh window. Refused with exit 1 when FEA_NO_GUI is set (no window opened, nothing written), when the native Gmsh application is not found, and when standard input is not a terminal | none | `cli.main`, `tagging.interactive.main` |
| tag --list | `fea tag <project> --list` | starts `python -m tagging.pick` as a child process with the project path and the further words. This route is taken when `--list`, `--list-edges`, `--tag` or `--tag-edge` is given | Not documented yet | `core.tagging_json.build_pick_body` | Not documented yet | the synopsis shows no `--json` and no `--list-edges`; `--json` is accepted together with the exact word `--list` or `--list-edges`. Other options of tagging.pick: Not documented yet | `cli.main`, `cli.tag_json_command` |
| untag | `fea untag <project> [NAME] --run R` | without a name it lists the tags of run R. With names it removes those tags from the run's manifest; an unknown name and the removal of every tag are refused | yes when a name is given (the manifest is saved, the tagging session file is removed); the listing writes nothing | no | no | several names may be given | `cli.untag` |
| setup | `fea setup <project> [run]` | starts `python -m tagging.setup_run` as a child process with the project path and the further words; without `--config` it builds a run configuration by answering questions | yes (the run configuration; a cancelled session says "Nothing was written") | no | Not documented yet | options of the tool: `--edit` (pre-fill every question with the named run's values), `--verbose`, `--config FILE.json` (the next row) | `cli.main`, `tagging.setup_run.main` |
| setup --config | `fea setup <project> <run> --config FILE.json` | the same child process as the row `setup` (cli.py does not tell the two routes apart). With `--config` the run is written from the JSON file and its path is printed after "Written:"; no question is asked. `--config` together with `--edit`, and `--config` without a run name, are refused (exit 1) | yes | no | no (help text of `--config`: no prompts, no Gmsh window) | none | `cli.main`, `tagging.setup_run.main`, `tagging.setup_config.write_run_from_config_file` |
| mesh | `fea mesh <project> <run> [--hex] [--target-nodes N] [--size S]` | starts `python -m tools.mesh_cli` as a child process with the project path, the run and the further words. It builds the mesh of a run that already has a run_config.py: tetrahedra by default, hexahedra only with `--hex`; it prints one line "Mesh: element size ... mm, ... nodes, ... iteration(s)." | yes (the mesh of the run; missing project files are created) | `core.mesh_json.build_body` | no (docstring of tools.mesh_cli: no prompts and no window) | the synopsis shows `<run>` as required and no `--json`; the code takes the run as optional (the project's only run is used; exit 1 when it has none or several) and accepts the exact word `--json` anywhere after `mesh`. `--size` together with `--target-nodes` is refused (exit 1): `tools.mesh_cli.check_values` | `cli.main`, `cli.mesh_json_command`, `tools.mesh_cli.build_parser` |
| converge | `fea converge <project> [run] --sizes 5,4,3,2.5` | starts `python -m tools.convergence` as a child process with the project path, the run and the further words. With no run named, the project's only run is used (exit 1 when it has none or several) | Not documented yet | Not documented yet | Not documented yet | options of tools.convergence: Not documented yet | `cli.main`, `tools.convergence` |
| check | `fea check <project> [run]` | starts `python -m tools.check_solver_determinism` as a child process with the project path, the run and the further words. With no run named, the project's only run that has results is used (exit 1 when it has none or several) | Not documented yet | accepted; the object that documents the body: Not documented yet. The refusals cli.py makes itself are built by `cli._json_refusal` | Not documented yet | the synopsis shows no `--json`. Options of the tool: Not documented yet | `cli.main`, `tools.check_solver_determinism` |
| summary | `fea summary <project> [run]` | prints the run's run_summary.txt and the path of the file. With no run named, the project's only run is used | no | `cli.summary_json` | no | the synopsis shows no `--json`; the exact word `--json` is accepted anywhere. Any other extra word is a usage error (exit 2) | `cli.summary_command`, `cli.show_run_summary` |
| open-report | `fea open-report <project> [run]` | opens the run's saved HTML report in the default browser without regenerating it | no | no | the default browser. When FEA_NO_GUI is set it is not opened: the path is printed, exit 1 | none: any extra word is a usage error (exit 2) | `cli.open_report_command`, `cli.open_saved_report` |
| copy-run | `fea copy-run <project> <source_run> <new_name> [--keep-mesh \| --new-mesh] [--force TAG=VALUE] [--axis TAG=x\|y\|z] [--material NAME] [--nlgeom on\|off] [--validation-force VALUE]` | copies a run under a new name with the edits given as options. Every option is checked before the run folder is created; if writing the edited configuration then fails, the new folder is removed (docstring of the source) | yes | Not documented yet | Not documented yet | Not documented yet | `cli.copy_run_command` |
| edit-run | `fea edit-run <project> <run> [--force TAG=VALUE] [--axis TAG=x\|y\|z] [--material NAME] [--nlgeom on\|off] [--validation-force VALUE] [--allow-stale-results]` | edits the values of an existing run in place. A run with results needs `--allow-stale-results`; a run with convergence children, or a "/" in the run name, is refused; a change of nothing writes nothing (docstring of the source) | yes | Not documented yet | Not documented yet | Not documented yet | `cli.edit_run_command` |
| rename-run | `fea rename-run <project> <run> <new_name>` | renames one run: moves the run folder and the file names inside it that carry the run name, and updates the study manifest (docstring of the source). The project must be named exactly: no prefix is accepted | yes | no | Not documented yet | none: exactly three words; any word that starts with `-` is a usage error (exit 2) | `cli.rename_run_command`, `core.run_rename.rename_run` |
| rename-project | `fea rename-project <project> <new_name>` | renames a whole project: the project folder, the solver files of every run and PROJECT_NAME in project_config.py (docstring of the source). The project must be named exactly | yes | no | Not documented yet | none: exactly two words; any word that starts with `-` is a usage error (exit 2) | `cli.rename_project_command`, `core.run_rename.rename_project` |
| delete-run | `fea delete-run <project> <run> [--yes]` | deletes one run folder. Without `--yes` it is a dry run. A run with convergence children and a runs folder that is a symbolic link are refused (docstring of the source) | yes with `--yes`; without it: Not documented yet | no (docstring of cli.delete_project_command) | Not documented yet | Not documented yet | `cli.delete_run_command` |
| delete-study | `fea delete-study <project> <run> [--yes]` | deletes the convergence study of one run; the study is addressed by its base run, which is not deleted. Without `--yes` it is a dry run (docstring of the source) | yes with `--yes`; without it: Not documented yet | no (docstring of cli.delete_project_command) | Not documented yet | Not documented yet | `cli.delete_study_command` |
| delete-project | `fea delete-project <project> [--yes] [--confirm-name NAME]` | deletes a whole project folder. A dry run by default; deleting needs `--yes` AND `--confirm-name` equal to the exact full project name. The project word must be the folder name exactly (docstring of the source) | yes with `--yes` and `--confirm-name`; without them: Not documented yet | no (docstring of the source) | Not documented yet | Not documented yet | `cli.delete_project_command` |
| reaction | `fea reaction <project> <run> <TAG> [--about x,y,z] [--json]` | starts `python -m tools.reaction_probe` as a child process with the project path, the run, the tag and the further words. For a solved run and a tag that carries a boundary condition it prints the resultant force and the moment about a reference point (docstring of the tool). Project, run and tag are all needed (exit 2 when the run or the tag is left out) | Not documented yet | the result dict of `tools.reaction_probe.probe` (status "ok" or "refused", with a reason code on a refusal; the reason codes stand in the docstring of the tool) | Not documented yet | none: `tools.reaction_probe.build_parser` | `cli.main`, `tools.reaction_probe.main` |
| presolve-check | `fea presolve-check <project> <run> [--json]` | starts `python -m tools.presolve_check` as a child process: the pre-solve checks of one run, every failed check with its id. The run is needed and `--json` is the only option. A project that is unknown, ambiguous or left out is reported by the tool itself with status CONFIG_LOAD_ERROR | no (docstring of the tool: it solves nothing and writes nothing, no folder, no log, no result) | `tools.presolve_check._result` | Not documented yet | none: any other word after the run is a usage error (exit 2) | `cli.main`, `tools.presolve_check.EXIT_CODES` |

### 2b. Module doors

Commands that are started as `python -m <module>` from the pipeline folder and are not words of `fea`.

| door | synopsis | what it does | writes | --json | window | source |
|---|---|---|---|---|---|---|
| python -m tagging.resolve | `python -m tagging.resolve <project_dir> --dim face\|edge --criteria JSON --json` | searches the geometry for the face or edge that matches the criteria (a JSON object). Without `--tag` it prints the match. With `--tag NAME` (and `--run NAME`) it records the single match in that run's manifest. With `--json` it only searches: `--tag` is then refused (status `usage_error`, exit 2) | yes with `--tag`; otherwise: Not documented yet | `core.tagging_json.build_resolve_body` | Not documented yet | `tagging.resolve.main`, `tagging.resolve.json_body`, `tagging.resolve.build_parser` |
| python -m mcp_server | `cd fea_pipeline && .venv/bin/python -m mcp_server` | starts the MCP server on standard input and output (stdio only). Its entry function reads no argument | Not documented yet | Not documented yet | Not documented yet | `mcp_server.__main__.main` |

## 3. Config schemas

Complete for: nothing yet. Not complete: everything.

Not documented yet.

## 4. Exit codes

Complete for: the status words, with their exit codes, of the five code tables named in the source column (run, mesh, tag --list, presolve-check, python -m tagging.resolve). Not complete: every other command, every cell that says "Not documented yet" and the exit codes of the child tools; a code that is not listed here may still occur.

Exit code 2 of `run` means `untrusted` OR `usage_error`: read `status` of the --json body when a body came,
never the number alone. A KeyboardInterrupt (Ctrl-C) that reaches the entry block at the end of cli.py
prints an empty line and ends with exit 130. Where the project word is resolved by cli.resolve_project
and no row below says otherwise, an unknown or ambiguous project ends the command through SystemExit with
a message text (Python prints the text on stderr and exits 1).

| command | exit code | status word | meaning | source |
|---|---|---|---|---|
| run | 0 | `ok` | Not documented yet (the meaning stands in the docstring of core.run_json.build_body) | `core.run_json.EXIT_CODES` |
| run | 2 | `untrusted` | Not documented yet (same docstring) | `core.run_json.EXIT_CODES` |
| run | 3 | `resource_stop` | Not documented yet (same docstring) | `core.run_json.EXIT_CODES` |
| run | 1 | `error` | Not documented yet (same docstring) | `core.run_json.EXIT_CODES` |
| run | 1 | `unknown_run` | Not documented yet (same docstring) | `core.run_json.EXIT_CODES` |
| run | 2 | `usage_error` | Not documented yet (same docstring) | `core.run_json.EXIT_CODES` |
| run | 1 | `unknown_project` | no project was given, or the project is unknown or ambiguous | `core.run_json.EXIT_CODES`, `cli.main` |
| run | 1 | `ambiguous_run` | no run was named and the project has none or several | `core.run_json.EXIT_CODES`, `cli.main` |
| mesh | 0 | `ok` | the mesh was built | `core.mesh_json.EXIT_CODES`, `tools.mesh_cli.json_body` |
| mesh | 3 | `resource_stop` | the sizing call was stopped by the resource policy | `core.mesh_json.EXIT_CODES`, `tools.mesh_cli.json_body` |
| mesh | 1 | `error` | a pipeline error from the check of the option values or from the sizing call | `core.mesh_json.EXIT_CODES`, `tools.mesh_cli.json_body` |
| mesh | 2 | `usage_error` | the argument parser did not accept the command line | `core.mesh_json.EXIT_CODES`, `tools.mesh_cli.json_body` |
| mesh | 1 | `unknown_project` | no project word, an unknown project or several matches; or the project directory does not exist | `core.mesh_json.EXIT_CODES`, `cli.mesh_json_command`, `tools.mesh_cli.json_body` |
| mesh | 1 | `unknown_run` | the named run was refused as not existing | `core.mesh_json.EXIT_CODES`, `tools.mesh_cli.json_body` |
| mesh | 1 | `ambiguous_run` | no run was named and the project has none or several | `core.mesh_json.EXIT_CODES`, `cli.mesh_json_command` |
| tag --list | 0 | `ok` | Not documented yet (the meaning stands in the docstring of core.tagging_json.build_pick_body) | `core.tagging_json.PICK_EXIT_CODES` |
| tag --list | 1 | `unknown_project` | no project word, an unknown project or several matches | `core.tagging_json.PICK_EXIT_CODES`, `cli.tag_json_command` |
| tag --list | 1 | `error` | Not documented yet (same docstring) | `core.tagging_json.PICK_EXIT_CODES` |
| tag --list | 2 | `usage_error` | one case read: `--json` without the exact word `--list` or `--list-edges`. Other cases: Not documented yet | `core.tagging_json.PICK_EXIT_CODES`, `cli.tag_json_command` |
| presolve-check | 0 | `PRESOLVE_CHECKS_PASSED` | no check failed; mesh, tags, element types and solver were NOT checked | `tools.presolve_check.EXIT_CODES`, `tools.presolve_check.PASSED_NOTE` |
| presolve-check | 1 | `PRESOLVE_CHECKS_FAILED` | one or more checks failed; one line per check with its id | `tools.presolve_check.EXIT_CODES` |
| presolve-check | 3 | `CONFIG_LOAD_ERROR` | the run or its run_config.py could not be found, loaded or executed; also a project that is unknown, ambiguous or left out | `tools.presolve_check.EXIT_CODES`, `cli.main` |
| presolve-check | 4 | `INTERNAL_ERROR` | an unexpected exception in the command or in a check; never reported as a failed check | `tools.presolve_check.EXIT_CODES`, `tools.presolve_check.check_run` |
| presolve-check | 2 | no status word | usage: the run is left out, or a word other than `--json` follows it. Printed by cli.py, no JSON body | `cli.main` |
| python -m tagging.resolve | 0 | `ok` | exactly one face or edge matches | `core.tagging_json.RESOLVE_EXIT_CODES`, `tagging.resolve.json_body` |
| python -m tagging.resolve | 1 | `ambiguous` | several match | `core.tagging_json.RESOLVE_EXIT_CODES`, `tagging.resolve.json_body` |
| python -m tagging.resolve | 1 | `no_match` | none matches | `core.tagging_json.RESOLVE_EXIT_CODES`, `tagging.resolve.json_body` |
| python -m tagging.resolve | 1 | `unknown_project` | the project directory does not exist | `core.tagging_json.RESOLVE_EXIT_CODES`, `tagging.resolve.json_body` |
| python -m tagging.resolve | 1 | `error` | the criteria is not valid JSON, is nested too deep or is not a JSON object; the geometry unit differs from the unit the body states; or the search stopped with a pipeline error | `core.tagging_json.RESOLVE_EXIT_CODES`, `tagging.resolve.json_body` |
| python -m tagging.resolve | 2 | `usage_error` | the argument parser refused the words, or `--tag` was given together with `--json` | `core.tagging_json.RESOLVE_EXIT_CODES`, `tagging.resolve.json_body` |
| python -m tagging.resolve | 0, 1 | - | without `--json`: 0 matched or tagged, 1 a pipeline error (its text on stderr). Other codes: Not documented yet | `tagging.resolve.main` |
| help | 0 | - | always | `cli.main` |
| list | 0 | - | at least one project was listed (`--json`: status `ok`) | `cli.main`, `cli.list_json` |
| list | 1 | - | the workspace holds no project (`--json`: status `no_projects`) | `cli.main`, `cli.list_json` |
| new | 0 | - | without `--step`: the project was created (the picker's outcome does not change the code). With `--step`: created and the STEP file copied | `cli.new_project`, `cli.new_project_with_step` |
| new | 1 | - | no name was given; or, without `--step`, the name cannot be used or the project exists | `cli.main`, `cli.new_project` |
| new | 2 | - | without `--step`: the file picker cannot open (FEA_NO_GUI is set or standard input is not a terminal); nothing was created | `cli.main`, `cli.step_picker_refusal` |
| new | 4 | - | `--step`: the path does not exist or is not a file | `cli.STEP_EXIT_MISSING` |
| new | 5 | - | `--step`: not a .step or .stp file | `cli.STEP_EXIT_SUFFIX` |
| new | 6 | - | `--step`: the path is a folder | `cli.STEP_EXIT_DIRECTORY` |
| new | 7 | - | `--step`: a project of that name already exists | `cli.STEP_EXIT_NAME_TAKEN` |
| new | 8 | - | `--step`: the geometry folder already holds a STEP file | `cli.STEP_EXIT_SECOND_STEP` |
| new | 9 | - | `--step` without a value, or an unknown argument | `cli.STEP_EXIT_USAGE` |
| new | 10 | - | `--step`: the project name cannot be used | `cli.STEP_EXIT_BAD_NAME` |
| new | 11 | - | `--step`: the copy itself failed (the project was already made) | `cli.STEP_EXIT_COPY_FAILED` |
| mesh | 0, 1, 3 | - | without `--json`: 0 built, 1 a refusal or an error (also no run named and none or several in the project), 3 stopped by the resource policy. Other codes: Not documented yet | `tools.mesh_cli.main`, `cli.main` |
| view | 0 | - | `--geometry`, `--tags`, `--mesh` and `--export-vtu` return 0 when their step returns (for `--tags` and `--mesh` also when FEA_NO_GUI skipped the window) | `view.main` |
| view | 1 | - | a pipeline error; `--paraview` or the results window (without `--screenshot`) while FEA_NO_GUI is set; ParaView was not launched. Other codes: Not documented yet | `view.main` |
| tag --run | 0 | - | tagging ended, or it was cancelled (nothing saved) | `tagging.interactive.main` |
| tag --run | 1 | - | a pipeline error, among them: FEA_NO_GUI is set, the native Gmsh application was not found, standard input is not a terminal. Other codes: Not documented yet | `tagging.interactive.main` |
| untag | 0 | - | the tags were listed, or the named tags were removed | `cli.untag` |
| untag | 1 | - | `--run` without a run name; the run or its manifest was refused with a pipeline error; an unknown tag name; the names would remove every tag | `cli.main`, `cli.untag` |
| setup | 0 | - | the guided setup returned, or the session was cancelled (nothing written) | `tagging.setup_run.main` |
| setup | 1 | - | a pipeline error. Other codes: Not documented yet | `tagging.setup_run.main` |
| setup | 3 | - | a resource stop | `tagging.setup_run.main` |
| setup --config | 0 | - | the run was written from the file | `tagging.setup_run.main` |
| setup --config | 1 | - | a pipeline error, among them `--config` with `--edit` and `--config` without a run name. Other codes: Not documented yet | `tagging.setup_run.main` |
| summary | 0 | - | the summary was shown (`--json`: status `ok`) | `cli.summary_command`, `cli.summary_json` |
| summary | 1 | - | no run_summary.txt; unknown run; no run named and the project has none or several. With `--json` also: unknown project, and a file that is not readable as UTF-8 | `cli.summary_command`, `cli.summary_json` |
| summary | 2 | - | an extra word (usage) | `cli.summary_command`, `cli.summary_json` |
| open-report | 0 | - | the saved report was handed to the browser | `cli.open_report_command` |
| open-report | 1 | - | no saved report; unknown run; no run named and the project has none or several; FEA_NO_GUI is set; the browser did not open | `cli.open_report_command`, `cli.open_saved_report` |
| open-report | 2 | - | an extra word (usage) | `cli.open_report_command` |
| copy-run | 0, 1, 2 | - | 0 created, 1 refused or not found, 2 usage (docstring of the source; only the usage exit was read in the body) | `cli.copy_run_command` |
| edit-run | 0, 1, 2 | - | 0 edited or no change, 1 refused, not found or write failed, 2 usage (docstring of the source; only the usage exit was read in the body) | `cli.edit_run_command` |
| rename-run | 0 | - | renamed | `cli.rename_run_command` |
| rename-run | 1 | - | refused: nothing was renamed (also when no project has exactly that name) | `cli.rename_run_command`, `core.run_rename.RenameRefused` |
| rename-run | 2 | - | not exactly three words, or a word that starts with `-` | `cli.rename_run_command` |
| rename-project | 0 | - | renamed | `cli.rename_project_command` |
| rename-project | 1 | - | refused: nothing was renamed | `cli.rename_project_command`, `core.run_rename.RenameRefused` |
| rename-project | 2 | - | not exactly two words, or a word that starts with `-` | `cli.rename_project_command` |
| delete-run | 0, 1, 2 | - | 0 deleted or a dry run of a deletable run, 1 refused, not found or delete failed, 2 usage (docstring of the source; only the usage exit was read in the body) | `cli.delete_run_command` |
| delete-study | 0, 1, 2 | - | 0 deleted or a dry run of a deletable study, 1 refused, not found or delete failed, 2 usage (docstring of the source; only the usage exit was read in the body) | `cli.delete_study_command` |
| delete-project | 0, 1, 2 | - | 0 deleted or a dry run of a deletable project, 1 refused, not found or delete failed, 2 usage (docstring of the source; only the usage exit was read in the body) | `cli.delete_project_command` |
| reaction | 0 | - | status ok | `tools.reaction_probe.main` |
| reaction | 1 | - | status refused; the reason code is in the field `reason` | `tools.reaction_probe.main`, `tools.reaction_probe.EXIT_REFUSED` |
| reaction | 2 | - | the run or the tag is left out (printed by cli.py), or a bad command line of the tool | `cli.main`, `tools.reaction_probe.main` |
| check | 1 | - | no run named and the project has no run with results, or several (`--json`: status `no_solved_run` or `ambiguous_run`); with `--json` also an unknown project (status `unknown_project`). Codes of the child tool: Not documented yet | `cli.main`, `cli._json_refusal` |
| converge | 1 | - | no run named and the project has none or several. Codes of the child tool: Not documented yet | `cli.main` |
| python -m mcp_server | Not documented yet | - | Not documented yet | `mcp_server.__main__.main` |

## 5. Refusals

Complete for: nothing yet. Not complete: everything.

Not documented yet.

## 6. Limits

Complete for: nothing yet. Not complete: everything.

Not documented yet.

## 7. Recovery

Complete for: nothing yet. Not complete: everything.

Not documented yet.

## 8. Needs a human

Complete for: nothing yet. Not complete: everything.

Not documented yet.

## 9. Feature entries

Complete for: nothing yet. Not complete: everything.

Not documented yet.
