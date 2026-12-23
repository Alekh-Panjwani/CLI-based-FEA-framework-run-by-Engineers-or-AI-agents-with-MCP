# Operator manual of the fea pipeline

This file is written for an AI that operates the pipeline from a terminal and cannot ask anyone.
It states only what was read in the code. A cell or a section that says "Not documented yet" is a gap
of this manual: it does NOT mean "no", "none" or "allowed". A test of the suite compares with the
code: the command words and the synopses of section 2, the status words with their exit codes for the
five code tables named in section 4, and that a code object exists for every dotted name written in
backticks in a `source` cell of any table of this file and in a `--json` or `more` cell of section 2; a
dotted name in the running text outside the tables is checked only where it follows the marker
`source:`, and no name of this file does yet. What the cells `what it does`, `writes`, `window`, `more`
and `meaning` say is not compared by it, nor is the exit code of a row that has no status word.

Projects live in the folder projects/ of the workspace folder (environment variable FEA_WORKSPACE,
default ../fea_workspace; see core/workspace.py), not in the pipeline folder. A project or run is named
bare (`beam`, `run_01`). FEA_NO_GUI, set to any non-empty value, is the switch that the code read for
this manual tests before it opens a window; which commands those are: the column `window` of section 2.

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
- Section 9, and in sections 1, 3, 4, 5, 6, 7 and 8 what the `Not complete` part of the section's first line names.
- The options of the child tools view.py, tagging.pick, tools.convergence and
  tools.check_solver_determinism, and the option grammar of copy-run and edit-run beyond the synopsis.
- The tools that the `python -m mcp_server` door offers.
- What `fea <command> --help` prints for a single command.
- Every cell that says "Not documented yet".

## 1. Task index

Complete for: the commands of the path from a STEP file to a solved run, its summary, a reaction and its report (the nine steps below). Not complete: whether steps 2, 5, 6 and 8 open a window and what steps 2 and 8 write (their cells `window` and `writes` in section 2 say "Not documented yet"); in which cases step 6 writes the HTML report and in which it does not (step 9); the report through `fea view <project> <run> --report`; viewing, convergence studies, the determinism check, and copying, editing, renaming and deleting (their rows are in section 2); every task of the interactive menu that has no command here.

The steps stand in workflow order, the first step of a new project first. Project and run are bare names.
Example of step 6: `fea run bracket_v2 run_01 --json`.

| step | task | command | read next | source |
|---|---|---|---|---|
| 1 | make a project from a STEP file, with no window | `fea new <n> --step PATH` | the exit codes of `new` in section 4 | `cli.main`, `cli.new_project_with_step` |
| 2 | list the faces and edges with their entity numbers | `fea tag <project> --list --list-edges` | with `--json` each of the two words selects its own table (`--list` the faces, `--list-edges` the edges); the numbers go into the key `tags` of the file of step 3 | `cli.USAGE`, `tagging.pick.json_body`, `tagging.setup_config._replicable_tags` |
| 3 | write the run (material, constraints, loads, tags) from a JSON file, with no question | `fea setup <project> <run> --config FILE.json` | section 3 for the keys; a refusal lists the problems found and writes nothing | `tagging.setup_config.validate_config`, `tagging.setup_config.ConfigRefused` |
| 4 | build the mesh of the run | `fea mesh <project> <run>` | exit code 3 is a resource stop: sections 6 and 7 | `tools.mesh_cli.main` |
| 5 | check the run configuration without solving | `fea presolve-check <project> <run> --json` | every failed check is given with its id; a pass says only that mesh, tags, element types and solver were NOT checked | `cli.USAGE` |
| 6 | solve and validate | `fea run <project> <run> --json` | `status` of the body, never the exit number alone; then section 7 | `core.run_json.build_body`, `run.run` |
| 7 | read the summary of the run | `fea summary <project> <run> --json` | it returns the run_summary.txt on disk, whichever command wrote it; the summary of THIS solve is the file at `summary_path` of the body of step 6 (docstring of the source) | `core.run_json.build_body` |
| 8 | force and moment of the reaction at a tag of a solved run | `fea reaction <project> <run> <TAG> --json` | the tag must hold DOFs; exit 1 = refused | `cli.USAGE` |
| 9 | the HTML report | step 6 writes it, without opening a browser; in which cases it does and in which it does not: Not documented yet. `fea view <project> <run> --report`: Not documented yet | a report that could not be written does not change the status; run_summary.txt then holds the note "HTML report NOT written" (docstring of core.run_json.build_body) | `run.run`, `run.build_parser`, `core.run_json.build_body` |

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
| view | `fea view <project> [run]` | starts view.py as a child process. With no further word it passes `--results` when a run is named and `--geometry` when none is | Not documented yet | Not documented yet | `--paraview`, and the results window without `--screenshot`: refused with exit 1 when FEA_NO_GUI is set. `--tags` and `--mesh`: a Gmsh window; when FEA_NO_GUI is set nothing is opened, one line says so, exit 0. `--geometry`: Not documented yet | further words go to view.py unchanged; options named in this manual: `--geometry`, `--tags`, `--mesh`, `--results`, `--report`, `--no-open`, `--paraview`, `--export-vtu`, `--screenshot`; the full list: Not documented yet | `cli.main`, `view.main`, `viewing.gmsh_viewer.view_geometry`, `viewing.gmsh_viewer.view_mesh` |
| tag --run | `fea tag <project> --run R` | starts `python -m tagging.interactive` (click faces and edges in Gmsh) as a child process. This route is taken when none of `--list`, `--list-edges`, `--tag`, `--tag-edge` is given | Not documented yet | no (with `--json` and neither `--list` nor `--list-edges`: one JSON object, status `usage_error`, exit 2, the click tool is not started: `cli.tag_json_command`) | the native Gmsh window. Refused with exit 1 when FEA_NO_GUI is set (no window opened, nothing written), when the native Gmsh application is not found, and when standard input is not a terminal | none | `cli.main`, `tagging.interactive.main` |
| tag --list | `fea tag <project> --list` | starts `python -m tagging.pick` as a child process with the project path and the further words. This route is taken when `--list`, `--list-edges`, `--tag` or `--tag-edge` is given | Not documented yet | `core.tagging_json.build_pick_body` | Not documented yet | the synopsis shows no `--json` and no `--list-edges`; `--json` is accepted together with the exact word `--list` or `--list-edges`. Other options of tagging.pick: Not documented yet | `cli.main`, `cli.tag_json_command` |
| untag | `fea untag <project> [NAME] --run R` | without a name it lists the tags of run R. With names it removes those tags from the run's manifest; an unknown name and the removal of every tag are refused | yes when a name is given (the manifest is saved, the tagging session file is removed); without a name: Not documented yet | no | no | several names may be given | `cli.untag` |
| setup | `fea setup <project> [run]` | starts `python -m tagging.setup_run` as a child process with the project path and the further words; without `--config` it builds a run configuration by answering questions | Not documented yet | no | without `--config`: a Gmsh window, as section 8 states it (row `fea setup`); with FEA_NO_GUI set: Not documented yet | options of the tool: `--edit` (pre-fill every question with the named run's values), `--verbose`, `--config FILE.json` (the next row) | `cli.main`, `tagging.setup_run.main` |
| setup --config | `fea setup <project> <run> --config FILE.json` | the same child process as the row `setup` (cli.py does not tell the two routes apart). With `--config` the run is written from the JSON file and its path is printed after "Written:"; no question is asked. `--config` together with `--edit`, and `--config` without a run name, are refused (exit 1) | yes | no | no (help text of `--config`: no prompts, no Gmsh window) | none | `cli.main`, `tagging.setup_run.main`, `tagging.setup_config.write_run_from_config_file` |
| mesh | `fea mesh <project> <run> [--hex] [--target-nodes N] [--size S]` | starts `python -m tools.mesh_cli` as a child process with the project path, the run and the further words. It builds the mesh of a run that already has a run_config.py: tetrahedra by default, hexahedra only with `--hex`; it prints a report line "Mesh: element size ... mm, ... nodes, ... iteration(s)." and a detail line under it (`tools.mesh_cli.print_report`) | yes (the mesh of the run; missing project files are created) | `core.mesh_json.build_body` | no (docstring of tools.mesh_cli: no prompts and no window) | the synopsis shows `<run>` as required and no `--json`; the code takes the run as optional (the project's only run is used; exit 1 when it has none or several) and accepts the exact word `--json` anywhere after `mesh`. `--size` together with `--target-nodes` is refused (exit 1): `tools.mesh_cli.check_values` | `cli.main`, `cli.mesh_json_command`, `tools.mesh_cli.build_parser` |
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

Complete for: the top-level keys of the JSON file of `setup --config`, the keys inside `constraints`, `loads`, `analysis`, `gravity` and `tags`, and the seven names run.py reads from run_config.py. Not complete: which run the tag setting `"replicate"` takes the tags from, the keys of a `validation` block other than `case` and its further rules, the rule for two constraint entries on one tag, the rules for run names and tag names, the names of the library materials, the rules run.py applies to MATERIAL, CONSTRAINTS, LOADS, SYMMETRY_PLANE and VALIDATION, project_config.py, the pipeline's own configuration, and any name of run_config.py that a module other than run.py reads.

**The JSON file of `fea setup <project> <run> --config FILE.json`.** It is one JSON object. The problems found are
listed together under "The run configuration was REFUSED"; nothing is then written. Two groups give only their first
problem: rows 1 to 6 of section 5, and the chain of three checks of a `validation` block (its pairing with gravity,
the bar case against the constraints, its match with the loads). A top-level key that is not in the table is refused
("Unknown top-level key(s)"). A run name that exists is refused ("a run is never overwritten").
Units: newtons, mm, MPa, mm/s^2 (`tagging.setup_config.validate_config`, `tagging.setup_config.ConfigRefused`).

| key | needed | value | refused when | source |
|---|---|---|---|---|
| `material` | yes | a non-empty string, the name of a library material | the material cannot be loaded; it has a plasticity curve and `analysis` does not set `"plasticity": true`; plasticity is on and the material has no plasticity curve (section 5, row 8) | `tagging.setup_config.validate_config`, `core.materials.material_loader.load_material` |
| `constraints` | yes | a non-empty list of objects with `target` (a tag name), `dof` (a list of whole numbers out of 1 = x, 2 = y, 3 = z) and, optional, `value` (a prescribed displacement in mm) | a key other than these three; a tag that is not among the run's tags; a `dof` that is empty, outside 1 to 3 or not contiguous (`[1, 3]`); a `value` that is not a finite number, or is 0 | `tagging.setup_config._check_constraints`, `solving.displacement_options.value_problem` |
| `loads` | yes; the key may be left out only when `gravity` is given | a list of objects. A force: `target`, `"type": "force"`, `vector` [fx, fy, fz] in newtons, optional `offset` [dx, dy, dz] in mm. A pressure: `target`, `"type": "pressure"`, `magnitude` in MPa (positive acts INTO the face) | `type` missing or another word; a target that is not a tagged FACE (an edge tag is refused); a `vector` or `offset` that is not three finite numbers; a zero `vector`; a `magnitude` of 0; any further key; an empty list when there is neither `gravity` nor a constraint with a `value` | `tagging.setup_config._check_loads`, `solving.gravity_options.has_any_load` |
| `analysis` | no; absent or null = linear static | an object with only these keys: `nlgeom`, `plasticity`, `strain` (each true or false, default false), `max_increments` (a whole number from 1 to 10000, default 100) | another key; a value of the wrong type; `strain` together with `plasticity`; the combinations of section 5 | `solving.analysis_options.analysis_problem`, `solving.analysis_options.AnalysisOptions` |
| `symmetry_plane` | no | one of `XY`, `YZ`, `XZ` (upper or lower case), or null | any other value | `tagging.setup_config.SYMMETRY_PLANES`, `tagging.setup_config.validate_config` |
| `gravity` | no | an object: `direction` [dx, dy, dz] (needed, never defaulted) and, optional, `g` in mm/s^2 (default 9810.0, not 9.81) | null; another key; a `direction` that is missing, not three finite numbers, all zero or too large to normalise; a `g` that is not above 0; a material that fails the density check; the combinations of section 5 | `solving.gravity_options.gravity_problem`, `core.materials.material_loader.require_density` |
| `validation` | no | an object with `case`, one of the names in `tagging.setup_config.VALIDATION_CASES`. Its other keys: Not documented yet | a `case` outside that tuple; a case whose `analysis` setting is off (section 5, row 9). Further rules: Not documented yet | `tagging.setup_config.validate_config`, `solving.analysis_options.case_analysis_problem` |
| `tags` | no; absent = `"replicate"` | `"replicate"`: the tags of the previous run (which run that is: Not documented yet). Or `{"new": {"faces": {"NAME": [numbers]}, "edges": {"NAME": [numbers]}}}` with the entity numbers that `fea tag <project> --list --list-edges` lists (section 1, step 2); `faces` and `edges` are each optional | `"replicate"` when the project has no earlier run that has a run record and a tag manifest. With `new`: no tag at all; a name given twice (names are made upper case); the name `BODY`; a list that is empty, repeats a number or holds a number below 1; tags the coordinate route refuses ("the new tags cannot be recorded") | `tagging.setup_config._check_tag_setting`, `tagging.setup_config._replicable_tags`, `meshing.physical_groups.BODY_GROUP_NAME` |

**run_config.py of a run.** run.py loads it with `core.config_loader.load_config_module` and reads seven names:
`MATERIAL`, `CONSTRAINTS`, `LOADS`, `ANALYSIS`, `GRAVITY`, `SYMMETRY_PLANE`, `VALIDATION`. An absent `CONSTRAINTS` or
`LOADS` is read as an empty list, any other absent name as None (`run._run_core`). `ANALYSIS` and `GRAVITY` are Python
dictionaries (`True`, not `true`) under the rules of the rows `analysis` and `gravity` above; one function holds the
rules of each (docstrings of `solving.analysis_options.analysis_problem`, `solving.gravity_options.gravity_problem`).
The seven values are checked before the solve and the first failed check ends the run: section 5
(`solving.presolve_checks.require_presolve`).

## 4. Exit codes

Complete for: the status words, with their exit codes, of the five code tables named in the source column (run, mesh, tag --list, presolve-check, python -m tagging.resolve). Not complete: every other command, every cell that says "Not documented yet" and the exit codes of the child tools; a code that is not listed here may still occur.

Exit code 2 of `run` means `untrusted` OR `usage_error`: read `status` of the --json body when a body came,
never the number alone. A KeyboardInterrupt (Ctrl-C) that reaches the entry block at the end of cli.py
prints an empty line and ends with exit 130. Where the project word is resolved by cli.resolve_project
and no row below says otherwise, an unknown or ambiguous project ends the command through SystemExit with
a message text (Python prints the text on stderr and exits 1). In the column `status word`, "-" means: the row has
no word from one of the five code tables; a status word that the command's --json body carries, where one was read,
stands in `meaning`.

| command | exit code | status word | meaning | source |
|---|---|---|---|---|
| run | 0 | `ok` | Not documented yet (the meaning stands in the docstring of core.run_json.build_body) | `core.run_json.EXIT_CODES` |
| run | 2 | `untrusted` | the result is not trusted: section 7, row 7 | `core.run_json.EXIT_CODES` |
| run | 3 | `resource_stop` | a stop by the resource policy, the reason in `stop_reason`: section 7, rows 1 to 4 | `core.run_json.EXIT_CODES` |
| run | 1 | `error` | three cases stand in section 7, rows 8 to 10; the full meaning: Not documented yet (same docstring) | `core.run_json.EXIT_CODES` |
| run | 1 | `unknown_run` | Not documented yet (same docstring) | `core.run_json.EXIT_CODES` |
| run | 2 | `usage_error` | one case stands in section 5, row 12; the full meaning: Not documented yet (same docstring) | `core.run_json.EXIT_CODES` |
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
| presolve-check | 2 | - | usage: the run is left out, or a word other than `--json` follows it. Printed by cli.py, no JSON body | `cli.main` |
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
| new | 1 | - | no word follows `new`; or, without `--step`, the name cannot be used or the project exists | `cli.main`, `cli.new_project` |
| new | 2 | - | without `--step`: the file picker cannot open (FEA_NO_GUI is set or standard input is not a terminal); nothing was created | `cli.main`, `cli.step_picker_refusal` |
| new | 4 | - | `--step`: the path does not exist or is not a file | `cli.STEP_EXIT_MISSING` |
| new | 5 | - | `--step`: not a .step or .stp file | `cli.STEP_EXIT_SUFFIX` |
| new | 6 | - | `--step`: the path is a folder | `cli.STEP_EXIT_DIRECTORY` |
| new | 7 | - | `--step`: a project of that name already exists | `cli.STEP_EXIT_NAME_TAKEN` |
| new | 8 | - | `--step`: the geometry folder already holds a STEP file | `cli.STEP_EXIT_SECOND_STEP` |
| new | 9 | - | with `--step`: no name was given; `--step` has no value or is given twice; another word starts with `--`; a second name | `cli.STEP_EXIT_USAGE`, `cli._new_with_step_args` |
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

Complete for: rows 1 to 9 as written, the mesh preconditions run.py checks before a solve, the option values tools.mesh_cli checks, and the file picker of `fea new`. Not complete: the other check ids of solving.presolve_checks.CHECKS (their rules were not read), among them GRAVITY_MATERIAL_DENSITY (the density check of a gravity run), the ids that pair gravity with a validation case or with loads (GRAVITY_CASE_NEEDS_GRAVITY, GRAVITY_CASE_WITH_LOADS, GRAVITY_WITH_NON_GRAVITY_CASE and the other GRAVITY_CASE ids), LD_VALIDATION_CONFIG and VALIDATION_LOAD_MISMATCH; the refusals of the mesh sizing procedure (among them `--hex` on a part that is not a rectangular prism), of tagging, of view, of copy-run, edit-run, the rename and delete commands and of every child tool; a combination that is not listed here may still be refused.

Rows 1 to 9 are refused in two places. `fea setup ... --config` puts the message into its problem list and writes
nothing; of rows 1 to 6 it lists only the first that applies (`tagging.setup_config.validate_config`,
`solving.analysis_options.refuse_unsupported`). `fea run` refuses before the solve: status `error`, exit 1, the check id
in `check_id` of the body and after "Check id:" on stderr (`run._run_core`, `run._handled`, `core.run_json.build_body`).

| no. | refused | command | key words of the message | check id or status | source |
|---|---|---|---|---|---|
| 1 | a constraint with a `value` together with nlgeom, plasticity, gravity, any load or a symmetry plane | setup --config, run | "A prescribed displacement ... is not supported together with" | DISPLACEMENT_COMBINATION | `solving.displacement_options.combination_problems`, `solving.presolve_checks.CHECKS` |
| 2 | gravity with nlgeom or plasticity on | setup --config, run | "GRAVITY is not supported together with" | GRAVITY_WITH_NLGEOM_OR_PLASTICITY | `solving.analysis_options.unsupported_problems` |
| 3 | gravity with a pressure load | setup --config, run | "GRAVITY together with a pressure load is not supported yet" | GRAVITY_WITH_PRESSURE_LOAD | `solving.analysis_options.unsupported_problems` |
| 4 | a force with a non-zero `offset` together with a pressure load | run; setup --config only when the file holds an `analysis` or a `gravity` that is not null, or a constraint with a `value` (without them it does not call the check) | "An offset (eccentric) force load together with a pressure load" | ECCENTRIC_FORCE_WITH_PRESSURE_LOAD | `solving.analysis_options.unsupported_problems` |
| 5 | nlgeom on, with a pressure load, a force with a non-zero `offset` or a symmetry plane | setup --config, run | "Large-deflection analysis does not yet support" | NLGEOM_UNSUPPORTED_FEATURES | `solving.analysis_options.unsupported_problems` |
| 6 | plasticity on and nlgeom off, with one of the same three | setup --config, run | "Plasticity analysis does not yet support" | PLASTICITY_UNSUPPORTED_FEATURES | `solving.analysis_options.unsupported_problems` |
| 7 | `strain` on together with `plasticity` on | setup --config, run | "'strain' is not supported together with plasticity" | ANALYSIS_STRAIN_WITH_PLASTICITY | `solving.analysis_options.analysis_problem` |
| 8 | a material with a plasticity curve while plasticity is off; plasticity on while the material has no curve | setup --config, run | "has a plasticity curve"; "no plasticity curve" | MATERIAL_PLASTIC_ANALYSIS_ELASTIC; ANALYSIS_PLASTIC_MATERIAL_ELASTIC | `solving.analysis_options.material_analysis_problem`, `solving.presolve_checks.CHECKS` |
| 9 | a validation case without its analysis setting: `cantilever_large_deflection` needs nlgeom, `bar_bilinear_plastic` and `cantilever_plastic_increment` need plasticity, `bar_plastic_finite_strain` needs both. A fifth case, `cantilever_plastic_large_deflection`, has its own check (LD_VALIDATION_CONFIG): Not documented yet | setup --config, run | "is only meaningful with" | VALIDATION_CASE_NEEDS_ANALYSIS | `solving.analysis_options.CASE_ANALYSIS_REQUIREMENTS`, `solving.analysis_options.case_analysis_problem` |
| 10 | a solve of a run that has no mesh, whose mesh file is missing, or whose mesh is out of date (comment in the source: geometry, tag manifest, element size or required tags changed since the build; a change of load, material or ANALYSIS does not count) | run | "No mesh has been built for"; "is missing"; "is out of date" | status `error`, exit 1 | `run._run_core`, `meshing.mesh_state.check_mesh_current` |
| 11 | a solve of a mesh that a sizing check rejected and that was not replaced, or after a mesh request that stopped | run | "MESH STOPPED"; "no setting or flag of `fea run` accepts this mesh" | status `resource_stop`, `stop_reason` `mesh_stopped`, exit 3 | `run._run_core`, `core.resource_policy.REASON_MESH_STOPPED` |
| 12 | `--accept-resource-risk` with a word other than `memory_budget` or `node_ceiling` | run | the usage text of the argument parser | status `usage_error`, exit 2 | `run.build_parser`, `core.resource_policy.OVERRIDABLE_REASONS` |
| 13 | `--size` together with `--target-nodes`; a `--size` or `--target-nodes` of 0 or below | mesh | "Give either --size or --target-nodes, not both"; "must be positive" | exit 1 | `tools.mesh_cli.check_values` |
| 14 | a mesh of a run that does not exist | mesh | "Write the run configuration first" | exit 1 | `tools.mesh_cli.run`, `meshing.mesh_sizing.MISSING_RUN_HINT` |
| 15 | `fea new <n>` without `--step` while FEA_NO_GUI is set or standard input is not a terminal | new | "A file picker is needed" | exit 2, nothing created | `cli.step_picker_refusal`, `cli.main` |
| 16 | a JSON file that breaks a rule of section 3; a run name that exists | setup --config | "The run configuration was REFUSED"; "a run is never overwritten" | nothing written | `tagging.setup_config.validate_config`, `tagging.setup_config.ConfigRefused` |

## 6. Limits

Complete for: the numbers of core.resource_policy that the rows below name, where run.py and the solve apply them, which stop `fea run` can accept, and the range of `max_increments`. Not complete: the constant SIZING_C of core.resource_policy (2.08, the calibration constant of the mesh sizing; it stands in no row), how the mesh sizing procedure applies its constants and raises its stops (meshing.mesh_sizing was not read), the limits of convergence studies, the solver thread settings, and every limit held outside core.resource_policy; a limit that is not listed here may still exist.

Every number of rows 1 to 6 is marked PROVISIONAL in the code. A stop by a limit of rows 1 to 6 ends the command that
met it with exit code 3 (`core.resource_policy.EXIT_CODE_RESOURCE_STOP`); row 7 is a refusal by a pre-solve check, not a
stop (section 7, row 8: exit 1). A run is "nonlinear" when `nlgeom` or `plasticity` is on, and "linear" otherwise
(`core.resource_policy.analysis_kind`).

| limit | number | applied | stop reason | can it be accepted | source |
|---|---|---|---|---|---|
| installed RAM, minimum | 8 GiB; the machine's value is compared with 0.9 of it | first, in every node check | `ram_minimum` | no: "no setting or flag of any command lowers it" | `core.resource_policy.solver_budget_bytes`, `core.resource_policy.MINIMUM_RAM_BYTES`, `core.resource_policy.RAM_MINIMUM_TOLERANCE` |
| node ceiling | 100,000 nodes linear; 300,000 nodes nonlinear | by `fea run` before the solve, on the node count of the built mesh; by `fea mesh` (docstring of tools.mesh_cli) | `node_ceiling` | only by `fea run ... --accept-resource-risk node_ceiling`, for that one run | `core.resource_policy.check_nodes`, `core.resource_policy.preflight_for_run`, `core.resource_policy.node_ceiling` |
| memory budget | 0.7 of the installed RAM; the estimate compared with it is 0.25 GiB plus 30 KiB per node (tet) or 50 KiB per node (hex) | as the node ceiling | `memory_budget` | only by `fea run ... --accept-resource-risk memory_budget`, for that one run | `core.resource_policy.check_nodes`, `core.resource_policy.memory_estimate_bytes`, `core.resource_policy.BUDGET_FRACTION` |
| time of one solve | 300 s linear; 1800 s nonlinear | during the solve: the solver is stopped, the run is INCOMPLETE | `time_limit` | no: "no setting or flag of `fea run` raises it" | `core.resource_policy.time_limit_seconds`, `solving.solve_runner.solve` |
| memory of the solver while it solves | the memory budget of the row `memory budget` is handed to the solve as its memory limit; the stop text gives the resident memory against it | during the solve, where the resident memory of the solver is sampled (with `ps`; on win32 the code samples nothing and enforces only the time limit: comment in solving/solve_runner.py): the solver is stopped, the run is INCOMPLETE | `memory_exceeded` | no | `run._run_core`, `solving.solve_runner.solve` |
| mesh sizing | node target 20,000 linear, 10,000 nonlinear (`--target-nodes N` replaces it); a mesh within 0.30 of the target is accepted; at most 5 sizing iterations; never finer than the thinnest dimension / 8; at least 2 elements across the thinnest dimension | by `fea mesh`; how: Not documented yet | when it is recorded for the run: `thickness`, `target_unreachable`, `memory_budget`, `node_ceiling` or `sizing_unfinished` | no option of `fea mesh` or `fea run` accepts it; `fea run` stops with `mesh_stopped` when the stop was recorded (section 7, row 5; section 5, row 11) | `core.resource_policy.target_nodes`, `core.resource_policy.ACCEPT_WINDOW`, `core.resource_policy.MAX_ITERATIONS`, `core.resource_policy.FLOOR_DIVISOR`, `core.resource_policy.MIN_ELEMENTS_ACROSS`, `meshing.mesh_run_state.STOP_REASONS_RECORDED` |
| solver increments | `max_increments` from 1 to 10000, default 100 | when the configuration is read | none: a refusal (section 3) | no | `solving.analysis_options.MAX_INCREMENTS_LIMIT`, `solving.analysis_options.DEFAULT_MAX_INCREMENTS` |

`--accept-resource-risk REASON` is an option of `fea run`; it takes `memory_budget` or `node_ceiling` and may be repeated.
`fea mesh` has no such option (`tools.mesh_cli.build_parser`); the options of the other commands were not read. It skips
that one check for that one run; when the limit is in fact exceeded the run prints and records "RESOURCE LIMIT OVERRIDDEN
BY USER"; the RAM minimum, the time limit and, where it is sampled, the memory stop still apply (`run.build_parser`, `run._run_core`,
`core.resource_policy.check_nodes`, `core.resource_policy.OVERRIDABLE_REASONS`). Who may give it: section 8.

## 7. Recovery

Complete for: the status words `resource_stop`, `untrusted` and `error` of `fea run` as far as the rows below name them, the `node_ceiling` and `memory_budget` stops of `fea mesh`, and a refused `setup --config`. Not complete: the `thickness`, `target_unreachable` and `ram_minimum` stops of `fea mesh`, a remedy for an untrusted result, the messages of a solver failure, a failure of any other command, an interrupted copy, rename or delete, and a stop of a convergence study; a failure that is not listed here has no documented remedy.

`run.run` first refuses a run that does not exist, before anything is created. After that, when it returns or raises
(a pass, an untrusted result, a stop and an error alike), it writes run_summary.txt if the run folder exists; a write
that fails is only printed on stderr. A command line that never reaches `run.run` (a refusal that cli.py makes itself,
for one) leaves none. Trust only the file that `summary_path` of the body names.

| no. | what happened | how it shows | what the code offers | source |
|---|---|---|---|---|
| 1 | `run` stopped by the node ceiling or the memory budget | status `resource_stop`, exit 3, `stop_reason` `node_ceiling` or `memory_budget`; a record of the stop (reason and numbers) is written beside run_summary.txt | the stop text names two options: "use a coarser mesh or a smaller model" (it names no command for this), or to solve anyway for this one run with `--accept-resource-risk <reason>` (section 8) | `core.resource_policy.check_nodes`, `core.resource_policy.override_command`, `run.run`, `core.run_layout.resource_stop_file` |
| 2 | `run` refused the mesh | `stop_reason` `mesh_stopped` | build the mesh again: `fea mesh <project> <run>`; the stop text repeats option (a) of the mesh command's own stop when it can read it. No option of `fea run` accepts the mesh | `run.mesh_stop_remedy`, `run._run_core` |
| 3 | the solver was stopped while solving | `stop_reason` `time_limit`: the text says the run is INCOMPLETE and its results must not be used. `stop_reason` `memory_exceeded`: the text says the run is INCOMPLETE | `time_limit`: mesh coarser (`fea mesh --size <larger>`) or solve a smaller model, then run again; no setting or flag of `fea run` raises the limit. `memory_exceeded`: a machine with more RAM, or mesh coarser (`fea mesh --size <larger>`), then run again; no setting or flag of `fea run` changes the budget fraction | `solving.solve_runner.solve` |
| 4 | the machine has too little RAM | `stop_reason` `ram_minimum` | a machine with enough memory; nothing else | `core.resource_policy.solver_budget_bytes` |
| 5 | `mesh` stopped | exit 3; with `--json` status `resource_stop` and the object `stop` | for the reasons `node_ceiling` and `memory_budget` the stop text names the next command: `fea mesh --target-nodes <lower>` when the pipeline chose the size, `fea mesh --size <larger>` when `--size` was given. For `thickness`, `target_unreachable` and `ram_minimum`: Not documented yet. What `fea run` does next is read from two fields of `stop` (docstring in core/mesh_json.py). `before_build` true with `record_written` false: this command changed neither the mesh nor the stored mesh state, and an older accepted mesh of the run stays accepted. `before_build` true with `record_written` true: `fea run` refuses an older accepted mesh of the run from then on, until a later build passes (row 2). `before_build` false: this command built a mesh and then refused it; the run's mesh file holds the refused mesh, and `fea run` refuses it (row 2) | `core.resource_policy.check_nodes`, `core.mesh_json.stop_fields`, `run._run_core` |
| 6 | a mesh build was ended from outside during its sizing checks | the record `sizing_unfinished` stays with the run and the mesh stays refused (docstring of the first source); `fea run` then ends as in row 2 | `fea mesh <project> <run>` again | `meshing.mesh_run_state.STOP_PENDING`, `run.mesh_stop_remedy` |
| 7 | the result is not trusted | status `untrusted`, exit 2, the reasons in `untrusted_reasons`: the equilibrium check failed, the declared symmetry was not respected, the peak stress exceeds the yield strength of an elastic material, or a validation or plastic-result check failed. The results are written | the code says only that the result "must not be relied on". A remedy: Not documented yet | `run._run_core`, `run.run` |
| 8 | a pre-solve check refused the run | status `error`, exit 1, `check_id` | some messages name their own remedy (for example "Remove GRAVITY, or turn ... off"); not every message does (the one of NO_CONSTRAINTS_OR_LOADS names none). `fea presolve-check <project> <run> --json` gives every failed check without solving | `solving.analysis_options.unsupported_problems`, `run._handled`, `cli.USAGE` |
| 9 | the run has no mesh, or its mesh is missing or out of date | status `error`, the key words of section 5, row 10 | the message names the menu entry "Mesh (Create/Edit)"; the usage text names `fea mesh` for the same step | `run._run_core`, `cli.USAGE` |
| 10 | run.py was killed, or stdout is not one JSON object | an `error` body with `child_exit_code` (it says nothing about the run), or no body at all; `summary_path` is null, and a run_summary.txt on disk can then be the record of an earlier run | take it as a failure whatever the exit code (docstring of the first source). A new `fea run` first removes the earlier stop record and the earlier solve-failed marker | `core.run_json.build_body`, `run.run`, `run._run_core` |
| 11 | `setup --config` was refused | "The run configuration was REFUSED (n problems); nothing was written", each listed problem numbered | nothing was written, so the same command can be given again once the listed problems are corrected in the JSON file (the text names no command) | `tagging.setup_config.ConfigRefused` |

## 8. Needs a human

Complete for: what the bare `fea` menu and the guided `fea setup` need from a person, `fea new` without `--step`, the click route of `fea tag`, and the acceptance of a resource stop. Not complete: what the bare `fea` menu and the guided `fea setup` do with FEA_NO_GUI set or without a terminal (their rows say "Not documented yet"), the windows of `fea view` and `fea open-report` beyond their rows in section 2, and every command whose `window` cell in section 2 says "Not documented yet"; a command that is not listed here may still open a window or wait for an answer.

FEA_NO_GUI counts as set when it holds any non-empty value (`viewing.native_gmsh.gui_disabled`).

| step | what it needs | with FEA_NO_GUI set, or without a terminal | way without a person | source |
|---|---|---|---|---|
| bare `fea` | a person who answers the questions of the interactive menu | Not documented yet | the commands of section 2 (the menu says it prints every command it runs) | `cli.main`, `cli.interactive` |
| `fea new <n>` without `--step` | the native file picker for the STEP file | refused before anything is created, exit 2 | `fea new <n> --step PATH`; the refusal text names a second way: copy the STEP file into the project's geometry folder (of a project that already exists: the refused command created none) | `cli.step_picker_refusal`, `cli.main` |
| `fea tag <project> --run R` (the click route) | clicks on faces and edges in a Gmsh window, from a terminal | the row `tag --run` of section 2 | give the tags as entity numbers in the key `tags` of the `setup --config` file ("so a first run needs no window"), with the numbers of `fea tag <project> --list --list-edges` (section 1, step 2) | `cli.USAGE`, `tagging.setup_config._check_tag_setting` |
| `fea setup <project> [run]` without `--config` | answers to its questions; by the module docstring of the source it also opens a Gmsh window | Not documented yet | `fea setup <project> <run> --config FILE.json` (section 3) | `tagging.setup_config.write_run_from_config_file`, `cli.USAGE` |
| `fea run ... --accept-resource-risk REASON` | the user's decision: every stop text ends "The choice is the user's.", and the code calls the printed override "the command a USER types" | the flag opens nothing | without the user's word, the other option of the same stop text: a coarser mesh or a smaller model (section 7, row 1) | `core.resource_policy.stop_message`, `core.resource_policy.override_command` |
| `fea view`, `fea open-report` | a window or the browser: the column `window` of section 2 | the same column | the HTML report is written by `fea run` without a browser (section 1, step 9) | `run.run` |

## 9. Feature entries

Complete for: nothing yet. Not complete: everything.

Not documented yet.
