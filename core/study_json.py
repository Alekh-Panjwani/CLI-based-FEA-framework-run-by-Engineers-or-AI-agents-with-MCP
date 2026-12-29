"""The ONE JSON body of `fea converge <project> [run] --sizes a,b[,c] [--force]
[--watch KIND:TAG,...] --json` (GM.20.2.b; the key `watched`: G6.5.2.a) and of its add form, --watch
without --sizes (the key `added_from_stored`: G6.5.2.d).

tools/convergence.py (the process that runs the study) and cli.py (the refusals it makes before a
child exists, and the safety net around the child) all build their body with build_body() below.
The schema (every key, the ten status words and their exit codes) is the docstring of
build_body(): it stands there and nowhere else. Nothing in this module prints, reads a file or
imports another pipeline module.
"""

import json

COMMAND = "converge"

OK = "ok"
SIZE_FAILED = "size_failed"
RESOURCE_STOP = "resource_stop"
REFUSED = "refused"
LOCKED = "locked"
ERROR = "error"
USAGE_ERROR = "usage_error"
UNKNOWN_PROJECT = "unknown_project"
UNKNOWN_RUN = "unknown_run"
AMBIGUOUS_RUN = "ambiguous_run"

EXIT_CODES = {OK: 0, SIZE_FAILED: 2, RESOURCE_STOP: 3, REFUSED: 1, ERROR: 1, USAGE_ERROR: 2,
              UNKNOWN_PROJECT: 1, UNKNOWN_RUN: 1, AMBIGUOUS_RUN: 1, LOCKED: 1}
"""The exit code that belongs to each status word (the exit codes of tools/convergence.py and of
cli.py's refusals, as they were before --json existed). build_body() refuses a pair that is not in
this table; the status is never looked up FROM a code."""

STATUS_WORDS = tuple(EXIT_CODES)

CONVERGED = "converged"
NOT_SETTLED = "not_settled"
NOT_ESTABLISHED = "not_established"
VERDICT_WORDS = (CONVERGED, NOT_SETTLED, NOT_ESTABLISHED)
"""The three verdict words of a study (displacement_verdict, stress_verdict). The human report of
tools/convergence.py takes its headline from the same word (ONE decision). A verdict of the study
can also be null, no verdict; then the body can carry a word of VERDICT_REASONS beside it
(G6.5.2.b2)."""

NOT_JUDGED = "not_judged"
WATCH_VERDICT_WORDS = VERDICT_WORDS + (NOT_JUDGED,)
"""The verdict words of a WATCHED quantity (`fea converge ... --watch KIND:TAG`, G6.5.2.a): the three
words above, and not_judged, which always comes with one of WATCH_REASONS. The two verdicts of the
study (displacement_verdict, stress_verdict) keep VERDICT_WORDS."""

TOUCHES_CONDITION = "touches_condition"
NO_VALUE = "no_value"
NEAR_ZERO = "near_zero"
WATCH_REASONS = (TOUCHES_CONDITION, NO_VALUE, NEAR_ZERO)
"""Why a watched quantity is not_judged, in the order they are checked (tools.convergence
.watch_assessment): touches_condition (a stress only: its tag shares a node with a guarded support
or load, also a clamp that two tags hold on one face, G6.5.2.b1), no_value (a value is missing or
the guard cannot be decided; for a watched reaction also a size run the reaction probe refuses or
a reaction that is not a finite number, G6.5.2.b), near_zero (the old value
is zero to a millionth of the largest value of its field)."""

ZERO_VALUE = "zero_value"
VERDICT_REASONS = (ZERO_VALUE,)
"""Why a verdict of the STUDY (displacement_verdict, stress_verdict) is null although the study has
the pair of records to judge it on (G6.5.2.b2): zero_value, the older value of the last refinement
is exactly 0, so no relative change can be taken (tools.convergence.study_verdict, the one place
the rule stands). In the body it is the key displacement_verdict_reason / stress_verdict_reason,
beside a null verdict of the same quantity and only there. The study's verdicts keep
VERDICT_WORDS: no fourth word."""

STUDY_STATUSES = (OK, SIZE_FAILED, RESOURCE_STOP)
"""The statuses of a study that was started: only these carry the study keys."""

AUTO_STOPS = ("settled", "max_steps", "node_ceiling", "memory_budget", "resource_stop",
              "size_failed")
"""The stop words of `fea converge --auto` (G6.5.2.f), the key `auto.stop` of the body and of the
study manifest. settled, max_steps, node_ceiling and memory_budget are planned stops (status ok,
exit 0); resource_stop (a stop raised inside a step) and size_failed (a step's solve failed) go
with today's statuses resource_stop and size_failed."""

_UNSET = object()


def build_body(status: str, exit_code: int, message: str, *, project: str | None = None,
               run: str | None = None, sizes=_UNSET, failed=_UNSET, manifest_path=_UNSET,
               manifest=_UNSET, displacement_verdict=_UNSET, stress_verdict=_UNSET,
               displacement_verdict_reason=_UNSET, stress_verdict_reason=_UNSET,
               watched=_UNSET, hex_plan=_UNSET, displacement_limit=_UNSET,
               stress_limit=_UNSET, added_from_stored=_UNSET, auto=_UNSET, auto_note=_UNSET,
               child_exit_code: int | None = None) -> dict:
    """The body of `fea converge <project> [run] --sizes a,b[,c] [--force] [--watch KIND:TAG,...]
    [--allow disp=PCT,stress=PCT] --json`, and of its add form `fea converge <project> [run]
    --watch KIND:TAG,... [--allow disp=PCT,stress=PCT] --json` (no --sizes, G6.5.2.d), and of the
    form that refines until settled `fea converge <project> [run] --auto [--ratio R] [--max-steps N]
    [--watch ...] [--allow ...] --json` (G6.5.2.f), for one outcome. This docstring is the schema.

    The command (also `python -m tools.convergence <project_dir> <run> --sizes ... --json`) writes
    ONE JSON object and one newline to stdout and nothing else. Every other byte (progress, the
    report, the PIPELINE ERROR or RESOURCE STOP block, anything a mesh build, a solve or a child
    process writes to standard output) goes to stderr, content unchanged. The word --json may
    stand anywhere after `converge`; only the exact word selects it. The command is NOT read-only:
    it builds size runs, solves them and writes the study into the run folder. The add form
    (--watch without --sizes) builds and solves nothing: it reads the stored results and solver
    input of every recorded size run and writes the study manifest (and its plots) again.

    Keys on EVERY body
        command      "converge"
        status       one of the ten words below. It is set where the outcome is decided and is
                     never worked out from the exit number.
        exit_code    the process exit code; fixed per status (EXIT_CODES), so exit 1 and exit 2
                     alone are ambiguous: read status
        message      narrative text; "" when status is ok
        project      the project folder name; null when no project was established
        run          the base run name; null when no existing run was established

    Status words (exit code)
        ok               (0)  every asked size was solved and RECORDED in the study; for an add
                              call (--watch without --sizes, added_from_stored true) no size was
                              asked or solved, and ok says the watched quantities were added from
                              the stored results. It does NOT say that the study has converged:
                              displacement_verdict and stress_verdict say that.
        size_failed      (2)  at least one asked size was not recorded (its solve ended non-zero),
                              none of them by a resource stop; the other sizes are recorded
        resource_stop    (3)  the resource policy refused or stopped at least one size (two shapes,
                              below)
        refused          (1)  the pipeline refused the study BEFORE anything was built or written
                              (no size run, no manifest change); message is the reason line, the
                              same text the command without --json prints in its PIPELINE ERROR
                              block. A watched reaction that the reaction probe's rules refuse on
                              the base run's run_config.py (G6.5.2.b) has no key of its own: its
                              reason word (gravity_run, nonlinear_run, loaded_tag, no_held_dof)
                              stands in message ("..., reason <word>: <the probe's text>")
                              The add form (G6.5.2.d) is refused, with no key of its own, with
                              its reason word at the start of message: "refused (no_study): ..."
                              (the run holds no study manifest with a recorded size) or "refused
                              (stored_size_unusable, cause <word>): the <size> mm size run ..."
                              (cause no_folder, locked, solve_failed, no_results, no_input,
                              remade or config_changed; tools.convergence.ADD_CAUSES); --force
                              without --sizes is refused too
        locked           (1)  the BASE run is in use: another live process writes into it and
                              holds its lock (a solve, a mesh build, a report, a background job,
                              another study), or the lock could not be checked. Nothing was read
                              or written; message is the lock's own line (GM.20.2.b2)
        error            (1)  any other fault, also one after a first size run was built; nothing
                              is said about what is on disk. A body from the safety net in cli.py
                              carries child_exit_code.
        usage_error      (2)  the command line was not accepted by the option parser (the usage
                              text is on stderr; also neither --sizes nor --watch); nothing was
                              started
        unknown_project  (1)  no project word, no such project, or several match
        unknown_run      (1)  the project has no such run
        ambiguous_run    (1)  no run was named and the project has none or several

    Study keys (present with ok, size_failed and resource_stop, and only with them)
        sizes                 the element sizes as asked, mm (a list of numbers, in the order
                              typed); in the add form (G6.5.2.d) the recorded sizes of the study,
                              in the manifest's order; with --auto (G6.5.2.f) the sizes of the
                              steps ATTEMPTED, in step order (a failed step included; never the
                              step a planned stop refused)
        failed                the sizes of THIS call that were not recorded: a list of objects
                              {element_size, run_name, exit_code[, reason]} as the study itself
                              keeps them; [] when every asked size was recorded. After a stop by
                              the time limit or the memory guard the sizes that were NOT STARTED
                              stand in neither list: not in `failed` and not in the manifest
                              (a size that an EARLIER call recorded keeps its point there)
        manifest_path         the study manifest (convergence_study.json) relative to the project
                              folder, forward slashes; null when this call wrote none
        manifest              the parsed content of that file as this call wrote it, whole and
                              unchanged (records, sizes, plots, extrapolations): the study ON
                              RECORD after this call. It can hold sizes of an EARLIER call beside
                              the sizes asked now. null when this call wrote none. There is no
                              second list of records in the body. It holds the key
                              replaced_not_completed (a list of element sizes, mm) ONLY when a
                              size that was on record was begun again by a study and not
                              recorded: that size is in neither `records` nor `sizes` (GM.20.2.b4;
                              read through tools.convergence.read_study_record). With size_failed
                              or resource_stop it can then hold no record at all.
                              DISCRETISATION BAND (G6.5.2.e): displacement_extrapolation and
                              stress_extrapolation are null or {extrapolated_value,
                              apparent_order, finest_size, finest_value, percent_from_estimate,
                              e_a21, gci_fine}: e_a21 = |(f1 - f2) / f1| and gci_fine = 1.25 e_a21
                              / (r21^p - 1) (Celik et al. 2008), fractions of the finest value f1,
                              both null when f1 is 0 (finest_zero) or not finite (not_finite);
                              beside them displacement_extrapolation_reason and
                              stress_extrapolation_reason: null exactly when gci_fine is a number,
                              else one word of tools.convergence.EXTRAPOLATION_REASONS (also null,
                              with the extrapolation, where read_study_record withholds it). A
                              plastic study's peeq_extrapolation holds e_a21 and gci_fine too; its
                              null reason keeps its own words.
                              HEX (G6.5.2.j): each record of a hex study holds cell_size, mm,
                              (V / N)^(1/3) (Celik et al. 2008 eq. (1); V the volume of the hex
                              block, N the product of the record's divisions), the h of its
                              extrapolation; finest_size of a hex estimate is the finest record's
                              cell_size. A hex study gives a value and a band by the same
                              arithmetic when, of the finest three by cell_size, each of the two
                              refinements raised all three counts; else the word
                              hex_not_all_directions (hex_study when a record holds no
                              cell_size: a study recorded before G6.5.2.j)
        displacement_verdict  "converged" | "not_settled" | "not_established" | null: null is no
                              verdict (the report gives none of the three headlines). null with
                              the key displacement_verdict_reason beside it: the study has the
                              two records, but the older value of the last refinement is exactly
                              0, so no relative change can be taken (G6.5.2.b2; the report says
                              "DISPLACEMENT: NO VERDICT"). null without that key: fewer than two
                              records, or the second shape of resource_stop
        displacement_verdict_reason
                              ONLY beside a null displacement_verdict that the zero rule gave
                              (G6.5.2.b2): "zero_value" (VERDICT_REASONS); absent from every
                              other body
        stress_verdict        the same four values, for the peak stress (its pair is the finest
                              record and the last record before it that has a peak stress); null
                              without stress_verdict_reason: fewer than two records with a peak
                              stress, none on the finest record, or the second shape of
                              resource_stop. A plastic study has a THIRD verdict (the plastic
                              strain away from boundaries); the body does not carry it: it stands
                              in the report text only
        stress_verdict_reason the same as displacement_verdict_reason, for stress_verdict
        watched               ONLY when the command was given --watch: the watched quantities in
                              the order typed (an add call: the stored quantities in their stored
                              order, then the typed ones), a list of objects {quantity, kind, tag, unit, limit,
                              rows, verdict, reason, condition, problem, extrapolation,
                              extrapolation_reason}, the same list the study
                              manifest holds under `watched` (tools.convergence.watch_assessment).
                              quantity "<kind>:<TAG>" with the tag as the base run's tag list
                              spells it; kind disp | ux | uy | uz | mises | reaction; unit "mm",
                              "MPa" or "N" (reaction); limit the fraction the last change is held
                              against: the quantity's own KIND:TAG@PCT as PCT/100 (G6.5.2.c),
                              else the default, 0.02 for the displacement kinds and reaction,
                              0.05 for mises (PROVISIONAL; --allow never sets it); rows one
                              object per size of the study, coarsest first,
                              {element_size, nodes, value, change}: value null when it cannot be
                              read (the record's `watched_problems` says why), change
                              |v - v_before| / |v_before| as a fraction, null for the first size,
                              beside a null value, and when v_before is zero to a millionth of the
                              largest value of its field at that size (for reaction the largest
                              nodal force magnitude). REACTION (G6.5.2.b): value is the magnitude
                              of the resultant reaction force of the tag (N), by the arithmetic of
                              `fea reaction` (tools.reaction_probe.probe on that size run); each
                              row of a reaction, and only of a reaction, also holds components
                              [Fx, Fy, Fz] (N), the sum of the printed nodal force at the
                              directions the tag's own constraint entries hold, with its sign
                              (the force the support exerts on the body), null beside a null
                              value; a record solved by a call that watched a reaction holds
                              `watched_components` {quantity: [Fx, Fy, Fz] or null} for the
                              watched reactions; a value is null when the probe refuses that size
                              run (the problem names its reason word) or the reaction is not a
                              finite number; verdict
                              "converged" | "not_settled" | "not_established" | "not_judged" |
                              null (fewer than two sizes); reason null, or with not_judged one of
                              "touches_condition" | "no_value" | "near_zero"; condition null, or
                              with touches_condition {tag, what, with, rule}: tag the guarded
                              support or load whose node set shares a node with the watched tag
                              (the first in the order of run_config.py), what what it is in plain
                              words; with (G6.5.2.b1) the sorted names of the OTHER supports that
                              hold a clamp together with it (the same clamped face, or by the
                              node rule a clamp node of it), [] when none; rule "face" (decided
                              by the face ids of that size run's mesh record), "node" (decided by
                              the nodes, when the record holds no usable face ids; what then
                              says the faces could not be told apart) or null (a load, a support
                              on an edge or a tag of unknown dimension, a support whose
                              directions cannot be read, an entry that names no tag: guarded for
                              what it is); problem null, or with
                              no_value one line that names the size and the cause; extrapolation
                              (G6.5.2.e) null, or the object of displacement_extrapolation (e_a21
                              and gci_fine inside) from the finest three sizes; extrapolation_reason
                              null exactly when gci_fine is a number, else the verdict's own
                              reason with not_judged, no_value when one of the finest three
                              values is null, on a hex study hex_study, fewer_than_three or
                              hex_not_all_directions, or a word of the arithmetic
                              (tools.convergence.EXTRAPOLATION_REASONS; the finest three by
                              cell_size on hex). The watched verdicts do not change status or
                              exit_code
        hex_plan              only for a hex base run: the plan of the size runs, a list of
                              {size, divisions [along, across a, across b], nodes}; with --auto
                              the attempted steps only (size = the nominal size base_size / R^k)
        displacement_limit    ONLY when the command was given --allow (G6.5.2.c): the fraction
        stress_limit          the last change of displacement_verdict, and of stress_verdict, is
                              held against: the --allow value as PCT/100, or the default (0.02,
                              0.05; PROVISIONAL) for a key --allow did not give. The study
                              manifest holds the same two keys. Without --allow neither key is
                              in the body or the manifest, and the defaults apply. A change above
                              the limit is not_settled whatever the mesh type; a hex study whose
                              last refinement did not raise all three counts never reads
                              converged, at any limit.
                              In the add form both keys stand exactly when the study manifest
                              holds them after the call: carried from the stored study when
                              --allow is not given, the --allow values when it is; the two
                              verdicts are held against them.
        added_from_stored     ONLY in the add form (G6.5.2.d), always true: the watched
                              quantities were added from the stored results of the recorded
                              sizes; nothing was meshed or solved and there is no hex_plan.
                              `watched` is then the whole list after the call: the stored
                              quantities in their stored order, then the typed ones (a quantity
                              typed again keeps its place and takes the limit as typed now).
        auto                  ONLY with --auto (G6.5.2.f), and in an add call on a study made by
                              --auto (the stored object, unchanged): {ratio, max_steps, steps,
                              stop, predicted_nodes, judged, held_by, excluded, limits,
                              stop_detail}, the same object the study manifest holds under `auto`.
                              ratio the refinement ratio R (a number; the typed text is read as an
                              exact fraction); max_steps N; steps the number of steps recorded;
                              stop one of AUTO_STOPS: settled (at step k >= 2 the displacement and
                              every judged watched quantity changed within their limits),
                              max_steps (N steps were recorded and the last did not settle),
                              node_ceiling (the next step's predicted node count is above the
                              study's 250,000 or the run guard's node ceiling; nothing of that
                              step was built), memory_budget (the next step is above the run
                              guard's memory budget; nothing of it was built): these four with
                              status ok; resource_stop (a resource stop inside a step: status
                              resource_stop) and size_failed (a step's solve failed: status
                              size_failed); predicted_nodes one predicted count per attempted
                              step, then the refused next step at node_ceiling or memory_budget
                              (tet: the measured count of the step before x R^3, unrounded; hex:
                              the exact count of the step's divisions); judged the names of the
                              stop-rule quantities ("displacement" and each watched quantity that
                              is not left out); held_by the stop-rule quantities that did not
                              settle at the stop (verdict not converged; a watched no_value holds
                              too), [] exactly beside settled; excluded the watched quantities
                              left out of the stop rule, [{quantity, reason}] (reason
                              touches_condition or near_zero); limits {"displacement": fraction,
                              <watched quantity>: fraction, ...}; stop_detail null, or with
                              node_ceiling and memory_budget {which, limit, predicted} (which
                              "study" for the 250,000 of the study, "guard" for the run guard's
                              node ceiling, "budget" for its memory budget, limit in nodes or
                              bytes). The peak stress is NOT part of the stop rule: it keeps its
                              own verdict
        auto_note             ONLY in an add call on a study made by --auto (the stop is that of
                              the --auto run; the verdicts are judged now), and in a --sizes call
                              on such a study (its `auto` record is dropped): the one line the
                              report prints

    The two shapes of resource_stop
        (i)  a size was refused or stopped and the study still returned its outcome: every study
             key as above; failed holds that size with exit_code 3. failed is never [] here.
        (ii) a resource stop left the study with NO outcome: sizes as asked; failed,
             manifest_path, manifest and both verdicts are null (null = not known, NOT "none");
             watched is null when --watch was given (absent otherwise); message is the stop's own
             text; no hex_plan key; displacement_limit and stress_limit, when --allow was given,
             hold the limits as in shape (i) (they come from the command line, not the study).

    Extra key
        child_exit_code   with error, only in a body written by the safety net in cli.py: the
                          study process did not deliver one body that matches its exit code; this
                          is its raw return code (negative = ended by that signal, POSIX only).
                          Such a body says nothing about the study.

    The text form (dumps) is strict JSON, ASCII only.

    Raises ValueError for anything outside the schema: an unknown status word, an exit code that
    does not belong to the status, a message with ok or none without it, a study key with a status
    that has none or a missing one, an unknown verdict word, a verdict reason that is not one of
    VERDICT_REASONS, stands beside a verdict that is not null or in the second shape of
    resource_stop, failed empty with resource_stop."""
    if not isinstance(status, str) or status not in EXIT_CODES:
        raise ValueError(f"unknown status word {status!r}")
    if type(exit_code) is not int or exit_code != EXIT_CODES[status]:
        raise ValueError(f"exit code {exit_code!r} does not belong to status {status!r} "
                         f"(expected {EXIT_CODES[status]})")
    if not isinstance(message, str) or (status == OK) != (message == ""):
        raise ValueError(f"status {status!r} with message {message!r}: the message is empty for ok "
                         f"and only for ok")
    if status != ERROR and child_exit_code is not None:
        raise ValueError(f"child_exit_code belongs to status error only (status {status!r})")
    if child_exit_code is not None and type(child_exit_code) is not int:
        raise ValueError(f"child_exit_code must be a whole number, not {child_exit_code!r}")

    study_keys = {"sizes": sizes, "failed": failed, "manifest_path": manifest_path,
                  "manifest": manifest, "displacement_verdict": displacement_verdict,
                  "stress_verdict": stress_verdict}
    body = {"command": COMMAND, "status": status, "exit_code": exit_code, "message": message,
            "project": project, "run": run}
    if status not in STUDY_STATUSES:
        given = [key for key, value in study_keys.items() if value is not _UNSET]
        given += [key for key, value in (("displacement_verdict_reason",
                                          displacement_verdict_reason),
                                         ("stress_verdict_reason", stress_verdict_reason),
                                         ("watched", watched), ("hex_plan", hex_plan),
                                         ("displacement_limit", displacement_limit),
                                         ("stress_limit", stress_limit),
                                         ("added_from_stored", added_from_stored),
                                         ("auto", auto), ("auto_note", auto_note))
                  if value is not _UNSET]
        if given:
            raise ValueError(f"study keys {given} do not belong to status {status!r}")
    else:
        missing = [key for key, value in study_keys.items() if value is _UNSET]
        if missing:
            raise ValueError(f"status {status!r} needs the study keys {missing}")
        if not isinstance(sizes, (list, tuple)) or not sizes:
            raise ValueError(f"sizes must be the list of sizes as asked, not {sizes!r}")
        for key in ("displacement_verdict", "stress_verdict"):
            if study_keys[key] is not None and study_keys[key] not in VERDICT_WORDS:
                raise ValueError(f"{key} {study_keys[key]!r} is not one of {VERDICT_WORDS} or null")
        # G6.5.2.b2: a reason only beside a null verdict of the same quantity, never in the second
        # shape of resource_stop (its null is "not known"), and only a word of VERDICT_REASONS.
        for key, reason in (("displacement_verdict", displacement_verdict_reason),
                            ("stress_verdict", stress_verdict_reason)):
            if reason is _UNSET:
                continue
            if not isinstance(reason, str) or reason not in VERDICT_REASONS:
                raise ValueError(f"{key}_reason {reason!r} is not one of {VERDICT_REASONS}")
            if study_keys[key] is not None:
                raise ValueError(f"{key}_reason {reason!r} with {key} {study_keys[key]!r}: a "
                                 f"reason belongs to a null verdict and only to it")
            if failed is None:
                raise ValueError(f"{key}_reason {reason!r} in the second shape of resource_stop, "
                                 f"where the verdicts are not known")
        if failed is not None and not isinstance(failed, (list, tuple)):
            raise ValueError(f"failed must be a list or null, not {failed!r}")
        if failed is None and status != RESOURCE_STOP:
            raise ValueError("failed is null only in the second shape of resource_stop")
        if status == OK and failed:
            raise ValueError("status ok with a failed size")
        if status != OK and failed is not None and not failed:
            raise ValueError(f"status {status!r} with an empty failed list")
        if (manifest is None) != (manifest_path is None):
            raise ValueError("manifest and manifest_path are null together or not at all")
        if status == OK and manifest is None:
            raise ValueError("status ok without the manifest this call wrote")
        if watched is not _UNSET:
            _check_watched(watched, failed)
        if (displacement_limit is _UNSET) != (stress_limit is _UNSET):
            raise ValueError("displacement_limit and stress_limit are given together or not at all")
        for key, value in (("displacement_limit", displacement_limit),
                           ("stress_limit", stress_limit)):
            if value is not _UNSET and (isinstance(value, bool)
                                        or not isinstance(value, (int, float))
                                        or not 0 < value < 1):
                raise ValueError(f"{key} {value!r} is not a fraction above 0 and below 1")
        if added_from_stored is not _UNSET and added_from_stored is not True:
            raise ValueError(f"added_from_stored is true or absent, not {added_from_stored!r}")
        if added_from_stored is not _UNSET and hex_plan is not _UNSET:
            raise ValueError("an add call (added_from_stored) has no hex_plan")
        if auto is not _UNSET and (not isinstance(auto, dict) or auto.get("stop") not in AUTO_STOPS):
            raise ValueError(f"auto must be an object whose stop is one of {AUTO_STOPS}, not {auto!r}")
        if auto_note is not _UNSET and (not isinstance(auto_note, str) or not auto_note):
            raise ValueError(f"auto_note must be one line of text, not {auto_note!r}")
        body["sizes"] = [float(size) for size in sizes]
        body["failed"] = None if failed is None else [dict(entry) for entry in failed]
        body["manifest_path"] = manifest_path
        body["manifest"] = manifest
        body["displacement_verdict"] = displacement_verdict
        if displacement_verdict_reason is not _UNSET:
            body["displacement_verdict_reason"] = displacement_verdict_reason
        body["stress_verdict"] = stress_verdict
        if stress_verdict_reason is not _UNSET:
            body["stress_verdict_reason"] = stress_verdict_reason
        if watched is not _UNSET:
            body["watched"] = None if watched is None else [dict(entry) for entry in watched]
        if hex_plan is not _UNSET:
            body["hex_plan"] = hex_plan
        if displacement_limit is not _UNSET:
            body["displacement_limit"] = float(displacement_limit)
            body["stress_limit"] = float(stress_limit)
        if added_from_stored is not _UNSET:
            body["added_from_stored"] = True
        if auto is not _UNSET:
            body["auto"] = auto
        if auto_note is not _UNSET:
            body["auto_note"] = auto_note
    if child_exit_code is not None:
        body["child_exit_code"] = child_exit_code
    return body


def _check_watched(watched, failed) -> None:
    """ValueError unless `watched` is a list of watched entries with known words, or null in the
    second shape of resource_stop (failed null)."""
    if watched is None:
        if failed is not None:
            raise ValueError("watched is null only in the second shape of resource_stop")
        return
    if not isinstance(watched, (list, tuple)):
        raise ValueError(f"watched must be a list or null, not {watched!r}")
    for entry in watched:
        if not isinstance(entry, dict):
            raise ValueError(f"a watched entry must be an object, not {entry!r}")
        verdict, reason = entry.get("verdict"), entry.get("reason")
        if verdict is not None and verdict not in WATCH_VERDICT_WORDS:
            raise ValueError(f"watched verdict {verdict!r} is not one of {WATCH_VERDICT_WORDS} or null")
        if (verdict == NOT_JUDGED) != (reason is not None):
            raise ValueError(f"watched reason {reason!r} with verdict {verdict!r}: a reason belongs "
                             f"to not_judged and only to it")
        if reason is not None and reason not in WATCH_REASONS:
            raise ValueError(f"watched reason {reason!r} is not one of {WATCH_REASONS}")


def dumps(body: dict) -> str:
    """The text written to stdout: the object and ONE newline. Strict JSON (a NaN is refused, not
    written) and ASCII only."""
    return json.dumps(body, indent=2, allow_nan=False) + "\n"


def read_child_body(data: bytes, returncode: int) -> dict | None:
    """The body a `tools.convergence ... --json` child wrote, or None when its stdout cannot be
    passed on.

    Passed on only when the bytes are exactly ONE JSON object with command "converge", a known
    status word, and an exit_code that is a whole number, equals the child's return code and
    belongs to that status. Everything else is None: the safety net in cli.py then writes its own
    error body."""
    try:
        body = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(body, dict) or body.get("command") != COMMAND:
        return None
    status, code = body.get("status"), body.get("exit_code")
    if not isinstance(status, str) or status not in EXIT_CODES:
        return None
    if type(code) is not int or code != returncode or code != EXIT_CODES[status]:
        return None
    return body
