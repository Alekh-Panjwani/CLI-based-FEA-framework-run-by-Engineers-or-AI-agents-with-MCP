"""
Per-run saved view settings.

Stores, per field, the scale/increment/undeformed-outline choice made the
last time that field was viewed interactively - so re-opening the same
field reuses the same view instead of starting from scratch, and the
multi-field report can reuse a single field's own saved view too.

File: projects/<project>/runs/<run>/view_settings.json (the run folder, not
results/ - it is not a solver output, and results/ is gitignored wholesale
while this file is meant to be inspectable/removable independently of a
re-solve).

STALENESS
---------
The file records the .frd's own sha256 and byte size at the moment a view
was saved. A run that has been re-solved produces a new .frd - the
settings on file describe a DIFFERENT result (an increment number or a
"this looked right at this scale" judgement that may no longer apply), so
every stored field entry is treated as stale together, never partially:
there is no way to know a changed result "doesn't really affect" a
previously chosen scale. Stale settings are never deleted silently - the
file is left exactly as it is until the next successful save overwrites it
(a save always rewrites the whole file against the CURRENT .frd), so a
user who wants to inspect what the old settings were still can.

READ TOLERANCE
---------------
A missing, unreadable or malformed file means "no saved settings exist",
exactly as if the run had never been viewed - never a crash. Looking at a
result must not be blockable by a corrupted settings file.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from core.logging_setup import get_logger

log = get_logger(__name__)

SETTINGS_VERSION = 1
SETTINGS_FILENAME = "view_settings.json"


def _settings_path(run_dir: Path) -> Path:
    return Path(run_dir) / SETTINGS_FILENAME


def frd_fingerprint(frd_path: Path) -> tuple[str, int]:
    """(sha256 hex digest, size in bytes) of a .frd file."""
    frd_path = Path(frd_path)
    digest = hashlib.sha256()
    with open(frd_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest(), frd_path.stat().st_size


def load_settings(run_dir: Path) -> dict[str, Any] | None:
    """
    The run's saved-view file, or None for "no saved settings" - covering a
    missing file, unreadable file, invalid JSON, or a structure missing the
    keys this module itself always writes. Never raises.
    """
    path = _settings_path(run_dir)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        log.info("Could not read %s; treating as no saved settings.", path)
        return None
    if not isinstance(data, dict) or "fields" not in data or not isinstance(data["fields"], dict):
        log.info("%s is not a recognised view-settings file; treating as no saved settings.", path)
        return None
    return data


def is_stale(settings: dict[str, Any], frd_path: Path) -> bool:
    """True if `settings` was saved against a different .frd than the one
    at `frd_path` now (different hash or size - either alone is enough)."""
    if not frd_path.is_file():
        return True
    current_hash, current_size = frd_fingerprint(frd_path)
    return (
        settings.get("frd_sha256") != current_hash
        or settings.get("frd_size") != current_size
    )


def field_settings(run_dir: Path, frd_path: Path, field_key: str) -> dict[str, Any] | None:
    """
    The saved settings for one field, or None if there are none, the file
    is malformed, or the saved settings are stale against the current .frd.
    """
    settings = load_settings(run_dir)
    if settings is None:
        return None
    if is_stale(settings, frd_path):
        return None
    return settings["fields"].get(field_key)


def field_settings_status(run_dir: Path, frd_path: Path,
                          field_key: str) -> tuple[dict[str, Any] | None, bool]:
    """
    Like field_settings(), but also distinguishes "never saved" from "saved,
    but stale against the current .frd" - needed for a report caption that
    must say "saved view out of date, default used" rather than silently
    reading the same as "no saved view at all".

    Returns:
        (settings_or_none, was_stale) - settings_or_none is the field's
        entry only when valid (not stale); was_stale is True only when a
        settings file WAS found for this field but rejected as stale.
    """
    settings = load_settings(run_dir)
    if settings is None:
        return None, False
    if is_stale(settings, frd_path):
        return None, field_key in settings.get("fields", {})
    return settings["fields"].get(field_key), False


def save_field_settings(run_dir: Path, frd_path: Path, field_key: str,
                        scale: Any, increment: Any, show_undeformed: bool) -> None:
    """
    Save one field's view settings, keeping every other field's own saved
    entry - UNLESS the file on disk is stale against the current .frd, in
    which case it is replaced outright (a stale file's other fields
    describe a result that no longer exists either).

    Written atomically: a temporary file in the same folder, then
    os.replace(), so a crash or a concurrent read never sees a half-written
    file.
    """
    run_dir = Path(run_dir)
    frd_hash, frd_size = frd_fingerprint(frd_path)

    existing = load_settings(run_dir)
    if existing is not None and not is_stale(existing, frd_path):
        fields = dict(existing.get("fields", {}))
    else:
        fields = {}

    fields[field_key] = {
        "scale": scale,
        "increment": increment,
        "show_undeformed": bool(show_undeformed),
    }

    document = {
        "version": SETTINGS_VERSION,
        "frd_sha256": frd_hash,
        "frd_size": frd_size,
        "fields": fields,
    }

    path = _settings_path(run_dir)
    # WINDOWS-UNTESTED [W-031]: atomic replace via a temporary file in the
    # same folder then os.replace() is assumed to behave the same as on
    # macOS (os.replace wraps MoveFileExW with MOVEFILE_REPLACE_EXISTING on
    # Windows, which should overwrite an existing destination atomically,
    # same as POSIX rename() does here) - not run on a real Windows
    # filesystem | RISK: LOW | VERIFY: on a real Windows machine, save a
    # view twice in a row and confirm no partial/temporary file is left
    # behind and the second save's content is the one read back
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(tmp_path, path)
    log.info("View settings saved: %s (field %s)", path, field_key)
