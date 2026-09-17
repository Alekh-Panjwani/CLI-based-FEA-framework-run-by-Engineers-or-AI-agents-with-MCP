"""
Logging configuration.

Every run writes a complete log to its own per-run log file in addition to
the console. The log is the audit trail for a result: which fingerprints
resolved to which faces, what mesh was produced, what the solver reported.

By default, the console is kept almost silent - the live solve-progress
ticker and the final banners/summary (all plain print() calls elsewhere, not
routed through logging at all) are the only things a normal run shows.
Every logged message, STAGE level included, goes only to the log file unless
verbose mode is on - stage headers, warnings notices and everything else
show on the console only in verbose mode, or (for WARNING and above) as a
short notice via log.stage() calls elsewhere that print their own plain
one-line text. This keeps the terminal down to just progress and outcome for
normal use, while keeping full detail available on disk.
"""

import logging
import sys
from pathlib import Path

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)-22s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

STAGE = 25
"""Between INFO (20) and WARNING (30). Reserved for stage headers
("--- Solving stage ---"), the overall run banner, and similar high-signal
lines - written to the log file always, and to the console only in verbose
mode. Not shown on the console by default: the console is kept to just the
live progress ticker and the final banners/summary, both plain print() calls
outside the logging system entirely."""
logging.addLevelName(STAGE, "STAGE")


def _stage(self: logging.Logger, message: str, *args, **kwargs) -> None:
    if self.isEnabledFor(STAGE):
        self._log(STAGE, message, args, **kwargs)


logging.Logger.stage = _stage


def setup_logging(log_path: Path | None = None, level: int = logging.INFO,
                  verbose: bool = False) -> logging.Logger:
    """
    Configure the root logger for a pipeline run.

    Args:
        log_path: Optional path to a log file. Parent directories are created.
            The file always receives everything at `level` or above,
            regardless of `verbose` - verbosity only affects the console.
        level: Logging level for the log FILE. Defaults to INFO.
        verbose: When False (the default), the console shows nothing through
            the logging system at all - a normal run's only console output
            is the live progress ticker and the final banners/summary,
            neither of which go through logging. When True, the console
            shows the same detail as the log file, reproducing this
            project's original, pre-split behaviour exactly, with a plain
            "LEVEL message" console format (no timestamp or logger name -
            those stay in the log file's own, more detailed format).

    Returns:
        The configured root logger.
    """
    root = logging.getLogger()
    root.setLevel(min(level, STAGE))

    # Remove handlers from any previous call so repeated invocations in the same
    # interpreter session do not duplicate output.
    for handler in list(root.handlers):
        root.removeHandler(handler)

    file_formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)
    console_formatter = logging.Formatter("%(message)s")

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(console_formatter)
    # Above STAGE by default, so nothing the logging system carries reaches
    # the console at all - a normal run's console output is just the
    # ticker and final banners, both printed directly, outside logging.
    console.setLevel(level if verbose else STAGE + 1)
    root.addHandler(console)

    # Third-party libraries log verbosely at INFO. Their output buries the
    # pipeline's own messages, which are the ones that matter for a result.
    for noisy in ("matplotlib", "PIL", "pyvista", "vtk", "trame", "ccx2paraview"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if log_path is not None:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
        file_handler.setFormatter(file_formatter)
        file_handler.setLevel(level)
        root.addHandler(file_handler)

    return root


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped logger."""
    return logging.getLogger(name)


class PipelineError(RuntimeError):
    """
    Raised whenever the pipeline cannot proceed with confidence.

    The guiding principle of this project is that a finite element analysis does
    not crash when it is misconfigured - it converges to a confidently incorrect
    number. Anything ambiguous therefore raises this exception rather than
    guessing and continuing.
    """
