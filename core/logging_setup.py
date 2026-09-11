"""
Logging configuration.

Every run writes a complete log to `runs/<run_name>/run_log.txt` in addition to
the console. The log is the audit trail for a result: which fingerprints
resolved to which faces, what mesh was produced, what the solver reported.
"""

import logging
import sys
from pathlib import Path

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)-22s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(log_path: Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """
    Configure the root logger for a pipeline run.

    Args:
        log_path: Optional path to a log file. Parent directories are created.
        level: Logging level. Defaults to INFO.

    Returns:
        The configured root logger.
    """
    root = logging.getLogger()
    root.setLevel(level)

    # Remove handlers from any previous call so repeated invocations in the same
    # interpreter session do not duplicate output.
    for handler in list(root.handlers):
        root.removeHandler(handler)

    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    root.addHandler(console)

    # Third-party libraries log verbosely at INFO. Their output buries the
    # pipeline's own messages, which are the ones that matter for a result.
    for noisy in ("matplotlib", "PIL", "pyvista", "vtk", "trame", "ccx2paraview"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if log_path is not None:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
        file_handler.setFormatter(formatter)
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
