"""The one place a run_config.py is imported.

Importing a .py file normally writes a __pycache__ folder next to it, which would put a stray
folder in the run folder (and serve a stale bytecode copy of a file edited within the same second).
The loader suppresses bytecode writing ONLY around the import and restores the previous setting in a
finally, so nothing is ever left changed globally.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

from core.logging_setup import PipelineError


def load_config_module(path: Path, name: str) -> ModuleType:
    """Import a standalone .py configuration file by path, writing no bytecode."""
    path = Path(path)
    if not path.is_file():
        raise PipelineError(f"Configuration file not found: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise PipelineError(f"Could not load configuration file: {path}")
    module = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module
