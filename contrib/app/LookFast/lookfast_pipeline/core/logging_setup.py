"""
Logging for pipeline runs.

One logger, ``lookfast_pipeline``, with:

* a console handler (INFO, or DEBUG with ``--verbose``), and
* a file handler per run: ``<primary_folder>/0_checkpoints/logs/<run_id>.log`` (always DEBUG).

The original driver logged to ``<cwd>/error_logs`` at import time; logging is now configured
only when a run starts, and logs live next to the data they describe.
"""

from __future__ import annotations

import logging
from pathlib import Path

LOGGER_NAME = "lookfast_pipeline"
_FMT = "%(asctime)s %(levelname)-7s %(message)s"


def get_logger() -> logging.Logger:
    return logging.getLogger(LOGGER_NAME)


def configure_console(verbose: bool = False) -> logging.Logger:
    """Attach (once) a console handler to the pipeline logger."""
    logger = get_logger()
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    if not any(getattr(h, "_lookfast_console", False) for h in logger.handlers):
        h = logging.StreamHandler()
        h._lookfast_console = True
        h.setFormatter(logging.Formatter(_FMT, datefmt="%H:%M:%S"))
        logger.addHandler(h)
    for h in logger.handlers:
        if getattr(h, "_lookfast_console", False):
            h.setLevel(logging.DEBUG if verbose else logging.INFO)
    return logger


def attach_run_file(log_folder, run_id: str) -> logging.FileHandler:
    """Add a per-run log file; returns the handler so the caller can remove it afterwards."""
    folder = Path(log_folder)
    folder.mkdir(parents=True, exist_ok=True)
    h = logging.FileHandler(folder / f"{run_id}.log", encoding="utf-8")
    h.setLevel(logging.DEBUG)
    h.setFormatter(logging.Formatter(_FMT))
    get_logger().addHandler(h)
    return h


def detach(handler: logging.Handler) -> None:
    get_logger().removeHandler(handler)
    handler.close()
