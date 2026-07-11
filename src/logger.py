"""
src/logger.py
-------------
Centralized logging configuration for the Autonomous Research Paper Assistant.

Features
--------
- Dual-sink output: rotating log file (logs/) + colored console stream
- Log file rotates at 10 MB, keeping the last 5 backups
- Filename encodes the UTC start-up timestamp so each run is uniquely traceable
- Module-level ``get_logger()`` factory lets any component request its own
  named child logger while inheriting the root handler configuration
- Log level is read from the LOG_LEVEL environment variable (default: INFO)
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").upper()
LOGS_DIR: Path = Path(__file__).resolve().parents[1] / "logs"
LOG_FORMAT: str = (
    "[%(asctime)s] %(levelname)-8s  %(name)s:%(lineno)d — %(message)s"
)
DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"

# One log file per run, named by UTC startup timestamp
_RUN_TIMESTAMP: str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
LOG_FILE: Path = LOGS_DIR / f"run_{_RUN_TIMESTAMP}.log"

# Maximum log-file size before rotation (10 MB) and how many backups to keep
MAX_BYTES: int = 10 * 1024 * 1024  # 10 MB
BACKUP_COUNT: int = 5

# ---------------------------------------------------------------------------
# Optional: ANSI color codes for console output
# ---------------------------------------------------------------------------
_LEVEL_COLORS: dict[str, str] = {
    "DEBUG":    "\033[36m",   # Cyan
    "INFO":     "\033[32m",   # Green
    "WARNING":  "\033[33m",   # Yellow
    "ERROR":    "\033[31m",   # Red
    "CRITICAL": "\033[35m",   # Magenta
}
_RESET: str = "\033[0m"


class _ColorFormatter(logging.Formatter):
    """Add ANSI color to the level-name field when writing to a terminal."""

    def format(self, record: logging.LogRecord) -> str:  # noqa: D102
        color = _LEVEL_COLORS.get(record.levelname, "")
        record.levelname = f"{color}{record.levelname}{_RESET}"
        return super().format(record)


# ---------------------------------------------------------------------------
# Root logger bootstrap (executed once at import time)
# ---------------------------------------------------------------------------

def _bootstrap_root_logger() -> logging.Logger:
    """Configure the root logger with file + console handlers.

    Calling this more than once is safe — subsequent calls are no-ops because
    we check whether handlers are already attached.
    """
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger()  # root logger

    # Guard: don't add duplicate handlers if already configured
    if root.handlers:
        return root

    root.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))

    plain_fmt = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)
    color_fmt = _ColorFormatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    # --- Rotating file handler ------------------------------------------
    file_handler = RotatingFileHandler(
        filename=LOG_FILE,
        mode="a",
        maxBytes=MAX_BYTES,
        backupCount=BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))
    file_handler.setFormatter(plain_fmt)
    root.addHandler(file_handler)

    # --- Console (stream) handler ----------------------------------------
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))
    console_handler.setFormatter(color_fmt)
    root.addHandler(console_handler)

    root.info(
        "Logging initialised | level=%s | log_file=%s",
        LOG_LEVEL,
        LOG_FILE,
    )
    return root


# Bootstrap on module import
_bootstrap_root_logger()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_logger(name: str) -> logging.Logger:
    """Return a named child logger that inherits the root configuration.

    Parameters
    ----------
    name:
        Typically ``__name__`` of the calling module, e.g.
        ``"src.components.data_ingestion"``.

    Returns
    -------
    logging.Logger
        A configured logger instance.

    Example
    -------
    >>> from src.logger import get_logger
    >>> logger = get_logger(__name__)
    >>> logger.info("Hello from %s", __name__)
    """
    return logging.getLogger(name)
