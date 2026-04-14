"""
utils/logger.py
Logging setup — console + rotating file handler.
"""

import logging
import logging.handlers
from pathlib import Path


def setup_logger(level: int = logging.INFO) -> logging.Logger:
    """Configure root logger with console + file handlers."""
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)

    fmt = "%(asctime)s [%(levelname)-8s] %(name)s — %(message)s"
    datefmt = "%H:%M:%S"

    # Root logger
    root = logging.getLogger()
    root.setLevel(level)

    # Avoid duplicate handlers on re-import
    if root.handlers:
        return root

    # Console
    console = logging.StreamHandler()
    console.setLevel(level)
    console.setFormatter(logging.Formatter(fmt, datefmt=datefmt))
    root.addHandler(console)

    # Rotating file (5 MB × 3 backups)
    file_handler = logging.handlers.RotatingFileHandler(
        log_dir / "gesture_system.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(fmt, datefmt=datefmt))
    root.addHandler(file_handler)

    return root
