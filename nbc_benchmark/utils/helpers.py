"""
Miscellaneous helpers: logging setup, timing, JSON utilities.
"""

import json
import logging
import sys
import time
from functools import wraps
from pathlib import Path
from typing import Any


def setup_logging(level: str = "INFO", log_file: str = None):
    """Configure root logger with console and optional file output."""
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(level=getattr(logging, level), format=fmt, handlers=handlers)


def timer(func):
    """Decorator that logs execution time."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        t0 = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - t0
        logging.getLogger(func.__module__).info(
            "%s completed in %.2fs", func.__name__, elapsed
        )
        return result
    return wrapper


def safe_json_dump(obj: Any, path: str, **kwargs):
    """Write obj to JSON file, handling non-serialisable types."""
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str, **kwargs)


def safe_json_load(path: str) -> Any:
    """Read a JSON file."""
    with open(path) as f:
        return json.load(f)
