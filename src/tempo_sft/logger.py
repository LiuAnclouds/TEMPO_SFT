from __future__ import annotations

from collections import deque
import logging
import os
import sys
import threading
import time
from typing import Any

VALID_LEVELS: dict[str, int] = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}


def should_use_color(force_color: bool | None = None) -> bool:
    if force_color is False or os.environ.get("NO_COLOR"):
        return False
    if force_color is True or os.environ.get("FORCE_COLOR") == "1":
        return True
    return bool(hasattr(sys.stderr, "isatty") and sys.stderr.isatty())


class ColorFormatter(logging.Formatter):
    LEVEL_COLORS: dict[int, str] = {
        logging.DEBUG: "\033[36m",
        logging.INFO: "\033[32m",
        logging.WARNING: "\033[1;33m",
        logging.ERROR: "\033[1;31m",
        logging.CRITICAL: "\033[1;41m",
    }
    RESET = "\033[0m"
    DIM = "\033[90m"

    def __init__(self, use_color: bool) -> None:
        super().__init__(datefmt="%H:%M:%S")
        self.use_color = use_color

    def format(self, record: logging.LogRecord) -> str:
        timestamp = self.formatTime(record, self.datefmt)
        level = f"{record.levelname:<8}"
        module = f"{record.name.split('.')[-1]:<10}"[:10]
        message = record.getMessage()

        if self.use_color:
            color = self.LEVEL_COLORS.get(record.levelno, "")
            line = f"{self.DIM}{timestamp}{self.RESET} | {color}{level}{self.RESET} | {module} | {message}"
        else:
            line = f"{timestamp} | {level} | {module} | {message}"

        if record.exc_info:
            line = f"{line}\n{self.formatException(record.exc_info)}"
        if record.stack_info:
            line = f"{line}\n{self.formatStack(record.stack_info)}"
        return line


class RingLogHandler(logging.Handler):
    def __init__(self, maxlen: int = 200) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._entries: deque[dict[str, Any]] = deque(maxlen=int(maxlen))

    def emit(self, record: logging.LogRecord) -> None:
        ts_struct = time.localtime(record.created)
        ts = f"{time.strftime('%H:%M:%S', ts_struct)}"
        entry = {
            "ts": ts,
            "level": record.levelname,
            "module": record.name.split(".")[-1],
            "msg": record.getMessage(),
        }
        with self._lock:
            self._entries.append(entry)

    def recent(self, limit: int = 80) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._entries)
        return items[-int(limit) :] if limit > 0 else []


def setup_logger(
    app_name: str = "tempo_sft",
    level: str = "INFO",
    *,
    force_color: bool | None = None,
    extra_handlers: list[logging.Handler] | None = None,
    attach_root: bool = False,
) -> logging.Logger:
    normalized = str(level).strip().upper()
    if normalized not in VALID_LEVELS:
        valid = ", ".join(VALID_LEVELS)
        raise ValueError(f"Invalid log level {level!r}; expected one of: {valid}")

    use_color = should_use_color(force_color)
    log_level = VALID_LEVELS[normalized]

    stream_handler = logging.StreamHandler(sys.stderr)
    stream_handler.setLevel(log_level)
    stream_handler.setFormatter(ColorFormatter(use_color=use_color))

    handlers: list[logging.Handler] = [stream_handler, *(extra_handlers or ())]
    if attach_root:
        target = logging.getLogger()
        target.handlers.clear()
        target.setLevel(log_level)
        for h in handlers:
            target.addHandler(h)
    else:
        logger = logging.getLogger(app_name)
        logger.handlers.clear()
        logger.setLevel(log_level)
        logger.propagate = False
        for h in handlers:
            logger.addHandler(h)
        target = logger

    for noisy in ("urllib3", "httpx", "httpcore", "matplotlib", "PIL", "websockets.client"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    return target if not attach_root else logging.getLogger(app_name)
