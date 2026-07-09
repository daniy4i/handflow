"""
Structured logging setup. Call configure_logging() once, as early as
possible (before other backend modules that log at import time).

LOG_LEVEL (default INFO) controls verbosity — set to DEBUG locally to see
per-frame WebSocket logs; leave at INFO in production so a live session
doesn't spam ~30 log lines/second.

LOG_FORMAT controls the line format:
  - "text" (default): human-readable, best for `uvicorn --reload` in a
    terminal.
  - "json": one JSON object per line — set this in production (Railway and
    most log aggregators parse JSON lines automatically), so logs are
    queryable by field instead of grepped as strings.
"""
from __future__ import annotations

import json
import logging
import os
import sys

_RESERVED_LOG_RECORD_ATTRS = frozenset(
    {
        "name",
        "msg",
        "args",
        "levelname",
        "levelno",
        "pathname",
        "filename",
        "module",
        "exc_info",
        "exc_text",
        "stack_info",
        "lineno",
        "funcName",
        "created",
        "msecs",
        "relativeCreated",
        "thread",
        "threadName",
        "processName",
        "process",
        "message",
        "taskName",
    }
)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        for key, value in record.__dict__.items():
            if key not in _RESERVED_LOG_RECORD_ATTRS and key not in payload:
                payload[key] = value

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str)


def configure_logging() -> None:
    level_name = os.environ.get("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    log_format = os.environ.get("LOG_FORMAT", "text").lower()

    root = logging.getLogger()
    root.setLevel(level)

    # Idempotent: uvicorn --reload can re-exec this module, and re-adding
    # handlers on every reload would duplicate every log line.
    if root.handlers:
        root.setLevel(level)
        return

    handler = logging.StreamHandler(sys.stdout)
    if log_format == "json":
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
                datefmt="%Y-%m-%dT%H:%M:%S%z",
            )
        )
    root.addHandler(handler)

    # Third-party libraries are chatty at INFO/DEBUG; don't let them drown
    # out our own logs unless someone explicitly wants DEBUG everywhere.
    if level > logging.DEBUG:
        for noisy_logger in ("httpx", "httpcore", "asyncio"):
            logging.getLogger(noisy_logger).setLevel(logging.WARNING)
