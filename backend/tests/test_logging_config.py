"""
Tests for logging_config.py: the JSON formatter produces valid,
machine-parseable log lines, and configure_logging() is idempotent (safe
to call more than once without duplicating handlers — matters under
`uvicorn --reload`, which can re-exec the module).
"""
from __future__ import annotations

import json
import logging

from logging_config import JsonFormatter, configure_logging


def _make_record(
    message: str = "hello",
    level: int = logging.INFO,
    extra: dict[str, object] | None = None,
) -> logging.LogRecord:
    record = logging.LogRecord(
        name="handflow.test",
        level=level,
        pathname=__file__,
        lineno=1,
        msg=message,
        args=(),
        exc_info=None,
    )
    for key, value in (extra or {}).items():
        setattr(record, key, value)
    return record


def test_json_formatter_produces_valid_json():
    formatter = JsonFormatter()
    record = _make_record("test message")

    line = formatter.format(record)
    parsed = json.loads(line)

    assert parsed["message"] == "test message"
    assert parsed["level"] == "INFO"
    assert parsed["logger"] == "handflow.test"
    assert "timestamp" in parsed


def test_json_formatter_includes_extra_fields():
    formatter = JsonFormatter()
    record = _make_record("frame processed", extra={"frame_id": 42, "client": "1.2.3.4:5000"})

    parsed = json.loads(formatter.format(record))

    assert parsed["frame_id"] == 42
    assert parsed["client"] == "1.2.3.4:5000"


def test_json_formatter_includes_exception_info():
    formatter = JsonFormatter()
    try:
        raise ValueError("boom")
    except ValueError:
        import sys

        record = _make_record("failed")
        record.exc_info = sys.exc_info()

    parsed = json.loads(formatter.format(record))

    assert "exception" in parsed
    assert "ValueError" in parsed["exception"]
    assert "boom" in parsed["exception"]


def test_configure_logging_is_idempotent(monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("LOG_FORMAT", "json")

    root = logging.getLogger()
    original_handlers = list(root.handlers)

    try:
        configure_logging()
        handlers_after_first_call = list(root.handlers)
        configure_logging()
        handlers_after_second_call = list(root.handlers)

        # A second call must not add a second handler.
        assert len(handlers_after_second_call) == len(handlers_after_first_call)
    finally:
        root.handlers = original_handlers
