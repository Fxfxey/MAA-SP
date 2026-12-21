"""Unit tests for sensitive-data log redaction."""

from __future__ import annotations

import logging

from agent.core.logging_utils import RedactingFilter, redact_sensitive_text


def test_redact_credentials_and_user_paths() -> None:
    raw = (
        r"access_token=secret123 cookie: abcdef "
        r"path=C:\Users\Alice\Games\SilverPalace.exe /home/bob/data"
    )
    redacted = redact_sensitive_text(raw)
    assert "secret123" not in redacted
    assert "abcdef" not in redacted
    assert "Alice" not in redacted
    assert "bob" not in redacted
    assert "[REDACTED]" in redacted
    assert r"C:\Users\<USER>" in redacted
    assert "/home/<USER>" in redacted


def test_redacting_filter_sanitizes_log_record() -> None:
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="password=%s",
        args=("hunter2",),
        exc_info=None,
    )
    assert RedactingFilter().filter(record) is True
    assert "hunter2" not in record.getMessage()
    assert "password=[REDACTED]" in record.getMessage()
