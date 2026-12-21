"""Unit tests for sensitive-data log redaction."""

from __future__ import annotations

import logging

import pytest

from agent.core.logging_utils import RedactingFilter, redact_sensitive_text


def test_redact_credentials_and_user_paths() -> None:
    raw = (
        r"access_token=secret123 cookie: abcdef "
        r"path=C:\Users\Alice\Games\SilverPalace.exe /home/bob/data /Users/carol/app"
    )
    redacted = redact_sensitive_text(raw)
    assert "secret123" not in redacted
    assert "abcdef" not in redacted
    assert "Alice" not in redacted
    assert "bob" not in redacted
    assert "carol" not in redacted
    assert "[REDACTED]" in redacted
    assert r"C:\Users\<USER>" in redacted
    assert "/home/<USER>" in redacted
    assert "/Users/<USER>" in redacted


@pytest.mark.parametrize(
    ("raw", "secret"),
    [
        ("player UID: 100234567 logged in", "100234567"),
        ("uid=AbCd_9876", "AbCd_9876"),
        ("当前账号 UID：88776655 完成任务", "88776655"),
        ("UID 2026-0001 ready", "2026-0001"),
        ("UID99887766", "99887766"),
    ],
)
def test_redact_uid_variants(raw: str, secret: str) -> None:
    redacted = redact_sensitive_text(raw)
    assert secret not in redacted
    assert "UID:[REDACTED]" in redacted


def test_redact_uid_does_not_corrupt_unrelated_words() -> None:
    text = "guide loaded successfully, liquid=100"
    assert redact_sensitive_text(text) == text


def test_redacting_filter_sanitizes_log_record() -> None:
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="password=%s UID:%s",
        args=("hunter2", "12345678"),
        exc_info=None,
    )
    assert RedactingFilter().filter(record) is True
    rendered = record.getMessage()
    assert "hunter2" not in rendered
    assert "12345678" not in rendered
    assert "password=[REDACTED]" in rendered
    assert "UID:[REDACTED]" in rendered
