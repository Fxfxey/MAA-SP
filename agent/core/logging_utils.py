"""Structured logging with mandatory sensitive-data redaction."""

from __future__ import annotations

import logging
import re

_REDACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"(?i)\b(access_?token|refresh_?token|password|passwd|cookie|authorization|api_?key)\b"
            r"(\s*[:=]\s*)([^\s,;\"']+)"
        ),
        r"\1\2[REDACTED]",
    ),
    (
        re.compile(r"(?i)\bUID\s*[:：=]?\s*[A-Za-z0-9_-]{4,}"),
        "UID:[REDACTED]",
    ),
    (
        re.compile(r"(?i)([A-Za-z]:[\\/]Users[\\/])([^\\/\s]+)"),
        r"\1<USER>",
    ),
    (
        re.compile(r"(?i)(/Users/|/home/)([^/\s]+)"),
        r"\1<USER>",
    ),
)


def redact_sensitive_text(message: str) -> str:
    """Redact credentials, tokens, cookies, and OS user profile names from log text."""
    sanitized = message
    for pattern, replacement in _REDACTION_PATTERNS:
        sanitized = pattern.sub(replacement, sanitized)
    return sanitized


class RedactingFilter(logging.Filter):
    """Logging filter that redacts sensitive fields before emission."""

    def filter(self, record: logging.LogRecord) -> bool:
        rendered = record.getMessage()
        record.msg = redact_sensitive_text(rendered)
        record.args = ()
        return True


def create_logger(name: str = "maa_sp", level: int = logging.INFO) -> logging.Logger:
    """Create or retrieve a logger configured with sensitive-data redaction."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    if not any(isinstance(f, RedactingFilter) for f in logger.filters):
        logger.addFilter(RedactingFilter())
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s")
        )
        logger.addHandler(handler)
    return logger
