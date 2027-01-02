# SilverRoutine, MIT, Copyright (c) 2026 SVHP contributors. See THIRD_PARTY_LICENSES.md.
# Adapted 2027-01-01 from redvine/vision.py for already-cropped MaaFramework OCR.
"""Require unambiguous Redvine shop counters and prices."""

import re
from collections.abc import Sequence
from unicodedata import normalize

_SPEED = re.compile(r"(?<![0-9.])[0-9]+(?:[.][0-9]+)?[ ]*[xX×]")


def read_clues(lines: Sequence[str]) -> int | None:
    values = []
    for line in lines:
        cleaned = _SPEED.sub(" ", normalize("NFKC", line)).strip()
        if not cleaned or cleaned in {"秘密线索", "线索", "秘密线索:", "线索:"}:
            continue
        match = re.fullmatch(r"(?:(?:秘密)?线索[: ]*)?(0|[1-9][0-9]{0,5})", cleaned)
        if not match:
            return None
        values.append(int(match[1]))
    return values[0] if len(values) == 1 else None


def read_price(lines: Sequence[str]) -> int | None:
    if len(lines) != 1:
        return None
    text = normalize("NFKC", lines[0]).strip()
    return int(text) if re.fullmatch("[1-9][0-9]?", text) else None
