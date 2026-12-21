# Derived from Gloaming02/silverpalace-auto (MIT License, Copyright (c) 2026 Gloaming02)
"""Typed loader for Silver Palace card metadata (`cards.json`)."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

CARDS_JSON_PATH: Path = Path(__file__).resolve().parent / "cards.json"

_DESTINY_PATTERN: re.Pattern[str] = re.compile(
    r"宿命|(?:无|不|禁).{0,4}(?:卖出|出售)|(?:卖出|出售)或"
)


@dataclass(frozen=True, slots=True)
class CardMeta:
    """Static metadata for a card/knower/lager/seal entry in `cards.json`."""

    name: str
    price: int
    knower: bool
    pri: int
    arch: tuple[str, ...]
    desc: str
    is_destiny: bool


def _has_destiny_marker(text: str) -> bool:
    if not text:
        return False
    compact = re.sub(r"\s+", "", text)
    return bool(_DESTINY_PATTERN.search(compact))


@lru_cache(maxsize=1)
def load_cards_db() -> Mapping[str, CardMeta]:
    """Load and cache all card metadata entries from `cards.json`."""
    raw_text = CARDS_JSON_PATH.read_text(encoding="utf-8")
    raw_data = json.loads(raw_text)
    if not isinstance(raw_data, dict):
        raise ValueError(f"cards.json 顶层必须为对象，当前类型: {type(raw_data).__name__}")

    entries: dict[str, CardMeta] = {}
    for name, payload in raw_data.items():
        if not isinstance(payload, dict):
            continue
        desc = str(payload.get("desc", ""))
        arch_raw = payload.get("arch") or ()
        entries[str(name)] = CardMeta(
            name=str(name),
            price=int(payload.get("price", 99)),
            knower=bool(payload.get("knower", False)),
            pri=int(payload.get("pri", 0)),
            arch=tuple(str(item) for item in arch_raw),
            desc=desc,
            is_destiny=_has_destiny_marker(desc),
        )
    return MappingProxyType(entries)


def get_card_meta(name: str) -> CardMeta | None:
    """Look up a single card's metadata by name (returns None if unknown)."""
    cleaned = name.strip()
    if not cleaned:
        return None
    return load_cards_db().get(cleaned)


def is_destiny_card(name: str, ocr_desc: str = "") -> bool:
    """Return True if a card is marked as 宿命/无法卖出 via OCR text or `cards.json`."""
    if _has_destiny_marker(ocr_desc):
        return True
    meta = get_card_meta(name)
    return bool(meta and meta.is_destiny)
