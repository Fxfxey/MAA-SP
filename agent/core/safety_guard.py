"""Centralized safety-redline risk detector for payment, refill, and endless traps.

Independent implementation for MAA-SP. Provides a shared pure-Python veto layer
so Custom Actions can abort immediately if OCR text contains prohibited prompts.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum


class RiskCategory(Enum):
    """High-risk prompts that MAA-SP must never auto-confirm."""

    SCHEDULE_REFILL = "schedule_refill"
    STAMINA_REFILL = "stamina_refill"
    PAYMENT_OR_RENEWAL = "payment_or_renewal"
    REDVINE_ENDLESS = "redvine_endless"


@dataclass(frozen=True, slots=True)
class RiskMatch:
    """First matched safety-redline signal from observed screen text."""

    category: RiskCategory
    keyword: str
    matched_text: str


class SafetyRedlineError(RuntimeError):
    """Raised when an operation is vetoed by a safety-redline signal."""

    def __init__(self, match: RiskMatch) -> None:
        self.match = match
        super().__init__(f"触发安全红线拦截 [{match.category.value}]：命中「{match.keyword}」")


_RISK_RULES: tuple[tuple[RiskCategory, tuple[str, ...]], ...] = (
    (
        RiskCategory.SCHEDULE_REFILL,
        (
            "空闲行程不足",
            "空闲行程补充",
            "行程计划表",
        ),
    ),
    (
        RiskCategory.STAMINA_REFILL,
        (
            "精力不足",
            "精力补充",
            "补充精力",
        ),
    ),
    (
        RiskCategory.PAYMENT_OR_RENEWAL,
        (
            "前往充值",
            "立即购买",
            "确认购买",
            "立即续费",
            "续费月卡",
            "购买月卡",
            "充值",
        ),
    ),
    (
        RiskCategory.REDVINE_ENDLESS,
        ("红藤尽头",),
    ),
)


def _normalize(text: str) -> str:
    return "".join(text.split())


def detect_risk_signal(
    texts: str | Iterable[str],
    *,
    categories: Iterable[RiskCategory] | None = None,
) -> RiskMatch | None:
    """Return the first safety-redline match found in OCR texts, or None if clean."""
    allowed = set(categories) if categories is not None else None
    items: Iterable[str] = (texts,) if isinstance(texts, str) else texts
    normalized_texts = [
        (_normalize(t), t.strip()) for t in items if isinstance(t, str) and t.strip()
    ]
    if not normalized_texts:
        return None

    for category, keywords in _RISK_RULES:
        if allowed is not None and category not in allowed:
            continue
        for keyword in keywords:
            for norm_text, raw_text in normalized_texts:
                if keyword in norm_text:
                    return RiskMatch(category=category, keyword=keyword, matched_text=raw_text)
    return None


def assert_no_risk_signal(
    texts: str | Iterable[str],
    *,
    categories: Iterable[RiskCategory] | None = None,
) -> None:
    """Raise SafetyRedlineError if any prohibited prompt is present."""
    match = detect_risk_signal(texts, categories=categories)
    if match is not None:
        raise SafetyRedlineError(match)
