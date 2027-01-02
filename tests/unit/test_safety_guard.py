"""Unit tests for centralized safety-redline risk detector."""

from __future__ import annotations

import pytest

from agent.core.safety_guard import (
    RiskCategory,
    SafetyRedlineError,
    assert_no_risk_signal,
    detect_risk_signal,
)


def test_detect_risk_signal_catches_all_redline_categories() -> None:
    m1 = detect_risk_signal(["确认", "空 闲 行 程 不 足"])
    assert m1 is not None and m1.category is RiskCategory.SCHEDULE_REFILL

    m2 = detect_risk_signal(["是否使用道具补充精力"])
    assert m2 is not None and m2.category is RiskCategory.STAMINA_REFILL

    m3 = detect_risk_signal(["剩余天数:0", "前往充值"])
    assert m3 is not None and m3.category is RiskCategory.PAYMENT_OR_RENEWAL

    m4 = detect_risk_signal(["结算", "红藤尽头"])
    assert m4 is not None and m4.category is RiskCategory.REDVINE_ENDLESS


def test_detect_risk_signal_allows_safe_screens_and_category_filtering() -> None:
    assert detect_risk_signal(["点击领取", "剩余天数:21"]) is None
    assert detect_risk_signal(["", "   "]) is None

    # Filtering to payment only ignores redvine endless text.
    assert (
        detect_risk_signal(
            ["红藤尽头"],
            categories=(RiskCategory.PAYMENT_OR_RENEWAL,),
        )
        is None
    )


def test_assert_no_risk_signal_raises_descriptive_error() -> None:
    with pytest.raises(SafetyRedlineError, match="安全红线拦截"):
        assert_no_risk_signal(["消耗行程计划表"])


def test_detect_risk_signal_accepts_single_string_without_char_splitting() -> None:
    match = detect_risk_signal("红藤尽头")
    assert match is not None
    assert match.category is RiskCategory.REDVINE_ENDLESS
    with pytest.raises(SafetyRedlineError):
        assert_no_risk_signal("空闲行程不足")
