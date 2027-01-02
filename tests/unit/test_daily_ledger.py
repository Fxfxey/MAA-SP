"""Unit tests for local privacy-safe execution ledger and stamina recovery."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import pytest

from agent.core.daily_ledger import (
    DailyLedgerStore,
    LedgerEntry,
    StaminaRecoveryStatus,
    estimate_stamina_recovery,
    sanitize_ledger_summary,
    summarize_entries,
)


def test_sanitize_ledger_summary_redacts_paths_and_uids() -> None:
    raw = r"用户 C:\Users\alice\Desktop UID:100234567 编号 987654321 完成" + "\n第二行"
    cleaned = sanitize_ledger_summary(raw)
    assert "alice" not in cleaned
    assert "100234567" not in cleaned
    assert "987654321" not in cleaned
    assert "\n" not in cleaned


def test_ledger_store_append_load_and_summarize(tmp_path: Path) -> None:
    store = DailyLedgerStore(tmp_path / "daily_ledger.jsonl")
    store.append(
        LedgerEntry(
            date="2027-01-01",
            timestamp="2027-01-01T10:00:00",
            task_id="TrainingRun",
            status="verified",
            duration_s=120.4,
            stamina_spent=60,
            stamina_remaining=120,
            rounds=2,
            summary="实战锻炼 2 场",
        )
    )
    store.append(
        LedgerEntry(
            date="2027-01-02",
            timestamp="2027-01-02T09:00:00",
            task_id="TrainingRun",
            status="verified",
            duration_s=95.2,
            stamina_spent=90,
            stamina_remaining=150,
            rounds=3,
            summary="实战锻炼 3 场",
        )
    )
    store.append(
        LedgerEntry(
            date="2027-01-02",
            timestamp="2027-01-02T09:05:00",
            task_id="CoffeeShop",
            status="failed",
            duration_s=12.0,
            summary="超时停止",
        )
    )

    entries = store.load_entries()
    assert len(entries) == 3

    summary = summarize_entries(entries, today=date(2027, 1, 2))
    assert summary.today_tasks == 2
    assert summary.today_failures == 1
    assert summary.today_stamina == 90
    assert summary.today_runs == 3
    assert summary.week_stamina == 150
    assert summary.week_days_active == 2
    assert summary.streak_days == 2


def test_estimate_stamina_recovery_partial_and_full(tmp_path: Path) -> None:
    recorded_at = datetime(2027, 1, 2, 10, 0, 0)
    # 120 stamina at 10:00 -> after 1 hour (3600s = 10 stamina), should be 130/240
    # remaining 110 stamina * 360s = 39600s = 11 hours -> full at 22:00
    status = estimate_stamina_recovery(
        120,
        recorded_at,
        now=datetime(2027, 1, 2, 11, 0, 0),
    )
    assert status.has_record is True
    assert status.is_full is False
    assert status.estimated_now == 130
    assert status.seconds_to_full == 39600
    assert status.full_at == datetime(2027, 1, 2, 22, 0, 0)
    assert "130/240" in status.format_text()

    full_status = estimate_stamina_recovery(
        200,
        recorded_at,
        now=datetime(2027, 1, 2, 18, 0, 0),
    )
    assert full_status.is_full is True
    assert full_status.estimated_now == 240
    assert full_status.seconds_to_full == 0

    store = DailyLedgerStore(tmp_path / "empty.jsonl")
    assert store.latest_stamina_recovery().has_record is False


def test_ledger_skips_corrupted_rows_and_validates_types(tmp_path: Path) -> None:
    ledger_path = tmp_path / "corrupted.jsonl"
    ledger_path.write_text(
        "\n".join(
            [
                "not-json",
                '{"date": "2027-01-02", "timestamp": "2027-01-02T10:00:00", '
                '"task_id": "TrainingRun", "status": "verified", "duration_s": "bad"}',
                '{"date": "2027-01-02", "timestamp": "2027-01-02T10:00:00", '
                '"task_id": "TrainingRun", "status": "verified", "stamina_remaining": -10}',
                '{"date": "2027-01-02", "timestamp": "2027-01-02T10:00:00", '
                '"task_id": "TrainingRun", "status": "verified", "rounds": true}',
                '{"date": "2027-01-02", "timestamp": "2027-01-02T10:00:00", '
                '"task_id": "TrainingRun", "status": "verified", "stamina_remaining": 180, '
                '"metrics": {"path": "C:\\\\Users\\\\bob\\\\a.png"}}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    store = DailyLedgerStore(ledger_path)
    entries = store.load_entries()
    assert len(entries) == 1
    assert entries[0].stamina_remaining == 180
    assert "bob" not in str(entries[0].metrics["path"])

    recovery = store.latest_stamina_recovery(now=datetime(2027, 1, 2, 11, 0, 0))
    assert recovery.has_record is True
    assert recovery.estimated_now == 190


def test_stamina_recovery_countdown_minute_rollover_and_bool_guard() -> None:
    status = StaminaRecoveryStatus(
        has_record=True,
        recorded_at=datetime(2027, 1, 2, 10, 0, 0),
        recorded_remaining=230,
        cap=240,
        estimated_now=230,
        seconds_to_full=3599,
        full_at=datetime(2027, 1, 2, 11, 0, 0),
        is_full=False,
    )
    text = status.format_text()
    assert "1 小时 0 分钟" in text
    assert "60 分钟" not in text

    with pytest.raises(ValueError, match="非负整数"):
        estimate_stamina_recovery(True, datetime(2027, 1, 2, 10, 0, 0))  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="正整数"):
        estimate_stamina_recovery(100, datetime(2027, 1, 2, 10, 0, 0), cap=False)  # type: ignore[arg-type]

    overflow = estimate_stamina_recovery(260, datetime(2027, 1, 2, 10, 0, 0))
    assert overflow.is_full is True
    assert overflow.estimated_now == 260
