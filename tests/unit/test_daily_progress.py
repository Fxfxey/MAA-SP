"""Unit tests for scope-isolated daily checkpoint progress store."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from agent.core.daily_progress import (
    DailyProgressStore,
    game_cycle_id,
    should_skip_task,
)


def test_game_cycle_id_respects_reset_hour() -> None:
    before_reset = datetime(2027, 1, 2, 3, 59, 59)
    at_reset = datetime(2027, 1, 2, 4, 0, 0)
    assert game_cycle_id(before_reset, reset_hour=4) == "2027-01-01"
    assert game_cycle_id(at_reset, reset_hour=4) == "2027-01-02"

    with pytest.raises(ValueError, match="0~23"):
        game_cycle_id(at_reset, reset_hour=24)

    with pytest.raises(ValueError, match="0~23"):
        game_cycle_id(at_reset, reset_hour=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="0~23"):
        game_cycle_id(at_reset, reset_hour=4.5)  # type: ignore[arg-type]


def test_progress_store_isolates_server_preset_and_cycle(tmp_path: Path) -> None:
    store = DailyProgressStore(tmp_path / "daily_progress.json", reset_hour=4)
    day1 = datetime(2027, 1, 2, 10, 0, 0)
    day2 = datetime(2027, 1, 3, 5, 0, 0)

    store.record(
        server="cn", preset="DailyRewardsOnly", task_id="CityRoaming", status="verified", now=day1
    )
    store.record(
        server="global", preset="DailyRewardsOnly", task_id="CityRoaming", status="failed", now=day1
    )

    cn_prog = store.load(server="CN", preset="DailyRewardsOnly", now=day1)
    global_prog = store.load(server="GLOBAL", preset="DailyRewardsOnly", now=day1)
    other_preset = store.load(server="CN", preset="DailyFull", now=day1)
    next_cycle = store.load(server="CN", preset="DailyRewardsOnly", now=day2)

    assert cn_prog.tasks["CityRoaming"].status == "verified"
    assert global_prog.tasks["CityRoaming"].status == "failed"
    assert global_prog.last_failed_task == "CityRoaming"
    assert other_preset.tasks == {}
    assert next_cycle.tasks == {}


def test_should_skip_task_never_skips_renewable_or_unverified(tmp_path: Path) -> None:
    store = DailyProgressStore(tmp_path / "daily_progress.json")
    now = datetime(2027, 1, 2, 12, 0, 0)

    store.record(server="CN", preset="DailyFull", task_id="CityRoaming", status="verified", now=now)
    store.record(server="CN", preset="DailyFull", task_id="RealEstate", status="verified", now=now)
    store.record(
        server="CN", preset="DailyFull", task_id="MailRewards", status="pending_verify", now=now
    )
    store.record(server="CN", preset="DailyFull", task_id="DetectivePass", status="failed", now=now)

    prog = store.load(server="CN", preset="DailyFull", now=now)
    assert should_skip_task(prog, "CityRoaming") is True
    assert should_skip_task(prog, "RealEstate") is False
    assert should_skip_task(prog, "MailRewards") is False
    assert should_skip_task(prog, "DetectivePass") is False
    assert should_skip_task(prog, "AchievementRewards") is False


def test_reset_scope_clears_only_target_scope(tmp_path: Path) -> None:
    store = DailyProgressStore(tmp_path / "daily_progress.json")
    now = datetime(2027, 1, 2, 12, 0, 0)
    store.record(server="CN", preset="DailyFull", task_id="CityRoaming", status="verified", now=now)
    store.record(
        server="GLOBAL", preset="DailyFull", task_id="CityRoaming", status="verified", now=now
    )

    store.reset_scope(server="CN", preset="DailyFull", now=now)
    assert store.load(server="CN", preset="DailyFull", now=now).tasks == {}
    assert "CityRoaming" in store.load(server="GLOBAL", preset="DailyFull", now=now).tasks


def test_progress_clears_last_failed_on_retry_and_redacts_note(tmp_path: Path) -> None:
    store = DailyProgressStore(tmp_path / "daily_progress.json")
    now = datetime(2027, 1, 2, 12, 0, 0)
    store.record(
        server="CN",
        preset="DailyFull",
        task_id="MailRewards",
        status="failed",
        note=r"路径 C:\Users\alice\file.png UID:12345678",
        now=now,
    )
    prog_failed = store.load(server="CN", preset="DailyFull", now=now)
    assert prog_failed.last_failed_task == "MailRewards"
    assert "alice" not in prog_failed.tasks["MailRewards"].note
    assert "12345678" not in prog_failed.tasks["MailRewards"].note

    store.record(
        server="CN",
        preset="DailyFull",
        task_id="MailRewards",
        status="verified",
        now=now,
    )
    prog_ok = store.load(server="CN", preset="DailyFull", now=now)
    assert prog_ok.last_failed_task == ""
