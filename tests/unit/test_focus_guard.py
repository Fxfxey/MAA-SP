from __future__ import annotations

from agent.core.focus_guard import FocusGuard


def test_pre_commit_focus_loss_recovers_and_resumes():
    states = iter([False, False, True])
    now = {"t": 0.0}

    def sleep(sec: float) -> None:
        now["t"] += sec

    guard = FocusGuard(
        is_foreground=lambda: next(states, True),
        sleep_fn=sleep,
        monotonic_fn=lambda: now["t"],
        recovery_timeout_sec=5.0,
        poll_interval_sec=0.5,
    )
    res = guard.handle_interruption("操作前页面已变化")
    assert res.recovered is True
    assert res.resumable is True
    assert "没有消耗精力和次数" in res.message
    assert guard.resume_count == 1


def test_post_commit_focus_loss_never_auto_retries():
    guard = FocusGuard(is_foreground=lambda: False, sleep_fn=lambda _: None)
    guard.mark_committed()
    res = guard.handle_interruption("点击开始战斗时失焦")
    assert res.recovered is False
    assert res.resumable is False
    assert "不自动重试" in res.message


def test_foreground_without_focus_loss_does_not_retry():
    guard = FocusGuard(is_foreground=lambda: True, sleep_fn=lambda _: None)
    res = guard.handle_interruption("操作前页面已变化")
    assert res.recovered is False
    assert res.resumable is False
    assert "未失焦" in res.message


def test_focus_loss_timeout_stops_safely():
    now = {"t": 0.0}

    def sleep(sec: float) -> None:
        now["t"] += sec

    guard = FocusGuard(
        is_foreground=lambda: False,
        sleep_fn=sleep,
        monotonic_fn=lambda: now["t"],
        recovery_timeout_sec=1.0,
        poll_interval_sec=0.4,
    )
    res = guard.handle_interruption("日常筹备未连续确认")
    assert res.recovered is False
    assert res.resumable is False
    assert "未消耗精力" in res.message
