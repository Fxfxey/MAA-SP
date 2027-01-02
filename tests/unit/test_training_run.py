from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from agent.coffee.claim_guard import ClaimGuard
from agent.core.focus_guard import FocusGuard
from agent.core.training_plan import resolve_target
from agent.lifecycle import training_run
from agent.lifecycle.training_run import Exercise, TrainingStopped


class _FakeIO:
    def __init__(self, frames: list[np.ndarray]):
        self._frames = list(frames)
        self._idx = 0
        self.events: list[tuple] = []

    def screencap_1080p(self) -> np.ndarray:
        if self._idx < len(self._frames):
            frame = self._frames[self._idx]
            self._idx += 1
            return frame
        return self._frames[-1]

    def sleep(self, sec: float) -> None:
        self.events.append(("sleep", sec))

    def click_1080p(self, x: int, y: int) -> None:
        self.events.append(("click", x, y))

    def click_key(self, vk: int) -> None:
        self.events.append(("key", vk))

    def long_press_key(self, vk: int, duration_ms: int) -> None:
        self.events.append(("hold", vk, duration_ms))

    def turn_camera(self, dx: int) -> None:
        self.events.append(("turn", dx))


def _solid_1080p(value: int) -> np.ndarray:
    return np.full((1080, 1920, 3), value, dtype=np.uint8)


def _make_exercise(
    tmp_path: Path,
    frames: list[np.ndarray],
    target_name: str = "实战锻炼",
) -> tuple[Exercise, _FakeIO]:
    ex = Exercise.__new__(Exercise)
    ex.context = SimpleNamespace()
    ex.target = resolve_target(target_name)
    ex.mode = "Current"
    ex.lock = False
    ex.io = _FakeIO(frames)
    ex.frame = frames[0]
    ex.captured_at = 0.0
    ex.guard = ClaimGuard(tmp_path, training=True)
    ex.focus_guard = FocusGuard(is_foreground=lambda: True, sleep_fn=ex.io.sleep)
    return ex, ex.io


def test_verify_fresh_tolerates_fade_in_then_stabilizes(tmp_path: Path, monkeypatch):
    # Frame 0 (previous) is dim (fade-in), Frame 1 is brighter, Frame 2 & 3 are settled identical.
    frames = [_solid_1080p(20), _solid_1080p(60), _solid_1080p(100), _solid_1080p(100)]
    ex, io = _make_exercise(tmp_path, frames)
    ex.capture()  # frame 0 (dim)
    settled = ex.verify_fresh(
        [(100, 100, 200, 200)],
        recheck=lambda im: int(im[150, 150, 0]) == 100,
        recheck_timeout=1.5,
    )
    assert int(settled[150, 150, 0]) == 100
    assert any(ev[0] == "sleep" for ev in io.events)


def test_verify_fresh_rejects_when_recheck_fails_after_settle(tmp_path: Path):
    frames = [_solid_1080p(20), _solid_1080p(120), _solid_1080p(120)]
    ex, _ = _make_exercise(tmp_path, frames)
    ex.capture()
    with pytest.raises(TrainingStopped, match="操作前页面已变化"):
        ex.verify_fresh(
            [(100, 100, 200, 200)],
            recheck=lambda _im: False,
            recheck_timeout=0.05,
        )


def test_approach_reward_slow_scan_finds_forming_glow(tmp_path: Path, monkeypatch):
    frames = [_solid_1080p(30)]
    ex, io = _make_exercise(tmp_path, frames)

    # 2 initial misses + 18 fast-scan checks + 2 misses -> enters slow forming scan at n=23.
    scan_calls = {"n": 0}
    slow_pauses = []

    orig_sleep = io.sleep

    def track_sleep(sec: float):
        if sec >= 0.5:
            slow_pauses.append(sec)
        orig_sleep(sec)

    io.sleep = track_sleep

    def fake_read(_image, name: str, override=None) -> str:
        if name == "__SceneWorldHud":
            return "功能轮盘"
        if name == "Reward":
            return "领取奖励" if scan_calls["n"] >= 23 else ""
        return ""

    def fake_glow(_image):
        scan_calls["n"] += 1
        if scan_calls["n"] >= 23:
            return (4, 640, 360, 14000)
        return None

    monkeypatch.setattr(ex, "read", fake_read)
    monkeypatch.setattr(training_run, "find_reward_glow", fake_glow)

    ex.approach(reward=True)
    # Fast scan did 9 turns + slow scan paused for glow formation before finding it.
    turns = [ev for ev in io.events if ev[0] == "turn"]
    assert len(turns) >= training_run.GLOW_SCAN_FAST_STEPS + 1
    assert len(slow_pauses) >= 1


def test_approach_tolerates_single_transient_miss(tmp_path: Path, monkeypatch):
    frames = [_solid_1080p(40)]
    ex, io = _make_exercise(tmp_path, frames)
    step = {"n": 0}

    def fake_read(_image, name: str, override=None) -> str:
        if name == "__SceneWorldHud":
            step["n"] += 1
            # Frame 2 is a single transient animation drop.
            return "" if step["n"] == 2 else "功能轮盘"
        if name == "Reward":
            return "领取奖励"
        return ""

    monkeypatch.setattr(ex, "read", fake_read)
    monkeypatch.setattr(training_run, "find_reward_glow", lambda _im: (4, 640, 360, 14000))

    ex.approach(reward=True)
    # Should succeed without any camera turn or movement.
    assert not any(ev[0] in ("turn", "hold") for ev in io.events)


def test_leftover_reward_claims_once_without_refighting(tmp_path: Path, monkeypatch):
    frames = [_solid_1080p(50)]
    ex, io = _make_exercise(tmp_path, frames)

    monkeypatch.setattr(
        training_run,
        "option",
        lambda _ctx, _node, key, default="": {
            "RunTier": "Highest",
            "RunClaims": "Once",
            "RunReserve": "Keep0",
        }.get(key, default),
    )

    def fake_read(_image, name: str, override=None) -> str:
        if name in ("__SceneWorldHud", "Reward"):
            return "ok"
        return ""

    monkeypatch.setattr(ex, "read", fake_read)
    monkeypatch.setattr(ex, "popup", lambda _im: 120)
    monkeypatch.setattr(ex, "result", lambda _im: True)
    monkeypatch.setattr(training_run, "single_selected", lambda _im: True)

    nav_called = {"flag": False}
    monkeypatch.setattr(ex, "navigate", lambda: nav_called.__setitem__("flag", True))

    ex.run()

    assert not nav_called["flag"]
    assert ("key", ord("F")) in io.events
    assert ("click", 1131, 763) in io.events
    assert not ex.guard.pending()


def test_leftover_reward_respects_reserve_and_skips_claim(tmp_path: Path, monkeypatch):
    frames = [_solid_1080p(50)]
    ex, io = _make_exercise(tmp_path, frames)

    monkeypatch.setattr(
        training_run,
        "option",
        lambda _ctx, _node, key, default="": {
            "RunTier": "Highest",
            "RunClaims": "Once",
            "RunReserve": "Keep60",
        }.get(key, default),
    )
    monkeypatch.setattr(
        ex,
        "read",
        lambda _im, name, override=None: "ok" if name in ("__SceneWorldHud", "Reward") else "",
    )
    # Current balance is 60, reserve is 60 -> cannot spend 30 to claim.
    monkeypatch.setattr(ex, "popup", lambda _im: 60)

    ex.run()

    assert ("key", ord("F")) in io.events
    assert ("key", 27) in io.events
    assert ("click", 1131, 763) not in io.events
    assert not ex.guard.pending()


def test_training_run_pre_combat_focus_loss_resumes_and_post_combat_refuses_retry(
    tmp_path: Path, monkeypatch
):
    frames = [_solid_1080p(50)]
    ex, io = _make_exercise(tmp_path, frames)
    focus_states = iter([False, True])
    ex.focus_guard = FocusGuard(
        is_foreground=lambda: next(focus_states, True),
        sleep_fn=lambda _: None,
        recovery_timeout_sec=5.0,
    )
    monkeypatch.setattr(
        training_run,
        "option",
        lambda _ctx, _node, key, default="": {
            "RunTier": "Highest",
            "RunClaims": "Once",
            "RunReserve": "Keep0",
        }.get(key, default),
    )
    monkeypatch.setattr(ex, "_detect_leftover_reward", lambda: False)

    nav_attempts = {"n": 0}

    def fake_navigate():
        nav_attempts["n"] += 1
        if nav_attempts["n"] == 1:
            raise TrainingStopped("操作前页面已变化")

    monkeypatch.setattr(ex, "navigate", fake_navigate)
    monkeypatch.setattr(ex, "select", lambda _tier: 120)
    monkeypatch.setattr(training_run, "fight", lambda *_a, **_kw: False)

    with pytest.raises(TrainingStopped, match="不自动重试"):
        ex.run()

    # Pre-combat focus loss resumed once (nav_attempts == 2), then post-combat refused retry.
    assert nav_attempts["n"] == 2
    assert ex.focus_guard.committed is True
    assert ("click", 1668, 987) in io.events
