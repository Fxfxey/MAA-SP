# Derived from Gloaming02/silverpalace-auto (MIT License, Copyright (c) 2026 Gloaming02)
"""Offline unit tests for `agent.coffee.runner` and `agent.coffee.action`."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from agent.coffee.action import CoffeeShopRunLoopAction
from agent.coffee.matcher import (
    CLAIM_COST_RED_ROI_X,
    CLAIM_COST_RED_ROI_Y,
    FAST_CUPS,
    REFILL_CANCEL_COORD_1080P,
    UI_COORDS_1080P,
    get_template_offset,
    load_ui_templates,
    tile_center_1080p,
)
from agent.coffee.runner import VK_ESCAPE, VK_SPACE, CoffeeShopRunner
from agent.core.controller_io import FrameController


def _blank() -> np.ndarray:
    return np.zeros((1080, 1920, 3), dtype=np.uint8)


def _paste(frame: np.ndarray, *keys: str) -> np.ndarray:
    templates = load_ui_templates()
    for key in keys:
        tmpl = templates[key]
        x, y = get_template_offset(key)
        h, w = tmpl.shape[:2]
        frame[y : y + h, x : x + w] = tmpl
    return frame


def _icon(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    patch = rng.integers(30, 130, size=(106, 102, 3), dtype=np.uint8)
    cv2.circle(patch, (51, 53), 24, (240, 50 + (seed * 25) % 180, 30), -1)
    cv2.rectangle(patch, (14, 14), (44, 44), (40, 210, 240), 3)
    # Keep top-right badge area dark so unselected tiles do not trigger green-badge check.
    patch[:20, -20:] = 20
    return patch


_ICONS = [_icon(i + 1) for i in range(7)]


def _make_daily_menu_frame(stars: list[int], *, highlighted: int | None = None) -> np.ndarray:
    frame = _paste(_blank(), "daily", "start")
    for idx, count in enumerate(stars):
        y = round(270 + 106.67 * idx)
        frame[y - 38 : y + 6, 280:337] = 200
        for sx in (97, 132, 168):
            frame[y - 12 : y + 12, sx - 13 : sx + 13] = (180, 180, 180)
        for sx in (97, 132, 168)[:count]:
            frame[y - 12 : y + 12, sx - 13 : sx + 13] = (40, 40, 180)
    if highlighted is not None:
        hy = round(248 + 106.67 * highlighted)
        frame[hy - 15 : hy + 15, 50:58, 1] = 250
    return frame


def _make_play_frame(step: int, target_tile: int, *, selected: bool) -> np.ndarray:
    frame = _paste(_blank(), "beans" if step == 0 else "mix")
    for j in range(6 + step):
        cx, cy = tile_center_1080p(j)
        frame[cy - 53 : cy + 53, cx - 51 : cx + 51] = _ICONS[j]
    slot_x = 146 + (10 if step == 0 else 111)
    frame[225:305, slot_x : slot_x + 77] = cv2.resize(
        _ICONS[target_tile], (77, 80), interpolation=cv2.INTER_AREA
    )
    if selected:
        cx, cy = tile_center_1080p(target_tile)
        bx, by = cx + 44, cy - 43
        frame[by - 6 : by + 6, bx - 6 : bx + 6, 1] = 220
        _paste(frame, "next")
    return frame


def _make_claim3_frame(*, red_cost: bool) -> np.ndarray:
    frame = _paste(_blank(), "skip3", "claim3")
    color = (30, 40, 225) if red_cost else (245, 245, 245)
    frame[CLAIM_COST_RED_ROI_Y, CLAIM_COST_RED_ROI_X] = color
    return frame


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def monotonic(self) -> float:
        return self.now

    def sleep(self, sec: float) -> None:
        self.now += sec


class FakeFrameController:
    """Deterministic in-memory FrameController double for unit tests."""

    def __init__(
        self,
        frame_provider: Callable[[FakeFrameController], np.ndarray],
        debug_dir: Path,
        *,
        on_click: Callable[[int, int], None] | None = None,
        on_key: Callable[[int], None] | None = None,
        support_key_hold: bool = False,
    ) -> None:
        self._provider = frame_provider
        self._debug_dir = debug_dir
        self._on_click = on_click
        self._on_key = on_key
        self.clicks: list[tuple[int, int]] = []
        self.moves: list[tuple[int, int]] = []
        self.keys: list[int] = []
        self.long_presses: list[tuple[int, int]] = []
        self.key_events: list[tuple[str, int]] = []
        self.saved_tags: list[tuple[str, Path]] = []
        self.screencap_calls = 0
        if support_key_hold:
            self.key_down = self._key_down  # type: ignore[method-assign]
            self.key_up = self._key_up  # type: ignore[method-assign]

    def _key_down(self, vk_code: int) -> None:
        self.key_events.append(("down", vk_code))

    def _key_up(self, vk_code: int) -> None:
        self.key_events.append(("up", vk_code))

    def screencap_1080p(self) -> np.ndarray:
        self.screencap_calls += 1
        return self._provider(self)

    def click_1080p(self, x: int, y: int) -> None:
        self.clicks.append((x, y))
        if self._on_click is not None:
            self._on_click(x, y)

    def move_1080p(self, x: int, y: int) -> None:
        self.moves.append((x, y))

    def swipe_1080p(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
        _ = (x1, y1, x2, y2, duration_ms)

    def click_key(self, vk_code: int) -> None:
        self.keys.append(vk_code)
        if self._on_key is not None:
            self._on_key(vk_code)

    def long_press_key(self, vk_code: int, duration_ms: int) -> None:
        self.long_presses.append((vk_code, duration_ms))

    def save_debug_frame(self, frame_1080p: np.ndarray, tag: str) -> Path:
        self._debug_dir.mkdir(parents=True, exist_ok=True)
        out = self._debug_dir / f"{len(self.saved_tags):02d}_{tag}.png"
        ok, encoded = cv2.imencode(".png", frame_1080p)
        assert ok
        out.write_bytes(encoded.tobytes())
        self.saved_tags.append((tag, out))
        return out


def test_fake_controller_satisfies_protocol(tmp_path: Path) -> None:
    ctrl = FakeFrameController(lambda _: _blank(), tmp_path)
    assert isinstance(ctrl, FrameController)


def test_supplement_popup_clicks_only_cancel_and_stops(tmp_path: Path) -> None:
    popup_frame = _paste(_blank(), "refill")
    clock = FakeClock()
    ctrl = FakeFrameController(lambda _: popup_frame, tmp_path)

    summary = CoffeeShopRunner(
        ctrl, mode="fast", sleep_fn=clock.sleep, monotonic_fn=clock.monotonic
    ).run()

    assert ctrl.clicks == [REFILL_CANCEL_COORD_1080P]
    assert summary.claims == 0
    assert "取消" in summary.stop_reason
    assert summary.debug_frame is not None and summary.debug_frame.is_file()
    assert ctrl.saved_tags[0][0] == "coffee_supplement_popup"


def test_red_claim_cost_stops_without_clicking_claim(tmp_path: Path) -> None:
    red_claim_frame = _make_claim3_frame(red_cost=True)
    clock = FakeClock()
    ctrl = FakeFrameController(lambda _: red_claim_frame, tmp_path)

    summary = CoffeeShopRunner(
        ctrl, mode="fast", sleep_fn=clock.sleep, monotonic_fn=clock.monotonic
    ).run()

    assert ctrl.clicks == []
    assert summary.claims == 0
    assert "红色" in summary.stop_reason
    assert summary.debug_frame is not None and summary.debug_frame.is_file()
    assert ctrl.saved_tags[0][0] == "coffee_stamina_red"


def test_stall_unrecognized_frame_saves_debug_png_and_stops(tmp_path: Path) -> None:
    clock = FakeClock()
    ctrl = FakeFrameController(lambda _: _blank(), tmp_path)

    summary = CoffeeShopRunner(
        ctrl,
        mode="fast",
        stall_timeout_sec=1.0,
        sleep_fn=clock.sleep,
        monotonic_fn=clock.monotonic,
    ).run()

    assert ctrl.clicks == []
    assert summary.debug_frame is not None and summary.debug_frame.is_file()
    assert summary.debug_frame.stat().st_size > 0
    assert ctrl.saved_tags == [("coffee_unrecognized", summary.debug_frame)]
    assert "超时" in summary.stop_reason


def test_fast_mode_state_transition_make_cups_quit_claim_retry(tmp_path: Path) -> None:
    """Verify full fast cycle: menu -> 5 cups -> ESC quit -> claim -> retry -> red stop."""
    sim: dict[str, Any] = {
        "screen": "menu",
        "highlighted": None,
        "step": 0,
        "selected": False,
        "cups_done": 0,
        "round_num": 0,
    }
    clock = FakeClock()
    level6_y = round(248 + 6 * 106.67)

    def on_click(x: int, y: int) -> None:
        if sim["screen"] == "menu" and (x, y) == (230, level6_y):
            sim["highlighted"] = 6
        elif sim["screen"] == "menu" and (x, y) == UI_COORDS_1080P["daily_start"]:
            sim["screen"] = "play"
            sim["round_num"] += 1
            sim["step"] = 0
            sim["selected"] = False
            sim["cups_done"] = 0
        elif sim["screen"] == "play":
            tile_idx = 0 if sim["step"] == 0 else 3
            if (x, y) == tile_center_1080p(tile_idx):
                sim["selected"] = True
            elif (x, y) == UI_COORDS_1080P["next"]:
                sim["selected"] = False
                if sim["step"] == 0:
                    sim["step"] = 1
                else:
                    sim["step"] = 0
                    sim["cups_done"] += 1
        elif sim["screen"] == "paused" and (x, y) == UI_COORDS_1080P["pause_quit"]:
            sim["screen"] = "endrun"
        elif sim["screen"] == "endrun" and (x, y) == UI_COORDS_1080P["endrun_ok"]:
            sim["screen"] = "claim3_white"
        elif sim["screen"] == "claim3_white" and (x, y) == UI_COORDS_1080P["claim3"]:
            sim["screen"] = "post_claim"
        elif sim["screen"] == "post_claim" and (x, y) == UI_COORDS_1080P["retry_claim"]:
            sim["round_num"] += 1
            sim["screen"] = "claim3_red"

    def on_key(vk: int) -> None:
        if vk == VK_ESCAPE and sim["screen"] == "play" and sim["cups_done"] >= FAST_CUPS:
            sim["screen"] = "paused"

    def provider(_: FakeFrameController) -> np.ndarray:
        scr = sim["screen"]
        if scr == "menu":
            return _make_daily_menu_frame([3] * 7, highlighted=sim["highlighted"])
        if scr == "play":
            tile_idx = 0 if sim["step"] == 0 else 3
            return _make_play_frame(sim["step"], tile_idx, selected=sim["selected"])
        if scr == "paused":
            return _paste(_blank(), "paused")
        if scr == "endrun":
            return _paste(_blank(), "endrun")
        if scr == "claim3_white":
            return _make_claim3_frame(red_cost=False)
        if scr == "post_claim":
            return _paste(_blank(), "exit", "again")
        return _make_claim3_frame(red_cost=True)

    ctrl = FakeFrameController(provider, tmp_path, on_click=on_click, on_key=on_key)
    summary = CoffeeShopRunner(
        ctrl, mode="fast", sleep_fn=clock.sleep, monotonic_fn=clock.monotonic
    ).run()

    assert summary.mode == "fast"
    assert summary.claims == 1
    assert summary.rounds == 2
    assert VK_ESCAPE in ctrl.keys
    assert UI_COORDS_1080P["pause_quit"] in ctrl.clicks
    assert UI_COORDS_1080P["endrun_ok"] in ctrl.clicks
    assert UI_COORDS_1080P["claim3"] in ctrl.clicks
    assert UI_COORDS_1080P["retry_claim"] in ctrl.clicks
    assert "红色" in summary.stop_reason


def test_daily_and_peak_modes_and_minigames(tmp_path: Path) -> None:
    clock = FakeClock()
    # Daily mode stops immediately when all 7 levels already have 3 stars
    ctrl_daily = FakeFrameController(lambda _: _make_daily_menu_frame([3] * 7), tmp_path)
    summary_daily = CoffeeShopRunner(
        ctrl_daily, mode="daily", sleep_fn=clock.sleep, monotonic_fn=clock.monotonic
    ).run()
    assert summary_daily.claims == 0
    assert "满星" in summary_daily.stop_reason

    # Peak mode: daily tab -> switch peak tab -> start -> done -> claim3 -> max_claims=1
    peak_state = {"screen": "daily_tab"}

    def peak_click(x: int, y: int) -> None:
        if (x, y) == UI_COORDS_1080P["peak_tab"]:
            peak_state["screen"] = "peak_menu"
        elif (x, y) == UI_COORDS_1080P["peak_start"]:
            peak_state["screen"] = "done"
        elif (x, y) == UI_COORDS_1080P["peak_continue"]:
            peak_state["screen"] = "claim3"
        elif (x, y) == UI_COORDS_1080P["claim3"]:
            peak_state["screen"] = "post_claim"

    def peak_provider(_: FakeFrameController) -> np.ndarray:
        scr = peak_state["screen"]
        if scr == "daily_tab":
            return _paste(_blank(), "daily")
        if scr == "peak_menu":
            return _paste(_blank(), "peak", "peakstart", "two")
        if scr == "done":
            return _paste(_blank(), "done", "rating")
        if scr == "claim3":
            return _make_claim3_frame(red_cost=False)
        return _paste(_blank(), "exit", "again")

    ctrl_peak = FakeFrameController(peak_provider, tmp_path, on_click=peak_click)
    summary_peak = CoffeeShopRunner(
        ctrl_peak, mode="peak", max_claims=1, sleep_fn=clock.sleep, monotonic_fn=clock.monotonic
    ).run()
    assert summary_peak.claims == 1
    assert summary_peak.rounds == 1
    assert UI_COORDS_1080P["retry_claim"] not in ctrl_peak.clicks

    # Heat with key_down/key_up support
    templates = load_ui_templates()
    heat_f = _paste(_blank(), "heat", "mark")
    goal_y = 289 + (436 - 275)
    heat_done_f = heat_f.copy()
    heat_done_f[goal_y + 18 : goal_y + 27, 1268:1288, 2] = 200
    heat_calls = {"n": 0}

    def heat_provider(_: FakeFrameController) -> np.ndarray:
        heat_calls["n"] += 1
        return heat_f if heat_calls["n"] == 1 else heat_done_f

    ctrl_heat = FakeFrameController(heat_provider, tmp_path, support_key_hold=True)
    runner_heat = CoffeeShopRunner(ctrl_heat, sleep_fn=clock.sleep, monotonic_fn=clock.monotonic)
    assert runner_heat._run_heat(heat_f) is True
    assert ctrl_heat.key_events == [("down", VK_SPACE), ("up", VK_SPACE)]

    # Foam hits Space when arrow aligns with gold bar
    foam_f = _paste(_blank(), "foam")
    foam_f[480:530, 1280:1291] = (100, 190, 235)
    arrow = templates["arrow"]
    ah, aw = arrow.shape[:2]
    foam_f[479 : 479 + ah, 1210 : 1210 + aw] = arrow
    ctrl_foam = FakeFrameController(lambda _: foam_f, tmp_path)
    runner_foam = CoffeeShopRunner(ctrl_foam, sleep_fn=clock.sleep, monotonic_fn=clock.monotonic)
    assert runner_foam._run_foam(foam_f) is True
    assert ctrl_foam.keys == [VK_SPACE]


def test_custom_action_reads_mode_and_validates_handles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    class _DummyAdapter:
        @classmethod
        def from_tasker(cls, tasker: Any):
            captured["controller"] = tasker.controller
            return cls()

        def sleep(self, seconds: float) -> None:
            raise AssertionError("测试不应触发真实等待")

    class _DummyRunner:
        def __init__(self, adapter: Any, *, mode: str, **kwargs: Any) -> None:
            captured["mode"] = mode
            captured["kwargs"] = kwargs

        def run(self) -> SimpleNamespace:
            return SimpleNamespace(
                mode=captured["mode"],
                claims=1,
                rounds=1,
                stop_reason="测试结束",
                debug_frame=None,
            )

    monkeypatch.setattr("agent.coffee.action.MaaControllerAdapter", _DummyAdapter)
    monkeypatch.setattr("agent.coffee.action.CoffeeShopRunner", _DummyRunner)

    action = CoffeeShopRunLoopAction()

    # None tasker / controller rejected safely
    bad_ctx = SimpleNamespace(tasker=None, get_node_data=lambda _: None)
    assert action.run(bad_ctx, SimpleNamespace(custom_action_param="")) is False  # type: ignore[arg-type]

    # Reads Mode from CoffeeShopEntry attach when custom_action_param is empty
    fake_ctrl = object()
    ctx = SimpleNamespace(
        tasker=SimpleNamespace(controller=fake_ctrl),
        get_node_data=lambda name: (
            {"attach": {"Mode": "peak"}} if name == "CoffeeShopEntry" else None
        ),
    )
    assert action.run(ctx, SimpleNamespace(custom_action_param="")) is True  # type: ignore[arg-type]
    assert captured["controller"] is fake_ctrl
    assert captured["mode"] == "peak"

    # Explicit custom_action_param overrides entry attach
    assert (
        action.run(ctx, SimpleNamespace(custom_action_param='{"Mode": "daily", "MaxClaims": 2}'))  # type: ignore[arg-type]
        is True
    )
    assert captured["mode"] == "daily"
    assert captured["kwargs"]["max_claims"] == 2

    # Invalid mode returns False
    assert (
        action.run(ctx, SimpleNamespace(custom_action_param='{"Mode": "invalid"}'))  # type: ignore[arg-type]
        is False
    )
