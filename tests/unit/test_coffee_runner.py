# Derived from Gloaming02/silverpalace-auto (MIT License, Copyright (c) 2026 Gloaming02)
"""Offline unit tests for `agent.coffee.runner` and `agent.coffee.action`."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from coffee_support import (
    FakeClock,
    FakeFrameController,
    _blank,
    _make_claim3_frame,
    _make_daily_menu_frame,
    _make_play_frame,
    _paste,
)

from agent.coffee.action import CoffeeShopRunLoopAction
from agent.coffee.matcher import (
    FAST_CUPS,
    REFILL_CANCEL_COORD_1080P,
    UI_COORDS_1080P,
    load_ui_templates,
    tile_center_1080p,
)
from agent.coffee.runner import VK_ESCAPE, VK_SPACE, CoffeeShopRunner
from agent.coffee.state import _State
from agent.core.controller_io import FrameController


def test_fake_controller_satisfies_protocol(tmp_path: Path) -> None:
    ctrl = FakeFrameController(lambda _: _blank(), tmp_path)
    assert isinstance(ctrl, FrameController)


def _budget_run(tmp_path, frames, balances, *, reserve=20, limit=3):
    clock = FakeClock()
    readings = iter(balances)
    ctrl = FakeFrameController(
        lambda c: frames[min(c.screencap_calls - 1, len(frames) - 1)], tmp_path
    )
    result = CoffeeShopRunner(
        ctrl,
        reserve=reserve,
        max_claims=limit,
        read_balance=lambda *_: next(readings),
        sleep_fn=clock.sleep,
        monotonic_fn=clock.monotonic,
        stall_timeout_sec=8,
    ).run()
    return result, ctrl


@pytest.mark.parametrize("balances", [(None,), (60, 40), (39, 39)])
def test_fast_unverified_or_below_reserve_cannot_claim(tmp_path, balances):
    result, ctrl = _budget_run(tmp_path, [_make_claim3_frame(red_cost=False)], balances)
    assert result.claims == 0 and not result.success
    assert not ctrl.clicks and ctrl.saved_tags


@pytest.mark.parametrize("balance,limit", [(40, 3), (80, 1)])
def test_fast_exits_once_at_reserve_or_limit(tmp_path, balance, limit):
    claim = _make_claim3_frame(red_cost=False)
    receipt = _paste(_blank(), "done", "exit", "again")
    result, ctrl = _budget_run(tmp_path, [claim] * 3 + [receipt], [balance] * 2, limit=limit)
    assert result.success and result.claims == 1
    assert ctrl.clicks == [UI_COORDS_1080P["claim3"], UI_COORDS_1080P["exit"]]


def test_refill_during_last_budget_check_cancels_only(tmp_path):
    claim = _make_claim3_frame(red_cost=False)
    popup = _paste(_blank(), "refill")
    result, ctrl = _budget_run(tmp_path, [claim, claim, popup], [60])
    assert not result.success and not result.claims
    assert ctrl.clicks == [REFILL_CANCEL_COORD_1080P]


def test_fast_claim_cannot_restart_without_receipt(tmp_path):
    claim = _make_claim3_frame(red_cost=False)
    menu = _make_daily_menu_frame([3] * 7, highlighted=6)
    result, ctrl = _budget_run(tmp_path, [claim] * 3 + [menu], [60, 60])
    assert result.claims == 0 and not result.success
    assert ctrl.clicks == [UI_COORDS_1080P["claim3"]]


@pytest.mark.parametrize("second", [60, 59, 41])
def test_fast_second_claim_requires_full_deduction(tmp_path, second):
    claim = _make_claim3_frame(red_cost=False)
    receipt = _paste(_blank(), "done", "exit", "again")
    menu = _make_daily_menu_frame([3] * 7, highlighted=6)
    result, ctrl = _budget_run(
        tmp_path,
        [menu] * 3 + [claim] * 3 + [receipt] * 2 + [claim],
        [60, 60, 60, 60, second, second],
    )
    assert not result.success and result.claims == 1
    assert ctrl.clicks == [
        UI_COORDS_1080P[name] for name in ("daily_start", "claim3", "retry_claim")
    ]


@pytest.mark.parametrize("clean_first", [False, True])
def test_failure_screen_cannot_confirm_a_claim(tmp_path, clean_first):
    claim = _make_claim3_frame(red_cost=False)
    receipt = [_paste(_blank(), "done", "exit", "again")] if clean_first else []
    conflict = _paste(_blank(), "failed", "exit", "again")
    result, ctrl = _budget_run(tmp_path, [claim] * 3 + receipt + [conflict], [60, 60])
    assert not result.success and not result.claims
    assert ctrl.clicks == [UI_COORDS_1080P["claim3"]]
    assert ctrl.saved_tags


def test_claim_button_stalls_without_resubmission(tmp_path):
    result, ctrl = _budget_run(tmp_path, [_make_claim3_frame(red_cost=False)], [80] * 2)
    assert not result.success and not result.claims
    assert ctrl.clicks == [UI_COORDS_1080P["claim3"]]


def test_three_paid_rounds_confirmed_then_exit(tmp_path):
    claim = _make_claim3_frame(red_cost=False)
    receipt = _paste(_blank(), "done", "exit", "again")
    menu = _make_daily_menu_frame([3] * 7, highlighted=6)
    result, ctrl = _budget_run(
        tmp_path,
        [menu] * 3 + ([claim] * 3 + [receipt] * 2) * 3,
        [100, 100, 100, 100, 80, 80, 60, 60],
    )
    assert result.claims == 3 and result.success
    assert ctrl.clicks == [
        UI_COORDS_1080P[name]
        for name in (
            "daily_start",
            "claim3",
            "retry_claim",
            "claim3",
            "retry_claim",
            "claim3",
            "exit",
        )
    ]


@pytest.mark.parametrize("screen,button", [("paused", "pause_quit"), ("endrun", "endrun_ok")])
def test_fast_quit_static_frames_never_repeat(tmp_path, screen, button):
    frame = _paste(_blank(), screen)
    ctrl = FakeFrameController(lambda _: frame, tmp_path)
    runner = CoffeeShopRunner(ctrl, sleep_fn=lambda _: None)
    state = _State(stage="play", quitting=True)
    for _ in range(3):
        runner._step_fast_quit(frame, state)
    assert ctrl.clicks == [UI_COORDS_1080P[button]]


@pytest.mark.parametrize(
    "markers,target", [(("failed", "again"), "retry_fail"), (("reset",), "reset_ok")]
)
def test_stale_retry_or_reset_waits_for_new_gameplay(tmp_path, markers, target):
    start = _paste(_blank(), "beans")
    frozen = _paste(_blank(), *markers)
    menu = _make_daily_menu_frame([3] * 7, highlighted=6)
    result, ctrl = _budget_run(tmp_path, [menu] * 3 + [start, frozen], [80, 80])
    assert not result.success
    assert ctrl.clicks == [UI_COORDS_1080P["daily_start"], UI_COORDS_1080P[target]]


def test_quit_does_not_send_escape_on_unknown_screen(tmp_path):
    ctrl = FakeFrameController(lambda _: _blank(), tmp_path)
    runner = CoffeeShopRunner(ctrl, sleep_fn=lambda _: None)
    state = _State(stage="play", quitting=True)
    runner._step_fast_quit(_blank(), state)
    assert not ctrl.keys
    for _ in range(3):
        runner._step_fast_quit(_paste(_blank(), "beans"), state)
    assert ctrl.keys == [VK_ESCAPE]


@pytest.mark.parametrize(
    "markers,target", [(("done", "rating"), "peak_continue"), (("daily",), "peak_tab")]
)
def test_stuck_peak_screen_times_out_after_one_click(tmp_path, markers, target):
    frame = _paste(_blank(), *markers)
    clock = FakeClock()
    ctrl = FakeFrameController(lambda _: frame, tmp_path)
    result = CoffeeShopRunner(
        ctrl, mode="peak", stall_timeout_sec=2, sleep_fn=clock.sleep, monotonic_fn=clock.monotonic
    ).run()
    assert not result.success and "超时" in result.stop_reason
    assert ctrl.clicks == [UI_COORDS_1080P[target]]


def test_mixed_failure_and_playing_frame_must_not_retry(tmp_path):
    mixed = _paste(_blank(), "failed", "again", "beans")
    result, ctrl = _budget_run(tmp_path, [mixed], [])
    assert not result.success and not ctrl.clicks


def test_unconfirmed_tile_does_not_repeat_click(tmp_path):
    result, ctrl = _budget_run(tmp_path, [_make_play_frame(0, 0, selected=False)], [])
    assert not result.success
    assert ctrl.clicks == [tile_center_1080p(0)]


def test_menu_stays_on_unselected_level_without_reclick(tmp_path):
    menu = _make_daily_menu_frame([3] * 7, highlighted=2)
    result, ctrl = _budget_run(tmp_path, [menu], [])
    assert not result.success
    assert ctrl.clicks == [(230, round(248 + 6 * 106.67))]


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


def test_red_claim_cost_taps_skip_exit_without_clicking_claim(tmp_path: Path) -> None:
    red_claim_frame = _make_claim3_frame(red_cost=True)
    clock = FakeClock()
    ctrl = FakeFrameController(lambda _: red_claim_frame, tmp_path)

    summary = CoffeeShopRunner(
        ctrl, mode="fast", sleep_fn=clock.sleep, monotonic_fn=clock.monotonic
    ).run()

    assert ctrl.clicks == [UI_COORDS_1080P["skip_exit"]]
    assert UI_COORDS_1080P["claim3"] not in ctrl.clicks
    assert summary.claims == 0
    assert "红色" in summary.stop_reason
    assert summary.debug_frame is not None and summary.debug_frame.is_file()
    assert ctrl.saved_tags[0][0] == "coffee_stamina_red"


def test_pre_start_non_highlighted_auto_select_and_red_cost_skip(tmp_path: Path) -> None:
    clock = FakeClock()
    level6_coord = (230, round(248 + 6 * 106.67))
    state = {"highlighted": 2, "select_clicks": 0}

    def on_click(x: int, y: int) -> None:
        if (x, y) == level6_coord:
            state["select_clicks"] += 1

    def provider(controller: FakeFrameController) -> np.ndarray:
        if state["select_clicks"] and controller.screencap_calls >= 5:
            state["highlighted"] = 6
        is_red = state["highlighted"] == 6
        return _make_daily_menu_frame(
            [3] * 7, highlighted=state["highlighted"], red_stage_cost=is_red
        )

    ctrl = FakeFrameController(provider, tmp_path, on_click=on_click)
    summary = CoffeeShopRunner(
        ctrl, mode="fast", sleep_fn=clock.sleep, monotonic_fn=clock.monotonic
    ).run()

    assert ctrl.clicks == [level6_coord]
    assert UI_COORDS_1080P["daily_start"] not in ctrl.clicks
    assert summary.rounds == 0
    assert summary.claims == 0
    assert "跳过咖啡经营" in summary.stop_reason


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


@pytest.mark.parametrize("cups", [1, 3, FAST_CUPS, 15])
def test_fast_mode_state_transition_make_cups_quit_claim_retry(tmp_path: Path, cups: int) -> None:
    """Verify fast cycle: menu -> cups -> ESC quit -> claim -> retry -> red stop."""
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
        if vk == VK_ESCAPE and sim["screen"] == "play" and sim["cups_done"] == cups:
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
            return _paste(_blank(), "done", "exit", "again")
        return _make_claim3_frame(red_cost=True)

    ctrl = FakeFrameController(provider, tmp_path, on_click=on_click, on_key=on_key)
    summary = CoffeeShopRunner(
        ctrl,
        mode="fast",
        sleep_fn=clock.sleep,
        monotonic_fn=clock.monotonic,
        read_balance=lambda frame, page: 40,
        fast_cups=cups,
    ).run()

    assert summary.mode == "fast"
    assert summary.claims == 1
    assert summary.rounds == 2
    assert VK_ESCAPE in ctrl.keys
    assert UI_COORDS_1080P["pause_quit"] in ctrl.clicks
    assert UI_COORDS_1080P["endrun_ok"] in ctrl.clicks
    assert UI_COORDS_1080P["claim3"] in ctrl.clicks
    assert UI_COORDS_1080P["retry_claim"] in ctrl.clicks
    assert ctrl.clicks[-1] == UI_COORDS_1080P["skip_exit"]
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
        return _paste(_blank(), "done", "exit", "again")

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
                success=True,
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


def test_reset_does_not_complete_a_submitted_cup(tmp_path):
    clock = FakeClock()
    ctrl = FakeFrameController(lambda _: _blank(), tmp_path)
    runner = CoffeeShopRunner(ctrl, fast_cups=1, sleep_fn=clock.sleep, monotonic_fn=clock.monotonic)
    st = _State(stage="play", submitted_step=1)
    runner._step_play(_paste(_blank(), "reset"), st)
    runner._step_play(_make_play_frame(0, 0, selected=False), st)
    assert st.cups == 0 and not st.quitting
