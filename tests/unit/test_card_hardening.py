from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from agent.card_game.advise import KnowerState, MatchState
from agent.card_game.market import should_reroll
from agent.card_game.recog import extract_rank_glyph, is_two_component_ten
from agent.card_game.runner import FIXED_BUTTONS_1080P, FULL_SCREEN_ROI, MONEY_ROI, CardGameRunner
from agent.card_game.shop_reading import (
    DEFAULT_COIN_AMOUNT_ROI,
    compute_coin_amount_roi,
    find_silver_coin_center_x,
    read_price,
)


class _FakeCtrl:
    def __init__(self, frames: list[np.ndarray], debug_dir: Path) -> None:
        self._frames = frames
        self._idx = 0
        self._debug_dir = debug_dir
        self.clicks: list[tuple[int, int]] = []
        self.saved_tags: list[str] = []

    def screencap_1080p(self) -> np.ndarray:
        frame = self._frames[min(self._idx, len(self._frames) - 1)]
        self._idx += 1
        return frame

    def click_1080p(self, x: int, y: int) -> None:
        self.clicks.append((x, y))

    def save_debug_frame(self, _frame: np.ndarray, tag: str) -> Path:
        self.saved_tags.append(tag)
        self._debug_dir.mkdir(parents=True, exist_ok=True)
        p = self._debug_dir / f"{tag}.png"
        p.write_bytes(b"PNG")
        return p


def test_raised_card_strips_dark_top_border_and_detects_two_component_ten():
    frame = np.full((1080, 1920, 3), 245, dtype=np.uint8)
    left, top = 500, 748
    # Simulate 4px dark background strip at top of rank crop (y = top+6..top+10)
    frame[top + 6 : top + 10, left + 6 : left + 42] = 20
    # Draw '1' (left) and '0' (right) dark ink inside rank crop
    frame[top + 14 : top + 34, left + 10 : left + 14] = 10
    frame[top + 14 : top + 34, left + 19 : left + 33] = 10
    frame[top + 18 : top + 30, left + 23 : left + 29] = 245

    mask = extract_rank_glyph(frame, left, top, selected=True)
    # Top 4 rows should be stripped to 0
    assert int(mask[:4, :].sum()) == 0
    assert is_two_component_ten(mask) is True

    # Single connected 'Q' loop should NOT be classified as two-component '10'
    q_mask = np.zeros((40, 36), dtype=np.uint8)
    cv2.circle(q_mask, (18, 20), 10, 255, 3)
    assert is_two_component_ten(q_mask) is False


def test_read_price_never_treats_missing_as_free():
    assert read_price([]) is None
    assert read_price([""]) is None
    assert read_price(["免费"]) is None
    assert read_price(["免费"], allow_free=True) == 0
    assert read_price(["8"]) == 8


def test_should_reroll_refuses_empty_reroll_when_slots_full():
    full_state = MatchState(
        knowers=[KnowerState(name=f"k{i}") for i in range(6)],
        max_slots=6,
    )
    assert should_reroll(full_state, money=30, reroll_count=0, count_known=True) is False
    open_state = MatchState(knowers=[KnowerState(name="k0")], max_slots=6)
    assert should_reroll(open_state, money=30, reroll_count=0, count_known=True) is True


def test_settlement_dedup_counts_win_once_and_avoids_exit_double_click(tmp_path: Path):
    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    ctrl = _FakeCtrl([blank, blank, blank, blank], tmp_path)
    screens = [
        ["红藤尽头", "结算"],
        ["红藤尽头", "结算"],
        ["领取奖励", "跳过"],
        ["重新挑战", "退出"],
    ]
    idx = {"i": 0}

    def ocr(_frame, roi):
        if roi == FULL_SCREEN_ROI:
            res = screens[min(idx["i"], len(screens) - 1)]
            idx["i"] += 1
            return res
        return []

    runner = CardGameRunner(ctrl, ocr, auto_claim=False, sleep_fn=lambda _: None)
    assert runner.step_once() is None
    assert runner.step_once() is None
    # Two lingering settlement frames must only count 1 win
    assert runner._wins == 1
    # Reward screen clicks "跳过"
    assert runner.step_once() is None
    assert ctrl.clicks[-1] == FIXED_BUTTONS_1080P["跳过"]
    # Immediately following lingering "重新挑战/退出" frame skips double-clicking shared (706, 989)
    clicks_before = len(ctrl.clicks)
    assert runner.step_once() is None
    assert len(ctrl.clicks) == clicks_before


def test_shop_refresh_preserved_across_retry_and_zoom_knower_count(tmp_path: Path):
    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    ctrl = _FakeCtrl([blank, blank], tmp_path)

    def ocr(img, roi):
        if roi == FULL_SCREEN_ROI:
            return ["桌边服务", "下一回合", "更换"]
        if roi == MONEY_ROI:
            return ["16"]
        # Zoomed knower count ROI (2x upscaled crop has width 560, height 160)
        if img.shape[1] == 560 and img.shape[0] == 160:
            return ["知情者2/6"]
        return []

    runner = CardGameRunner(ctrl, ocr, sleep_fn=lambda _: None)
    runner._state.round_index = 2
    runner._state.knowers = [KnowerState(name="a"), KnowerState(name="b")]
    runner._shop_refresh_round = 2
    runner._shop_rerolls = 1
    runner._pending_refresh_before_money = 21

    # On retry, runner sees money == 16 (< 21), confirms refresh (rerolls 1 -> 2),
    # and uses zoomed OCR to read 知情者2/6!
    res = runner.step_once()
    assert runner._shop_rerolls == 2
    assert runner._pending_refresh_before_money is None
    # Stops cleanly at shop_price_unknown because no shop items were mocked
    assert res is not None and res.stop_reason == "shop_price_unknown"


def test_dynamic_coin_amount_roi_tracks_shifted_silver_coin():
    assert compute_coin_amount_roi(None) == DEFAULT_COIN_AMOUNT_ROI
    # Coin shifted left by 160px on a 2-item first-clear screen (cx=800 instead of 960)
    shifted = compute_coin_amount_roi(800)
    assert shifted == (734, 578, 872, 633)

    # Synthetic 1080p frame with a single bright silver coin circle at x=780, y=520
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    cv2.circle(frame, (780, 520), 42, (220, 225, 230), -1)
    detected_x = find_silver_coin_center_x(frame)
    assert detected_x is not None and abs(detected_x - 780) <= 2
