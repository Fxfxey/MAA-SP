"""Unit tests for card recognition, CardGameRunner safety red lines, and CustomAction."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from agent.card_game.action import (
    CardGameRunLoopAction,
    build_context_ocr_fn,
    resolve_card_action_options,
)
from agent.card_game.advise import KnowerState
from agent.card_game.market import ShopOffer
from agent.card_game.recog import (
    CARD_WIDTH,
    classify_suit_patch,
    detect_card_slots,
    detect_selected_by_lower_edge,
    parse_rank_token,
    recognize_hand_with_ocr,
)
from agent.card_game.runner import (
    FIXED_BUTTONS_1080P,
    FULL_SCREEN_ROI,
    MONEY_ROI,
    MY_SCORE_ROI,
    OPP_SCORE_ROI,
    CardGameRunner,
)
from agent.card_game.selection import select_cards
from agent.card_game.shop_reading import read_clues, read_price

# Representative BGR colors for Silver Palace suit icons (M=gold, R=rose, S=blue snow, F=green)
SUIT_BGR: dict[str, tuple[int, int, int]] = {
    "M": (10, 200, 245),  # Gold / Moon (H~24)
    "R": (20, 20, 230),  # Red / Rose (H~0)
    "S": (240, 150, 20),  # Blue / Snow (H~108)
    "F": (40, 210, 40),  # Green / Feather (H~60)
}


def _blank_1080p() -> np.ndarray:
    return np.zeros((1080, 1920, 3), dtype=np.uint8)


def _make_hand_frame(
    suits: list[str],
    *,
    raised_indices: set[int] | None = None,
    start_x: int = 500,
    base_top: int = 808,
) -> np.ndarray:
    frame = _blank_1080p()
    raised = raised_indices or set()
    for idx, suit in enumerate(suits):
        left = start_x + idx * CARD_WIDTH
        top = base_top - 60 if (idx + 1) in raised else base_top
        # White card body (width=106, height=180)
        frame[top : top + 180, left : left + 106] = 245
        # Paint suit emblem inside [top+50:top+135, left+12:left+98]
        if suit in SUIT_BGR:
            frame[top + 65 : top + 120, left + 25 : left + 85] = SUIT_BGR[suit]
    return frame


class FakeController:
    """In-memory FrameController double recording clicks and saved debug frames."""

    def __init__(self, frames: list[np.ndarray], debug_dir: Path) -> None:
        self._frames = frames
        self._index = 0
        self._debug_dir = debug_dir
        self.clicks: list[tuple[int, int]] = []
        self.saved_tags: list[str] = []

    def screencap_1080p(self) -> np.ndarray:
        frame = self._frames[min(self._index, len(self._frames) - 1)]
        self._index += 1
        return frame

    def click_1080p(self, x: int, y: int) -> None:
        self.clicks.append((x, y))

    def move_1080p(self, x: int, y: int) -> None:
        return None

    def swipe_1080p(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
        return None

    def click_key(self, vk_code: int) -> None:
        return None

    def long_press_key(self, vk_code: int, duration_ms: int) -> None:
        return None

    def save_debug_frame(self, frame_1080p: np.ndarray, tag: str) -> Path:
        self.saved_tags.append(tag)
        self._debug_dir.mkdir(parents=True, exist_ok=True)
        out = self._debug_dir / f"{len(self.saved_tags)}_{tag}.png"
        out.write_bytes(b"PNG")
        return out


# ---- Recognition tests ----


def test_hsv_suit_classification_all_four_suits_and_unknown() -> None:
    for suit, bgr in SUIT_BGR.items():
        patch = np.full((85, 86, 3), bgr, dtype=np.uint8)
        res = classify_suit_patch(patch)
        assert res.suit == suit
        assert res.confidence >= 0.9

    gray_patch = np.full((85, 86, 3), (128, 128, 128), dtype=np.uint8)
    unknown = classify_suit_patch(gray_patch)
    assert unknown.suit == "?"
    assert unknown.confidence == 0.0


def test_detect_slots_and_recognize_hand_with_ocr() -> None:
    suits = ["M", "R", "S", "F", "M"]
    ranks = ["A", "K", "Q", "10", "9"]
    frame = _make_hand_frame(suits, raised_indices={3})

    slots = detect_card_slots(frame)
    assert len(slots) == 5
    assert [s.selected for s in slots] == [False, False, True, False, False]

    roi_to_rank = {slot.rank_roi: rk for slot, rk in zip(slots, ranks, strict=True)}

    def fake_ocr(_frame: np.ndarray, roi: tuple[int, int, int, int]) -> list[str]:
        return [roi_to_rank[roi]] if roi in roi_to_rank else []

    recognized = recognize_hand_with_ocr(frame, fake_ocr)
    assert [r.card.code for r in recognized if r.card] == ["AM", "KR", "QS", "TF", "9M"]
    assert parse_rank_token(["10"]) == "T"
    assert parse_rank_token(["I0"]) == "T"

    # Lower-edge selection check against unraised baseline
    flat_frame = _make_hand_frame(suits)
    baseline = detect_card_slots(flat_frame)
    raised_frame = _make_hand_frame(suits, raised_indices={2, 4})
    assert detect_selected_by_lower_edge(raised_frame, baseline) == {2, 4}


# ---- Safety Red Line #1: Settlement NEVER picks 红藤尽头 ----


def test_red_line_settlement_always_picks_settle_never_red_vine_end(tmp_path: Path) -> None:
    ctrl = FakeController([_blank_1080p()], tmp_path)

    def ocr(_frame: np.ndarray, roi: tuple[int, int, int, int]) -> list[str]:
        if roi == FULL_SCREEN_ROI:
            return ["红藤尽头", "结算"]
        return []

    runner = CardGameRunner(ctrl, ocr, sleep_fn=lambda _: None)
    assert runner.step_once() is None
    assert ctrl.clicks == [FIXED_BUTTONS_1080P["结算"]]
    assert ctrl.saved_tags == []


def test_red_line_settlement_without_safe_option_stops_without_clicking(tmp_path: Path) -> None:
    ctrl = FakeController([_blank_1080p()], tmp_path)

    def ocr(_frame: np.ndarray, roi: tuple[int, int, int, int]) -> list[str]:
        return ["红藤尽头"] if roi == FULL_SCREEN_ROI else []

    runner = CardGameRunner(ctrl, ocr, sleep_fn=lambda _: None)
    result = runner.run(max_steps=5)
    assert result.ok is False
    assert result.stop_reason == "settlement_unsafe"
    assert ctrl.clicks == []
    assert ctrl.saved_tags == ["card_settlement_unsafe"]
    assert result.debug_frame_path is not None


# ---- Safety Red Line #2: 空闲行程不足 / 空闲行程补充 ONLY clicks 取消 ----


def test_red_line_stamina_insufficient_clicks_only_cancel_and_stops(tmp_path: Path) -> None:
    screens = [
        ["领取奖励", "跳过", "20/300"],
        ["空闲行程不足", "取消", "确认"],
    ]
    step = {"i": 0}
    ctrl = FakeController([_blank_1080p(), _blank_1080p()], tmp_path)

    def ocr(_frame: np.ndarray, roi: tuple[int, int, int, int]) -> list[str]:
        if roi != FULL_SCREEN_ROI:
            return []
        idx = min(step["i"], len(screens) - 1)
        step["i"] += 1
        return screens[idx]

    runner = CardGameRunner(ctrl, ocr, auto_claim=True, sleep_fn=lambda _: None)
    result = runner.run(max_steps=10)
    assert result.ok is True
    assert result.stop_reason == "stamina_insufficient_cancelled"
    assert result.claiming_disabled is True
    assert runner.claiming_disabled is True
    assert ctrl.clicks == [FIXED_BUTTONS_1080P["领取奖励"], FIXED_BUTTONS_1080P["取消"]]


def test_red_line_stamina_refill_popup_without_cancel_never_clicks_confirm(tmp_path: Path) -> None:
    ctrl = FakeController([_blank_1080p()], tmp_path)

    def ocr(_frame: np.ndarray, roi: tuple[int, int, int, int]) -> list[str]:
        return ["空闲行程补充", "确认"] if roi == FULL_SCREEN_ROI else []

    runner = CardGameRunner(ctrl, ocr, auto_claim=True, sleep_fn=lambda _: None)
    result = runner.run(max_steps=5)
    assert result.ok is False
    assert result.stop_reason == "stamina_popup_no_cancel"
    assert result.claiming_disabled is True
    assert ctrl.clicks == []
    assert ctrl.saved_tags == ["card_stamina_popup_no_cancel"]


# ---- Safety Red Line #3: 5 losses, locked char, unrecognized card/screen, stall ----


def test_red_line_five_consecutive_losses_saves_debug_and_stops(tmp_path: Path) -> None:
    ctrl = FakeController([_blank_1080p()], tmp_path)

    def ocr(_frame: np.ndarray, roi: tuple[int, int, int, int]) -> list[str]:
        return ["竞秘失败", "重新挑战"] if roi == FULL_SCREEN_ROI else []

    runner = CardGameRunner(ctrl, ocr, auto_claim=False, max_losses=5, sleep_fn=lambda _: None)
    result = runner.run(max_steps=20)
    assert result.ok is False
    assert result.stop_reason == "max_losses_reached"
    assert result.losses == 5
    assert result.consecutive_losses == 5
    # Clicked 重新挑战 on losses 1..4, stopped WITHOUT clicking on loss 5
    assert ctrl.clicks == [FIXED_BUTTONS_1080P["重新挑战"]] * 4
    assert ctrl.saved_tags == ["card_max_losses"]


def test_red_line_locked_next_character_saves_debug_and_stops(tmp_path: Path) -> None:
    screens = [
        ["挑战", "已通关3/3"],
        ["未解锁", "解锁条件：通关上一角色"],
    ]
    idx = {"n": 0}
    ctrl = FakeController([_blank_1080p(), _blank_1080p()], tmp_path)

    def ocr(_frame: np.ndarray, roi: tuple[int, int, int, int]) -> list[str]:
        if roi != FULL_SCREEN_ROI:
            return []
        out = screens[min(idx["n"], len(screens) - 1)]
        idx["n"] += 1
        return out

    runner = CardGameRunner(ctrl, ocr, sleep_fn=lambda _: None)
    result = runner.run(max_steps=10)
    assert result.ok is True
    assert result.stop_reason == "character_locked"
    assert ctrl.clicks == [FIXED_BUTTONS_1080P["右箭头"]]
    assert ctrl.saved_tags == ["card_character_locked"]


def test_red_line_unrecognized_card_and_screen_and_stall_timeout(tmp_path: Path) -> None:
    # 1) Unrecognized card (blank hand frame on match turn screen)
    ctrl_hand = FakeController([_blank_1080p()], tmp_path)

    def ocr_match(_frame: np.ndarray, roi: tuple[int, int, int, int]) -> list[str]:
        if roi == FULL_SCREEN_ROI:
            return ["回合1/14", "出牌3", "弃牌3", "对方"]
        if roi == MY_SCORE_ROI:
            return ["0"]
        if roi == OPP_SCORE_ROI:
            return ["300"]
        return []

    runner_hand = CardGameRunner(
        ctrl_hand, ocr_match, max_unrecognized_frames=2, sleep_fn=lambda _: None
    )
    res_hand = runner_hand.run(max_steps=10)
    assert res_hand.ok is False
    assert res_hand.stop_reason == "unrecognized_card"
    assert ctrl_hand.clicks == []
    assert ctrl_hand.saved_tags == ["card_unrecognized_hand"]

    # 2) Unrecognized screen
    ctrl_unk = FakeController([_blank_1080p()], tmp_path)
    runner_unk = CardGameRunner(
        ctrl_unk,
        lambda _f, _r: ["完全陌生的界面"],
        max_unrecognized_frames=2,
        sleep_fn=lambda _: None,
    )
    res_unk = runner_unk.run(max_steps=10)
    assert res_unk.ok is False
    assert res_unk.stop_reason == "unrecognized_screen"
    assert ctrl_unk.clicks == []
    assert ctrl_unk.saved_tags == ["card_unrecognized_screen"]

    # 3) Stall timeout
    now = {"t": 100.0}

    def fake_mono() -> float:
        return now["t"]

    def fake_sleep(dt: float) -> None:
        now["t"] += 60.0

    ctrl_stall = FakeController([_blank_1080p()], tmp_path)
    runner_stall = CardGameRunner(
        ctrl_stall,
        lambda _f, _r: ["加载中"],
        stall_timeout_sec=45.0,
        max_unrecognized_frames=10,
        sleep_fn=fake_sleep,
        monotonic_fn=fake_mono,
    )
    res_stall = runner_stall.run(max_steps=10)
    assert res_stall.ok is False
    assert res_stall.stop_reason == "stall_timeout"
    assert ctrl_stall.clicks == []
    assert ctrl_stall.saved_tags == ["card_stall_timeout"]


# ---- End-to-end match turn + shop + kuxiu growth + CustomAction tests ----


def test_runner_plays_hand_grows_kuxiu_and_shops_lager(tmp_path: Path) -> None:
    hand_frame = _make_hand_frame(["M", "M", "M", "M", "M"])
    slots = detect_card_slots(hand_frame)
    ranks = ["A", "K", "Q", "J", "10"]
    roi_ranks = {slot.rank_roi: rk for slot, rk in zip(slots, ranks, strict=True)}

    raised = [_make_hand_frame(["M"] * 5, raised_indices=set(range(1, n + 1))) for n in range(1, 6)]
    for slot, rank in zip(detect_card_slots(raised[-1]), ranks, strict=True):
        roi_ranks[slot.rank_roi] = rank
    frames = [hand_frame, *raised, _blank_1080p(), _blank_1080p()]
    ctrl = FakeController(frames, tmp_path)

    def ocr(_frame: np.ndarray, roi: tuple[int, int, int, int]) -> list[str]:
        if roi == FULL_SCREEN_ROI:
            if FIXED_BUTTONS_1080P["出牌"] not in ctrl.clicks:
                return ["回合1/14", "出牌3", "弃牌3", "对方"]
            if FIXED_BUTTONS_1080P["胜利跳过"] not in ctrl.clicks:
                return ["胜利奖励", "秘密线索"]
            return ["桌边服务", "知情者1/6", "下一回合"]
        if roi == MY_SCORE_ROI:
            return ["0"]
        if roi == OPP_SCORE_ROI:
            return ["500"]
        if roi == MONEY_ROI:
            return ["9" if (857, 476) in ctrl.clicks else "12"]
        if roi in roi_ranks:
            return [roi_ranks[roi]]
        # Shop slot 0 at (857, 476)
        if roi == (857 - 270, 476 - 185, 857 - 145, 476 - 150):
            return ["同心拉格"]
        if roi == (857 - 294, 476 - 150, 857 + 80, 476 - 42):
            return ["提升同族等级，+15传闻 +3可信度"]
        if roi == (857 - 60, 476 - 16, 857 + 30, 476 + 16):
            return ["3"]
        return []

    runner = CardGameRunner(ctrl, ocr, sleep_fn=lambda _: None)
    runner.state.knowers.append(KnowerState(name="苦修", id="kuxiu", mult=1.0))

    # Step 1: Plays royal flush (5 cards) + Play button
    assert runner.step_once() is None
    assert FIXED_BUTTONS_1080P["出牌"] in ctrl.clicks
    assert runner.state.plays_left == 2

    # Step 2: Victory screen grows 苦修 mult (discards_left == 3 >= 3)
    assert runner.step_once() is None
    assert runner.state.knowers[0].mult == 1.3

    # Step 3: Shop buys 同心拉格 at slot 0 (857, 476) and upgrades 同族 level
    assert runner.step_once() is None
    assert (857, 476) in ctrl.clicks
    assert runner.state.levels["同族"] == (65, 9)


def test_custom_action_options_ocr_bridge_and_no_global_controller_cache() -> None:
    class FakeContext:
        def __init__(self) -> None:
            self.reco_calls: list[tuple[str, tuple[int, int], list[int]]] = []
            self.tasker = SimpleNamespace(controller=None)

        def get_node_data(self, name: str) -> dict | None:
            if name == "CardGameEntry":
                return {"attach": {"AutoClaim": False, "Strategy": "kurati_flush"}}
            return None

        def run_recognition(self, entry: str, image: np.ndarray, override: dict) -> object:
            roi = override[entry]["recognition"]["param"]["roi"]
            self.reco_calls.append((entry, (image.shape[1], image.shape[0]), roi))
            return SimpleNamespace(all_results=[SimpleNamespace(text="结算")], best_result=None)

    ctx = FakeContext()
    argv = SimpleNamespace(node_name="CardGameInvokeAgent", custom_action_param="")
    assert resolve_card_action_options(ctx, argv) == (False, "kurati_flush")

    argv_override = SimpleNamespace(
        node_name="CardGameInvokeAgent",
        custom_action_param=json.dumps({"AutoClaim": True, "Strategy": "standard"}),
    )
    assert resolve_card_action_options(ctx, argv_override) == (True, "standard")

    argv_bad_strategy = SimpleNamespace(
        node_name="CardGameInvokeAgent",
        custom_action_param=json.dumps({"Strategy": "unknown_mode"}),
    )
    assert resolve_card_action_options(ctx, argv_bad_strategy) == (False, "standard")

    ocr_fn = build_context_ocr_fn(ctx)
    texts = ocr_fn(_blank_1080p(), (0, 0, 1920, 1080))
    assert texts == ["结算"]
    assert ctx.reco_calls == [("__CardGameInlineOCR", (1280, 720), [0, 0, 1280, 720])]

    # Missing controller returns RunResult(success=False) cleanly without crashing
    action = CardGameRunLoopAction()
    res = action.run(ctx, argv)  # type: ignore[arg-type]
    assert res.success is False

    # End-to-end action run with a fake MaaFramework controller hitting stamina-cancel stop
    class FakeJob:
        succeeded = True

        def wait(self) -> FakeJob:
            return self

    class FakeMaaController:
        def __init__(self) -> None:
            self.cached_image = np.zeros((720, 1280, 3), dtype=np.uint8)
            self.clicked: list[tuple[int, int]] = []

        def post_screencap(self) -> FakeJob:
            return FakeJob()

        def post_click(self, x: int, y: int) -> FakeJob:
            self.clicked.append((x, y))
            return FakeJob()

    fake_maa_ctrl = FakeMaaController()

    class StaminaPopupContext(FakeContext):
        def __init__(self) -> None:
            super().__init__()
            self.tasker = SimpleNamespace(controller=fake_maa_ctrl, stopping=False)

        def run_recognition(self, entry: str, image: np.ndarray, override: dict) -> object:
            return SimpleNamespace(
                all_results=[SimpleNamespace(text="空闲行程不足"), SimpleNamespace(text="取消")],
                best_result=None,
            )

    res_ok = action.run(StaminaPopupContext(), argv)  # type: ignore[arg-type]
    assert res_ok.success is True
    # Cancel button (788, 763) in 1080p scales to (525, 509) in 720p
    assert fake_maa_ctrl.clicked == [(525, 509)]
    stopped = StaminaPopupContext()
    stopped.tasker.stopping = True
    assert not action.run(stopped, argv).success
    assert fake_maa_ctrl.clicked == [(525, 509)]
    # Controller handle is never cached on the action instance
    assert not hasattr(action, "_controller")
    assert not hasattr(action, "controller")

    # Unexpected exception from screencap is logged and returns RunResult(success=False) cleanly
    class FailingScreencapController:
        cached_image = None

        def post_screencap(self) -> FakeJob:
            return FakeJob()

    failing_ctx = FakeContext()
    failing_ctx.tasker = SimpleNamespace(controller=FailingScreencapController(), stopping=False)
    res_err = action.run(failing_ctx, argv)  # type: ignore[arg-type]
    assert res_err.success is False


@pytest.mark.parametrize(
    ("lines", "expected"),
    [
        (["2.0x", "12"], 12),
        (["1.0× 秘密线索：３６"], 36),
        (["线索", "0"], 0),
        (["2.0x"], None),
        (["2", "12"], None),
        (["12/30"], None),
        (["3.5"], None),
    ],
)
def test_shop_clues_exclude_speed_and_conflicting_numbers(lines, expected):
    assert read_clues(lines) == expected
    assert read_price(lines) is None


@pytest.mark.parametrize("after", [["12"], ["8"], ["9", "3"], []])
def test_shop_does_not_repeat_purchase_or_upgrade_without_receipt(tmp_path, monkeypatch, after):
    ctrl = FakeController([_blank_1080p()], tmp_path)

    def ocr(frame, roi):
        if roi == FULL_SCREEN_ROI:
            return ["桌边服务", "下一回合", "知情者0/6"]
        if roi == MONEY_ROI:
            return after if ctrl.clicks else ["2.0x", "12"]
        return []

    clock = iter(range(20))
    runner = CardGameRunner(ctrl, ocr, monotonic_fn=lambda: next(clock), sleep_fn=lambda _: None)
    offer = ShopOffer("同心拉格", 3, position=(857, 476))
    monkeypatch.setattr(runner, "_read_shop_offers", lambda frame: [offer])
    result = runner.step_once()
    assert result and result.stop_reason == "shop_unconfirmed"
    assert ctrl.clicks == [(857, 476)]
    assert not runner.state.levels


@pytest.mark.parametrize(
    ("number", "expected"), [(48, "KS KF JR JS TR 8S 7F 5F"), (71, "AF QR QF TR 9R 6M 6F 5S")]
)
def test_automatic_hand_survives_controller_scaling(number, expected):
    capture = Path(__file__).resolve().parents[2] / f"docs/captures/cap_{number:03}.png"
    if not capture.is_file():
        pytest.skip("Local Redvine captures required")
    frame = cv2.imdecode(np.frombuffer(capture.read_bytes(), dtype=np.uint8), 1)
    small = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
    scaled = cv2.resize(small, (1920, 1080), interpolation=cv2.INTER_CUBIC)
    for image in [frame, scaled]:
        hand = recognize_hand_with_ocr(image, lambda *_: [])
        assert [item.card.code if item.card else None for item in hand] == expected.split()


@pytest.mark.parametrize("stalled", [False, True])
def test_selection_preserves_requested_cards_and_stops_on_missing_receipt(tmp_path, stalled):
    suits = ["M", "R", "S"]
    before = _make_hand_frame(suits, raised_indices={1, 2})
    after = _make_hand_frame(suits, raised_indices={2})
    final = _make_hand_frame(suits, raised_indices={2, 3})
    ctrl = FakeController([before] if stalled else [after, final], tmp_path)

    def read(frame, roi):
        return ["A"]

    cards = recognize_hand_with_ocr(before, read)
    clock = iter(range(20))
    ok, _ = select_cards(
        ctrl, read, cards, (2, 3), before, lambda: next(clock), lambda _: None, lambda _: True
    )
    assert ok is not stalled
    assert [x for x, y in ctrl.clicks] == ([555] if stalled else [555, 775])


@pytest.mark.parametrize("balance", [["2.0x"], ["23"]])
def test_unreadable_shop_never_spends_or_refreshes(tmp_path, balance):
    ctrl = FakeController([_blank_1080p()], tmp_path)

    def read(frame, roi):
        if roi == FULL_SCREEN_ROI:
            return ["桌边服务", "下一回合", "更换"]
        if roi == MONEY_ROI:
            return balance
        return []

    result = CardGameRunner(ctrl, read).step_once()
    assert result and not result.ok
    assert not ctrl.clicks


@pytest.mark.parametrize("interrupt", ["暂停中", "空闲行程补充", "静帧"])
def test_turn_receipt_gates_every_click(tmp_path, interrupt):
    frames = [_make_hand_frame(["M"] * 5, raised_indices=set(range(1, n + 1))) for n in range(6)]
    ctrl = FakeController(frames, tmp_path)
    ranks = {
        slot.rank_roi: rank
        for image in frames
        for slot, rank in zip(detect_card_slots(image), ["A", "K", "Q", "J", "10"], strict=True)
    }

    def read(frame, roi):
        if roi == FULL_SCREEN_ROI:
            lines = ["回合1/14", "出牌(3)", "弃牌(3)", "对方"]
            if ctrl.clicks and interrupt != "静帧":
                lines.extend([interrupt, "取消"])
            return lines
        if roi == MY_SCORE_ROI:
            return ["0"]
        if roi == OPP_SCORE_ROI:
            return ["500"]
        return [ranks[roi]] if roi in ranks else []

    clock = iter(range(100))
    runner = CardGameRunner(ctrl, read, sleep_fn=lambda _: None, monotonic_fn=lambda: next(clock))
    result = runner.step_once()
    assert result
    assert runner.state.plays_left == 3 and not runner.state.seen_cards
    if interrupt == "静帧":
        assert result.stop_reason == "turn_unconfirmed"
        assert ctrl.clicks.count(FIXED_BUTTONS_1080P["出牌"]) == 1
    elif interrupt == "暂停中":
        assert len(ctrl.clicks) == 1 and result.stop_reason == "selection_unconfirmed"
    else:
        assert len(ctrl.clicks) == 2 and ctrl.clicks[-1] == FIXED_BUTTONS_1080P["取消"]


@pytest.mark.parametrize(("name", "slots"), [("未知商品", "0/6"), ("节俭", "6/6")])
def test_unknown_goods_or_conflicting_capacity_block_refresh(tmp_path, monkeypatch, name, slots):
    ctrl = FakeController([_blank_1080p()], tmp_path)

    def read(frame, roi):
        return (
            ["桌边服务", "下一回合", "更换", "知情者" + slots] if roi == FULL_SCREEN_ROI else ["25"]
        )

    runner = CardGameRunner(ctrl, read)
    monkeypatch.setattr(runner, "_read_shop_offers", lambda frame: [ShopOffer(name, 3)])
    result = runner.step_once()
    assert result and not result.ok
    assert not ctrl.clicks
