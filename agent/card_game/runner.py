# Derived from Gloaming02/silverpalace-auto (MIT License, Copyright (c) 2026 Gloaming02)
"""Campaign, settlement, reward, shop, and turn runner for Silver Palace card game."""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from agent.card_game.advise import PAIR_HAND_TYPES, MatchState, choose_turn_action
from agent.card_game.market import (
    MAX_VALID_PRICE,
    ShopDecision,
    ShopOffer,
    decide_shop_purchase,
    known_offer,
)
from agent.card_game.recog import recognize_hand_with_ocr
from agent.card_game.scoring import BASE_HAND_SCORES, select_safe_settlement_action
from agent.card_game.selection import select_cards
from agent.card_game.shop_reading import (
    compute_coin_amount_roi,
    find_silver_coin_center_x,
    read_clues,
    read_price,
)
from agent.core.controller_io import FrameController
from agent.core.logging_utils import create_logger

OcrFunc = Callable[[np.ndarray, tuple[int, int, int, int]], list[str]]

FULL_SCREEN_ROI: tuple[int, int, int, int] = (0, 0, 1920, 1080)
MY_SCORE_ROI: tuple[int, int, int, int] = (1576, 137, 1656, 177)
OPP_SCORE_ROI: tuple[int, int, int, int] = (1803, 137, 1900, 177)
MONEY_ROI: tuple[int, int, int, int] = (330, 38, 430, 92)
KNOWER_COUNT_ROI: tuple[int, int, int, int] = (140, 260, 420, 340)

FIXED_BUTTONS_1080P: dict[str, tuple[int, int]] = {
    "挑战": (1680, 950),
    "开始竞秘": (1666, 986),
    "右箭头": (1844, 530),
    "结算": (699, 969),
    "跳过": (706, 989),
    "重新挑战": (1214, 989),
    "退出": (706, 989),
    "领取奖励": (1214, 989),
    "取消": (788, 763),
    "继续": (960, 955),
    "暂停继续": (115, 735),
    "出牌": (1227, 692),
    "弃牌": (692, 692),
    "重置": (960, 692),
    "更换": (748, 967),
    "下一回合": (1203, 967),
    "回合横幅": (960, 955),
    "胜利跳过": (960, 250),
}
SHOP_SLOTS_1080P: tuple[tuple[int, int], ...] = (
    (857, 476),
    (1397, 476),
    (857, 698),
    (1397, 698),
)
STAMINA_POPUP_KEYWORDS: tuple[str, ...] = (
    "空闲行程不足",
    "空闲行程补充",
    "行程不足",
    "购买铁币",
    "铁币不足",
)


@dataclass(frozen=True, slots=True)
class CardRunResult:
    """Structured outcome returned when `CardGameRunner` finishes or stops safely."""

    ok: bool
    stop_reason: str
    message: str
    wins: int
    losses: int
    consecutive_losses: int
    claiming_disabled: bool
    debug_frame_path: Path | None = None


def _compact_ocr(lines: Sequence[str]) -> str:
    return "|".join(re.sub(r"\s+", "", line).replace("／", "/") for line in lines if line)


def _extract_int(lines: Sequence[str]) -> int | None:
    digits = re.sub(r"\D", "", "".join(lines))
    return int(digits) if digits else None


def _parse_stamina(text: str) -> int | None:
    match = re.search(r"(?<!\d)(\d{1,3})/300(?!\d)", text)
    return int(match.group(1)) if match and int(match.group(1)) <= 300 else None


class CardGameRunner:
    """Safe state-machine runner for 竞秘·红藤秘弈 driven by FrameController + OCR."""

    def __init__(
        self,
        controller: FrameController,
        ocr_fn: OcrFunc,
        *,
        auto_claim: bool = True,
        strategy: str = "standard",
        max_losses: int = 5,
        stall_timeout_sec: float = 45.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        monotonic_fn: Callable[[], float] = time.monotonic,
        max_unrecognized_frames: int = 15,
        max_character_hops: int = 8,
    ) -> None:
        self._controller = controller
        self._ocr_fn = ocr_fn
        self._auto_claim = bool(auto_claim)
        self._strategy = strategy if strategy in ("standard", "kurati_flush") else "standard"
        self._max_losses = max(1, int(max_losses))
        self._stall_timeout_sec = max(1.0, float(stall_timeout_sec))
        self._sleep = sleep_fn
        self._monotonic = monotonic_fn
        self._max_unrecognized = max(1, int(max_unrecognized_frames))
        self._max_character_hops = max(1, int(max_character_hops))
        self._logger = create_logger("maa_sp.card_game")

        self._state = MatchState()
        self._moon_feather = False
        self._no_face = False
        self._wins = 0
        self._losses = 0
        self._consecutive_losses = 0
        self._claiming_disabled = not self._auto_claim
        self._claim_attempted = False
        self._last_outcome: str | None = None
        self._rewarded_round: int | None = None
        self._shop_rerolls = 0
        self._shop_refresh_round: int | None = None
        self._pending_refresh_before_money: int | None = None
        self._match_settled = False
        self._skip_clicked_in_reward = False
        self._selection_reset_attempted = False
        self._character_hops = 0
        self._unrecognized_streak = 0
        self._unrecognized_hand_streak = 0
        self._last_progress = self._monotonic()

    @property
    def state(self) -> MatchState:
        return self._state

    @property
    def claiming_disabled(self) -> bool:
        return self._claiming_disabled

    def _result(
        self, ok: bool, reason: str, message: str, debug_path: Path | None = None
    ) -> CardRunResult:
        return CardRunResult(
            ok,
            reason,
            message,
            self._wins,
            self._losses,
            self._consecutive_losses,
            self._claiming_disabled,
            debug_path,
        )

    def _reset_match_state(self) -> None:
        self._state = MatchState(moon_feather=self._moon_feather, no_face=self._no_face)
        self._rewarded_round = None
        self._shop_rerolls = 0
        self._shop_refresh_round = None
        self._pending_refresh_before_money = None
        self._match_settled = False
        self._skip_clicked_in_reward = False
        self._selection_reset_attempted = False
        self._unrecognized_hand_streak = 0

    def _click_btn(self, button_name: str) -> None:
        self._controller.click_1080p(*FIXED_BUTTONS_1080P[button_name])
        self._unrecognized_streak = 0
        self._last_progress = self._monotonic()

    def _stop_with_frame(
        self, frame: np.ndarray, tag: str, reason: str, message: str, *, ok: bool = False
    ) -> CardRunResult:
        path = self._controller.save_debug_frame(frame, tag)
        self._logger.warning("%s（已保存截图: %s）", message, path.name)
        return self._result(ok, reason, message, path)

    def _record_loss(self, frame: np.ndarray) -> CardRunResult | None:
        self._last_outcome = "loss"
        self._losses += 1
        self._consecutive_losses += 1
        if self._consecutive_losses >= self._max_losses:
            return self._stop_with_frame(
                frame,
                "card_max_losses",
                "max_losses_reached",
                f"连续失败达到 {self._consecutive_losses} 次，已安全停止",
            )
        return None

    def _handle_stamina_popup(self, frame: np.ndarray, text: str) -> CardRunResult:
        self._claiming_disabled = True
        self._auto_claim = False
        if "取消" in text:
            self._click_btn("取消")
            msg = "检测到空闲行程不足/补充弹窗，已仅点击「取消」并禁用领奖安全停止"
            self._logger.warning(msg)
            return self._result(True, "stamina_insufficient_cancelled", msg)
        return self._stop_with_frame(
            frame,
            "card_stamina_popup_no_cancel",
            "stamina_popup_no_cancel",
            "检测到行程补充弹窗但未识别到「取消」按钮，拒绝盲点并停止",
        )

    def _handle_settlement(self, frame: np.ndarray, text: str) -> CardRunResult | None:
        candidates = [opt for opt in ("红藤尽头", "结算") if opt in text]
        try:
            chosen = select_safe_settlement_action(candidates)
        except ValueError as exc:
            return self._stop_with_frame(
                frame, "card_settlement_unsafe", "settlement_unsafe", str(exc)
            )
        self._logger.info("结算页安全门禁放行，点击「%s」", chosen)
        if not self._match_settled:
            self._wins += 1
            self._consecutive_losses = 0
            self._last_outcome = "win"
            self._match_settled = True
        self._click_btn(chosen)
        return None

    def _handle_reward_or_loss(self, frame: np.ndarray, text: str) -> CardRunResult | None:
        if "获得道具" in text:
            coin_x = find_silver_coin_center_x(frame)
            if coin_x is not None:
                coin_roi = compute_coin_amount_roi(coin_x)
                coin_amount = _extract_int(self._ocr_fn(frame, coin_roi))
                if coin_amount is not None:
                    self._logger.info("结算页动态定位银币数量：%d（cx=%d）", coin_amount, coin_x)
        if "领取奖励" in text:
            lost = "失败" in text or (
                "重新挑战" in text and "跳过" not in text and self._last_outcome != "win"
            )
            if lost and (stop := self._record_loss(frame)):
                return stop
            if (stamina := _parse_stamina(text)) is not None and stamina < 5:
                self._claiming_disabled = True
                self._auto_claim = False
                self._logger.info("空闲行程仅剩 %d，自动关闭领奖以避免触发补充", stamina)
            if self._auto_claim and not self._claiming_disabled and not self._claim_attempted:
                self._claim_attempted = True
                self._click_btn("领取奖励")
                return None
            if lost:
                if "重新挑战" not in text:
                    return self._stop_with_frame(
                        frame, "card_loss_no_retry", "unrecognized_screen", "失败页未找到重新挑战"
                    )
                self._reset_match_state()
                self._claim_attempted = False
                self._click_btn("重新挑战")
                return None
            if "跳过" not in text:
                return self._stop_with_frame(
                    frame, "card_reward_no_skip", "unrecognized_screen", "领奖页未找到跳过按钮"
                )
            self._skip_clicked_in_reward = True
            self._click_btn("跳过")
            return None

        if "竞秘失败" in text:
            if stop := self._record_loss(frame):
                return stop
            if "重新挑战" not in text:
                return self._stop_with_frame(
                    frame, "card_loss_unknown", "unrecognized_screen", "竞秘失败页未找到重新挑战"
                )
            self._reset_match_state()
            self._claim_attempted = False
            self._click_btn("重新挑战")
            return None

        self._claim_attempted = False
        target = "重新挑战" if self._last_outcome == "loss" else "退出"
        if target == "退出" and self._skip_clicked_in_reward:
            # Avoid double-clicking the shared (706, 989) button on a lingering transition frame.
            self._skip_clicked_in_reward = False
            self._sleep(0.25)
            return None
        if target == "重新挑战":
            self._reset_match_state()
        self._click_btn(target)
        return None

    def _handle_character_page(self, frame: np.ndarray, text: str) -> CardRunResult | None:
        if "未解锁" in text or "解锁条件" in text:
            return self._stop_with_frame(
                frame,
                "card_character_locked",
                "character_locked",
                "检测到下一个角色未解锁，全部可挑战角色已完成并安全停止",
                ok=True,
            )
        if re.search(r"已通.?3/3", text):
            self._character_hops += 1
            if self._character_hops > self._max_character_hops:
                return self._stop_with_frame(
                    frame,
                    "card_character_hop_limit",
                    "unrecognized_screen",
                    "切换角色超过上限，停止",
                )
            self._click_btn("右箭头")
            return None
        self._character_hops = 0
        self._moon_feather = "库拉蒂" in text or ("26张月亮" in text and "26张羽毛" in text)
        self._no_face = "没有人物" in text
        self._reset_match_state()
        self._click_btn("挑战")
        return None

    def _read_knower_count(self, frame: np.ndarray, text: str) -> re.Match[str] | None:
        """Read 知情者X/Y; if full-screen OCR misses it, zoom 2x on the counter ROI."""
        match = re.search(r"知情者(\d+)/(\d+)", text)
        if match:
            return match
        x0, y0, x1, y1 = KNOWER_COUNT_ROI
        crop = frame[y0:y1, x0:x1]
        if crop.size == 0:
            return None
        zoomed = cv2.resize(crop, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        z_text = _compact_ocr(self._ocr_fn(zoomed, (0, 0, zoomed.shape[1], zoomed.shape[0])))
        return re.search(r"知情者(\d+)/(\d+)", z_text)

    def _read_shop_offers(self, frame: np.ndarray) -> list[ShopOffer]:
        offers: list[ShopOffer] = []
        seen_sigs: set[tuple[str, str]] = set()
        for idx, (x, y) in enumerate(SHOP_SLOTS_1080P):
            title = re.sub(
                r"[^一-鿿]", "", "".join(self._ocr_fn(frame, (x - 270, y - 185, x - 145, y - 150)))
            )
            if not title:
                continue
            desc = "".join(self._ocr_fn(frame, (x - 294, y - 150, x + 80, y - 42)))
            # Guard against popup/tooltip bleed producing duplicate (title, desc) across any slots.
            if (title, desc) in seen_sigs:
                self._sleep(0.15)
                retry_frame = self._controller.screencap_1080p()
                r_title = re.sub(
                    r"[^一-鿿]",
                    "",
                    "".join(self._ocr_fn(retry_frame, (x - 270, y - 185, x - 145, y - 150))),
                )
                r_desc = "".join(self._ocr_fn(retry_frame, (x - 294, y - 150, x + 80, y - 42)))
                if not r_title or (r_title, r_desc) in seen_sigs:
                    return []
                title, desc = r_title, r_desc
                frame = retry_frame
            seen_sigs.add((title, desc))
            price = read_price(self._ocr_fn(frame, (x - 60, y - 16, x + 30, y + 16)))
            if price is None or not 1 <= price <= MAX_VALID_PRICE:
                return []
            offers.append(ShopOffer(title, price, desc, idx, (x, y)))
        return offers

    def _handle_shop(self, frame: np.ndarray, text: str) -> CardRunResult | None:
        if self._shop_refresh_round != self._state.round_index:
            self._shop_refresh_round = self._state.round_index
            self._shop_rerolls = 0
            self._pending_refresh_before_money = None
        money = read_clues(self._ocr_fn(frame, MONEY_ROI))
        if money is None:
            return self._stop_with_frame(
                frame, "card_shop_balance", "shop_balance_unknown", "商店线索余额不明确，已停止"
            )
        if self._pending_refresh_before_money is not None:
            if money < self._pending_refresh_before_money:
                self._shop_rerolls += 1
                self._pending_refresh_before_money = None
            else:
                self._pending_refresh_before_money = None
                return self._stop_with_frame(
                    frame,
                    "card_shop_receipt",
                    "shop_unconfirmed",
                    "上次刷新扣款仍未确认，停止操作",
                )
        count_match = self._read_knower_count(frame, text)
        if count_match:
            occupied, capacity = map(int, count_match.groups())
            if (
                occupied != len(self._state.knowers)
                or not 0 <= occupied <= capacity
                or capacity == 0
            ):
                return self._stop_with_frame(
                    frame,
                    "card_shop_slots",
                    "shop_slots_unknown",
                    "知情者数量与记录不一致，停止操作",
                )
            self._state.max_slots = capacity
        offers = self._read_shop_offers(frame)
        if not offers or any(not known_offer(item.name) for item in offers):
            return self._stop_with_frame(
                frame, "card_shop_price", "shop_price_unknown", "商店商品或标价不明确，停止操作"
            )
        decision = decide_shop_purchase(
            offers,
            money,
            self._state,
            strategy=self._strategy,
            reroll_count=self._shop_rerolls,
            count_known=count_match is not None,
        )
        buying = decision.action == "buy" and decision.offer is not None
        refreshing = decision.action == "reroll" and "更换" in text
        if not buying and not refreshing:
            self._shop_rerolls = 0
            self._pending_refresh_before_money = None
            self._click_btn("下一回合")
            return None

        frame = self._controller.screencap_1080p()
        current = _compact_ocr(self._ocr_fn(frame, FULL_SCREEN_ROI))
        if any(word in current for word in STAMINA_POPUP_KEYWORDS):
            return self._handle_stamina_popup(frame, current)
        fresh_count = self._read_knower_count(frame, current) if count_match else None
        if (
            "桌边服务" not in current
            or "下一回合" not in current
            or (refreshing and "更换" not in current)
            or (
                count_match
                and (fresh_count is None or fresh_count.groups() != count_match.groups())
            )
            or read_clues(self._ocr_fn(frame, MONEY_ROI)) != money
            or self._read_shop_offers(frame) != offers
        ):
            return self._stop_with_frame(
                frame, "card_shop_changed", "shop_changed", "购买前商店内容变化，已停止"
            )
        offer = decision.offer
        if buying:
            self._controller.click_1080p(*offer.position)
        else:
            # Record pre-click balance so a retry confirms deduction instead of double-paying.
            self._pending_refresh_before_money = money
            self._click_btn("更换")
        deadline = self._monotonic() + 4
        previous = None
        while self._monotonic() < deadline:
            frame = self._controller.screencap_1080p()
            receipt = _compact_ocr(self._ocr_fn(frame, FULL_SCREEN_ROI))
            if any(word in receipt for word in STAMINA_POPUP_KEYWORDS):
                return self._handle_stamina_popup(frame, receipt)
            if "桌边服务" not in receipt or "下一回合" not in receipt:
                break
            balance = read_clues(self._ocr_fn(frame, MONEY_ROI))
            if balance is None or balance > money:
                break
            if balance < money:
                if buying and balance != money - offer.price:
                    break
                if previous == balance:
                    if buying:
                        self._record_purchase(decision)
                        return None
                    updated = self._read_shop_offers(frame)
                    if updated and updated != offers:
                        self._shop_rerolls += 1
                        self._pending_refresh_before_money = None
                        return None
            previous = balance
            self._sleep(0.1)
        return self._stop_with_frame(
            frame, "card_shop_receipt", "shop_unconfirmed", "商店扣费或刷新未确认，停止操作"
        )

    def _record_purchase(self, decision: ShopDecision) -> None:
        if decision.knower_state is not None:
            self._state.knowers.append(decision.knower_state)
        elif decision.lager_upgrade is not None:
            ht, add_b, add_r = decision.lager_upgrade
            cur_b, cur_r = self._state.levels.get(ht, BASE_HAND_SCORES[ht])
            self._state.levels[ht] = (cur_b + add_b, cur_r + add_r)
        self._unrecognized_streak = 0
        self._last_progress = self._monotonic()
        self._logger.info("商店购入: %s（%s）", decision.offer.name, decision.reason)

    def _handle_match_turn(self, frame: np.ndarray, text: str) -> CardRunResult | None:
        if m := re.search(r"回合(\d+)/(\d+)", text):
            rnd, total = int(m.group(1)), int(m.group(2))
            if rnd != self._state.round_index:
                self._state.round_index, self._state.total_rounds = rnd, total
                self._state.seen_cards.clear()
        if m := re.search(r"出牌\D*(\d+)", text):
            self._state.plays_left = max(0, int(m.group(1)))
        if m := re.search(r"弃牌\D*(\d+)", text):
            self._state.discards_left = max(0, int(m.group(1)))
        if (me := _extract_int(self._ocr_fn(frame, MY_SCORE_ROI))) is not None:
            self._state.current_score = me
        if (opp := _extract_int(self._ocr_fn(frame, OPP_SCORE_ROI))) is not None:
            self._state.target_score = opp

        recognized = recognize_hand_with_ocr(frame, self._ocr_fn)
        if not recognized or any(item.card is None for item in recognized):
            self._unrecognized_hand_streak += 1
            if self._unrecognized_hand_streak >= self._max_unrecognized:
                return self._stop_with_frame(
                    frame,
                    "card_unrecognized_hand",
                    "unrecognized_card",
                    "存在无法识别的手牌，拒绝盲点",
                )
            self._sleep(0.5)
            return None

        self._unrecognized_hand_streak = 0
        cards = [item.card for item in recognized if item.card is not None]
        if self._state.plays_left < 1:
            return self._stop_with_frame(
                frame, "card_no_plays_left", "unrecognized_screen", "剩余出牌次数为 0，安全停止"
            )

        decision = choose_turn_action(cards, self._state, strategy=self._strategy)
        controls = text

        def table_visible(image):
            nonlocal controls
            controls = _compact_ocr(self._ocr_fn(image, FULL_SCREEN_ROI))
            return (
                "出牌" in controls
                and "弃牌" in controls
                and not any(
                    word in controls for word in (*STAMINA_POPUP_KEYWORDS, "暂停", "确认", "取消")
                )
            )

        if (
            any(word in text for word in ("暂停", "确认", "取消"))
            or "出牌" not in text
            or "弃牌" not in text
        ):
            return self._stop_with_frame(
                frame, "card_controls", "controls_unconfirmed", "未确认牌桌操作按钮，停止操作"
            )
        verified, latest = select_cards(
            self._controller,
            self._ocr_fn,
            recognized,
            decision.positions,
            frame,
            self._monotonic,
            self._sleep,
            table_visible,
        )
        if any(word in controls for word in STAMINA_POPUP_KEYWORDS):
            return self._handle_stamina_popup(latest, controls)
        if not verified:
            # Pre-reset before retry: if Reset button is visible and we haven't tried resetting
            # this turn, flatten any residual raised cards once before re-recognizing.
            if "重置" in controls and not self._selection_reset_attempted:
                self._selection_reset_attempted = True
                self._click_btn("重置")
                self._sleep(0.25)
                return None
            return self._stop_with_frame(
                latest, "card_selection", "selection_unconfirmed", "手牌或抬起位置未确认，停止操作"
            )
        self._selection_reset_attempted = False
        button = "出牌" if decision.kind == "play" else "弃牌"
        count_pattern = re.compile(button + r"[（(]?([0-9]{1,2})(?![0-9])")
        count = count_pattern.search(controls)
        before = self._state.plays_left if decision.kind == "play" else self._state.discards_left
        if not count or int(count[1]) != before or before <= 0:
            return self._stop_with_frame(
                latest, "card_count", "controls_unconfirmed", "出牌或弃牌次数不一致，已停止"
            )
        self._click_btn(button)
        deadline = self._monotonic() + 5
        while self._monotonic() < deadline:
            latest = self._controller.screencap_1080p()
            visible = table_visible(latest)
            if any(word in controls for word in STAMINA_POPUP_KEYWORDS):
                return self._handle_stamina_popup(latest, controls)
            if ("胜利奖励" in controls and "秘密线索" in controls) or "竞秘失败" in controls:
                break
            after = count_pattern.search(controls)
            if visible and after and int(after[1]) == before - 1:
                break
            self._sleep(0.1)
        else:
            return self._stop_with_frame(
                latest,
                "card_turn_receipt",
                "turn_unconfirmed",
                button + "后未确认次数减少或胜负，停止操作",
            )

        if decision.kind == "play":
            self._state.plays_left = max(0, self._state.plays_left - 1)
            if decision.hand_type:
                self._state.played_counts[decision.hand_type] = (
                    self._state.played_counts.get(decision.hand_type, 0) + 1
                )
            for k in self._state.knowers:
                if k.name == "双射之冠" and decision.hand_type in PAIR_HAND_TYPES:
                    k.red += 8
                if (
                    k.name == "饱和集"
                    and decision.evaluation
                    and len(decision.evaluation.scoring_cards) == 5
                ):
                    k.red += 4
        else:
            self._state.discards_left = max(0, self._state.discards_left - 1)

        self._state.seen_cards.extend(cards[pos - 1].code for pos in decision.positions)
        return None

    def step_once(self) -> CardRunResult | None:
        """Capture one 1080p frame, classify screen, and execute one safe step."""
        frame = self._controller.screencap_1080p()
        text = _compact_ocr(self._ocr_fn(frame, FULL_SCREEN_ROI))

        if any(w in text for w in STAMINA_POPUP_KEYWORDS) or (
            self._claim_attempted and "补充" in text
        ):
            return self._handle_stamina_popup(frame, text)
        if "暂停中" in text and "继续" in text:
            self._click_btn("暂停继续")
            return None
        if "红藤尽头" in text or (
            "结算" in text
            and "领取奖励" not in text
            and "出牌" not in text
            and "暂停中" not in text
            and "终止并结算" not in text
        ):
            return self._handle_settlement(frame, text)
        if "领取奖励" in text or "竞秘失败" in text or ("重新挑战" in text and "退出" in text):
            return self._handle_reward_or_loss(frame, text)
        if (
            "回合开始" in text or "点击空白处继续" in text or "点击任意处继续" in text
        ) and "出牌" not in text:
            if m := re.search(r"回合(\d+)/(\d+)", text):
                self._state.round_index, self._state.total_rounds = int(m.group(1)), int(m.group(2))
            if m := re.search(r"对手得分\D*(\d+)", text):
                self._state.target_score = int(m.group(1))
            self._click_btn("继续")
            return None
        if "开始竞秘" in text:
            self._reset_match_state()
            self._claim_attempted = False
            self._last_outcome = None
            self._click_btn("开始竞秘")
            return None
        if "挑战" in text or "未解锁" in text or "解锁条件" in text:
            return self._handle_character_page(frame, text)
        if "桌边服务" in text and "下一回合" in text:
            return self._handle_shop(frame, text)
        if "剩余出牌次数" in text or ("胜利奖励" in text and "秘密线索" in text):
            if self._rewarded_round != self._state.round_index:
                for k in self._state.knowers:
                    if k.name == "苦修" and self._state.discards_left >= 3:
                        k.mult = round(k.mult + 0.3, 2)
                self._rewarded_round = self._state.round_index
            self._click_btn("胜利跳过")
            return None
        if ("出牌" in text or "弃牌" in text) and (
            "对方" in text or "火漆" in text or "回合" in text
        ):
            return self._handle_match_turn(frame, text)

        if (
            "%" in text
            or "当信息成为权力" in text
            or (re.search(r"回合\d+/\d+", text) and "出牌" not in text)
        ):
            self._unrecognized_streak = 0
            if self._monotonic() - self._last_progress >= self._stall_timeout_sec:
                return self._stop_with_frame(
                    frame,
                    "card_stall_timeout",
                    "stall_timeout",
                    f"超过 {self._stall_timeout_sec:.0f}s 无进展，停止",
                )
            self._sleep(0.8)
            return None

        self._unrecognized_streak += 1
        if self._monotonic() - self._last_progress >= self._stall_timeout_sec:
            return self._stop_with_frame(
                frame,
                "card_stall_timeout",
                "stall_timeout",
                f"超过 {self._stall_timeout_sec:.0f}s 无进展，停止",
            )
        if self._unrecognized_streak >= self._max_unrecognized:
            return self._stop_with_frame(
                frame,
                "card_unrecognized_screen",
                "unrecognized_screen",
                "连续遇到未识别画面，拒绝盲点并停止",
            )
        self._sleep(0.5)
        return None

    def run(self, *, max_steps: int = 500) -> CardRunResult:
        """Run the card game state machine until a clean completion or safety stop."""
        for _ in range(max_steps):
            if (result := self.step_once()) is not None:
                return result
            if self._monotonic() - self._last_progress >= self._stall_timeout_sec:
                return self._stop_with_frame(
                    self._controller.screencap_1080p(),
                    "card_stall_timeout",
                    "stall_timeout",
                    f"竞秘任务超过 {self._stall_timeout_sec:.0f}s 无有效进展，已安全停止",
                )
        return self._result(
            True, "max_steps_reached", f"已达到最大执行步数上限（{max_steps}），安全结束"
        )
