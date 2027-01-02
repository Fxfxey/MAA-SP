# Derived from Gloaming02/silverpalace-auto (MIT License, Copyright (c) 2026 Gloaming02)
"""Pure shop purchase decision engine for Silver Palace card game."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from agent.card_game.advise import KnowerState, MatchState
from agent.card_game.cards_db import get_card_meta, is_destiny_card

KNOWER_WEIGHTS: Mapping[str, int] = {
    "二进之冠": 13,
    "双射之冠": 16,
    "同盟": 12,
    "苦修": 13,
    "节俭": 14,
    "加冕": 13,
    "饱和集": 10,
    "穷途之冠": 12,
    "辐射": 9,
    "同谋": 10,
    "上流阶层": 9,
    "孪生之冠": 11,
    "双子之冠": 8,
    "最后一战": 10,
    "安可": 7,
    "亲与爱": 9,
    "顺与从": 8,
    "跳跃": 7,
    "偶数至上": 6,
    "奇数至上": 6,
    "储君之冠": 8,
    "特权": 9,
    "首秀": 7,
    "默契之冠": 8,
    "血亲之冠": 7,
    "偶合之冠": 7,
    "金月之冠": 7,
    "霜雪之冠": 7,
    "长风之冠": 7,
    "血蔷之冠": 7,
}

KURATI_KNOWER_WEIGHTS: Mapping[str, int] = {
    **KNOWER_WEIGHTS,
    "同盟": 0,
    "霜雪之冠": 0,
    "血蔷之冠": 0,
    "饱和集": 19,
    "亲与爱": 19,
    "血亲之冠": 13,
    "金月之冠": 12,
    "长风之冠": 12,
    "首秀": 11,
    "偶合之冠": 11,
    "特权": 14,
    "储君之冠": 12,
    "最后一战": 15,
    "苦修": 17,
    "节俭": 10,
    "双子之冠": 5,
    "默契之冠": 4,
    "顺与从": 3,
    "二进之冠": 8,
    "双射之冠": 11,
    "穷途之冠": 13,
    "加冕": 14,
    "同谋": 11,
    "孪生之冠": 12,
}

LAGER_UPGRADES: Mapping[str, tuple[str, int, int]] = {
    "孤独拉格": ("散证", 10, 2),
    "完美拉格": ("族中秘闻", 40, 5),
    "四彩拉格": ("四家族", 40, 4),
    "琥珀拉格": ("成对", 15, 2),
    "双料拉格": ("双发", 20, 2),
    "同心拉格": ("同族", 15, 3),
    "五月拉格": ("连环", 30, 3),
    "三花拉格": ("三方", 20, 2),
    "烟熏拉格": ("三二互证", 25, 3),
}

# Maps suit-converting seal names to their target suit (M/R/S/F).
SUIT_CONVERT_SEALS: Mapping[str, str] = {
    "趋光": "M",
    "生息": "R",
    "振翅": "F",
    "结品": "S",
    "结晶": "S",
}

_SUIT_TO_CROWN: Mapping[str, str] = {
    "M": "金月之冠",
    "R": "血蔷之冠",
    "S": "霜雪之冠",
    "F": "长风之冠",
}

_KNOWER_IDS: Mapping[str, str] = {
    "穷途之冠": "qiongtu",
    "同盟": "alliance",
    "辐射": "radiate",
    "苦修": "kuxiu",
}

REROLL_MIN_MONEY: int = 23
REROLL_MAX_TURNS: int = 3
MAX_VALID_PRICE: int = 18
DESTINY_MIN_BASE_WEIGHT: int = 12
DESTINY_MIN_PRIORITY: int = 7


@dataclass(frozen=True, slots=True)
class ShopOffer:
    """Single item offered in the shop UI."""

    name: str
    price: int
    desc: str = ""
    slot_index: int = 0
    position: tuple[int, int] = (0, 0)
    is_knower: bool | None = None
    is_destiny: bool | None = None


@dataclass(frozen=True, slots=True)
class ShopDecision:
    """Decision for one shop pass (never emits an auto-sell action by default)."""

    action: Literal["buy", "reroll", "leave"]
    offer: ShopOffer | None = None
    priority: float = 0.0
    reason: str = ""
    knower_state: KnowerState | None = None
    lager_upgrade: tuple[str, int, int] | None = None


def should_reroll(
    state: MatchState,
    money: int,
    reroll_count: int,
    *,
    count_known: bool = True,
) -> bool:
    """Return True if rerolling the shop is worthwhile within safe budget limits."""
    if reroll_count >= REROLL_MAX_TURNS:
        return False
    # Never burn clues rerolling when knower slots are full and auto-sell is disabled.
    if count_known and state.max_slots > 0 and len(state.knowers) >= state.max_slots:
        return False
    if money >= REROLL_MIN_MONEY:
        return True
    if not state.offline_eval or reroll_count > 0 or not count_known or money < 15:
        return False
    slots_left = state.max_slots - len(state.knowers)
    remaining_rounds = state.total_rounds - state.round_index
    return slots_left >= 3 and 0 < remaining_rounds <= 3


def _is_affordable(weight: float, price: int, money: int, *, requires_slot_count: bool) -> bool:
    if price <= 0 or price > MAX_VALID_PRICE or price > money:
        return False
    if money - price < 5 and weight < 10:
        return False
    return not requires_slot_count


def _build_knower_from_offer(offer: ShopOffer) -> tuple[KnowerState, int]:
    knower = KnowerState(
        name=offer.name,
        id=_KNOWER_IDS.get(offer.name, "named"),
    )
    affix_bonus = 0
    desc = re.sub(r"\s+", "", offer.desc)
    if re.search(r"恐惧[：:]", desc):
        knower.blue = 50
        affix_bonus += 5
    if re.search(r"狡猾[：:]", desc):
        knower.red = 10.0
        affix_bonus += 3
    if re.search(r"[愉怵]悦[：:]", desc):
        knower.joy = 1.5
        affix_bonus += 6
    return knower, affix_bonus


def _score_lager(
    offer: ShopOffer,
    state: MatchState,
    held_names: set[str],
    *,
    flush_focus: bool,
) -> tuple[float, tuple[str, int, int], str] | None:
    upgrade = LAGER_UPGRADES[offer.name]
    hand_type = upgrade[0]
    compact_desc = re.sub(r"\s+", "", offer.desc)
    if compact_desc and ("提升" not in compact_desc or hand_type not in compact_desc):
        return None

    uses = state.played_counts.get(hand_type, 0)
    if hand_type == "同族":
        weight = 20.0 if flush_focus else 14.0
        weight += min(5.0, 2.0 * uses)
        if held_names & {"同盟", "亲与爱", "血亲之冠", "金月之冠", "长风之冠"}:
            weight += 6.0
        return weight, upgrade, f"优先升级同族牌型（{offer.name}）"

    if flush_focus and uses < 2:
        return None

    weight = 8.0 if hand_type in ("散证", "成对", "双发") else 6.0
    weight += min(5.0, 2.0 * uses)
    if hand_type == "散证" and held_names & {"加冕", "上流阶层", "首秀"}:
        weight += 2.0
    if hand_type == "成对" and "二进之冠" in held_names:
        weight += 4.0
    if hand_type in ("成对", "双发") and held_names & {
        "双射之冠",
        "孪生之冠",
        "双子之冠",
        "默契之冠",
    }:
        weight += 4.0
    if hand_type == "连环" and held_names & {"跳跃", "顺与从"}:
        weight += 5.0
    if weight < 8.0:
        return None
    return weight, upgrade, f"升级常用牌型 {hand_type}（{offer.name}）"


def _score_suit_seal(
    offer: ShopOffer,
    state: MatchState,
    held_names: set[str],
    *,
    flush_focus: bool,
) -> tuple[float, str] | None:
    target_suit = SUIT_CONVERT_SEALS[offer.name]
    if flush_focus or state.moon_feather:
        if target_suit not in ("M", "F"):
            return None
        weight = 12.0
        if _SUIT_TO_CROWN[target_suit] in held_names:
            weight += 3.0
        if held_names & {"亲与爱", "血亲之冠", "饱和集"}:
            weight += 2.0
        return weight, f"购入转花印章 {offer.name}（目标花色 {target_suit}）"

    weight = 9.0
    if _SUIT_TO_CROWN[target_suit] in held_names:
        weight += 3.0
    if held_names & {"同盟", "亲与爱", "血亲之冠"} or state.played_counts.get("同族", 0) >= 1:
        weight += 2.0
    return weight, f"购入转花印章 {offer.name}（目标花色 {target_suit}）"


def _score_knower(
    offer: ShopOffer,
    state: MatchState,
    held_names: set[str],
    slots_left: int,
    *,
    flush_focus: bool,
) -> tuple[float, KnowerState, str] | None:
    if slots_left <= 0 or offer.name in held_names:
        return None
    if state.no_face and offer.name in ("加冕", "上流阶层", "首秀", "安可"):
        return None
    if offer.name == "二进之冠" and "辐射" in held_names:
        return None

    meta = get_card_meta(offer.name)
    weights = KURATI_KNOWER_WEIGHTS if flush_focus else KNOWER_WEIGHTS
    if offer.name in weights:
        base_weight = weights[offer.name]
    elif meta is not None and meta.knower and meta.pri >= 5:
        base_weight = meta.pri * 2 - 2
    else:
        return None

    if base_weight <= 0:
        return None

    destiny = (
        offer.is_destiny
        if offer.is_destiny is not None
        else is_destiny_card(offer.name, offer.desc)
    )
    if destiny:
        is_core_keeper = (
            base_weight >= DESTINY_MIN_BASE_WEIGHT and (meta is None or meta.pri >= 6)
        ) or (meta is not None and meta.pri >= DESTINY_MIN_PRIORITY and base_weight >= 10)
        if not is_core_keeper:
            return None

    knower_state, affix_bonus = _build_knower_from_offer(offer)
    weight = float(base_weight + affix_bonus)
    if meta is not None and meta.pri >= 8:
        weight += 2.0

    if "加冕" in held_names and offer.name == "安可":
        weight += 9.0
    if offer.name == "苦修" and state.round_index > 8:
        weight -= 6.0
    if offer.name == "安可" and "上流阶层" in held_names:
        weight += 5.0
    if offer.name == "亲与爱" and "同盟" in held_names:
        weight += 5.0
    if (
        offer.name
        in (
            "特权",
            "跳跃",
            "首秀",
            "同盟",
            "金月之冠",
            "长风之冠",
            "血蔷之冠",
            "霜雪之冠",
            "偶合之冠",
        )
        and "双射之冠" in held_names
    ):
        weight -= 3.0
    if slots_left <= 2 and weight < 11.0:
        weight -= 4.0
    if destiny and slots_left <= 1 and weight < 15.0:
        return None

    min_threshold = 11.0 if flush_focus else 8.0
    if weight < min_threshold:
        return None
    return weight, knower_state, f"购入高优先级知情者 {offer.name}（权重 {weight:.1f}）"


def decide_shop_purchase(
    offers: Sequence[ShopOffer],
    money: int,
    state: MatchState,
    *,
    strategy: str = "standard",
    reroll_count: int = 0,
    count_known: bool = True,
) -> ShopDecision:
    """Choose the best shop purchase, reroll, or leave action without auto-selling."""
    held_names = {k.name for k in state.knowers if k.name}
    slots_left = max(0, state.max_slots - len(state.knowers))
    flush_focus = strategy == "kurati_flush" or state.moon_feather

    scored_candidates: list[ShopDecision] = []
    for offer in offers:
        name = offer.name.strip()
        if not name:
            continue
        clean_offer = (
            offer
            if name == offer.name
            else ShopOffer(
                name=name,
                price=offer.price,
                desc=offer.desc,
                slot_index=offer.slot_index,
                position=offer.position,
                is_knower=offer.is_knower,
                is_destiny=offer.is_destiny,
            )
        )

        if name in LAGER_UPGRADES:
            res = _score_lager(clean_offer, state, held_names, flush_focus=flush_focus)
            if res is None:
                continue
            weight, upgrade, reason = res
            if not _is_affordable(weight, clean_offer.price, money, requires_slot_count=False):
                continue
            scored_candidates.append(
                ShopDecision(
                    action="buy",
                    offer=clean_offer,
                    priority=weight,
                    reason=reason,
                    lager_upgrade=upgrade,
                )
            )
            continue

        if name in SUIT_CONVERT_SEALS:
            res = _score_suit_seal(clean_offer, state, held_names, flush_focus=flush_focus)
            if res is None:
                continue
            weight, reason = res
            if not _is_affordable(weight, clean_offer.price, money, requires_slot_count=False):
                continue
            scored_candidates.append(
                ShopDecision(
                    action="buy",
                    offer=clean_offer,
                    priority=weight,
                    reason=reason,
                )
            )
            continue

        meta = get_card_meta(name)
        is_knower = (
            clean_offer.is_knower
            if clean_offer.is_knower is not None
            else (bool(meta.knower) if meta is not None else name in KNOWER_WEIGHTS)
        )
        if not is_knower:
            continue

        res = _score_knower(
            clean_offer,
            state,
            held_names,
            slots_left,
            flush_focus=flush_focus,
        )
        if res is None:
            continue
        weight, knower_state, reason = res
        if not _is_affordable(
            weight,
            clean_offer.price,
            money,
            requires_slot_count=not count_known,
        ):
            continue
        scored_candidates.append(
            ShopDecision(
                action="buy",
                offer=clean_offer,
                priority=weight,
                reason=reason,
                knower_state=knower_state,
            )
        )

    if scored_candidates:
        scored_candidates.sort(
            key=lambda item: (
                -item.priority,
                item.offer.price if item.offer is not None else 99,
            )
        )
        return scored_candidates[0]

    if should_reroll(state, money, reroll_count, count_known=count_known):
        return ShopDecision(
            action="reroll",
            reason=f"当前无可购高优商品，线索充足（{money}），刷新商店",
        )

    return ShopDecision(
        action="leave",
        reason="当前无可购目标商品，保留线索并进入下一回合",
    )


def known_offer(name: str) -> bool:
    return (
        name in KNOWER_WEIGHTS
        or name in LAGER_UPGRADES
        or name in SUIT_CONVERT_SEALS
        or get_card_meta(name) is not None
    )
