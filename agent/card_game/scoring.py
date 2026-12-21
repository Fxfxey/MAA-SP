"""Pure hand classification, scoring, and best-play search for Silver Palace card game.

Derived from Gloaming02/silverpalace-auto (`score.py`), licensed under the MIT License.
Copyright (c) 2026 Gloaming02
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations, permutations

RANKS: str = "23456789TJQKA"
SUITS: str = "MRSF"  # M=月牙, R=蔷薇, S=雪花, F=羽毛

# Level 1 base scores: (rumor / 传闻, credibility / 可信度)
BASE_HAND_SCORES: Mapping[str, tuple[int, int]] = {
    "族中秘闻": (100, 10),
    "四家族": (80, 8),
    "三二互证": (60, 6),
    "同族": (50, 6),
    "连环": (40, 4),
    "三方": (40, 3),
    "双发": (40, 2),
    "成对": (30, 2),
    "散证": (10, 1),
}

SUPPORTED_CROWNS: frozenset[str] = frozenset({"moon", "pair"})
FORBIDDEN_SETTLEMENT_ACTIONS: frozenset[str] = frozenset({"红藤尽头"})


@dataclass(frozen=True, slots=True)
class Card:
    """Single playing card with rank (2-9, T, J, Q, K, A) and suit (M, R, S, F)."""

    rank: str
    suit: str

    @property
    def code(self) -> str:
        return f"{self.rank}{self.suit}"

    @property
    def rank_index(self) -> int:
        return RANKS.index(self.rank)

    @property
    def chip_value(self) -> int:
        if self.rank == "A":
            return 11
        return min(10, self.rank_index + 2)


@dataclass(frozen=True, slots=True)
class HandEvaluation:
    """Computed scoring breakdown for a single played hand."""

    hand_type: str
    scoring_cards: tuple[Card, ...]
    rumor: int
    credibility: float
    score: float


@dataclass(frozen=True, slots=True)
class PlayRecommendation:
    """Ranked play recommendation with 1-based hand positions and knower order."""

    positions: tuple[int, ...]
    played_cards: tuple[Card, ...]
    crown_order: tuple[str, ...]
    evaluation: HandEvaluation


def parse_hand(hand: str) -> list[Card]:
    """Parse a space-separated hand string such as 'AM AR KM KR 10M 9R'."""
    tokens = hand.upper().replace("10", "T").split()
    if not 1 <= len(tokens) <= 12:
        raise ValueError("手牌数量必须在 1 到 12 张之间，例：AM AR KM KR 10M 9R")
    cards: list[Card] = []
    for token in tokens:
        if len(token) != 2 or token[0] not in RANKS or token[1] not in SUITS:
            raise ValueError(f"非法牌面 '{token}'，格式示例：AM AR 10M 9R（花色 M/R/S/F）")
        cards.append(Card(rank=token[0], suit=token[1]))
    return cards


def _suit_group(suit: str, *, allied_suits: bool) -> str:
    if not allied_suits:
        return suit
    return "MR" if suit in ("M", "R") else "SF"


def classify_hand(cards: Sequence[Card], *, allied_suits: bool = False) -> str:
    """Classify 1 to 5 cards into a Silver Palace hand type."""
    if not 1 <= len(cards) <= 5:
        raise ValueError(f"单次出牌数量必须在 1 到 5 张之间，当前为 {len(cards)} 张")

    counts = Counter(card.rank for card in cards)
    rank_values = [card.rank_index for card in cards]
    suit_groups = {_suit_group(c.suit, allied_suits=allied_suits) for c in cards}
    flush = len(cards) == 5 and len(suit_groups) == 1
    straight = len(cards) == 5 and len(counts) == 5 and max(rank_values) - min(rank_values) == 4
    kind = sorted(counts.values(), reverse=True)

    if kind[0] == 5:
        raise ValueError("五张相同点数牌型尚未实机验证，拒绝猜测计分")
    if straight and flush:
        return "族中秘闻"
    if kind[0] == 4:
        return "四家族"
    if kind == [3, 2]:
        return "三二互证"
    if flush:
        return "同族"
    if straight:
        return "连环"
    if kind[0] == 3:
        return "三方"
    if kind[:2] == [2, 2]:
        return "双发"
    if kind[0] == 2:
        return "成对"
    return "散证"


def evaluate_hand(
    cards: Sequence[Card],
    crowns: Sequence[str] = (),
    base_overrides: Mapping[str, tuple[int, int]] | None = None,
    *,
    allied_suits: bool = False,
) -> HandEvaluation:
    """Evaluate rumor, credibility, and final score for a played hand."""
    hand_type = classify_hand(cards, allied_suits=allied_suits)
    base_rumor, base_cred = (base_overrides or {}).get(hand_type, BASE_HAND_SCORES[hand_type])
    rumor: int = base_rumor
    credibility: float = float(base_cred)

    rank_counts = Counter(card.rank for card in cards)
    if hand_type == "散证":
        scoring_cards: tuple[Card, ...] = (max(cards, key=lambda c: c.rank_index),)
    elif hand_type in ("四家族", "三方", "双发", "成对"):
        scoring_cards = tuple(card for card in cards if rank_counts[card.rank] > 1)
    else:
        scoring_cards = tuple(cards)

    rumor += sum(card.chip_value for card in scoring_cards)

    if "moon" in crowns:
        credibility += 3 * sum(1 for card in scoring_cards if card.suit == "M")

    for crown in crowns:
        if crown == "moon":
            credibility += 10
        elif crown == "pair":
            if hand_type == "双发":
                rumor += 60
            credibility *= 1.5
        else:
            raise ValueError(f"未知知情者增益 '{crown}'，当前支持: {sorted(SUPPORTED_CROWNS)}")

    return HandEvaluation(
        hand_type=hand_type,
        scoring_cards=scoring_cards,
        rumor=rumor,
        credibility=credibility,
        score=rumor * credibility,
    )


def solve_best_plays(
    hand: str | Sequence[Card],
    crowns: Sequence[str] = (),
    base_overrides: Mapping[str, tuple[int, int]] | None = None,
    *,
    reorder_crowns: bool = True,
    allied_suits: bool = False,
    top_k: int | None = None,
) -> list[PlayRecommendation]:
    """Enumerate all valid 1..5 card plays and rank by highest score, then fewest cards."""
    cards = parse_hand(hand) if isinstance(hand, str) else list(hand)
    if not cards:
        raise ValueError("手牌列表不能为空")

    crown_tuple = tuple(crowns)
    crown_orders: list[tuple[str, ...]] = (
        list(dict.fromkeys(permutations(crown_tuple))) if reorder_crowns else [crown_tuple]
    )

    recommendations: list[PlayRecommendation] = []
    max_play = min(5, len(cards))
    for size in range(1, max_play + 1):
        for indices in combinations(range(len(cards)), size):
            played = tuple(cards[i] for i in indices)
            for order in crown_orders:
                evaluation = evaluate_hand(
                    played,
                    crowns=order,
                    base_overrides=base_overrides,
                    allied_suits=allied_suits,
                )
                recommendations.append(
                    PlayRecommendation(
                        positions=tuple(i + 1 for i in indices),
                        played_cards=played,
                        crown_order=order,
                        evaluation=evaluation,
                    )
                )

    recommendations.sort(key=lambda rec: (-rec.evaluation.score, len(rec.positions)))
    if top_k is not None:
        return recommendations[:top_k]
    return recommendations


def select_safe_settlement_action(available_actions: Sequence[str]) -> str:
    """Enforce the safety red line: always pick '结算' and never pick '红藤尽头'."""
    for action in available_actions:
        if action in FORBIDDEN_SETTLEMENT_ACTIONS:
            continue
        if action == "结算":
            return action
    raise ValueError(
        f"结算页未找到安全选项「结算」（当前候选: {list(available_actions)}），已拒绝盲点"
    )
