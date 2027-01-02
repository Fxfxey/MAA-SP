# SilverRoutine, MIT, Copyright (c) 2026 SVHP contributors. See THIRD_PARTY_LICENSES.md.
# Adapted 2027-01-01 from solver.py: format recommendations for MXU.
"""Read a Redvine hand and estimate its highest base-score play."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

import numpy as np

from agent.card_game.recog import (
    classify_card_suit,
    detect_card_slots,
)
from agent.card_game.scoring import RANKS, SUITS, Card, PlayRecommendation, solve_best_plays

TextReader = Callable[[np.ndarray, tuple[int, int, int, int]], Sequence[str]]

# cap_048, normalized to the controller adapter's 1920×1080 coordinates.
_PLAY = (1120, 658, 1360, 716)
_DISCARD = (580, 658, 802, 716)
_HAND_COUNT = (914, 982, 1005, 1025)


def _text(ocr: TextReader, frame: np.ndarray, box: tuple[int, int, int, int]) -> str:
    parts = ocr(frame, box)
    return re.sub(r"\s+", "", parts[0]) if len(parts) == 1 else ""


def read_hand(frame: np.ndarray, ocr: TextReader) -> tuple[Card, ...] | None:
    """Trust a full hand only when the turn controls and slot count agree."""
    if not re.fullmatch(r"出牌[（(][1-9]\d?[）)]", _text(ocr, frame, _PLAY)):
        return None
    if not re.fullmatch(r"弃牌[（(]\d{1,2}[）)]", _text(ocr, frame, _DISCARD)):
        return None
    counts = re.fullmatch(r"([1-9]\d?)/([1-9]\d?)", _text(ocr, frame, _HAND_COUNT))
    if counts is None:
        return None
    count, capacity = map(int, counts.groups())
    slots = detect_card_slots(frame)
    if not 1 <= count <= capacity <= 12 or len(slots) != count:
        return None

    cards = []
    for slot in slots:
        # Read the rank above the small corner suit symbol in cap_048.
        rank_box = (slot.left + 4, slot.top + 3, slot.left + 43, slot.top + 37)
        rank = _text(ocr, frame, rank_box).upper()
        rank = "T" if rank == "10" else rank
        symbol = classify_card_suit(frame, slot.left, slot.top)
        suit = symbol.suit if symbol.confidence >= 0.8 else "?"
        if len(rank) != 1 or rank not in RANKS or suit not in SUITS:
            return None
        cards.append(Card(rank, suit))
    if len(set(cards)) != count:
        return None
    return tuple(cards)


def suggest_base_play(cards: Sequence[Card]) -> PlayRecommendation:
    """Rank card combinations at level-one values without game modifiers."""
    return solve_best_plays(cards, top_k=1)[0]


def format_advice(cards: Sequence[Card], display: str, count: int) -> str:
    """Show the highest-scoring play for each distinct hand type."""
    if display not in ("slot", "card", "rank", "both") or count not in (1, 3):
        raise ValueError("算牌显示选项无效")
    suits = {"M": "月牙", "R": "蔷薇", "S": "雪花", "F": "羽毛"}
    lines = []
    seen = set()
    for play in solve_best_plays(cards):
        evaluation = play.evaluation
        if evaluation.hand_type in seen:
            continue
        seen.add(evaluation.hand_type)
        slots = "、".join(map(str, play.positions))
        targets = []
        if display in ("slot", "both"):
            targets.append(f"从左到右第 {slots} 张")
        if display != "slot":
            labels = []
            for card in play.played_cards:
                rank = "10" if card.rank == "T" else card.rank
                labels.append(rank if display == "rank" else suits[card.suit] + rank)
            targets.append(" ".join(labels))
        label = "建议" if not lines else "备选"
        lines.append(
            f"{label} {' '.join(targets)}，{evaluation.hand_type}，基础估分 {evaluation.score:g}"
            f"（传闻 {evaluation.rumor} × 可信度 {evaluation.credibility:g}）"
        )
        if len(lines) == count:
            break
    return "\n".join(lines) + "（不含局内加成）"
