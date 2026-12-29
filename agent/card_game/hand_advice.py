"""Read a Redvine hand and estimate its highest base-score play."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

import cv2
import numpy as np

from agent.card_game.recog import (
    CardSlot,
    classify_suit_patch,
    crop_suit_region,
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


def _suit(frame: np.ndarray, slot: CardSlot) -> str:
    patch = crop_suit_region(frame, slot.left, slot.top)
    result = classify_suit_patch(patch)
    if result.suit in SUITS and result.confidence >= 0.8:
        return result.suit
    # The dark green feather cards in cap_048 survive scaling with lower saturation.
    hue, saturation, value = cv2.split(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))
    colored = (saturation >= 55) & (value >= 60)
    green = colored & (hue >= 45) & (hue <= 90)
    if np.count_nonzero(green) >= max(150, 0.8 * np.count_nonzero(colored)):
        return "F"
    return "?"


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
        suit = _suit(frame, slot)
        if len(rank) != 1 or rank not in RANKS or suit not in SUITS:
            return None
        cards.append(Card(rank, suit))
    if len(set(cards)) != count:
        return None
    return tuple(cards)


def suggest_base_play(cards: Sequence[Card]) -> PlayRecommendation:
    """Rank card combinations at level-one values without game modifiers."""
    return solve_best_plays(cards, top_k=1)[0]
