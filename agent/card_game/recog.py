# Derived from Gloaming02/silverpalace-auto (MIT License, Copyright (c) 2026 Gloaming02)
"""Pure OpenCV/NumPy hand slot detection and HSV suit classification on 1080p BGR frames."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from agent.card_game.scoring import RANKS, SUITS, Card

FRAME_HEIGHT: int = 1080
FRAME_WIDTH: int = 1920
CARD_WIDTH: int = 110
GLYPH_SIZE: tuple[int, int] = (40, 36)  # (height, width)
HAND_BAND_Y0: int = 650
HAND_SCAN_X0: int = 300
HAND_SCAN_X1: int = 1700
DEFAULT_CARD_TOP: int = 808


@dataclass(frozen=True, slots=True)
class CardSlot:
    """Detected hand-card geometry in 1920x1080 coordinates."""

    index: int
    left: int
    top: int
    center_x: int
    center_y: int
    selected: bool
    rank_roi: tuple[int, int, int, int]
    suit_roi: tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class SuitResult:
    """HSV suit classification output (`M`/`R`/`S`/`F` or `?`)."""

    suit: str
    confidence: float


@dataclass(frozen=True, slots=True)
class RecognizedCard:
    """Combined geometry, OCR rank, and HSV suit recognition for one hand slot."""

    slot: CardSlot
    rank: str
    suit: str
    suit_conf: float
    card: Card | None


def validate_frame_1080p(frame_bgr: np.ndarray) -> None:
    """Validate that an image is a (1080, 1920, 3) BGR ndarray."""
    if frame_bgr.ndim != 3 or frame_bgr.shape != (FRAME_HEIGHT, FRAME_WIDTH, 3):
        raise ValueError(
            f"手牌识别需要 (1080, 1920, 3) BGR 图像，当前 shape={tuple(frame_bgr.shape)}"
        )


def extract_hand_band(frame_bgr: np.ndarray) -> np.ndarray:
    """Return per-pixel min-channel brightness for rows y >= 650."""
    validate_frame_1080p(frame_bgr)
    band = frame_bgr[HAND_BAND_Y0:]
    return np.minimum(np.minimum(band[..., 0], band[..., 1]), band[..., 2])


def detect_card_top(hand_band: np.ndarray, left: int) -> int:
    """Find the card top Y coordinate in 1080p pixels from its bright top margin."""
    x_start = max(0, left + 52)
    x_end = min(hand_band.shape[1], left + 83)
    if x_end <= x_start:
        return DEFAULT_CARD_TOP

    bright_rows = (hand_band[:350, x_start:x_end] > 215).mean(axis=1) > 0.8
    run = 0
    for y, is_bright in enumerate(bright_rows):
        run = run + 1 if is_bright else 0
        if run >= 4:
            y0 = y - 3
            body_x0 = max(0, left + 8)
            body_x1 = min(hand_band.shape[1], left + 100)
            body = hand_band[y0 : y0 + 150, body_x0:body_x1]
            if body.size > 0 and (body > 200).mean() > 0.5:
                return HAND_BAND_Y0 + y0
            run = 0
    return DEFAULT_CARD_TOP


def detect_card_slots(
    frame_bgr: np.ndarray,
    *,
    expected_count: int | None = None,
) -> list[CardSlot]:
    """Detect hand card bounding slots left-to-right on a 1080p BGR frame."""
    hand_band = extract_hand_band(frame_bgr)
    bright_mask = hand_band[:350, HAND_SCAN_X0:HAND_SCAN_X1] > 215
    col_counts = bright_mask.sum(axis=0)
    xs = np.where(col_counts > 60)[0]
    if xs.size == 0:
        return []

    x0 = int(xs.min()) + HAND_SCAN_X0
    x1 = int(xs.max()) + HAND_SCAN_X0
    span = x1 - x0 + 1
    count = round(span / CARD_WIDTH)
    if span - count * CARD_WIDTH > 10:
        count += 1
    if expected_count is not None and expected_count > 0:
        count = expected_count
    if count <= 0:
        return []

    pitch = float(CARD_WIDTH)
    if count > 1 and (span - count * CARD_WIDTH < -10 or span - count * CARD_WIDTH > 10):
        pitch = (span - CARD_WIDTH) / (count - 1)

    raw_positions: list[tuple[int, int]] = []
    for idx in range(count):
        left = int(round(x0 + idx * pitch))
        top = detect_card_top(hand_band, left)
        raw_positions.append((left, top))

    base_top = max(top for _, top in raw_positions)
    slots: list[CardSlot] = []
    for idx, (left, top) in enumerate(raw_positions, 1):
        rank_roi = (
            max(0, left + 6),
            max(0, top + 6),
            min(FRAME_WIDTH, left + 42),
            min(FRAME_HEIGHT, top + 46),
        )
        suit_roi = (
            max(0, left + 12),
            max(0, top + 50),
            min(FRAME_WIDTH, left + 98),
            min(FRAME_HEIGHT, top + 135),
        )
        slots.append(
            CardSlot(
                index=idx,
                left=left,
                top=top,
                center_x=left + CARD_WIDTH // 2,
                center_y=top + 90,
                selected=(base_top - top) > 15,
                rank_roi=rank_roi,
                suit_roi=suit_roi,
            )
        )
    return slots


def crop_rank_region(frame_bgr: np.ndarray, left: int, top: int) -> np.ndarray:
    """Crop the rank corner `(40, 36, 3)` BGR patch from a 1080p frame."""
    validate_frame_1080p(frame_bgr)
    y1, y2 = max(0, top + 6), min(FRAME_HEIGHT, top + 46)
    x1, x2 = max(0, left + 6), min(FRAME_WIDTH, left + 42)
    return frame_bgr[y1:y2, x1:x2]


def extract_rank_glyph(frame_bgr: np.ndarray, left: int, top: int) -> np.ndarray:
    """Return a binary `(40, 36)` rank glyph mask (dark ink = 255)."""
    patch = crop_rank_region(frame_bgr, left, top)
    if patch.shape[:2] != GLYPH_SIZE:
        return np.zeros(patch.shape[:2], dtype=np.uint8)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    return (gray < 110).astype(np.uint8) * 255


def crop_suit_region(frame_bgr: np.ndarray, left: int, top: int) -> np.ndarray:
    """Crop the centre suit emblem BGR patch from a 1080p frame."""
    validate_frame_1080p(frame_bgr)
    y1, y2 = max(0, top + 50), min(FRAME_HEIGHT, top + 135)
    x1, x2 = max(0, left + 12), min(FRAME_WIDTH, left + 98)
    return frame_bgr[y1:y2, x1:x2]


def classify_suit_patch(patch_bgr: np.ndarray) -> SuitResult:
    """Classify card suit (`M`, `R`, `S`, `F`) from a BGR patch using OpenCV HSV votes."""
    if patch_bgr.ndim != 3 or patch_bgr.shape[2] != 3 or patch_bgr.size == 0:
        return SuitResult(suit="?", confidence=0.0)

    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    mask = (hsv[..., 1] > 90) & (hsv[..., 2] > 60)
    total_colored = int(mask.sum())
    if total_colored < 40:
        return SuitResult(suit="?", confidence=0.0)

    hue = hsv[..., 0][mask].astype(np.int32)  # OpenCV hue range: 0..179
    votes = {
        "R": int(((hue < 8) | (hue > 165)).sum()),
        "M": int(((hue >= 12) & (hue <= 32)).sum()),
        "F": int(((hue >= 40) & (hue <= 90)).sum()),
        "S": int(((hue >= 95) & (hue <= 130)).sum()),
    }
    best_suit = max(votes, key=lambda key: votes[key])
    confidence = round(votes[best_suit] / max(1, total_colored), 2)
    return SuitResult(suit=best_suit, confidence=confidence)


def classify_card_suit(frame_bgr: np.ndarray, left: int, top: int) -> SuitResult:
    """Classify the suit emblem of a card positioned at `(left, top)` in a 1080p BGR frame."""
    return classify_suit_patch(crop_suit_region(frame_bgr, left, top))


def detect_selected_by_lower_edge(
    frame_bgr: np.ndarray,
    baseline_slots: Sequence[CardSlot],
) -> set[int] | None:
    """Detect raised (selected) card indices via the white lower-edge strip."""
    validate_frame_1080p(frame_bgr)
    selected: set[int] = set()
    for slot in baseline_slots:
        if slot.selected:
            return None
        y1, y2 = slot.center_y + 56, slot.center_y + 64
        x1, x2 = slot.center_x - 10, slot.center_x + 20
        strip = frame_bgr[y1:y2, x1:x2]
        if strip.shape[:2] != (8, 30):
            return None
        white_ratio = float(np.all(strip > 200, axis=2).mean())
        if white_ratio < 0.1:
            selected.add(slot.index)
        elif white_ratio < 0.6:
            return None
    return selected


def parse_rank_token(texts: Sequence[str]) -> str | None:
    """Normalize OCR strings from a card corner into a single rank symbol (`2-9TJQKA`)."""
    joined = "".join(texts).upper()
    cleaned = re.sub(r"[^0-9A-Z]", "", joined)
    if not cleaned:
        return None
    if cleaned in ("10", "I0", "1O", "IO", "T"):
        return "T"
    if "10" in cleaned:
        return "T"
    for ch in cleaned:
        if ch in RANKS:
            return ch
    return None


def recognize_hand_with_ocr(
    frame_bgr: np.ndarray,
    ocr_fn: Callable[[np.ndarray, tuple[int, int, int, int]], list[str]],
    *,
    expected_count: int | None = None,
    min_suit_conf: float = 0.6,
) -> list[RecognizedCard]:
    """Detect slots, OCR each rank corner, and HSV-classify each suit on a 1080p BGR frame."""
    slots = detect_card_slots(frame_bgr, expected_count=expected_count)
    recognized: list[RecognizedCard] = []
    for slot in slots:
        ocr_texts = ocr_fn(frame_bgr, slot.rank_roi)
        rank_symbol = parse_rank_token(ocr_texts)
        suit_res = classify_card_suit(frame_bgr, slot.left, slot.top)
        card_obj: Card | None = None
        if (
            rank_symbol is not None
            and suit_res.suit in SUITS
            and suit_res.confidence >= min_suit_conf
        ):
            card_obj = Card(rank=rank_symbol, suit=suit_res.suit)
        recognized.append(
            RecognizedCard(
                slot=slot,
                rank=rank_symbol or "?",
                suit=suit_res.suit,
                suit_conf=suit_res.confidence,
                card=card_obj,
            )
        )
    return recognized
