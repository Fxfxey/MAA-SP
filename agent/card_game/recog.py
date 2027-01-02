# Derived from Gloaming02/silverpalace-auto (MIT License, Copyright (c) 2026 Gloaming02)
"""Pure OpenCV/NumPy hand slot detection, glyph rank matching, and HSV suit classification."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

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
MIN_GLYPH_CONFIDENCE: float = 0.65
DEFAULT_RANK_GLYPHS_NPZ: Path = Path(__file__).resolve().parent / "assets" / "rank_glyphs.npz"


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
    """Combined geometry, glyph/OCR rank, and HSV suit recognition for one hand slot."""

    slot: CardSlot
    rank: str
    suit: str
    suit_conf: float
    card: Card | None


@lru_cache(maxsize=1)
def load_rank_glyph_templates(
    npz_path: Path | str | None = None,
) -> Mapping[str, tuple[np.ndarray, ...]]:
    """Load and cache `(40, 36)` binary rank glyph templates from `rank_glyphs.npz`."""
    target = Path(npz_path) if npz_path is not None else DEFAULT_RANK_GLYPHS_NPZ
    if not target.is_file():
        raise FileNotFoundError(f"点数模板库不存在: {target}")

    grouped: dict[str, list[np.ndarray]] = {}
    with np.load(target, allow_pickle=False) as archive:
        for stem in sorted(archive.files):
            arr = archive[stem]
            rank_sym = stem.split("_", 1)[0].upper()
            if (
                rank_sym in RANKS
                and arr.shape == GLYPH_SIZE
                and arr.dtype == np.uint8
                and int(arr.min()) < int(arr.max())
            ):
                grouped.setdefault(rank_sym, []).append(arr)

    missing = [r for r in RANKS if r not in grouped]
    if missing:
        raise ValueError(f"点数模板缺失: {' '.join(missing)} ({target})")
    return MappingProxyType({r: tuple(lst) for r, lst in grouped.items()})


def match_rank_glyph(
    glyph_mask: np.ndarray,
    templates: Mapping[str, Sequence[np.ndarray]] | None = None,
) -> tuple[str, float]:
    """Match a `(40, 36)` binary glyph mask against learned rank templates."""
    if glyph_mask.ndim != 2 or glyph_mask.shape != GLYPH_SIZE:
        return "?", 0.0
    if int(glyph_mask.min()) >= int(glyph_mask.max()):
        return "?", 0.0

    tpl_map = load_rank_glyph_templates() if templates is None else templates
    if not tpl_map:
        return "?", 0.0

    padded = cv2.copyMakeBorder(glyph_mask, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=0)
    scores = {
        rank_sym: max(
            float(cv2.matchTemplate(padded, tpl, cv2.TM_CCOEFF_NORMED).max()) for tpl in tpl_list
        )
        for rank_sym, tpl_list in tpl_map.items()
        if tpl_list
    }
    if not scores:
        return "?", 0.0

    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    best_rank, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    if best_score >= MIN_GLYPH_CONFIDENCE and (best_score - second_score) >= 0.15:
        best_score = max(best_score, 0.85)
    return best_rank, round(best_score, 2)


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


def extract_rank_glyph(
    frame_bgr: np.ndarray, left: int, top: int, *, selected: bool = False
) -> np.ndarray:
    """Return a binary `(40, 36)` rank glyph mask (dark ink = 255).

    For raised/enlarged cards (`selected=True`), strip any dark background border
    rows that bleed into the top of the crop before thresholding.
    """
    patch = crop_rank_region(frame_bgr, left, top)
    if patch.shape[:2] != GLYPH_SIZE:
        return np.zeros(patch.shape[:2], dtype=np.uint8)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    mask = (gray < 110).astype(np.uint8) * 255
    if selected:
        # Strip dark background rows above the bright card face (<= 8px).
        row_bright = (gray > 180).mean(axis=1)
        white_rows = np.where(row_bright >= 0.45)[0]
        if white_rows.size > 0 and 0 < int(white_rows[0]) <= 8:
            mask[: int(white_rows[0]), :] = 0
    return mask


def is_two_component_ten(glyph_mask: np.ndarray) -> bool:
    """Return True if a binary rank glyph has two horizontally separated tall ink blobs ('1' + '0').

    Prevents raised/enlarged '10' cards from being misclassified as 'Q'.
    """
    if glyph_mask.ndim != 2 or glyph_mask.size == 0:
        return False
    num, _, stats, _ = cv2.connectedComponentsWithStats(glyph_mask, connectivity=8)
    tall_blobs: list[tuple[int, int, int, int]] = []
    for i in range(1, num):
        x = int(stats[i, cv2.CC_STAT_LEFT])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if h >= 10 and area >= 16:
            tall_blobs.append((x, x + w, w, h))
    if len(tall_blobs) < 2:
        return False
    tall_blobs.sort(key=lambda b: b[0])
    left_blob, right_blob = tall_blobs[0], tall_blobs[1]
    # '1' is narrower on the left, '0' is wider on the right, with horizontal separation.
    return (
        right_blob[0] >= left_blob[1]
        and left_blob[2] <= right_blob[2] + 2
        and abs(left_blob[3] - right_blob[3]) <= 8
    )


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
        # Dark feathers lose saturation after the 720p controller round trip (cap_048/071).
        hue, saturation, value = cv2.split(hsv)
        colored = (saturation >= 55) & (value >= 60)
        green = colored & (hue >= 45) & (hue <= 90)
        votes_green = np.count_nonzero(green)
        if votes_green >= max(150, 0.8 * np.count_nonzero(colored)):
            return SuitResult("F", votes_green / np.count_nonzero(colored))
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
    min_glyph_conf: float = MIN_GLYPH_CONFIDENCE,
) -> list[RecognizedCard]:
    """Detect slots, match rank glyphs (falling back to OCR), and HSV-classify suits."""
    slots = detect_card_slots(frame_bgr, expected_count=expected_count)
    recognized: list[RecognizedCard] = []
    for slot in slots:
        glyph_mask = extract_rank_glyph(frame_bgr, slot.left, slot.top, selected=slot.selected)
        glyph_rank, glyph_conf = match_rank_glyph(glyph_mask)
        if slot.selected and glyph_rank == "Q" and is_two_component_ten(glyph_mask):
            glyph_rank = "T"
        if glyph_conf >= min_glyph_conf and glyph_rank in RANKS:
            rank_symbol: str | None = glyph_rank
        else:
            rank_symbol = parse_rank_token(ocr_fn(frame_bgr, slot.rank_roi))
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
