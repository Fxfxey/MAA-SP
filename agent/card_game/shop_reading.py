# SilverRoutine, MIT, Copyright (c) 2026 SVHP contributors. See THIRD_PARTY_LICENSES.md.
# Adapted 2027-01-01 from redvine/vision.py for already-cropped MaaFramework OCR.
"""Require unambiguous Redvine shop counters, prices, and dynamic reward coin ROI."""

import re
from collections.abc import Sequence
from unicodedata import normalize

import cv2
import numpy as np

_SPEED = re.compile(r"(?<![0-9.])[0-9]+(?:[.][0-9]+)?[ ]*[xX×]")

DEFAULT_COIN_AMOUNT_ROI: tuple[int, int, int, int] = (894, 578, 1032, 633)
DEFAULT_COIN_CENTER_X: int = 960
COIN_ROW_ROI: tuple[int, int, int, int] = (420, 436, 1500, 603)


def read_clues(lines: Sequence[str]) -> int | None:
    values = []
    for line in lines:
        cleaned = _SPEED.sub(" ", normalize("NFKC", line)).strip()
        if not cleaned or cleaned in {"秘密线索", "线索", "秘密线索:", "线索:"}:
            continue
        match = re.fullmatch(r"(?:(?:秘密)?线索[: ]*)?(0|[1-9][0-9]{0,5})", cleaned)
        if not match:
            return None
        values.append(int(match[1]))
    return values[0] if len(values) == 1 else None


def read_price(lines: Sequence[str], *, allow_free: bool = False) -> int | None:
    """Parse an unambiguous shop item price. Never treats missing OCR as free (0)."""
    if len(lines) != 1:
        return None
    text = normalize("NFKC", lines[0]).strip()
    if allow_free and text == "免费":
        return 0
    return int(text) if re.fullmatch("[1-9][0-9]?", text) else None


def compute_coin_amount_roi(
    coin_center_x: int | None,
    *,
    frame_width: int = 1920,
) -> tuple[int, int, int, int]:
    """Shift the silver-coin amount OCR box horizontally for multi-item first-clear layouts."""
    x0, y0, x1, y1 = DEFAULT_COIN_AMOUNT_ROI
    if coin_center_x is None:
        return DEFAULT_COIN_AMOUNT_ROI
    dx = int(coin_center_x) - DEFAULT_COIN_CENTER_X
    width = x1 - x0
    nx0 = max(0, min(frame_width - width, x0 + dx))
    return (nx0, y0, nx0 + width, y1)


def find_silver_coin_center_x(frame_bgr: np.ndarray) -> int | None:
    """Locate the silver/gold coin icon X center inside the multi-item reward row (1080p)."""
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[0] < 603:
        return None
    rx0, ry0, rx1, ry1 = COIN_ROW_ROI
    row = frame_bgr[ry0:ry1, rx0:rx1]
    if row.size == 0:
        return None
    hsv = cv2.cvtColor(row, cv2.COLOR_BGR2HSV)
    # Silver/pale-metallic coin icon: bright, low-to-moderate saturation, circular-ish blob.
    mask = ((hsv[:, :, 2] >= 175) & (hsv[:, :, 1] <= 85)).astype(np.uint8)
    num, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    candidates: list[tuple[int, int]] = []
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area < 900 or area > 18000:
            continue
        ratio = bw / max(1, bh)
        if not (0.65 <= ratio <= 1.45):
            continue
        cx = rx0 + int(round(float(centroids[i][0])))
        candidates.append((area, cx))
    if not candidates:
        return None
    # Pick the largest valid coin-like icon; return None if two equally large icons are ambiguous.
    candidates.sort(key=lambda item: -item[0])
    if (
        len(candidates) >= 2
        and candidates[1][0] >= candidates[0][0] * 0.92
        and abs(candidates[0][1] - candidates[1][1]) > 40
    ):
        return None
    return candidates[0][1]
