# ok-sp, AGPL-3.0, commit 1ca0b56106d534730f532a860d946abcbc365ef4. See THIRD_PARTY_LICENSES.md.
# Adapted 2027-01-02 from src/daily_flow/modules/combat.py (any_ultimate, any_skill).
"""Character-agnostic pixel-level Q/E readiness detectors for 1080p frames."""

from __future__ import annotations

import cv2
import numpy as np

_FAR_Y, _FAR_X = np.ogrid[-68:69, -68:69]
_FAR = np.hypot(_FAR_X, _FAR_Y)
_SECTOR = ((np.arctan2(_FAR_Y, _FAR_X) + np.pi) * 8 / np.pi).astype(int) % 16
_EIGHTHS = [(_FAR[28:109, 28:109] < 27) & (_SECTOR[28:109, 28:109] // 2 == k) for k in range(8)]


def _patch(frame: np.ndarray, x: int, y: int, r: int) -> np.ndarray:
    """Return a (2r+1)x(2r+1) BGR float32 patch centered at (x, y) on a 1920x1080 frame."""
    h, w = frame.shape[:2]
    rows = np.clip(np.arange(y - r, y + r + 1), 0, h - 1)
    cols = np.clip(np.arange(x - r, x + r + 1), 0, w - 1)
    return frame[np.ix_(rows, cols)][:, :, :3].astype(np.float32)


def any_ultimate(frame: np.ndarray, dx: int = 0, dy: int = 0) -> tuple[bool, bool]:
    """Detect whether any character's Q ultimate icon is ready on a 1080p BGR frame.

    Returns (is_ready, confirmed_not_ready) without per-character templates.
    """
    if frame.ndim < 3 or frame.shape[0] < 1080 or frame.shape[1] < 1920:
        return False, False
    icon = _patch(frame, 1694 + dx, 975 + dy, 68)
    high, low = icon.max(2), icon.min(2)
    color = high - low

    def ring(image: np.ndarray, a: int, b: int) -> np.ndarray:
        part = (a <= _FAR) & (b > _FAR)
        return np.bincount(_SECTOR[part], image[part], 16) / np.bincount(
            _SECTOR[part], minlength=16
        )

    glow = float(np.percentile(ring(high, 43, 50) - ring(high, 61, 67), 20))
    vivid = float(np.percentile(ring(color, 43, 50), 20))
    disc = low[_FAR < 30]
    drawn = (
        np.count_nonzero(disc > 180) >= 260 or np.count_nonzero(disc > np.median(disc) + 60) >= 300
    )
    return bool(drawn and (glow >= 22 or (glow >= 15 and vivid >= 40))), bool(
        glow < 10 and vivid < 60
    )


def any_skill(frame: np.ndarray, dx: int = 0, dy: int = 0) -> tuple[bool, bool]:
    """Detect whether any character's E skill icon is ready on a 1080p BGR frame.

    Returns (is_ready, confirmed_not_ready) without per-character templates.
    """
    if frame.ndim < 3 or frame.shape[0] < 1080 or frame.shape[1] < 1920:
        return False, False
    low = _patch(frame, 1805 + dx, 882 + dy, 40).min(2)
    far, soft = _FAR[28:109, 28:109], cv2.blur(low, (3, 3))
    edge = float(np.percentile(low[(far > 30) & (far < 36)], 75))
    light = float(np.sort(soft[far < 27])[-150:].mean())
    key = np.sort(_patch(frame, 1768 + dx, 898 + dy, 8).min(2), axis=None)
    letter, cap = float(key[-40:].mean()), float(key[len(key) // 2])
    stroke = sorted(float(np.sort(soft[part])[-19:].mean()) for part in _EIGHTHS)[2]
    lit = light >= 180 or (letter - cap >= 30 and stroke >= 1.15 * letter and stroke - edge >= 50)
    return bool(lit and edge < 170), bool(not lit and light <= 175)
