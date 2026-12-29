"""Use the current MaaFramework callback for the verified fast-mode counters."""

from collections.abc import Callable
from typing import Any, Literal

import cv2
import numpy as np
from maa.pipeline import JOCR, JRecognitionType

from agent.coffee.budget import parse_balance

Page = Literal["menu", "reward"]
BalanceReader = Callable[[np.ndarray, Page], int | None]

# Client pixels after 1080p normalization. The two counters have different positions.
_REGIONS = {
    "menu": ((1625, 37, 99, 47), (824, 236, 61, 43)),  # cap_016, cap_044
    "reward": ((1735, 37, 100, 47), (1328, 917, 73, 39)),  # cap_042
}


def make_balance_reader(context: Any) -> BalanceReader:
    def read_one(frame: np.ndarray, rect: tuple[int, int, int, int]) -> str:
        x, y, w, h = rect
        crop = cv2.resize(frame[y : y + h, x : x + w], None, fx=2, fy=2)
        detail = context.run_recognition_direct(
            JRecognitionType.OCR, JOCR(roi=(0, 0, 2 * w, 2 * h)), crop
        )
        items = detail.all_results if detail is not None else ()
        if len(items) != 1 or not items[0].score >= 0.9:
            return ""
        return items[0].text

    def read(frame: np.ndarray, page: Page) -> int | None:
        if frame.shape != (1080, 1920, 3):
            return None
        balance, cost = _REGIONS[page]
        return parse_balance(read_one(frame, balance), read_one(frame, cost))

    return read
