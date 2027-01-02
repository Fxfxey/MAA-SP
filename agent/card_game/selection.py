# Adapted 2027-01-01 from SilverRoutine redvine/runner.py.
# Copyright (c) 2026 SVHP contributors, MIT. See THIRD_PARTY_LICENSES.md.
"""Reconcile selected slots with one verified toggle at a time."""

from collections.abc import Callable, Sequence
from dataclasses import replace

import numpy as np

from agent.card_game.recog import (
    RecognizedCard,
    detect_selected_by_lower_edge,
    recognize_hand_with_ocr,
)
from agent.core.controller_io import FrameController


def select_cards(
    controller: FrameController,
    ocr: Callable,
    hand: Sequence[RecognizedCard],
    positions: tuple[int, ...],
    frame: np.ndarray,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
    table_visible: Callable[[np.ndarray], bool],
) -> tuple[bool, np.ndarray]:
    target = set(positions)
    selected = {item.slot.index for item in hand if item.slot.selected}
    if not target or not target.issubset(range(1, len(hand) + 1)) or len(target) > 5:
        return False, frame
    # The last remaining flat card can also be raised. Measure from the original row.
    bottom = max(item.slot.center_y for item in hand)
    if not 894 <= bottom <= 899:  # cap_048/071 flat row, including controller rescaling
        return False, frame
    baseline = [replace(item.slot, center_y=bottom, selected=False) for item in hand]
    if detect_selected_by_lower_edge(frame, baseline) != selected:
        return False, frame
    cards = [item.card for item in hand]
    for pos in sorted(selected - target) + sorted(target - selected):
        slot = hand[pos - 1].slot
        controller.click_1080p(slot.center_x, slot.center_y)
        selected.symmetric_difference_update({pos})
        deadline = clock() + 2
        while clock() < deadline:
            frame = controller.screencap_1080p()
            if not table_visible(frame):
                return False, frame
            if detect_selected_by_lower_edge(frame, baseline) == selected:
                current = recognize_hand_with_ocr(frame, ocr)
                if [item.card for item in current] == cards and all(
                    abs(item.slot.left - original.slot.left) <= 5
                    for item, original in zip(current, hand, strict=True)
                ):
                    hand = current
                    break
            sleep(0.06)
        else:
            return False, frame
    return selected == target, frame
