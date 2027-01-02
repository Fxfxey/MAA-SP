"""Unit tests for ok-sp adapted character-agnostic Q/E pixel detectors."""

from __future__ import annotations

import numpy as np

from agent.core.combat_vision import any_skill, any_ultimate


def test_combat_vision_handles_invalid_and_dark_frames() -> None:
    small = np.zeros((720, 1280, 3), dtype=np.uint8)
    assert any_ultimate(small) == (False, False)
    assert any_skill(small) == (False, False)

    dark = np.zeros((1080, 1920, 3), dtype=np.uint8)
    q_ready, q_not = any_ultimate(dark)
    e_ready, e_not = any_skill(dark)
    assert q_ready is False and q_not is True
    assert e_ready is False and e_not is True


def test_combat_vision_detects_synthetic_ready_icons() -> None:
    frame = np.full((1080, 1920, 3), 40, dtype=np.uint8)

    # Paint a bright white Q center disc + bright orange glow ring around (1694, 975).
    yy, xx = np.ogrid[:1080, :1920]
    dist_q = np.hypot(xx - 1694, yy - 975)
    frame[dist_q < 25] = (240, 240, 240)
    frame[(dist_q >= 43) & (dist_q < 50)] = (40, 150, 245)

    q_ready, q_not = any_ultimate(frame)
    assert q_ready is True
    assert q_not is False

    # Paint a bright white E icon inside r < 27 around (1805, 882) with dark rim (30 < r < 36).
    dist_e = np.hypot(xx - 1805, yy - 882)
    frame[dist_e < 24] = (230, 230, 230)
    frame[(dist_e > 30) & (dist_e < 36)] = (30, 30, 30)

    e_ready, e_not = any_skill(frame)
    assert e_ready is True
    assert e_not is False
