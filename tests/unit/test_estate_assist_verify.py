from __future__ import annotations

import numpy as np

from agent.core.estate_assist_verify import (
    AssistOverviewRow,
    AssistReportRow,
    has_icon_texture,
    verify_one_key_assist,
)


def _textured_patch(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    patch = rng.integers(40, 240, size=(32, 32, 3), dtype=np.uint8)
    return patch


def test_has_icon_texture_rejects_flat_and_1d_divider_line():
    flat = np.full((32, 32, 3), 200, dtype=np.uint8)
    assert has_icon_texture(flat, lit=True) is False

    # Bright horizontal divider line only varies along 1 axis -> rejected
    divider = np.full((32, 32, 3), 20, dtype=np.uint8)
    divider[15:17, :, :] = 230
    assert has_icon_texture(divider, lit=True) is False

    assert has_icon_texture(_textured_patch(1), lit=True) is True


def test_verify_one_key_assist_reward_and_unique_name_fallback():
    rew_a, rew_b, rew_changed = _textured_patch(10), _textured_patch(20), _textured_patch(30)
    face_1, face_2 = _textured_patch(101), _textured_patch(102)
    face_3, face_4 = _textured_patch(103), _textured_patch(104)

    reports = [
        AssistReportRow("白银广场", rew_a, (face_1, face_2)),
        AssistReportRow("旧港仓库", rew_b, (face_3, face_4)),
    ]
    overview = [
        # Row 0 matches report 1 by unique place name + swapped face order (reward differs)
        AssistOverviewRow("旧港仓库", True, rew_changed, (face_4, face_3)),
        # Row 1 matches report 0 by both reward + team portraits
        AssistOverviewRow("白银广场", True, rew_a, (face_1, face_2)),
    ]

    result = verify_one_key_assist(reports, overview)
    assert result.ok is True
    assert result.assignments == (1, 0)
    assert result.by_reward == 1
    assert result.by_name == 1


def test_verify_one_key_assist_rejects_duplicate_name_fallback_and_unread_row():
    rew_a, rew_other = _textured_patch(11), _textured_patch(22)
    face_1, face_2 = _textured_patch(201), _textured_patch(202)

    # Duplicate active place names cannot use unique-name fallback
    reports = [AssistReportRow("同名地产", rew_a, (face_1, face_2))]
    overview = [
        AssistOverviewRow("同名地产", True, rew_other, (face_1, face_2)),
        AssistOverviewRow("同名地产", True, rew_other, (face_1, face_2)),
    ]
    res_dup = verify_one_key_assist(reports, overview)
    assert res_dup.ok is False
    assert "同名行不唯一" in res_dup.detail

    # Unread placeholder report row (empty name) must be rejected
    res_unread = verify_one_key_assist([AssistReportRow("", None, ())], overview)
    assert res_unread.ok is False
    assert "未读全" in res_unread.detail
