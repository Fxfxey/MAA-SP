# Derived from Gloaming02/silverpalace-auto (MIT License, Copyright (c) 2026 Gloaming02)
"""Offline unit tests for `agent.coffee.matcher` using real `ui.npz` templates."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from agent.coffee.matcher import (
    CLAIM_COST_RED_ROI_X,
    CLAIM_COST_RED_ROI_Y,
    MENU_STAGE_COST_RED_ROI_X,
    MENU_STAGE_COST_RED_ROI_Y,
    UI_COORDS_1080P,
    detect_foam_target_and_arrow,
    detect_heat_deviation,
    detect_levels,
    detect_order_items,
    detect_redo_x_1080p,
    detect_selected_tiles,
    find_heat_goal_y,
    get_template_offset,
    is_claim_cost_red,
    is_heat_indicator_reached,
    is_level_highlighted,
    is_menu_stage_cost_red,
    is_next_button_ready,
    is_supplement_popup,
    list_template_keys,
    load_ui_templates,
    match_template,
    score_order_tiles,
    tile_center_1080p,
)


def _blank_1080p() -> np.ndarray:
    return np.zeros((1080, 1920, 3), dtype=np.uint8)


def _paste_template(frame: np.ndarray, key: str) -> None:
    templates = load_ui_templates()
    tmpl = templates[key]
    x, y = get_template_offset(key)
    h, w = tmpl.shape[:2]
    frame[y : y + h, x : x + w] = tmpl


def _make_distinct_icon(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    patch = rng.integers(30, 230, size=(106, 102, 3), dtype=np.uint8)
    cv2.circle(patch, (51, 53), 24, (240, 60 + seed * 20 % 180, 40), -1)
    cv2.rectangle(patch, (15, 15), (45, 45), (30, 220, 240), 3)
    return patch


def test_load_ui_templates_caches_and_exposes_expected_keys() -> None:
    first = load_ui_templates()
    second = load_ui_templates()
    assert first is second
    keys = set(list_template_keys())
    expected = {
        "daily",
        "start",
        "claim",
        "claim3",
        "cost",
        "exit",
        "again",
        "beans",
        "mix",
        "next",
        "paused",
        "endrun",
        "refill",
        "peak",
        "peakstart",
        "two",
        "done",
        "rating",
        "heat",
        "mark",
        "foam",
        "arrow",
    }
    assert expected.issubset(keys)
    assert not first["refill"].flags.writeable


def test_all_positioned_templates_self_match_above_099() -> None:
    templates = load_ui_templates()
    positioned = [k for k in list_template_keys() if f"{k}xy" in templates]
    assert len(positioned) >= 25

    for key in positioned:
        frame = _blank_1080p()
        _paste_template(frame, key)
        score = match_template(frame, key)
        assert score > 0.99, f"Template '{key}' self-match score too low: {score}"


def test_is_supplement_popup_true_when_refill_pasted_and_false_on_blank() -> None:
    blank = _blank_1080p()
    assert not is_supplement_popup(blank)

    popup = _blank_1080p()
    _paste_template(popup, "refill")
    assert is_supplement_popup(popup)


def test_is_claim_cost_red_distinguishes_red_vs_white_digits() -> None:
    blank = _blank_1080p()
    assert not is_claim_cost_red(blank)

    white_frame = _blank_1080p()
    white_frame[CLAIM_COST_RED_ROI_Y, CLAIM_COST_RED_ROI_X] = (245, 245, 245)  # BGR white
    assert not is_claim_cost_red(white_frame)

    red_frame = _blank_1080p()
    red_frame[CLAIM_COST_RED_ROI_Y, CLAIM_COST_RED_ROI_X] = (40, 45, 220)  # BGR red
    assert is_claim_cost_red(red_frame)


def test_is_menu_stage_cost_red_synthetic_and_real_captures() -> None:
    assert UI_COORDS_1080P["skip_exit"] == (621, 988)
    blank = _blank_1080p()
    assert not is_menu_stage_cost_red(blank)

    white_menu = _blank_1080p()
    white_menu[MENU_STAGE_COST_RED_ROI_Y, MENU_STAGE_COST_RED_ROI_X] = (235, 235, 235)
    assert not is_menu_stage_cost_red(white_menu)

    red_menu = _blank_1080p()
    red_menu[MENU_STAGE_COST_RED_ROI_Y, MENU_STAGE_COST_RED_ROI_X] = (35, 45, 220)
    assert is_menu_stage_cost_red(red_menu)

    captures_dir = Path(__file__).resolve().parents[2] / "docs" / "captures"
    cap_016 = captures_dir / "cap_016.png"
    cap_042 = captures_dir / "cap_042.png"
    cap_044 = captures_dir / "cap_044.png"
    if cap_016.is_file() and cap_044.is_file():
        img_016 = cv2.imread(str(cap_016))
        img_044 = cv2.imread(str(cap_044))
        assert img_016 is not None and not is_menu_stage_cost_red(img_016)
        assert img_044 is not None and is_menu_stage_cost_red(img_044)
    if cap_042.is_file():
        img_042 = cv2.imread(str(cap_042))
        assert img_042 is not None and is_claim_cost_red(img_042)


def test_detect_levels_and_highlight() -> None:
    frame = _blank_1080p()
    expected_stars = [3, 2, 1, 0]
    for idx, star_count in enumerate(expected_stars):
        y = round(270 + 106.67 * idx)
        # Bright unlocked card background in mean check region [y-38:y+6, 280:337]
        frame[y - 38 : y + 6, 280:337] = 200
        # Default bright star slots (not earned -> green channel >= 100)
        for sx in (97, 132, 168):
            frame[y - 12 : y + 12, sx - 13 : sx + 13] = (180, 180, 180)
        # Darken earned stars (green channel < 100 for > 90 pixels)
        for sx in (97, 132, 168)[:star_count]:
            frame[y - 12 : y + 12, sx - 13 : sx + 13] = (40, 40, 180)

    assert detect_levels(frame) == expected_stars
    assert not is_level_highlighted(frame, 3)

    hy = round(248 + 106.67 * 3)
    frame[hy - 10 : hy + 10, 50:58, 1] = 250
    assert is_level_highlighted(frame, 3)


def test_solid_ingredient_tiles_do_not_match_an_order() -> None:
    frame = _blank_1080p()
    frame[:] = (37, 54, 80)
    for step in (0, 1):
        assert detect_order_items(frame, step) is None
        assert not np.any(score_order_tiles(frame, step))


def test_tile_center_and_score_order_tiles_step0_and_step1() -> None:
    assert tile_center_1080p(0) == (1505, 268)
    assert tile_center_1080p(1) == (1650, 268)
    assert tile_center_1080p(3) == (1505, 494)
    with pytest.raises(ValueError):
        tile_center_1080p(-1)

    # Step 0: put distinct icons on 6 tiles, paste shrunk tile 1 into slot 0 and tile 4 into slot 1
    frame0 = _blank_1080p()
    icons = [_make_distinct_icon(i + 1) for i in range(7)]
    for j in range(6):
        cx, cy = tile_center_1080p(j)
        frame0[cy - 53 : cy + 53, cx - 51 : cx + 51] = icons[j]

    slot0_icon = cv2.resize(icons[1], (77, 80), interpolation=cv2.INTER_AREA)
    slot1_icon = cv2.resize(icons[4], (77, 80), interpolation=cv2.INTER_AREA)
    frame0[225:305, 146 + 10 : 146 + 10 + 77] = slot0_icon
    frame0[225:305, 146 + 111 : 146 + 111 + 77] = slot1_icon

    scores0 = score_order_tiles(frame0, step=0)
    assert len(scores0) == 4
    assert len(scores0[0]) == 6
    assert scores0[0][1] > 0.9
    assert scores0[1][4] > 0.9
    assert detect_order_items(frame0, step=0) == [1, 4]

    # Step 1: 7 tiles, paste tile 2 into slot 1 and tile 6 into slot 2
    frame1 = _blank_1080p()
    for j in range(7):
        cx, cy = tile_center_1080p(j)
        frame1[cy - 53 : cy + 53, cx - 51 : cx + 51] = icons[j]
    frame1[225:305, 146 + 111 : 146 + 111 + 77] = cv2.resize(
        icons[2], (77, 80), interpolation=cv2.INTER_AREA
    )
    frame1[225:305, 146 + 212 : 146 + 212 + 77] = cv2.resize(
        icons[6], (77, 80), interpolation=cv2.INTER_AREA
    )
    assert detect_order_items(frame1, step=1) == [2, 6]


def test_detect_selected_tiles_and_next_and_redo() -> None:
    frame = _blank_1080p()
    for idx in (0, 4):
        cx, cy = tile_center_1080p(idx)
        bx, by = cx + 44, cy - 43
        frame[by - 6 : by + 6, bx - 6 : bx + 6, 1] = 220
    assert detect_selected_tiles(frame, step=0) == [0, 4]

    assert not is_next_button_ready(frame)
    _paste_template(frame, "next")
    assert is_next_button_ready(frame)

    dimmed = frame.copy()
    dimmed[976:1000, 1650:1720, 1] = np.minimum(dimmed[976:1000, 1650:1720, 1], 120)
    assert not is_next_button_ready(dimmed)

    assert detect_redo_x_1080p(_blank_1080p()) == 347
    f_redo = _blank_1080p()
    _paste_template(f_redo, "redo")
    assert detect_redo_x_1080p(f_redo) == 479
    f_redo4 = _blank_1080p()
    _paste_template(f_redo4, "redo4")
    assert detect_redo_x_1080p(f_redo4) == 611


def test_heat_and_foam_matchers_and_invalid_frame() -> None:
    templates = load_ui_templates()
    frame = _blank_1080p()
    mark = templates["mark"]
    mh, mw = mark.shape[:2]
    frame[436 : 436 + mh, 1333 : 1333 + mw] = mark
    goal_y = find_heat_goal_y(frame)
    assert goal_y == 289 + (436 - 275)

    assert not is_heat_indicator_reached(frame, goal_y)
    frame[goal_y + 18 : goal_y + 27, 1268:1288, 2] = 200
    assert is_heat_indicator_reached(frame, goal_y)

    frame[goal_y : goal_y + 3, 1270:1286, 1] = 200
    assert detect_heat_deviation(frame, goal_y) == 0

    foam_frame = _blank_1080p()
    foam_frame[480:530, 1280:1291] = (100, 190, 235)  # BGR gold zone (50 rows)
    arrow = templates["arrow"]
    ah, aw = arrow.shape[:2]
    foam_frame[479 : 479 + ah, 1210 : 1210 + aw] = arrow
    detected = detect_foam_target_and_arrow(foam_frame)
    assert detected is not None
    foam_goal, arrow_y = detected
    assert abs(foam_goal - 504.5) < 1.0
    assert arrow_y == (479 - 240) + 266

    with pytest.raises(ValueError):
        match_template(np.zeros((720, 1280, 3), dtype=np.uint8), "daily")
