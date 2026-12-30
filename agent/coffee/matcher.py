# Derived from Gloaming02/silverpalace-auto (MIT License, Copyright (c) 2026 Gloaming02)
"""Pure OpenCV/NumPy screen matching utilities for the Silver Palace coffee shop mini-game."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

DEFAULT_UI_NPZ_PATH: Path = Path(__file__).resolve().parent / "assets" / "ui.npz"
EXPECTED_FRAME_SHAPE: tuple[int, int, int] = (1080, 1920, 3)

# Safety red-line constants (1920x1080 client coordinates)
REFILL_MATCH_THRESHOLD: float = 0.8
REFILL_CANCEL_COORD_1080P: tuple[int, int] = (788, 763)
CLAIM_COST_RED_ROI_Y: slice = slice(925, 952)
CLAIM_COST_RED_ROI_X: slice = slice(1332, 1362)
CLAIM_COST_RED_PIXEL_THRESHOLD: int = 30
MENU_STAGE_COST_RED_ROI_Y: slice = slice(215, 260)
MENU_STAGE_COST_RED_ROI_X: slice = slice(780, 885)
MENU_STAGE_COST_RED_PIXEL_THRESHOLD: int = 30

# Fast-farm constants (7th daily level "理论与实践", 0-based index 6)
FAST_CUPS: int = 5
FAST_LEVEL_INDEX: int = 6

# Proven 1920x1080 UI click coordinates ported from silverpalace-auto
UI_COORDS_1080P: dict[str, tuple[int, int]] = {
    "peak_tab": (422, 124),
    "peak_start": (1645, 940),
    "peak_continue": (960, 860),
    "daily_start": (1666, 933),
    "skip_exit": (621, 988),
    "exit": (705, 990),
    "retry_fail": (1210, 990),
    "retry_claim": (1213, 988),
    "claim3": (1298, 988),
    "claim_daily": (1205, 990),
    "reset_ok": (1135, 640),
    "endrun_ok": (1131, 640),
    "pause_quit": (190, 985),  # Exit button in the 1920x1080 cap_069 pause frame.
    "next": (1610, 988),
    "idle": (1344, 842),
}


@lru_cache(maxsize=1)
def load_ui_templates(npz_path: Path = DEFAULT_UI_NPZ_PATH) -> dict[str, np.ndarray]:
    """Load and cache all template arrays and `*xy` offsets from `ui.npz`."""
    resolved = Path(npz_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"咖啡工坊模板文件不存在: {resolved.name}")
    with np.load(resolved, allow_pickle=False) as archive:
        templates: dict[str, np.ndarray] = {}
        for key in archive.files:
            arr = np.ascontiguousarray(archive[key])
            arr.flags.writeable = False
            templates[key] = arr
    return templates


def list_template_keys(npz_path: Path = DEFAULT_UI_NPZ_PATH) -> tuple[str, ...]:
    """Return sorted image template names (excluding `*xy` coordinate keys)."""
    templates = load_ui_templates(npz_path)
    return tuple(sorted(k for k in templates if not k.endswith("xy")))


def get_template_offset(key: str, *, npz_path: Path = DEFAULT_UI_NPZ_PATH) -> tuple[int, int]:
    """Return the `(x, y)` top-left offset in 1920x1080 space for a template key."""
    templates = load_ui_templates(npz_path)
    offset_key = f"{key}xy"
    if offset_key not in templates:
        raise KeyError(f"模板 '{key}' 不存在对应的位置偏移键 '{offset_key}'")
    xy = templates[offset_key]
    return (int(xy[0]), int(xy[1]))


def _validate_frame(frame: np.ndarray) -> None:
    if frame.ndim != 3 or frame.shape != EXPECTED_FRAME_SHAPE:
        raise ValueError(f"咖啡工坊识别需要 1920x1080 BGR 图像，实际形状为 {frame.shape}")


def match_template(
    frame: np.ndarray,
    key: str,
    *,
    npz_path: Path = DEFAULT_UI_NPZ_PATH,
) -> float:
    """Run normalized cross-correlation (`TM_CCOEFF_NORMED`) around template's expected ROI."""
    _validate_frame(frame)
    templates = load_ui_templates(npz_path)
    offset_key = f"{key}xy"
    if key not in templates or offset_key not in templates:
        raise KeyError(f"未在 ui.npz 中找到模板或偏移键: '{key}' / '{offset_key}'")

    template = templates[key]
    x, y = int(templates[offset_key][0]), int(templates[offset_key][1])
    height, width = template.shape[:2]

    y0 = max(0, y - 5)
    y1 = min(frame.shape[0], y + height + 5)
    x0 = max(0, x - 10)
    x1 = min(frame.shape[1], x + width + 10)
    roi = frame[y0:y1, x0:x1]
    result = cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED)
    return float(result.max())


def detect_levels(frame: np.ndarray) -> list[int]:
    """Detect unlocked daily levels and their earned star counts (0..3) from the level list."""
    _validate_frame(frame)
    stars_by_level: list[int] = []
    for idx in range(7):
        y = round(270 + 106.67 * idx)
        if float(frame[y - 38 : y + 6, 280:337].mean()) < 155.0:
            break
        stars = sum(
            int((frame[y - 12 : y + 12, x - 13 : x + 13, 1] < 100).sum()) > 90
            for x in (97, 132, 168)
        )
        stars_by_level.append(int(stars))
    return stars_by_level


def is_level_highlighted(frame: np.ndarray, level_index: int) -> bool:
    """Return True when the bright selection bar next to `level_index` is active."""
    _validate_frame(frame)
    if not 0 <= level_index < 7:
        raise ValueError(f"日常关卡索引越界 (0..6): {level_index}")
    y = round(248 + 106.67 * level_index)
    return int(frame[y - 20 : y + 20, 50:58, 1].max()) >= 230


def tile_center_1080p(index: int) -> tuple[int, int]:
    """Return the `(x, y)` click center in 1920x1080 space for ingredient tile `index`."""
    if index < 0:
        raise ValueError(f"材料槽索引不能为负数: {index}")
    return (1505 + 145 * (index % 3), 268 + 226 * (index // 3))


def score_order_tiles(frame: np.ndarray, step: int) -> list[list[float]]:
    """Compute a `(4, 6 + step)` match-score matrix between order slots and option tiles."""
    _validate_frame(frame)
    if step not in (0, 1):
        raise ValueError(f"点单步骤仅支持 0 或 1，实际为 {step}")

    order_strip = frame[210:330, 146:567]
    per_tile: list[list[float]] = []
    for tile_idx in range(6 + step):
        cx, cy = tile_center_1080p(tile_idx)
        tile_crop = frame[cy - 53 : cy + 53, cx - 51 : cx + 51]
        resized = cv2.resize(tile_crop, (77, 80), interpolation=cv2.INTER_AREA)[5:-5, 5:-5]
        # OpenCV returns a perfect normalized correlation for a constant template.
        if not np.any(resized != resized[0, 0]):
            per_tile.append([0.0] * 4)
            continue
        matched = cv2.matchTemplate(order_strip, resized, cv2.TM_CCOEFF_NORMED)
        per_tile.append(
            [
                round(float(matched[:, max(0, slot * 101 + 2) : slot * 101 + 40].max()), 3)
                for slot in range(4)
            ]
        )
    transposed = np.asarray(per_tile, dtype=np.float64).T
    return [[float(val) for val in row] for row in transposed.tolist()]


def detect_order_items(frame: np.ndarray, step: int) -> list[int] | None:
    """Select target ingredient tile indices required by the current customer order."""
    scores = np.asarray(score_order_tiles(frame, step), dtype=np.float64)
    if step == 0:
        primary = int(scores[0, :3].argmax())
        if float(scores[0, primary]) < 0.69:
            return None
        items = [primary]
        extra = scores[1:, 3:]
        flat_idx = int(extra.argmax())
        row_idx, col_idx = divmod(flat_idx, extra.shape[1])
        if float(extra[row_idx, col_idx]) > 0.71:
            items.append(col_idx + 3)
        return items

    items = []
    for row in scores[1:]:
        best_tile = int(row.argmax())
        if float(row[best_tile]) > 0.71:
            items.append(best_tile)
    return items or None


def detect_selected_tiles(frame: np.ndarray, step: int) -> list[int]:
    """Return indices of currently selected ingredient tiles based on their green badge."""
    _validate_frame(frame)
    if step not in (0, 1):
        raise ValueError(f"点单步骤仅支持 0 或 1，实际为 {step}")

    selected: list[int] = []
    for tile_idx in range(6 + step):
        cx, cy = tile_center_1080p(tile_idx)
        badge_x = cx + 44
        badge_y = cy - 43
        patch = frame[badge_y - 8 : badge_y + 8, badge_x - 8 : badge_x + 8, 1]
        if int((patch > 145).sum()) > 30:
            selected.append(tile_idx)
    return selected


def is_claim_cost_red(frame: np.ndarray) -> bool:
    """Return True when the reward stamina cost digits are red (insufficient stamina)."""
    _validate_frame(frame)
    roi = frame[CLAIM_COST_RED_ROI_Y, CLAIM_COST_RED_ROI_X]
    red_pixels = int(((roi[:, :, 2] > 150) & (roi[:, :, 1] < 100)).sum())
    return red_pixels > CLAIM_COST_RED_PIXEL_THRESHOLD


def is_menu_stage_cost_red(frame: np.ndarray) -> bool:
    """Return True when the daily menu stage stamina-cost pill is red (< 20 stamina)."""
    _validate_frame(frame)
    roi = frame[MENU_STAGE_COST_RED_ROI_Y, MENU_STAGE_COST_RED_ROI_X]
    red_pixels = int(((roi[:, :, 2] > 150) & (roi[:, :, 1] < 100)).sum())
    return red_pixels > MENU_STAGE_COST_RED_PIXEL_THRESHOLD


def is_claim_receipt(frame: np.ndarray) -> bool:
    """Exit and retry controls alone also occur on a failed round."""
    return (
        match_template(frame, "done") > 0.8
        and match_template(frame, "exit") > 0.8
        and match_template(frame, "again") > 0.78
        and match_template(frame, "failed") <= 0.84
        and match_template(frame, "claim") <= 0.75
        and match_template(frame, "claim3") <= 0.75
    )


def is_fast_menu_ready(frame: np.ndarray) -> bool:
    return (
        match_template(frame, "daily") > 0.79
        and match_template(frame, "start") > 0.78
        and is_level_highlighted(frame, FAST_LEVEL_INDEX)
        and not is_menu_stage_cost_red(frame)
    )


def is_fast_reward_ready(frame: np.ndarray) -> bool:
    return (
        match_template(frame, "claim3") > 0.75
        and match_template(frame, "skip3") > 0.75
        and match_template(frame, "failed") <= 0.84
        and not is_claim_cost_red(frame)
    )


def is_supplement_popup(
    frame: np.ndarray,
    *,
    threshold: float = REFILL_MATCH_THRESHOLD,
    npz_path: Path = DEFAULT_UI_NPZ_PATH,
) -> bool:
    """Return True when the stamina supplement popup ('空闲行程补充') is visible."""
    return match_template(frame, "refill", npz_path=npz_path) > threshold


def detect_redo_x_1080p(
    frame: np.ndarray,
    *,
    npz_path: Path = DEFAULT_UI_NPZ_PATH,
) -> int:
    """Return the X coordinate (1920x1080) of the visible undo/reset button in play mode."""
    if match_template(frame, "redo4", npz_path=npz_path) > 0.68:
        return 611
    if match_template(frame, "redo", npz_path=npz_path) > 0.68:
        return 479
    return 347


def is_next_button_ready(
    frame: np.ndarray,
    *,
    npz_path: Path = DEFAULT_UI_NPZ_PATH,
) -> bool:
    """Return True when the active green '下一步' button is ready to click."""
    return (
        match_template(frame, "next", npz_path=npz_path) > 0.68
        and int(frame[976:1000, 1650:1720, 1].max()) > 195
    )


def find_heat_goal_y(
    frame: np.ndarray,
    *,
    npz_path: Path = DEFAULT_UI_NPZ_PATH,
) -> int | None:
    """Locate the target Y coordinate of the heat-control sweet spot (`mark` template)."""
    _validate_frame(frame)
    templates = load_ui_templates(npz_path)
    matched = cv2.matchTemplate(frame[275:805, 1320:1460], templates["mark"], cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(matched)
    if float(max_val) < 0.62:
        return None
    return 289 + int(max_loc[1])


def is_heat_indicator_reached(frame: np.ndarray, goal_y: int) -> bool:
    """Return True when the rising heat bar reaches the release trigger band below `goal_y`."""
    _validate_frame(frame)
    y0 = max(0, min(frame.shape[0] - 1, goal_y + 18))
    y1 = max(y0 + 1, min(frame.shape[0], goal_y + 27))
    return float((frame[y0:y1, 1268:1288, 2] > 140).mean()) > 0.55


def detect_heat_deviation(frame: np.ndarray, goal_y: int) -> int | None:
    """Measure post-release heat line deviation in pixels relative to `goal_y`."""
    _validate_frame(frame)
    line = np.where((frame[280:795, 1270:1286, 1] > 135).mean(axis=1) > 0.65)[0]
    if len(line) == 0:
        return None
    return int(line[0]) + 280 - goal_y


def detect_foam_target_and_arrow(
    frame: np.ndarray,
    *,
    npz_path: Path = DEFAULT_UI_NPZ_PATH,
) -> tuple[float, int] | None:
    """Detect `(gold_zone_center_y, arrow_y)` during the milk-foaming mini-game."""
    _validate_frame(frame)
    bar = frame[280:790, 1280:1291]
    bright = (
        (bar[:, :, 2].mean(axis=1) > 206)
        & (bar[:, :, 1].mean(axis=1) > 155)
        & (bar[:, :, 0].mean(axis=1) < 195)
    )
    pos = np.where(bright)[0]
    templates = load_ui_templates(npz_path)
    matched = cv2.matchTemplate(frame[240:830, 1205:1270], templates["arrow"], cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(matched)
    if 20 < len(pos) < 100 and float(max_val) > 0.51:
        arrow_y = int(max_loc[1]) + 266
        goal_y = float(280.0 + float(np.median(pos)))
        return (goal_y, arrow_y)
    return None
