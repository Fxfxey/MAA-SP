# Derived from Gloaming02/silverpalace-auto (MIT License, Copyright (c) 2026 Gloaming02)
"""In-memory coffee UI frames and a controller with no desktop input."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from agent.coffee.matcher import (
    CLAIM_COST_RED_ROI_X,
    CLAIM_COST_RED_ROI_Y,
    MENU_STAGE_COST_RED_ROI_X,
    MENU_STAGE_COST_RED_ROI_Y,
    get_template_offset,
    load_ui_templates,
    tile_center_1080p,
)


def _blank() -> np.ndarray:
    return np.zeros((1080, 1920, 3), dtype=np.uint8)


def _paste(frame: np.ndarray, *keys: str) -> np.ndarray:
    templates = load_ui_templates()
    for key in keys:
        tmpl = templates[key]
        x, y = get_template_offset(key)
        h, w = tmpl.shape[:2]
        frame[y : y + h, x : x + w] = tmpl
    return frame


def _icon(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    patch = rng.integers(30, 130, size=(106, 102, 3), dtype=np.uint8)
    cv2.circle(patch, (51, 53), 24, (240, 50 + (seed * 25) % 180, 30), -1)
    cv2.rectangle(patch, (14, 14), (44, 44), (40, 210, 240), 3)
    # Keep top-right badge area dark so unselected tiles do not trigger green-badge check.
    patch[:20, -20:] = 20
    return patch


_ICONS = [_icon(i + 1) for i in range(7)]


def _make_daily_menu_frame(
    stars: list[int],
    *,
    highlighted: int | None = None,
    red_stage_cost: bool = False,
) -> np.ndarray:
    frame = _paste(_blank(), "daily", "start")
    for idx, count in enumerate(stars):
        y = round(270 + 106.67 * idx)
        frame[y - 38 : y + 6, 280:337] = 200
        for sx in (97, 132, 168):
            frame[y - 12 : y + 12, sx - 13 : sx + 13] = (180, 180, 180)
        for sx in (97, 132, 168)[:count]:
            frame[y - 12 : y + 12, sx - 13 : sx + 13] = (40, 40, 180)
    if highlighted is not None:
        hy = round(248 + 106.67 * highlighted)
        frame[hy - 15 : hy + 15, 50:58, 1] = 250
    if red_stage_cost:
        frame[MENU_STAGE_COST_RED_ROI_Y, MENU_STAGE_COST_RED_ROI_X] = (35, 45, 220)
    return frame


def _make_play_frame(step: int, target_tile: int, *, selected: bool) -> np.ndarray:
    frame = _paste(_blank(), "beans" if step == 0 else "mix")
    for j in range(6 + step):
        cx, cy = tile_center_1080p(j)
        frame[cy - 53 : cy + 53, cx - 51 : cx + 51] = _ICONS[j]
    slot_x = 146 + (10 if step == 0 else 111)
    frame[225:305, slot_x : slot_x + 77] = cv2.resize(
        _ICONS[target_tile], (77, 80), interpolation=cv2.INTER_AREA
    )
    if selected:
        cx, cy = tile_center_1080p(target_tile)
        bx, by = cx + 44, cy - 43
        frame[by - 6 : by + 6, bx - 6 : bx + 6, 1] = 220
        _paste(frame, "next")
    return frame


def _make_claim3_frame(*, red_cost: bool) -> np.ndarray:
    frame = _paste(_blank(), "skip3", "claim3")
    color = (30, 40, 225) if red_cost else (245, 245, 245)
    frame[CLAIM_COST_RED_ROI_Y, CLAIM_COST_RED_ROI_X] = color
    return frame


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def monotonic(self) -> float:
        return self.now

    def sleep(self, sec: float) -> None:
        self.now += sec


class FakeFrameController:
    """Deterministic in-memory FrameController double for unit tests."""

    def __init__(
        self,
        frame_provider: Callable[[FakeFrameController], np.ndarray],
        debug_dir: Path,
        *,
        on_click: Callable[[int, int], None] | None = None,
        on_key: Callable[[int], None] | None = None,
        support_key_hold: bool = False,
    ) -> None:
        self._provider = frame_provider
        self._debug_dir = debug_dir
        self._on_click = on_click
        self._on_key = on_key
        self.clicks: list[tuple[int, int]] = []
        self.moves: list[tuple[int, int]] = []
        self.keys: list[int] = []
        self.long_presses: list[tuple[int, int]] = []
        self.key_events: list[tuple[str, int]] = []
        self.saved_tags: list[tuple[str, Path]] = []
        self.screencap_calls = 0
        if support_key_hold:
            self.key_down = self._key_down  # type: ignore[method-assign]
            self.key_up = self._key_up  # type: ignore[method-assign]

    def _key_down(self, vk_code: int) -> None:
        self.key_events.append(("down", vk_code))

    def _key_up(self, vk_code: int) -> None:
        self.key_events.append(("up", vk_code))

    def screencap_1080p(self) -> np.ndarray:
        self.screencap_calls += 1
        return self._provider(self)

    def click_1080p(self, x: int, y: int) -> None:
        self.clicks.append((x, y))
        if self._on_click is not None:
            self._on_click(x, y)

    def move_1080p(self, x: int, y: int) -> None:
        self.moves.append((x, y))

    def swipe_1080p(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
        _ = (x1, y1, x2, y2, duration_ms)

    def click_key(self, vk_code: int) -> None:
        self.keys.append(vk_code)
        if self._on_key is not None:
            self._on_key(vk_code)

    def long_press_key(self, vk_code: int, duration_ms: int) -> None:
        self.long_presses.append((vk_code, duration_ms))

    def save_debug_frame(self, frame_1080p: np.ndarray, tag: str) -> Path:
        self._debug_dir.mkdir(parents=True, exist_ok=True)
        out = self._debug_dir / f"{len(self.saved_tags):02d}_{tag}.png"
        ok, encoded = cv2.imencode(".png", frame_1080p)
        assert ok
        out.write_bytes(encoded.tobytes())
        self.saved_tags.append((tag, out))
        return out
