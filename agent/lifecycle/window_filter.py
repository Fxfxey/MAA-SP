"""Pure window matching and executable path validation for Silver Palace."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

GAME_WINDOW_TITLE = "SilverPalace"
GAME_WINDOW_TITLES: tuple[str, ...] = ("SilverPalace", "Silver Palace", "白银之城")
EXCLUDED_WINDOW_CLASSES: frozenset[str] = frozenset({"CabinetWClass", "ExploreWClass"})


@dataclass(frozen=True, slots=True)
class WindowCandidate:
    """Metadata describing a top-level Win32 window."""

    hwnd: int
    title: str
    class_name: str
    visible: bool
    minimized: bool = False
    client_width: int = 0
    client_height: int = 0


def _normalize_expected_titles(expected_title: str | Sequence[str]) -> frozenset[str]:
    if isinstance(expected_title, str):
        cleaned = expected_title.strip()
        return frozenset({cleaned}) if cleaned else frozenset()
    return frozenset(title.strip() for title in expected_title if title.strip())


def select_game_window(
    candidates: Sequence[WindowCandidate],
    *,
    expected_title: str | Sequence[str] = GAME_WINDOW_TITLES,
    expected_class: str | None = None,
) -> WindowCandidate | None:
    """Return the first valid Silver Palace window, excluding Explorer folder windows."""
    allowed_titles = _normalize_expected_titles(expected_title)
    for item in candidates:
        if not item.visible:
            continue
        if item.title.strip() not in allowed_titles:
            continue
        if item.class_name in EXCLUDED_WINDOW_CLASSES:
            continue
        if expected_class is not None and item.class_name != expected_class:
            continue
        return item
    return None


def validate_executable_path(raw_path: str) -> Path:
    """Validate and normalize a user-supplied .exe path for launcher or game."""
    cleaned = raw_path.strip().strip('"').strip("'")
    if not cleaned:
        raise ValueError("未配置游戏或启动器可执行文件路径")
    path = Path(cleaned)
    if path.suffix.lower() != ".exe":
        raise ValueError(f"无效的可执行文件类型（必须为 .exe）: {path.name}")
    return path
