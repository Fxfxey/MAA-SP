"""Unit tests for Silver Palace window filtering and executable validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent.lifecycle.window_filter import (
    WindowCandidate,
    select_game_window,
    validate_executable_path,
)


def test_select_game_window_skips_explorer_and_hidden() -> None:
    candidates = [
        WindowCandidate(hwnd=1, title="SilverPalace", class_name="CabinetWClass", visible=True),
        WindowCandidate(hwnd=2, title="SilverPalace", class_name="UnrealWindow", visible=False),
        WindowCandidate(hwnd=3, title="OtherGame", class_name="UnrealWindow", visible=True),
        WindowCandidate(hwnd=4, title="SilverPalace", class_name="UnrealWindow", visible=True),
    ]
    matched = select_game_window(candidates)
    assert matched is not None
    assert matched.hwnd == 4


@pytest.mark.parametrize(
    "title", ["SilverPalace", "Silver Palace", "  Silver Palace  ", "白银之城"]
)
def test_select_game_window_matches_all_default_titles_and_skips_explorer(title: str) -> None:
    candidates = [
        WindowCandidate(hwnd=11, title=title, class_name="ExploreWClass", visible=True),
        WindowCandidate(hwnd=12, title=title, class_name="UnrealWindow", visible=True),
    ]
    matched = select_game_window(candidates, expected_class="UnrealWindow")
    assert matched is not None
    assert matched.hwnd == 12


def test_select_game_window_accepts_str_or_sequence_expected_title() -> None:
    candidates = [
        WindowCandidate(hwnd=20, title="Silver Palace", class_name="UnrealWindow", visible=True),
        WindowCandidate(hwnd=21, title="白银之城", class_name="UnrealWindow", visible=True),
    ]
    assert select_game_window(candidates, expected_title="白银之城") == candidates[1]
    assert (
        select_game_window(candidates, expected_title=("SilverPalace", "白银之城"))
        == (candidates[1])
    )
    assert select_game_window(candidates, expected_title="NonExistent") is None


def test_select_game_window_respects_expected_class() -> None:
    candidates = [
        WindowCandidate(hwnd=10, title="SilverPalace", class_name="UnityWndClass", visible=True),
    ]
    assert select_game_window(candidates, expected_class="UnrealWindow") is None
    assert select_game_window(candidates, expected_class="UnityWndClass") == candidates[0]


def test_validate_executable_path() -> None:
    assert validate_executable_path('"D:\\Games\\SilverPalace\\launcher.exe"') == Path(
        r"D:\Games\SilverPalace\launcher.exe"
    )
    with pytest.raises(ValueError):
        validate_executable_path("")
    with pytest.raises(ValueError):
        validate_executable_path(r"D:\Games\SilverPalace\readme.txt")
