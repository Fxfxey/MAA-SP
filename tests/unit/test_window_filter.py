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
