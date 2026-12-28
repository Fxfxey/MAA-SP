"""Offline tests with synthetic frames. No desktop input or real windows."""

from pathlib import Path

import numpy as np
import pytest

from agent.lifecycle import launcher_helper
from agent.lifecycle.launcher_helper import LauncherAutoStarter, matches_launcher
from agent.lifecycle.window_filter import WindowCandidate

WINDOW = WindowCandidate(42, "Launcher", "Qt", True)
BOX = (10, 20, 100, 30)


@pytest.fixture(autouse=True)
def isolate_debug_frames(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


def _starter(items, clicks, *, change=None):
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    fresh = frame.copy()
    if change == "frame":
        fresh[:] = 255
    if change == "popup":
        fresh[-1, -1] = 255
    final = fresh.copy()
    if change == "late_popup":
        final[-1, -1] = 255
    frames = iter([frame, fresh, final])
    windows = iter([WINDOW, None if change == "window" else WINDOW, WINDOW])

    def click(hwnd, x, y):
        clicks.append((hwnd, x, y))
        return True

    return LauncherAutoStarter(
        process_names=("SilverPalaceLauncherCN.exe",),
        find_window_fn=lambda names: next(windows),
        capture_fn=lambda hwnd: next(frames),
        click_fn=click,
        ocr_fn=lambda image: items + ([("取消", BOX)] if image[-1, -1].any() else []),
    )


@pytest.mark.parametrize("text", ["开始游戏", " 启动游戏 ", "进入游戏", "Play", "START GAME"])
def test_launcher_clicks_unique_button_in_client_coordinates(text: str) -> None:
    clicks = []
    assert _starter([(text, BOX)], clicks).tick()
    assert clicks == [(42, 90, 52)]


def test_global_waiting_then_ready_clicks_once() -> None:
    # Global launcher, 1620x920 client downscaled to 1268x720 for OCR.
    frame = np.zeros((920, 1620, 3), dtype=np.uint8)
    waiting = [("等待中", (1077, 562, 64, 29))]
    ready = [("开始游戏", (1065, 561, 86, 27))]
    observations = iter([waiting, waiting, ready, ready])
    clicks = []
    starter = LauncherAutoStarter(
        ("SilverPalaceLauncherGlobal.exe",),
        find_window_fn=lambda _: WINDOW,
        capture_fn=lambda _: frame,
        ocr_fn=lambda _: next(observations),
        click_fn=lambda *args: clicks.append(args) is None,
    )
    assert not starter.tick()
    assert not starter.tick()
    assert not clicks
    assert not Path("debug").exists()
    assert starter.tick()
    assert not starter.tick()
    assert clicks == [(42, 1416, 734)]


@pytest.mark.parametrize("extra", ["取消", "开始游戏", "等待中", "请勿启动游戏"])
def test_waiting_with_conflicting_text_stops(extra: str) -> None:
    clicks = []
    starter = _starter([("等待中", (1077, 562, 64, 29)), (extra, BOX)], clicks)
    assert not starter.tick()
    assert not starter.tick()
    assert not clicks
    assert len(list(Path("debug").glob("launcher_unknown_*.png"))) == 1


@pytest.mark.parametrize(
    "labels",
    [
        ["无法开始游戏"],
        ["请勿启动游戏"],
        ["开始游戏", "正在更新"],
        ["继续下载", "启动游戏"],
        ["Play", "Downloading"],
        ["Play", "Start"],
        ["确认", "进入游戏"],
        ["开始游戏", "取消"],
        ["游戏中", "开始游戏"],
        ["Play now"],
        [],
    ],
)
def test_launcher_refuses_ambiguous_or_blocked_buttons(labels: list[str]) -> None:
    clicks = []
    assert not _starter([(text, BOX) for text in labels], clicks).tick()
    assert not clicks


@pytest.mark.parametrize("box", [(-1, 0, 30, 30), (0, 0, 0, 8), (1270, 715, 30, 20)])
def test_launcher_rejects_invalid_boxes(box) -> None:
    clicks = []
    assert not _starter([("开始游戏", box)], clicks).tick()
    assert not clicks


@pytest.mark.parametrize("change", ["frame", "window", "popup", "late_popup"])
def test_launcher_rechecks_before_click(change: str) -> None:
    clicks = []
    starter = _starter([("开始游戏", BOX)], clicks, change=change)
    assert not starter.tick()
    assert not starter.tick()
    assert not clicks
    assert len(list(Path("debug").glob("launcher_unknown_*.png"))) == 1


def test_same_name_in_another_installation_is_not_a_match(tmp_path: Path) -> None:
    root = tmp_path / "install"
    name = "SilverPalaceLauncherCN.exe"
    assert matches_launcher(root / "bin" / name, name, root)
    assert not matches_launcher(tmp_path / "install2" / name, name, root)
    assert not matches_launcher(root / "SilverPalaceLauncherGlobal.exe", name, root)
    assert not matches_launcher(None, name, root)


@pytest.mark.parametrize("foreground,owner", [(42, 42), (11, 42), (42, 11)])
def test_window_messages_only_target_uncovered_foreground_window(
    foreground: int, owner: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    sent = []
    user32 = SimpleNamespace(
        ClientToScreen=lambda hwnd, point: True,
        WindowFromPoint=lambda point: owner,
        GetForegroundWindow=lambda: foreground,
        PostMessageW=lambda *args: sent.append(args) is None,
    )
    monkeypatch.setattr(launcher_helper, "_load_win32_apis", lambda: (user32, None, None))
    success = launcher_helper.click_launcher(42, 25, 60)
    if foreground == owner == 42:
        assert success
        assert sent == [(42, 0x0201, 1, (60 << 16) | 25), (42, 0x0202, 0, (60 << 16) | 25)]
    else:
        assert not success
        assert not sent
