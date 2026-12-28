"""Unit tests for GameLifecycleManager and CloseGamePCAction."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agent.lifecycle.actions import CloseGamePCAction
from agent.lifecycle.process_manager import GameLifecycleManager, LifecycleError
from agent.lifecycle.server_profile import DIRECT_SHIPPING_REL
from agent.lifecycle.window_filter import WindowCandidate


class FakeProcessBackend:
    """In-memory ProcessBackend for deterministic lifecycle unit tests."""

    def __init__(
        self,
        window_snapshots: list[list[WindowCandidate]],
        pids_by_name: dict[str, list[int]] | None = None,
    ) -> None:
        self._snapshots = window_snapshots
        self._snapshot_idx = 0
        self._pids_by_name = pids_by_name or {}
        self.launched: list[Path] = []
        self.closed_hwnds: list[int] = []
        self.terminated_pids: list[int] = []
        self._now = 0.0

    def launch(self, exe_path: Path, args: Sequence[str] = ()) -> int:
        self.launched.append(exe_path)
        return 4242

    def list_windows(self) -> list[WindowCandidate]:
        idx = min(self._snapshot_idx, len(self._snapshots) - 1)
        self._snapshot_idx += 1
        return list(self._snapshots[idx])

    def window_executable(self, hwnd: int) -> Path | None:
        return self.launched[0].parent / DIRECT_SHIPPING_REL if self.launched else None

    def find_pids_by_name(self, process_name: str) -> list[int]:
        return list(self._pids_by_name.get(process_name, []))

    def request_close_window(self, hwnd: int) -> bool:
        self.closed_hwnds.append(hwnd)
        return True

    def terminate_pid(self, pid: int) -> bool:
        self.terminated_pids.append(pid)
        return True

    def sleep(self, seconds: float) -> None:
        self._now += seconds

    def monotonic(self) -> float:
        return self._now


def _game_win(hwnd: int = 100, title: str = "SilverPalace") -> WindowCandidate:
    return WindowCandidate(hwnd=hwnd, title=title, class_name="UnrealWindow", visible=True)


def test_launch_reuses_existing_window(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeProcessBackend([[_game_win(101, title="Silver Palace")]])
    expected = Path(r"D:\Games\SilverPalace") / DIRECT_SHIPPING_REL
    monkeypatch.setattr(backend, "window_executable", lambda hwnd: expected)
    manager = GameLifecycleManager(backend=backend)
    result = manager.launch_and_wait(r"D:\Games\SilverPalace\launcher.exe")
    assert result.launched_new_process is False
    assert result.window.hwnd == 101
    assert backend.launched == []


@pytest.mark.parametrize("image", [None, Path("Global") / DIRECT_SHIPPING_REL])
@pytest.mark.parametrize("preexisting", [True, False])
def test_launch_rejects_unverified_or_other_server(
    image: Path | None, preexisting: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = FakeProcessBackend([[_game_win()]] if preexisting else [[], [_game_win()]])
    monkeypatch.setattr(backend, "window_executable", lambda hwnd: image)
    with pytest.raises(LifecycleError, match="所选启动器"):
        GameLifecycleManager(backend).launch_and_wait("CN/Launcher.exe")
    assert len(backend.launched) == (0 if preexisting else 1)


def test_launch_rejects_multiple_game_windows() -> None:
    backend = FakeProcessBackend([[_game_win(1), _game_win(2)]])
    with pytest.raises(LifecycleError, match="多个游戏窗口"):
        GameLifecycleManager(backend).launch_and_wait("Launcher.exe")
    assert not backend.launched


def test_launch_waits_until_window_appears() -> None:
    backend = FakeProcessBackend([[], [], [_game_win(202, title="白银之城")]])
    manager = GameLifecycleManager(backend=backend)
    result = manager.launch_and_wait(
        r"D:\Games\SilverPalace\launcher.exe",
        timeout_sec=10.0,
        poll_interval_sec=1.0,
    )
    assert result.launched_new_process is True
    assert result.pid == 4242
    assert result.window.hwnd == 202
    assert len(backend.launched) == 1


def test_launch_timeout_raises_lifecycle_error() -> None:
    backend = FakeProcessBackend([[]])
    manager = GameLifecycleManager(backend=backend)
    with pytest.raises(LifecycleError, match="超时"):
        manager.launch_and_wait(
            r"D:\Games\SilverPalace\launcher.exe",
            timeout_sec=2.0,
            poll_interval_sec=1.0,
        )


def test_launcher_clicks_only_once_even_if_game_is_slow() -> None:
    backend = FakeProcessBackend([[]] * 15 + [[_game_win()]])
    calls = []

    def tick() -> bool:
        calls.append(backend.monotonic())
        return len(calls) >= 2

    result = GameLifecycleManager(backend).launch_and_wait("Launcher.exe", launcher_tick=tick)
    assert result.window.hwnd == 100
    assert calls == [0, 3]


def test_launcher_failure_stops_auto_clicking() -> None:
    backend = FakeProcessBackend([[]] * 6 + [[_game_win()]])
    calls = []

    def tick() -> bool:
        calls.append(backend.monotonic())
        raise OSError("capture failed")

    GameLifecycleManager(backend).launch_and_wait("Launcher.exe", launcher_tick=tick)
    assert calls == [0]


def test_close_game_graceful_success() -> None:
    backend = FakeProcessBackend([[_game_win(303)], []])
    manager = GameLifecycleManager(backend=backend)
    result = manager.close_game(graceful_timeout_sec=5.0)
    assert result.graceful_closed is True
    assert result.terminated_pids == ()
    assert backend.closed_hwnds == [303]


def test_close_game_falls_back_to_terminate_and_closes_launcher() -> None:
    backend = FakeProcessBackend(
        window_snapshots=[[_game_win(404)], [_game_win(404)], [_game_win(404)]],
        pids_by_name={
            "SilverPalaceClient-Win64-Shipping.exe": [5001],
            "SilverPalaceLauncherGlobal.exe": [6001],
        },
    )
    manager = GameLifecycleManager(backend=backend)
    result = manager.close_game(
        close_launcher=True,
        launcher_process_name="SilverPalaceLauncherGlobal.exe",
        graceful_timeout_sec=1.0,
        poll_interval_sec=0.5,
    )
    assert result.graceful_closed is False
    assert result.terminated_pids == (5001,)
    assert result.closed_launcher_pids == (6001,)
    assert backend.terminated_pids == [5001, 6001]


class _FakeContext:
    def __init__(self, nodes: dict[str, dict[str, Any]]) -> None:
        self._nodes = nodes

    def get_node_data(self, name: str) -> dict[str, Any] | None:
        return self._nodes.get(name)


def test_close_game_action_reads_node_attach_and_closes_cn_launcher() -> None:
    backend = FakeProcessBackend(
        window_snapshots=[[_game_win(707, title="Silver Palace")], []],
        pids_by_name={"SilverPalaceLauncherCN.exe": [8801]},
    )
    action = CloseGamePCAction(manager_factory=lambda: GameLifecycleManager(backend=backend))
    ctx = _FakeContext({"CloseGamePCEntry": {"attach": {"Server": "CN", "CloseLauncher": True}}})
    argv = SimpleNamespace(node_name="CloseGamePCEntry", custom_action_param="{}")

    res = action.run(ctx, argv)  # type: ignore[arg-type]
    assert res.success is True
    assert backend.closed_hwnds == [707]
    assert backend.terminated_pids == [8801]


def test_close_game_action_reads_custom_action_param_for_global() -> None:
    backend = FakeProcessBackend(
        window_snapshots=[[_game_win(909)], []],
        pids_by_name={"SilverPalaceLauncherGlobal.exe": [9901]},
    )
    action = CloseGamePCAction(manager_factory=lambda: GameLifecycleManager(backend=backend))
    ctx = _FakeContext({})
    argv = SimpleNamespace(
        node_name="CloseGamePCEntry",
        custom_action_param='{"Server": "Global", "CloseLauncher": true}',
    )

    res = action.run(ctx, argv)  # type: ignore[arg-type]
    assert res.success is True
    assert backend.closed_hwnds == [909]
    assert backend.terminated_pids == [9901]


def test_close_game_action_rejects_invalid_server() -> None:
    backend = FakeProcessBackend([[]])
    action = CloseGamePCAction(manager_factory=lambda: GameLifecycleManager(backend=backend))
    ctx = _FakeContext({})
    argv = SimpleNamespace(
        node_name="CloseGamePCEntry",
        custom_action_param='{"Server": "Mars"}',
    )

    res = action.run(ctx, argv)  # type: ignore[arg-type]
    assert res.success is False
