"""Unit tests for agent.main CLI modes (--check, --pretask, AgentServer)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from agent import main as agent_main
from agent.lifecycle.process_manager import GameLifecycleManager, LaunchResult, LifecycleError
from agent.lifecycle.server_profile import ServerConfigStore, ServerRegion
from agent.lifecycle.window_filter import WindowCandidate


class _StubLifecycleManager(GameLifecycleManager):
    def __init__(self, *, fail_with: Exception | None = None) -> None:
        self.calls: list[dict[str, object]] = []
        self._fail_with = fail_with

    def launch_and_wait(  # type: ignore[override]
        self,
        raw_exe_path: str,
        *,
        expected_title: object = (),
        expected_class: str | None = None,
        timeout_sec: float = 120.0,
        poll_interval_sec: float = 1.0,
        launcher_tick: Callable[[], bool] | None = None,
        launcher_tick_interval_sec: float = 3.0,
    ) -> LaunchResult:
        self.calls.append(
            {
                "exe_path": raw_exe_path,
                "expected_title": expected_title,
                "expected_class": expected_class,
                "launcher_tick": launcher_tick,
            }
        )
        if self._fail_with is not None:
            raise self._fail_with
        win = WindowCandidate(
            hwnd=555, title="Silver Palace", class_name="UnrealWindow", visible=True
        )
        return LaunchResult(window=win, launched_new_process=True, pid=1234)


def test_main_check_mode_returns_zero() -> None:
    assert agent_main.main(["--check"]) == 0


def test_main_missing_arguments_returns_two() -> None:
    assert agent_main.main([]) == 2


def test_pretask_launch_uses_option_exe_path_first(tmp_path: Path) -> None:
    manager = _StubLifecycleManager()
    payload = json.dumps(
        {
            "LaunchGamePCServer": "Global",
            "LaunchGamePCMode": "Launcher",
            "LaunchGamePCGlobalExePath": {"ExePath": r"D:\Global\Launcher.exe"},
        }
    )
    code = agent_main.run_pretask_launch_game(
        payload,
        config_path=tmp_path / "servers.json",
        manager_factory=lambda: manager,
        discover_fn=lambda _region: {},
    )
    assert code == 0
    assert len(manager.calls) == 1
    assert manager.calls[0]["exe_path"] == r"D:\Global\Launcher.exe"
    assert manager.calls[0]["expected_class"] == "UnrealWindow"


def test_pretask_launch_falls_back_to_config_store(tmp_path: Path) -> None:
    cfg = tmp_path / "servers.json"
    store = ServerConfigStore(cfg)
    store.update_exe_path(ServerRegion.CN, r"D:\CN\Launcher.exe")

    manager = _StubLifecycleManager()
    payload = json.dumps(
        {
            "LaunchGamePCServer": "CN",
            "LaunchGamePCMode": "Launcher",
            "LaunchGamePCCNExePath": {"ExePath": ""},
        }
    )
    code = agent_main.run_pretask_launch_game(
        payload,
        config_path=cfg,
        manager_factory=lambda: manager,
        discover_fn=lambda _region: {},
    )
    assert code == 0
    assert manager.calls[0]["exe_path"] == r"D:\CN\Launcher.exe"


def test_pretask_legacy_direct_mode_prefers_official_launcher(tmp_path: Path) -> None:
    manager = _StubLifecycleManager()
    launcher_path = tmp_path / "Launcher.exe"
    direct_path = tmp_path / "SilverPalaceClient.exe"

    payload = json.dumps({"LaunchGamePCServer": "Global", "LaunchGamePCMode": "DirectExe"})
    code = agent_main.run_pretask_launch_game(
        payload,
        config_path=tmp_path / "servers.json",
        manager_factory=lambda: manager,
        discover_fn=lambda _region: {"launcher": launcher_path, "direct_exe": direct_path},
    )
    assert code == 0
    assert manager.calls[0]["exe_path"] == str(launcher_path)


@pytest.mark.parametrize("region", list(ServerRegion))
def test_pretask_only_targets_selected_region(
    region: ServerRegion, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agent.lifecycle import launcher_helper

    seen = []

    def find_window(names, *, install_root):
        seen.append((names, install_root))
        return None

    monkeypatch.setattr(launcher_helper, "find_launcher_window", find_window)
    manager = _StubLifecycleManager()
    code = agent_main.run_pretask_launch_game(
        json.dumps({"LaunchGamePCServer": region.value, "ExePath": str(tmp_path / "Launcher.exe")}),
        config_path=tmp_path / "servers.json",
        manager_factory=lambda: manager,
    )
    assert code == 0
    tick = manager.calls[0]["launcher_tick"]
    assert callable(tick)
    tick()
    assert seen == [((f"SilverPalaceLauncher{region.value}.exe",), tmp_path.resolve())]


def test_pretask_launch_failure_cases_return_two(tmp_path: Path) -> None:
    assert (
        agent_main.run_pretask_launch_game(
            "{invalid json",
            config_path=tmp_path / "servers.json",
            discover_fn=lambda _region: {},
        )
        == 2
    )
    assert (
        agent_main.run_pretask_launch_game(
            '{"LaunchGamePCServer":"CN"}',
            config_path=tmp_path / "servers.json",
            discover_fn=lambda _region: {},
        )
        == 2
    )
    failing_mgr = _StubLifecycleManager(fail_with=LifecycleError("超时"))
    assert (
        agent_main.run_pretask_launch_game(
            '{"LaunchGamePCServer":"CN","LaunchGamePCCNExePath":{"ExePath":"D:/Launcher.exe"}}',
            config_path=tmp_path / "servers.json",
            manager_factory=lambda: failing_mgr,
            discover_fn=lambda _region: {},
        )
        == 2
    )


def test_run_agent_server_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[tuple[str, object]] = []

    class _FakeToolkit:
        @staticmethod
        def init_option(user_path: str) -> bool:
            events.append(("init_option", user_path))
            return True

    class _FakeAgentServer:
        @staticmethod
        def start_up(socket_id: str) -> bool:
            events.append(("start_up", socket_id))
            return True

        @staticmethod
        def join() -> None:
            events.append(("join", None))

        @staticmethod
        def shut_down() -> None:
            events.append(("shut_down", None))

    monkeypatch.setenv("PI_USER_DATA_DIR", "/tmp/maa-sp-data")
    code = agent_main.run_agent_server(
        "sock-123",
        action_modules=("mod.a", "mod.b"),
        toolkit_cls=_FakeToolkit,
        agent_server_cls=_FakeAgentServer,
        import_fn=lambda name: events.append(("import", name)),
    )
    assert code == 0
    assert events == [
        ("init_option", "/tmp/maa-sp-data"),
        ("import", "mod.a"),
        ("import", "mod.b"),
        ("start_up", "sock-123"),
        ("join", None),
        ("shut_down", None),
    ]


def test_run_agent_server_returns_two_when_startup_fails() -> None:
    class _FakeToolkit:
        @staticmethod
        def init_option(_user_path: str) -> bool:
            return True

    class _FailServer:
        @staticmethod
        def start_up(_socket_id: str) -> bool:
            return False

        @staticmethod
        def join() -> None:
            raise AssertionError("join should not be called when start_up fails")

        @staticmethod
        def shut_down() -> None:
            raise AssertionError("shut_down should not be called when start_up fails")

    code = agent_main.run_agent_server(
        "sock-fail",
        action_modules=("mod.a",),
        toolkit_cls=_FakeToolkit,
        agent_server_cls=_FailServer,
        import_fn=lambda _name: None,
    )
    assert code == 2
