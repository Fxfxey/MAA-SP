"""Game launch and close lifecycle management with injectable Win32 backend."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from agent.core.logging_utils import create_logger
from agent.lifecycle.server_profile import DIRECT_BOOTSTRAP_REL, DIRECT_SHIPPING_REL
from agent.lifecycle.window_filter import (
    GAME_WINDOW_TITLES,
    WindowCandidate,
    select_game_window,
    validate_executable_path,
)

WM_CLOSE = 0x0010


class LifecycleError(RuntimeError):
    """Raised when launching or closing the game fails."""


@dataclass(frozen=True, slots=True)
class LaunchResult:
    """Outcome of a launch_and_wait call."""

    window: WindowCandidate
    launched_new_process: bool
    pid: int | None


@dataclass(frozen=True, slots=True)
class CloseResult:
    """Outcome of a close_game call."""

    graceful_closed: bool
    terminated_pids: tuple[int, ...]
    closed_launcher_pids: tuple[int, ...]


class ProcessBackend(Protocol):
    """Abstract OS backend for process/window operations (enables offline unit testing)."""

    def launch(self, exe_path: Path, args: Sequence[str] = ()) -> int: ...

    def list_windows(self) -> list[WindowCandidate]: ...

    def window_executable(self, hwnd: int) -> Path | None: ...

    def find_pids_by_name(self, process_name: str) -> list[int]: ...

    def request_close_window(self, hwnd: int) -> bool: ...

    def terminate_pid(self, pid: int) -> bool: ...

    def sleep(self, seconds: float) -> None: ...

    def monotonic(self) -> float: ...


class Win32ProcessBackend:
    """Windows implementation of ProcessBackend using Win32 API and subprocess."""

    def __init__(self) -> None:
        self._logger = create_logger("maa_sp.win32")
        self._user32 = self._load_user32()

    @staticmethod
    def _load_user32() -> ctypes.WinDLL:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.EnumWindows.argtypes = [ctypes.c_void_p, wt.LPARAM]
        user32.EnumWindows.restype = wt.BOOL
        user32.IsWindowVisible.argtypes = [wt.HWND]
        user32.IsWindowVisible.restype = wt.BOOL
        user32.GetWindowTextLengthW.argtypes = [wt.HWND]
        user32.GetWindowTextLengthW.restype = ctypes.c_int
        user32.GetWindowTextW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
        user32.GetWindowTextW.restype = ctypes.c_int
        user32.GetClassNameW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
        user32.GetClassNameW.restype = ctypes.c_int
        user32.GetClientRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
        user32.GetClientRect.restype = wt.BOOL
        user32.IsIconic.argtypes = [wt.HWND]
        user32.IsIconic.restype = wt.BOOL
        user32.PostMessageW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
        user32.PostMessageW.restype = wt.BOOL
        return user32

    def launch(self, exe_path: Path, args: Sequence[str] = ()) -> int:
        if not exe_path.exists():
            raise LifecycleError(f"可执行文件不存在: {exe_path.name}")
        try:
            proc = subprocess.Popen(
                [str(exe_path), *args],
                cwd=str(exe_path.parent),
            )
            return proc.pid
        except OSError as exc:
            raise LifecycleError(f"启动程序失败 ({exe_path.name})，系统错误码 {exc.errno}") from exc

    def list_windows(self) -> list[WindowCandidate]:
        user32 = self._user32
        results: list[WindowCandidate] = []

        @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
        def callback(hwnd: int, _lparam: int) -> bool:
            visible = bool(user32.IsWindowVisible(hwnd))
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            title_buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, title_buf, length + 1)
            cls_buf = ctypes.create_unicode_buffer(128)
            user32.GetClassNameW(hwnd, cls_buf, 128)
            rect = wt.RECT()
            user32.GetClientRect(hwnd, ctypes.byref(rect))
            minimized = bool(user32.IsIconic(hwnd))
            results.append(
                WindowCandidate(
                    hwnd=int(hwnd),
                    title=title_buf.value,
                    class_name=cls_buf.value,
                    visible=visible,
                    minimized=minimized,
                    client_width=int(rect.right),
                    client_height=int(rect.bottom),
                )
            )
            return True

        user32.EnumWindows(callback, 0)
        return results

    def window_executable(self, hwnd: int) -> Path | None:
        from agent.lifecycle.launcher_helper import window_executable

        return window_executable(hwnd)

    def find_pids_by_name(self, process_name: str) -> list[int]:
        try:
            completed = subprocess.run(
                ["tasklist", "/FI", f"IMAGENAME eq {process_name}", "/FO", "CSV", "/NH"],
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            self._logger.warning("查询进程列表失败 (%s): %s", process_name, exc)
            return []

        pids: list[int] = []
        for line in completed.stdout.splitlines():
            parts = [p.strip().strip('"') for p in line.split(",")]
            if len(parts) >= 2 and parts[0].lower() == process_name.lower() and parts[1].isdigit():
                pids.append(int(parts[1]))
        return pids

    def request_close_window(self, hwnd: int) -> bool:
        return bool(self._user32.PostMessageW(hwnd, WM_CLOSE, 0, 0))

    def terminate_pid(self, pid: int) -> bool:
        try:
            completed = subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
            return completed.returncode == 0
        except (OSError, subprocess.SubprocessError) as exc:
            self._logger.warning("强制结束进程失败 (PID=%d): %s", pid, exc)
            return False

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)

    def monotonic(self) -> float:
        return time.monotonic()


class GameLifecycleManager:
    """High-level launcher and shutdown controller for Silver Palace."""

    def __init__(self, backend: ProcessBackend | None = None) -> None:
        self._backend: ProcessBackend = backend if backend is not None else Win32ProcessBackend()
        self._logger = create_logger("maa_sp.lifecycle")

    def launch_and_wait(
        self,
        raw_exe_path: str,
        *,
        expected_title: str | Sequence[str] = GAME_WINDOW_TITLES,
        expected_class: str | None = None,
        timeout_sec: float = 120.0,
        poll_interval_sec: float = 1.0,
        launcher_tick: Callable[[], bool] | None = None,
        launcher_tick_interval_sec: float = 3.0,
    ) -> LaunchResult:
        """Reuse an already-open game window or launch exe_path and wait for window readiness."""
        exe_path = validate_executable_path(raw_exe_path)

        def matching_window() -> WindowCandidate | None:
            matches = [
                win
                for win in self._backend.list_windows()
                if select_game_window(
                    [win], expected_title=expected_title, expected_class=expected_class
                )
            ]
            if not matches:
                return None
            if len(matches) != 1:
                raise LifecycleError("存在多个游戏窗口，无法安全确定目标服务器")
            window = matches[0]
            image = self._backend.window_executable(window.hwnd)
            if image is None or image.resolve() not in {
                (exe_path.parent / layout).resolve()
                for layout in (DIRECT_BOOTSTRAP_REL, DIRECT_SHIPPING_REL)
            }:
                raise LifecycleError("无法确认游戏窗口属于所选启动器，请核对服务器及安装目录")
            return window

        existing = matching_window()
        if existing is not None:
            self._logger.info("检测到游戏窗口已在运行 (HWND=%d)，跳过重复启动。", existing.hwnd)
            return LaunchResult(window=existing, launched_new_process=False, pid=None)

        pid = self._backend.launch(exe_path)
        self._logger.info("已启动程序 %s (PID=%d)，等待游戏窗口就绪。", exe_path.name, pid)

        now = self._backend.monotonic()
        deadline = now + timeout_sec
        next_tick_at = now
        while True:
            matched = matching_window()
            if matched is not None:
                self._logger.info("游戏窗口已就绪 (HWND=%d)。", matched.hwnd)
                return LaunchResult(window=matched, launched_new_process=True, pid=pid)

            now = self._backend.monotonic()
            if now >= deadline:
                title_desc = (
                    expected_title
                    if isinstance(expected_title, str)
                    else " / ".join(expected_title)
                )
                raise LifecycleError(f"等待游戏窗口 '{title_desc}' 就绪超时 ({timeout_sec:.0f}s)")

            if launcher_tick is not None and now >= next_tick_at:
                try:
                    if launcher_tick():
                        launcher_tick = None
                except Exception as exc:
                    launcher_tick = None
                    self._logger.warning(
                        "启动器自动操作已停止 (%s)，等待手动启动游戏。", type(exc).__name__
                    )
                next_tick_at = self._backend.monotonic() + launcher_tick_interval_sec

            self._backend.sleep(poll_interval_sec)

    def close_game(
        self,
        *,
        game_process_name: str = "SilverPalaceClient-Win64-Shipping.exe",
        launcher_process_name: str | None = None,
        close_launcher: bool = False,
        expected_title: str | Sequence[str] = GAME_WINDOW_TITLES,
        expected_class: str | None = None,
        graceful_timeout_sec: float = 8.0,
        poll_interval_sec: float = 0.5,
    ) -> CloseResult:
        """Close the game gracefully via WM_CLOSE, falling back to process termination."""
        graceful_closed = True
        terminated_game: list[int] = []

        window = select_game_window(
            self._backend.list_windows(),
            expected_title=expected_title,
            expected_class=expected_class,
        )
        if window is not None:
            self._backend.request_close_window(window.hwnd)
            deadline = self._backend.monotonic() + graceful_timeout_sec
            while True:
                still_open = select_game_window(
                    self._backend.list_windows(),
                    expected_title=expected_title,
                    expected_class=expected_class,
                )
                still_running = bool(self._backend.find_pids_by_name(game_process_name))
                if still_open is None and not still_running:
                    break
                if self._backend.monotonic() >= deadline:
                    graceful_closed = False
                    break
                self._backend.sleep(poll_interval_sec)

        remaining_pids = self._backend.find_pids_by_name(game_process_name)
        if remaining_pids:
            graceful_closed = False
            for pid in remaining_pids:
                if self._backend.terminate_pid(pid):
                    terminated_game.append(pid)

        closed_launchers: list[int] = []
        if close_launcher and launcher_process_name:
            for pid in self._backend.find_pids_by_name(launcher_process_name):
                if self._backend.terminate_pid(pid):
                    closed_launchers.append(pid)

        return CloseResult(
            graceful_closed=graceful_closed,
            terminated_pids=tuple(terminated_game),
            closed_launcher_pids=tuple(closed_launchers),
        )
