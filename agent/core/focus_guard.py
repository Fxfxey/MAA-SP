"""Pre-commit vs post-commit focus interruption guard for safe task resumption."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

from agent.lifecycle.window_filter import GAME_WINDOW_TITLES


@dataclass(frozen=True, slots=True)
class FocusRecoveryResult:
    """Outcome of waiting for game window foreground recovery."""

    recovered: bool
    resumable: bool
    message: str
    focus_lost: bool = True


def _load_user32() -> ctypes.WinDLL:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.GetForegroundWindow.argtypes = []
    user32.GetForegroundWindow.restype = wt.HWND
    user32.GetWindowTextLengthW.argtypes = [wt.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.GetClassNameW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
    user32.GetClassNameW.restype = ctypes.c_int
    return user32


def is_game_window_foreground(
    expected_titles: tuple[str, ...] = GAME_WINDOW_TITLES,
    expected_class: str = "UnrealWindow",
) -> bool:
    """Return True if the active Windows foreground window is the Silver Palace client."""
    if sys.platform != "win32":
        return True
    user32 = _load_user32()
    hwnd = int(user32.GetForegroundWindow() or 0)
    if hwnd == 0:
        return False
    length = int(user32.GetWindowTextLengthW(hwnd))
    if length <= 0:
        return False
    title_buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, title_buf, length + 1)
    cls_buf = ctypes.create_unicode_buffer(128)
    user32.GetClassNameW(hwnd, cls_buf, 128)
    title = title_buf.value.strip()
    cls_name = cls_buf.value.strip()
    return cls_name == expected_class and title in expected_titles


class FocusGuard:
    """Track whether an irreversible/energy-spending action has started and handle focus loss.

    - Before `mark_committed()` (navigation, menu, stage selection): focus loss is safely
      resumable after waiting for the game window to regain foreground.
    - After `mark_committed()` (clicked "开始挑战" or submitted reward claim): never auto-retry;
      report uncertain state for manual verification.
    """

    def __init__(
        self,
        *,
        is_foreground: Callable[[], bool] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        monotonic_fn: Callable[[], float] = time.monotonic,
        recovery_timeout_sec: float = 15.0,
        poll_interval_sec: float = 0.25,
    ) -> None:
        self._is_foreground = (
            is_foreground if is_foreground is not None else is_game_window_foreground
        )
        self._sleep = sleep_fn
        self._monotonic = monotonic_fn
        self._recovery_timeout_sec = max(0.0, float(recovery_timeout_sec))
        self._poll_interval_sec = max(0.01, float(poll_interval_sec))
        self._committed = False
        self._resumes = 0

    @property
    def committed(self) -> bool:
        return self._committed

    @property
    def resume_count(self) -> int:
        return self._resumes

    def mark_committed(self) -> None:
        """Mark that the task has entered an irreversible/energy-spending phase."""
        self._committed = True

    def reset_commit(self) -> None:
        """Clear commit flag only after a round's result has been completely confirmed."""
        self._committed = False

    def handle_interruption(self, reason: str, *, max_resumes: int = 2) -> FocusRecoveryResult:
        """Decide whether an interruption is safely resumable after foreground recovery."""
        if self._committed:
            return FocusRecoveryResult(
                recovered=False,
                resumable=False,
                message=f"已进入开打或扣费阶段时中断（{reason}），不自动重试，请人工核对。",
            )
        if self._resumes >= max_resumes:
            return FocusRecoveryResult(
                recovered=False,
                resumable=False,
                message=f"前置导航连续中断已达 {max_resumes} 次（{reason}），停止重试。",
            )
        if self._is_foreground():
            return FocusRecoveryResult(
                recovered=False,
                resumable=False,
                message=f"{reason}（当前窗口未失焦，不按失焦恢复重试）",
                focus_lost=False,
            )
        deadline = self._monotonic() + self._recovery_timeout_sec
        while self._monotonic() < deadline:
            self._sleep(self._poll_interval_sec)
            if self._is_foreground():
                self._resumes += 1
                return FocusRecoveryResult(
                    recovered=True,
                    resumable=True,
                    message=f"{reason.rstrip('。')}；这一场还没开打，没有消耗精力和次数，窗口恢复后继续。",
                )
        return FocusRecoveryResult(
            recovered=False,
            resumable=False,
            message=(
                f"窗口失焦超过 {self._recovery_timeout_sec:.0f}s 未恢复"
                f"（{reason}），未消耗精力，安全停止。"
            ),
        )
