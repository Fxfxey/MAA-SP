"""Shared 1080p controller I/O protocol and MaaFramework Controller adapter.

Provides a unified 1920x1080 BGR coordinate/frame interface for Python Custom
Actions (Coffee Shop and Card Game) backed by a per-callback MaaFramework
Controller handle. Controller instances are never cached globally.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import cv2
import numpy as np

from agent.core.coords import (
    LEGACY_BASE_SIZE,
    PIPELINE_BASE_SIZE,
    Point,
    scale_point,
    validate_client_resolution,
)
from agent.core.logging_utils import create_logger

_SAFE_TAG_RE = re.compile(r"[^A-Za-z0-9_.-]+")


@runtime_checkable
class FrameController(Protocol):
    """Unified 1920x1080 frame capture and input contract for agent loops."""

    def screencap_1080p(self) -> np.ndarray:
        """Capture the current frame as a (1080, 1920, 3) BGR uint8 array."""
        ...

    def click_1080p(self, x: int, y: int) -> None:
        """Click a point specified in 1920x1080 coordinates."""
        ...

    def move_1080p(self, x: int, y: int) -> None:
        """Move pointer to a 1920x1080 coordinate if supported, else no-op."""
        ...

    def swipe_1080p(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration_ms: int = 300,
    ) -> None:
        """Swipe between two 1920x1080 coordinates over duration_ms milliseconds."""
        ...

    def click_key(self, vk_code: int) -> None:
        """Press and release a Win32 virtual key code."""
        ...

    def long_press_key(self, vk_code: int, duration_ms: int) -> None:
        """Hold a Win32 virtual key code for duration_ms milliseconds."""
        ...

    def save_debug_frame(self, frame_1080p: np.ndarray, tag: str) -> Path:
        """Persist a lossless PNG debug screenshot and return its path."""
        ...


class ControlStopped(RuntimeError):
    """The task was stopped or a controller operation failed."""


class MaaControllerAdapter:
    """Adapter wrapping a MaaFramework Controller to the 1080p FrameController contract."""

    def __init__(
        self,
        controller: Any,
        debug_dir: Path | None = None,
        *,
        sleep_fn: Callable[[float], None] = time.sleep,
        stopping: Callable[[], bool] | None = None,
    ) -> None:
        if controller is None:
            raise ValueError("MaaFramework controller 不能为空")
        self._controller = controller
        self._debug_dir = Path(debug_dir) if debug_dir is not None else Path("debug")
        self._ctrl_size: tuple[int, int] = PIPELINE_BASE_SIZE
        self._sleep_fn = sleep_fn
        self._stopping = stopping
        self._logger = create_logger("maa_sp.controller_io")

    @classmethod
    def from_tasker(cls, tasker: Any) -> MaaControllerAdapter:
        """Bind only for the lifetime of the current Custom Action."""
        return cls(tasker.controller, stopping=lambda: tasker.stopping)

    def _check_running(self) -> None:
        if self._stopping is not None and self._stopping():
            raise ControlStopped("已收到 MaaFramework 停止请求")

    def sleep(self, seconds: float) -> None:
        """Poll during long waits without splitting short, timing-sensitive operations."""
        if self._stopping is None:
            self._sleep_fn(seconds)
            return
        deadline = time.monotonic() + seconds
        while True:
            self._check_running()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            self._sleep_fn(min(0.1, remaining))

    def _send(self, label: str, post: Callable[..., Any], *args: int) -> None:
        self._check_running()
        if not post(*args).wait().succeeded:
            raise ControlStopped(f"控制器{label}失败，已停止后续操作")

    @property
    def controller_size(self) -> tuple[int, int]:
        """Latest observed (width, height) of controller screenshots."""
        return self._ctrl_size

    def screencap_1080p(self) -> np.ndarray:
        """Capture from MaaFramework controller, validate 16:9, and normalize to 1920x1080 BGR."""
        self._check_running()
        if not self._controller.post_screencap().wait().succeeded:
            raise ControlStopped("控制器截图失败，已拒绝使用上一帧缓存，停止操作")
        self._check_running()
        img = self._controller.cached_image
        if img is None or not isinstance(img, np.ndarray) or img.ndim != 3 or img.shape[2] < 3:
            raise RuntimeError("控制器截图失败，返回空图像")

        height = int(img.shape[0])
        width = int(img.shape[1])
        validate_client_resolution(width, height)
        self._ctrl_size = (width, height)

        bgr = img[:, :, :3] if img.shape[2] > 3 else img
        if bgr.dtype != np.uint8:
            bgr = bgr.astype(np.uint8, copy=False)

        if (width, height) == LEGACY_BASE_SIZE:
            return bgr.copy()
        return cv2.resize(bgr, LEGACY_BASE_SIZE, interpolation=cv2.INTER_CUBIC)

    def click_1080p(self, x: int, y: int) -> None:
        """Scale a 1080p point to controller resolution and perform a click."""
        pt = scale_point(
            Point(int(x), int(y)),
            src_size=LEGACY_BASE_SIZE,
            dst_size=self._ctrl_size,
        )
        self._send("点击", self._controller.post_click, pt.x, pt.y)

    def turn_camera(self, dx: int) -> None:
        """Apply one horizontal relative movement via Win32 Controller."""
        self._send("调整视角", self._controller.post_relative_move, dx, 0)

    def middle_click_center(self) -> None:
        """Win32 contact 2 is the middle mouse button."""
        width, height = self._ctrl_size
        self._send("中键锁敌", self._controller.post_click, width // 2, height // 2, 2)

    def right_click_center(self) -> None:
        """Win32 contact 1 is the right mouse button (yellow-flash parry)."""
        width, height = self._ctrl_size
        self._send("右键化解", self._controller.post_click, width // 2, height // 2, 1)

    def move_1080p(self, x: int, y: int) -> None:
        """Perform a harmless pointer move when supported by the controller, else no-op."""
        post_move = getattr(self._controller, "post_move", None)
        if not callable(post_move):
            return
        pt = scale_point(
            Point(int(x), int(y)),
            src_size=LEGACY_BASE_SIZE,
            dst_size=self._ctrl_size,
        )
        self._send("移动鼠标", post_move, pt.x, pt.y)

    def swipe_1080p(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration_ms: int = 300,
    ) -> None:
        """Scale start/end 1080p points to controller resolution and swipe."""
        p1 = scale_point(
            Point(int(x1), int(y1)),
            src_size=LEGACY_BASE_SIZE,
            dst_size=self._ctrl_size,
        )
        p2 = scale_point(
            Point(int(x2), int(y2)),
            src_size=LEGACY_BASE_SIZE,
            dst_size=self._ctrl_size,
        )
        self._send("拖动", self._controller.post_swipe, p1.x, p1.y, p2.x, p2.y, int(duration_ms))

    def click_key(self, vk_code: int) -> None:
        """Send a single key click via MaaFramework controller."""
        self._send("按键", self._controller.post_click_key, int(vk_code))

    def key_down(self, vk_code: int) -> None:
        """Press and hold a key down via MaaFramework controller (falls back to click_key)."""
        vk = int(vk_code)
        post_down = getattr(self._controller, "post_key_down", None)
        if callable(post_down) and callable(getattr(self._controller, "post_key_up", None)):
            self._check_running()
            job = post_down(vk)
            try:
                if not job.wait().succeeded:
                    raise ControlStopped("控制器未确认按键按下，停止操作")
            except Exception as exc:
                # A lost acknowledgement does not mean that the key stayed up.
                self._logger.warning("按下回执异常，尝试释放按键：%s", type(exc).__name__)
                self.key_up(vk)
                raise
            return
        self.click_key(vk)

    def key_up(self, vk_code: int) -> None:
        """Release a previously held key via MaaFramework controller (no-op if unsupported)."""
        vk = int(vk_code)
        post_up = getattr(self._controller, "post_key_up", None)
        # Cleanup must still be attempted after cancellation.
        if callable(post_up) and not post_up(vk).wait().succeeded:
            raise ControlStopped("控制器释放按键失败，请检查按键状态")

    def long_press_key(self, vk_code: int, duration_ms: int) -> None:
        """Hold a key down for duration_ms using key_down/key_up, falling back to click_key."""
        vk = int(vk_code)
        duration = max(0, int(duration_ms))
        key_down = getattr(self._controller, "post_key_down", None)
        key_up = getattr(self._controller, "post_key_up", None)
        if callable(key_down) and callable(key_up):
            self.key_down(vk)
            try:
                if duration > 0:
                    self.sleep(duration / 1000.0)
            finally:
                self.key_up(vk)
            return
        self.click_key(vk)

    def save_debug_frame(self, frame_1080p: np.ndarray, tag: str) -> Path:
        """Save a lossless PNG frame safely even when debug_dir contains Unicode characters."""
        if (
            frame_1080p is None
            or not isinstance(frame_1080p, np.ndarray)
            or frame_1080p.ndim != 3
            or frame_1080p.size == 0
        ):
            raise ValueError("无法保存空的调试截图帧")

        safe_tag = _SAFE_TAG_RE.sub("_", tag.strip()).strip("_") or "frame"
        self._debug_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(tz=UTC).strftime("%Y%m%d_%H%M%S_%f")
        out_path = self._debug_dir / f"{stamp}_{safe_tag}.png"
        counter = 1
        while out_path.exists():
            out_path = self._debug_dir / f"{stamp}_{safe_tag}_{counter}.png"
            counter += 1

        # Cover the bottom-left UID on 16:9 captures. Never alter recognition input.
        output = frame_1080p.copy()
        height, width = output.shape[:2]
        output[height * 1040 // 1080 :, : (width * 240 + 1919) // 1920] = 0
        ok, encoded = cv2.imencode(".png", output)
        if not ok:
            raise RuntimeError(f"编码调试截图 PNG 失败 (tag={safe_tag})")
        out_path.write_bytes(encoded.tobytes())
        self._logger.info("已保存调试截图: %s", out_path.name)
        return out_path
