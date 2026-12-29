"""Unit tests for MaaControllerAdapter and FrameController contract."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from agent.core.controller_io import ControlStopped, FrameController, MaaControllerAdapter
from agent.core.coords import ResolutionError


class _FakeJob:
    succeeded = True

    def __init__(self, log: list[tuple[str, Any]], tag: str, payload: Any) -> None:
        self._log = log
        self._tag = tag
        self._payload = payload

    def wait(self) -> _FakeJob:
        self._log.append((self._tag, self._payload))
        return self


class _FakeMaaController:
    def __init__(
        self,
        image: np.ndarray | None,
        *,
        support_key_hold: bool = True,
        support_move: bool = False,
    ) -> None:
        self.cached_image = image
        self.events: list[tuple[str, Any]] = []
        if support_key_hold:
            self.post_key_down = self._post_key_down
            self.post_key_up = self._post_key_up
        if support_move:
            self.post_move = self._post_move

    def post_screencap(self) -> _FakeJob:
        return _FakeJob(self.events, "screencap", None)

    def post_click(self, x: int, y: int) -> _FakeJob:
        return _FakeJob(self.events, "click", (x, y))

    def post_swipe(self, x1: int, y1: int, x2: int, y2: int, duration: int) -> _FakeJob:
        return _FakeJob(self.events, "swipe", (x1, y1, x2, y2, duration))

    def post_click_key(self, key: int) -> _FakeJob:
        return _FakeJob(self.events, "click_key", key)

    def _post_key_down(self, key: int) -> _FakeJob:
        return _FakeJob(self.events, "key_down", key)

    def _post_key_up(self, key: int) -> _FakeJob:
        return _FakeJob(self.events, "key_up", key)

    def _post_move(self, x: int, y: int) -> _FakeJob:
        return _FakeJob(self.events, "move", (x, y))


def test_adapter_satisfies_frame_controller_protocol() -> None:
    ctrl = _FakeMaaController(np.zeros((720, 1280, 3), dtype=np.uint8))
    adapter = MaaControllerAdapter(ctrl)
    assert isinstance(adapter, FrameController)


def test_adapter_rejects_none_controller() -> None:
    with pytest.raises(ValueError, match="不能为空"):
        MaaControllerAdapter(None)


@pytest.mark.parametrize(
    "method,args",
    [
        ("click_1080p", (8, 10)),
        ("swipe_1080p", (0, 0, 100, 100)),
        ("move_1080p", (8, 10)),
        ("click_key", (27,)),
        ("key_down", (32,)),
        ("screencap_1080p", ()),
    ],
)
def test_stop_prevents_new_controller_operations(method, args):
    ctrl = _FakeMaaController(None, support_move=True)
    adapter = MaaControllerAdapter(ctrl, stopping=lambda: True)
    with pytest.raises(ControlStopped, match="停止请求"):
        getattr(adapter, method)(*args)
    assert not ctrl.events


def test_stop_interrupts_long_wait_but_releases_held_key():
    ctrl = _FakeMaaController(None)
    slept = []
    adapter = MaaControllerAdapter(ctrl, sleep_fn=slept.append, stopping=lambda: bool(slept))
    with pytest.raises(ControlStopped, match="停止请求"):
        adapter.long_press_key(32, 2800)
    assert slept == [0.1]
    assert ctrl.events == [("key_down", 32), ("key_up", 32)]


@pytest.mark.parametrize("raises", [True, False])
def test_unconfirmed_key_down_always_attempts_release(raises):
    ctrl = _FakeMaaController(None)

    class MissingAck:
        succeeded = False

        def wait(self):
            if raises:
                raise OSError("missing acknowledgement")
            return self

    def send_down(vk):
        ctrl.events.append(("key_down", vk))
        return MissingAck()

    ctrl.post_key_down = send_down
    adapter = MaaControllerAdapter(ctrl)
    with pytest.raises(OSError if raises else ControlStopped):
        adapter.long_press_key(32, 1000)
    assert ctrl.events == [("key_down", 32), ("key_up", 32)]


def test_failed_click_stops_before_next_operation(monkeypatch):
    ctrl = _FakeMaaController(None)
    monkeypatch.setattr(_FakeJob, "succeeded", False)
    adapter = MaaControllerAdapter(ctrl)
    with pytest.raises(ControlStopped, match="点击失败"):
        adapter.click_1080p(960, 540)
        adapter.click_key(27)
    assert ctrl.events == [("click", (640, 360))]


def test_screencap_720p_upscales_to_1080p_and_scales_inputs() -> None:
    img_720 = np.full((720, 1280, 3), 42, dtype=np.uint8)
    ctrl = _FakeMaaController(img_720)
    adapter = MaaControllerAdapter(ctrl)

    frame = adapter.screencap_1080p()
    assert frame.shape == (1080, 1920, 3)
    assert frame.dtype == np.uint8
    assert adapter.controller_size == (1280, 720)

    adapter.click_1080p(960, 540)
    adapter.swipe_1080p(300, 900, 1500, 180, duration_ms=450)
    adapter.click_key(27)

    assert ("screencap", None) in ctrl.events
    assert ("click", (640, 360)) in ctrl.events
    assert ("swipe", (200, 600, 1000, 120, 450)) in ctrl.events
    assert ("click_key", 27) in ctrl.events


def test_screencap_1080p_returns_independent_copy() -> None:
    img_1080 = np.zeros((1080, 1920, 3), dtype=np.uint8)
    img_1080[10, 20] = [10, 20, 30]
    ctrl = _FakeMaaController(img_1080)
    adapter = MaaControllerAdapter(ctrl)

    frame = adapter.screencap_1080p()
    assert frame.shape == (1080, 1920, 3)
    assert frame[10, 20].tolist() == [10, 20, 30]
    frame[10, 20] = [0, 0, 0]
    assert img_1080[10, 20].tolist() == [10, 20, 30]


def test_screencap_rejects_empty_or_invalid_image() -> None:
    ctrl_none = _FakeMaaController(None)
    adapter_none = MaaControllerAdapter(ctrl_none)
    with pytest.raises(RuntimeError, match="控制器截图失败，返回空图像"):
        adapter_none.screencap_1080p()

    ctrl_2d = _FakeMaaController(np.zeros((720, 1280), dtype=np.uint8))
    adapter_2d = MaaControllerAdapter(ctrl_2d)
    with pytest.raises(RuntimeError, match="控制器截图失败，返回空图像"):
        adapter_2d.screencap_1080p()


def test_failed_capture_does_not_reuse_cached_image() -> None:
    class FailedCapture:
        def post_screencap(self) -> _FakeJob:
            job = _FakeJob([], "screencap", None)
            job.succeeded = False
            return job

        @property
        def cached_image(self) -> np.ndarray:
            pytest.fail("A failed request must not consult the previous image")

    with pytest.raises(RuntimeError, match="缓存"):
        MaaControllerAdapter(FailedCapture()).screencap_1080p()


def test_screencap_rejects_non_16_9_resolution() -> None:
    ctrl = _FakeMaaController(np.zeros((1000, 1280, 3), dtype=np.uint8))
    adapter = MaaControllerAdapter(ctrl)
    with pytest.raises(ResolutionError, match="16:9"):
        adapter.screencap_1080p()


def test_click_before_first_screencap_defaults_to_720p() -> None:
    ctrl = _FakeMaaController(None)
    adapter = MaaControllerAdapter(ctrl)
    adapter.click_1080p(1920, 1080)
    assert ctrl.events == [("click", (1279, 719))]


def test_move_1080p_noop_and_supported() -> None:
    ctrl_no_move = _FakeMaaController(None, support_move=False)
    MaaControllerAdapter(ctrl_no_move).move_1080p(960, 540)
    assert ctrl_no_move.events == []

    ctrl_move = _FakeMaaController(None, support_move=True)
    MaaControllerAdapter(ctrl_move).move_1080p(960, 540)
    assert ctrl_move.events == [("move", (640, 360))]


def test_long_press_key_uses_key_down_up_and_fallback() -> None:
    slept: list[float] = []
    ctrl_hold = _FakeMaaController(None, support_key_hold=True)
    adapter_hold = MaaControllerAdapter(ctrl_hold, sleep_fn=slept.append)
    adapter_hold.long_press_key(87, 1300)
    assert ctrl_hold.events == [("key_down", 87), ("key_up", 87)]
    assert slept == [pytest.approx(1.3)]

    ctrl_fallback = _FakeMaaController(None, support_key_hold=False)
    adapter_fallback = MaaControllerAdapter(ctrl_fallback, sleep_fn=slept.append)
    adapter_fallback.long_press_key(87, 1300)
    assert ctrl_fallback.events == [("click_key", 87)]


def test_key_down_and_key_up_direct_and_fallback() -> None:
    ctrl_hold = _FakeMaaController(None, support_key_hold=True)
    adapter_hold = MaaControllerAdapter(ctrl_hold)
    adapter_hold.key_down(32)
    adapter_hold.key_up(32)
    assert ctrl_hold.events == [("key_down", 32), ("key_up", 32)]

    ctrl_fallback = _FakeMaaController(None, support_key_hold=False)
    adapter_fallback = MaaControllerAdapter(ctrl_fallback)
    adapter_fallback.key_down(32)
    adapter_fallback.key_up(32)
    assert ctrl_fallback.events == [("click_key", 32)]


@pytest.mark.parametrize("width,height", [(1280, 720), (1920, 1080), (2560, 1440)])
def test_debug_png_masks_uid_without_changing_input(
    tmp_path: Path, width: int, height: int
) -> None:
    frame = np.full((height, width, 3), 177, dtype=np.uint8)
    adapter = MaaControllerAdapter(_FakeMaaController(None), debug_dir=tmp_path)
    saved = adapter.save_debug_frame(frame, "popup")
    output = cv2.imdecode(np.frombuffer(saved.read_bytes(), dtype=np.uint8), 1)
    assert not output[height * 1050 // 1080 :, : width * 210 // 1920].any()
    assert (frame == 177).all()
    assert (output[: height * 95 // 100] == 177).all()
    assert (output[:, width // 5 :] == 177).all()


def test_save_debug_frame_unicode_path_lossless(tmp_path: Path) -> None:
    unicode_dir = tmp_path / "调试截图_白银之城"
    ctrl = _FakeMaaController(None)
    adapter = MaaControllerAdapter(ctrl, debug_dir=unicode_dir)

    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    frame[100:200, 300:400] = (12, 134, 250)

    saved = adapter.save_debug_frame(frame, "coffee/unrecognized screen!")
    assert saved.exists()
    assert saved.parent == unicode_dir
    assert saved.suffix == ".png"

    decoded = cv2.imdecode(np.frombuffer(saved.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape == frame.shape
    assert np.array_equal(decoded, frame)
