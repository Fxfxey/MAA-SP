"""Replay the interruption and settlement screens from the international client."""

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from coffee_support import FakeClock, FakeFrameController

from agent.coffee import matcher as m
from agent.coffee.action import CoffeeShopActiveRecognition
from agent.coffee.claim_guard import ClaimGuard
from agent.coffee.recovery import CONTINUE_ICON, END_CANCEL, live_scene
from agent.coffee.runner import CoffeeShopRunner
from agent.coffee.state import _State

CAPTURES = Path(__file__).resolve().parents[2] / "docs/captures"


def _capture(filename: str) -> np.ndarray:
    path = CAPTURES / filename
    if not path.is_file():
        pytest.skip("Requires a local coffee capture")
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert image is not None
    small = cv2.resize(image, (1280, 720), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (1920, 1080), interpolation=cv2.INTER_CUBIC)


@pytest.mark.parametrize(
    ("number", "scene"),
    [(14, None), (16, None), (60, "pause"), (61, "end"), (62, "reward"), (63, "receipt")],
)
def test_coffee_task_gate_recognizes_live_screen(number, scene) -> None:
    frame = _capture(f"cap_{number:03d}.png")
    argv = SimpleNamespace(image=frame)
    hit = CoffeeShopActiveRecognition().analyze(None, argv)  # type: ignore[arg-type]
    assert (hit.detail["scene"] if hit else None) == scene


@pytest.mark.parametrize(
    ("capture", "expected", "claims"),
    [
        ("cap_060.png", [CONTINUE_ICON, m.UI_COORDS_1080P["claim3"], m.UI_COORDS_1080P["exit"]], 1),
        (
            "cap_061.png",
            [END_CANCEL, CONTINUE_ICON, m.UI_COORDS_1080P["claim3"], m.UI_COORDS_1080P["exit"]],
            1,
        ),
        ("cap_062.png", [m.UI_COORDS_1080P[k] for k in ("claim3", "exit")], 1),
        ("cap_063.png", [m.UI_COORDS_1080P["exit"]], 0),
    ],
)
def test_resume_acts_once_per_recognized_page(tmp_path, capture, expected, claims) -> None:
    frame = _capture(capture)
    reward, receipt = _capture("cap_062.png"), _capture("cap_063.png")
    paused = _capture("cap_060.png")
    clock = FakeClock()

    def click(x: int, y: int) -> None:
        nonlocal frame
        point = (x, y)
        if point == END_CANCEL:
            frame = paused
        elif point == CONTINUE_ICON:
            frame = reward
        elif point == m.UI_COORDS_1080P["claim3"]:
            frame = receipt

    ctrl = FakeFrameController(lambda _: frame, tmp_path, on_click=click)
    result = CoffeeShopRunner(
        ctrl,
        max_claims=1,
        read_balance=lambda *_: 237,
        sleep_fn=clock.sleep,
        monotonic_fn=clock.monotonic,
    ).run()
    assert result.success and result.claims == claims
    assert ctrl.clicks == expected
    assert not ctrl.keys


def test_unknown_claim_survives_task_restart(tmp_path) -> None:
    frame = _capture("cap_062.png")
    clock = FakeClock()
    ctrl = FakeFrameController(lambda _: frame, tmp_path)

    def run():
        return CoffeeShopRunner(
            ctrl,
            read_balance=lambda *_: 237,
            claim_guard=ClaimGuard(tmp_path),
            stall_timeout_sec=2,
            sleep_fn=clock.sleep,
            monotonic_fn=clock.monotonic,
        ).run()

    assert not run().success
    assert not run().success
    assert ctrl.clicks == [m.UI_COORDS_1080P["claim3"]]
    frame = _capture("cap_063.png")
    assert run().success
    assert ctrl.clicks == [m.UI_COORDS_1080P["claim3"], m.UI_COORDS_1080P["exit"]]
    assert not ClaimGuard(tmp_path).pending()


def test_recovery_cannot_claim_fast_rewards_in_peak_mode(tmp_path) -> None:
    frame = _capture("cap_062.png")
    ctrl = FakeFrameController(lambda _: frame, tmp_path)
    result = CoffeeShopRunner(ctrl, mode="peak", sleep_fn=lambda _: None).run()
    assert not result.success
    assert not ctrl.clicks


def test_resume_keeps_clicking_once_when_pause_does_not_advance(tmp_path) -> None:
    frame = _capture("cap_060.png")
    clock = FakeClock()
    ctrl = FakeFrameController(lambda _: frame, tmp_path)
    result = CoffeeShopRunner(
        ctrl, stall_timeout_sec=1, sleep_fn=clock.sleep, monotonic_fn=clock.monotonic
    ).run()
    assert not result.success
    assert ctrl.clicks == [CONTINUE_ICON]
    assert result.debug_frame is not None


def test_five_cup_exit_uses_icon_and_confirms_following_dialog(tmp_path) -> None:
    frame = _capture("coffee_pause_stalled.png")
    dialog = _capture("cap_061.png")
    assert live_scene(frame) == "pause"
    ctrl = FakeFrameController(lambda _: frame, tmp_path)
    runner = CoffeeShopRunner(ctrl, sleep_fn=lambda _: None)
    state = _State(stage="play", cups=5, quitting=True, quit_action="esc")
    runner._step_fast_quit(frame, state)
    runner._step_fast_quit(frame, state)
    frame = dialog
    runner._step_fast_quit(frame, state)
    runner._step_fast_quit(frame, state)
    assert ctrl.clicks == [(190, 985), m.UI_COORDS_1080P["endrun_ok"]]
