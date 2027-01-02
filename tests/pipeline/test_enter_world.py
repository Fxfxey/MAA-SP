"""Replay the login pipeline against local captures, never against a live controller."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CAPTURES = ROOT / "docs/captures"
PIPELINE = ROOT / "assets/resource/pipeline/lifecycle/enter_world.json"


def test_world_entry_has_no_unconditional_input_or_repeated_actions() -> None:
    nodes = json.loads(PIPELINE.read_text(encoding="utf-8"))
    nav = json.loads(
        (ROOT / "assets/resource/pipeline/common/navigation.json").read_text(encoding="utf-8")
    )
    assert "[JumpBack]LoginClickStart" in nav["SceneEnterMenu"]["next"]
    assert not (ROOT / "assets/tasks/EnterWorld.json").exists()
    entry = "LoginEnterWorld"

    def walk(name: str, path: tuple[str, ...]) -> None:
        assert name not in path
        node = nodes[name]
        action = node.get("action", {}).get("type", "DoNothing")
        if action != "DoNothing":
            assert name in {"LoginClickStart", "LoginClaimMonthly"}
            assert action == "Click" and node["action"]["param"]["target"] is True
            assert node["recognition"]["type"] == "And"
            assert node["recognition"]["param"]["box_index"] == 0
        if not node.get("next"):
            assert name == "LoginWorldReady"
        for target in node.get("next", []):
            walk(target, (*path, name))

    walk(entry, ())


def test_login_replay(tmp_path: Path) -> None:
    from tools.build_install import copy_ocr_models, resolve_local_ocr_dir

    if not (CAPTURES / "cap_043.png").is_file():
        pytest.skip("Local login captures not available")
    try:
        models = resolve_local_ocr_dir(ROOT)
    except FileNotFoundError:
        pytest.skip("Local OCR weights not available")
    shutil.copytree(ROOT / "assets/resource", tmp_path / "resource")
    copy_ocr_models(models, tmp_path)
    # The Python AgentServer and local Tasker must live in different processes.
    subprocess.run([sys.executable, __file__], cwd=tmp_path, timeout=75, check=True)


def _replay() -> None:
    sys.path.insert(0, str(ROOT))
    import cv2
    import numpy as np
    from maa.controller import CustomController
    from maa.resource import Resource
    from maa.tasker import Tasker

    from agent.lifecycle.login_debug import LoginFailureSink

    def frame(i: int) -> np.ndarray:
        data = np.frombuffer((CAPTURES / f"cap_{i:03d}.png").read_bytes(), dtype=np.uint8)
        return cv2.resize(cv2.imdecode(data, 1), (1280, 720), interpolation=cv2.INTER_AREA)

    class Replay(CustomController):
        def __init__(self) -> None:
            super().__init__()
            self.images = [frame(43)]
            self.clicks: list[tuple[int, int]] = []

        def request_uuid(self) -> str:
            return "login-replay"

        def connect(self) -> bool:
            return True

        def screencap(self) -> np.ndarray:
            return self.images.pop(0) if len(self.images) > 1 else self.images[0]

        def click(self, x: int, y: int) -> bool:
            self.clicks.append((x, y))
            return True

        def touch_down(self, contact: int, x: int, y: int, pressure: int) -> bool:
            return self.click(x, y)

        def touch_up(self, contact: int) -> bool:
            return True

        def _unexpected(self, *_args: object) -> bool:
            self.clicks.append((-1, -1))
            return False

        start_app = stop_app = swipe = touch_move = _unexpected
        click_key = input_text = key_down = key_up = _unexpected

    resource = Resource()
    resource.use_cpu()
    assert resource.post_bundle("./resource").wait().succeeded
    ctrl = Replay()
    assert ctrl.post_connection().wait().succeeded
    tasker = Tasker()
    assert tasker.bind(resource, ctrl)
    sink = LoginFailureSink()
    assert tasker.add_sink(sink) is not None
    title = frame(43)
    world = frame(14)
    monthly = frame(21)
    signed_out = title.copy()
    signed_out[288:338, 1200:] = 0
    no_days = monthly.copy()
    no_days[170:235, 560:760] = 0
    start_roi = (465, 470, 350, 75)
    monthly_roi = (500, 495, 280, 95)
    for images, expected, success in [
        ([title, frame(20), monthly, world], [start_roi, monthly_roi], True),
        ([title, world], [start_roi], True),
        ([world], [], True),
        ([signed_out], [], False),
        ([no_days], [], False),
        ([title], [start_roi], False),
    ]:
        last_frame = images[-1]
        before = set(Path("debug").glob("*_login_failed.png"))
        ctrl.images = images
        ctrl.clicks.clear()
        override = (
            {}
            if success
            else {n: {"timeout": 1000} for n in ("LoginEnterWorld", "LoginClickStart")}
        )
        job = tasker.post_task("LoginEnterWorld", override).wait()
        result = job.get()
        assert result is not None
        names = [node.name for node in result.nodes]
        assert job.succeeded == success, (names, ctrl.clicks)
        new_frames = set(Path("debug").glob("*_login_failed.png")) - before
        if success:
            assert names[-1] == "LoginWorldReady"
            assert not new_frames
            if len(expected) == 2:
                assert names == [
                    "LoginEnterWorld",
                    "LoginClickStart",
                    "LoginLoading",
                    "LoginClaimMonthly",
                    "LoginWorldReady",
                ]
        else:
            assert len(new_frames) == 1
            saved = cv2.imdecode(np.frombuffer(new_frames.pop().read_bytes(), dtype=np.uint8), 1)
            expected_frame = last_frame.copy()
            expected_frame[693:, :160] = 0
            assert np.array_equal(saved, expected_frame)
        assert len(ctrl.clicks) == len(expected), (names, ctrl.clicks)
        for (x, y), (left, top, w, h) in zip(ctrl.clicks, expected, strict=True):
            assert left <= x < left + w and top <= y < top + h, (names, ctrl.clicks)


if __name__ == "__main__":
    _replay()
