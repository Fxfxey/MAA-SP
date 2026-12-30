"""Exercise the normal coffee task through a separate production Agent process."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CAPTURES = ROOT / "docs/captures"
CAPTURE_IDS = (62, 63, 16, 14)


def test_coffee_resume_over_agent(tmp_path: Path) -> None:
    from tools.build_install import copy_ocr_models, resolve_local_ocr_dir

    if not all((CAPTURES / f"cap_{n:03d}.png").is_file() for n in CAPTURE_IDS):
        pytest.skip("Requires local coffee settlement captures")
    try:
        models = resolve_local_ocr_dir(ROOT)
    except FileNotFoundError:
        pytest.skip("Requires local OCR models")
    shutil.copytree(ROOT / "assets/resource", tmp_path / "resource")
    copy_ocr_models(models, tmp_path)
    subprocess.run([sys.executable, __file__], cwd=tmp_path, check=True, timeout=90)


def _replay() -> None:
    import cv2
    import numpy as np
    from maa.agent_client import AgentClient
    from maa.controller import CustomController
    from maa.resource import Resource
    from maa.tasker import Tasker

    def load_capture(number):
        data = np.frombuffer((CAPTURES / f"cap_{number:03d}.png").read_bytes(), dtype=np.uint8)
        return cv2.resize(cv2.imdecode(data, 1), (1280, 720), interpolation=cv2.INTER_AREA)

    class Replay(CustomController):
        def __init__(self):
            super().__init__()
            self.frames = [load_capture(number) for number in CAPTURE_IDS]
            self.index = 0
            self.events = []

        def request_uuid(self):
            return "coffee-resume-replay"

        def connect(self):
            return True

        def screencap(self):
            return self.frames[self.index]

        def click(self, x, y):
            self.events.append((x, y))
            if self.index + 1 >= len(self.frames):
                return False
            self.index += 1
            return True

        def touch_down(self, contact, x, y, pressure):
            return self.click(x, y)

        def touch_up(self, contact):
            return True

        def reject(self, *args):
            self.events.append("unexpected input")
            return False

        start_app = stop_app = swipe = touch_move = key_down = key_up = click_key = input_text = (
            reject
        )

    resource = Resource()
    resource.use_cpu()
    assert resource.post_bundle("./resource").wait().succeeded
    controller = Replay()
    assert controller.post_connection().wait().succeeded
    tasker = Tasker()
    assert tasker.bind(resource, controller)
    client = AgentClient()
    assert client.set_timeout(18000)
    assert client.bind(resource)
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT),
        "PYTHONUTF8": "1",
        "PI_USER_DATA_DIR": str(Path.cwd()),
    }
    with subprocess.Popen(
        [sys.executable, "-m", "agent.main", client.identifier], env=env
    ) as agent:
        try:
            assert client.connect()
            job = tasker.post_task(
                "CoffeeShopEntry", {"CoffeeShopEntry": {"attach": {"StallTimeoutSec": 5}}}
            ).wait()
            names = [node.name for node in job.get().nodes]
            assert job.succeeded, (names, controller.events)
            assert "CoffeeShopResume" in names and "CoffeeShopInvokeAgent" in names
            assert names[-1] == "SceneRewardWorldReady"
            assert controller.events[:2] == [(865, 659), (470, 660)]
            assert len(controller.events) == 3
            x, y = controller.events[-1]
            assert 1195 <= x < 1270 and 10 <= y < 75
            assert not Path("config/coffee-claim.pending").exists()
        finally:
            if client.connected:
                client.disconnect()
            try:
                agent.wait(timeout=8)
            except subprocess.TimeoutExpired:
                agent.terminate()
                agent.wait(timeout=5)


if __name__ == "__main__":
    _replay()
