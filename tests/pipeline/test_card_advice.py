"""Exercise the read-only task through the production AgentServer."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CAPTURES = ROOT / "docs/captures"


def test_advice_over_agent_ipc(tmp_path: Path) -> None:
    from tools.build_install import copy_ocr_models, resolve_local_ocr_dir

    if not (CAPTURES / "cap_048.png").is_file():
        pytest.skip("Requires a local Redvine capture")
    try:
        models = resolve_local_ocr_dir(ROOT)
    except FileNotFoundError:
        pytest.skip("Requires local OCR weights")
    shutil.copytree(ROOT / "assets/resource", tmp_path / "resource")
    copy_ocr_models(models, tmp_path)
    subprocess.run([sys.executable, __file__], cwd=tmp_path, timeout=75, check=True)


def _replay() -> None:
    import cv2
    import numpy as np
    from maa.agent_client import AgentClient
    from maa.context import ContextEventSink
    from maa.controller import CustomController
    from maa.event_sink import NotificationType
    from maa.resource import Resource
    from maa.tasker import Tasker

    def load_capture(number):
        data = (CAPTURES / f"cap_{number:03d}.png").read_bytes()
        return cv2.resize(
            cv2.imdecode(np.frombuffer(data, np.uint8), 1),
            (1280, 720),
            interpolation=cv2.INTER_AREA,
        )

    class Replay(CustomController):
        def __init__(self):
            super().__init__()
            self.images = [load_capture(48)]
            self.calls = 0
            self.inputs = []

        def request_uuid(self):
            return "redvine-advice-replay"

        def connect(self):
            return True

        def screencap(self):
            image = self.images[min(self.calls, len(self.images) - 1)]
            self.calls += 1
            return image

        def reject(self, *args):
            self.inputs.append(args)
            return False

        click = swipe = touch_down = touch_up = touch_move = key_down = key_up = reject
        start_app = stop_app = click_key = input_text = reject

    class Notifications(ContextEventSink):
        def on_node_recognition(self, context, noti_type, detail):
            if (
                noti_type == NotificationType.Succeeded
                and detail.name == "__CardAdviceShow"
                and isinstance(detail.focus, dict)
            ):
                messages.append(detail.focus.get("Node.Recognition.Succeeded", ""))

    messages = []
    resource = Resource()
    resource.use_cpu()
    assert resource.post_bundle("./resource").wait().succeeded
    controller = Replay()
    assert controller.post_connection().wait().succeeded
    tasker = Tasker()
    assert tasker.bind(resource, controller)
    assert tasker.add_context_sink(Notifications()) is not None
    client = AgentClient()
    assert client.set_timeout(12000)
    assert client.bind(resource)
    env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONUTF8": "1"}
    with subprocess.Popen(
        [sys.executable, "-m", "agent.main", client.identifier],
        env=env,
    ) as agent:
        try:
            assert client.connect()
            assert tasker.post_task("CardAdviceEntry").wait().succeeded
            assert any("1、2、3、4" in msg and "160" in msg for msg in messages), messages
            assert not controller.inputs

            options = {
                "CardAdviceEntry": {"attach": {"Display": "both"}},
                "__CardAdviceShow": {"attach": {"Count": 3}},
            }
            assert tasker.post_task("CardAdviceEntry", options).wait().succeeded
            assert "雪花K" in messages[-1] and messages[-1].count("备选") == 2
            assert not controller.inputs

            controller.calls = 0
            controller.images = [load_capture(48), load_capture(47)]
            assert not tasker.post_task("CardAdviceEntry").wait().succeeded
            assert not controller.inputs
            assert list(Path("debug").glob("*_redvine_advice_unknown.png"))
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
