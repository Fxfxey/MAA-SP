"""Check the two read-only reports through the actual Agent connection."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CAPTURES = ROOT / "docs/captures"


def test_status_over_agent(tmp_path):
    from tools.build_install import copy_ocr_models, resolve_local_ocr_dir

    if not (CAPTURES / "cap_054.png").exists():
        pytest.skip("Local captures required")
    try:
        models = resolve_local_ocr_dir(ROOT)
    except FileNotFoundError:
        pytest.skip("Local OCR required")
    shutil.copytree(ROOT / "assets/resource", tmp_path / "resource")
    copy_ocr_models(models, tmp_path)
    subprocess.run([sys.executable, __file__], cwd=tmp_path, check=True, timeout=110)


def replay():
    import cv2
    import numpy as np
    from maa.agent_client import AgentClient
    from maa.context import ContextEventSink
    from maa.controller import CustomController
    from maa.event_sink import NotificationType
    from maa.resource import Resource
    from maa.tasker import Tasker

    messages = []
    events = []
    frames = []

    class Messages(ContextEventSink):
        def on_node_recognition(self, context, noti_type, detail):
            if noti_type == NotificationType.Succeeded and detail.name.endswith("Report"):
                messages.append(detail.focus["Node.Recognition.Succeeded"])

    class Replay(CustomController):
        def request_uuid(self):
            return "daily-status"

        def connect(self):
            return True

        def screencap(self):
            return frames[min(len(events), len(frames) - 1)]

        def click(self, x, y):
            events.append((x, y))
            return len(events) < len(frames)

        def touch_down(self, contact, x, y, pressure):
            return self.click(x, y)

        def release(self, *_):
            return True

        def key_down(self, key):
            events.append(key)
            return key == 27 and len(events) < len(frames)

        def reject(self, *_):
            events.append("unexpected")
            return False

        key_up = touch_up = release
        click_key = key_down
        start_app = stop_app = swipe = touch_move = input_text = reject

    resource = Resource()
    resource.use_cpu()
    assert resource.post_bundle("./resource").wait().succeeded
    ctrl = Replay()
    assert ctrl.post_connection().wait().succeeded
    tasker = Tasker()
    assert tasker.bind(resource, ctrl)
    assert tasker.add_context_sink(Messages()) is not None
    client = AgentClient()
    assert client.bind(resource)
    assert client.set_timeout(15000)
    home = (1145, 10, 70, 65)
    env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONUTF8": "1"}
    with subprocess.Popen([sys.executable, "-m", "agent.main", client.identifier], env=env):
        try:
            assert client.connect()
            for entry, ids, targets, expected in [
                ("ReputationEntry", [14, 1, 53, 14], [27, (610, 110, 60, 55), home], "已领取"),
                ("ReputationEntry", [54, 14], [home], "未达到该等级"),
                (
                    "TrainingEntry",
                    [14, 1, 41, 51, 14],
                    [27, (325, 255, 100, 95), (420, 135, 89, 44), home],
                    "64/240",
                ),
                ("TrainingEntry", [10, 14], [home], "82/240"),
            ]:
                events.clear()
                messages.clear()
                frames.clear()
                for i in ids:
                    data = np.frombuffer((CAPTURES / f"cap_{i:03d}.png").read_bytes(), np.uint8)
                    frames.append(
                        cv2.resize(cv2.imdecode(data, 1), (1280, 720), interpolation=cv2.INTER_AREA)
                    )
                job = tasker.post_task(entry, {"TrainingRead": {"attach": {"Reserve": 30}}}).wait()
                assert job.succeeded, (ids, events, [n.name for n in job.get().nodes])
                assert len(messages) == 1 and expected in messages[0], messages
                if entry == "TrainingEntry":
                    assert "预留目标 30" in messages[0]
                else:
                    assert "43" in messages[0] and "1770/5225" in messages[0]
                for event, target in zip(events, targets, strict=True):
                    if target == 27:
                        assert event == 27
                    else:
                        x, y, w, h = target
                        assert x <= event[0] < x + w and y <= event[1] < y + h, events
        finally:
            if client.connected:
                client.disconnect()


if __name__ == "__main__":
    replay()
