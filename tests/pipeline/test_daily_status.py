"""Exercise reports and training via an Agent connection and in-memory controller."""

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
    subprocess.run([sys.executable, __file__], cwd=tmp_path, check=True, timeout=190)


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

    video = None
    route = None

    class Replay(CustomController):
        def request_uuid(self):
            return "daily-status"

        def connect(self):
            return True

        def screencap(self):
            if route is not None:
                return route()
            if video is not None:
                return next(video, frames[-1])
            return frames[min(len(events), len(frames) - 1)]

        def click(self, x, y):
            events.append((x, y))
            return video is not None or len(events) < len(frames)

        def touch_down(self, contact, x, y, pressure):
            return self.click(x, y)

        def release(self, *_):
            return True

        def key_down(self, key):
            events.append(key)
            return video is not None or (key == 27 and len(events) < len(frames))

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
    env = {
        **os.environ,
        "PI_USER_DATA_DIR": str(Path.cwd()),
        "PYTHONPATH": str(ROOT),
        "PYTHONUTF8": "1",
    }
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
                ("DetectivePassRead", [2], [], "剩余额度 11000 点"),
                ("DetectivePassRead", [3], [], "距升级还差 100 点"),
                ("DetectivePassRead", [26], [], "剩余额度 12000 点"),
                ("DetectivePassRead", [27], [], "剩余额度 11500 点"),
                ("WeeklyRead", [93], [], "永恒与瞬息·三阶"),
                ("WeeklyRead", [94], [], "告别与焚毁·三阶"),
            ]:
                if entry == "WeeklyRead" and not (CAPTURES / f"cap_{ids[0]:03}.png").exists():
                    continue
                events.clear()
                messages.clear()
                frames.clear()
                for i in ids:
                    data = np.frombuffer((CAPTURES / f"cap_{i:03d}.png").read_bytes(), np.uint8)
                    frames.append(
                        cv2.resize(cv2.imdecode(data, 1), (1280, 720), interpolation=cv2.INTER_AREA)
                    )
                overrides = {"TrainingRead": {"attach": {"Reserve": 30}}}
                if entry == "TrainingEntry":
                    overrides["TrainingEntry"] = {"attach": {"TrainingPlanRounds": 2}}
                    overrides["TrainingReport"] = {"attach": {"TrainingPlanBudget": 90}}
                job = tasker.post_task(entry, overrides).wait()
                assert job.succeeded, (ids, events, [n.name for n in job.get().nodes])
                assert len(messages) == 1 and expected in messages[0], messages
                if entry == "DetectivePassRead":
                    assert "侦探行令" in messages[0]
                elif entry == "WeeklyRead":
                    assert "剩余 3/3 次" in messages[0] and "预计可领 0 次" in messages[0]
                elif entry == "TrainingEntry":
                    assert "预留目标 30 点，预算 90 点，最多 2 场" in messages[0]
                else:
                    assert "43" in messages[0] and "1770/5225" in messages[0]
                for event, target in zip(events, targets, strict=True):
                    if target == 27:
                        assert event == 27
                    else:
                        x, y, w, h = target
                        assert x <= event[0] < x + w and y <= event[1] < y + h, events
            if (CAPTURES / "cap_092.png").exists():
                events.clear()
                messages.clear()
                frames[:] = [
                    cv2.resize(
                        cv2.imread(str(CAPTURES / "cap_092.png")),
                        (1280, 720),
                        interpolation=cv2.INTER_AREA,
                    )
                ]
                assert not tasker.post_task("WeeklyRead").wait().succeeded
                assert not events and not messages

            recording = CAPTURES / "training_combat_2026-12-30.mp4"
            if recording.exists() and (CAPTURES / "cap_094.png").exists():
                import json

                options = json.loads((ROOT / "assets/tasks/TrainingCombat.json").read_text("utf8"))[
                    "option"
                ]

                def selected(name, value):
                    return next(
                        case["pipeline_override"]
                        for case in options[name]["cases"]
                        if case["name"] == value
                    )

                def resize(image):
                    return cv2.resize(image, (1280, 720), interpolation=cv2.INTER_AREA)

                def still(name):
                    return resize(cv2.imread(str(CAPTURES / name)))

                entry = selected("CombatStart", "ExerciseIV")
                for name, overrides in [("cap_094.png", entry), ("training_combat_claim.png", {})]:
                    events.clear()
                    frames[:] = [still(name)]
                    video = iter(frames)
                    assert not tasker.post_task("TrainingCombatEntry", overrides).wait().succeeded
                    assert not events

                locked = still("cap_092.png")
                locked[246:270, 209:230] = locked[300:324, 209:230]
                frames[:] = [locked]
                video = iter(frames)
                assert not tasker.post_task("TrainingCombatEntry", entry).wait().succeeded
                assert not events

                clip = cv2.VideoCapture(str(recording))
                samples = {}
                for n in [
                    *[i / 30 for i in range(174, 185)],
                    8,
                    10,
                    11,
                    12,
                    13,
                    14,
                    15,
                    16,
                    16.5,
                    17,
                ]:
                    clip.set(cv2.CAP_PROP_POS_MSEC, n * 1000)
                    ok, image = clip.read()
                    assert ok
                    samples[n] = resize(image)
                clip.release()
                for sequence in [
                    [samples[6]] * 4 + [still("training_combat_overworld.png")],
                    [samples[16], samples[17]],
                ]:
                    frames[:] = sequence
                    video = iter(frames)
                    assert not tasker.post_task("TrainingCombatEntry").wait().succeeded
                    assert not events

                for mode in ["Current", "Main2", "Rotation"]:
                    events.clear()
                    frames[:] = [still("cap_092.png")] * 4 + list(samples.values())
                    video = iter(frames)
                    overrides = {**entry, **selected("CombatMode", mode)}
                    job = tasker.post_task("TrainingCombatEntry", overrides).wait()
                    assert job.succeeded, (mode, events)
                    assert events[0] == (1112, 658)
                    if mode == "Current":
                        assert events[1] == ord("Q"), events
                        assert events.count(ord("Q")) == 1
                    else:
                        assert events[1:3] == [ord("2" if mode == "Main2" else "1"), ord("E")], (
                            events
                        )
                    assert (640, 360) in events
                    assert all(
                        point in ((640, 360), ord("Q"), ord("E"), ord("2")) for point in events[3:]
                    ), events
                from training_route_replay import exercise_replay

                frames[:] = [still("cap_092.png")]
                video = iter(frames)
                events.clear()
                locked_tier = {"TrainingRunEntry": {"attach": {"RunTier": "Tier6"}}}
                assert not tasker.post_task("TrainingRunEntry", locked_tier).wait().succeeded
                assert not events
                route = exercise_replay(still, samples, events)
                events.clear()
                job = tasker.post_task(
                    "TrainingRunEntry", {"__RunClaim": {"attach": {"RunClaims": "Twice"}}}
                ).wait()
                assert job.succeeded, events
                assert events.count((754, 509)) == 2, events
                assert events.count((809, 659)) == 1, events
                events.clear()
                route = exercise_replay(still, samples, events, double_result=True)
                assert (
                    not tasker.post_task(
                        "TrainingRunEntry", {"__RunClaim": {"attach": {"RunClaims": "Twice"}}}
                    )
                    .wait()
                    .succeeded
                )
                assert events.count((754, 509)) == 1 and (809, 659) not in events
                assert (Path.cwd() / "config/training-claim.pending").exists()
                events.clear()
                assert not tasker.post_task("TrainingRunEntry").wait().succeeded
                assert not events
        finally:
            if client.connected:
                client.disconnect()


if __name__ == "__main__":
    replay()
