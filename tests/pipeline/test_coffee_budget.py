"""Verify real local PP-OCR, frame scaling and menu overrides without desktop input."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CAPTURES = ROOT / "docs/captures"


def test_coffee_budget_replay(tmp_path: Path) -> None:
    from tools.build_install import copy_ocr_models, resolve_local_ocr_dir

    if not (CAPTURES / "cap_044.png").is_file():
        pytest.skip("Requires local coffee screenshots")
    try:
        models = resolve_local_ocr_dir(ROOT)
    except FileNotFoundError:
        pytest.skip("Requires local PP-OCR models")
    shutil.copytree(ROOT / "assets/resource", tmp_path / "resource")
    copy_ocr_models(models, tmp_path)
    # Standalone Tasker cannot share a process with AgentServer.
    subprocess.run([sys.executable, __file__], check=True, cwd=tmp_path, timeout=60)


def _replay() -> None:
    sys.path.insert(0, str(ROOT))
    import cv2
    import numpy as np
    from maa.controller import CustomController
    from maa.custom_action import CustomAction
    from maa.resource import Resource
    from maa.tasker import Tasker

    from agent.coffee.runner import CoffeeShopRunner
    from agent.coffee.schedule_ocr import make_balance_reader
    from agent.core.controller_io import MaaControllerAdapter

    images = []
    for i in (16, 44, 42):
        data = np.frombuffer((CAPTURES / f"cap_{i:03d}.png").read_bytes(), dtype=np.uint8)
        images.append(cv2.imdecode(data, 1))
    events = []

    class Memory(CustomController):
        def request_uuid(self):
            return "coffee-offline"

        def connect(self):
            return True

        def screencap(self):
            return cv2.resize(images[0], (1280, 720), interpolation=cv2.INTER_AREA)

        def reject(self, *_args):
            events.append("unexpected input")
            return False

        start_app = stop_app = click = swipe = touch_down = touch_move = touch_up = reject
        click_key = input_text = key_down = key_up = reject

    readings = []
    configs = []
    messages = []

    class Probe(CustomAction):
        def run(self, context, argv):
            read = make_balance_reader(context)
            for name in (
                "CoffeeShopEntry",
                "CoffeeShopInvokeAgent",
                "CoffeeShopInMenu",
                "CoffeeShopResume",
            ):
                configs.append(context.get_node_data(name)["attach"])
            for image, page in zip(images, ("menu", "menu", "reward"), strict=True):
                reduced = cv2.resize(image, (1280, 720), interpolation=cv2.INTER_AREA)
                restored = cv2.resize(reduced, (1920, 1080), interpolation=cv2.INTER_CUBIC)
                readings.append((read(image, page), read(restored, page)))
            runner = CoffeeShopRunner(
                MaaControllerAdapter(context.tasker.controller),
                reserve=300,
                read_balance=read,
                sleep_fn=lambda _: None,
                stall_timeout_sec=4,
            )
            messages.append(runner.run().stop_reason)
            return CustomAction.RunResult(success=True)

    resource = Resource()
    resource.use_cpu()
    assert resource.post_bundle("./resource").wait().succeeded
    probe = Probe()
    assert resource.register_custom_action("CoffeeShopRunLoop", probe)
    ctrl = Memory()
    assert ctrl.post_connection().wait().succeeded
    tasker = Tasker()
    assert tasker.bind(resource, ctrl)
    options = json.loads((ROOT / "assets/tasks/CoffeeShop.json").read_text("utf-8"))["option"]
    override = {}
    for name, selected in [
        ("CoffeeShopMode", "DailyFast"),
        ("CoffeeShopClaimLimit", "Three"),
        ("CoffeeShopReserve", "Keep60"),
        ("CoffeeShopFastCups", "Cups3"),
    ]:
        case = next(c for c in options[name]["cases"] if c["name"] == selected)
        override.update(case["pipeline_override"])
    override["CoffeeShopInvokeAgent"]["next"] = []
    job = tasker.post_task("CoffeeShopInvokeAgent", override).wait()
    assert job.succeeded
    assert configs == [{"Mode": "fast"}, {"MaxClaims": 3}, {"Reserve": 60}, {"FastCups": 3}]
    assert readings == [(300, 300), (13, 13), (0, 0)]
    assert not events
    assert "预留" in messages[0]


if __name__ == "__main__":
    _replay()
