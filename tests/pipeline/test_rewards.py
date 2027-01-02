"""Exercise the rewards-only preset without connecting to a game or moving the cursor."""

import json
import shutil
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"
CAPTURES = ROOT / "docs/captures"


def _load(relative: str) -> dict:
    return json.loads((ASSETS / relative).read_text(encoding="utf-8"))


def _preset() -> list[dict]:
    return _load("tasks/preset/DailyRewardsOnly.json")["preset"][0]["task"]


def _options(entry: str) -> dict:
    overrides = {}
    for item in _preset():
        data = _load(f"tasks/{item['name']}.json")
        if data["task"][0]["entry"] == entry:
            for name, value in item.get("option", {}).items():
                cases = data["option"][name]["cases"]
                overrides.update(next(c["pipeline_override"] for c in cases if c["name"] == value))
    return overrides


def test_rewards_only_never_reaches_dispatch_or_other_activities() -> None:
    assert "tasks/preset/DailyRewardsOnly.json" in _load("interface.json")["import"]
    assert [t["name"] for t in _preset() if t.get("enabled", True)] == [
        "RealEstate",
        "CityRoaming",
        "DetectivePass",
    ]
    assert "tasks/DailyRewards.json" in _load("interface.json")["import"]
    assert _preset()[0]["option"]["RealEstateAutoAssist"] == "No"
    assert _preset()[2]["option"]["DetectivePassScope"] == "Current"
    nodes = {}
    for path in (ASSETS / "resource/pipeline").rglob("*.json"):
        nodes.update(json.loads(path.read_text(encoding="utf-8")))
    pending = [_load(f"tasks/{t['name']}.json")["task"][0]["entry"] for t in _preset()]
    for entry in pending:
        for name, override in _options(entry).items():
            nodes[name].update(override)
    visited: set[str] = set()
    while pending:
        name = pending.pop()
        if name in visited or not nodes[name].get("enabled", True):
            continue
        visited.add(name)
        node = nodes[name]
        action = node.get("action", {}).get("type", "DoNothing")
        assert action in {"Click", "ClickKey", "DoNothing"}
        if action != "DoNothing":
            assert node["recognition"]["type"] != "DirectHit"
        pending.extend(t.removeprefix("[JumpBack]") for t in node.get("next", []))
    assert visited.isdisjoint(
        {
            "RealEstateClickReportOneKeyAssist",
            "RealEstateCheckAssistBadge",
            "RealEstateOverviewOneKeyAssist",
            "RealEstateClickCompletedAssistBubble",
            "RealEstateBadgeUnassigned",
            "DetectivePassSwitchWeekly",
            "DetectivePassSwitchSeason",
        }
    )


def test_mail_and_achievement_preset_only_opens_requested_pages() -> None:
    preset_file = "tasks/preset/MailAndAchievements.json"
    imports = _load("interface.json")["import"]
    assert preset_file in imports
    tasks = _load(preset_file)["preset"][0]["task"]
    assert [task["name"] for task in tasks if task["enabled"]] == [
        "MailRewards",
        "AchievementRewards",
    ]
    nodes = _load("resource/pipeline/common/extra_rewards.json")
    for task in tasks:
        name = task["name"]
        filename = f"tasks/{name}.json"
        assert filename in imports
        assert _load(filename)["task"][0]["entry"] == name + "Entry"
        assert nodes[name + "Claim"]["next"] == [name + "Popup", name + "Empty"]
        assert nodes[name + "Popup"]["next"] == [name + "Empty"]
        assert nodes[name + "Empty"]["next"] == [name + "Home"]
        assert nodes[name + "Home"]["next"] == ["SceneRewardWorldReady", "SceneInMenu"]


@pytest.mark.parametrize("scope", ["daily", "extra"])
def test_rewards_replay(tmp_path: Path, scope: str) -> None:
    from tools.build_install import copy_ocr_models, resolve_local_ocr_dir

    if not (CAPTURES / "cap_051.png").is_file():
        pytest.skip("Real reward captures are local only")
    try:
        models = resolve_local_ocr_dir(ROOT)
    except FileNotFoundError:
        pytest.skip("Local OCR weights not available")
    shutil.copytree(ASSETS / "resource", tmp_path / "resource")
    copy_ocr_models(models, tmp_path)
    if scope == "extra" and not (CAPTURES / "cap_059.png").is_file():
        pytest.skip("Requires local mail and achievement captures")
    subprocess.run([sys.executable, __file__, scope], cwd=tmp_path, timeout=240, check=True)


def _run() -> None:
    sys.path.insert(0, str(ROOT))
    import cv2
    import numpy as np
    from maa.controller import CustomController
    from maa.resource import Resource
    from maa.tasker import Tasker

    from agent.lifecycle.login_debug import DailyFailureSink

    @lru_cache
    def frame(i: int | str) -> np.ndarray:
        filename = f"cap_{i:03d}.png" if isinstance(i, int) else i
        data = np.frombuffer((CAPTURES / filename).read_bytes(), dtype=np.uint8)
        return cv2.resize(cv2.imdecode(data, 1), (1280, 720), interpolation=cv2.INTER_AREA)

    class Replay(CustomController):
        def __init__(self) -> None:
            super().__init__()
            self.index = 0
            self.stages = [1]
            self.inputs = []
            self.delayed_stage = None
            self.stage_started = 0.0

        def request_uuid(self) -> str:
            return "rewards-replay"

        def connect(self) -> bool:
            return True

        def screencap(self) -> np.ndarray:
            if self.delayed_stage:
                stage, delay = self.delayed_stage
                if self.index == stage and time.monotonic() - self.stage_started >= delay:
                    self.index += 1
            return frame(self.stages[self.index])

        def _input(self, event) -> bool:
            self.inputs.append(event)
            if self.index >= len(self.stages) - 1:
                return False
            self.index += 1
            self.stage_started = time.monotonic()
            return True

        def click(self, x: int, y: int) -> bool:
            return self._input((x, y))

        def touch_down(self, contact: int, x: int, y: int, pressure: int) -> bool:
            return self.click(x, y)

        def click_key(self, key: int) -> bool:
            return self._input(key)

        def _release(self, *_args) -> bool:
            return True

        def _reject(self, *_args) -> bool:
            return self._input(-1)

        key_down = click_key
        key_up = touch_up = _release
        start_app = stop_app = swipe = touch_move = input_text = _reject

    resource = Resource()
    resource.use_cpu()
    assert resource.post_bundle("./resource").wait().succeeded
    ctrl = Replay()
    assert ctrl.post_connection().wait().succeeded
    tasker = Tasker()
    assert tasker.bind(resource, ctrl)
    sink = DailyFailureSink()
    assert tasker.add_sink(sink) is not None

    def run(entry, stages, expected, *, success=True, disable=(), preset=True, delay=None):
        ctrl.stages, ctrl.index, ctrl.inputs = stages, 0, []
        ctrl.delayed_stage = delay
        override = _options(entry) if preset else {}
        if not success:
            for name in resource.node_list:
                override.setdefault(name, {})["timeout"] = 1200
        for name in disable:
            override.setdefault(name, {})["enabled"] = False
        before = set(Path("debug").glob("*_failed.png"))
        job = tasker.post_task(entry, override).wait()
        detail = job.get()
        assert detail is not None
        names = [node.name for node in detail.nodes]
        context = (entry, stages, ctrl.inputs, names)
        print(context, flush=True)
        assert job.succeeded == success, context
        assert len(ctrl.inputs) == len(expected), context
        for event, target in zip(ctrl.inputs, expected, strict=True):
            if isinstance(target, int):
                assert event == target, context
            else:
                x, y, w, h = target
                assert x <= event[0] < x + w and y <= event[1] < y + h, context
        after = set(Path("debug").glob("*_failed.png")) - before
        assert len(after) == int(not success), context
        if after:
            saved = cv2.imdecode(np.frombuffer(after.pop().read_bytes(), dtype=np.uint8), 1)
            assert not saved[693:, :160].any()
            if entry in {"MailRewardsEntry", "RewardClaimEntry"}:
                assert not saved[72:633].any()
        return names

    home = (1145, 10, 70, 65)
    estate = (850, 340, 110, 90)
    income = (155, 50, 175, 60)
    row = (935, 180, 190, 425)
    gift = (190, 200, 60, 295)
    reward = (480, 615, 320, 75)
    claim = (805, 610, 270, 80)
    if sys.argv[1:] == ["extra"]:
        envelope = (930, 208, 28, 19)
        mail = (210, 638, 90, 32)
        arrow = (1106, 331, 27, 28)
        achievements = (945, 304, 67, 35)
        collect = (1090, 640, 151, 38)
        run("MailRewardsEntry", [14, 56, 57, 40, 52, 14], [27, envelope, mail, reward, home])
        run("MailRewardsEntry", [1, 52, 14], [envelope, home])
        run("MailRewardsEntry", [58, 52, 14], [envelope, home])
        run("MailRewardsEntry", [57, 57], [mail], success=False)
        run("MailRewardsEntry", [57, 40, 40], [mail, reward], success=False)
        run("MailRewardsEntry", [59], [], success=False)
        run(
            "AchievementRewardsEntry",
            [14, 56, 58, 59, 40, 55, 14],
            [27, arrow, achievements, collect, reward, home],
        )
        run("AchievementRewardsEntry", [1, 58, 55, 14], [arrow, achievements, home])
        run("AchievementRewardsEntry", [58, 55, 14], [achievements, home])
        run("AchievementRewardsEntry", [59, 43], [collect], success=False)
        run("AchievementRewardsEntry", [59, 59], [collect], success=False)
        run(
            "AchievementRewardsEntry",
            [59],
            [],
            success=False,
            disable=("AchievementRewardsReady",),
        )
        run("RewardClaimEntry", [43], [], success=False)
        run("RewardClaimEntry", [57, 57], [mail], success=False)
        run("RewardClaimEntry", [59, 40, 55], [collect, reward])
        return
    failed_world = "world_estate_failed.png"
    world = failed_world if (CAPTURES / failed_world).is_file() else 14
    names = run("RealEstateEntry", [world, 1, 24, 11, world], [27, estate, income, home])
    assert names.index("__SceneWorldCandidate") < names.index("__SceneEnterMenuPressEsc")
    assert "RealEstateConfirmClaimed" in names
    run("RealEstateEntry", [12, 1, 6, 11, 14], [home, estate, income, home])
    run("RealEstateEntry", [12, 1, 11, 14], [home, estate, home], preset=False)
    run("RealEstateEntry", [21, 40, 14, 1, 11, 14], [(500, 495, 280, 95), reward, 27, estate, home])
    run("RealEstateEntry", [19, 11, 14], [(345, 615, 260, 75), home])
    run("RealEstateEntry", [1], [], success=False, disable=("RealEstateOpenFromMenu",))
    run("RealEstateEntry", [43], [], success=False)
    run("RealEstateEntry", [14, 14], [27, 27], success=False)
    run("RealEstateEntry", [6, 6], [income], success=False)
    run("RealEstateEntry", [11, 11], [home], success=False)
    run(
        "CityRoamingEntry",
        [world, 1, 51, 41, world],
        [27, (325, 255, 100, 95), (192, 130, 130, 56), home],
    )
    run("CityRoamingEntry", [22, 23, 40, 41, 14], [row, gift, reward, home])
    run("CityRoamingEntry", [22, 41, 23, 41, 14], [row, gift, home], delay=(1, 3.0))
    run("CityRoamingEntry", [22, 41, 14], [row, home])
    run("CityRoamingEntry", [22, 43], [row], success=False)
    run("CityRoamingEntry", [22, 22], [row], success=False)
    run("CityRoamingEntry", [31, 31], [gift], success=False)
    run("CityRoamingEntry", [23, 40, 40], [gift, reward], success=False)
    names = run(
        "DetectivePassEntry",
        [world, 1, 26, 40, 3, 27, 40, 2, world],
        [
            27,
            (925, 255, 110, 95),
            claim,
            reward,
            (500, 15, 70, 55),
            claim,
            reward,
            home,
        ],
    )
    assert "DetectivePassClaimChronicle" in names
    assert "DetectivePassClaimRecord" in names
    assert names[-1] == "SceneRewardWorldReady"
    # A click that leaves the daily tab selected must not advance to the next tab.
    run("DetectivePassEntry", [3, 3], [(70, 340, 160, 70)], success=False, preset=False)
    run("DetectivePassEntry", [26, 26], [claim], success=False)
    run(
        "DetectivePassEntry",
        [26, 26],
        [(1020, 235, 200, 370)],
        success=False,
        disable=("DetectivePassClaimChronicle",),
    )
    names = run("RewardClaimEntry", [57, 52], [(190, 625, 125, 48)], preset=False)
    assert "RewardClaimMail" in names and "RewardClaimMailDisabled" in names
    run("RewardClaimEntry", [52], [], preset=False)
    names = run("RewardClaimEntry", [59, 55], [(1015, 618, 190, 60)], preset=False)
    assert "RewardClaimAchievements" in names and "RewardClaimAchievementsDone" in names
    run("RewardClaimEntry", [55], [], preset=False)


if __name__ == "__main__":
    _run()
