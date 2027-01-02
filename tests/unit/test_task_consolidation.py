"""Tests for consolidated MXU task definitions and category-stage linkage."""

from __future__ import annotations

import json
from pathlib import Path

from agent.core.daily_status import training_report
from agent.core.training_plan import TARGETS

ROOT = Path(__file__).resolve().parents[2]


def _load(rel_path: str) -> dict:
    return json.loads((ROOT / rel_path).read_text(encoding="utf-8"))


def test_enter_world_is_merged_into_launch_and_hidden_from_ui() -> None:
    interface = _load("assets/interface.json")
    locale = _load("assets/locales/interface/zh_cn.json")
    daily_full = _load("assets/tasks/preset/DailyFull.json")["preset"][0]
    navigation = _load("assets/resource/pipeline/common/navigation.json")

    assert "tasks/EnterWorld.json" not in interface["import"]
    assert not (ROOT / "assets/tasks/EnterWorld.json").exists()
    assert all("进入大世界" not in v for v in locale.values())
    assert locale["pretask.LaunchGamePC.label"] == "启动游戏"
    assert daily_full["pretask"] == [{"name": "LaunchGamePC"}]
    assert all(item["name"] != "EnterWorld" for item in daily_full["task"])
    assert "[JumpBack]LoginClickStart" in navigation["SceneEnterMenu"]["next"]

    # Every top-level entry that starts from overworld/menu can also advance past title screen
    for rel_path, entry_node in (
        ("assets/resource/pipeline/common/navigation.json", "SceneEnterMenu"),
        ("assets/resource/pipeline/estate/real_estate.json", "RealEstateEntry"),
        ("assets/resource/pipeline/roaming/city_roaming.json", "CityRoamingEntry"),
        ("assets/resource/pipeline/pass/detective_pass.json", "DetectivePassEntry"),
        ("assets/resource/pipeline/common/daily_status.json", "TrainingEntry"),
        ("assets/resource/pipeline/common/daily_status.json", "ReputationEntry"),
        ("assets/resource/pipeline/common/extra_rewards.json", "MailRewardsEntry"),
        ("assets/resource/pipeline/common/extra_rewards.json", "AchievementRewardsEntry"),
        ("assets/resource/pipeline/common/training_select.json", "TrainingSelectEntry"),
    ):
        pipeline_doc = _load(rel_path)
        assert "[JumpBack]LoginClickStart" in pipeline_doc[entry_node]["next"], entry_node
        assert "[JumpBack]__SceneFallbackClickClose" in pipeline_doc[entry_node]["next"], entry_node


def test_training_tasks_consolidated_and_categories_properly_linked() -> None:
    interface = _load("assets/interface.json")
    locale = _load("assets/locales/interface/zh_cn.json")
    training = _load("assets/tasks/Training.json")
    stages = _load("assets/tasks/TrainingStages.json")
    pipeline = _load("assets/resource/pipeline/common/training_select.json")

    for legacy in (
        "tasks/TrainingStatus.json",
        "tasks/TrainingSelect.json",
        "tasks/TrainingCombat.json",
        "tasks/TrainingRun.json",
    ):
        assert legacy not in interface["import"]
        assert not (ROOT / "assets" / legacy).exists()

    assert len(training["task"]) == 1
    assert training["task"][0]["name"] == "Training"
    assert locale[training["task"][0]["label"][1:]] == "历练培养"

    # Verify TrainingSelectCategory ROI covers all 5 vertical category tabs
    roi = pipeline["TrainingSelectCategory"]["recognition"]["param"]["roi"]
    assert roi[3] >= 300

    # Verify every category case links exclusively to its own stage option and covers all 26 stages
    expected_by_cat: dict[str, set[str]] = {}
    for target in TARGETS:
        expected_by_cat.setdefault(target.category, set()).add(target.name)

    category_option = stages["option"]["TrainingCategory"]
    stage_override_nodes: set[str] = set()
    for case in category_option["cases"]:
        cat_label = locale[case["label"][1:]]
        assert len(case["option"]) == 1
        stage_opt_name = case["option"][0]
        stage_cases = stages["option"][stage_opt_name]["cases"]
        stage_labels = {locale[sc["label"][1:]] for sc in stage_cases}
        assert stage_labels == expected_by_cat[cat_label]
        for sc in stage_cases:
            stage_override_nodes.update(sc["pipeline_override"].keys())

    # Ensure AutoRun attach targets do not collide across options
    auto_run = next(
        c for c in training["option"]["TrainingFunction"]["cases"] if c["name"] == "AutoRun"
    )
    assert "TrainingCategory" in auto_run["option"]
    tier_nodes = set(training["option"]["RunTier"]["cases"][0]["pipeline_override"].keys())
    claim_nodes = set(training["option"]["RunClaims"]["cases"][0]["pipeline_override"].keys())
    reserve_nodes = set(training["option"]["RunReserve"]["cases"][0]["pipeline_override"].keys())
    assert stage_override_nodes.isdisjoint(tier_nodes)
    assert stage_override_nodes.isdisjoint(claim_nodes)
    assert stage_override_nodes.isdisjoint(reserve_nodes)


def test_card_game_and_card_advice_are_merged() -> None:
    interface = _load("assets/interface.json")
    card_game = _load("assets/tasks/CardGame.json")

    assert "tasks/CardAdvice.json" not in interface["import"]
    assert not (ROOT / "assets/tasks/CardAdvice.json").exists()
    assert len(card_game["task"]) == 1
    assert card_game["task"][0]["entry"] == "CardGameHubEntry"

    mode_cases = {c["name"]: c for c in card_game["option"]["CardGameMode"]["cases"]}
    assert set(mode_cases) == {"AutoPlay", "ReadOnlyAdvice"}
    assert mode_cases["AutoPlay"]["pipeline_override"]["CardGameHubEntry"]["next"] == [
        "CardGameEntry"
    ]
    assert mode_cases["ReadOnlyAdvice"]["pipeline_override"]["CardGameHubEntry"]["next"] == [
        "CardAdviceEntry"
    ]


def test_training_report_includes_recovery_countdown() -> None:
    full_msg = training_report("240/240", 0)
    assert "当前精力已满" in full_msg

    partial_msg = training_report("120/240", 0)
    assert "预计约 12 小时 0 分钟后回满" in partial_msg


def test_daily_rewards_consolidated_and_orchestrator_stops_on_failure() -> None:
    from types import SimpleNamespace

    from agent.lifecycle.daily_rewards import DAILY_REWARD_STEPS, RunDailyRewards

    interface = _load("assets/interface.json")
    locale = _load("assets/locales/interface/zh_cn.json")
    daily = _load("assets/tasks/DailyRewards.json")

    for legacy in (
        "tasks/RealEstate.json",
        "tasks/CityRoaming.json",
        "tasks/DetectivePass.json",
        "tasks/MailRewards.json",
        "tasks/AchievementRewards.json",
        "tasks/ClaimRewards.json",
        "tasks/RewardInspection.json",
        "tasks/ReputationStatus.json",
        "tasks/GiftCharacter.json",
    ):
        assert legacy not in interface["import"]
        assert not (ROOT / "assets" / legacy).exists()

    assert len(daily["task"]) == 1
    assert daily["task"][0]["name"] == "DailyRewards"
    assert locale[daily["task"][0]["label"][1:]] == "日常奖励领取"

    # Verify RunDailyRewards skips disabled items and aborts immediately on first failure
    ran: list[str] = []

    class FakeContext:
        tasker = SimpleNamespace(stopping=False)

        def get_node_data(self, node_name: str):
            enabled = node_name in ("__DailyOptRealEstate", "__DailyOptMail", "__DailyOptPass")
            return {"attach": {"Enabled": enabled}}

        def run_task(self, entry: str):
            ran.append(entry)
            succeeded = entry != "DetectivePassEntry"
            return SimpleNamespace(status=SimpleNamespace(succeeded=succeeded))

    assert len(DAILY_REWARD_STEPS) == 7
    ok = RunDailyRewards().run(FakeContext(), SimpleNamespace())
    assert ok is False
    assert ran == ["RealEstateEntry", "DetectivePassEntry"]


def test_training_targets_have_accurate_scroll_axis_and_card_layout() -> None:
    for target in TARGETS:
        if target.category in ("行装整顿", "重案回顾"):
            assert target.scroll_axis == "horizontal", target.name
            assert target.tall_card is True, target.name
        else:
            assert target.scroll_axis == "vertical", target.name
            assert target.tall_card is False, target.name
