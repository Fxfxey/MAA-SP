"""Unit tests for multi-target training queue and weekly stamina planning."""

from __future__ import annotations

import pytest

from agent.core.training_plan import TrainingPlanError
from agent.core.training_queue import (
    list_normal_targets,
    list_weekly_targets,
    parse_queue_items,
    plan_training_queue,
    plan_weekly_stamina,
)


def test_target_listing_separates_normal_and_weekly() -> None:
    normal = list_normal_targets()
    weekly = list_weekly_targets()
    assert len(normal) == 24
    assert len(weekly) == 2
    assert all(t.category != "重案回顾" for t in normal)
    assert all(t.category == "重案回顾" for t in weekly)


def test_parse_queue_items_validates_constraints() -> None:
    items = parse_queue_items([("实战锻炼", 2), ("腐化实验", 1), ("腐化实验", 2), ("燃烧实验", 1)])
    assert len(items) == 4
    assert items[0].label == "日常筹备 · 实战锻炼 · 2 场"

    with pytest.raises(TrainingPlanError, match="不能为空"):
        parse_queue_items([])

    with pytest.raises(TrainingPlanError, match="最多支持 8 项"):
        parse_queue_items([("实战锻炼", 1)] * 9)

    with pytest.raises(TrainingPlanError, match="重案回顾"):
        parse_queue_items([("永恒与瞬息", 1)])

    with pytest.raises(TrainingPlanError, match="连续出现一次"):
        parse_queue_items([("腐化实验", 1), ("实战锻炼", 1), ("腐化实验", 1)])

    with pytest.raises(TrainingPlanError, match="1~8"):
        parse_queue_items([("实战锻炼", 0)])

    with pytest.raises(TrainingPlanError, match="1~8"):
        parse_queue_items([("实战锻炼", True)])  # type: ignore[list-item]


def test_plan_training_queue_single_double_and_auto_rates() -> None:
    plan_single = plan_training_queue(
        [("实战锻炼", 3), ("燃烧实验", 3)],
        stamina=180,
        reserve=30,
        budget=150,
        rate="single",
    )
    assert [a.planned_rounds for a in plan_single.allocations] == [3, 2]
    assert plan_single.total_rounds == 5
    assert plan_single.total_cost == 150
    assert plan_single.remaining_stamina == 30
    assert "合计预计 5 场" in plan_single.format_report()

    plan_double = plan_training_queue(
        [("实战锻炼", 2), ("燃烧实验", 2)],
        stamina=210,
        reserve=30,
        budget=180,
        rate="double",
    )
    assert [a.planned_rounds for a in plan_double.allocations] == [2, 1]
    assert plan_double.total_cost == 180
    assert plan_double.remaining_stamina == 30

    plan_auto = plan_training_queue(
        [("实战锻炼", 2), ("燃烧实验", 2)],
        stamina=180,
        reserve=30,
        budget=150,
        rate="auto",
    )
    # 150 spendable: item 1 takes 2 double (120), leaving 30 -> item 2 takes 1 single (30)
    assert plan_auto.allocations[0].double_rounds == 2
    assert plan_auto.allocations[0].single_rounds == 0
    assert plan_auto.allocations[1].double_rounds == 0
    assert plan_auto.allocations[1].single_rounds == 1
    assert plan_auto.total_cost == 150
    assert "双倍 2 + 单倍 0" in plan_auto.format_report()


def test_plan_training_queue_zero_budget_caps_at_single_run_cost() -> None:
    plan = plan_training_queue(
        [("实战锻炼", 5)],
        stamina=200,
        reserve=0,
        budget=0,
        rate="single",
    )
    assert plan.total_rounds == 1
    assert plan.total_cost == 30


def test_plan_weekly_stamina_respects_weekly_cap_and_reserve() -> None:
    plan = plan_weekly_stamina(
        [("永恒与瞬息", 2), ("告别与焚毁", 1)],
        stamina=180,
        reserve=60,
        remaining_weekly=3,
    )
    # Available = 120 -> 2 claims total (2 for first, 0 for second)
    assert [a.planned_claims for a in plan.allocations] == [2, 0]
    assert plan.total_claims == 2
    assert plan.total_cost == 120
    assert plan.remaining_stamina == 60
    assert "重案回顾试算" in plan.format_report()

    with pytest.raises(TrainingPlanError, match="每周上限"):
        plan_weekly_stamina([("永恒与瞬息", 2), ("告别与焚毁", 2)], stamina=240)

    with pytest.raises(TrainingPlanError, match="不属于重案回顾"):
        plan_weekly_stamina([("实战锻炼", 1)], stamina=240)

    with pytest.raises(TrainingPlanError, match="重复出现"):
        plan_weekly_stamina([("永恒与瞬息", 1), ("永恒与瞬息", 1)], stamina=240)
