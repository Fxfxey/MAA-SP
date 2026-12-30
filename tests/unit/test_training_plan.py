import pytest

from agent.core.training_plan import (
    TARGETS,
    TrainingPlanError,
    estimate_cost,
    max_rounds,
    resolve_target,
)


def test_catalog_covers_upstream_training_targets_and_weekly_cost():
    assert len(TARGETS) == 26
    assert resolve_target("实战锻炼").cost == 30
    weekly = resolve_target("永恒与瞬息")
    assert weekly.cost == 60 and weekly.direct_stage_page


def test_budget_and_reserve_limit_rounds():
    target = resolve_target("燃烧实验")
    assert max_rounds(target=target, stamina=135, reserve=45, budget=180, round_limit=5) == 3
    assert max_rounds(target=target, stamina=60, reserve=0, budget=0, round_limit=5) == 1
    assert max_rounds(target=target, stamina=60, reserve=0, budget=60, round_limit=5) == 2
    assert max_rounds(target=target, stamina=30, reserve=30, budget=180, round_limit=5) == 0


def test_weekly_cost_and_estimate():
    target = resolve_target("永恒与瞬息")
    assert max_rounds(target=target, stamina=180, reserve=0, budget=120, round_limit=5) == 2
    assert estimate_cost(target, 2) == 120


@pytest.mark.parametrize("name", ["不存在", "", "  "])
def test_unknown_target_stops_before_input(name):
    with pytest.raises(TrainingPlanError):
        resolve_target(name)


def test_invalid_plan_stops_before_input():
    with pytest.raises(TrainingPlanError):
        max_rounds(target=resolve_target("实战锻炼"), stamina=30, reserve=-1)
    with pytest.raises(TrainingPlanError):
        estimate_cost(resolve_target("实战锻炼"), -1)
