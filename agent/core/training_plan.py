"""Pure training target catalog and stamina budget planning.

Behavior is adapted from the fixed SilverRoutine and ok-sp training plans.
No upstream source code or assets are imported at runtime.
"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TrainingTarget:
    name: str
    category: str
    cost: int = 30
    direct_stage_page: bool = False
    scroll_axis: str = "vertical"  # "vertical" (wide cards) | "horizontal" (tall cards)
    tall_card: bool = False


TARGETS: tuple[TrainingTarget, ...] = (
    TrainingTarget("实战锻炼", "日常筹备"),
    TrainingTarget("动机分析", "日常筹备"),
    TrainingTarget("资金筹集", "日常筹备"),
    TrainingTarget("燃烧实验", "潜质探索"),
    TrainingTarget("凝结实验", "潜质探索"),
    TrainingTarget("电激实验", "潜质探索"),
    TrainingTarget("重力实验", "潜质探索"),
    TrainingTarget("辐射实验", "潜质探索"),
    TrainingTarget("纯化实验", "潜质探索"),
    TrainingTarget("腐化实验", "潜质探索"),
    TrainingTarget("狼王的狩猎", "行装整顿", scroll_axis="horizontal", tall_card=True),
    TrainingTarget("督察的管制", "行装整顿", scroll_axis="horizontal", tall_card=True),
    TrainingTarget("乱党的骚动", "行装整顿", scroll_axis="horizontal", tall_card=True),
    TrainingTarget("滚石的炮火", "行装整顿", scroll_axis="horizontal", tall_card=True),
    TrainingTarget("异国的挑战", "行装整顿", scroll_axis="horizontal", tall_card=True),
    TrainingTarget("骑士的决斗", "行装整顿", scroll_axis="horizontal", tall_card=True),
    TrainingTarget("飞驰的灯影", "行装整顿", scroll_axis="horizontal", tall_card=True),
    TrainingTarget("逃犯的计谋", "行装整顿", scroll_axis="horizontal", tall_card=True),
    TrainingTarget("英雄的道路", "手法积累"),
    TrainingTarget("护卫的刚韧", "手法积累"),
    TrainingTarget("凶手的执意", "手法积累"),
    TrainingTarget("亡者的谕示", "手法积累"),
    TrainingTarget("救星的援手", "手法积累"),
    TrainingTarget("证人的裁决", "手法积累"),
    TrainingTarget("永恒与瞬息", "重案回顾", 60, True, scroll_axis="horizontal", tall_card=True),
    TrainingTarget("告别与焚毁", "重案回顾", 60, True, scroll_axis="horizontal", tall_card=True),
)

TARGET_BY_NAME = {target.name: target for target in TARGETS}


class TrainingPlanError(ValueError):
    """Invalid or unsafe training plan configuration."""


def resolve_target(name: str) -> TrainingTarget:
    try:
        return TARGET_BY_NAME[name]
    except KeyError as exc:
        raise TrainingPlanError(f"未知历练副本: {name}") from exc


def max_rounds(
    *,
    target: TrainingTarget,
    stamina: int,
    reserve: int = 0,
    budget: int = 0,
    round_limit: int = 1,
) -> int:
    """Return the safe number of rounds before stamina or budget is exhausted.

    A zero budget means one round only. Multi-round execution must provide an
    explicit positive budget, matching the upstream training policy.
    """
    if stamina < 0 or reserve < 0 or budget < 0 or round_limit < 1:
        raise TrainingPlanError("精力、预留、预算和场数必须为非负值，场数至少为 1")
    if reserve >= stamina:
        return 0
    available = stamina - reserve
    if budget == 0:
        return min(1, round_limit, available // target.cost)
    return min(round_limit, available // target.cost, budget // target.cost)


def estimate_cost(target: TrainingTarget, rounds: int) -> int:
    if rounds < 0:
        raise TrainingPlanError("预计场数不能为负数")
    return target.cost * rounds
