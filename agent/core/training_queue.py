"""Pure multi-target training queue and weekly stamina consumption planner.

Independent implementation for MAA-SP based on documented game rules
(30/60 stamina cost, weekly 3-claim cap, list scroll constraint).
No upstream source code, assets, or runtime dependencies are imported.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from agent.core.training_plan import TARGETS, TrainingPlanError, TrainingTarget, resolve_target

MAX_QUEUE_ITEMS = 8
MAX_ITEM_ROUNDS = 8
WEEKLY_COST = 60
WEEKLY_MAX_CLAIMS = 3
DAILY_SINGLE_COST = 30
DAILY_DOUBLE_COST = 60
SCROLLED_TARGET_NAME = "腐化实验"

ClaimRate = Literal["single", "double", "auto"]
VALID_RATES: tuple[ClaimRate, ...] = ("single", "double", "auto")


@dataclass(frozen=True, slots=True)
class QueueItem:
    """Single requested training stage and desired run count."""

    target: TrainingTarget
    rounds: int

    @property
    def label(self) -> str:
        return f"{self.target.category} · {self.target.name} · {self.rounds} 场"


@dataclass(frozen=True, slots=True)
class QueueAllocation:
    """Planned allocation for one queue item under current stamina and budget."""

    item: QueueItem
    planned_rounds: int
    single_rounds: int
    double_rounds: int
    stamina_cost: int


@dataclass(frozen=True, slots=True)
class QueuePlan:
    """Complete offline estimate for a multi-target training queue."""

    stamina: int
    reserve: int
    budget: int
    rate: ClaimRate
    allocations: tuple[QueueAllocation, ...]
    total_rounds: int
    total_cost: int
    remaining_stamina: int

    def format_report(self) -> str:
        rate_label = {"single": "单倍(30)", "double": "双倍(60)", "auto": "自动(优先双倍)"}[
            self.rate
        ]
        header = (
            f"历练队列试算：当前精力 {self.stamina}，预留 {self.reserve}，"
            f"预算 {self.budget}，倍率 {rate_label}。"
        )
        lines = [header]
        for idx, alloc in enumerate(self.allocations, 1):
            detail = (
                f"{idx}. {alloc.item.target.category}·{alloc.item.target.name}："
                f"计划 {alloc.planned_rounds}/{alloc.item.rounds} 场，预计耗精 {alloc.stamina_cost}"
            )
            if self.rate == "auto" and alloc.planned_rounds > 0:
                detail += f"（双倍 {alloc.double_rounds} + 单倍 {alloc.single_rounds}）"
            lines.append(detail)
        lines.append(
            f"合计预计 {self.total_rounds} 场，消耗 {self.total_cost} 精力，"
            f"预计剩余 {self.remaining_stamina} 精力。"
        )
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class WeeklyAllocation:
    """Planned claim allocation for one weekly review boss."""

    target: TrainingTarget
    requested_claims: int
    planned_claims: int
    stamina_cost: int


@dataclass(frozen=True, slots=True)
class WeeklyPlan:
    """Offline stamina and cap estimate for weekly review bosses."""

    stamina: int
    reserve: int
    remaining_weekly: int
    allocations: tuple[WeeklyAllocation, ...]
    total_claims: int
    total_cost: int
    remaining_stamina: int

    def format_report(self) -> str:
        lines = [
            f"重案回顾试算：当前精力 {self.stamina}，预留 {self.reserve}，"
            f"本周剩余次数 {self.remaining_weekly}/{WEEKLY_MAX_CLAIMS}。"
        ]
        for alloc in self.allocations:
            lines.append(
                f"- {alloc.target.name}：计划 {alloc.planned_claims}/{alloc.requested_claims} 次，"
                f"预计耗精 {alloc.stamina_cost}"
            )
        lines.append(
            f"合计预计 {self.total_claims} 次，消耗 {self.total_cost} 精力，"
            f"预计剩余 {self.remaining_stamina} 精力。"
        )
        return "\n".join(lines)


def list_normal_targets() -> tuple[TrainingTarget, ...]:
    """Return all ordinary (non-weekly) training targets eligible for the queue."""
    return tuple(target for target in TARGETS if target.category != "重案回顾")


def list_weekly_targets() -> tuple[TrainingTarget, ...]:
    """Return all weekly review targets."""
    return tuple(target for target in TARGETS if target.category == "重案回顾")


def parse_queue_items(raw_items: Sequence[tuple[str, int]]) -> tuple[QueueItem, ...]:
    """Validate and normalize (target_name, rounds) pairs for ordinary training."""
    if not raw_items:
        raise TrainingPlanError("历练队列不能为空")
    if len(raw_items) > MAX_QUEUE_ITEMS:
        raise TrainingPlanError(
            f"历练队列最多支持 {MAX_QUEUE_ITEMS} 项，当前为 {len(raw_items)} 项"
        )

    items: list[QueueItem] = []
    for idx, entry in enumerate(raw_items, 1):
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise TrainingPlanError(f"历练队列第 {idx} 项格式无效")
        name, rounds = entry
        if not isinstance(name, str) or not name.strip():
            raise TrainingPlanError(f"历练队列第 {idx} 项副本名称不能为空")
        if type(rounds) is not int or not 1 <= rounds <= MAX_ITEM_ROUNDS:
            raise TrainingPlanError(
                f"历练队列第 {idx} 项场数须为 1~{MAX_ITEM_ROUNDS} 的整数，当前为 {rounds!r}"
            )
        target = resolve_target(name.strip())
        if target.category == "重案回顾":
            raise TrainingPlanError(f"重案回顾副本「{target.name}」不支持加入普通历练队列")
        items.append(QueueItem(target=target, rounds=rounds))

    scrolled_segments = sum(
        1
        for i, item in enumerate(items)
        if item.target.name == SCROLLED_TARGET_NAME
        and (i == 0 or items[i - 1].target.name != SCROLLED_TARGET_NAME)
    )
    if scrolled_segments > 1:
        raise TrainingPlanError(
            f"「{SCROLLED_TARGET_NAME}」需下翻列表，单次队列中仅允许连续出现一次"
        )

    return tuple(items)


def _allocate_item_rounds(
    requested_rounds: int,
    spendable: int,
    rate: ClaimRate,
) -> tuple[int, int, int, int]:
    """Return (planned_rounds, single_rounds, double_rounds, cost) for one item."""
    if spendable <= 0 or requested_rounds <= 0:
        return 0, 0, 0, 0

    if rate == "single":
        planned = min(requested_rounds, spendable // DAILY_SINGLE_COST)
        return planned, planned, 0, planned * DAILY_SINGLE_COST

    if rate == "double":
        planned = min(requested_rounds, spendable // DAILY_DOUBLE_COST)
        return planned, 0, planned, planned * DAILY_DOUBLE_COST

    # auto: prefer double when >= 60 stamina remains, then single if >= 30 remains.
    double_rounds = min(requested_rounds, spendable // DAILY_DOUBLE_COST)
    rem_rounds = requested_rounds - double_rounds
    rem_stamina = spendable - double_rounds * DAILY_DOUBLE_COST
    single_rounds = min(rem_rounds, rem_stamina // DAILY_SINGLE_COST)
    planned = double_rounds + single_rounds
    cost = double_rounds * DAILY_DOUBLE_COST + single_rounds * DAILY_SINGLE_COST
    return planned, single_rounds, double_rounds, cost


def plan_training_queue(
    raw_items: Sequence[tuple[str, int]],
    *,
    stamina: int,
    reserve: int = 0,
    budget: int = 240,
    rate: ClaimRate = "single",
) -> QueuePlan:
    """Allocate shared stamina and budget across ordered ordinary training items."""
    if type(stamina) is not int or stamina < 0:
        raise TrainingPlanError("当前精力必须为非负整数")
    if type(reserve) is not int or reserve < 0:
        raise TrainingPlanError("预留精力必须为非负整数")
    if type(budget) is not int or budget < 0:
        raise TrainingPlanError("本轮预算必须为非负整数")
    if rate not in VALID_RATES:
        raise TrainingPlanError(f"不支持的领取倍率: {rate!r}")

    items = parse_queue_items(raw_items)
    available_stamina = max(0, stamina - reserve)
    effective_budget = (
        min(available_stamina, DAILY_DOUBLE_COST if rate == "double" else DAILY_SINGLE_COST)
        if budget == 0
        else min(available_stamina, budget)
    )

    remaining_spendable = effective_budget
    allocations: list[QueueAllocation] = []
    total_rounds = 0
    total_cost = 0

    for item in items:
        planned, singles, doubles, cost = _allocate_item_rounds(
            item.rounds,
            remaining_spendable,
            rate,
        )
        allocations.append(
            QueueAllocation(
                item=item,
                planned_rounds=planned,
                single_rounds=singles,
                double_rounds=doubles,
                stamina_cost=cost,
            )
        )
        remaining_spendable -= cost
        total_rounds += planned
        total_cost += cost

    return QueuePlan(
        stamina=stamina,
        reserve=reserve,
        budget=budget,
        rate=rate,
        allocations=tuple(allocations),
        total_rounds=total_rounds,
        total_cost=total_cost,
        remaining_stamina=stamina - total_cost,
    )


def plan_weekly_stamina(
    requests: Sequence[tuple[str, int]],
    *,
    stamina: int,
    reserve: int = 0,
    remaining_weekly: int = WEEKLY_MAX_CLAIMS,
) -> WeeklyPlan:
    """Validate and estimate stamina usage for weekly review boss claims."""
    if type(stamina) is not int or stamina < 0:
        raise TrainingPlanError("当前精力必须为非负整数")
    if type(reserve) is not int or reserve < 0:
        raise TrainingPlanError("预留精力必须为非负整数")
    if type(remaining_weekly) is not int or not 0 <= remaining_weekly <= WEEKLY_MAX_CLAIMS:
        raise TrainingPlanError(f"本周剩余次数须为 0~{WEEKLY_MAX_CLAIMS} 的整数")
    if not requests:
        raise TrainingPlanError("重案回顾清单不能为空")

    seen: set[str] = set()
    parsed: list[tuple[TrainingTarget, int]] = []
    requested_total = 0
    for idx, entry in enumerate(requests, 1):
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise TrainingPlanError(f"重案回顾第 {idx} 项格式无效")
        name, count = entry
        if not isinstance(name, str) or not name.strip():
            raise TrainingPlanError(f"重案回顾第 {idx} 项名称不能为空")
        if type(count) is not int or not 1 <= count <= WEEKLY_MAX_CLAIMS:
            raise TrainingPlanError(f"重案回顾第 {idx} 项次数须为 1~{WEEKLY_MAX_CLAIMS} 的整数")
        target = resolve_target(name.strip())
        if target.category != "重案回顾":
            raise TrainingPlanError(f"「{target.name}」不属于重案回顾周本")
        if target.name in seen:
            raise TrainingPlanError(f"重案回顾清单中重复出现「{target.name}」")
        seen.add(target.name)
        parsed.append((target, count))
        requested_total += count

    if requested_total > WEEKLY_MAX_CLAIMS:
        raise TrainingPlanError(
            f"重案回顾计划总次数({requested_total})不能超过每周上限 {WEEKLY_MAX_CLAIMS} 次"
        )

    available_stamina = max(0, stamina - reserve)
    claims_left = remaining_weekly
    stamina_left = available_stamina
    allocations: list[WeeklyAllocation] = []
    total_claims = 0
    total_cost = 0

    for target, count in parsed:
        planned = min(count, claims_left, stamina_left // WEEKLY_COST)
        cost = planned * WEEKLY_COST
        allocations.append(
            WeeklyAllocation(
                target=target,
                requested_claims=count,
                planned_claims=planned,
                stamina_cost=cost,
            )
        )
        claims_left -= planned
        stamina_left -= cost
        total_claims += planned
        total_cost += cost

    return WeeklyPlan(
        stamina=stamina,
        reserve=reserve,
        remaining_weekly=remaining_weekly,
        allocations=tuple(allocations),
        total_claims=total_claims,
        total_cost=total_cost,
        remaining_stamina=stamina - total_cost,
    )
