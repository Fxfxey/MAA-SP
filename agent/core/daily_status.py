# Weekly counter adapted 2027-01-01 from SilverRoutine stamina.py.
# Copyright (c) 2026 SVHP contributors, MIT. See THIRD_PARTY_LICENSES.md.
# Pass XP checks adapted 2027-01-01 from ok-sp pass_xp.py, AGPL-3.0. See THIRD_PARTY_LICENSES.md.
"""Validated readings for the training and reputation screens."""

import re
from datetime import datetime

from agent.core.daily_ledger import estimate_stamina_recovery
from agent.core.training_plan import estimate_cost, max_rounds, resolve_target


def _counter(text: str) -> tuple[int, int]:
    match = re.fullmatch(r"(0|[1-9][0-9]{0,5})\s*[/／]\s*([1-9][0-9]{0,5})", text.strip())
    if not match:
        raise ValueError("计数器格式异常")
    current, limit = map(int, match.groups())
    if current > limit:
        raise ValueError("读数超过上限")
    return current, limit


def parse_training_points(text: str) -> int:
    """Parse current stamina points from an N/240 counter string."""
    points, limit = _counter(text)
    if limit != 240:
        raise ValueError("历练精力上限异常")
    return points


def _training_points(text: str, reserve: int) -> tuple[int, int]:
    points, limit = _counter(text)
    if limit != 240 or type(reserve) is not int or reserve not in (0, 30, 60, 120):
        raise ValueError("历练精力上限或预留值异常")
    return points, limit


def training_report(
    text: str,
    reserve: int,
    budget: int = 240,
    rounds: int = 8,
    *,
    now: datetime | None = None,
) -> str:
    points, limit = _training_points(text, reserve)
    if type(budget) is not int or budget not in range(30, 241, 30):
        raise ValueError("精力规划预算异常")
    if type(rounds) is not int or not 1 <= rounds <= 8:
        raise ValueError("精力规划场数异常")
    estimates = []
    for name in ("实战锻炼", "永恒与瞬息"):
        target = resolve_target(name)
        count = max_rounds(
            target=target, stamina=points, reserve=reserve, budget=budget, round_limit=rounds
        )
        cost = estimate_cost(target, count)
        estimates.append(
            f"每次 {target.cost} 点可刷 {count} 次，消耗 {cost} 点，剩余 {points - cost} 点"
        )
    ref_now = now if now is not None else datetime.now()
    recovery = estimate_stamina_recovery(points, ref_now, now=ref_now, cap=limit)
    if recovery.is_full:
        recovery_note = "当前精力已满。"
    else:
        total_minutes = (recovery.seconds_to_full + 59) // 60
        hours, minutes = divmod(total_minutes, 60)
        recovery_note = f"预计约 {hours} 小时 {minutes} 分钟后回满。"
    return (
        f"历练精力 {points}/{limit}，预留目标 {reserve} 点，预算 {budget} 点，最多 {rounds} 场。"
        + "。".join(estimates)
        + "。"
        + recovery_note
    )


def reputation_report(level: str, progress: str, status: str) -> str:
    current, limit = _counter(progress)
    if not re.fullmatch("[1-9][0-9]{0,2}", level) or status not in {"已领取", "未达到该等级"}:
        raise ValueError("声望等级或奖励状态尚未确认")
    return (
        f"当前声望等级 {level}，进度 {current}/{limit}，距升级还差 {limit - current} 点。"
        f"选中档位奖励状态为「{status}」。"
    )


def weekly_report(
    title: str, tier: str, counter: str, energy: str, price: str, reserve: int
) -> str:
    target = resolve_target(title)
    if target.category != "重案回顾" or not re.fullmatch(
        re.escape(title) + "[·•.・]?[一二三四五六]阶", tier
    ):
        raise ValueError("重案回顾副本或阶级不一致")
    if price != str(target.cost):
        raise ValueError("周本标价与配置不符")
    match = re.fullmatch("本周可收取奖励次数[:：]([0-3][/／]3)", "".join(counter.split()))
    if not match:
        raise ValueError("未确认本周剩余次数")
    remaining, cap = _counter(match[1])
    points, limit = _training_points(energy, reserve)
    available = max(0, points - reserve)
    rounds = min(remaining, available // target.cost)
    return (
        f"{title}·{tier[-2:]}，本周剩余 {remaining}/{cap} 次。"
        f"精力 {points}/{limit}，预留 {reserve} 点，按每次 {price} 点预计可领 {rounds} 次。"
    )


def pass_report(page: str, level: str, xp: str, weekly: str, first_reward: str = "") -> str:
    if page not in ("行录", "纪事") or not re.fullmatch("[1-9][0-9]{0,2}", level):
        raise ValueError("未确认行令等级或页面")
    if page == "行录" and first_reward != level:
        raise ValueError("行录首档与当前等级不一致")
    match = re.fullmatch("本周经验上限[:：]([0-9]{1,5}[/／]12000)", "".join(weekly.split()))
    if not match:
        raise ValueError("未确认本周经验上限")
    earned, limit = _counter(match[1])
    current, required = _counter(xp)
    if required != 1000 or current >= required:
        raise ValueError("当前行令经验异常")
    return (
        f"侦探行令 · {page}，等级 {level}，经验 {current}/{required}，"
        f"距升级还差 {required - current} 点。"
        f"本周经验 {earned}/{limit}，剩余额度 {limit - earned} 点。"
    )
