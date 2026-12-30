"""Validated readings for the training and reputation screens."""

import re

from agent.core.training_plan import resolve_target


def _counter(text: str) -> tuple[int, int]:
    match = re.fullmatch(r"(0|[1-9][0-9]{0,5})\s*[/／]\s*([1-9][0-9]{0,5})", text.strip())
    if not match:
        raise ValueError("计数器格式异常")
    current, limit = map(int, match.groups())
    if current > limit:
        raise ValueError("读数超过上限")
    return current, limit


def training_report(text: str, reserve: int) -> str:
    points, limit = _counter(text)
    if limit != 240 or type(reserve) is not int or reserve not in (0, 30, 60, 120):
        raise ValueError("历练精力上限或预留值异常")
    usable = max(0, points - reserve)
    single_cost = resolve_target("实战锻炼").cost
    weekly_cost = resolve_target("永恒与瞬息").cost
    return (
        f"历练精力 {points}/{limit}，预留目标 {reserve} 点。"
        f"按每次 {single_cost} 点可刷 {usable // single_cost} 次，"
        f"或每次 {weekly_cost} 点可刷 {usable // weekly_cost} 次。"
    )


def reputation_report(level: str, progress: str, status: str) -> str:
    current, limit = _counter(progress)
    if not re.fullmatch("[1-9][0-9]{0,2}", level) or status not in {"已领取", "未达到该等级"}:
        raise ValueError("声望等级或奖励状态尚未确认")
    return (
        f"当前声望等级 {level}，进度 {current}/{limit}，距升级还差 {limit - current} 点。"
        f"选中档位奖励状态为「{status}」。"
    )
