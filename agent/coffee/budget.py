"""Pure, per-run spending decisions for the coffee shop."""

from __future__ import annotations

import re
from dataclasses import dataclass
from unicodedata import normalize

# Observed on both the fast level and its settlement (cap_016, cap_042, cap_044).
FAST_COST = 20


def integer_option(value: object, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, str) and re.fullmatch(r"[0-9]+", value.strip()):
        value = int(value)
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} 必须是大于等于 {minimum} 的整数")
    return value


def parse_balance(balance: str, cost: str) -> int | None:
    """Require the full counter and price; never infer a balance from a lone number."""
    text = normalize("NFKC", balance).strip()
    match = re.fullmatch(r"(0|[1-9][0-9]{0,2})\s*/\s*300", text)
    if not match or normalize("NFKC", cost).strip() != str(FAST_COST):
        return None
    points = int(match[1])
    return points if points <= 300 else None


@dataclass(frozen=True, slots=True)
class CoffeeBudget:
    max_claims: int | None
    reserve: int = 0

    def __post_init__(self) -> None:
        if self.max_claims is not None and (
            type(self.max_claims) is not int or self.max_claims < 1
        ):
            raise ValueError("MaxClaims 必须为正整数或 None")
        if type(self.reserve) is not int or not 0 <= self.reserve <= 300:
            raise ValueError("Reserve 必须为 0 到 300 的整数")

    def limit_reached(self, claimed: int) -> bool:
        return self.max_claims is not None and claimed >= self.max_claims

    def affordable(self, points: int) -> bool:
        return points - FAST_COST >= self.reserve

    def stop_after_claim(self, claimed: int, before: int | None) -> str | None:
        if self.limit_reached(claimed):
            return f"已达到领奖上限 ({claimed}/{self.max_claims})，停止运行"
        if before is not None and not self.affordable(before - FAST_COST):
            return f"预计剩余 {before - FAST_COST} 点，预留 {self.reserve} 点，不再开局"
        return None
