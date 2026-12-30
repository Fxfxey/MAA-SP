# Derived from Gloaming02/silverpalace-auto (MIT License, Copyright (c) 2026 Gloaming02)
"""Coffee run state and summary, with no controller references."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

CoffeeMode = Literal["fast", "daily", "peak"]


class _RefillDetected(Exception):
    """Interrupt a pending click when a confirmation frame shows the refill dialog."""


@dataclass(frozen=True, slots=True)
class CoffeeRunSummary:
    """Outcome summary returned when `CoffeeShopRunner.run()` stops."""

    mode: CoffeeMode
    claims: int
    rounds: int
    stop_reason: str
    debug_frame: Path | None = None
    success: bool = True


StepOutcome = bool | CoffeeRunSummary


@dataclass(slots=True)
class _State:
    stage: Literal["menu", "play", "after", "claim"] = "menu"
    target: int | None = None
    cups: int = 0
    quitting: bool = False
    quit_action: Literal["esc", "exit", "confirm"] | None = None
    resume_action: Literal["cancel_end", "continue"] | None = None
    adopted_round: bool = False
    peak_tab_sent: bool = False
    submitted_step: int | None = None
    reset_sent: bool = False
    retry_sent: bool = False
    rounds: int = 0
    claims: int = 0
    before_claim: int | None = None
    fails: int = 0
    retries: int = 0
    resets: int = 0
    pending_tile: int | None = None
    ops: int = 0
    started_at: float | None = None
    claim_at: float | None = None
    last_progress: float = 0.0
    claimed: set[int] = field(default_factory=set)
    planned: dict[int, list[int]] = field(default_factory=dict)

    def reset_play(self) -> None:
        self.cups, self.quitting, self.quit_action, self.submitted_step = 0, False, None, None
        self.reset_sent, self.retry_sent = False, False
        self.pending_tile = None
