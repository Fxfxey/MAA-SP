# SilverRoutine, MIT, Copyright (c) 2026 SVHP contributors. See THIRD_PARTY_LICENSES.md.
# Adapted 2026-12-31: split stamina.py combos into individually gated actions.
"""Input-independent decisions for a single training battle."""

import re
from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum, auto


class BattlePhase(Enum):
    UNKNOWN = auto()
    ACTIVE = auto()
    WON = auto()
    LOST = auto()
    CANCELLED = auto()


class BattleAction(Enum):
    SWITCH = auto()
    LOCK = auto()
    WAIT = auto()
    ULTIMATE = auto()
    SKILL = auto()
    ATTACK = auto()
    PARRY = auto()
    DODGE = auto()
    STOP = auto()


@dataclass(frozen=True, slots=True)
class BattleObservation:
    phase: BattlePhase
    parry: bool = False
    dodge: bool = False
    q_ready: bool = False
    e_ready: bool = False
    progress: tuple[int, int] | None = None


def parse_combat_progress(text: str) -> tuple[int, int] | None:
    match = re.fullmatch(r"击败所有敌人[:：]?([0-9]{1,2})[/／]([0-9]{1,2})", "".join(text.split()))
    if match:
        done, total = map(int, match.groups())
        if 0 <= done <= total and total > 0:
            return done, total
    return None


def combo(mode: str) -> Iterator[tuple[BattleAction, int]]:
    """Advance the upstream loop by one input per confirmed observation."""
    rotation = mode == "Rotation"
    slot_idx = 0
    combo_rounds = 0
    while True:
        slot = slot_idx % 4 + 1 if rotation else int(mode[-1])
        if rotation or combo_rounds == 0:
            yield BattleAction.SWITCH, slot
        slot_idx += 1
        combo_rounds += 1
        yield BattleAction.SKILL, slot
        # Omit the alternating blind dodge/parry between the two attack groups.
        for _ in range(7 if rotation else 8):
            yield BattleAction.ATTACK, slot
        if rotation or combo_rounds % 3 == 0:
            yield BattleAction.ULTIMATE, slot


class TrainingCombat:
    """Consume one fresh observation at a time and propose at most one input."""

    def __init__(self, mode: str = "Current", lock: bool = False) -> None:
        if mode not in ("Current", "Rotation", "Main1", "Main2", "Main3", "Main4"):
            raise ValueError("未知出战策略")
        self._combo = None if mode == "Current" else combo(mode)
        self.slot = 0
        self._lock = lock
        self._previous: BattleObservation | None = None
        self._handled_prompt: BattleAction | None = None
        self._engaged = False
        self._used_skills: set[BattleAction] = set()
        self.outcome: BattlePhase | None = None

    def interrupt(self) -> None:
        """Require fresh consecutive observations after a transition or input."""
        self._previous = None

    def rearm_skill(self, action: BattleAction) -> None:
        """Allow a previously consumed skill to fire again after its recast cooldown."""
        self._used_skills.discard(action)

    def observe(self, observation: BattleObservation) -> BattleAction:
        if self.outcome is not None:
            return BattleAction.STOP

        previous = self._previous
        self._previous = observation
        if observation.phase is BattlePhase.UNKNOWN and not self._engaged:
            return BattleAction.WAIT
        if observation.phase is not BattlePhase.ACTIVE:
            self.outcome = observation.phase
            return BattleAction.STOP

        if (
            previous is None
            or previous.phase != observation.phase
            or previous.parry != observation.parry
            or previous.dodge != observation.dodge
            or (
                self._combo is None
                and (previous.q_ready, previous.e_ready)
                != (observation.q_ready, observation.e_ready)
            )
            or (observation.parry and observation.dodge)
        ):
            return BattleAction.WAIT

        self._engaged = True
        if observation.parry or observation.dodge:
            action = BattleAction.PARRY if observation.parry else BattleAction.DODGE
            if action is self._handled_prompt:
                return BattleAction.WAIT
            self._handled_prompt = action
            return action

        self._handled_prompt = None
        if self._lock and (self._combo is None or self.slot):
            self._lock = False
            return BattleAction.LOCK
        if self._combo is not None:
            action, self.slot = next(self._combo)
            return action
        if observation.q_ready and BattleAction.ULTIMATE not in self._used_skills:
            self._used_skills.add(BattleAction.ULTIMATE)
            return BattleAction.ULTIMATE
        if observation.e_ready and BattleAction.SKILL not in self._used_skills:
            self._used_skills.add(BattleAction.SKILL)
            return BattleAction.SKILL

        return BattleAction.ATTACK
