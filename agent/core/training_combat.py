"""Input-independent decisions for a single, already-started training battle."""

from dataclasses import dataclass
from enum import Enum, auto


class BattlePhase(Enum):
    UNKNOWN = auto()
    ACTIVE = auto()
    WON = auto()
    LOST = auto()
    CANCELLED = auto()


class BattleAction(Enum):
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


class TrainingCombat:
    """Consume one fresh observation at a time and propose at most one input."""

    def __init__(self) -> None:
        self._previous: BattleObservation | None = None
        self._handled_prompt: BattleAction | None = None
        self._engaged = False
        self._used_skills: set[BattleAction] = set()
        self.outcome: BattlePhase | None = None

    def interrupt(self) -> None:
        """Require fresh consecutive observations after a transition or input."""
        self._previous = None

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

        if previous != observation or (observation.parry and observation.dodge):
            return BattleAction.WAIT

        self._engaged = True
        if observation.parry or observation.dodge:
            action = BattleAction.PARRY if observation.parry else BattleAction.DODGE
            if action is self._handled_prompt:
                return BattleAction.WAIT
            self._handled_prompt = action
            return action

        self._handled_prompt = None
        if observation.q_ready and BattleAction.ULTIMATE not in self._used_skills:
            self._used_skills.add(BattleAction.ULTIMATE)
            return BattleAction.ULTIMATE
        if observation.e_ready and BattleAction.SKILL not in self._used_skills:
            self._used_skills.add(BattleAction.SKILL)
            return BattleAction.SKILL

        return BattleAction.ATTACK
