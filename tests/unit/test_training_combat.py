import pytest

from agent.core.training_combat import BattleAction, BattleObservation, BattlePhase, TrainingCombat

ACTIVE = BattleObservation(BattlePhase.ACTIVE)
UNKNOWN = BattleObservation(BattlePhase.UNKNOWN)
PARRY = BattleObservation(BattlePhase.ACTIVE, parry=True)
DODGE = BattleObservation(BattlePhase.ACTIVE, dodge=True)
BOTH = BattleObservation(BattlePhase.ACTIVE, parry=True, dodge=True)


def test_waits_for_consecutive_combat_frames():
    combat = TrainingCombat()
    assert [combat.observe(frame) for frame in [UNKNOWN, ACTIVE, UNKNOWN, ACTIVE, ACTIVE]] == [
        BattleAction.WAIT,
        BattleAction.WAIT,
        BattleAction.WAIT,
        BattleAction.WAIT,
        BattleAction.ATTACK,
    ]


def test_conflicting_prompts_suppress_input_and_confirmed_prompts_fire_once():
    combat = TrainingCombat()
    frames = [
        BOTH,
        BOTH,
        PARRY,
        DODGE,
        DODGE,
        DODGE,
        ACTIVE,
        DODGE,
        DODGE,
        ACTIVE,
        ACTIVE,
        DODGE,
        DODGE,
    ]
    assert [combat.observe(frame) for frame in frames] == [
        BattleAction.WAIT,
        BattleAction.WAIT,
        BattleAction.WAIT,
        BattleAction.WAIT,
        BattleAction.DODGE,
        BattleAction.WAIT,
        BattleAction.WAIT,
        BattleAction.WAIT,
        BattleAction.WAIT,
        BattleAction.WAIT,
        BattleAction.ATTACK,
        BattleAction.WAIT,
        BattleAction.DODGE,
    ]


def test_parry_takes_precedence_over_normal_attack():
    combat = TrainingCombat()
    assert combat.observe(ACTIVE) is BattleAction.WAIT
    assert combat.observe(ACTIVE) is BattleAction.ATTACK
    assert combat.observe(PARRY) is BattleAction.WAIT
    assert combat.observe(PARRY) is BattleAction.PARRY
    assert combat.observe(PARRY) is BattleAction.WAIT


def test_opening_skills_are_attempted_once():
    combat = TrainingCombat()
    ready = BattleObservation(BattlePhase.ACTIVE, q_ready=True, e_ready=True)
    assert combat.observe(ready) is BattleAction.WAIT
    assert combat.observe(ready) is BattleAction.ULTIMATE
    assert combat.observe(ready) is BattleAction.SKILL
    assert combat.observe(ready) is BattleAction.ATTACK
    assert combat.observe(ACTIVE) is BattleAction.WAIT
    assert combat.observe(ready) is BattleAction.WAIT
    assert combat.observe(ready) is BattleAction.ATTACK


def test_parry_and_dodge_preempt_ready_skill_actions():
    combat = TrainingCombat()
    active = BattleObservation(BattlePhase.ACTIVE)
    ready_and_parry = BattleObservation(BattlePhase.ACTIVE, parry=True, q_ready=True)
    assert combat.observe(active) is BattleAction.WAIT
    assert combat.observe(active) is BattleAction.ATTACK
    assert combat.observe(ready_and_parry) is BattleAction.WAIT
    assert combat.observe(ready_and_parry) is BattleAction.PARRY
    assert combat.observe(ready_and_parry) is BattleAction.WAIT


@pytest.mark.parametrize(
    "phase", [BattlePhase.WON, BattlePhase.LOST, BattlePhase.UNKNOWN, BattlePhase.CANCELLED]
)
def test_terminal_frame_stops_even_with_prompt_and_cannot_send_more_actions(phase):
    combat = TrainingCombat()
    combat.observe(ACTIVE)
    assert combat.observe(ACTIVE) is BattleAction.ATTACK
    assert combat.observe(BattleObservation(phase, parry=True)) is BattleAction.STOP
    assert combat.observe(ACTIVE) is BattleAction.STOP
    assert combat.observe(ACTIVE) is BattleAction.STOP
    assert combat.outcome is phase
