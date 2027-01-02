from types import SimpleNamespace

import numpy as np
import pytest

from agent.core.defend_templates import (
    _DODGE_ICON,
    _DODGE_TEXT,
    _PARRY_ICON,
    _PARRY_TEXT,
    match_defend_prompt_fast,
)
from agent.core.training_combat import (
    BattleAction,
    BattleObservation,
    BattlePhase,
    TrainingCombat,
    parse_combat_progress,
)
from agent.lifecycle.training_combat import VK_SHIFT, _attack_burst, _try_defend_fast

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


@pytest.mark.parametrize("mode", ["Main1", "Main2", "Main3", "Main4", "Rotation"])
def test_upstream_sequences_and_lock(mode):
    combat = TrainingCombat(mode, lock=True)
    assert combat.observe(ACTIVE) is BattleAction.WAIT
    for turn in range(5):
        if turn == 0 or mode == "Rotation":
            assert combat.observe(ACTIVE) is BattleAction.SWITCH
            assert combat.slot == (turn % 4 + 1 if mode == "Rotation" else int(mode[-1]))
        if turn == 0:
            assert combat.observe(ACTIVE) is BattleAction.LOCK
        assert combat.observe(ACTIVE) is BattleAction.SKILL
        combat.interrupt()
        assert combat.observe(ACTIVE) is BattleAction.WAIT
        for _ in range(7 if mode == "Rotation" else 8):
            assert combat.observe(ACTIVE) is BattleAction.ATTACK
        if mode == "Rotation" or turn == 2:
            assert combat.observe(ACTIVE) is BattleAction.ULTIMATE


def test_configuration_and_objective_fail_closed():
    with pytest.raises(ValueError):
        TrainingCombat("Main5")
    assert parse_combat_progress("击败所有敌人： 3／10") == (3, 10)
    for text in ["1/1", "击败所有敌人：11/10", "击败所有敌人：0/0", "击败所有敌人：1/1 3/4"]:
        assert parse_combat_progress(text) is None


def _compose_defend_frame(kind: str) -> np.ndarray:
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    patch = np.full((74, 108), 30, dtype=np.uint8)
    if kind == "parry":
        patch[10 : 10 + _PARRY_ICON.shape[0], 40 : 40 + _PARRY_ICON.shape[1]] = _PARRY_ICON
        patch[46 : 46 + _PARRY_TEXT.shape[0], 34 : 34 + _PARRY_TEXT.shape[1]] = _PARRY_TEXT
    else:
        patch[10 : 10 + _DODGE_ICON.shape[0], 10 : 10 + _DODGE_ICON.shape[1]] = _DODGE_ICON
        patch[46 : 46 + _DODGE_TEXT.shape[0], 34 : 34 + _DODGE_TEXT.shape[1]] = _DODGE_TEXT
    frame[678:752, 906:1014] = np.repeat(patch[:, :, None], 3, axis=2)
    return frame


def test_defend_templates_detect_parry_dodge_and_ignore_blank():
    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    assert match_defend_prompt_fast(blank) == (None, False)
    assert match_defend_prompt_fast(_compose_defend_frame("parry")) == ("parry", False)
    assert match_defend_prompt_fast(_compose_defend_frame("dodge")) == ("dodge", False)


def test_try_defend_fast_and_interruptible_burst():
    events: list[tuple] = []

    class _Adapter:
        def click_1080p(self, x: int, y: int) -> None:
            events.append(("left", x, y))

        def right_click_center(self) -> None:
            events.append(("right",))

        def click_key(self, vk: int) -> None:
            events.append(("key", vk))

        def sleep(self, _sec: float) -> None:
            return None

    class _Log:
        def info(self, *_args) -> None:
            return None

    adapter = _Adapter()
    log = _Log()

    # Yellow flash -> right click; cooldown suppresses immediate duplicate
    ok, ts = _try_defend_fast(adapter, _compose_defend_frame("parry"), None, log)
    assert ok is True and ts is not None
    assert events == [("right",)]
    ok2, _ = _try_defend_fast(adapter, _compose_defend_frame("parry"), ts, log)
    assert ok2 is False

    # Red flash -> Shift key
    ok3, _ = _try_defend_fast(adapter, _compose_defend_frame("dodge"), None, log)
    assert ok3 is True
    assert events[-1] == ("key", VK_SHIFT)

    # Interruptible burst stops after first click when poll_defend triggers
    events.clear()
    interrupted = _attack_burst(
        adapter,
        SimpleNamespace(stopping=False),
        4,
        poll_defend=lambda: True,
    )
    assert interrupted is True
    assert len(events) == 1
