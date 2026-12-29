from types import SimpleNamespace

import numpy as np

from agent.card_game.action import CardAdviceAction
from agent.card_game.hand_advice import read_hand, suggest_base_play
from agent.card_game.scoring import parse_hand


def test_advice_reports_positions_from_left_and_level_one_score():
    hand = parse_hand("KS KF JR JS TR 8S 7F 5F")
    choice = suggest_base_play(hand)
    assert choice.positions == (1, 2, 3, 4)
    assert choice.evaluation.hand_type == "双发"
    assert choice.evaluation.score == 160


def test_advice_rejects_counter_that_disagrees_with_card_slots():
    results = iter([["出牌(4)"], ["弃牌(4)"], ["8/8"]])
    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    assert read_hand(blank, lambda *_: next(results)) is None


def test_advice_requires_remaining_plays():
    results = iter([["出牌(0)"]])
    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    assert read_hand(blank, lambda *_: next(results)) is None


def test_advice_stops_if_controller_binding_has_been_lost():
    class DetachedTasker:
        @property
        def controller(self):
            raise RuntimeError("No bound controller")

    context = SimpleNamespace(tasker=DetachedTasker())
    assert not CardAdviceAction().run(context, None).success
