"""Unit tests for Silver Palace card game scoring and settlement safety guard."""

from __future__ import annotations

import pytest

from agent.card_game.scoring import (
    classify_hand,
    evaluate_hand,
    parse_hand,
    select_safe_settlement_action,
    solve_best_plays,
)


@pytest.mark.parametrize(
    ("hand", "crowns", "expected_score"),
    [
        ("AM KM QM JM 9M", (), 600),
        ("AR KR QR JR 10R", (), 1510),
        ("AM AR KM KR", ("pair", "moon"), 4050),
        ("AM AR KM KR", ("moon", "pair"), 4860),
        ("10M 3M JR KS 8S", ("moon", "pair"), 330),
        ("JF 10F 9F 8R 7M", ("moon", "pair"), 2142),
    ],
)
def test_recorded_hands_match_verified_scores(
    hand: str,
    crowns: tuple[str, ...],
    expected_score: int,
) -> None:
    lv2_double = {"双发": (60, 4)}
    result = evaluate_hand(parse_hand(hand), crowns=crowns, base_overrides=lv2_double)
    assert result.score == expected_score


def test_solve_best_plays_finds_royal_flush_and_prefers_fewer_cards_on_tie() -> None:
    best = solve_best_plays("AM KM QM JM 10M 9M 8M 7M", top_k=1)[0]
    assert best.evaluation.hand_type == "族中秘闻"
    assert best.evaluation.score == 1510
    assert best.positions == (1, 2, 3, 4, 5)


def test_allied_suits_treats_moon_and_rose_as_flush() -> None:
    cards = parse_hand("AM KR QM JR 9M")
    assert classify_hand(cards, allied_suits=False) == "散证"
    assert classify_hand(cards, allied_suits=True) == "同族"


def test_parse_hand_rejects_invalid_cards() -> None:
    with pytest.raises(ValueError):
        parse_hand("")
    with pytest.raises(ValueError):
        parse_hand("1M 2M")
    with pytest.raises(ValueError):
        parse_hand("AX")


def test_five_of_a_kind_raises_unverified_error() -> None:
    with pytest.raises(ValueError, match="五张相同点数"):
        classify_hand(parse_hand("AM AR AS AF AM"))


def test_select_safe_settlement_action_never_picks_red_vine_end() -> None:
    assert select_safe_settlement_action(["红藤尽头", "结算"]) == "结算"
    with pytest.raises(ValueError, match="结算"):
        select_safe_settlement_action(["红藤尽头"])
