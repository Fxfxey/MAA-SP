"""Unit tests for cards_db, match-state scoring, and turn decisions."""

from __future__ import annotations

import pytest

from agent.card_game.advise import (
    KnowerState,
    MatchState,
    choose_turn_action,
    evaluate_with_state,
)
from agent.card_game.cards_db import get_card_meta, is_destiny_card, load_cards_db


def test_cards_db_loads_and_detects_destiny_markers() -> None:
    db1 = load_cards_db()
    db2 = load_cards_db()
    assert db1 is db2
    assert len(db1) > 40

    kuxiu = get_card_meta("苦修")
    assert kuxiu is not None
    assert kuxiu.knower is True
    assert kuxiu.pri == 9
    assert kuxiu.is_destiny is False
    assert is_destiny_card("苦修") is False

    ouhe = get_card_meta("偶合之冠")
    assert ouhe is not None
    assert ouhe.is_destiny is True
    assert is_destiny_card("偶合之冠") is True
    assert is_destiny_card("默契之冠") is True
    assert is_destiny_card("未知卡牌", ocr_desc="宿命：无法卖出或销毁") is True
    assert is_destiny_card("未知卡牌", ocr_desc="普通效果") is False
    assert get_card_meta("不存在的卡") is None


def test_evaluate_matches_verified_moon_and_pair_order() -> None:
    levels = {"双发": (60, 4)}
    moon = KnowerState(name="金月之冠", id="moon", red=10.0)
    pair = KnowerState(name="默契之冠", id="pair", joy=1.5)

    res_mp = evaluate_with_state("AM AR KM KR", MatchState(levels=levels, knowers=[moon, pair]))
    res_pm = evaluate_with_state("AM AR KM KR", MatchState(levels=levels, knowers=[pair, moon]))
    assert res_mp.score == 4860
    assert res_pm.score == 4050


def test_evaluate_alliance_jump_and_radiate() -> None:
    # 同盟: M + R count as same suit for 同族
    st_alliance = MatchState(knowers=[KnowerState(name="同盟", id="alliance")])
    ev_flush = evaluate_with_state("AM KR QM JR 9M", st_alliance)
    assert ev_flush.hand_type == "同族"

    # 跳跃: gaps of at most 2 form 连环, and with flush form 族中秘闻
    st_jump = MatchState(knowers=[KnowerState(name="跳跃")])
    ev_straight = evaluate_with_state("2M 4R 6S 8F TM", st_jump)
    assert ev_straight.hand_type == "连环"
    ev_sf = evaluate_with_state("2M 4M 6M 8M TM", st_jump)
    assert ev_sf.hand_type == "族中秘闻"

    # 辐射: every played card scores even on 散证
    st_rad = MatchState(knowers=[KnowerState(name="辐射", id="radiate")])
    ev_rad = evaluate_with_state("AM 9R 4S", st_rad)
    assert ev_rad.hand_type == "散证"
    assert len(ev_rad.scoring_cards) == 3
    assert ev_rad.rumor == 10 + 11 + 9 + 4


def test_evaluate_retriggers_per_card_order_and_joy_seal() -> None:
    # 奇数至上, 偶数至上, 安可 trigger counts
    base_state = MatchState(knowers=[KnowerState(name="奇数至上")])
    ev_odd = evaluate_with_state("AM", base_state)
    # 散证 base 10 + A(11)*2 = 32, cred 1 -> 32
    assert ev_odd.rumor == 32

    ev_even = evaluate_with_state(
        "8M",
        MatchState(knowers=[KnowerState(name="偶数至上"), KnowerState(name="偶合之冠")]),
    )
    # 散证 base (10, 1); 8M triggers twice: blue = 10 + 8*2 = 26, red = 1 + 4*2 = 9
    assert ev_even.rumor == 26
    assert ev_even.credibility == 9.0

    # Per-card slot order: 首秀 (+6 red on face) BEFORE 加冕 (x2 red on K/Q) vs AFTER
    st_before = MatchState(
        knowers=[KnowerState(name="首秀"), KnowerState(name="加冕"), KnowerState(name="上流阶层")]
    )
    st_after = MatchState(
        knowers=[KnowerState(name="加冕"), KnowerState(name="首秀"), KnowerState(name="上流阶层")]
    )
    ev_before = evaluate_with_state("KM", st_before)
    ev_after = evaluate_with_state("KM", st_after)
    # base (10, 1) + K(10) + 上流(30) = 50 rumor
    # before: (1 + 6) * 2 = 14 cred; after: (1 * 2) + 6 = 8 cred
    assert ev_before.rumor == 50
    assert ev_before.credibility == 14.0
    assert ev_after.credibility == 8.0

    # 安可 + 储君之冠 + 霜雪之冠/血蔷之冠/长风之冠 + joy seal
    st_combo = MatchState(
        knowers=[
            KnowerState(name="安可"),
            KnowerState(name="储君之冠"),
            KnowerState(name="霜雪之冠"),
            KnowerState(name="血蔷之冠"),
            KnowerState(name="长风之冠"),
        ],
        seals=["joy:JS"],
    )
    ev_combo = evaluate_with_state("JS", st_combo)
    # JS triggers twice (face + 安可):
    # trigger 1: blue = 10 + 10 + 3 = 23; red = (1 + 2 + 3) * 1.5 = 9.0
    # trigger 2: blue = 23 + 10 + 3 = 36; red = (9.0 + 2 + 3) * 1.5 = 21.0
    assert ev_combo.rumor == 36
    assert ev_combo.credibility == 21.0


def test_evaluate_knower_phase_effects_and_kuxiu_scaling() -> None:
    knowers = [
        KnowerState(name="穷途之冠"),
        KnowerState(name="节俭"),
        KnowerState(name="同谋"),
        KnowerState(name="双子之冠"),
        KnowerState(name="双射之冠"),
        KnowerState(name="苦修", id="kuxiu", blue=50, mult=1.6),
    ]
    st_disc3 = MatchState(knowers=knowers, discards_left=3)
    st_disc1 = MatchState(knowers=knowers, discards_left=1)

    ev3 = evaluate_with_state("AM AR", st_disc3)
    ev1 = evaluate_with_state("AM AR", st_disc1)
    assert ev3.hand_type == "成对"
    # disc=3: 穷途(+15 red), 节俭(+75 blue), 同谋(+18 red),
    # 双子(+8 red), 双射(+8 red), 苦修(+50 blue, x1.6)
    # base (30, 2) + A+A(22) + 75 + 50 = 177 blue
    # red = (2 + 15 + 18 + 8 + 8) * 1.6 = 51 * 1.6 = 81.6
    assert ev3.rumor == 177
    assert ev3.credibility == 81.6
    # disc=1 loses 穷途 (+15 red) and 50 blue from 节俭
    assert ev1.rumor == 127
    assert ev1.credibility == round((51 - 15) * 1.6, 2)


def test_choose_turn_action_preserves_kuxiu_discards() -> None:
    hand = "9M 9R 7S 5F 4M 3R 2S 2F"
    # Best hand is 双发 (99+22): base (40, 2) + 22 -> 124
    # (with 苦修 blue+50 -> 112 * 2 = 224)
    # Target 1000 over 3 plays -> goal 333.3; 224 < 333.3 * 0.85 (283.3) so normal discards,
    # BUT 224 >= 333.3 * 0.55 (183.3), so 苦修 preserves discards_left == 3!
    state_with_kuxiu = MatchState(
        knowers=[KnowerState(name="苦修", id="kuxiu", blue=50, mult=1.0)],
        discards_left=3,
        plays_left=3,
        target_score=1000,
    )
    decision_kuxiu = choose_turn_action(hand, state_with_kuxiu, strategy="standard")
    assert decision_kuxiu.kind == "play"
    assert "苦修" in decision_kuxiu.reason

    # Without 苦修 (same base stats via generic knower), standard strategy discards to chase score
    state_without_kuxiu = MatchState(
        knowers=[KnowerState(name="普通知情者", blue=50)],
        discards_left=3,
        plays_left=3,
        target_score=1000,
    )
    decision_normal = choose_turn_action(hand, state_without_kuxiu, strategy="standard")
    assert decision_normal.kind == "discard"

    # On final play (plays_left == 1) when losing, even 苦修 allows discarding to survive
    state_last_play = MatchState(
        knowers=[KnowerState(name="苦修", id="kuxiu", blue=50, mult=1.0)],
        discards_left=3,
        plays_left=1,
        target_score=600,
    )
    decision_desperate = choose_turn_action(hand, state_last_play, strategy="standard")
    assert decision_desperate.kind == "discard"


def test_choose_turn_action_kurati_flush_vs_standard() -> None:
    # Kurati moon/feather hand with 4 Moons and 4 Feathers (only weak pair available, target high)
    hand = "AM KM QM 9M AF 8F 6F 4F"
    state = MatchState(
        levels={"同族": (110, 15)},
        knowers=[KnowerState(name="亲与爱")],
        discards_left=3,
        plays_left=3,
        target_score=3500,
        moon_feather=True,
    )
    flush_decision = choose_turn_action(hand, state, strategy="kurati_flush")
    assert flush_decision.kind == "discard"
    assert "追花" in flush_decision.reason
    # Should keep the 4 high Moon cards (positions 1..4) and discard the 4 Feather cards (5..8)
    assert flush_decision.positions == (5, 6, 7, 8)

    # With 苦修 at 3 discards & plays > 1, kurati_flush refuses to burn the 3rd discard for chasing
    state_kuxiu = MatchState(
        levels={"同族": (110, 15)},
        knowers=[KnowerState(name="亲与爱"), KnowerState(name="苦修", id="kuxiu", blue=50)],
        discards_left=3,
        plays_left=3,
        target_score=3500,
        moon_feather=True,
    )
    # Best hand is AA pair; verify flush_plan does NOT fire with 苦修 at 3 discards
    decision_kf_kuxiu = choose_turn_action(hand, state_kuxiu, strategy="kurati_flush")
    assert "追花" not in decision_kf_kuxiu.reason


def test_choose_turn_action_validates_inputs() -> None:
    st = MatchState(plays_left=1)
    with pytest.raises(ValueError, match="未知出牌策略"):
        choose_turn_action("AM KM", st, strategy="invalid")
    with pytest.raises(ValueError, match="剩余出牌次数"):
        choose_turn_action("AM KM", MatchState(plays_left=0))
