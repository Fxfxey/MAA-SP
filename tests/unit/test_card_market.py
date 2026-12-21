"""Unit tests for Silver Palace card game shop purchase decisions."""

from __future__ import annotations

from agent.card_game.advise import KnowerState, MatchState
from agent.card_game.market import ShopOffer, decide_shop_purchase


def test_prioritizes_flush_lager_upgrade() -> None:
    state = MatchState(max_slots=6, played_counts={"同族": 2})
    offers = [
        ShopOffer(
            name="琥珀拉格", price=3, desc="提升成对等级，+15传闻 +2可信度", position=(857, 476)
        ),
        ShopOffer(
            name="同心拉格", price=3, desc="提升同族等级，+15传闻 +3可信度", position=(1397, 476)
        ),
    ]
    decision = decide_shop_purchase(offers, money=12, state=state, strategy="standard")
    assert decision.action == "buy"
    assert decision.offer is not None
    assert decision.offer.name == "同心拉格"
    assert decision.lager_upgrade == ("同族", 15, 3)


def test_buys_high_priority_knower_with_affixes() -> None:
    state = MatchState(max_slots=6, round_index=2)
    offers = [
        ShopOffer(
            name="苦修",
            price=10,
            desc="回合结束时若剩余弃牌>=3获得x0.3可信度 恐惧：传闻+50",
            position=(857, 476),
        ),
        ShopOffer(name="孤独拉格", price=3, desc="提升散证等级", position=(1397, 476)),
    ]
    decision = decide_shop_purchase(offers, money=15, state=state, strategy="standard")
    assert decision.action == "buy"
    assert decision.offer is not None
    assert decision.offer.name == "苦修"
    assert decision.knower_state is not None
    assert decision.knower_state.name == "苦修"
    assert decision.knower_state.id == "kuxiu"
    assert decision.knower_state.blue == 50


def test_buys_suit_converting_seals_without_needing_knower_slot() -> None:
    full_knowers = [KnowerState(name=f"占位{i}") for i in range(6)]
    state = MatchState(knowers=full_knowers, max_slots=6, played_counts={"同族": 2})
    offers = [
        ShopOffer(
            name="双射之冠", price=5, desc="打出的传闻包含成对类型+8可信度", position=(857, 476)
        ),
        ShopOffer(
            name="趋光", price=4, desc="将最多3张选定传闻转换为月牙花色", position=(1397, 476)
        ),
    ]
    decision = decide_shop_purchase(offers, money=12, state=state, strategy="standard")
    assert decision.action == "buy"
    assert decision.offer is not None
    assert decision.offer.name == "趋光"
    assert decision.knower_state is None


def test_kurati_flush_accepts_mf_seals_and_skips_rs_seals() -> None:
    state = MatchState(max_slots=6, moon_feather=True)
    offers_rs = [
        ShopOffer(name="生息", price=4, desc="转换为蔷薇花色", position=(857, 476)),
        ShopOffer(name="结品", price=4, desc="转换为雪花花色", position=(1397, 476)),
    ]
    dec_rs = decide_shop_purchase(offers_rs, money=12, state=state, strategy="kurati_flush")
    assert dec_rs.action == "leave"

    offers_mf = [
        ShopOffer(name="振翅", price=4, desc="转换为羽毛花色", position=(857, 476)),
    ]
    dec_mf = decide_shop_purchase(offers_mf, money=12, state=state, strategy="kurati_flush")
    assert dec_mf.action == "buy"
    assert dec_mf.offer is not None
    assert dec_mf.offer.name == "振翅"


def test_never_buys_destiny_cards_as_temporary_filler() -> None:
    state = MatchState(max_slots=6)
    filler_destiny_offers = [
        ShopOffer(name="偶合之冠", price=4, desc="偶数计分+4可信度 宿命：无法卖出或销毁"),
        ShopOffer(name="弃子之冠", price=3, desc="不计分+20传闻 宿命：无法卖出"),
        ShopOffer(name="首秀", price=5, desc="人物传闻+6可信度 宿命：无法卖出"),
        ShopOffer(name="守财奴", price=6, desc="手牌上限+2 宿命：无法卖出"),
        ShopOffer(
            name="低优宿命卡", price=3, desc="宿命：无法卖出", is_knower=True, is_destiny=True
        ),
    ]
    decision = decide_shop_purchase(filler_destiny_offers, money=18, state=state)
    assert decision.action == "leave"
    assert decision.offer is None


def test_never_auto_sells_knowers_when_slots_full() -> None:
    full_knowers = [KnowerState(name="苦修"), KnowerState(name="同盟")]
    state = MatchState(knowers=full_knowers, max_slots=2)
    offers = [
        ShopOffer(name="双射之冠", price=5, desc="包含成对+8可信度", position=(857, 476)),
        ShopOffer(name="节俭", price=5, desc="每有1次剩余弃牌+25传闻", position=(1397, 476)),
    ]
    decision = decide_shop_purchase(offers, money=20, state=state)
    assert decision.action == "leave"
    assert decision.offer is None
    # Existing knowers are untouched
    assert [k.name for k in state.knowers] == ["苦修", "同盟"]


def test_reroll_and_invalid_offer_guards() -> None:
    state = MatchState(max_slots=6)
    bad_offers = [
        ShopOffer(name="未收录神秘商品", price=3, desc="未知效果"),
        ShopOffer(name="苦修", price=99, desc="价格未读取"),
    ]
    dec_reroll = decide_shop_purchase(bad_offers, money=25, state=state, reroll_count=0)
    assert dec_reroll.action == "reroll"

    dec_leave = decide_shop_purchase(bad_offers, money=25, state=state, reroll_count=3)
    assert dec_leave.action == "leave"
