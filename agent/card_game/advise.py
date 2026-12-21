# Derived from Gloaming02/silverpalace-auto (MIT License, Copyright (c) 2026 Gloaming02)
"""Pure match-state scoring and turn decision solver for Silver Palace card game."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from itertools import combinations, pairwise
from math import comb
from typing import Literal

from agent.card_game.scoring import (
    BASE_HAND_SCORES,
    RANKS,
    SUITS,
    Card,
    HandEvaluation,
    classify_hand,
    parse_hand,
)

CardSeq = Sequence[Card]
JoySeq = Sequence[Card | str]
SUIT_BONUS_KNOWERS: Mapping[str, str] = {
    "金月之冠": "M",
    "霜雪之冠": "S",
    "血蔷之冠": "R",
    "长风之冠": "F",
}
PAIR_HAND_TYPES: frozenset[str] = frozenset({"成对", "双发", "三方", "三二互证", "四家族"})
STRONG_MADE_HANDS: frozenset[str] = frozenset({"三二互证", "四家族", "族中秘闻"})
SUPPORTED_STRATEGIES: frozenset[str] = frozenset({"standard", "kurati_flush"})
_SKIP_STRAIGHT_BASE: frozenset[str] = frozenset({"三方", "双发", "成对", "散证", "同族"})
_KNOWER_ID_TO_NAME: Mapping[str, str] = {
    "alliance": "同盟",
    "radiate": "辐射",
    "qiongtu": "穷途之冠",
    "kuxiu": "苦修",
    "even4": "偶合之冠",
    "moon": "金月之冠",
    "pair": "默契之冠",
}


@dataclass(slots=True)
class KnowerState:
    """Runtime state of a held knower card in slot order (top to bottom)."""

    name: str
    id: str = "named"
    blue: int = 0
    red: float = 0.0
    mult: float = 1.0
    joy: float = 1.0


@dataclass(slots=True)
class MatchState:
    """Pure match-state snapshot consumed by evaluation, turn planning, and shop logic."""

    levels: dict[str, tuple[int, int]] = field(default_factory=dict)
    knowers: list[KnowerState] = field(default_factory=list)
    seals: list[str] = field(default_factory=list)
    discards_left: int = 3
    plays_left: int = 3
    max_slots: int = 6
    target_score: int = 0
    current_score: int = 0
    round_index: int = 1
    total_rounds: int = 14
    played_counts: dict[str, int] = field(default_factory=dict)
    seen_cards: list[str] = field(default_factory=list)
    moon_feather: bool = False
    no_face: bool = False
    offline_eval: bool = False


@dataclass(frozen=True, slots=True)
class TurnDecision:
    """Recommended play or discard move for the current turn."""

    kind: Literal["play", "discard"]
    positions: tuple[int, ...]
    expected_score: float
    reason: str
    hand_type: str = ""
    evaluation: HandEvaluation | None = None


@dataclass(frozen=True, slots=True)
class _PlayCandidate:
    positions: tuple[int, ...]
    played_cards: tuple[Card, ...]
    evaluation: HandEvaluation


def _knower_name(k: KnowerState) -> str:
    return k.name or _KNOWER_ID_TO_NAME.get(k.id, "")


def _card_code(item: Card | str) -> str | None:
    if isinstance(item, Card):
        return item.code
    tok = item.strip().upper().removeprefix("JOY:").replace("10", "T")
    return tok if len(tok) == 2 and tok[0] in RANKS and tok[1] in SUITS else None


def _play_decision(cand: _PlayCandidate, reason: str) -> TurnDecision:
    ev = cand.evaluation
    return TurnDecision("play", cand.positions, ev.score, reason, ev.hand_type, ev)


def evaluate_with_state(
    cards: Sequence[Card] | str,
    state: MatchState,
    joy: Sequence[Card | str] = (),
    *,
    discards_override: int | None = None,
    last_play_override: bool | None = None,
) -> HandEvaluation:
    """Evaluate a played hand under full knower, level, discard, and seal state."""
    card_list = parse_hand(cards) if isinstance(cards, str) else list(cards)
    names = [_knower_name(k) for k in state.knowers]
    ids = {k.id for k in state.knowers}
    ht = classify_hand(card_list, allied_suits=("同盟" in names or "alliance" in ids))
    if "跳跃" in names and len(card_list) == 5 and ht in _SKIP_STRAIGHT_BASE:
        vals = sorted(c.rank_index for c in card_list)
        if len(set(vals)) == 5 and all(1 <= b - a <= 2 for a, b in pairwise(vals)):
            ht = "族中秘闻" if ht == "同族" else "连环"

    base_b, base_r = state.levels.get(ht, BASE_HAND_SCORES[ht])
    blue, red = int(base_b), float(base_r)
    cnt = Counter(c.rank for c in card_list)
    if "辐射" in names or "radiate" in ids:
        scoring: tuple[Card, ...] = tuple(card_list)
    elif ht == "散证":
        scoring = (max(card_list, key=lambda c: c.rank_index),)
    elif ht in ("四家族", "三方", "双发", "成对"):
        scoring = tuple(c for c in card_list if cnt[c.rank] > 1)
    else:
        scoring = tuple(card_list)

    joy_codes = frozenset(c for item in (*joy, *state.seals) if (c := _card_code(item)))
    for c in scoring:
        face, even, odd = c.rank in "JQK", c.rank in "T8642", c.rank in "A9753"
        triggers = (
            1
            + int("奇数至上" in names and odd)
            + int("偶数至上" in names and even)
            + int("安可" in names and face)
        )
        for _ in range(triggers):
            blue += c.chip_value
            for eff in names:
                if eff == "储君之冠":
                    blue += 3
                    red += 2
                elif eff == "偶合之冠" and even:
                    red += 4
                elif eff == "首秀" and face:
                    red += 6
                elif eff == "上流阶层" and face:
                    blue += 30
                elif eff == "加冕" and c.rank in "KQ":
                    red *= 2
                elif SUIT_BONUS_KNOWERS.get(eff) == c.suit:
                    red += 3
            if c.code in joy_codes:
                red *= 1.5

    disc = state.discards_left if discards_override is None else discards_override
    is_last = (state.plays_left == 1) if last_play_override is None else last_play_override
    is_pair, is_flush = ht in PAIR_HAND_TYPES, ht in ("同族", "族中秘闻")
    is_straight, two_pair = ht in ("连环", "族中秘闻"), ht in ("双发", "三二互证")
    twin_ok = is_pair or (
        (state.offline_eval or state.moon_feather) and is_flush and len(cnt) < len(scoring)
    )
    bonuses: dict[str, tuple[bool, int, float, float]] = {
        "穷途之冠": (disc >= 2, 0, 15.0, 1.0),
        "节俭": (True, 25 * disc, 0.0, 1.0),
        "同谋": (True, 0, 3.0 * len(names), 1.0),
        "双子之冠": (is_pair, 0, 8.0, 1.0),
        "双射之冠": (is_pair, 0, 8.0, 1.0),
        "孪生之冠": (twin_ok, 50, 0.0, 1.0),
        "默契之冠": (two_pair, 60, 0.0, 1.0),
        "二进之冠": (len(scoring) == 2, 0, 15.0, 1.0),
        "同乐之冠": (state.offline_eval and is_flush, 0, 10.0, 1.0),
        "镜中之冠": (state.offline_eval and two_pair, 0, 10.0, 1.0),
        "血亲之冠": (is_flush, 60, 0.0, 1.0),
        "亲与爱": (is_flush, 0, 0.0, 2.0),
        "顺与从": (is_straight, 0, 0.0, 3.0),
        "流淌之冠": (is_straight, 0, 12.0, 1.0),
        "承继之冠": (is_straight, 60, 0.0, 1.0),
        "最后一战": (is_last, 0, 0.0, 3.0),
        "饱和集": (len(scoring) == 5, 0, 4.0, 1.0),
        "弃子之冠": (True, 20 * (len(card_list) - len(scoring)), 0.0, 1.0),
        "互斥集": (len(scoring) >= 2 and len(cnt) == len(card_list), 60, 0.0, 1.0),
    }
    for knower, name in zip(state.knowers, names, strict=True):
        if (entry := bonuses.get(name)) is not None and entry[0]:
            blue += entry[1]
            red = (red + entry[2]) * entry[3]
        blue += knower.blue
        red = (red + knower.red) * knower.mult * knower.joy

    score = int(blue * red) if state.offline_eval else round(blue * red)
    return HandEvaluation(ht, scoring, blue, round(red, 2), float(score))


def _eval_score(
    cards: CardSeq, state: MatchState, joy: JoySeq, disc: int | None = None, last: bool = False
) -> float:
    if len(cards) == 5 and len({c.rank for c in cards}) == 1:
        return 0.0
    ev = evaluate_with_state(
        cards, state, joy=joy, discards_override=disc, last_play_override=(True if last else None)
    )
    return ev.score


def _unseen_deck(cards: CardSeq, state: MatchState, *, moon_feather: bool) -> list[Card]:
    suits = "MMFF" if moon_feather else "MRSF"
    deck = [Card(r, s) for r in RANKS for s in suits if not (state.no_face and r in "JQK")]
    seen = Counter(c.code for c in cards)
    seen.update(code for tok in state.seen_cards if (code := _card_code(tok)))
    out: list[Card] = []
    for c in deck:
        if seen[c.code] > 0:
            seen[c.code] -= 1
            continue
        out.append(c)
    return out


def _plan_flush_discard(
    cards: CardSeq, state: MatchState, need: float, best: _PlayCandidate, joy: JoySeq
) -> TurnDecision | None:
    if (best.evaluation.score >= need and need > 0) or state.discards_left <= 0:
        return None
    if "苦修" in {_knower_name(k) for k in state.knowers} and (
        state.discards_left == 3 and state.plays_left > 1
    ):
        return None
    mf_deck = state.moon_feather or all(c.suit in ("M", "F") for c in cards)
    pool = _unseen_deck(cards, state, moon_feather=mf_deck)
    next_disc = state.discards_left - 1

    def hands(pts: float) -> int:
        return (
            state.plays_left + 1
            if pts <= 0
            else min(state.plays_left + 1, int((need + pts - 1) // pts))
        )

    def eval_grp(grp: Sequence[Card]) -> float:
        ordered = sorted(grp, key=lambda c: c.rank_index, reverse=True)
        return _eval_score(ordered, state, joy, next_disc)

    base_turns, cur_score = hands(best.evaluation.score), best.evaluation.score
    made = best.evaluation.hand_type in ("同族", "族中秘闻")
    options: list[tuple[float, float, tuple[int, ...], str]] = []
    for suit in ("M", "F") if mf_deck else ("M", "R", "S", "F"):
        if made:
            if best.played_cards[0].suit != suit:
                continue
            keep = list(best.played_cards)
            drop = tuple(i for i in range(1, len(cards) + 1) if i not in best.positions)
        else:
            keep = [c for c in cards if c.suit == suit]
            drop = tuple(i for i, c in enumerate(cards, 1) if c.suit != suit)
            if len(keep) != 4:
                continue
        n_drop = len(drop)
        if not 1 <= n_drop <= min(5, len(pool)):
            continue
        floor = eval_grp(keep) if made else 0.0
        hits = [
            max(eval_grp(g) for g in combinations([*keep, c], 5)) for c in pool if c.suit == suit
        ]
        if not hits:
            continue
        total, miss = comb(len(pool), n_drop), comb(len(pool) - len(hits), n_drop)
        pts, turns = floor * miss, hands(floor) * miss
        for idx, hit in enumerate(sorted(hits, reverse=True)):
            ways = comb(len(pool) - idx - 1, n_drop - 1)
            pts += ways * hit
            turns += ways * hands(hit)
        saved, exp = base_turns - turns / total, pts / total
        if (saved > 0 and exp >= cur_score) or (
            not made and state.plays_left > 1 and exp > cur_score and saved >= 0
        ):
            options.append((saved, exp, drop, suit))
    if not options:
        return None
    _, exp, drop, suit = max(options)
    msg = f"库拉蒂同族追花（保留 {suit} 花色，期望得分 {exp:.1f}）"
    return TurnDecision(
        "discard", drop, round(exp, 2), msg, best.evaluation.hand_type, best.evaluation
    )


def _plan_monte_carlo_discard(
    cards: CardSeq, state: MatchState, goal: float, cur_score: float, joy: JoySeq
) -> tuple[tuple[int, ...], float] | None:
    remaining = _unseen_deck(cards, state, moon_feather=state.moon_feather)
    if len(remaining) < 5:
        return None
    owned = {_knower_name(k) for k in state.knowers}
    counts = Counter(c.rank for c in cards)
    cands: set[tuple[int, ...]] = set()

    def _keep(pred) -> None:
        raw = [i for i, c in enumerate(cards) if not pred(i, c)]
        if drop := tuple(sorted(raw, key=lambda i: cards[i].chip_value)[:5]):
            cands.add(drop)

    _keep(lambda _i, c: counts[c.rank] >= 2 or ("加冕" in owned and c.rank in "KQ"))
    _keep(lambda _i, _c: False)
    for grp in ("MR", "SF") if "同盟" in owned else ("M", "R", "S", "F"):
        if sum(c.suit in grp for c in cards) >= 3:
            _keep(lambda _i, c, g=grp: c.suit in g)
    for start in range(9):
        rr = RANKS[start : start + 5]
        if len({c.rank for c in cards} & set(rr)) >= 4:
            _keep(lambda idx, c, r=rr: c.rank in r and c.rank not in [p.rank for p in cards[:idx]])
    if state.plays_left == 1 and state.discards_left == 1:
        for rk in (r for r, cnt in counts.items() if cnt == 3):
            _keep(lambda _i, c, r=rk: c.rank == r)

    rng = random.Random("".join(c.code for c in cards) + str(state.discards_left))
    samples = [rng.sample(remaining, 5) for _ in range(16)]
    next_disc = state.discards_left - 1

    @lru_cache(maxsize=16384)
    def _eval(combo: tuple[Card, ...]) -> float:
        return _eval_score(combo, state, joy, next_disc)

    def _capped(hand_cards: Sequence[Card]) -> float:
        top = 0.0
        for sz in range(min(5, len(hand_cards)), 0, -1):
            for combo in combinations(hand_cards, sz):
                if (top := max(top, _eval(combo))) >= goal:
                    return goal
        return top

    best_metric, best_drop = (-1, -1.0), ()
    for drop in sorted(cands):
        kept = [c for i, c in enumerate(cards) if i not in drop]
        vals = [_capped([*kept, *s[: len(drop)]]) for s in samples]
        metric = (sum(v >= goal for v in vals), sum(min(goal, v) for v in vals) / len(vals))
        if metric > best_metric:
            best_metric, best_drop = metric, tuple(i + 1 for i in drop)
    if best_drop and (state.plays_left == 1 or best_metric[1] > cur_score * 1.06):
        return best_drop, round(best_metric[1], 2)
    return None


def _two_play_finish(
    choices: Sequence[_PlayCandidate],
    state: MatchState,
    need: float,
    pref: _PlayCandidate,
    joy: JoySeq,
) -> _PlayCandidate | None:
    b_names = [_knower_name(k) for k in state.knowers if _knower_name(k) in ("双射之冠", "饱和集")]
    owned = {_knower_name(k) for k in state.knowers}
    cache: dict[tuple[int, ...], list[tuple[float, frozenset[int]]]] = {}

    def _followups(first: _PlayCandidate) -> list[tuple[float, frozenset[int]]]:
        ht, sc = first.evaluation.hand_type, len(first.evaluation.scoring_cards)
        bonus = tuple(
            8
            if n == "双射之冠" and ht in PAIR_HAND_TYPES
            else (4 if n == "饱和集" and sc == 5 else 0)
            for n in b_names
        )
        if bonus not in cache:
            if not any(bonus) and "最后一战" not in owned:
                cache[bonus] = [(x.evaluation.score, frozenset(x.positions)) for x in choices]
            else:
                ks = [replace(k) for k in state.knowers]
                active = [x for x in ks if _knower_name(x) in ("双射之冠", "饱和集")]
                for k, g in zip(active, bonus, strict=True):
                    k.red += g
                st2 = replace(state, knowers=ks, plays_left=1)
                scored = [
                    (_eval_score(x.played_cards, st2, joy, last=True), frozenset(x.positions))
                    for x in choices
                ]
                cache[bonus] = sorted(scored, key=lambda pair: -pair[0])
        return cache[bonus]

    for first in (pref, *choices):
        first_pos = frozenset(first.positions)
        for follow_score, pos in _followups(first):
            if first.evaluation.score + follow_score < need:
                break
            if pos.isdisjoint(first_pos):
                return first
    return None


def choose_turn_action(
    hand: Sequence[Card] | str,
    state: MatchState,
    *,
    strategy: str = "standard",
    joy: Sequence[Card | str] = (),
) -> TurnDecision:
    """Choose the optimal play or discard action for the current hand and match state."""
    if strategy not in SUPPORTED_STRATEGIES:
        raise ValueError(f"未知出牌策略 '{strategy}'，支持: {sorted(SUPPORTED_STRATEGIES)}")
    cards = parse_hand(hand) if isinstance(hand, str) else list(hand)
    if not cards or state.plays_left < 1:
        raise ValueError("手牌为空或剩余出牌次数为 0，无法决策出牌")

    choices: list[_PlayCandidate] = []
    for sz in range(1, min(5, len(cards)) + 1):
        for idx in combinations(range(len(cards)), sz):
            played = tuple(cards[i] for i in idx)
            if sz < 5 or len({c.rank for c in played}) > 1:
                choices.append(
                    _PlayCandidate(
                        tuple(i + 1 for i in idx), played, evaluate_with_state(played, state, joy)
                    )
                )
    choices.sort(key=lambda item: (-item.evaluation.score, len(item.positions)))
    if not choices:
        raise ValueError("未找到任何合法出牌组合")

    owned, best = {_knower_name(k) for k in state.knowers}, choices[0]
    need = float(max(0, state.target_score - state.current_score))
    goal = need / max(state.plays_left, 1)

    if strategy == "kurati_flush" and (
        flush_move := _plan_flush_discard(cards, state, need, best, joy)
    ):
        return flush_move

    if "双射之冠" in owned:
        pp = next((c for c in choices if c.evaluation.hand_type in PAIR_HAND_TYPES), None)
        if pp and (
            pp.evaluation.score >= need
            or (
                state.plays_left > 1
                and best.evaluation.score < need
                and pp.evaluation.score >= best.evaluation.score * 0.86
            )
        ):
            best = pp

    score, disc, plays = best.evaluation.score, state.discards_left, state.plays_left
    if need <= 0 or score >= need:
        return _play_decision(best, f"直接出牌 {best.evaluation.hand_type}（预计 {score:.0f} 分）")

    if disc > 0 and (
        plays == 1 or score < goal * 0.85 or (disc >= 3 and score < goal and score < 1000)
    ):
        if plays > 1 and best.evaluation.hand_type in STRONG_MADE_HANDS:
            return _play_decision(best, f"保留高阶成牌 {best.evaluation.hand_type} 直接出牌")
        if disc == 3 and "苦修" in owned and plays > 1 and score >= goal * 0.55:
            return _play_decision(best, "持有苦修且剩余 3 次弃牌，保留弃牌次数以触发成长")
        if disc == 2 and "穷途之冠" in owned and plays > 1 and score >= goal * 0.55:
            return _play_decision(best, "持有穷途之冠且剩余 2 次弃牌，保留弃牌次数以维持加成")
        target = need if plays == 1 else goal
        if plan := _plan_monte_carlo_discard(cards, state, target, score, joy):
            drop_pos, exp_val = plan
            msg = f"换牌追分（当前 {score:.0f} < 目标 {goal:.0f}，期望 {exp_val:.0f}）"
            ev = best.evaluation
            return TurnDecision("discard", drop_pos, exp_val, msg, ev.hand_type, ev)

    if plays > 1:

        def _tie_key(cand: _PlayCandidate) -> int:
            rem = [c for i, c in enumerate(cards, 1) if i not in cand.positions]
            pairs = sum(n * (n - 1) // 2 for n in Counter(c.rank for c in rem).values())
            kq = sum(c.rank in "KQ" for c in rem) if "加冕" in owned else 0
            return 4 * pairs + 3 * kq + len(cand.positions)

        ev0 = best.evaluation
        sig = (score, ev0.hand_type, ev0.scoring_cards)
        same = [
            c
            for c in choices
            if (c.evaluation.score, c.evaluation.hand_type, c.evaluation.scoring_cards) == sig
        ]
        best = max(same, key=_tie_key)

    if plays == 2 and disc == 0 and (two_play := _two_play_finish(choices, state, need, best, joy)):
        best = two_play
    msg = f"出牌 {best.evaluation.hand_type}（预计 {best.evaluation.score:.0f} 分）"
    return _play_decision(best, msg)
