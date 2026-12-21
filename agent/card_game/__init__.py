# Derived from Gloaming02/silverpalace-auto (MIT License, Copyright (c) 2026 Gloaming02)
"""Card game (竞秘 · 红藤秘弈) pure scoring, advise, market, recognition, and runner modules."""

from agent.card_game.advise import (
    KnowerState,
    MatchState,
    TurnDecision,
    choose_turn_action,
    evaluate_with_state,
)
from agent.card_game.cards_db import CardMeta, get_card_meta, is_destiny_card, load_cards_db
from agent.card_game.market import ShopDecision, ShopOffer, decide_shop_purchase
from agent.card_game.recog import (
    CardSlot,
    RecognizedCard,
    SuitResult,
    classify_card_suit,
    classify_suit_patch,
    detect_card_slots,
    recognize_hand_with_ocr,
)
from agent.card_game.runner import CardGameRunner, CardRunResult
from agent.card_game.scoring import (
    Card,
    HandEvaluation,
    PlayRecommendation,
    classify_hand,
    evaluate_hand,
    parse_hand,
    select_safe_settlement_action,
    solve_best_plays,
)

__all__ = [
    "Card",
    "CardGameRunner",
    "CardMeta",
    "CardRunResult",
    "CardSlot",
    "HandEvaluation",
    "KnowerState",
    "MatchState",
    "PlayRecommendation",
    "RecognizedCard",
    "ShopDecision",
    "ShopOffer",
    "SuitResult",
    "TurnDecision",
    "choose_turn_action",
    "classify_card_suit",
    "classify_hand",
    "classify_suit_patch",
    "decide_shop_purchase",
    "detect_card_slots",
    "evaluate_hand",
    "evaluate_with_state",
    "get_card_meta",
    "is_destiny_card",
    "load_cards_db",
    "parse_hand",
    "recognize_hand_with_ocr",
    "select_safe_settlement_action",
    "solve_best_plays",
]
