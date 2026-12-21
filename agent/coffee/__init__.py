# Derived from Gloaming02/silverpalace-auto (MIT License, Copyright (c) 2026 Gloaming02)
"""Coffee shop automation package for Silver Palace."""

from __future__ import annotations

from agent.coffee.matcher import (
    DEFAULT_UI_NPZ_PATH,
    FAST_CUPS,
    FAST_LEVEL_INDEX,
    REFILL_CANCEL_COORD_1080P,
    detect_levels,
    detect_order_items,
    detect_selected_tiles,
    is_claim_cost_red,
    is_supplement_popup,
    list_template_keys,
    load_ui_templates,
    match_template,
    score_order_tiles,
    tile_center_1080p,
)
from agent.coffee.runner import CoffeeMode, CoffeeRunSummary, CoffeeShopRunner

__all__ = [
    "DEFAULT_UI_NPZ_PATH",
    "FAST_CUPS",
    "FAST_LEVEL_INDEX",
    "REFILL_CANCEL_COORD_1080P",
    "CoffeeMode",
    "CoffeeRunSummary",
    "CoffeeShopRunner",
    "detect_levels",
    "detect_order_items",
    "detect_selected_tiles",
    "is_claim_cost_red",
    "is_supplement_popup",
    "list_template_keys",
    "load_ui_templates",
    "match_template",
    "score_order_tiles",
    "tile_center_1080p",
]
