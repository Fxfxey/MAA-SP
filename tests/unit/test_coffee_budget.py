"""Spending limits, unreadable price labels, and MXU option validation."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from agent.coffee.action import CoffeeShopRunLoopAction, _resolve_options
from agent.coffee.budget import CoffeeBudget, parse_balance
from agent.coffee.schedule_ocr import make_balance_reader


@pytest.mark.parametrize(
    "balance,price,value",
    [
        ("300/300", "20", 300),
        (" １３ ／ ３００ ", "２０", 13),
        ("0/300", "20", 0),
        ("301/300", "20", None),
        ("20/240", "20", None),
        ("20", "20", None),
        ("O/300", "20", None),
        ("20/300", "120", None),
        ("20/300", "2O", None),
        ("20/300", "", None),
        ("20/300+10", "20", None),
    ],
)
def test_counter_and_price_are_indivisible(balance, price, value):
    assert parse_balance(balance, price) == value


def test_budget_protects_exact_reserve_and_does_not_start_an_extra_round():
    budget = CoffeeBudget(3, reserve=40)
    assert not budget.affordable(59)
    assert budget.affordable(60)
    assert budget.stop_after_claim(1, 60)
    assert budget.stop_after_claim(1, 80) is None
    assert budget.stop_after_claim(3, 300)
    assert CoffeeBudget(None, 40).stop_after_claim(15, 60)
    assert CoffeeBudget(None).stop_after_claim(15, 100) is None


@pytest.mark.parametrize("score,count", [(0.2, 1), (1.0, 2), (1.0, 0)])
def test_weak_or_multiple_ocr_candidates_are_rejected(score, count):
    def recognize(kind, params, image):
        value = "20" if image.shape[1] < 160 else "100/300"
        return SimpleNamespace(all_results=[SimpleNamespace(text=value, score=score)] * count)

    reader = make_balance_reader(SimpleNamespace(run_recognition_direct=recognize))
    assert reader(np.zeros((1080, 1920, 3), np.uint8), "menu") is None


def test_mxu_options_are_independent_and_default_to_one_claim():
    root = Path(__file__).resolve().parents[2]
    config = json.loads((root / "assets/tasks/CoffeeShop.json").read_text("utf-8"))
    options = config["option"]
    assert options["CoffeeShopClaimLimit"]["default_case"] == "One"
    assert options["CoffeeShopReserve"]["default_case"] == "None"
    limit_cases = options["CoffeeShopClaimLimit"]["cases"]
    reserve_cases = options["CoffeeShopReserve"]["cases"]
    for limit, case in zip((1, 3, 5, None), limit_cases, strict=True):
        for points, reserve in zip((0, 20, 40, 60, 100), reserve_cases, strict=True):
            data = case["pipeline_override"] | reserve["pipeline_override"]
            ctx = SimpleNamespace(get_node_data=data.get)
            args = SimpleNamespace(custom_action_param="null")
            assert _resolve_options(ctx, args) == ("fast", limit, points, 25.0, 5)
    assert _resolve_options(SimpleNamespace(get_node_data=lambda _: None), args)[1] == 1


@pytest.mark.parametrize(
    "params",
    [
        {"FastCups": True},
        {"FastCups": 0},
        {"FastCups": 16},
        {"FastCups": 1.5},
        {"MaxClaims": True},
        {"MaxClaims": 1.5},
        {"MaxClaims": -1},
        {"MaxClaims": 0},
        {"Reserve": 301},
        {"Reserve": -1},
        {"Reserve": "invalid"},
        {"Mode": "peak", "Reserve": 40},
        {"StallTimeoutSec": "nan"},
        "{",
        "[]",
    ],
)
def test_invalid_options_stop_before_sending_any_input(params):
    ctx = SimpleNamespace(tasker=SimpleNamespace(controller=object()), get_node_data=lambda _: None)
    assert not CoffeeShopRunLoopAction().run(ctx, SimpleNamespace(custom_action_param=params))


def test_cancelled_coffee_task_stops_before_capture():
    def unexpected():
        pytest.fail("取消后不应请求截图")

    ctrl = SimpleNamespace(post_screencap=unexpected)
    ctx = SimpleNamespace(
        tasker=SimpleNamespace(controller=ctrl, stopping=True), get_node_data=lambda _: None
    )
    assert not CoffeeShopRunLoopAction().run(ctx, SimpleNamespace(custom_action_param="null"))
