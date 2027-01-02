import pytest

from agent.core.daily_status import pass_report, reputation_report, training_report, weekly_report


@pytest.mark.parametrize(
    ("text", "reserve", "single", "double"),
    [("64/240", 30, 1, 0), ("82／240", 0, 2, 1), ("0/240", 120, 0, 0), ("240/240", 60, 6, 3)],
)
def test_training_report(text, reserve, single, double):
    result = training_report(text, reserve)
    assert f"30 点可刷 {single} 次" in result
    assert f"60 点可刷 {double} 次" in result


@pytest.mark.parametrize(
    ("text", "reserve"),
    [("64", 0), ("64/300", 0), ("241/240", 0), ("64/240", False), ("64/240", -30)],
)
def test_invalid_training(text, reserve):
    with pytest.raises(ValueError):
        training_report(text, reserve)


def test_reputation_progress():
    assert "还差 3455 点" in reputation_report("43", "1770/5225", "已领取")
    assert "未达到该等级" in reputation_report("43", "1770/5225", "未达到该等级")


@pytest.mark.parametrize(
    ("level", "xp", "status"),
    [("43", "1/2", "领取"), ("", "1/2", "已领取"), ("43", "5/2", "已领取")],
)
def test_invalid_reputation(level, xp, status):
    with pytest.raises(ValueError):
        reputation_report(level, xp, status)


@pytest.mark.parametrize(
    ("left", "energy", "reserve", "count"),
    [(3, 240, 0, 3), (1, 240, 30, 1), (0, 240, 0, 0), (3, 70, 30, 0), (3, 60, 0, 1)],
)
def test_weekly_limits(left, energy, reserve, count):
    message = weekly_report(
        "永恒与瞬息",
        "永恒与瞬息·三阶",
        f"本周可收取奖励次数：{left}/3",
        f"{energy}/240",
        "60",
        reserve,
    )
    assert f"预计可领 {count} 次" in message


@pytest.mark.parametrize(
    ("tier", "counter", "cost"),
    [
        ("永恒与瞬息·三阶", "本周可收取奖励次数：3/3", "60"),
        ("告别与焚毁·三阶", "本周可收取奖励次数：4/3", "60"),
        ("告别与焚毁·三阶", "3/3", "60"),
        ("告别与焚毁·三阶", "本周可收取奖励次数：3/3", "30"),
    ],
)
def test_weekly_rejects_conflicts(tier, counter, cost):
    with pytest.raises(ValueError):
        weekly_report("告别与焚毁", tier, counter, "70/240", cost, 0)


def test_pass_weekly_cap():
    assert "剩余额度 0 点" in pass_report("行录", "28", "0/1000", "本周经验上限：12000/12000", "28")


@pytest.mark.parametrize(
    ("xp", "weekly", "first"),
    [
        ("1000/1000", "本周经验上限：0/12000", "28"),
        ("0/1000", "本周经验上限：12001/12000", "28"),
        ("0/1000", "0/12000", "28"),
        ("0/1000", "本周经验上限：0/12000", "27"),
    ],
)
def test_pass_invalid_progress(xp, weekly, first):
    with pytest.raises(ValueError):
        pass_report("行录", "28", xp, weekly, first)


def test_training_estimates_cap_rounds_and_spend_independently():
    message = training_report("200/240", 30, 90, 2)
    assert "30 点可刷 2 次，消耗 60 点，剩余 140 点" in message
    assert "60 点可刷 1 次，消耗 60 点，剩余 140 点" in message


@pytest.mark.parametrize(("budget", "rounds"), [(30, True), (0, 8), (300, 3), (30, 9), (False, 1)])
def test_invalid_estimate_options(budget, rounds):
    with pytest.raises(ValueError):
        training_report("200/240", 0, budget, rounds)
