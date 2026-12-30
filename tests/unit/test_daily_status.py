import pytest

from agent.core.daily_status import reputation_report, training_report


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
