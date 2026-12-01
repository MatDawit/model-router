import pandas as pd
import pytest

from benchmarks.run_price_check import price_profile


def _df():
    return pd.DataFrame({"F|total_cost": [1.0, 1.0, 10.0, 10.0]})


def test_moving_the_cheap_questions_gives_a_ratio_below_one():
    p = price_profile(_df(), [0, 1, 2, 2], frontier="F")
    assert p["pct_moved"] == pytest.approx(0.5)
    assert p["cost_ratio"] == pytest.approx(1.0 / 5.5)  # moved average 1.0, overall average 5.5


def test_moving_the_pricey_questions_gives_a_ratio_above_one():
    assert price_profile(_df(), [2, 2, 0, 0], frontier="F")["cost_ratio"] == pytest.approx(10.0 / 5.5)


def test_moving_nothing_gives_no_ratio():
    p = price_profile(_df(), [2, 2, 2, 2], frontier="F")
    assert p["pct_moved"] == 0 and p["cost_ratio"] != p["cost_ratio"]  # nan
