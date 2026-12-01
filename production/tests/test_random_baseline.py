import pandas as pd
import pytest

from benchmarks.random_baseline import random_mix_table


def _world(n=4000):
    """Cheap model always scores 0.2 lower and costs a tenth as much."""
    return pd.DataFrame({"C": 0.8, "F": 1.0, "C|total_cost": 10.0, "F|total_cost": 100.0}, index=range(n))


def test_naive_share_spends_exactly_the_budget():
    t = random_mix_table(_world(), _world(), [0.02], cheap="C", frontier="F")
    naive = t[t["method"] == "naive"].iloc[0]
    assert naive["share"] == pytest.approx(0.1)  # 0.02 budget / 0.2 loss per prompt
    assert naive["test_savings"] == pytest.approx(0.09)  # 10% of prompts, each 90% cheaper


def test_the_safety_margin_makes_the_certified_share_smaller():
    t = random_mix_table(_world(), _world(), [0.02], cheap="C", frontier="F").set_index("method")
    assert 0 < t.loc["certified", "share"] < t.loc["naive", "share"]
    assert bool(t.loc["certified", "within_budget"])
