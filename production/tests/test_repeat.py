import pandas as pd
import pytest

from benchmarks.run_repeat import summarize


def _results(lightgbm, finetuned):
    rows = []
    for router, values in (("lightgbm", lightgbm), ("finetuned", finetuned)):
        for seed, savings in enumerate(values, start=1):
            rows.append({"seed": seed, "router": router, "method": "certified",
                         "epsilon": 0.02, "test_savings": savings})
            # rows that must be ignored: other method and other budget
            rows.append({"seed": seed, "router": router, "method": "naive", "epsilon": 0.02, "test_savings": 0.9})
            rows.append({"seed": seed, "router": router, "method": "certified", "epsilon": 0.05, "test_savings": 0.9})
    return pd.DataFrame(rows)


def test_four_wins_out_of_five_meets_the_bar():
    s = summarize(_results([0.10] * 5, [0.15, 0.14, 0.13, 0.12, 0.08]))
    assert s["wins"] == 4 and s["confirmed"]
    assert s["mean_difference"] == pytest.approx(0.024)


def test_three_wins_does_not_meet_the_bar_and_a_tie_is_not_a_win():
    s = summarize(_results([0.10] * 5, [0.15, 0.14, 0.13, 0.10, 0.08]))
    assert s["wins"] == 3 and not s["confirmed"]


def test_too_few_repeats_cannot_confirm():
    s = summarize(_results([0.10] * 4, [0.20] * 4))
    assert s["wins"] == 4 and not s["confirmed"]
