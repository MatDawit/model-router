import numpy as np
import pandas as pd

from benchmarks.run_why import diagnose


def test_diagnose_reports_how_far_the_climb_got():
    n = 4000
    easy = np.arange(n) < n // 2
    df = pd.DataFrame({"S": np.where(easy, 1.0, 0.0), "M": 1.0, "F": 1.0,
                       "S|total_cost": 1.0, "M|total_cost": 10.0, "F|total_cost": 100.0})
    p = {"small_fails": np.where(easy, 0.05, 0.95), "mid_fails": np.full(n, 0.05)}
    (row,) = diagnose(df, df, p, p, [0.02], taus=[0.1, 0.5, 0.99], small="S", mid="M", frontier="F")
    assert row["certified_savings"] > 0.9
    assert row["best_passing_savings"] >= row["certified_savings"]  # certification can only lose settings
    assert 0 < row["stop_rung"] < 9  # the risky settings end the climb
