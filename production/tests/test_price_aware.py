import numpy as np
import pandas as pd

from benchmarks.data_loaders.routerbench import FRONTIER, MID, SMALL
from benchmarks.price_aware import MIN_SAVING, estimate_savings, fit_cost_model, price_aware_score


def _train():
    lengths = np.arange(10, 110, 10)
    return pd.DataFrame({
        "prompt": ["x" * n for n in lengths],
        f"{SMALL}|total_cost": lengths * 0.001,
        f"{MID}|total_cost": lengths * 0.01,
        f"{FRONTIER}|total_cost": lengths * 0.1,
    })


def test_cost_model_recovers_a_straight_line_and_longer_prompts_save_more():
    train = _train()
    saved = estimate_savings(pd.DataFrame({"prompt": ["x" * 20, "x" * 200]}), fit_cost_model(train), MID)
    assert np.isclose(saved[0], 20 * 0.09) and np.isclose(saved[1], 200 * 0.09)


def test_saving_is_never_below_the_floor():
    train = _train()
    model = fit_cost_model(train)
    assert (estimate_savings(pd.DataFrame({"prompt": [""]}), model, MID) >= MIN_SAVING).all()


def test_score_is_risk_per_dollar_lower_means_move_first():
    score = price_aware_score([0.2, 0.2, 0.4], [0.10, 0.01, 0.10])
    assert np.allclose(score, [2.0, 20.0, 4.0])
    assert score[0] < score[2] < score[1]


def test_certify_price_aware_stays_within_budget_and_saves_money():
    from benchmarks.price_aware import apply_price_aware, certify_price_aware

    rng = np.random.default_rng(0)
    n = 4000
    lengths = rng.integers(20, 400, n)
    easy = rng.random(n) < 0.5  # on easy questions the cheap models match the frontier
    df = pd.DataFrame({
        "prompt": ["x" * int(k) for k in lengths],
        SMALL: np.where(easy, 1.0, 0.0), MID: np.where(easy, 1.0, 0.5), FRONTIER: np.ones(n),
        f"{SMALL}|total_cost": lengths * 0.001, f"{MID}|total_cost": lengths * 0.01,
        f"{FRONTIER}|total_cost": lengths * 0.1,
    })
    p = np.where(easy, 0.1, 0.9) + rng.normal(0, 0.02, n)
    model = fit_cost_model(df)
    pick = certify_price_aware(df, p, p, model, epsilon=0.02)
    assert pick is not None and pick["savings"] > 0.2
    tier = apply_price_aware(df, p, p, model, pick["tau_small"], pick["tau_mid"])
    assert (df[FRONTIER].mean() - np.where(tier == 2, df[FRONTIER], np.where(tier == 1, df[MID], df[SMALL])).mean()) <= 0.02
