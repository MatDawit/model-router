"""Price-aware ranking: spend the quality budget where each unit of risk saves the most money.

A real router cannot see a question's true cost before calling a model, so the money
saved is ESTIMATED from the prompt's length, with a line fitted on the train pile only.
"""

import numpy as np

from benchmarks.data_loaders.routerbench import FRONTIER, MID, SMALL

MIN_SAVING = 1e-6  # floor so a question that saves ~nothing gets a huge (not infinite) score


def prompt_length(df):
    """Characters in each prompt: the one price clue a router has before any model runs."""
    return df["prompt"].astype(str).str.len().to_numpy(dtype=float)


def fit_cost_model(train, models=(SMALL, MID, FRONTIER)):
    """One straight line per model: cost ~ a * prompt_length + b. Uses train rows only."""
    x = prompt_length(train)
    return {m: np.polyfit(x, train[f"{m}|total_cost"].to_numpy(dtype=float), 1) for m in models}


def estimate_savings(df, cost_model, cheap_model, frontier=FRONTIER):
    """Estimated dollars saved per question by using `cheap_model` instead of the frontier."""
    x = prompt_length(df)
    saved = np.polyval(cost_model[frontier], x) - np.polyval(cost_model[cheap_model], x)
    return np.maximum(saved, MIN_SAVING)


def price_aware_score(p_fail, est_saving):
    """Rank score for moving a question to a cheaper tier. LOWER score = move it first.

    p_fail     : the router's predicted chance the cheaper tier fails (0 to 1), per question
    est_saving : estimated dollars saved by moving it (always > 0), per question
    """
    return np.asarray(p_fail, dtype=float) / np.asarray(est_saving, dtype=float)


SHARES = np.round(np.arange(0.05, 1.001, 0.05), 2)  # "move the best X%", fixed in advance


def certify_price_aware(cal, p_small, p_mid, cost_model, epsilon=0.02, alpha=0.05):
    """Certify "move the best X% by risk-per-dollar" cutoffs on `cal`; return the best one.

    Same safety climb as certify.py. Rungs are ordered by PREDICTED risk only (no outcomes).
    Returns the cutoffs as score values (so they can be applied to new data) plus cal results.
    """
    from benchmarks.pareto import evaluate_routing, route, routing_losses
    from core.router.conformal import empirical_bernstein_upper_bound, fixed_sequence_certify

    p_small, p_mid = np.asarray(p_small, dtype=float), np.asarray(p_mid, dtype=float)
    s_small = price_aware_score(p_small, estimate_savings(cal, cost_model, SMALL))
    s_mid = price_aware_score(p_mid, estimate_savings(cal, cost_model, MID))

    rungs = []
    for x_small in SHARES:
        for x_mid in SHARES:
            tau = (float(np.quantile(s_small, x_small)), float(np.quantile(s_mid, x_mid)))
            tier = route(s_small, s_mid, *tau)
            risk = np.where(tier == 0, p_small, np.where(tier == 1, p_mid, 0.0)).mean()
            rungs.append((float(risk), tau, tier))
    rungs.sort(key=lambda r: r[0])

    losses = [routing_losses(cal, tier) for _, _, tier in rungs]
    certified = fixed_sequence_certify(losses, epsilon=epsilon, alpha=alpha)
    if not certified:
        return None
    results = [evaluate_routing(cal, rungs[i][2]) for i in certified]
    k = max(range(len(certified)), key=lambda j: results[j]["savings"])
    i = certified[k]
    return {"tau_small": rungs[i][1][0], "tau_mid": rungs[i][1][1],
            "upper_bound": empirical_bernstein_upper_bound(losses[i], alpha=alpha), **results[k]}


def apply_price_aware(df, p_small, p_mid, cost_model, tau_small, tau_mid):
    """Route new data with cutoffs found on the cal pile (scores, not percentages)."""
    from benchmarks.pareto import route

    s_small = price_aware_score(p_small, estimate_savings(df, cost_model, SMALL))
    s_mid = price_aware_score(p_mid, estimate_savings(df, cost_model, MID))
    return route(s_small, s_mid, tau_small, tau_mid)
