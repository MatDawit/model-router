"""Does a router move CHEAP or EXPENSIVE questions to cheaper models?

    python -m benchmarks.run_price_check --path routerbench_0shot.pkl --probs-dir why --seed 1

Uses the predictions saved by run_why.py (no training). For each router and budget it
applies the chosen settings to the test pile and reports:
  pct_moved    share of questions sent to a cheaper model than the frontier
  cost_ratio   average frontier cost of the MOVED questions / average over ALL questions
               (1.0 = no price preference, like random mixing; above 1 = moves pricier ones)
"""

import argparse
import os

import numpy as np
import pandas as pd

from benchmarks.certify import certify_and_pick
from benchmarks.data_loaders.routerbench import FRONTIER, load_routerbench, make_labels
from benchmarks.data_loaders.splits import add_split_column
from benchmarks.pareto import best_under_budget, evaluate_routing, route, sweep_grid
from benchmarks.run_guarantee import TAUS


def price_profile(df, tier, frontier=FRONTIER):
    """How many questions were moved, and how pricey they were compared with the average."""
    cost = df[f"{frontier}|total_cost"].to_numpy(dtype=float)
    moved = np.asarray(tier) < 2
    ratio = float(cost[moved].mean() / cost.mean()) if moved.any() else float("nan")
    return {"pct_moved": float(moved.mean()), "cost_ratio": ratio}


def check(cal, test, p_cal, p_test, epsilons, alpha=0.05):
    """Price profile of the naive and certified settings, replayed on the test pile."""
    curve = sweep_grid(cal, p_cal["small_fails"], p_cal["mid_fails"], TAUS, TAUS)
    rows = []
    for eps in epsilons:
        naive = best_under_budget(curve, eps)
        pick = certify_and_pick(cal, p_cal["small_fails"], p_cal["mid_fails"], TAUS, TAUS, epsilon=eps, alpha=alpha)
        for method, cutoffs in (("naive", (naive["tau_small"], naive["tau_mid"])),
                                ("certified", None if pick is None else (pick["tau_small"], pick["tau_mid"]))):
            if cutoffs is None:
                continue
            tier = route(p_test["small_fails"], p_test["mid_fails"], *cutoffs)
            res = evaluate_routing(test, tier)
            rows.append({"method": method, "epsilon": eps, **price_profile(test, tier),
                         "savings": res["savings"], "quality_drop": res["quality_drop"]})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", required=True, help="path to routerbench_0shot.pkl")
    parser.add_argument("--probs-dir", required=True, help="folder holding probs_<router>_seed<N>.npz")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epsilons", type=float, nargs="+", default=[0.01, 0.02, 0.03, 0.05])
    parser.add_argument("--out", default="price_check.csv")
    args = parser.parse_args()

    data = add_split_column(make_labels(load_routerbench(args.path)), seed=args.seed)
    cal, test = (data[data["split"] == s] for s in ("cal", "test"))
    tables = []
    for router in ("lightgbm", "finetuned"):
        saved = np.load(os.path.join(args.probs_dir, f"probs_{router}_seed{args.seed}.npz"))
        p_cal = {t: saved[f"cal_{t}"] for t in ("small_fails", "mid_fails")}
        p_test = {t: saved[f"test_{t}"] for t in ("small_fails", "mid_fails")}
        if len(p_cal["small_fails"]) != len(cal) or len(p_test["small_fails"]) != len(test):
            raise SystemExit(f"saved predictions for {router} do not match the split")
        tables.append(check(cal, test, p_cal, p_test, args.epsilons).assign(router=router))
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(args.out, index=False)
    print(f"\n== Price check on the test pile (seed {args.seed}) ==")
    print(table[["router", "method", "epsilon", "pct_moved", "cost_ratio", "savings", "quality_drop"]]
          .round(4).sort_values(["epsilon", "method", "router"]).to_string(index=False))
    print("\ncost_ratio 1.0 = no price preference (random mixing); above 1 = moves pricier questions.")


if __name__ == "__main__":
    main()
