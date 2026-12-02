"""Price-aware ranking vs the old probability cutoffs, on the same split.

    python -m benchmarks.run_price_aware --path routerbench_0shot.pkl --probs-dir why --seed 1

Uses saved predictions (no training). For each router and budget: certify on cal, then
measure once on test. Compare the savings with random mixing (random.csv).
"""

import argparse
import os

import numpy as np
import pandas as pd

from benchmarks.certify import certify_and_pick
from benchmarks.data_loaders.routerbench import load_routerbench, make_labels
from benchmarks.data_loaders.splits import add_split_column
from benchmarks.pareto import evaluate_routing, route
from benchmarks.price_aware import apply_price_aware, certify_price_aware, fit_cost_model
from benchmarks.run_guarantee import TAUS


def compare(train, cal, test, p_cal, p_test, epsilons, alpha=0.05):
    """One row per budget and method (old = probability cutoffs, price_aware = best X%)."""
    cost_model = fit_cost_model(train)
    rows = []
    for eps in epsilons:
        old = certify_and_pick(cal, p_cal["small_fails"], p_cal["mid_fails"], TAUS, TAUS, epsilon=eps, alpha=alpha)
        new = certify_price_aware(cal, p_cal["small_fails"], p_cal["mid_fails"], cost_model, epsilon=eps, alpha=alpha)
        if old is not None:
            tier = route(p_test["small_fails"], p_test["mid_fails"], old["tau_small"], old["tau_mid"])
            rows.append({"method": "old", "epsilon": eps, **evaluate_routing(test, tier)})
        if new is not None:
            tier = apply_price_aware(test, p_test["small_fails"], p_test["mid_fails"], cost_model,
                                     new["tau_small"], new["tau_mid"])
            rows.append({"method": "price_aware", "epsilon": eps, **evaluate_routing(test, tier)})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", required=True)
    parser.add_argument("--probs-dir", required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epsilons", type=float, nargs="+", default=[0.01, 0.02, 0.03, 0.05])
    parser.add_argument("--out", default="price_aware.csv")
    args = parser.parse_args()

    data = add_split_column(make_labels(load_routerbench(args.path)), seed=args.seed)
    train, cal, test = (data[data["split"] == s] for s in ("train", "cal", "test"))
    tables = []
    for router in ("lightgbm", "finetuned"):
        saved = np.load(os.path.join(args.probs_dir, f"probs_{router}_seed{args.seed}.npz"))
        p_cal = {t: saved[f"cal_{t}"] for t in ("small_fails", "mid_fails")}
        p_test = {t: saved[f"test_{t}"] for t in ("small_fails", "mid_fails")}
        tables.append(compare(train, cal, test, p_cal, p_test, args.epsilons).assign(router=router))
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(args.out, index=False)
    print(f"\n== Price-aware vs old, certified, test pile (seed {args.seed}) ==")
    print(table[["router", "method", "epsilon", "savings", "quality_drop", "pct_small", "pct_mid"]]
          .round(4).sort_values(["epsilon", "router", "method"]).to_string(index=False))


if __name__ == "__main__":
    main()
