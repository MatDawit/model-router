"""Why does one router get more GUARANTEED savings than another?

    python -m benchmarks.run_why --path routerbench_0shot.pkl --out-dir why      (GPU)

Trains both routers on one split, saves their predictions, and compares them:
  stop_rung            where the safest-first climb stopped (later = further up the list)
  blocked              settings that pass on their own but sit after the stop
  certified_savings    best savings the guarantee allows (cal)
  best_passing_savings best savings among ALL settings that pass on their own (cal).
                       Diagnosis only: picking this way carries no guarantee.
  naive_savings        best savings at the same measured loss, no safety margin (cal)

How to read it: if best_passing_savings is similar for both routers but certified_savings
differs, the ORDER of the list explains the gain. If best_passing_savings differs too,
the router offers better CHOICES, whatever the order.
"""

import argparse
import os

import numpy as np
import pandas as pd

from benchmarks.certify import ladder_report
from benchmarks.pareto import best_under_budget, evaluate_routing, route, sweep_grid
from benchmarks.run_guarantee import TARGETS, TAUS
from benchmarks.run_repeat import train_both


def diagnose(cal, test, p_cal, p_test, epsilons, alpha=0.05, taus=TAUS, **models):
    """One row per quality budget, describing how far the climb got and what it left behind."""
    p_small, p_mid = p_cal["small_fails"], p_cal["mid_fails"]
    curve = sweep_grid(cal, p_small, p_mid, taus, taus, **models)
    rows = []
    for eps in epsilons:
        ladder = pd.DataFrame(ladder_report(cal, p_small, p_mid, taus, taus, epsilon=eps, alpha=alpha, **models))
        certified = ladder[ladder["reached"] & ladder["passes_alone"]]
        passing = ladder[ladder["passes_alone"]]
        failed = ladder[~ladder["passes_alone"]]
        row = {
            "epsilon": eps,
            "stop_rung": int(failed["rung"].iloc[0]) if len(failed) else len(ladder),
            "blocked": int((passing["reached"] == False).sum()),  # noqa: E712
            "certified_savings": float(certified["savings"].max()) if len(certified) else 0.0,
            "best_passing_savings": float(passing["savings"].max()) if len(passing) else 0.0,
            "naive_savings": float(best_under_budget(curve, eps)["savings"]),
            "certified_test_savings": 0.0,
        }
        if len(certified):
            best = certified.loc[certified["savings"].idxmax()]
            tier = route(p_test["small_fails"], p_test["mid_fails"], best["tau_small"], best["tau_mid"])
            row["certified_test_savings"] = evaluate_routing(test, tier, **models)["savings"]
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", required=True, help="path to routerbench_0shot.pkl")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epsilons", type=float, nargs="+", default=[0.01, 0.02, 0.03])
    parser.add_argument("--out-dir", default="why_results")
    args = parser.parse_args()

    from benchmarks.data_loaders.routerbench import load_routerbench, make_labels
    from benchmarks.data_loaders.splits import add_split_column
    from core.router.features.dense import embed, load_encoder

    os.makedirs(args.out_dir, exist_ok=True)
    labelled = make_labels(load_routerbench(args.path))
    encoder = load_encoder()
    dense = embed(add_split_column(labelled)["prompt"].tolist(), encoder, show_progress=True)
    cal, test, preds = train_both(labelled, dense, encoder, args.seed)

    rows = []
    for router, (p_cal, p_test) in preds.items():
        np.savez(os.path.join(args.out_dir, f"probs_{router}_seed{args.seed}.npz"),
                 **{f"cal_{t}": p_cal[t] for t in TARGETS}, **{f"test_{t}": p_test[t] for t in TARGETS})
        rows += [{"router": router, **r} for r in diagnose(cal, test, p_cal, p_test, args.epsilons)]

    table = pd.DataFrame(rows).sort_values(["epsilon", "router"])
    table.to_csv(os.path.join(args.out_dir, f"why_seed{args.seed}.csv"), index=False)
    print(f"\n== Why do the savings differ? (seed {args.seed}) ==")
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
