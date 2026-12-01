"""The floor every router must beat: send a RANDOM share of prompts to the cheaper model.

    python -m benchmarks.random_baseline --path routerbench_0shot.pkl --out random.csv

No training. For the same splits as run_repeat.py it reports:
  naive      : the share whose measured cal loss equals the budget, no safety margin
  certified  : the largest share that passes the same safety-margin climb as the router
Only the mid model is mixed with the frontier: it loses far less quality per dollar saved
than the small model.
"""

import argparse

import numpy as np
import pandas as pd

from benchmarks.data_loaders.routerbench import FRONTIER, MID, load_routerbench, make_labels
from benchmarks.data_loaders.splits import add_split_column
from core.router.conformal import fixed_sequence_certify

SHARES = np.round(np.arange(0.01, 1.001, 0.01), 2)  # safest (smallest share) first, fixed in advance


def random_mix_table(cal, test, epsilons, alpha=0.05, seed=0, cheap=MID, frontier=FRONTIER):
    """One naive and one certified row per budget."""
    cal_loss = (cal[frontier] - cal[cheap]).to_numpy(dtype=float)
    coin = np.random.default_rng(seed).random(len(cal))  # one random draw per prompt
    ladder = [np.where(coin < share, cal_loss, 0.0) for share in SHARES]

    def expected(df, share):
        """Average (savings, quality drop) of random routing: exact, no extra luck."""
        full = df[f"{frontier}|total_cost"].sum()
        saved = full - df[f"{cheap}|total_cost"].sum()
        return float(share * saved / full), float(share * (df[frontier] - df[cheap]).mean())

    rows = []
    for eps in epsilons:
        mean_loss = cal_loss.mean()
        naive = 1.0 if mean_loss <= 0 else min(1.0, eps / mean_loss)
        certified = fixed_sequence_certify(ladder, epsilon=eps, alpha=alpha)
        for method, share in (("naive", naive), ("certified", SHARES[certified[-1]] if certified else 0.0)):
            test_savings, test_drop = expected(test, share)
            rows.append({"router": "random_mix", "method": method, "epsilon": eps, "share": float(share),
                         "cal_savings": expected(cal, share)[0], "test_savings": test_savings,
                         "test_quality_drop": test_drop, "within_budget": test_drop <= eps + 1e-9})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", required=True, help="path to routerbench_0shot.pkl")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--epsilons", type=float, nargs="+", default=[0.01, 0.02, 0.03, 0.05])
    parser.add_argument("--out", default="random.csv")
    args = parser.parse_args()

    labelled = make_labels(load_routerbench(args.path))
    tables = []
    for seed in args.seeds:
        data = add_split_column(labelled, seed=seed)
        cal, test = (data[data["split"] == s] for s in ("cal", "test"))
        tables.append(random_mix_table(cal, test, args.epsilons, seed=seed).assign(seed=seed))
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(args.out, index=False)
    print("\n== Random mixing, averaged over seeds ==")
    print(table.groupby(["method", "epsilon"])[["share", "test_savings", "test_quality_drop"]].mean().round(4))


if __name__ == "__main__":
    main()
