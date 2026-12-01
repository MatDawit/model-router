"""Is the fine-tuned router's gain real? Repeat the comparison on several random splits.

    python -m benchmarks.run_repeat --path routerbench_0shot.pkl --out-dir repeat      (GPU)
    python -m benchmarks.run_repeat --summarize-only --out-dir repeat                  (no GPU)

For each seed: new train/cal/test split, train BOTH routers on the same train pile, give
both the same exam (paired comparison). Each seed is saved to its own CSV, so a lost
machine only costs the seed that was running.

Success bar, fixed before running: the fine-tuned router's CERTIFIED test savings at
epsilon 0.02 beats LightGBM's in at least 4 of 5 repeats.
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd

HEADLINE_EPSILON = 0.02
NEEDED_WINS, NEEDED_REPEATS = 4, 5


def summarize(results):
    """Compare the two routers seed by seed on the headline number."""
    head = results[(results["method"] == "certified") & np.isclose(results["epsilon"], HEADLINE_EPSILON)]
    wide = head.pivot(index="seed", columns="router", values="test_savings")
    difference = wide["finetuned"] - wide["lightgbm"]
    wins = int((difference > 0).sum())  # a tie is not a win
    return {
        "per_seed": wide.assign(difference=difference),
        "repeats": len(difference),
        "wins": wins,
        "mean_difference": float(difference.mean()),
        "smallest_difference": float(difference.min()),
        "largest_difference": float(difference.max()),
        "confirmed": len(difference) >= NEEDED_REPEATS and wins >= NEEDED_WINS,
    }


def train_both(labelled, dense, encoder, seed):
    """Split with `seed`, train both routers on the train pile, predict cal and test.

    Returns (cal, test, preds) where preds[router] = (p_cal, p_test) dicts keyed by target.
    """
    import torch

    from benchmarks.data_loaders.splits import add_split_column
    from benchmarks.run_guarantee import TARGETS
    from core.router.features.hybrid import HybridFeatures
    from core.router.models.finetuned import FineTunedRouter
    from core.router.models.lgbm import LGBMRouter

    data = add_split_column(labelled, seed=seed)  # row order is the same for every seed
    train, cal, test = (data[data["split"] == s] for s in ("train", "cal", "test"))
    preds = {}

    # LightGBM on frozen embeddings + structural features
    feats = HybridFeatures(encoder).fit(train["prompt"].tolist())
    x = {name: feats.transform(part["prompt"].tolist(), dense=dense[part.index])
         for name, part in (("train", train), ("cal", cal), ("test", test))}
    p_cal, p_test = {}, {}
    for target in TARGETS:
        model = LGBMRouter(seed=seed).fit(x["train"], train[target].values)
        p_cal[target], p_test[target] = model.predict_proba(x["cal"]), model.predict_proba(x["test"])
    preds["lightgbm"] = (p_cal, p_test)

    # Fine-tuned encoder, same train pile
    tuned = FineTunedRouter(seed=seed).fit(train["prompt"].tolist(), train[list(TARGETS)].values)
    cal_arr, test_arr = (tuned.predict_proba(part["prompt"].tolist()) for part in (cal, test))
    preds["finetuned"] = ({t: cal_arr[:, j] for j, t in enumerate(TARGETS)},
                          {t: test_arr[:, j] for j, t in enumerate(TARGETS)})
    del tuned
    torch.cuda.empty_cache()
    return cal, test, preds


def run_one_seed(labelled, dense, encoder, seed, epsilons, alpha):
    """Train and grade both routers on the split defined by `seed`."""
    from benchmarks.metrics import per_group_auc, weighted_mean_auc
    from benchmarks.run_guarantee import TARGETS, guarantee_table

    cal, test, preds = train_both(labelled, dense, encoder, seed)
    tables = []
    for router, (p_cal, p_test) in preds.items():
        table = guarantee_table(cal, test, p_cal, p_test, epsilons, alpha)
        for target in TARGETS:
            groups = per_group_auc(cal["eval_name"], cal[target], p_cal[target])
            table[f"within_auc_{target}"] = weighted_mean_auc(groups)
        tables.append(table.assign(seed=seed, router=router))
    return pd.concat(tables, ignore_index=True)


def _report(out_dir):
    files = sorted(glob.glob(os.path.join(out_dir, "seed_*.csv")))
    if not files:
        raise SystemExit(f"no seed_*.csv files in {out_dir}")
    results = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    s = summarize(results)
    print(f"\n== Certified test savings at epsilon {HEADLINE_EPSILON}, one row per seed ==")
    print(s["per_seed"].round(4).to_string())
    print(f"\nfine-tuned beat LightGBM in {s['wins']} of {s['repeats']} repeats")
    print(f"difference: mean {s['mean_difference']:.4f}, smallest {s['smallest_difference']:.4f}, "
          f"largest {s['largest_difference']:.4f}")
    print(f"bar ({NEEDED_WINS} of {NEEDED_REPEATS}) met: {s['confirmed']}")

    keys = ["router", "method", "epsilon"]
    print("\n== All budgets, averaged over seeds ==")
    print(results.groupby(keys).agg(mean_savings=("test_savings", "mean"), min_savings=("test_savings", "min"),
                                    max_savings=("test_savings", "max"), within_budget=("within_budget", "sum"),
                                    runs=("seed", "count")).round(4).to_string())
    print("\n== Within-benchmark AUC (cal), averaged over seeds ==")
    print(results.groupby("router")[["within_auc_small_fails", "within_auc_mid_fails"]].mean().round(4).to_string())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", help="path to routerbench_0shot.pkl")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--epsilons", type=float, nargs="+", default=[0.01, 0.02, 0.03, 0.05])
    parser.add_argument("--alpha", type=float, default=0.05, help="1 - confidence (0.05 = 95%%)")
    parser.add_argument("--out-dir", default="repeat_results")
    parser.add_argument("--summarize-only", action="store_true", help="just report the saved seeds")
    args = parser.parse_args()

    if not args.summarize_only:
        if not args.path:
            parser.error("--path is required unless --summarize-only is given")
        from benchmarks.data_loaders.routerbench import load_routerbench, make_labels
        from benchmarks.data_loaders.splits import add_split_column
        from core.router.features.dense import embed, load_encoder

        os.makedirs(args.out_dir, exist_ok=True)
        labelled = make_labels(load_routerbench(args.path))
        encoder = load_encoder()
        dense = embed(add_split_column(labelled)["prompt"].tolist(), encoder, show_progress=True)
        for seed in args.seeds:
            target = os.path.join(args.out_dir, f"seed_{seed}.csv")
            if os.path.exists(target):
                print(f"seed {seed}: already saved, skipping")
                continue
            print(f"\n######## seed {seed} ########")
            run_one_seed(labelled, dense, encoder, seed, args.epsilons, args.alpha).to_csv(target, index=False)
            print(f"seed {seed} saved to {target}")

    _report(args.out_dir)


if __name__ == "__main__":
    main()
