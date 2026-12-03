"""Train the router on the pilot's own labels and compare with random mixing (cost = tokens).

    python -m benchmarks.run_pilot_analyze --raw pilot_raw.jsonl --n 300 --seed 1     (use Colab; PyTorch + LightGBM)
"""

import argparse

import numpy as np
import pandas as pd

from benchmarks.certify import certify_and_pick
from benchmarks.pareto import best_under_budget, evaluate_routing, route, sweep_grid
from benchmarks.pilot import MODELS
from benchmarks.random_baseline import random_mix_table
from benchmarks.run_guarantee import TAUS

M = {"small": MODELS["small"], "mid": MODELS["mid"], "frontier": MODELS["top"]}


def model_summary(df):
    """Accuracy and average tokens per model: do the three tiers differ at all?"""
    rows = [{"tier": t, "model": m, "accuracy": df[m].mean(), "mean_compute_cost": df[f"{m}|total_cost"].mean()}
            for t, m in M.items()]
    return pd.DataFrame(rows)


def compare(cal, test, p_cal, p_test, epsilons, alpha=0.05, seed=1):
    """Router vs random mixing on the test pile, certified AND naive. Savings are in compute cost.

    certified = with the 95% bound (needs many calibration rows); naive = best cutoff on cal, no bound.
    """
    rows = []
    curve = sweep_grid(cal, p_cal["small_fails"], p_cal["mid_fails"], TAUS, TAUS, **M)
    for eps in epsilons:
        pick = certify_and_pick(cal, p_cal["small_fails"], p_cal["mid_fails"], TAUS, TAUS,
                                epsilon=eps, alpha=alpha, **M)
        naive = best_under_budget(curve, eps)
        for who, cut in (("router_certified", None if pick is None else (pick["tau_small"], pick["tau_mid"])),
                         ("router_naive", (naive["tau_small"], naive["tau_mid"]))):
            if cut is None:
                rows.append({"who": who, "epsilon": eps, "test_savings": 0.0, "test_drop": 0.0, "note": "nothing certified"})
                continue
            res = evaluate_routing(test, route(p_test["small_fails"], p_test["mid_fails"], *cut), **M)
            rows.append({"who": who, "epsilon": eps, "test_savings": res["savings"],
                         "test_drop": res["quality_drop"], "note": ""})
    rnd = random_mix_table(cal, test, epsilons, alpha=alpha, seed=seed, cheap=M["mid"], frontier=M["frontier"])
    for r in rnd.itertuples():
        rows.append({"who": f"random_{r.method}", "epsilon": r.epsilon, "test_savings": r.test_savings,
                     "test_drop": r.test_quality_drop, "note": ""})
    return pd.DataFrame(rows)


def auc_report(test, p_test):
    """How well the router ranks failures on the test pile (0.5 = no better than chance)."""
    from sklearn.metrics import roc_auc_score

    out = {}
    for target in ("small_fails", "mid_fails"):
        y = test[target].to_numpy()
        out[target] = float(roc_auc_score(y, p_test[target])) if 0 < y.sum() < len(y) else float("nan")
    return out


def main():
    from benchmarks.data_loaders.routerbench import make_labels
    from benchmarks.data_loaders.splits import add_split_column
    from benchmarks.pilot import load_questions, to_frame
    from core.router.features.dense import embed, load_encoder
    from core.router.features.hybrid import HybridFeatures
    from core.router.models.lgbm import LGBMRouter
    from huggingface_hub import hf_hub_download

    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True)
    parser.add_argument("--n", type=int, required=True, help="the same --n and --seed used when collecting")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epsilons", type=float, nargs="+", default=[0.02, 0.05, 0.1])
    parser.add_argument("--out", default="pilot_results.csv")
    args = parser.parse_args()

    path = hf_hub_download(repo_id="cais/mmlu", filename="all/test-00000-of-00001.parquet", repo_type="dataset")
    df = to_frame(load_questions(path, args.n, args.seed), args.raw)
    print(f"{len(df)} questions answered by all three models")
    print(model_summary(df).round(3).to_string(index=False))
    data = add_split_column(make_labels(df, **M), seed=args.seed)
    print("failure rates: small %.3f, mid %.3f" % (data["small_fails"].mean(), data["mid_fails"].mean()))
    train, cal, test = (data[data["split"] == s] for s in ("train", "cal", "test"))
    print("rows: train %d, cal %d, test %d" % (len(train), len(cal), len(test)))

    encoder = load_encoder()
    dense = embed(data["prompt"].tolist(), encoder)
    feats = HybridFeatures(encoder).fit(train["prompt"].tolist())
    x = {k: feats.transform(v["prompt"].tolist(), dense=dense[v.index]) for k, v in
         (("train", train), ("cal", cal), ("test", test))}
    p = {k: {} for k in ("cal", "test")}
    for target in ("small_fails", "mid_fails"):
        model = LGBMRouter().fit(x["train"], train[target].values)
        for k in p:
            p[k][target] = model.predict_proba(x[k])
    auc = auc_report(test, p["test"])
    print("test AUC (0.5 = chance): small %.3f, mid %.3f; test failures: small %d, mid %d" % (
        auc["small_fails"], auc["mid_fails"], test["small_fails"].sum(), test["mid_fails"].sum()))
    table = compare(cal, test, p["cal"], p["test"], args.epsilons, seed=args.seed)
    print("\n== Pilot, certified, test pile (savings measured in compute cost = tokens x active parameters) ==")
    print(table.round(4).to_string(index=False))
    table.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
