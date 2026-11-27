"""Fine-tune the encoder on the TRAIN pile, then score it like every other router.

    python -m benchmarks.run_finetune --path routerbench_0shot.pkl --probs finetuned_probs.npz   (GPU)

Prints: (1) quality of the probabilities and within-benchmark AUC against the 0.60 bar,
(2) the same naive-vs-certified table as run_guarantee.py. With --probs, predictions are
saved after training and reloaded on later runs, so re-checking costs seconds, not minutes.
"""

import argparse
import os

import numpy as np
import pandas as pd

from benchmarks.data_loaders.routerbench import load_routerbench, make_labels
from benchmarks.data_loaders.splits import add_split_column
from benchmarks.metrics import auc, brier, ece, per_group_auc, weighted_mean_auc
from benchmarks.run_guarantee import TARGETS, guarantee_table

BAR = 0.60  # the within-benchmark AUC we decided counts as a real improvement


def _train_or_load(path, train, cal, test, args):
    if path and os.path.exists(path):
        saved = np.load(path)
        if len(saved["cal"]) != len(cal) or len(saved["test"]) != len(test):
            raise SystemExit(f"{path} does not match the current splits; delete it and retrain")
        print(f"Loaded saved predictions from {path} (no training)")
        return saved["cal"], saved["test"]

    from core.router.models.finetuned import FineTunedRouter

    model = FineTunedRouter(epochs=args.epochs, batch_size=args.batch_size, max_length=args.max_length)
    model.fit(train["prompt"].tolist(), train[list(TARGETS)].values)
    p_cal, p_test = (model.predict_proba(part["prompt"].tolist()) for part in (cal, test))
    if path:
        np.savez(path, cal=p_cal, test=p_test)
    return p_cal, p_test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", required=True, help="path to routerbench_0shot.pkl")
    parser.add_argument("--probs", default=None, help="file to save/reload predictions (.npz)")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=256, help="prompts are cut to this many tokens")
    parser.add_argument("--epsilons", type=float, nargs="+", default=[0.01, 0.02, 0.03, 0.05])
    parser.add_argument("--alpha", type=float, default=0.05, help="1 - confidence (0.05 = 95%%)")
    parser.add_argument("--out", default=None, help="optional CSV path for the guarantee table")
    args = parser.parse_args()

    data = add_split_column(make_labels(load_routerbench(args.path)))
    train, cal, test = (data[data["split"] == s] for s in ("train", "cal", "test"))
    p_cal_arr, p_test_arr = _train_or_load(args.probs, train, cal, test, args)
    p_cal = {t: p_cal_arr[:, j] for j, t in enumerate(TARGETS)}
    p_test = {t: p_test_arr[:, j] for j, t in enumerate(TARGETS)}

    # 1. Quality of the probabilities, and skill INSIDE each benchmark, on the calibration set.
    rows = []
    for t in TARGETS:
        within = weighted_mean_auc(per_group_auc(cal["eval_name"], cal[t], p_cal[t]))
        rows.append({"target": t, "auc": auc(cal[t].values, p_cal[t]), "brier": brier(cal[t].values, p_cal[t]),
                     "ece": ece(cal[t].values, p_cal[t]), "within_benchmark_auc": within,
                     f"meets_{BAR}_bar": within >= BAR})
    print("\n== 1. Fine-tuned encoder on the calibration set ==")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print("Earlier router (LightGBM) within-benchmark AUC: 0.524 small, 0.590 mid.")

    # 2. Same exam as the LightGBM router: cutoffs chosen on CAL, checked once on TEST.
    table = guarantee_table(cal, test, p_cal, p_test, args.epsilons, args.alpha)
    print(f"\n== 2. Cutoffs chosen on CAL, checked once on TEST (confidence {1 - args.alpha:.0%}) ==")
    print(table.round(4).to_string(index=False))
    print("Earlier router (LightGBM) at epsilon 0.02: naive test savings 0.1838, certified 0.1048.")
    if args.out:
        table.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
