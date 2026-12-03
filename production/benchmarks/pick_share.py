"""Choose the novelty-guard flag share WITHOUT looking at the grading subjects.

Rule, written before the run (2026-12-02):
  1. Split the held-out subjects by name: sorted, alternating. Even positions = set A (choose), odd = set B (grade).
  2. On set A, certified method only, for each flag share:
       - reject it if it loses more than `max_loss` of savings on seen questions (mean id_savings, guard off minus guard on)
       - otherwise count the unseen subjects over budget
  3. Pick the share with the fewest over budget; ties go to the smallest share.
  4. Report that share, 5%, and no guard on set B only.
"""

import pandas as pd


def split_subjects(names):
    ordered = sorted(set(names))
    return ordered[0::2], ordered[1::2]


def choose_share(table, set_a, max_loss=0.02):
    """Return (chosen share or None, a table of every share on set A)."""
    a = table[(table["method"] == "certified") & table["held_out"].isin(set_a)]
    base = a[a["flag_share"] == 0.0]["id_savings"].mean()
    rows = []
    for share, g in a[a["flag_share"] > 0.0].groupby("flag_share"):
        rows.append({"flag_share": share, "over_budget": int((~g["ood_within_budget"]).sum()),
                     "seen_savings_lost": float(base - g["id_savings"].mean())})
    summary = pd.DataFrame(rows)
    ok = summary[summary["seen_savings_lost"] <= max_loss]
    if ok.empty:
        return None, summary
    best = ok.sort_values(["over_budget", "flag_share"]).iloc[0]
    return float(best["flag_share"]), summary


def grade(table, set_b, shares):
    """Certified results on set B for each share (0.0 = no guard)."""
    b = table[(table["method"] == "certified") & table["held_out"].isin(set_b) & table["flag_share"].isin(shares)]
    return (b.groupby("flag_share")
             .agg(over_budget=("ood_within_budget", lambda s: int((~s).sum())),
                  seen_savings=("id_savings", "mean"), unseen_savings=("ood_savings", "mean"))
             .reset_index())
