import pandas as pd

from benchmarks.pick_share import choose_share, grade, split_subjects


def _row(name, share, ok, id_sav):
    return {"held_out": name, "method": "certified", "flag_share": share, "ood_within_budget": ok,
            "id_savings": id_sav, "ood_savings": 0.1}


def test_split_alternates_by_sorted_name():
    a, b = split_subjects(["d", "a", "c", "b"])
    assert a == ["a", "c"] and b == ["b", "d"]


def test_choose_share_rejects_costly_ones_and_breaks_ties_to_smallest():
    t = pd.DataFrame([
        _row("a", 0.0, False, 0.10), _row("c", 0.0, False, 0.10),
        _row("a", 0.02, True, 0.095), _row("c", 0.02, False, 0.095),     # 1 over, loses 0.5 pt
        _row("a", 0.05, True, 0.09), _row("c", 0.05, False, 0.09),       # 1 over, loses 1 pt
        _row("a", 0.20, True, 0.05), _row("c", 0.20, True, 0.05),        # 0 over but loses 5 pts: rejected
    ])
    share, summary = choose_share(t, ["a", "c"], max_loss=0.02)
    assert share == 0.02 and len(summary) == 3


def test_choose_share_none_when_everything_too_costly():
    t = pd.DataFrame([_row("a", 0.0, True, 0.10), _row("a", 0.5, True, 0.01)])
    assert choose_share(t, ["a"])[0] is None


def test_grade_counts_over_budget_on_set_b():
    t = pd.DataFrame([_row("b", 0.0, False, 0.1), _row("b", 0.05, True, 0.09)])
    g = grade(t, ["b"], [0.0, 0.05]).set_index("flag_share")
    assert g.loc[0.0, "over_budget"] == 1 and g.loc[0.05, "over_budget"] == 0
