import numpy as np

from benchmarks.novelty import NoveltyGuard, send_flagged_to_frontier


def _unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def test_flags_about_flag_share_of_train_and_far_points_are_flagged():
    rng = np.random.default_rng(0)
    train = _unit(rng.normal(size=(1000, 8)) + np.array([5, 0, 0, 0, 0, 0, 0, 0]))
    guard = NoveltyGuard(k=5, flag_share=0.05).fit(train)
    own = guard.score(train[:200])  # includes self at distance 0, so slightly easier than fit
    assert (guard.flag(train) .mean() <= 0.05) and own.max() >= 0
    far = _unit(rng.normal(size=(50, 8)) + np.array([-5, 0, 0, 0, 0, 0, 0, 0]))
    assert guard.flag(far).mean() > 0.9


def test_flagged_questions_get_probability_one_and_others_unchanged():
    out = send_flagged_to_frontier({"small_fails": np.array([0.1, 0.2]), "mid_fails": np.array([0.3, 0.4])},
                                   np.array([True, False]))
    assert out["small_fails"].tolist() == [1.0, 0.2] and out["mid_fails"].tolist() == [1.0, 0.4]
