import json
import urllib.error

import pandas as pd
import pytest

from benchmarks.pilot import RateLimited, call_model, collect, parse_letter, to_frame

MODELS = {"small": "s", "mid": "m", "top": "t"}
Q = pd.DataFrame({"qid": [0, 1], "subject": ["a", "b"], "prompt": ["p0", "p1"], "answer": ["A", "B"]})


def test_parse_letter():
    assert parse_letter("B") == "B" and parse_letter("The answer is C.") == "C"
    assert parse_letter("") is None and parse_letter(None) is None and parse_letter("none of these") is None


def test_collect_writes_resumes_and_stops_on_rate_limit(tmp_path):
    path = str(tmp_path / "raw.jsonl")
    calls = []

    def fake(model, prompt, key):
        calls.append((model, prompt))
        return {"text": "A" if prompt == "p0" else "B", "prompt_tokens": 10, "completion_tokens": 2}

    assert collect(Q, MODELS, path, "k", call=fake, pause=0) == (6, None)
    assert collect(Q, MODELS, path, "k", call=fake, pause=0) == (0, None) and len(calls) == 6  # nothing repeated

    path2 = str(tmp_path / "raw2.jsonl")
    n = {"i": 0}

    def limited(model, prompt, key):
        n["i"] += 1
        if n["i"] > 2:
            raise RateLimited("daily cap")
        return {"text": "A", "prompt_tokens": 1, "completion_tokens": 1}

    assert collect(Q, MODELS, path2, "k", call=limited, pause=0) == (2, "daily cap")
    assert len(open(path2).read().splitlines()) == 2  # progress kept


def test_to_frame_keeps_only_fully_answered_questions_and_uses_tokens_as_cost(tmp_path):
    path = str(tmp_path / "raw.jsonl")
    rows = [{"qid": 0, "model": m, "correct": c, "prompt_tokens": 10, "completion_tokens": t}
            for m, c, t in (("s", 0, 5), ("m", 1, 6), ("t", 1, 7))]
    rows.append({"qid": 1, "model": "s", "correct": 1, "prompt_tokens": 1, "completion_tokens": 1})  # q1 incomplete
    open(path, "w").write("\n".join(json.dumps(r) for r in rows))
    f = to_frame(Q, path, MODELS, params={"small": 1.0, "mid": 2.0, "top": 10.0})
    assert f["qid"].tolist() == [0] and f.loc[0, "s"] == 0.0
    assert f.loc[0, "s|total_cost"] == 15.0 and f.loc[0, "t|total_cost"] == 170.0  # tokens x parameters
    assert f.loc[0, "eval_name"] == "a"


def test_call_model_gives_up_on_429_without_leaking_the_key():
    def deny(req, timeout=0):
        raise urllib.error.HTTPError("u", 429, "slow down", {}, None)

    with pytest.raises(RateLimited) as e:
        call_model("m", "p", "SECRETKEY", urlopen=deny, max_tries=2, wait=0)
    assert "SECRETKEY" not in str(e.value)


def test_compare_runs_end_to_end_on_fake_probabilities():
    import numpy as np

    from benchmarks.run_pilot_analyze import M, compare, model_summary

    rng = np.random.default_rng(0)
    n = 3000
    easy = rng.random(n) < 0.6
    df = pd.DataFrame({
        M["small"]: np.where(easy, 1.0, 0.0), M["mid"]: np.where(easy, 1.0, 0.5), M["frontier"]: np.ones(n),
        f"{M['small']}|total_cost": 50.0, f"{M['mid']}|total_cost": 80.0, f"{M['frontier']}|total_cost": 120.0,
    })
    cal, test = df.iloc[:1500], df.iloc[1500:]
    p = lambda d: {"small_fails": np.where(easy[d.index], 0.1, 0.9), "mid_fails": np.where(easy[d.index], 0.1, 0.6)}
    table = compare(cal, test, p(cal), p(test), [0.05])
    assert set(table["who"]) == {"router_certified", "router_naive", "random_certified", "random_naive"}
    assert table[table["who"] == "router_certified"]["test_savings"].iloc[0] > 0.1
    from benchmarks.run_pilot_analyze import auc_report
    t = test.assign(small_fails=(1 - np.where(easy[test.index], 1, 0)), mid_fails=(1 - np.where(easy[test.index], 1, 0)))
    assert auc_report(t, p(test))["small_fails"] > 0.9
    assert len(model_summary(df)) == 3


def test_summarize_raw_counts_no_answer_and_cut_off(tmp_path):
    from benchmarks.pilot import summarize_raw

    path = str(tmp_path / "raw.jsonl")
    rows = [
        {"qid": 0, "role": "small", "answer": "A", "correct": 1, "completion_tokens": 10, "finish_reason": "stop"},
        {"qid": 1, "role": "small", "answer": None, "correct": 0, "completion_tokens": 4096, "finish_reason": "length"},
    ]
    open(path, "w").write("\n".join(json.dumps(r) for r in rows))
    t = summarize_raw(path).loc["small"]
    assert t["n"] == 2 and t["right"] == 0.5 and t["no_answer"] == 1 and t["cut_off"] == 1


def test_bigger_sample_starts_with_the_smaller_one(tmp_path):
    from benchmarks.pilot import load_questions

    path = str(tmp_path / "q.parquet")
    pd.DataFrame({"question": [f"q{i}" for i in range(500)], "subject": "s",
                  "choices": [["a", "b", "c", "d"]] * 500, "answer": [i % 4 for i in range(500)]}).to_parquet(path)
    small, big = load_questions(path, 20, seed=1), load_questions(path, 100, seed=1)
    assert big["prompt"].tolist()[:20] == small["prompt"].tolist() and big["qid"].tolist()[:20] == list(range(20))
