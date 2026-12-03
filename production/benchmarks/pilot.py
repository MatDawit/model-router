"""Pilot on current (free) models: ask real models multiple-choice questions and record
whether each was right and how many tokens it used. Tokens are the "price".

Safe by design: the API key is read from the environment by the runner, never printed or saved.
"""

import json
import os
import re
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

MODELS = {  # small, mid, top (chosen 2026-12-02 from OpenRouter's free list)
    "small": "liquid/lfm-3-1.7b:free",
    "mid": "nvidia/nemotron-3.5-lightning:free",  # both Gemma free models (Google AI Studio) refused calls on 12-02
    "top": "nvidia/nemotron-3-ultra-550b-a55b:free",
}
# Active parameters in billions, from OpenRouter's model descriptions (2026-12-02).
# Compute cost of a call = tokens used x this number: a stand-in for dollars, not real prices.
ACTIVE_PARAMS_B = {"small": 1.7, "mid": 3.0, "top": 55.0}
URL = "https://openrouter.ai/api/v1/chat/completions"


class RateLimited(Exception):
    """The service refused more calls (per-minute retries used up, or a daily cap)."""


def load_questions(parquet_path, n, seed=1):
    """A random sample of n MMLU questions as prompts with a known correct letter."""
    # shuffle once, then take the first n: a bigger n always contains the smaller one, so runs can resume
    df = pd.read_parquet(parquet_path).sample(frac=1.0, random_state=seed).head(n).reset_index(drop=True)
    letters = "ABCD"
    prompts = [
        q + "\n" + "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(ch)) + "\nAnswer with only the letter (A, B, C or D)."
        for q, ch in zip(df["question"], df["choices"])
    ]
    return pd.DataFrame({"qid": range(len(df)), "subject": df["subject"], "prompt": prompts,
                         "answer": [letters[a] for a in df["answer"]]})


def parse_letter(text):
    """The first standalone A, B, C or D in the reply, or None."""
    m = re.search(r"\b([ABCD])\b", (text or "").strip())
    return m.group(1) if m else None


def call_model(model, prompt, key, urlopen=urllib.request.urlopen, max_tries=4, wait=20, max_tokens=4096):
    """One chat call. Returns {text, prompt_tokens, completion_tokens, finish_reason}. Raises RateLimited on 429s."""
    body = json.dumps({"model": model, "temperature": 0, "max_tokens": max_tokens,
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    for attempt in range(max_tries):
        req = urllib.request.Request(URL, data=body, headers={"Authorization": f"Bearer {key}",
                                                              "Content-Type": "application/json"})
        try:
            with urlopen(req, timeout=300) as resp:
                data = json.load(resp)
            usage = data.get("usage") or {}
            choice = (data.get("choices") or [{}])[0]
            text = (choice.get("message") or {}).get("content") or ""
            return {"text": text, "finish_reason": choice.get("finish_reason"), "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                    "completion_tokens": int(usage.get("completion_tokens", 0))}
        except urllib.error.HTTPError as e:
            if e.code == 429:
                if attempt == max_tries - 1:
                    try:  # the server's own explanation (never our headers or key)
                        why = json.loads(e.read().decode())["error"]["message"][:200]
                    except Exception:
                        why = "no details"
                    raise RateLimited(f"429 from {model} after {max_tries} tries: {why}") from None
                time.sleep(wait * (attempt + 1))
            elif e.code >= 500 and attempt < max_tries - 1:
                time.sleep(wait)
            else:
                raise RuntimeError(f"HTTP {e.code} from {model}") from None  # message only: never include headers
    raise RuntimeError(f"no answer from {model}")


def collect(questions, models, path, key, call=call_model, pause=3.5):
    """Ask every model every question. Resumable: lines already in `path` are skipped.

    Stops (without losing anything) when the service rate-limits us.
    Returns (calls made, reason it stopped or None).
    """
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            done = {(r["qid"], r["model"]) for r in map(json.loads, f)}
    made = 0
    with open(path, "a") as out:
        for q in questions.itertuples():
            for role, model in models.items():
                if (q.qid, model) in done:
                    continue
                try:
                    r = call(model, q.prompt, key)
                except RateLimited as e:
                    return made, str(e)
                rec = {"qid": int(q.qid), "model": model, "role": role,
                       "finish_reason": r.get("finish_reason"), "answer": parse_letter(r["text"]), "correct": int(parse_letter(r["text"]) == q.answer),
                       "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"]}
                out.write(json.dumps(rec) + "\n")
                out.flush()
                made += 1
                time.sleep(pause)
    return made, None


def summarize_raw(path):
    """Per tier: answers saved, share right, calls with no letter, calls cut off at the token limit."""
    recs = pd.read_json(path, lines=True)
    cut = recs["finish_reason"].eq("length") if "finish_reason" in recs else pd.Series(False, index=recs.index)
    recs = recs.assign(no_answer=recs["answer"].isna(), cut_off=cut)
    return recs.groupby("role").agg(n=("qid", "count"), right=("correct", "mean"), no_answer=("no_answer", "sum"),
                                    cut_off=("cut_off", "sum"), avg_tokens=("completion_tokens", "mean")).round(3)


def to_frame(questions, path, models=MODELS, params=ACTIVE_PARAMS_B):
    """Rows where all three models answered, in the column layout the rest of the project uses.

    Cost column = tokens used x the model's active parameters (billions)."""
    with open(path) as f:
        recs = pd.DataFrame([json.loads(line) for line in f])
    recs["total"] = recs["prompt_tokens"] + recs["completion_tokens"]
    score = recs.pivot(index="qid", columns="model", values="correct")
    cost = recs.pivot(index="qid", columns="model", values="total")
    wanted = list(models.values())
    have = score.dropna(subset=wanted).index
    out = questions[questions["qid"].isin(have)].rename(columns={"subject": "eval_name"}).set_index("qid")
    for role, m in models.items():
        out[m] = score.loc[out.index, m].astype(float)
        out[f"{m}|total_cost"] = cost.loc[out.index, m].astype(float) * params[role]
    return out.reset_index()
