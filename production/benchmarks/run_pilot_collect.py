"""Ask the three free models a sample of MMLU questions (needs OPENROUTER_API_KEY in your terminal).

    python -m benchmarks.run_pilot_collect --n 10 --out pilot_raw.jsonl        (smoke test first)
    python -m benchmarks.run_pilot_collect --n 300 --out pilot_raw.jsonl       (safe to re-run: it resumes)
"""

import argparse
import os

from huggingface_hub import hf_hub_download

from benchmarks.pilot import MODELS, collect, load_questions, summarize_raw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", default="pilot_raw.jsonl")
    args = parser.parse_args()
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("Set OPENROUTER_API_KEY in your terminal first (do not paste it into the chat).")
    path = hf_hub_download(repo_id="cais/mmlu", filename="all/test-00000-of-00001.parquet", repo_type="dataset")
    questions = load_questions(path, args.n, args.seed)
    made, stopped = collect(questions, MODELS, args.out, key)
    print(f"made {made} new calls; saved to {args.out}")
    if stopped:
        print(f"stopped early: {stopped}")
    print(summarize_raw(args.out).to_string())


if __name__ == "__main__":
    main()
