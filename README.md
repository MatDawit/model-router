# Model-Router

A router that sends each question to a cheaper AI model when it looks safe, with a **95%-confidence promise** that answer quality drops by no more than a chosen budget (epsilon) compared with always using the best model.

It is a learning and portfolio project. It is evaluated offline on recorded data (RouterBench), not on live models yet.

---

## The questions it tries to answer honestly

1. How much money can be saved compared with always using the best model?
2. Can we promise, with 95% confidence, that quality drops by no more than epsilon?
3. Where do the promise and the savings break down?

---

## How it works

1. **Data.** [RouterBench](https://github.com/withmartian/routerbench) records real answers, scores and costs from many models on about 36k prompts. Because everything is recorded, any routing choice can be replayed offline.
2. **Three tiers.** Mistral-7B (small), Yi-34B (mid), GPT-4 (frontier). Frontier is the reference.
3. **Failure labels.** A cheaper tier "fails" on a prompt if its score is more than 0.1 below the frontier's. In the data, small fails 58.6% of the time and mid fails 23.6%.
4. **Splits.** 60% train, 20% cal (choose settings), 20% test (final exam, touched last). Numbers below say which pile they come from.
5. **Routers.** One classifier per cheap tier predicts "will this tier fail?". Two kinds were compared:
   - **LightGBM** on sentence embeddings plus simple structural features.
   - **Fine-tuned encoder**: `all-MiniLM-L6-v2` trained with one shared encoder and two outputs.
6. **Cutoffs (tau).** Each tier has a cutoff. A question goes to a cheap tier only if its predicted failure risk is below the cutoff.
7. **The guarantee.** On cal, an Empirical Bernstein bound (95% confidence) checks each candidate cutoff. Cutoffs are tried safest-first and the search stops at the first one that fails. The chosen cutoff is then measured once on test.
   - **Naive** = pick the best cutoff on cal with no bound.
   - **Certified** = pick it with the bound.
8. **Baseline that matters.** **Random mixing**: send a random share of questions to cheaper tiers, with the same certification. A router is only useful if it beats this.

---

## Results

All savings are against always using GPT-4. Unless noted, numbers are **test pile**, mean of 5 splits (seeds 1 to 5).

### Certified savings: routers vs random mixing

| epsilon | random mixing | LightGBM | fine-tuned |
| :--- | :--- | :--- | :--- |
| 0.01 | 3.6% | 7.1% | 7.6% |
| 0.02 | 8.7% | 10.8% | 14.4% |
| 0.03 | 15.1% | 18.4% | 18.9% |
| 0.05 | **27.9%** | 24.3% | 25.6% |

- Both routers beat random mixing at epsilon 0.01 to 0.03.
- **Both lose to random mixing at epsilon 0.05.**
- All certified runs stayed within budget. Naive picks sometimes did not (fine-tuned naive was within budget in 3 of 5 splits at epsilon 0.02; LightGBM in 5 of 5).

### Fine-tuned vs LightGBM

- Certified test savings at epsilon 0.02: fine-tuned beat LightGBM in **5 of 5** splits (14.4% vs 10.8% mean). The bar (4 of 5) was set before running.
- Within-benchmark AUC (cal, mean) did **not** improve: fine-tuned 0.514 / 0.596, LightGBM 0.523 / 0.594 (small / mid tier). So the encoder is not clearly better at ranking questions inside a subject.
- A one-split diagnostic (seed 1) found the gain comes from the fine-tuned router offering better cutoff choices, not from a better ordering. A price check (seed 1, test) found it moves more questions (23.7% vs 10.2% at epsilon 0.02), not pricier ones. **Why its choices are better is still unexplained.**

### What the routers move at looser budgets (seed 1, test)

At epsilon 0.05 the routers move cheaper-than-average questions (cost ratio 0.59 to 0.72, where 1.0 means no price preference). Random mixing moves questions at ratio 1.0. This fits why they lose to random mixing there: they spend their budget on questions that save little.

### Unseen subjects (19 held-out benchmarks, epsilon 0.02)

| | Seen subjects over budget | Unseen subject over budget |
| :--- | :--- | :--- |
| naive | 2 of 19 | 11 of 19 |
| certified | 0 of 19 | 3 of 19 (hellaswag, arc-challenge, mbpp) |

### Tried: price-aware ranking (did not help)

Idea: move first the questions that save the most money per unit of risk (predicted failure chance divided by estimated saving, with the saving estimated from prompt length). One split (seed 1, certified, test): at epsilon 0.05 the fine-tuned router saved 22.6% and LightGBM 21.1%, against 29.3% for random mixing on the same split, and fine-tuned at epsilon 0.02 fell from 14.8% to 13.2%. The bar I set beforehand was not met, so it is not part of the router.

### Novelty guard (helps, but not steadily)

For each question, find its 10 nearest training questions. If it is unusually far from them, send it to GPT-4. The "unusually far" cutoff is set from training questions only. On the 19 held-out subjects (LightGBM, epsilon 0.02, certified, one split):

| | no guard | guard flags 5% | guard flags 1% |
| :--- | :--- | :--- | :--- |
| Unseen subjects over budget (of 19) | 3 | 1 | 0 |
| Seen-subject savings | 10.8% | 9.9% | 10.3% |
| Unseen-subject savings | 8.2% | 2.4% | 2.8% |

- The 1% share was chosen by a rule fixed before running, using half the subjects, and graded on the other half (0 of 9 over budget, against 1 with no guard).
- **It is not steady.** Over all 19 subjects the number over budget at flag shares of 0, 1, 2, 5, 10 and 20% was 3, 0, 0, 1, 2 and 4.
- Part of the improvement comes from different cutoffs being certified, not from flagging: arc-challenge passes at 1% with none of its questions flagged, and fails again at 10%.
- It gives up most of the savings on unseen subjects, including ones where the cheap models did fine.

---

## Where it breaks (limits)

- **The promise only holds for familiar data.** It assumes test questions look like calibration questions. On a subject the router never trained on, 3 of 19 certified runs went over budget. A novelty guard cut that to 0 to 1 of 19, but not steadily across settings, and at a large cost in savings on unseen subjects.
- **Random mixing wins at epsilon 0.05.** The routers' advantage is at tight budgets only.
- **The fine-tuning gain is unexplained.** AUC did not improve, and the diagnostics were run on one split.
- **Seeds are not independent.** The five splits reshuffle the same prompts, so "5 of 5" is weaker than five fresh datasets.
- **Old models.** RouterBench's GPT-4, Yi-34B and Mistral-7B are not today's models. A pilot on current models is planned, not done.
- **Unused budget.** Certified picks often use well under the allowed quality drop on test (for example 0.25 to 0.76 points of 2). Not examined yet.
- **Offline only.** There is no live serving, gateway or cache in the results above.

---

## Repository layout

```text
model-router/
├── practice/      # Phase 1: synthetic prototype (labs, a FastAPI endpoint). Proof of mechanism only.
└── production/    # Phase 2: real data (RouterBench), run everything from here
    ├── benchmarks/  # labels, splits, certify.py, run_* experiment scripts, random_baseline.py
    ├── core/        # router code (cache and gateway folders are scaffolding, not part of the results)
    └── tests/       # pytest suite
```

Phase 1 reports a 43.6% cost cut on a synthetic benchmark. That is a proof of mechanism, not a real-world result. See [`practice/README.md`](practice/README.md).

### Running tests

PyTorch and LightGBM clash in one process on macOS, so run two groups from `production/`:

```bash
pytest tests/test_finetuned.py
pytest tests --ignore=tests/test_finetuned.py
```

RouterBench is a pickle file, so load it only in a trusted sandbox such as Colab.

---

## Not built yet

A live gateway and a semantic cache. A pilot on current (free) models is in progress and has no results yet. These are future work, not claims.
