# Model-Router

**The problem:** the best AI models are expensive, and many questions don't need them.

**The idea:** send each question to a cheaper model when that looks safe, with a **95%-confidence promise** that average answer quality drops by no more than a budget you choose, compared with always using the best model.

This is a learning and portfolio project. The main results replay recorded data (RouterBench). A small pilot called current models live, and it was inconclusive.

It tries to answer three questions honestly:

1. How much money can be saved?
2. Can the quality promise be kept?
3. Where do the promise and the savings break down?

---

## Words used here

| Word | Meaning |
| :--- | :--- |
| **Tier** | A model size: small (cheapest), mid, or frontier (the best, used as the reference). |
| **Epsilon** | The quality budget: how far the average score (0 to 1) may drop. 0.02 means 2 points out of 100. |
| **Savings** | Money saved compared with always using the frontier model. |
| **Train / cal / test** | Three separate piles of questions: learn from it, choose settings on it, final exam. |
| **Naive** | Pick the setting that looks best on cal. No promise. |
| **Certified** | Pick only settings that pass a 95%-confidence safety check on cal. |
| **Random mixing** | Send a random share of questions to a cheaper model. A router is only useful if it beats this. |
| **AUC** | How well a router ranks risky questions above safe ones. 0.5 is guessing, 1.0 is perfect. |

---

## How it works

1. **Data.** [RouterBench](https://github.com/withmartian/routerbench) recorded the answers, scores and costs of many models on about 36k prompts, so any routing choice can be replayed offline. The tiers are Mistral-7B (small), Yi-34B (mid) and GPT-4 (frontier).
2. **Labels.** A cheaper tier "fails" a question if it scores more than 0.1 below GPT-4. The small tier fails 58.6% of the time and the mid tier 23.6%.
3. **Router.** For each cheap tier, a model predicts "will this tier fail?". Two versions were compared: **LightGBM** (on sentence embeddings plus simple text features) and a **fine-tuned encoder** (`all-MiniLM-L6-v2`).
4. **Cutoffs.** A question goes to a cheap tier only if its predicted failure risk is below that tier's cutoff.
5. **The promise.** Cutoffs are tried from safest to riskiest on cal (60% of the data is train, 20% cal, 20% test). Each must pass a 95% check (an Empirical Bernstein bound), and the search stops at the first failure. The chosen cutoff is then measured on test.

---

## Results

**In short**

- At tight budgets (epsilon 0.01 to 0.03) the routers beat random mixing. **At 0.05 they lose to it.**
- Fine-tuning raised certified savings at epsilon 0.02 from 10.8% to 14.4%, and why is still unexplained.
- On subjects the router never saw, the promise broke in 3 of 19 cases. A novelty guard helped, but not steadily.
- A pilot on current free models was too small to conclude anything.

Savings below are against always using GPT-4, unless a section says otherwise.

### 1. Do the routers beat random mixing?

Certified savings on the **test** pile, average of 5 different splits of the data:

| epsilon | random mixing | LightGBM | fine-tuned |
| :--- | :--- | :--- | :--- |
| 0.01 | 3.6% | 7.1% | 7.6% |
| 0.02 | 8.7% | 10.8% | 14.4% |
| 0.03 | 15.1% | 18.4% | 18.9% |
| 0.05 | **27.9%** | 24.3% | 25.6% |

- **Yes at 0.01 to 0.03, no at 0.05.**
- All certified runs stayed within budget. Naive picks sometimes did not: at epsilon 0.02, fine-tuned naive stayed within budget in 3 of 5 splits and LightGBM in 5 of 5.
- A likely reason for the loss at 0.05 (one split, seed 1, test): the routers move cheaper-than-average questions (cost ratio 0.59 to 0.72, where 1.0 means no price preference), so they spend the budget on questions that save little. Random mixing sits at 1.0.

### 2. Did fine-tuning help?

- **Savings: yes.** At epsilon 0.02 (certified, test) the fine-tuned router beat LightGBM in **5 of 5** splits (14.4% vs 10.8% on average). The success bar, 4 of 5, was set before running.
- **Ranking inside a subject: no.** Average AUC within each benchmark (cal) was 0.514 / 0.596 for fine-tuned and 0.523 / 0.594 for LightGBM (small / mid tier).
- **Why it saves more is unexplained.** On one split (seed 1), the gain came from better cutoff choices, not a better ordering. On test at epsilon 0.02 it moved more questions (23.7% vs 10.2%), not pricier ones.

### 3. Does the promise hold on unseen subjects?

Each of 19 benchmarks was hidden from the router in turn (epsilon 0.02):

| | Seen subjects over budget | Unseen subject over budget |
| :--- | :--- | :--- |
| naive | 2 of 19 | 11 of 19 |
| certified | 0 of 19 | 3 of 19 (hellaswag, arc-challenge, mbpp) |

Certifying helps a lot, but the promise only covers questions like the ones in cal.

**Novelty guard:** if a question is unusually far from its 10 nearest training questions, send it to GPT-4. "Unusually far" is set from training questions only. (LightGBM, certified, one split.)

| | no guard | guard flags 5% | guard flags 1% |
| :--- | :--- | :--- | :--- |
| Unseen subjects over budget (of 19) | 3 | 1 | 0 |
| Seen-subject savings | 10.8% | 9.9% | 10.3% |
| Unseen-subject savings | 8.2% | 2.4% | 2.8% |

- The 1% setting was chosen by a rule fixed before running, on half the subjects. On the other half it had 0 of 9 over budget, against 1 with no guard.
- **It is not steady.** With 0, 1, 2, 5, 10 and 20% of questions flagged, the number of subjects over budget was 3, 0, 0, 1, 2 and 4.
- Flagging is not the whole story: arc-challenge passes at 1% with none of its questions flagged, and fails again at 10%. Changed cutoffs explain part of the improvement.
- It gives up most of the savings on unseen subjects, including ones where the cheap models did fine.

### 4. Pilot on current models (inconclusive)

Three free OpenRouter models answered 300 multiple-choice questions (MMLU). Free models cost nothing, so **compute cost = tokens used × the model's active parameters** stands in for dollars. It is not real pricing.

| tier | model | right | fails vs top | compute cost per question |
| :--- | :--- | :--- | :--- | :--- |
| small | `liquid/lfm-3-1.7b` | 76% | 18% | 2.2k |
| mid | `nvidia/nemotron-3.5-lightning` | 84% | 9% | 3.5k |
| top | `nvidia/nemotron-3-ultra` | 92% | n/a | 39k |

Naive savings against the top model on the 60-question test pile (180 train, 60 cal, one split, LightGBM):

| epsilon | router | random mixing |
| :--- | :--- | :--- |
| 0.02 | 8.1% | 18.5% |
| 0.05 | 82.3% | 46.2% |
| 0.10 | 93.9% | 92.4% |

- **Nothing could be certified.** 60 cal questions are too few: even a setting with zero loss needs about 180 at epsilon 0.10, and about 870 at 0.02.
- **No winner.** One test question moves the quality drop by 1.7 points, and the router is worse at 0.02, better at 0.05 and about tied at 0.10.
- **Don't compare these savings with RouterBench's.** Per token, the top model counts as about 18 times the mid and 32 times the small model, so even random mixing "saves" a lot.
- The mid tier is a poor choice here: it costs more than small.
- It does show that the whole pipeline runs on current models.

### 5. Tried: price-aware ranking (did not help)

The idea was to move first the questions that save the most money per unit of risk, estimating the saving from prompt length. On one split (seed 1, certified, test) at epsilon 0.05, fine-tuned saved 22.6% and LightGBM 21.1%, against 29.3% for random mixing. Fine-tuned at epsilon 0.02 also fell from 14.8% to 13.2%. It missed the bar set beforehand, so the router doesn't use it.

---

## Limits and what's not done

- **The promise assumes familiar questions.** The novelty guard reduces failures on new subjects but doesn't remove the risk reliably.
- **Evidence is thinner than it looks.** The five splits reshuffle the same prompts, and several checks used only one split.
- **Quality budget goes unused.** Certified picks often use well under the allowed drop on test (for example 0.25 to 0.76 points of 2). Not examined yet.
- **RouterBench's models are old,** and a certified pilot on current ones would need about 1,250 or more questions.
- **No live service.** A gateway and a semantic cache are not built.

---

## Repository layout

```text
model-router/
├── practice/      # Phase 1: synthetic prototype (labs, a FastAPI endpoint)
└── production/    # Phase 2: real data; run everything from here
    ├── benchmarks/  # labels, splits, certification, experiment scripts (run_*.py)
    ├── core/        # router code (cache and gateway folders are empty scaffolding)
    └── tests/       # pytest suite
```

Phase 1 reports a 43.6% cost cut on a synthetic benchmark. That shows the mechanism works, not a real-world result. See [`practice/README.md`](practice/README.md).

### Running tests

PyTorch and LightGBM clash in one process on macOS, so run two groups from `production/`:

```bash
pytest tests/test_finetuned.py
pytest tests --ignore=tests/test_finetuned.py
```

RouterBench is a pickle file (a format that can run code when opened), so load it only in a sandbox such as Colab.
