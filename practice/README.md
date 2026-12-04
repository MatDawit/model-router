# Model-Router: Practice Prototype (Phase 1)

This folder is my first, small version of Model-Router. Before working with real model outputs, I built it to learn the pieces and test my ideas on my own laptop.

**The results here come from synthetic (made-up) data. They show that the pieces work, not how well they would do in the real world.** The real-data results are in the [main README](../README.md).

---

## 1. Why I Built It

I had four questions:

1. **Can a semantic cache return the wrong answer?** A *semantic cache* reuses an old answer when a new question looks similar. *Cache poisoning* is when two questions look alike but mean opposite things (*"Delete production database"* vs *"Do NOT delete production database"*).
2. **How can I grade models without noisy labels?** I used fixed rules for when a model fails (nested schemas, concurrency locks, arithmetic drift) instead of random chance.
3. **Can a router be fast and well calibrated?** *Calibrated* means that when it says "30% risk", it fails about 30% of the time. My target was under 10ms per decision, using 396 features (384 from a text embedding plus 12 about structure) and Logistic Regression with *Platt Scaling* (a calibration step).
4. **How does a speculative cascade work?** A *cascade* tries the cheap model first on borderline questions, checks the answer, and falls back to the expensive model if the check fails. I built it into a FastAPI proxy (`/v1/chat/completions`), with a Pydantic check aimed at under 2ms.

---

## 2. Prototype System Architecture

```mermaid
flowchart TD
    Client["Multi-Agent Workflow / OpenAI Client"] --> GW["Model-Router Gateway (/v1/chat/completions)"]
    
    subgraph S1["Subsystem 1: Verified Two-Stage Semantic Cache"]
        GW --> CacheCheck{"Stage 1: Cosine Sim >= 0.88?"}
        CacheCheck -->|"Yes"| S2Verify{"Stage 2: Anti-Poisoning Verifier"}
        S2Verify -->|"Pass"| CacheHit["Cache Hit (0ms LLM wait, $0.00 cost)"]
        S2Verify -->|"Contradiction Detected"| Blocked["Block Poisoned Hit -> Fallback to Router"]
    end
    
    subgraph S2["Subsystem 2: Calibrated ML Router"]
        CacheCheck -->|"No"| FeatExt["Feature Extractor: 396 dims (384 Dense + 12 Structural)"]
        Blocked --> FeatExt
        FeatExt --> CalibRouter["Calibrated Logistic Regression (Platt Scaling)"]
        CalibRouter --> Decision{"Calibrated Risk Score (p_frontier)"}
    end

    subgraph S3["Subsystem 3: Speculative Execution Engine"]
        Decision -->|"p < 0.45 (Easy)"| SmallDirect["Route Directly to Llama-3.1-8B ($0.15/1M)"]
        Decision -->|"p >= 0.75 (Complex)"| FrontierDirect["Route Directly to GPT-4o ($5.00/1M)"]
        Decision -->|"0.45 <= p < 0.75 (Borderline)"| SpecCascade["Speculative Cascade: Run 8B First"]
        SpecCascade --> PydanticVal{"Pydantic / Schema Validator (<2ms)"}
        PydanticVal -->|"Valid"| ServeSmall["Return 8B Output (Saved 90% Cost)"]
        PydanticVal -->|"Schema Error / Invalid"| FallbackFrontier["Transparent Fallback to GPT-4o"]
    end
```

---

## 3. What I Found in the Labs

### Lab 1: Cache poisoning (`notebooks/01_cache_poisoning_exp.ipynb`)
- **Question:** does a simple similarity cache confuse opposite prompts?
- **Result:** contradictory prompt pairs scored **`0.930` to `0.998`** cosine similarity with a bi-encoder (`all-MiniLM-L6-v2`), and the single-stage cache had an **`83.3%` poisoning rate** at a standard threshold ($\tau = 0.85$).
- **Takeaway:** similarity alone isn't safe for prompts like these, so a second checking step is needed. This was a small hand-written test set.

### Lab 2: A rule-based benchmark (`notebooks/02_oracle_data_gen.ipynb`)
- **Question:** can I build test data where I know exactly why a model fails?
- **Result:** a balanced set of 600 samples across 5 areas (`factual_qa`, `text_formatting`, `code_engineering`, `json_schema`, `math_logic`).
- **Takeaway:** failures follow fixed triggers (schema nesting depth $\ge 2$, concurrency race conditions, multi-step arithmetic).

### Lab 3: Features and calibration (`notebooks/03_train_and_calibrate.ipynb`)
- **Question:** which clues predict failure, and are the router's probabilities trustworthy?
- **Result:** I combined 384 embedding features with 12 structural ones (396 in total). Structural clues such as `multi_constraint_count` and `char_length` had **$10\times$ to $20\times$ higher odds leverage** ($e^w$) on failure than single embedding features.
- **Result:** Logistic Regression with 5-fold cross-validation and Platt Scaling reached a **Brier score below 0.05** (lower is better calibrated), with under 10ms routing overhead.
- **Takeaway:** on this data, simple structural clues mattered a lot. The data follows fixed rules, which makes it easy to learn.

---

## 4. Cost vs Accuracy (the Pareto Curve)

A *Pareto curve* shows the best trade-offs between two goals, here cost and accuracy. I tried different routing thresholds $\tau$ on the **synthetic** benchmark. The failure rules are fixed, so 100% accuracy means the rules can be learned, not that real-world accuracy would be 100%.

| Threshold ($\tau$) | Route to Small (%) | Route to Frontier (%) | System Accuracy (%) | Retained Accuracy (%) | Total Cost ($) | Cost Savings (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.00** *(Always Frontier)* | 0.0% | 100.0% | 100.0% | 100.0% | $1.5000 | Baseline (0.0%) |
| **0.10** | 40.0% | 60.0% | 100.0% | 100.0% | $0.9180 | 38.8% |
| **0.20** | 40.0% | 60.0% | 100.0% | 100.0% | $0.9180 | 38.8% |
| **0.30 - 0.70 (Optimal)** | **45.0%** | **55.0%** | **100.0%** | **100.0%** | **$0.8453** | **43.6%** |
| **0.80** | 46.7% | 53.3% | 98.33% | 98.33% | $0.8210 | 45.3% |
| **0.90** | 51.7% | 48.3% | 93.33% | 93.33% | $0.7482 | 50.1% |
| **1.00** *(Always Small)* | 100.0% | 0.0% | 45.0% | 45.0% | $0.0450 | 97.0% *(Broken)* |

---

## 5. Prototype Directory Structure

```text
practice/
├── notebooks/
│   ├── 01_cache_poisoning_exp.ipynb    # Lab 1: Cache poisoning vulnerability analysis
│   ├── 02_oracle_data_gen.ipynb        # Lab 2: Synthetic deterministic benchmark generation
│   └── 03_train_and_calibrate.ipynb    # Lab 3: 396-dim feature extraction, L2 training & calibration
├── backend/
│   ├── app/
│   │   ├── main.py                     # FastAPI OpenAI proxy endpoint
│   │   ├── config.py                   # Prototype thresholds and pricing constants
│   │   ├── router/                     # Feature extractor, classifier, and cascade
│   │   ├── cache/                      # Two-stage semantic cache prototype
│   │   └── telemetry/                  # In-memory metrics and cost counters
│   └── requirements.txt                # Prototype dependencies
├── ml_pipeline/
│   └── evaluate_pareto.py              # Script that sweeps tau to generate Pareto CSV
└── data/                               # Generated prototype parquet & CSV files
```

---

## 6. How to Run It

### 1. Run the Jupyter Notebooks:
Open `practice/notebooks/` in your editor, connect to `.venv`, and step through Labs 1, 2, and 3.

### 2. Start the Prototype Gateway:
```bash
cd practice/backend
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 3. Test Routing:
```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "What is the difference between TCP and UDP?"}]}'
```

### 4. Check Telemetry:
```bash
curl -s http://localhost:8000/metrics | python3 -m json.tool
```

---

> **Looking for the real-data results?**  
> See the [main README](../README.md). Phase 2 tests certified routing on **RouterBench** and runs a small pilot on free current models. The live gateway and semantic cache were not built there.
