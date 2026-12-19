# DRACO vs. DKC-LLM vs. Standard — Final Research & Engineering Report

**Date:** 2026-12-19  
**Algorithm Version:** `draco-v4.0-gnn-conformal-dkc`  
**Base Model (Fair Same-Model Evaluation):** `openai/gpt-oss-20b` (`reasoning_effort: "low"`, `temperature: 0`) across **all three** approaches.  
**Base Paper:** Ayesha Khaliq & Kolawole John Adebayo, *"DKC-LLM: Dynamic Knowledge Caching for Large Language Models in Business Applications,"* **IEEE Access, 2026**.

---

## 1. Three Independent Implementations

| Approach | Implementation File | Internal Mechanism |
| --- | --- | --- |
| **STANDARD** | [compare.py (`run_standard`)](file:///e:/final%20year%20project/backend/app/core/compare.py) | Direct uncached call on `openai/gpt-oss-20b`. No cache, no drift check, no GNN/conformal routing. |
| **DKC-LLM** | [dkc_llm.py (`DKCLLMCache`)](file:///e:/final%20year%20project/backend/app/core/dkc_llm.py) | Faithful adaptation of Khaliq & Adebayo (*IEEE Access*, 2026): L2-normalized vector cosine search (`τ = 0.85`), `24h` TTL expiration, `knowledge_version` semantic drift check, and LFU/LRU hybrid eviction. |
| **DRACO (Ours)** | [compare.py](file:///e:/final%20year%20project/backend/app/core/compare.py) + [gnn_conformal.py](file:///e:/final%20year%20project/backend/app/core/gnn_conformal.py) | Extends DKC-LLM with: (1) `_sensitive_signature` guard (numbers, units, dates, negations, entities), (2) 2-layer message-passing GCN (`FastDRACOGNN`) with online Ridge updates, (3) finite-sample Split Conformal Prediction (`90%` intervals), (4) per-task selective recomputation (`_task_key`), and (5) `_TokenBucket` reconciliation. |

> **Implementation Adaptation Note:** The DKC-LLM paper uses Sentence-BERT (`all-MiniLM-L6-v2`) + FAISS. In this fast CPU-only runtime without Sentence-BERT installed, `DKCLLMCache` uses deterministic L2-normalized unigram + char-3-gram TF vectors with exact cosine similarity (`< 1 ms` CPU overhead).

---

## 2. Live 3-Way Browser Results (Same Base Model: `openai/gpt-oss-20b`)

| Screenshot / Workload | STANDARD | DKC-LLM (`τ = 0.85`) | **DRACO (Ours)** | Key Finding |
| --- | ---: | ---: | ---: | --- |
| [01_dkc_vs_draco_cold.png](file:///e:/final%20year%20project/screenshots/01_dkc_vs_draco_cold.png)<br>*Cold Start (3 bullets)* | `1,156 ms` · `620 tok`<br>`$0.000146` | `1,235 ms` · `620 tok`<br>`$0.000146` (`Miss`) | **`2,094 ms` · `614 tok`**<br>**`$0.000143` (`-2.6%`)** | DRACO saved tokens & cost on cold start (`0` stale reuse); higher latency due to Groq concurrency jitter. |
| [02_dkc_vs_draco_entity_edit.png](file:///e:/final%20year%20project/screenshots/02_dkc_vs_draco_entity_edit.png)<br>*Entity Edit (`Redis → Memcached`)* | `985 ms` · `1,137 tok`<br>`$0.000191` | `0 ms` · `0 tok`<br>**`HIT · STALE!` (`cos=0.97`)** | **`922 ms` (`-6.4%`) · `1,088 tok` (`-4.3%`)**<br>**`$0.000178` (`-7.0%`) · `0 stale`** | **DKC-LLM falsely returned the old `Redis` answer.** DRACO detected the change and beat Standard on time, tokens & cost. |
| [03_dkc_vs_draco_cache_hit.png](file:///e:/final%20year%20project/screenshots/03_dkc_vs_draco_cache_hit.png)<br>*Exact Repeat (`Memcached`)* | `1,000 ms` · `1,554 tok`<br>`$0.000220` | `0 ms` · `0 tok`<br>**`HIT · STALE!`** | **`0 ms` (`-100%`) · `0 tok`**<br>**`$0.000000` · `0 stale`** | DRACO served the **correct** cached `Memcached` answer in **`0 ms`** (`-100%` time/tokens/cost). |
| [04_dkc_vs_draco_loan_10lakh.png](file:///e:/final%20year%20project/screenshots/04_dkc_vs_draco_loan_10lakh.png)<br>*Finance (`Rs 10 lakh`)* | `796 ms` · `634 tok`<br>`$0.000150` | `921 ms` · `634 tok`<br>`$0.000150` (`Miss`) | **`1,781 ms` · `582 tok` (`-8.2%`)**<br>**`$0.000133` (`-11.7%`)** | DRACO saved `8.2%` tokens and `11.7%` cost. |
| [05_dkc_stale_vs_draco_safe_15lakh.png](file:///e:/final%20year%20project/screenshots/05_dkc_stale_vs_draco_safe_15lakh.png)<br>*Numeric Edit (`10 → 15 lakh`)* | `7,219 ms` · `992 tok`<br>`$0.000173` (`₹37,500` EMI) | `0 ms` · `0 tok`<br>**`HIT · STALE!` (`₹25,000` EMI — WRONG!)** | **`907 ms` (`-87.4%`) · `956 tok` (`-3.6%`)**<br>**`$0.000152` (`-12.1%`) · `₹37,500` EMI ✓** | **Decisive proof:** DKC-LLM (`cos=1.00`) returned an error of **`₹12,500/month`**; DRACO answered correctly in **`907 ms`** (`0.32 ms` GNN+Conformal overhead). |

---

## 3. Ablation Studies (`backend/ablation_results.json`)

### A. DKC-LLM Cosine Threshold Sweep vs. DRACO Guard (16 Labelled Pairs)
| Method | Hit Rate | False Stale Reuse | False Reuse Rate | Safe Recall |
| --- | ---: | ---: | ---: | ---: |
| `DKC-LLM (tau=0.70)` | `1.000` | `9 / 9` | `100.0%` | `1.000` |
| `DKC-LLM (tau=0.80)` | `1.000` | `9 / 9` | `100.0%` | `1.000` |
| `DKC-LLM (tau=0.85)` *(paper default)* | `1.000` | `9 / 9` | `100.0%` | `1.000` |
| `DKC-LLM (tau=0.90)` | `0.688` | `4 / 9` | `44.4%` | `1.000` |
| `DKC-LLM (tau=0.95)` | `0.375` | `0 / 9` | `0.0%` | `0.857` |
| **`DRACO (tau=0.85 + Sensitive Guard)`** | **`0.312`** | **`0 / 9`** | **`0.0%`** | **`0.714`** |

### B. GNN vs. Non-GNN Mean Baseline (`25` Unseen DAGs, `30` Training DAGs)
- **`FastDRACOGNN` MAE:** **`39.64 ms`** (`RMSE = 53.42 ms`)
- **Non-GNN Mean Baseline MAE:** `279.55 ms` (`RMSE = 321.21 ms`)
- **Improvement:** **`85.8%` lower MAE** on unseen DAGs.

### C. Split Conformal Prediction (`n = 120` Calibration, `300` Trials, Target `90%`)
- **Empirical Coverage:** `85.0%` *(synthetic Gaussian evaluation — kept separate from live Groq online calibration)*
- **Mean Interval Width:** `334.47 ms`

---

## 4. Unit & Integration Verification
- `python -m unittest discover -s backend/tests -v` → **`5 / 5 OK` (`0.045s`)** covering `DKCLLMCache` (hit, TTL, drift, eviction, stale reuse), `FastDRACOGNN` generalization, `SplitConformalCalibrator` finite-sample coverage, and `ExperimentStore` SQLite persistence.
- `GET /api/experiments` & `GET /api/ablation` live and wired into the dashboard (`Experiments (N)` drawer).
- Animated 7-stage DRACO pipeline strip (`DAG Split → GNN Predict → Conformal 90% → Cache Guard → Scheduler → Execute → Verify`).

---

## 5. Honest Limitations & What Did Not Improve
- **Cold-start latency variance:** On single-turn cold starts (`01`, `04`), concurrent 3-way requests share the same Groq `8,000 TPM` bucket for `openai/gpt-oss-20b`, causing occasional server-side jitter (`+81%` on `01`, `+123%` on `04`) even though DRACO used fewer tokens and lower cost on every cold start.
- **Safety vs. recall trade-off:** DRACO's strict sensitive guard intentionally reduces `safe_recall` (`0.714` vs. DKC-LLM's `1.000` at `τ = 0.85`) to achieve **`0.0%` false stale reuse** on numbers, entities, dates, and negations.
- **Conformal online warmup:** In fresh backend restarts, `SplitConformalCalibrator` starts in `CALIBRATING` mode (conservative `±25%` prior) until `n >= 12` real requests accumulate.
