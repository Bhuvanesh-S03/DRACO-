# DRACO 2.0 — Stage 1 Repository Audit

**Repository:** `https://github.com/Bhuvanesh-S03/DRACO-`  
**Checkpoint Tag:** `pre-draco-2.0`  
**Audit Basis:** Direct inspection of source files (`backend/app/`, `backend/tests/`, `frontend/src/`, `config/`, `scripts/`, `README.md`, `DKC_VS_DRACO_FINAL_REPORT.md`, `DRACO_IMPLEMENTATION_AND_JUDGE_GUIDE.md`, `backend/ablation_results.json`).

---

## 1. Inventory of Actual Implemented Functionality

| Module | File | Status | Actual Behaviour |
| --- | --- | --- | --- |
| FastAPI Server | `backend/app/main.py` | Active | Exposes `/api/health`, `/api/compare` (SSE), `/api/experiments`, `/api/ablation`, and serves `frontend/dist`. |
| 3-Way Comparison | `backend/app/core/compare.py` | Active | Runs `STANDARD`, `DKC-LLM`, and `DRACO` concurrently on `openai/gpt-oss-20b`. Logs runs to SQLite. |
| DKC-LLM Baseline | `backend/app/core/dkc_llm.py` | Active | Cosine similarity (`τ = 0.85`) over L2-normalized unigram + char-3-gram TF vectors, 24h TTL, `knowledge_version` drift check, LFU/LRU eviction. |
| GNN + Conformal | `backend/app/core/gnn_conformal.py` | Active | 2-layer NumPy GCN (`8` node features → `16` hidden → mean+max pool) with online Ridge readout + Split Conformal (`α = 0.10`, `min_samples = 12`). |
| Groq Client | `backend/app/core/llm_client.py` | Active | Async streaming `httpx` client, startup `GET /models` check, per-model `_TokenBucket` (RPM/TPM reserve, header sync, post-call `reconcile()`), bounded `429` backoff. |
| Experiment Store | `backend/app/core/experiments.py` | Active | Thread-safe SQLite logger (`experiments.db`) storing compact 3-way run telemetry. |
| React Dashboard | `frontend/src/App.tsx` | Active | Pastel 3-column UI (`STANDARD | DKC-LLM | DRACO`), animated 7-stage pipeline, quick scenarios, `Methodology`, `Ablations`, and `History` drawers. |
| Unit Tests | `backend/tests/test_draco_suite.py` | Active | 5 unit tests covering `DKCLLMCache`, `FastDRACOGNN`, `SplitConformalCalibrator`, and `ExperimentStore`. |

---

## 2. Identified Issues, Gaps & Conflicting Documentation

| ID | Category | Finding | Location | Severity | Planned Fix |
| --- | --- | --- | --- | --- | --- |
| **A1** | Docs Conflict | `README.md` describes an obsolete 2-way `qwen/qwen3.8-27b` app with `RPM=10` and claims DB/GNN/calibration/benchmarks were removed. | `README.md` | High | Rewrite `README.md` to match the verified DRACO 2.0 code. |
| **A2** | Dead Code | `_upper_residuals` is populated on every observation in `SplitConformalCalibrator` but never used to compute one-sided upper latency/cost bounds. | `gnn_conformal.py:71,76` | Medium | Use `_upper_residuals` for asymmetric safety bounds & expose one-sided upper bounds. |
| **A3** | Conformal Gap | No **distribution-shift monitoring** (e.g., rolling empirical miscoverage detector). Also `85.0%` coverage in `ablation_results.json` came from a single seed (`99`) draw — finite-sample Beta variance must be checked across **200 independent splits**. | `gnn_conformal.py`, `run_ablation_benchmark.py` | High | Add `SHIFT_DETECTED` rolling miscoverage monitor; validate across 200 independent calibration/test splits + shifted distributions. |
| **A4** | GNN Feature Gap | Node features lack **dependency count (in/out degree)**, **critical-path flag**, **cache similarity**, and **cache freshness**. | `gnn_conformal.py:29-39` | Medium | Extend `DAGNodeFeatures` with `in_degree`, `out_degree`, `is_critical_path`, `cache_similarity`, `cache_freshness`. |
| **A5** | Baseline Gap | GNN was only compared against a naive **historical mean** baseline — missing **Moving Average**, **EMA**, **Ridge Regression**, and **Random Forest / Gradient Boosting**. | `run_ablation_benchmark.py` | High | Benchmark all 6 predictors with leakage-free train/test split on unseen DAGs; report MAE, RMSE, $R^2$. |
| **A6** | Cache Recall | DRACO used `SequenceMatcher >= 0.985` (too strict on harmless paraphrases like *"Please summarize..."*), yielding `0.714` safe recall vs. `1.000` for DKC-LLM. | `compare.py`, `ablation_results.json` | High | Upgrade DRACO retrieval to reuse cosine similarity (`>= 0.85`) **gated by hardened sensitive-field validation** (numbers, currency, units, dates, negations, entities, fresh-info markers). |
| **A7** | Benchmark Rigor | Missing separate modes for **controlled**, **concurrent**, **cold-cache**, **warm-cache**, and **ablation** benchmarks, plus **median (p50), p90, p95, std, 95% CI**. | `scripts/run_ablation_benchmark.py` | High | Build `scripts/run_draco2_benchmarks.py` reporting all 5 modes with full distribution statistics. |
| **A8** | Unused Config | `config/benchmarks.yaml` is not read by the live server. | `config/benchmarks.yaml` | Low | Document clearly as legacy/reference config (preserve file). |

---

## 3. Verification Note on Existing `85.0%` Conformal Coverage
Inspection of `SplitConformalCalibrator._finite_sample_quantile` (`gnn_conformal.py:82-89`) confirmed the quantile index math is **correct**:
- For `n = 120, alpha = 0.10`: `ceil((120 + 1) * 0.90) = 109` → `sorted_vals[108]`.
- The reported `0.850` coverage in `backend/ablation_results.json` came from **one single random calibration/test split (`seed=99`)**. Under Split Conformal theory, conditional coverage for a single calibration set follows $\text{Beta}(109, 12)$, which fluctuates around `90.7%` and drops below `86%` roughly ~10% of the time by pure sampling variance. Multi-split evaluation (Stage 5) verifies exact marginal coverage honestly.
