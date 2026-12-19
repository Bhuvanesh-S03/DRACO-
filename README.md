# DRACO 2.0 — Runtime Cost and Latency Optimization in Multi-Agent LLM Systems

**DRACO** compares three independent execution approaches side by side on the **exact same base model** (`openai/gpt-oss-20b`, `reasoning_effort: "low"`, `temperature: 0`):

1. **STANDARD:** Direct uncached execution on every request (baseline).
2. **DKC-LLM (*IEEE Access*, 2026):** Faithful adaptation of Khaliq & Adebayo — cosine similarity (`τ = 0.85`) over L2-normalized unigram + char-3-gram TF vectors, `24h` TTL freshness, `knowledge_version` semantic drift check, and hybrid LFU/LRU eviction. *(Paper uses Sentence-BERT/FAISS; this runtime uses fast CPU TF vectors for `< 1 ms` lookup.)*
3. **DRACO 2.0 (Proposed):** Extends DKC-LLM with:
   - Deterministic sensitive-field guard (`_sensitive_signature`: numbers, currencies, units, dates, negations, entities) + fresh-information guard (`_FRESH_INFO`).
   - Upgraded cosine-based semantic cache (`>= 0.85`) gated by sensitive-field equality.
   - Task-level selective recomputation (`_task_key`, `_merge_followup`) and dynamic concise word-limit capping (`_word_limit_cap`).
   - **12-feature 2-layer NumPy GCN (`FastDRACOGNN`)** predicting latency & cost with online Ridge adaptation (**`0.121 ms`** avg inference).
   - **Exact finite-sample Split Conformal Prediction (`SplitConformalCalibrator`, 90% coverage)** with one-sided upper safety bounds and **rolling distribution-shift monitoring (`SHIFT_DETECTED`)**.
   - Header-synchronized per-model `_TokenBucket` (RPM/TPM reserve + post-call `reconcile()`).
   - SQLite experiment persistence (`GET /api/experiments`) and live ablation API (`GET /api/ablation`).

## Key Verified Results (`backend/ablation_results.json`)

- **Cache Safety (18 labelled pairs incl. fresh-info, numeric, entity, negation, date):**
  - `DKC-LLM (τ = 0.85)`: `11 / 11` (`100.0%`) false stale reuse.
  - `DKC-LLM (τ = 0.95)`: `2 / 11` (`18.2%`) false stale reuse.
  - **`DRACO 2.0 (cos ≥ 0.85 + Guard + Fresh)`**: **`0 / 11` (`0.0%`) false stale reuse**, `71.4%` safe recall.
- **Predictor Comparison (40 train / 30 unseen test DAGs):**
  - Historical Mean: `158.35 ms` MAE | Moving Avg (`k=5`): `179.14 ms` | EMA (`α=0.3`): `161.55 ms`
  - **Ridge Regression (tabular):** **`32.09 ms`** MAE ($R^2 = 0.9612$)
  - Gradient Boosting (`sklearn`): `35.12 ms` MAE ($R^2 = 0.9522$)
  - **`FastDRACOGNN` (12-feat GCN):** **`35.40 ms`** MAE ($R^2 = 0.9585$, `77.6%` better than Mean, `0.121 ms`/call)
- **Conformal Validation (200 independent synthetic splits, `n_cal=120`, `n_test=100`, target `90%`):**
  - Mean empirical coverage: **`90.42%`** (`std = 3.92%`, mean width `366.91 ms`).
  - Distribution-shift detector (`+400 ms` shift): **`shift_detected = True`** (`recent_coverage = 25.0%`).
- **Unit Tests:** `python -m unittest discover -s backend/tests -v` → **`5 / 5 OK`**.

## Run Locally

```powershell
# Backend (serves both API and built React UI at http://127.0.0.1:8000)
cd backend
python -m pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000

# Optional Vite dev server (http://127.0.0.1:5173)
cd frontend
npm install
npm run dev
```

## Deploy on Render (Free Auto-Deploy)
Connect `https://github.com/Bhuvanesh-S03/DRACO-` in Render → **New + → Blueprint** (`render.yaml`) → set **`GROQ_API_KEY`** → **Apply**.

## Documentation
- [REPOSITORY_AUDIT_DRACO_2.md](REPOSITORY_AUDIT_DRACO_2.md) — Stage 1 audit & conformal coverage analysis.
- [DKC_VS_DRACO_FINAL_REPORT.md](DKC_VS_DRACO_FINAL_REPORT.md) — Detailed 3-way evaluation report.
- [DRACO_IMPLEMENTATION_AND_JUDGE_GUIDE.md](DRACO_IMPLEMENTATION_AND_JUDGE_GUIDE.md) — Judge defense guide.
