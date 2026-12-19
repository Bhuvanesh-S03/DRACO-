# DRACO — Whole Project File Summary & How to Inspect AI Used

This document summarizes every Markdown report and script/source file currently in `e:\final year project`, and explains how to verify every AI model, provider, and optimization technique used in the project.

---

## 1. Summary of All Markdown (`.md`) Files

| File | Purpose |
| --- | --- |
| [README.md](file:///e:/final%20year%20project/README.md) | Project overview, setup/run commands, Groq configuration (`GROQ_STANDARD_MODEL`, `GROQ_FAST_MODEL`), rate-limit evidence, smoke test (`n=1`), and known limitations. |
| [DRACO_IMPLEMENTATION_AND_JUDGE_GUIDE.md](file:///e:/final%20year%20project/DRACO_IMPLEMENTATION_AND_JUDGE_GUIDE.md) | Complete technical & judge defense guide: system architecture, active algorithms with complexity, internal comparison vs. existing baselines (GPTCache, FrugalGPT, RouteLLM, AutoGen, LLMCompiler, CARC), and Judge Q&A. |
| [QUICK_PERFORMANCE_REPORT.md](file:///e:/final%20year%20project/QUICK_PERFORMANCE_REPORT.md) | Initial 3-case sequential Groq performance & correctness benchmark before fixes, identifying 6 exact bottlenecks with source line references. |
| [QUICK_FIX_REPORT.md](file:///e:/final%20year%20project/QUICK_FIX_REPORT.md) | Before-and-after verification report after applying task-level subtask fingerprinting, updated decomposition gating, and token-bucket reconciliation. |
| [PROJECT_SUMMARY_AND_AI_GUIDE.md](file:///e:/final%20year%20project/PROJECT_SUMMARY_AND_AI_GUIDE.md) | This file: full repository inventory and step-by-step guide to inspecting all AI models and algorithms used. |

---

## 2. Summary of All Script, Source & Config Files

### Backend (`backend/`)
- **[backend/requirements.txt](file:///e:/final%20year%20project/backend/requirements.txt)**: Python dependencies (`fastapi`, `uvicorn`, `httpx`, `pydantic`, `pyyaml`, `python-dotenv`).
- **[backend/app/main.py](file:///e:/final%20year%20project/backend/app/main.py)**: FastAPI v3.0.0 server exposing `GET /api/health` and `POST /api/compare` (SSE `text/event-stream`), managing `GroqClient` lifespan and `SessionStore`.
- **[backend/app/core/compare.py](file:///e:/final%20year%20project/backend/app/core/compare.py)**: Core DRACO engine:
  - Session-scoped cache (`SessionStore`, `SessionState`)
  - Sensitive-signature guard (`_sensitive_signature`: numbers, dates, units, negations, entities, tech terms)
  - Filler compaction (`_compact_prompt`), bullet decomposition (`_split_bullets`), follow-up merging (`_merge_followup`)
  - Task-level fingerprinting (`_task_key` with per-task sensitive signature) & decomposition predictor (`_predict_decomposition`)
  - Concurrent `asyncio.gather` subtask execution + synthesis + `_content_check` + SSE delta streaming.
- **[backend/app/core/llm_client.py](file:///e:/final%20year%20project/backend/app/core/llm_client.py)**: Async Groq OpenAI-compatible streaming client:
  - Verifies configured models against `GET /models` at startup
  - `_TokenBucket(rpm, tpm)` with pre-call conservative token reservation, response-header synchronization, and post-completion `reconcile()` refund
  - Bounded `429` `Retry-After` jittered backoff and daily quota detection (`RateLimitExhausted`).

### Frontend (`frontend/`)
- **[frontend/src/App.tsx](file:///e:/final%20year%20project/frontend/src/App.tsx)**: Single-page React + TypeScript UI consuming `/api/compare` SSE events (`first_token`, `delta`, `done`, `summary`) to display Standard vs. DRACO responses, TTFT, latency, tokens, cost, and reduction points side by side.
- **[frontend/src/main.tsx](file:///e:/final%20year%20project/frontend/src/main.tsx)**, **[frontend/src/index.css](file:///e:/final%20year%20project/frontend/src/index.css)**, **[frontend/vite.config.ts](file:///e:/final%20year%20project/frontend/vite.config.ts)**: Vite/React entrypoint, styling, and `/api` proxy to `:8000`.

### Configuration, Data & Presentation
- **[config/groq_limits.yaml](file:///e:/final%20year%20project/config/groq_limits.yaml)**: Model defaults (`qwen/qwen3.8-27b`), `reasoning_effort: "none"`, RPM/TPM/RPD limits, concurrency (`3`), and retry limits (`8`).
- **[config/groq_pricing.yaml](file:///e:/final%20year%20project/config/groq_pricing.yaml)**: List prices (`$0.80` / 1M input tokens, `$4.00` / 1M output tokens for `qwen/qwen3.8-27b`).
- **[config/benchmarks.yaml](file:///e:/final%20year%20project/config/benchmarks.yaml)**: Benchmark configuration parameters.
- **[SIMULATION_SUMMARY.json](file:///e:/final%20year%20project/SIMULATION_SUMMARY.json)**: Preserved `n=20` simulation benchmark results (`mode: "simulation"`), kept strictly separate from live Groq metrics.
- **[DRACO_Presentation.pptx](file:///e:/final%20year%20project/DRACO_Presentation.pptx)**: 23-slide SMVEC project presentation deck.

---

## 3. How to Find What AI Is Used in This Project

To verify **100% from source files** (no guessing) what AI providers, models, and algorithms are active:

1. **Check Configured LLM Models & Reasoning Mode:**
   - Open [config/groq_limits.yaml](file:///e:/final%20year%20project/config/groq_limits.yaml) → shows `standard_model: qwen/qwen3.8-27b`, `fast_model: qwen/qwen3.8-27b`, and `reasoning_effort: "none"`.
   - Open `.env` (never commit) or [.env.example](file:///e:/final%20year%20project/.env.example) → `GROQ_API_KEY`, `GROQ_BASE_URL` (`https://api.groq.com/openai/v1`), and optional `GROQ_STANDARD_MODEL` / `GROQ_FAST_MODEL` overrides.
2. **Check Live Provider Verification:**
   - Inspect `GroqClient.startup()` in [backend/app/core/llm_client.py](file:///e:/final%20year%20project/backend/app/core/llm_client.py) → sends `GET /models` to Groq at startup and refuses to run unverified models.
   - Inspect `GroqClient.complete()` → sends `POST chat/completions` with `temperature: 0`, `stream: True`, `stream_options: {"include_usage": True}`.
3. **Check Model Pricing:**
   - Open [config/groq_pricing.yaml](file:///e:/final%20year%20project/config/groq_pricing.yaml) → lists exact per-million input/output USD rates used by `_price()`.
4. **Check Active AI/Optimization Logic vs. Removed Research Modules:**
   - Inspect [backend/requirements.txt](file:///e:/final%20year%20project/backend/requirements.txt) and [backend/app/core/compare.py](file:///e:/final%20year%20project/backend/app/core/compare.py):
     - **Active in Live Runtime:** Groq LLM inference (`qwen/qwen3.8-27b`), deterministic regex/entity sensitive-signature guards (`_sensitive_signature`), normalized SHA-256 + `SequenceMatcher` caching, rule-based bullet decomposition, `_predict_decomposition` latency/cost gate, and `_TokenBucket` rate limiting. *(No local embedding/NLI/PyTorch models are loaded in the live Groq server.)*
     - **Simulation Archive Only:** Multi-agent CARC/LTT/speculative execution benchmark statistics are stored solely in [SIMULATION_SUMMARY.json](file:///e:/final%20year%20project/SIMULATION_SUMMARY.json) (`mode: "simulation"`).
