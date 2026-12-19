# DRACO — Complete Implementation Details, Algorithms, Comparison & Judge Defense Guide

**Project Title:** Runtime Cost and Latency Optimization in Multi-Agent LLM Systems Using Risk-Controlled Adaptive Execution  
**System Name:** **DRACO** (Dual-Risk Adaptive Computation Optimization)  
**Primary Methodological Reference:** *Compute-Adaptive Risk Control (CARC): A Finite-Sample Calibration Layer for Early-Exit and Cascade Inference*, IEEE Access, 2026  

---

## 1. Executive Summary (For Judges)

Conventional LLM workflows send every user request—including slightly edited follow-up requests—through a full inference pass or full multi-agent pipeline, repeating expensive LLM calls and inflating both monetary cost and end-to-end latency.

On the other hand, naive semantic caches (like vector-only caching) can silently return **stale or factually wrong answers** when a user changes a single number (e.g., `10 lakh` → `15 lakh`), unit, date, cloud provider (`AWS` → `Azure`), or negation (`with` → `without`).

**DRACO solves both problems** by combining:
1. **Conservative Sensitive-Signature Guarded Reuse** (never reuses if numbers, dates, units, negations, or key entities/terms change).
2. **Cost-Gated Parallel Bullet Decomposition** (splits 3+ independent bullet requirements into up to 3 concurrent subtasks + synthesis *only* when the estimated token budget predicts a real gain).
3. **Per-Model Token-Bucket Rate Limiting & Bounded Retry Control** (prevents parallel waves from crashing on provider `429` limits).
4. **Live Side-by-Side SSE Streaming Comparison** (streams **Standard Direct Execution** vs. **DRACO Optimized Execution** concurrently in real time with measured Time-to-First-Token, total latency, token counts, LLM call counts, and estimated list-price cost).

> **Important Transparency Note for Judges:**  
> The current runnable web application (`backend/` + `frontend/`) is a streamlined, **live Groq SSE comparison platform** (`README.md`). Earlier research-prototype modules (MILP, GAT, DB migrations, simulation-only runners) were removed from the live product path so the application runs reliably against real Groq endpoints, while the earlier `n=20` multi-agent DAG simulation results are preserved separately in `SIMULATION_SUMMARY.json` and strictly labeled `mode: "simulation"`.

---

## 2. Exact Implementation Architecture (Current Codebase)

### 2.1 Repository Structure

| Component | File Path | Responsibility |
| --- | --- | --- |
| **API Entrypoint & SSE** | `backend/app/main.py` | FastAPI v3.0.0 app (`GET /api/health`, `POST /api/compare`), CORS middleware, lifespan startup/shutdown, SSE `StreamingResponse` |
| **Comparison & Optimization Engine** | `backend/app/core/compare.py` | Session cache (`SessionStore`), sensitive signature extraction, prompt compaction, bullet decomposition, token-budget gating, concurrent execution, content check, SSE delta aggregation |
| **Groq Client & Rate Limiter** | `backend/app/core/llm_client.py` | `GroqSettings`, startup `GET /models` verification, shared `httpx.AsyncClient`, `_TokenBucket` (RPM/TPM), `429` `Retry-After` backoff, daily quota detection |
| **Frontend UI** | `frontend/src/App.tsx` | Single-page React + TypeScript + Vite UI rendering side-by-side Standard vs. Optimized streamed outputs, live timers, TTFT, token/cost metrics, and delta summary |
| **Provider Configs** | `config/groq_limits.yaml`, `config/groq_pricing.yaml`, `config/benchmarks.yaml` | Externalized per-model RPM/TPM/timeout/retry limits and USD per-million-token list prices |
| **Simulation Archive** | `SIMULATION_SUMMARY.json` | Preserved `n=20` simulation benchmark statistics (`TestB_CloudUpdate`, `TestC_FrontendUpdate`) across baselines `B1`, `B3R`, `B4`, `B7`, `B8` |

### 2.2 End-to-End Request Flow (`POST /api/compare`)

1. **Request Validation (`CompareRequest`)**: Validates non-blank prompt (`1` to `30,000` chars) and assigns or retrieves `session_id`.
2. **Concurrent Dual-Path Launch (`stream_comparison`)**: Spawns two asynchronous workers via `asyncio.create_task`:
   - `run_standard()`: Calls `GroqClient.complete()` once on `GROQ_STANDARD_MODEL` (`qwen/qwen3.8-27b`, `reasoning_effort: none`, `max_tokens=1000`) with `_final_response_prompt(prompt)`.
   - `run_optimized()`: Acquires per-session `state.lock` and executes the DRACO pipeline (Section 3), streaming tokens back over an `asyncio.Queue` as SSE events (`first_token`, `delta`, `done`, `summary`).
3. **Telemetry & Delta Computation**: After both sides emit `side_end`, computes percentage deltas (`time_percent`, `tokens_percent`, `cost_percent`, `calls_percent`) and emits only telemetry-verified summary points.

---

## 3. Algorithms Used (Internal Mechanics & Complexity)

### Algorithm 1: Normalized Hashing & Sensitive-Signature Guarded Cache (`_normalize`, `_sensitive_signature`, `_find_cache`)
- **Where:** `backend/app/core/compare.py` (lines 94–121)
- **What it does:**
  1. Applies Unicode `NFKC` normalization, casefolding, and punctuation stripping (`_normalize`).
  2. Extracts a 5-tuple **sensitive signature** `_sensitive_signature(text)`:
     - **Numbers & Currencies:** `_NUMBER` regex (e.g., `10000`, `Rs. 15 lakh`, `$100`, `50%`).
     - **Dates:** `_DATE` regex (numeric `YYYY-MM-DD` / `DD/MM/YYYY` and month-day strings).
     - **Units:** `_UNIT` regex (`lakh`, `crore`, `million`, `billion`, `percent`, `usd`, `inr`, `kg`, `km`, etc.).
     - **Negations:** `_NEGATION` regex (`no`, `not`, `never`, `without`, `unless`, `except`, `cannot`, etc.).
     - **Proper Entities & Tech Terms:** `_PROPER_ENTITY` (excluding common capitalized words like `Explain`, `Design`) + `_SENSITIVE_TERM` (`aws`, `azure`, `gcp`, `postgresql`, `react`, `fastapi`, `groq`).
  3. Checks `state.optimized_cache` (up to 8 recent entries per session with TTL):
     - **Hard Gate:** If `entry.sensitive != signature`, reuse is **immediately rejected**—even if text similarity is 99%.
     - If `entry.sensitive == signature`, allows reuse on exact SHA-256 digest match **or** `SequenceMatcher.ratio() >= 0.985` (safe paraphrase/whitespace edit).
- **Complexity:** $O(L + K \cdot L)$ where $L$ is prompt length and $K \le 8$ is the bounded session cache size.

### Algorithm 2: Rule-Based Complexity Classification & Prompt Compaction (`_is_complex`, `_compact_prompt`)
- **Where:** `backend/app/core/compare.py` (lines 136–146)
- **What it does:**
  - Classifies a prompt as complex if `bullet_count >= 3`, OR `word_count > 120`, OR (`word_count > 45` and contains analytical verbs such as `compare`, `evaluate`, `design`, `plan`, `analyze`, `trade-offs`, `requirements`).
  - `_compact_prompt` strips conversational filler (`please`, `kindly`, `could you`, `I would like you to`, etc.) and extra whitespace, recording exact `characters_removed`.
- **Complexity:** $O(L)$ linear pass.

### Algorithm 3: Cost-Gated Bullet Decomposition & Subtask Reuse (`_split_bullets`, `_task_key`, `run_optimized`)
- **Where:** `backend/app/core/compare.py` (lines 124–133, 149–151, 310–374)
- **What it does:**
  1. If `_is_complex(prompt)` and `len(bullets) >= 3`, round-robin partitions bullets into at most **3 independent subtask groups** (`bullet_text[i::3]`).
  2. Checks subtask reuse (`state.task_cache[_task_key(preamble, task)]`) **only if** `stable_history` (`state.last_sensitive == signature`) AND `preamble == state.last_preamble`.
  3. **Token-Budget Gate (prevents over-decomposition overhead):**
     $$\text{expected\_subtasks} = \sum_{p \in \text{pending}} (\hat{T}(p) + 80), \quad \text{synthesis\_est} = \hat{T}(\text{preamble}) + 80|\text{tasks}| + 300$$
     $$\text{direct\_est} = \hat{T}(\text{compact\_prompt}) + 1000$$
     Decomposition runs **only if** $\text{expected\_subtasks} + \text{synthesis\_est} < 0.9 \times \text{direct\_est}$.
  4. Pending subtasks execute concurrently via `asyncio.gather()` (`max_tokens=80` each), then feed into one streamed synthesis call (`max_tokens=1000`). If the gate does not predict $\ge 10\%$ savings, DRACO skips decomposition and executes a single compacted call.
- **Complexity:** $O(|V|)$ with critical-path latency $\max_{p \in \text{pending}} T(p) + T(\text{synthesis})$ bounded by `max_concurrency=3`.

### Algorithm 4: Header-Synchronized Token-Bucket Rate Limiter & Bounded Backoff (`_TokenBucket`, `GroqClient`)
- **Where:** `backend/app/core/llm_client.py` (lines 178–229, 325–449)
- **What it does:**
  - Maintains continuous refill buckets for **RPM** and **TPM**:
    $$r(t) = \min(\text{RPM}, r(t_0) + \Delta t \cdot \tfrac{\text{RPM}}{60}), \quad \tau(t) = \min(\text{TPM}, \tau(t_0) + \Delta t \cdot \tfrac{\text{TPM}}{60})$$
  - Reserves conservative byte-estimated tokens (`ceil(bytes/3) + max_tokens`) *before* every API call and synchronizes capacity from Groq's `x-ratelimit-limit-*` and `x-ratelimit-remaining-*` response headers.
  - On HTTP `429`, parses `Retry-After` / `x-ratelimit-reset-*`, detects daily quota exhaustion (`RateLimitExhausted` → fail fast with reset timestamp), or sleeps with jittered backoff up to `max_retries=8`.
  - Records exact `rate_limit_wait_ms` per call so rate-limit delays are never hidden.

### Algorithm 5: Deterministic Content Check & List-Price Accounting (`_content_check`, `_price`)
- **Where:** `backend/app/core/compare.py` (lines 171–200)
- **What it does:**
  - Verifies whether numbers, dates, proper entities, and sensitive terms from the user prompt appear in the generated answer (`pass` / `partial` / `unavailable`).
  - Computes expenditure strictly from provider-reported `input_tokens` and `output_tokens` multiplied by `config/groq_pricing.yaml` rates, labeled `estimated (list price)`.

### Algorithm 6 (Simulation Archive): CARC / LTT Risk Calibration, Weighted Risk Budget & Speculative CPM (`SIMULATION_SUMMARY.json`)
- **Where:** Evaluated in `SIMULATION_SUMMARY.json` (`mode: "simulation"`, `n_reps: 20`).
- **What it does conceptually & mathematically:**
  - **Learn-then-Test (LTT) + Hoeffding-Bentkus + Holm:** Evaluates a fixed family of candidate policies on $N \ge 120$ independent calibration workflows; certifies a policy only if the finite-sample p-value passes Holm correction under target risk $\alpha$. (If $N < 120$, status must be `UNCERTIFIED`.)
  - **Weighted Risk-Budget Allocation:** Distributes workflow error budget across DAG nodes ($\sum_i w_i = 1$) so critical-path and sink nodes receive tighter error budgets than off-path nodes.
  - **Benefit-Aware Speculation (`B8`):** Speculates downstream only when $P(\text{hit}) \cdot \Delta T_{\text{CPM}} > \text{RollbackCost}$.

---

## 4. What Existing Solutions Do Internally vs. What DRACO Does

| Existing System / Baseline | How It Works Internally | Key Limitation | How DRACO Differs |
| --- | --- | --- | --- |
| **Standard Direct LLM (`B1`)** | Sends the full prompt in one uncached LLM call (or runs every DAG node) on every request/edit. | Repeats full token cost & latency on minor edits; no compaction or reuse. | Compacts filler, checks sensitive-guarded cache, decomposes only when profitable, and reuses unchanged subtasks. |
| **Semantic Cache (`GPTCache`, Bang 2023)** | Embeds query into a dense vector (e.g., SBERT) and returns cached answer if cosine similarity $\ge \theta$. | High embedding similarity can still hide **numeric, date, unit, or negation flips** (e.g., `AWS`→`Azure`, `10 lakh`→`15 lakh`), causing silent factual errors. | Enforces a **hard sensitive-signature equality gate** (`entry.sensitive == signature`) *before* allowing `SequenceMatcher >= 0.985` reuse. |
| **LLM Cascades (`FrugalGPT`, Chen et al. 2023)** | Queries a cheap model first; if a scorer says low confidence, escalates sequentially to stronger models. | Sequential escalation **increases tail latency**; no subtask-level reuse across revisions. | Uses **parallel subtask execution** (gated by token-budget savings) + session subtask caching without sequential cascade stalls. |
| **Single-Turn Routers (`RouteLLM`, Ong et al. ICLR 2025)** | Routes each standalone query to either a strong or weak model using preference-trained classifiers. | Operates on single isolated turns; no edit-aware subtask reuse or rate-limit header synchronization. | Tracks **session state, preamble stability, and per-model RPM/TPM buckets** across iterative refinements. |
| **Multi-Agent Frameworks (`AutoGen`, `MetaGPT`)** | Orchestrates role-playing agents via conversation loops or SOP assembly lines. | Re-executes the entire workflow on any prompt revision; lacks cost-benefit gating before spawning agents. | Only decomposes when $\ge 3$ bullets exist **and** estimated subtask+synthesis cost $< 0.9 \times$ direct cost. |
| **Parallel DAG Compilers (`LLMCompiler`, Kim et al. ICML 2024)** | Decomposes function calls into a DAG and dispatches independent calls concurrently. | Optimizes within a single cold-start query; does not reuse unchanged branches across follow-up edits. | Combines concurrent `asyncio.gather` subtask dispatch with **cross-revision subtask caching** (`state.task_cache`). |
| **CARC (`Jang et al., IEEE Access 2026`)** | Finite-sample Learn-then-Test calibration layer for single-query early-exit / cascade inference. | Built for single-query neural cascades, not multi-agent or iterative prompt workflows. | Adapts CARC's risk-control principle to multi-step workflows (and enforces `UNCERTIFIED` whenever $N < 120$ real calibration samples). |

---

## 5. Measured Results & Honest Evidence

### 5.1 Live Groq Smoke Test (`README.md`, `n=1`, `2026-12-14`, `qwen/qwen3.8-27b`)
- **Prompt:** `"Reply with only the word OK."` (both paths returned `OK`, 0 browser console errors).

| Path | Time to First Token | Total Latency | Tokens | Estimated Cost (List Price) | LLM Calls | Rate-Limit Wait |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Standard** | 375 ms | 375 ms | 21 | $0.000023 | 1 | 0 ms |
| **Optimized (DRACO)** | 281 ms | 281 ms | 21 | $0.000023 | 1 | 0 ms |

*Honest note:* On a trivial 1-word prompt, token count and cost are identical (21 tokens); the 94 ms latency difference on `n=1` is not statistically significant and is never misrepresented as a general speedup.

### 5.2 Preserved Simulation Benchmarks (`SIMULATION_SUMMARY.json`, `mode: "simulation"`, `n=20`)
*(Strictly simulation-mode synthetic timings; kept separate from live Groq metrics.)*

| Scenario (`n=20`) | Baseline (`B1` Standard) | `B3R` (Inc + Route) | `B7` (DRACO) | `B8` (DRACO + Speculation) | Incorrect Reuse |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Test B (`AWS → Azure`)** | 768.70 ms (`$0.0024`) | 529.86 ms (`$0.0006`) | 707.98 ms (`$0.0009`) | **367.49 ms** (`$0.0002`, CV 8.01%) | **0** |
| **Test C (`Frontend Update`)** | 750.95 ms (`$0.0024`) | 528.58 ms (`$0.0005`) | 686.63 ms (`$0.0008`) | **361.46 ms** (CV 9.30%) | **0** |

---

## 6. How to Explain & Defend the Project to Judges

### 6.1 60-Second Pitch
> *"In multi-agent and complex LLM applications, users rarely get their final answer on the first prompt—they iterate, tweak constraints, or rephrase requirements. Standard pipelines re-run everything from scratch, while naive semantic caches risk returning stale answers when a number, date, negation, or cloud provider changes. Our project, **DRACO**, sits between the user and the LLM provider: it guards reuse with a strict sensitive-entity/number/unit/negation signature, compacts conversational filler, decomposes multi-bullet prompts concurrently only when a token-budget gate predicts net savings, and enforces per-model RPM/TPM rate-limit buckets—streaming both Standard and DRACO side by side in real time so every millisecond, token, and dollar is transparently verifiable."*

### 6.2 Live Demo Walkthrough (3 Minutes)
1. **Run 1 (Complex Multi-Bullet Prompt):** Enter a 3+ bullet architecture/analysis prompt. Show both Standard and DRACO streaming live side by side via SSE. Point out TTFT, total latency, tokens, and list-price cost.
2. **Run 2 (Safe Paraphrase / Repeat):** Submit a near-identical phrasing with unchanged numbers/entities. Show DRACO returning an instant session cache hit (`0` LLM calls, `$0` extra cost) while Standard pays full cost again.
3. **Run 3 (Sensitive Numeric / Tech-Term Edit):** Change a single constraint (e.g., `AWS` → `Azure` or `10,000` → `50,000`). Show that DRACO's sensitive signature **blocks stale cache reuse** and safely recomputes, guaranteeing correctness over blind cache hits.

### 6.3 Anticipated Judge Questions & Evidence-Backed Answers

- **Q1: What is your primary research novelty vs. existing tools like GPTCache or LangGraph?**  
  **A:** Our primary contribution is **risk-controlled selective computation**: never trading factual correctness for cache hits. Unlike vector-only caches (`GPTCache`) that rely on cosine similarity thresholds, DRACO enforces a deterministic sensitive-signature barrier (numbers, units, dates, negations, domain entities) *before* allowing near-duplicate or subtask reuse, and gates multi-agent decomposition on a pre-execution token-budget inequality.

- **Q2: Why do some simulation tables show `CERTIFIED` on `B7` while live runs are uncertified?**  
  **A:** Statistical certification under Learn-then-Test (CARC) requires $N \ge 120$ independent calibration workflows with finite-sample Hoeffding-Bentkus + Holm testing. We explicitly separate `SIMULATION_SUMMARY.json` (`mode: "simulation"`) from live Groq inference (`README.md`) and never claim finite-sample statistical certification for live Groq runs without $N \ge 120$ real calibration samples.

- **Q3: How do you handle Groq rate limits when running parallel subtasks?**  
  **A:** `GroqClient` uses a shared `asyncio.Semaphore(max_concurrency=3)` plus a per-model `_TokenBucket(rpm, tpm)` that reserves capacity *before* each HTTP call, updates limits dynamically from `x-ratelimit-*` headers, honors `Retry-After` on `429`, and fails fast with the reset timestamp on daily quota exhaustion.

- **Q4: What are the honest limitations of the current system?**  
  **A:** (1) The session cache is process-local in memory with a 1-hour TTL; (2) partial subtask reuse is intentionally restricted to unchanged bullet requirements with an unchanged preamble and sensitive signature; (3) `_content_check` is a deterministic presence check rather than a full semantic judge; and (4) large-scale real Groq multi-run benchmarks depend on account TPD/RPM quotas.
  