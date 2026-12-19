# DRACO

DRACO compares one direct Groq answer with a rule-based wrapper intended to reduce time and token cost. Both answers stream side by side from a single page; there are no simulation, benchmark, history, or research modes.

## How the wrapper works

The Standard path sends the original prompt in one streamed call. The Optimized path first checks a session-scoped exact/near-duplicate cache, then applies conservative change checks before any reuse. It removes only common filler, uses one capped call for ordinary prompts, and may split three or more independent bullet requirements into at most three parallel calls followed by a synthesis call when its token-budget estimate predicts a meaningful gain. Numeric, unit, date, or negation changes disable answer and subtask reuse. A deterministic content check looks for numbers and named terms from the prompt in each answer.

Cost is computed from provider-reported token usage and the list prices in `config/groq_pricing.yaml`; it is labeled **estimated (list price)**. Missing provider usage or price data remains unavailable rather than being inferred. The rate limiter's conservative byte-based token estimate is used only to reserve TPM capacity, never as displayed usage or cost.

## Implemented and removed algorithms

Kept in the request path: normalized prompt hashing, near-duplicate matching guarded by number/unit/date/negation signatures, deterministic complexity classification, rule-based bullet decomposition, a concurrency cap, per-model RPM/TPM buckets, bounded retry handling, token-usage cost calculation, and the lightweight content check.

Removed from the product path: database/history and migrations, WebSockets, DAG workflows, model-training/calibration, GradientBoosting/LogisticRegression, GAT, MILP, speculation, heavy NLP, LLM planning/update extraction, quality judging, and benchmark/reporting pages and scripts. They are not loaded by the current application.

## Architecture

FastAPI exposes `/api/compare` as an SSE stream and `/api/health`; one shared `httpx.AsyncClient` verifies configured models against Groq's model list once at startup and serves both concurrent answer paths. The React/Vite page renders those streams, real usage metrics, and only telemetry-supported reduction points. Session cache is in memory with a TTL and is process-local.

## Configuration

Copy `.env.example` to `.env` and set `GROQ_API_KEY`; `.env` is ignored by Git and must not be committed. `GROQ_STANDARD_MODEL` and `GROQ_FAST_MODEL` default to `qwen/qwen3.8-27b`, with `reasoning_effort: none` configured. Model IDs are checked against `GET /models` at startup. The configured model must also have pricing in `config/groq_pricing.yaml`.

`config/groq_limits.yaml` records the available limit evidence. The configured RPM of 10 is Groq's published Developer-plan base for this model, not an account-verified value; the source URL and access date are in the YAML. RPD (1000) and TPM (8000) came from previously observed account response headers. TPD remains unknown because it is not included in those documented headers. The local token bucket requires only RPM and TPM; daily quota exhaustion is handled from Groq's 429 response and surfaced as an error. The default concurrency cap is 3 and the retry limit is 8.

## Run

```powershell
cd backend
python -m pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

In another terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. FastAPI docs are at `http://127.0.0.1:8000/docs`.

## Measured results and limits

### Real Groq smoke test

One live UI run (**n=1**, 2026-12-14) used the prompt “Reply with only the word OK.” Both paths completed on `qwen/qwen3.8-27b` and returned `OK`; the browser reported no console errors.

| Path | First token | Total | Tokens | Estimated cost (list price) | Calls | Rate-limit wait |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 375 ms | 375 ms | 21 | $0.000023 | 1 | 0 ms |
| Optimized | 281 ms | 281 ms | 21 | $0.000023 | 1 | 0 ms |

This tiny single-run prompt measured lower latency for Optimized, but tokens and estimated cost were equal; it is not statistically meaningful and does not establish a general performance or savings improvement. The content check reported `partial` for both answers. Account-specific TPD remains unknown, so no larger smoke run is claimed. RPM uses the published model baseline noted above, not a value verified from the account Console.

### Earlier measurements (OpenRouter, not comparable)

No headline numbers are reproduced. The archived OpenRouter trace JSON/CSV were empty, and the remaining aggregate evidence lacked provider, model, date, and sample-size fields needed to verify attribution. It is not comparable to the current Groq-only path.

## Known limitations

- Session cache is process-local and expires after one hour by default; run a single backend worker if cache continuity matters.
- Partial reuse is intentionally restricted to unchanged bullet requirements with an unchanged preamble and unchanged sensitive-value signature. Other edits recompute rather than risk stale output.
- The content check is a simple presence check, not a correctness or safety evaluation.
- Performance and savings have not been established by real Groq runs. Optimized output caps and decomposition can be unsuitable for prompts that require very long answers.
- If account limits are completed later, re-run the three real smoke prompts and record measured values before making performance claims.
