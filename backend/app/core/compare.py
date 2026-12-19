from __future__ import annotations

import asyncio
import hashlib
import math
import re
import time
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Awaitable, Callable, Optional

from app.core.dkc_llm import DKCLLMCache, _vectorize, cosine_similarity
from app.core.experiments import get_experiment_store
from app.core.gnn_conformal import DAGNodeFeatures, get_gnn_predictor
from app.core.llm_client import (
    Completion,
    GroqClient,
    ProviderConfigurationError,
    ProviderRequestError,
    RateLimitConfigurationError,
    RateLimitExhausted,
)

_NUMBER = re.compile(
    r"(?<!\w)(?:(?:rs\.?|inr|usd|[$₹€£])\s*)?\d+(?:[,.]\d+)*(?:\s*(?:[a-zA-Zµ°]+|%))?",
    re.IGNORECASE,
)
_DATE = re.compile(
    r"\b(?:\d{1,4}[-/]\d{1,2}[-/]\d{1,4}|(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{1,2}(?:,?\s+\d{4})?)\b",
    re.IGNORECASE,
)
_NEGATION = re.compile(r"\b(?:no|not|never|without|unless|except|cannot|can't|don't|doesn't|won't|shouldn't)\b", re.I)
_BULLET = re.compile(r"^\s*(?:[-*]|\d+[.)])\s+(.+?)\s*$")
_FILLER = re.compile(
    r"\b(?:please|kindly|I would like you to|I want you to|could you|can you|would you)\b[,: ]*",
    re.IGNORECASE,
)
_COMPLEX_WORDS = re.compile(r"\b(?:compare|evaluate|design|plan|analy[sz]e|trade-?offs|pros and cons|requirements)\b", re.I)
_UNIT = re.compile(
    r"\b(?:lakh|lakhs|crore|crores|million|billion|percent|years?|months?|days?|kg|km|cm|mm|hours?|minutes?|usd|inr|rs\.?)\b|[$₹€£]",
    re.I,
)
_WORD = re.compile(r"\b[\w'-]+\b", re.UNICODE)
_PROPER_ENTITY = re.compile(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*|[A-Z]{2,})\b")
_SENSITIVE_TERM = re.compile(r"\b(?:aws|azure|gcp|postgresql|react|fastapi|groq)\b", re.I)
_CHANGE_VALUE = re.compile(
    r"\b(?:change|update|replace|set)\s+(?:(?P<field>[^.;\n]{1,120}?)\s+from\s+|(?:only\s+)?)"
    r"(?P<old>[^.;\n]{1,60}?)\s+to\s+(?P<new>[^,.;\n]{1,60}?)"
    r"(?=\s+(?:while|keeping|preserving|and\s+(?:keep|preserve))\b|[.;\n]|$)",
    re.I,
)
_FINAL_RESPONSE_INSTRUCTIONS = (
    "Use the original prompt as authoritative. Do not claim explicit data is missing or add rules. "
    "For follow-ups, preserve prior user-provided facts and constraints unless the latest request changes "
    "them; apply only the requested changes. Prior assistant answers are context, not authoritative facts. "
    "Verify calculations from original values at full precision before rounding. Follow the requested format "
    "and word limit, and include the conclusion."
)
_COMMON_CAPITALIZED = {
    "a", "an", "and", "can", "compare", "could", "design", "does", "explain", "give", "help",
    "how", "i", "in", "is", "it", "keep", "list", "please", "provide", "should", "summarize",
    "tell", "the", "what", "when", "where", "which", "who", "why", "would",
}

Emit = Callable[[str, dict[str, Any]], Awaitable[None]]


@dataclass
class CacheEntry:
    digest: str
    normalized: str
    sensitive: tuple[tuple[str, ...], ...]
    answer: str


@dataclass
class ConversationTurn:
    prompt: str
    standard_answer: str = ""
    optimized_answer: str = ""


@dataclass
class StageEstimate:
    samples: int = 0
    latency_ms: float = 0.0
    input_tokens: float = 0.0
    output_tokens: float = 0.0
    rate_limit_wait_ms: float = 0.0
    estimated_cost_usd: float = 0.0
    prompt_bytes: float = 0.0

    def observe(
        self,
        latency_ms: float,
        input_tokens: Optional[int],
        output_tokens: Optional[int],
        rate_limit_wait_ms: float,
        estimated_cost_usd: Optional[float],
        prompt_bytes: Optional[int] = None,
    ) -> None:
        alpha = 0.3
        if self.samples == 0:
            self.latency_ms = latency_ms
            self.input_tokens = float(input_tokens or 0)
            self.output_tokens = float(output_tokens or 0)
            self.rate_limit_wait_ms = rate_limit_wait_ms
            self.estimated_cost_usd = float(estimated_cost_usd or 0)
            self.prompt_bytes = float(prompt_bytes or 0)
        else:
            self.latency_ms += alpha * (latency_ms - self.latency_ms)
            self.input_tokens += alpha * ((input_tokens or 0) - self.input_tokens)
            self.output_tokens += alpha * ((output_tokens or 0) - self.output_tokens)
            self.rate_limit_wait_ms += alpha * (rate_limit_wait_ms - self.rate_limit_wait_ms)
            if estimated_cost_usd is not None:
                self.estimated_cost_usd += alpha * (estimated_cost_usd - self.estimated_cost_usd)
            if prompt_bytes is not None:
                self.prompt_bytes += alpha * (prompt_bytes - self.prompt_bytes)
        self.samples += 1


@dataclass
class SessionState:
    touched_at: float = field(default_factory=time.monotonic)
    last_prompt: str = ""
    merged_prompt: str = ""
    last_sensitive: tuple[tuple[str, ...], ...] = ((), (), (), (), ())
    last_preamble: str = ""
    optimized_cache: list[CacheEntry] = field(default_factory=list)
    dkc_cache: DKCLLMCache = field(
        default_factory=lambda: DKCLLMCache(threshold=0.85, ttl_seconds=86_400.0, max_entries=64)
    )
    task_cache: dict[str, str] = field(default_factory=dict)
    history: list[ConversationTurn] = field(default_factory=list)
    stage_history: dict[str, StageEstimate] = field(default_factory=dict)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class SessionStore:
    def __init__(self, ttl_seconds: int) -> None:
        self.ttl_seconds = ttl_seconds
        self.sessions: dict[str, SessionState] = {}

    def get(self, session_id: str) -> SessionState:
        now = time.monotonic()
        expired = [key for key, value in self.sessions.items() if now - value.touched_at > self.ttl_seconds]
        for key in expired:
            del self.sessions[key]
        state = self.sessions.setdefault(session_id, SessionState())
        state.touched_at = now
        return state


def _normalize(text: str) -> str:
    value = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.sub(r"[^\w\s]", " ", value).split())


def _sensitive_signature(text: str) -> tuple[tuple[str, ...], ...]:
    numbers = tuple(" ".join(match.group(0).casefold().split()) for match in _NUMBER.finditer(text))
    dates = tuple(" ".join(match.group(0).casefold().split()) for match in _DATE.finditer(text))
    units = tuple(match.group(0).casefold() for match in _UNIT.finditer(text))
    negations = tuple(match.group(0).casefold() for match in _NEGATION.finditer(text))
    entities = tuple(
        value.casefold()
        for value in _PROPER_ENTITY.findall(text)
        if value.casefold() not in _COMMON_CAPITALIZED
    ) + tuple(value.casefold() for value in _SENSITIVE_TERM.findall(text))
    return numbers, dates, units, negations, entities


def _signature_diff_reason(
    prev_sig: tuple[tuple[str, ...], ...],
    cur_sig: tuple[tuple[str, ...], ...],
) -> str:
    labels = ("numbers", "dates", "units", "negations", "entities")
    diffs = []
    for name, a, b in zip(labels, prev_sig, cur_sig):
        if a != b:
            diffs.append(f"{name}: {list(a)} -> {list(b)}")
    return "; ".join(diffs) if diffs else "text changed"


_FRESH_INFO = re.compile(
    r"\b(?:today|tonight|yesterday|right now|latest|breaking|current\s+(?:price|time|weather|score|news|rate)|live\s+score|stock\s+price)\b",
    re.I,
)


def _find_cache(state: SessionState, prompt: str) -> Optional[CacheEntry]:
    # Never serve cached answers for explicitly fresh/time-sensitive queries.
    if _FRESH_INFO.search(prompt):
        return None
    normalized = _normalize(prompt)
    signature = _sensitive_signature(prompt)
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    q_vec = _vectorize(normalized)
    best_entry: Optional[CacheEntry] = None
    best_sim = 0.0
    for entry in state.optimized_cache:
        # Hard sensitive-field guard: numbers, dates, units, negations, entities must match.
        if entry.sensitive != signature:
            continue
        if entry.digest == digest:
            return entry
        ratio = SequenceMatcher(None, entry.normalized, normalized).ratio()
        if ratio >= 0.96:
            return entry
        sim = cosine_similarity(q_vec, _vectorize(entry.normalized))
        if sim >= 0.85 and sim > best_sim:
            best_sim = sim
            best_entry = entry
    return best_entry


def _split_bullets(prompt: str) -> tuple[str, list[str]]:
    lines = prompt.splitlines()
    bullet_indexes = [index for index, line in enumerate(lines) if _BULLET.match(line)]
    if len(bullet_indexes) < 3:
        return "", []
    bullet_set = set(bullet_indexes)
    shared_context = "\n".join(line for index, line in enumerate(lines) if index not in bullet_set).strip()
    bullet_text = [_BULLET.match(lines[index]).group(1).strip() for index in bullet_indexes]
    groups = ["\n".join(bullet_text[index::3]) for index in range(3)]
    return shared_context, [group for group in groups if group]


def _is_complex(prompt: str) -> bool:
    words = _WORD.findall(prompt)
    bullet_count = sum(bool(_BULLET.match(line)) for line in prompt.splitlines())
    return bullet_count >= 3 or len(words) > 120 or (len(words) > 45 and bool(_COMPLEX_WORDS.search(prompt)))


def _compact_prompt(prompt: str) -> tuple[str, int]:
    compact = _FILLER.sub("", prompt)
    compact = re.sub(r"[ \t]{2,}", " ", compact)
    compact = re.sub(r"\n{3,}", "\n\n", compact).strip()
    return compact, max(0, len(prompt) - len(compact))


def _task_key(preamble: str, task: str) -> str:
    task_sig = _sensitive_signature(f"{preamble}\n{task}")
    material = f"{_normalize(preamble)}\0{_normalize(task)}\0{task_sig}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _final_response_prompt(original_prompt: str, agent_outputs: Optional[list[str]] = None) -> str:
    sections = []
    if agent_outputs:
        sections.append(
            "Supporting agent outputs (partial extracts only; not authoritative calculations or decisions):\n"
            + "\n\n".join(agent_outputs)
        )
    sections.append(f"Authoritative original user prompt:\n{original_prompt}")
    sections.append(_FINAL_RESPONSE_INSTRUCTIONS)
    return "\n\n".join(sections)


def _merge_followup(base_prompt: str, latest_prompt: str) -> tuple[str, bool]:
    match = _CHANGE_VALUE.search(latest_prompt)
    if match is None:
        return base_prompt, False

    old_value = match.group("old").strip()
    new_value = match.group("new").strip()
    is_numeric = _NUMBER.fullmatch(old_value) is not None and _NUMBER.fullmatch(new_value) is not None
    if not is_numeric and (len(old_value) < 2 or len(new_value) < 2):
        return base_prompt, False
    field_terms = {
        word.casefold()
        for word in _WORD.findall(match.group("field") or "")
        if word.casefold() not in _COMMON_CAPITALIZED and word.casefold() != "only"
    }
    pattern = (
        rf"\b{re.escape(old_value)}\b"
        if not is_numeric and old_value[0].isalnum() and old_value[-1].isalnum()
        else re.escape(old_value)
    )
    lines = base_prompt.splitlines()
    candidates: list[tuple[int, int]] = []
    for index, line in enumerate(lines):
        if re.search(pattern, line, re.I) is None:
            continue
        line_terms = {word.casefold() for word in _WORD.findall(line)}
        overlap = len(field_terms & line_terms)
        if overlap:
            candidates.append((overlap, index))

    if candidates:
        best_score = max(score for score, _ in candidates)
        best = [index for score, index in candidates if score == best_score]
        if len(best) != 1:
            return base_prompt, False
        target_index = best[0]
    else:
        occurrences = list(re.finditer(pattern, base_prompt, re.I))
        if len(occurrences) != 1:
            return base_prompt, False
        target_index = next(
            (index for index, line in enumerate(lines) if re.search(pattern, line, re.I)),
            -1,
        )
        if target_index < 0:
            return base_prompt, False

    lines[target_index] = re.sub(pattern, new_value, lines[target_index], count=1, flags=re.I)
    return "\n".join(lines), True


def _conversation_prompt(
    prompt: str,
    history: tuple[ConversationTurn, ...],
    side: str,
    merged_prompt: Optional[str] = None,
) -> str:
    if not history:
        return prompt

    turns: list[str] = []
    for turn in history:
        turns.append(f"User: {turn.prompt}")
        answer = turn.standard_answer if side == "standard" else turn.optimized_answer
        if answer:
            turns.append(f"Prior {side} assistant answer (unverified context):\n{answer}")
    return (
        "Relevant conversation history:\n"
        + "\n\n".join(turns)
        + (
            f"\n\nMerged user-provided facts and constraints:\n{merged_prompt}"
            if merged_prompt is not None
            else ""
        )
        + f"\n\nLatest user request:\n{prompt}"
    )


def _word_limit_cap(prompt: str) -> int:
    match = re.search(r"\b(?:within|under|in|max(?:imum)?(?:\s+of)?)\s+(\d{2,4})\s+words?\b", prompt, re.I)
    if match is None:
        return 1000
    words = int(match.group(1))
    return min(1000, max(450, int(words * 2.8)))


def _estimate_tokens(text: str) -> int:
    return max(1, (len(text.encode("utf-8")) + 2) // 3)


def _content_check(prompt: str, answer: str) -> str:
    expected_numbers = {
        re.sub(r"^(?:rs\.?|inr|usd|[$₹€£])\s*", "", value, flags=re.IGNORECASE).strip()
        for value in _NUMBER.findall(prompt)
    }
    proper_entities = {
        value for value in _PROPER_ENTITY.findall(prompt)
        if value.casefold() not in _COMMON_CAPITALIZED
    }
    expected = expected_numbers | set(_DATE.findall(prompt)) | proper_entities
    expected |= set(_SENSITIVE_TERM.findall(prompt))
    if not expected:
        return "unavailable"
    normalized_answer = _normalize(answer)
    present = sum(_normalize(value) in normalized_answer for value in expected if _normalize(value))
    if present == len(expected):
        return "pass"
    return "partial" if present else "partial"


def _price(client: GroqClient, model: str, input_tokens: Optional[int], output_tokens: Optional[int]) -> Optional[float]:
    price = client.price_for(model)
    if price is None or input_tokens is None or output_tokens is None:
        return None
    input_rate = price.get("input_usd_per_million")
    output_rate = price.get("output_usd_per_million")
    if not isinstance(input_rate, (float, int)) or not isinstance(output_rate, (float, int)):
        return None
    return (input_tokens * float(input_rate) + output_tokens * float(output_rate)) / 1_000_000


def _history_key(side: str, model: str, stage: str) -> str:
    return f"{side}:{model}:{stage}"


async def _predict_decomposition(
    client: GroqClient,
    model: str,
    direct_prompt: str,
    pending_prompts: list[str],
    synthesis_prompt: str,
    planning_ms: float,
    history: dict[str, StageEstimate],
    max_concurrency: int,
) -> dict[str, Any]:
    direct_stats = history.get(_history_key("optimized", model, "direct"))
    timing = direct_stats
    prices = client.price_for(model)
    if timing is None or timing.samples == 0:
        return {
            "decompose": False,
            "reason": "No historical provider timing; use the direct path on cold start.",
            "direct_latency_ms": None,
            "multi_agent_latency_ms": None,
            "direct_cost_usd": None,
            "multi_agent_cost_usd": None,
            "direct_tokens": None,
            "multi_agent_tokens": None,
        }
    if prices is None:
        return {
            "decompose": False,
            "reason": "Model pricing is unavailable; avoid unpriced extra calls.",
            "direct_latency_ms": None,
            "multi_agent_latency_ms": None,
            "direct_cost_usd": None,
            "multi_agent_cost_usd": None,
            "direct_tokens": None,
            "multi_agent_tokens": None,
        }

    def estimate_input(stage: str, prompt: str) -> int:
        observed = history.get(_history_key("optimized", model, stage))
        if observed and observed.samples and observed.prompt_bytes > 0 and observed.input_tokens > 0:
            return max(
                1,
                math.ceil(
                    len(prompt.encode("utf-8"))
                    * observed.input_tokens
                    / observed.prompt_bytes
                ),
            )
        return _estimate_tokens(prompt)

    def expected_output(stage: str, fallback: int, cap: int) -> int:
        observed = history.get(_history_key("optimized", model, stage))
        if observed is None or observed.samples == 0:
            return fallback
        return min(cap, max(0, round(observed.output_tokens)))

    direct_input = estimate_input("direct", direct_prompt)
    direct_output = expected_output("direct", 1000, 1000)
    direct_tokens = direct_input + direct_output
    direct_cost = _price(client, model, direct_input, direct_output)
    task_output = expected_output("task", 80, 80)
    task_inputs = [estimate_input("task", value) for value in pending_prompts]
    synthesis_input = estimate_input("synthesis", synthesis_prompt)
    synthesis_output = expected_output("synthesis", direct_output, 1000)
    multi_agent_tokens = sum(task_inputs) + len(pending_prompts) * task_output
    multi_agent_tokens += synthesis_input + synthesis_output
    multi_agent_cost = sum(
        _price(client, model, input_tokens, task_output) or 0.0
        for input_tokens in task_inputs
    )
    synthesis_cost = _price(client, model, synthesis_input, synthesis_output)
    if direct_cost is None or synthesis_cost is None:
        return {
            "decompose": False,
            "reason": "Model pricing is incomplete; avoid unpriced extra calls.",
            "direct_latency_ms": None,
            "multi_agent_latency_ms": None,
            "direct_cost_usd": None,
            "multi_agent_cost_usd": None,
            "direct_tokens": direct_tokens,
            "multi_agent_tokens": multi_agent_tokens,
        }
    multi_agent_cost += synthesis_cost

    direct_live_wait = await client.estimate_wait_ms(model, direct_input + direct_output, calls=1)
    direct_latency = timing.latency_ms + max(timing.rate_limit_wait_ms, direct_live_wait)
    validation = history.get(_history_key("optimized", model, "validation"))
    validation_ms = validation.latency_ms if validation and validation.samples else 0.0
    task_stats = history.get(_history_key("optimized", model, "task"))
    task_latency = task_stats.latency_ms if task_stats and task_stats.samples else timing.latency_ms
    task_queue_wait = task_stats.queue_wait_ms if task_stats and task_stats.samples else 0.0
    task_live_wait = (
        await client.estimate_wait_ms(
            model, sum(task_inputs) + len(pending_prompts) * task_output, calls=len(pending_prompts)
        )
        if pending_prompts
        else 0.0
    )
    task_wait = max(
        task_stats.rate_limit_wait_ms if task_stats and task_stats.samples else timing.rate_limit_wait_ms,
        task_live_wait,
    )
    waves = math.ceil(len(pending_prompts) / max(1, max_concurrency)) if pending_prompts else 0
    parallel_history = history.get(_history_key("optimized", model, "parallel_overhead"))
    parallel_overhead = parallel_history.latency_ms if parallel_history and parallel_history.samples else 0.0
    multi_agent_latency = (
        planning_ms
        + waves * (task_latency + task_queue_wait)
        + (task_wait if pending_prompts else 0.0)
        + parallel_overhead
    )
    synthesis_stats = history.get(_history_key("optimized", model, "synthesis"))
    synthesis_latency = (
        synthesis_stats.latency_ms if synthesis_stats and synthesis_stats.samples else timing.latency_ms
    )
    synthesis_live_wait = await client.estimate_wait_ms(model, synthesis_input + synthesis_output, calls=1)
    synthesis_wait = max(
        synthesis_stats.rate_limit_wait_ms if synthesis_stats and synthesis_stats.samples
        else timing.rate_limit_wait_ms,
        synthesis_live_wait,
    )
    multi_agent_latency += synthesis_latency + synthesis_wait + validation_ms
    direct_latency += planning_ms + validation_ms

    # Run fast CPU GNN + finite-sample Split Conformal Prediction on both DAGs
    gnn = get_gnn_predictor()
    speed_prior = 0.45 if "20b" in model else (0.70 if "27b" in model else 1.0)
    direct_nodes = [
        DAGNodeFeatures(
            node_id="direct_0",
            prompt_bytes=len(direct_prompt.encode("utf-8")),
            estimated_tokens=direct_input,
            max_tokens=1000,
            is_reused=False,
            is_synthesis=False,
            depth=0,
            sensitive_count=sum(len(g) for g in _sensitive_signature(direct_prompt)),
            model_speed_prior=speed_prior,
        )
    ]
    direct_pred = gnn.predict(direct_nodes, [], direct_latency, direct_cost)

    ma_nodes: list[DAGNodeFeatures] = []
    ma_edges: list[tuple[int, int]] = []
    for idx, tp in enumerate(pending_prompts):
        ma_nodes.append(
            DAGNodeFeatures(
                node_id=f"task_{idx}",
                prompt_bytes=len(tp.encode("utf-8")),
                estimated_tokens=task_inputs[idx],
                max_tokens=80,
                is_reused=False,
                is_synthesis=False,
                depth=0,
                sensitive_count=sum(len(g) for g in _sensitive_signature(tp)),
                model_speed_prior=speed_prior,
                in_degree=0,
                out_degree=1,
                is_critical_path=(idx == 0 or len(pending_prompts) == 1),
                cache_similarity=0.0,
                cache_freshness=1.0,
            )
        )
        ma_edges.append((idx, len(pending_prompts)))
    ma_nodes.append(
        DAGNodeFeatures(
            node_id="synthesis",
            prompt_bytes=len(synthesis_prompt.encode("utf-8")),
            estimated_tokens=synthesis_input,
            max_tokens=1000,
            is_reused=False,
            is_synthesis=True,
            depth=1,
            sensitive_count=sum(len(g) for g in _sensitive_signature(synthesis_prompt)),
            model_speed_prior=speed_prior,
            in_degree=len(pending_prompts),
            out_degree=0,
            is_critical_path=True,
            cache_similarity=0.0,
            cache_freshness=1.0,
        )
    )
    ma_pred = gnn.predict(ma_nodes, ma_edges, multi_agent_latency, multi_agent_cost)

    ma_lat_upper = ma_pred["latency_ms"]["upper_one_sided"]
    ma_cost_upper = ma_pred["cost_usd"]["upper_one_sided"]
    dir_lat_pred = direct_pred["latency_ms"]["predicted"]
    dir_cost_pred = direct_pred["cost_usd"]["predicted"]
    shift_active = ma_pred["latency_ms"]["shift_detected"] or direct_pred["latency_ms"]["shift_detected"]

    # Conformal uncertainty-aware gate: conservative fallback under distribution shift.
    latency_saving = (not shift_active) and dir_lat_pred > 0 and ma_lat_upper <= dir_lat_pred * 0.9
    cost_saving = (not shift_active) and ma_cost_upper <= dir_cost_pred * 0.9
    should_decompose = latency_saving and cost_saving
    reason = (
        "GNN + Conformal (90%) upper bounds predict >=10% lower latency and cost."
        if should_decompose
        else "GNN + Conformal gate chose direct fast-tier execution (lower upper-bound latency/cost)."
    )
    return {
        "decompose": should_decompose,
        "reason": reason,
        "direct_latency_ms": round(direct_latency, 2),
        "multi_agent_latency_ms": round(multi_agent_latency, 2),
        "direct_cost_usd": round(direct_cost, 8),
        "multi_agent_cost_usd": round(multi_agent_cost, 8),
        "direct_tokens": direct_tokens,
        "multi_agent_tokens": multi_agent_tokens,
        "gnn_conformal": {
            "mode": ma_pred["mode"],
            "inference_ms": round(direct_pred["inference_ms"] + ma_pred["inference_ms"], 3),
            "direct_latency_interval": direct_pred["latency_ms"],
            "multi_agent_latency_interval": ma_pred["latency_ms"],
            "direct_cost_interval": direct_pred["cost_usd"],
            "multi_agent_cost_interval": ma_pred["cost_usd"],
            "calibration_n": ma_pred["latency_ms"]["calibration_n"],
            "status": ma_pred["latency_ms"]["status"],
        },
        "_chosen_direct_emb": direct_pred["_embedding"],
        "_chosen_direct_lat": direct_pred["_pred_lat"],
        "_chosen_direct_cost": direct_pred["_pred_cost"],
        "_chosen_ma_emb": ma_pred["_embedding"],
        "_chosen_ma_lat": ma_pred["_pred_lat"],
        "_chosen_ma_cost": ma_pred["_pred_cost"],
    }


def _usage_metrics(
    client: GroqClient,
    model: str,
    input_tokens: Optional[int],
    output_tokens: Optional[int],
    calls: int,
    rate_wait_ms: float,
    queue_wait_ms: float = 0.0,
) -> dict[str, Any]:
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "llm_calls": calls,
        "estimated_cost_usd": _price(client, model, input_tokens, output_tokens),
        "cost_label": "estimated (list price)",
        "rate_limit_wait_ms": round(rate_wait_ms, 2),
        "queue_wait_ms": round(queue_wait_ms, 2),
        "model": model,
    }


def _combine_tokens(values: list[Optional[int]]) -> Optional[int]:
    if any(value is None for value in values):
        return None
    return sum(value or 0 for value in values)


def _delta(standard: Optional[float], optimized: Optional[float]) -> Optional[float]:
    if standard is None or optimized is None or standard <= 0:
        return None
    return round((standard - optimized) / standard * 100, 1)


def _safe_error(exc: Exception) -> tuple[str, Optional[str]]:
    if isinstance(exc, RateLimitExhausted):
        return str(exc), exc.reset_at
    if isinstance(exc, (ProviderConfigurationError, RateLimitConfigurationError, ProviderRequestError)):
        return str(exc), None
    return "The comparison failed unexpectedly. Check the backend logs and try again.", None


async def stream_comparison(
    prompt: str,
    session_id: str,
    client: GroqClient,
    store: SessionStore,
) -> Any:
    queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()
    state = store.get(session_id)
    history = tuple(state.history[-8:])
    base_prompt = state.merged_prompt or (history[-1].prompt if history else prompt)
    merged_prompt, value_changed = (
        _merge_followup(base_prompt, prompt) if history else (prompt, False)
    )
    merged_context = merged_prompt if value_changed else None
    standard_context = _conversation_prompt(prompt, history, "standard", merged_context)
    optimized_context = _conversation_prompt(prompt, history, "optimized", merged_context)
    cache_prompt = f"{_normalize(merged_prompt)}\0{_normalize(prompt)}"
    stage_history = {
        name: StageEstimate(**vars(value))
        for name, value in state.stage_history.items()
    }
    metrics_by_side: dict[str, dict[str, Any]] = {}
    answers_by_side: dict[str, str] = {}
    metadata: dict[str, dict[str, Any]] = {"standard": {}, "base_paper": {}, "optimized": {}}
    stage_timings: dict[str, dict[str, float]] = {"standard": {}, "base_paper": {}, "optimized": {}}
    stage_usage: dict[str, dict[str, dict[str, Any]]] = {"standard": {}, "base_paper": {}, "optimized": {}}
    stage_observations: list[
        tuple[str, float, Optional[int], Optional[int], float, Optional[float], Optional[int]]
    ] = []
    started_at = time.monotonic()

    async def put(event: str, data: dict[str, Any]) -> None:
        await queue.put((event, data))

    async def stream_delta(side: str, value: str, first_token: list[Optional[float]]) -> None:
        if first_token[0] is None:
            first_token[0] = (time.monotonic() - started_at) * 1000
            await put("first_token", {
                "side": side,
                "time_to_first_token_ms": round(first_token[0], 2),
            })
        await put("delta", {"side": side, "text": value})

    async def timed_complete(
        side: str,
        stage: str,
        model: str,
        stage_prompt: str,
        max_tokens: int,
        on_delta: Optional[Callable[[str], Awaitable[None]]] = None,
    ) -> tuple[Completion, float]:
        call_started = time.monotonic()
        result = await client.complete(model, stage_prompt, max_tokens=max_tokens, on_delta=on_delta)
        call_ms = (time.monotonic() - call_started) * 1000
        provider_ms = max(0.0, call_ms - result.rate_limit_wait_ms - result.queue_wait_ms)
        for name, amount in (
            (f"{stage}_call_ms", call_ms),
            (f"{stage}_provider_ms", provider_ms),
            (f"{stage}_queue_wait_ms", result.queue_wait_ms),
            (f"{stage}_rate_limit_wait_ms", result.rate_limit_wait_ms),
        ):
            stage_timings[side][name] = stage_timings[side].get(name, 0.0) + amount
        stage_observations.append((
            _history_key(side, model, stage),
            provider_ms + result.queue_wait_ms,
            result.input_tokens,
            result.output_tokens,
            result.rate_limit_wait_ms,
            _price(client, model, result.input_tokens, result.output_tokens),
            len(stage_prompt.encode("utf-8")),
        ))
        usage = stage_usage[side].setdefault(stage, {
            "calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "estimated_cost_usd": 0.0,
            "provider_ms": 0.0,
            "queue_wait_ms": 0.0,
            "rate_limit_wait_ms": 0.0,
        })
        usage["calls"] += 1
        usage["input_tokens"] = (
            None if usage["input_tokens"] is None or result.input_tokens is None
            else usage["input_tokens"] + result.input_tokens
        )
        usage["output_tokens"] = (
            None if usage["output_tokens"] is None or result.output_tokens is None
            else usage["output_tokens"] + result.output_tokens
        )
        cost = _price(client, model, result.input_tokens, result.output_tokens)
        usage["estimated_cost_usd"] = (
            None if usage["estimated_cost_usd"] is None or cost is None
            else usage["estimated_cost_usd"] + cost
        )
        usage["provider_ms"] += provider_ms
        usage["queue_wait_ms"] += result.queue_wait_ms
        usage["rate_limit_wait_ms"] += result.rate_limit_wait_ms
        return result, call_ms

    def observe_local_stage(side: str, model: str, stage: str, elapsed_ms: float) -> None:
        stage_timings[side][f"{stage}_ms"] = elapsed_ms
        stage_observations.append((
            _history_key(side, model, stage),
            elapsed_ms,
            None,
            None,
            0.0,
            None,
            None,
        ))

    async def run_standard() -> dict[str, Any]:
        # Fair same-model baseline: uses fast_model (openai/gpt-oss-20b) just like CARC & DRACO
        model = client.settings.fast_model
        started = time.monotonic()
        first_token: list[Optional[float]] = [None]
        result, _ = await timed_complete(
            "standard",
            "direct",
            model,
            f"{standard_context}\n\n{_FINAL_RESPONSE_INSTRUCTIONS}",
            1000,
            lambda value: stream_delta("standard", value, first_token),
        )
        answers_by_side["standard"] = result.text
        validation_started = time.monotonic()
        content_check = _content_check(merged_prompt, result.text)
        observe_local_stage("standard", model, "validation", (time.monotonic() - validation_started) * 1000)
        metrics = _usage_metrics(
            client,
            model,
            result.input_tokens,
            result.output_tokens,
            1,
            result.rate_limit_wait_ms,
            result.queue_wait_ms,
        )
        metrics.update({
            "time_to_first_token_ms": round(first_token[0], 2) if first_token[0] is not None else None,
            "total_ms": round((time.monotonic() - started) * 1000, 2),
            "content_check": content_check,
            "truncated": result.finish_reason == "length",
            "stale_reuse": False,
            "stage_timings_ms": stage_timings["standard"],
            "stage_usage": {
                stage: dict(values)
                for stage, values in stage_usage["standard"].items()
            },
            "execution_plan": {"route": "direct", "reason": "Full uncached baseline call on same model."},
        })
        return metrics

    async def run_base_paper() -> dict[str, Any]:
        """Faithful adaptation of DKC-LLM (Khaliq & Adebayo, IEEE Access 2026):
        Dynamic Knowledge Caching with cosine similarity threshold (tau = 0.85),
        24h TTL freshness check, knowledge-version drift check, and LFU/LRU eviction.
        Uses the exact same base model (fast_model = openai/gpt-oss-20b) as Standard
        and DRACO for fair algorithmic comparison.
        """
        model = client.settings.fast_model
        started = time.monotonic()
        first_token: list[Optional[float]] = [None]
        cur_sig = _sensitive_signature(cache_prompt)
        knowledge_version = "v1"

        lookup = state.dkc_cache.lookup(
            merged_prompt if merged_prompt else prompt,
            knowledge_version=knowledge_version,
            current_sensitive_sig=cur_sig,
        )

        if lookup.hit and lookup.answer is not None:
            for offset in range(0, len(lookup.answer), 48):
                await stream_delta("base_paper", lookup.answer[offset:offset + 48], first_token)
            answers_by_side["base_paper"] = lookup.answer
            content_check = _content_check(merged_prompt, lookup.answer)
            metrics = _usage_metrics(client, model, 0, 0, 0, 0.0, 0.0)
            metrics.update({
                "time_to_first_token_ms": round(lookup.lookup_ms, 2),
                "total_ms": round(lookup.lookup_ms, 2),
                "content_check": content_check,
                "truncated": False,
                "cache_hit": True,
                "stale_reuse": lookup.stale_reuse,
                "dkc_similarity": lookup.similarity,
                "dkc_threshold": lookup.threshold,
                "dkc_stats": state.dkc_cache.stats(),
                "stage_timings_ms": stage_timings["base_paper"],
                "stage_usage": {},
                "execution_plan": {
                    "route": "dkc_cache_hit",
                    "reason": lookup.reason,
                },
            })
            metadata["base_paper"]["stale_reuse"] = lookup.stale_reuse
            metadata["base_paper"]["cache_hit"] = True
            return metrics

        # Cache miss / TTL expired / drift detected -> execute base model call
        result, _ = await timed_complete(
            "base_paper",
            "dkc_miss_call",
            model,
            f"{standard_context}\n\n{_FINAL_RESPONSE_INSTRUCTIONS}",
            1000,
            lambda value: stream_delta("base_paper", value, first_token),
        )
        answers_by_side["base_paper"] = result.text
        state.dkc_cache.store(
            merged_prompt if merged_prompt else prompt,
            result.text,
            knowledge_version=knowledge_version,
            sensitive_sig=cur_sig,
        )
        content_check = _content_check(merged_prompt, result.text)
        metrics = _usage_metrics(
            client,
            model,
            result.input_tokens,
            result.output_tokens,
            1,
            result.rate_limit_wait_ms,
            result.queue_wait_ms,
        )
        metrics.update({
            "time_to_first_token_ms": round(first_token[0], 2) if first_token[0] is not None else None,
            "total_ms": round((time.monotonic() - started) * 1000, 2),
            "content_check": content_check,
            "truncated": result.finish_reason == "length",
            "cache_hit": False,
            "stale_reuse": False,
            "dkc_similarity": lookup.similarity,
            "dkc_threshold": lookup.threshold,
            "dkc_stats": state.dkc_cache.stats(),
            "stage_timings_ms": stage_timings["base_paper"],
            "stage_usage": {
                stage: dict(values)
                for stage, values in stage_usage["base_paper"].items()
            },
            "execution_plan": {
                "route": "dkc_miss",
                "reason": lookup.reason,
            },
        })
        return metrics

    async def run_optimized() -> dict[str, Any]:
        model = client.settings.fast_model
        started = time.monotonic()
        first_token: list[Optional[float]] = [None]
        planning_started = time.monotonic()
        planning_started_pc = time.perf_counter()
        signature = _sensitive_signature(
            merged_prompt if value_changed or not history else f"{merged_prompt}\n{prompt}"
        )
        cached = _find_cache(state, cache_prompt)
        if cached is not None:
            observe_local_stage(
                "optimized",
                model,
                "planning",
                (time.monotonic() - planning_started) * 1000,
            )
            for offset in range(0, len(cached.answer), 48):
                await stream_delta("optimized", cached.answer[offset:offset + 48], first_token)
            answers_by_side["optimized"] = cached.answer
            validation_started = time.monotonic()
            content_check = _content_check(merged_prompt, cached.answer)
            observe_local_stage(
                "optimized",
                model,
                "validation",
                (time.monotonic() - validation_started) * 1000,
            )
            cache_elapsed_ms = round((time.perf_counter() - planning_started_pc) * 1000.0, 2) if "planning_started_pc" in locals() else round((time.monotonic() - started) * 1000, 2)
            metrics = _usage_metrics(client, model, 0, 0, 0, 0)
            metrics.update({
                "time_to_first_token_ms": cache_elapsed_ms,
                "total_ms": cache_elapsed_ms,
                "content_check": content_check,
                "truncated": False,
                "cache_hit": True,
                "stage_timings_ms": dict(stage_timings["optimized"]),
                "stage_usage": {},
                "execution_plan": {"route": "cache", "reason": f"Safe session cache hit ({cache_elapsed_ms:.2f} ms, matching sensitive signature)."},
            })
            metadata["optimized"]["cache_hit"] = True
            return metrics

        preamble, tasks = _split_bullets(merged_prompt) if _is_complex(merged_prompt) else ("", [])
        compact_prompt, characters_removed = _compact_prompt(optimized_context)
        metadata["optimized"]["characters_removed"] = characters_removed
        task_keys = [_task_key(preamble, task) for task in tasks]
        preamble_ok = (
            preamble == state.last_preamble
            and _sensitive_signature(preamble) == _sensitive_signature(state.last_preamble)
        )
        reusable = [
            (index, state.task_cache[key])
            for index, key in enumerate(task_keys)
            if preamble_ok and key in state.task_cache
        ]
        reused_by_index = dict(reusable)
        pending = [
            (index, f"{preamble}\n\nRequirement:\n{task}".strip())
            for index, task in enumerate(tasks)
            if index not in reused_by_index
        ]
        direct_prompt = _final_response_prompt(compact_prompt)
        estimated_outputs = [
            f"Subtask {index + 1}:\n"
            + reused_by_index.get(index, "x" * 240)
            for index in range(len(tasks))
        ]
        estimated_synthesis_prompt = _final_response_prompt(optimized_context, estimated_outputs)
        planning_ms = (time.monotonic() - planning_started) * 1000
        observe_local_stage("optimized", model, "planning", planning_ms)

        if len(tasks) >= 3:
            execution_plan = await _predict_decomposition(
                client,
                model,
                direct_prompt,
                [task_prompt for _, task_prompt in pending],
                estimated_synthesis_prompt,
                planning_ms,
                stage_history,
                client.settings.max_concurrency,
            )
        else:
            execution_plan = {
                "decompose": False,
                "reason": "Prompt does not contain three independent task groups.",
                "direct_latency_ms": None,
                "multi_agent_latency_ms": None,
                "direct_cost_usd": None,
                "multi_agent_cost_usd": None,
                "direct_tokens": None,
                "multi_agent_tokens": None,
            }
        should_decompose = len(tasks) >= 3 and execution_plan["decompose"]
        execution_plan["route"] = "multi_agent" if should_decompose else "direct"
        metadata["optimized"]["execution_plan"] = execution_plan

        results: list[Completion] = []
        reused_count = len(reusable) if should_decompose else 0
        parallel_count = len(pending) if should_decompose else 0

        if should_decompose:
            parallel_started = time.monotonic()
            task_results = await asyncio.gather(
                *(
                    timed_complete("optimized", "task", model, task_prompt, 80)
                    for _, task_prompt in pending
                ),
                return_exceptions=True,
            )
            parallel_ms = (time.monotonic() - parallel_started) * 1000
            observe_local_stage("optimized", model, "parallel_execution", parallel_ms)
            error = next((item for item in task_results if isinstance(item, Exception)), None)
            if error is not None:
                raise error
            completed_tasks = [item for item in task_results if not isinstance(item, Exception)]
            max_task_call_ms = max((item[1] for item in completed_tasks), default=0.0)
            observe_local_stage(
                "optimized",
                model,
                "parallel_overhead",
                max(0.0, parallel_ms - max_task_call_ms),
            )
            results_by_index = dict(reused_by_index)
            for (index, _), (result, _) in zip(pending, completed_tasks):
                results_by_index[index] = result.text
                state.task_cache[task_keys[index]] = result.text
                results.append(result)
            synthesis_prompt = _final_response_prompt(
                optimized_context,
                [
                    f"Subtask {index + 1}:\n{results_by_index[index]}"
                    for index in range(len(tasks))
                ],
            )
            synthesis, _ = await timed_complete(
                "optimized",
                "synthesis",
                model,
                synthesis_prompt,
                _word_limit_cap(merged_prompt),
                lambda value: stream_delta("optimized", value, first_token),
            )
            results.append(synthesis)
            answer = synthesis.text
        else:
            opt_cap = _word_limit_cap(merged_prompt)
            opt_prompt = (
                f"{direct_prompt}\nBe concise."
                if opt_cap < 1000
                else direct_prompt
            )
            result, _ = await timed_complete(
                "optimized",
                "direct",
                model,
                opt_prompt,
                opt_cap,
                lambda value: stream_delta("optimized", value, first_token),
            )
            results.append(result)
            answer = result.text

        # Online update of GNN Ridge readout + Split Conformal residuals from real run
        actual_total_ms = (time.monotonic() - started) * 1000.0
        actual_cost = _price(
            client,
            model,
            _combine_tokens([r.input_tokens for r in results]),
            _combine_tokens([r.output_tokens for r in results]),
        )
        gnn = get_gnn_predictor()
        emb_key = "_chosen_ma_emb" if should_decompose else "_chosen_direct_emb"
        lat_key = "_chosen_ma_lat" if should_decompose else "_chosen_direct_lat"
        cost_key = "_chosen_ma_cost" if should_decompose else "_chosen_direct_cost"
        if emb_key in execution_plan:
            gnn.observe(
                execution_plan[emb_key],
                float(execution_plan[lat_key]),
                float(execution_plan[cost_key]),
                actual_total_ms,
                actual_cost,
            )
        else:
            # Cold-start direct run: also seed the GNN + Conformal calibrator immediately
            sp = 0.45 if "20b" in model else (0.70 if "27b" in model else 1.0)
            cs_nodes = [
                DAGNodeFeatures(
                    node_id="direct_0",
                    prompt_bytes=len(direct_prompt.encode("utf-8")),
                    estimated_tokens=_estimate_tokens(direct_prompt),
                    max_tokens=_word_limit_cap(merged_prompt),
                    is_reused=False,
                    is_synthesis=False,
                    depth=0,
                    sensitive_count=sum(len(g) for g in _sensitive_signature(direct_prompt)),
                    model_speed_prior=sp,
                )
            ]
            cs_pred = gnn.predict(cs_nodes, [], actual_total_ms, actual_cost or 0.0)
            gnn.observe(
                cs_pred["_embedding"],
                float(cs_pred["_pred_lat"]),
                float(cs_pred["_pred_cost"]),
                actual_total_ms,
                actual_cost,
            )
            execution_plan["gnn_conformal"] = {
                "mode": cs_pred["mode"],
                "inference_ms": cs_pred["inference_ms"],
                "direct_latency_interval": cs_pred["latency_ms"],
                "calibration_n": cs_pred["latency_ms"]["calibration_n"],
                "status": cs_pred["latency_ms"]["status"],
            }
        # Strip non-JSON-serializable numpy embeddings before emitting SSE events
        for k in list(execution_plan.keys()):
            if k.startswith("_chosen_"):
                execution_plan.pop(k, None)

        state.last_prompt = prompt
        state.merged_prompt = merged_prompt
        state.last_sensitive = signature
        state.last_preamble = preamble
        answers_by_side["optimized"] = answer
        normalized = _normalize(cache_prompt)
        state.optimized_cache.insert(0, CacheEntry(
            digest=hashlib.sha256(normalized.encode("utf-8")).hexdigest(),
            normalized=normalized,
            sensitive=_sensitive_signature(cache_prompt),
            answer=answer,
        ))
        del state.optimized_cache[8:]

        validation_started = time.monotonic()
        content_check = _content_check(merged_prompt, answer)
        observe_local_stage("optimized", model, "validation", (time.monotonic() - validation_started) * 1000)
        metrics = _usage_metrics(
            client,
            model,
            _combine_tokens([result.input_tokens for result in results]),
            _combine_tokens([result.output_tokens for result in results]),
            len(results),
            sum(result.rate_limit_wait_ms for result in results),
            sum(result.queue_wait_ms for result in results),
        )
        metrics.update({
            "time_to_first_token_ms": round(first_token[0], 2) if first_token[0] is not None else None,
            "total_ms": round((time.monotonic() - started) * 1000, 2),
            "content_check": content_check,
            "truncated": results[-1].finish_reason == "length",
            "stage_timings_ms": dict(stage_timings["optimized"]),
            "stage_usage": {
                stage: dict(values)
                for stage, values in stage_usage["optimized"].items()
            },
            "execution_plan": execution_plan,
            "reused_subtasks": reused_count,
        })
        metadata["optimized"].update({
            "reused_subtasks": reused_count,
            "parallel_tasks": parallel_count,
        })
        return metrics

    async def worker(side: str, operation: Callable[[], Awaitable[dict[str, Any]]]) -> None:
        try:
            if side == "optimized":
                async with state.lock:
                    metrics = await operation()
            else:
                metrics = await operation()
            metrics_by_side[side] = metrics
            await put("done", {"side": side, "metrics": metrics})
        except (
            ProviderConfigurationError,
            RateLimitConfigurationError,
            RateLimitExhausted,
            ProviderRequestError,
        ) as exc:
            message, reset_at = _safe_error(exc)
            if reset_at:
                message = f"{message} Resets at {reset_at}."
            metrics = {
                "time_to_first_token_ms": None,
                "total_ms": round((time.monotonic() - started_at) * 1000, 2),
                "input_tokens": None,
                "output_tokens": None,
                "llm_calls": 0,
                "estimated_cost_usd": None,
                "cost_label": "estimated (list price)",
                "rate_limit_wait_ms": 0,
                "queue_wait_ms": 0,
                "model": client.settings.standard_model if side == "standard" else client.settings.fast_model,
                "content_check": "unavailable",
                "error": message,
                "reset_at": reset_at,
            }
            metrics_by_side[side] = metrics
            await put("done", {"side": side, "metrics": metrics, "error": message, "reset_at": reset_at})
        except Exception:
            import logging

            logging.getLogger("draco.compare").exception("Unhandled comparison failure for side=%s", side)
            message = "The comparison failed unexpectedly. Check the backend logs and try again."
            metrics = {
                "time_to_first_token_ms": None,
                "total_ms": round((time.monotonic() - started_at) * 1000, 2),
                "input_tokens": None,
                "output_tokens": None,
                "llm_calls": 0,
                "estimated_cost_usd": None,
                "cost_label": "estimated (list price)",
                "rate_limit_wait_ms": 0,
                "model": client.settings.standard_model if side == "standard" else client.settings.fast_model,
                "content_check": "unavailable",
                "error": message,
            }
            metrics_by_side[side] = metrics
            await put("done", {"side": side, "metrics": metrics, "error": message})
        finally:
            await put("side_end", {"side": side})

    tasks_running = [
        asyncio.create_task(worker("standard", run_standard)),
        asyncio.create_task(worker("base_paper", run_base_paper)),
        asyncio.create_task(worker("optimized", run_optimized)),
    ]
    ended = 0
    try:
        while ended < 3:
            item = await queue.get()
            if item is None:
                continue
            event, data = item
            if event == "side_end":
                ended += 1
                continue
            yield event, data
    finally:
        for task in tasks_running:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks_running, return_exceptions=True)

    if answers_by_side:
        state.last_prompt = prompt
        state.merged_prompt = merged_prompt
        state.history.append(ConversationTurn(
            prompt=prompt,
            standard_answer=answers_by_side.get("standard", ""),
            optimized_answer=answers_by_side.get("optimized", ""),
        ))
        del state.history[:-8]

    for stage, latency_ms, input_tokens, output_tokens, rate_wait_ms, cost, prompt_bytes in stage_observations:
        state.stage_history.setdefault(stage, StageEstimate()).observe(
            latency_ms,
            input_tokens,
            output_tokens,
            rate_wait_ms,
            cost,
            prompt_bytes,
        )

    standard = metrics_by_side.get("standard", {})
    base_paper = metrics_by_side.get("base_paper", {})
    optimized = metrics_by_side.get("optimized", {})
    standard_cost = standard.get("estimated_cost_usd")
    base_cost = base_paper.get("estimated_cost_usd")
    optimized_cost = optimized.get("estimated_cost_usd")
    standard_tokens = None
    base_tokens = None
    optimized_tokens = None
    if isinstance(standard.get("input_tokens"), int) and isinstance(standard.get("output_tokens"), int):
        standard_tokens = standard["input_tokens"] + standard["output_tokens"]
    if isinstance(base_paper.get("input_tokens"), int) and isinstance(base_paper.get("output_tokens"), int):
        base_tokens = base_paper["input_tokens"] + base_paper["output_tokens"]
    if isinstance(optimized.get("input_tokens"), int) and isinstance(optimized.get("output_tokens"), int):
        optimized_tokens = optimized["input_tokens"] + optimized["output_tokens"]
    deltas = {
        "time_percent": _delta(standard.get("total_ms"), optimized.get("total_ms")),
        "tokens_percent": _delta(standard_tokens, optimized_tokens),
        "cost_percent": _delta(standard_cost, optimized_cost),
        "calls_percent": _delta(standard.get("llm_calls"), optimized.get("llm_calls")),
        "vs_carc_time_percent": _delta(base_paper.get("total_ms"), optimized.get("total_ms")),
        "vs_carc_tokens_percent": _delta(base_tokens, optimized_tokens),
        "vs_carc_cost_percent": _delta(base_cost, optimized_cost),
        "vs_carc_calls_percent": _delta(base_paper.get("llm_calls"), optimized.get("llm_calls")),
    }
    points: list[str] = []
    # Explicit per-algorithm decision & latency breakdown
    std_ms = standard.get("total_ms")
    std_rl = standard.get("rate_limit_wait_ms") or 0.0
    std_q = standard.get("queue_wait_ms") or 0.0
    if isinstance(std_ms, (int, float)):
        std_prov = max(0.0, std_ms - std_rl - std_q)
        points.append(
            f"STANDARD ({std_ms:.0f} ms): Uncached direct call "
            f"(provider={std_prov:.0f} ms, queue={std_q:.0f} ms, rate-limit wait={std_rl:.0f} ms)."
        )
    dkc_plan = base_paper.get("execution_plan") or {}
    if dkc_plan.get("reason"):
        points.append(f"DKC-LLM: {dkc_plan['reason']}")
    if metadata["base_paper"].get("stale_reuse"):
        prev_entry = state.optimized_cache[1] if len(state.optimized_cache) >= 2 else (state.optimized_cache[0] if state.optimized_cache else None)
        diff_txt = _signature_diff_reason(
            prev_entry.sensitive if prev_entry is not None else ((), (), (), (), ()),
            _sensitive_signature(cache_prompt),
        )
        points.append(
            f"Why DRACO missed while DKC-LLM hit: DRACO sensitive guard blocked reuse ({diff_txt}) to prevent stale output."
        )
    if metadata["optimized"].get("cache_hit"):
        points.append("DRACO: Exact/safe session cache hit (matching sensitive signature, served from local RAM).")
    execution_plan = metadata["optimized"].get("execution_plan", {})
    if execution_plan.get("route") == "direct" and execution_plan.get("reason"):
        points.append(f"Bypassed decomposition: {execution_plan['reason']}")
    gnn_info = execution_plan.get("gnn_conformal")
    if isinstance(gnn_info, dict):
        iv = gnn_info.get("direct_latency_interval") or {}
        if iv:
            points.append(
                f"GNN + Conformal (90%): pred {iv['predicted']:.0f} ms "
                f"[{iv['lower']:.0f}–{iv['upper']:.0f} ms], n={gnn_info.get('calibration_n', 0)} "
                f"({gnn_info.get('status', 'CALIBRATING')}, {gnn_info.get('inference_ms', 0):.2f} ms overhead)."
            )
    if metadata["optimized"].get("reused_subtasks", 0):
        points.append(f"Reused {metadata['optimized']['reused_subtasks']} unchanged subtask result(s) in this session.")
    if metadata["optimized"].get("parallel_tasks", 0) > 1:
        points.append(f"Ran {metadata['optimized']['parallel_tasks']} independent subtasks concurrently.")
    if standard_tokens is not None and optimized_tokens is not None and standard_tokens > optimized_tokens:
        points.append(f"Used {standard_tokens - optimized_tokens} fewer measured tokens.")
    if standard.get("llm_calls") and optimized.get("llm_calls", 0) < standard["llm_calls"]:
        points.append(f"Avoided {standard['llm_calls'] - optimized.get('llm_calls', 0)} LLM call(s).")
    if (
        isinstance(standard_cost, (int, float))
        and isinstance(optimized_cost, (int, float))
        and standard_cost > optimized_cost
    ):
        points.append("Reduced estimated list-price cost for this run.")
    if (
        isinstance(standard.get("total_ms"), (int, float))
        and isinstance(optimized.get("total_ms"), (int, float))
        and standard["total_ms"] > optimized["total_ms"]
    ):
        points.append("Completed the optimized path sooner in this run.")
    if metadata["optimized"].get("characters_removed", 0):
        points.append(f"Removed {metadata['optimized']['characters_removed']} filler characters before inference.")
    exp_id = ""
    try:
        workload_tag = (
            "cache_repeat"
            if metadata["optimized"].get("cache_hit")
            else ("incremental_edit" if value_changed or history else "cold_start")
        )
        exp_id = get_experiment_store().log_run(
            session_id=session_id,
            model_version=client.settings.fast_model,
            workload_type=workload_tag,
            prompt=prompt,
            standard=standard,
            dkc=base_paper,
            draco=optimized,
            deltas=deltas,
        )
    except Exception:
        pass
    yield "summary", {"session_id": session_id, "experiment_id": exp_id, "points": points, "deltas": deltas}
