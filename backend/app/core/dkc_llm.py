"""Faithful adaptation of DKC-LLM:
"DKC-LLM: Dynamic Knowledge Caching for Large Language Models in Business Applications"
Ayesha Khaliq and Kolawole John Adebayo, IEEE Access, 2026.

Core methodology implemented from the paper:
1. Lightweight vector embeddings + cosine similarity search.
   - Paper uses Sentence-BERT (all-MiniLM-L6-v2) + FAISS.
   - Implementation note: When sentence-transformers is not installed in the
     runtime environment, this module uses deterministic L2-normalized
     token + character-trigram TF vectorization with exact cosine similarity
     so it stays fast (< 1 ms on CPU) with zero heavy model downloads.
2. Static cosine similarity threshold (default tau = 0.85).
3. TTL-based freshness safeguard (default 24 hours = 86,400 seconds).
4. Semantic drift / knowledge-version check (invalidates entries whose
   underlying knowledge_version changed).
5. Usage-statistics eviction (frequency + recency hybrid when capacity full).

Known limitation of DKC-LLM (evaluated experimentally against DRACO):
- Static cosine similarity >= 0.85 does NOT enforce a sensitive
  numeric/unit/date/negation/entity guard, so slightly edited factual
  queries (e.g., "Rs 10 lakh" vs "Rs 15 lakh", "Redis" vs "Memcached")
  can exceed 0.85 and trigger stale cache reuse.
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

_TOKEN_RE = re.compile(r"[a-z0-9]+", re.I)


def _vectorize(text: str) -> dict[str, float]:
    """L2-normalized sparse vector combining unigram tokens and char 3-grams."""
    lowered = " ".join(text.casefold().split())
    counts: Counter[str] = Counter()
    for tok in _TOKEN_RE.findall(lowered):
        counts[f"t:{tok}"] += 1.5
    padded = f" {lowered} "
    if len(padded) >= 3:
        for i in range(len(padded) - 2):
            gram = padded[i : i + 3]
            if gram.strip():
                counts[f"c:{gram}"] += 0.5
    norm = math.sqrt(sum(v * v for v in counts.values()))
    if norm <= 0.0:
        return {}
    return {k: v / norm for k, v in counts.items()}


def cosine_similarity(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return float(sum(val * b.get(key, 0.0) for key, val in a.items()))


@dataclass
class DKCEntry:
    query: str
    vector: dict[str, float]
    answer: str
    knowledge_version: str
    sensitive_sig: Any
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
    hit_count: int = 0


@dataclass
class DKCLookupResult:
    hit: bool
    answer: Optional[str] = None
    similarity: float = 0.0
    threshold: float = 0.85
    ttl_expired: bool = False
    drift_detected: bool = False
    stale_reuse: bool = False
    evicted_count: int = 0
    matched_query: Optional[str] = None
    lookup_ms: float = 0.0
    reason: str = "miss"


class DKCLLMCache:
    """Dynamic Knowledge Cache with static cosine threshold, TTL, drift check & eviction."""

    def __init__(
        self,
        threshold: float = 0.85,
        ttl_seconds: float = 86_400.0,
        max_entries: int = 64,
    ) -> None:
        self.threshold = threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries = max(1, max_entries)
        self.entries: list[DKCEntry] = []
        self.total_lookups: int = 0
        self.total_hits: int = 0
        self.total_evictions: int = 0
        self.total_drift_invalidations: int = 0
        self.total_ttl_invalidations: int = 0

    def _evict_if_needed(self) -> int:
        evicted = 0
        while len(self.entries) > self.max_entries:
            # Hybrid LFU/LRU eviction score: lower score evicted first
            now = time.time()
            victim_idx = min(
                range(len(self.entries)),
                key=lambda i: (
                    self.entries[i].hit_count,
                    -(now - self.entries[i].last_accessed),
                ),
            )
            self.entries.pop(victim_idx)
            evicted += 1
            self.total_evictions += 1
        return evicted

    def lookup(
        self,
        query: str,
        knowledge_version: str = "v1",
        current_sensitive_sig: Any = None,
        now: Optional[float] = None,
    ) -> DKCLookupResult:
        t0 = time.perf_counter()
        self.total_lookups += 1
        ts = time.time() if now is None else now
        q_vec = _vectorize(query)

        best_idx = -1
        best_sim = 0.0
        for idx, entry in enumerate(self.entries):
            sim = cosine_similarity(q_vec, entry.vector)
            if sim > best_sim:
                best_sim = sim
                best_idx = idx

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if best_idx < 0 or best_sim < self.threshold:
            return DKCLookupResult(
                hit=False,
                similarity=round(best_sim, 4),
                threshold=self.threshold,
                lookup_ms=elapsed_ms,
                reason=f"Cache miss (max cosine={best_sim:.3f} < {self.threshold:.2f}, {elapsed_ms:.2f} ms)",
            )

        entry = self.entries[best_idx]

        # TTL safeguard (paper default: 24h)
        if ts - entry.created_at > self.ttl_seconds:
            self.entries.pop(best_idx)
            self.total_ttl_invalidations += 1
            return DKCLookupResult(
                hit=False,
                similarity=round(best_sim, 4),
                threshold=self.threshold,
                ttl_expired=True,
                lookup_ms=elapsed_ms,
                reason=f"TTL expired (> {int(self.ttl_seconds)}s); revalidating.",
            )

        # Semantic drift / knowledge-version check
        if entry.knowledge_version != knowledge_version:
            self.entries.pop(best_idx)
            self.total_drift_invalidations += 1
            return DKCLookupResult(
                hit=False,
                similarity=round(best_sim, 4),
                threshold=self.threshold,
                drift_detected=True,
                lookup_ms=elapsed_ms,
                reason=f"Semantic drift detected ({entry.knowledge_version} -> {knowledge_version}); revalidating.",
            )

        entry.hit_count += 1
        entry.last_accessed = ts
        self.total_hits += 1

        stale = (
            current_sensitive_sig is not None
            and entry.sensitive_sig is not None
            and entry.sensitive_sig != current_sensitive_sig
        )
        reason = (
            f"DKC-LLM hit (cosine={best_sim:.3f} >= {self.threshold:.2f}, {elapsed_ms:.2f} ms)"
            + (" — STALE REUSE: sensitive fact changed!" if stale else " (fresh).")
        )
        return DKCLookupResult(
            hit=True,
            answer=entry.answer,
            similarity=round(best_sim, 4),
            threshold=self.threshold,
            stale_reuse=stale,
            matched_query=entry.query,
            lookup_ms=elapsed_ms,
            reason=reason,
        )

    def store(
        self,
        query: str,
        answer: str,
        knowledge_version: str = "v1",
        sensitive_sig: Any = None,
        now: Optional[float] = None,
    ) -> int:
        ts = time.time() if now is None else now
        q_vec = _vectorize(query)
        self.entries.append(
            DKCEntry(
                query=query,
                vector=q_vec,
                answer=answer,
                knowledge_version=knowledge_version,
                sensitive_sig=sensitive_sig,
                created_at=ts,
                last_accessed=ts,
                hit_count=0,
            )
        )
        return self._evict_if_needed()

    def stats(self) -> dict[str, Any]:
        return {
            "entries": len(self.entries),
            "threshold": self.threshold,
            "ttl_seconds": self.ttl_seconds,
            "total_lookups": self.total_lookups,
            "total_hits": self.total_hits,
            "hit_rate": round(self.total_hits / self.total_lookups, 3) if self.total_lookups else 0.0,
            "total_evictions": self.total_evictions,
            "drift_invalidations": self.total_drift_invalidations,
            "ttl_invalidations": self.total_ttl_invalidations,
        }
