"""SQLite-backed experiment history & reproducibility logger for DRACO.

Stores every 3-way comparison run (Standard vs. DKC-LLM vs. DRACO) with:
- experiment_id, timestamp, session_id, algorithm_version, model_version
- prompt_preview, workload_type, cache_mode
- per-algorithm latency, tokens, cost, calls, cache_hit, stale_reuse, content_check
- gnn_conformal status and errors
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

DB_PATH = Path(__file__).resolve().parents[2] / "experiments.db"
ALGORITHM_VERSION = "draco-v4.0-gnn-conformal-dkc"


class ExperimentStore:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    experiment_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    algorithm_version TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    workload_type TEXT NOT NULL,
                    prompt_preview TEXT NOT NULL,
                    standard_json TEXT NOT NULL,
                    dkc_json TEXT NOT NULL,
                    draco_json TEXT NOT NULL,
                    deltas_json TEXT NOT NULL,
                    draco_beat_standard INTEGER NOT NULL,
                    draco_beat_dkc INTEGER NOT NULL,
                    notes TEXT
                )
                """
            )
            conn.commit()

    def log_run(
        self,
        *,
        session_id: str,
        model_version: str,
        workload_type: str,
        prompt: str,
        standard: dict[str, Any],
        dkc: dict[str, Any],
        draco: dict[str, Any],
        deltas: dict[str, Any],
        notes: Optional[str] = None,
    ) -> str:
        exp_id = f"exp-{uuid.uuid4().hex[:10]}"
        created_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        def _compact(m: dict[str, Any]) -> dict[str, Any]:
            return {
                "total_ms": m.get("total_ms"),
                "ttft_ms": m.get("time_to_first_token_ms"),
                "input_tokens": m.get("input_tokens"),
                "output_tokens": m.get("output_tokens"),
                "llm_calls": m.get("llm_calls"),
                "estimated_cost_usd": m.get("estimated_cost_usd"),
                "rate_limit_wait_ms": m.get("rate_limit_wait_ms"),
                "content_check": m.get("content_check"),
                "stale_reuse": bool(m.get("stale_reuse")),
                "truncated": bool(m.get("truncated")),
                "route": (m.get("execution_plan") or {}).get("route"),
                "cache_hit": bool(m.get("cache_hit")),
                "gnn_conformal": (m.get("execution_plan") or {}).get("gnn_conformal"),
                "error": m.get("error"),
            }

        s_ms = standard.get("total_ms")
        k_ms = dkc.get("total_ms")
        d_ms = draco.get("total_ms")
        beat_std = 1 if (isinstance(s_ms, (int, float)) and isinstance(d_ms, (int, float)) and d_ms < s_ms) else 0
        beat_dkc = 1 if (isinstance(k_ms, (int, float)) and isinstance(d_ms, (int, float)) and d_ms < k_ms) else 0

        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO experiments (
                    experiment_id, created_at, session_id, algorithm_version,
                    model_version, workload_type, prompt_preview,
                    standard_json, dkc_json, draco_json, deltas_json,
                    draco_beat_standard, draco_beat_dkc, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    exp_id,
                    created_at,
                    session_id,
                    ALGORITHM_VERSION,
                    model_version,
                    workload_type,
                    prompt.strip().replace("\n", " ")[:140],
                    json.dumps(_compact(standard)),
                    json.dumps(_compact(dkc)),
                    json.dumps(_compact(draco)),
                    json.dumps(deltas),
                    beat_std,
                    beat_dkc,
                    notes or "",
                ),
            )
            conn.commit()
        return exp_id

    def list_recent(self, limit: int = 25) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM experiments
                ORDER BY rowid DESC
                LIMIT ?
                """,
                (max(1, min(limit, 100)),),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "experiment_id": r["experiment_id"],
                    "created_at": r["created_at"],
                    "session_id": r["session_id"],
                    "algorithm_version": r["algorithm_version"],
                    "model_version": r["model_version"],
                    "workload_type": r["workload_type"],
                    "prompt_preview": r["prompt_preview"],
                    "standard": json.loads(r["standard_json"]),
                    "dkc_llm": json.loads(r["dkc_json"]),
                    "draco": json.loads(r["draco_json"]),
                    "deltas": json.loads(r["deltas_json"]),
                    "draco_beat_standard": bool(r["draco_beat_standard"]),
                    "draco_beat_dkc": bool(r["draco_beat_dkc"]),
                    "notes": r["notes"],
                }
            )
        return out


_STORE: Optional[ExperimentStore] = None
_STORE_LOCK = threading.Lock()


def get_experiment_store() -> ExperimentStore:
    global _STORE
    if _STORE is None:
        with _STORE_LOCK:
            if _STORE is None:
                _STORE = ExperimentStore()
    return _STORE
