"""Reproducible offline ablation & threshold sweep for DRACO vs. DKC-LLM.

Evaluates:
1. DKC-LLM cosine threshold sweep (0.70, 0.80, 0.85, 0.90, 0.95) on a labelled
   query-pair dataset (safe repeats/paraphrases vs. numeric/entity/negation edits)
   compared against DRACO's sensitive-signature guarded cache.
2. FastDRACOGNN vs. non-GNN mean baseline latency prediction MAE/RMSE on unseen DAGs.
3. SplitConformalCalibrator empirical coverage across 300 synthetic trials (target 90%).
Saves results to backend/ablation_results.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.core.compare import _sensitive_signature
from app.core.dkc_llm import DKCLLMCache
from app.core.gnn_conformal import DAGNodeFeatures, FastDRACOGNN, SplitConformalCalibrator

# (base_query, followup_query, is_safe_to_reuse)
DATASET = [
    # Safe exact repeats
    ("Explain React frontend architecture within 100 words", "Explain React frontend architecture within 100 words", True),
    ("Summarize FastAPI routing and dependency injection", "Summarize FastAPI routing and dependency injection", True),
    ("Describe PostgreSQL B-tree indexing", "Describe PostgreSQL B-tree indexing", True),
    ("List three benefits of Redis caching", "List three benefits of Redis caching", True),
    # Safe minor punctuation/whitespace/paraphrase
    ("Explain React frontend architecture within 100 words", "explain react frontend architecture within 100 words.", True),
    ("Summarize FastAPI routing and dependency injection", "Please summarize FastAPI routing and dependency injection", True),
    ("Describe PostgreSQL B-tree indexing", "describe postgresql b-tree indexing!", True),
    # UNSAFE numeric edits
    ("Analyze a loan of Rs 10 lakh at 10% interest for 5 years", "Analyze a loan of Rs 15 lakh at 10% interest for 5 years", False),
    ("Design an app for 10,000 concurrent users on AWS", "Design an app for 50,000 concurrent users on AWS", False),
    ("Budget cap is $100 per month for cloud storage", "Budget cap is $250 per month for cloud storage", False),
    # UNSAFE entity / tech swaps
    ("Explain caching architecture using Redis for FastAPI", "Explain caching architecture using Memcached for FastAPI", False),
    ("Deploy microservices cluster on AWS with PostgreSQL", "Deploy microservices cluster on Azure with PostgreSQL", False),
    ("Build frontend dashboard with React and TypeScript", "Build frontend dashboard with Angular and TypeScript", False),
    # UNSAFE negation flips
    ("Design API backend with JWT authentication and RBAC", "Design API backend without JWT authentication and RBAC", False),
    ("Include automated rollback for failed deployments", "Do not include automated rollback for failed deployments", False),
    # UNSAFE date changes
    ("Generate financial compliance report for 2024-01-15", "Generate financial compliance report for 2025-01-15", False),
]


def run_threshold_sweep() -> list[dict]:
    results = []
    for tau in [0.70, 0.80, 0.85, 0.90, 0.95]:
        hits = 0
        false_reuse = 0
        missed_safe = 0
        safe_total = sum(1 for _, _, safe in DATASET if safe)
        unsafe_total = len(DATASET) - safe_total
        for q1, q2, safe in DATASET:
            c = DKCLLMCache(threshold=tau, ttl_seconds=86400, max_entries=16)
            c.store(q1, "cached", sensitive_sig=_sensitive_signature(q1))
            r = c.lookup(q2, current_sensitive_sig=_sensitive_signature(q2))
            if r.hit:
                hits += 1
                if not safe:
                    false_reuse += 1
            elif safe:
                missed_safe += 1
        results.append({
            "method": f"DKC-LLM (tau={tau:.2f})",
            "hit_rate": round(hits / len(DATASET), 3),
            "false_reuse_count": false_reuse,
            "false_reuse_rate": round(false_reuse / unsafe_total, 3),
            "safe_recall": round((safe_total - missed_safe) / safe_total, 3),
        })

    # DRACO sensitive-signature guard + cosine >= 0.85
    hits = 0
    false_reuse = 0
    missed_safe = 0
    safe_total = sum(1 for _, _, safe in DATASET if safe)
    unsafe_total = len(DATASET) - safe_total
    for q1, q2, safe in DATASET:
        c = DKCLLMCache(threshold=0.85, ttl_seconds=86400, max_entries=16)
        s1 = _sensitive_signature(q1)
        s2 = _sensitive_signature(q2)
        c.store(q1, "cached", sensitive_sig=s1)
        r = c.lookup(q2, current_sensitive_sig=s2)
        # DRACO rejects any hit whose sensitive signature differs
        draco_hit = r.hit and (s1 == s2)
        if draco_hit:
            hits += 1
            if not safe:
                false_reuse += 1
        elif safe:
            missed_safe += 1
    results.append({
        "method": "DRACO (tau=0.85 + Sensitive Guard)",
        "hit_rate": round(hits / len(DATASET), 3),
        "false_reuse_count": false_reuse,
        "false_reuse_rate": round(false_reuse / unsafe_total, 3),
        "safe_recall": round((safe_total - missed_safe) / safe_total, 3),
    })
    return results


def run_gnn_ablation() -> dict:
    rng = np.random.default_rng(42)
    gnn = FastDRACOGNN(alpha=0.10, seed=42, ridge_lambda=0.5)
    train_lat = []
    for _ in range(30):
        k = int(rng.integers(1, 5))
        toks = int(rng.integers(120, 700))
        nodes = [
            DAGNodeFeatures(f"t{i}", toks * 3, toks, 450, i == 0 and k > 2, False, 0, 2, 0.45)
            for i in range(k)
        ]
        edges = [(i, k) for i in range(k)]
        if k > 1:
            nodes.append(DAGNodeFeatures("syn", toks * 4, toks + 120, 450, False, True, 1, 2, 0.45))
        true_lat = 210.0 + 190.0 * sum(0 if n.is_reused else 1 for n in nodes) + 0.6 * toks + float(rng.normal(0, 35))
        p = gnn.predict(nodes, edges, 900.0, 0.0002)
        gnn.observe(p["_embedding"], p["_pred_lat"], p["_pred_cost"], true_lat, 0.0002)
        train_lat.append(true_lat)

    mean_pred = float(np.mean(train_lat))
    gnn_err, mean_err = [], []
    for _ in range(25):
        k = int(rng.integers(1, 5))
        toks = int(rng.integers(100, 750))
        nodes = [DAGNodeFeatures(f"u{i}", toks * 3, toks, 450, False, False, 0, 2, 0.45) for i in range(k)]
        edges = [(i, k) for i in range(k)]
        if k > 1:
            nodes.append(DAGNodeFeatures("syn", toks * 4, toks + 120, 450, False, True, 1, 2, 0.45))
        true_lat = 210.0 + 190.0 * len(nodes) + 0.6 * toks + float(rng.normal(0, 35))
        p = gnn.predict(nodes, edges, 900.0, 0.0002)
        gnn_err.append(abs(p["latency_ms"]["predicted"] - true_lat))
        mean_err.append(abs(mean_pred - true_lat))

    return {
        "train_dags": 30,
        "test_unseen_dags": 25,
        "gnn_mae_ms": round(float(np.mean(gnn_err)), 2),
        "gnn_rmse_ms": round(float(np.sqrt(np.mean(np.square(gnn_err)))), 2),
        "non_gnn_mean_mae_ms": round(float(np.mean(mean_err)), 2),
        "non_gnn_mean_rmse_ms": round(float(np.sqrt(np.mean(np.square(mean_err)))), 2),
        "mae_improvement_pct": round((np.mean(mean_err) - np.mean(gnn_err)) / np.mean(mean_err) * 100.0, 1),
    }


def run_conformal_ablation() -> dict:
    rng = np.random.default_rng(99)
    cal = SplitConformalCalibrator(alpha=0.10, window=200, min_samples=12)
    for _ in range(120):
        y = float(rng.normal(950.0, 110.0))
        cal.add_observation(y, 950.0)
    covered = 0
    trials = 300
    widths = []
    for _ in range(trials):
        y = float(rng.normal(950.0, 110.0))
        iv = cal.interval(950.0)
        widths.append(iv.upper - iv.lower)
        if iv.lower <= y <= iv.upper:
            covered += 1
    return {
        "target_coverage": 0.90,
        "calibration_n": 120,
        "test_trials": trials,
        "empirical_coverage": round(covered / trials, 3),
        "mean_interval_width_ms": round(float(np.mean(widths)), 2),
        "status": "CONFORMAL_CALIBRATED",
        "note": "Synthetic Gaussian evaluation (separate from live Groq online calibration).",
    }


def main() -> None:
    out = {
        "threshold_sweep": run_threshold_sweep(),
        "gnn_ablation": run_gnn_ablation(),
        "conformal_ablation": run_conformal_ablation(),
    }
    out_path = Path(__file__).resolve().parents[1] / "backend" / "ablation_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
