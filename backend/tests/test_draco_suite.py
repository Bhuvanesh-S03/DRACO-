"""Unit & scientific validation tests for DKC-LLM, FastDRACOGNN,
SplitConformalCalibrator, and ExperimentStore.
"""
from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.compare import _sensitive_signature
from app.core.dkc_llm import DKCLLMCache
from app.core.experiments import ExperimentStore
from app.core.gnn_conformal import DAGNodeFeatures, FastDRACOGNN, SplitConformalCalibrator


class TestDKCLLM(unittest.TestCase):
    def test_exact_hit_and_ttl_and_drift_and_eviction(self) -> None:
        cache = DKCLLMCache(threshold=0.85, ttl_seconds=86_400.0, max_entries=2)
        q1 = "Explain React frontend architecture with hooks and FastAPI backend"
        s1 = _sensitive_signature(q1)
        cache.store(q1, "ans1", knowledge_version="v1", sensitive_sig=s1, now=1000.0)

        # Exact hit
        res = cache.lookup(q1, knowledge_version="v1", current_sensitive_sig=s1, now=1010.0)
        self.assertTrue(res.hit)
        self.assertFalse(res.stale_reuse)
        self.assertGreaterEqual(res.similarity, 0.99)

        # TTL expired (> 24h)
        res_ttl = cache.lookup(q1, knowledge_version="v1", current_sensitive_sig=s1, now=1000.0 + 90_000.0)
        self.assertFalse(res_ttl.hit)
        self.assertTrue(res_ttl.ttl_expired)

        # Drift detection
        cache.store(q1, "ans1", knowledge_version="v1", sensitive_sig=s1, now=2000.0)
        res_drift = cache.lookup(q1, knowledge_version="v2", current_sensitive_sig=s1, now=2010.0)
        self.assertFalse(res_drift.hit)
        self.assertTrue(res_drift.drift_detected)

        # Eviction (max_entries=2)
        cache.store("Query alpha about PostgreSQL indexing", "a", now=2000.0)
        cache.store("Query beta about Docker containers", "b", now=2001.0)
        evicted = cache.store("Query gamma about Kubernetes pods", "c", now=2002.0)
        self.assertGreaterEqual(evicted, 1)
        self.assertEqual(len(cache.entries), 2)

    def test_static_threshold_stale_reuse_on_numeric_edit(self) -> None:
        cache = DKCLLMCache(threshold=0.85, ttl_seconds=86_400.0, max_entries=8)
        q1 = "Analyze a loan of Rs 10 lakh at 10 percent annual interest for 5 years"
        q2 = "Analyze a loan of Rs 15 lakh at 10 percent annual interest for 5 years"
        cache.store(q1, "EMI for 10 lakh", sensitive_sig=_sensitive_signature(q1))
        res = cache.lookup(q2, current_sensitive_sig=_sensitive_signature(q2))
        self.assertTrue(res.hit, "DKC-LLM static 0.85 threshold should hit on high cosine similarity")
        self.assertTrue(res.stale_reuse, "Must flag stale reuse when Rs 10 lakh changed to Rs 15 lakh")


class TestGNNAndConformal(unittest.TestCase):
    def test_gnn_generalizes_better_than_mean_baseline(self) -> None:
        rng = np.random.default_rng(7)
        gnn = FastDRACOGNN(alpha=0.10, seed=7, ridge_lambda=0.5)
        train_lat = []
        # Train on 20 synthetic DAGs with deterministic linear dependence on token/node count
        for _ in range(20):
            k = int(rng.integers(1, 5))
            toks = int(rng.integers(100, 600))
            nodes = [
                DAGNodeFeatures(f"n{i}", toks * 3, toks, 450, i < 1 and k > 2, False, 0, 2, 0.45)
                for i in range(k)
            ]
            edges = [(i, k) for i in range(k)]
            if k > 1:
                nodes.append(DAGNodeFeatures("syn", toks * 4, toks + 100, 450, False, True, 1, 2, 0.45))
            true_lat = 220.0 + 180.0 * sum(0 if n.is_reused else 1 for n in nodes) + 0.65 * toks
            p = gnn.predict(nodes, edges, 900.0, 0.0002)
            gnn.observe(p["_embedding"], p["_pred_lat"], p["_pred_cost"], true_lat, 0.0002)
            train_lat.append(true_lat)

        mean_pred = float(np.mean(train_lat))
        gnn_errs = []
        base_errs = []
        # Evaluate on 10 unseen DAGs
        for _ in range(10):
            k = int(rng.integers(1, 5))
            toks = int(rng.integers(150, 650))
            nodes = [
                DAGNodeFeatures(f"u{i}", toks * 3, toks, 450, False, False, 0, 2, 0.45)
                for i in range(k)
            ]
            edges = [(i, k) for i in range(k)]
            if k > 1:
                nodes.append(DAGNodeFeatures("syn", toks * 4, toks + 100, 450, False, True, 1, 2, 0.45))
            true_lat = 220.0 + 180.0 * len(nodes) + 0.65 * toks
            p = gnn.predict(nodes, edges, 900.0, 0.0002)
            gnn_errs.append(abs(p["latency_ms"]["predicted"] - true_lat))
            base_errs.append(abs(mean_pred - true_lat))

        self.assertLess(np.mean(gnn_errs), np.mean(base_errs))

    def test_conformal_finite_sample_coverage(self) -> None:
        rng = np.random.default_rng(123)
        cal = SplitConformalCalibrator(alpha=0.10, window=200, min_samples=12)
        for _ in range(100):
            y = float(rng.normal(1000.0, 120.0))
            cal.add_observation(y, 1000.0)
        covered = 0
        trials = 200
        for _ in range(trials):
            y = float(rng.normal(1000.0, 120.0))
            iv = cal.interval(1000.0)
            self.assertEqual(iv.status, "CONFORMAL_CALIBRATED")
            if iv.lower <= y <= iv.upper:
                covered += 1
        emp_cov = covered / float(trials)
        self.assertGreaterEqual(emp_cov, 0.83)


class TestExperimentStore(unittest.TestCase):
    def test_sqlite_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ExperimentStore(Path(tmp) / "test.db")
            exp_id = store.log_run(
                session_id="s1",
                model_version="openai/gpt-oss-20b",
                workload_type="cold_start",
                prompt="Test prompt",
                standard={"total_ms": 1000.0, "llm_calls": 1},
                dkc={"total_ms": 950.0, "llm_calls": 1, "stale_reuse": False},
                draco={"total_ms": 800.0, "llm_calls": 1, "stale_reuse": False},
                deltas={"time_percent": 20.0},
            )
            recent = store.list_recent(limit=5)
            self.assertEqual(len(recent), 1)
            self.assertEqual(recent[0]["experiment_id"], exp_id)
            self.assertTrue(recent[0]["draco_beat_standard"])
            self.assertTrue(recent[0]["draco_beat_dkc"])


if __name__ == "__main__":
    unittest.main()
