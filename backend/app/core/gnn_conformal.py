"""Fast CPU-only Graph Neural Network (GNN) cost/latency predictor and
Split Conformal Prediction uncertainty layer for DRACO.

Design goals:
- Zero GPU / zero heavy torch import startup delay (pure NumPy 2-layer GCN).
- Sub-millisecond inference (< 0.5 ms per workflow DAG).
- Online Ridge readout adaptation from real observed Groq execution traces.
- Finite-sample Split Conformal Prediction intervals (exact order statistic):
    q = Quantile(ceil((n + 1) * (1 - alpha)) / n, residuals)
- Honest calibration status: reports CALIBRATING while n < min_cal_samples
  and CONFORMAL_CALIBRATED once enough real observations exist.
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np


FEATURE_DIM = 8
HIDDEN_DIM = 16


@dataclass(frozen=True)
class DAGNodeFeatures:
    node_id: str
    prompt_bytes: int
    estimated_tokens: int
    max_tokens: int
    is_reused: bool
    is_synthesis: bool
    depth: int
    sensitive_count: int
    model_speed_prior: float  # lower is faster (e.g. 0.45 for 20b, 1.0 for 120b)


@dataclass
class ConformalInterval:
    predicted: float
    lower: float
    upper: float
    radius: float
    alpha: float
    calibration_n: int
    status: str  # "CALIBRATING" | "CONFORMAL_CALIBRATED"

    def to_dict(self) -> dict[str, Any]:
        return {
            "predicted": round(self.predicted, 4),
            "lower": round(self.lower, 4),
            "upper": round(self.upper, 4),
            "radius": round(self.radius, 4),
            "coverage": round(1.0 - self.alpha, 2),
            "calibration_n": self.calibration_n,
            "status": self.status,
        }


class SplitConformalCalibrator:
    """Exact finite-sample Split Conformal Prediction (same math as MAPIE)."""

    def __init__(self, alpha: float = 0.10, window: int = 200, min_samples: int = 12) -> None:
        self.alpha = min(max(alpha, 0.01), 0.50)
        self.min_samples = min_samples
        self._residuals: deque[float] = deque(maxlen=window)
        self._upper_residuals: deque[float] = deque(maxlen=window)

    def add_observation(self, y_true: float, y_pred: float) -> None:
        err = float(y_true - y_pred)
        self._residuals.append(abs(err))
        self._upper_residuals.append(max(0.0, err))

    @property
    def n(self) -> int:
        return len(self._residuals)

    def _finite_sample_quantile(self, values: list[float]) -> float:
        n = len(values)
        if n == 0:
            return 0.0
        sorted_vals = sorted(values)
        level = min(1.0, math.ceil((n + 1) * (1.0 - self.alpha)) / float(n))
        idx = min(n - 1, max(0, math.ceil(level * n) - 1))
        return float(sorted_vals[idx])

    def interval(self, y_pred: float, prior_rel_width: float = 0.25, floor_zero: bool = True) -> ConformalInterval:
        n = self.n
        if n < self.min_samples:
            # Honest conservative prior while accumulating real calibration traces.
            radius = max(abs(y_pred) * prior_rel_width, 1e-6)
            status = "CALIBRATING"
        else:
            q = self._finite_sample_quantile(list(self._residuals))
            radius = max(q, 1e-6)
            status = "CONFORMAL_CALIBRATED"
        lower = y_pred - radius
        if floor_zero:
            lower = max(0.0, lower)
        upper = y_pred + radius
        return ConformalInterval(
            predicted=y_pred,
            lower=lower,
            upper=upper,
            radius=radius,
            alpha=self.alpha,
            calibration_n=n,
            status=status,
        )


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def _normalize_adj(adj: np.ndarray) -> np.ndarray:
    """Symmetric normalization A_hat = D^(-1/2) (A + I) D^(-1/2)."""
    n = adj.shape[0]
    a_tilde = adj + np.eye(n, dtype=np.float64)
    deg = np.sum(a_tilde, axis=1)
    d_inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0)
    return (d_inv_sqrt[:, None] * a_tilde) * d_inv_sqrt[None, :]


def _encode_nodes(nodes: list[DAGNodeFeatures]) -> np.ndarray:
    max_depth = max((n.depth for n in nodes), default=1) or 1
    feats = np.zeros((len(nodes), FEATURE_DIM), dtype=np.float64)
    for i, node in enumerate(nodes):
        feats[i, 0] = math.log1p(max(0, node.prompt_bytes)) / 10.0
        feats[i, 1] = min(2.0, max(0, node.estimated_tokens) / 1000.0)
        feats[i, 2] = min(2.0, max(0, node.max_tokens) / 1000.0)
        feats[i, 3] = 1.0 if node.is_reused else 0.0
        feats[i, 4] = 1.0 if node.is_synthesis else 0.0
        feats[i, 5] = node.depth / float(max_depth)
        feats[i, 6] = min(1.0, node.sensitive_count / 10.0)
        feats[i, 7] = node.model_speed_prior
    return feats


class FastDRACOGNN:
    """2-layer message-passing GCN with online Ridge readout and Split Conformal bounds."""

    def __init__(self, alpha: float = 0.10, seed: int = 42, ridge_lambda: float = 1.0) -> None:
        rng = np.random.default_rng(seed)
        self._lock = threading.Lock()
        self._ridge_lambda = ridge_lambda

        # Fixed well-conditioned random projection GCN layers (Extreme-Learning GNN)
        # so the hidden message-passing basis stays fast & deterministic on CPU.
        scale1 = math.sqrt(2.0 / (FEATURE_DIM + HIDDEN_DIM))
        scale2 = math.sqrt(2.0 / (HIDDEN_DIM + HIDDEN_DIM))
        self.w1 = rng.normal(0.0, scale1, size=(FEATURE_DIM, HIDDEN_DIM))
        self.b1 = np.zeros(HIDDEN_DIM, dtype=np.float64)
        self.w2 = rng.normal(0.0, scale2, size=(HIDDEN_DIM, HIDDEN_DIM))
        self.b2 = np.zeros(HIDDEN_DIM, dtype=np.float64)

        self._emb_dim = HIDDEN_DIM * 2 + 4  # mean + max pool + 4 explicit structural scalars
        self._w_lat: Optional[np.ndarray] = None
        self._w_cost: Optional[np.ndarray] = None
        self._x_hist: deque[np.ndarray] = deque(maxlen=250)
        self._lat_hist: deque[float] = deque(maxlen=250)
        self._cost_hist: deque[float] = deque(maxlen=250)

        self.lat_calibrator = SplitConformalCalibrator(alpha=alpha, window=200, min_samples=12)
        self.cost_calibrator = SplitConformalCalibrator(alpha=alpha, window=200, min_samples=12)

    def embed_dag(self, nodes: list[DAGNodeFeatures], edges: list[tuple[int, int]]) -> np.ndarray:
        n = len(nodes)
        x = _encode_nodes(nodes)
        adj = np.zeros((n, n), dtype=np.float64)
        for src, dst in edges:
            if 0 <= src < n and 0 <= dst < n:
                adj[src, dst] = 1.0
                adj[dst, src] = 1.0  # undirected message passing across dependency edges
        a_hat = _normalize_adj(adj)
        h1 = _relu(a_hat @ x @ self.w1 + self.b1)
        h2 = _relu(a_hat @ h1 @ self.w2 + self.b2)

        pooled_mean = np.mean(h2, axis=0)
        pooled_max = np.max(h2, axis=0)

        pending_nodes = sum(0 if nd.is_reused else 1 for nd in nodes)
        reused_frac = (n - pending_nodes) / float(max(1, n))
        total_est_tok = sum(nd.estimated_tokens for nd in nodes if not nd.is_reused) / 1000.0
        avg_speed = sum(nd.model_speed_prior for nd in nodes if not nd.is_reused) / float(
            max(1, pending_nodes)
        )
        scalars = np.array([float(pending_nodes), reused_frac, total_est_tok, avg_speed], dtype=np.float64)
        return np.concatenate([pooled_mean, pooled_max, scalars])

    def _fit_readout(self) -> None:
        if len(self._x_hist) < 3:
            return
        x_mat = np.vstack(list(self._x_hist))
        y_lat = np.array(list(self._lat_hist), dtype=np.float64)
        y_cost = np.array(list(self._cost_hist), dtype=np.float64)
        d = x_mat.shape[1]
        reg = self._ridge_lambda * np.eye(d, dtype=np.float64)
        a_mat = x_mat.T @ x_mat + reg
        self._w_lat = np.linalg.solve(a_mat, x_mat.T @ y_lat)
        self._w_cost = np.linalg.solve(a_mat, x_mat.T @ y_cost)

    def predict(
        self,
        nodes: list[DAGNodeFeatures],
        edges: list[tuple[int, int]],
        prior_latency_ms: float,
        prior_cost_usd: float,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        with self._lock:
            emb = self.embed_dag(nodes, edges)
            n_obs = len(self._x_hist)
            if self._w_lat is not None and n_obs >= 3:
                gnn_lat = float(emb @ self._w_lat)
                gnn_cost = float(emb @ self._w_cost)
                # Smoothly blend prior -> learned GNN as real traces accumulate from Call 1.
                blend = min(1.0, n_obs / 8.0)
                pred_lat = max(50.0, blend * max(50.0, gnn_lat) + (1.0 - blend) * prior_latency_ms)
                pred_cost = max(0.0, blend * max(0.0, gnn_cost) + (1.0 - blend) * prior_cost_usd)
                mode = "gnn_online_ridge"
            else:
                pred_lat = max(50.0, prior_latency_ms)
                pred_cost = max(0.0, prior_cost_usd)
                mode = "gnn_prior_warmup"

            lat_iv = self.lat_calibrator.interval(pred_lat, prior_rel_width=0.25, floor_zero=True)
            cost_iv = self.cost_calibrator.interval(pred_cost, prior_rel_width=0.20, floor_zero=True)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "mode": mode,
            "inference_ms": round(infer_ms, 3),
            "node_count": len(nodes),
            "edge_count": len(edges),
            "latency_ms": lat_iv.to_dict(),
            "cost_usd": cost_iv.to_dict(),
            "_embedding": emb,
            "_pred_lat": pred_lat,
            "_pred_cost": pred_cost,
        }

    def observe(
        self,
        embedding: np.ndarray,
        pred_lat_ms: float,
        pred_cost_usd: float,
        actual_lat_ms: float,
        actual_cost_usd: Optional[float],
    ) -> None:
        with self._lock:
            self.lat_calibrator.add_observation(actual_lat_ms, pred_lat_ms)
            if actual_cost_usd is not None:
                self.cost_calibrator.add_observation(actual_cost_usd, pred_cost_usd)
            self._x_hist.append(embedding)
            self._lat_hist.append(float(actual_lat_ms))
            self._cost_hist.append(float(actual_cost_usd if actual_cost_usd is not None else pred_cost_usd))
            self._fit_readout()


# Process-wide singleton predictor (shared across sessions in this worker).
_GLOBAL_GNN: Optional[FastDRACOGNN] = None
_GLOBAL_LOCK = threading.Lock()


def get_gnn_predictor() -> FastDRACOGNN:
    global _GLOBAL_GNN
    if _GLOBAL_GNN is None:
        with _GLOBAL_LOCK:
            if _GLOBAL_GNN is None:
                _GLOBAL_GNN = FastDRACOGNN(alpha=0.10, seed=42, ridge_lambda=1.0)
    return _GLOBAL_GNN
