"""Numpy-only multi-label linear router for the OpenCAST v0.6.x `.ocv6` runtime.

The plugin hook scores one prefill row (stream-mean hidden at `router_layer`) as

    score_r = W_r . (h - mu) + b_r        route = argmax_r score_r  if  max score_r > 0  else  -1 (bypass)

so this module trains exactly that function: a ridge regression on {0,1} route targets in a PCA
subspace of standardized features (closed form, no sklearn), then folds standardization and PCA back
into a single dense `(R, E)` matrix. `score_r > 0` means "route r is active" (threshold 0.5 on the ridge output).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class LinearRouter:
    mu: np.ndarray            # (E,)
    W: np.ndarray             # (R, E)  standardization + PCA already folded in
    b: np.ndarray             # (R,)
    route_names: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def scores(self, X: np.ndarray) -> np.ndarray:
        Xc = np.asarray(X, dtype=np.float64) - self.mu.astype(np.float64)
        return Xc @ self.W.astype(np.float64).T + self.b.astype(np.float64)

    def route(self, X: np.ndarray) -> np.ndarray:
        """Per-row route index (argmax) or -1 when no score is positive (bypass)."""
        S = self.scores(X)
        best = np.argmax(S, axis=1)
        return np.where(S[np.arange(S.shape[0]), best] > 0.0, best, -1)


def _fit_ridge(Z: np.ndarray, Y: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray]:
    ybar = Y.mean(axis=0)
    d = Z.shape[1]
    A = Z.T @ Z + lam * np.eye(d)
    w = np.linalg.solve(A, Z.T @ (Y - ybar))
    return w, ybar


def router_metrics(S: np.ndarray, Y: np.ndarray) -> dict[str, float]:
    """Macro-F1 (score>0 multi-label), exact match, bypass specificity and runtime route hit-rate."""
    pred = S > 0.0
    true = Y > 0.5
    f1s = []
    for r in range(Y.shape[1]):
        tp = float(np.sum(pred[:, r] & true[:, r]))
        fp = float(np.sum(pred[:, r] & ~true[:, r]))
        fn = float(np.sum(~pred[:, r] & true[:, r]))
        if tp + fp + fn > 0:
            f1s.append(2 * tp / max(1e-9, 2 * tp + fp + fn))
    exact = float(np.mean(np.all(pred == true, axis=1)))
    none_true = ~true.any(axis=1)
    byp = float(np.mean(~pred[none_true].any(axis=1))) if none_true.any() else 1.0
    best = np.argmax(S, axis=1)
    fired = S[np.arange(S.shape[0]), best] > 0.0
    chosen_ok = np.where(fired, true[np.arange(true.shape[0]), best], none_true)
    return {
        "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "exact_match": round(exact, 4),
        "bypass_specificity": round(byp, 4),
        "route_hit": round(float(np.mean(chosen_ok)), 4),
    }


def train_linear_router(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    route_names: list[str] | None = None,
    d_pca: int = 192,
    lambdas: tuple[float, ...] = (1.0, 10.0, 100.0, 1000.0),
    val_frac: float = 0.2,
    seed: int = 42,
) -> LinearRouter:
    """Train on `(N, E)` features and `(N, R)` {0,1} labels; pick ridge lambda on a held-out split, refit on all."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    N, E = X.shape
    rng = np.random.default_rng(seed)
    order = rng.permutation(N)
    n_val = max(1, int(round(N * val_frac)))
    va, tr = order[:n_val], order[n_val:]

    def fit(idx: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        Xt = X[idx]
        mu = Xt.mean(axis=0)
        sd = Xt.std(axis=0) + 1e-6
        Zs = (Xt - mu) / sd
        k = int(min(d_pca, Zs.shape[0] - 1, E))
        _, _, Vt = np.linalg.svd(Zs, full_matrices=False)
        V = Vt[:k].T                                   # (E, k)
        Z = Zs @ V
        w, ybar = _fit_ridge(Z, Y[idx], lam)
        W_full = ((V @ w) / sd[:, None]).T             # (R, E)
        b = ybar - 0.5
        return mu, W_full, b, ybar

    best_lam, best_f1 = lambdas[0], -1.0
    for lam in lambdas:
        mu, W, b, _ = fit(tr, lam)
        S = (X[va] - mu) @ W.T + b
        f1 = router_metrics(S, Y[va])["macro_f1"]
        if f1 > best_f1:
            best_f1, best_lam = f1, lam
    mu, W, b, _ = fit(tr, best_lam)
    val_metrics = router_metrics((X[va] - mu) @ W.T + b, Y[va])
    mu, W, b, _ = fit(np.arange(N), best_lam)
    val_metrics["lambda"] = float(best_lam)
    val_metrics["n_train"] = int(len(tr))
    val_metrics["n_val"] = int(len(va))
    return LinearRouter(
        mu=mu.astype(np.float32), W=W.astype(np.float32), b=b.astype(np.float32),
        route_names=list(route_names or [f"r{i}" for i in range(Y.shape[1])]), metrics=val_metrics,
    )
