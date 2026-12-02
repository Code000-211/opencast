"""Mechanistic Auto-Profiler: Trace-Fisher Discriminant & Outlier/Cliff Scanner.

Replaces manual layer probing (L18 router, L22..27 inject, L29->L30 cliff) with a
single-pass, covariance-inversion-free layer profile:

    F_{l+1} = ||mu_+ - mu_-||_2^2 / (tr(Sigma_+) + tr(Sigma_-) + eps)
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class LayerProfileResult:
    num_layers: int
    fisher_scores: list[float]
    max_channel_abs: list[float]
    adj_cosine: list[float]
    recommended_router_layer: int
    recommended_inject_range: tuple[int, int]
    outlier_layers: list[int]
    cliff_layer: int | None


def trace_fisher_ratio(pos_acts: np.ndarray, neg_acts: np.ndarray, eps: float = 1e-12) -> float:
    """Compute numerically stable Trace-Fisher Discriminant without covariance inversion."""
    pos = np.asarray(pos_acts, dtype=np.float64)
    neg = np.asarray(neg_acts, dtype=np.float64)
    mu_p = np.mean(pos, axis=0)
    mu_n = np.mean(neg, axis=0)
    between = float(np.sum((mu_p - mu_n) ** 2))
    tr_p = float(np.sum(np.var(pos, axis=0)))
    tr_n = float(np.sum(np.var(neg, axis=0)))
    return between / (tr_p + tr_n + eps)


def profile_layers(
    pos_by_layer: dict[int, np.ndarray],
    neg_by_layer: dict[int, np.ndarray],
    window_width: int = 6,
    outlier_sigma: float = 3.0,
    cliff_cos_thresh: float = 0.88,
) -> LayerProfileResult:
    """Automatically choose router layer, contiguous injection band, outliers, and unembedding cliff."""
    layer_ids = sorted(set(pos_by_layer.keys()) & set(neg_by_layer.keys()))
    if not layer_ids:
        raise ValueError("No overlapping layers in pos_by_layer and neg_by_layer")
    n_layers = max(layer_ids) + 1

    fisher = [0.0] * n_layers
    max_abs = [0.0] * n_layers
    mean_dirs: dict[int, np.ndarray] = {}

    for l in layer_ids:
        p = np.asarray(pos_by_layer[l], dtype=np.float64)
        n = np.asarray(neg_by_layer[l], dtype=np.float64)
        fisher[l] = trace_fisher_ratio(p, n)
        max_abs[l] = float(max(np.max(np.abs(p)), np.max(np.abs(n))))
        m = np.mean(np.concatenate([p, n], axis=0), axis=0)
        mn = float(np.linalg.norm(m))
        mean_dirs[l] = m / mn if mn > 1e-12 else m

    adj_cos = [1.0] * n_layers
    for l in range(1, n_layers):
        if l in mean_dirs and (l - 1) in mean_dirs:
            adj_cos[l] = float(np.dot(mean_dirs[l - 1], mean_dirs[l]))

    # Prior window: [floor(0.4 * (L - 1)), L - 2]
    lo_prior = max(1, int(0.4 * (n_layers - 1)))
    hi_prior = max(lo_prior, n_layers - 2)

    # Detect unembedding cliff (abrupt cosine drop in upper third)
    cliff_layer = None
    upper_start = max(lo_prior, int(0.65 * n_layers))
    for l in range(upper_start, n_layers):
        if adj_cos[l] < cliff_cos_thresh:
            cliff_layer = l
            break

    safe_hi = min(hi_prior, cliff_layer - 1) if cliff_layer is not None else hi_prior
    safe_hi = max(lo_prior, safe_hi)

    # Outlier detection (e.g. HY4-Flash L26 spike)
    vals = np.array([max_abs[l] for l in layer_ids], dtype=np.float64)
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) + 1e-6
    outliers = [l for l in layer_ids if (max_abs[l] - med) > outlier_sigma * 1.4826 * mad]

    # Best contiguous injection band within [lo_prior, safe_hi]
    w = min(window_width, safe_hi - lo_prior + 1)
    best_sum = -1.0
    best_start = lo_prior
    for s in range(lo_prior, safe_hi - w + 2):
        ss = sum(fisher[s : s + w])
        if ss > best_sum:
            best_sum = ss
            best_start = s
    inject_range = (best_start, best_start + w - 1)

    # Router layer: peak Fisher at or just before injection start
    router_candidates = [l for l in range(max(1, lo_prior - 2), inject_range[0] + 1) if l in pos_by_layer]
    router_layer = max(router_candidates, key=lambda l: fisher[l]) if router_candidates else inject_range[0]

    return LayerProfileResult(
        num_layers=n_layers,
        fisher_scores=fisher,
        max_channel_abs=max_abs,
        adj_cosine=adj_cos,
        recommended_router_layer=router_layer,
        recommended_inject_range=inject_range,
        outlier_layers=outliers,
        cliff_layer=cliff_layer,
    )
