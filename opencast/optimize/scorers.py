"""Fast Proxy Scorers for Optuna-TPE & Automated Pruning Gates."""
from __future__ import annotations

import numpy as np


def teacher_forced_kl_np(base_logits: np.ndarray, steered_logits: np.ndarray) -> float:
    """Compute token-averaged KL(P_base || P_steered) in float64 from [N, V] logits."""
    b = np.asarray(base_logits, dtype=np.float64)
    s = np.asarray(steered_logits, dtype=np.float64)
    b = b - np.max(b, axis=-1, keepdims=True)
    s = s - np.max(s, axis=-1, keepdims=True)
    log_p = b - np.log(np.sum(np.exp(b), axis=-1, keepdims=True))
    log_q = s - np.log(np.sum(np.exp(s), axis=-1, keepdims=True))
    p = np.exp(log_p)
    kl = np.sum(p * (log_p - log_q), axis=-1)
    return float(np.mean(np.maximum(0.0, kl)))


def distinct_n(texts: list[str], n: int = 3) -> float:
    """Compute distinct-n lexical diversity ratio (detects prose slop & repetition)."""
    total = 0
    uniq: set[tuple[str, ...]] = set()
    for t in texts:
        toks = t.lower().split()
        if len(toks) < n:
            continue
        for i in range(len(toks) - n + 1):
            uniq.add(tuple(toks[i : i + n]))
            total += 1
    return (len(uniq) / total) if total > 0 else 1.0


def think_budget_efficiency(think_tokens: list[int], budget: int = 4096) -> float:
    """Fraction of generations that stayed cleanly within the reasoning budget."""
    if not think_tokens:
        return 1.0
    ok = sum(1 for t in think_tokens if t < budget)
    return ok / len(think_tokens)
