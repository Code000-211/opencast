"""Centered Ablation (u_CA) direction extraction.

Removes the benign common-mode floor so runtime steering directions do not leak
into unrelated benign tokens.
"""
from __future__ import annotations

import numpy as np


def centered_ablation_direction(
    pos_acts: np.ndarray,
    neg_acts: np.ndarray,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute unit Centered Ablation direction u_CA orthogonal to benign common-mode mu_-.

    Args:
        pos_acts: [N_pos, d] target/desired activations
        neg_acts: [N_neg, d] baseline/control activations

    Returns:
        (u_ca, mu_neg_unit): both unit vectors of shape [d] in float64.
    """
    pos = np.asarray(pos_acts, dtype=np.float64)
    neg = np.asarray(neg_acts, dtype=np.float64)

    neg_rms = np.sqrt(np.mean(neg * neg, axis=-1, keepdims=True) + eps)
    mu_neg = np.mean(neg / neg_rms, axis=0)
    mu_neg_norm = np.linalg.norm(mu_neg)
    if mu_neg_norm > eps:
        mu_neg_unit = mu_neg / mu_neg_norm
    else:
        mu_neg_unit = np.zeros_like(mu_neg)

    u_dim = np.mean(pos, axis=0) - np.mean(neg, axis=0)
    u_ca = u_dim - np.dot(u_dim, mu_neg_unit) * mu_neg_unit
    u_ca_norm = np.linalg.norm(u_ca)
    if u_ca_norm > eps:
        u_ca = u_ca / u_ca_norm
    return u_ca, mu_neg_unit
