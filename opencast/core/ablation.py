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


def shrinkage_lda_direction(
    pos_acts: np.ndarray,
    neg_acts: np.ndarray,
    shrinkage: float = 0.25,
    nuisance_k: int = 4,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Dual-Space Shrinkage Fisher LDA + Benign Nuisance Subspace Projection.

    Computes `w_LDA = Sigma_lambda^{-1} mu_diff` in O(M^3 + M^2 D) via the Woodbury dual
    (zero D x D covariance matrix, < 2 ms on CPU even for D = 5376), suppressing
    anisotropic high-variance noise axes, then projects out the top-k benign SVD
    nuisance subspace and benign common-mode floor.
    """
    from opencast.extract.hygiene import fit_nuisance_subspace, project_out_subspace

    pos = np.asarray(pos_acts, dtype=np.float64)
    neg = np.asarray(neg_acts, dtype=np.float64)
    _, mu_neg_unit = centered_ablation_direction(pos, neg, eps=eps)

    if pos.shape == neg.shape:
        diff = pos - neg
        mu = diff.mean(axis=0)
        Z = diff - mu[None, :]
    else:
        mu = pos.mean(axis=0) - neg.mean(axis=0)
        Z = np.concatenate([pos - pos.mean(axis=0, keepdims=True), neg - neg.mean(axis=0, keepdims=True)], axis=0)

    M, D = Z.shape
    gamma = float(np.clip(shrinkage, 0.05, 0.95))
    trace_s = float(np.sum(Z * Z)) / max(1, M)
    lam = max(eps, gamma * (trace_s / max(1, D)))

    # Woodbury dual solve: ( (1-gamma)/M * Z^T Z + lam I )^{-1} mu
    scale_k = (M * lam) / max(eps, 1.0 - gamma)
    K = (Z @ Z.T) + scale_k * np.eye(M, dtype=np.float64)
    z_mu = Z @ mu
    alpha = np.linalg.solve(K, z_mu)
    w_lda = (mu - (Z.T @ alpha)) / lam

    # Project out benign common-mode and top-k centered benign SVD nuisance subspace
    w_lda = w_lda - np.dot(w_lda, mu_neg_unit) * mu_neg_unit
    if nuisance_k > 0 and neg.shape[0] > 2:
        k_eff = min(nuisance_k, neg.shape[0] - 1, D)
        nuis_basis = fit_nuisance_subspace(neg - neg.mean(axis=0, keepdims=True), rank=k_eff)
        w_clean = project_out_subspace(w_lda, nuis_basis)
        if np.linalg.norm(w_clean) > eps:
            w_lda = w_clean

    # Ensure positive alignment with raw mean diff
    if np.dot(w_lda, mu) < 0:
        w_lda = -w_lda
    w_norm = float(np.linalg.norm(w_lda))
    if w_norm > eps:
        w_lda = w_lda / w_norm
    return w_lda, mu_neg_unit
