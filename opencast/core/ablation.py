"""Centered Ablation (u_CA) and gamma-corrected Post-Norm MPOA (gamma-MPOA).

Solves two key limitations of naive difference-in-means / rank-1 orthogonalization:
  1. Centered Ablation removes the benign common-mode floor so orthogonalization
     does not leak into unrelated benign tokens.
  2. gamma-MPOA accounts for Post-Norm output RMSNorm gains gamma (e.g. Gemma-2/3/4,
     OLMo-2/3) so b^T W' == 0 exactly (where b = gamma * r_hat), with row-norm
     restoration strictly inside ker(b^T).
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
        pos_acts: [N_pos, d] target/undesired activations
        neg_acts: [N_neg, d] benign/control activations

    Returns:
        (u_ca, mu_neg_unit): both unit vectors of shape [d] in float64.
    """
    pos = np.asarray(pos_acts, dtype=np.float64)
    neg = np.asarray(neg_acts, dtype=np.float64)

    # RMS-normalized benign common-mode direction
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


def gamma_mpoa_weight_update(
    W: np.ndarray,
    r_hat: np.ndarray,
    gamma: np.ndarray | None = None,
    lam: float = 1.0,
    delta_ratio: float = 0.1,
    preserve_row_norms: bool = True,
    eps: float = 1e-12,
) -> np.ndarray:
    """Apply Ridge-regularized gamma-corrected Magnitude-Preserving Orthogonal Ablation.

    For output projection matrix W of shape [d_out, d_in] followed by Post-Norm with
    elementwise gain vector gamma of shape [d_out] (Pass gamma=None for Pre-Norm,
    equivalent to gamma = ones):

        b = gamma * r_hat
        a_raw = b / (gamma^2 + delta^2),   delta = delta_ratio * rms(gamma)
        a = a_raw / (b^T a_raw)            (so b^T a == 1)
        W_proj = W - lam * outer(a, b^T W)

    When lam == 1.0, b^T W_proj == 0 to machine precision.
    Row-norm restoration (if enabled) rescales ONLY within ker(b^T) so b^T W' == 0
    is preserved exactly!
    """
    orig_dtype = W.dtype
    W64 = np.asarray(W, dtype=np.float64)
    r64 = np.asarray(r_hat, dtype=np.float64)
    r_norm = np.linalg.norm(r64)
    if r_norm <= eps:
        return W.copy()
    r_unit = r64 / r_norm

    d_out = W64.shape[0]
    if gamma is None:
        g = np.ones(d_out, dtype=np.float64)
    else:
        g = np.asarray(gamma, dtype=np.float64)
        if g.shape != (d_out,):
            raise ValueError(f"gamma shape {g.shape} != ({d_out},)")

    b = g * r_unit
    b_norm_sq = float(np.dot(b, b))
    if b_norm_sq <= eps:
        return W.copy()

    rms_g = float(np.sqrt(np.mean(g * g) + eps))
    delta = delta_ratio * rms_g
    a_raw = b / (g * g + delta * delta)
    denom = float(np.dot(b, a_raw))
    if abs(denom) <= eps:
        return W.copy()
    a = a_raw / denom

    # W_proj = W - lam * a (b^T W)
    btW = b @ W64  # [d_in]
    W_new = W64 - float(lam) * np.outer(a, btW)

    if preserve_row_norms:
        # Preserve column-wise norm strictly inside ker(b^T) so b^T W_new == 0 holds!
        # Decompose each column w_new = w_par + w_perp where w_par is along b_hat.
        # For lam == 1.0, w_par == 0 and rescaling w_perp preserves ||w||_2 and b^T w == 0.
        b_hat = b / np.sqrt(b_norm_sq)
        orig_col_norms = np.linalg.norm(W64, axis=0, keepdims=True)
        par_coeff = b_hat @ W_new  # [d_in]
        W_par = np.outer(b_hat, par_coeff)
        W_perp = W_new - W_par
        perp_norms = np.linalg.norm(W_perp, axis=0, keepdims=True)
        target_perp_sq = np.maximum(0.0, orig_col_norms * orig_col_norms - par_coeff[None, :] ** 2)
        scale = np.where(perp_norms > eps, np.sqrt(target_perp_sq) / np.maximum(perp_norms, eps), 1.0)
        W_new = W_par + W_perp * scale

    return W_new.astype(orig_dtype, copy=False)


def export_lowrank_delta(W_orig: np.ndarray, W_new: np.ndarray, max_rank: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Compress weight delta (W_new - W_orig) into exact low-rank LoRA factors (B, A) where B @ A ~= delta."""
    delta = np.asarray(W_new, dtype=np.float64) - np.asarray(W_orig, dtype=np.float64)
    U, S, Vt = np.linalg.svd(delta, full_matrices=False)
    r = min(max_rank, len(S))
    # Drop numerically zero singular values
    keep = S[:r] > 1e-10 * (S[0] if len(S) > 0 else 1.0)
    r_eff = max(1, int(np.sum(keep)))
    sqrt_s = np.sqrt(S[:r_eff])
    B = (U[:, :r_eff] * sqrt_s[None, :]).astype(np.float32)
    A = (sqrt_s[:, None] * Vt[:r_eff, :]).astype(np.float32)
    return B, A
