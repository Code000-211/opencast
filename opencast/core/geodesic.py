"""Exact Geodesic Cosine Clamp in span(h, v_hat).

Given residual state h (norm r = ||h||_2), unit steering direction v_hat,
target cosine c* in (-1, 1), and max angular step dtheta_max > 0:

    c      = <h, v_hat> / r
    theta  = arccos(c)
    theta' = max(arccos(c*), theta - dtheta_max)
    c'     = cos(theta')
    a      = sqrt((1 - c'^2) / (1 - c^2))
    b      = r * (c' - a * c)
    h'     = a * h + b * v_hat

Guarantees:
  - Exact norm preservation: ||h'||_2 == ||h||_2 (to machine precision)
  - Zero cosine undershoot:  cos(h', v_hat) == c' (0.00% error)
  - Scale invariance across arbitrary activation norm spikes (e.g. L26 outliers)
  - Exact no-op when c >= c*
"""
from __future__ import annotations

import math
import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


def geodesic_cosine_clamp_np(
    h: np.ndarray,
    v: np.ndarray,
    target_cos: float,
    step_norm: float | None = None,
    dtheta_max: float | None = None,
    smooth_tau: float | None = None,
    eps: float = 1e-12,
) -> np.ndarray:
    """Apply exact geodesic cosine clamp in NumPy (supports 1D [d] or ND [..., d]).

    Pass either `dtheta_max` (radians) directly or `step_norm` (Euclidean budget L_d,
    giving geodesic arc-length cap dtheta_max = L_d / ||h||_2). When `smooth_tau > 0`,
    scales the angular step smoothly via `dt * tanh(max(0, theta - theta*) / smooth_tau)`.
    """
    orig_dtype = h.dtype
    h64 = np.asarray(h, dtype=np.float64)
    v64 = np.asarray(v, dtype=np.float64)

    v_norm = np.linalg.norm(v64, axis=-1, keepdims=True)
    if np.any(v_norm <= eps):
        return h.copy()
    v_hat = v64 / v_norm

    r = np.linalg.norm(h64, axis=-1, keepdims=True)
    safe_r = np.maximum(r, eps)
    p = np.sum(h64 * v_hat, axis=-1, keepdims=True)
    c = np.clip(p / safe_r, -1.0, 1.0)

    c_star = float(np.clip(target_cos, -0.999999, 0.999999))
    theta = np.arccos(c)
    theta_star = math.acos(c_star)

    if dtheta_max is not None:
        dt = float(max(0.0, dtheta_max))
    elif step_norm is not None:
        dt = float(max(0.0, step_norm)) / safe_r
    else:
        dt = np.pi

    if smooth_tau is not None and smooth_tau > 0.0:
        gap = np.maximum(0.0, theta - theta_star)
        dt = dt * np.tanh(gap / float(smooth_tau))

    theta_p = np.maximum(theta_star, theta - dt)
    c_p = np.cos(theta_p)

    sin2_c = np.maximum(0.0, 1.0 - c * c)
    sin2_cp = np.maximum(0.0, 1.0 - c_p * c_p)

    active = (r > eps) & (c < c_star) & (sin2_c > eps) & (theta_p < theta - 1e-12)
    safe_sin2_c = np.where(active, sin2_c, 1.0)
    a = np.where(active, np.sqrt(sin2_cp / safe_sin2_c), 1.0)
    b = np.where(active, r * (c_p - a * c), 0.0)

    out = a * h64 + b * v_hat
    return out.astype(orig_dtype, copy=False)


def geodesic_cosine_clamp_torch(
    h: "torch.Tensor",
    v: "torch.Tensor",
    target_cos: float,
    step_norm: float | None = None,
    dtheta_max: float | None = None,
    smooth_tau: float | None = None,
    eps: float = 1e-12,
) -> "torch.Tensor":
    """Apply exact geodesic cosine clamp in PyTorch (FP32/FP64 internal precision)."""
    if torch is None:
        raise RuntimeError("PyTorch is required for geodesic_cosine_clamp_torch")
    orig_dtype = h.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    hf = h.to(work_dtype)
    vf = v.to(work_dtype)

    v_norm = vf.norm(dim=-1, keepdim=True)
    v_hat = vf / v_norm.clamp_min(eps)

    r = hf.norm(dim=-1, keepdim=True)
    safe_r = r.clamp_min(eps)
    p = (hf * v_hat).sum(dim=-1, keepdim=True)
    c = (p / safe_r).clamp(-1.0, 1.0)

    c_star = float(max(-0.999999, min(0.999999, target_cos)))
    theta = torch.acos(c)
    theta_star = math.acos(c_star)

    if dtheta_max is not None:
        dt = torch.as_tensor(max(0.0, float(dtheta_max)), dtype=work_dtype, device=hf.device)
    elif step_norm is not None:
        dt = max(0.0, float(step_norm)) / safe_r
    else:
        dt = torch.as_tensor(math.pi, dtype=work_dtype, device=hf.device)

    if smooth_tau is not None and smooth_tau > 0.0:
        gap = (theta - theta_star).clamp_min(0.0)
        dt = dt * torch.tanh(gap / float(smooth_tau))

    theta_p = torch.maximum(
        torch.as_tensor(theta_star, dtype=work_dtype, device=hf.device),
        theta - dt,
    )
    c_p = torch.cos(theta_p)

    sin2_c = (1.0 - c * c).clamp_min(0.0)
    sin2_cp = (1.0 - c_p * c_p).clamp_min(0.0)

    active = (v_norm > eps) & (r > eps) & (c < c_star) & (sin2_c > eps) & (theta_p < theta - 1e-7)
    safe_sin2_c = torch.where(active, sin2_c, torch.ones_like(sin2_c))
    a = torch.where(active, torch.sqrt(sin2_cp / safe_sin2_c), torch.ones_like(sin2_c))
    b = torch.where(active, r * (c_p - a * c), torch.zeros_like(sin2_c))

    out = a * hf + b * v_hat
    return out.to(orig_dtype)


def geodesic_subspace_clamp_np(
    h: np.ndarray,
    subspace_basis: np.ndarray,
    target_cos: np.ndarray,
    weights: np.ndarray | None = None,
    dtheta_max: float = 0.05,
    smooth_tau: float | None = 0.15,
    eps: float = 1e-12,
) -> np.ndarray:
    """State-adaptive Rank-k Subspace Geodesic Steering in NumPy (O(kD) FLOPs, exact norm preservation).

    Each token activates ONLY the subspace axes j where its cosine c_j < target_cos[j],
    synthesizing a token-adaptive unit direction v_eff(h) = U^T d / ||d||_2 and rotating
    exact norm-preservingly in span(h, v_eff).
    """
    orig_dtype = h.dtype
    h64 = np.asarray(h, dtype=np.float64)
    U = np.asarray(subspace_basis, dtype=np.float64)  # [k, D]
    c_star = np.asarray(target_cos, dtype=np.float64).ravel()  # [k]
    k = U.shape[0]
    w = np.ones(k, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64).ravel()

    flat = h64.reshape(-1, h64.shape[-1])
    out_flat = flat.copy()
    for idx in range(flat.shape[0]):
        hi = flat[idx]
        r = float(np.linalg.norm(hi))
        if r <= eps:
            continue
        c = (U @ hi) / r
        deficit = w * np.maximum(0.0, c_star - c)
        d_norm = float(np.linalg.norm(deficit))
        if d_norm <= eps:
            continue
        d_unit = deficit / d_norm
        v_eff = U.T @ d_unit
        c_eff_star = float(np.clip(np.dot(c_star, d_unit), -0.999, 0.999))
        out_flat[idx] = geodesic_cosine_clamp_np(
            hi, v_eff, target_cos=c_eff_star, dtheta_max=dtheta_max, smooth_tau=smooth_tau, eps=eps
        )
    return out_flat.reshape(h64.shape).astype(orig_dtype, copy=False)
