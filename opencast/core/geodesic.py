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
    eps: float = 1e-12,
) -> np.ndarray:
    """Apply exact geodesic cosine clamp in NumPy (supports 1D [d] or ND [..., d]).

    Pass either `dtheta_max` (radians) directly or `step_norm` (Euclidean budget L_d,
    giving geodesic arc-length cap dtheta_max = L_d / ||h||_2). If neither is given,
    rotates all the way to `target_cos`.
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
