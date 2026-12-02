"""Vector Hygiene v2 & Conflict-Free Multi-Attribute Orthogonalization.

1. Winsorization (q=0.995) clamps extreme activation outlier channels before direction fitting.
2. SVD Nuisance-Subspace Orthogonalization generalizes CAST v3 CJK biprojection to any
   multi-dimensional nuisance subspace (language bleed, formatting bias, refusal bleed).
3. Priority-Ordered Gram-Schmidt Orthogonalization prevents destructive interference
   between stacked attributes (e.g. code_tech + harness/edit vectors).
"""
from __future__ import annotations

import numpy as np


def winsorize_activations(acts: np.ndarray, q: float = 0.995) -> np.ndarray:
    """Clamp extreme channel outliers symmetrically at quantile q across the sample axis."""
    x = np.asarray(acts, dtype=np.float64)
    if q >= 1.0 or q <= 0.5:
        return x.copy()
    lo = np.quantile(x, 1.0 - q, axis=0, keepdims=True, method="higher")
    hi = np.quantile(x, q, axis=0, keepdims=True, method="lower")
    return np.clip(x, lo, hi)


def fit_nuisance_subspace(nuisance_deltas: np.ndarray, rank: int = 8, eps: float = 1e-12) -> np.ndarray:
    """Extract top-k orthonormal nuisance subspace basis U [k, d] via SVD."""
    D = np.asarray(nuisance_deltas, dtype=np.float64)
    if D.ndim == 1:
        D = D[None, :]
    _, S, Vt = np.linalg.svd(D, full_matrices=False)
    k = min(rank, Vt.shape[0])
    keep = S[:k] > eps * (S[0] if len(S) > 0 else 1.0)
    k_eff = int(np.sum(keep))
    if k_eff == 0:
        return np.zeros((0, D.shape[1]), dtype=np.float64)
    return Vt[:k_eff]


def project_out_subspace(v: np.ndarray, basis: np.ndarray, renormalize: bool = True, eps: float = 1e-12) -> np.ndarray:
    """Remove all components of vector v lying inside orthonormal row-basis [k, d]."""
    v64 = np.asarray(v, dtype=np.float64).copy()
    if basis.size > 0:
        coeffs = basis @ v64  # [k]
        v64 = v64 - coeffs @ basis
    if renormalize:
        n = float(np.linalg.norm(v64))
        if n > eps:
            v64 /= n
    return v64


def orthogonalize_multi_attributes(
    vectors: dict[str, np.ndarray],
    priority_order: list[str] | None = None,
    eps: float = 1e-12,
) -> dict[str, np.ndarray]:
    """Gram-Schmidt orthogonalize multiple steering directions in priority order.

    Higher-priority attributes remain untouched; lower-priority auxiliary vectors
    (e.g. microPi / format helpers) are projected orthogonal to all higher-priority
    directions so they cannot destructively interfere.
    """
    names = priority_order if priority_order is not None else list(vectors.keys())
    basis_rows: list[np.ndarray] = []
    out: dict[str, np.ndarray] = {}

    for name in names:
        v = np.asarray(vectors[name], dtype=np.float64).copy()
        for b in basis_rows:
            v = v - float(np.dot(v, b)) * b
        n = float(np.linalg.norm(v))
        if n > eps:
            v = v / n
            basis_rows.append(v)
        out[name] = v
    return out


def symmetric_lowdin_orthogonalize(
    vectors: dict[str, np.ndarray],
    eps: float = 1e-8,
) -> dict[str, np.ndarray]:
    """Order-invariant symmetric Löwdin orthogonalization: V_orth = (V V^T)^{-1/2} V.

    Finds the closest mutually orthonormal set of directions in Frobenius norm
    (minimal distortion to every attribute, independent of dict ordering).
    """
    names = list(vectors.keys())
    if len(names) <= 1:
        out = {}
        for k, v in vectors.items():
            v64 = np.asarray(v, dtype=np.float64)
            n = float(np.linalg.norm(v64))
            out[k] = (v64 / n) if n > eps else v64.copy()
        return out

    rows = []
    for k in names:
        v64 = np.asarray(vectors[k], dtype=np.float64)
        n = float(np.linalg.norm(v64))
        rows.append((v64 / n) if n > eps else v64.copy())
    V = np.stack(rows, axis=0)  # [K, D]
    gram = V @ V.T              # [K, K]
    eigvals, eigvecs = np.linalg.eigh(gram)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(eigvals, eps))
    W = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T  # (V V^T)^{-1/2}
    V_orth = W @ V
    out: dict[str, np.ndarray] = {}
    for i, k in enumerate(names):
        v = V_orth[i]
        n = float(np.linalg.norm(v))
        out[k] = (v / n) if n > eps else v
    return out
