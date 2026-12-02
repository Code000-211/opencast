"""Unsupervised / Semi-Supervised Contrastive Concept Discovery (Top-K Sparse Dictionary Learning).

Instead of requiring humans to invent every steering recipe by hand, discovers latent
failure/success concepts directly from verified rollout hidden states (`X_good` vs `X_bad`):
  1. Fits a Top-K Sparse Autoencoder / Orthogonal Sparse Dictionary (`D_atoms [M, D]`)
     on centered rollout states in pure NumPy (fast mini-batch ISTA/Top-K hard-thresholding).
  2. Scores every discovered sparse atom by its **Discriminative AUROC** separating
     `X_good` (clean solves) from `X_bad` (loops / failures) and its effect size (Cohen's d).
  3. Returns the top discovered unit concepts ready to export directly as `.cast4` GGUFs!
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np

from opencast.export.cast4_gguf import write_cast4_gguf
from opencast.optimize.value_head import compute_auroc


@dataclass
class DiscoveredConcept:
    concept_id: int
    auroc: float
    cohens_d: float
    activation_rate_good: float
    activation_rate_bad: float
    direction: np.ndarray  # [D] unit float32 (oriented toward X_good)


def discover_contrastive_concepts(
    X_good: np.ndarray,
    X_bad: np.ndarray,
    *,
    n_atoms: int = 16,
    top_k: int = 3,
    steps: int = 80,
    lr: float = 0.08,
    seed: int = 42,
) -> list[DiscoveredConcept]:
    """Discover sparse discriminative latent concepts separating `X_good` from `X_bad`.

    Uses a lightweight Top-K Sparse Autoencoder / Dictionary Learning loop (`Z = TopK(X @ W^T)`)
    with unit-norm dictionary atoms, then ranks every discovered atom by Mann-Whitney AUROC
    and Cohen's d (oriented so positive projections correlate with `X_good`).
    """
    rng = np.random.default_rng(seed)
    Xg = np.asarray(X_good, dtype=np.float64)
    Xb = np.asarray(X_bad, dtype=np.float64)
    X_all = np.concatenate([Xg, Xb], axis=0)
    y_all = np.array([1.0] * Xg.shape[0] + [0.0] * Xb.shape[0], dtype=np.float64)

    # Center and L2-normalize states so dictionary focuses on directional concepts
    X_u = X_all / np.maximum(np.linalg.norm(X_all, axis=1, keepdims=True), 1e-8)
    mean = X_u.mean(axis=0, keepdims=True)
    Xc = X_u - mean
    N, D = Xc.shape
    M = min(n_atoms, max(2, N - 1))
    k_eff = min(top_k, M)

    # Initialize dictionary atoms from top SVD directions + random perturbations
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    init_k = min(M, Vt.shape[0])
    atoms = np.zeros((M, D), dtype=np.float64)
    atoms[:init_k] = Vt[:init_k]
    if init_k < M:
        atoms[init_k:] = rng.standard_normal((M - init_k, D))
    atoms /= np.maximum(np.linalg.norm(atoms, axis=1, keepdims=True), 1e-8)

    # Top-K Sparse Dictionary Learning (tied encoder/decoder, unit-norm atoms)
    for _ in range(steps):
        # Encode: Top-K hard thresholding on |Xc @ atoms^T|
        acts = Xc @ atoms.T  # [N, M]
        abs_acts = np.abs(acts)
        # Keep only top k_eff activations per sample
        thresh = np.partition(abs_acts, M - k_eff, axis=1)[:, M - k_eff:M - k_eff + 1]
        Z = np.where(abs_acts >= thresh, acts, 0.0)  # [N, M]

        # Reconstruction residual & dictionary gradient
        recon = Z @ atoms  # [N, D]
        err = recon - Xc   # [N, D]
        grad_atoms = (Z.T @ err) / max(1, N)  # [M, D]
        atoms -= lr * grad_atoms
        atoms /= np.maximum(np.linalg.norm(atoms, axis=1, keepdims=True), 1e-8)

    # Score every discovered atom on discriminative power (AUROC & Cohen's d)
    concepts: list[DiscoveredConcept] = []
    n_g = Xg.shape[0]
    for m in range(M):
        u = atoms[m].copy()
        proj = Xc @ u
        pg, pb = proj[:n_g], proj[n_g:]
        # Orient atom toward X_good
        if float(np.mean(pg)) < float(np.mean(pb)):
            u = -u
            pg, pb = -pg, -pb
            proj = -proj

        auroc = compute_auroc(y_all, proj)
        pooled_std = float(np.sqrt(0.5 * (float(np.var(pg)) + float(np.var(pb))) + 1e-8))
        cohens_d = round(float((np.mean(pg) - np.mean(pb)) / pooled_std), 4)
        concepts.append(DiscoveredConcept(
            concept_id=m,
            auroc=auroc,
            cohens_d=cohens_d,
            activation_rate_good=round(float(np.mean(pg > 0.0)), 4),
            activation_rate_bad=round(float(np.mean(pb > 0.0)), 4),
            direction=u.astype(np.float32),
        ))

    concepts.sort(key=lambda c: (c.auroc, c.cohens_d), reverse=True)
    return concepts


def export_discovered_concept_gguf(
    concepts_by_layer: dict[int, DiscoveredConcept],
    out_gguf: str | Path,
    arch: str,
    scale: float,
) -> tuple[str, Path]:
    """Export the top discovered concept per layer directly as a verified `.cast4` GGUF."""
    lids = sorted(concepts_by_layer.keys())
    tensors = {f"direction.{l}": concepts_by_layer[l].direction for l in lids}
    sidecar = {
        "mode": "add",
        "scale": float(scale),
        "layer_range": [lids[0], lids[-1]],
        "opencast_discovered_concept": {
            "mean_auroc": round(float(np.mean([concepts_by_layer[l].auroc for l in lids])), 4),
            "mean_cohens_d": round(float(np.mean([concepts_by_layer[l].cohens_d for l in lids])), 4),
        },
    }
    return write_cast4_gguf(out_gguf, tensors, arch=arch, sidecar_meta=sidecar)
