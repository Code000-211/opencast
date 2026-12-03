"""On-Policy Decode-Contrastive Extraction & Hy4Flash Balanced-Aggressive Utility (OpenCAST v0.6).

100% `.rad`-native (zero BF16 / PyTorch downloads):
  1. Computes `DecodeLoopProfile` features (`think_token_ratio`, `decode_cosine_drift`,
     `loop_entropy`) directly from live Radiance rollouts + `OPENCAST_DECODE_TAP_DIR` taps.
  2. Extracts the true decode-time `<think>` loop-breaking direction from short-vs-long
     on-policy rollouts (using `shrinkage_lda` or mean-diff) and blends it with prefill
     contrastive pairs (`decode_blend=0.65`) across a wider mid-stack band.
  3. Provides `compute_hy4flash_utility()` targeting the Hy4Flash Balanced-Aggressive
     operating point (`-30%` to `-50%` tokens AND `>= Stock` to `+15%` score, 0 degeneration).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import numpy as np


@dataclass(frozen=True)
class DecodeLoopProfile:
    """Empirical decode-time reasoning loop features for LightGBM v3 cross-model generalization."""
    think_token_ratio: float = 0.65      # fraction of completion tokens spent inside <think>
    decode_cosine_drift: float = 0.18    # mean 1 - cos(h_t, h_{t+1}) during decode (low = stuck loop)
    loop_entropy: float = 0.55           # unique 4-gram ratio inside <think> (low = repetitive loop)


def compute_think_and_loop_stats(responses: list[str]) -> tuple[float, float]:
    """Compute `(think_token_ratio, loop_entropy)` from a list of raw model completions."""
    if not responses:
        return 0.65, 0.55
    ratios: list[float] = []
    entropies: list[float] = []
    for text in responses:
        total_len = max(1, len(text))
        m = re.search(r"<think>(.*?)(?:</think>|$)", text, flags=re.DOTALL | re.IGNORECASE)
        think_txt = m.group(1) if m else ""
        ratios.append(len(think_txt) / float(total_len))
        words = (think_txt or text).lower().split()
        if len(words) >= 8:
            ngrams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
            entropies.append(len(set(ngrams)) / float(len(ngrams)))
        else:
            entropies.append(0.85)
    return round(float(np.mean(ratios)), 4), round(float(np.mean(entropies)), 4)


def compute_decode_cosine_drift(decode_rows: np.ndarray) -> float:
    """Compute mean step-to-step cosine drift `1 - cos(h_t, h_{t+1})` across tapped decode states."""
    X = np.asarray(decode_rows, dtype=np.float32)
    if X.ndim != 2 or X.shape[0] < 3:
        return 0.18
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    Xn = X / np.maximum(norms, 1e-8)
    cos_adj = np.sum(Xn[:-1] * Xn[1:], axis=1)
    drift = float(np.mean(1.0 - np.clip(cos_adj, -1.0, 1.0)))
    return round(float(np.clip(drift, 0.0, 1.0)), 4)


def load_decode_tap_bf16(path: str | Path, hidden_dim: int) -> np.ndarray:
    """Load `decode_layer_XX.bf16` into `(N, hidden_dim)` float32 array."""
    raw = np.fromfile(path, dtype=np.uint16)
    n_rows = raw.size // hidden_dim
    if n_rows == 0:
        return np.zeros((0, hidden_dim), dtype=np.float32)
    raw = raw[: n_rows * hidden_dim].reshape(n_rows, hidden_dim)
    u32 = raw.astype(np.uint32) << 16
    return u32.view(np.float32)


def extract_decode_contrastive_direction(
    short_acts: np.ndarray,
    long_acts: np.ndarray,
    *,
    prefill_dir: np.ndarray | None = None,
    decode_blend: float = 0.65,
    lda_shrinkage: float = 0.20,
) -> np.ndarray:
    """Extract a unit decode-time anti-overthink direction from short vs. long `<think>` rollouts.

    Uses regularized diagonal-shrinkage LDA (fast & stable even for high-D decode taps),
    then blends with `prefill_dir` (if provided) so both prefill intent and decode loop
    dynamics are captured.
    """
    Xs = np.asarray(short_acts, dtype=np.float64)
    Xl = np.asarray(long_acts, dtype=np.float64)
    if Xs.shape[0] >= 4 and Xl.shape[0] >= 4:
        mu_s = np.mean(Xs, axis=0)
        mu_l = np.mean(Xl, axis=0)
        diff = mu_s - mu_l
        var_s = np.var(Xs, axis=0)
        var_l = np.var(Xl, axis=0)
        pooled_var = 0.5 * (var_s + var_l)
        mean_var = float(np.mean(pooled_var)) + 1e-8
        shrunk_var = (1.0 - lda_shrinkage) * pooled_var + lda_shrinkage * mean_var
        d_dec = diff / np.maximum(shrunk_var, 1e-6)
        n_dec = float(np.linalg.norm(d_dec))
        u_dec = (d_dec / max(n_dec, 1e-8)).astype(np.float32)
    else:
        u_dec = None

    if u_dec is not None and prefill_dir is not None:
        up = np.asarray(prefill_dir, dtype=np.float32)
        up = up / max(float(np.linalg.norm(up)), 1e-8)
        # Align sign so decode and prefill vectors cooperate constructively
        if float(np.dot(u_dec, up)) < 0.0:
            u_dec = -u_dec
        mix = float(decode_blend) * u_dec + (1.0 - float(decode_blend)) * up
        return (mix / max(float(np.linalg.norm(mix)), 1e-8)).astype(np.float32)
    if u_dec is not None:
        return u_dec
    if prefill_dir is not None:
        up = np.asarray(prefill_dir, dtype=np.float32)
        return (up / max(float(np.linalg.norm(up)), 1e-8)).astype(np.float32)
    raise ValueError("Need either valid short/long decode activations or a prefill_dir.")


def compute_hy4flash_utility(
    stock_score: float,
    steer_score: float,
    stock_tokens: int,
    steer_tokens: int,
    *,
    degenerated: bool = False,
) -> float:
    """Smooth Stock-relative utility targeting Hy4Flash Balanced-Aggressive:
      - `-30%` to `-50%` token reduction
      - `>= Stock` to `+15%` frontier score
      - Strict zero-degeneration guard
    Stock baseline always has utility `0.0`.
    """
    if degenerated:
        return -1.50
    score_delta = float(steer_score) - float(stock_score)
    tok_red = (float(stock_tokens) - float(steer_tokens)) / float(max(1, stock_tokens))

    # Asymmetric score term: strongly penalize score loss, generously reward score gain
    score_term = 1.60 * score_delta if score_delta >= 0.0 else 2.80 * score_delta

    # Token reduction term: smooth gain up to -55% (peaks in -30%..-50% Hy4Flash band)
    tok_clamped = float(np.clip(tok_red, -0.50, 0.55))
    tok_term = 0.90 * tok_clamped

    # Bonus for hitting the exact Hy4Flash target band (-30%..-50% tokens & zero score regression)
    sweet_bonus = 0.15 if (score_delta >= -1e-6 and tok_red >= 0.25) else 0.0

    return round(score_term + tok_term + sweet_bonus, 5)
