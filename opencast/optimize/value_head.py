"""Dual-Use Hidden-State Value-MLP (PRM-Replacement) & Runtime ValueController.

Predicts `V(h_t) in [0, 1]` (= probability that the current reasoning trace ends cleanly
and correctly) directly from mid-stack residual states `h_t` with zero external reward model:
  1. **N = 1 Decode Steering Modulation (`ValueController.step_steering_multiplier`)**:
     Dynamically boosts `anti_overthink` steering via EMA when `V(h_t)` drops below
     `tau_steer` (derailing / looping), and relaxes steering when `V(h_t) > tau_relax`.
  2. **N > 1 Shared-KV TTC / Mini-MCTS Pruning (`ValueController.should_prune`)**:
     Early-prunes low-value or trailing parallel branches mid-`<think>` to save compute.
  3. **Portable Export**: Saves as `value_head.npz` + `value_head.json` AND optional `.cast4` GGUF
     tensors (`cast.value_head.*`) for native C++ Radiance TTC loading.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np

from opencast.export.cast4_gguf import write_cast4_gguf


@dataclass
class ValueHeadMetrics:
    val_auroc: float
    val_accuracy: float
    val_prune_precision: float  # fraction of pruned branches that were truly bad (y == 0)
    val_prune_recall: float     # fraction of bad branches caught early
    n_train: int
    n_val: int


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Mann-Whitney U AUROC in pure NumPy."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    s = np.asarray(y_score, dtype=np.float64).ravel()
    pos = s[y == 1.0]
    neg = s[y == 0.0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Vectorized pairwise comparison
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0))
    return round(wins / (len(pos) * len(neg)), 4)


@dataclass
class HiddenStateValueMLP:
    probe_layer: int
    d_pca: int
    hidden_dim: int
    pca_mean: np.ndarray   # [D] float32
    pca_proj: np.ndarray   # [D, d_pca] float32
    w1: np.ndarray         # [d_pca, H] float32
    b1: np.ndarray         # [H] float32
    w2: np.ndarray         # [H, 1] float32
    b2: np.ndarray         # [1] float32
    metrics: ValueHeadMetrics | None = None

    def predict(self, h: np.ndarray) -> np.ndarray:
        """Predict success probability `V(h) in [0, 1]` for `[D]` or `[B, D]` states."""
        x = np.asarray(h, dtype=np.float64)
        single = x.ndim == 1
        if single:
            x = x[None, :]
        x_u = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
        z = (x_u - self.pca_mean.astype(np.float64)[None, :]) @ self.pca_proj.astype(np.float64)
        h1 = np.maximum(0.0, z @ self.w1.astype(np.float64) + self.b1.astype(np.float64)[None, :])
        logits = (h1 @ self.w2.astype(np.float64) + self.b2.astype(np.float64)[None, :]).ravel()
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        return float(probs[0]) if single else probs

    def save(self, out_dir: str | Path, export_gguf_arch: str | None = None) -> Path:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        np.savez(
            od / "value_head.npz",
            pca_mean=self.pca_mean,
            pca_proj=self.pca_proj,
            w1=self.w1,
            b1=self.b1,
            w2=self.w2,
            b2=self.b2,
        )
        meta = {
            "schema": "opencast.value_head.v1",
            "probe_layer": self.probe_layer,
            "d_pca": self.d_pca,
            "hidden_dim": self.hidden_dim,
            "metrics": None if self.metrics is None else {
                "val_auroc": self.metrics.val_auroc,
                "val_accuracy": self.metrics.val_accuracy,
                "val_prune_precision": self.metrics.val_prune_precision,
                "val_prune_recall": self.metrics.val_prune_recall,
                "n_train": self.metrics.n_train,
                "n_val": self.metrics.n_val,
            },
        }
        if export_gguf_arch:
            write_cast4_gguf(
                od / f"{export_gguf_arch}-value-head.gguf",
                {
                    "cast.value_head.pca_mean": self.pca_mean,
                    "cast.value_head.pca_proj": self.pca_proj,
                    "cast.value_head.w1": self.w1,
                    "cast.value_head.b1": self.b1,
                    "cast.value_head.w2": self.w2,
                    "cast.value_head.b2": self.b2,
                },
                arch=export_gguf_arch,
                sidecar_meta=meta,
            )
        p = od / "value_head.json"
        p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, pack_dir: str | Path) -> "HiddenStateValueMLP":
        od = Path(pack_dir)
        meta = json.loads((od / "value_head.json").read_text(encoding="utf-8"))
        npz = np.load(od / "value_head.npz")
        return cls(
            probe_layer=int(meta["probe_layer"]),
            d_pca=int(meta["d_pca"]),
            hidden_dim=int(meta["hidden_dim"]),
            pca_mean=npz["pca_mean"],
            pca_proj=npz["pca_proj"],
            w1=npz["w1"],
            b1=npz["b1"],
            w2=npz["w2"],
            b2=npz["b2"],
        )


def train_value_head(
    X_states: np.ndarray,
    y_success: np.ndarray,
    probe_layer: int,
    *,
    d_pca: int = 32,
    hidden_dim: int = 64,
    epochs: int = 250,
    lr: float = 0.01,
    weight_decay: float = 2e-3,
    val_frac: float = 0.25,
    prune_threshold: float = 0.35,
    seed: int = 42,
) -> HiddenStateValueMLP:
    """Train the Frozen-PCA + 2-Layer Value-MLP (`D -> d_pca -> 64 -> 1`) in pure NumPy."""
    rng = np.random.default_rng(seed)
    X_raw = np.asarray(X_states, dtype=np.float64)
    y = np.asarray(y_success, dtype=np.float64).ravel()
    N = X_raw.shape[0]

    # Stratified split so both classes appear in val
    pos_idx = np.where(y == 1.0)[0]
    neg_idx = np.where(y == 0.0)[0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    nv_p = max(1, int(round(len(pos_idx) * val_frac))) if len(pos_idx) > 1 else 0
    nv_n = max(1, int(round(len(neg_idx) * val_frac))) if len(neg_idx) > 1 else 0
    val_idx = np.concatenate([pos_idx[:nv_p], neg_idx[:nv_n]])
    tr_idx = np.concatenate([pos_idx[nv_p:], neg_idx[nv_n:]])
    if len(val_idx) == 0:
        val_idx = tr_idx

    X_u = X_raw / np.maximum(np.linalg.norm(X_raw, axis=1, keepdims=True), 1e-8)
    pca_mean = X_u[tr_idx].mean(axis=0)
    Z_tr_raw = X_u[tr_idx] - pca_mean[None, :]
    _, _, Vt = np.linalg.svd(Z_tr_raw, full_matrices=False)
    k_pca = min(d_pca, Vt.shape[0])
    pca_proj = Vt[:k_pca].T

    Z_tr = Z_tr_raw @ pca_proj
    Z_val = (X_u[val_idx] - pca_mean[None, :]) @ pca_proj
    y_tr = y[tr_idx][:, None]
    y_val = y[val_idx]

    w1 = rng.standard_normal((k_pca, hidden_dim)) * np.sqrt(2.0 / max(1, k_pca))
    b1 = np.zeros(hidden_dim, dtype=np.float64)
    w2 = rng.standard_normal((hidden_dim, 1)) * np.sqrt(1.0 / hidden_dim)
    b2 = np.zeros(1, dtype=np.float64)

    params = [w1, b1, w2, b2]
    m_a = [np.zeros_like(p) for p in params]
    v_a = [np.zeros_like(p) for p in params]
    b1_a, b2_a, eps = 0.9, 0.999, 1e-8

    for ep in range(1, epochs + 1):
        z1 = Z_tr @ w1 + b1[None, :]
        h1 = np.maximum(0.0, z1)
        logits = h1 @ w2 + b2[None, :]
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

        dlogits = (probs - y_tr) / max(1, Z_tr.shape[0])
        gw2 = h1.T @ dlogits + weight_decay * w2
        gb2 = dlogits.sum(axis=0)
        dz1 = (dlogits @ w2.T) * (z1 > 0.0)
        gw1 = Z_tr.T @ dz1 + weight_decay * w1
        gb1 = dz1.sum(axis=0)

        for idx, (p, g) in enumerate(zip(params, [gw1, gb1, gw2, gb2])):
            m_a[idx] = b1_a * m_a[idx] + (1.0 - b1_a) * g
            v_a[idx] = b2_a * v_a[idx] + (1.0 - b2_a) * (g * g)
            m_h = m_a[idx] / (1.0 - b1_a ** ep)
            v_h = v_a[idx] / (1.0 - b2_a ** ep)
            p -= lr * m_h / (np.sqrt(v_h) + eps)

    val_h1 = np.maximum(0.0, Z_val @ w1 + b1[None, :])
    val_logits = (val_h1 @ w2 + b2[None, :]).ravel()
    val_probs = 1.0 / (1.0 + np.exp(-np.clip(val_logits, -30.0, 30.0)))

    auroc = compute_auroc(y_val, val_probs)
    acc = round(float(np.mean((val_probs >= 0.5) == (y_val == 1.0))), 4)
    pruned = val_probs < prune_threshold
    bad = y_val == 0.0
    prune_prec = round(float(np.sum(pruned & bad) / max(1, np.sum(pruned))), 4) if np.any(pruned) else 1.0
    prune_rec = round(float(np.sum(pruned & bad) / max(1, np.sum(bad))), 4) if np.any(bad) else 0.0

    metrics = ValueHeadMetrics(
        val_auroc=auroc,
        val_accuracy=acc,
        val_prune_precision=prune_prec,
        val_prune_recall=prune_rec,
        n_train=len(tr_idx),
        n_val=len(val_idx),
    )
    return HiddenStateValueMLP(
        probe_layer=probe_layer,
        d_pca=k_pca,
        hidden_dim=hidden_dim,
        pca_mean=pca_mean.astype(np.float32),
        pca_proj=pca_proj.astype(np.float32),
        w1=w1.astype(np.float32),
        b1=b1.astype(np.float32),
        w2=w2.astype(np.float32),
        b2=b2.astype(np.float32),
        metrics=metrics,
    )


class ValueController:
    """Dual-Use runtime controller powered by `HiddenStateValueMLP`.

    - N = 1 Decode: Dynamically modulates steering scale via EMA based on `V(h_t)`.
    - N > 1 TTC / Mini-MCTS: Emits `should_prune(h_t, peer_scores)` to cancel failing branches early.
    """

    def __init__(
        self,
        value_head: HiddenStateValueMLP,
        *,
        tau_steer: float = 0.45,
        tau_relax: float = 0.75,
        max_boost: float = 1.35,
        min_scale: float = 0.50,
        ema_eta: float = 0.30,
        tau_prune: float = 0.25,
        peer_margin: float = 0.35,
    ):
        self.value_head = value_head
        self.tau_steer = tau_steer
        self.tau_relax = tau_relax
        self.max_boost = max_boost
        self.min_scale = min_scale
        self.ema_eta = ema_eta
        self.tau_prune = tau_prune
        self.peer_margin = peer_margin
        self.current_mult: float = 1.0

    def reset(self) -> None:
        self.current_mult = 1.0

    def step_steering_multiplier(self, h_t: np.ndarray) -> tuple[float, float]:
        """Compute updated `(steering_multiplier, value_score)` for N=1 decode."""
        v = float(self.value_head.predict(h_t))
        if v < self.tau_steer:
            # Linearly ramp from 1.0 up to max_boost as v drops toward 0
            frac = (self.tau_steer - v) / max(1e-6, self.tau_steer)
            target = 1.0 + frac * (self.max_boost - 1.0)
        elif v > self.tau_relax:
            # Smoothly relax steering when trace is confidently on-track
            frac = (v - self.tau_relax) / max(1e-6, 1.0 - self.tau_relax)
            target = 1.0 - frac * (1.0 - self.min_scale)
        else:
            target = 1.0
        self.current_mult = round((1.0 - self.ema_eta) * self.current_mult + self.ema_eta * target, 4)
        return self.current_mult, round(v, 4)

    def should_prune(
        self,
        h_t: np.ndarray,
        peer_scores: list[float] | None = None,
    ) -> tuple[bool, float, str]:
        """Decide whether a parallel TTC / Mini-MCTS branch should be pruned early."""
        v = float(self.value_head.predict(h_t))
        if v < self.tau_prune:
            return True, round(v, 4), f"below_tau_prune({v:.2f}<{self.tau_prune:.2f})"
        if peer_scores:
            best_peer = max(peer_scores)
            if (best_peer - v) > self.peer_margin:
                return True, round(v, 4), f"trailing_best_peer({v:.2f}<<{best_peer:.2f})"
        return False, round(v, 4), "keep"
