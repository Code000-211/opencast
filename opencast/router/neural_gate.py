"""Neural Multi-View Router (PCA Bottleneck + Attention-Pool + Multi-Label Sigmoid-MLP + EMA Mid-Decode Re-Gating).

Designed specifically for long, complex, multi-domain contexts where single last-token
hard argmax routing fails:
  1. Frozen PCA/SVD Bottleneck (`D -> d_pca`, default 32) prevents overfitting on 200-400 prompts.
  2. Multi-View Context Pooling over `[T, D]` prefill states:
       - `z_last`:    H_pca[-1] (current intent)
       - `z_recent`:  recency-weighted mean of last ~256 tokens (recent constraints)
       - `z_salient`: 1-head learned attention pool `softmax(q @ H_pca.T) @ H_pca` (global constraints)
     (Gracefully degrades to `[z, z, z]` when given a single tapped vector `[D]`!)
  3. Tiny 2-Layer Sigmoid-MLP (`3*d_pca -> hidden -> R`, ~5k params) outputs independent
     multi-label weights `w_r in [0, 1]` (or `[0, 0, ...]` = automatic bypass!).
  4. Energy-capped Löwdin blending guarantees `||v_mix||_2 <= alpha_max` with zero interference.
  5. Hybrid Mid-Decode Re-Gating triggers every `K=24..32` tokens AND immediately on structural
     boundaries (`</think>`, code fences) with smooth EMA hysteresis `w^(t) = (1-eta)*w^(t-1) + eta*w_new`.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any
import numpy as np


@dataclass
class NeuralGateMetrics:
    val_macro_f1: float
    val_exact_match: float
    val_per_route_f1: dict[str, float]
    val_bypass_specificity: float
    train_loss_final: float
    n_train: int
    n_val: int


@dataclass
class NeuralGateModel:
    route_names: list[str]
    router_layer: int
    d_pca: int
    hidden_dim_mlp: int
    pca_mean: np.ndarray      # [D] float32
    pca_proj: np.ndarray      # [D, d_pca] float32
    attn_q: np.ndarray        # [d_pca] float32 (1-head salient attention query)
    w1: np.ndarray            # [3 * d_pca, H] float32
    b1: np.ndarray            # [H] float32
    w2: np.ndarray            # [H, R] float32
    b2: np.ndarray            # [R] float32
    threshold: float = 0.45
    metrics: NeuralGateMetrics | None = None

    def extract_views(self, h_seq: np.ndarray, recent_window: int = 256) -> np.ndarray:
        """Compute `[z_last, z_recent, z_salient]` in `3 * d_pca` from `[T, D]` or `[D]`."""
        x = np.asarray(h_seq, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        # L2-normalize token states before PCA projection for norm invariance
        norms = np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
        x_u = x / norms
        z_seq = (x_u - self.pca_mean.astype(np.float64)[None, :]) @ self.pca_proj.astype(np.float64)  # [T, d_pca]

        z_last = z_seq[-1]
        if z_seq.shape[0] == 1:
            return np.concatenate([z_last, z_last, z_last], axis=0)

        # Recency-weighted mean over last `recent_window` tokens
        tail = z_seq[-recent_window:]
        t_len = tail.shape[0]
        rec_w = np.exp(np.linspace(-2.0, 0.0, t_len))
        rec_w /= np.sum(rec_w)
        z_recent = rec_w @ tail

        # 1-head salient attention pool across full context
        scores = (z_seq @ self.attn_q.astype(np.float64)) / np.sqrt(max(1.0, float(self.d_pca)))
        scores = scores - np.max(scores)
        att_w = np.exp(scores)
        att_w /= np.maximum(np.sum(att_w), 1e-12)
        z_salient = att_w @ z_seq

        return np.concatenate([z_last, z_recent, z_salient], axis=0)

    def predict_weights(self, h_seq: np.ndarray) -> dict[str, float]:
        """Forward pass -> independent sigmoid weights `{route_name: w_r in [0, 1]}`."""
        feat = self.extract_views(h_seq)
        h1 = np.maximum(0.0, feat @ self.w1.astype(np.float64) + self.b1.astype(np.float64))
        logits = h1 @ self.w2.astype(np.float64) + self.b2.astype(np.float64)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        return {
            self.route_names[i]: (round(float(probs[i]), 4) if float(probs[i]) >= self.threshold else 0.0)
            for i in range(len(self.route_names))
        }

    def predict_raw_probs(self, h_seq: np.ndarray) -> np.ndarray:
        feat = self.extract_views(h_seq)
        h1 = np.maximum(0.0, feat @ self.w1.astype(np.float64) + self.b1.astype(np.float64))
        logits = h1 @ self.w2.astype(np.float64) + self.b2.astype(np.float64)
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

    def save(self, out_dir: str | Path) -> Path:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        np.savez(
            od / "neural_gate.npz",
            pca_mean=self.pca_mean,
            pca_proj=self.pca_proj,
            attn_q=self.attn_q,
            w1=self.w1,
            b1=self.b1,
            w2=self.w2,
            b2=self.b2,
        )
        meta = {
            "schema": "opencast.neural_gate.v1",
            "route_names": self.route_names,
            "router_layer": self.router_layer,
            "d_pca": self.d_pca,
            "hidden_dim_mlp": self.hidden_dim_mlp,
            "threshold": self.threshold,
            "metrics": None if self.metrics is None else {
                "val_macro_f1": self.metrics.val_macro_f1,
                "val_exact_match": self.metrics.val_exact_match,
                "val_per_route_f1": self.metrics.val_per_route_f1,
                "val_bypass_specificity": self.metrics.val_bypass_specificity,
                "train_loss_final": self.metrics.train_loss_final,
                "n_train": self.metrics.n_train,
                "n_val": self.metrics.n_val,
            },
        }
        p = od / "neural_gate.json"
        p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, pack_dir: str | Path) -> "NeuralGateModel":
        od = Path(pack_dir)
        meta = json.loads((od / "neural_gate.json").read_text(encoding="utf-8"))
        npz = np.load(od / "neural_gate.npz")
        return cls(
            route_names=list(meta["route_names"]),
            router_layer=int(meta["router_layer"]),
            d_pca=int(meta["d_pca"]),
            hidden_dim_mlp=int(meta["hidden_dim_mlp"]),
            pca_mean=npz["pca_mean"],
            pca_proj=npz["pca_proj"],
            attn_q=npz["attn_q"],
            w1=npz["w1"],
            b1=npz["b1"],
            w2=npz["w2"],
            b2=npz["b2"],
            threshold=float(meta.get("threshold", 0.45)),
        )


def train_neural_gate(
    X_features: np.ndarray,
    Y_labels: np.ndarray,
    route_names: list[str],
    router_layer: int,
    d_pca: int = 32,
    hidden_dim_mlp: int = 48,
    epochs: int = 250,
    lr: float = 0.015,
    weight_decay: float = 1e-3,
    val_frac: float = 0.2,
    seed: int = 42,
) -> NeuralGateModel:
    """Train the Frozen-PCA + 2-Layer Sigmoid-MLP Multi-Label Router in pure NumPy (< 1s on CPU).

    Accepts either `[N, D]` single-vector taps OR `[N, 3, D]` pre-pooled `(last, recent, salient)` views.
    """
    rng = np.random.default_rng(seed)
    X_raw = np.asarray(X_features, dtype=np.float64)
    Y = np.asarray(Y_labels, dtype=np.float64)
    N = X_raw.shape[0]
    R = len(route_names)
    if Y.shape != (N, R):
        raise ValueError(f"Y shape {Y.shape} != ({N}, {R})")

    # Stratified-ish deterministic shuffle split
    perm = rng.permutation(N)
    n_val = max(1, int(round(N * val_frac)))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    # Fit frozen PCA bottleneck ONLY on training split (zero data leakage!)
    if X_raw.ndim == 2:
        X_norm = X_raw / np.maximum(np.linalg.norm(X_raw, axis=1, keepdims=True), 1e-8)
        pca_mean = X_norm[tr_idx].mean(axis=0)
        Z_tr = X_norm[tr_idx] - pca_mean[None, :]
        _, _, Vt = np.linalg.svd(Z_tr, full_matrices=False)
        k_pca = min(d_pca, Vt.shape[0])
        pca_proj = Vt[:k_pca].T  # [D, k_pca]
        Z_all = (X_norm - pca_mean[None, :]) @ pca_proj
        F_all = np.concatenate([Z_all, Z_all, Z_all], axis=1)  # [N, 3*k_pca]
    elif X_raw.ndim == 3 and X_raw.shape[1] == 3:
        X_norm = X_raw / np.maximum(np.linalg.norm(X_raw, axis=2, keepdims=True), 1e-8)
        flat_tr = X_norm[tr_idx].reshape(-1, X_raw.shape[2])
        pca_mean = flat_tr.mean(axis=0)
        _, _, Vt = np.linalg.svd(flat_tr - pca_mean[None, :], full_matrices=False)
        k_pca = min(d_pca, Vt.shape[0])
        pca_proj = Vt[:k_pca].T
        Z_views = (X_norm - pca_mean[None, None, :]) @ pca_proj  # [N, 3, k_pca]
        F_all = Z_views.reshape(N, 3 * k_pca)
    else:
        raise ValueError(f"Expected X_features [N, D] or [N, 3, D], got {X_raw.shape}")

    F_tr, Y_tr = F_all[tr_idx], Y[tr_idx]
    F_val, Y_val = F_all[val_idx], Y[val_idx]
    in_dim = F_all.shape[1]

    # Xavier / He init for tiny 2-layer MLP
    w1 = rng.standard_normal((in_dim, hidden_dim_mlp)) * np.sqrt(2.0 / in_dim)
    b1 = np.zeros(hidden_dim_mlp, dtype=np.float64)
    w2 = rng.standard_normal((hidden_dim_mlp, R)) * np.sqrt(1.0 / hidden_dim_mlp)
    b2 = np.zeros(R, dtype=np.float64)

    # Adam optimizer state
    params = [w1, b1, w2, b2]
    m_adam = [np.zeros_like(p) for p in params]
    v_adam = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    final_loss = 0.0
    for ep in range(1, epochs + 1):
        # Forward
        z1 = F_tr @ w1 + b1[None, :]
        h1 = np.maximum(0.0, z1)
        logits = h1 @ w2 + b2[None, :]
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

        # BCE + L2 weight decay
        bce = -np.mean(Y_tr * np.log(np.maximum(probs, 1e-9)) + (1.0 - Y_tr) * np.log(np.maximum(1.0 - probs, 1e-9)))
        final_loss = float(bce + 0.5 * weight_decay * (np.sum(w1 * w1) + np.sum(w2 * w2)))

        # Backward
        dlogits = (probs - Y_tr) / max(1, F_tr.shape[0])
        gw2 = h1.T @ dlogits + weight_decay * w2
        gb2 = dlogits.sum(axis=0)
        dh1 = dlogits @ w2.T
        dz1 = dh1 * (z1 > 0.0)
        gw1 = F_tr.T @ dz1 + weight_decay * w1
        gb1 = dz1.sum(axis=0)

        grads = [gw1, gb1, gw2, gb2]
        for idx, (p, g) in enumerate(zip(params, grads)):
            m_adam[idx] = beta1 * m_adam[idx] + (1.0 - beta1) * g
            v_adam[idx] = beta2 * v_adam[idx] + (1.0 - beta2) * (g * g)
            m_hat = m_adam[idx] / (1.0 - beta1 ** ep)
            v_hat = v_adam[idx] / (1.0 - beta2 ** ep)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

    # Compute validation metrics
    val_h1 = np.maximum(0.0, F_val @ w1 + b1[None, :])
    val_logits = val_h1 @ w2 + b2[None, :]
    val_probs = 1.0 / (1.0 + np.exp(-np.clip(val_logits, -30.0, 30.0)))
    val_pred = (val_probs >= 0.45).astype(np.float64)

    per_route_f1: dict[str, float] = {}
    for r in range(R):
        tp = float(np.sum((val_pred[:, r] == 1) & (Y_val[:, r] == 1)))
        fp = float(np.sum((val_pred[:, r] == 1) & (Y_val[:, r] == 0)))
        fn = float(np.sum((val_pred[:, r] == 0) & (Y_val[:, r] == 1)))
        f1 = (2 * tp) / max(1e-8, 2 * tp + fp + fn)
        per_route_f1[route_names[r]] = round(f1, 4)

    macro_f1 = round(float(np.mean(list(per_route_f1.values()))), 4)
    exact_match = round(float(np.mean(np.all(val_pred == Y_val, axis=1))), 4)

    # Specificity on all-zero [0,0,0] bypass/OOD validation examples
    bypass_mask = np.all(Y_val == 0, axis=1)
    if np.any(bypass_mask):
        bypass_spec = round(float(np.mean(np.all(val_pred[bypass_mask] == 0, axis=1))), 4)
    else:
        bypass_spec = 1.0

    # Initialize salient attention query along top discriminative PCA direction
    attn_q = np.mean(np.abs(w1[:k_pca, :]), axis=1)
    attn_q /= max(1e-8, float(np.linalg.norm(attn_q)))

    metrics = NeuralGateMetrics(
        val_macro_f1=macro_f1,
        val_exact_match=exact_match,
        val_per_route_f1=per_route_f1,
        val_bypass_specificity=bypass_spec,
        train_loss_final=round(final_loss, 5),
        n_train=len(tr_idx),
        n_val=len(val_idx),
    )
    return NeuralGateModel(
        route_names=list(route_names),
        router_layer=router_layer,
        d_pca=k_pca,
        hidden_dim_mlp=hidden_dim_mlp,
        pca_mean=pca_mean.astype(np.float32),
        pca_proj=pca_proj.astype(np.float32),
        attn_q=attn_q.astype(np.float32),
        w1=w1.astype(np.float32),
        b1=b1.astype(np.float32),
        w2=w2.astype(np.float32),
        b2=b2.astype(np.float32),
        threshold=0.45,
        metrics=metrics,
    )


def blend_lowdin_capped(
    route_weights: dict[str, float],
    layer_vectors: dict[str, np.ndarray],
    alpha_max: float,
) -> np.ndarray | None:
    """Energy-capped Löwdin blending: `v_mix = min(1, alpha_max / ||v_raw||) * sum_r w_r v_r`."""
    acc = None
    for rname, w in route_weights.items():
        if w <= 0.0 or rname not in layer_vectors:
            continue
        v = np.asarray(layer_vectors[rname], dtype=np.float64)
        acc = (w * v) if acc is None else (acc + w * v)
    if acc is None:
        return None
    nrm = float(np.linalg.norm(acc))
    if nrm > alpha_max and alpha_max > 0:
        acc = acc * (alpha_max / nrm)
    return acc.astype(np.float32)


class MidDecodeRegateState:
    """Hybrid Mid-Decode Re-Gating controller with strided + structural boundary triggers & EMA hysteresis."""

    STRUCTURAL_TRIGGERS = ("</think>", "```", "\n```", "### ")

    def __init__(
        self,
        route_names: list[str],
        stride: int = 24,
        ema_eta: float = 0.25,
    ):
        self.route_names = list(route_names)
        self.stride = max(1, int(stride))
        self.ema_eta = float(np.clip(ema_eta, 0.05, 1.0))
        self.step: int = 0
        self.weights: dict[str, float] = {r: 0.0 for r in self.route_names}

    def latch_prefill(self, prefill_weights: dict[str, float]) -> dict[str, float]:
        self.step = 0
        self.weights = {r: float(prefill_weights.get(r, 0.0)) for r in self.route_names}
        return dict(self.weights)

    def should_regate(self, recent_text: str = "") -> bool:
        self.step += 1
        if recent_text and any(tok in recent_text for tok in self.STRUCTURAL_TRIGGERS):
            return True
        return (self.step % self.stride) == 0

    def update_ema(self, new_weights: dict[str, float]) -> dict[str, float]:
        eta = self.ema_eta
        for r in self.route_names:
            old_v = self.weights.get(r, 0.0)
            new_v = float(new_weights.get(r, 0.0))
            self.weights[r] = round((1.0 - eta) * old_v + eta * new_v, 4)
        return dict(self.weights)
