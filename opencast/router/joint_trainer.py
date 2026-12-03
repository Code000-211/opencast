"""Joint Neural Router + 8-Vector Bank Trainer (Autograd + Radiance Subspace-SPSA).

Jointly optimizes BOTH:
  1. The Neural Multi-View Sigmoid-MLP Router `g_theta(h) -> w in [0, 1]^R` (supports
     continuous multi-vector blending AND automatic OOD/control bypass when `w -> 0`), AND
  2. The R-vector steering bank `V_phi` (per-vector calibrated scales `alpha_r` +
     trainable subspace mixing/rotation matrix `C in R^{R x R}` + optional full-dim
     directions in PyTorch autograd), kept interference-free via Symmetric Lowdin
     orthogonalization in every forward pass.

Two backends in one unified API:
  - `train_joint_autograd(...)`: True PyTorch AdamW backpropagation through frozen LLM
    activations / differentiable proxy loss into both router MLP weights and all R vectors.
  - `JointSPSATrainer`: Zero-order Simultaneous Perturbation Stochastic Approximation
    (SPSA / MeZO) for quantized Radiance `.rad` / EXL3 engines without autograd — jointly
    updates `(W2, b2, log_alpha_r, C_subspace)` directly against real live 9-component
    steering utility!

Exports trained models to JSON+NPZ and zero-dependency C++17 (`joint_neural_router.h`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Callable
import numpy as np

from opencast.router.dataset import EXTENDED_8_ROUTES
from opencast.router.ml_router import lowdin_orthogonalize


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


@dataclass
class JointNeuralVectorBank:
    """Jointly trained Neural Multi-View Router + R-Vector Steering Bank."""

    route_names: list[str]
    router_layer: int
    d_pca: int
    hidden_dim_mlp: int
    pca_mean: np.ndarray            # [D] float32
    pca_proj: np.ndarray            # [D, d_pca] float32
    w1: np.ndarray                  # [2 * d_pca + 1, H] float32
    b1: np.ndarray                  # [H] float32
    w2: np.ndarray                  # [H, R] float32
    b2: np.ndarray                  # [R] float32
    alpha_per_route: np.ndarray     # [R] float32 (calibrated per-route alpha_rel)
    subspace_mix: np.ndarray        # [R, R] float32 (initialized to I_R; learns cross-axis refinements)
    threshold: float = 0.38
    alpha_max: float = 0.065
    ao_base_blend: float = 0.65     # Universal anti_overthink floor blended into all non-bypass routes
    ood_centroid: np.ndarray | None = None
    ood_std: np.ndarray | None = None
    ood_max_z: float = 6.0
    history: list[dict[str, Any]] = field(default_factory=list)

    def _featurize(self, h_in: np.ndarray) -> np.ndarray:
        x = np.asarray(h_in, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        norms = np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
        x_u = x / norms
        z_seq = (x_u - self.pca_mean.astype(np.float64)[None, :]) @ self.pca_proj.astype(np.float64)
        z_last = z_seq[-1]
        z_mean = np.mean(z_seq, axis=0)
        log_norm = np.array([np.log10(float(norms[-1, 0]))], dtype=np.float64)
        return np.concatenate([z_last, z_mean, log_norm], axis=0)

    def _ood_z(self, feat: np.ndarray) -> float:
        if self.ood_centroid is None or self.ood_std is None:
            return 0.0
        z = (feat - self.ood_centroid.astype(np.float64)) / np.maximum(self.ood_std.astype(np.float64), 1e-3)
        return float(np.sqrt(np.mean(z * z)))

    def forward_gate(self, h_in: np.ndarray) -> tuple[np.ndarray, float]:
        """Forward pass of the neural router -> `(probs[R], ood_z)`."""
        feat = self._featurize(h_in)
        ood = self._ood_z(feat)
        h1 = np.maximum(0.0, feat @ self.w1.astype(np.float64) + self.b1.astype(np.float64))
        logits = h1 @ self.w2.astype(np.float64) + self.b2.astype(np.float64)
        probs = _sigmoid(logits)
        return probs, ood

    def predict_mix(self, h_in: np.ndarray) -> dict[str, Any]:
        """Predict per-route blend weights & effective per-route `alpha_rel` (with OOD bypass)."""
        probs, ood = self.forward_gate(h_in)
        R = len(self.route_names)
        if ood > self.ood_max_z:
            return {
                "weights": {r: 0.0 for r in self.route_names},
                "eff_alphas": {r: 0.0 for r in self.route_names},
                "is_bypass": True,
                "active_count": 0,
                "ood_z": round(ood, 4),
            }
        # Apply learned subspace mixing C @ (probs * gate_mask)
        active_mask = (probs >= self.threshold).astype(np.float64)
        raw_w = probs * active_mask
        if float(np.sum(active_mask)) == 0.0:
            return {
                "weights": {r: 0.0 for r in self.route_names},
                "eff_alphas": {r: 0.0 for r in self.route_names},
                "is_bypass": True,
                "active_count": 0,
                "ood_z": round(ood, 4),
            }
        mixed_coeff = self.subspace_mix.astype(np.float64) @ raw_w
        # Universal anti_overthink floor on all non-bypass routes (breaks <think> loops on Code & IFEval too!)
        if "anti_overthink" in self.route_names:
            ao_i = self.route_names.index("anti_overthink")
            mixed_coeff[ao_i] = max(float(mixed_coeff[ao_i]), float(self.ao_base_blend))
        eff_a = mixed_coeff * np.clip(self.alpha_per_route.astype(np.float64), 0.002, self.alpha_max)
        # Energy cap so multi-vector blends never exceed alpha_max L2 norm
        l2_a = float(np.linalg.norm(eff_a))
        if l2_a > self.alpha_max:
            eff_a = eff_a * (self.alpha_max / l2_a)
        return {
            "weights": {self.route_names[i]: round(float(raw_w[i]), 4) for i in range(R)},
            "eff_alphas": {self.route_names[i]: round(float(eff_a[i]), 5) for i in range(R)},
            "is_bypass": False,
            "active_count": int(np.sum(active_mask)),
            "ood_z": round(ood, 4),
        }

    def compose_layer_vector(
        self,
        h_in: np.ndarray,
        base_vectors_by_layer: dict[str, dict[int, np.ndarray]],
        h_norm_by_layer: dict[int, float] | None = None,
    ) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
        """Compose the exact Lowdin-orthogonalized blended steering vector per layer for prompt `h_in`."""
        mix = self.predict_mix(h_in)
        if mix["is_bypass"]:
            return {}, mix
        eff = mix["eff_alphas"]
        active_routes = [r for r, a in eff.items() if abs(a) > 1e-6 and r in base_vectors_by_layer]
        if not active_routes:
            return {}, mix

        all_lids: set[int] = set()
        for r in active_routes:
            all_lids.update(base_vectors_by_layer[r].keys())

        out: dict[int, np.ndarray] = {}
        for lid in sorted(all_lids):
            present = {r: base_vectors_by_layer[r][lid] for r in active_routes if lid in base_vectors_by_layer[r]}
            if not present:
                continue
            orth = lowdin_orthogonalize(present) if len(present) > 1 else {
                r: (v / max(float(np.linalg.norm(v)), 1e-8)).astype(np.float32) for r, v in present.items()
            }
            scale_h = float(h_norm_by_layer[lid]) if (h_norm_by_layer and lid in h_norm_by_layer) else 1.0
            v_mix = sum(float(eff[r]) * scale_h * orth[r].astype(np.float64) for r in present)
            out[lid] = v_mix.astype(np.float32)
        return out, mix

    def get_trainable_flat(self, mode: str = "full") -> np.ndarray:
        """Flatten trainable parameters (`full`: 336p, or `scales_and_ao`: compact R+1 = 9p)."""
        log_a = np.log(np.clip(self.alpha_per_route.astype(np.float64), 0.002, self.alpha_max))
        if mode == "scales_and_ao":
            return np.concatenate([log_a, np.array([float(self.ao_base_blend)], dtype=np.float64)])
        return np.concatenate([
            self.w2.astype(np.float64).ravel(),
            self.b2.astype(np.float64).ravel(),
            log_a,
            self.subspace_mix.astype(np.float64).ravel(),
        ])

    def set_trainable_flat(self, theta: np.ndarray, mode: str = "full") -> None:
        """Unflatten and write trainable parameters back with safety clamping."""
        H, R = self.w2.shape
        if mode == "scales_and_ao":
            self.alpha_per_route = np.clip(np.exp(theta[:R]), 0.004, self.alpha_max).astype(np.float32)
            self.ao_base_blend = float(np.clip(theta[R], 0.0, 1.0))
            return
        n_w2 = H * R
        i = 0
        self.w2 = theta[i : i + n_w2].reshape(H, R).astype(np.float32)
        i += n_w2
        self.b2 = theta[i : i + R].astype(np.float32)
        i += R
        self.alpha_per_route = np.clip(np.exp(theta[i : i + R]), 0.004, self.alpha_max).astype(np.float32)
        i += R
        C = theta[i : i + R * R].reshape(R, R)
        C = np.clip(C, -0.5, 1.5)
        for r in range(R):
            C[r, r] = max(0.35, float(C[r, r]))
        self.subspace_mix = C.astype(np.float32)

    def save(self, out_dir: str | Path) -> Path:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        np.savez(
            od / "joint_bank.npz",
            pca_mean=self.pca_mean,
            pca_proj=self.pca_proj,
            w1=self.w1,
            b1=self.b1,
            w2=self.w2,
            b2=self.b2,
            alpha_per_route=self.alpha_per_route,
            subspace_mix=self.subspace_mix,
            ood_centroid=self.ood_centroid if self.ood_centroid is not None else np.zeros(1, dtype=np.float32),
            ood_std=self.ood_std if self.ood_std is not None else np.ones(1, dtype=np.float32),
        )
        meta = {
            "schema": "opencast.joint_neural_bank.v1",
            "route_names": self.route_names,
            "router_layer": self.router_layer,
            "d_pca": self.d_pca,
            "hidden_dim_mlp": self.hidden_dim_mlp,
            "threshold": self.threshold,
            "alpha_max": self.alpha_max,
            "ao_base_blend": self.ao_base_blend,
            "ood_max_z": self.ood_max_z,
            "alpha_per_route": {self.route_names[i]: round(float(self.alpha_per_route[i]), 5) for i in range(len(self.route_names))},
            "history": self.history,
        }
        p = od / "joint_bank.json"
        p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, pack_dir: str | Path) -> "JointNeuralVectorBank":
        od = Path(pack_dir)
        meta = json.loads((od / "joint_bank.json").read_text(encoding="utf-8"))
        npz = np.load(od / "joint_bank.npz")
        return cls(
            route_names=list(meta["route_names"]),
            router_layer=int(meta["router_layer"]),
            d_pca=int(meta["d_pca"]),
            hidden_dim_mlp=int(meta["hidden_dim_mlp"]),
            pca_mean=npz["pca_mean"],
            pca_proj=npz["pca_proj"],
            w1=npz["w1"],
            b1=npz["b1"],
            w2=npz["w2"],
            b2=npz["b2"],
            alpha_per_route=npz["alpha_per_route"],
            subspace_mix=npz["subspace_mix"],
            threshold=float(meta.get("threshold", 0.38)),
            alpha_max=float(meta.get("alpha_max", 0.065)),
            ao_base_blend=float(meta.get("ao_base_blend", 0.65)),
            ood_centroid=npz["ood_centroid"] if npz["ood_centroid"].size > 1 else None,
            ood_std=npz["ood_std"] if npz["ood_std"].size > 1 else None,
            ood_max_z=float(meta.get("ood_max_z", 6.0)),
            history=list(meta.get("history", [])),
        )

    def export_cpp_header(self, out_path: str | Path) -> Path:
        """Export the jointly trained Neural MLP Router + per-route scales + subspace mix to C++17."""
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        F, H = self.w1.shape
        R = len(self.route_names)

        def _arr(a: np.ndarray) -> str:
            return ", ".join(f"{float(v):.6f}f" for v in a.ravel())

        lines = [
            "// Auto-generated by OpenCAST v0.4.3 JointNeuralVectorBank (zero-dependency C++17)",
            "#pragma once",
            "#include <cmath>",
            "",
            "namespace opencast_joint_router {",
            f"static constexpr int kNumFeatures = {F};",
            f"static constexpr int kHidden = {H};",
            f"static constexpr int kNumRoutes = {R};",
            f"static constexpr float kThreshold = {self.threshold:.6f}f;",
            f"static constexpr float kAlphaMax = {self.alpha_max:.6f}f;",
            f"static constexpr float kAoBaseBlend = {self.ao_base_blend:.6f}f;",
            f"static constexpr int kAoIndex = {self.route_names.index('anti_overthink') if 'anti_overthink' in self.route_names else -1};",
            f"static constexpr float kOodMaxZ = {self.ood_max_z:.6f}f;",
            "static constexpr const char* kRouteNames[kNumRoutes] = {"
            + ", ".join(f'"{r}"' for r in self.route_names) + "};",
            f"static constexpr float kW1[{F * H}] = {{{_arr(self.w1)}}};",
            f"static constexpr float kB1[{H}] = {{{_arr(self.b1)}}};",
            f"static constexpr float kW2[{H * R}] = {{{_arr(self.w2)}}};",
            f"static constexpr float kB2[{R}] = {{{_arr(self.b2)}}};",
            f"static constexpr float kAlphaRoute[{R}] = {{{_arr(self.alpha_per_route)}}};",
            f"static constexpr float kSubspaceMix[{R * R}] = {{{_arr(self.subspace_mix)}}};",
            "",
            "inline float sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }",
            "",
            "// Returns active route count (0 == bypass) and writes effective per-route alpha_rel to out_eff_alpha[R].",
            "inline int predict_eff_alphas(const float* feat, float* out_eff_alpha) {",
            "    float h1[kHidden];",
            "    for (int j = 0; j < kHidden; ++j) {",
            "        float s = kB1[j];",
            "        for (int i = 0; i < kNumFeatures; ++i) s += feat[i] * kW1[i * kHidden + j];",
            "        h1[j] = s > 0.0f ? s : 0.0f;",
            "    }",
            "    float raw_w[kNumRoutes];",
            "    int active = 0;",
            "    for (int r = 0; r < kNumRoutes; ++r) {",
            "        float z = kB2[r];",
            "        for (int j = 0; j < kHidden; ++j) z += h1[j] * kW2[j * kNumRoutes + r];",
            "        float pr = sigmoidf(z);",
            "        if (pr >= kThreshold) { raw_w[r] = pr; ++active; } else { raw_w[r] = 0.0f; }",
            "    }",
            "    if (active == 0) {",
            "        for (int r = 0; r < kNumRoutes; ++r) out_eff_alpha[r] = 0.0f;",
            "        return 0;",
            "    }",
            "    float norm2 = 0.0f;",
            "    for (int r = 0; r < kNumRoutes; ++r) {",
            "        float m = 0.0f;",
            "        for (int c = 0; c < kNumRoutes; ++c) m += kSubspaceMix[r * kNumRoutes + c] * raw_w[c];",
            "        if (r == kAoIndex && m < kAoBaseBlend) m = kAoBaseBlend;",
            "        out_eff_alpha[r] = m * kAlphaRoute[r];",
            "        norm2 += out_eff_alpha[r] * out_eff_alpha[r];",
            "    }",
            "    float l2 = std::sqrt(norm2);",
            "    if (l2 > kAlphaMax && l2 > 1e-8f) {",
            "        float sc = kAlphaMax / l2;",
            "        for (int r = 0; r < kNumRoutes; ++r) out_eff_alpha[r] *= sc;",
            "    }",
            "    return active;",
            "}",
            "} // namespace opencast_joint_router",
            "",
        ]
        p.write_text("\n".join(lines), encoding="utf-8")
        return p


def init_joint_bank_supervised(
    X_states: np.ndarray,
    Y_labels: np.ndarray,
    route_names: list[str] | tuple[str, ...] = EXTENDED_8_ROUTES,
    router_layer: int = 0,
    *,
    d_pca: int = 24,
    hidden_dim_mlp: int = 32,
    init_alpha_rel: float = 0.022,
    epochs: int = 300,
    lr: float = 0.08,
    seed: int = 42,
) -> JointNeuralVectorBank:
    """Warm-start `JointNeuralVectorBank` via pure-NumPy Adam/SGD on multi-label router activations."""
    rng = np.random.default_rng(seed)
    routes = list(route_names)
    X = np.asarray(X_states, dtype=np.float64)
    Y = np.asarray(Y_labels, dtype=np.float64)
    N, D = X.shape
    R = len(routes)

    # Frozen SVD/PCA bottleneck on L2-normalized activations
    norms = np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    X_u = X / norms
    pca_mean = np.mean(X_u, axis=0)
    _, _, vt = np.linalg.svd(X_u - pca_mean[None, :], full_matrices=False)
    k = min(int(d_pca), vt.shape[0], D)
    pca_proj = vt[:k].T  # [D, k]

    Z = (X_u - pca_mean[None, :]) @ pca_proj
    F_mat = np.concatenate([Z, Z, np.log10(norms)], axis=1)  # [N, 2*k + 1]
    F = F_mat.shape[1]

    # Calibrate OOD gate
    ood_c = np.mean(F_mat, axis=0)
    ood_s = np.maximum(np.std(F_mat, axis=0), 1e-3)
    tr_z = np.sqrt(np.mean(((F_mat - ood_c[None, :]) / ood_s[None, :]) ** 2, axis=1))
    ood_max = float(np.quantile(tr_z, 0.99) * 1.5 + 0.5)

    # Train 2-layer Sigmoid-MLP with BCE + L2 regularization (pure NumPy Adam)
    H = int(hidden_dim_mlp)
    w1 = rng.normal(0.0, np.sqrt(2.0 / F), size=(F, H))
    b1 = np.zeros(H, dtype=np.float64)
    w2 = rng.normal(0.0, np.sqrt(1.0 / H), size=(H, R))
    b2 = np.full(R, -0.5, dtype=np.float64)

    # Adam state
    params = [w1, b1, w2, b2]
    m_st = [np.zeros_like(p) for p in params]
    v_st = [np.zeros_like(p) for p in params]
    l2 = 1e-3

    for ep in range(1, epochs + 1):
        z1 = F_mat @ w1 + b1[None, :]
        h1 = np.maximum(0.0, z1)
        logits = h1 @ w2 + b2[None, :]
        probs = _sigmoid(logits)
        dlogits = (probs - Y) / max(1, N)

        gw2 = h1.T @ dlogits + l2 * w2
        gb2 = np.sum(dlogits, axis=0)
        dh1 = dlogits @ w2.T
        dz1 = dh1 * (z1 > 0.0)
        gw1 = F_mat.T @ dz1 + l2 * w1
        gb1 = np.sum(dz1, axis=0)

        grads = [gw1, gb1, gw2, gb2]
        for idx, (p, g) in enumerate(zip(params, grads)):
            m_st[idx] = 0.9 * m_st[idx] + 0.1 * g
            v_st[idx] = 0.999 * v_st[idx] + 0.001 * (g * g)
            mh = m_st[idx] / (1.0 - 0.9 ** ep)
            vh = v_st[idx] / (1.0 - 0.999 ** ep)
            p -= lr * mh / (np.sqrt(vh) + 1e-8)

    return JointNeuralVectorBank(
        route_names=routes,
        router_layer=int(router_layer),
        d_pca=k,
        hidden_dim_mlp=H,
        pca_mean=pca_mean.astype(np.float32),
        pca_proj=pca_proj.astype(np.float32),
        w1=w1.astype(np.float32),
        b1=b1.astype(np.float32),
        w2=w2.astype(np.float32),
        b2=b2.astype(np.float32),
        alpha_per_route=np.full(R, float(init_alpha_rel), dtype=np.float32),
        subspace_mix=np.eye(R, dtype=np.float32),
        ood_centroid=ood_c.astype(np.float32),
        ood_std=ood_s.astype(np.float32),
        ood_max_z=ood_max,
    )


class JointSPSATrainer:
    """Joint zero-order SPSA / MeZO trainer for `JointNeuralVectorBank` on Radiance `.rad` models.

    Optimizes router weights `(W2, b2)`, per-route scales `alpha_1..alpha_R`, and subspace
    mixing `C` simultaneously against any black-box utility callback `eval_fn(bank) -> float`.
    """

    def __init__(
        self,
        bank: JointNeuralVectorBank,
        *,
        lr: float = 0.20,
        eps: float = 0.14,
        tune_mode: str = "scales_and_ao",
        seed: int = 42,
    ):
        self.bank = bank
        self.lr = float(lr)
        self.eps = float(eps)
        self.tune_mode = str(tune_mode)
        self.rng = np.random.default_rng(seed)

    def optimize(
        self,
        eval_fn: Callable[[JointNeuralVectorBank], float],
        *,
        n_steps: int = 8,
        patience: int | None = None,
        min_delta: float = 0.005,
    ) -> tuple[JointNeuralVectorBank, float]:
        """Run up to `n_steps` two-point SPSA updates with optional plateau early-stopping."""
        theta = self.bank.get_trainable_flat(mode=self.tune_mode)
        best_theta = theta.copy()
        best_score = float(eval_fn(self.bank))
        self.bank.history.append({"step": 0, "score": round(best_score, 4), "event": "init", "mode": self.tune_mode})
        no_improve = 0

        for step in range(1, int(n_steps) + 1):
            delta = self.rng.choice([-1.0, 1.0], size=theta.shape)
            eps_k = self.eps / (step ** 0.25)
            lr_k = self.lr / (step ** 0.35)

            self.bank.set_trainable_flat(theta + eps_k * delta, mode=self.tune_mode)
            f_plus = float(eval_fn(self.bank))

            self.bank.set_trainable_flat(theta - eps_k * delta, mode=self.tune_mode)
            f_minus = float(eval_fn(self.bank))

            ghat = ((f_plus - f_minus) / (2.0 * eps_k)) * delta
            gnorm = float(np.linalg.norm(ghat))
            if gnorm > 2.0:
                ghat = ghat * (2.0 / gnorm)
            theta_cand = theta + lr_k * ghat

            self.bank.set_trainable_flat(theta_cand, mode=self.tune_mode)
            f_cand = float(eval_fn(self.bank))

            candidates = [(f_cand, theta_cand), (f_plus, theta + eps_k * delta), (f_minus, theta - eps_k * delta)]
            step_best_f, step_best_th = max(candidates, key=lambda kv: kv[0])
            improved = step_best_f > (best_score + float(min_delta))
            if step_best_f > best_score:
                best_score = step_best_f
                best_theta = step_best_th.copy()
                theta = step_best_th.copy()
            else:
                theta = best_theta.copy()

            no_improve = 0 if improved else (no_improve + 1)

            self.bank.set_trainable_flat(best_theta, mode=self.tune_mode)
            self.bank.history.append({
                "step": step,
                "f_plus": round(f_plus, 4),
                "f_minus": round(f_minus, 4),
                "f_cand": round(f_cand, 4),
                "best_score": round(best_score, 4),
                "no_improve": no_improve,
            })
            if patience is not None and no_improve >= int(patience):
                self.bank.history.append({"step": step, "event": "early_stop_saturated", "best_score": round(best_score, 4)})
                break

        self.bank.set_trainable_flat(best_theta, mode=self.tune_mode)
        return self.bank, best_score


def train_joint_autograd(
    X_states: np.ndarray,
    Y_targets: np.ndarray,
    base_vectors: np.ndarray,
    route_names: list[str] | tuple[str, ...] = EXTENDED_8_ROUTES,
    router_layer: int = 0,
    *,
    epochs: int = 120,
    lr: float = 1e-2,
    lambda_orth: float = 0.1,
    lambda_sparse: float = 0.01,
    seed: int = 42,
) -> tuple[JointNeuralVectorBank, np.ndarray]:
    """End-to-end PyTorch AdamW Joint Backprop Trainer for Neural Router + R Steering Vectors.

    Falls back cleanly to `init_joint_bank_supervised` + Lowdin orthogonalization when PyTorch
    is unavailable. Returns `(trained_bank, trained_vectors[R, D])`.
    """
    bank = init_joint_bank_supervised(
        X_states, Y_targets, route_names=route_names, router_layer=router_layer, seed=seed,
    )
    V_init = np.asarray(base_vectors, dtype=np.float32)  # [R, D]
    try:
        import torch
        import torch.nn.functional as F_nn

        torch.manual_seed(seed)
        X = np.asarray(X_states, dtype=np.float64)
        norms = np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
        X_u = X / norms
        Z = (X_u - bank.pca_mean[None, :]) @ bank.pca_proj
        F_t = torch.tensor(np.concatenate([Z, Z, np.log10(norms)], axis=1), dtype=torch.float32)
        Y_t = torch.tensor(Y_targets, dtype=torch.float32)

        w1 = torch.nn.Parameter(torch.tensor(bank.w1, dtype=torch.float32))
        b1 = torch.nn.Parameter(torch.tensor(bank.b1, dtype=torch.float32))
        w2 = torch.nn.Parameter(torch.tensor(bank.w2, dtype=torch.float32))
        b2 = torch.nn.Parameter(torch.tensor(bank.b2, dtype=torch.float32))
        V_p = torch.nn.Parameter(torch.tensor(V_init, dtype=torch.float32))
        log_a = torch.nn.Parameter(torch.log(torch.tensor(bank.alpha_per_route, dtype=torch.float32)))

        # Target composite steering direction per sample: Y_t @ V_init_unit
        V_ref = F_nn.normalize(torch.tensor(V_init, dtype=torch.float32), dim=-1)
        target_dir = Y_t @ V_ref  # [N, D]

        opt = torch.optim.AdamW([w1, b1, w2, b2, V_p, log_a], lr=lr, weight_decay=1e-3)
        R = len(bank.route_names)
        eye_R = torch.eye(R, dtype=torch.float32)

        for _ in range(int(epochs)):
            opt.zero_grad()
            h1 = F_nn.relu(F_t @ w1 + b1)
            logits = h1 @ w2 + b2
            probs = torch.sigmoid(logits)
            V_u = F_nn.normalize(V_p, dim=-1)
            pred_dir = probs @ V_u
            loss_bce = F_nn.binary_cross_entropy_with_logits(logits, Y_t)
            loss_dir = F_nn.mse_loss(pred_dir, target_dir)
            gram = V_u @ V_u.T
            loss_orth = torch.mean((gram - eye_R) ** 2)
            loss_sparse = torch.mean(probs)
            loss = loss_bce + 0.5 * loss_dir + lambda_orth * loss_orth + lambda_sparse * loss_sparse
            loss.backward()
            opt.step()

        bank.w1 = w1.detach().cpu().numpy().astype(np.float32)
        bank.b1 = b1.detach().cpu().numpy().astype(np.float32)
        bank.w2 = w2.detach().cpu().numpy().astype(np.float32)
        bank.b2 = b2.detach().cpu().numpy().astype(np.float32)
        bank.alpha_per_route = np.clip(np.exp(log_a.detach().cpu().numpy()), 0.004, bank.alpha_max).astype(np.float32)
        V_out = F_nn.normalize(V_p.detach(), dim=-1).cpu().numpy().astype(np.float32)
        return bank, V_out
    except ImportError:
        orth = lowdin_orthogonalize({bank.route_names[i]: V_init[i] for i in range(len(bank.route_names))})
        V_out = np.stack([orth[r] for r in bank.route_names], axis=0)
        return bank, V_out
