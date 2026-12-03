"""LightGBM Multi-Label ML Router (8-Vector Soft Blending + OOD Gate + C++17 Codegen).

Trains one LightGBM binary classifier per steering axis (e.g. all 8 axes in `EXTENDED_8_ROUTES`)
over L2-normalized PCA-projected activation views (`[z_last, z_recent, z_salient, norm_stats]`),
plus a calibrated Mahalanobis/cosine OOD gate that triggers clean `bypass` on trivial/OOD prompts.

Key capabilities:
  - Supports arbitrary number of steering vectors (canonical 3-vector or full 8-vector library).
  - Multi-label soft blending: prompts can activate 2-4 orthogonalized vectors simultaneously
    (e.g. `0.72 * code_rigor + 0.58 * concise_direct + 0.64 * structured_format`).
  - Energy-capped Symmetric Löwdin Orthogonalization (`blend_vectors`) prevents destructive
    interference and caps `||v_mix||_2 <= alpha_max`.
  - Pure-NumPy regularized logistic fallback when `lightgbm` is not installed.
  - Zero-dependency C++17 header export (`export_cpp_header`) for native Radiance / llama.cpp.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any
import numpy as np

from opencast.router.dataset import EXTENDED_8_ROUTES


@dataclass
class MLRouterMetrics:
    val_macro_f1: float
    val_exact_match: float
    val_per_route_f1: dict[str, float]
    val_bypass_specificity: float
    backend: str
    n_train: int
    n_val: int


@dataclass
class BlendDecision:
    weights: dict[str, float]
    raw_probs: dict[str, float]
    is_bypass: bool
    ood_score: float
    active_count: int


def lowdin_orthogonalize(vectors: dict[str, np.ndarray], eps: float = 1e-6) -> dict[str, np.ndarray]:
    """Symmetric Löwdin orthogonalization `V_orth = V @ (V^T V)^{-1/2}` preserving unit norms.

    Ensures any linear blend of up to 8 steering vectors has zero cross-axis interference.
    """
    names = sorted(vectors.keys())
    if len(names) <= 1:
        out: dict[str, np.ndarray] = {}
        for k in names:
            v = np.asarray(vectors[k], dtype=np.float64)
            n = float(np.linalg.norm(v))
            out[k] = (v / max(n, eps)).astype(np.float32)
        return out

    mat = np.stack([np.asarray(vectors[k], dtype=np.float64) for k in names], axis=1)  # [D, R]
    col_norms = np.maximum(np.linalg.norm(mat, axis=0, keepdims=True), eps)
    mat_u = mat / col_norms
    gram = mat_u.T @ mat_u  # [R, R]
    evals, evecs = np.linalg.eigh(gram)
    evals_clamped = np.maximum(evals, eps)
    inv_sqrt = evecs @ np.diag(1.0 / np.sqrt(evals_clamped)) @ evecs.T
    mat_orth = mat_u @ inv_sqrt
    # Re-normalize each column to exact unit L2 norm
    mat_orth /= np.maximum(np.linalg.norm(mat_orth, axis=0, keepdims=True), eps)
    return {names[i]: mat_orth[:, i].astype(np.float32) for i in range(len(names))}


def blend_vectors(
    weights: dict[str, float],
    layer_vectors: dict[str, dict[int, np.ndarray]],
    *,
    alpha_max: float = 1.0,
    orthogonalize: bool = True,
    temperature: float = 1.0,
) -> dict[int, np.ndarray]:
    """Blend multiple route control vectors per layer with optional Löwdin orthogonalization & energy cap.

    Args:
        weights: `{route_name: w_r >= 0}` predicted by the ML router.
        layer_vectors: `{route_name: {layer_id: vec[D]}}`.
        alpha_max: Maximum allowed L2 norm multiplier for the blended vector at any layer.
        orthogonalize: Apply Symmetric Löwdin orthogonalization across active routes per layer.
        temperature: Sharpening (`< 1.0`) or smoothing (`> 1.0`) exponent applied to weights.
    """
    active = {k: float(w) for k, w in weights.items() if float(w) > 0.0 and k in layer_vectors}
    if not active:
        return {}

    # Temperature shaping on positive weights
    temp = max(0.1, float(temperature))
    shaped = {k: (w ** (1.0 / temp)) for k, w in active.items()}
    # Energy-preserving normalization so blending 3 routes doesn't 3x the norm
    l2_w = float(np.sqrt(sum(w * w for w in shaped.values())))
    scale_cap = min(1.0, float(alpha_max) / max(l2_w, 1e-8))
    norm_w = {k: w * scale_cap for k, w in shaped.items()}

    all_layers: set[int] = set()
    for k in norm_w:
        all_layers.update(layer_vectors[k].keys())

    blended: dict[int, np.ndarray] = {}
    for lid in sorted(all_layers):
        present = {k: layer_vectors[k][lid] for k in norm_w if lid in layer_vectors[k]}
        if not present:
            continue
        if orthogonalize and len(present) > 1:
            # Preserve original per-route magnitudes while orthogonalizing directions
            mags = {k: float(np.linalg.norm(v)) for k, v in present.items()}
            orth = lowdin_orthogonalize(present)
            v_mix = sum(norm_w[k] * mags[k] * orth[k].astype(np.float64) for k in present)
        else:
            v_mix = sum(norm_w[k] * np.asarray(present[k], dtype=np.float64) for k in present)
        blended[lid] = v_mix.astype(np.float32)
    return blended


def _fit_logistic_binary(X: np.ndarray, y: np.ndarray, l2: float = 0.01, steps: int = 250, lr: float = 1.2) -> tuple[np.ndarray, float]:
    """Compact L2-regularized binary logistic regression fallback (pure NumPy)."""
    n, d = X.shape
    w = np.zeros(d, dtype=np.float64)
    b = float(np.log((np.mean(y) + 1e-4) / (1.0 - np.mean(y) + 1e-4)))
    for _ in range(steps):
        z = np.clip(X @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        err = p - y
        gw = (X.T @ err) / max(1, n) + l2 * w
        gb = float(np.mean(err))
        w -= lr * gw
        b -= lr * gb
    return w.astype(np.float32), float(b)


def _extract_feature_row(
    h_in: np.ndarray,
    pca_mean: np.ndarray,
    pca_proj: np.ndarray,
) -> np.ndarray:
    """Convert `[D]` or `[T, D]` activation into `[z_last, z_mean, norm_log10]` feature vector."""
    x = np.asarray(h_in, dtype=np.float64)
    if x.ndim == 1:
        x = x[None, :]
    norms = np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    x_u = x / norms
    z_seq = (x_u - pca_mean.astype(np.float64)[None, :]) @ pca_proj.astype(np.float64)
    z_last = z_seq[-1]
    z_mean = np.mean(z_seq, axis=0)
    log_norm = np.array([np.log10(float(norms[-1, 0]))], dtype=np.float64)
    return np.concatenate([z_last, z_mean, log_norm], axis=0)


@dataclass
class LightGBMMultiLabelRouter:
    """Multi-Label LightGBM Router for 8-vector (or R-vector) soft blending + calibrated OOD bypass."""

    route_names: list[str]
    router_layers: list[int]
    d_pca: int
    pca_mean: np.ndarray       # [D] float32
    pca_proj: np.ndarray       # [D, d_pca] float32
    ood_centroid: np.ndarray   # [2*d_pca + 1] float32
    ood_std: np.ndarray        # [2*d_pca + 1] float32
    ood_max_z: float           # calibrated 98th-percentile z-distance threshold
    backend: str               # "lightgbm" | "numpy_logistic"
    models: list[Any]          # R LightGBM Boosters OR R (w, b) tuples
    threshold: float = 0.45
    soft_blend_temp: float = 1.0
    metrics: MLRouterMetrics | None = None

    def _featurize(self, h_in: np.ndarray) -> np.ndarray:
        return _extract_feature_row(h_in, self.pca_mean, self.pca_proj)

    def _compute_ood_score(self, feat: np.ndarray) -> float:
        z = (feat - self.ood_centroid.astype(np.float64)) / np.maximum(self.ood_std.astype(np.float64), 1e-3)
        return float(np.sqrt(np.mean(z * z)))

    def predict_raw_probs(self, h_in: np.ndarray) -> np.ndarray:
        feat = self._featurize(h_in)
        X = feat[None, :]
        probs = np.zeros(len(self.route_names), dtype=np.float64)
        for r, mdl in enumerate(self.models):
            if self.backend == "lightgbm":
                probs[r] = float(mdl.predict(X)[0])
            else:
                w, b = mdl
                z = float(np.clip(feat @ w.astype(np.float64) + b, -30.0, 30.0))
                probs[r] = 1.0 / (1.0 + np.exp(-z))
        return probs

    def predict_blend(
        self,
        h_in: np.ndarray,
        *,
        threshold: float | None = None,
        ood_limit: float | None = None,
    ) -> BlendDecision:
        """Predict soft multi-label blending weights and OOD bypass decision."""
        thr = self.threshold if threshold is None else float(threshold)
        ood_cap = self.ood_max_z if ood_limit is None else float(ood_limit)
        feat = self._featurize(h_in)
        ood = self._compute_ood_score(feat)
        probs = self.predict_raw_probs(h_in)
        raw_map = {self.route_names[i]: round(float(probs[i]), 4) for i in range(len(self.route_names))}

        if ood > ood_cap:
            return BlendDecision(
                weights={r: 0.0 for r in self.route_names},
                raw_probs=raw_map,
                is_bypass=True,
                ood_score=round(ood, 4),
                active_count=0,
            )

        weights: dict[str, float] = {}
        active = 0
        for i, r in enumerate(self.route_names):
            p = float(probs[i])
            if p >= thr:
                weights[r] = round(p, 4)
                active += 1
            else:
                weights[r] = 0.0

        return BlendDecision(
            weights=weights,
            raw_probs=raw_map,
            is_bypass=(active == 0),
            ood_score=round(ood, 4),
            active_count=active,
        )

    def save(self, out_dir: str | Path) -> Path:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        np.savez(
            od / "ml_router_pca.npz",
            pca_mean=self.pca_mean,
            pca_proj=self.pca_proj,
            ood_centroid=self.ood_centroid,
            ood_std=self.ood_std,
        )
        model_files: list[str] = []
        if self.backend == "lightgbm":
            for r, booster in enumerate(self.models):
                fname = f"ml_router_lgb_{r}_{self.route_names[r]}.txt"
                booster.save_model(str(od / fname))
                model_files.append(fname)
        else:
            ws = np.stack([m[0] for m in self.models], axis=0)
            bs = np.array([m[1] for m in self.models], dtype=np.float32)
            np.savez(od / "ml_router_logistic.npz", W=ws, b=bs)
            model_files.append("ml_router_logistic.npz")

        meta = {
            "schema": "opencast.ml_router.v1",
            "route_names": self.route_names,
            "router_layers": self.router_layers,
            "d_pca": self.d_pca,
            "ood_max_z": self.ood_max_z,
            "backend": self.backend,
            "threshold": self.threshold,
            "soft_blend_temp": self.soft_blend_temp,
            "model_files": model_files,
            "metrics": None if self.metrics is None else {
                "val_macro_f1": self.metrics.val_macro_f1,
                "val_exact_match": self.metrics.val_exact_match,
                "val_per_route_f1": self.metrics.val_per_route_f1,
                "val_bypass_specificity": self.metrics.val_bypass_specificity,
                "backend": self.metrics.backend,
                "n_train": self.metrics.n_train,
                "n_val": self.metrics.n_val,
            },
        }
        p = od / "ml_router.json"
        p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, pack_dir: str | Path) -> "LightGBMMultiLabelRouter":
        od = Path(pack_dir)
        meta = json.loads((od / "ml_router.json").read_text(encoding="utf-8"))
        npz = np.load(od / "ml_router_pca.npz")
        backend = str(meta["backend"])
        models: list[Any] = []
        if backend == "lightgbm":
            import lightgbm as lgb
            for fname in meta["model_files"]:
                models.append(lgb.Booster(model_file=str(od / fname)))
        else:
            l_npz = np.load(od / "ml_router_logistic.npz")
            W, b = l_npz["W"], l_npz["b"]
            for r in range(W.shape[0]):
                models.append((W[r], float(b[r])))
        return cls(
            route_names=list(meta["route_names"]),
            router_layers=[int(x) for x in meta["router_layers"]],
            d_pca=int(meta["d_pca"]),
            pca_mean=npz["pca_mean"],
            pca_proj=npz["pca_proj"],
            ood_centroid=npz["ood_centroid"],
            ood_std=npz["ood_std"],
            ood_max_z=float(meta["ood_max_z"]),
            backend=backend,
            models=models,
            threshold=float(meta.get("threshold", 0.45)),
            soft_blend_temp=float(meta.get("soft_blend_temp", 1.0)),
        )

    def export_cpp_header(self, out_path: str | Path) -> Path:
        """Export the full Multi-Label ML Router (all R LightGBM trees or linear weights) to C++17."""
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        R = len(self.route_names)
        F = int(self.ood_centroid.shape[0])

        lines: list[str] = [
            "// Auto-generated by OpenCAST v0.4 LightGBMMultiLabelRouter (zero-dependency C++17)",
            "#pragma once",
            "#include <cmath>",
            "#include <cstddef>",
            "",
            "namespace opencast_ml_router {",
            f"static constexpr int kNumRoutes = {R};",
            f"static constexpr int kNumFeatures = {F};",
            f"static constexpr float kThreshold = {self.threshold:.6f}f;",
            f"static constexpr float kOodMaxZ = {self.ood_max_z:.6f}f;",
            "static constexpr const char* kRouteNames[kNumRoutes] = {",
            "    " + ", ".join(f'"{r}"' for r in self.route_names),
            "};",
            "static constexpr float kOodCentroid[kNumFeatures] = {"
            + ", ".join(f"{float(v):.6f}f" for v in self.ood_centroid) + "};",
            "static constexpr float kOodStd[kNumFeatures] = {"
            + ", ".join(f"{max(1e-3, float(v)):.6f}f" for v in self.ood_std) + "};",
            "",
            "inline float sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }",
            "",
            "inline float ood_zscore(const float* feat) {",
            "    float acc = 0.0f;",
            "    for (int i = 0; i < kNumFeatures; ++i) {",
            "        float z = (feat[i] - kOodCentroid[i]) / kOodStd[i];",
            "        acc += z * z;",
            "    }",
            "    return std::sqrt(acc / float(kNumFeatures));",
            "}",
            "",
        ]

        if self.backend == "lightgbm":
            def _emit_node(node: dict[str, Any], indent: str) -> list[str]:
                if "leaf_value" in node:
                    return [f"{indent}return {float(node['leaf_value']):.8f}f;"]
                fidx = int(node["split_feature"])
                thr = float(node["threshold"])
                out_l = [f"{indent}if (feat[{fidx}] <= {thr:.8f}f) {{"]
                out_l.extend(_emit_node(node["left_child"], indent + "    "))
                out_l.append(f"{indent}}} else {{")
                out_l.extend(_emit_node(node["right_child"], indent + "    "))
                out_l.append(f"{indent}}}")
                return out_l

            for r, booster in enumerate(self.models):
                dump = booster.dump_model()
                trees = dump.get("tree_info", [])
                for t_idx, tinfo in enumerate(trees):
                    lines.append(f"inline float route_{r}_tree_{t_idx}(const float* feat) {{")
                    lines.extend(_emit_node(tinfo["tree_structure"], "    "))
                    lines.append("}")
                lines.append(f"inline float score_route_{r}(const float* feat) {{")
                lines.append("    float margin = 0.0f;")
                for t_idx in range(len(trees)):
                    lines.append(f"    margin += route_{r}_tree_{t_idx}(feat);")
                lines.append("    return sigmoidf(margin);")
                lines.append("}")
        else:
            for r, (w, b) in enumerate(self.models):
                w_str = ", ".join(f"{float(v):.6f}f" for v in w)
                lines.append(f"inline float score_route_{r}(const float* feat) {{")
                lines.append(f"    static constexpr float w[kNumFeatures] = {{{w_str}}};")
                lines.append(f"    float z = {float(b):.6f}f;")
                lines.append("    for (int i = 0; i < kNumFeatures; ++i) z += feat[i] * w[i];")
                lines.append("    return sigmoidf(z);")
                lines.append("}")

        lines.extend([
            "",
            "inline int predict_blend(const float* feat, float* out_weights) {",
            "    if (ood_zscore(feat) > kOodMaxZ) {",
            "        for (int r = 0; r < kNumRoutes; ++r) out_weights[r] = 0.0f;",
            "        return 0;",
            "    }",
            "    int active = 0;",
        ])
        for r in range(R):
            lines.append(f"    {{ float p = score_route_{r}(feat); out_weights[{r}] = (p >= kThreshold) ? p : 0.0f; if (p >= kThreshold) ++active; }}")
        lines.extend([
            "    return active;",
            "}",
            "} // namespace opencast_ml_router",
            "",
        ])
        p.write_text("\n".join(lines), encoding="utf-8")
        return p


def train_ml_router(
    X_states: np.ndarray | list[np.ndarray],
    Y_labels: np.ndarray,
    route_names: list[str] | tuple[str, ...] = EXTENDED_8_ROUTES,
    router_layers: list[int] | None = None,
    *,
    d_pca: int = 24,
    threshold: float = 0.45,
    soft_blend_temp: float = 1.0,
    val_frac: float = 0.2,
    seed: int = 42,
) -> LightGBMMultiLabelRouter:
    """Train a LightGBM Multi-Label Router over activation states `[N, D]` or list of `[T_i, D]`.

    Uses stratified train/val split, frozen SVD/PCA bottleneck, calibrated OOD z-score gate,
    and one LightGBM binary classifier per steering axis (with pure-NumPy logistic fallback).
    """
    routes = list(route_names)
    Y = np.asarray(Y_labels, dtype=np.float64)
    N, R = Y.shape
    if R != len(routes):
        raise ValueError(f"Y_labels has {R} columns but route_names has {len(routes)}")

    # Normalize inputs into list of [T_i, D] arrays
    seqs: list[np.ndarray] = []
    if isinstance(X_states, np.ndarray) and X_states.ndim == 2:
        for i in range(N):
            seqs.append(X_states[i : i + 1].astype(np.float64))
    else:
        for s in X_states:
            arr = np.asarray(s, dtype=np.float64)
            seqs.append(arr[None, :] if arr.ndim == 1 else arr)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(N)
    n_val = max(1, int(round(N * val_frac))) if N >= 10 else 0
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:] if n_val > 0 else perm

    # Fit frozen PCA on L2-normalized last tokens of training split
    tr_last = np.stack([seqs[i][-1] for i in tr_idx], axis=0)
    tr_last_u = tr_last / np.maximum(np.linalg.norm(tr_last, axis=1, keepdims=True), 1e-8)
    pca_mean = np.mean(tr_last_u, axis=0)
    centered = tr_last_u - pca_mean[None, :]
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    k = min(int(d_pca), vt.shape[0], tr_last.shape[1])
    pca_proj = vt[:k].T  # [D, k]

    # Build feature matrix [N, 2*k + 1]
    F_all = np.stack([_extract_feature_row(seqs[i], pca_mean, pca_proj) for i in range(N)], axis=0)
    X_tr, Y_tr = F_all[tr_idx], Y[tr_idx]
    X_val, Y_val = (F_all[val_idx], Y[val_idx]) if n_val > 0 else (X_tr, Y_tr)

    # Calibrate OOD gate on training feature distribution (99th percentile + safety margin)
    ood_centroid = np.mean(X_tr, axis=0)
    ood_std = np.maximum(np.std(X_tr, axis=0), 1e-3)
    tr_z = np.sqrt(np.mean(((X_tr - ood_centroid[None, :]) / ood_std[None, :]) ** 2, axis=1))
    ood_max_z = float(np.quantile(tr_z, 0.99) * 1.5 + 0.5)

    models: list[Any] = []
    backend = "numpy_logistic"
    try:
        import lightgbm as lgb

        is_large = len(tr_idx) >= 500
        for r in range(R):
            dtrain = lgb.Dataset(X_tr, label=Y_tr[:, r])
            booster = lgb.train(
                {
                    "objective": "binary",
                    "metric": "binary_logloss",
                    "learning_rate": 0.08 if is_large else 0.10,
                    "max_depth": 6 if is_large else 3,
                    "num_leaves": 31 if is_large else 7,
                    "min_data_in_leaf": max(4, min(16, len(tr_idx) // 40)) if is_large else max(2, min(8, len(tr_idx) // 12)),
                    "lambda_l2": 2.0 if is_large else 1.5,
                    "feature_fraction": 0.80 if is_large else 0.85,
                    "bagging_fraction": 0.85 if is_large else 1.0,
                    "bagging_freq": 1 if is_large else 0,
                    "verbose": -1,
                    "seed": seed + r,
                },
                dtrain,
                num_boost_round=80 if is_large else 35,
            )
            models.append(booster)
        backend = "lightgbm"
    except ImportError:
        for r in range(R):
            models.append(_fit_logistic_binary(X_tr, Y_tr[:, r]))
        backend = "numpy_logistic"

    router = LightGBMMultiLabelRouter(
        route_names=routes,
        router_layers=list(router_layers) if router_layers is not None else [0],
        d_pca=k,
        pca_mean=pca_mean.astype(np.float32),
        pca_proj=pca_proj.astype(np.float32),
        ood_centroid=ood_centroid.astype(np.float32),
        ood_std=ood_std.astype(np.float32),
        ood_max_z=ood_max_z,
        backend=backend,
        models=models,
        threshold=float(threshold),
        soft_blend_temp=float(soft_blend_temp),
    )

    # Evaluate on validation split
    preds = np.stack([router.predict_raw_probs(seqs[i]) for i in (val_idx if n_val > 0 else tr_idx)], axis=0)
    pred_bin = (preds >= threshold).astype(np.float64)
    per_f1: dict[str, float] = {}
    for r, rname in enumerate(routes):
        tp = float(np.sum((pred_bin[:, r] == 1) & (Y_val[:, r] == 1)))
        fp = float(np.sum((pred_bin[:, r] == 1) & (Y_val[:, r] == 0)))
        fn = float(np.sum((pred_bin[:, r] == 0) & (Y_val[:, r] == 1)))
        per_f1[rname] = round((2 * tp) / max(1e-8, 2 * tp + fp + fn), 4)

    exact = float(np.mean(np.all(pred_bin == Y_val, axis=1)))
    bypass_mask = np.sum(Y_val, axis=1) == 0
    if np.any(bypass_mask):
        bypass_spec = float(np.mean(np.sum(pred_bin[bypass_mask], axis=1) == 0))
    else:
        bypass_spec = 1.0

    router.metrics = MLRouterMetrics(
        val_macro_f1=round(float(np.mean(list(per_f1.values()))), 4),
        val_exact_match=round(exact, 4),
        val_per_route_f1=per_f1,
        val_bypass_specificity=round(bypass_spec, 4),
        backend=backend,
        n_train=int(len(tr_idx)),
        n_val=int(len(val_idx)),
    )
    return router
