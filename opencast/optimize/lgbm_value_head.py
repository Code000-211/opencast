"""Hybrid LightGBM / GBDT Value-Head (PCA(h_t) + Live Decode Telemetry) with C++17 Tree Codegen.

Combines compressed mid-stack residual-stream coordinates `PCA-k(h_t)` with 5 tabular
decode telemetry signals:
  1. `tokens_generated`  (normalized decode progress)
  2. `zlib_ratio`        (catches paraphrased repetition loops)
  3. `distinct_3`        (lexical diversity)
  4. `h_norm`            (residual L2 norm — catches norm blowup)
  5. `structural_signal` (e.g. `</think>` / `\\boxed` / code-fence progress)

Uses native `lightgbm` automatically when installed (`pip install opencast[gbdt]`),
and seamlessly falls back to a pure-NumPy binary-logloss GBDT emitting the exact same
LightGBM JSON tree schema so zero-dependency C++17 `if/else` codegen works everywhere.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any
import zlib
import numpy as np

from opencast.optimize.scorers import distinct_n
from opencast.optimize.value_head import ValueHeadMetrics, compute_auroc

TELEMETRY_NAMES = ("tokens_generated", "zlib_ratio", "distinct_3", "h_norm", "structural_signal")


def compute_text_telemetry(
    text: str,
    h_t: np.ndarray,
    tokens_generated: int | None = None,
) -> np.ndarray:
    """Extract the 5 tabular decode telemetry features from a partial `<think>` prefix + `h_t`."""
    raw = (text or "").encode("utf-8", errors="ignore")
    z_ratio = (len(zlib.compress(raw, level=6)) / len(raw)) if len(raw) >= 24 else 1.0
    d3 = distinct_n([text], n=3) if text else 1.0
    h_norm = float(np.linalg.norm(np.asarray(h_t, dtype=np.float64)))
    tok = float(tokens_generated) if tokens_generated is not None else float(max(1, len(raw) // 4))
    low = (text or "").lower()
    struct_sig = 1.0 if ("\\boxed" in low or "</think>" in low or "```" in low) else 0.0
    return np.array([tok, z_ratio, d3, h_norm, struct_sig], dtype=np.float64)


# ---- Pure-NumPy Binary Logloss GBDT (exact LightGBM JSON tree format fallback) ----
def _fit_reg_tree(
    X: np.ndarray,
    grad: np.ndarray,
    hess: np.ndarray,
    max_depth: int = 3,
    min_child_samples: int = 4,
    reg_lambda: float = 1.0,
) -> dict[str, Any]:
    """Fit a single Newton-step regression tree returning LightGBM `tree_structure` dict."""
    n_samples, n_feats = X.shape

    def _leaf(idxs: np.ndarray) -> dict[str, Any]:
        g_sum = float(np.sum(grad[idxs]))
        h_sum = float(np.sum(hess[idxs]))
        return {"leaf_value": -g_sum / (h_sum + reg_lambda)}

    def _build(idxs: np.ndarray, depth: int) -> dict[str, Any]:
        if depth >= max_depth or len(idxs) < 2 * min_child_samples:
            return _leaf(idxs)

        g_tot = float(np.sum(grad[idxs]))
        h_tot = float(np.sum(hess[idxs]))
        base_gain = (g_tot * g_tot) / (h_tot + reg_lambda)

        best_gain = 1e-6
        best_feat = -1
        best_thr = 0.0
        best_left = None
        best_right = None

        for f in range(n_feats):
            vals = X[idxs, f]
            uniq = np.unique(vals)
            if len(uniq) < 2:
                continue
            # Evaluate up to 16 quantile thresholds per feature
            thrs = uniq[:-1] if len(uniq) <= 16 else np.quantile(vals, np.linspace(0.1, 0.9, 15))
            for thr in thrs:
                l_mask = vals <= thr
                n_l = int(np.sum(l_mask))
                n_r = len(idxs) - n_l
                if n_l < min_child_samples or n_r < min_child_samples:
                    continue
                g_l = float(np.sum(grad[idxs[l_mask]]))
                h_l = float(np.sum(hess[idxs[l_mask]]))
                g_r = g_tot - g_l
                h_r = h_tot - h_l
                gain = (g_l * g_l) / (h_l + reg_lambda) + (g_r * g_r) / (h_r + reg_lambda) - base_gain
                if gain > best_gain:
                    best_gain = gain
                    best_feat = f
                    best_thr = float(thr)
                    best_left = idxs[l_mask]
                    best_right = idxs[~l_mask]

        if best_feat < 0 or best_left is None or best_right is None:
            return _leaf(idxs)
        return {
            "split_feature": int(best_feat),
            "threshold": float(best_thr),
            "decision_type": "<=",
            "left_child": _build(best_left, depth + 1),
            "right_child": _build(best_right, depth + 1),
        }

    return _build(np.arange(n_samples), 0)


def _eval_tree(node: dict[str, Any], row: np.ndarray) -> float:
    cur = node
    while "leaf_value" not in cur:
        f = int(cur["split_feature"])
        thr = float(cur["threshold"])
        cur = cur["left_child"] if float(row[f]) <= thr else cur["right_child"]
    return float(cur["leaf_value"])


def _train_numpy_gbdt(
    X: np.ndarray,
    y: np.ndarray,
    n_trees: int = 24,
    lr: float = 0.12,
    max_depth: int = 3,
    min_child_samples: int = 3,
    reg_lambda: float = 1.5,
) -> tuple[float, list[dict[str, Any]]]:
    p0 = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
    base_score = math.log(p0 / (1.0 - p0))
    raw = np.full(X.shape[0], base_score, dtype=np.float64)
    trees: list[dict[str, Any]] = []

    for _ in range(n_trees):
        probs = 1.0 / (1.0 + np.exp(-np.clip(raw, -30.0, 30.0)))
        grad = probs - y
        hess = np.maximum(probs * (1.0 - probs), 1e-6)
        t = _fit_reg_tree(X, grad, hess, max_depth=max_depth, min_child_samples=min_child_samples, reg_lambda=reg_lambda)
        # Scale leaf values by lr so tree inference is a pure sum of trees
        _scale_tree_leaves(t, lr)
        trees.append(t)
        for i in range(X.shape[0]):
            raw[i] += _eval_tree(t, X[i])
    return base_score, trees


def _scale_tree_leaves(node: dict[str, Any], factor: float) -> None:
    if "leaf_value" in node:
        node["leaf_value"] = float(node["leaf_value"]) * factor
    else:
        _scale_tree_leaves(node["left_child"], factor)
        _scale_tree_leaves(node["right_child"], factor)


@dataclass
class LightGBMValueHead:
    """Hybrid PCA(h_t) + Telemetry GBDT Value-Head with Zero-Dependency C++17 Codegen."""
    probe_layer: int
    d_pca: int
    backend: str  # "lightgbm" | "numpy_gbdt"
    pca_mean: np.ndarray     # [D] float32
    pca_proj: np.ndarray     # [D, d_pca] float32
    base_score: float
    trees: list[dict[str, Any]]
    feature_names: list[str]
    metrics: ValueHeadMetrics | None = None

    def build_feature_row(self, h_t: np.ndarray, telemetry: np.ndarray | None = None) -> np.ndarray:
        x = np.asarray(h_t, dtype=np.float64).ravel()
        x_u = x / max(1e-8, float(np.linalg.norm(x)))
        z = (x_u - self.pca_mean.astype(np.float64)) @ self.pca_proj.astype(np.float64)
        if telemetry is None:
            tel = np.array([0.0, 1.0, 1.0, float(np.linalg.norm(x)), 0.0], dtype=np.float64)
        else:
            tel = np.asarray(telemetry, dtype=np.float64).ravel()
        return np.concatenate([z, tel], axis=0)

    def predict(self, h_t: np.ndarray, telemetry: np.ndarray | None = None) -> float:
        row = self.build_feature_row(h_t, telemetry)
        logit = self.base_score + sum(_eval_tree(t, row) for t in self.trees)
        logit = max(-30.0, min(30.0, logit))
        return float(1.0 / (1.0 + math.exp(-logit)))

    def export_cpp_header(self, out_h: str | Path) -> Path:
        """Emit a zero-dependency C++17 header evaluating PCA + all GBDT trees as compiled if/else."""
        D = int(self.pca_mean.shape[0])
        K = int(self.d_pca)
        n_tel = len(TELEMETRY_NAMES)

        def _emit_node(node: dict[str, Any], indent: str = "    ") -> str:
            if "leaf_value" in node:
                return f"{indent}return {float(node['leaf_value']):.8f}f;\n"
            f = int(node["split_feature"])
            thr = float(node["threshold"])
            left_s = _emit_node(node["left_child"], indent + "  ")
            right_s = _emit_node(node["right_child"], indent + "  ")
            return f"{indent}if (f[{f}] <= {thr:.8f}f) {{\n{left_s}{indent}}} else {{\n{right_s}{indent}}}\n"

        tree_fns = []
        tree_calls = []
        for idx, t in enumerate(self.trees):
            tree_fns.append(f"inline float _tree_{idx}(const float* f) {{\n{_emit_node(t)}}}\n")
            tree_calls.append(f"logit += _tree_{idx}(feat);")

        p = Path(out_h)
        p.parent.mkdir(parents=True, exist_ok=True)
        code = (
            "// Auto-generated by OpenCAST LightGBMValueHead — Zero-Dependency C++17 GBDT Inference\n"
            "#pragma once\n"
            "#include <algorithm>\n#include <cmath>\n\n"
            "namespace opencast_gbdt {\n\n"
            f"constexpr int kHiddenDim = {D};\n"
            f"constexpr int kPcaDim = {K};\n"
            f"constexpr int kTelemetryDim = {n_tel};\n"
            f"constexpr float kBaseScore = {float(self.base_score):.8f}f;\n\n"
            + "\n".join(tree_fns)
            + "\ninline float predict_from_features(const float* feat) {\n"
            "    float logit = kBaseScore;\n"
            + "\n".join(f"    {c}" for c in tree_calls)
            + "\n    logit = std::max(-30.0f, std::min(30.0f, logit));\n"
            "    return 1.0f / (1.0f + std::exp(-logit));\n"
            "}\n\n"
            "inline float predict_value_gbdt(const float* h_t, const float* telemetry, const float* pca_mean, const float* pca_proj) {\n"
            "    double norm_sq = 0.0;\n"
            "    for (int i = 0; i < kHiddenDim; ++i) norm_sq += double(h_t[i]) * double(h_t[i]);\n"
            "    const double inv_norm = 1.0 / std::max(std::sqrt(norm_sq), 1e-8);\n"
            "    float feat[kPcaDim + kTelemetryDim] = {0.0f};\n"
            "    for (int i = 0; i < kHiddenDim; ++i) {\n"
            "        const float xc = float(double(h_t[i]) * inv_norm) - pca_mean[i];\n"
            "        const float* row = &pca_proj[i * kPcaDim];\n"
            "        for (int k = 0; k < kPcaDim; ++k) feat[k] += xc * row[k];\n"
            "    }\n"
            "    for (int j = 0; j < kTelemetryDim; ++j) feat[kPcaDim + j] = telemetry[j];\n"
            "    return predict_from_features(feat);\n"
            "}\n\n"
            "}  // namespace opencast_gbdt\n"
        )
        p.write_text(code, encoding="utf-8")
        return p

    def save(self, out_dir: str | Path) -> Path:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        np.savez(od / "lgbm_pca.npz", pca_mean=self.pca_mean, pca_proj=self.pca_proj)
        self.export_cpp_header(od / "value_gbdt.h")
        meta = {
            "schema": "opencast.lgbm_value_head.v1",
            "probe_layer": self.probe_layer,
            "d_pca": self.d_pca,
            "backend": self.backend,
            "base_score": self.base_score,
            "feature_names": self.feature_names,
            "trees": self.trees,
            "metrics": None if self.metrics is None else {
                "val_auroc": self.metrics.val_auroc,
                "val_accuracy": self.metrics.val_accuracy,
                "val_prune_precision": self.metrics.val_prune_precision,
                "val_prune_recall": self.metrics.val_prune_recall,
                "n_train": self.metrics.n_train,
                "n_val": self.metrics.n_val,
            },
        }
        p = od / "lgbm_value_head.json"
        p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, pack_dir: str | Path) -> "LightGBMValueHead":
        od = Path(pack_dir)
        meta = json.loads((od / "lgbm_value_head.json").read_text(encoding="utf-8"))
        npz = np.load(od / "lgbm_pca.npz")
        return cls(
            probe_layer=int(meta["probe_layer"]),
            d_pca=int(meta["d_pca"]),
            backend=str(meta["backend"]),
            pca_mean=npz["pca_mean"],
            pca_proj=npz["pca_proj"],
            base_score=float(meta["base_score"]),
            trees=list(meta["trees"]),
            feature_names=list(meta["feature_names"]),
        )


def train_lgbm_value_head(
    X_states: np.ndarray,
    telemetry_mat: np.ndarray,
    y_success: np.ndarray,
    probe_layer: int,
    *,
    d_pca: int = 16,
    n_trees: int = 24,
    max_depth: int = 3,
    lr: float = 0.12,
    val_frac: float = 0.25,
    prune_threshold: float = 0.35,
    seed: int = 42,
) -> LightGBMValueHead:
    """Train a Hybrid PCA(h_t) + Telemetry GBDT Value-Head (native LightGBM if available, else NumPy GBDT)."""
    rng = np.random.default_rng(seed)
    X_raw = np.asarray(X_states, dtype=np.float64)
    T_raw = np.asarray(telemetry_mat, dtype=np.float64)
    y = np.asarray(y_success, dtype=np.float64).ravel()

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

    F_tr = np.concatenate([Z_tr_raw @ pca_proj, T_raw[tr_idx]], axis=1)
    F_val = np.concatenate([(X_u[val_idx] - pca_mean[None, :]) @ pca_proj, T_raw[val_idx]], axis=1)
    y_tr, y_val = y[tr_idx], y[val_idx]
    feat_names = [f"pca_{i}" for i in range(k_pca)] + list(TELEMETRY_NAMES)

    backend = "numpy_gbdt"
    try:
        import lightgbm as lgb

        dtrain = lgb.Dataset(F_tr, label=y_tr, feature_name=feat_names)
        booster = lgb.train(
            {
                "objective": "binary",
                "learning_rate": lr,
                "max_depth": max_depth,
                "num_leaves": min(15, 2 ** max_depth),
                "min_data_in_leaf": 3,
                "lambda_l2": 1.5,
                "verbose": -1,
                "seed": seed,
            },
            dtrain,
            num_boost_round=n_trees,
        )
        dump = booster.dump_model()
        trees = [ti["tree_structure"] for ti in dump["tree_info"]]
        # LightGBM includes init_score in tree 0 leaves when not overridden
        base_score = 0.0
        backend = "lightgbm"
    except ImportError:
        base_score, trees = _train_numpy_gbdt(F_tr, y_tr, n_trees=n_trees, lr=lr, max_depth=max_depth)

    val_probs = np.array([
        1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, base_score + sum(_eval_tree(t, F_val[i]) for t in trees)))))
        for i in range(F_val.shape[0])
    ], dtype=np.float64)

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
    return LightGBMValueHead(
        probe_layer=probe_layer,
        d_pca=k_pca,
        backend=backend,
        pca_mean=pca_mean.astype(np.float32),
        pca_proj=pca_proj.astype(np.float32),
        base_score=base_score,
        trees=trees,
        feature_names=feat_names,
        metrics=metrics,
    )
