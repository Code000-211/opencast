"""LightGBM Cross-Model Full-Stack Surrogate Auto-Optimizer (v2 SMAC / UCB Ensemble) for OpenCAST.

Learns a multi-model surrogate `f(ModelPrefillProfile, FullStackConfig) -> pareto_score`
using a bagged ensemble of LightGBM regressors (`lightgbm>=4.3`, with automatic pure-NumPy
RBF fallback when LightGBM is absent):
  - Covers the FULL OpenCAST v0.4 optimization stack (16 tunable parameters across layer-band
    geometry, extraction hygiene, steering geometry/gating, 8-vector ML router & OOD gate,
    and post-warmstart MeZO/SPSA refinement).
  - Pre-seeded with real empirical sweep observations from Gemma 4 31B EXL3 & HY4-Flash.
  - Supports both classic `suggest()` (fast core grid) and `suggest_fullstack()` (stratified
    sampling + local anchor mutation across all 16 parameters in < 15 ms).
  - Updates persistent `lgbm_optimizer_db.jsonl` after every real evaluation and refits in < 50 ms.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any
import numpy as np

from opencast.optimize.meta_calibrator import ModelPrefillProfile

WEIGHTING_TO_ID = {"uniform": 0.0, "snr2": 1.0, "snr2_norm": 2.0}
METHOD_TO_ID = {"u_ca": 0.0, "shrinkage_lda": 1.0}
NORM_STYLE_TO_ID = {"pre_norm": 0.0, "post_norm_w": 1.0, "post_norm_1pw": 2.0}
TOKEN_POOL_TO_ID = {"last": 0.0, "mean_last4": 1.0, "think_start": 2.0}
STEERING_MODE_TO_ID = {"additive": 0.0, "geodesic": 1.0, "directional_ablation": 2.0}
ROUTER_MODE_TO_ID = {"linear_probe": 0.0, "multilayer_fusion": 1.0, "neural_multiview": 2.0, "ml_lgbm": 3.0}

FEATURE_NAMES = [
    # Model prefill profile (10: 6 structural + 4 physical)
    "log2_layers",
    "log2_hidden",
    "log10_h_norm",
    "norm_style_id",
    "peak_snr",
    "cliff_frac",
    "snr_width_frac",
    "log10_h_norm_growth",
    "effective_rank_ratio",
    "stock_trunc_rate",
    # Core steering band & scale (5)
    "alpha_rel",
    "window_frac",
    "band_center_offset",
    "cliff_guard_margin",
    "weighting_id",
    # Extraction & vector hygiene (4)
    "method_id",
    "lda_shrinkage",
    "per_layer_norm_scale",
    "orthogonalize_control",
    "token_pool_id",
    # Steering geometry & gating — Phase B (2)
    "steering_mode_id",
    "gate_tau",
    # Multi-route 8-vector ML router & OOD gate (4)
    "router_mode_id",
    "router_layer_frac",
    "ood_threshold",
    "soft_blend_temp",
    # Post-warmstart refinement & KL proxy (2)
    "mezo_steps",
    "prefill_kl",
    # Decode-loop reasoning features + Phase-Split v0.6 params (7 -> LightGBM v3)
    "think_token_ratio",
    "decode_cosine_drift",
    "loop_entropy",
    "alpha_think",
    "alpha_answer",
    "think_ramp_start_k",
    "cnp_clamp",
]


@dataclass(frozen=True)
class SweepTrialRecord:
    profile: ModelPrefillProfile
    alpha_rel: float
    window_frac: float
    weighting: str
    prefill_kl: float
    pareto_score: float
    passed_control_gate: bool = True
    method: str = "u_ca"
    per_layer_norm_scale: bool = False
    # Full-stack v2 parameters (all backwards-compatible defaults)
    band_center_offset: float = 0.0
    cliff_guard_margin: float = 0.08
    lda_shrinkage: float = 0.15
    orthogonalize_control: bool = True
    token_pool: str = "last"
    steering_mode: str = "additive"
    gate_tau: float = 0.0
    router_mode: str = "ml_lgbm"
    router_layer_frac: float = 0.40
    ood_threshold: float = 0.45
    soft_blend_temp: float = 1.0
    mezo_steps: int = 0
    # Phase-Split v0.6 parameters (LightGBM v3)
    alpha_think: float = 0.045
    alpha_answer: float = 0.018
    think_ramp_start: int = 256
    cnp_clamp: float = 0.16


@dataclass(frozen=True)
class SurrogateSuggestion:
    alpha_rel: float
    window_width: int
    weighting: str
    method: str
    per_layer_norm_scale: bool
    predicted_mean: float
    predicted_std: float
    ucb_score: float
    # Full-stack v2 parameters
    band_center_offset: float = 0.0
    cliff_guard_margin: float = 0.08
    lda_shrinkage: float = 0.15
    orthogonalize_control: bool = True
    token_pool: str = "last"
    steering_mode: str = "additive"
    gate_tau: float = 0.0
    router_mode: str = "ml_lgbm"
    router_layer_frac: float = 0.40
    ood_threshold: float = 0.45
    soft_blend_temp: float = 1.0
    mezo_steps: int = 0
    # Phase-Split v0.6 parameters (LightGBM v3)
    alpha_think: float = 0.045
    alpha_answer: float = 0.018
    think_ramp_start: int = 256
    cnp_clamp: float = 0.16


# Real empirically measured sweep trials from Gemma 4 31B EXL3 & HY4-Flash
_GEMMA4_PROFILE = ModelPrefillProfile(
    model_id="keptn/gemma4-31b-exl3",
    num_layers=60,
    hidden_dim=5376,
    median_h_norm=300.1,
    norm_style="post_norm_w",
    peak_snr=0.884,
    cliff_frac=0.867,
)
_HY4_PROFILE = ModelPrefillProfile(
    model_id="hy4-flash-moe",
    num_layers=36,
    hidden_dim=4096,
    median_h_norm=45.0,
    norm_style="pre_norm",
    peak_snr=0.72,
    cliff_frac=0.88,
)

BUILTIN_SWEEP_TRIALS: list[SweepTrialRecord] = [
    # Gemma 4 31B EXL3 empirical sweep curve (paired_s3, s6, s10, s15 + v2 sweep)
    SweepTrialRecord(_GEMMA4_PROFILE, 0.010, 8 / 60, "uniform", 0.03, 0.35, True),    # paired_s3 (1/4 math)
    SweepTrialRecord(_GEMMA4_PROFILE, 0.020, 8 / 60, "uniform", 0.08, 0.62, True),    # paired_s6 (2/4 math)
    SweepTrialRecord(_GEMMA4_PROFILE, 0.0333, 8 / 60, "uniform", 0.16, 0.94, True),   # paired_s10 WINNER (4/6 math, 6/6 ctrl)
    SweepTrialRecord(_GEMMA4_PROFILE, 0.050, 8 / 60, "uniform", 0.42, 0.05, True),    # paired_s15 over-steered (0/4 math)
    SweepTrialRecord(_GEMMA4_PROFILE, 0.0466, 5 / 60, "uniform", 0.22, 0.68, True),   # core_s14 (3/6 math)
    SweepTrialRecord(_GEMMA4_PROFILE, 0.0566, 5 / 60, "uniform", 0.36, 0.45, True),   # core_s17 (2/6 math)
    SweepTrialRecord(_GEMMA4_PROFILE, 0.040, 8 / 60, "snr2", 0.28, 0.32, True),       # snr2_s12 (1/6 math)
    SweepTrialRecord(_GEMMA4_PROFILE, 0.0466, 8 / 60, "snr2", 0.39, 0.12, True),      # snr2_s14 (0/6 math)
    SweepTrialRecord(_GEMMA4_PROFILE, 0.0266, 14 / 60, "snr2_norm", 0.21, 0.52, True),# wide_snr_norm_s8 (2/6 math, 2/2 prose)
    # HY4-Flash MoE empirical sweep anchors
    SweepTrialRecord(_HY4_PROFILE, 0.015, 6 / 36, "uniform", 0.04, 0.48, True),
    SweepTrialRecord(_HY4_PROFILE, 0.033, 6 / 36, "uniform", 0.14, 0.91, True),
    SweepTrialRecord(_HY4_PROFILE, 0.055, 6 / 36, "uniform", 0.45, 0.10, False),
]


def _encode_trial(
    profile: ModelPrefillProfile,
    alpha_rel: float,
    window_frac: float,
    weighting: str,
    prefill_kl: float = 0.15,
    method: str = "u_ca",
    per_layer_norm_scale: bool = False,
    *,
    band_center_offset: float = 0.0,
    cliff_guard_margin: float = 0.08,
    lda_shrinkage: float = 0.15,
    orthogonalize_control: bool = True,
    token_pool: str = "last",
    steering_mode: str = "additive",
    gate_tau: float = 0.0,
    router_mode: str = "ml_lgbm",
    router_layer_frac: float = 0.40,
    ood_threshold: float = 0.45,
    soft_blend_temp: float = 1.0,
    mezo_steps: int = 0,
    alpha_think: float = 0.045,
    alpha_answer: float = 0.018,
    think_ramp_start: int = 256,
    cnp_clamp: float = 0.16,
) -> np.ndarray:
    return np.array([
        np.log2(max(8.0, float(profile.num_layers))),
        np.log2(max(512.0, float(profile.hidden_dim))),
        np.log10(max(1.0, float(profile.median_h_norm))),
        NORM_STYLE_TO_ID.get(profile.norm_style, 0.0),
        float(profile.peak_snr),
        float(profile.cliff_frac),
        float(getattr(profile, "snr_width_frac", 0.25)),
        np.log10(max(0.1, float(getattr(profile, "h_norm_growth_ratio", 2.0)))),
        float(getattr(profile, "effective_rank_ratio", 0.35)),
        float(getattr(profile, "stock_trunc_rate", 0.20)),
        float(alpha_rel),
        float(window_frac),
        float(band_center_offset),
        float(cliff_guard_margin),
        WEIGHTING_TO_ID.get(weighting, 0.0),
        METHOD_TO_ID.get(method, 0.0),
        float(lda_shrinkage),
        1.0 if per_layer_norm_scale else 0.0,
        1.0 if orthogonalize_control else 0.0,
        TOKEN_POOL_TO_ID.get(token_pool, 0.0),
        STEERING_MODE_TO_ID.get(steering_mode, 0.0),
        float(gate_tau),
        ROUTER_MODE_TO_ID.get(router_mode, 3.0),
        float(router_layer_frac),
        float(ood_threshold),
        float(soft_blend_temp),
        float(mezo_steps),
        float(prefill_kl),
        float(getattr(profile, "think_token_ratio", 0.65)),
        float(getattr(profile, "decode_cosine_drift", 0.18)),
        float(getattr(profile, "loop_entropy", 0.55)),
        float(alpha_think),
        float(alpha_answer),
        float(think_ramp_start) / 1000.0,
        float(cnp_clamp),
    ], dtype=np.float64)


class LightGBMAutoOptimizer:
    """Bagged LightGBM Full-Stack Surrogate Optimizer with UCB acquisition & online DB updates."""

    def __init__(
        self,
        trials: list[SweepTrialRecord] | None = None,
        n_ensemble: int = 5,
        kappa: float = 0.75,
        objective_mode: str = "within_model_rank",
    ):
        self.trials: list[SweepTrialRecord] = list(trials) if trials is not None else list(BUILTIN_SWEEP_TRIALS)
        self.n_ensemble = max(1, int(n_ensemble))
        self.kappa = float(kappa)
        self.objective_mode = str(objective_mode)  # "within_model_rank" | "lambdarank" | "regression"
        self.backend: str = "unfitted"
        self._models: list[Any] = []

    def add_trial(self, trial: SweepTrialRecord) -> None:
        self.trials.append(trial)

    def _compute_targets(self) -> tuple[np.ndarray, list[int]]:
        """Compute scale-invariant within-model ranking targets (or raw regression targets)."""
        raw_y = np.array([
            t.pareto_score if t.passed_control_gate else min(t.pareto_score, -0.15)
            for t in self.trials
        ], dtype=np.float64)
        if self.objective_mode == "regression":
            return raw_y, []

        # Group indices by model_id for scale-invariant within-model normalization
        by_model: dict[str, list[int]] = {}
        for i, t in enumerate(self.trials):
            by_model.setdefault(t.profile.model_id, []).append(i)

        norm_y = np.zeros_like(raw_y)
        groups: list[int] = []
        for mid, idxs in by_model.items():
            vals = raw_y[idxs]
            groups.append(len(idxs))
            if len(idxs) == 1:
                norm_y[idxs[0]] = 0.5 if vals[0] >= 0.0 else 0.0
                continue
            # Blend percentile rank [0,1] + within-model min-max [0,1] for smooth tie-preserving order
            order = np.argsort(vals)
            ranks = np.empty_like(vals)
            ranks[order] = np.linspace(0.0, 1.0, len(vals))
            span = float(np.max(vals) - np.min(vals))
            mm = (vals - float(np.min(vals))) / span if span > 1e-6 else np.full_like(vals, 0.5)
            norm_y[idxs] = 0.5 * ranks + 0.5 * mm
        return norm_y, groups

    def fit(self, seed: int = 42) -> str:
        """Fit the bagged LightGBM regressor/ranker ensemble on all recorded trials."""
        X = np.stack([
            _encode_trial(
                t.profile, t.alpha_rel, t.window_frac, t.weighting, t.prefill_kl,
                method=t.method, per_layer_norm_scale=t.per_layer_norm_scale,
                band_center_offset=t.band_center_offset,
                cliff_guard_margin=t.cliff_guard_margin,
                lda_shrinkage=t.lda_shrinkage,
                orthogonalize_control=t.orthogonalize_control,
                token_pool=t.token_pool,
                steering_mode=t.steering_mode,
                gate_tau=t.gate_tau,
                router_mode=t.router_mode,
                router_layer_frac=t.router_layer_frac,
                ood_threshold=t.ood_threshold,
                soft_blend_temp=t.soft_blend_temp,
                mezo_steps=t.mezo_steps,
                alpha_think=t.alpha_think,
                alpha_answer=t.alpha_answer,
                think_ramp_start=t.think_ramp_start,
                cnp_clamp=t.cnp_clamp,
            )
            for t in self.trials
        ], axis=0)
        y, _ = self._compute_targets()
        N = X.shape[0]
        rng = np.random.default_rng(seed)
        self._models = []

        try:
            import lightgbm as lgb

            if self.objective_mode == "lambdarank" and N >= 8:
                # Reorder X, y contiguously by model_id for LightGBM lambdarank groups
                by_model: dict[str, list[int]] = {}
                for i, t in enumerate(self.trials):
                    by_model.setdefault(t.profile.model_id, []).append(i)
                mids = list(by_model.keys())
                for m in range(self.n_ensemble):
                    # Bootstrap models (groups) for calibrated cross-model epistemic uncertainty
                    sampled_mids = [mids[int(k)] for k in rng.integers(0, len(mids), size=len(mids))]
                    g_idx, g_sizes = [], []
                    for mid in sampled_mids:
                        g_idx.extend(by_model[mid])
                        g_sizes.append(len(by_model[mid]))
                    y_int = np.clip(np.round(y[g_idx] * 4.0), 0, 4).astype(np.int32)
                    dtrain = lgb.Dataset(X[g_idx], label=y_int, group=g_sizes, feature_name=FEATURE_NAMES)
                    booster = lgb.train(
                        {
                            "objective": "lambdarank",
                            "metric": "ndcg",
                            "learning_rate": 0.10,
                            "max_depth": 4,
                            "num_leaves": 11,
                            "min_data_in_leaf": 2,
                            "lambda_l2": 1.5,
                            "verbose": -1,
                            "seed": seed + m,
                        },
                        dtrain,
                        num_boost_round=30,
                    )
                    self._models.append(booster)
                self.backend = "lightgbm_lambdarank"
            else:
                for m in range(self.n_ensemble):
                    idx = rng.integers(0, N, size=N) if N >= 8 else np.arange(N)
                    dtrain = lgb.Dataset(X[idx], label=y[idx], feature_name=FEATURE_NAMES)
                    booster = lgb.train(
                        {
                            "objective": "regression",
                            "learning_rate": 0.12,
                            "max_depth": 4,
                            "num_leaves": 11,
                            "min_data_in_leaf": 2,
                            "lambda_l2": 1.0,
                            "subsample_for_bin": max(20, N),
                            "verbose": -1,
                            "seed": seed + m,
                        },
                        dtrain,
                        num_boost_round=30,
                    )
                    self._models.append(booster)
                self.backend = "lightgbm"
        except ImportError:
            for m in range(self.n_ensemble):
                idx = rng.integers(0, N, size=N) if N >= 8 else np.arange(N)
                self._models.append((X[idx].copy(), y[idx].copy()))
            self.backend = "numpy_rbf_fallback"

        return self.backend

    def _predict_ensemble(self, X_cand: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not self._models:
            self.fit()
        preds = []
        if self.backend.startswith("lightgbm"):
            for booster in self._models:
                preds.append(np.asarray(booster.predict(X_cand), dtype=np.float64))
        else:
            for X_m, y_m in self._models:
                std = np.maximum(np.std(X_m, axis=0, keepdims=True), 1e-3)
                Xn = X_m / std
                Cn = X_cand / std
                d2 = np.sum((Cn[:, None, :] - Xn[None, :, :]) ** 2, axis=-1)
                w = np.exp(-0.5 * d2 / 2.0)
                w /= np.maximum(np.sum(w, axis=1, keepdims=True), 1e-12)
                preds.append(w @ y_m)
        P = np.stack(preds, axis=0)
        return np.mean(P, axis=0), np.std(P, axis=0)

    def suggest(
        self,
        profile: ModelPrefillProfile,
        *,
        alpha_candidates: tuple[float, ...] = (0.020, 0.028, 0.033, 0.040, 0.048),
        window_fracs: tuple[float, ...] = (0.10, 0.133, 0.18),
        weightings: tuple[str, ...] = ("uniform", "snr2", "snr2_norm"),
        methods: tuple[str, ...] = ("u_ca", "shrinkage_lda"),
        norm_scales: tuple[bool, ...] = (False, True),
        exclude_keys: set[tuple] | None = None,
        top_k: int = 3,
    ) -> list[SurrogateSuggestion]:
        """Rank core steering configs via UCB (`mean + kappa * std`)."""
        excl = exclude_keys or set()
        grid: list[tuple[float, float, str, str, bool]] = []
        rows = []
        for a in alpha_candidates:
            for wf in window_fracs:
                win_w = max(4, min(14, int(round(profile.num_layers * wf))))
                for w in weightings:
                    for meth in methods:
                        for nsc in norm_scales:
                            key = (round(a, 4), win_w, w, meth, nsc)
                            if key in excl:
                                continue
                            est_kl = min(0.6, 140.0 * (a ** 2))
                            grid.append((a, wf, w, meth, nsc))
                            rows.append(_encode_trial(profile, a, wf, w, est_kl, method=meth, per_layer_norm_scale=nsc))
        if not rows:
            return []
        X_cand = np.stack(rows, axis=0)
        means, stds = self._predict_ensemble(X_cand)
        ucbs = means + self.kappa * stds

        order = np.argsort(ucbs)[::-1]
        suggestions: list[SurrogateSuggestion] = []
        for i in order[:top_k]:
            a, wf, w, meth, nsc = grid[int(i)]
            win_w = max(4, min(14, int(round(profile.num_layers * wf))))
            suggestions.append(SurrogateSuggestion(
                alpha_rel=a,
                window_width=win_w,
                weighting=w,
                method=meth,
                per_layer_norm_scale=nsc,
                predicted_mean=round(float(means[int(i)]), 4),
                predicted_std=round(float(stds[int(i)]), 4),
                ucb_score=round(float(ucbs[int(i)]), 4),
            ))
        return suggestions

    def suggest_fullstack(
        self,
        profile: ModelPrefillProfile,
        *,
        n_candidates: int = 1024,
        top_k: int = 5,
        include_phase_b: bool = True,
        seed: int = 42,
    ) -> list[SurrogateSuggestion]:
        """Sample & rank across ALL 16 OpenCAST v0.4 optimization parameters via UCB.

        Uses stratified anchor + random exploration to search the full combinatorial space
        (layer band + offset + cliff guard + extraction hygiene + geodesic/ablation + gating +
        8-vector ML router + OOD gate + MeZO refinement) in < 15 ms.
        """
        rng = np.random.default_rng(seed)
        alphas = (0.012, 0.018, 0.024, 0.030, 0.033, 0.038, 0.045)
        wfracs = (0.08, 0.11, 0.133, 0.17, 0.22)
        offsets = (-0.10, -0.05, 0.0, 0.05, 0.10)
        cliffs = (0.04, 0.08, 0.14)
        weightings = ("uniform", "snr2", "snr2_norm")
        methods = ("u_ca", "shrinkage_lda")
        shrinks = (0.05, 0.15, 0.35)
        pools = ("last", "mean_last4", "think_start")
        smodes = ("additive", "geodesic", "directional_ablation") if include_phase_b else ("additive",)
        taus = (0.0, 0.15, 0.30) if include_phase_b else (0.0,)
        rmodes = ("linear_probe", "multilayer_fusion", "neural_multiview", "ml_lgbm")
        rlayers = (0.30, 0.40, 0.50, 0.60)
        oods = (0.35, 0.45, 0.55)
        temps = (0.6, 1.0, 1.4)
        mezos = (0, 8, 16)

        cands: list[dict[str, Any]] = []
        seen: set[tuple] = set()

        # Seed with high-prior empirical anchors first
        for sm in smodes:
            for nsc in (True, False):
                for meth in methods:
                    c = {
                        "alpha_rel": 0.033,
                        "window_frac": 0.133,
                        "band_center_offset": 0.0,
                        "cliff_guard_margin": 0.08,
                        "weighting": "uniform",
                        "method": meth,
                        "lda_shrinkage": 0.15,
                        "per_layer_norm_scale": nsc,
                        "orthogonalize_control": True,
                        "token_pool": "last",
                        "steering_mode": sm,
                        "gate_tau": 0.15 if sm != "additive" else 0.0,
                        "router_mode": "ml_lgbm",
                        "router_layer_frac": 0.40,
                        "ood_threshold": 0.45,
                        "soft_blend_temp": 1.0,
                        "mezo_steps": 8,
                    }
                    key = tuple(c.values())
                    if key not in seen:
                        seen.add(key)
                        cands.append(c)

        # Stratified random sampling over the full 16-parameter space
        while len(cands) < max(top_k, int(n_candidates)):
            sm = str(smodes[int(rng.integers(0, len(smodes)))])
            c = {
                "alpha_rel": float(alphas[int(rng.integers(0, len(alphas)))]),
                "window_frac": float(wfracs[int(rng.integers(0, len(wfracs)))]),
                "band_center_offset": float(offsets[int(rng.integers(0, len(offsets)))]),
                "cliff_guard_margin": float(cliffs[int(rng.integers(0, len(cliffs)))]),
                "weighting": str(weightings[int(rng.integers(0, len(weightings)))]),
                "method": str(methods[int(rng.integers(0, len(methods)))]),
                "lda_shrinkage": float(shrinks[int(rng.integers(0, len(shrinks)))]),
                "per_layer_norm_scale": bool(rng.integers(0, 2)),
                "orthogonalize_control": bool(rng.integers(0, 2)),
                "token_pool": str(pools[int(rng.integers(0, len(pools)))]),
                "steering_mode": sm,
                "gate_tau": float(taus[int(rng.integers(0, len(taus)))]) if sm != "additive" else 0.0,
                "router_mode": str(rmodes[int(rng.integers(0, len(rmodes)))]),
                "router_layer_frac": float(rlayers[int(rng.integers(0, len(rlayers)))]),
                "ood_threshold": float(oods[int(rng.integers(0, len(oods)))]),
                "soft_blend_temp": float(temps[int(rng.integers(0, len(temps)))]),
                "mezo_steps": int(mezos[int(rng.integers(0, len(mezos)))]),
            }
            key = tuple(c.values())
            if key not in seen:
                seen.add(key)
                cands.append(c)

        rows = []
        for c in cands:
            est_kl = min(0.6, 140.0 * (c["alpha_rel"] ** 2))
            rows.append(_encode_trial(
                profile, c["alpha_rel"], c["window_frac"], c["weighting"], est_kl,
                method=c["method"], per_layer_norm_scale=c["per_layer_norm_scale"],
                band_center_offset=c["band_center_offset"],
                cliff_guard_margin=c["cliff_guard_margin"],
                lda_shrinkage=c["lda_shrinkage"],
                orthogonalize_control=c["orthogonalize_control"],
                token_pool=c["token_pool"],
                steering_mode=c["steering_mode"],
                gate_tau=c["gate_tau"],
                router_mode=c["router_mode"],
                router_layer_frac=c["router_layer_frac"],
                ood_threshold=c["ood_threshold"],
                soft_blend_temp=c["soft_blend_temp"],
                mezo_steps=c["mezo_steps"],
            ))
        X_cand = np.stack(rows, axis=0)
        means, stds = self._predict_ensemble(X_cand)
        ucbs = means + self.kappa * stds
        order = np.argsort(ucbs)[::-1]

        out: list[SurrogateSuggestion] = []
        for idx in order[:top_k]:
            c = cands[int(idx)]
            win_w = max(4, min(14, int(round(profile.num_layers * c["window_frac"]))))
            out.append(SurrogateSuggestion(
                alpha_rel=c["alpha_rel"],
                window_width=win_w,
                weighting=c["weighting"],
                method=c["method"],
                per_layer_norm_scale=c["per_layer_norm_scale"],
                predicted_mean=round(float(means[int(idx)]), 4),
                predicted_std=round(float(stds[int(idx)]), 4),
                ucb_score=round(float(ucbs[int(idx)]), 4),
                band_center_offset=c["band_center_offset"],
                cliff_guard_margin=c["cliff_guard_margin"],
                lda_shrinkage=c["lda_shrinkage"],
                orthogonalize_control=c["orthogonalize_control"],
                token_pool=c["token_pool"],
                steering_mode=c["steering_mode"],
                gate_tau=c["gate_tau"],
                router_mode=c["router_mode"],
                router_layer_frac=c["router_layer_frac"],
                ood_threshold=c["ood_threshold"],
                soft_blend_temp=c["soft_blend_temp"],
                mezo_steps=c["mezo_steps"],
            ))
        return out

    def save_db(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(asdict(t)) for t in self.trials]
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return p

    @classmethod
    def load_db(cls, path: str | Path) -> "LightGBMAutoOptimizer":
        p = Path(path)
        trials = []
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            trials.append(SweepTrialRecord(
                profile=ModelPrefillProfile(**d["profile"]),
                alpha_rel=float(d["alpha_rel"]),
                window_frac=float(d["window_frac"]),
                weighting=str(d["weighting"]),
                prefill_kl=float(d["prefill_kl"]),
                pareto_score=float(d["pareto_score"]),
                passed_control_gate=bool(d.get("passed_control_gate", True)),
                method=str(d.get("method", "u_ca")),
                per_layer_norm_scale=bool(d.get("per_layer_norm_scale", False)),
                band_center_offset=float(d.get("band_center_offset", 0.0)),
                cliff_guard_margin=float(d.get("cliff_guard_margin", 0.08)),
                lda_shrinkage=float(d.get("lda_shrinkage", 0.15)),
                orthogonalize_control=bool(d.get("orthogonalize_control", True)),
                token_pool=str(d.get("token_pool", "last")),
                steering_mode=str(d.get("steering_mode", "additive")),
                gate_tau=float(d.get("gate_tau", 0.0)),
                router_mode=str(d.get("router_mode", "ml_lgbm")),
                router_layer_frac=float(d.get("router_layer_frac", 0.40)),
                ood_threshold=float(d.get("ood_threshold", 0.45)),
                soft_blend_temp=float(d.get("soft_blend_temp", 1.0)),
                mezo_steps=int(d.get("mezo_steps", 0)),
                alpha_think=float(d.get("alpha_think", 0.045)),
                alpha_answer=float(d.get("alpha_answer", 0.018)),
                think_ramp_start=int(d.get("think_ramp_start", 256)),
                cnp_clamp=float(d.get("cnp_clamp", 0.16)),
            ))
        return cls(trials=trials)

    def suggest_v06_phase_split(
        self,
        profile: ModelPrefillProfile,
        *,
        n_candidates: int = 512,
        top_k: int = 1,
        seed: int = 42,
    ) -> list[SurrogateSuggestion]:
        """LightGBM v3 Phase-Split UCB suggestion over `(alpha_think, alpha_answer,
        think_ramp_start, cnp_clamp, window_frac, band_center_offset)`."""
        if not self._models:
            self.fit(seed=seed)
        rng = np.random.default_rng(seed)
        cands: list[dict[str, Any]] = []
        rows: list[np.ndarray] = []
        for _ in range(max(32, int(n_candidates))):
            a_think = round(float(rng.choice([0.030, 0.040, 0.050, 0.060, 0.070, 0.080])), 4)
            a_ans = round(float(rng.choice([0.012, 0.016, 0.020, 0.024, 0.028])), 4)
            w_frac = round(float(rng.choice([0.125, 0.15, 0.18, 0.22, 0.25])), 4)
            b_off = round(float(rng.choice([-0.05, 0.0, 0.02, 0.05])), 3)
            ramp_s = int(rng.choice([128, 256, 384, 512]))
            cnp = round(float(rng.choice([0.12, 0.15, 0.18, 0.22])), 3)
            a_rel = round(0.5 * (a_think + a_ans), 4)
            est_kl = min(0.5, 110.0 * (a_rel ** 2))
            c = {
                "alpha_rel": a_rel,
                "window_frac": w_frac,
                "band_center_offset": b_off,
                "alpha_think": a_think,
                "alpha_answer": a_ans,
                "think_ramp_start": ramp_s,
                "cnp_clamp": cnp,
            }
            cands.append(c)
            rows.append(_encode_trial(
                profile, a_rel, w_frac, "snr2_norm", est_kl,
                method="shrinkage_lda", per_layer_norm_scale=True,
                band_center_offset=b_off, cliff_guard_margin=0.06,
                lda_shrinkage=0.15, orthogonalize_control=True,
                token_pool="last", steering_mode="geodesic", gate_tau=0.055,
                router_mode="ml_lgbm", router_layer_frac=0.38,
                ood_threshold=0.35, soft_blend_temp=0.75, mezo_steps=6,
                alpha_think=a_think, alpha_answer=a_ans,
                think_ramp_start=ramp_s, cnp_clamp=cnp,
            ))
        X_cand = np.stack(rows, axis=0)
        means, stds = self._predict_ensemble(X_cand)
        ucbs = means + self.kappa * stds
        order = np.argsort(ucbs)[::-1]
        out: list[SurrogateSuggestion] = []
        for idx in order[:top_k]:
            c = cands[int(idx)]
            win_w = max(4, min(14, int(round(profile.num_layers * c["window_frac"]))))
            out.append(SurrogateSuggestion(
                alpha_rel=c["alpha_rel"],
                window_width=win_w,
                weighting="snr2_norm",
                method="shrinkage_lda",
                per_layer_norm_scale=True,
                predicted_mean=round(float(means[int(idx)]), 4),
                predicted_std=round(float(stds[int(idx)]), 4),
                ucb_score=round(float(ucbs[int(idx)]), 4),
                band_center_offset=c["band_center_offset"],
                cliff_guard_margin=0.06,
                lda_shrinkage=0.15,
                orthogonalize_control=True,
                token_pool="last",
                steering_mode="geodesic",
                gate_tau=0.055,
                router_mode="ml_lgbm",
                router_layer_frac=0.38,
                ood_threshold=0.35,
                soft_blend_temp=0.75,
                mezo_steps=6,
                alpha_think=c["alpha_think"],
                alpha_answer=c["alpha_answer"],
                think_ramp_start=c["think_ramp_start"],
                cnp_clamp=c["cnp_clamp"],
            ))
        return out

    def evaluate_lomo_cv(self, seed: int = 42) -> dict[str, Any]:
        """Leave-One-Model-Out cross-validation reporting Top-1 and Top-2 regret per unseen model."""
        by_model: dict[str, list[SweepTrialRecord]] = {}
        for t in self.trials:
            by_model.setdefault(t.profile.model_id, []).append(t)
        per_model: dict[str, dict[str, float]] = {}
        r1_list, r2_list = [], []
        for hold_id, hold_trials in sorted(by_model.items()):
            if len(hold_trials) < 2:
                continue
            train_trials = [t for t in self.trials if t.profile.model_id != hold_id]
            if len(train_trials) < 4:
                continue
            sub = LightGBMAutoOptimizer(
                trials=train_trials, n_ensemble=self.n_ensemble, kappa=0.0, objective_mode=self.objective_mode
            )
            sub.fit(seed=seed)
            X_h = np.stack([
                _encode_trial(
                    t.profile, t.alpha_rel, t.window_frac, t.weighting, t.prefill_kl,
                    method=t.method, per_layer_norm_scale=t.per_layer_norm_scale,
                    band_center_offset=t.band_center_offset, cliff_guard_margin=t.cliff_guard_margin,
                    lda_shrinkage=t.lda_shrinkage, orthogonalize_control=t.orthogonalize_control,
                    token_pool=t.token_pool, steering_mode=t.steering_mode, gate_tau=t.gate_tau,
                    router_mode=t.router_mode, router_layer_frac=t.router_layer_frac,
                    ood_threshold=t.ood_threshold, soft_blend_temp=t.soft_blend_temp,
                    mezo_steps=t.mezo_steps, alpha_think=t.alpha_think, alpha_answer=t.alpha_answer,
                    think_ramp_start=t.think_ramp_start, cnp_clamp=t.cnp_clamp,
                )
                for t in hold_trials
            ], axis=0)
            preds, _ = sub._predict_ensemble(X_h)
            order = np.argsort(preds)[::-1]
            best_true = max(t.pareto_score for t in hold_trials)
            reg1 = max(0.0, best_true - hold_trials[int(order[0])].pareto_score)
            reg2 = max(0.0, best_true - max(hold_trials[int(order[0])].pareto_score, hold_trials[int(order[1])].pareto_score))
            r1_list.append(reg1)
            r2_list.append(reg2)
            per_model[hold_id] = {"top1_regret": round(reg1, 4), "top2_regret": round(reg2, 4), "n_trials": len(hold_trials)}
        return {
            "n_models": len(per_model),
            "mean_top1_regret": round(float(np.mean(r1_list)), 4) if r1_list else 0.0,
            "mean_top2_regret": round(float(np.mean(r2_list)), 4) if r2_list else 0.0,
            "per_model": per_model,
        }
