"""Cross-Model Meta-Calibration for Zero-Shot Steering Hyperparameter Transfer.

Learns from completed OpenCAST calibration runs across different LLM families
(pre-seeded with our verified empirical anchors from Gemma 4 31B EXL3 and HY4-Flash)
to predict optimal `(alpha_rel, auto_scale, window_width, router_layer, weighting)`
for any brand-new LLM from cheap prefill-only statistics alone — cutting or
eliminating sweeps on unseen architectures.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class ModelPrefillProfile:
    model_id: str
    num_layers: int
    hidden_dim: int
    median_h_norm: float
    norm_style: str  # "pre_norm" | "post_norm_w" | "post_norm_1pw"
    peak_snr: float = 0.70
    cliff_frac: float = 0.87


@dataclass(frozen=True)
class CalibrationObservation:
    profile: ModelPrefillProfile
    best_alpha_rel: float
    best_window_frac: float
    best_router_frac: float
    best_weighting: str = "uniform"


@dataclass(frozen=True)
class MetaPrediction:
    alpha_rel: float
    predicted_scale: float
    window_width: int
    router_layer: int
    weighting: str
    confidence: float
    nearest_models: list[str]


# Pre-seeded with real empirically verified OpenCAST runs
BUILTIN_META_OBSERVATIONS: list[CalibrationObservation] = [
    CalibrationObservation(
        profile=ModelPrefillProfile(
            model_id="keptn/gemma4-31b-exl3",
            num_layers=60,
            hidden_dim=5376,
            median_h_norm=300.1,
            norm_style="post_norm_w",
            peak_snr=0.884,
            cliff_frac=0.867,
        ),
        best_alpha_rel=0.0333,
        best_window_frac=8 / 60,
        best_router_frac=32 / 60,
        best_weighting="uniform",
    ),
    CalibrationObservation(
        profile=ModelPrefillProfile(
            model_id="hy4-flash-moe",
            num_layers=36,
            hidden_dim=4096,
            median_h_norm=45.0,
            norm_style="pre_norm",
            peak_snr=0.72,
            cliff_frac=0.88,
        ),
        best_alpha_rel=0.0330,
        best_window_frac=6 / 36,
        best_router_frac=18 / 36,
        best_weighting="uniform",
    ),
]


def _profile_to_vec(p: ModelPrefillProfile) -> np.ndarray:
    """Map prefill statistics into a scale-normalized 6D feature vector."""
    norm_code = 1.0 if p.norm_style != "pre_norm" else 0.0
    return np.array([
        np.log2(max(8.0, float(p.num_layers))) / 7.0,
        np.log2(max(512.0, float(p.hidden_dim))) / 14.0,
        np.log10(max(5.0, float(p.median_h_norm))) / 3.0,
        norm_code,
        float(np.clip(p.peak_snr, 0.0, 2.0)) / 2.0,
        float(np.clip(p.cliff_frac, 0.5, 1.0)),
    ], dtype=np.float64)


class CrossModelMetaCalibrator:
    """Distance-weighted RBF Meta-Model for zero-shot cross-LLM hyperparameter transfer."""

    def __init__(self, observations: list[CalibrationObservation] | None = None, length_scale: float = 0.35):
        self.observations: list[CalibrationObservation] = (
            list(observations) if observations is not None else list(BUILTIN_META_OBSERVATIONS)
        )
        self.length_scale = float(length_scale)

    def record_observation(self, obs: CalibrationObservation) -> None:
        self.observations.append(obs)

    def predict(self, profile: ModelPrefillProfile) -> MetaPrediction:
        if not self.observations:
            alpha = 0.033
            return MetaPrediction(
                alpha_rel=alpha,
                predicted_scale=round(alpha * profile.median_h_norm, 4),
                window_width=max(4, round(profile.num_layers * 0.133)),
                router_layer=max(1, round(profile.num_layers * 0.50)),
                weighting="uniform",
                confidence=0.0,
                nearest_models=[],
            )

        q = _profile_to_vec(profile)
        feats = np.stack([_profile_to_vec(o.profile) for o in self.observations], axis=0)
        dists = np.linalg.norm(feats - q[None, :], axis=1)
        weights = np.exp(-0.5 * (dists / max(1e-4, self.length_scale)) ** 2)
        w_sum = float(np.sum(weights))
        w_norm = (weights / w_sum) if w_sum > 1e-12 else np.full(len(self.observations), 1.0 / len(self.observations))

        alpha_rel = float(np.sum(w_norm * np.array([o.best_alpha_rel for o in self.observations])))
        win_frac = float(np.sum(w_norm * np.array([o.best_window_frac for o in self.observations])))
        r_frac = float(np.sum(w_norm * np.array([o.best_router_frac for o in self.observations])))

        # Weighted vote for best weighting strategy
        vote: dict[str, float] = {}
        for wi, o in zip(w_norm, self.observations):
            vote[o.best_weighting] = vote.get(o.best_weighting, 0.0) + float(wi)
        best_w = max(vote.items(), key=lambda kv: kv[1])[0]

        order = np.argsort(dists)
        nearest = [self.observations[int(i)].profile.model_id for i in order[:3]]
        conf = round(float(np.exp(-float(dists[order[0]]) / max(1e-4, self.length_scale))), 4)

        win_w = max(4, min(12, int(round(profile.num_layers * win_frac))))
        r_layer = max(1, min(profile.num_layers - 2, int(round(profile.num_layers * r_frac))))
        return MetaPrediction(
            alpha_rel=round(alpha_rel, 4),
            predicted_scale=round(alpha_rel * profile.median_h_norm, 4),
            window_width=win_w,
            router_layer=r_layer,
            weighting=best_w,
            confidence=conf,
            nearest_models=nearest,
        )

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema": "opencast.meta_calibration_db.v1", "observations": [asdict(o) for o in self.observations]}
        p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "CrossModelMetaCalibrator":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        obs = [
            CalibrationObservation(
                profile=ModelPrefillProfile(**o["profile"]),
                best_alpha_rel=float(o["best_alpha_rel"]),
                best_window_frac=float(o["best_window_frac"]),
                best_router_frac=float(o["best_router_frac"]),
                best_weighting=str(o.get("best_weighting", "uniform")),
            )
            for o in data["observations"]
        ]
        return cls(obs)
