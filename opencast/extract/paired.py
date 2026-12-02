"""Universal Dimensionless Paired Contrastive Extractor for Any LLM.

Works identically across 7B, 31B, 70B+ dense, MoE, hybrid, and VLM architectures:
  1. Topic-matched pairwise differences (pos - neg) eliminate topic drift.
  2. Automatic mid-stack band selection scales with num_layers ([0.35*L, 0.70*L]).
  3. Dimensionless auto-calibration (`alpha_rel`) computes the exact steering scale
     directly from each model's measured residual-stream norm (`median(||h_l||_2)`),
     removing manual scale guessing across model families.
  4. Supports uniform, SNR^2-focused, and norm-adaptive SNR^2 per-layer weighting.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np

from opencast.core.ablation import centered_ablation_direction
from opencast.extract.hygiene import winsorize_activations
from opencast.export.cast4_gguf import write_cast4_gguf
from opencast.export.reproduce import write_reproduce_manifest


@dataclass
class PairedLayerStats:
    layer_idx: int
    paired_snr: float
    median_h_norm: float
    top1_var_ratio: float


@dataclass
class AutoPairedResult:
    inject_range: tuple[int, int]
    router_layer: int
    auto_scale: float
    alpha_rel: float
    weighting: str
    band_avg_snr: float
    band_median_h_norm: float
    layer_stats: list[PairedLayerStats]
    tensors: dict[str, np.ndarray]


def extract_paired_universal(
    acts_by_layer: dict[int, tuple[np.ndarray, np.ndarray]],
    alpha_rel: float = 0.033,
    scale_override: float | None = None,
    window_width: int | None = None,
    weighting: str = "uniform",
    winsor_q: float = 0.995,
    mid_lo_frac: float = 0.35,
    mid_hi_frac: float = 0.70,
) -> AutoPairedResult:
    """Extract a calibrated, architecture-agnostic control vector from paired activations.

    Args:
        acts_by_layer: Mapping {layer_idx: (pos_acts [N, D], neg_acts [N, D])}.
        alpha_rel: Dimensionless per-layer residual perturbation fraction (e.g. 0.033 = 3.3%
            of median ||h_l||_2). Automatically adapts across models whose residual norms
            span 30 (Llama/HY4) to 300+ (Gemma 4).
        scale_override: Optional explicit scale; if None, computed as alpha_rel * band_median_h_norm.
        window_width: Number of contiguous mid-stack layers to steer. If None, auto-scales
            to max(4, min(12, round(num_layers * 0.133))).
        weighting: Per-layer amplitude profile: "uniform" | "snr2" | "snr2_norm".
        winsor_q: Outlier winsorization quantile applied before u_CA extraction.
    """
    if not acts_by_layer:
        raise ValueError("acts_by_layer must not be empty")
    if weighting not in ("uniform", "snr2", "snr2_norm"):
        raise ValueError(f"Unknown weighting '{weighting}'; expected uniform | snr2 | snr2_norm")

    layer_ids = sorted(acts_by_layer.keys())
    num_layers = max(layer_ids) + 1
    w_len = window_width if window_width is not None else max(4, min(12, round(num_layers * 0.133)))
    w_len = min(w_len, len(layer_ids))

    stats_by_l: dict[int, PairedLayerStats] = {}
    cleaned_by_l: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    for l in layer_ids:
        pos_raw, neg_raw = acts_by_layer[l]
        pos_raw = np.asarray(pos_raw, dtype=np.float64)
        neg_raw = np.asarray(neg_raw, dtype=np.float64)
        if pos_raw.shape != neg_raw.shape:
            raise ValueError(f"Layer {l}: pos shape {pos_raw.shape} != neg shape {neg_raw.shape}")

        pos = winsorize_activations(pos_raw, q=winsor_q)
        neg = winsorize_activations(neg_raw, q=winsor_q)
        diff = pos - neg
        mu = diff.mean(axis=0)
        mu_norm = float(np.linalg.norm(mu))
        resid_rms = float(np.sqrt(np.mean(np.sum((diff - mu) ** 2, axis=1))))
        snr = mu_norm / max(1e-8, resid_rms)

        both = np.concatenate([pos_raw, neg_raw], axis=0)
        med_h = float(np.median(np.linalg.norm(both, axis=1)))
        _, svals, _ = np.linalg.svd(diff, full_matrices=False)
        top1_var = float((svals[0] ** 2) / max(1e-12, float(np.sum(svals ** 2))))

        stats_by_l[l] = PairedLayerStats(
            layer_idx=l,
            paired_snr=snr,
            median_h_norm=med_h,
            top1_var_ratio=top1_var,
        )
        cleaned_by_l[l] = (pos, neg)

    # Search contiguous high-SNR band inside the semantic mid-stack
    mid_lo = int(num_layers * mid_lo_frac)
    mid_hi = max(mid_lo + w_len, int(num_layers * mid_hi_frac))
    mid_hi = min(mid_hi, num_layers)

    best_lo, best_avg = None, -1.0
    for lo in range(mid_lo, max(mid_lo + 1, mid_hi - w_len + 1)):
        band = range(lo, lo + w_len)
        if all(l in stats_by_l for l in band):
            avg = float(np.mean([stats_by_l[l].paired_snr for l in band]))
            if avg > best_avg:
                best_avg = avg
                best_lo = lo

    # Fallback if caller provided a non-contiguous subset or tiny toy model
    if best_lo is None:
        best_lo = layer_ids[0]
        band_layers = layer_ids[:w_len]
        best_avg = float(np.mean([stats_by_l[l].paired_snr for l in band_layers]))
    else:
        band_layers = list(range(best_lo, best_lo + w_len))

    lo, hi = band_layers[0], band_layers[-1]
    router_layer = max(band_layers, key=lambda l: stats_by_l[l].paired_snr)
    band_med_h = float(np.median([stats_by_l[l].median_h_norm for l in band_layers]))
    auto_scale = float(scale_override) if scale_override is not None else round(alpha_rel * band_med_h, 4)

    # Compute per-layer normalized weighting (mean weight = 1.0)
    if weighting == "uniform":
        raw_w = np.ones(len(band_layers), dtype=np.float64)
    elif weighting == "snr2":
        raw_w = np.array([stats_by_l[l].paired_snr ** 2 for l in band_layers], dtype=np.float64)
    else:  # snr2_norm
        raw_w = np.array(
            [(stats_by_l[l].paired_snr ** 2) * stats_by_l[l].median_h_norm for l in band_layers],
            dtype=np.float64,
        )
    raw_w = raw_w / max(1e-12, float(np.mean(raw_w)))

    tensors: dict[str, np.ndarray] = {}
    for i, l in enumerate(band_layers):
        pos, neg = cleaned_by_l[l]
        u_ca, _ = centered_ablation_direction(pos, neg)
        tensors[f"direction.{l}"] = (raw_w[i] * u_ca).astype(np.float32)

    return AutoPairedResult(
        inject_range=(lo, hi),
        router_layer=router_layer,
        auto_scale=auto_scale,
        alpha_rel=alpha_rel,
        weighting=weighting,
        band_avg_snr=best_avg,
        band_median_h_norm=band_med_h,
        layer_stats=[stats_by_l[l] for l in layer_ids],
        tensors=tensors,
    )


def export_paired_bundle(
    result: AutoPairedResult,
    out_dir: str | Path,
    arch: str,
    base_model: str,
    recipe_name: str,
    norm_style: str = "pre_norm",
    base_model_sha256: str = "",
) -> tuple[dict, Path, str]:
    """Export an AutoPairedResult as a verified .cast4 GGUF + sidecar JSON + cast-reproduce.json."""
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    lo, hi = result.inject_range
    sidecar = {
        "mode": "add",
        "scale": result.auto_scale,
        "layer_range": [lo, hi],
        "opencast_universal": {
            "recipe": recipe_name,
            "arch": arch,
            "alpha_rel": result.alpha_rel,
            "weighting": result.weighting,
            "router_layer": result.router_layer,
            "inject_range": [lo, hi],
            "band_avg_paired_snr": round(result.band_avg_snr, 4),
            "band_median_h_norm": round(result.band_median_h_norm, 2),
        },
    }
    sha, gguf_p = write_cast4_gguf(
        od / f"{arch}-control-vector.gguf",
        result.tensors,
        arch=arch,
        sidecar_meta=sidecar,
    )
    write_reproduce_manifest(
        od / "cast-reproduce.json",
        base_model=base_model,
        base_model_sha256=base_model_sha256,
        arch_family=arch,
        norm_style=norm_style,
        router_layer=result.router_layer,
        inject_range=(lo, hi),
        seeds=[42],
        kept_components=[recipe_name],
        pruned_components=[],
        artifacts={"cast4_gguf_sha256": sha},
    )
    return sidecar, gguf_p, sha
