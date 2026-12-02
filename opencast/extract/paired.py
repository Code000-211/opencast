"""Universal Dimensionless Paired Contrastive Extractor for Any LLM.

Works identically across 7B, 31B, 70B+ dense, MoE, hybrid, and VLM architectures:
  1. Topic-matched pairwise differences (pos - neg) eliminate topic drift.
  2. Automatic mid-stack band selection with directional Cohen's-d SNR and
     `fisher.py` unembedding-cliff / MAD-outlier guarding.
  3. Dimensionless auto-calibration (`alpha_rel`) computes the exact steering scale
     directly from each model's measured residual-stream norm (`median(||h_l||_2)`),
     plus optional per-layer norm scaling for architectures with 3-5x inter-layer norm swings.
  4. Supports `u_ca` and `shrinkage_lda` (Woodbury dual Fisher LDA + nuisance SVD projection),
     as well as `add`, `geodesic_smooth` (empirical per-layer target_cos), and `subspace` (rank-k SVD).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

from opencast.core.ablation import centered_ablation_direction, shrinkage_lda_direction
from opencast.extract.hygiene import winsorize_activations
from opencast.export.cast4_gguf import write_cast4_gguf
from opencast.export.reproduce import write_reproduce_manifest
from opencast.profiler.fisher import profile_layers


@dataclass
class PairedLayerStats:
    layer_idx: int
    paired_snr: float
    directional_snr: float
    median_h_norm: float
    top1_var_ratio: float
    target_cos: float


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
    mode: str = "add"
    method: str = "u_ca"
    cliff_layer: int | None = None
    outlier_layers: list[int] = field(default_factory=list)
    target_cos_by_layer: dict[int, float] = field(default_factory=dict)


def extract_paired_universal(
    acts_by_layer: dict[int, tuple[np.ndarray, np.ndarray]],
    alpha_rel: float = 0.033,
    scale_override: float | None = None,
    window_width: int | None = None,
    weighting: str = "uniform",
    winsor_q: float = 0.995,
    mid_lo_frac: float = 0.35,
    mid_hi_frac: float = 0.70,
    method: str = "u_ca",
    mode: str = "add",
    subspace_k: int = 3,
    per_layer_norm_scale: bool = False,
    respect_cliff_guard: bool = True,
) -> AutoPairedResult:
    """Extract a calibrated, architecture-agnostic control vector from paired activations."""
    if not acts_by_layer:
        raise ValueError("acts_by_layer must not be empty")
    if weighting not in ("uniform", "snr2", "snr2_norm"):
        raise ValueError(f"Unknown weighting '{weighting}'; expected uniform | snr2 | snr2_norm")
    if method not in ("u_ca", "shrinkage_lda"):
        raise ValueError(f"Unknown method '{method}'; expected u_ca | shrinkage_lda")
    if mode not in ("add", "geodesic_smooth", "subspace"):
        raise ValueError(f"Unknown mode '{mode}'; expected add | geodesic_smooth | subspace")

    layer_ids = sorted(acts_by_layer.keys())
    num_layers = max(layer_ids) + 1
    w_len = window_width if window_width is not None else max(4, min(12, round(num_layers * 0.133)))
    w_len = min(w_len, len(layer_ids))

    # Optional fisher.py cliff & MAD-outlier detection
    cliff_layer: int | None = None
    outlier_layers: list[int] = []
    if respect_cliff_guard and len(layer_ids) >= 8:
        try:
            pos_map = {l: np.asarray(acts_by_layer[l][0], dtype=np.float64) for l in layer_ids}
            neg_map = {l: np.asarray(acts_by_layer[l][1], dtype=np.float64) for l in layer_ids}
            prof = profile_layers(pos_map, neg_map, window_width=w_len)
            cliff_layer = prof.cliff_layer
            outlier_layers = list(prof.outlier_layers)
        except Exception:
            pass

    stats_by_l: dict[int, PairedLayerStats] = {}
    cleaned_by_l: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    unit_dir_by_l: dict[int, np.ndarray] = {}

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

        if method == "shrinkage_lda":
            u_vec, _ = shrinkage_lda_direction(pos, neg)
        else:
            u_vec, _ = centered_ablation_direction(pos, neg)

        # Directional Cohen's d along the extracted unit vector u_vec
        proj_diff = diff @ u_vec
        dir_snr = float(np.mean(proj_diff) / np.sqrt(float(np.var(proj_diff)) + 1e-8))

        # Empirical per-layer target cosine for geodesic modes
        pos_norms = np.maximum(np.linalg.norm(pos_raw, axis=1), 1e-8)
        neg_norms = np.maximum(np.linalg.norm(neg_raw, axis=1), 1e-8)
        c_pos = float(np.median((pos_raw @ u_vec) / pos_norms))
        c_neg = float(np.median((neg_raw @ u_vec) / neg_norms))
        target_c = float(np.clip(c_neg + 1.15 * (c_pos - c_neg), -0.95, 0.95))

        both = np.concatenate([pos_raw, neg_raw], axis=0)
        med_h = float(np.median(np.linalg.norm(both, axis=1)))
        _, svals, _ = np.linalg.svd(diff, full_matrices=False)
        top1_var = float((svals[0] ** 2) / max(1e-12, float(np.sum(svals ** 2))))

        stats_by_l[l] = PairedLayerStats(
            layer_idx=l,
            paired_snr=snr,
            directional_snr=dir_snr,
            median_h_norm=med_h,
            top1_var_ratio=top1_var,
            target_cos=target_c,
        )
        cleaned_by_l[l] = (pos, neg)
        unit_dir_by_l[l] = u_vec

    # Search contiguous high-SNR band inside semantic mid-stack (respecting unembedding cliff)
    mid_lo = int(num_layers * mid_lo_frac)
    mid_hi = max(mid_lo + w_len, int(num_layers * mid_hi_frac))
    if cliff_layer is not None:
        mid_hi = min(mid_hi, max(mid_lo + w_len, cliff_layer))
    mid_hi = min(mid_hi, num_layers)

    outlier_set = set(outlier_layers)
    best_lo, best_avg = None, -1.0
    for lo in range(mid_lo, max(mid_lo + 1, mid_hi - w_len + 1)):
        band = range(lo, lo + w_len)
        if all(l in stats_by_l for l in band):
            # Penalize outlier-heavy bands gently while ranking by paired_snr
            scores = [
                stats_by_l[l].paired_snr * (0.7 if l in outlier_set else 1.0)
                for l in band
            ]
            avg = float(np.mean(scores))
            if avg > best_avg:
                best_avg = avg
                best_lo = lo

    if best_lo is None:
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
    if per_layer_norm_scale and weighting != "snr2_norm":
        raw_w = raw_w * np.array([stats_by_l[l].median_h_norm / max(1e-8, band_med_h) for l in band_layers])
    raw_w = raw_w / max(1e-12, float(np.mean(raw_w)))

    tensors: dict[str, np.ndarray] = {}
    target_cos_map: dict[int, float] = {}
    for i, l in enumerate(band_layers):
        u_vec = unit_dir_by_l[l]
        tensors[f"direction.{l}"] = (raw_w[i] * u_vec).astype(np.float32)
        target_cos_map[l] = round(stats_by_l[l].target_cos, 4)

        if mode == "geodesic_smooth":
            tensors[f"target_cos.{l}"] = np.array([stats_by_l[l].target_cos], dtype=np.float32)
        elif mode == "subspace":
            pos, neg = cleaned_by_l[l]
            diff = pos - neg
            # Build orthonormal rank-k basis: u_1 = u_vec, plus top-(k-1) SVD of deflated diff
            proj = (diff @ u_vec)[:, None] * u_vec[None, :]
            deflated = diff - proj
            _, _, vt = np.linalg.svd(deflated, full_matrices=False)
            k_eff = min(max(2, subspace_k), vt.shape[0] + 1)
            basis = [u_vec]
            mu_d = diff.mean(axis=0)
            for j in range(k_eff - 1):
                vj = vt[j]
                if np.dot(mu_d, vj) < 0:
                    vj = -vj
                # Re-orthogonalize against previous basis vectors
                for prev in basis:
                    vj = vj - np.dot(vj, prev) * prev
                nrm = float(np.linalg.norm(vj))
                if nrm > 1e-8:
                    basis.append(vj / nrm)
            U_l = np.stack(basis, axis=0)  # [k, D]
            pos_raw = np.asarray(acts_by_layer[l][0], dtype=np.float64)
            p_norms = np.maximum(np.linalg.norm(pos_raw, axis=1, keepdims=True), 1e-8)
            c_stars = np.median((pos_raw / p_norms) @ U_l.T, axis=0)
            tensors[f"subspace.{l}"] = U_l.astype(np.float32)
            tensors[f"target_cos.{l}"] = np.clip(c_stars, -0.95, 0.95).astype(np.float32)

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
        mode=mode,
        method=method,
        cliff_layer=cliff_layer,
        outlier_layers=outlier_layers,
        target_cos_by_layer=target_cos_map,
    )


def export_paired_bundle(
    result: AutoPairedResult,
    out_dir: str | Path,
    arch: str,
    base_model: str,
    recipe_name: str,
    norm_style: str = "pre_norm",
    base_model_sha256: str = "",
    compat: str = "radiance",
    bake_scale: bool = False,
) -> tuple[dict, Path, str]:
    """Export an AutoPairedResult as a verified .cast4 GGUF + sidecar JSON + cast-reproduce.json."""
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    lo, hi = result.inject_range
    sidecar = {
        "mode": result.mode,
        "scale": result.auto_scale,
        "alpha_rel": result.alpha_rel,
        "dtheta_max": result.alpha_rel,
        "layer_range": [lo, hi],
        "opencast_universal": {
            "recipe": recipe_name,
            "arch": arch,
            "method": result.method,
            "mode": result.mode,
            "alpha_rel": result.alpha_rel,
            "weighting": result.weighting,
            "router_layer": result.router_layer,
            "inject_range": [lo, hi],
            "band_avg_paired_snr": round(result.band_avg_snr, 4),
            "band_median_h_norm": round(result.band_median_h_norm, 2),
            "cliff_layer": result.cliff_layer,
            "outlier_layers": result.outlier_layers,
        },
    }
    sha, gguf_p = write_cast4_gguf(
        od / f"{arch}-control-vector.gguf",
        result.tensors,
        arch=arch,
        base_model_sha256=base_model_sha256,
        sidecar_meta=sidecar,
        compat=compat,
        bake_scale=bake_scale,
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
