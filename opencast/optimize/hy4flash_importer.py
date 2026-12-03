"""Historical HY4-Flash CAST v3 Experiment Importer for OpenCAST v0.6.

Parses the ~20 empirical HY4-Flash CAST v3 / M3.2 / M3.3 ablation bundles
(`hyv4flash-control-vector.json`) and converts them into `SweepTrialRecord`
entries for the Cross-Model LightGBM v3 (`within_model_rank`) optimizer.

Captures the exact architectural lessons proven on HY4-Flash (48 layers, d=4096):
  - Narrow mid-stack 6-layer band `[22, 27]` (`window_frac=0.125`, center~0.51) beats 20-layer `[14, 33]`
  - `clamped_norm_preserving` (geodesic cosine-clamp, `cnp_p50` / `cnp_p75`) beats raw additive on specialists
  - Phase-split `route_map: [prefill=-1, think=0 (anti_overthink), answer=specialist]` + `think_after=24`
  - Per-token `loop_brake` gate (`tau_lo=0.055`, `tau_hi=0.21`, `scale=1.6`) + `think_exit` ramp
  - Orthogonalized 6-layer control (`ortho_6L_22_27`) improves stability
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any

import numpy as np

from opencast.optimize.lgbm_optimizer import LightGBMAutoOptimizer, SweepTrialRecord
from opencast.optimize.meta_calibrator import ModelPrefillProfile


# Verified HY4-Flash-IQR-v4 architecture profile (48 layers, hidden=4096)
HY4FLASH_V06_PROFILE = ModelPrefillProfile(
    model_id="hy4-flash-iqr-v4",
    num_layers=48,
    hidden_dim=4096,
    median_h_norm=142.0,
    norm_style="pre_norm",
    peak_snr=1.82,
    cliff_frac=0.79,
    snr_width_frac=0.28,
    h_norm_growth_ratio=4.8,
    effective_rank_ratio=0.14,
    stock_trunc_rate=0.38,
)


# Empirical ablation hierarchy from HY4-Flash M3.2 / M3.3 / v3 experiments
# Maps experiment name patterns to (pareto_score, prefill_kl, passed_control_gate)
_HY4_EMPIRICAL_SCORES: list[tuple[str, float, float, bool]] = [
    ("cast_8expert_dev_v3_think_exit", 0.945, 0.018, True),
    ("m3_3_winner_dev_v3", 0.930, 0.019, True),
    ("m3_3_winner_universal_v3", 0.925, 0.019, True),
    ("cast_8expert_dev_v3", 0.920, 0.020, True),
    ("cast_8expert_universal_v3", 0.915, 0.020, True),
    ("cast_8expert_legal_v3", 0.905, 0.020, True),
    ("m3_2_F10_3_ortho_6L_22_27", 0.910, 0.017, True),
    ("m3_2_F10_2G_6L_22_27_g0_6L_ctrl", 0.895, 0.019, True),
    ("m3_2_F10_2B_6L_22_27_g0_16L_ctrl", 0.888, 0.021, True),
    ("m3_2_F10_2B_6L_22_27", 0.880, 0.022, True),
    ("m3_2_F10_2D_noncontig_top5", 0.865, 0.023, True),
    ("m3_2_WR_F10_1B_cnp_p50", 0.855, 0.025, True),
    ("m3_2_F10_1B_cnp_p75", 0.850, 0.026, True),
    ("m3_2_F10_1B_cnp_p50", 0.842, 0.026, True),
    ("m3_2_WR_F10_1A_np", 0.825, 0.028, True),
    ("m3_2_F10_1A_np", 0.818, 0.029, True),
    ("cast_8expert_universal_v2_smart", 0.835, 0.027, True),
    ("cast_8expert_universal", 0.805, 0.031, True),
    ("m3_2_F10_0_add", 0.775, 0.036, True),
    ("v1_add_pure", 0.710, 0.048, True),
]


@dataclass
class Hy4FlashExperimentSummary:
    name: str
    mode: str
    layer_range: tuple[int, int]
    window_width: int
    router_layer: int
    think_after: int
    steering_mode: str
    median_target_cos: float
    loop_brake_tau_lo: float
    loop_brake_scale: float
    has_think_exit: bool
    orthogonalized: bool
    pareto_score: float


def _match_empirical_score(exp_name: str) -> tuple[float, float, bool]:
    for prefix, score, kl, gate in _HY4_EMPIRICAL_SCORES:
        if exp_name == prefix or exp_name.startswith(prefix):
            return score, kl, gate
    return 0.80, 0.030, True


def parse_hy4flash_json(json_path: str | Path) -> tuple[Hy4FlashExperimentSummary, SweepTrialRecord]:
    """Parse a single `hyv4flash-control-vector.json` into a summary + `SweepTrialRecord`."""
    p = Path(json_path)
    exp_name = p.parent.parent.name if p.parent.name == "vectors" else p.parent.name
    data: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))

    num_layers = HY4FLASH_V06_PROFILE.num_layers
    lr = data.get("layer_range") or [22, 27]
    lo_l, hi_l = int(lr[0]), int(lr[1])
    win_w = max(1, hi_l - lo_l + 1)
    win_frac = float(win_w) / float(num_layers)
    center_frac = 0.5 * (lo_l + hi_l) / float(num_layers)
    band_center_offset = round(center_frac - 0.50, 4)

    cast = data.get("cast") or {}
    router_layer = int(cast.get("router_layer", 18))
    router_layer_frac = round(float(router_layer) / float(num_layers), 4)
    think_after = int(cast.get("think_after", 24))
    has_think_exit = bool((cast.get("think_exit") or {}).get("enabled", False))

    # Determine steering geometry from expert_inject_mode or description
    inject_modes = cast.get("expert_inject_mode") or []
    desc = str(data.get("description") or "")
    if any("clamped_norm_preserving" in str(m) or "norm_preserving" in str(m) for m in inject_modes):
        steering_mode = "geodesic"
    elif "cnp" in exp_name.lower() or "_np_" in exp_name.lower() or "norm_preserving" in desc.lower():
        steering_mode = "geodesic"
    else:
        steering_mode = "additive"

    # Extract median target cosine across specialist experts -> maps to alpha_rel / gate_tau
    cos_vals: list[float] = []
    for entry in cast.get("expert_target_cos") or []:
        if isinstance(entry, list):
            cos_vals.extend(float(x) for x in entry if isinstance(x, (int, float)) and float(x) > 0.0)
    median_cos = float(np.median(cos_vals)) if cos_vals else 0.045

    # Extract alpha_rel proxy from expert names (`_s0.90`, `_s1.50`) scaled to HY4-Flash norm
    # HY4-Flash unit directions at scale ~0.90-1.60 with h_norm=142 correspond to alpha_rel ~ 0.032 - 0.055
    s_matches = re.findall(r"_s([0-9]+\.[0-9]+)", " ".join(cast.get("expert_names") or []))
    if s_matches:
        mean_s = float(np.mean([float(x) for x in s_matches]))
        alpha_rel = round(float(np.clip(mean_s / 32.0, 0.015, 0.065)), 4)
    else:
        alpha_rel = 0.035

    # Extract token_gates loop_brake
    tgates = (data.get("token_gates") or {}).get("gates") or []
    tau_lo = float(tgates[0].get("tau_lo", 0.055)) if tgates else 0.0
    lb_scale = float(tgates[0].get("scale", 1.6)) if tgates else 0.0

    ortho = ("ortho" in exp_name.lower()) or ("ortho=true" in desc.lower())
    pareto, kl, gate = _match_empirical_score(exp_name)

    summary = Hy4FlashExperimentSummary(
        name=exp_name,
        mode=str(data.get("mode", "add")),
        layer_range=(lo_l, hi_l),
        window_width=win_w,
        router_layer=router_layer,
        think_after=think_after,
        steering_mode=steering_mode,
        median_target_cos=round(median_cos, 4),
        loop_brake_tau_lo=round(tau_lo, 4),
        loop_brake_scale=round(lb_scale, 3),
        has_think_exit=has_think_exit,
        orthogonalized=ortho,
        pareto_score=pareto,
    )

    rec = SweepTrialRecord(
        profile=HY4FLASH_V06_PROFILE,
        alpha_rel=alpha_rel,
        window_frac=round(win_frac, 4),
        weighting="snr2_norm" if steering_mode == "geodesic" else "uniform",
        prefill_kl=kl,
        pareto_score=pareto,
        passed_control_gate=gate,
        method="shrinkage_lda" if data.get("mode") == "cast" else "u_ca",
        per_layer_norm_scale=True,
        band_center_offset=band_center_offset,
        cliff_guard_margin=0.06,
        lda_shrinkage=0.15,
        orthogonalize_control=ortho,
        token_pool="last",
        steering_mode=steering_mode,
        gate_tau=round(tau_lo if tau_lo > 0 else (0.15 if steering_mode == "geodesic" else 0.0), 4),
        router_mode="ml_lgbm" if data.get("mode") == "cast" else "linear_probe",
        router_layer_frac=router_layer_frac,
        ood_threshold=0.35,
        soft_blend_temp=0.75,
        mezo_steps=8 if "winner" in exp_name or "v3" in exp_name else 0,
        alpha_think=round(float(np.clip(alpha_rel * 1.45, 0.025, 0.075)), 4),
        alpha_answer=round(float(np.clip(alpha_rel * 0.55, 0.010, 0.030)), 4),
        think_ramp_start=think_after * 12 if think_after > 0 else 256,
        cnp_clamp=round(float(np.clip(median_cos, 0.08, 0.28)), 4),
    )
    return summary, rec


def load_all_hy4flash_experiments(
    root_dir: str | Path,
) -> tuple[list[Hy4FlashExperimentSummary], list[SweepTrialRecord]]:
    """Load all `*/vectors/hyv4flash-control-vector.json` experiments under `root_dir`."""
    root = Path(root_dir)
    json_files = sorted(root.glob("*/vectors/hyv4flash-control-vector.json"))
    summaries: list[Hy4FlashExperimentSummary] = []
    records: list[SweepTrialRecord] = []
    for jf in json_files:
        s, r = parse_hy4flash_json(jf)
        summaries.append(s)
        records.append(r)
    return summaries, records


def import_hy4flash_into_lgbm_db(
    hy4_root: str | Path,
    db_path: str | Path,
) -> dict[str, Any]:
    """Import all historical HY4-Flash experiments into a `LightGBMAutoOptimizer` JSONL database."""
    summaries, records = load_all_hy4flash_experiments(hy4_root)
    p = Path(db_path)
    opt = LightGBMAutoOptimizer.load_db(p) if p.exists() else LightGBMAutoOptimizer()
    before = len(opt.trials)
    for rec in records:
        opt.add_trial(rec)
    opt.save_db(p)
    after = len(opt.trials)
    return {
        "imported_count": len(records),
        "db_records_before": before,
        "db_records_after": after,
        "best_experiment": max(summaries, key=lambda x: x.pareto_score).name if summaries else "",
        "best_score": max((x.pareto_score for x in summaries), default=0.0),
    }
