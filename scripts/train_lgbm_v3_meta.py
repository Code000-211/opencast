#!/usr/bin/env python3
"""Train and validate the Cross-Model LightGBM v3 Meta-Optimizer (OpenCAST v0.6).

Combines:
  1. All 10 models' Stage A/B/C data (`stageA_meta.jsonl`, `stageB_ckpt.jsonl`,
     `stageC_summary.json`, `stageC_vectors.jsonl`, `tap_L*.npy`, plus optional
     `v05_manifest.json` architecture metadata).
  2. All 20 historical HY4-Flash CAST v3 configs (`examples/hy4flash_historical/`)
     imported via `opencast.optimize.hy4flash_importer`.

Computes per-model architecture + decode-loop features, paired arm utilities via
`compute_hy4flash_utility()` (token reduction, rescued censored turns, and
tool-call preservation), trains `LightGBMAutoOptimizer` (`within_model_rank`),
runs Leave-One-Model-Out Cross-Validation (`evaluate_lomo_cv`), and saves the
trained meta-optimizer DB + LOMO-CV JSON/Markdown reports under
`artifacts/lgbm_v3/`.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from opencast.extract.decode_contrastive import (
    compute_decode_cosine_drift,
    compute_hy4flash_utility,
    compute_think_and_loop_stats,
)
from opencast.optimize.hy4flash_importer import load_all_hy4flash_experiments
from opencast.optimize.lgbm_optimizer import (
    LightGBMAutoOptimizer,
    SweepTrialRecord,
    _encode_trial,
)
from opencast.optimize.meta_calibrator import (
    ModelPrefillProfile,
    compute_physical_prefill_features,
)

DEFAULT_LONG_GEN_ROOT = Path(
    "/root/.gemini/antigravity-cli/scratch/opencast_backup_iks/"
    "opencast_work_20261206/long_gen"
)
DEFAULT_V05_PACKS_ROOT = Path(
    "/root/.gemini/antigravity-cli/scratch/opencast_backup_iks/"
    "opencast_work_20261206/opencast_v05_2k_10arch_packs"
)
DEFAULT_HY4_HIST_ROOT = REPO_ROOT / "examples" / "hy4flash_historical"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lgbm_v3"

STAGE_C_ARMS: tuple[str, ...] = ("mild", "mid", "strong", "think_only")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _compute_completion_entropy(completion_tokens: list[int], n_bins: int = 16) -> float:
    """Normalized Shannon entropy in [0.05, 1.0] of Stage B completion lengths.

    Models stuck in repetitive `<think>` loops pile up at the max-token cap,
    yielding low normalized entropy; diverse, well-terminated completions yield
    higher entropy.
    """
    if len(completion_tokens) < 4:
        return 0.55
    arr = np.asarray(completion_tokens, dtype=np.float64)
    if float(np.max(arr) - np.min(arr)) < 1e-6:
        return 0.05
    counts, _ = np.histogram(arr, bins=n_bins)
    probs = counts[counts > 0] / float(np.sum(counts))
    ent = -float(np.sum(probs * np.log(probs)))
    norm_ent = ent / math.log(float(n_bins))
    return round(float(np.clip(norm_ent, 0.05, 1.0)), 4)


def extract_model_profile(
    model_dir: Path,
    v05_manifest_path: Path | None = None,
) -> tuple[ModelPrefillProfile, dict[str, Any]]:
    """Extract architecture, physical prefill, and decode-loop features for one model."""
    model_id = model_dir.name

    # 1. Load Stage A prefill taps (`tap_L*.npy`)
    tap_files = sorted(
        model_dir.glob("tap_L*.npy"),
        key=lambda p: int(p.stem.split("_L")[1]),
    )
    all_layers: dict[int, np.ndarray] = {}
    for tf in tap_files:
        lid = int(tf.stem.split("_L")[1])
        arr = np.load(tf)
        if arr.ndim == 2 and arr.shape[0] > 0:
            all_layers[lid] = arr.astype(np.float32, copy=False)

    sorted_lids = sorted(all_layers.keys())
    hidden_dim = int(all_layers[sorted_lids[0]].shape[1]) if sorted_lids else 4096

    # 2. Load Stage B trajectories (`stageB_ckpt.jsonl`) & Stage A meta
    sb_rows = _read_jsonl(model_dir / "stageB_ckpt.jsonl")
    sa_rows = _read_jsonl(model_dir / "stageA_meta.jsonl")

    n_b = len(sb_rows)
    n_b_trunc = 0
    think_ratios: list[float] = []
    comp_tokens: list[int] = []
    raw_texts: list[str] = []

    for r in sb_rows:
        b = r.get("B") or r
        if b.get("finish_reason") == "length":
            n_b_trunc += 1
        rc = int(b.get("reasoning_chars", 0) or 0)
        cc = int(b.get("content_chars", 0) or 0)
        if rc + cc > 0:
            think_ratios.append(rc / float(rc + cc))
        ct = b.get("completion_tokens")
        if ct is not None:
            comp_tokens.append(int(ct))
        if isinstance(b.get("response"), str):
            raw_texts.append(b["response"])

    stock_trunc_rate = round(n_b_trunc / float(max(1, n_b)), 4)

    if raw_texts:
        think_token_ratio, loop_entropy = compute_think_and_loop_stats(raw_texts)
    else:
        think_token_ratio = (
            round(float(np.mean(think_ratios)), 4) if think_ratios else 0.65
        )
        loop_entropy = _compute_completion_entropy(comp_tokens)

    # 3. Compute physical prefill features & cross-layer cosine drift from taps
    phys = compute_physical_prefill_features(
        all_layers,
        snr_by_layer=None,
        stock_trunc_rate=stock_trunc_rate,
    )
    if sorted_lids:
        mid_lid = sorted_lids[len(sorted_lids) // 2]
        tap_median_h_norm = float(
            np.median(np.linalg.norm(all_layers[mid_lid], axis=1))
        )
        layer_means = np.stack(
            [np.mean(all_layers[lid], axis=0) for lid in sorted_lids], axis=0
        )
        decode_cosine_drift = compute_decode_cosine_drift(layer_means)
    else:
        tap_median_h_norm = 50.0
        decode_cosine_drift = 0.18

    # 4. Merge optional v05_manifest.json architecture metadata
    manifest: dict[str, Any] = {}
    if v05_manifest_path is not None and v05_manifest_path.exists():
        manifest = json.loads(v05_manifest_path.read_text(encoding="utf-8"))
    m_prof = manifest.get("profile") or {}

    num_layers = int(
        m_prof.get("num_layers")
        or (max(sorted_lids) * 2 if sorted_lids else 36)
    )
    hidden_dim = int(m_prof.get("hidden_dim") or hidden_dim)
    median_h_norm = round(
        float(m_prof.get("median_h_norm") or tap_median_h_norm), 4
    )
    norm_style = str(m_prof.get("norm_style") or "pre_norm")
    peak_snr = round(float(m_prof.get("peak_snr") or 1.0), 4)
    cliff_frac = round(float(m_prof.get("cliff_frac") or 0.85), 4)
    snr_width_frac = round(
        float(m_prof.get("snr_width_frac") or phys["snr_width_frac"]), 4
    )
    h_norm_growth_ratio = round(
        float(m_prof.get("h_norm_growth_ratio") or phys["h_norm_growth_ratio"]),
        4,
    )
    effective_rank_ratio = round(
        float(phys["effective_rank_ratio"]), 4
    )

    profile = ModelPrefillProfile(
        model_id=model_id,
        num_layers=num_layers,
        hidden_dim=hidden_dim,
        median_h_norm=median_h_norm,
        norm_style=norm_style,
        peak_snr=peak_snr,
        cliff_frac=cliff_frac,
        snr_width_frac=snr_width_frac,
        h_norm_growth_ratio=h_norm_growth_ratio,
        effective_rank_ratio=effective_rank_ratio,
        stock_trunc_rate=stock_trunc_rate,
        think_token_ratio=think_token_ratio,
        decode_cosine_drift=decode_cosine_drift,
        loop_entropy=loop_entropy,
    )

    band_range = manifest.get("band_range")
    if isinstance(band_range, list) and len(band_range) == 2:
        lo_l, hi_l = int(band_range[0]), int(band_range[1])
    elif sorted_lids:
        lo_l, hi_l = sorted_lids[0], sorted_lids[-1]
    else:
        lo_l, hi_l = int(0.4 * num_layers), int(0.55 * num_layers)

    win_w = max(1, hi_l - lo_l + 1)
    window_frac = round(win_w / float(max(1, num_layers)), 4)
    band_center_offset = round(0.5 * (lo_l + hi_l) / float(max(1, num_layers)) - 0.50, 4)

    fusion_layers = manifest.get("fusion_layers") or []
    router_layer = (
        int(fusion_layers[len(fusion_layers) // 2])
        if fusion_layers
        else int(0.40 * num_layers)
    )
    router_layer_frac = round(router_layer / float(max(1, num_layers)), 4)

    band_meta = {
        "band_range": [lo_l, hi_l],
        "window_width": win_w,
        "window_frac": window_frac,
        "band_center_offset": band_center_offset,
        "router_layer": router_layer,
        "router_layer_frac": router_layer_frac,
        "ood_max_orth_res": float(manifest.get("ood_max_orth_res") or 0.45),
        "n_stageA_rows": len(sa_rows),
        "n_stageB_rows": n_b,
        "n_tap_layers": len(sorted_lids),
        "tap_layers": sorted_lids,
    }
    return profile, band_meta


def compute_arm_outcomes(
    model_dir: Path,
    profile: ModelPrefillProfile,
    band_meta: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[SweepTrialRecord]]:
    """Compute paired Stage C arm outcomes & `SweepTrialRecord`s for one model.

    Composite quality score combines:
      - non-censored completion rate (rescued censored turns raise score)
      - overall valid tool-call rate across all turns
      - tool-call overlap preservation on stock tool-call turns (weighted by
        stock tool coverage so tiny-N denominators do not add variance)

    Then feeds `(stock_score, arm_score, stock_tokens, arm_tokens, degenerated)`
    into `compute_hy4flash_utility()`.
    """
    summary = json.loads((model_dir / "stageC_summary.json").read_text(encoding="utf-8"))
    rows = _read_jsonl(model_dir / "stageC_vectors.jsonl")
    if not rows:
        raise ValueError(f"No rows found in {model_dir / 'stageC_vectors.jsonl'}")

    n = len(rows)
    stock_total_tokens = sum(int(r["stock"]["completion_tokens"]) for r in rows)
    stock_non_cens = sum(1 for r in rows if r["stock"].get("finish_reason") != "length")
    stock_tool_turns = [r for r in rows if r["stock"].get("tool_calls")]
    n_stock_tools = len(stock_tool_turns)

    # Smoothly scale tool-overlap weight when stock has very few tool turns (<20)
    w_ov = 0.20 * min(1.0, n_stock_tools / 20.0)
    w_tool = 0.30
    w_nc = 1.0 - w_tool - w_ov

    stock_nc_rate = stock_non_cens / float(n)
    stock_tool_rate = n_stock_tools / float(n)
    stock_score = w_nc * stock_nc_rate + w_tool * stock_tool_rate + w_ov * 1.0

    outcomes: list[dict[str, Any]] = []
    trials: list[SweepTrialRecord] = []

    arms_cfg = summary.get("arms") or {}
    for arm_name in STAGE_C_ARMS:
        if arm_name not in arms_cfg:
            continue
        params = arms_cfg[arm_name].get("params") or {}
        arm_total_tokens = sum(
            int(r["arms"][arm_name]["completion_tokens"]) for r in rows
        )
        arm_non_cens = sum(
            1 for r in rows if r["arms"][arm_name].get("finish_reason") != "length"
        )
        arm_has_tool = sum(
            1 for r in rows if r["arms"][arm_name].get("tool_calls")
        )
        rescued = sum(
            1
            for r in rows
            if r["stock"].get("finish_reason") == "length"
            and r["arms"][arm_name].get("finish_reason") != "length"
        )
        regressed_cens = sum(
            1
            for r in rows
            if r["stock"].get("finish_reason") != "length"
            and r["arms"][arm_name].get("finish_reason") == "length"
        )
        if n_stock_tools > 0:
            tool_match = sum(
                1
                for r in stock_tool_turns
                if set(r["arms"][arm_name].get("tool_calls") or [])
                & set(r["stock"].get("tool_calls") or [])
            )
            tool_overlap_rate = tool_match / float(n_stock_tools)
        else:
            tool_overlap_rate = arm_non_cens / float(n)

        arm_nc_rate = arm_non_cens / float(n)
        arm_tool_rate = arm_has_tool / float(n)
        arm_score = w_nc * arm_nc_rate + w_tool * arm_tool_rate + w_ov * tool_overlap_rate

        degenerated = bool(n_stock_tools >= 10 and tool_overlap_rate < 0.30)
        passed_gate = not degenerated

        utility = compute_hy4flash_utility(
            stock_score=stock_score,
            steer_score=arm_score,
            stock_tokens=stock_total_tokens,
            steer_tokens=arm_total_tokens,
            degenerated=degenerated,
        )

        alpha_think = float(params.get("alpha_think", 0.045))
        alpha_answer = float(params.get("alpha_answer", 0.015))
        think_ramp_start = int(params.get("think_ramp_start", 256))
        cnp_clamp = float(params.get("cnp_clamp", 0.16))
        ood_thr = float(params.get("ood_max_orth_res", band_meta["ood_max_orth_res"]))
        alpha_rel = round(0.5 * (alpha_think + alpha_answer), 4)
        est_kl = round(min(0.50, 110.0 * (alpha_rel ** 2)), 4)

        tok_red_pct = round(
            100.0 * (stock_total_tokens - arm_total_tokens) / float(max(1, stock_total_tokens)),
            2,
        )

        rec = SweepTrialRecord(
            profile=profile,
            alpha_rel=alpha_rel,
            window_frac=band_meta["window_frac"],
            weighting="snr2_norm",
            prefill_kl=est_kl,
            pareto_score=utility,
            passed_control_gate=passed_gate,
            method="shrinkage_lda",
            per_layer_norm_scale=True,
            band_center_offset=band_meta["band_center_offset"],
            cliff_guard_margin=0.06,
            lda_shrinkage=0.15,
            orthogonalize_control=True,
            token_pool="last",
            steering_mode="geodesic",
            gate_tau=0.055,
            router_mode="ml_lgbm",
            router_layer_frac=band_meta["router_layer_frac"],
            ood_threshold=round(float(np.clip(ood_thr, 0.15, 0.85)), 4),
            soft_blend_temp=0.75,
            mezo_steps=0,
            alpha_think=alpha_think,
            alpha_answer=alpha_answer,
            think_ramp_start=think_ramp_start,
            cnp_clamp=cnp_clamp,
        )
        trials.append(rec)
        outcomes.append({
            "arm": arm_name,
            "params": {
                "alpha_think": alpha_think,
                "alpha_answer": alpha_answer,
                "alpha_rel": alpha_rel,
                "think_ramp_start": think_ramp_start,
                "cnp_clamp": cnp_clamp,
            },
            "n_turns": n,
            "stock_mean_tokens": round(stock_total_tokens / float(n), 2),
            "arm_mean_tokens": round(arm_total_tokens / float(n), 2),
            "token_reduction_pct": tok_red_pct,
            "stock_censored": n - stock_non_cens,
            "arm_censored": n - arm_non_cens,
            "rescued_censored": rescued,
            "regressed_censored": regressed_cens,
            "stock_tool_calls": n_stock_tools,
            "arm_tool_calls": arm_has_tool,
            "tool_overlap_rate": round(tool_overlap_rate, 4),
            "stock_score": round(stock_score, 4),
            "arm_score": round(arm_score, 4),
            "degenerated": degenerated,
            "utility": utility,
        })

    return outcomes, trials


def build_training_dataset(
    long_gen_root: Path = DEFAULT_LONG_GEN_ROOT,
    v05_packs_root: Path | None = DEFAULT_V05_PACKS_ROOT,
    hy4_hist_root: Path = DEFAULT_HY4_HIST_ROOT,
) -> dict[str, Any]:
    """Build the combined 10-model Stage A/B/C + 20 HY4-Flash historical dataset."""
    model_dirs = sorted(
        d
        for d in long_gen_root.iterdir()
        if d.is_dir() and (d / "stageC_summary.json").exists()
    )

    profiles_by_model: dict[str, ModelPrefillProfile] = {}
    band_meta_by_model: dict[str, dict[str, Any]] = {}
    outcomes_by_model: dict[str, list[dict[str, Any]]] = {}
    stagec_trials_by_model: dict[str, list[SweepTrialRecord]] = {}
    all_trials: list[SweepTrialRecord] = []

    for mdir in model_dirs:
        manifest_path = (
            (v05_packs_root / mdir.name / "v05_manifest.json")
            if v05_packs_root is not None
            else None
        )
        profile, band_meta = extract_model_profile(mdir, manifest_path)
        outcomes, trials = compute_arm_outcomes(mdir, profile, band_meta)
        profiles_by_model[mdir.name] = profile
        band_meta_by_model[mdir.name] = band_meta
        outcomes_by_model[mdir.name] = outcomes
        stagec_trials_by_model[mdir.name] = trials
        all_trials.extend(trials)

    hy4_summaries, hy4_records = load_all_hy4flash_experiments(hy4_hist_root)
    all_trials.extend(hy4_records)

    return {
        "model_ids": [d.name for d in model_dirs],
        "profiles_by_model": profiles_by_model,
        "band_meta_by_model": band_meta_by_model,
        "outcomes_by_model": outcomes_by_model,
        "stagec_trials_by_model": stagec_trials_by_model,
        "hy4_summaries": hy4_summaries,
        "hy4_records": hy4_records,
        "all_trials": all_trials,
    }


def _encode_record(t: SweepTrialRecord) -> np.ndarray:
    return _encode_trial(
        t.profile,
        t.alpha_rel,
        t.window_frac,
        t.weighting,
        t.prefill_kl,
        method=t.method,
        per_layer_norm_scale=t.per_layer_norm_scale,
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


def run_lomo_evaluation(
    dataset: dict[str, Any],
    *,
    n_ensemble: int = 7,
    kappa: float = 0.75,
    objective_mode: str = "within_model_rank",
    seed: int = 42,
) -> tuple[LightGBMAutoOptimizer, dict[str, Any]]:
    """Fit full Cross-Model LightGBM v3 optimizer & run strict Leave-One-Model-Out CV."""
    all_trials: list[SweepTrialRecord] = dataset["all_trials"]
    opt = LightGBMAutoOptimizer(
        trials=all_trials,
        n_ensemble=n_ensemble,
        kappa=kappa,
        objective_mode=objective_mode,
    )
    backend = opt.fit(seed=seed)

    # Built-in LOMO-CV across all models (10 Stage C models + HY4-Flash)
    lomo_all = opt.evaluate_lomo_cv(seed=seed)

    # Detailed leak-free LOMO-CV table across the 10 Stage C models
    comparison_rows: list[dict[str, Any]] = []
    stagec_r1: list[float] = []
    stagec_r2: list[float] = []
    top1_hits = 0
    top2_hits = 0

    for model_id in dataset["model_ids"]:
        hold_trials = dataset["stagec_trials_by_model"][model_id]
        hold_outcomes = dataset["outcomes_by_model"][model_id]
        train_trials = [t for t in all_trials if t.profile.model_id != model_id]

        sub = LightGBMAutoOptimizer(
            trials=train_trials,
            n_ensemble=n_ensemble,
            kappa=0.0,
            objective_mode=objective_mode,
        )
        sub.fit(seed=seed)

        X_hold = np.stack([_encode_record(t) for t in hold_trials], axis=0)
        preds, stds = sub._predict_ensemble(X_hold)
        pred_order = np.argsort(preds)[::-1]

        true_utils = [o["utility"] for o in hold_outcomes]
        emp_best_idx = int(np.argmax(true_utils))
        pred_best_idx = int(pred_order[0])
        pred_second_idx = int(pred_order[1]) if len(pred_order) > 1 else pred_best_idx

        emp_win = hold_outcomes[emp_best_idx]
        pred_win = hold_outcomes[pred_best_idx]
        pred_second = hold_outcomes[pred_second_idx]

        best_true = float(emp_win["utility"])
        reg1 = max(0.0, best_true - float(pred_win["utility"]))
        reg2 = max(
            0.0,
            best_true - max(float(pred_win["utility"]), float(pred_second["utility"])),
        )
        stagec_r1.append(reg1)
        stagec_r2.append(reg2)
        if pred_best_idx == emp_best_idx:
            top1_hits += 1
        if emp_best_idx in (pred_best_idx, pred_second_idx):
            top2_hits += 1

        # Zero-shot Phase-Split continuous suggestion for this held-out model
        zs_sug = sub.suggest_v06_phase_split(
            dataset["profiles_by_model"][model_id], n_candidates=256, top_k=1, seed=seed
        )[0]

        comparison_rows.append({
            "model_id": model_id,
            "pred_best_arm": pred_win["arm"],
            "pred_best_params": pred_win["params"],
            "pred_best_utility": round(float(pred_win["utility"]), 4),
            "pred_score_mean": round(float(preds[pred_best_idx]), 4),
            "pred_score_std": round(float(stds[pred_best_idx]), 4),
            "pred_second_arm": pred_second["arm"],
            "empirical_winner_arm": emp_win["arm"],
            "empirical_winner_params": emp_win["params"],
            "empirical_winner_utility": round(best_true, 4),
            "empirical_winner_tok_red_pct": emp_win["token_reduction_pct"],
            "empirical_winner_rescued": emp_win["rescued_censored"],
            "empirical_winner_tool_ov": emp_win["tool_overlap_rate"],
            "top1_match": pred_best_idx == emp_best_idx,
            "top2_match": emp_best_idx in (pred_best_idx, pred_second_idx),
            "top1_regret": round(reg1, 4),
            "top2_regret": round(reg2, 4),
            "zero_shot_v06_suggestion": {
                "alpha_think": zs_sug.alpha_think,
                "alpha_answer": zs_sug.alpha_answer,
                "think_ramp_start": zs_sug.think_ramp_start,
                "cnp_clamp": zs_sug.cnp_clamp,
                "window_width": zs_sug.window_width,
            },
        })

    n_stagec = len(comparison_rows)
    report: dict[str, Any] = {
        "schema": "opencast.lgbm_v3_meta_lomo_report.v1",
        "backend": backend,
        "objective_mode": objective_mode,
        "n_ensemble": n_ensemble,
        "seed": seed,
        "dataset_summary": {
            "n_stagec_models": n_stagec,
            "n_stagec_trials": sum(len(v) for v in dataset["stagec_trials_by_model"].values()),
            "n_hy4flash_trials": len(dataset["hy4_records"]),
            "total_trials": len(all_trials),
            "hy4flash_best_experiment": (
                max(dataset["hy4_summaries"], key=lambda s: s.pareto_score).name
                if dataset["hy4_summaries"]
                else ""
            ),
            "hy4flash_answer_phase_metadata": [
                {
                    "name": s.name,
                    "alpha_think": r.alpha_think,
                    "alpha_answer": r.alpha_answer,
                    "cnp_clamp": r.cnp_clamp,
                    "median_target_cos": s.median_target_cos,
                    "pareto_score": s.pareto_score,
                }
                for s, r in zip(dataset["hy4_summaries"], dataset["hy4_records"])
            ],
        },
        "lomo_cv_all_models": lomo_all,
        "lomo_cv_stagec_10models": {
            "n_models": n_stagec,
            "mean_top1_regret": round(float(np.mean(stagec_r1)), 4) if stagec_r1 else 0.0,
            "mean_top2_regret": round(float(np.mean(stagec_r2)), 4) if stagec_r2 else 0.0,
            "top1_exact_match_rate": round(top1_hits / float(max(1, n_stagec)), 4),
            "top2_hit_rate": round(top2_hits / float(max(1, n_stagec)), 4),
            "top1_hits": top1_hits,
            "top2_hits": top2_hits,
            "comparison_table": comparison_rows,
        },
        "per_model_profiles": {
            mid: asdict(prof) for mid, prof in dataset["profiles_by_model"].items()
        },
        "per_model_arm_outcomes": dataset["outcomes_by_model"],
    }
    return opt, report


def format_comparison_table(rows: list[dict[str, Any]]) -> str:
    """Format a clean Markdown comparison table: predicted vs empirical Stage C winner."""
    header = (
        "| Held-Out Model | Pred Best Arm (`a_t`/`a_a`) | Empirical Winner (`a_t`/`a_a`) "
        "| Pred Util | Emp Util | Top-1 Regret | Top-2 Regret | Hit |"
    )
    sep = (
        "| --- | --- | --- | ---: | ---: | ---: | ---: | :---: |"
    )
    lines = [header, sep]
    for r in rows:
        pp = r["pred_best_params"]
        ep = r["empirical_winner_params"]
        hit = "Top-1" if r["top1_match"] else ("Top-2" if r["top2_match"] else "Miss")
        lines.append(
            f"| `{r['model_id']}` "
            f"| `{r['pred_best_arm']}` ({pp['alpha_think']:.3f}/{pp['alpha_answer']:.3f}) "
            f"| `{r['empirical_winner_arm']}` ({ep['alpha_think']:.3f}/{ep['alpha_answer']:.3f}) "
            f"| {r['pred_best_utility']:+.4f} "
            f"| {r['empirical_winner_utility']:+.4f} "
            f"| {r['top1_regret']:.4f} "
            f"| {r['top2_regret']:.4f} "
            f"| {hit} |"
        )
    return "\n".join(lines)


def render_markdown_report(report: dict[str, Any]) -> str:
    ds = report["dataset_summary"]
    all_cv = report["lomo_cv_all_models"]
    sc_cv = report["lomo_cv_stagec_10models"]
    table = format_comparison_table(sc_cv["comparison_table"])
    lines = [
        "# Cross-Model LightGBM v3 Meta-Optimizer — LOMO-CV Report",
        "",
        f"- **Backend**: `{report['backend']}` (`objective_mode={report['objective_mode']}`, `n_ensemble={report['n_ensemble']}`, `seed={report['seed']}`)",
        f"- **Dataset**: {ds['n_stagec_models']} Stage A/B/C models ({ds['n_stagec_trials']} arm trials) + {ds['n_hy4flash_trials']} historical HY4-Flash CAST v3 trials = **{ds['total_trials']} total trials**",
        f"- **All-Model LOMO-CV ({all_cv['n_models']} models)**: mean Top-1 regret = **{all_cv['mean_top1_regret']:.4f}**, mean Top-2 regret = **{all_cv['mean_top2_regret']:.4f}**",
        f"- **10-Model Stage C LOMO-CV**: mean Top-1 regret = **{sc_cv['mean_top1_regret']:.4f}**, mean Top-2 regret = **{sc_cv['mean_top2_regret']:.4f}**, Top-1 match = **{sc_cv['top1_hits']}/{sc_cv['n_models']}**, Top-2 hit = **{sc_cv['top2_hits']}/{sc_cv['n_models']}**",
        "",
        "## Held-Out Model Comparison: Predicted Best Arm vs Empirical Stage C Winner",
        "",
        table,
        "",
        "## Zero-Shot Phase-Split v0.6 Suggestions (Per Held-Out Model)",
        "",
        "| Held-Out Model | `alpha_think` | `alpha_answer` | `think_ramp_start` | `cnp_clamp` | `window_width` |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in sc_cv["comparison_table"]:
        z = r["zero_shot_v06_suggestion"]
        lines.append(
            f"| `{r['model_id']}` | {z['alpha_think']:.4f} | {z['alpha_answer']:.4f} "
            f"| {z['think_ramp_start']} | {z['cnp_clamp']:.3f} | {z['window_width']} |"
        )
    lines.append("")
    return "\n".join(lines)


def save_artifacts(
    out_dir: Path,
    optimizer: LightGBMAutoOptimizer,
    report: dict[str, Any],
) -> dict[str, Path]:
    """Persist trained meta-optimizer DB and LOMO-CV JSON/Markdown reports."""
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = optimizer.save_db(out_dir / "lgbm_v3_meta_db.jsonl")
    json_path = out_dir / "lomo_cv_report.json"
    md_path = out_dir / "lomo_cv_report.md"

    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    return {
        "db_path": db_path,
        "report_json": json_path,
        "report_md": md_path,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train & LOMO-CV validate Cross-Model LightGBM v3 Meta-Optimizer."
    )
    parser.add_argument("--long-gen-root", type=Path, default=DEFAULT_LONG_GEN_ROOT)
    parser.add_argument("--v05-packs-root", type=Path, default=DEFAULT_V05_PACKS_ROOT)
    parser.add_argument("--hy4-hist-root", type=Path, default=DEFAULT_HY4_HIST_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--n-ensemble", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--objective-mode",
        type=str,
        default="within_model_rank",
        choices=["within_model_rank", "lambdarank", "regression"],
    )
    args = parser.parse_args(argv)

    dataset = build_training_dataset(
        long_gen_root=args.long_gen_root,
        v05_packs_root=args.v05_packs_root if args.v05_packs_root.exists() else None,
        hy4_hist_root=args.hy4_hist_root,
    )
    optimizer, report = run_lomo_evaluation(
        dataset,
        n_ensemble=args.n_ensemble,
        objective_mode=args.objective_mode,
        seed=args.seed,
    )
    paths = save_artifacts(args.out_dir, optimizer, report)

    print(render_markdown_report(report))
    print(f"Saved DB:          {paths['db_path']}")
    print(f"Saved JSON report: {paths['report_json']}")
    print(f"Saved MD report:   {paths['report_md']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
