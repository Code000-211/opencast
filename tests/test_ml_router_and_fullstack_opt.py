"""Tests for 8-vector multi-label dataset, LightGBM ML Router (with C++17 parity),
Full-Stack LightGBM Optimizer v2, and Phase-B C++17 Radiance steering geometry ops.
"""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import numpy as np

from opencast.optimize.lgbm_optimizer import LightGBMAutoOptimizer, SweepTrialRecord
from opencast.optimize.meta_calibrator import ModelPrefillProfile
from opencast.router.dataset import (
    EXTENDED_8_ROUTES,
    generate_multilabel_dataset,
    get_8v_contrastive_pairs,
)
from opencast.router.ml_router import (
    LightGBMMultiLabelRouter,
    blend_vectors,
    lowdin_orthogonalize,
    train_ml_router,
)


def test_8vector_dataset_and_contrastive_pairs():
    ds = generate_multilabel_dataset(EXTENDED_8_ROUTES)
    assert len(ds) >= 350
    cats = {ex.category for ex in ds}
    assert {"single", "hybrid", "long_context", "bypass_ood"}.issubset(cats)

    # Every axis has single-label and multi-label hybrid examples
    Y = np.array([ex.labels for ex in ds], dtype=np.float64)
    assert Y.shape[1] == 8
    assert np.all(np.sum(Y, axis=0) >= 20)
    assert np.any(np.sum(Y, axis=1) == 3)  # 3-vector blending examples present
    assert np.any(np.sum(Y, axis=1) == 0)  # clean bypass examples present

    pairs = get_8v_contrastive_pairs()
    assert tuple(pairs.keys()) == EXTENDED_8_ROUTES
    for r in EXTENDED_8_ROUTES:
        assert len(pairs[r]) == 12


def test_ml_router_8v_blending_lowdin_and_cpp17_parity(tmp_path: Path):
    rng = np.random.default_rng(7)
    D = 64
    R = 8
    # Create 8 well-separated orthogonal concept directions in R^64
    Q, _ = np.linalg.qr(rng.standard_normal((D, R)))
    axes = Q.T  # [8, D]

    X_list = []
    Y_list = []
    # Single-axis + 2-axis + 3-axis blends + bypass
    for _ in range(260):
        mode = int(rng.integers(0, 4))
        y = np.zeros(R, dtype=np.float64)
        h = rng.standard_normal(D) * 0.15
        if mode == 1:
            idx = int(rng.integers(0, R))
            y[idx] = 1.0
            h += 2.5 * axes[idx]
        elif mode == 2:
            idxs = rng.choice(R, size=2, replace=False)
            y[idxs] = 1.0
            h += 2.2 * (axes[idxs[0]] + axes[idxs[1]])
        elif mode == 3:
            idxs = rng.choice(R, size=3, replace=False)
            y[idxs] = 1.0
            h += 2.0 * (axes[idxs[0]] + axes[idxs[1]] + axes[idxs[2]])
        X_list.append(h * 10.0)
        Y_list.append(y)

    X = np.stack(X_list, axis=0)
    Y = np.stack(Y_list, axis=0)

    router = train_ml_router(X, Y, route_names=EXTENDED_8_ROUTES, router_layers=[18, 24], d_pca=16, seed=42)
    assert router.metrics is not None
    assert router.metrics.val_macro_f1 >= 0.85

    # Verify multi-label blending on a 3-axis hybrid state (code_rigor + concise_direct + structured_format)
    h_blend = (2.5 * (axes[1] + axes[3] + axes[6]) + rng.standard_normal(D) * 0.05) * 10.0
    dec = router.predict_blend(h_blend)
    assert not dec.is_bypass
    assert dec.active_count >= 2
    assert dec.weights["code_rigor"] > 0.45
    assert dec.weights["concise_direct"] > 0.45
    assert dec.weights["structured_format"] > 0.45

    # Verify OOD gate triggers bypass on extreme out-of-distribution norm/direction
    h_ood = np.ones(D) * 1e9
    dec_ood = router.predict_blend(h_ood)
    assert dec_ood.is_bypass
    assert dec_ood.active_count == 0

    # Verify save/load roundtrip
    router.save(tmp_path / "router_pack")
    loaded = LightGBMMultiLabelRouter.load(tmp_path / "router_pack")
    dec2 = loaded.predict_blend(h_blend)
    assert dec2.weights == dec.weights

    # Verify Löwdin orthogonalization & energy-capped blending across 8 vectors
    raw_vecs = {r: rng.standard_normal(D).astype(np.float32) for r in EXTENDED_8_ROUTES}
    orth = lowdin_orthogonalize(raw_vecs)
    mat = np.stack([orth[r] for r in EXTENDED_8_ROUTES], axis=1)
    gram = mat.T @ mat
    assert np.allclose(gram, np.eye(R), atol=1e-4)

    layer_vecs = {r: {20: raw_vecs[r]} for r in EXTENDED_8_ROUTES}
    blended = blend_vectors(dec.weights, layer_vecs, alpha_max=1.0, orthogonalize=True)
    assert 20 in blended
    assert np.isfinite(blended[20]).all()

    # Verify zero-dependency C++17 header compiles and matches Python probabilities (< 1e-4)
    hdr = router.export_cpp_header(tmp_path / "ml_router_gbdt.h")
    if shutil.which("g++"):
        feat = router._featurize(h_blend)
        py_probs = router.predict_raw_probs(h_blend)
        feat_str = ", ".join(f"{float(v):.8f}f" for v in feat)
        cpp_src = tmp_path / "test_router.cpp"
        cpp_src.write_text(
            f'#include "{hdr.name}"\n'
            '#include <cstdio>\n'
            'int main() {\n'
            f'  float feat[] = {{{feat_str}}};\n'
            '  float w[opencast_ml_router::kNumRoutes];\n'
            '  int act = opencast_ml_router::predict_blend(feat, w);\n'
            '  std::printf("%d", act);\n'
            '  for (int i = 0; i < opencast_ml_router::kNumRoutes; ++i) std::printf(" %.6f", w[i]);\n'
            '  std::printf("\\n");\n'
            '  return 0;\n'
            '}\n',
            encoding="utf-8",
        )
        exe = tmp_path / "test_router"
        subprocess.check_call(["g++", "-std=c++17", "-O2", "-I", str(tmp_path), str(cpp_src), "-o", str(exe)])
        out = subprocess.check_output([str(exe)], text=True).strip().split()
        cpp_w = np.array([float(x) for x in out[1:]], dtype=np.float64)
        py_w = np.array([p if p >= router.threshold else 0.0 for p in py_probs], dtype=np.float64)
        assert np.allclose(cpp_w, py_w, atol=1e-4)


def test_fullstack_lgbm_optimizer_v2_and_db_compat(tmp_path: Path):
    opt = LightGBMAutoOptimizer()
    prof = ModelPrefillProfile(
        model_id="test/ling-3.0-tiny-iq8r",
        num_layers=32,
        hidden_dim=2048,
        median_h_norm=24.5,
        norm_style="pre_norm",
        peak_snr=0.78,
        cliff_frac=0.84,
    )
    opt.add_trial(SweepTrialRecord(
        profile=prof,
        alpha_rel=0.033,
        window_frac=0.133,
        weighting="uniform",
        prefill_kl=0.14,
        pareto_score=1.18,
        passed_control_gate=True,
        method="shrinkage_lda",
        per_layer_norm_scale=True,
        band_center_offset=-0.05,
        cliff_guard_margin=0.08,
        lda_shrinkage=0.15,
        orthogonalize_control=True,
        token_pool="mean_last4",
        steering_mode="geodesic",
        gate_tau=0.15,
        router_mode="ml_lgbm",
        router_layer_frac=0.40,
        ood_threshold=0.45,
        soft_blend_temp=1.0,
        mezo_steps=8,
    ))
    opt.fit()

    # Full-stack suggestion searches all 16 parameters including Phase B
    sugs = opt.suggest_fullstack(prof, n_candidates=256, top_k=5, include_phase_b=True, seed=123)
    assert len(sugs) == 5
    assert all(s.router_mode in ("linear_probe", "multilayer_fusion", "neural_multiview", "ml_lgbm") for s in sugs)
    assert all(s.steering_mode in ("additive", "geodesic", "directional_ablation") for s in sugs)

    # Save & reload preserves all v2 fields
    db_path = tmp_path / "v2_db.jsonl"
    opt.save_db(db_path)
    reloaded = LightGBMAutoOptimizer.load_db(db_path)
    assert reloaded.trials[-1].steering_mode == "geodesic"
    assert reloaded.trials[-1].mezo_steps == 8
    assert reloaded.trials[-1].router_mode == "ml_lgbm"


def test_radiance_steer_ops_cpp17(tmp_path: Path):
    if not shutil.which("g++"):
        return
    hdr_dir = Path(__file__).resolve().parent.parent / "opencast" / "runtime"
    cpp_src = tmp_path / "test_steer_ops.cpp"
    cpp_src.write_text(
        '#include "radiance_steer_ops.h"\n'
        '#include <cmath>\n'
        '#include <cstdio>\n'
        'int main() {\n'
        '  float u[4] = {1.0f, 0.0f, 0.0f, 0.0f};\n'
        '  // 1. Geodesic preserves exact L2 norm\n'
        '  float h1[4] = {1.0f, 2.0f, 3.0f, 4.0f};\n'
        '  float n0 = std::sqrt(h1[0]*h1[0]+h1[1]*h1[1]+h1[2]*h1[2]+h1[3]*h1[3]);\n'
        '  opencast_steer::SteerConfig cg{opencast_steer::SteerMode::kGeodesic, 0.0f, 8.0f};\n'
        '  opencast_steer::apply_steer_row(h1, u, 4, 0.25f, cg);\n'
        '  float n1 = std::sqrt(h1[0]*h1[0]+h1[1]*h1[1]+h1[2]*h1[2]+h1[3]*h1[3]);\n'
        '  // 2. Directional ablation zeroes component along u when scale=1.0\n'
        '  float h2[4] = {3.5f, 1.0f, -2.0f, 0.5f};\n'
        '  opencast_steer::SteerConfig ca{opencast_steer::SteerMode::kDirectionalAblation, 0.0f, 8.0f};\n'
        '  opencast_steer::apply_steer_row(h2, u, 4, 1.0f, ca);\n'
        '  std::printf("%.6f %.6f\\n", std::fabs(n1 - n0), std::fabs(h2[0]));\n'
        '  return 0;\n'
        '}\n',
        encoding="utf-8",
    )
    exe = tmp_path / "test_steer_ops"
    subprocess.check_call(["g++", "-std=c++17", "-O2", "-I", str(hdr_dir), str(cpp_src), "-o", str(exe)])
    out = subprocess.check_output([str(exe)], text=True).strip().split()
    assert float(out[0]) < 1e-5
    assert float(out[1]) < 1e-5


def test_compute_steering_utility_stock_relative():
    from opencast.optimize.scorers import compute_steering_utility

    stock = {
        "math_pass": 4, "math_total": 6, "math_toks": 10000,
        "code_pass": 2, "code_total": 3, "code_toks": 3000,
        "prose_stop": 1, "prose_total": 3, "prose_qual": 0.95,
        "ctrl_pass": 3, "ctrl_total": 3,
        "degen_rate": 0.08, "trunc_rate": 0.25,
    }
    # Stock vs Stock must be exact 0.0 (minus its own degen_rate baseline check)
    u_better = compute_steering_utility({
        **stock, "math_pass": 6, "math_toks": 5500, "code_pass": 3, "code_toks": 1800,
        "prose_stop": 2, "degen_rate": 0.0, "trunc_rate": 0.08,
    }, stock)
    u_ctrl_drop = compute_steering_utility({**stock, "ctrl_pass": 2, "degen_rate": 0.0}, stock)
    u_degen = compute_steering_utility({**stock, "degen_rate": 0.50}, stock)
    assert u_better["utility"] > 0.25
    assert u_ctrl_drop["utility"] < 0.0
    assert u_degen["utility"] < u_ctrl_drop["utility"]


def test_physical_prefill_features_ranking_and_heldout_verifiers():
    from opencast.optimize.meta_calibrator import compute_physical_prefill_features
    from opencast.optimize.heldout_eval import verify_structured_probe, verify_factual_probe

    rng = np.random.default_rng(11)
    layers = {l: rng.standard_normal((24, 32)) * (1.0 + 0.2 * l) for l in range(12)}
    pf = compute_physical_prefill_features(layers, stock_trunc_rate=0.25)
    assert pf["h_norm_growth_ratio"] > 1.5
    assert 0.0 < pf["effective_rank_ratio"] <= 1.0
    assert pf["stock_trunc_rate"] == 0.25

    opt = LightGBMAutoOptimizer(objective_mode="within_model_rank")
    opt.fit()
    assert len(opt._models) == opt.n_ensemble

    assert verify_structured_probe('{"language": "Python", "typed": "dynamic", "year": 1991}', "json_keys:language,typed,year")
    assert verify_structured_probe("| A | B |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |\n| 5 | 6 |", "md_table_rows:3")
    assert verify_factual_probe("IPv4 uses 32 bits and IPv6 uses 128 bits.", ["32", "128"])
