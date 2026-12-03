"""Unit tests for OpenCAST v0.4 ML Upgrades (#1 Bandit/GRPO, #2 Discovery, #3 Continual, #4 TTC Pruner + C++ Header, #5 Meta-Calibrator)."""
from __future__ import annotations

from pathlib import Path
import subprocess
import numpy as np

from opencast.extract.discovery import discover_contrastive_concepts, export_discovered_concept_gguf
from opencast.io.cast4 import load_cast4_bundle
from opencast.optimize.bandit_gate import optimize_gate_grpo_bandit
from opencast.optimize.continual import TraceBuffer, run_continual_refit
from opencast.optimize.meta_calibrator import CrossModelMetaCalibrator, ModelPrefillProfile
from opencast.optimize.value_head import train_value_head
from opencast.router.dataset import CANONICAL_ROUTES
from opencast.router.neural_gate import train_neural_gate
from opencast.runtime.ttc_pruner import BranchState, LearnedTTCPruner


def test_v4_1_bandit_grpo_optimizes_gate_from_scalar_reward():
    rng = np.random.default_rng(10)
    D = 32
    Q, _ = np.linalg.qr(rng.standard_normal((D, 3)))
    factors = Q.T

    # Start from a poorly-initialized gate (wrong labels on purpose)
    N = 24
    X = np.stack([factors[i % 3] * 3.0 + rng.standard_normal(D) * 0.1 for i in range(N)], axis=0)
    wrong_Y = np.full((N, 3), 0.5)
    init_gate = train_neural_gate(X, wrong_Y, list(CANONICAL_ROUTES), router_layer=27, d_pca=8, hidden_dim_mlp=16, epochs=5, seed=1)

    # Scalar outcome reward prefers hybrid [1, 1, 0] for cluster 0, [0, 1, 1] for cluster 1, [0, 0, 0] for cluster 2
    targets = [[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 0.0]]

    def reward_fn(idx: int, w: dict[str, float]) -> float:
        t = targets[idx % 3]
        pred = [w[r] for r in CANONICAL_ROUTES]
        return -float(np.mean((np.array(pred) - np.array(t)) ** 2))

    res = optimize_gate_grpo_bandit(
        init_gate, [X[i] for i in range(N)], reward_fn, steps=35, group_size=6, explore_sigma=0.7, lr=0.04, seed=42
    )
    assert res.best_mean_reward > res.initial_mean_reward + 0.10, f"Bandit did not improve: {res.initial_mean_reward} -> {res.best_mean_reward}"
    assert res.gate is not None


def test_v4_2_top_k_sparse_concept_discovery_and_export(tmp_path: Path):
    rng = np.random.default_rng(22)
    D = 64
    latent = rng.standard_normal(D); latent /= np.linalg.norm(latent)
    X_good = latent[None, :] * 4.0 + rng.standard_normal((30, D)) * 0.6
    X_bad = -latent[None, :] * 4.0 + rng.standard_normal((30, D)) * 0.6

    concepts = discover_contrastive_concepts(X_good, X_bad, n_atoms=8, top_k=2, steps=60, seed=42)
    assert len(concepts) == 8
    assert concepts[0].auroc >= 0.95
    assert concepts[0].cohens_d > 2.0

    sha, gguf_p = export_discovered_concept_gguf({28: concepts[0]}, tmp_path / "discovered.gguf", arch="gemma4", scale=8.0)
    assert len(sha) == 64
    b = load_cast4_bundle(gguf_p, verify_security=True)
    assert 28 in b.vectors


def test_v4_3_continual_trace_buffer_and_regression_guard(tmp_path: Path):
    rng = np.random.default_rng(33)
    D = 48
    sig = rng.standard_normal(D); sig /= np.linalg.norm(sig)
    buf = TraceBuffer(tmp_path / "buf")
    active = tmp_path / "active"

    for i in range(15):
        buf.append(sig * 4.0 + rng.standard_normal(D) * 0.4, success=True, prompt_id=f"ok_{i}", tokens=300)
        buf.append(-sig * 4.0 + rng.standard_normal(D) * 0.4, success=False, prompt_id=f"bad_{i}", tokens=2048)

    rep1 = run_continual_refit(buf, active, probe_layer=33, export_gguf_arch="gemma4")
    assert rep1.promoted is True and rep1.new_auroc >= 0.95
    assert (active / "gemma4-value-head.gguf").exists()

    # Now poison buffer with contradictory random labels -> regression guard must block promotion!
    buf_bad = TraceBuffer(tmp_path / "buf_bad")
    for i in range(24):
        buf_bad.append(rng.standard_normal(D), success=(i % 2 == 0))
    rep2 = run_continual_refit(buf_bad, active, probe_layer=33)
    assert rep2.promoted is False and "regression_guard_blocked" in rep2.reason


def test_v4_4_learned_ttc_pruner_and_cpp_header_parity(tmp_path: Path):
    rng = np.random.default_rng(44)
    D = 32
    sig = rng.standard_normal(D); sig /= np.linalg.norm(sig)
    X = np.concatenate([sig[None, :] * 4.0 + rng.standard_normal((24, D)) * 0.4,
                        -sig[None, :] * 4.0 + rng.standard_normal((24, D)) * 0.4], axis=0)
    y = np.array([1.0] * 24 + [0.0] * 24)
    vh = train_value_head(X, y, probe_layer=33, d_pca=8, hidden_dim=16, epochs=200)

    pruner = LearnedTTCPruner(vh, tau_prune=0.25, peer_margin=0.35, min_alive=1, max_tokens_budget=2048)
    branches = [
        BranchState(branch_id=0, tokens_generated=128),
        BranchState(branch_id=1, tokens_generated=128),
        BranchState(branch_id=2, tokens_generated=128),
    ]
    h_map = {
        0: sig * 4.0,   # strong
        1: -sig * 4.0,  # failing
        2: -sig * 3.5,  # failing
    }
    dec = pruner.evaluate_checkpoint(branches, h_map)
    assert dec.kept_ids == [0]
    assert set(dec.pruned_ids) == {1, 2}
    assert dec.fork_parent_id == 0
    assert dec.estimated_tokens_saved == 2 * (2048 - 128)

    # Verify C++17 header compiles and matches Python predict() to < 1e-5!
    hdr = Path("/root/.gemini/antigravity-cli/scratch/opencast/opencast/export/value_head_cpp.h")
    test_vec = (sig * 2.5 + rng.standard_normal(D) * 0.3).astype(np.float32)
    py_score = float(vh.predict(test_vec))

    def _cpp_arr(a: np.ndarray) -> str:
        return ", ".join(f"{float(x):.8f}f" for x in a.ravel())

    cpp_src = tmp_path / "test_vh.cpp"
    cpp_src.write_text(f"""
#include <cstdio>
#include "{hdr}"
int main() {{
    opencast::ValueHeadWeights vh;
    vh.hidden_dim = {D};
    vh.d_pca = {vh.d_pca};
    vh.mlp_hidden = {vh.hidden_dim};
    vh.pca_mean = {{{_cpp_arr(vh.pca_mean)}}};
    vh.pca_proj = {{{_cpp_arr(vh.pca_proj)}}};
    vh.w1 = {{{_cpp_arr(vh.w1)}}};
    vh.b1 = {{{_cpp_arr(vh.b1)}}};
    vh.w2 = {{{_cpp_arr(vh.w2)}}};
    vh.b2 = {float(vh.b2.ravel()[0]):.8f}f;
    float h[{D}] = {{{_cpp_arr(test_vec)}}};
    printf("%.7f\\n", opencast::predict_value_score(vh, h));
    return 0;
}}
""")
    bin_p = tmp_path / "test_vh"
    c_res = subprocess.run(["g++", "-std=c++17", "-O2", str(cpp_src), "-o", str(bin_p)], capture_output=True, text=True)
    assert c_res.returncode == 0, f"C++ compile failed: {c_res.stderr}"
    r_res = subprocess.run([str(bin_p)], capture_output=True, text=True, check=True)
    cpp_score = float(r_res.stdout.strip())
    assert abs(cpp_score - py_score) < 1e-5, f"C++/Python mismatch: {cpp_score} vs {py_score}"


def test_v4_5_cross_model_meta_calibrator(tmp_path: Path):
    meta = CrossModelMetaCalibrator()
    # Predict for an unseen 80L Llama-70B-like pre-norm model
    pred_70b = meta.predict(ModelPrefillProfile(
        model_id="meta-llama/Llama-3.3-70B-Instruct",
        num_layers=80, hidden_dim=8192, median_h_norm=70.0, norm_style="pre_norm", peak_snr=0.75,
    ))
    assert 0.02 <= pred_70b.alpha_rel <= 0.05
    assert 1.5 <= pred_70b.predicted_scale <= 3.5
    assert 8 <= pred_70b.window_width <= 12
    assert 35 <= pred_70b.router_layer <= 45

    db_p = meta.save(tmp_path / "meta_db.json")
    loaded = CrossModelMetaCalibrator.load(db_p)
    assert len(loaded.observations) == len(meta.observations)


def test_v4_6_lgbm_hybrid_value_head_and_cpp_tree_parity(tmp_path: Path):
    from opencast.optimize.lgbm_value_head import (
        LightGBMValueHead,
        compute_text_telemetry,
        train_lgbm_value_head,
    )

    rng = np.random.default_rng(77)
    D = 32
    sig = rng.standard_normal(D); sig /= np.linalg.norm(sig)
    X_pos = sig[None, :] * 3.0 + rng.standard_normal((24, D)) * 0.5
    X_neg = -sig[None, :] * 3.0 + rng.standard_normal((24, D)) * 0.5
    X = np.concatenate([X_pos, X_neg], axis=0)
    T_pos = np.stack([compute_text_telemetry("Compute 2^4 * 3^3 cleanly. \\boxed{42}", X_pos[i], 120) for i in range(24)])
    T_neg = np.stack([compute_text_telemetry("wait let me recheck " * 15, X_neg[i], 900) for i in range(24)])
    T = np.concatenate([T_pos, T_neg], axis=0)
    y = np.array([1.0] * 24 + [0.0] * 24)

    vh = train_lgbm_value_head(X, T, y, probe_layer=33, d_pca=8, n_trees=16, max_depth=3, seed=42)
    assert vh.metrics is not None and vh.metrics.val_auroc >= 0.95

    vh.save(tmp_path)
    loaded = LightGBMValueHead.load(tmp_path)
    hdr = tmp_path / "value_gbdt.h"
    assert hdr.exists()

    test_h = (sig * 2.0 + rng.standard_normal(D) * 0.2).astype(np.float32)
    test_t = compute_text_telemetry("Clean derivation step.", test_h, 150).astype(np.float32)
    py_score = loaded.predict(test_h, test_t)

    def _cpp_arr(a: np.ndarray) -> str:
        return ", ".join(f"{float(x):.8f}f" for x in a.ravel())

    cpp_src = tmp_path / "test_gbdt.cpp"
    cpp_src.write_text(f"""
#include <cstdio>
#include "{hdr}"
int main() {{
    float pca_mean[{D}] = {{{_cpp_arr(loaded.pca_mean)}}};
    float pca_proj[{D * loaded.d_pca}] = {{{_cpp_arr(loaded.pca_proj)}}};
    float h[{D}] = {{{_cpp_arr(test_h)}}};
    float tel[5] = {{{_cpp_arr(test_t)}}};
    printf("%.7f\\n", opencast_gbdt::predict_value_gbdt(h, tel, pca_mean, pca_proj));
    return 0;
}}
""")
    bin_p = tmp_path / "test_gbdt"
    c_res = subprocess.run(["g++", "-std=c++17", "-O2", str(cpp_src), "-o", str(bin_p)], capture_output=True, text=True)
    assert c_res.returncode == 0, f"C++ GBDT compile failed: {c_res.stderr}"
    r_res = subprocess.run([str(bin_p)], capture_output=True, text=True, check=True)
    cpp_score = float(r_res.stdout.strip())
    assert abs(cpp_score - py_score) < 1e-5, f"C++ GBDT mismatch: {cpp_score} vs {py_score}"


def test_v4_7_lgbm_surrogate_auto_optimizer(tmp_path: Path):
    from opencast.optimize.lgbm_optimizer import LightGBMAutoOptimizer, SweepTrialRecord

    opt = LightGBMAutoOptimizer()
    backend = opt.fit(seed=42)
    assert backend in ("lightgbm", "numpy_rbf_fallback")

    # Suggest top-3 configs for an unseen Qwen3.6-35B-A3B model
    qwen_prof = ModelPrefillProfile(
        model_id="StillDeadcode/qwen3.6-35b-a3b-fp8",
        num_layers=40, hidden_dim=2048, median_h_norm=85.0, norm_style="pre_norm", peak_snr=0.76,
    )
    sugs = opt.suggest(qwen_prof, top_k=3)
    assert len(sugs) == 3
    assert sugs[0].ucb_score >= sugs[1].ucb_score >= sugs[2].ucb_score
    assert 0.015 <= sugs[0].alpha_rel <= 0.045

    # Online update + JSONL DB roundtrip
    opt.add_trial(SweepTrialRecord(qwen_prof, sugs[0].alpha_rel, sugs[0].window_width / 40.0, sugs[0].weighting, 0.14, 0.88, True))
    db_p = opt.save_db(tmp_path / "trials.jsonl")
    loaded = LightGBMAutoOptimizer.load_db(db_p)
    assert len(loaded.trials) == len(opt.trials)
