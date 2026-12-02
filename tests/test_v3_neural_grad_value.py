"""Unit tests for OpenCAST v0.3: Neural Multi-View Router, Dual-Backend optimize-grad, and Value-MLP."""
from __future__ import annotations

from pathlib import Path
import numpy as np

from opencast.io.cast4 import load_cast4_bundle
from opencast.optimize.grad_opt import export_optimized_cast4, optimize_vectors_mezo
from opencast.optimize.value_head import HiddenStateValueMLP, ValueController, train_value_head
from opencast.router.dataset import CANONICAL_ROUTES, generate_multilabel_dataset
from opencast.router.neural_gate import (
    MidDecodeRegateState,
    NeuralGateModel,
    blend_lowdin_capped,
    train_neural_gate,
)


def test_v3_multilabel_dataset_generator():
    ds = generate_multilabel_dataset()
    assert len(ds) == 280
    cats = {e.category for e in ds}
    assert cats == {"single", "hybrid", "long_context", "bypass_ood"}
    # Verify hybrid [1,1,0] and bypass [0,0,0] exist
    assert any(e.labels == [1.0, 1.0, 0.0] for e in ds)
    assert any(e.labels == [0.0, 0.0, 0.0] for e in ds)


def test_v3_neural_gate_multilabel_multiview_and_ema_regate(tmp_path: Path):
    rng = np.random.default_rng(11)
    D = 64
    N = 160
    # 3 orthogonal latent factors for [anti_overthink, code_rigor, anti_slop]
    Q, _ = np.linalg.qr(rng.standard_normal((D, 3)))
    factors = Q.T  # [3, D]

    Y = rng.integers(0, 2, size=(N, 3)).astype(np.float64)
    X = rng.standard_normal((N, D)) * 0.25 + (Y @ factors) * 3.0

    gate = train_neural_gate(X, Y, list(CANONICAL_ROUTES), router_layer=32, d_pca=16, hidden_dim_mlp=32, epochs=220)
    assert gate.metrics is not None
    assert gate.metrics.val_macro_f1 >= 0.90, f"low F1: {gate.metrics}"
    assert gate.metrics.val_bypass_specificity >= 0.85

    # Save/load roundtrip + full-sequence multi-view [T, D] inference
    gate.save(tmp_path)
    loaded = NeuralGateModel.load(tmp_path)
    seq_hybrid = np.repeat((factors[0] + factors[1])[None, :] * 3.0, 12, axis=0) + rng.standard_normal((12, D)) * 0.1
    w_pred = loaded.predict_weights(seq_hybrid)
    assert w_pred["anti_overthink"] >= 0.5 and w_pred["code_rigor"] >= 0.5
    assert w_pred["anti_slop"] < 0.4

    # Energy-capped Löwdin blending respects alpha_max
    blended = blend_lowdin_capped(
        {"anti_overthink": 0.9, "code_rigor": 0.9},
        {"anti_overthink": factors[0] * 10.0, "code_rigor": factors[1] * 10.0},
        alpha_max=10.0,
    )
    assert blended is not None and abs(float(np.linalg.norm(blended)) - 10.0) < 1e-4

    # Hybrid Mid-Decode EMA Re-Gating triggers on </think> and stride
    rg = MidDecodeRegateState(list(CANONICAL_ROUTES), stride=24, ema_eta=0.25)
    rg.latch_prefill({"anti_overthink": 1.0, "code_rigor": 0.0, "anti_slop": 0.0})
    assert rg.should_regate("normal token") is False
    assert rg.should_regate("done </think>") is True
    updated = rg.update_ema({"anti_overthink": 0.0, "code_rigor": 1.0, "anti_slop": 0.0})
    assert updated["anti_overthink"] == 0.75 and updated["code_rigor"] == 0.25


def test_v3_mezo_spsa_subspace_optimizer_and_export(tmp_path: Path):
    rng = np.random.default_rng(7)
    D = 48
    Q, _ = np.linalg.qr(rng.standard_normal((D, 4)))
    U = Q.T  # [4, D]
    target = (U[0] * 2.0 + U[1] * 1.5 - U[2] * 1.0).astype(np.float64)
    init = {25: (U[0] * 2.0).astype(np.float32)}

    def loss_fn(vecs: dict[int, np.ndarray]) -> float:
        diff = vecs[25].astype(np.float64) - target
        return float(np.dot(diff, diff))

    res = optimize_vectors_mezo(
        init, loss_fn, steps=40, lr=0.15, eps=0.05, max_norm_ratio=2.0, subspace_bases={25: U}
    )
    assert res.best_loss < res.initial_loss * 0.35, f"MeZO did not converge: {res.initial_loss} -> {res.best_loss}"

    sha, gguf_p = export_optimized_cast4(res, tmp_path / "mezo.gguf", arch="gemma4")
    assert len(sha) == 64 and gguf_p.exists()
    bundle = load_cast4_bundle(gguf_p, verify_security=True)
    assert 25 in bundle.vectors


def test_v3_value_mlp_and_dual_use_controller(tmp_path: Path):
    rng = np.random.default_rng(21)
    D = 64
    good_dir = rng.standard_normal(D); good_dir /= np.linalg.norm(good_dir)
    X_pos = good_dir[None, :] * 4.0 + rng.standard_normal((40, D)) * 0.5
    X_neg = -good_dir[None, :] * 4.0 + rng.standard_normal((40, D)) * 0.5
    X = np.concatenate([X_pos, X_neg], axis=0)
    y = np.array([1.0] * 40 + [0.0] * 40)

    vh = train_value_head(X, y, probe_layer=28, d_pca=16, hidden_dim=32, epochs=200)
    assert vh.metrics is not None and vh.metrics.val_auroc >= 0.95

    vh.save(tmp_path, export_gguf_arch="gemma4")
    loaded = HiddenStateValueMLP.load(tmp_path)
    assert (tmp_path / "gemma4-value-head.gguf").exists()

    ctrl = ValueController(loaded, tau_steer=0.45, tau_relax=0.75, tau_prune=0.25)
    # Bad state boosts steering > 1.0 and triggers TTC pruning
    mult_bad, v_bad = ctrl.step_steering_multiplier(-good_dir * 4.0)
    assert v_bad < 0.25 and mult_bad > 1.0
    prune_bad, _, _ = ctrl.should_prune(-good_dir * 4.0, peer_scores=[0.9])
    assert prune_bad is True

    # Good state relaxes steering < 1.0 and keeps branch
    ctrl.reset()
    mult_good, v_good = ctrl.step_steering_multiplier(good_dir * 4.0)
    assert v_good > 0.75 and mult_good < 1.0
    prune_good, _, _ = ctrl.should_prune(good_dir * 4.0, peer_scores=[0.9])
    assert prune_good is False
