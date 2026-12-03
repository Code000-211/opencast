"""Unit tests for JointNeuralVectorBank, JointSPSATrainer, autograd joint trainer, and C++17 parity."""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import numpy as np

from opencast.router.dataset import EXTENDED_8_ROUTES
from opencast.router.joint_trainer import (
    JointNeuralVectorBank,
    JointSPSATrainer,
    init_joint_bank_supervised,
    train_joint_autograd,
)


def test_joint_neural_bank_spsa_and_cpp17_parity(tmp_path: Path):
    rng = np.random.default_rng(42)
    D = 48
    R = 8
    Q, _ = np.linalg.qr(rng.standard_normal((D, R)))
    axes = Q.T

    X_list, Y_list = [], []
    for _ in range(200):
        mode = int(rng.integers(0, 4))
        y = np.zeros(R, dtype=np.float64)
        h = rng.standard_normal(D) * 0.1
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

    bank = init_joint_bank_supervised(X, Y, route_names=EXTENDED_8_ROUTES, router_layer=16, d_pca=16, hidden_dim_mlp=24, seed=42)
    h_mix = (2.5 * (axes[0] + axes[1] + axes[6])) * 10.0
    mix = bank.predict_mix(h_mix)
    assert not mix["is_bypass"]
    assert mix["active_count"] >= 2

    # Joint SPSA optimization should monotonically improve a target utility over router + alpha_r + subspace_mix
    target_alpha = np.array([0.030, 0.015, 0.012, 0.018, 0.020, 0.010, 0.014, 0.016], dtype=np.float64)

    def toy_utility(b: JointNeuralVectorBank) -> float:
        return -float(np.sum((b.alpha_per_route - target_alpha) ** 2)) * 1000.0

    init_u = toy_utility(bank)
    trainer = JointSPSATrainer(bank, lr=0.25, eps=0.12, seed=7)
    bank_opt, best_u = trainer.optimize(toy_utility, n_steps=12)
    assert best_u >= init_u

    # Compose Lowdin-blended layer vectors
    base_vecs = {r: {16: axes[i].astype(np.float32)} for i, r in enumerate(EXTENDED_8_ROUTES)}
    v_by_l, _ = bank_opt.compose_layer_vector(h_mix, base_vecs, h_norm_by_layer={16: 30.0})
    assert 16 in v_by_l and np.isfinite(v_by_l[16]).all()

    # Save / Load roundtrip
    bank_opt.save(tmp_path / "joint_pack")
    loaded = JointNeuralVectorBank.load(tmp_path / "joint_pack")
    assert loaded.predict_mix(h_mix)["eff_alphas"] == bank_opt.predict_mix(h_mix)["eff_alphas"]

    # Zero-dependency C++17 compile & exact parity (< 1e-4)
    hdr = bank_opt.export_cpp_header(tmp_path / "joint_neural_router.h")
    if shutil.which("g++"):
        feat = bank_opt._featurize(h_mix)
        py_eff = np.array([bank_opt.predict_mix(h_mix)["eff_alphas"][r] for r in EXTENDED_8_ROUTES], dtype=np.float64)
        feat_str = ", ".join(f"{float(v):.8f}f" for v in feat)
        cpp = tmp_path / "test_jnr.cpp"
        cpp.write_text(
            f'#include "{hdr.name}"\n'
            '#include <cstdio>\n'
            'int main() {\n'
            f'  float feat[] = {{{feat_str}}};\n'
            '  float out[opencast_joint_router::kNumRoutes];\n'
            '  int act = opencast_joint_router::predict_eff_alphas(feat, out);\n'
            '  std::printf("%d", act);\n'
            '  for (int i = 0; i < opencast_joint_router::kNumRoutes; ++i) std::printf(" %.6f", out[i]);\n'
            '  std::printf("\\n");\n'
            '  return 0;\n'
            '}\n',
            encoding="utf-8",
        )
        exe = tmp_path / "test_jnr"
        subprocess.check_call(["g++", "-std=c++17", "-O2", "-I", str(tmp_path), str(cpp), "-o", str(exe)])
        parts = subprocess.check_output([str(exe)], text=True).strip().split()
        cpp_eff = np.array([float(x) for x in parts[1:]], dtype=np.float64)
        assert np.allclose(cpp_eff, py_eff, atol=1e-4)


def test_train_joint_autograd_or_fallback():
    rng = np.random.default_rng(9)
    X = rng.standard_normal((64, 32)) * 5.0
    Y = (rng.random((64, 8)) > 0.7).astype(np.float64)
    V = rng.standard_normal((8, 32)).astype(np.float32)
    bank, V_out = train_joint_autograd(X, Y, V, route_names=EXTENDED_8_ROUTES, router_layer=10, epochs=15, seed=9)
    assert V_out.shape == (8, 32)
    assert np.isfinite(V_out).all()
    assert len(bank.route_names) == 8
