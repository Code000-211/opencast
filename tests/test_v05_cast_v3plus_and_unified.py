"""Unit tests for OpenCAST v0.5: CAST v3+ (phase-split, delayed ramp, Leaky-PID, Rank-32 OOD),
C++17 header parity, and the unified v0.5 pipeline connecting all 7+3 modules.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import numpy as np

from opencast.export.cast_v3plus import (
    DelayedRampConfig,
    LeakyPIDLoopBreaker,
    Rank32OODGate,
    build_default_phase_route_map,
    export_cast_v3plus_bundle,
)
from opencast.pipeline.unified_v05 import UnifiedV05Config, build_unified_v05_pack
from opencast.router.dataset import EXTENDED_8_ROUTES


def test_cast_v3plus_primitives_and_cpp17_parity(tmp_path: Path):
    rng = np.random.default_rng(7)
    D = 64
    # In-distribution lives in a low-rank 8D subspace
    Q, _ = np.linalg.qr(rng.standard_normal((D, 8)))
    X_in = (rng.standard_normal((120, 8)) @ Q.T) * 10.0 + rng.standard_normal((120, D)) * 0.05
    gate = Rank32OODGate.fit(X_in, rank=8)

    # In-distribution sample -> not OOD
    _, _, is_ood_in = gate.score(X_in[0])
    assert not is_ood_in

    # Orthogonal out-of-distribution vector -> detected as OOD!
    h_ood = rng.standard_normal(D)
    h_ood -= Q @ (Q.T @ h_ood)
    _, _, is_ood_out = gate.score(h_ood * 10.0)
    assert is_ood_out

    ramp = DelayedRampConfig(think_ramp_start=384, think_ramp_end=2048)
    assert ramp.think_multiplier(100) == 0.0
    assert ramp.think_multiplier(384) == 0.0
    assert 0.4 < ramp.think_multiplier(1216) < 0.6
    assert ramp.think_multiplier(2048) == 1.0

    pid = LeakyPIDLoopBreaker()
    b0, ex0 = pid.step(0.1)
    assert b0 == 1.0 and ex0 == 0.0
    for _ in range(6):
        b1, ex1 = pid.step(0.95)
    assert b1 > 1.0 and ex1 > 0.0

    # Export bundle & verify C++17 parity
    vecs = {r: {10: rng.standard_normal(D).astype(np.float32)} for r in EXTENDED_8_ROUTES}
    gguf_p, json_p, hdr_p = export_cast_v3plus_bundle(
        tmp_path / "v3p",
        arch="llama",
        base_model="test/model",
        route_names=list(EXTENDED_8_ROUTES),
        expert_vectors_by_layer=vecs,
        alpha_per_route={r: 0.03 for r in EXTENDED_8_ROUTES},
        router_layer=10,
        ood_gate=gate,
        ramp=ramp,
        pid=LeakyPIDLoopBreaker(),
    )
    assert gguf_p.exists() and json_p.exists() and hdr_p.exists()
    meta = json.loads(json_p.read_text(encoding="utf-8"))
    assert meta["mode"] == "cast"
    assert meta["route_map"]["neutral_strict"] == [-1, -1, -1]
    assert meta["route_map"]["code_rigor"][0] == -1  # prefill off
    assert meta["route_map"]["code_rigor"][1] == 0   # think = anti_overthink

    if shutil.which("g++"):
        cpp = tmp_path / "test_v3p.cpp"
        cpp.write_text(
            f'#include "{hdr_p.name}"\n'
            '#include <cstdio>\n'
            'int main() {\n'
            '  int e_pre = opencast_cast_v3plus::active_expert_for_phase(1, 0);\n'
            '  int e_thk = opencast_cast_v3plus::active_expert_for_phase(1, 1);\n'
            '  int e_ans = opencast_cast_v3plus::active_expert_for_phase(1, 2);\n'
            '  float r_mid = opencast_cast_v3plus::think_ramp_multiplier(1216);\n'
            '  opencast_cast_v3plus::LeakyPidState ps;\n'
            '  float b = 1.0f, ex = 0.0f;\n'
            '  for (int i = 0; i < 6; ++i) ps.step(0.95f, b, ex);\n'
            '  std::printf("%d %d %d %.6f %.6f %.6f\\n", e_pre, e_thk, e_ans, r_mid, b, ex);\n'
            '  return 0;\n'
            '}\n',
            encoding="utf-8",
        )
        exe = tmp_path / "test_v3p"
        subprocess.check_call(["g++", "-std=c++17", "-O2", "-I", str(hdr_p.parent), str(cpp), "-o", str(exe)])
        parts = subprocess.check_output([str(exe)], text=True).strip().split()
        assert int(parts[0]) == -1 and int(parts[1]) == 0 and int(parts[2]) == 1
        assert abs(float(parts[3]) - ramp.think_multiplier(1216)) < 1e-5
        assert abs(float(parts[4]) - b1) < 1e-4
        assert abs(float(parts[5]) - ex1) < 1e-4


def test_unified_v05_end_to_end_pipeline(tmp_path: Path):
    rng = np.random.default_rng(13)
    L, N_tot, D = 16, 140, 48
    # 5 dedicated axes (12 pos + 12 neg each = 24? keep compact: 8+8=16 each => 80 rows) + 60 router rows
    slices = {
        "anti_overthink": (0, 8, 16),
        "code_rigor": (16, 24, 32),
        "anti_slop": (32, 40, 48),
        "structured_format": (48, 56, 64),
        "factual_grounded": (64, 72, 80),
    }
    Q, _ = np.linalg.qr(rng.standard_normal((D, 8)))
    layers = {}
    for l in range(L):
        arr = rng.standard_normal((N_tot, D)).astype(np.float32) * (1.0 + 0.1 * l)
        # Inject clean contrastive signal per axis
        for k, (r, (s0, sm, s1)) in enumerate(slices.items()):
            arr[s0:sm] += 2.5 * Q[:, k].astype(np.float32)
            arr[sm:s1] -= 2.5 * Q[:, k].astype(np.float32)
        layers[l] = arr

    Y_r = (rng.random((N_tot - 80, 8)) > 0.65).astype(np.float64)
    cfg = UnifiedV05Config(model_id="test/v05-model", arch="llama", ood_rank=16, d_pca=12, seed=42)
    res, bank, ml_r, orth_8v = build_unified_v05_pack(
        tmp_path / "v05_pack",
        cfg=cfg,
        layers=layers,
        axis_slices=slices,
        router_start=80,
        router_labels=Y_r,
    )
    assert len(res.fusion_layers) == 3
    assert res.lowdin_orth_err < 1e-4
    for key in ("universal_gguf", "cast_v3plus_gguf", "cast_v3plus_json", "cast_v3plus_cpp", "ml_router_cpp", "joint_router_cpp", "value_head_cpp"):
        assert Path(res.artifacts[key]).exists(), f"Missing artifact: {key}"
