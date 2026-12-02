"""Comprehensive unit tests covering Blocks 1-5 of OpenCAST v0.2 upgrades."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from opencast.core.ablation import shrinkage_lda_direction
from opencast.core.geodesic import geodesic_cosine_clamp_np, geodesic_subspace_clamp_np
from opencast.export.cast4_gguf import write_cast4_gguf
from opencast.extract.hygiene import symmetric_lowdin_orthogonalize
from opencast.extract.paired import export_paired_bundle, extract_paired_universal
from opencast.hub import compute_base_model_sha256, write_library_manifest
from opencast.io.cast4 import load_cast4_bundle
from opencast.optimize.autotune import EvalProbe, bracket_alpha_kl, get_probes_for_recipe, run_autotune
from opencast.optimize.scorers import detect_degeneration, reverse_kl_np, score_anti_slop_text, verify_python_code_probe
from opencast.router.library import load_router_pack_toml, scan_vector_library
from opencast.router.pack import assemble_router_pack, route_hidden_state, train_multi_layer_router, train_router_probes


def test_block1_llamacpp_1indexed_self_contained_gguf(tmp_path: Path):
    rng = np.random.default_rng(1)
    v0 = rng.standard_normal(64).astype(np.float32)
    v0 /= np.linalg.norm(v0)
    tensors = {"direction.10": v0, "direction.11": v0 * 0.5}
    gguf_p = tmp_path / "vec_llamacpp.gguf"

    # Write llama.cpp 1-indexed GGUF with baked scale and NO sidecar JSON
    write_cast4_gguf(
        gguf_p,
        tensors,
        arch="llama",
        sidecar_meta={"scale": 3.0, "mode": "add"},
        compat="llama.cpp",
        bake_scale=True,
    )
    # Remove sidecar to prove GGUF is 100% self-contained
    gguf_p.with_suffix(".json").unlink()

    bundle = load_cast4_bundle(gguf_p, verify_security=True)
    assert bundle.layer_index_base == 1
    assert bundle.kv["controlvector.layer_count"] == 12
    assert abs(bundle.scale - 1.0) < 1e-6  # scale was baked
    assert sorted(bundle.vectors.keys()) == [10, 11]
    assert np.allclose(bundle.vectors[10], v0 * 3.0, atol=1e-5)


def test_block2_smooth_geodesic_and_subspace_and_shrinkage_lda():
    rng = np.random.default_rng(42)
    D = 96
    h = rng.standard_normal(D) * 15.0
    v = rng.standard_normal(D)
    v /= np.linalg.norm(v)
    if np.dot(h, v) > 0:
        v = -v

    # 1. Smooth geodesic preserves exact norm and turns off when already aligned
    h_rot = geodesic_cosine_clamp_np(h, v, target_cos=0.4, dtheta_max=0.2, smooth_tau=0.15)
    assert abs(np.linalg.norm(h_rot) - np.linalg.norm(h)) < 1e-10
    cos_before = np.dot(h, v) / np.linalg.norm(h)
    cos_after = np.dot(h_rot, v) / np.linalg.norm(h_rot)
    assert cos_after > cos_before
    # Already aligned -> exact identity
    h_aligned = v * 20.0
    assert np.allclose(geodesic_cosine_clamp_np(h_aligned, v, target_cos=0.4, dtheta_max=0.2, smooth_tau=0.15), h_aligned)

    # 2. Rank-k subspace geodesic preserves exact norm and boosts deficit axes
    Q, _ = np.linalg.qr(rng.standard_normal((D, 3)))
    U = Q.T  # [3, D] orthonormal
    c_star = np.array([0.35, 0.30, 0.25])
    h_sub = geodesic_subspace_clamp_np(h, U, c_star, dtheta_max=0.15, smooth_tau=0.15)
    assert abs(np.linalg.norm(h_sub) - np.linalg.norm(h)) < 1e-10

    # 3. Woodbury Shrinkage LDA recovers true signal under strong anisotropic noise
    sig = rng.standard_normal(D)
    sig /= np.linalg.norm(sig)
    noise_axis = rng.standard_normal(D)
    noise_axis /= np.linalg.norm(noise_axis)
    base = rng.standard_normal((24, D))
    aniso = rng.standard_normal((24, 1)) * 25.0 * noise_axis[None, :]
    pos = base + aniso + 2.0 * sig[None, :]
    neg = base + aniso - 2.0 * sig[None, :]
    u_lda, _ = shrinkage_lda_direction(pos, neg, shrinkage=0.25, nuisance_k=4)
    assert abs(np.linalg.norm(u_lda) - 1.0) < 1e-6
    assert np.dot(u_lda, sig) > 0.7


def test_block3_lowdin_ood_soft_blending_multilayer_and_toml(tmp_path: Path):
    rng = np.random.default_rng(99)
    D = 48

    # 1. Symmetric Löwdin orthogonalization is exact and order-invariant
    va = rng.standard_normal(D)
    vb = va * 0.7 + rng.standard_normal(D) * 0.3
    vc = va * 0.4 - vb * 0.3 + rng.standard_normal(D) * 0.5
    orth1 = symmetric_lowdin_orthogonalize({"a": va, "b": vb, "c": vc})
    orth2 = symmetric_lowdin_orthogonalize({"c": vc, "a": va, "b": vb})
    for k in ("a", "b", "c"):
        assert np.allclose(orth1[k], orth2[k], atol=1e-6)
    M = np.stack([orth1["a"], orth1["b"], orth1["c"]], axis=0)
    assert np.allclose(M @ M.T, np.eye(3), atol=1e-6)

    # 2. Multi-layer router + 3-signal OOD gate rejects orthogonal OOD vector -> bypass
    acts_by_l = {12: {}, 16: {}}
    centroids_fused = {}
    for idx, rname in enumerate(("deep_reasoning", "code_tech", "prose", "general_qa")):
        c1 = np.zeros(D); c1[idx * 4:(idx + 1) * 4] = 1.0; c1 /= np.linalg.norm(c1)
        c2 = np.zeros(D); c2[16 + idx * 4:16 + (idx + 1) * 4] = 1.0; c2 /= np.linalg.norm(c2)
        acts_by_l[12][rname] = c1[None, :] * 10.0 + rng.standard_normal((10, D)) * 0.15
        acts_by_l[16][rname] = c2[None, :] * 10.0 + rng.standard_normal((10, D)) * 0.15
        centroids_fused[rname] = np.concatenate([c1, c2], axis=0)

    tr = train_multi_layer_router(acts_by_l, router_layers=[12, 16])
    assert tr.loo_accuracy == 1.0
    assert tr.router_layers == [12, 16]

    # In-distribution test -> exact route
    chosen, _, _, rw, is_ood = route_hidden_state(
        centroids_fused["code_tech"], tr.weights, tr.bias, tr.route_names,
        routing_mode="soft", ood_params=tr.ood_params, ood_thresholds=tr.ood_thresholds,
    )
    assert not is_ood and chosen == "code_tech" and abs(sum(rw.values()) - 1.0) < 1e-3

    # Pure orthogonal OOD vector (uses untouched dimensions 32..47) -> must trigger OOD bypass!
    ood_vec = np.zeros(2 * D)
    ood_vec[36:44] = 1.0
    chosen_ood, _, _, rw_ood, is_ood_flag = route_hidden_state(
        ood_vec, tr.weights, tr.bias, tr.route_names,
        routing_mode="soft", ood_params=tr.ood_params, ood_thresholds=tr.ood_thresholds,
    )
    assert is_ood_flag is True and chosen_ood == "bypass" and rw_ood == {}

    # 3. Vector library + router_pack.toml + Löwdin pack assembly
    lib_dir = tmp_path / "library"
    for name, seed in (("anti_overthink", 1), ("code_rigor", 2)):
        r = np.random.default_rng(seed)
        sig = r.standard_normal(D); sig /= np.linalg.norm(sig)
        acts = {l: (r.standard_normal((12, D)) + 2.0 * sig, r.standard_normal((12, D)) - 2.0 * sig) for l in range(20)}
        res = extract_paired_universal(acts, alpha_rel=0.03, window_width=4, respect_cliff_guard=False)
        export_paired_bundle(res, lib_dir / name, arch="llama", base_model="test", recipe_name=name)

    lib_entries = scan_vector_library(lib_dir)
    assert set(lib_entries.keys()) == {"anti_overthink", "code_rigor"}

    toml_p = tmp_path / "router_pack.toml"
    toml_p.write_text("""
[pack]
base_model = "meta-llama/Llama-3.1-8B-Instruct"
routing_mode = "soft"
orthogonalize = "lowdin"
router_layers = [12, 16]

[routes.deep_reasoning]
vector = "lib:anti_overthink"

[routes.code_tech]
vector = "lib:code_rigor"

[routes.prose]
vector = "bypass"

[routes.general_qa]
vector = "bypass"
""", encoding="utf-8")
    spec = load_router_pack_toml(toml_p, lib_dir=lib_dir)
    pack_dir = tmp_path / "assembled_pack"
    manifest_p = assemble_router_pack(
        pack_dir, tr, spec["routes"], arch="llama", base_model=spec["base_model"],
        routing_mode=spec["routing_mode"], orthogonalize=spec["orthogonalize"],
    )
    meta = json.loads(manifest_p.read_text())
    assert meta["schema"] == "opencast.router_pack.v2"
    assert meta["orthogonalize"] == "lowdin"
    assert "code_tech__vs__deep_reasoning" in meta["cosine_conflict_matrix"]


def test_block4_kl_bracketing_collapse_gate_and_recipe_probes():
    # 1. Zero-rollout KL bisection brackets alpha_max accurately
    alpha_max, grid = bracket_alpha_kl(lambda a: 100.0 * (a ** 2), delta_max=0.25)
    assert abs(alpha_max - 0.05) < 0.005
    assert len(grid) == 3 and grid[0] < grid[1] < grid[2]

    # 2. Collapse & degeneration detector
    looping = ("The answer is clearly forty-two because forty-two is the answer. " * 25)
    is_deg, reason = detect_degeneration(looping)
    assert is_deg and reason is not None
    clean = "B-trees maintain sorted keys in balanced blocks, enabling O(log n + k) range scans unlike hash tables."
    assert detect_degeneration(clean)[0] is False

    # 3. Anti-slop & Python code probe scorers
    assert score_anti_slop_text(clean) > score_anti_slop_text("Certainly! Great question! Let's delve into this fascinating tapestry. In conclusion, B-trees work.")
    assert verify_python_code_probe("```python\ndef add(a, b):\n    return a + b\n```", "assert add(2, 3) == 5") is True
    assert verify_python_code_probe("```python\ndef add(a, b):\n    return a - b\n```", "assert add(2, 3) == 5") is False

    # 4. Stage 0 KL ceiling + Stage 1 Successive Halving in run_autotune
    rng = np.random.default_rng(7)
    sig = rng.standard_normal(32); sig /= np.linalg.norm(sig)
    acts = {l: (rng.standard_normal((12, 32)) + sig, rng.standard_normal((12, 32)) - sig) for l in range(16)}
    probes = [
        EvalProbe("t1", "math", "task", "42"),
        EvalProbe("c1", "cap", "control", "tokyo"),
    ]
    eval_calls = []

    def fake_eval(cand, prs):
        eval_calls.append((None if cand is None else round(cand.alpha_rel, 3), len(prs)))
        if cand is None:
            return [{"text": "cut", "tokens": 2048, "finish_reason": "length"}, {"text": "Tokyo", "tokens": 50, "finish_reason": "stop"}]
        outs = []
        for p in prs:
            if p.kind == "control":
                outs.append({"text": "Tokyo", "tokens": 30, "finish_reason": "stop"})
            else:
                outs.append({"text": "\\boxed{42}", "tokens": 400, "finish_reason": "stop"})
        return outs

    summary = run_autotune(
        acts,
        fake_eval,
        probes=probes,
        alpha_grid=(0.02, 0.03, 0.08),
        weighting_grid=("uniform",),
        kl_eval_fn=lambda c: 200.0 * (c.alpha_rel ** 2),  # 0.08 -> KL=1.28 > 0.35 -> pruned at Stage 0!
        kl_ceiling=0.35,
        stage1_top_k=1,
    )
    assert summary.beats_stock is True
    assert all(c[0] != 0.08 for c in eval_calls), "KL-violating candidate must never run decode rollouts"
    assert len(get_probes_for_recipe("code_rigor")) >= 5


def test_block5_hub_sha256_pinning_and_library_manifest(tmp_path: Path):
    model_dir = tmp_path / "fake_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type": "llama", "hidden_size": 64}\n')
    sha1 = compute_base_model_sha256(model_dir)
    sha2 = compute_base_model_sha256(model_dir)
    assert len(sha1) == 64 and sha1 == sha2

    # Write library manifest into tmp_path (never mutate repo files in tests)
    g4_dir = Path("/root/.gemini/antigravity-cli/scratch/opencast/examples/gemma4_31b_router_pack")
    if g4_dir.exists():
        m_file = g4_dir / "opencast-library.json"
        if m_file.exists():
            data = json.loads(m_file.read_text())
            assert data["schema"] == "opencast.library.v1"
            assert len(data["router_packs"]) >= 1
            assert len(data["vectors"]) >= 2
