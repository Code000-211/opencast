"""Unit tests for OpenCAST Universal LLM Generalization (dimensionless calibration, recipes, GGUF roundtrip)."""
from __future__ import annotations

from pathlib import Path
import numpy as np

from opencast.extract.paired import export_paired_bundle, extract_paired_universal
from opencast.recipes import RECIPES, get_recipe
from opencast.runtime.hf import load_cast4_gguf


def _make_synthetic_model_acts(
    num_layers: int,
    hidden_dim: int,
    base_norm: float,
    peak_center: int,
    n_pairs: int = 24,
    seed: int = 7,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    signal_dir = rng.standard_normal(hidden_dim)
    signal_dir /= np.linalg.norm(signal_dir)

    acts = {}
    for l in range(num_layers):
        # Shared topic baseline (identical for pos and neg -> cancels out in paired diff)
        topic = rng.standard_normal((n_pairs, hidden_dim))
        topic /= np.linalg.norm(topic, axis=1, keepdims=True)
        topic *= base_norm

        # Signal peaks around peak_center
        strength = np.exp(-0.5 * ((l - peak_center) / 2.5) ** 2)
        noise_pos = rng.standard_normal((n_pairs, hidden_dim)) * (base_norm * 0.02)
        noise_neg = rng.standard_normal((n_pairs, hidden_dim)) * (base_norm * 0.02)
        pos = topic + (base_norm * 0.12 * strength) * signal_dir + noise_pos
        neg = topic - (base_norm * 0.12 * strength) * signal_dir + noise_neg
        acts[l] = (pos, neg)
    return acts


def test_dimensionless_alpha_rel_scales_across_model_norms():
    # Small-norm 32L model (Llama-8B / HY4-like, ||h|| ~ 45)
    acts_small = _make_synthetic_model_acts(32, 128, base_norm=45.0, peak_center=16)
    res_small = extract_paired_universal(acts_small, alpha_rel=0.033, weighting="snr2")

    # Large-norm 60L model (Gemma-4-31B-like, ||h|| ~ 300)
    acts_large = _make_synthetic_model_acts(60, 128, base_norm=300.0, peak_center=29)
    res_large = extract_paired_universal(acts_large, alpha_rel=0.033, weighting="snr2")

    # Auto-calibrated scale should track residual norm linearly (~1.5 vs ~9.9)
    assert 1.2 <= res_small.auto_scale <= 1.8, f"unexpected small scale: {res_small.auto_scale}"
    assert 8.5 <= res_large.auto_scale <= 11.5, f"unexpected large scale: {res_large.auto_scale}"

    # Auto-selected band should center on each model's true peak
    assert res_small.inject_range[0] <= 16 <= res_small.inject_range[1]
    assert res_large.inject_range[0] <= 29 <= res_large.inject_range[1]

    # Window width should auto-scale with depth (4 layers for 32L vs 8 layers for 60L)
    assert len(res_small.tensors) == 4
    assert len(res_large.tensors) == 8


def test_snr2_weighting_focuses_on_peak_and_preserves_mean_norm():
    acts = _make_synthetic_model_acts(40, 96, base_norm=100.0, peak_center=20)
    for w_mode in ("uniform", "snr2", "snr2_norm"):
        res = extract_paired_universal(acts, alpha_rel=0.03, weighting=w_mode)
        norms = [float(np.linalg.norm(v)) for v in res.tensors.values()]
        assert abs(float(np.mean(norms)) - 1.0) < 1e-4, f"{w_mode} mean norm drift: {norms}"
        if w_mode == "snr2":
            peak_norm = float(np.linalg.norm(res.tensors[f"direction.{res.router_layer}"]))
            assert peak_norm == max(norms), "snr2 weighting must give highest amplitude to peak SNR layer"


def test_universal_gguf_export_and_hf_loader_roundtrip(tmp_path: Path):
    acts = _make_synthetic_model_acts(32, 64, base_norm=50.0, peak_center=16)
    res = extract_paired_universal(acts, alpha_rel=0.033, weighting="snr2")
    sidecar, gguf_p, sha = export_paired_bundle(
        res,
        out_dir=tmp_path,
        arch="llama",
        base_model="meta-llama/Llama-3.1-8B-Instruct",
        recipe_name="anti_overthink",
        norm_style="pre_norm",
    )
    loaded_vecs, loaded_meta = load_cast4_gguf(gguf_p, verify_security=True)
    assert loaded_meta["content_sha256"] == sha
    assert loaded_meta["scale"] == res.auto_scale
    assert len(loaded_vecs) == len(res.tensors)
    for k, v in res.tensors.items():
        lid = int(k.split(".")[1])
        assert np.allclose(loaded_vecs[lid], v, atol=1e-6)


def test_builtin_recipes_are_valid():
    for name in ("anti_overthink", "anti_slop", "code_rigor"):
        rec = get_recipe(name)
        assert rec.name == name
        assert len(rec.prompts) >= 16
        assert rec.sys_pos != rec.sys_neg
        assert 0.01 <= rec.default_alpha_rel <= 0.1
    assert set(RECIPES.keys()) >= {"anti_overthink", "anti_slop", "code_rigor"}


def test_autotune_pareto_selection_and_control_gate(tmp_path: Path):
    from opencast.optimize.autotune import EvalProbe, autotune_and_export

    acts = _make_synthetic_model_acts(32, 64, base_norm=50.0, peak_center=16)
    probes = [
        EvalProbe("t1", "math1", "task", "42"),
        EvalProbe("t2", "math2", "task", "99"),
        EvalProbe("c1", "ctrl1", "control", "tokyo"),
    ]

    def fake_eval(cand, prs):
        if cand is None:
            # Stock: 1/2 task, 1/1 ctrl, high tokens
            return [
                {"text": "\\boxed{42}", "tokens": 1000, "finish_reason": "stop"},
                {"text": "still thinking...", "tokens": 2048, "finish_reason": "length"},
                {"text": "Tokyo", "tokens": 100, "finish_reason": "stop"},
            ]
        # Over-steered candidate (alpha >= 0.04) breaks control -> must be disqualified!
        if cand.alpha_rel >= 0.04:
            return [
                {"text": "\\boxed{42}", "tokens": 300, "finish_reason": "stop"},
                {"text": "\\boxed{99}", "tokens": 300, "finish_reason": "stop"},
                {"text": "broken", "tokens": 20, "finish_reason": "stop"},
            ]
        # snr2 at alpha=0.033 solves both tasks cleanly with fewer tokens & 100% control!
        if cand.weighting == "snr2" and abs(cand.alpha_rel - 0.033) < 1e-6:
            return [
                {"text": "\\boxed{42}", "tokens": 400, "finish_reason": "stop"},
                {"text": "\\boxed{99}", "tokens": 600, "finish_reason": "stop"},
                {"text": "Tokyo", "tokens": 50, "finish_reason": "stop"},
            ]
        # Other candidates tie stock on task accuracy
        return [
            {"text": "\\boxed{42}", "tokens": 900, "finish_reason": "stop"},
            {"text": "cut off", "tokens": 2048, "finish_reason": "length"},
            {"text": "Tokyo", "tokens": 80, "finish_reason": "stop"},
        ]

    summary, gguf_p, sha = autotune_and_export(
        acts,
        fake_eval,
        out_dir=tmp_path,
        arch="llama",
        base_model="meta-llama/Llama-3.1-8B-Instruct",
        recipe_name="anti_overthink",
        probes=probes,
        alpha_grid=(0.022, 0.033, 0.044),
        weighting_grid=("uniform", "snr2"),
    )
    assert summary.beats_stock is True
    assert summary.winner.name == "snr2_a033"
    assert summary.winner.passed_control_gate is True
    # Verify over-steered candidates were disqualified by the hard control gate
    for c in summary.candidates:
        if c.alpha_rel >= 0.04:
            assert c.passed_control_gate is False
            assert c.pareto_score < 0
    assert gguf_p is not None and gguf_p.exists()
    assert sha is not None and len(sha) == 64
    assert (tmp_path / "autotune_report.json").exists()


def test_modular_router_pack_train_assemble_and_route(tmp_path: Path):
    from opencast.router.pack import assemble_router_pack, route_hidden_state, train_router_probes

    rng = np.random.default_rng(123)
    D = 64
    # Create 4 well-separated route clusters
    centroids = {}
    acts_by_route = {}
    for rname in ("deep_reasoning", "code_tech", "prose", "general_qa"):
        c = rng.standard_normal(D)
        c /= np.linalg.norm(c)
        centroids[rname] = c
        acts_by_route[rname] = c[None, :] * 20.0 + rng.standard_normal((12, D)) * 0.5

    trained = train_router_probes(acts_by_route, router_layer=28)
    assert trained.loo_accuracy == 1.0

    # Export two independent .cast4 vectors and compose them into a router pack with bypass
    vec_math_dir = tmp_path / "lib_math"
    vec_code_dir = tmp_path / "lib_code"
    res_m = extract_paired_universal(_make_synthetic_model_acts(32, D, 50.0, 16, seed=1))
    res_c = extract_paired_universal(_make_synthetic_model_acts(32, D, 50.0, 16, seed=2))
    _, gguf_m, _ = export_paired_bundle(res_m, vec_math_dir, arch="gemma4", base_model="test", recipe_name="anti_overthink")
    _, gguf_c, _ = export_paired_bundle(res_c, vec_code_dir, arch="gemma4", base_model="test", recipe_name="code_rigor")

    pack_dir = tmp_path / "pack"
    manifest_p = assemble_router_pack(
        pack_dir,
        trained,
        {
            "deep_reasoning": gguf_m,
            "code_tech": gguf_c,
            "prose": None,       # user chose bypass
            "general_qa": None,  # user chose bypass
        },
        arch="gemma4",
        base_model="keptn/gemma4-31b-exl3",
    )
    assert manifest_p.exists()
    assert (pack_dir / "vectors" / "deep_reasoning.gguf").exists()
    assert (pack_dir / "vectors" / "code_tech.gguf").exists()
    assert not (pack_dir / "vectors" / "general_qa.gguf").exists()

    for rname, c in centroids.items():
        chosen, margin, _, rw, is_ood = route_hidden_state(c * 20.0, trained.weights, trained.bias, trained.route_names)
        assert chosen == rname
        assert margin > 0.2
        assert not is_ood and rw == {rname: 1.0}

