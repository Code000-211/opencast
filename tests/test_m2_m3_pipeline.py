"""M2/M3/M4 Pipeline Tests for OpenCAST (CAST v4):
  1. cast.toml preset loading (gemma4-31b & code-rigor)
  2. Vector hygiene: winsorization, SVD nuisance projection, priority Gram-Schmidt multi-attr ortho
  3. Scorers: teacher-forced KL & distinct-3 diversity
  4. Automated Leave-One-Out Pruner: drops harmful dummy vector violating KL/control gate
  5. Deterministic .cast4 GGUF writer: bit-identical SHA256 across runs + security self-audit
  6. cast-reproduce.json manifest writer
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from opencast.config import load_cast_toml
from opencast.extract.hygiene import (
    winsorize_activations,
    fit_nuisance_subspace,
    project_out_subspace,
    orthogonalize_multi_attributes,
)
from opencast.optimize.scorers import teacher_forced_kl_np, distinct_n, think_budget_efficiency
from opencast.optimize.pruner import EvalOutcome, leave_one_out_prune
from opencast.export.cast4_gguf import write_cast4_gguf
from opencast.export.reproduce import write_reproduce_manifest
from opencast.security.guard import audit_cast_gguf


def test_presets_load_cleanly():
    presets = Path(__file__).parent.parent / "opencast" / "presets"
    g4 = load_cast_toml(presets / "gemma4_31b.toml")
    assert g4.preset == "gemma4-31b"
    assert g4.model.repo_or_path == "keptn/gemma4-31b-exl3"
    assert g4.steering.mode == "geodesic_cosine_clamp"
    assert g4.runtime.think_exit_enabled is True
    assert "deep_reasoning" in g4.runtime.ttc_cast_routes

    cr = load_cast_toml(presets / "code_rigor.toml")
    assert cr.preset == "code-rigor"
    assert cr.optimize.loo_pruning is True


def test_hygiene_and_multi_attribute_orthogonalization():
    rng = np.random.default_rng(11)
    acts = rng.normal(size=(100, 32))
    acts[0, 5] = 1000.0
    w = winsorize_activations(acts, q=0.99)
    assert w[0, 5] < 10.0

    nuisance = rng.normal(size=(8, 64))
    basis = fit_nuisance_subspace(nuisance, rank=4)
    assert basis.shape == (4, 64)
    v = rng.normal(size=(64,))
    v_clean = project_out_subspace(v, basis)
    assert np.max(np.abs(basis @ v_clean)) < 1e-12
    assert abs(float(np.linalg.norm(v_clean)) - 1.0) < 1e-12

    # Multi-attribute orthogonalization (code_tech prioritized over microPi)
    vecs = {
        "code_tech": rng.normal(size=(64,)),
        "microPi": rng.normal(size=(64,)),
        "anti_slop": rng.normal(size=(64,)),
    }
    ortho = orthogonalize_multi_attributes(vecs, priority_order=["code_tech", "microPi", "anti_slop"])
    assert abs(float(np.dot(ortho["code_tech"], ortho["microPi"]))) < 1e-12
    assert abs(float(np.dot(ortho["code_tech"], ortho["anti_slop"]))) < 1e-12
    assert abs(float(np.dot(ortho["microPi"], ortho["anti_slop"]))) < 1e-12


def test_scorers_and_loo_pruner():
    logits = np.array([[2.0, 1.0, 0.0], [0.5, 1.5, -0.5]])
    assert teacher_forced_kl_np(logits, logits) < 1e-12
    assert teacher_forced_kl_np(logits, logits + np.array([[0.0, 0.0, 3.0], [3.0, 0.0, 0.0]])) > 0.1
    assert distinct_n(["a b c d e f", "a b c d e f"], n=3) < 0.6
    assert think_budget_efficiency([1000, 2000, 5000], budget=4096) == 2 / 3

    # LOO Pruner must drop harmful "bad_vec" (causes KL spike) and useless "noop_vec"
    def fake_eval(active: list[str]) -> EvalOutcome:
        target = 0.70 + (0.10 if "code_tech" in active else 0.0) + (0.05 if "bad_vec" in active else 0.0)
        ctrl = 0.95 - (0.08 if "bad_vec" in active else 0.0)
        kl = 0.01 + (0.12 if "bad_vec" in active else 0.0)
        return EvalOutcome(target_score=target, control_score=ctrl, kl_div=kl)

    rep = leave_one_out_prune(
        ["code_tech", "bad_vec", "noop_vec"],
        fake_eval,
        baseline_control=0.95,
        kl_max=0.05,
        control_tol=0.005,
    )
    assert rep.kept_components == ["code_tech"]
    assert "bad_vec" in rep.pruned_components
    assert "noop_vec" in rep.pruned_components


def test_cast4_gguf_deterministic_export_and_reproduce(tmp_path: Path):
    rng = np.random.default_rng(77)
    tensors = {
        "direction.22": rng.normal(size=(4, 64)).astype(np.float32),
        "direction.23": rng.normal(size=(4, 64)).astype(np.float32),
    }
    p1 = tmp_path / "run1.cast4.gguf"
    p2 = tmp_path / "run2.cast4.gguf"
    sha1, _ = write_cast4_gguf(p1, tensors, arch="gemma4", base_model_sha256="deadbeef", sidecar_meta={"mode": "cast4"})
    sha2, _ = write_cast4_gguf(p2, tensors, arch="gemma4", base_model_sha256="deadbeef", sidecar_meta={"mode": "cast4"})
    assert sha1 == sha2
    assert p1.read_bytes() == p2.read_bytes()
    assert audit_cast_gguf(p1, expected_base_sha256="deadbeef").ok

    mf = write_reproduce_manifest(
        tmp_path / "cast-reproduce.json",
        base_model="google/gemma-4-31b-it",
        base_model_sha256="deadbeef",
        arch_family="gemma4",
        norm_style="post_norm_w",
        router_layer=18,
        inject_range=(22, 27),
        seeds=[42, 1337],
        kept_components=["code_tech"],
        pruned_components=["bad_vec"],
        artifacts={"cast4_gguf_sha256": sha1},
    )
    doc = json.loads(mf.read_text(encoding="utf-8"))
    assert doc["topology"]["norm_style"] == "post_norm_w"
    assert doc["artifacts"]["cast4_gguf_sha256"] == sha1
