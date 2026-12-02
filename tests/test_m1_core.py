"""M1 Verification Gate Tests for OpenCAST (CAST v4):
  1. Exact Geodesic Cosine Clamp: ||h'|| == ||h|| (<1e-12), 0.00% undershoot, scale invariance
  2. Centered Ablation: exact orthogonality to benign common-mode mu_-
  3. gamma-MPOA: exact b^T W' == 0 on heavy-tailed Gemma-4-style Post-Norm + column-norm preservation
  4. Trace-Fisher Auto-Profiler: automatic router, inject range, L26 outlier, L29->L30 cliff detection
  5. GGUF Security Guard: accepts clean GGUF, rejects trailing-byte payload & Jinja2 chat_template
"""
from __future__ import annotations

import struct
from pathlib import Path
import numpy as np

from opencast.core.geodesic import geodesic_cosine_clamp_np
from opencast.core.ablation import (
    centered_ablation_direction,
    gamma_mpoa_weight_update,
    export_lowrank_delta,
)
from opencast.profiler.fisher import profile_layers
from opencast.profiler.adapter import detect_norm_style
from opencast.security.guard import audit_cast_gguf


def test_geodesic_clamp_exact_norm_and_zero_undershoot():
    rng = np.random.default_rng(42)
    h = rng.normal(size=(16, 3072)).astype(np.float64) * 25.0
    v = rng.normal(size=(3072,)).astype(np.float64)
    v /= np.linalg.norm(v)

    # Full rotation to target_cos = 0.35
    h_out = geodesic_cosine_clamp_np(h, v, target_cos=0.35)
    orig_norms = np.linalg.norm(h, axis=-1)
    new_norms = np.linalg.norm(h_out, axis=-1)
    assert np.max(np.abs(new_norms - orig_norms)) < 1e-11

    orig_cos = (h @ v) / orig_norms
    new_cos = (h_out @ v) / new_norms
    below = orig_cos < 0.35
    assert np.all(below)
    # 0.00% cosine undershoot!
    assert np.max(np.abs(new_cos[below] - 0.35)) < 1e-12

    # Scale invariance on extreme L26-like outlier (norm ~ 180)
    h_outlier = h[0] * (180.0 / orig_norms[0])
    h_out_big = geodesic_cosine_clamp_np(h_outlier, v, target_cos=0.35)
    cos_big = float(np.dot(h_out_big, v) / np.linalg.norm(h_out_big))
    assert abs(cos_big - 0.35) < 1e-12
    assert abs(np.linalg.norm(h_out_big) - np.linalg.norm(h_outlier)) < 1e-10

    # Exact no-op when already >= target_cos
    h_noop = geodesic_cosine_clamp_np(h_out, v, target_cos=0.35)
    assert np.allclose(h_noop, h_out, atol=1e-12)


def test_centered_ablation_removes_common_mode():
    rng = np.random.default_rng(7)
    common = rng.normal(size=(512,))
    common /= np.linalg.norm(common)
    signal = rng.normal(size=(512,))
    signal -= np.dot(signal, common) * common
    signal /= np.linalg.norm(signal)

    neg = 10.0 * common[None, :] + 0.1 * rng.normal(size=(64, 512))
    pos = 10.5 * common[None, :] + 2.0 * signal[None, :] + 0.1 * rng.normal(size=(64, 512))

    u_ca, mu_neg = centered_ablation_direction(pos, neg)
    assert abs(float(np.dot(u_ca, mu_neg))) < 1e-12
    assert float(np.dot(u_ca, signal)) > 0.90


def test_gamma_mpoa_eliminates_post_norm_leak_and_preserves_norms():
    rng = np.random.default_rng(123)
    d_out, d_in = 256, 128
    W = rng.normal(size=(d_out, d_in))
    r = rng.normal(size=(d_out,))
    r /= np.linalg.norm(r)
    # Heavy-tailed Post-Norm gain vector (Gemma-4 / OLMo style)
    gamma = np.exp(rng.normal(0.0, 1.2, size=(d_out,)))
    b = gamma * r

    # Naive orthogonalization against r leaks heavily through gamma
    W_naive = W - np.outer(r, r @ W)
    naive_leak = float(np.linalg.norm(b @ W_naive) / np.linalg.norm(b @ W))
    assert naive_leak > 0.30

    # gamma-MPOA eliminates leak to machine precision AND preserves column norms
    W_gmpoa = gamma_mpoa_weight_update(W, r, gamma=gamma, lam=1.0, preserve_row_norms=True)
    gmpoa_leak = float(np.linalg.norm(b @ W_gmpoa) / np.linalg.norm(b @ W))
    assert gmpoa_leak < 1e-12
    assert np.allclose(np.linalg.norm(W_gmpoa, axis=0), np.linalg.norm(W, axis=0), rtol=1e-10)

    # Low-rank LoRA compression roundtrip
    B, A = export_lowrank_delta(W, W_gmpoa, max_rank=16)
    assert B.shape[0] == d_out and A.shape[1] == d_in


def test_profiler_fisher_outlier_and_cliff():
    rng = np.random.default_rng(99)
    n_layers, d = 32, 64
    base_dir = rng.normal(size=(d,))
    base_dir /= np.linalg.norm(base_dir)
    cliff_dir = rng.normal(size=(d,))
    cliff_dir /= np.linalg.norm(cliff_dir)

    sep_dir = rng.normal(size=(d,))
    sep_dir -= np.dot(sep_dir, base_dir) * base_dir
    sep_dir /= np.linalg.norm(sep_dir)

    pos_by_l, neg_by_l = {}, {}
    for l in range(n_layers):
        mean = base_dir if l < 28 else cliff_dir
        sep = 2.0 if 16 <= l <= 22 else 0.1
        scale = 150.0 if l == 24 else 1.0
        neg_by_l[l] = (mean[None, :] * 5.0 + rng.normal(size=(32, d)) * 0.2) * scale
        pos_by_l[l] = (mean[None, :] * 5.0 + sep * sep_dir[None, :] + rng.normal(size=(32, d)) * 0.2) * scale

    res = profile_layers(pos_by_l, neg_by_l, window_width=6)
    assert res.cliff_layer == 28
    assert 24 in res.outlier_layers
    assert 15 <= res.recommended_inject_range[0] <= 18
    assert res.recommended_inject_range[1] < 28
    assert detect_norm_style("gemma4", set()) == "post_norm_w"
    assert detect_norm_style("gemma3", set()) == "post_norm_1pw"
    assert detect_norm_style("llama", set()) == "pre_norm"


def _make_minimal_gguf(path: Path, kv_pairs: list[tuple[str, str]], trailing: bytes = b"") -> None:
    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    out = bytearray()
    out += b"GGUF"
    out += struct.pack("<I", 3)
    out += struct.pack("<Q", 1)  # 1 tensor
    out += struct.pack("<Q", len(kv_pairs))
    for k, v in kv_pairs:
        out += pack_str(k) + struct.pack("<I", 8) + pack_str(v)
    # 1 tensor: "v.0", 1D [4], F32 (type 0), rel_off 0
    out += pack_str("v.0") + struct.pack("<I", 1) + struct.pack("<Q", 4)
    out += struct.pack("<I", 0) + struct.pack("<Q", 0)
    # align to 32
    pad = (32 - (len(out) % 32)) % 32
    out += b"\x00" * pad
    out += struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
    out += trailing
    path.write_bytes(bytes(out))


def test_security_guard_accepts_clean_and_rejects_tampered(tmp_path: Path):
    clean = tmp_path / "clean.cast4.gguf"
    _make_minimal_gguf(clean, [("cast.base_model_sha256", "abc123")])
    r_ok = audit_cast_gguf(clean, expected_base_sha256="abc123")
    assert r_ok.ok, r_ok.errors

    # Rejects trailing payload bytes
    mal_tail = tmp_path / "tail.cast4.gguf"
    _make_minimal_gguf(mal_tail, [("cast.base_model_sha256", "abc123")], trailing=b"PK\x03\x04MALWARE" * 8)
    r_tail = audit_cast_gguf(mal_tail)
    assert not r_tail.ok and any("Trailing" in e for e in r_tail.errors)

    # Rejects Jinja2 / chat_template injection
    mal_tpl = tmp_path / "tpl.cast4.gguf"
    _make_minimal_gguf(mal_tpl, [("tokenizer.chat_template", "{{ cycler.__init__.__globals__ }}")])
    r_tpl = audit_cast_gguf(mal_tpl)
    assert not r_tpl.ok and len(r_tpl.errors) >= 2
