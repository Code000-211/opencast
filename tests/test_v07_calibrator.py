"""Offline unit tests for OpenCAST v0.7 Automatic Calibrator (`opencast/optimize/v07_calibrator.py`)."""
from __future__ import annotations

import unittest

import numpy as np

from opencast.optimize.v07_calibrator import (
    DecodeContrastiveResult,
    FisherLayerSelection,
    ThinkEndDetection,
    compute_per_layer_target_cos,
    detect_think_end_id,
    extract_decode_contrastive_vectors,
    select_fisher_layer_band,
)


class TestV07Calibrator(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. detect_think_end_id
    # ------------------------------------------------------------------
    def test_detect_think_end_id_live_logprobs_verified(self):
        def fake_post(url: str, payload: dict, timeout: float) -> dict:
            if url.endswith("/tokenize"):
                c = payload["content"]
                if c == "":
                    return {"tokens": []}
                if c == "</think>":
                    return {"tokens": [248069]}
                return {"tokens": [10, 20, 30]}
            if url.endswith("/v1/chat/completions"):
                return {
                    "choices": [{
                        "message": {"reasoning_content": "17*23=391", "content": "391"},
                        "logprobs": {
                            "content": [
                                {"token": "17", "id": 50},
                                {"token": "</think>", "id": 248069},
                                {"token": "391", "id": 99},
                            ]
                        },
                    }]
                }
            raise AssertionError(f"Unexpected URL {url}")

        det = detect_think_end_id("http://127.0.0.1:8096/v1", model_name="qwen3.8-27b-iq4r", http_post=fake_post)
        self.assertIsInstance(det, ThinkEndDetection)
        self.assertEqual(det.token_id, 248069)
        self.assertEqual(int(det), 248069)
        self.assertEqual(det.marker, "</think>")
        self.assertEqual(det.method, "live_logprobs_id_verified")
        self.assertTrue(det.is_thinking_model)

    def test_detect_think_end_id_strips_bos_and_prefers_gemma_channel(self):
        def fake_post(url: str, payload: dict, timeout: float) -> dict:
            if url.endswith("/tokenize"):
                c = payload["content"]
                # Server always prepends BOS=2 even when add_special=False
                if c == "":
                    return {"tokens": [2]}
                if c == "<channel|>":
                    return {"tokens": [2, 101]}
                if c == "</think>":
                    return {"tokens": [2, 999]}
                return {"tokens": [2, 11, 12]}
            if url.endswith("/v1/chat/completions"):
                # Server strips reasoning tokens from logprobs, but returns reasoning_content
                return {
                    "choices": [{
                        "message": {"reasoning_content": "compute 17*23", "content": "391"},
                        "logprobs": {"content": [{"token": "391", "id": 55}]},
                    }]
                }
            raise AssertionError(f"Unexpected URL {url}")

        det = detect_think_end_id("http://127.0.0.1:8096", model_name="gemma4-31b-exl3", http_post=fake_post)
        self.assertEqual(det.token_id, 101)
        self.assertEqual(det.marker, "<channel|>")
        self.assertEqual(det.method, "tokenize_plus_reasoning_probe")
        self.assertTrue(det.is_thinking_model)

    def test_detect_think_end_id_chat_logprobs_fallback_when_tokenize_unavailable(self):
        def fake_post(url: str, payload: dict, timeout: float) -> dict:
            if url.endswith("/tokenize"):
                raise RuntimeError("404 Not Found")
            if url.endswith("/v1/chat/completions"):
                return {
                    "choices": [{
                        "message": {"reasoning_content": "thinking", "content": "Paris"},
                        "logprobs": {
                            "content": [
                                {"token": "[/THOUGHT]", "id": 150007},
                                {"token": "Paris", "id": 1234},
                            ]
                        },
                    }]
                }
            raise AssertionError(f"Unexpected URL {url}")

        det = detect_think_end_id("http://127.0.0.1:8096", model_name="flint-iq8r", http_post=fake_post)
        self.assertEqual(det.token_id, 150007)
        self.assertEqual(det.marker, "[/THOUGHT]")
        self.assertEqual(det.method, "live_logprobs_text_verified")

    def test_detect_think_end_id_non_thinking_model_returns_minus_one(self):
        def fake_post(url: str, payload: dict, timeout: float) -> dict:
            if url.endswith("/tokenize"):
                return {"tokens": [10, 11, 12]}  # multi-token -> not a special marker
            return {
                "choices": [{
                    "message": {"content": "391"},
                    "logprobs": {"content": [{"token": "391", "id": 77}]},
                }]
            }

        det = detect_think_end_id("http://127.0.0.1:8096", http_post=fake_post)
        self.assertEqual(det.token_id, -1)
        self.assertFalse(det.is_thinking_model)

    # ------------------------------------------------------------------
    # 2. select_fisher_layer_band
    # ------------------------------------------------------------------
    def test_select_fisher_layer_band_finds_peak_and_avoids_cliff_and_outlier(self):
        rng = np.random.default_rng(42)
        n_layers, N, D, n_classes = 32, 160, 64, 8
        labels = np.repeat(np.arange(n_classes), N // n_classes)
        class_dirs = rng.normal(size=(n_classes, D))
        class_dirs /= np.linalg.norm(class_dirs, axis=1, keepdims=True)
        base_dir = rng.normal(size=D)
        base_dir /= np.linalg.norm(base_dir)
        cliff_dir = rng.normal(size=D)
        cliff_dir /= np.linalg.norm(cliff_dir)

        taps: dict[int, np.ndarray] = {}
        for l in range(n_layers):
            # Peak separability cleanly in layers 12..17
            sep = 4.0 if 12 <= l <= 17 else 0.4
            if l == 14:
                sep = 5.5  # sharpest single layer -> router_layer
            mean_shift = (10.0 * base_dir) if l < 26 else (10.0 * cliff_dir)
            X = rng.normal(scale=1.0, size=(N, D)) + mean_shift
            X += sep * class_dirs[labels]
            if l == 10:
                X[0, 0] = 5000.0  # MAD outlier spike
            taps[l] = X.astype(np.float32)

        sel = select_fisher_layer_band(taps, labels, band_width=6)
        self.assertIsInstance(sel, FisherLayerSelection)
        self.assertEqual(sel.steering_band, (12, 17))
        self.assertEqual(sel.band_layers, [12, 13, 14, 15, 16, 17])
        self.assertEqual(sel.router_layer, 14)
        self.assertIn(10, sel.outlier_layers)
        self.assertEqual(sel.cliff_layer, 26)
        self.assertGreater(sel.per_layer_scores[14]["fisher"], sel.per_layer_scores[4]["fisher"])

        # Also verify 2D multi-label matrix input (with bypass rows)
        Y = np.zeros((N, n_classes), dtype=np.float32)
        for i in range(N):
            if labels[i] < n_classes - 1:
                Y[i, labels[i]] = 1.0
        sel_ml = select_fisher_layer_band(taps, Y, band_width=6)
        self.assertEqual(sel_ml.steering_band, (12, 17))
        self.assertEqual(sel_ml.router_layer, 14)

    # ------------------------------------------------------------------
    # 3. compute_per_layer_target_cos
    # ------------------------------------------------------------------
    def test_compute_per_layer_target_cos_shape_clamping_and_monotonicity(self):
        rng = np.random.default_rng(7)
        E, D = 8, 64
        layers = [22, 23, 24, 25, 26, 27]
        names = [f"exp_{e}" for e in range(E)]

        expert_vecs: dict[int, np.ndarray] = {}
        pos_taps: dict[str, dict[int, np.ndarray]] = {n: {} for n in names}
        neg_taps: dict[str, dict[int, np.ndarray]] = {n: {} for n in names}

        for lid in layers:
            V = rng.normal(size=(E, D)).astype(np.float32)
            V /= np.linalg.norm(V, axis=1, keepdims=True)
            expert_vecs[lid] = V
            for e, name in enumerate(names):
                # Expert 0 has tiny signal (tests lower clamp 0.04), expert 7 huge signal (upper clamp 0.25)
                amp = 0.01 if e == 0 else (2.5 if e == 7 else 0.12 + 0.015 * e)
                base = rng.normal(scale=0.3, size=(24, D)).astype(np.float32)
                base /= np.maximum(np.linalg.norm(base, axis=1, keepdims=True), 1e-6)
                pos_taps[name][lid] = base + amp * V[e]
                neg_taps[name][lid] = base - amp * V[e]

        c50 = compute_per_layer_target_cos(pos_taps, neg_taps, expert_vecs, percentile=50.0, expert_names=names)
        c75 = compute_per_layer_target_cos(pos_taps, neg_taps, expert_vecs, percentile=75.0, expert_names=names)

        self.assertEqual(c50.shape, (E, len(layers)))
        self.assertEqual(c50.dtype, np.float32)
        self.assertTrue(np.all(c50 >= 0.04 - 1e-6))
        self.assertTrue(np.all(c50 <= 0.25 + 1e-6))
        self.assertTrue(np.all(c75 >= c50 - 1e-6))
        # Verify clamps actually engaged at extremes
        np.testing.assert_allclose(c50[0], np.full(len(layers), 0.04, dtype=np.float32), atol=1e-5)
        np.testing.assert_allclose(c50[7], np.full(len(layers), 0.25, dtype=np.float32), atol=1e-5)

    # ------------------------------------------------------------------
    # 4. extract_decode_contrastive_vectors
    # ------------------------------------------------------------------
    def test_extract_decode_contrastive_vectors_from_rollouts_and_phases(self):
        rng = np.random.default_rng(19)
        D = 64
        layers = [22, 23, 24]
        u_ao = rng.normal(size=D).astype(np.float32); u_ao /= np.linalg.norm(u_ao)
        u_te = rng.normal(size=D).astype(np.float32); u_te /= np.linalg.norm(u_te)
        u_lb = rng.normal(size=D).astype(np.float32); u_lb /= np.linalg.norm(u_lb)

        # Rollout-style records (40 short/clean, 40 long/censored/looping)
        records: list[dict] = []
        taps: dict[int, np.ndarray] = {l: np.zeros((80, D), dtype=np.float32) for l in layers}
        for i in range(80):
            is_short = i < 40
            records.append({
                "row_idx": i,
                "completion_tokens": 120 + i if is_short else 2800 + i,
                "finish_reason": "stop" if is_short else "length",
                "loop_entropy": 0.90 if is_short else 0.25,
            })
            for l in layers:
                noise = rng.normal(scale=0.35, size=D).astype(np.float32)
                taps[l][i] = noise + (1.8 * u_ao if is_short else -1.8 * u_ao)

        res = extract_decode_contrastive_vectors(records, taps)
        self.assertIsInstance(res, DecodeContrastiveResult)
        for l in layers:
            self.assertAlmostEqual(float(np.linalg.norm(res.anti_overthink[l])), 1.0, places=5)
            self.assertAlmostEqual(float(np.linalg.norm(res.think_exit[l])), 1.0, places=5)
            self.assertAlmostEqual(float(np.linalg.norm(res.loop_brake[l])), 1.0, places=5)
            self.assertGreater(float(np.dot(res.anti_overthink[l], u_ao)), 0.85)

        stacked = res.stack_for_band(layers)
        self.assertEqual(stacked["anti_overthink"].shape, (3, D))
        self.assertEqual(stacked["think_exit"].shape, (3, D))
        self.assertEqual(stacked["loop_brake"].shape, (3, D))

        # Explicit decode-phase tags separate think_exit and loop_brake cleanly
        phase_records: list[dict] = []
        phase_taps: dict[int, np.ndarray] = {22: np.zeros((64, D), dtype=np.float32)}
        for i in range(64):
            noise = rng.normal(scale=0.25, size=D).astype(np.float32)
            if i < 16:
                phase_records.append({"row_idx": i, "completion_tokens": 100, "finish_reason": "stop", "phase": "late_think"})
                phase_taps[22][i] = noise + 2.0 * u_te
            elif i < 32:
                phase_records.append({"row_idx": i, "completion_tokens": 2500, "finish_reason": "length", "phase": "early_think"})
                phase_taps[22][i] = noise - 2.0 * u_te
            elif i < 48:
                phase_records.append({"row_idx": i, "completion_tokens": 200, "finish_reason": "stop", "phase": "productive"})
                phase_taps[22][i] = noise + 2.0 * u_lb
            else:
                phase_records.append({"row_idx": i, "completion_tokens": 3000, "finish_reason": "length", "phase": "looping"})
                phase_taps[22][i] = noise - 2.0 * u_lb

        res_p = extract_decode_contrastive_vectors(phase_records, phase_taps)
        self.assertGreater(float(np.dot(res_p.think_exit[22], u_te)), 0.90)
        self.assertGreater(float(np.dot(res_p.loop_brake[22], u_lb)), 0.90)

        # Fallback behavior when no rollout records exist
        fb = {"anti_overthink": {22: u_ao}, "think_exit": {22: u_te}, "loop_brake": {22: u_lb}}
        res_fb = extract_decode_contrastive_vectors([], phase_taps, fallback_prompt_vecs=fb)
        self.assertTrue(all(res_fb.diagnostics["used_fallback"].values()))
        self.assertGreater(float(np.dot(res_fb.think_exit[22], u_te)), 0.999)
        self.assertGreater(float(np.dot(res_fb.loop_brake[22], u_lb)), 0.999)

    def test_extract_decode_contrastive_nested_stageb_and_plain_dict_fallback(self):
        rng = np.random.default_rng(77)
        D = 64
        layers = [22, 23]
        u_true = rng.normal(size=D).astype(np.float32)
        u_true /= np.linalg.norm(u_true)

        # Nested stageB_ckpt.jsonl format: {"id": ..., "B": {"completion_tokens": ..., "finish_reason": ...}}
        nested_records: list[dict] = []
        taps: dict[int, np.ndarray] = {l: np.zeros((60, D), dtype=np.float32) for l in layers}
        for i in range(60):
            is_short = i < 30
            nested_records.append({
                "id": f"ex_{i:03d}",
                "B": {
                    "completion_tokens": 150 + i if is_short else 3072,
                    "finish_reason": "stop" if is_short else "length",
                    "reasoning_chars": 300 if is_short else 12000,
                },
            })
            for l in layers:
                noise = rng.normal(scale=0.35, size=D).astype(np.float32)
                taps[l][i] = noise + (1.8 * u_true if is_short else -1.8 * u_true)

        res = extract_decode_contrastive_vectors(nested_records, taps)
        self.assertEqual(res.diagnostics["think_exit_split"], (30, 30))
        self.assertEqual(res.diagnostics["loop_brake_split"], (30, 30))
        for l in layers:
            self.assertGreater(float(np.dot(res.anti_overthink[l], u_true)), 0.85)
            self.assertGreater(float(np.dot(res.think_exit[l], u_true)), 0.85)
            self.assertGreater(float(np.dot(res.loop_brake[l], u_true)), 0.85)

        # Plain dict[int, np.ndarray] fallback must be auto-wrapped as {"anti_overthink": ...}
        plain_fb = {l: u_true.copy() for l in layers}
        res_fb = extract_decode_contrastive_vectors([], taps, fallback_prompt_vecs=plain_fb)
        self.assertTrue(res_fb.diagnostics["used_fallback"]["anti_overthink"])
        for l in layers:
            self.assertGreater(float(np.dot(res_fb.anti_overthink[l], u_true)), 0.999)
            self.assertGreater(float(np.dot(res_fb.think_exit[l], u_true)), 0.999)
            self.assertGreater(float(np.dot(res_fb.loop_brake[l], u_true)), 0.999)


if __name__ == "__main__":
    unittest.main()
