"""Offline unit tests for scripts/extract_cast_v3_profiles.py.

Verifies:
  1. Shared-specialist tap deduplication across `universal`, `dev`, `legal` (12 unique, not 24)
     and resumable per-specialist `.npz` cache reuse.
  2. Winsorized mean-diff + symmetric Löwdin orthogonalization (`max |cos| < 1e-4`, unit norms).
  3. Binary `.ocv6` v2 bundle export parity (header, `think_end_id`, `cnp_clamp`, `route_map`,
     real `router_weights.npz` from `artifacts/v062_bundles/`, and orthogonal expert directions).
  4. BF16 tap row decoding round-trip and row-count alignment guard.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import struct
import sys
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from extract_cast_v3_profiles import (  # noqa: E402
    collect_unique_specialists,
    compute_lowdin_profile_directions,
    extract_profiles_for_model,
    load_bf16_layer_rows,
)
from opencast.export.ocv6_bundle import OCV6_HEADER_FMT  # noqa: E402
from opencast.extract.cast_v3_profiles import (  # noqa: E402
    SPECIALIST_PROMPT_BANKS,
    build_route_map_matrix,
    get_profile,
)


def _unpack_ocv6(path: Path) -> dict:
    blob = path.read_bytes()
    hdr_size = struct.calcsize(OCV6_HEADER_FMT)
    hdr = struct.unpack(OCV6_HEADER_FMT, blob[:hdr_size])
    (
        magic,
        version,
        n_layers,
        E,
        R,
        X,
        router_layer,
        lo_layer,
        hi_layer,
        K,
        think_ramp_start,
        think_ramp_end,
        think_phase_cap,
        alpha_think,
        alpha_answer,
        cnp_clamp,
        pid_gain,
        pid_decay,
        ood_max_orth_res,
        min_route_margin,
        think_end_id,
        _reserved,
    ) = hdr
    off = hdr_size

    def _take_f32(shape: tuple[int, ...]) -> np.ndarray:
        nonlocal off
        n = int(np.prod(shape))
        arr = np.frombuffer(blob, dtype=np.float32, count=n, offset=off).reshape(shape).copy()
        off += n * 4
        return arr

    def _take_i32(shape: tuple[int, ...]) -> np.ndarray:
        nonlocal off
        n = int(np.prod(shape))
        arr = np.frombuffer(blob, dtype=np.int32, count=n, offset=off).reshape(shape).copy()
        off += n * 4
        return arr

    mu = _take_f32((E,))
    W = _take_f32((R, E))
    b = _take_f32((R,))
    route_map = _take_i32((R, 3))
    ood = _take_f32((K, E)) if K > 0 else np.zeros((0, E), dtype=np.float32)
    n_band = hi_layer - lo_layer + 1
    dirs = _take_f32((n_band, X, E))
    assert off == len(blob), f"Trailing bytes: off={off} != len={len(blob)}"
    return {
        "magic": magic,
        "version": version,
        "n_layers": n_layers,
        "hidden_dim": E,
        "n_routes": R,
        "n_experts": X,
        "router_layer": router_layer,
        "lo_layer": lo_layer,
        "hi_layer": hi_layer,
        "K": K,
        "alpha_think": alpha_think,
        "alpha_answer": alpha_answer,
        "cnp_clamp": cnp_clamp,
        "think_end_id": think_end_id,
        "mu": mu,
        "W": W,
        "b": b,
        "route_map": route_map,
        "ood": ood,
        "dirs": dirs,
    }


def _make_synthetic_taps(
    specialists: list[str],
    band_layers: list[int],
    hidden_dim: int,
    *,
    seed: int = 17,
) -> dict[str, dict[int, tuple[np.ndarray, np.ndarray]]]:
    rng = np.random.default_rng(seed)
    # Include a shared common-mode direction so raw mean-diffs are correlated (tests Löwdin!)
    common = rng.normal(size=hidden_dim).astype(np.float32)
    common /= np.linalg.norm(common)
    out: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {}
    for spec in specialists:
        n_pairs = len(SPECIALIST_PROMPT_BANKS[spec])
        spec_dir = rng.normal(size=hidden_dim).astype(np.float32)
        spec_dir /= np.linalg.norm(spec_dir)
        out[spec] = {}
        for lid in band_layers:
            base = rng.normal(scale=0.5, size=(n_pairs, hidden_dim)).astype(np.float32)
            signal = 1.5 * spec_dir + 0.6 * common
            pos = base + signal
            neg = base - signal
            out[spec][lid] = (pos, neg)
    return out


class TestExtractCastV3Profiles(unittest.TestCase):
    def setUp(self):
        self.scratch_dir = REPO_ROOT / "artifacts" / "cast_v3_profiles" / "_unit_test_scratch"
        shutil.rmtree(self.scratch_dir, ignore_errors=True)
        self.scratch_dir.mkdir(parents=True, exist_ok=True)
        self.addCleanup(lambda: shutil.rmtree(self.scratch_dir, ignore_errors=True))

    def test_shared_specialist_deduplication_and_cache_reuse(self):
        profiles = ["universal", "dev", "legal"]
        unique = collect_unique_specialists(profiles)
        # 3 profiles x 8 experts = 24 slots, but only 12 unique specialists
        self.assertEqual(len(unique), 12)
        self.assertEqual(len(set(unique)), 12)
        for shared in (
            "anti_overthink",
            "source_grounded",
            "critical_review",
            "structured_extraction",
            "general_direct",
        ):
            self.assertIn(shared, unique)

        tap_calls: list[list[str]] = []

        def fake_tap_fn(missing: list[str], band_layers: list[int], hidden_dim: int):
            tap_calls.append(list(missing))
            return _make_synthetic_taps(missing, band_layers, hidden_dim, seed=42)

        v062_dir = REPO_ROOT / "artifacts" / "v062_bundles"
        res1 = extract_profiles_for_model(
            "flint-iq8r",
            profiles,
            v062_dir=v062_dir,
            out_dir=self.scratch_dir,
            tap_fn=fake_tap_fn,
        )
        # Tap function called exactly once with all 12 unique specialists
        self.assertEqual(len(tap_calls), 1)
        self.assertEqual(tap_calls[0], unique)
        self.assertEqual(res1["n_unique_specialists"], 12)
        self.assertEqual(res1["newly_tapped_specialists"], unique)
        self.assertEqual(res1["cached_specialists"], [])

        # Second run with offline_only=True must reuse 100% of cached taps without calling tap_fn
        res2 = extract_profiles_for_model(
            "flint-iq8r",
            profiles,
            v062_dir=v062_dir,
            out_dir=self.scratch_dir,
            offline_only=True,
        )
        self.assertEqual(len(tap_calls), 1)
        self.assertEqual(res2["newly_tapped_specialists"], [])
        self.assertEqual(res2["cached_specialists"], unique)

    def test_lowdin_orthogonality_and_unit_norms(self):
        profiles = ["universal", "dev", "legal"]
        unique = collect_unique_specialists(profiles)
        band_layers = [14, 15, 16, 17, 18]
        taps = _make_synthetic_taps(unique, band_layers, hidden_dim=128, seed=99)

        for pname in profiles:
            dirs, max_offdiag = compute_lowdin_profile_directions(pname, taps, band_layers)
            self.assertEqual(sorted(dirs.keys()), band_layers)
            self.assertLess(max_offdiag, 1e-4, f"{pname} off-diag cos too high: {max_offdiag}")
            for lid in band_layers:
                mat = dirs[lid]
                self.assertEqual(mat.shape, (8, 128))
                norms = np.linalg.norm(mat, axis=1)
                np.testing.assert_allclose(norms, np.ones(8), atol=1e-5)
                gram = mat @ mat.T
                np.testing.assert_allclose(gram, np.eye(8), atol=1e-4)

    def test_ocv6_v2_bundle_export_parity_for_all_three_profiles(self):
        v062_dir = REPO_ROOT / "artifacts" / "v062_bundles"
        model = "flint-iq8r"
        profiles = ["universal", "dev", "legal"]

        res = extract_profiles_for_model(
            model,
            profiles,
            v062_dir=v062_dir,
            out_dir=self.scratch_dir,
            tap_fn=lambda miss, bl, E: _make_synthetic_taps(miss, bl, E, seed=7),
        )
        rz = np.load(v062_dir / model / "router_weights.npz")

        for pname in profiles:
            prof = get_profile(pname)
            bpath = self.scratch_dir / model / f"{model}_{pname}.ocv6"
            mpath = self.scratch_dir / model / f"{model}_{pname}.json"
            self.assertTrue(bpath.exists())
            self.assertTrue(mpath.exists())

            meta = json.loads(mpath.read_text(encoding="utf-8"))
            self.assertEqual(meta["profile"], pname)
            self.assertEqual(meta["think_end_id"], 150007)
            self.assertLess(meta["lowdin_max_offdiag_cos"], 1e-4)
            self.assertEqual(res["profiles"][pname]["bundle_path"], str(bpath))

            u = _unpack_ocv6(bpath)
            self.assertEqual(u["magic"], b"OCV6")
            self.assertEqual(u["version"], 2)
            self.assertEqual(u["n_layers"], 49)
            self.assertEqual(u["hidden_dim"], 2048)
            self.assertEqual(u["n_routes"], 8)
            self.assertEqual(u["n_experts"], 8)
            self.assertEqual(u["router_layer"], 19)
            self.assertEqual((u["lo_layer"], u["hi_layer"]), (14, 18))
            self.assertEqual(u["think_end_id"], 150007)
            self.assertAlmostEqual(u["cnp_clamp"], prof.default_cnp_clamp, places=5)
            np.testing.assert_array_equal(u["route_map"], build_route_map_matrix(pname))
            np.testing.assert_allclose(u["mu"], rz["mu"], atol=1e-6)
            np.testing.assert_allclose(u["W"], rz["W"], atol=1e-6)
            np.testing.assert_allclose(u["b"], rz["b"], atol=1e-6)

            # Verify binary payload expert directions are unit-norm and pairwise orthogonal
            for bi in range(u["dirs"].shape[0]):
                mat = u["dirs"][bi]
                np.testing.assert_allclose(np.linalg.norm(mat, axis=1), np.ones(8), atol=1e-5)
                np.testing.assert_allclose(mat @ mat.T, np.eye(8), atol=1e-4)

    def test_bf16_layer_row_decoding_roundtrip(self):
        rng = np.random.default_rng(123)
        arr = rng.normal(size=(10, 64)).astype(np.float32)
        bf16_u16 = (arr.view(np.uint32) >> 16).astype(np.uint16)
        bf16_path = self.scratch_dir / "layer_14.bf16"
        bf16_u16.tofile(bf16_path)

        decoded = load_bf16_layer_rows(bf16_path, 10, 64)
        self.assertEqual(decoded.shape, (10, 64))
        self.assertEqual(decoded.dtype, np.float32)
        np.testing.assert_allclose(decoded, arr, rtol=2e-2, atol=2e-2)

        with self.assertRaises(RuntimeError):
            load_bf16_layer_rows(bf16_path, 9, 64)


if __name__ == "__main__":
    unittest.main()
