"""Unit tests for the Multi-Domain + Long-Agentic Router training & `.ocv6` v2 bundle pipeline."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import unittest
import uuid
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from opencast.export.ocv6_bundle import Ocv6ExportConfig, export_ocv6_bundle
from opencast.router.linear_router import LinearRouter
from train_multidomain_router import (
    ANSWER_ROUTES,
    ROUTE_NAMES,
    THINK_ROUTES,
    build_8v_router_subset,
    build_route_map,
    cpp_route_hidden_ref,
    grouped_long_split,
    read_ocv6_bundle,
    stratified_multi_split,
    train_combined_router_for_layer,
)

ARTIFACTS_DIR = REPO_ROOT / "artifacts" / "v062_bundles"


def _make_synthetic_dataset(E: int = 64, seed: int = 123):
    """Build separable 8-route + bypass + imbalanced long-agentic taps."""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((E, 10)))
    protos = Q[:, :8].T  # (8, E)

    X_multi_rows = []
    Y_multi_rows = []
    for r in range(8):
        for _ in range(12):
            x = 2.5 * protos[r] + 0.25 * rng.standard_normal(E)
            y = np.zeros(8, dtype=np.float64)
            y[r] = 1.0
            X_multi_rows.append(x)
            Y_multi_rows.append(y)
    for _ in range(24):
        x = 0.25 * rng.standard_normal(E)
        X_multi_rows.append(x)
        Y_multi_rows.append(np.zeros(8, dtype=np.float64))

    X_multi = np.asarray(X_multi_rows, dtype=np.float32)
    Y_multi = np.asarray(Y_multi_rows, dtype=np.float64)

    ctx_dir = Q[:, 8]
    X_long = (
        1.8 * protos[0]
        + 1.8 * protos[1]
        + 1.5 * ctx_dir
        + 0.30 * rng.standard_normal((800, E))
    ).astype(np.float32)
    task_groups = [f"task_{i // 20:02d}" for i in range(800)]
    return X_multi, Y_multi, X_long, task_groups


class TestMultidomainRouterPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.work_dir = ARTIFACTS_DIR / f".test_work_{uuid.uuid4().hex[:8]}"
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.work_dir, ignore_errors=True)

    def test_ocv6_v2_bundle_round_trip(self) -> None:
        rng = np.random.default_rng(7)
        E, R, X = 32, 8, 8
        lo, hi = 10, 12
        mu = rng.standard_normal(E).astype(np.float32)
        W = rng.standard_normal((R, E)).astype(np.float32)
        b = rng.uniform(-0.5, 0.5, size=R).astype(np.float32)
        rmap = build_route_map(R, with_answer=True)
        expert_dirs = {lid: rng.standard_normal((X, E)).astype(np.float32) for lid in range(lo, hi + 1)}

        cfg = Ocv6ExportConfig(
            n_layers=32,
            hidden_dim=E,
            router_layer=12,
            lo_layer=lo,
            hi_layer=hi,
            think_ramp_start=128,
            think_ramp_end=896,
            think_phase_cap=1600,
            alpha_think=0.075,
            alpha_answer=0.016,
            cnp_clamp=0.16,
            pid_gain=0.40,
            pid_decay=0.92,
            ood_max_orth_res=0.0,
            min_route_margin=0.0,
            think_end_id=150007,
        )
        out_path = export_ocv6_bundle(
            self.work_dir / "roundtrip.ocv6",
            cfg=cfg,
            router_mu=mu,
            router_W=W,
            router_b=b,
            route_map=rmap,
            ood_basis=np.zeros((0, E), dtype=np.float32),
            expert_dirs=expert_dirs,
        )
        dec = read_ocv6_bundle(out_path)
        self.assertEqual(dec.magic, b"OCV6")
        self.assertEqual(dec.version, 2)
        self.assertEqual(dec.n_layers, 32)
        self.assertEqual(dec.hidden_dim, E)
        self.assertEqual(dec.n_routes, R)
        self.assertEqual(dec.n_experts, X)
        self.assertEqual(dec.router_layer, 12)
        self.assertEqual((dec.lo_layer, dec.hi_layer), (lo, hi))
        self.assertEqual(dec.think_end_id, 150007)
        self.assertAlmostEqual(dec.alpha_think, 0.075, places=6)
        self.assertAlmostEqual(dec.alpha_answer, 0.016, places=6)
        np.testing.assert_allclose(dec.router_mu, mu, atol=1e-6)
        np.testing.assert_allclose(dec.router_W, W, atol=1e-6)
        np.testing.assert_allclose(dec.router_b, b, atol=1e-6)
        np.testing.assert_array_equal(dec.route_map, np.asarray(rmap, dtype=np.int32))
        for lid in range(lo, hi + 1):
            norms = np.linalg.norm(dec.expert_dirs[lid], axis=1)
            np.testing.assert_allclose(norms, np.ones(X), atol=1e-5)

    def test_cpp_route_hidden_parity(self) -> None:
        X_multi, Y_multi, X_long, task_groups = _make_synthetic_dataset(E=48, seed=11)
        router, _ = train_combined_router_for_layer(
            X_multi, Y_multi, X_long, long_task_groups=task_groups, d_pca=32, seed=11
        )
        cfg = Ocv6ExportConfig(
            n_layers=24,
            hidden_dim=48,
            router_layer=10,
            lo_layer=8,
            hi_layer=9,
            ood_max_orth_res=0.0,
            min_route_margin=0.0,
            think_end_id=-1,
        )
        expert_dirs = {lid: np.eye(8, 48, dtype=np.float32) for lid in (8, 9)}
        out_path = export_ocv6_bundle(
            self.work_dir / "parity.ocv6",
            cfg=cfg,
            router_mu=router.mu,
            router_W=router.W,
            router_b=router.b,
            route_map=build_route_map(8, with_answer=True),
            ood_basis=np.zeros((0, 48), dtype=np.float32),
            expert_dirs=expert_dirs,
        )
        bundle = read_ocv6_bundle(out_path)
        probes = np.vstack([X_multi, X_long[:40]])
        py_routes = router.route(probes)
        ref_routes = np.array([cpp_route_hidden_ref(bundle, row) for row in probes], dtype=np.int64)
        np.testing.assert_array_equal(ref_routes, py_routes)

        # If g++ is available, compile and run the actual C++17 `Ocv6Bundle::route_hidden`
        gpp = shutil.which("g++")
        header_path = REPO_ROOT / "opencast" / "runtime" / "opencast_cast_plugin_hook.h"
        if gpp and header_path.exists():
            probes_path = self.work_dir / "probes.f32"
            probes.astype(np.float32).tofile(probes_path)
            cpp_src = self.work_dir / "check_route.cpp"
            cpp_bin = self.work_dir / "check_route"
            cpp_src.write_text(
                f'#include <cstdio>\n#include <vector>\n#include "{header_path}"\n'
                "int main(int argc, char** argv) {\n"
                "  opencast_v06::Ocv6Bundle b;\n"
                "  if (!b.load_file(argv[1])) return 2;\n"
                "  FILE* fp = std::fopen(argv[2], \"rb\");\n"
                "  if (!fp) return 3;\n"
                "  std::vector<float> row(b.hdr.hidden_dim);\n"
                "  while (std::fread(row.data(), sizeof(float), row.size(), fp) == row.size()) {\n"
                "    std::printf(\"%d\\n\", b.route_hidden(row.data()));\n"
                "  }\n"
                "  std::fclose(fp);\n"
                "  return 0;\n"
                "}\n",
                encoding="utf-8",
            )
            subprocess.run([gpp, "-std=c++17", "-O2", str(cpp_src), "-o", str(cpp_bin)], check=True)
            res = subprocess.run(
                [str(cpp_bin), str(out_path), str(probes_path)], check=True, capture_output=True, text=True
            )
            cpp_actual = np.array([int(x) for x in res.stdout.strip().splitlines()], dtype=np.int64)
            np.testing.assert_array_equal(cpp_actual, py_routes)

    def test_balanced_training_non_degenerate_across_domains(self) -> None:
        X_multi, Y_multi, X_long, task_groups = _make_synthetic_dataset(E=64, seed=42)
        router, metrics = train_combined_router_for_layer(
            X_multi, Y_multi, X_long, long_task_groups=task_groups, d_pca=48, seed=42
        )
        self.assertGreaterEqual(metrics["multi_macro_f1"], 0.90)
        self.assertGreaterEqual(metrics["multi_bypass_specificity"], 0.80)
        self.assertGreaterEqual(metrics["long_agentic_routing_acc"], 0.95)
        self.assertGreaterEqual(metrics["long_agentic_non_bypass_rate"], 0.95)
        self.assertEqual(metrics["n_active_multi_routes"], 8)
        for rname in ROUTE_NAMES:
            self.assertGreaterEqual(metrics["per_route_recall"][rname], 0.75)
        self.assertGreater(float(np.linalg.norm(router.W)), 0.01)
        self.assertLess(float(np.max(np.abs(router.b))), 10.0)

    def test_stratified_and_grouped_splits_no_leakage(self) -> None:
        ds = build_8v_router_subset()
        self.assertEqual(len(ds), 120)
        Y = np.array([ex.labels for ex in ds], dtype=np.float64)
        tr_m, va_m = stratified_multi_split(Y, val_frac=0.2, seed=42)
        self.assertEqual(len(set(tr_m.tolist()) & set(va_m.tolist())), 0)
        self.assertEqual(len(tr_m) + len(va_m), len(Y))
        for r in range(8):
            self.assertTrue(bool(np.any(Y[tr_m, r] > 0.5)))
            self.assertTrue(bool(np.any(Y[va_m, r] > 0.5)))
        self.assertTrue(bool(np.any(Y[tr_m].sum(axis=1) == 0)))
        self.assertTrue(bool(np.any(Y[va_m].sum(axis=1) == 0)))

        groups = [f"task_{i // 10:02d}" for i in range(200)]
        tr_l, va_l = grouped_long_split(200, task_groups=groups, val_frac=0.2, seed=42)
        self.assertEqual(len(set(tr_l.tolist()) & set(va_l.tolist())), 0)
        self.assertEqual(len({groups[i] for i in tr_l} & {groups[i] for i in va_l}), 0)

    def test_generated_v062_artifacts_valid_and_non_placeholder(self) -> None:
        summary_path = ARTIFACTS_DIR / "summary.json"
        if not summary_path.exists():
            self.skipTest("artifacts/v062_bundles/summary.json not generated yet")

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(summary["n_models"], 1)
        expected_think_end = {
            "flint-iq8r": 150007,
            "gemma4-26b-a4b-dflash-i8": 101,
            "gemma4-31b-exl3": 101,
            "qwen3.8-27b-iq4r": 248069,
        }

        rng = np.random.default_rng(99)
        all_f1s = []
        for model_name, rec in summary["models"].items():
            m = rec["metrics"]
            all_f1s.append(m["multi_macro_f1"])
            self.assertGreater(m["multi_macro_f1"], 0.15, f"{model_name} degenerate F1")
            self.assertGreaterEqual(m["multi_bypass_specificity"], 0.90)
            self.assertGreaterEqual(m["long_agentic_routing_acc"], 0.95)
            self.assertGreaterEqual(m["long_agentic_non_bypass_rate"], 0.95)

            routed_path = Path(rec["artifacts"]["bundle_routed"])
            think_only_path = Path(rec["artifacts"]["bundle_think_only"])
            npz_path = Path(rec["artifacts"]["router_npz"])
            self.assertTrue(routed_path.exists())
            self.assertTrue(think_only_path.exists())
            self.assertTrue(npz_path.exists())

            b_routed = read_ocv6_bundle(routed_path)
            b_think = read_ocv6_bundle(think_only_path)
            npz = np.load(npz_path)

            for b in (b_routed, b_think):
                self.assertEqual(b.version, 2)
                self.assertEqual(b.n_routes, 8)
                self.assertEqual(b.n_experts, 8)
                self.assertEqual(b.router_layer, rec["selected_router_layer"])
                self.assertGreater(float(np.linalg.norm(b.router_W)), 1e-4)
                self.assertLess(float(np.max(np.abs(b.router_b))), 10.0)
                if model_name in expected_think_end:
                    self.assertEqual(b.think_end_id, expected_think_end[model_name])
                else:
                    self.assertTrue(b.think_end_id == -1 or b.think_end_id > 0)
                for lid in range(b.lo_layer, b.hi_layer + 1):
                    norms = np.linalg.norm(b.expert_dirs[lid], axis=1)
                    np.testing.assert_allclose(norms, np.ones(8), atol=1e-4)

            self.assertGreater(b_routed.alpha_answer, 0.0)
            self.assertEqual(b_think.alpha_answer, 0.0)
            for r in range(8):
                self.assertEqual(b_routed.route_map[r, 0], -1)
                self.assertEqual(b_routed.route_map[r, 1], 0 if r in THINK_ROUTES else -1)
                self.assertEqual(b_routed.route_map[r, 2], r if r in ANSWER_ROUTES else -1)
                self.assertEqual(b_think.route_map[r, 2], -1)

            rt = LinearRouter(mu=npz["mu"], W=npz["W"], b=npz["b"], route_names=ROUTE_NAMES)
            probes = (b_routed.router_mu[None, :] + 0.5 * rng.standard_normal((16, b_routed.hidden_dim))).astype(
                np.float32
            )
            py_r = rt.route(probes)
            cpp_r = np.array([cpp_route_hidden_ref(b_routed, p) for p in probes], dtype=np.int64)
            np.testing.assert_array_equal(cpp_r, py_r)

        self.assertGreaterEqual(float(np.mean(all_f1s)), 0.85)


if __name__ == "__main__":
    unittest.main()
