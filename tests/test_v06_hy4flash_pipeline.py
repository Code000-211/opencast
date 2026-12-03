"""Unit tests for OpenCAST v0.6:
  1. Historical HY4-Flash importer (`hy4flash_importer.py`)
  2. On-Policy Decode-Contrastive extraction & Hy4Flash utility (`decode_contrastive.py`)
  3. LightGBM v3 (`within_model_rank` + Decode-Loop features + LOMO CV)
  4. Binary `.ocv6` exporter + C++17 `opencast_cast_plugin_hook.h` parity (`g++`)
"""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from opencast.export.ocv6_bundle import Ocv6ExportConfig, export_ocv6_bundle
from opencast.extract.decode_contrastive import (
    compute_decode_cosine_drift,
    compute_hy4flash_utility,
    compute_think_and_loop_stats,
    extract_decode_contrastive_direction,
)
from opencast.optimize.hy4flash_importer import import_hy4flash_into_lgbm_db, load_all_hy4flash_experiments
from opencast.optimize.lgbm_optimizer import LightGBMAutoOptimizer
from opencast.optimize.meta_calibrator import ModelPrefillProfile


REPO_ROOT = Path(__file__).resolve().parents[1]


class TestOpenCASTv06Pipeline(unittest.TestCase):
    def test_hy4flash_importer_all_20_configs(self):
        hy4_dir = REPO_ROOT / "examples" / "hy4flash_historical"
        sums, recs = load_all_hy4flash_experiments(hy4_dir)
        self.assertEqual(len(sums), 20)
        self.assertEqual(len(recs), 20)
        top = max(sums, key=lambda x: x.pareto_score)
        self.assertEqual(top.name, "cast_8expert_dev_v3_think_exit")
        self.assertTrue(top.has_think_exit)
        self.assertEqual(top.steering_mode, "geodesic")

        with tempfile.TemporaryDirectory() as td:
            db_p = Path(td) / "lgbm_v3.jsonl"
            info = import_hy4flash_into_lgbm_db(hy4_dir, db_p)
            self.assertEqual(info["imported_count"], 20)
            self.assertGreaterEqual(info["db_records_after"], 20)
            opt = LightGBMAutoOptimizer.load_db(db_p)
            opt.fit(seed=42)
            prof = ModelPrefillProfile(
                model_id="unseen-test-model",
                num_layers=48,
                hidden_dim=4096,
                median_h_norm=80.0,
                norm_style="pre_norm",
                think_token_ratio=0.78,
                decode_cosine_drift=0.11,
                loop_entropy=0.39,
            )
            suggs = opt.suggest_v06_phase_split(prof, n_candidates=128, top_k=2, seed=42)
            self.assertEqual(len(suggs), 2)
            self.assertGreater(suggs[0].alpha_think, suggs[0].alpha_answer)
            lomo = opt.evaluate_lomo_cv(seed=42)
            self.assertGreaterEqual(lomo["n_models"], 2)

    def test_decode_contrastive_and_hy4flash_utility(self):
        rng = np.random.default_rng(123)
        D = 64
        true_dir = rng.normal(size=D).astype(np.float32)
        true_dir /= np.linalg.norm(true_dir)
        short_acts = rng.normal(scale=0.3, size=(32, D)).astype(np.float32) + 2.0 * true_dir
        long_acts = rng.normal(scale=0.3, size=(32, D)).astype(np.float32) - 2.0 * true_dir

        u = extract_decode_contrastive_direction(short_acts, long_acts, prefill_dir=true_dir, decode_blend=0.65)
        self.assertAlmostEqual(float(np.linalg.norm(u)), 1.0, places=5)
        self.assertGreater(float(np.dot(u, true_dir)), 0.90)

        tr, ent = compute_think_and_loop_stats([
            "<think>check again check again check again check again</think>42",
            "<think>short direct derivation</think>done",
        ])
        self.assertGreater(tr, 0.5)
        self.assertLess(ent, 0.95)
        drift = compute_decode_cosine_drift(short_acts)
        self.assertGreater(drift, 0.0)
        self.assertLess(drift, 1.0)

        # Hy4Flash Balanced-Aggressive utility invariants
        self.assertEqual(compute_hy4flash_utility(0.5, 0.5, 1000, 1000), 0.0)
        self.assertEqual(compute_hy4flash_utility(0.5, 0.9, 1000, 500, degenerated=True), -1.5)
        u_sweet = compute_hy4flash_utility(0.5, 0.6, 1000, 600)  # +10% score, -40% tokens
        u_reg = compute_hy4flash_utility(0.5, 0.3, 1000, 600)    # -20% score, -40% tokens
        self.assertGreater(u_sweet, 0.5)
        self.assertLess(u_reg, 0.0)

    def test_ocv6_cpp17_plugin_hook_parity(self):
        """Per-sequence state + real </think> detection + geodesic norm preservation (g++ C++17)."""
        if shutil.which("g++") is None:
            self.skipTest("g++ not available")
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            rng = np.random.default_rng(9)
            E, R, X, K = 32, 4, 4, 4
            mu = np.zeros(E, dtype=np.float32)
            W = np.eye(R, E, dtype=np.float32)
            b = np.full(R, 10.0, dtype=np.float32)
            rmap = [[-1, 0, 1], [-1, 0, 2], [-1, 0, 3], [-1, -1, -1]]
            Q, _ = np.linalg.qr(rng.normal(size=(E, K)))
            ood = Q.T.astype(np.float32)
            dirs = {l: rng.normal(size=(X, E)).astype(np.float32) for l in range(4, 8)}
            cfg = Ocv6ExportConfig(
                n_layers=12, hidden_dim=E, router_layer=3, lo_layer=4, hi_layer=7,
                think_ramp_start=10, think_ramp_end=50, think_phase_cap=60,
                alpha_think=0.06, alpha_answer=0.02, cnp_clamp=0.18, pid_gain=0.4,
                ood_max_orth_res=0.95, think_end_id=777,
            )
            bp = export_ocv6_bundle(
                tdp / "parity.ocv6", cfg=cfg, router_mu=mu, router_W=W, router_b=b,
                route_map=rmap, ood_basis=ood, expert_dirs=dirs,
            )
            cpp = tdp / "parity.cpp"
            cpp.write_text(
                '#include <cassert>\n#include <cmath>\n#include <vector>\n'
                '#include "opencast/runtime/opencast_cast_plugin_hook.h"\n'
                'using namespace opencast_v06;\n'
                'int main(int argc, char** argv) {\n'
                '  Ocv6Bundle b; assert(b.load_file(argv[1]));\n'
                '  assert(sizeof(Ocv6Header) == 88 && b.hdr.think_end_id == 777);\n'
                '  std::vector<float> h(32, 0.5f);\n'
                '  // norm preservation\n'
                '  const float* v = b.expert_dir(5, 1);\n'
                '  double n0 = 0; for (float x : h) n0 += x*x;\n'
                '  apply_cnp_geodesic(h.data(), v, 32, 0.05f, 0.25f, true);\n'
                '  double n1 = 0; for (float x : h) n1 += x*x;\n'
                '  assert(std::fabs(std::sqrt(n0) - std::sqrt(n1)) < 1e-4);\n'
                '  // two interleaved sequences must not disturb each other\n'
                '  SeqTable tab; tab.reset(11, 0); tab.reset(22, 1);\n'
                '  SeqState* a = tab.find(11); SeqState* c2 = tab.find(22);\n'
                '  for (int i = 0; i < 30; ++i) { RowPlan p = plan_row(b, *a, false, h.data()); assert(p.expert == 0 && !p.norm_preserve && p.alpha > 0.0f); if (i == 29) assert(p.alpha > 0.02f); }\n'
                '  assert(a->step == 30 && c2->step == 0 && !c2->answered);\n'
                '  // </think> token flips ONLY the sequence that saw it\n'
                '  RowPlan pa = plan_row(b, *a, true, h.data());\n'
                '  assert(a->answered && pa.expert == 1 && pa.norm_preserve && std::fabs(pa.alpha - 0.02f) < 1e-6f);\n'
                '  RowPlan pc = plan_row(b, *c2, false, h.data());\n'
                '  assert(!c2->answered && pc.expert == 0);\n'
                '  // step-cap must NOT fire when think_end_id is known (100 steps > cap 60)\n'
                '  SeqState& d = tab.reset(33, 2);\n'
                '  for (int i = 0; i < 100; ++i) plan_row(b, d, false, h.data());\n'
                '  assert(!d.answered);\n'
                '  // bypass route -> no steering\n'
                '  SeqState& e = tab.reset(44, -1); RowPlan pe = plan_row(b, e, false, h.data()); assert(pe.expert == -1);\n'
                '  return 0;\n}\n',
                encoding="utf-8",
            )
            bin_p = tdp / "parity"
            subprocess.run(["g++", "-std=c++17", "-O2", f"-I{REPO_ROOT}", str(cpp), "-o", str(bin_p)], check=True)
            subprocess.run([str(bin_p), str(bp)], check=True)

    def test_linear_router_trains_and_matches_cpp_scores(self):
        """Numpy ridge router separates routes on offset-heavy features and the C++ route_hidden agrees."""
        from opencast.router.linear_router import train_linear_router

        rng = np.random.default_rng(0)
        E, R, N = 64, 4, 600
        centers = rng.normal(size=(R, E)) * 2.0
        Y = np.zeros((N, R))
        X = rng.normal(size=(N, E)) + 40.0  # large common offset, like real residual streams
        for i in range(N):
            k = int(rng.integers(0, R + 1))  # k == R -> bypass (no label)
            if k < R:
                Y[i, k] = 1.0
                X[i] += centers[k]
        rt = train_linear_router(X, Y, d_pca=48)
        self.assertGreater(rt.metrics["macro_f1"], 0.9)
        self.assertGreater(rt.metrics["bypass_specificity"], 0.85)
        py_route = rt.route(X[:50])

        if shutil.which("g++") is None:
            return
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            dirs = {l: rng.normal(size=(R, E)).astype(np.float32) for l in range(2, 4)}
            cfg = Ocv6ExportConfig(n_layers=6, hidden_dim=E, router_layer=1, lo_layer=2, hi_layer=3,
                                   min_route_margin=0.0, ood_max_orth_res=0.0, think_end_id=5)
            bp = export_ocv6_bundle(tdp / "r.ocv6", cfg=cfg, router_mu=rt.mu, router_W=rt.W, router_b=rt.b,
                                    route_map=[[-1, 0, -1]] * R, ood_basis=np.zeros((0, E), np.float32), expert_dirs=dirs)
            np.asarray(X[:50], dtype=np.float32).tofile(tdp / "x.bin")
            (tdp / "r.cpp").write_text(
                '#include <cstdio>\n#include <vector>\n#include "opencast/runtime/opencast_cast_plugin_hook.h"\n'
                'int main(int, char** a) { opencast_v06::Ocv6Bundle b; if (!b.load_file(a[1])) return 2;\n'
                '  FILE* f = std::fopen(a[2], "rb"); std::vector<float> x(50 * b.hdr.hidden_dim);\n'
                '  if (std::fread(x.data(), 4, x.size(), f) != x.size()) return 3;\n'
                '  for (int i = 0; i < 50; ++i) std::printf("%d\\n", (int)b.route_hidden(&x[(size_t)i * b.hdr.hidden_dim]));\n'
                '  return 0; }\n', encoding="utf-8")
            subprocess.run(["g++", "-std=c++17", "-O2", f"-I{REPO_ROOT}", str(tdp / "r.cpp"), "-o", str(tdp / "r")], check=True)
            out = subprocess.check_output([str(tdp / "r"), str(bp), str(tdp / "x.bin")], text=True).split()
            cpp_route = np.array([int(v) for v in out])
            self.assertGreaterEqual(float(np.mean(cpp_route == py_route)), 0.98)


if __name__ == "__main__":
    unittest.main()
