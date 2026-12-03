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
                ood_max_orth_res=0.95,
            )
            bp = export_ocv6_bundle(
                tdp / "parity.ocv6", cfg=cfg, router_mu=mu, router_W=W, router_b=b,
                route_map=rmap, ood_basis=ood, expert_dirs=dirs,
            )
            cpp = tdp / "parity.cpp"
            cpp.write_text(
                '#include <cassert>\n'
                '#include <cmath>\n'
                '#include <vector>\n'
                '#include "opencast/runtime/opencast_cast_plugin_hook.h"\n'
                'int main(int argc, char** argv) {\n'
                '  opencast_v06::Ocv6Bundle b;\n'
                '  assert(b.load_file(argv[1]));\n'
                '  std::vector<float> h(32, 0.5f);\n'
                '  const float* v = b.expert_dir(5, 1);\n'
                '  double n0 = 0.0; for (float x : h) n0 += x * x; n0 = std::sqrt(n0);\n'
                '  opencast_v06::apply_cnp_geodesic(h.data(), v, 32, 0.05f, 0.25f, true);\n'
                '  double n1 = 0.0; for (float x : h) n1 += x * x; n1 = std::sqrt(n1);\n'
                '  assert(std::fabs(n0 - n1) < 1e-4);\n'
                '  opencast_v06::RuntimeState st; st.active_route = 0; st.decode_step = 30;\n'
                '  int32_t ex = -1; float al = 0.0f; bool np_f = false;\n'
                '  opencast_v06::compute_phase_steering(b, st, 4, h.data(), ex, al, np_f);\n'
                '  assert(ex == 0 && !np_f && al > 0.02f);\n'
                '  st.decode_step = 80;\n'
                '  opencast_v06::compute_phase_steering(b, st, 4, h.data(), ex, al, np_f);\n'
                '  assert(ex == 1 && np_f && std::fabs(al - 0.02f) < 1e-6f);\n'
                '  return 0;\n'
                '}\n',
                encoding="utf-8",
            )
            bin_p = tdp / "parity"
            subprocess.run(["g++", "-std=c++17", "-O2", f"-I{REPO_ROOT}", str(cpp), "-o", str(bin_p)], check=True)
            subprocess.run([str(bin_p), str(bp)], check=True)


if __name__ == "__main__":
    unittest.main()
