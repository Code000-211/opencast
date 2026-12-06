"""C++17 parity & behavior tests for OpenCAST v0.7 (`.ocv6` v3 + `opencast_cast_plugin_hook.h`)."""
from __future__ import annotations

import math
import shutil
import subprocess
import sys
import unittest
import uuid
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from opencast.export.ocv6_bundle import (
    OCV6_V3_FLAG_LOOP_BRAKE,
    OCV6_V3_FLAG_THINK_EXIT,
    Ocv6ExportConfig,
    Ocv6V3Config,
    export_ocv6_bundle,
    export_ocv6_v3_bundle,
    read_ocv6_bundle,
)

HOOK_HEADER = REPO_ROOT / "opencast" / "runtime" / "opencast_cast_plugin_hook.h"
SCRATCH_ROOT = REPO_ROOT / "artifacts" / "v062_bundles"


class TestV07HookAndBundle(unittest.TestCase):
    def setUp(self) -> None:
        self.work_dir = SCRATCH_ROOT / f".v07_test_{uuid.uuid4().hex[:8]}"
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.gpp = shutil.which("g++")

    def tearDown(self) -> None:
        shutil.rmtree(self.work_dir, ignore_errors=True)

    def _compile_and_run(self, cpp_code: str, args: list[str]) -> str:
        if not self.gpp:
            self.skipTest("g++ not available")
        src = self.work_dir / "harness.cpp"
        exe = self.work_dir / "harness"
        src.write_text(cpp_code, encoding="utf-8")
        subprocess.run([self.gpp, "-std=c++17", "-O2", str(src), "-o", str(exe)], check=True)
        res = subprocess.run([str(exe), *args], check=True, capture_output=True, text=True)
        return res.stdout

    def _make_orth_experts(self, E: int = 64, X: int = 4, lo: int = 6, hi: int = 8):
        rng = np.random.default_rng(42)
        Q, _ = np.linalg.qr(rng.standard_normal((E, X + 2)))
        expert_dirs = {lid: Q[:, :X].T.astype(np.float32) for lid in range(lo, hi + 1)}
        te_dir = {lid: Q[:, X].astype(np.float32) for lid in range(lo, hi + 1)}
        lb_dir = {lid: Q[:, X + 1].astype(np.float32) for lid in range(lo, hi + 1)}
        return expert_dirs, te_dir, lb_dir

    def test_v2_backward_compat_round_trip_and_cpp_load(self) -> None:
        E, R, X = 64, 4, 4
        lo, hi = 6, 8
        expert_dirs, _, _ = self._make_orth_experts(E, X, lo, hi)
        W = np.zeros((R, E), dtype=np.float32)
        for r in range(R):
            W[r, r] = 1.0
        mu = np.zeros(E, dtype=np.float32)
        b = np.zeros(R, dtype=np.float32)
        rmap = [[-1, 0, 1], [-1, 0, 2], [-1, -1, 3], [-1, -1, -1]]
        cfg = Ocv6ExportConfig(
            n_layers=16,
            hidden_dim=E,
            router_layer=5,
            lo_layer=lo,
            hi_layer=hi,
            alpha_think=0.05,
            alpha_answer=0.02,
            cnp_clamp=0.14,
            ood_max_orth_res=0.0,
            think_end_id=150007,
        )
        p = export_ocv6_bundle(
            self.work_dir / "v2.ocv6",
            cfg=cfg,
            router_mu=mu,
            router_W=W,
            router_b=b,
            route_map=rmap,
            ood_basis=np.zeros((0, E), dtype=np.float32),
            expert_dirs=expert_dirs,
        )
        dec = read_ocv6_bundle(p)
        self.assertEqual(dec.version, 2)
        self.assertEqual(dec.think_end_id, 150007)
        np.testing.assert_allclose(dec.expert_alpha_answer, np.full(X, 0.02, dtype=np.float32), atol=1e-6)
        np.testing.assert_allclose(dec.expert_target_cos, np.full((X, 3), 0.14, dtype=np.float32), atol=1e-6)

        out = self._compile_and_run(
            f'#include <cstdio>\n#include <vector>\n#include "{HOOK_HEADER}"\n'
            "int main(int argc, char** argv) {\n"
            "  opencast_v06::Ocv6Bundle b;\n"
            "  if (!b.load_file(argv[1])) return 2;\n"
            "  std::vector<float> h(b.hdr.hidden_dim, 0.0f);\n"
            "  h[0] = 1.0f; h[1] = 0.9f;\n"
            "  auto rd = b.route_hidden_top2(h.data());\n"
            "  std::printf(\"ver=%u r1=%d r2=%d w1=%.3f a1=%.4f c1=%.4f te=%d lb=%d\\n\",\n"
            "    b.hdr.version, rd.r1, rd.r2, rd.w1, b.expert_answer_alpha(1),\n"
            "    b.expert_cnp_clamp(7, 1), b.has_think_exit()?1:0, b.has_loop_brake()?1:0);\n"
            "  return 0;\n"
            "}\n",
            [str(p)],
        )
        self.assertIn("ver=2 r1=0 r2=-1 w1=1.000 a1=0.0200 c1=0.1400 te=0 lb=0", out)

    def test_v3_round_trip_with_all_extensions(self) -> None:
        E, R, X = 64, 4, 4
        lo, hi = 6, 8
        n_layers = 16
        expert_dirs, te_dir, lb_dir = self._make_orth_experts(E, X, lo, hi)
        W = np.eye(R, E, dtype=np.float32)
        mu = np.zeros(E, dtype=np.float32)
        b = np.zeros(R, dtype=np.float32)
        rmap = [[-1, 0, 1], [-1, 0, 2], [-1, 0, 3], [-1, -1, -1]]

        # Pass full (X, n_layers) target_cos to verify automatic band slicing
        full_tcos = np.full((X, n_layers), 0.12, dtype=np.float32)
        full_tcos[1, 6:9] = [0.08, 0.11, 0.15]
        full_tcos[2, 6:9] = [0.06, 0.09, 0.13]
        exp_alpha = np.array([0.0, 0.022, 0.014, 0.0], dtype=np.float32)

        cfg = Ocv6ExportConfig(
            n_layers=n_layers,
            hidden_dim=E,
            router_layer=5,
            lo_layer=lo,
            hi_layer=hi,
            alpha_think=0.06,
            alpha_answer=0.018,
            cnp_clamp=0.16,
            pid_gain=0.50,
            pid_decay=0.90,
            ood_max_orth_res=0.0,
            think_end_id=248069,
        )
        v3 = Ocv6V3Config(
            soft_top2_tau=0.25,
            soft_top2_min_ratio=0.35,
            drift_window=8,
            drift_cos_thresh=0.85,
            think_exit_start=64,
            think_exit_scale=0.035,
            loop_brake_thresh=0.93,
            loop_brake_scale=0.055,
            expert_alpha_answer=exp_alpha,
            expert_target_cos=full_tcos,
            think_exit_dirs=te_dir,
            loop_brake_dirs=lb_dir,
        )
        p = export_ocv6_v3_bundle(
            self.work_dir / "v3.ocv6",
            cfg=cfg,
            v3=v3,
            router_mu=mu,
            router_W=W,
            router_b=b,
            route_map=rmap,
            ood_basis=np.zeros((0, E), dtype=np.float32),
            expert_dirs=expert_dirs,
        )
        dec = read_ocv6_bundle(p)
        self.assertEqual(dec.version, 3)
        self.assertEqual(dec.v3_flags, OCV6_V3_FLAG_THINK_EXIT | OCV6_V3_FLAG_LOOP_BRAKE)
        self.assertAlmostEqual(dec.soft_top2_tau, 0.25, places=6)
        self.assertAlmostEqual(dec.soft_top2_min_ratio, 0.35, places=6)
        self.assertEqual(dec.drift_window, 8)
        self.assertAlmostEqual(dec.drift_cos_thresh, 0.85, places=6)
        self.assertEqual(dec.think_exit_start, 64)
        self.assertAlmostEqual(dec.think_exit_scale, 0.035, places=6)
        self.assertAlmostEqual(dec.loop_brake_thresh, 0.93, places=6)
        self.assertAlmostEqual(dec.loop_brake_scale, 0.055, places=6)
        np.testing.assert_allclose(dec.expert_alpha_answer, exp_alpha, atol=1e-6)
        np.testing.assert_allclose(dec.expert_target_cos, full_tcos[:, 6:9], atol=1e-6)
        assert dec.think_exit_dirs is not None and dec.loop_brake_dirs is not None
        for lid in range(lo, hi + 1):
            np.testing.assert_allclose(dec.think_exit_dirs[lid], te_dir[lid], atol=1e-3)
            np.testing.assert_allclose(dec.loop_brake_dirs[lid], lb_dir[lid], atol=1e-3)

        out = self._compile_and_run(
            f'#include <cstdio>\n#include "{HOOK_HEADER}"\n'
            "int main(int argc, char** argv) {\n"
            "  opencast_v06::Ocv6Bundle b;\n"
            "  if (!b.load_file(argv[1])) return 2;\n"
            "  std::printf(\"ver=%u tau=%.3f win=%d a1=%.4f a2=%.4f c1_6=%.3f c1_8=%.3f te=%d lb=%d\\n\",\n"
            "    b.hdr.version, b.v3_hdr.soft_top2_tau, b.v3_hdr.drift_window,\n"
            "    b.expert_answer_alpha(1), b.expert_answer_alpha(2),\n"
            "    b.expert_cnp_clamp(6, 1), b.expert_cnp_clamp(8, 1),\n"
            "    b.has_think_exit()?1:0, b.has_loop_brake()?1:0);\n"
            "  return 0;\n"
            "}\n",
            [str(p)],
        )
        self.assertIn("ver=3 tau=0.250 win=8 a1=0.0220 a2=0.0140 c1_6=0.080 c1_8=0.150 te=1 lb=1", out)

    def test_cpp17_soft_top2_blending_and_cnp_clamp(self) -> None:
        E, R, X = 64, 4, 4
        lo, hi = 6, 8
        expert_dirs, _, _ = self._make_orth_experts(E, X, lo, hi)
        W = np.eye(R, E, dtype=np.float32)
        mu = np.zeros(E, dtype=np.float32)
        b = np.zeros(R, dtype=np.float32)
        # route 0 -> answer exp 1, route 1 -> answer exp 2, route 2 -> answer -1 (off), route 3 -> answer -1
        rmap = [[-1, 0, 1], [-1, 0, 2], [-1, 0, -1], [-1, -1, -1]]
        exp_alpha = np.array([0.0, 0.030, 0.020, 0.0], dtype=np.float32)
        exp_tcos = np.full((X, 3), 0.16, dtype=np.float32)
        exp_tcos[1, 0] = 0.05  # tight CNP clamp on layer 6 for expert 1
        exp_tcos[2, 0] = 0.09  # distinct CNP clamp on layer 6 for expert 2

        cfg = Ocv6ExportConfig(
            n_layers=16, hidden_dim=E, router_layer=5, lo_layer=lo, hi_layer=hi,
            ood_max_orth_res=0.0, think_end_id=99,
        )
        v3 = Ocv6V3Config(
            soft_top2_tau=0.25,
            soft_top2_min_ratio=0.35,
            expert_alpha_answer=exp_alpha,
            expert_target_cos=exp_tcos,
        )
        p = export_ocv6_v3_bundle(
            self.work_dir / "top2.ocv6",
            cfg=cfg, v3=v3, router_mu=mu, router_W=W, router_b=b, route_map=rmap,
            ood_basis=np.zeros((0, E), dtype=np.float32), expert_dirs=expert_dirs,
        )
        out = self._compile_and_run(
            f'#include <cmath>\n#include <cstdio>\n#include <vector>\n#include "{HOOK_HEADER}"\n'
            "static float cos_sim(const float* a, const float* b, size_t E) {\n"
            "  double ab=0, a2=0, b2=0;\n"
            "  for (size_t i=0; i<E; ++i) { ab += a[i]*b[i]; a2 += a[i]*a[i]; b2 += b[i]*b[i]; }\n"
            "  return (float)(ab / std::sqrt(a2 * b2));\n"
            "}\n"
            "int main(int argc, char** argv) {\n"
            "  opencast_v06::Ocv6Bundle b;\n"
            "  if (!b.load_file(argv[1])) return 2;\n"
            "  const size_t E = b.hdr.hidden_dim;\n"
            "  opencast_v06::SeqTable tab;\n"
            "  // Case A: close positive top-2 (1.0 vs 0.8 -> ratio 0.8 >= 0.35)\n"
            "  std::vector<float> hA(E, 0.0f); hA[0] = 1.0f; hA[1] = 0.8f;\n"
            "  auto rdA = b.route_hidden_top2(hA.data());\n"
            "  auto& stA = tab.reset(1, rdA);\n"
            "  auto rpA = opencast_v06::plan_row(b, stA, true, nullptr);\n"
            "  // Apply on orthogonal vector and verify norm preservation + per-expert CNP clamp\n"
            "  std::vector<float> row(E, 0.0f); row[E-1] = 10.0f;\n"
            "  for (int k = 0; k < 20; ++k) opencast_v06::apply_row_plan(b, 6, rpA, row.data(), E);\n"
            "  double n2 = 0; for (float x : row) n2 += (double)x*x;\n"
            "  float c1 = cos_sim(row.data(), b.expert_dir(6, 1), E);\n"
            "  float c2 = cos_sim(row.data(), b.expert_dir(6, 2), E);\n"
            "  std::printf(\"A r1=%d r2=%d w1=%.4f w2=%.4f e1=%d a1=%.5f e2=%d a2=%.5f norm=%.3f c1=%.4f c2=%.4f\\n\",\n"
            "    rdA.r1, rdA.r2, rdA.w1, rdA.w2, rpA.expert, rpA.alpha, rpA.expert2, rpA.alpha2, std::sqrt(n2), c1, c2);\n"
            "  // Case B: second score too small (1.0 vs 0.2 -> ratio 0.2 < 0.35) -> hard top-1\n"
            "  std::vector<float> hB(E, 0.0f); hB[0] = 1.0f; hB[1] = 0.2f;\n"
            "  auto rdB = b.route_hidden_top2(hB.data());\n"
            "  std::printf(\"B r1=%d r2=%d w1=%.3f\\n\", rdB.r1, rdB.r2, rdB.w1);\n"
            "  // Case C: second route maps to answer -1 (route 2) -> never dilutes e1\n"
            "  std::vector<float> hC(E, 0.0f); hC[0] = 1.0f; hC[2] = 0.9f;\n"
            "  auto rdC = b.route_hidden_top2(hC.data());\n"
            "  auto& stC = tab.reset(2, rdC);\n"
            "  auto rpC = opencast_v06::plan_row(b, stC, true, nullptr);\n"
            "  std::printf(\"C e1=%d a1=%.4f e2=%d\\n\", rpC.expert, rpC.alpha, rpC.expert2);\n"
            "  // Case D: bypass (all scores <= 0) -> never blends\n"
            "  std::vector<float> hD(E, -1.0f);\n"
            "  auto rdD = b.route_hidden_top2(hD.data());\n"
            "  std::printf(\"D r1=%d r2=%d\\n\", rdD.r1, rdD.r2);\n"
            "  return 0;\n"
            "}\n",
            [str(p)],
        )
        lines = {line.split()[0]: line for line in out.strip().splitlines()}
        # Check Case A exact softmax weights: exp((0.8 - 1.0)/0.25) = exp(-0.8)
        e2 = math.exp(-0.8)
        w1_exp = 1.0 / (1.0 + e2)
        w2_exp = e2 / (1.0 + e2)
        partsA = dict(tok.split("=") for tok in lines["A"].split()[1:])
        self.assertEqual(int(partsA["r1"]), 0)
        self.assertEqual(int(partsA["r2"]), 1)
        self.assertAlmostEqual(float(partsA["w1"]), w1_exp, places=3)
        self.assertAlmostEqual(float(partsA["w2"]), w2_exp, places=3)
        self.assertEqual(int(partsA["e1"]), 1)
        self.assertEqual(int(partsA["e2"]), 2)
        self.assertAlmostEqual(float(partsA["a1"]), w1_exp * 0.030, places=4)
        self.assertAlmostEqual(float(partsA["a2"]), w2_exp * 0.020, places=4)
        # Norm preserved (10.0) and per-expert CNP clamps enforced (c1 <= 0.052, c2 <= 0.092)
        self.assertAlmostEqual(float(partsA["norm"]), 10.0, places=2)
        self.assertLessEqual(float(partsA["c1"]), 0.052)
        self.assertGreaterEqual(float(partsA["c1"]), 0.045)
        self.assertLessEqual(float(partsA["c2"]), 0.092)
        self.assertGreaterEqual(float(partsA["c2"]), 0.080)

        self.assertIn("r1=0 r2=-1 w1=1.000", lines["B"])
        self.assertIn("e1=1 a1=0.0300 e2=-1", lines["C"])
        self.assertIn("r1=-1 r2=-1", lines["D"])

    def test_cpp17_closed_loop_pid_think_exit_and_loop_brake(self) -> None:
        E, R, X = 64, 2, 4
        lo, hi = 6, 8
        expert_dirs, te_dir, lb_dir = self._make_orth_experts(E, X, lo, hi)
        W = np.eye(R, E, dtype=np.float32)
        mu = np.zeros(E, dtype=np.float32)
        b = np.zeros(R, dtype=np.float32)
        rmap = [[-1, 0, 1], [-1, -1, -1]]

        cfg = Ocv6ExportConfig(
            n_layers=16, hidden_dim=E, router_layer=5, lo_layer=lo, hi_layer=hi,
            think_ramp_start=2, think_ramp_end=10, alpha_think=0.04, alpha_answer=0.02,
            pid_gain=1.0, pid_decay=0.90, ood_max_orth_res=0.0, think_end_id=777,
        )
        v3 = Ocv6V3Config(
            drift_window=4,
            drift_cos_thresh=0.80,
            think_exit_start=4,
            think_exit_scale=0.04,
            loop_brake_thresh=0.95,
            loop_brake_scale=0.06,
            expert_alpha_answer=[0.0, 0.02, 0.0, 0.0],
            think_exit_dirs=te_dir,
            loop_brake_dirs=lb_dir,
        )
        p = export_ocv6_v3_bundle(
            self.work_dir / "pid.ocv6",
            cfg=cfg, v3=v3, router_mu=mu, router_W=W, router_b=b, route_map=rmap,
            ood_basis=np.zeros((0, E), dtype=np.float32), expert_dirs=expert_dirs,
        )
        out = self._compile_and_run(
            f'#include <cstdio>\n#include <vector>\n#include "{HOOK_HEADER}"\n'
            "int main(int argc, char** argv) {\n"
            "  opencast_v06::Ocv6Bundle b;\n"
            "  if (!b.load_file(argv[1])) return 2;\n"
            "  const size_t E = b.hdr.hidden_dim;\n"
            "  opencast_v06::SeqTable tab;\n"
            "  auto& st = tab.reset(10, 0);\n"
            "  // Steps 1..2: orthogonal productive states -> low drift, pid=0, no loop_brake, no think_exit\n"
            "  std::vector<float> h1(E, 0.0f); h1[0] = 1.0f;\n"
            "  std::vector<float> h2(E, 0.0f); h2[1] = 1.0f;\n"
            "  auto rp1 = opencast_v06::plan_row(b, st, false, h1.data());\n"
            "  auto rp2 = opencast_v06::plan_row(b, st, false, h2.data());\n"
            "  std::printf(\"PROD pid=%.4f te=%.4f lb=%.4f a=%.5f\\n\", st.pid, rp2.think_exit_alpha, rp2.loop_brake_alpha, rp2.alpha);\n"
            "  // Steps 3..5: identical stagnant state -> drift=1.0 -> PID rises, loop_brake fires, think_exit fires at step 4+\n"
            "  std::vector<float> hloop(E, 0.0f); hloop[2] = 1.0f;\n"
            "  opencast_v06::plan_row(b, st, false, hloop.data());\n"
            "  auto rp4 = opencast_v06::plan_row(b, st, false, hloop.data());\n"
            "  auto rp5 = opencast_v06::plan_row(b, st, false, hloop.data());\n"
            "  std::printf(\"LOOP4 pid=%.4f te=%.4f lb=%.4f a=%.5f\\n\", st.pid, rp4.think_exit_alpha, rp4.loop_brake_alpha, rp4.alpha);\n"
            "  std::printf(\"LOOP5 pid=%.4f te=%.4f lb=%.4f a=%.5f\\n\", st.pid, rp5.think_exit_alpha, rp5.loop_brake_alpha, rp5.alpha);\n"
            "  // Step 6: saw_think_end -> switches to answer phase, clears think_exit/loop_brake\n"
            "  auto rp6 = opencast_v06::plan_row(b, st, true, hloop.data());\n"
            "  std::printf(\"ANS answered=%d exp=%d a=%.4f te=%.4f lb=%.4f\\n\",\n"
            "    st.answered?1:0, rp6.expert, rp6.alpha, rp6.think_exit_alpha, rp6.loop_brake_alpha);\n"
            "  return 0;\n"
            "}\n",
            [str(p)],
        )
        lines = {line.split()[0]: dict(tok.split("=") for tok in line.split()[1:]) for line in out.strip().splitlines()}
        # Productive step: zero PID, zero think_exit, zero loop_brake
        self.assertAlmostEqual(float(lines["PROD"]["pid"]), 0.0, places=4)
        self.assertAlmostEqual(float(lines["PROD"]["te"]), 0.0, places=4)
        self.assertAlmostEqual(float(lines["PROD"]["lb"]), 0.0, places=4)
        # Looping steps: PID rises, think_exit active at step 4+, loop_brake fires at step 5 (2nd consec loop)
        self.assertGreater(float(lines["LOOP5"]["pid"]), 0.30)
        self.assertGreater(float(lines["LOOP5"]["a"]), float(lines["PROD"]["a"]))
        self.assertGreater(float(lines["LOOP4"]["te"]), 0.0)
        self.assertGreater(float(lines["LOOP5"]["te"]), float(lines["LOOP4"]["te"]))
        self.assertAlmostEqual(float(lines["LOOP5"]["lb"]), 0.06, places=4)
        # Answer switch: answered=1, exp=1, a=0.02, think_exit=0, loop_brake=0
        self.assertEqual(int(lines["ANS"]["answered"]), 1)
        self.assertEqual(int(lines["ANS"]["exp"]), 1)
        self.assertAlmostEqual(float(lines["ANS"]["a"]), 0.02, places=4)
        self.assertAlmostEqual(float(lines["ANS"]["te"]), 0.0, places=4)
        self.assertAlmostEqual(float(lines["ANS"]["lb"]), 0.0, places=4)

    def test_cpp17_deep_reasoning_protects_think_exit_keeps_loop_brake(self) -> None:
        E, R, X = 64, 2, 4
        lo, hi = 6, 8
        expert_dirs, te_dir, lb_dir = self._make_orth_experts(E, X, lo, hi)
        W = np.eye(R, E, dtype=np.float32)
        mu = np.zeros(E, dtype=np.float32)
        b = np.zeros(R, dtype=np.float32)
        # route 0: anti_overthink (expert 0), route 1: deep_reasoning TTC (expert 3)
        rmap = [[-1, 0, 1], [-1, 3, -1]]

        cfg = Ocv6ExportConfig(
            n_layers=16, hidden_dim=E, router_layer=5, lo_layer=lo, hi_layer=hi,
            think_ramp_start=2, think_ramp_end=10, alpha_think=0.04, alpha_answer=0.02,
            pid_gain=1.0, pid_decay=0.90, ood_max_orth_res=0.0, think_end_id=777,
        )
        v3 = Ocv6V3Config(
            drift_window=4,
            drift_cos_thresh=0.80,
            think_exit_start=3,
            think_exit_scale=0.04,
            loop_brake_thresh=0.95,
            loop_brake_scale=0.06,
            expert_alpha_answer=[0.0, 0.02, 0.0, 0.0],
            think_exit_dirs=te_dir,
            loop_brake_dirs=lb_dir,
        )
        p = export_ocv6_v3_bundle(
            self.work_dir / "ttc_protect.ocv6",
            cfg=cfg, v3=v3, router_mu=mu, router_W=W, router_b=b, route_map=rmap,
            ood_basis=np.zeros((0, E), dtype=np.float32), expert_dirs=expert_dirs,
        )
        out = self._compile_and_run(
            f'#include <cstdio>\n#include <vector>\n#include "{HOOK_HEADER}"\n'
            "int main(int argc, char** argv) {\n"
            "  opencast_v06::Ocv6Bundle b;\n"
            "  if (!b.load_file(argv[1])) return 2;\n"
            "  const size_t E = b.hdr.hidden_dim;\n"
            "  opencast_v06::SeqTable tab;\n"
            "  std::vector<float> hloop(E, 0.0f); hloop[2] = 1.0f;\n"
            "  // Seq 1: deep_reasoning route 1 ([-1, 3, -1]) looping past think_exit_start=3\n"
            "  auto& st_dr = tab.reset(1, 1);\n"
            "  opencast_v06::RowPlan rp_dr;\n"
            "  for (int i = 0; i < 5; ++i) rp_dr = opencast_v06::plan_row(b, st_dr, false, hloop.data());\n"
            "  std::printf(\"DR exp=%d norm=%d te=%.5f lb=%.5f consec=%d\\n\",\n"
            "    rp_dr.expert, rp_dr.norm_preserve?1:0, rp_dr.think_exit_alpha, rp_dr.loop_brake_alpha, st_dr.consec_loop);\n"
            "  // Seq 2: anti_overthink route 0 ([-1, 0, 1]) looping past think_exit_start=3\n"
            "  auto& st_ao = tab.reset(2, 0);\n"
            "  opencast_v06::RowPlan rp_ao;\n"
            "  for (int i = 0; i < 5; ++i) rp_ao = opencast_v06::plan_row(b, st_ao, false, hloop.data());\n"
            "  std::printf(\"AO exp=%d norm=%d te=%.5f lb=%.5f consec=%d\\n\",\n"
            "    rp_ao.expert, rp_ao.norm_preserve?1:0, rp_ao.think_exit_alpha, rp_ao.loop_brake_alpha, st_ao.consec_loop);\n"
            "  return 0;\n"
            "}\n",
            [str(p)],
        )
        lines = {line.split()[0]: dict(tok.split("=") for tok in line.split()[1:]) for line in out.strip().splitlines()}
        # deep_reasoning (expert 3): think_exit MUST stay 0.0, loop_brake MUST still fire
        self.assertEqual(int(lines["DR"]["exp"]), 3)
        self.assertEqual(int(lines["DR"]["norm"]), 1)
        self.assertAlmostEqual(float(lines["DR"]["te"]), 0.0, places=5)
        self.assertAlmostEqual(float(lines["DR"]["lb"]), 0.06, places=4)
        self.assertGreaterEqual(int(lines["DR"]["consec"]), 2)
        # anti_overthink (expert 0): both think_exit and loop_brake fire as before
        self.assertEqual(int(lines["AO"]["exp"]), 0)
        self.assertEqual(int(lines["AO"]["norm"]), 0)
        self.assertGreater(float(lines["AO"]["te"]), 0.0)
        self.assertAlmostEqual(float(lines["AO"]["lb"]), 0.06, places=4)


if __name__ == "__main__":
    unittest.main()
