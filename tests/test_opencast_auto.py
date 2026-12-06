"""Offline unit tests for scripts/opencast_auto.py (OpenCAST v0.7 Auto CLI)."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import shutil
import tempfile
import threading
import unittest

import numpy as np

from opencast.export.ocv6_bundle import read_ocv6_bundle
from opencast.extract.cast_v3_profiles import CAST_V3_PROFILES, build_route_map_matrix
from opencast.optimize.lgbm_optimizer import LightGBMAutoOptimizer
from scripts.opencast_auto import (
    DEFAULT_META_DB,
    PipelineState,
    RadianceServerHandle,
    _detect_think_end_id,
    _extract_eval_summary_metrics,
    _pick_anti_overthink_route,
    _strict_zero_regression_prune,
    build_arg_parser,
    main,
    run_pipeline,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRATCH_PARENT = REPO_ROOT / "artifacts" / "lgbm_v3"


class _MockRadianceHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        content = body.get("content", "")
        if self.path == "/tokenize":
            tokens = [151668] if content == "</think>" else [10, 20]
            payload = json.dumps({"tokens": tokens}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        self.send_response(404)
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        return


class TestOpenCASTAuto(unittest.TestCase):
    def setUp(self) -> None:
        SCRATCH_PARENT.mkdir(parents=True, exist_ok=True)
        # Strictly keep temporary test dirs inside artifacts/lgbm_v3 (NEVER /tmp)
        self._tmp = tempfile.TemporaryDirectory(
            prefix="_auto_test_", dir=str(SCRATCH_PARENT)
        )
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_state_checkpoint_and_resume(self) -> None:
        mdir = self.tmp_dir / "qwen3.8-27b-iq4r"
        st = PipelineState(mdir, "qwen3.8-27b-iq4r", resume=True)
        self.assertFalse(st.is_done("phase0_setup"))
        st.mark_done("phase0_setup", {"think_end_id": 151668})
        self.assertTrue((mdir / "state.json").exists())

        st2 = PipelineState(mdir, "qwen3.8-27b-iq4r", resume=True)
        self.assertTrue(st2.is_done("phase0_setup"))
        self.assertEqual(st2.get_phase("phase0_setup")["think_end_id"], 151668)

        st3 = PipelineState(mdir, "qwen3.8-27b-iq4r", resume=False)
        self.assertFalse(st3.is_done("phase0_setup"))

    def test_mock_server_detect_think_end_id(self) -> None:
        srv = HTTPServer(("127.0.0.1", 0), _MockRadianceHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            tid = _detect_think_end_id(f"http://127.0.0.1:{port}", model_name="mock")
            self.assertEqual(tid, 151668)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_radiance_server_config_no_tmp(self) -> None:
        handle = RadianceServerHandle(
            model_path="/home/code/models/flint-iq8r/flint-iq8r.rad",
            work_dir=self.tmp_dir / "srv",
            port=8099,
            gpus="0,1",
            tp=2,
        )
        cfg = handle.write_config(tag="unit")
        self.assertTrue(cfg.exists())
        self.assertNotIn("/tmp", str(cfg))
        txt = cfg.read_text(encoding="utf-8")
        self.assertIn("port: 8099", txt)
        self.assertIn("tp: 2", txt)
        self.assertIn("control-vector: off", txt)

    def test_pick_anti_overthink_route_never_bypass(self) -> None:
        for pname, prof in CAST_V3_PROFILES.items():
            rmap = build_route_map_matrix(pname).tolist()
            r_idx = _pick_anti_overthink_route(prof.route_names, rmap)
            self.assertIsNotNone(r_idx, f"Profile {pname} must have an anti_overthink route")
            assert r_idx is not None
            self.assertEqual(rmap[r_idx][1], 0, f"Profile {pname} route {r_idx} must have think==0")
            self.assertNotEqual(rmap[r_idx], [-1, -1, -1], f"Profile {pname} must never map long_gen to bypass")

    def test_extract_eval_summary_metrics_reads_mean_total_tok(self) -> None:
        raw = {
            "macro_score": 0.6125,
            "domains": {
                "ifeval": {"score": 0.80, "mean_total_tok": 620.0},
                "wildbench": {"score": 0.55, "mean_total_tok": 940.0},
                "gpqa": {"score": 0.40, "mean_total_tok": 1800.0},
            },
        }
        out = _extract_eval_summary_metrics(raw)
        self.assertAlmostEqual(out["macro_score"], 0.6125, places=4)
        self.assertAlmostEqual(out["mean_tokens"], (620.0 + 940.0 + 1800.0) / 3.0, places=2)
        self.assertGreater(out["mean_tokens"], 0.0)

    def test_strict_zero_regression_prune_uses_profile_route_domain_map(self) -> None:
        stock = {
            "domains": {
                "ifeval": {"score": 0.70, "mean_total_tok": 800.0},
                "simpleqa": {"score": 0.20, "mean_total_tok": 400.0},
                "wildbench": {"score": 0.50, "mean_total_tok": 900.0},
                "short_qa_control": {"score": 1.00, "mean_total_tok": 100.0},
            }
        }
        steered = {
            "domains": {
                "ifeval": {"score": 0.76, "mean_total_tok": 700.0},       # improved -> keep
                "simpleqa": {"score": 0.15, "mean_total_tok": 395.0},     # regressed >1.5pp -> prune
                "wildbench": {"score": 0.55, "mean_total_tok": 750.0},    # improved -> keep
                "short_qa_control": {"score": 1.00, "mean_total_tok": 95.0},
            }
        }
        # In `universal`, route 2 is `source_grounded` (-> simpleqa) and route 7 is `structured_extraction` (-> ifeval)
        uni_rmap = build_route_map_matrix("universal").tolist()
        alphas = np.full((8,), 0.018, dtype=np.float32)
        p_rmap, p_alphas, pruned = _strict_zero_regression_prune(
            stock, steered, uni_rmap, alphas, profile_name="universal", tolerance=0.015
        )
        self.assertIn(2, pruned)
        self.assertEqual(p_rmap[2][2], -1)
        self.assertEqual(float(p_alphas[2]), 0.0)
        self.assertNotIn(7, pruned)
        self.assertEqual(p_rmap[7][2], 7)

    def test_full_dry_run_pipeline_resume_lean_v3_and_metadb_append(self) -> None:
        work_dir = self.tmp_dir / "work"
        meta_db = self.tmp_dir / "lgbm_v3_meta_db.jsonl"
        if DEFAULT_META_DB.exists():
            shutil.copy2(DEFAULT_META_DB, meta_db)
            initial_n = len(LightGBMAutoOptimizer.load_db(meta_db).trials)
        else:
            initial_n = 0

        argv = [
            "--model", "qwen3.8-27b-iq4r",
            "--profiles", "universal", "dev",
            "--per-domain", "50",
            "--work-dir", str(work_dir),
            "--meta-db", str(meta_db),
            "--dry-run",
            "--seed", "42",
        ]
        args = build_arg_parser().parse_args(argv)
        res = run_pipeline(args)

        # Phase 0 uses lean defaults (no dummy hidden_dim=4096 LightGBM call)
        self.assertEqual(res["phase0"]["think_end_id"], 151668)
        self.assertEqual(res["phase0"]["warmstart"]["source"], "lean_defaults")
        # Phase 1 uses real measured features for LightGBM warmstart
        self.assertEqual(res["phase1"]["warmstart"]["source"], "lgbm_v3_measured_phase1")
        lo_l, hi_l = res["phase1"]["steering_band"]
        self.assertEqual(hi_l - lo_l + 1, 6)
        self.assertEqual(res["phase2"]["unique_specialists_count"], 11)

        # Verify per-profile routers, non-bypass long_gen target, and lean .ocv6 v3 bundles
        for pname in ("universal", "dev"):
            p2_prof = res["phase2"]["profiles"][pname]
            self.assertTrue(Path(p2_prof["router_npz"]).exists())
            lg_r = p2_prof["long_gen_target_route"]
            self.assertEqual(p2_prof["route_map"][lg_r][1], 0)
            self.assertNotEqual(p2_prof["route_map"][lg_r], [-1, -1, -1])

            final_b = Path(res["phase3"]["profiles"][pname]["final_bundle"])
            self.assertTrue(final_b.exists())
            parsed = read_ocv6_bundle(final_b)
            self.assertEqual(parsed.version, 3)
            self.assertEqual(parsed.router_layer, res["phase1"]["router_layer"])
            # Lean defaults: soft_top2_tau=0, drift_window=0, think_exit_scale=0, loop_brake_scale=0
            self.assertAlmostEqual(parsed.soft_top2_tau, 0.0, places=6)
            self.assertEqual(parsed.drift_window, 0)
            self.assertAlmostEqual(parsed.think_exit_scale, 0.0, places=6)
            self.assertAlmostEqual(parsed.loop_brake_scale, 0.0, places=6)
            self.assertIsNotNone(parsed.expert_alpha_answer)
            self.assertIsNotNone(parsed.expert_target_cos)
            self.assertGreaterEqual(float(np.min(parsed.expert_target_cos)), 0.039)
            self.assertLessEqual(float(np.max(parsed.expert_target_cos)), 0.251)

        # Verify Meta-DB appended +1 trial with honest prefill_kl == 0.0 (not fake 110*a^2)
        p4 = res["phase4"]
        self.assertEqual(p4["meta_db_trials_before"], initial_n)
        self.assertEqual(p4["meta_db_trials_after"], initial_n + 1)
        reloaded = LightGBMAutoOptimizer.load_db(meta_db)
        self.assertEqual(len(reloaded.trials), initial_n + 1)
        self.assertAlmostEqual(reloaded.trials[-1].prefill_kl, 0.0, places=6)

        # Re-running with resume=True skips all phases without double-appending Meta-DB
        rc = main(argv)
        self.assertEqual(rc, 0)
        self.assertEqual(len(LightGBMAutoOptimizer.load_db(meta_db).trials), initial_n + 1)


if __name__ == "__main__":
    unittest.main()
