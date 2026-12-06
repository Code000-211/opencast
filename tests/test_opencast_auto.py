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
from opencast.optimize.lgbm_optimizer import LightGBMAutoOptimizer
from scripts.opencast_auto import (
    DEFAULT_META_DB,
    PipelineState,
    RadianceServerHandle,
    _detect_think_end_id,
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

        # Reload with resume=True
        st2 = PipelineState(mdir, "qwen3.8-27b-iq4r", resume=True)
        self.assertTrue(st2.is_done("phase0_setup"))
        self.assertEqual(st2.get_phase("phase0_setup")["think_end_id"], 151668)

        # Reload with resume=False resets state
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

    def test_strict_zero_regression_prune(self) -> None:
        stock = {
            "domains": {
                "ifeval": {"score": 0.70, "mean_tokens": 800.0},
                "simpleqa": {"score": 0.20, "mean_tokens": 400.0},
                "short_qa_control": {"score": 1.00, "mean_tokens": 100.0},
            }
        }
        steered = {
            "domains": {
                "ifeval": {"score": 0.76, "mean_tokens": 700.0},       # improved -> keep
                "simpleqa": {"score": 0.15, "mean_tokens": 395.0},     # regressed >1.5pp -> prune
                "short_qa_control": {"score": 1.00, "mean_tokens": 95.0},
            }
        }
        rmap = [
            [-1, 0, -1],
            [-1, 0, 1],
            [-1, 0, 2],
            [-1, 0, 3],
            [-1, 0, 4],
            [-1, 0, 5],  # simpleqa -> should be pruned
            [-1, 0, 6],  # ifeval -> should be kept
            [-1, 0, 7],
        ]
        alphas = np.full((8,), 0.018, dtype=np.float32)
        p_rmap, p_alphas, pruned = _strict_zero_regression_prune(
            stock, steered, rmap, alphas, tolerance=0.015
        )
        self.assertIn(5, pruned)
        self.assertEqual(p_rmap[5][2], -1)
        self.assertEqual(float(p_alphas[5]), 0.0)
        self.assertNotIn(6, pruned)
        self.assertEqual(p_rmap[6][2], 6)

    def test_full_dry_run_pipeline_resume_and_metadb_append(self) -> None:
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

        # Verify all 5 phases completed and checkpointed
        self.assertEqual(res["phase0"]["think_end_id"], 151668)
        lo_l, hi_l = res["phase1"]["steering_band"]
        self.assertEqual(hi_l - lo_l + 1, 6)
        self.assertEqual(res["phase2"]["unique_specialists_count"], 11)  # 16 slots -> 11 unique specialists

        # Verify init & final .ocv6 v3 bundles exist & parse cleanly via read_ocv6_bundle
        for pname in ("universal", "dev"):
            init_b = Path(res["phase2"]["profiles"][pname]["init_bundle"])
            final_b = Path(res["phase3"]["profiles"][pname]["final_bundle"])
            self.assertTrue(init_b.exists())
            self.assertTrue(final_b.exists())
            self.assertEqual(final_b.read_bytes()[:4], b"OCV6")
            parsed = read_ocv6_bundle(final_b)
            self.assertEqual(parsed.version, 3)
            self.assertIsNotNone(parsed.expert_alpha_answer)
            self.assertIsNotNone(parsed.expert_target_cos)
            self.assertGreaterEqual(float(np.min(parsed.expert_target_cos)), 0.039)
            self.assertLessEqual(float(np.max(parsed.expert_target_cos)), 0.251)
            self.assertIsNotNone(parsed.think_exit_dirs)
            self.assertIsNotNone(parsed.loop_brake_dirs)

        # Verify Meta-DB appended +1 trial and report written
        p4 = res["phase4"]
        self.assertEqual(p4["meta_db_trials_before"], initial_n)
        self.assertEqual(p4["meta_db_trials_after"], initial_n + 1)
        self.assertTrue(Path(p4["report_md"]).exists())
        self.assertTrue(Path(p4["report_json"]).exists())

        # Re-running with resume=True skips all phases without double-appending Meta-DB
        rc = main(argv)
        self.assertEqual(rc, 0)
        reloaded = LightGBMAutoOptimizer.load_db(meta_db)
        self.assertEqual(len(reloaded.trials), initial_n + 1)


if __name__ == "__main__":
    unittest.main()
