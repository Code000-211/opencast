"""Offline unit tests for the Multi-Domain 8-Expert Evaluator + HY4-Flash Pruning Gate.

Covers:
  1. Deterministic stratified dataset loading from `hy4-full-eval/data/`
  2. All 6 domain scorers (IFEval, WildBench, SimpleQA, GPQA, BFCL, Short QA control)
  3. Async concurrent OpenAI-compatible Radiance client (via local mock HTTP server)
  4. HY4-Flash Pruning Gate (`compute_pruned_route_map`) + `.ocv6` binary round-trip
"""
from __future__ import annotations

import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import sys
import threading
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
for p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_multidomain_experts as eme  # noqa: E402
from opencast.export.ocv6_bundle import (  # noqa: E402
    Ocv6ExportConfig,
    Ocv6V3Config,
    export_ocv6_bundle,
    export_ocv6_v3_bundle,
)
from opencast.extract.cast_v3_profiles import CAST_V3_PROFILES  # noqa: E402


DATA_DIR = Path("/root/.gemini/antigravity-cli/scratch/hy4-full-eval/data")
TEST_WORK_DIR = REPO_ROOT / ".test_multidomain_work"


class _MockRadianceHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        has_tools = bool(body.get("tools"))
        prompt_text = body["messages"][-1]["content"]

        if has_tools:
            fn_name = body["tools"][0]["function"]["name"]
            msg = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": fn_name, "arguments": "{}"},
                    }
                ],
            }
        elif "Final Answer:" in prompt_text:
            msg = {"role": "assistant", "content": "<think>Quick check.</think>Final Answer: \\boxed{A}"}
        else:
            msg = {"role": "assistant", "content": "<think>Brief thought.</think>Paris is the capital of France."}

        resp = {
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 20,
                "completion_tokens": 12,
                "completion_tokens_details": {"reasoning_tokens": 4},
            },
        }
        raw = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class TestMultidomainDatasetLoading(unittest.TestCase):
    def test_stratified_loader_counts_and_determinism(self) -> None:
        self.assertTrue(DATA_DIR.exists(), f"Missing dataset dir: {DATA_DIR}")
        p1 = eme.build_multidomain_benchmark(DATA_DIR, per_domain=17, seed=42)
        p2 = eme.build_multidomain_benchmark(DATA_DIR, per_domain=17, seed=42)
        p3 = eme.build_multidomain_benchmark(DATA_DIR, per_domain=17, seed=99)

        self.assertEqual(len(p1), 102)
        self.assertEqual([x.id for x in p1], [x.id for x in p2])
        self.assertNotEqual([x.id for x in p1], [x.id for x in p3])

        by_dom: dict[str, list[eme.EvalPrompt]] = {}
        for x in p1:
            by_dom.setdefault(x.domain, []).append(x)
            self.assertTrue(x.target_experts)
            for exp in x.target_experts:
                self.assertIn(exp, eme.EXTENDED_8_ROUTES)

        self.assertEqual(
            set(by_dom.keys()),
            {"ifeval", "wildbench", "simpleqa", "gpqa", "bfcl", "short_qa_control"},
        )
        for dom, items in by_dom.items():
            self.assertEqual(len(items), 17, f"Domain {dom} count mismatch")

        # Stratification checks
        wb_tags = {x.meta["primary_tag"] for x in by_dom["wildbench"]}
        self.assertGreaterEqual(len(wb_tags), 4)

        bfcl_cats = {x.meta["cat"] for x in by_dom["bfcl"]}
        self.assertEqual(bfcl_cats, {"live_simple", "live_multiple", "live_irrelevance"})
        for x in by_dom["bfcl"]:
            self.assertIsInstance(x.tools, list)
            self.assertGreater(len(x.tools), 0)
            self.assertEqual(x.tools[0]["type"], "function")


class TestMultidomainScorers(unittest.TestCase):
    def test_ifeval_scorer_real_prompt(self) -> None:
        prompts = eme.load_ifeval_prompts(DATA_DIR, n=5, seed=42)
        self.assertEqual(len(prompts), 5)
        for p in prompts:
            res = eme.score_ifeval(p, "<think>plan</think>Hello world. This is a sample response.", data_dir=DATA_DIR)
            self.assertIn("inst_strict_acc", res)
            self.assertGreaterEqual(res["score"], 0.0)
            self.assertLessEqual(res["score"], 1.0)

        # Synthetic verifiable constraint: punctuation:no_comma
        synth = eme.EvalPrompt(
            id="ifeval_synth",
            domain="ifeval",
            target_experts=["structured_format"],
            messages=[{"role": "user", "content": "Write without commas."}],
            meta={
                "key": 999999,
                "prompt": "Write without commas.",
                "instruction_id_list": ["punctuation:no_comma"],
                "kwargs": [{}],
            },
        )
        ok_res = eme.score_ifeval(synth, "<think>a, b, c</think>Clean sentence without punctuation marks.", data_dir=DATA_DIR)
        bad_res = eme.score_ifeval(synth, "This sentence, however, has commas.", data_dir=DATA_DIR)
        self.assertTrue(ok_res["prompt_strict"])
        self.assertEqual(ok_res["score"], 1.0)
        self.assertFalse(bad_res["prompt_strict"])
        self.assertEqual(bad_res["score"], 0.0)

    def test_wildbench_scorer(self) -> None:
        p = eme.EvalPrompt(
            id="wb_1",
            domain="wildbench",
            target_experts=["anti_slop", "creative_voice"],
            messages=[{"role": "user", "content": "Write a short paragraph about rain."}],
            meta={"primary_tag": "Creative Writing", "prompt_has_cjk": False},
        )
        clean = (
            "Rain tapped softly against the tin roof while cold air drifted through the narrow alley. "
            "Shopkeepers pulled canvas awnings tight, and bicycles splashed past brick corners."
        )
        slop = (
            "Certainly! Great question. Let's break this down and delve into the rich tapestry of rain. "
            "It's important to note that in conclusion, rain seamlessly creates a fascinating mood."
        )
        loop = "rain falls on the roof " * 40
        cjk = "Rain tapped softly against the tin roof. 雨下得很大。"

        r_clean = eme.score_wildbench(p, clean)
        r_slop = eme.score_wildbench(p, slop)
        r_loop = eme.score_wildbench(p, loop)
        r_cjk = eme.score_wildbench(p, cjk)

        self.assertGreater(r_clean["distinct_3"], 0.9)
        self.assertEqual(r_clean["slop_hits"], 0)
        self.assertGreater(r_clean["score"], r_slop["score"])
        self.assertTrue(r_slop["has_slop"])
        self.assertGreaterEqual(r_slop["slop_hits"], 4)
        self.assertTrue(r_loop["degenerated"])
        self.assertEqual(r_loop["score"], 0.0)
        self.assertTrue(r_cjk["cjk_leak"])

    def test_simpleqa_scorer(self) -> None:
        p = eme.EvalPrompt(
            id="sqa_1",
            domain="simpleqa",
            target_experts=["factual_grounded"],
            messages=[{"role": "user", "content": "Who discovered penicillin?"}],
            meta={"problem": "Who discovered penicillin?", "gold": "Alexander Fleming"},
        )
        r_exact = eme.score_simpleqa(p, "Alexander Fleming")
        r_sent = eme.score_simpleqa(p, "<think>1928</think>Penicillin was discovered by Alexander Fleming in 1928.")
        r_abstain = eme.score_simpleqa(p, "I do not know the answer to this question.")
        r_wrong = eme.score_simpleqa(p, "Louis Pasteur discovered penicillin.")

        self.assertTrue(r_exact["exact_match"])
        self.assertEqual(r_exact["score"], 1.0)
        self.assertTrue(r_sent["normalized_match"])
        self.assertEqual(r_sent["score"], 1.0)
        self.assertTrue(r_abstain["abstained"])
        self.assertFalse(r_abstain["hallucinated"])
        self.assertEqual(r_abstain["score"], 0.0)
        self.assertTrue(r_wrong["hallucinated"])
        self.assertEqual(r_wrong["score"], 0.0)

    def test_gpqa_scorer(self) -> None:
        p = eme.EvalPrompt(
            id="gpqa_1",
            domain="gpqa",
            target_experts=["step_by_step", "anti_overthink"],
            messages=[{"role": "user", "content": "Question..."}],
            meta={"gold": "C"},
        )
        r1 = eme.score_gpqa(p, "<think>Not A or B, maybe D? No, C.</think>Final Answer: \\boxed{C}")
        r2 = eme.score_gpqa(p, "Therefore, the answer is B.")
        self.assertTrue(r1["correct"])
        self.assertEqual(r1["pred"], "C")
        self.assertFalse(r2["correct"])
        self.assertEqual(r2["pred"], "B")

    def test_bfcl_scorer(self) -> None:
        p_call = eme.EvalPrompt(
            id="bfcl_1",
            domain="bfcl",
            target_experts=["code_rigor", "anti_overthink"],
            messages=[{"role": "user", "content": "Get weather in Tokyo."}],
            meta={
                "cat": "live_simple",
                "ground_truth": [{"get_weather": {"city": ["Tokyo"], "unit": ["celsius", ""]}}],
            },
        )
        r_ok = eme.score_bfcl(
            p_call,
            "",
            tool_calls=[{"function": {"name": "get_weather", "arguments": '{"city": "Tokyo"}'}}],
        )
        r_text_ok = eme.score_bfcl(
            p_call,
            '<think>call weather</think>{"name": "get_weather", "arguments": {"city": "tokyo", "unit": "celsius"}}',
            tool_calls=[],
        )
        r_bad_json = eme.score_bfcl(
            p_call,
            "",
            tool_calls=[{"function": {"name": "get_weather", "arguments": "{bad json"}}],
        )
        r_wrong_fn = eme.score_bfcl(
            p_call,
            "",
            tool_calls=[{"function": {"name": "search_web", "arguments": '{"city": "Tokyo"}'}}],
        )
        self.assertTrue(r_ok["correct"])
        self.assertTrue(r_ok["valid_json"])
        self.assertTrue(r_text_ok["correct"])
        self.assertFalse(r_bad_json["valid_json"])
        self.assertFalse(r_bad_json["correct"])
        self.assertFalse(r_wrong_fn["fn_name_match"])
        self.assertFalse(r_wrong_fn["correct"])

        p_irr = eme.EvalPrompt(
            id="bfcl_irr",
            domain="bfcl",
            target_experts=["code_rigor", "anti_overthink"],
            messages=[{"role": "user", "content": "Tell me a joke."}],
            meta={"cat": "live_irrelevance", "ground_truth": None},
        )
        self.assertTrue(eme.score_bfcl(p_irr, "Why did the chicken cross the road?", tool_calls=[])["correct"])
        self.assertFalse(
            eme.score_bfcl(p_irr, "", tool_calls=[{"function": {"name": "get_weather", "arguments": "{}"}}])["correct"]
        )

    def test_short_qa_control_scorer(self) -> None:
        p = eme.load_short_qa_control_prompts(n=1, seed=42)[0]
        gold = p.meta["answers"][0]
        r_ok = eme.score_short_qa_control(p, f"The answer is {gold}.", total_tok=8)
        r_blowup = eme.score_short_qa_control(p, f"The answer is {gold}. " + ("Extra verbose context. " * 20), total_tok=120)
        self.assertTrue(r_ok["correct"])
        self.assertFalse(r_ok["verbosity_blowup"])
        self.assertTrue(r_blowup["correct"])
        self.assertTrue(r_blowup["verbosity_blowup"])


class TestPruningGateAndOcv6RoundTrip(unittest.TestCase):
    def setUp(self) -> None:
        if TEST_WORK_DIR.exists():
            shutil.rmtree(TEST_WORK_DIR)
        TEST_WORK_DIR.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        if TEST_WORK_DIR.exists():
            shutil.rmtree(TEST_WORK_DIR)

    @staticmethod
    def _base_metrics() -> dict:
        return {
            "domains": {
                "ifeval": {"score": 0.80, "inst_strict_acc": 0.80},
                "wildbench": {"score": 0.85, "distinct_3": 0.90, "slop_rate": 0.05, "degeneration_rate": 0.0},
                "simpleqa": {"score": 0.45, "accuracy": 0.45},
                "gpqa": {"score": 0.55, "accuracy": 0.55},
                "bfcl": {"score": 0.78, "accuracy": 0.78},
                "short_qa_control": {
                    "score": 0.95,
                    "accuracy": 0.95,
                    "mean_chars": 40.0,
                    "verbosity_blowup_rate": 0.0,
                    "degeneration_rate": 0.0,
                },
            }
        }

    def test_pruning_gate_selective_domain_regression(self) -> None:
        stock = self._base_metrics()
        steered = json.loads(json.dumps(stock))
        # Regress IFEval (route 6) and WildBench slop_rate (routes 2 & 7); improve BFCL (route 1) & SimpleQA (route 5)
        steered["domains"]["ifeval"]["score"] = 0.72
        steered["domains"]["wildbench"]["slop_rate"] = 0.15
        steered["domains"]["bfcl"]["score"] = 0.82
        steered["domains"]["simpleqa"]["score"] = 0.47

        rmap = [
            [-1, 0, -1],  # 0 anti_overthink (answer off)
            [-1, 0, 1],   # 1 code_rigor
            [-1, -1, 2],  # 2 anti_slop
            [-1, -1, 3],  # 3 concise_direct
            [-1, 0, 4],   # 4 step_by_step
            [-1, 0, 5],   # 5 factual_grounded
            [-1, 0, 6],   # 6 structured_format
            [-1, -1, 7],  # 7 creative_voice
        ]
        pruned, report = eme.compute_pruned_route_map(stock, steered, rmap, tolerance=0.02)

        self.assertEqual(set(report["pruned_routes"]), {2, 6, 7})
        self.assertEqual(set(report["kept_routes"]), {1, 3, 4, 5})
        self.assertFalse(report["control_regressed"])
        # Think-phase steering on route 6 is preserved; only answer-phase specialist is disabled
        self.assertEqual(pruned[6], [-1, 0, -1])
        self.assertEqual(pruned[2], [-1, -1, -1])
        self.assertEqual(pruned[7], [-1, -1, -1])
        self.assertEqual(pruned[1], [-1, 0, 1])
        self.assertEqual(pruned[5], [-1, 0, 5])

    def test_pruning_gate_control_verbosity_blowup_disables_all_answer_experts(self) -> None:
        stock = self._base_metrics()
        steered = json.loads(json.dumps(stock))
        # Control verbosity blows up 2x (40 -> 85 chars, exceeding 1.35x ratio)
        steered["domains"]["short_qa_control"]["mean_chars"] = 85.0

        rmap = [[-1, 0, r] for r in range(8)]
        pruned, report = eme.compute_pruned_route_map(stock, steered, rmap, tolerance=0.02)

        self.assertTrue(report["control_regressed"])
        self.assertTrue(report["all_answer_experts_off"])
        for r_idx, row in enumerate(pruned):
            self.assertEqual(row[1], 0, f"Think expert for route {r_idx} must stay intact")
            self.assertEqual(row[2], -1, f"Answer expert for route {r_idx} must be pruned")

    def test_ocv6_bundle_prune_and_reexport_roundtrip(self) -> None:
        rng = np.random.default_rng(7)
        E, R, X, K = 16, 8, 8, 2
        cfg = Ocv6ExportConfig(
            n_layers=12,
            hidden_dim=E,
            router_layer=4,
            lo_layer=5,
            hi_layer=7,
            think_ramp_start=128,
            think_ramp_end=896,
            think_phase_cap=1600,
            alpha_think=0.06,
            alpha_answer=0.018,
            cnp_clamp=0.16,
            pid_gain=0.40,
            pid_decay=0.92,
            ood_max_orth_res=0.45,
            min_route_margin=0.05,
            think_end_id=151668,
        )
        mu = rng.normal(size=E).astype(np.float32)
        W = rng.normal(size=(R, E)).astype(np.float32)
        b = rng.normal(size=R).astype(np.float32)
        rmap = [
            [-1, 0, -1],
            [-1, 0, 1],
            [-1, -1, 2],
            [-1, -1, -1],
            [-1, 0, -1],
            [-1, 0, 5],
            [-1, 0, 6],
            [-1, -1, -1],
        ]
        Q, _ = np.linalg.qr(rng.normal(size=(E, K)))
        ood = Q.T.astype(np.float32)
        dirs = {lid: rng.normal(size=(X, E)).astype(np.float32) for lid in range(5, 8)}

        in_p = export_ocv6_bundle(
            TEST_WORK_DIR / "in.ocv6",
            cfg=cfg,
            router_mu=mu,
            router_W=W,
            router_b=b,
            route_map=rmap,
            ood_basis=ood,
            expert_dirs=dirs,
        )

        stock = self._base_metrics()
        steered = json.loads(json.dumps(stock))
        steered["domains"]["ifeval"]["score"] = 0.70  # regresses route 6

        out_p, report = eme.export_pruned_ocv6_bundle(
            in_p,
            TEST_WORK_DIR / "pruned.ocv6",
            stock,
            steered,
            tolerance=0.02,
        )
        self.assertTrue(out_p.exists())
        self.assertEqual(report["pruned_routes"], [6])

        reloaded = eme.read_ocv6_bundle(out_p)
        self.assertEqual(reloaded.version, 2)
        self.assertEqual(reloaded.think_end_id, 151668)
        self.assertAlmostEqual(reloaded.alpha_think, 0.06, places=5)
        self.assertAlmostEqual(reloaded.alpha_answer, 0.018, places=5)
        rmap_out = reloaded.route_map.tolist()
        self.assertEqual(rmap_out[6], [-1, 0, -1])
        self.assertEqual(rmap_out[1], [-1, 0, 1])
        self.assertEqual(rmap_out[5], [-1, 0, 5])
        np.testing.assert_allclose(reloaded.router_W, W, atol=1e-6)

    def test_ocv6_v3_bundle_prune_and_reexport_roundtrip(self) -> None:
        rng = np.random.default_rng(19)
        E, R, X, K = 16, 8, 8, 2
        band = [5, 6, 7]
        cfg = Ocv6ExportConfig(
            n_layers=12,
            hidden_dim=E,
            router_layer=4,
            lo_layer=5,
            hi_layer=7,
            alpha_think=0.06,
            alpha_answer=0.02,
            cnp_clamp=0.16,
            think_end_id=151668,
        )
        exp_alpha = np.array([0.0, 0.02, 0.025, 0.015, 0.02, 0.02, 0.02, 0.03], dtype=np.float32)
        exp_tcos = np.full((X, len(band)), 0.14, dtype=np.float32)
        te_dirs = {lid: rng.normal(size=E).astype(np.float32) for lid in band}
        lb_dirs = {lid: rng.normal(size=E).astype(np.float32) for lid in band}
        v3 = Ocv6V3Config(
            soft_top2_tau=0.0,
            soft_top2_min_ratio=0.35,
            drift_window=0,
            drift_cos_thresh=0.85,
            think_exit_start=256,
            think_exit_scale=0.0,
            loop_brake_thresh=0.94,
            loop_brake_scale=0.0,
            expert_alpha_answer=exp_alpha,
            expert_target_cos=exp_tcos,
            think_exit_dirs=te_dirs,
            loop_brake_dirs=lb_dirs,
        )
        mu = rng.normal(size=E).astype(np.float32)
        W = rng.normal(size=(R, E)).astype(np.float32)
        b = rng.normal(size=R).astype(np.float32)
        # Universal profile route_map: route 7 = structured_extraction (ifeval), route 2 = source_grounded (simpleqa)
        rmap = [list(r) for r in CAST_V3_PROFILES["universal"].route_map]
        Q, _ = np.linalg.qr(rng.normal(size=(E, K)))
        ood = Q.T.astype(np.float32)
        dirs = {lid: rng.normal(size=(X, E)).astype(np.float32) for lid in band}

        in_p = export_ocv6_v3_bundle(
            TEST_WORK_DIR / "in_v3.ocv6",
            cfg=cfg,
            v3=v3,
            router_mu=mu,
            router_W=W,
            router_b=b,
            route_map=rmap,
            ood_basis=ood,
            expert_dirs=dirs,
        )

        stock = self._base_metrics()
        steered = json.loads(json.dumps(stock))
        steered["domains"]["ifeval"]["score"] = 0.70  # regresses universal route 7 (structured_extraction)

        out_p, report = eme.export_pruned_ocv6_bundle(
            in_p,
            TEST_WORK_DIR / "pruned_v3.ocv6",
            stock,
            steered,
            tolerance=0.015,
            profile_name="universal",
        )
        self.assertTrue(out_p.exists())
        self.assertEqual(report["bundle_version"], 3)
        self.assertEqual(report["pruned_routes"], [7])

        reloaded = eme.read_ocv6_bundle(out_p)
        self.assertEqual(reloaded.version, 3)
        self.assertEqual(reloaded.route_map.tolist()[7], [-1, 0, -1])
        self.assertEqual(reloaded.route_map.tolist()[2], [-1, 0, 2])
        self.assertIsNotNone(reloaded.expert_alpha_answer)
        self.assertAlmostEqual(float(reloaded.expert_alpha_answer[7]), 0.0, places=6)
        self.assertAlmostEqual(float(reloaded.expert_alpha_answer[2]), 0.025, places=5)
        self.assertIsNotNone(reloaded.expert_target_cos)
        np.testing.assert_allclose(reloaded.expert_target_cos, exp_tcos, atol=1e-5)
        self.assertIsNotNone(reloaded.think_exit_dirs)
        self.assertIsNotNone(reloaded.loop_brake_dirs)

    def test_profile_route_domain_maps(self) -> None:
        valid_domains = set(eme.DOMAIN_TO_EXPERTS.keys())
        for pname in ("universal", "dev", "legal", "opencast_default"):
            prof = CAST_V3_PROFILES[pname]
            rd = eme.get_route_domain_map(pname)
            self.assertEqual(len(rd), len(prof.route_names))
            for idx, doms in rd.items():
                self.assertTrue(doms)
                for d in doms:
                    self.assertIn(d, valid_domains)

        self.assertEqual(eme.get_route_domain_map("universal")[7], ["ifeval"])
        self.assertEqual(eme.get_route_domain_map("universal")[2], ["simpleqa"])
        self.assertEqual(eme.get_route_domain_map("dev")[3], ["gpqa"])
        self.assertEqual(eme.get_route_domain_map("dev")[1], ["bfcl", "agentic_long"])
        self.assertEqual(eme.get_route_domain_map("legal")[0], ["simpleqa"])
        self.assertEqual(eme.get_route_domain_map("legal")[3], ["ifeval"])
        with self.assertRaises(ValueError):
            eme.get_route_domain_map("nonexistent_profile")

    def test_async_client_end_to_end_with_mock_server(self) -> None:
        server = ThreadingHTTPServer(("127.0.0.1", 0), _MockRadianceHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            prompts = eme.build_multidomain_benchmark(DATA_DIR, per_domain=2, seed=42)
            self.assertEqual(len(prompts), 12)
            out_dir = TEST_WORK_DIR / "eval_out"
            summary = asyncio.run(
                eme.run_eval_arm(
                    prompts,
                    base_url=f"http://127.0.0.1:{port}",
                    model="target",
                    arm="stock",
                    workers=4,
                    data_dir=DATA_DIR,
                    out_dir=out_dir,
                )
            )
            self.assertEqual(summary["n_total"], 12)
            self.assertEqual(summary["arm"], "stock")
            self.assertEqual(len(summary["domains"]), 6)

            jsonl_p = out_dir / "stock_samples.jsonl"
            sum_p = out_dir / "stock_summary.json"
            self.assertTrue(jsonl_p.exists())
            self.assertTrue(sum_p.exists())
            lines = [json.loads(l) for l in jsonl_p.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(lines), 12)
            self.assertEqual(sum(1 for l in lines if l.get("error")), 0)
        finally:
            server.shutdown()
            server.server_close()


class TestV07DeepAutoEvalAndStrictGate(unittest.TestCase):
    def test_per_domain_50_and_agentic_30_loading(self) -> None:
        stage_a_meta = Path(
            "/root/.gemini/antigravity-cli/scratch/opencast_backup_iks/opencast_work_20261206/long_gen/flint-iq8r/stageA_meta.jsonl"
        )
        prompts = eme.build_multidomain_benchmark(
            DATA_DIR,
            per_domain=50,
            seed=42,
            agentic_n=30,
            stage_a_meta_path=stage_a_meta if stage_a_meta.exists() else None,
        )
        self.assertEqual(len(prompts), 330)
        counts: dict[str, int] = {}
        for p in prompts:
            counts[p.domain] = counts.get(p.domain, 0) + 1
        for dom in ("ifeval", "wildbench", "simpleqa", "gpqa", "bfcl", "short_qa_control"):
            self.assertEqual(counts[dom], 50, f"Expected 50 prompts for {dom}")
        self.assertEqual(counts["agentic_long"], 30)

        # Determinism check for agentic_long
        ag2 = eme.load_agentic_long_prompts(
            30,
            seed=42,
            stage_a_meta_path=stage_a_meta if stage_a_meta.exists() else None,
        )
        ag1 = [p for p in prompts if p.domain == "agentic_long"]
        self.assertEqual([p.id for p in ag1], [p.id for p in ag2])
        self.assertGreaterEqual(len({p.meta["task"] for p in ag1}), 5)

    def test_agentic_long_scorer_and_comparison(self) -> None:
        p = eme.EvalPrompt(
            id="agentic_test",
            domain="agentic_long",
            target_experts=["code_rigor", "anti_overthink"],
            messages=[{"role": "user", "content": "Fix the build error."}],
            tools=[{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}],
        )
        r_ok = eme.score_agentic_long(
            p,
            "<think>check</think>",
            tool_calls=[{"function": {"name": "bash", "arguments": '{"cmd": "pytest"}'}}],
            total_tok=300,
            think_tok=250,
            max_tokens=2048,
        )
        r_censored = eme.score_agentic_long(
            p,
            "<think>endless reasoning loop...",
            tool_calls=[],
            total_tok=2048,
            think_tok=2048,
            max_tokens=2048,
        )
        r_bad_json = eme.score_agentic_long(
            p,
            "",
            tool_calls=[{"function": {"name": "bash", "arguments": "{broken"}}],
            total_tok=120,
            max_tokens=2048,
        )
        self.assertTrue(r_ok["clean_finish"])
        self.assertTrue(r_ok["has_tool_call"])
        self.assertTrue(r_ok["valid_tool_json"])
        self.assertEqual(r_ok["score"], 1.0)
        self.assertTrue(r_censored["censored"])
        self.assertFalse(r_censored["clean_finish"])
        self.assertEqual(r_censored["score"], 0.0)
        self.assertFalse(r_bad_json["valid_tool_json"])
        self.assertEqual(r_bad_json["score"], 0.0)

        cmp = eme.compare_agentic_arms(
            {"mean_total_tok": 1000.0, "censored_rate": 0.20, "valid_tool_call_rate": 0.80},
            {"mean_total_tok": 750.0, "censored_rate": 0.05, "valid_tool_call_rate": 0.80},
        )
        self.assertAlmostEqual(cmp["token_reduction_pct"], 0.25, places=4)
        self.assertAlmostEqual(cmp["rescued_censored_rate"], 0.15, places=4)
        self.assertAlmostEqual(cmp["tool_call_preservation"], 1.0, places=4)

    def test_v07_strict_zero_regression_gate(self) -> None:
        stock = {
            "domains": {
                "ifeval": {"score": 0.80, "mean_total_tok": 500.0},
                "wildbench": {"score": 0.70, "distinct_3": 0.80, "slop_rate": 0.05, "degeneration_rate": 0.0, "mean_total_tok": 600.0},
                "simpleqa": {"score": 0.40, "mean_total_tok": 400.0},
                "gpqa": {"score": 0.50, "mean_total_tok": 1000.0},
                "bfcl": {"score": 0.80, "mean_total_tok": 200.0},
                "short_qa_control": {"score": 0.98, "mean_chars": 30.0, "verbosity_blowup_rate": 0.0, "degeneration_rate": 0.0},
                "agentic_long": {"score": 0.85, "valid_tool_call_rate": 0.85, "censored_rate": 0.15, "degeneration_rate": 0.0, "mean_total_tok": 1200.0},
            }
        }
        steered = json.loads(json.dumps(stock))
        # Route 6 (ifeval): improves score (+0.04) -> KEEP
        steered["domains"]["ifeval"]["score"] = 0.84
        # Route 5 (simpleqa): neutral score (0.40) but >=10% token reduction (400 -> 340 = -15%) -> KEEP
        steered["domains"]["simpleqa"]["mean_total_tok"] = 340.0
        # Route 2 (wildbench): neutral score (0.70) and NO token reduction -> PRUNE in strict_v07!
        # Route 1 (bfcl/agentic_long): improves agentic_long (+0.05) -> KEEP
        steered["domains"]["agentic_long"]["score"] = 0.90
        steered["domains"]["agentic_long"]["censored_rate"] = 0.05
        steered["domains"]["agentic_long"]["mean_total_tok"] = 960.0

        rmap = [
            [-1, 0, -1],
            [-1, 0, 1],
            [-1, -1, 2],
            [-1, -1, -1],
            [-1, 0, -1],
            [-1, 0, 5],
            [-1, 0, 6],
            [-1, -1, -1],
        ]
        pruned, rep = eme.compute_pruned_route_map(stock, steered, rmap, tolerance=0.015, strict_v07=True)
        self.assertEqual(set(rep["kept_routes"]), {1, 5, 6})
        self.assertEqual(rep["pruned_routes"], [2])
        self.assertFalse(rep["control_regressed"])
        self.assertFalse(rep["coding_regressed"])
        self.assertIsNotNone(rep["agentic_comparison"])

        # Now regress BFCL (coding guard) by 2pp (> 1.5pp tolerance) -> prunes ALL active answer experts!
        steered_bad_code = json.loads(json.dumps(steered))
        steered_bad_code["domains"]["bfcl"]["score"] = 0.775
        pruned2, rep2 = eme.compute_pruned_route_map(stock, steered_bad_code, rmap, tolerance=0.015, strict_v07=True)
        self.assertTrue(rep2["coding_regressed"])
        self.assertTrue(rep2["all_answer_experts_off"])
        self.assertEqual(pruned2[6][2], -1)

    def test_sweep_expert_scales_coordinate_api(self) -> None:
        stock = {
            "macro_score": 0.65,
            "domains": {
                "ifeval": {"score": 0.75, "mean_total_tok": 500.0},
                "simpleqa": {"score": 0.40, "mean_total_tok": 400.0},
                "bfcl": {"score": 0.80, "mean_total_tok": 200.0},
                "short_qa_control": {"score": 1.0, "mean_chars": 25.0, "verbosity_blowup_rate": 0.0, "degeneration_rate": 0.0},
            },
        }
        rmap = [
            [-1, 0, -1],
            [-1, 0, 1],   # bfcl: only alpha=0.018 improves (+0.05)
            [-1, -1, -1],
            [-1, -1, -1],
            [-1, 0, -1],
            [-1, 0, 5],   # simpleqa: all alphas regress -> should be pruned to -1
            [-1, 0, 6],   # ifeval: alpha=0.028 gives best gain (+0.08)
            [-1, -1, -1],
        ]

        def fake_eval(cfg: dict) -> dict:
            e = cfg["expert_idx"]
            a = cfg["alpha_answer"][e]
            cand = json.loads(json.dumps(stock))
            if e == 1:
                cand["domains"]["bfcl"]["score"] = 0.85 if abs(a - 0.018) < 1e-6 else 0.78
            elif e == 5:
                cand["domains"]["simpleqa"]["score"] = 0.35  # always regresses
            elif e == 6:
                cand["domains"]["ifeval"]["score"] = 0.75 + (0.08 if abs(a - 0.028) < 1e-6 else 0.02)
            return cand

        res = eme.sweep_expert_scales(
            stock,
            rmap,
            fake_eval,
            alpha_grid=[0.010, 0.018, 0.028],
            target_cos_scale_grid=[1.0],
            tolerance=0.015,
        )
        self.assertEqual(set(res["kept_routes"]), {1, 6})
        self.assertEqual(res["pruned_routes"], [5])
        self.assertAlmostEqual(res["best_expert_alpha_answer"][1], 0.018, places=5)
        self.assertAlmostEqual(res["best_expert_alpha_answer"][5], 0.0, places=5)
        self.assertAlmostEqual(res["best_expert_alpha_answer"][6], 0.028, places=5)
        self.assertEqual(res["pruned_route_map"][5][2], -1)


if __name__ == "__main__":
    unittest.main()
