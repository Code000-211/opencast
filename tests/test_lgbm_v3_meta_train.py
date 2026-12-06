"""Unit tests for scripts/train_lgbm_v3_meta.py (Cross-Model LightGBM v3 Meta-Optimizer)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from opencast.optimize.lgbm_optimizer import LightGBMAutoOptimizer
from scripts.train_lgbm_v3_meta import (
    DEFAULT_HY4_HIST_ROOT,
    DEFAULT_LONG_GEN_ROOT,
    DEFAULT_OUT_DIR,
    DEFAULT_V05_PACKS_ROOT,
    build_training_dataset,
    compute_arm_outcomes,
    extract_model_profile,
    format_comparison_table,
    render_markdown_report,
    run_lomo_evaluation,
    save_artifacts,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_model_dir(parent: Path, name: str, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    mdir = parent / name
    mdir.mkdir(parents=True, exist_ok=True)

    # Synthetic Stage A taps across 4 layers
    for i, lid in enumerate([8, 12, 16, 20]):
        arr = (rng.standard_normal((24, 64)) * (1.0 + 0.3 * i)).astype(np.float16)
        np.save(mdir / f"tap_L{lid}.npy", arr)

    # Stage A meta
    sa_lines = [
        json.dumps({"id": f"t{i}", "ok": True, "prompt_tokens": 512, "prefill_s": 0.1})
        for i in range(24)
    ]
    (mdir / "stageA_meta.jsonl").write_text("\n".join(sa_lines) + "\n", encoding="utf-8")

    # Stage B trajectories (half censored, high reasoning ratio)
    sb_lines = []
    for i in range(20):
        cens = i < 10
        sb_lines.append(json.dumps({
            "id": f"t{i}",
            "B": {
                "completion_tokens": 3072 if cens else 600 + 30 * i,
                "reasoning_chars": 8000 if cens else 1800,
                "content_chars": 0 if cens else 400,
                "finish_reason": "length" if cens else "tool_calls",
                "tool_calls": [] if cens else ["bash"],
            },
        }))
    (mdir / "stageB_ckpt.jsonl").write_text("\n".join(sb_lines) + "\n", encoding="utf-8")

    # Stage C summary + paired 20-turn vectors
    arms_params = {
        "mild": {"alpha_think": 0.03, "alpha_answer": 0.008, "think_ramp_start": 256, "cnp_clamp": 0.16},
        "mid": {"alpha_think": 0.05, "alpha_answer": 0.015, "think_ramp_start": 192, "cnp_clamp": 0.16},
        "strong": {"alpha_think": 0.08, "alpha_answer": 0.020, "think_ramp_start": 128, "cnp_clamp": 0.16},
        "think_only": {"alpha_think": 0.065, "alpha_answer": 0.0, "think_ramp_start": 128, "cnp_clamp": 0.16},
    }
    summary = {
        "model": name,
        "n_turns": 20,
        "n_stock_censored": 10,
        "stock_mean_tokens": 1800.0,
        "arms": {k: {"params": v} for k, v in arms_params.items()},
    }
    (mdir / "stageC_summary.json").write_text(json.dumps(summary), encoding="utf-8")

    sc_lines = []
    for i in range(20):
        stock_cens = i < 10
        stock_entry = {
            "completion_tokens": 3072 if stock_cens else 800,
            "finish_reason": "length" if stock_cens else "tool_calls",
            "tool_calls": [] if stock_cens else ["bash"],
        }
        # `mid` rescues 6 censored turns with -30% tokens & preserves tools
        # `strong` collapses tool calls (triggers degeneration guard)
        arms_entry = {
            "mild": {
                "completion_tokens": 2600 if i < 8 else 720,
                "finish_reason": "length" if i < 8 else "tool_calls",
                "tool_calls": [] if i < 8 else ["bash"],
            },
            "mid": {
                "completion_tokens": 2200 if i < 4 else 620,
                "finish_reason": "length" if i < 4 else "tool_calls",
                "tool_calls": [] if i < 4 else ["bash"],
            },
            "strong": {
                "completion_tokens": 2000 if i < 6 else 700,
                "finish_reason": "length" if i < 6 else "stop",
                "tool_calls": [],  # 0/10 tool preservation -> degenerated!
            },
            "think_only": {
                "completion_tokens": 2400 if i < 7 else 680,
                "finish_reason": "length" if i < 7 else "tool_calls",
                "tool_calls": [] if i < 7 else ["bash"],
            },
        }
        sc_lines.append(json.dumps({"id": f"t{i}", "stock": stock_entry, "arms": arms_entry}))
    (mdir / "stageC_vectors.jsonl").write_text("\n".join(sc_lines) + "\n", encoding="utf-8")
    return mdir


class TestLGBMv3MetaTrain(unittest.TestCase):
    def setUp(self) -> None:
        DEFAULT_OUT_DIR.mkdir(parents=True, exist_ok=True)
        # Keep temporary test directories strictly inside artifacts/lgbm_v3 (never /tmp)
        self._tmp = tempfile.TemporaryDirectory(
            prefix="_unittest_", dir=str(DEFAULT_OUT_DIR)
        )
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_extract_profile_and_arm_outcomes_synthetic(self) -> None:
        mdir = _make_synthetic_model_dir(self.tmp_dir, "synth-model-a", seed=7)
        profile, band_meta = extract_model_profile(mdir, v05_manifest_path=None)

        self.assertEqual(profile.model_id, "synth-model-a")
        self.assertEqual(profile.hidden_dim, 64)
        self.assertAlmostEqual(profile.stock_trunc_rate, 0.50, places=3)
        self.assertGreater(profile.think_token_ratio, 0.80)
        self.assertGreaterEqual(profile.decode_cosine_drift, 0.0)
        self.assertLessEqual(profile.decode_cosine_drift, 1.0)
        self.assertGreaterEqual(profile.loop_entropy, 0.05)
        self.assertLessEqual(profile.loop_entropy, 1.0)
        self.assertEqual(band_meta["n_tap_layers"], 4)

        outcomes, trials = compute_arm_outcomes(mdir, profile, band_meta)
        self.assertEqual(len(outcomes), 4)
        self.assertEqual(len(trials), 4)

        by_arm = {o["arm"]: o for o in outcomes}
        # `mid` rescues the most turns with highest token reduction & preserved tools
        self.assertEqual(max(outcomes, key=lambda o: o["utility"])["arm"], "mid")
        self.assertGreater(by_arm["mid"]["utility"], by_arm["mild"]["utility"])
        self.assertEqual(by_arm["mid"]["rescued_censored"], 6)
        # `strong` dropped all 10 tool calls -> flagged degenerated with -1.50 utility
        self.assertTrue(by_arm["strong"]["degenerated"])
        self.assertEqual(by_arm["strong"]["utility"], -1.50)

    def test_hy4flash_historical_import_and_save_reload_roundtrip(self) -> None:
        synth_root = self.tmp_dir / "long_gen"
        _make_synthetic_model_dir(synth_root, "synth-a", seed=1)
        _make_synthetic_model_dir(synth_root, "synth-b", seed=2)

        dataset = build_training_dataset(
            long_gen_root=synth_root,
            v05_packs_root=None,
            hy4_hist_root=DEFAULT_HY4_HIST_ROOT,
        )
        self.assertEqual(len(dataset["model_ids"]), 2)
        self.assertEqual(len(dataset["hy4_records"]), 20)
        self.assertEqual(len(dataset["all_trials"]), 28)

        # Verify answer-phase metadata from HY4-Flash historical configs
        for rec in dataset["hy4_records"]:
            self.assertGreater(rec.alpha_answer, 0.0)
            self.assertGreater(rec.cnp_clamp, 0.0)

        opt, report = run_lomo_evaluation(dataset, n_ensemble=3, seed=42)
        self.assertEqual(report["lomo_cv_stagec_10models"]["n_models"], 2)
        self.assertEqual(report["lomo_cv_all_models"]["n_models"], 3)

        out_sub = self.tmp_dir / "out"
        paths = save_artifacts(out_sub, opt, report)
        for p in paths.values():
            self.assertTrue(p.exists(), f"Missing artifact: {p}")

        reloaded = LightGBMAutoOptimizer.load_db(paths["db_path"])
        self.assertEqual(len(reloaded.trials), 28)
        reloaded.fit(seed=42)
        sugs = reloaded.suggest_v06_phase_split(
            dataset["profiles_by_model"]["synth-a"], n_candidates=64, top_k=1, seed=42
        )
        self.assertEqual(len(sugs), 1)
        self.assertGreater(sugs[0].alpha_think, 0.0)

    def test_real_10model_dataset_and_lomo_cv(self) -> None:
        if not DEFAULT_LONG_GEN_ROOT.exists():
            self.skipTest("10-model long_gen backup directory not present")

        dataset = build_training_dataset(
            long_gen_root=DEFAULT_LONG_GEN_ROOT,
            v05_packs_root=DEFAULT_V05_PACKS_ROOT if DEFAULT_V05_PACKS_ROOT.exists() else None,
            hy4_hist_root=DEFAULT_HY4_HIST_ROOT,
        )
        self.assertEqual(len(dataset["model_ids"]), 10)
        self.assertEqual(len(dataset["hy4_records"]), 20)
        self.assertEqual(len(dataset["all_trials"]), 60)

        opt, report = run_lomo_evaluation(dataset, n_ensemble=5, seed=42)
        self.assertEqual(report["lomo_cv_all_models"]["n_models"], 11)
        sc = report["lomo_cv_stagec_10models"]
        self.assertEqual(sc["n_models"], 10)
        self.assertGreaterEqual(sc["mean_top1_regret"], sc["mean_top2_regret"])
        self.assertGreaterEqual(sc["mean_top2_regret"], 0.0)

        for row in sc["comparison_table"]:
            self.assertGreaterEqual(row["top1_regret"], row["top2_regret"])
            self.assertGreaterEqual(row["top2_regret"], 0.0)
            if row["top1_match"]:
                self.assertAlmostEqual(row["top1_regret"], 0.0, places=6)

        table_md = format_comparison_table(sc["comparison_table"])
        full_md = render_markdown_report(report)
        for mid in dataset["model_ids"]:
            self.assertIn(mid, table_md)
            self.assertIn(mid, full_md)

    def test_saved_artifacts_under_artifacts_lgbm_v3(self) -> None:
        db_path = DEFAULT_OUT_DIR / "lgbm_v3_meta_db.jsonl"
        json_path = DEFAULT_OUT_DIR / "lomo_cv_report.json"
        md_path = DEFAULT_OUT_DIR / "lomo_cv_report.md"

        self.assertTrue(db_path.exists())
        self.assertTrue(json_path.exists())
        self.assertTrue(md_path.exists())

        loaded = LightGBMAutoOptimizer.load_db(db_path)
        self.assertEqual(len(loaded.trials), 60)

        rep = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(rep["dataset_summary"]["total_trials"], 60)
        self.assertEqual(rep["lomo_cv_stagec_10models"]["n_models"], 10)
        self.assertEqual(len(rep["dataset_summary"]["hy4flash_answer_phase_metadata"]), 20)


if __name__ == "__main__":
    unittest.main()
