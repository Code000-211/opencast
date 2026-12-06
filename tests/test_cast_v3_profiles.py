"""Unit tests for HY4-Flash CAST v3 profile families and contrastive prompt banks."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np

from opencast.extract.cast_v3_profiles import (
    CAST_V3_PROFILES,
    SPECIALIST_PROMPT_BANKS,
    CastV3Profile,
    ContrastivePair,
    SpecialistPromptBank,
    build_route_map_matrix,
    get_profile,
    get_profile_prompts,
    list_profiles,
)
from opencast.recipes import ContrastiveRecipe
from opencast.router.dataset import EXTENDED_8_ROUTES


REPO_ROOT = Path(__file__).resolve().parents[1]
HY4_DIR = REPO_ROOT / "examples" / "hy4flash_historical"

REQUIRED_SPECIALISTS = (
    "translation_editing",
    "professional_writing",
    "critical_review",
    "kernel_llm_dev",
    "ml_research_ideation",
    "legal_drafting",
    "deep_reasoning",
    "prose_bilingual",
    "source_grounded",
    "structured_extraction",
    "general_direct",
    "anti_overthink",
)

BILINGUAL_SPECIALISTS = (
    "translation_editing",
    "professional_writing",
    "critical_review",
    "legal_drafting",
    "prose_bilingual",
    "source_grounded",
    "structured_extraction",
    "general_direct",
    "anti_overthink",
)


class TestCastV3Profiles(unittest.TestCase):
    def test_profile_registry_names_and_lookup(self):
        names = list_profiles()
        for expected in ("universal", "dev", "legal", "opencast_default"):
            self.assertIn(expected, names)
            prof = get_profile(expected)
            self.assertIsInstance(prof, CastV3Profile)
            self.assertEqual(prof.name, expected)
            self.assertEqual(prof.n_routes, 8)
            self.assertEqual(prof.n_experts, 8)
            self.assertEqual(get_profile(expected.upper()), prof)

        with self.assertRaises(KeyError):
            get_profile("nonexistent_profile")

    def test_historical_hy4flash_json_parity(self):
        mapping = {
            "universal": HY4_DIR / "cast_8expert_universal_v3" / "vectors" / "hyv4flash-control-vector.json",
            "dev": HY4_DIR / "cast_8expert_dev_v3_think_exit" / "vectors" / "hyv4flash-control-vector.json",
            "legal": HY4_DIR / "cast_8expert_legal_v3" / "vectors" / "hyv4flash-control-vector.json",
        }
        for prof_name, json_path in mapping.items():
            self.assertTrue(json_path.exists(), f"Missing historical reference {json_path}")
            raw = json.loads(json_path.read_text(encoding="utf-8"))
            cast = raw["cast"]
            prof = get_profile(prof_name)

            self.assertEqual(list(prof.route_names), cast["route_names"], prof_name)
            self.assertEqual(list(prof.historical_expert_tags), cast["expert_names"], prof_name)
            self.assertEqual([list(r) for r in prof.route_map], cast["route_map"], prof_name)
            self.assertEqual(list(prof.expert_inject_mode), cast["expert_inject_mode"], prof_name)
            self.assertEqual(prof.router_layer, cast["router_layer"], prof_name)
            self.assertEqual(list(prof.layer_range), raw["layer_range"], prof_name)
            self.assertEqual(prof.think_after, cast["think_after"], prof_name)
            self.assertEqual(prof.min_margin, cast["min_margin"], prof_name)

            # Per-layer target_cos exact parity
            for idx, (got_tc, ref_tc) in enumerate(zip(prof.expert_target_cos, cast["expert_target_cos"])):
                if ref_tc is None:
                    self.assertIsNone(got_tc, f"{prof_name}[{idx}]")
                    self.assertEqual(prof.expert_inject_mode[idx], "additive")
                    self.assertEqual(prof.expert_cnp_clamp[idx], 0.0)
                else:
                    self.assertIsNotNone(got_tc, f"{prof_name}[{idx}]")
                    np.testing.assert_allclose(got_tc, ref_tc, rtol=1e-6, atol=1e-6)
                    self.assertEqual(prof.expert_inject_mode[idx], "clamped_norm_preserving")
                    self.assertAlmostEqual(
                        prof.expert_cnp_clamp[idx],
                        round(float(np.median(ref_tc)), 5),
                        places=5,
                    )

            # think_exit parity
            if "think_exit" in cast:
                self.assertEqual(prof.think_exit, cast["think_exit"])
            else:
                self.assertIsNone(prof.think_exit)

            # loop_brake metadata parity
            gate = raw["token_gates"]["gates"][0]
            self.assertIsNotNone(prof.loop_brake)
            self.assertEqual(prof.loop_brake["tau_lo"], gate["tau_lo"])
            self.assertEqual(prof.loop_brake["tau_hi"], gate["tau_hi"])
            self.assertEqual(prof.loop_brake["scale"], gate["scale"])
            self.assertEqual(prof.loop_brake["gate_layer"], gate["gate_layer"])
            self.assertEqual(prof.loop_brake["layer_range"], gate["layer_range"])

    def test_opencast_default_matches_extended_8_routes(self):
        prof = get_profile("opencast_default")
        self.assertEqual(prof.route_names, EXTENDED_8_ROUTES)
        self.assertEqual(prof.expert_names, EXTENDED_8_ROUTES)
        self.assertEqual(prof.n_routes, 8)
        self.assertEqual(prof.n_experts, 8)

    def test_all_required_specialists_present_and_high_quality(self):
        for spec in REQUIRED_SPECIALISTS:
            self.assertIn(spec, SPECIALIST_PROMPT_BANKS, f"Missing specialist bank: {spec}")
            bank = SPECIALIST_PROMPT_BANKS[spec]
            self.assertIsInstance(bank, SpecialistPromptBank)
            self.assertGreaterEqual(len(bank), 16, f"{spec} has fewer than 16 pairs")
            self.assertTrue(bank.sys_pos.strip())
            self.assertTrue(bank.sys_neg.strip())
            self.assertNotEqual(bank.sys_pos, bank.sys_neg)

            seen_prompts: set[str] = set()
            for pair in bank.pairs:
                self.assertIsInstance(pair, ContrastivePair)
                self.assertTrue(pair.prompt.strip())
                self.assertTrue(pair.positive.strip())
                self.assertTrue(pair.negative.strip())
                self.assertNotEqual(pair.positive, pair.negative)
                self.assertIn(pair.prompt, pair.positive)
                self.assertIn(pair.prompt, pair.negative)
                self.assertNotIn(pair.prompt, seen_prompts, f"Duplicate prompt in {spec}")
                seen_prompts.add(pair.prompt)

            # Interop helpers
            tuples = bank.as_pos_neg_tuples()
            self.assertEqual(len(tuples), len(bank))
            self.assertEqual(len(bank.prompts), len(bank))
            recipe = bank.to_recipe()
            self.assertIsInstance(recipe, ContrastiveRecipe)
            self.assertEqual(recipe.name, spec)
            self.assertEqual(len(recipe.prompts), len(bank))

    def test_bilingual_coverage_on_bilingual_specialists(self):
        for spec in BILINGUAL_SPECIALISTS:
            bank = SPECIALIST_PROMPT_BANKS[spec]
            langs = {p.language for p in bank.pairs}
            has_de_or_bi = ("de" in langs) or ("bilingual" in langs)
            has_en_or_bi = ("en" in langs) or ("bilingual" in langs)
            self.assertTrue(has_de_or_bi, f"{spec} missing DE/bilingual pairs (found {langs})")
            self.assertTrue(has_en_or_bi, f"{spec} missing EN/bilingual pairs (found {langs})")

    def test_get_profile_prompts_all_profiles(self):
        for prof_name in list_profiles():
            prof = get_profile(prof_name)
            banks = get_profile_prompts(prof_name)
            self.assertEqual(list(banks.keys()), list(prof.expert_names))
            for exp_name, bank in banks.items():
                self.assertEqual(bank.name, exp_name)
                self.assertGreaterEqual(len(bank), 16)

    def test_build_route_map_matrix_invariants(self):
        for prof_name in list_profiles():
            prof = get_profile(prof_name)
            mat = build_route_map_matrix(prof_name)
            self.assertIsInstance(mat, np.ndarray)
            self.assertEqual(mat.dtype, np.int32)
            self.assertEqual(mat.shape, (prof.n_routes, 3))
            # Prefill column must always be -1 (never steer prefill in CAST v3)
            self.assertTrue(np.all(mat[:, 0] == -1), f"{prof_name} steers prefill")
            # All entries must be -1 or valid expert index in [0, n_experts)
            self.assertTrue(np.all((mat >= -1) & (mat < prof.n_experts)))
            # Profile default CNP clamp must be in a sane geodesic range
            self.assertGreater(prof.default_cnp_clamp, 0.0)
            self.assertLess(prof.default_cnp_clamp, 0.5)

        # Spot-check key route_map semantics
        uni = build_route_map_matrix("universal")
        self.assertEqual(uni[0].tolist(), [-1, -1, -1])  # code_tech bypass
        self.assertEqual(uni[1].tolist(), [-1, 0, 1])    # prose_creative

        dev = build_route_map_matrix("dev")
        self.assertEqual(dev[1].tolist(), [-1, -1, 1])   # kernel_llm_dev: unsteered think
        self.assertEqual(dev[2].tolist(), [-1, -1, 2])   # ml_research_ideation: unsteered think
        self.assertEqual(dev[3].tolist(), [-1, 3, -1])   # deep_reasoning: think-only specialist

        legal = build_route_map_matrix("legal")
        self.assertEqual(legal[1].tolist(), [-1, 0, 2])  # legal_drafting
        self.assertEqual(legal[7].tolist(), [-1, -1, -1])  # code_tech bypass


if __name__ == "__main__":
    unittest.main()
