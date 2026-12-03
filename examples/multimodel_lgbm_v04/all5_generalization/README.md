# OpenCAST v0.4.2 — All-5 Generalization Upgrade Results (10 Architectures, 48 Clean Trials)

## 1. LOMO Ranking Objective Ablation (+ 4 Physical Prefill Features across 10 Unseen Architectures)

Enriching `ModelPrefillProfile` with 4 architecture-agnostic physical prefill features (`snr_width_frac`, `h_norm_growth_ratio`, `effective_rank_ratio`, `stock_trunc_rate`) and switching from raw regression to scale-invariant **`within_model_rank`**:

| LightGBM Objective Mode | Unseen Archs | Mean Top-1 Regret | Exact `0.0` Top-1 | Mean Top-2 Regret | Exact `0.0` Top-2 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `regression` (baseline) | 10 | `0.0551` | 4 / 10 | `0.0279` | 8 / 10 |
| `lambdarank` | 10 | `0.0463` | 4 / 10 | `0.0296` | 8 / 10 |
| **`within_model_rank` (new default)** | **10** | **`0.0259` (-53%)** | **5 / 10** | **`0.0030` (-89%)** | **9 / 10** |

## 2. 10th Architecture Activated: `muse-glimmer-30b-iq4r-v4` (`museglimmer_ct.so`, `L=52`, `D=6656`, `||h||=231.0`)

- **Stock:** Math `6/6` (`4,791` tok), Code `3/3`, Prose `2/3`, Control `3/3`
- **Zero-Shot LightGBM `within_model_rank` (`IT 3`, `shrinkage_lda, a=0.024, w=6`):** Math **`6/6` (`-18.4%` tokens: `3,910`)**, Code **`3/3`**, Control **`3/3`**, **`delta_U = +0.0874`** (beat both warm-start probes!)

## 3. Blind Held-Out Generalization (24 Completely Unseen Prompts across 6 Domains) + Phase-B Geodesic A/B

Domains: 6 unseen Hard Math, 4 unseen Code Unit Tests, 4 unseen JSON/Markdown Schema, 4 unseen Factual/Trap, 3 unseen Anti-Slop Prose, 3 unseen Control.

| Model | Stock Held-Out | Global Additive CAST | Phase-B Geodesic + Gate (`tau=0.15`) | Live 8V ML-Router |
| :--- | :---: | :---: | :---: | :---: |
| `gemma4-26b-a4b-dflash-i8` | `0.6875` (`20,755` tok) | **`0.8179` (`+0.1304`, `-12.0%` tok)** | — | — |
| `minicpm5-2b-iq8r` | `0.7691` (`12,461` tok) | **`0.8191` (`+0.0500`, `-4.9%` tok)** | `0.7691` (`+0.0000`) | `0.6714` *(uncalibrated specialist `alpha_rel`)* |
| `ling-3.0-tiny-iq8r` | `0.8833` (`11,639` tok) | `0.8524` (`-0.0309`) | **`0.9000` (`+0.0167` vs Stock, `+0.0476` vs Additive!)** | `0.8595` (`+0.0071` vs Additive, `12/24` bypassed) |

### Key Generalization Findings
1. **Cross-model LightGBM `within_model_rank` generalizes across 10 diverse LLM architectures with `0.0030` mean Top-2 regret (`9/10` exact `0.0000`).**
2. **Held-out generalization is real:** `gemma4-26b-a4b` gained `+0.1304` (Code `3/4→4/4`, Schema `3/4→4/4`, Prose `0/3→2/3`, `-12.0%` tokens) and `minicpm5-2b` gained `+0.0500` on 24 completely unseen prompts.
3. **Phase-B `geodesic + gate_tau=0.15` rescued sensitive MoE `ling-3.0-tiny-iq8r`** (`0.8524` additive → **`0.9000` geodesic**, beating Stock `0.8833` with `4/4` unseen Code!).
4. **Live 8V-Router takeaway:** The router cleanly separates OOD/Control (`bypass=10..12/24`), but non-math specialist vectors (`code_rigor`, `structured_format`, `factual_grounded`) need per-route `alpha_rel` calibration rather than blindly inheriting the `anti_overthink` scale.
