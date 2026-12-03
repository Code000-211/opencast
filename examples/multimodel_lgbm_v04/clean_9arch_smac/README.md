# OpenCAST v0.4 — Clean 9-Architecture Adaptive Online SMAC (9-Component Stock-Relative Utility)

Unified, non-truncated cross-model validation across **9 distinct LLM architectures** (**45 clean trials**, `||h||₂` from `2.66` to `300.1`) using the smooth **9-component stock-relative utility** (`compute_steering_utility`, where Stock == `0.0000` regardless of model size) and true **sequential online LightGBM 4.7.0 SMAC** (2 diverse warm-start probes + 3 live-refitted UCB iterations per model).

## 1. Live Results across All 9 Architectures (Stock vs Best CAST, 0 Control Regressions)

| Model | Arch / `||h||₂` | Hard Math (Stock → CAST) | Hard Code (Stock → CAST) | Prose `stop` | Degen | Ctrl | `delta_U` | Winner Source |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `gemma4-26b-a4b-dflash-i8` | `gemma4` MoE, `94.9` | `1/6` → **`5/6` (`-22.7%` tok)** | **`3/3` (`-23.0%` tok)** | `0/3 → 1/3` | `0.08 → 0.00` | `3/3` | **`+0.3590`** | `u_ca` / `shrinkage_lda` |
| `gemma4-31b-exl3` | `gemma4_exl3`, `300.1` | `4/6` → **`6/6` (`-54.5%` tok)** | **`3/3` (`-48.2%` tok)** | `1/3 → 2/3` | `0.08 → 0.00` | `3/3` | **`+0.3110`** | `u_ca`, `a=0.024, nsc=True` |
| `qwen3.8-27b-iq4r` | `qwen35`, `51.3` | **`6/6` (`-31.2%` tok)** | **`3/3` (`-60.2%` tok)** | `1/3 → 2/3` | `0.00` | `3/3` | **`+0.1400`** | **Online LGBM UCB (`IT 3`, `shrinkage_lda`)** |
| `minicpm5-2b-iq8r` | `llama_dense`, `29.1` | **`6/6` (`-29.4%` tok)** | `2/3` → **`3/3` (`-21.4%` tok)** | `3/3 → 2/3` | `0.17 → 0.00` | `3/3` | **`+0.1240`** | `u_ca`, `a=0.024, nsc=True` |
| `qwen3.6-35b-a3b-iq8r` | `qwen35moe`, `2.77` | `0/6` → **`1/6` (`-5.7%` tok)** | `2/3` | `0/3 → 1/3` | `0.00` | `3/3` | **`+0.1131`** | `u_ca`, `a=0.024, nsc=True` |
| `inkling-2-mini-iq4r` | `inkling2`, `31.8` | **`6/6` (`-14.9%` tok)** | **`3/3` (`-19.5%` tok)** | `1/3 → 2/3` | `0.00` | `3/3` | **`+0.0767`** | `u_ca`, `a=0.024, nsc=True` |
| `flint-iq8r` | `flint` MoE, `2.66` | **`6/6` (`-12.1%` tok)** | **`3/3`** | `2/3` | `0.00` | `3/3` | **`+0.0230`** | **Online LGBM UCB (`IT 3`, `shrinkage_lda`)** |
| `ling-3.0-tiny-iq8r` | `bailinghybrid`, `13.1` | **`6/6` (`-4.3%` tok)** | **`3/3`** | `1/3` | `0.00` | `3/3` | `-0.0028` | Neutral (0 ctrl regressions) |
| `qwen3.8-next-flash-iqr-v4` | `qwen4exp` (`tp=4`), `2.57` | **`6/6` (`-2.7%` tok)** | **`3/3` (`-26.9%` tok)** | `2/3 → 1/3` | `0.00` | `3/3` | `-0.0226` | Online LGBM UCB (`IT 3`) |

## 2. Scaling Proof — Leave-One-Model-Out (LOMO) Cross-Validation

Adding 4 architectures on the unified stock-relative scale cut mean Top-2 regret by **7.6×** (`0.0764` at 5 models → **`0.0100`** at 9 models):

| Unseen Holdout Architecture | Trials | Top-1 Regret | Top-2 Regret |
| :--- | :---: | :---: | :---: |
| `gemma4-26b-a4b-dflash-i8` | 5 | **`0.0000`** | **`0.0000`** |
| `inkling-2-mini-iq4r` | 5 | **`0.0000`** | **`0.0000`** |
| `qwen3.6-35b-a3b-iq8r` | 5 | **`0.0000`** | **`0.0000`** |
| `gemma4-31b-exl3` | 5 | `0.1274` | **`0.0000`** |
| `ling-3.0-tiny-iq8r` | 5 | `0.2298` | **`0.0000`** |
| `minicpm5-2b-iq8r` | 5 | `0.2919` | **`0.0000`** |
| `flint-iq8r` | 5 | `0.0432` | `0.0102` |
| `qwen3.8-27b-iq4r` | 5 | `0.0299` | `0.0299` |
| `qwen3.8-next-flash-iqr-v4` | 5 | `0.0497` | `0.0497` |
| **Mean across all 9 unseen architectures** | **45** | **`0.0858`** | **`0.0100`** (6/9 exact `0.0000`) |
