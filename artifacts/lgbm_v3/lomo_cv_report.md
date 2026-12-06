# Cross-Model LightGBM v3 Meta-Optimizer — LOMO-CV Report

- **Backend**: `numpy_rbf_fallback` (`objective_mode=within_model_rank`, `n_ensemble=7`, `seed=42`)
- **Dataset**: 10 Stage A/B/C models (40 arm trials) + 20 historical HY4-Flash CAST v3 trials = **60 total trials**
- **All-Model LOMO-CV (11 models)**: mean Top-1 regret = **0.1014**, mean Top-2 regret = **0.0561**
- **10-Model Stage C LOMO-CV**: mean Top-1 regret = **0.0880**, mean Top-2 regret = **0.0597**, Top-1 match = **2/10**, Top-2 hit = **3/10**

## Held-Out Model Comparison: Predicted Best Arm vs Empirical Stage C Winner

| Held-Out Model | Pred Best Arm (`a_t`/`a_a`) | Empirical Winner (`a_t`/`a_a`) | Pred Util | Emp Util | Top-1 Regret | Top-2 Regret | Hit |
| --- | --- | --- | ---: | ---: | ---: | ---: | :---: |
| `flint-iq8r` | `mild` (0.030/0.008) | `think_only` (0.065/0.000) | +0.0439 | +0.2041 | 0.1602 | 0.1602 | Miss |
| `gemma4-26b-a4b-dflash-i8` | `strong` (0.080/0.020) | `mild` (0.030/0.008) | +0.3539 | +0.4773 | 0.1235 | 0.1235 | Miss |
| `gemma4-31b-exl3` | `mild` (0.030/0.008) | `think_only` (0.065/0.000) | +0.0341 | +0.1051 | 0.0711 | 0.0711 | Miss |
| `inkling-2-mini-iq4r` | `mid` (0.050/0.015) | `strong` (0.080/0.020) | +0.2873 | +0.2954 | 0.0081 | 0.0047 | Miss |
| `ling-3.0-tiny-iq8r` | `strong` (0.080/0.020) | `mid` (0.050/0.015) | -0.0060 | +0.2376 | 0.2436 | 0.0000 | Top-2 |
| `minicpm5-2b-iq8r` | `strong` (0.080/0.020) | `mild` (0.030/0.008) | +0.4621 | +0.5582 | 0.0961 | 0.0961 | Miss |
| `muse-glimmer-30b-iq4r-v4` | `strong` (0.080/0.020) | `strong` (0.080/0.020) | -0.1023 | -0.1023 | 0.0000 | 0.0000 | Top-1 |
| `qwen3.6-35b-a3b-iq8r` | `mild` (0.030/0.008) | `mid` (0.050/0.015) | +0.2279 | +0.3210 | 0.0931 | 0.0931 | Miss |
| `qwen3.8-27b-iq4r` | `strong` (0.080/0.020) | `strong` (0.080/0.020) | +0.2781 | +0.2781 | 0.0000 | 0.0000 | Top-1 |
| `qwen3.8-next-flash-iqr-v4` | `strong` (0.080/0.020) | `mild` (0.030/0.008) | +0.3644 | +0.4490 | 0.0846 | 0.0481 | Miss |

## Zero-Shot Phase-Split v0.6 Suggestions (Per Held-Out Model)

| Held-Out Model | `alpha_think` | `alpha_answer` | `think_ramp_start` | `cnp_clamp` | `window_width` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `flint-iq8r` | 0.0600 | 0.0280 | 512 | 0.180 | 6 |
| `gemma4-26b-a4b-dflash-i8` | 0.0800 | 0.0280 | 128 | 0.220 | 8 |
| `gemma4-31b-exl3` | 0.0800 | 0.0240 | 512 | 0.120 | 14 |
| `inkling-2-mini-iq4r` | 0.0800 | 0.0200 | 512 | 0.220 | 4 |
| `ling-3.0-tiny-iq8r` | 0.0800 | 0.0200 | 512 | 0.220 | 4 |
| `minicpm5-2b-iq8r` | 0.0700 | 0.0280 | 512 | 0.150 | 8 |
| `muse-glimmer-30b-iq4r-v4` | 0.0800 | 0.0200 | 512 | 0.220 | 6 |
| `qwen3.6-35b-a3b-iq8r` | 0.0300 | 0.0120 | 512 | 0.120 | 5 |
| `qwen3.8-27b-iq4r` | 0.0600 | 0.0280 | 512 | 0.180 | 8 |
| `qwen3.8-next-flash-iqr-v4` | 0.0800 | 0.0280 | 128 | 0.220 | 12 |
