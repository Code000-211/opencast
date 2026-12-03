# OpenCAST v0.4 — 10-Architecture LightGBM 4.7.0 Full-Stack Optimizer v2 & 8-Vector ML Router

Cross-model live validation across **10 distinct LLM architectures** (**58 real trials**, residual norm `||h||₂` spanning `2.57` to `300.1` — **117×** range), combining:
- **8-Vector LightGBM 4.7.0 Multi-Label ML Router** (`EXTENDED_8_ROUTES`: `anti_overthink`, `code_rigor`, `anti_slop`, `concise_direct`, `step_by_step`, `factual_grounded`, `structured_format`, `creative_voice` + calibrated OOD `bypass`), Symmetric Löwdin Orthogonalization, and zero-dependency C++17 `ml_router_gbdt.h` codegen.
- **Full-Stack LightGBM 4.7.0 Optimizer v2** (`16` tunable OpenCAST parameters including `band_center_offset`, `per_layer_norm_scale`, `weighting`, `method`, `alpha_rel`, `window_frac`).

## 1. 8-Vector LightGBM 4.7.0 ML Router Results (5 Newly Trained Architectures)

| Model | Arch / Depth | `||h||₂` | Router Layer | Val Macro-F1 | Bypass Specificity | Löwdin Orth. Error | C++17 Header |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `minicpm5-2b-iq8r` | `llama_dense_fp8`, `42L`, `D=2048` | `29.14` | `L17` | `0.7991` | **`1.0000`** | `2.38e-07` | `minicpm5-2b-iq8r/ml_router_8v/ml_router_gbdt.h` |
| `ling-3.0-tiny-iq8r` | `bailing_hybrid`, `24L`, `D=1536` | `13.08` | `L10` | `0.7696` | **`1.0000`** | `1.19e-07` | `ling-3.0-tiny-iq8r/ml_router_8v/ml_router_gbdt.h` |
| `gemma4-26b-a4b-dflash-i8` | `gemma4`, `30L`, `D=2816` | `94.86` | `L12` | **`0.8446`** | **`1.0000`** | `2.38e-07` | `gemma4-26b-a4b-dflash-i8/ml_router_8v/ml_router_gbdt.h` |
| `qwen3.6-35b-a3b-iq8r` | `qwen35moe`, `40L`, `D=2048` | `2.77` | `L16` | **`0.8612`** | **`1.0000`** | `2.38e-07` | `qwen3.6-35b-a3b-iq8r/ml_router_8v/ml_router_gbdt.h` |
| `flint-iq8r` | `flint`, `49L`, `D=2048` | `2.66` | `L20` | **`0.8583`** | **`1.0000`** | `1.19e-07` | `flint-iq8r/ml_router_8v/ml_router_gbdt.h` |

## 2. Full-Stack LightGBM v2 Live Highlights (5 New Architectures)

- **`minicpm5-2b-iq8r`**: Hard Math **`3/6` → `6/6` (100%, doubled!)** at `-5.9%` tokens (`6,065 → 5,706`) with `3/3` Control (`u_ca, alpha_rel=0.045, w=4, band_center_offset=+0.05`).
- **`flint-iq8r`**: Hard Math **`6/6` (100%)** at **`-19.5%` tokens** (`1,707 → 1,374`), Prose `stop` **`1/3 → 2/3`**, `3/3` Control (`u_ca, alpha_rel=0.033, w=5, per_layer_norm_scale=True`).
- **`ling-3.0-tiny-iq8r`**: Hard Math **`2/6` → `4/6`** (doubled; Control Gate caught `3/3 → 2/3` regression and flagged `-0.5`, confirming the necessity of the OOD bypass router).
- **`gemma4-26b-a4b-dflash-i8`**: Hard Math **`0/6` → `1/6`** at `-3.7%` tokens (`6,144 → 5,919`), `3/3` Control (`band_center_offset=+0.05`).
- **`qwen3.6-35b-a3b-iq8r`**: Control **`2/3` → `3/3`** (`IT 1/4/5`).

## 3. Exact Leave-One-Model-Out (LOMO) Cross-Validation — 10 Architectures, 58 Real Trials

| Unseen Holdout Architecture | Trials | Top-1 Regret | Top-2 Regret |
| :--- | :---: | :---: | :---: |
| `flint-iq8r` | 5 | `0.0351` | **`0.0000`** |
| `gemma4-26b-a4b-dflash-i8` | 5 | `0.0888` | `0.0038` |
| `hy4-flash-moe` | 3 | **`0.0000`** | **`0.0000`** |
| `inkling-2-mini-iq4r` | 5 | `0.0178` | **`0.0000`** |
| `keptn/gemma4-31b-exl3` | 15 | `0.4984` | `0.0777` |
| `ling-3.0-tiny-iq8r` | 5 | **`0.0000`** | **`0.0000`** |
| `minicpm5-2b-iq8r` | 5 | `0.0073` | `0.0073` |
| `qwen3.6-35b-a3b-iq8r` | 5 | **`0.0000`** | **`0.0000`** |
| `qwen3.8-27b-iq4r` | 5 | `0.1508` | **`0.0000`** |
| `qwen3.8-next-flash-iqr-v4` | 5 | **`0.0000`** | **`0.0000`** |
| **Mean across all 10 unseen architectures** | **58** | **`0.0798`** | **`0.0089`** (7/10 exact `0.0000`) |
