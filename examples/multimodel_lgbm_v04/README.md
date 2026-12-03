# OpenCAST v0.4 — Cross-Model LightGBM 4.7.0 Optimizer & Multi-Route CAST Packs

Verified overnight multi-model training and validation across **5 completely different LLM architectures** whose residual-stream norms span **117× (`||h||_2` from `2.57` to `300.1`)** — zero weight modification, zero manual scale guessing.

## 1. Cross-Model Live Benchmark Validation (Stock vs OpenCAST v0.4)

| Model (Architecture) | `num_layers` / `||h||_2` | Auto `scale` (`alpha_rel=0.033`) | Hard Math (`\boxed{}`) | Hard Code (Python Unit Tests) | Prose Clean `stop` | Control Gate | 4-Class Router LOO |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen3.8-27b-iq4r`** (Hybrid Linear-Attn + GQA) | 64L / `51.3` | `1.69` | `5/6` → **`6/6` (-40.1% tok)** | `2/3` → **`3/3` (-34.9% tok)** | `1/3` → **`3/3` (-48.3% tok)** | **3/3** (0 regr.) | **`100.0%`** (`L22`) |
| **`inkling-2-mini-iq4r`** (24L Recurrent) | 24L / `31.8` | `1.05` | `5/6` → **`6/6` (-25.7% tok)** | `2/3` → `2/3` (-13.1% tok) | `3/3` → **`3/3` (-24.2% tok)** | **3/3** (0 regr.) | **`100.0%`** (`L10`) |
| **`qwen3.8-next-flash-iqr-v4`** (121GB Hyper-Conn MoE) | 48L / `2.57` | `0.0825` | `5/6` → **`6/6` (-15.8% tok)** *(via LGBM UCB!)* | `3/3` (code route) | `0/3` → **`1/3`** | **3/3** (0 regr.) | `47.9%` (`L24`) |
| **`gemma4-31b-exl3`** (Dense Post-Norm) | 60L / `300.1` | `9.90` | `1/6` → **`4/6` (-29.8% tok)** *(via `per_layer_norm_scale`!)* | — | `0/6` → **`2/6` (+27.6% content)** | **6/6** (-37.8% tok) | **`100.0%`** (`L32`) |

## 2. Leave-One-Model-Out (LOMO) Cross-Validation — LightGBM 4.7.0 Optimizer (33 Real Trials)

Each architecture is held out completely from training; LightGBM 4.7.0 predicts the optimal config zero-shot from prefill statistics alone:

| Held-Out Unseen Architecture | Trials | True Best Pareto | LGBM Top-1 Pareto | LGBM Top-2 Pareto | Top-1 Regret | Top-2 Regret |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`keptn/gemma4-31b-exl3`** | 15 | `0.9400` | **`0.9400`** | **`0.9400`** | **`0.0000`** | **`0.0000`** |
| **`qwen3.8-next-flash-iqr-v4`** | 5 | `1.0596` | **`1.0596`** | **`1.0596`** | **`0.0000`** | **`0.0000`** |
| **`hy4-flash-moe`** | 3 | `0.9100` | **`0.9100`** | **`0.9100`** | **`0.0000`** | **`0.0000`** |
| **`inkling-2-mini-iq4r`** | 5 | `1.0752` | `1.0579` | `1.0579` | `0.0173` | `0.0173` |
| **`qwen3.8-27b-iq4r`** | 5 | `1.2151` | `1.0996` | **`1.2151`** | `0.1155` | **`0.0000`** |

- **Mean Top-2 Regret across all 5 unseen architectures:** **`0.0035`** (4/5 architectures at exact `0.0000` regret!).
- **Files:** `lgbm_multimodel_db.jsonl` (33 real trials), `overnight_summary.json`, and 3 verified Multi-Route CAST Packs (`qwen3.8-27b-iq4r/pack/`, `inkling-2-mini-iq4r/pack/`, `qwen3.8-next-flash-iqr-v4/pack/`).
