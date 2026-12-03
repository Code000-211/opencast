# OpenCAST v0.5 — Unified 10-Architecture Packs (All 7 OpenCAST Modules + 3 CAST v3+ Features)

Every one of the **10 verified LLM architectures** now ships with a unified, reproducible OpenCAST v0.5 pack combining:
1. **Cross-Model LightGBM Warmstart (`within_model_rank` + 10 physical prefill features)**
2. **Automatic `u_ca` vs Woodbury `shrinkage_lda` + `per_layer_norm_scale`**
3. **Phase-B Geodesic / Smooth Cosine-Gate (`steering_mode`, `gate_tau`)**
4. **3-Layer Probe Fusion (`25%`, `40%`, `55%` depth)** feeding BOTH:
   - **8-Vector LightGBM ML Router (`ml_router_gbdt.h`)**
   - **Joint Neural Multi-View Router (`joint_neural_router.h`)**
5. **Learned TTC Value-Head (`value_gbdt.h`, LightGBM 4.7.0)**
6. **Symmetric Löwdin Orthogonalization** across all 8 expert vectors (`< 5e-7` max error)
7. **Native `CAST v3+` Bundle Export** (`<arch>-cast-v3plus.gguf` + `.json` + `cast_v3plus_runtime.h`):
   - **Phase-Split Routing (`route_map: [prefill=-1, think=anti_overthink, answer=specialist]`, `neutral_strict: [-1, -1, -1]`)**
   - **Delayed Ramping (`think_ramp: 384 -> 2048`) + Leaky-PID Loop-Breaker**
   - **Rank-32 Subspace OOD-Abstention (`Rank32OODGate`)**

## All 10 Built & Deployed Architectures

| Model | LGBM Warmstart (`within_model_rank`) | 3-Layer Fusion | 8V ML-Router F1 | Rank-32 OOD (`orth_res`) | Löwdin Err | Value-Head |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `flint-iq8r` | `shrinkage_lda`, `a=0.012`, `w=5`, `geodesic(tau=0.15)` | `[12, 19, 26]` | **`0.9634`** | `< 0.362` | `2.0e-7` | `lightgbm` |
| `qwen3.8-27b-iq4r` | `shrinkage_lda`, `a=0.024`, `w=14`, `geodesic(tau=0.30)` | `[16, 25, 35]` | **`0.9059`** | `< 0.105` | `2.0e-7` | `lightgbm` |
| `muse-glimmer-30b-iq4r-v4` | `shrinkage_lda`, `a=0.024`, `w=6`, `additive` | `[13, 20, 28]` | **`0.8740`** | `< 0.156` | `2.0e-7` | `lightgbm` |
| `inkling-2-mini-iq4r` | `shrinkage_lda`, `a=0.024`, `w=4`, `additive` | `[6, 9, 13]` | **`0.8611`** | `< 0.265` | `1.0e-7` | `lightgbm` |
| `gemma4-26b-a4b-dflash-i8` | `shrinkage_lda`, `a=0.024`, `w=4`, `additive` | `[7, 12, 16]` | **`0.8606`** | `< 0.216` | `3.0e-7` | `lightgbm` |
| `qwen3.6-35b-a3b-iq8r` | `shrinkage_lda`, `a=0.012`, `w=4`, `geodesic(tau=0.15)` | `[10, 16, 21]` | **`0.8564`** | `< 0.239` | `1.0e-7` | `lightgbm` |
| `ling-3.0-tiny-iq8r` | `shrinkage_lda`, `a=0.018`, `w=4`, `ablation` | `[6, 9, 13]` | `0.7659` | `< 0.138` | `4.0e-7` | `lightgbm` |
| `minicpm5-2b-iq8r` | `u_ca`, `a=0.024`, `w=5`, `geodesic(tau=0.15)` | `[10, 16, 23]` | `0.6502` | `< 0.175` | `4.0e-7` | `lightgbm` |
| `gemma4-31b-exl3` | `u_ca`, `a=0.030`, `w=8`, `ablation(tau=0.30)` | `[15, 24, 32]` | `0.4537` | `< 0.129` | `2.0e-7` | `lightgbm` |
| `qwen3.8-next-flash-iqr-v4` | `u_ca`, `a=0.012`, `w=4`, `additive` | `[12, 19, 26]` | `0.2745` | `< 0.586` | `1.0e-7` | `lightgbm` |

*(Note: `gemma4-31b-exl3` and `qwen3.8-next-flash` show lower 8V F1 at 120 router prompts and will benefit directly from expanding the router calibration corpus from 120 to ~800 prompts.)*
