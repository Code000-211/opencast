# OpenCAST v0.5 — Unified 10-Architecture Packs (2,000-Prompt Calibration Corpus)

Every one of the **10 verified LLM architectures** now ships with a unified, reproducible **OpenCAST v0.5** pack trained on our **2,000-prompt extreme calibration corpus** (`d_pca=48`, 80 LightGBM trees, 31 leaves, 3-layer probe fusion), combining all **7 OpenCAST modules + 3 `CAST v3+` runtime features**:
1. **Cross-Model LightGBM Warmstart (`within_model_rank` + 10 physical prefill features)**
2. **Automatic `u_ca` vs Woodbury `shrinkage_lda` + `per_layer_norm_scale`**
3. **Phase-B Geodesic / Smooth Cosine-Gate (`steering_mode`, `gate_tau`)**
4. **3-Layer Probe Fusion (`25%`, `40%`, `55%` depth)** feeding BOTH:
   - **8-Vector LightGBM ML Router (`ml_router_gbdt.h`)**
   - **Joint Neural Multi-View Router (`joint_neural_router.h`)**
5. **Learned TTC Value-Head (`value_gbdt.h`, LightGBM 4.7.0)**
6. **Symmetric Löwdin Orthogonalization** across all 8 expert vectors (`<= 4e-7` max error)
7. **Native `CAST v3+` Bundle Export** (`<arch>-cast-v3plus.gguf` + `.json` + `cast_v3plus_runtime.h`):
   - **Phase-Split Routing (`route_map: [prefill=-1, think=anti_overthink, answer=specialist]`, `neutral_strict: [-1, -1, -1]`)**
   - **Delayed Ramping (`think_ramp: 384 -> 2048`) + Leaky-PID Loop-Breaker**
   - **Rank-32 Subspace OOD-Abstention (`Rank32OODGate`)**

## 120-Prompt vs. 2,000-Prompt Calibration Results (All 10 Architectures)

| Model | 3-Layer Fusion | 8V F1 (120p) | **8V F1 (2,000p)** | Exact Match (8V) | Bypass Spec. | Rank-32 OOD (`orth_res`) | Löwdin Err | Build Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `muse-glimmer-30b-iq4r-v4` | `[13, 20, 28]` | `0.8740` | **`0.9461`** (`+0.072`) | `89.0%` | `97.1%` | `< 0.212` | `2.0e-7` | `224.2s` |
| `qwen3.8-27b-iq4r` | `[16, 25, 35]` | `0.9059` | **`0.9446`** (`+0.039`) | `89.3%` | **`100.0%`** | `< 0.139` | `1.0e-7` | `338.9s` |
| `qwen3.6-35b-a3b-iq8r` | `[10, 16, 21]` | `0.8564` | **`0.9445`** (`+0.088`) | `89.3%` | `98.5%` | `< 0.363` | `2.0e-7` | `80.6s` |
| `flint-iq8r` | `[12, 19, 26]` | `0.9634` | **`0.9416`** | `88.8%` | **`100.0%`** | `< 0.499` | `2.0e-7` | `93.4s` |
| `gemma4-26b-a4b-dflash-i8` | `[7, 12, 16]` | `0.8606` | **`0.9310`** (`+0.070`) | `85.0%` | `98.5%` | `< 0.302` | `3.0e-7` | `86.1s` |
| `minicpm5-2b-iq8r` | `[10, 16, 23]` | `0.6502` | **`0.9242`** (`+0.274`) | `84.0%` | **`100.0%`** | `< 0.263` | `4.0e-7` | `36.6s` |
| `inkling-2-mini-iq4r` | `[6, 9, 13]` | `0.8611` | **`0.9209`** (`+0.060`) | `83.3%` | `98.5%` | `< 0.371` | `2.0e-7` | `132.3s` |
| `ling-3.0-tiny-iq8r` | `[6, 9, 13]` | `0.7659` | **`0.9198`** (`+0.154`) | `85.8%` | `98.5%` | `< 0.186` | `4.0e-7` | `50.4s` |
| `gemma4-31b-exl3` | `[15, 24, 32]` | `0.4537` | **`0.8267`** (`+0.373`) | `68.5%` | `98.5%` | `< 0.151` | `1.0e-7` | `274.4s` |
| `qwen3.8-next-flash-iqr-v4` | `[12, 19, 26]` | `0.2745` | `0.2239` *(TP=4 tap outlier)* | `19.8%` | `97.1%` | `< 1.074` | `1.0e-7` | `151.5s` |

*(Full per-route F1 breakdown and manifests are in [summary_v05_2k_10arch.json](summary_v05_2k_10arch.json).)*
