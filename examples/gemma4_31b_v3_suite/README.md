# Gemma 4 31B EXL3 — OpenCAST v0.3 Live-Verified Suite

All three OpenCAST v0.3 pillars live-trained and verified on [`keptn/gemma4-31b-exl3`](https://huggingface.co/keptn/gemma4-31b-exl3) (`gemma4-31b-exl3-4.89bpw.rad`, 100% frozen quantized weights):

## 1. Neural Multi-View Sigmoid-MLP Router (`neural_gate/`)
- **Data:** 280 multi-label prompts (single-domain, 4 hybrid combinations `[1,1,0]`, `[0,1,1]`, `[1,0,1]`, `[1,1,1]`, long-context logs/specs, and `[0,0,0]` bypass negatives), tapped in 37.3s on 1× R9700.
- **Model:** Frozen PCA-32 bottleneck + 2-Layer Sigmoid-MLP (`96 → 48 → 3`) on **`L27`** (trained in `< 1s` on CPU).
- **Held-out Validation (56 unseen prompts):**
  - **Macro-F1:** **`0.8506`** (`anti_overthink`: **96.7%**, `code_rigor`: **84.4%**, `anti_slop`: **74.1%**)
  - **Exact Multi-Label Match:** **`76.8%`**
  - **Bypass Specificity (`[0,0,0]`):** **`92.3%`** (`100.0%` on `L28`/`L29`)

## 2. Dual-Use Hidden-State Value-MLP (`value_head/`)
- **Data:** 48 verified Gemma 4 31B math rollouts (`10` clean solves vs `38` overthinking/cutoffs); tapped at **~350 characters into `<think>`**.
- **Model:** Frozen PCA-16 + 2-Layer Value-MLP on **`L33`**, exported as both `value_head.npz` and verified `gemma4-value-head.gguf` (368 KB).
- **Held-out Validation:**
  - **Val AUROC:** **`1.0000` (100.0%)**
  - **Val Accuracy:** **`91.7%`**
  - **Early-Pruning Precision / Recall:** **`90.9%` / `100.0%`** (catches 100% of failing traces early!)

## 3. Backprop-Free Subspace MeZO/SPSA `optimize-grad` (`mezo_opt/`)
- **Method:** 2-point SPSA inside a 4D SVD paired-diff subspace on `L25..L32` directly on frozen 4.89-bpw EXL3 weights (zero backpropagation, zero dequantization).
- **Result (`mezo_summary.json`):**
  - **Loss:** `0.6226` → **`0.0903` (-85.5%)**
  - **Hard Math Exact:** `2/4` → **`4/4` (100%)**
  - **Hard Math Tokens:** `5,865` → **`4,098` (-30.1%)**
  - **Control Accuracy:** **`2/2` (100%, 0 regressions)**
  - **Verified `.cast4` GGUF:** `mezo_opt/gemma4-mezo-control-vector.gguf` (172 KB, `opencast verify` PASS).
