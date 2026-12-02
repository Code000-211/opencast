# OpenCAST (CAST v4) v0.4

Universal Runtime Activation Steering, Neural Multi-View Routing, Quantized Gradient/MeZO Optimization, Closed-Loop ML Control & Meta-Calibration for any LLM (`.rad`, GGUF, FP8, EXL3, PyTorch/HF, MLX, vLLM, SGLang, `llama.cpp`) — zero weight modification, zero re-quantization.

## New in v0.4 (Closed-Loop ML Stack)
- **Closed-Loop Bandit / GRPO-lite (`optimize/bandit_gate.py`):** Optimizes `NeuralGateModel` directly from scalar outcome rewards (unit tests, exact math, token efficiency) without manual multi-label annotations.
- **Unsupervised Top-K Sparse Concept Discovery (`extract/discovery.py`):** Discovers discriminative latent failure/success concepts directly from verified `X_good` vs `X_bad` rollouts and exports them as `.cast4` GGUFs.
- **Continual Self-Improvement Loop (`optimize/continual.py`):** Persistent `TraceBuffer` + regression-guarded `run_continual_refit` (blocks promotion if validation AUROC regresses).
- **Learned TTC Pruner & Zero-Dependency C++17 Value-Head Header (`runtime/ttc_pruner.py`, `export/value_head_cpp.h`):** Mid-`<think>` early branch pruning / Mini-MCTS slot reallocation with `< 1e-5` bit-verified C++/Python parity for Radiance Shared-KV TTC.
- **Cross-Model Meta-Calibration (`optimize/meta_calibrator.py`):** Pre-seeded with verified Gemma 4 31B EXL3 & HY4-Flash runs to predict zero-shot `(alpha_rel, scale, window_width, router_layer)` for unseen LLMs from cheap prefill stats.

## New in v0.3
- **Neural Multi-View Router (`router/neural_gate.py`, `router/dataset.py`):** Frozen PCA-32 bottleneck + 3-view context pooling (`z_last`, `z_recent`, `z_salient` 1-head attention pool) + Multi-Label Sigmoid-MLP + energy-capped Löwdin blending + Hybrid Mid-Decode EMA Re-Gating (`K=24..32` + `</think>` / code-fence triggers).
- **Dual-Backend `optimize-grad` (`optimize/grad_opt.py`):** Optimizes only the ~170 KB steering vectors on 100% frozen weights via **Autograd** (BF16 + 4-bit/8-bit HF / QLoRA-style) OR backprop-free **Subspace MeZO/SPSA** (EXL3 / `.rad` / GGUF / API).
- **Dual-Use Hidden-State Value-MLP (`optimize/value_head.py`):** Predicts `V(h_t) in [0, 1]` mid-`<think>` for dynamic `N=1` EMA steering modulation and `N>1` Shared-KV TTC / Mini-MCTS early branch pruning (portable `.npz` + `.cast4` GGUF export).
- **Live-Verified Gemma 4 31B EXL3 v0.3 Suite:** [`examples/gemma4_31b_v3_suite/`](examples/gemma4_31b_v3_suite/README.md) — Neural Router **Macro-F1 0.851** (`anti_overthink` **96.7%**), Value-MLP **AUROC 1.000** (`100%` early-prune recall), and Subspace MeZO on frozen EXL3 **Loss `0.623 → 0.090` (-85.5%, `4/4` Hard Math, `-30.1%` tokens)**.

## Core Capabilities
- **Architecture-Agnostic Topology & VLM Hardening (`adapter.py`):** Auto-detects `num_layers`, `layer_prefix`, `norm_style` (`pre_norm`, `post_norm_w`, `post_norm_1pw`), MoE routers, Mamba/DeltaNet hybrid layers, and VLM vision towers (`AutoModelForImageTextToText` fallback + safe `get_input_embeddings()` device routing).
- **Steering Mathematics (`geodesic.py`, `ablation.py`, `paired.py`):**
  - Dimensionless auto-calibration (`scale = alpha_rel * median(||h_l||_2)`) + per-layer norm scaling + directional Cohen's-$d$ SNR + `fisher.py` unembedding-cliff guard.
  - **Centered Ablation (`u_CA`)** and **Woodbury Dual-Space Shrinkage Fisher LDA** + benign SVD nuisance-subspace projection (`< 2 ms` on CPU).
  - **Smoothly-Gated Geodesic Steering** (`tanh` angular gate → exact identity when aligned) and **State-Adaptive Rank-$k$ Subspace Geodesic Steering**.
- **Modular Multi-Route CAST Packs (`router/pack.py`, `router/library.py`):**
  - Compose independent `.cast4` vectors from a library into a dynamic prompt router (with explicit `bypass` routes) via CLI or declarative `router_pack.toml`.
  - **3-Signal LOO-Calibrated OOD Gate** (prototype cosine + orthogonal subspace energy $d_\perp^2$ + calibrated entropy → safe `bypass`), **Soft Multi-Label Blending** with **Symmetric Löwdin Orthogonalization**, and **Multi-Layer Probe Fusion**.
- **Fast & Safe AutoTune (`optimize/autotune.py`, `optimize/scorers.py`):**
  - Zero-rollout **Prefill KL-Ceiling Auto-Bracketing**, **3-Stage Successive Halving**, deterministic **Collapse/Loop/Drift Gate** (`zlib` ratio + `distinct_n(3)` + `LoopAbortStoppingCriteria`), and **Recipe-Native Probe Suites** (`anti_overthink`, `anti_slop`, `code_rigor`).
- **Zero-Fork Engine Portability & Supply-Chain Security:**
  - Pure-NumPy `.cast4` GGUF v3 loader (`opencast/io/cast4.py`) with dual **Radiance (0-indexed)** & **Upstream `llama.cpp` (1-indexed + `--bake-scale`)** compatibility.
  - Out-of-tree plugins for **MLX**, **vLLM** (`vllm.general_plugins` CUDA-graph-safe `CASTWorkerExtension`), and **SGLang**, plus **Prefill KV-Cache Hygiene** (`h[:, -1:, :]`) and `opencast-library.json` Hub distribution with `base_model_sha256` auto-pinning.

## Quickstart
```bash
# List built-in topic-matched recipes
PYTHONPATH=. python3 -m opencast.cli recipes

# Automated sweep (KL-ceiling + Successive Halving + Pareto) on any HF LLM/VLM
PYTHONPATH=. python3 -m opencast.cli autotune-hf --model meta-llama/Llama-3.1-8B-Instruct --recipe anti_overthink -o out/

# Build a self-contained upstream llama.cpp compatible control vector
PYTHONPATH=. python3 -m opencast.cli build --tap-dir /path/to/taps --arch llama --compat llama.cpp --bake-scale -o out/

# Compose a Multi-Route CAST Pack from router_pack.toml
PYTHONPATH=. python3 -m opencast.cli pack-router-hf --config router_pack.toml --library-dir ./library -o pack/

# Static security audit & pack inspection
PYTHONPATH=. python3 -m opencast.cli verify out/llama-control-vector.gguf
PYTHONPATH=. python3 -m opencast.cli inspect-pack examples/gemma4_31b_router_pack/pack
```

## Verified Results: Gemma 4 31B EXL3
- **Single-Vector Anti-Overthinking (`169 KB`, `L25..L32`, `scale=10.0`):** Hard Math **4/6 vs 1/6 Stock (+300 %, -20.6 % tokens, -18.1 % wall time)**, Prose **+27.6 % content**, Control **6/6 (0 regressions, -37.8 % tokens)**. Details: [`examples/gemma4_31b_anti_overthink/`](examples/gemma4_31b_anti_overthink/README.md).
- **4-Route CAST Pack v2 (`L32`, `routing_mode=soft`, `orthogonalize=lowdin`):** **100.0 % LOO Routing Accuracy** across `deep_reasoning`, `code_tech`, `prose`, and `general_qa` (`bypass`), with calibrated 3-signal OOD gate and `opencast-library.json`: [`examples/gemma4_31b_router_pack/`](examples/gemma4_31b_router_pack/pack/router.json).
