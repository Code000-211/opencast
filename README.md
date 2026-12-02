# OpenCAST (CAST v4) v0.2

Universal Runtime Activation Steering & Multi-Route CAST Framework for quantized and full-precision LLMs (`.rad`, GGUF, FP8, EXL3, PyTorch/HF, MLX, vLLM, SGLang, `llama.cpp`) — zero weight modification, zero re-quantization.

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
