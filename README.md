# OpenCAST (CAST v4)

Universal Runtime Activation Steering Framework for quantized and full-precision LLMs (`.rad`, GGUF, FP8, EXL3, PyTorch/HuggingFace) — zero weight modification, zero re-quantization.

## Why OpenCAST Generalizes Across Any LLM
- **Architecture-Agnostic Topology Discovery (`inspect_hf_model`):** Auto-detects `num_layers`, `layer_prefix` (`model.layers`, `language_model.model.layers`, `transformer.h`, `gpt_neox.layers`, `model.decoder.layers`), `norm_style` (`pre_norm`, `post_norm_w`, `post_norm_1pw`), MoE routers, and VLM vision towers.
- **Dimensionless Auto-Calibration (`alpha_rel`):** Instead of hand-tuning model-specific scales (`1.5` on 8B vs `10.0` on 31B), OpenCAST calibrates `scale = alpha_rel * median(||h_l||_2)` automatically from each model's measured residual norm (`default alpha_rel = 0.033`).
- **100% Topic-Matched Paired Recipes:** Built-in recipes (`anti_overthink`, `anti_slop`, `code_rigor`) or custom JSON pairs eliminate topic drift via Winsorization (`q=0.995`) + Centered Ablation (`u_CA`).
- **Automated Sweep & Pareto Selector (`autotune-hf`):** Sweeps `alpha_rel × weighting` (`uniform`, `snr2`, `snr2_norm`) with zero server restarts, enforces a strict **zero-regression control gate**, and exports the Pareto-optimal `.cast4` bundle + `autotune_report.json`.
- **Exact Geodesic Cosine Clamp & Supply-Chain Security Guard:** `0.00%` cosine undershoot, static GGUF trailing-byte verification, forbidden `chat_template`/Jinja2 blocking, and base-model SHA256 pinning.

## Quickstart (Any HuggingFace LLM)
```bash
# 1. List built-in topic-matched recipes
PYTHONPATH=. python3 -m opencast.cli recipes

# 2. One-command tap + dimensionless auto-calibration + .cast4 GGUF export
PYTHONPATH=. python3 -m opencast.cli auto-hf --model meta-llama/Llama-3.1-8B-Instruct --recipe anti_overthink -o out/

# 3. Or run full automated sweep (alpha_rel x weighting) with hard control gate
PYTHONPATH=. python3 -m opencast.cli autotune-hf --model meta-llama/Llama-3.1-8B-Instruct --recipe anti_overthink -o out/

# 4. Verify any .cast4 bundle statically before loading
PYTHONPATH=. python3 -m opencast.cli verify out/llama-control-vector.gguf
```

Apply any verified `.cast4` GGUF in PyTorch/HuggingFace in one line:
```python
from opencast.runtime.hf import steer_hf_model

with steer_hf_model(model, "out/llama-control-vector.gguf"):
    out = model.generate(**inputs, max_new_tokens=512)
```

## Verified Result: Gemma 4 31B EXL3 Anti-Overthinking (`169 KB`)

Using topic-matched paired contrastive tapping + Winsorization + Centered Ablation (`u_CA`) on `keptn/gemma4-31b-exl3` (`L25..L32`, `alpha_rel = 0.033` → `scale = 10.0`), zero weights modified:

| Benchmark (`temperature=0.0`) | Stock `gemma4-31b` | OpenCAST `paired_s10` | Delta |
| :--- | :---: | :---: | :---: |
| **Hard Math Exact** (`max_tokens=2048`) | 1/6 | **4/6** | **+300%** (`-20.6%` tokens, `-18.1%` wall time) |
| **Prose Content Delivered** (`max_tokens=1024`) | 11,997 chars (0/6 `stop`) | **15,305 chars (2/6 `stop`)** | **+27.6% content**, `-4.3%` tokens |
| **Control Accuracy** (`max_tokens=256`) | **6/6** (571 tok) | **6/6** (**355 tok**) | **0 regressions**, **-37.8% tokens** |

Full bundle, reproducibility manifest, and benchmark breakdown: [`examples/gemma4_31b_anti_overthink/`](examples/gemma4_31b_anti_overthink/README.md).
