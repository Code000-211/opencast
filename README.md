# OpenCAST (CAST v4)

Universal Runtime Activation Steering Framework for quantized and full-precision LLMs (`.rad`, GGUF, FP8, EXL3, PyTorch) — zero weight modification, zero re-quantization.

- **Exact Geodesic Cosine Clamp:** `0.00%` cosine undershoot, exact norm preservation, and scale invariance across activation norm spikes.
- **Centered Ablation & Vector Hygiene:** Benign common-mode removal (`u_CA`), outlier-proof winsorization, SVD nuisance-subspace orthogonalization, and conflict-free multi-attribute Gram-Schmidt.
- **Auto-Profiler & LOO Pruner:** Single-pass Trace-Fisher Discriminant (`F_{l+1}`), topic-matched paired-SNR mid-stack band selection, outlier/cliff detection, and automated Leave-One-Out Pareto pruning.
- **Zero-KV `</think>`-Exit & Adaptive Shared-KV TTC:** Couples parallel test-time compute directly to latched CAST routes (`--ttc-cast-routes`).
- **Supply-Chain Security Guard:** Static GGUF trailing-byte verification, forbidden `chat_template`/Jinja2 blocking, and base-model SHA256 pinning.

## Verified Result: Gemma 4 31B EXL3 Anti-Overthinking (`169 KB`)

Using topic-matched paired contrastive tapping + Winsorization + Centered Ablation (`u_CA`) on `keptn/gemma4-31b-exl3` (`L25..L32`, `scale=10.0`), zero weights modified:

| Benchmark (`temperature=0.0`) | Stock `gemma4-31b` | OpenCAST `paired_s10` | Delta |
| :--- | :---: | :---: | :---: |
| **Hard Math Exact** (`max_tokens=2048`) | 1/6 | **4/6** | **+300%** (`-20.6%` tokens, `-18.1%` wall time) |
| **Prose Content Delivered** (`max_tokens=1024`) | 11,997 chars (0/6 `stop`) | **15,305 chars (2/6 `stop`)** | **+27.6% content**, `-4.3%` tokens |
| **Control Accuracy** (`max_tokens=256`) | **6/6** (571 tok) | **6/6** (**355 tok**) | **0 regressions**, **-37.8% tokens** |

Full bundle, reproducibility manifest, and benchmark breakdown: [`examples/gemma4_31b_anti_overthink/`](examples/gemma4_31b_anti_overthink/README.md).

## Quick Verification
```bash
PYTHONPATH=. python3 -m opencast.cli verify examples/gemma4_31b_anti_overthink/gemma4-control-vector.gguf
```
