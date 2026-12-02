# OpenCAST (CAST v4)

Universal Runtime Activation Steering Framework for quantized and full-precision LLMs (`.rad`, GGUF, FP8, EXL3, PyTorch) — zero weight modification, zero re-quantization.

- **Exact Geodesic Cosine Clamp:** `0.00%` cosine undershoot, exact norm preservation, and scale invariance across activation norm spikes.
- **Centered Ablation & Vector Hygiene:** Benign common-mode removal (`u_CA`), outlier-proof winsorization, SVD nuisance-subspace orthogonalization, and conflict-free multi-attribute Gram-Schmidt.
- **Auto-Profiler & LOO Pruner:** Single-pass Trace-Fisher Discriminant (`F_{l+1}`), outlier/cliff detection, and automated Leave-One-Out Pareto pruning.
- **Zero-KV `</think>`-Exit & Adaptive Shared-KV TTC:** Couples parallel test-time compute directly to latched CAST routes (`--ttc-cast-routes`).
- **Supply-Chain Security Guard:** Static GGUF trailing-byte verification, forbidden `chat_template`/Jinja2 blocking, and base-model SHA256 pinning.

## Quick Verification
```bash
PYTHONPATH=. python3 -m opencast.cli verify path/to/vector.gguf
```
