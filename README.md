# OpenCAST (CAST v4)

Universal Dual-Path LLM Activation Steering & Weight Compilation Framework.

- **Offline Static Path (0% runtime overhead):** Centered Ablation (`u_CA`) + Ridge-regularized Post-Norm $\gamma$-MPOA (for Gemma-2/3/4, OLMo-2/3, Llama, Qwen, DeepSeek) exported as merged weights or compact LoRA adapters.
- **Dynamic Runtime Path:** Exact Geodesic Cosine Clamp (`0.00%` undershoot, scale-invariant), Trace-Fisher Auto-Profiler (`F_{l+1}`), Zero-KV `</think>`-Exit, and adaptive CAST-route Shared-KV TTC.
- **Supply-Chain Security Guard:** Static GGUF trailing-byte verification, forbidden `chat_template`/Jinja2 blocking, and base-model SHA256 pinning.

## Quick Verification
```bash
PYTHONPATH=. python3 -m opencast.cli verify path/to/vector.gguf
```
