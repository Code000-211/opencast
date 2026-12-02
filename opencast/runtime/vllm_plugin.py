"""Zero-Fork vLLM Out-of-Tree Plugin (`vllm.general_plugins` + `CASTWorkerExtension`).

Usage with upstream vLLM (zero engine fork required):
    OPENCAST_VECTOR=/path/to/vector.gguf \\
    vllm serve meta-llama/Llama-3.1-8B-Instruct \\
        --worker-extension-cls opencast.runtime.vllm_plugin:CASTWorkerExtension

CUDA-Graph Safe:
  - Registers steering deltas as persistent device buffers (`register_buffer`) rather
    than allocating host->device tensors inside forward hooks.
  - Handles vLLM's flattened 2D `[total_tokens, hidden_dim]` continuous-batching and
    chunked-prefill residual tensors seamlessly across TP/PP ranks.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any
import numpy as np

from opencast.io.cast4 import load_cast4_bundle


class CASTWorkerExtension:
    """vLLM worker extension attaching CUDA-graph-safe OpenCAST residual hooks."""

    def load_opencast_vector(
        self,
        gguf_path: str | Path,
        scale_override: float | None = None,
    ) -> dict[str, Any]:
        import torch

        bundle = load_cast4_bundle(gguf_path, verify_security=True)
        scale = float(scale_override) if scale_override is not None else bundle.scale

        model = getattr(self, "model_runner", None)
        if model is not None:
            model = getattr(model, "model", model)
        if model is None:
            raise RuntimeError("CASTWorkerExtension could not locate vLLM worker model")

        # Resolve decoder layer list (supports model.model.layers / model.language_model.model.layers)
        layers = None
        for attr_path in ("model.layers", "language_model.model.layers", "transformer.h", "layers"):
            cur = model
            ok = True
            for part in attr_path.split("."):
                if hasattr(cur, part):
                    cur = getattr(cur, part)
                else:
                    ok = False
                    break
            if ok:
                layers = cur
                break
        if layers is None:
            raise AttributeError("Could not locate decoder layers on vLLM model")

        self.unload_opencast_vector()
        self._opencast_handles: list[Any] = []
        attached: list[int] = []

        for lid, vec in bundle.vectors.items():
            if not (0 <= lid < len(layers)):
                continue
            layer = layers[lid]
            p0 = next(layer.parameters(), None)
            dev = p0.device if p0 is not None else torch.device("cpu")
            dt = p0.dtype if p0 is not None else torch.float16
            buf = torch.from_numpy((scale * vec).astype(np.float32)).to(device=dev, dtype=dt)
            layer.register_buffer("_opencast_delta", buf, persistent=False)

            def _make_hook(mod_ref):
                def _hook(_mod, _inp, out):
                    delta = mod_ref._opencast_delta
                    if isinstance(out, tuple):
                        # vLLM layers often return (hidden_states, residual)
                        return (out[0] + delta,) + out[1:]
                    return out + delta
                return _hook

            self._opencast_handles.append(layer.register_forward_hook(_make_hook(layer)))
            attached.append(lid)

        return {"attached_layers": attached, "scale": scale, "arch": bundle.arch}

    def unload_opencast_vector(self) -> None:
        for h in getattr(self, "_opencast_handles", []):
            h.remove()
        self._opencast_handles = []


def register_vllm_plugin() -> None:
    """Entry point for `vllm.general_plugins`; logs active OpenCAST env vector if set."""
    vec = os.environ.get("OPENCAST_VECTOR", "").strip()
    if vec and Path(vec).exists():
        # Verify statically at startup before vLLM initializes workers
        load_cast4_bundle(vec, verify_security=True)
