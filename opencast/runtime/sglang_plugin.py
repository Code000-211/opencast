"""Zero-Fork SGLang Out-of-Tree Plugin for OpenCAST.

Attaches verified `.cast4` control vectors to SGLang decoder layers using persistent
device buffers and PyTorch forward hooks (compatible with SGLang's HookRegistry and
2D flattened continuous-batching hidden states).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np

from opencast.io.cast4 import load_cast4_bundle


class CASTSGLangPlugin:
    """Attaches a verified `.cast4` GGUF bundle to an SGLang model instance."""

    def __init__(self, gguf_path: str | Path, scale_override: float | None = None):
        self.bundle = load_cast4_bundle(gguf_path, verify_security=True)
        self.scale = float(scale_override) if scale_override is not None else self.bundle.scale
        self._handles: list[Any] = []

    def attach(self, model: Any) -> list[int]:
        import torch

        self.detach()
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
            raise AttributeError("Could not locate decoder layers on SGLang model")

        attached: list[int] = []
        for lid, vec in self.bundle.vectors.items():
            if not (0 <= lid < len(layers)):
                continue
            layer = layers[lid]
            p0 = next(layer.parameters(), None)
            dev = p0.device if p0 is not None else torch.device("cpu")
            dt = p0.dtype if p0 is not None else torch.float16
            buf = torch.from_numpy((self.scale * vec).astype(np.float32)).to(device=dev, dtype=dt)
            layer.register_buffer("_opencast_delta", buf, persistent=False)

            def _make_hook(mod_ref):
                def _hook(_mod, _inp, out):
                    delta = mod_ref._opencast_delta
                    if isinstance(out, tuple):
                        return (out[0] + delta,) + out[1:]
                    return out + delta
                return _hook

            self._handles.append(layer.register_forward_hook(_make_hook(layer)))
            attached.append(lid)
        return attached

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
