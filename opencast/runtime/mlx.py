"""Zero-Fork Apple Silicon MLX Runtime Steering for OpenCAST (Zero PyTorch Dependency).

Wraps decoder layers inside `model.model.layers[i]` (since `mlx.nn.Module` has no
`register_forward_hook`) and injects verified `.cast4` GGUF deltas onto residual
outputs while leaving 4-bit / 8-bit quantized MLX weights completely untouched.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np

from opencast.io.cast4 import load_cast4_bundle


class MLXSteeringLayer:
    """Transparent wrapper around an MLX decoder layer applying a calibrated residual delta."""

    def __init__(self, inner_layer: Any, delta_np: np.ndarray, steer_prefill_last_only: bool = True):
        self._inner = inner_layer
        self._delta_np = np.asarray(delta_np, dtype=np.float32)
        self._steer_prefill_last_only = steer_prefill_last_only
        self._mx_delta_cache: dict[Any, Any] = {}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __call__(self, x: Any, *args: Any, **kwargs: Any) -> Any:
        import mlx.core as mx

        out = self._inner(x, *args, **kwargs)
        is_tuple = isinstance(out, tuple)
        h = out[0] if is_tuple else out

        dtype = h.dtype
        if dtype not in self._mx_delta_cache:
            self._mx_delta_cache[dtype] = mx.array(self._delta_np).astype(dtype)
        delta = self._mx_delta_cache[dtype]

        if self._steer_prefill_last_only and h.ndim == 3 and h.shape[1] > 1:
            # Steer only final prompt token on prefill to preserve prompt KV cache
            mask = mx.zeros((1, h.shape[1], 1), dtype=dtype)
            mask = mask.at[:, -1:, :].add(1.0)
            h_new = h + mask * delta
        else:
            h_new = h + delta
        return (h_new,) + out[1:] if is_tuple else h_new


class MLXSteeringContext:
    """Context manager applying a verified `.cast4` GGUF control vector to an MLX-LM model."""

    def __init__(
        self,
        model: Any,
        gguf_path: str | Path,
        scale_override: float | None = None,
        steer_prefill_last_only: bool = True,
    ):
        self.model = model
        self.bundle = load_cast4_bundle(gguf_path, verify_security=True)
        self.scale = float(scale_override) if scale_override is not None else self.bundle.scale
        self.steer_prefill_last_only = steer_prefill_last_only
        self._originals: dict[int, Any] = {}

    def _get_layers_list(self) -> list[Any]:
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return self.model.model.layers
        if hasattr(self.model, "layers"):
            return self.model.layers
        raise AttributeError("Could not locate decoder layers list on MLX model")

    def __enter__(self) -> "MLXSteeringContext":
        layers = self._get_layers_list()
        for lid, vec in self.bundle.vectors.items():
            if 0 <= lid < len(layers):
                self._originals[lid] = layers[lid]
                layers[lid] = MLXSteeringLayer(
                    layers[lid],
                    self.scale * vec,
                    steer_prefill_last_only=self.steer_prefill_last_only,
                )
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        layers = self._get_layers_list()
        for lid, orig in self._originals.items():
            layers[lid] = orig
        self._originals.clear()
