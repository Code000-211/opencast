"""HuggingFace / PyTorch Runtime Steering Context Manager (cast-hf).

Applies exact Geodesic Cosine Clamp dynamically on decoder layer outputs with zero
permanent weight mutation and clean hook teardown.
"""
from __future__ import annotations

from typing import Any
import numpy as np

from opencast.core.geodesic import geodesic_cosine_clamp_torch


class GeodesicSteeringContext:
    """Context manager applying per-layer geodesic cosine clamp hooks to a HF model."""

    def __init__(
        self,
        model: Any,
        layer_prefix: str,
        vectors_by_layer: dict[int, np.ndarray],
        target_cos: float = 0.35,
        dtheta_max: float | None = 0.25,
    ):
        self.model = model
        self.layer_prefix = layer_prefix
        self.vectors_by_layer = vectors_by_layer
        self.target_cos = target_cos
        self.dtheta_max = dtheta_max
        self._handles: list[Any] = []

    def _resolve_layer(self, idx: int):
        cur = self.model
        for part in f"{self.layer_prefix}.{idx}".split("."):
            cur = cur[int(part)] if part.isdigit() else getattr(cur, part)
        return cur

    def __enter__(self) -> "GeodesicSteeringContext":
        import torch

        for idx, vec in self.vectors_by_layer.items():
            layer = self._resolve_layer(idx)
            v_cache: dict[tuple, Any] = {}

            def _make_hook(v_np: np.ndarray, cache: dict):
                def _hook(_mod, _inp, out):
                    if isinstance(out, tuple):
                        h = out[0]
                        key = (h.device, h.dtype)
                        if key not in cache:
                            cache[key] = torch.from_numpy(v_np).to(device=h.device, dtype=h.dtype)
                        h_new = geodesic_cosine_clamp_torch(
                            h, cache[key], target_cos=self.target_cos, dtheta_max=self.dtheta_max
                        )
                        return (h_new,) + out[1:]
                    key = (out.device, out.dtype)
                    if key not in cache:
                        cache[key] = torch.from_numpy(v_np).to(device=out.device, dtype=out.dtype)
                    return geodesic_cosine_clamp_torch(
                        out, cache[key], target_cos=self.target_cos, dtheta_max=self.dtheta_max
                    )
                return _hook

            self._handles.append(layer.register_forward_hook(_make_hook(vec, v_cache)))
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
