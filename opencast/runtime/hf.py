"""Universal HuggingFace / PyTorch Runtime Steering & Tapping (cast-hf).

Supports any decoder-only LLM or VLM (Llama, Qwen, Gemma 2/3/4, Mistral, DeepSeek,
GPT-NeoX, OPT, Phi) with automatic layer topology discovery via `inspect_hf_model`:
  - `tap_hf_paired(model, tokenizer, recipe)` -> `{layer_idx: (pos, neg)}`
  - `load_cast4_gguf(path)` -> verified `(vectors_by_layer, sidecar_meta)`
  - `AdditiveSteeringContext` / `GeodesicSteeringContext` / `steer_hf_model(model, path)`
"""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any
import numpy as np

from opencast.core.geodesic import geodesic_cosine_clamp_torch
from opencast.profiler.adapter import inspect_hf_model
from opencast.recipes import ContrastiveRecipe
from opencast.security.guard import audit_cast_gguf


def _resolve_layer_module(model: Any, layer_prefix: str, idx: int) -> Any:
    cur = model
    for part in f"{layer_prefix}.{idx}".split("."):
        cur = cur[int(part)] if part.isdigit() else getattr(cur, part)
    return cur


class GeodesicSteeringContext:
    """Context manager applying per-layer geodesic cosine clamp hooks to any HF model."""

    def __init__(
        self,
        model: Any,
        layer_prefix: str | None,
        vectors_by_layer: dict[int, np.ndarray],
        target_cos: float = 0.35,
        dtheta_max: float | None = 0.25,
    ):
        self.model = model
        self.layer_prefix = layer_prefix or inspect_hf_model(model).layer_prefix
        self.vectors_by_layer = vectors_by_layer
        self.target_cos = target_cos
        self.dtheta_max = dtheta_max
        self._handles: list[Any] = []

    def __enter__(self) -> "GeodesicSteeringContext":
        import torch

        for idx, vec in self.vectors_by_layer.items():
            layer = _resolve_layer_module(self.model, self.layer_prefix, idx)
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


class AdditiveSteeringContext:
    """Context manager applying calibrated additive control vectors (`h += scale * v_l`) to any HF model."""

    def __init__(
        self,
        model: Any,
        layer_prefix: str | None,
        vectors_by_layer: dict[int, np.ndarray],
        scale: float = 1.0,
    ):
        self.model = model
        self.layer_prefix = layer_prefix or inspect_hf_model(model).layer_prefix
        self.vectors_by_layer = vectors_by_layer
        self.scale = float(scale)
        self._handles: list[Any] = []

    def __enter__(self) -> "AdditiveSteeringContext":
        import torch

        for idx, vec in self.vectors_by_layer.items():
            layer = _resolve_layer_module(self.model, self.layer_prefix, idx)
            scaled_np = (self.scale * np.asarray(vec, dtype=np.float32)).copy()
            v_cache: dict[tuple, Any] = {}

            def _make_hook(v_np: np.ndarray, cache: dict):
                def _hook(_mod, _inp, out):
                    if isinstance(out, tuple):
                        h = out[0]
                        key = (h.device, h.dtype)
                        if key not in cache:
                            cache[key] = torch.from_numpy(v_np).to(device=h.device, dtype=h.dtype)
                        return (h + cache[key],) + out[1:]
                    key = (out.device, out.dtype)
                    if key not in cache:
                        cache[key] = torch.from_numpy(v_np).to(device=out.device, dtype=out.dtype)
                    return out + cache[key]
                return _hook

            self._handles.append(layer.register_forward_hook(_make_hook(scaled_np, v_cache)))
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


def load_cast4_gguf(gguf_path: str | Path, verify_security: bool = True) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    """Load a .cast4 GGUF control vector (+ optional sidecar JSON) for PyTorch/HF or numpy use."""
    p = Path(gguf_path)
    if verify_security:
        audit = audit_cast_gguf(p)
        if not audit.ok:
            raise ValueError(f"Security audit failed for {p}: {audit.errors}")

    buf = p.read_bytes()
    off = 0
    magic, version, n_tensors, n_kv = struct.unpack_from("<4sIQQ", buf, off)
    if magic != b"GGUF":
        raise ValueError(f"Not a GGUF file: {p}")
    off += 24

    def _read_str(b: bytes, o: int) -> tuple[str, int]:
        ln = struct.unpack_from("<Q", b, o)[0]
        o += 8
        return b[o:o + ln].decode("utf-8"), o + ln

    scalar_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    for _ in range(n_kv):
        _k, off = _read_str(buf, off)
        vtype = struct.unpack_from("<I", buf, off)[0]
        off += 4
        if vtype == 8:
            _, off = _read_str(buf, off)
        elif vtype == 9:
            etype, elen = struct.unpack_from("<IQ", buf, off)
            off += 12
            if etype == 8:
                for _ in range(elen):
                    _, off = _read_str(buf, off)
            else:
                off += scalar_sizes[etype] * elen
        else:
            off += scalar_sizes[vtype]

    tensor_meta = []
    for _ in range(n_tensors):
        name, off = _read_str(buf, off)
        ndims = struct.unpack_from("<I", buf, off)[0]
        off += 4
        dims = [struct.unpack_from("<Q", buf, off + 8 * i)[0] for i in range(ndims)]
        off += 8 * ndims
        ttype, toff = struct.unpack_from("<IQ", buf, off)
        off += 12
        tensor_meta.append((name, dims, ttype, toff))

    align = 32
    data_start = (off + align - 1) // align * align

    vectors: dict[int, np.ndarray] = {}
    for name, dims, ttype, toff in tensor_meta:
        if ttype != 0:
            raise ValueError(f"Unsupported tensor type {ttype} for {name}; expected F32 (0)")
        numel = 1
        for d in dims:
            numel *= d
        start = data_start + toff
        arr = np.frombuffer(buf, dtype="<f4", count=numel, offset=start).copy()
        if name.startswith("direction."):
            lid = int(name.split(".", 1)[1])
            vectors[lid] = arr

    sidecar: dict[str, Any] = {}
    sidecar_p = p.with_suffix(".json")
    if sidecar_p.exists():
        sidecar = json.loads(sidecar_p.read_text(encoding="utf-8"))
    return vectors, sidecar


def steer_hf_model(
    model: Any,
    gguf_path: str | Path,
    scale_override: float | None = None,
    mode_override: str | None = None,
    layer_prefix: str | None = None,
) -> AdditiveSteeringContext | GeodesicSteeringContext:
    """One-line runtime steering for any HuggingFace model from a verified .cast4 GGUF bundle."""
    vectors, sidecar = load_cast4_gguf(gguf_path, verify_security=True)
    mode = mode_override or str(sidecar.get("mode", "add"))
    scale = float(scale_override) if scale_override is not None else float(sidecar.get("scale", 1.0))
    if mode in ("geodesic_cosine_clamp", "geodesic"):
        return GeodesicSteeringContext(model, layer_prefix, vectors, target_cos=scale)
    return AdditiveSteeringContext(model, layer_prefix, vectors, scale=scale)


def tap_hf_paired(
    model: Any,
    tokenizer: Any,
    recipe: ContrastiveRecipe,
    layer_prefix: str | None = None,
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], Any]:
    """Tap last-token residual states across all decoder layers for a topic-matched recipe.

    Automatically detects model topology (`num_layers`, `layer_prefix`, `arch_family`, `norm_style`)
    so the exact same call works on Llama, Qwen, Gemma 2/3/4, Mistral, DeepSeek, Phi, and VLMs.
    """
    import torch

    topo = inspect_hf_model(model)
    prefix = layer_prefix or topo.layer_prefix
    n_layers = topo.num_layers
    if n_layers <= 0:
        raise ValueError("Could not detect num_layers from model.config")

    def _format_prompt(sys_p: str, user_p: str) -> str:
        msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}]
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            try:
                return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            except Exception:
                pass
        return f"System: {sys_p}\nUser: {user_p}\nAssistant:"

    device = next(model.parameters()).device
    pos_buf: dict[int, list[np.ndarray]] = {i: [] for i in range(n_layers)}
    neg_buf: dict[int, list[np.ndarray]] = {i: [] for i in range(n_layers)}

    def _run_pass(sys_p: str, target_buf: dict[int, list[np.ndarray]]) -> None:
        handles = []
        for idx in range(n_layers):
            layer = _resolve_layer_module(model, prefix, idx)

            def _make_tap(l_id: int):
                def _hook(_mod, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    last_tok = h[0, -1, :].detach().float().cpu().numpy()
                    target_buf[l_id].append(last_tok)
                return _hook

            handles.append(layer.register_forward_hook(_make_tap(idx)))
        try:
            with torch.no_grad():
                for user_p in recipe.prompts:
                    text = _format_prompt(sys_p, user_p)
                    enc = tokenizer(text, return_tensors="pt").to(device)
                    model(**enc, use_cache=False)
        finally:
            for h in handles:
                h.remove()

    _run_pass(recipe.sys_pos, pos_buf)
    _run_pass(recipe.sys_neg, neg_buf)

    acts = {
        i: (np.stack(pos_buf[i], axis=0), np.stack(neg_buf[i], axis=0))
        for i in range(n_layers)
    }
    return acts, topo
