"""Universal HuggingFace / PyTorch Runtime Steering & Tapping (cast-hf).

Supports any decoder-only LLM or VLM (Llama, Qwen, Gemma 2/3/4, Mistral, DeepSeek,
GPT-NeoX, OPT, Phi) with automatic layer topology discovery via `inspect_hf_model`:
  - Prefill KV-cache hygiene: steers ONLY the final prompt token `h[:, -1:, :]` during
    prefill so prompt-token KV caches remain 100% uncorrupted.
  - Supports Additive, Smoothly-Gated Geodesic, Rank-k Subspace Geodesic, and
    Dynamic Multi-Route CAST Router Packs (with per-sequence batch routing & soft blending).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import numpy as np

from opencast.core.geodesic import geodesic_cosine_clamp_torch
from opencast.io.cast4 import Cast4Bundle, load_cast4_bundle, load_cast4_gguf  # noqa: F401
from opencast.profiler.adapter import get_input_device, inspect_hf_model
from opencast.recipes import ContrastiveRecipe


def _resolve_layer_module(model: Any, layer_prefix: str, idx: int) -> Any:
    cur = model
    for part in f"{layer_prefix}.{idx}".split("."):
        cur = cur[int(part)] if part.isdigit() else getattr(cur, part)
    return cur


def _apply_to_last_if_prefill(h: Any, fn, steer_prefill_last_only: bool = True):
    """Apply steering `fn` to all decode tokens, or ONLY `h[:, -1:, :]` on prefill (KV hygiene)."""
    if steer_prefill_last_only and h.ndim == 3 and h.shape[1] > 1:
        h_out = h.clone()
        h_out[:, -1:, :] = fn(h[:, -1:, :])
        return h_out
    return fn(h)


class GeodesicSteeringContext:
    """Context manager applying per-layer geodesic cosine clamp hooks to any HF model."""

    def __init__(
        self,
        model: Any,
        layer_prefix: str | None,
        vectors_by_layer: dict[int, np.ndarray],
        target_cos: float | dict[int, float] = 0.35,
        dtheta_max: float | None = 0.25,
        smooth_tau: float | None = None,
        steer_prefill_last_only: bool = True,
    ):
        self.model = model
        self.layer_prefix = layer_prefix or inspect_hf_model(model).layer_prefix
        self.vectors_by_layer = vectors_by_layer
        self.target_cos = target_cos
        self.dtheta_max = dtheta_max
        self.smooth_tau = smooth_tau
        self.steer_prefill_last_only = steer_prefill_last_only
        self._handles: list[Any] = []

    def __enter__(self) -> "GeodesicSteeringContext":
        import torch

        for idx, vec in self.vectors_by_layer.items():
            layer = _resolve_layer_module(self.model, self.layer_prefix, idx)
            v_cache: dict[tuple, Any] = {}
            tc_l = self.target_cos[idx] if isinstance(self.target_cos, dict) else float(self.target_cos)

            def _make_hook(v_np: np.ndarray, cache: dict, target_c: float):
                def _apply(x):
                    key = (x.device, x.dtype)
                    if key not in cache:
                        cache[key] = torch.from_numpy(v_np).to(device=x.device, dtype=x.dtype)
                    return geodesic_cosine_clamp_torch(
                        x,
                        cache[key],
                        target_cos=target_c,
                        dtheta_max=self.dtheta_max,
                        smooth_tau=self.smooth_tau,
                    )

                def _hook(_mod, _inp, out):
                    if isinstance(out, tuple):
                        h_new = _apply_to_last_if_prefill(out[0], _apply, self.steer_prefill_last_only)
                        return (h_new,) + out[1:]
                    return _apply_to_last_if_prefill(out, _apply, self.steer_prefill_last_only)
                return _hook

            self._handles.append(layer.register_forward_hook(_make_hook(vec, v_cache, tc_l)))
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
        steer_prefill_last_only: bool = True,
    ):
        self.model = model
        self.layer_prefix = layer_prefix or inspect_hf_model(model).layer_prefix
        self.vectors_by_layer = vectors_by_layer
        self.scale = float(scale)
        self.steer_prefill_last_only = steer_prefill_last_only
        self._handles: list[Any] = []

    def __enter__(self) -> "AdditiveSteeringContext":
        import torch

        for idx, vec in self.vectors_by_layer.items():
            layer = _resolve_layer_module(self.model, self.layer_prefix, idx)
            scaled_np = (self.scale * np.asarray(vec, dtype=np.float32)).copy()
            v_cache: dict[tuple, Any] = {}

            def _make_hook(v_np: np.ndarray, cache: dict):
                def _apply(x):
                    key = (x.device, x.dtype)
                    if key not in cache:
                        cache[key] = torch.from_numpy(v_np).to(device=x.device, dtype=x.dtype)
                    return x + cache[key]

                def _hook(_mod, _inp, out):
                    if isinstance(out, tuple):
                        h_new = _apply_to_last_if_prefill(out[0], _apply, self.steer_prefill_last_only)
                        return (h_new,) + out[1:]
                    return _apply_to_last_if_prefill(out, _apply, self.steer_prefill_last_only)
                return _hook

            self._handles.append(layer.register_forward_hook(_make_hook(scaled_np, v_cache)))
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


def steer_hf_model(
    model: Any,
    gguf_path: str | Path,
    scale_override: float | None = None,
    mode_override: str | None = None,
    layer_prefix: str | None = None,
    steer_prefill_last_only: bool = True,
) -> AdditiveSteeringContext | GeodesicSteeringContext:
    """One-line runtime steering for any HuggingFace model from a verified .cast4 GGUF bundle."""
    bundle = load_cast4_bundle(gguf_path, verify_security=True)
    mode = mode_override or bundle.mode
    scale = float(scale_override) if scale_override is not None else bundle.scale
    if mode in ("geodesic_cosine_clamp", "geodesic", "geodesic_smooth"):
        tc_map = {
            lid: float(arr.ravel()[0]) for lid, arr in bundle.target_cos.items()
        } if bundle.target_cos else float(bundle.sidecar.get("target_cos", 0.35))
        dtheta = float(bundle.sidecar.get("dtheta_max", bundle.sidecar.get("alpha_rel", 0.033)))
        smooth_tau = bundle.sidecar.get("smooth_tau", 0.15 if mode == "geodesic_smooth" else None)
        return GeodesicSteeringContext(
            model,
            layer_prefix,
            bundle.vectors,
            target_cos=tc_map,
            dtheta_max=dtheta,
            smooth_tau=smooth_tau,
            steer_prefill_last_only=steer_prefill_last_only,
        )
    return AdditiveSteeringContext(
        model,
        layer_prefix,
        bundle.vectors,
        scale=scale,
        steer_prefill_last_only=steer_prefill_last_only,
    )


def tap_hf_paired(
    model: Any,
    tokenizer: Any,
    recipe: ContrastiveRecipe,
    layer_prefix: str | None = None,
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], Any]:
    """Tap last-token residual states across all decoder layers for a topic-matched recipe."""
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

    device = get_input_device(model)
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


class CASTMultiRouteContext:
    """Dynamic Multi-Route CAST runtime for any HuggingFace/PyTorch LLM.

    Fixes prefill ordering (never steers layers <= router_layer with stale state during prefill),
    preserves prompt KV cache (`h[:, -1:, :]`), supports per-sequence batch routing (`batch_size >= 1`),
    OOD gating to explicit `bypass`, and soft multi-label route blending.
    """

    def __init__(
        self,
        model: Any,
        pack_dir: str | Path,
        layer_prefix: str | None = None,
        steer_prefill_last_only: bool = True,
    ):
        from opencast.router.pack import route_hidden_state

        self.model = model
        self.pack_dir = Path(pack_dir)
        self.layer_prefix = layer_prefix or inspect_hf_model(model).layer_prefix
        self.steer_prefill_last_only = steer_prefill_last_only
        self._route_fn = route_hidden_state

        meta = json.loads((self.pack_dir / "router.json").read_text(encoding="utf-8"))
        self.meta = meta
        self.router_layers: list[int] = (
            [int(x) for x in meta["router_layers"]]
            if "router_layers" in meta
            else [int(meta["router_layer"])]
        )
        self.router_layer = self.router_layers[-1]
        self.route_names: list[str] = list(meta["route_names"])
        self.min_margin = float(meta.get("min_margin", 0.05))
        self.fallback_route = str(meta.get("fallback_route", "general_qa"))
        self.routing_mode = str(meta.get("routing_mode", "hard"))
        self.ood_config = meta.get("ood_thresholds", None)

        npz = np.load(self.pack_dir / meta["router_weights_file"])
        self.weights = npz["weights"]
        self.bias = npz["bias"]
        self.ood_params = {k: npz[k] for k in npz.files if k not in ("weights", "bias")}

        # Load and statically verify every route's selected .cast4 GGUF
        self.route_vectors: dict[str, dict[int, np.ndarray]] = {}
        self.all_target_layers: set[int] = set()
        for rname, rinfo in meta["routes"].items():
            if rinfo.get("action") == "bypass" or not rinfo.get("gguf"):
                self.route_vectors[rname] = {}
                continue
            bundle = load_cast4_bundle(self.pack_dir / rinfo["gguf"], verify_security=True)
            self.route_vectors[rname] = {
                lid: (bundle.scale * v).astype(np.float32) for lid, v in bundle.vectors.items()
            }
            self.all_target_layers.update(bundle.vectors.keys())

        # Per-batch-item latched route weights: list of {route_name: weight}
        self.active_route_weights: list[dict[str, float]] = [{self.fallback_route: 1.0}]
        self.active_route: str = self.fallback_route
        self.last_margin: float = 0.0
        self.last_ood: bool = False
        self._prefill_taps: dict[int, np.ndarray] = {}
        self._handles: list[Any] = []

    def _compute_blended_for_batch(self, layer_id: int, batch_size: int) -> np.ndarray | None:
        vecs = []
        any_nonzero = False
        dim = None
        for b in range(batch_size):
            rw = self.active_route_weights[b] if b < len(self.active_route_weights) else self.active_route_weights[0]
            acc = None
            for rname, w in rw.items():
                if w <= 0.0:
                    continue
                rv = self.route_vectors.get(rname, {}).get(layer_id)
                if rv is not None:
                    dim = rv.shape[0]
                    acc = (w * rv) if acc is None else (acc + w * rv)
                    any_nonzero = True
            vecs.append(acc)
        if not any_nonzero or dim is None:
            return None
        out = np.zeros((batch_size, 1, dim), dtype=np.float32)
        for b, v in enumerate(vecs):
            if v is not None:
                out[b, 0, :] = v
        return out

    def __enter__(self) -> "CASTMultiRouteContext":
        import torch

        # 1. Register prefill tap hooks on all router_layers
        for rl in self.router_layers[:-1]:
            mod = _resolve_layer_module(self.model, self.layer_prefix, rl)

            def _make_tap(l_id: int):
                def _tap(_mod, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    if h.ndim == 3 and h.shape[1] > 1:
                        self._prefill_taps[l_id] = h[:, -1, :].detach().float().cpu().numpy()
                    return out
                return _tap

            self._handles.append(mod.register_forward_hook(_make_tap(rl)))

        r_mod = _resolve_layer_module(self.model, self.layer_prefix, self.router_layer)

        def _router_hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if h.ndim == 3 and h.shape[1] > 1:
                last_batch = h[:, -1, :].detach().float().cpu().numpy()  # [B, D]
                B = last_batch.shape[0]
                new_weights: list[dict[str, float]] = []
                for b in range(B):
                    if len(self.router_layers) > 1:
                        parts = [self._prefill_taps[rl][b] for rl in self.router_layers[:-1]] + [last_batch[b]]
                        h_feat = np.concatenate(parts, axis=0)
                    else:
                        h_feat = last_batch[b]
                    res = self._route_fn(
                        h_feat,
                        self.weights,
                        self.bias,
                        self.route_names,
                        min_margin=self.min_margin,
                        fallback_route=self.fallback_route,
                        routing_mode=self.routing_mode,
                        ood_params=self.ood_params or None,
                        ood_thresholds=self.ood_config,
                    )
                    chosen, margin, scores = res[0], res[1], res[2]
                    route_w = res[3] if len(res) > 3 else ({} if chosen == "bypass" else {chosen: 1.0})
                    is_ood = bool(res[4]) if len(res) > 4 else False
                    new_weights.append(route_w)
                    if b == 0:
                        self.active_route = chosen
                        self.last_margin = margin
                        self.last_ood = is_ood
                self.active_route_weights = new_weights
                self._prefill_taps.clear()
            return out

        self._handles.append(r_mod.register_forward_hook(_router_hook))

        # 2. Register steering hooks on union of all active route target layers
        for lid in sorted(self.all_target_layers):
            layer_mod = _resolve_layer_module(self.model, self.layer_prefix, lid)

            def _make_steer_hook(layer_id: int):
                def _hook(_mod, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    # Prefill-ordering guard: never steer layers <= router_layer with stale route during prefill
                    if h.ndim == 3 and h.shape[1] > 1 and layer_id <= self.router_layer:
                        return out
                    B = h.shape[0] if h.ndim >= 2 else 1
                    delta_np = self._compute_blended_for_batch(layer_id, B)
                    if delta_np is None:
                        return out

                    def _apply(x):
                        delta = torch.from_numpy(delta_np).to(device=x.device, dtype=x.dtype)
                        if x.ndim == 2:
                            delta = delta[:, 0, :]
                        return x + delta

                    if isinstance(out, tuple):
                        return (_apply_to_last_if_prefill(out[0], _apply, self.steer_prefill_last_only),) + out[1:]
                    return _apply_to_last_if_prefill(out, _apply, self.steer_prefill_last_only)
                return _hook

            self._handles.append(layer_mod.register_forward_hook(_make_steer_hook(lid)))
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


def steer_hf_router_pack(
    model: Any,
    pack_dir: str | Path,
    layer_prefix: str | None = None,
    steer_prefill_last_only: bool = True,
) -> CASTMultiRouteContext:
    """One-line dynamic multi-route steering for any HuggingFace model from a CAST Router Pack."""
    return CASTMultiRouteContext(
        model, pack_dir, layer_prefix=layer_prefix, steer_prefill_last_only=steer_prefill_last_only
    )
