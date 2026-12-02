"""Universal ModelAdapter for architecture-agnostic topology detection & hook mapping.

Supports:
  - Pre-Norm Dense & MoE (Llama, Mistral, Qwen2.5/3, DeepSeek)
  - Post-Norm & Dual-Norm (Gemma-2/3/4, OLMo-2/3) including 1+w vs w RMSNorm gain conventions
  - Linear-Attention Hybrids (Qwen3.5/3.8 Gated DeltaNet)
  - Hyper-Connections (HY4-Flash hc=4, mHC)
  - Multimodal VLMs (automatically protects vision encoder & embedding/output layers)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class LayerHookSpec:
    layer_idx: int
    layer_type: str = "full_attn"  # "full_attn" | "sliding_attn" | "linear_attn" | "mamba"
    attn_out_proj: str | None = None
    mlp_down_proj: str | None = None
    post_attn_norm: str | None = None
    post_mlp_norm: str | None = None
    is_linear_attn: bool = False
    is_moe: bool = False
    moe_router: str | None = None


@dataclass
class ModelTopology:
    arch_family: str
    norm_style: str  # "pre_norm" | "post_norm_1pw" | "post_norm_w"
    num_layers: int
    hidden_size: int
    layer_prefix: str = "model.layers"
    hc_streams: int = 1
    is_moe: bool = False
    is_hybrid_linear_attn: bool = False
    is_multimodal: bool = False
    layers: list[LayerHookSpec] = field(default_factory=list)
    protected_modules: list[str] = field(default_factory=list)


def detect_norm_style(model_type: str, module_names: set[str]) -> str:
    """Detect whether output projections pass through a Post-Norm RMSNorm and its gain formula."""
    mt = (model_type or "").lower()
    has_post_ff = any("post_feedforward_layernorm" in n for n in module_names)
    has_post_attn = any("post_attention_layernorm" in n for n in module_names)

    # Gemma-4 and OLMo-2/3 use direct `w` gain in Post-Norm; Gemma-2/3 use `1 + w`.
    if "gemma4" in mt or "olmo2" in mt or "olmo3" in mt:
        return "post_norm_w"
    if "gemma2" in mt or "gemma3" in mt:
        return "post_norm_1pw"
    if has_post_ff and has_post_attn:
        return "post_norm_w"
    return "pre_norm"


def inspect_hf_model(model: Any) -> ModelTopology:
    """Introspect a loaded HuggingFace/PyTorch model without hardcoded model lists."""
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg)
    model_type = str(getattr(text_cfg, "model_type", getattr(cfg, "model_type", "unknown")))
    num_layers = int(getattr(text_cfg, "num_hidden_layers", 0))
    hidden_size = int(getattr(text_cfg, "hidden_size", 0))
    hc_streams = int(getattr(text_cfg, "hc_count", getattr(text_cfg, "hyper_connections", 1)) or 1)

    module_names = {name for name, _ in model.named_modules()}
    norm_style = detect_norm_style(model_type, module_names)

    # Locate decoder layer prefix (supports VLMs like Gemma-4, GPT-NeoX, OPT, MPT, Llama/Qwen/Mistral)
    layer_prefix = None
    for cand in (
        "model.layers",
        "language_model.model.layers",
        "model.language_model.layers",
        "transformer.h",
        "transformer.blocks",
        "gpt_neox.layers",
        "model.decoder.layers",
        "layers",
    ):
        if any(n.startswith(f"{cand}.0") for n in module_names):
            layer_prefix = cand
            break

    is_multimodal = any(
        k in n for n in module_names for k in ("vision_tower", "vision_model", "visual", "mm_projector")
    )

    layers: list[LayerHookSpec] = []
    any_moe = False
    any_linear = False
    if layer_prefix and num_layers > 0:
        for i in range(num_layers):
            p = f"{layer_prefix}.{i}"
            spec = LayerHookSpec(layer_idx=i)
            if f"{p}.self_attn.o_proj" in module_names:
                spec.attn_out_proj = f"{p}.self_attn.o_proj"
                layer_types_cfg = getattr(text_cfg, "layer_types", None)
                if isinstance(layer_types_cfg, (list, tuple)) and i < len(layer_types_cfg):
                    lt = str(layer_types_cfg[i]).lower()
                    if "sliding" in lt:
                        spec.layer_type = "sliding_attn"
            elif f"{p}.linear_attn.out_proj" in module_names:
                spec.attn_out_proj = f"{p}.linear_attn.out_proj"
                spec.layer_type = "linear_attn"
                spec.is_linear_attn = True
                any_linear = True
            elif f"{p}.mixer.out_proj" in module_names or f"{p}.mamba.out_proj" in module_names:
                spec.attn_out_proj = f"{p}.mixer.out_proj" if f"{p}.mixer.out_proj" in module_names else f"{p}.mamba.out_proj"
                spec.layer_type = "mamba"
                spec.is_linear_attn = True
                any_linear = True
            if f"{p}.mlp.down_proj" in module_names:
                spec.mlp_down_proj = f"{p}.mlp.down_proj"
            elif f"{p}.mlp.shared_experts.down_proj" in module_names:
                spec.mlp_down_proj = f"{p}.mlp.shared_experts.down_proj"
            if f"{p}.post_attention_layernorm" in module_names:
                spec.post_attn_norm = f"{p}.post_attention_layernorm"
            if f"{p}.post_feedforward_layernorm" in module_names:
                spec.post_mlp_norm = f"{p}.post_feedforward_layernorm"
            for r_cand in (f"{p}.mlp.gate", f"{p}.block_sparse_moe.gate", f"{p}.moe.gate", f"{p}.mlp.router"):
                if r_cand in module_names:
                    spec.is_moe = True
                    spec.moe_router = r_cand
                    any_moe = True
                    break
            layers.append(spec)

    protected = [
        n for n in module_names
        if any(k in n for k in ("embed_tokens", "lm_head", "vision_tower", "vision_model", "mm_projector"))
    ]

    return ModelTopology(
        arch_family=model_type,
        norm_style=norm_style,
        num_layers=num_layers,
        hidden_size=hidden_size,
        layer_prefix=layer_prefix or "model.layers",
        hc_streams=hc_streams,
        is_moe=any_moe,
        is_hybrid_linear_attn=any_linear,
        is_multimodal=is_multimodal,
        layers=layers,
        protected_modules=sorted(protected)[:32],
    )


def extract_effective_gamma(norm_weight: Any, norm_style: str):
    """Return effective RMSNorm gain vector gamma according to model convention."""
    import numpy as np

    w = norm_weight.detach().float().cpu().numpy() if hasattr(norm_weight, "detach") else np.asarray(norm_weight, dtype=np.float64)
    if norm_style == "post_norm_1pw":
        return 1.0 + w
    return w


def get_input_device(model: Any) -> Any:
    """Return the safe input tensor device even under multi-GPU / VLM `device_map='auto'`."""
    if hasattr(model, "get_input_embeddings"):
        emb = model.get_input_embeddings()
        if emb is not None and hasattr(emb, "weight") and emb.weight is not None:
            return emb.weight.device
    return next(model.parameters()).device


def load_hf_model_and_tokenizer(
    model_id: str,
    dtype: str = "bfloat16",
    trust_remote_code: bool = False,
    device_map: str = "auto",
) -> tuple[Any, Any]:
    """VLM-safe HuggingFace loader supporting both CausalLM and ImageTextToText (Gemma 3/4, Qwen2.5-VL, Llama 4)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = getattr(torch, dtype)
    try:
        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    except Exception:
        from transformers import AutoProcessor
        proc = AutoProcessor.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        tok = getattr(proc, "tokenizer", proc)

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch_dtype,
            device_map=device_map,
            trust_remote_code=trust_remote_code,
        )
    except Exception:
        try:
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(
                model_id,
                torch_dtype=torch_dtype,
                device_map=device_map,
                trust_remote_code=trust_remote_code,
            )
        except Exception:
            from transformers import AutoModel
            model = AutoModel.from_pretrained(
                model_id,
                torch_dtype=torch_dtype,
                device_map=device_map,
                trust_remote_code=trust_remote_code,
            )
    model.eval()
    return model, tok
