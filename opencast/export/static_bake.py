"""Offline Static Weight Compiler (gamma-MPOA -> Merged Weights or Low-Rank LoRA).

Compiles global, context-independent traits (anti-slop, anti-sycophancy, uncensor)
directly into model output projections (attn o_proj & mlp down_proj) with 0% runtime
inference overhead, automatically applying Post-Norm gamma correction for Gemma-4/3/2
and OLMo-2/3.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np

from opencast.core.ablation import gamma_mpoa_weight_update, export_lowrank_delta
from opencast.profiler.adapter import ModelTopology, extract_effective_gamma


@dataclass
class StaticBakeSummary:
    modified_modules: list[str]
    norm_style: str
    lora_rank: int
    total_params_touched: int


def _get_module(model, dotted_name: str):
    cur = model
    for part in dotted_name.split("."):
        cur = getattr(cur, part)
    return cur


def bake_gamma_mpoa_inplace(
    model,
    topo: ModelTopology,
    directions_by_layer: dict[int, np.ndarray],
    lam_attn: float = 1.0,
    lam_mlp: float = 0.5,
    delta_ratio: float = 0.1,
    preserve_row_norms: bool = True,
    collect_lora_rank: int = 0,
) -> tuple[StaticBakeSummary, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Apply gamma-MPOA across specified layers of a PyTorch/HF model.

    If `collect_lora_rank > 0`, leaves base weights untouched and returns compressed
    (B, A) LoRA factors per target module instead of mutating weights in place.
    """
    import torch

    modified: list[str] = []
    lora_factors: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    total_params = 0

    for spec in topo.layers:
        if spec.layer_idx not in directions_by_layer:
            continue
        r_hat = directions_by_layer[spec.layer_idx]

        targets = [
            (spec.attn_out_proj, spec.post_attn_norm, lam_attn),
            (spec.mlp_down_proj, spec.post_mlp_norm, lam_mlp),
        ]
        for proj_name, norm_name, lam in targets:
            if not proj_name or lam <= 0.0:
                continue
            mod = _get_module(model, proj_name)
            W_t = mod.weight.detach()
            W_np = W_t.float().cpu().numpy()

            gamma = None
            if topo.norm_style != "pre_norm" and norm_name:
                nmod = _get_module(model, norm_name)
                gamma = extract_effective_gamma(nmod.weight, topo.norm_style)

            W_new = gamma_mpoa_weight_update(
                W_np, r_hat, gamma=gamma, lam=lam,
                delta_ratio=delta_ratio, preserve_row_norms=preserve_row_norms,
            )
            modified.append(proj_name)
            total_params += W_np.size

            if collect_lora_rank > 0:
                lora_factors[proj_name] = export_lowrank_delta(W_np, W_new, max_rank=collect_lora_rank)
            else:
                with torch.no_grad():
                    mod.weight.copy_(torch.from_numpy(W_new).to(device=W_t.device, dtype=W_t.dtype))

    return StaticBakeSummary(
        modified_modules=modified,
        norm_style=topo.norm_style,
        lora_rank=collect_lora_rank,
        total_params_touched=total_params,
    ), lora_factors


def save_lora_adapter_npz(
    out_dir: str | Path,
    lora_factors: dict[str, tuple[np.ndarray, np.ndarray]],
    base_model: str,
    lora_rank: int,
) -> Path:
    """Save compact LoRA (B, A) factors + PEFT-style metadata manifest."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    flat: dict[str, np.ndarray] = {}
    for name, (B, A) in lora_factors.items():
        flat[f"{name}.lora_B.weight"] = B
        flat[f"{name}.lora_A.weight"] = A
    np.savez_compressed(d / "adapter_weights.npz", **flat)
    (d / "adapter_config.json").write_text(
        json.dumps({
            "peft_type": "LORA",
            "base_model_name_or_path": base_model,
            "r": lora_rank,
            "lora_alpha": lora_rank,
            "target_modules": sorted(lora_factors.keys()),
            "opencast_format": "gamma_mpoa_svd_v1",
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    return d
