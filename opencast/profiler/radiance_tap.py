"""Radiance Residual-Stream Tap Loader & Auto-Profiler Bridge for OpenCAST.

Reads BF16 layer dumps written by `OPENCAST_TAP_DIR` in Radiance (works on any
quantized .rad model such as Gemma 4 31B EXL3 or HY4-Flash without PyTorch weights),
runs Trace-Fisher auto-profiling, extracts winsorized Centered Ablation directions,
and exports a verified .cast4 GGUF bundle.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from opencast.core.ablation import centered_ablation_direction
from opencast.extract.hygiene import winsorize_activations
from opencast.profiler.fisher import LayerProfileResult, profile_layers
from opencast.export.cast4_gguf import write_cast4_gguf
from opencast.export.reproduce import write_reproduce_manifest


def load_bf16_rows(path: str | Path, n_samples: int) -> np.ndarray:
    """Load `n_samples` BF16 rows from a raw .bf16 tap file into float32 [n_samples, hidden_dim]."""
    raw = np.fromfile(path, dtype=np.uint16)
    if raw.size == 0 or raw.size % n_samples != 0:
        raise ValueError(f"{path}: {raw.size} u16 elements not divisible by n_samples={n_samples}")
    d = raw.size // n_samples
    u32 = raw.astype(np.uint32) << 16
    f32 = u32.view(np.float32).reshape(n_samples, d)
    return f32


def profile_and_build_from_tap(
    tap_dir: str | Path,
    n_pos: int,
    n_neg: int,
    out_dir: str | Path,
    arch: str = "gemma4",
    base_model: str = "keptn/gemma4-31b-exl3",
    base_sha256: str = "",
    window_width: int = 6,
    winsorize_q: float = 0.995,
    scale: float = 1.0,
) -> tuple[LayerProfileResult, Path, str]:
    """Run full OpenCAST auto-profiling & .cast4 build from Radiance BF16 tap files."""
    td = Path(tap_dir)
    files = sorted(td.glob("layer_*.bf16"))
    if not files:
        raise FileNotFoundError(f"No layer_*.bf16 files found in {td}")

    n_total = n_pos + n_neg
    pos_by_l: dict[int, np.ndarray] = {}
    neg_by_l: dict[int, np.ndarray] = {}
    hidden_dim = 0

    for fp in files:
        lid = int(fp.stem.split("_")[1])
        mat = load_bf16_rows(fp, n_total)
        hidden_dim = mat.shape[1]
        pos_by_l[lid] = mat[:n_pos]
        neg_by_l[lid] = mat[n_pos : n_pos + n_neg]

    prof = profile_layers(pos_by_l, neg_by_l, window_width=window_width)
    lo, hi = prof.recommended_inject_range

    # Extract winsorized Centered Ablation unit directions for each layer in inject_range
    tensors: dict[str, np.ndarray] = {}
    for l in range(lo, hi + 1):
        p_w = winsorize_activations(pos_by_l[l], q=winsorize_q)
        n_w = winsorize_activations(neg_by_l[l], q=winsorize_q)
        u_ca, _ = centered_ablation_direction(p_w, n_w)
        # Radiance standard control vector tensor naming: direction.{l} (1-based or 0-based)
        tensors[f"direction.{l}"] = u_ca.astype(np.float32)

    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    sidecar = {
        "mode": "add",
        "scale": scale,
        "layer_range": [lo, hi],
        "opencast_profile": {
            "arch": arch,
            "num_layers": prof.num_layers,
            "hidden_dim": hidden_dim,
            "recommended_router_layer": prof.recommended_router_layer,
            "recommended_inject_range": [lo, hi],
            "outlier_layers": prof.outlier_layers,
            "cliff_layer": prof.cliff_layer,
            "fisher_top5": sorted(
                [(i, round(v, 5)) for i, v in enumerate(prof.fisher_scores)],
                key=lambda x: x[1],
                reverse=True,
            )[:5],
        },
    }
    sha, gguf_path = write_cast4_gguf(
        od / f"{arch}-control-vector.gguf",
        tensors,
        arch=arch,
        base_model_sha256=base_sha256,
        sidecar_meta=sidecar,
    )
    write_reproduce_manifest(
        od / "cast-reproduce.json",
        base_model=base_model,
        base_model_sha256=base_sha256,
        arch_family=arch,
        norm_style="post_norm_w" if "gemma4" in arch else "pre_norm",
        router_layer=prof.recommended_router_layer,
        inject_range=(lo, hi),
        seeds=[42],
        kept_components=["centered_ablation_dir"],
        pruned_components=[],
        artifacts={"cast4_gguf_sha256": sha},
    )
    return prof, gguf_path, sha
