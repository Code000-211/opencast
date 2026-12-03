"""OpenCAST v0.6 Binary `.ocv6` Bundle Exporter (exact parity with `opencast_cast_plugin_hook.h`).

Writes a compact, zero-parse binary `.ocv6` file loaded directly by ABI-46 Radiance plugins
when `OPENCAST_CAST_BUNDLE=/path/to/model.ocv6` is set, plus updates/writes the paired
CAST v3+ JSON sidecar.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
from typing import Any

import numpy as np


OCV6_HEADER_FMT = "<4sIiiiiiiiiiiifffffffii"  # 4s + uint32 + 11 int32 + 7 float32 + 2 int32 = 88 bytes (version 2)


@dataclass
class Ocv6ExportConfig:
    n_layers: int
    hidden_dim: int
    router_layer: int
    lo_layer: int
    hi_layer: int
    think_ramp_start: int = 256
    think_ramp_end: int = 1536
    think_phase_cap: int = 1800
    alpha_think: float = 0.045
    alpha_answer: float = 0.018
    cnp_clamp: float = 0.16
    pid_gain: float = 0.35
    pid_decay: float = 0.92
    ood_max_orth_res: float = 0.45
    min_route_margin: float = 0.0
    think_end_id: int = -1   # token id of </think>; -1 -> step-cap fallback


def export_ocv6_bundle(
    out_path: str | Path,
    *,
    cfg: Ocv6ExportConfig,
    router_mu: np.ndarray,
    router_W: np.ndarray,
    router_b: np.ndarray,
    route_map: list[list[int]],
    ood_basis: np.ndarray,
    expert_dirs: dict[int, np.ndarray],
) -> Path:
    """Write a binary `.ocv6` bundle matching `opencast_v06::Ocv6Header` byte-for-byte.

    Parameters
    ----------
    router_mu : (E,) float32
    router_W : (R, E) float32
    router_b : (R,) float32
    route_map : list of R `[prefill, think, answer]` ints (`-1` = off)
    ood_basis : (K, E) float32 orthonormal rows
    expert_dirs : dict mapping `layer_idx -> (n_experts, E)` float32 unit directions
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    E = int(cfg.hidden_dim)
    R = int(router_W.shape[0])
    K = int(ood_basis.shape[0]) if ood_basis.size > 0 else 0
    band = list(range(int(cfg.lo_layer), int(cfg.hi_layer) + 1))
    first_mat = np.asarray(expert_dirs[band[0]], dtype=np.float32)
    X = int(first_mat.shape[0])

    mu_f = np.asarray(router_mu, dtype=np.float32).reshape(E)
    W_f = np.asarray(router_W, dtype=np.float32).reshape(R, E)
    b_f = np.asarray(router_b, dtype=np.float32).reshape(R)
    rmap_i = np.asarray(route_map, dtype=np.int32).reshape(R, 3)
    ood_f = np.asarray(ood_basis, dtype=np.float32).reshape(K, E) if K > 0 else np.zeros((0, E), dtype=np.float32)

    dir_stack = np.zeros((len(band), X, E), dtype=np.float32)
    for bi, lid in enumerate(band):
        mat = np.asarray(expert_dirs[lid], dtype=np.float32).reshape(X, E)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        dir_stack[bi] = mat / np.maximum(norms, 1e-8)

    header_bytes = struct.pack(
        OCV6_HEADER_FMT,
        b"OCV6",
        2,
        int(cfg.n_layers),
        E,
        R,
        X,
        int(cfg.router_layer),
        int(cfg.lo_layer),
        int(cfg.hi_layer),
        K,
        int(cfg.think_ramp_start),
        int(cfg.think_ramp_end),
        int(cfg.think_phase_cap),
        float(cfg.alpha_think),
        float(cfg.alpha_answer),
        float(cfg.cnp_clamp),
        float(cfg.pid_gain),
        float(cfg.pid_decay),
        float(cfg.ood_max_orth_res),
        float(cfg.min_route_margin),
        int(cfg.think_end_id),
        0,
    )

    with open(out, "wb") as fh:
        fh.write(header_bytes)
        fh.write(mu_f.tobytes())
        fh.write(W_f.tobytes())
        fh.write(b_f.tobytes())
        fh.write(rmap_i.tobytes())
        if K > 0:
            fh.write(ood_f.tobytes())
        fh.write(dir_stack.tobytes())

    return out
