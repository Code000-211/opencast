"""OpenCAST v0.6/v0.7 Binary `.ocv6` Bundle Exporter & Reader (exact parity with `opencast_cast_plugin_hook.h`).

Supports:
  - v2 (88-byte header + router + route_map + optional OOD basis + band expert directions)
  - v3 (v2 layout + 48-byte `Ocv6V3Header` + per-expert `expert_alpha_answer[X]` +
        per-expert per-layer `expert_target_cos[X, B]` + optional fp16 `think_exit[B, E]`
        and `loop_brake[B, E]` directions)
  - Backward-compatible reading of v1 (80-byte), v2 (88-byte), and v3 bundles.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
from typing import Any

import numpy as np


OCV6_HEADER_V1_FMT = "<4sIiiiiiiiiiiifffffff"  # 80 bytes (version 1)
OCV6_HEADER_FMT = "<4sIiiiiiiiiiiifffffffii"  # 88 bytes (version 2 & 3 base header)
OCV6_V3_EXT_FMT = "<ffififffIiii"  # 48 bytes (version 3 extension header)

OCV6_V3_FLAG_THINK_EXIT = 1 << 0
OCV6_V3_FLAG_LOOP_BRAKE = 1 << 1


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
    think_end_id: int = -1  # token id of </think>; -1 -> step-cap fallback


@dataclass
class Ocv6V3Config:
    """OpenCAST v0.7 (`.ocv6` v3) extension parameters."""

    soft_top2_tau: float = 0.25
    soft_top2_min_ratio: float = 0.35
    drift_window: int = 8
    drift_cos_thresh: float = 0.85
    think_exit_start: int = 256
    think_exit_scale: float = 0.0
    loop_brake_thresh: float = 0.94
    loop_brake_scale: float = 0.0
    expert_alpha_answer: np.ndarray | list[float] | None = None  # (X,) float32
    expert_target_cos: np.ndarray | None = None  # (X, B) or (X, n_layers) float32
    think_exit_dirs: np.ndarray | dict[int, np.ndarray] | None = None  # (B, E) or (n_layers, E) or dict[lid -> (E,)]
    loop_brake_dirs: np.ndarray | dict[int, np.ndarray] | None = None  # (B, E) or (n_layers, E) or dict[lid -> (E,)]


@dataclass
class Ocv6BundleData:
    """Decoded contents of an `.ocv6` v1, v2, or v3 binary bundle."""

    magic: bytes
    version: int
    n_layers: int
    hidden_dim: int
    n_routes: int
    n_experts: int
    router_layer: int
    lo_layer: int
    hi_layer: int
    ood_rank: int
    think_ramp_start: int
    think_ramp_end: int
    think_phase_cap: int
    alpha_think: float
    alpha_answer: float
    cnp_clamp: float
    pid_gain: float
    pid_decay: float
    ood_max_orth_res: float
    min_route_margin: float
    think_end_id: int
    reserved: int
    router_mu: np.ndarray
    router_W: np.ndarray
    router_b: np.ndarray
    route_map: np.ndarray
    ood_basis: np.ndarray
    expert_dirs: dict[int, np.ndarray]
    # v3 extension fields (populated with v2-equivalent defaults when version < 3)
    soft_top2_tau: float = 0.0
    soft_top2_min_ratio: float = 1.0
    drift_window: int = 0
    drift_cos_thresh: float = 0.85
    think_exit_start: int = 0
    think_exit_scale: float = 0.0
    loop_brake_thresh: float = 0.94
    loop_brake_scale: float = 0.0
    v3_flags: int = 0
    expert_alpha_answer: np.ndarray | None = None  # (X,) float32
    expert_target_cos: np.ndarray | None = None  # (X, B) float32
    think_exit_dirs: dict[int, np.ndarray] | None = None  # lid -> (E,) float32
    loop_brake_dirs: dict[int, np.ndarray] | None = None  # lid -> (E,) float32


def _normalize_band_dirs(
    raw: np.ndarray | dict[int, np.ndarray],
    band: list[int],
    n_layers: int,
    hidden_dim: int,
) -> np.ndarray:
    """Normalize per-layer direction input into `(len(band), hidden_dim)` unit float16."""
    B = len(band)
    out = np.zeros((B, hidden_dim), dtype=np.float32)
    if isinstance(raw, dict):
        for bi, lid in enumerate(band):
            vec = np.asarray(raw[lid], dtype=np.float32).reshape(hidden_dim)
            norm = float(np.linalg.norm(vec))
            out[bi] = vec / max(norm, 1e-8)
    else:
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != hidden_dim:
            raise ValueError(f"Expected 2D array with shape (*, {hidden_dim}), got {arr.shape}")
        if arr.shape[0] == B:
            src = arr
        elif arr.shape[0] == n_layers:
            src = arr[band[0] : band[-1] + 1]
        else:
            raise ValueError(f"Expected {B} (band) or {n_layers} (n_layers) rows, got {arr.shape[0]}")
        norms = np.linalg.norm(src, axis=1, keepdims=True)
        out = src / np.maximum(norms, 1e-8)
    return out.astype(np.float16)


def _normalize_target_cos(
    raw: np.ndarray | None,
    n_experts: int,
    band: list[int],
    n_layers: int,
    default_clamp: float,
) -> np.ndarray:
    """Normalize `expert_target_cos` into `(n_experts, len(band))` float32."""
    B = len(band)
    if raw is None:
        return np.full((n_experts, B), float(default_clamp), dtype=np.float32)
    arr = np.asarray(raw, dtype=np.float32)
    if arr.shape == (n_experts, B):
        return arr.copy()
    if arr.shape == (n_experts, n_layers):
        return arr[:, band[0] : band[-1] + 1].copy()
    raise ValueError(
        f"expert_target_cos shape {arr.shape} must be ({n_experts}, {B}) or ({n_experts}, {n_layers})"
    )


def export_ocv6_bundle(
    out_path: str | Path,
    *,
    cfg: Ocv6ExportConfig,
    router_mu: np.ndarray,
    router_W: np.ndarray,
    router_b: np.ndarray,
    route_map: list[list[int]] | np.ndarray,
    ood_basis: np.ndarray,
    expert_dirs: dict[int, np.ndarray],
    v3: Ocv6V3Config | None = None,
) -> Path:
    """Write a binary `.ocv6` v2 (or v3 when `v3` is provided) bundle matching `opencast_v06::Ocv6Bundle`.

    Parameters
    ----------
    router_mu : (E,) float32
    router_W : (R, E) float32
    router_b : (R,) float32
    route_map : list/array of R `[prefill, think, answer]` ints (`-1` = off)
    ood_basis : (K, E) float32 orthonormal rows
    expert_dirs : dict mapping `layer_idx -> (n_experts, E)` float32 unit directions
    v3 : optional `Ocv6V3Config`; when None writes version 2, when provided writes version 3
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    E = int(cfg.hidden_dim)
    R = int(router_W.shape[0])
    K = int(ood_basis.shape[0]) if ood_basis.size > 0 else 0
    band = list(range(int(cfg.lo_layer), int(cfg.hi_layer) + 1))
    first_mat = np.asarray(expert_dirs[band[0]], dtype=np.float32)
    X = int(first_mat.shape[0])
    version = 3 if v3 is not None else 2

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
        version,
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

        if v3 is not None:
            flags = 0
            te_fp16: np.ndarray | None = None
            lb_fp16: np.ndarray | None = None
            if v3.think_exit_dirs is not None:
                flags |= OCV6_V3_FLAG_THINK_EXIT
                te_fp16 = _normalize_band_dirs(v3.think_exit_dirs, band, int(cfg.n_layers), E)
            if v3.loop_brake_dirs is not None:
                flags |= OCV6_V3_FLAG_LOOP_BRAKE
                lb_fp16 = _normalize_band_dirs(v3.loop_brake_dirs, band, int(cfg.n_layers), E)

            if v3.expert_alpha_answer is None:
                exp_alpha = np.full(X, float(cfg.alpha_answer), dtype=np.float32)
            else:
                exp_alpha = np.asarray(v3.expert_alpha_answer, dtype=np.float32).reshape(X)

            exp_tcos = _normalize_target_cos(v3.expert_target_cos, X, band, int(cfg.n_layers), float(cfg.cnp_clamp))

            v3_hdr_bytes = struct.pack(
                OCV6_V3_EXT_FMT,
                float(v3.soft_top2_tau),
                float(v3.soft_top2_min_ratio),
                int(v3.drift_window),
                float(v3.drift_cos_thresh),
                int(v3.think_exit_start),
                float(v3.think_exit_scale),
                float(v3.loop_brake_thresh),
                float(v3.loop_brake_scale),
                int(flags),
                0,
                0,
                0,
            )
            fh.write(v3_hdr_bytes)
            fh.write(exp_alpha.tobytes())
            fh.write(exp_tcos.tobytes())
            if te_fp16 is not None:
                fh.write(te_fp16.tobytes())
            if lb_fp16 is not None:
                fh.write(lb_fp16.tobytes())

    return out


def export_ocv6_v3_bundle(
    out_path: str | Path,
    *,
    cfg: Ocv6ExportConfig,
    v3: Ocv6V3Config,
    router_mu: np.ndarray,
    router_W: np.ndarray,
    router_b: np.ndarray,
    route_map: list[list[int]] | np.ndarray,
    ood_basis: np.ndarray,
    expert_dirs: dict[int, np.ndarray],
) -> Path:
    """Explicit helper to export an OpenCAST v0.7 `.ocv6` v3 bundle."""
    return export_ocv6_bundle(
        out_path,
        cfg=cfg,
        router_mu=router_mu,
        router_W=router_W,
        router_b=router_b,
        route_map=route_map,
        ood_basis=ood_basis,
        expert_dirs=expert_dirs,
        v3=v3,
    )


def read_ocv6_bundle(path: str | Path) -> Ocv6BundleData:
    """Read and decode a binary `.ocv6` v1, v2, or v3 bundle."""
    raw = Path(path).read_bytes()
    v1_sz = struct.calcsize(OCV6_HEADER_V1_FMT)
    v2_sz = struct.calcsize(OCV6_HEADER_FMT)
    v3_ext_sz = struct.calcsize(OCV6_V3_EXT_FMT)

    if len(raw) < v1_sz:
        raise ValueError(f"{path}: truncated header ({len(raw)} < {v1_sz} bytes)")
    magic, version = struct.unpack("<4sI", raw[:8])
    if magic != b"OCV6":
        raise ValueError(f"{path}: bad magic {magic!r}")
    if version == 1:
        hdr = struct.unpack(OCV6_HEADER_V1_FMT, raw[:v1_sz])
        think_end_id = -1
        reserved = 0
        off = v1_sz
    elif version in (2, 3):
        if len(raw) < v2_sz:
            raise ValueError(f"{path}: truncated v{version} header ({len(raw)} < {v2_sz} bytes)")
        hdr = struct.unpack(OCV6_HEADER_FMT, raw[:v2_sz])
        think_end_id = int(hdr[20])
        reserved = int(hdr[21])
        off = v2_sz
    else:
        raise ValueError(f"{path}: unsupported ocv6 version {version}")

    E = int(hdr[3])
    R = int(hdr[4])
    X = int(hdr[5])
    lo = int(hdr[7])
    hi = int(hdr[8])
    K = max(0, int(hdr[9]))
    B = hi - lo + 1

    mu = np.frombuffer(raw, dtype=np.float32, count=E, offset=off).copy()
    off += E * 4
    W = np.frombuffer(raw, dtype=np.float32, count=R * E, offset=off).reshape(R, E).copy()
    off += R * E * 4
    b = np.frombuffer(raw, dtype=np.float32, count=R, offset=off).copy()
    off += R * 4
    rmap = np.frombuffer(raw, dtype=np.int32, count=R * 3, offset=off).reshape(R, 3).copy()
    off += R * 3 * 4
    if K > 0:
        ood = np.frombuffer(raw, dtype=np.float32, count=K * E, offset=off).reshape(K, E).copy()
        off += K * E * 4
    else:
        ood = np.zeros((0, E), dtype=np.float32)
    dirs_arr = np.frombuffer(raw, dtype=np.float32, count=B * X * E, offset=off).reshape(B, X, E).copy()
    off += B * X * E * 4
    expert_dirs = {lo + bi: dirs_arr[bi] for bi in range(B)}

    data = Ocv6BundleData(
        magic=magic,
        version=int(version),
        n_layers=int(hdr[2]),
        hidden_dim=E,
        n_routes=R,
        n_experts=X,
        router_layer=int(hdr[6]),
        lo_layer=lo,
        hi_layer=hi,
        ood_rank=K,
        think_ramp_start=int(hdr[10]),
        think_ramp_end=int(hdr[11]),
        think_phase_cap=int(hdr[12]),
        alpha_think=float(hdr[13]),
        alpha_answer=float(hdr[14]),
        cnp_clamp=float(hdr[15]),
        pid_gain=float(hdr[16]),
        pid_decay=float(hdr[17]),
        ood_max_orth_res=float(hdr[18]),
        min_route_margin=float(hdr[19]),
        think_end_id=think_end_id,
        reserved=reserved,
        router_mu=mu,
        router_W=W,
        router_b=b,
        route_map=rmap,
        ood_basis=ood,
        expert_dirs=expert_dirs,
        expert_alpha_answer=np.full(X, float(hdr[14]), dtype=np.float32),
        expert_target_cos=np.full((X, B), float(hdr[15]), dtype=np.float32),
    )

    if version == 3:
        if len(raw) < off + v3_ext_sz:
            raise ValueError(f"{path}: truncated v3 extension header")
        v3h = struct.unpack(OCV6_V3_EXT_FMT, raw[off : off + v3_ext_sz])
        off += v3_ext_sz
        data.soft_top2_tau = float(v3h[0])
        data.soft_top2_min_ratio = float(v3h[1])
        data.drift_window = int(v3h[2])
        data.drift_cos_thresh = float(v3h[3])
        data.think_exit_start = int(v3h[4])
        data.think_exit_scale = float(v3h[5])
        data.loop_brake_thresh = float(v3h[6])
        data.loop_brake_scale = float(v3h[7])
        data.v3_flags = int(v3h[8])

        data.expert_alpha_answer = np.frombuffer(raw, dtype=np.float32, count=X, offset=off).copy()
        off += X * 4
        data.expert_target_cos = np.frombuffer(raw, dtype=np.float32, count=X * B, offset=off).reshape(X, B).copy()
        off += X * B * 4
        if data.v3_flags & OCV6_V3_FLAG_THINK_EXIT:
            te_arr = (
                np.frombuffer(raw, dtype=np.float16, count=B * E, offset=off).reshape(B, E).astype(np.float32)
            )
            off += B * E * 2
            data.think_exit_dirs = {lo + bi: te_arr[bi] for bi in range(B)}
        if data.v3_flags & OCV6_V3_FLAG_LOOP_BRAKE:
            lb_arr = (
                np.frombuffer(raw, dtype=np.float16, count=B * E, offset=off).reshape(B, E).astype(np.float32)
            )
            off += B * E * 2
            data.loop_brake_dirs = {lo + bi: lb_arr[bi] for bi in range(B)}

    if off != len(raw):
        raise ValueError(f"{path}: trailing/missing bytes (parsed {off}, file {len(raw)})")
    return data
