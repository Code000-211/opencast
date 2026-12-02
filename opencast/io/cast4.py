"""Pure-NumPy .cast4 GGUF v3 Reader (Zero PyTorch Dependency).

Reads self-contained .cast4 GGUF containers (both Radiance 0-indexed and
upstream llama.cpp 1-indexed `direction.{l+1}`), parses embedded KV metadata
(`cast.default_scale`, `cast.mode`, `cast.layer_index_base`, `controlvector.layer_count`),
merges optional JSON sidecar metadata, and enforces Supply-Chain Security Guard auditing.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import struct
from pathlib import Path
from typing import Any
import numpy as np

from opencast.security.guard import audit_cast_gguf


@dataclass
class Cast4Bundle:
    """Self-contained decoded .cast4 control vector bundle."""
    vectors: dict[int, np.ndarray]
    subspaces: dict[int, np.ndarray] = field(default_factory=dict)
    target_cos: dict[int, np.ndarray] = field(default_factory=dict)
    extra_tensors: dict[str, np.ndarray] = field(default_factory=dict)
    kv: dict[str, Any] = field(default_factory=dict)
    sidecar: dict[str, Any] = field(default_factory=dict)
    scale: float = 1.0
    mode: str = "add"
    layer_index_base: int = 0
    arch: str = "unknown"


def _read_str(buf: bytes, off: int) -> tuple[str, int]:
    ln = struct.unpack_from("<Q", buf, off)[0]
    off += 8
    return buf[off:off + ln].decode("utf-8"), off + ln


def _read_scalar(buf: bytes, off: int, vtype: int) -> tuple[Any, int]:
    fmt_map = {
        0: ("<B", 1),   # UINT8
        1: ("<b", 1),   # INT8
        2: ("<H", 2),   # UINT16
        3: ("<h", 2),   # INT16
        4: ("<I", 4),   # UINT32
        5: ("<i", 4),   # INT32
        6: ("<f", 4),   # FLOAT32
        7: ("<?", 1),   # BOOL
        10: ("<Q", 8),  # UINT64
        11: ("<q", 8),  # INT64
        12: ("<d", 8),  # FLOAT64
    }
    fmt, sz = fmt_map[vtype]
    return struct.unpack_from(fmt, buf, off)[0], off + sz


def load_cast4_bundle(gguf_path: str | Path, verify_security: bool = True) -> Cast4Bundle:
    """Load a full Cast4Bundle (tensors + embedded GGUF KV + optional JSON sidecar)."""
    p = Path(gguf_path)
    if verify_security:
        audit = audit_cast_gguf(p)
        if not audit.ok:
            raise ValueError(f"Security audit failed for {p}: {audit.errors}")

    buf = p.read_bytes()
    off = 0
    magic, _version, n_tensors, n_kv = struct.unpack_from("<4sIQQ", buf, off)
    if magic != b"GGUF":
        raise ValueError(f"Not a GGUF file: {p}")
    off += 24

    kv: dict[str, Any] = {}
    for _ in range(n_kv):
        key, off = _read_str(buf, off)
        vtype = struct.unpack_from("<I", buf, off)[0]
        off += 4
        if vtype == 8:
            val, off = _read_str(buf, off)
        elif vtype == 9:
            etype, elen = struct.unpack_from("<IQ", buf, off)
            off += 12
            arr_vals = []
            for _ in range(elen):
                if etype == 8:
                    v, off = _read_str(buf, off)
                else:
                    v, off = _read_scalar(buf, off, etype)
                arr_vals.append(v)
            val = arr_vals
        else:
            val, off = _read_scalar(buf, off, vtype)
        kv[key] = val

    tensor_meta = []
    for _ in range(n_tensors):
        name, off = _read_str(buf, off)
        ndims = struct.unpack_from("<I", buf, off)[0]
        off += 4
        # GGUF stores dims reversed (GGML ne[0] = innermost)
        ggml_dims = [struct.unpack_from("<Q", buf, off + 8 * i)[0] for i in range(ndims)]
        off += 8 * ndims
        shape = tuple(reversed(ggml_dims))
        ttype, toff = struct.unpack_from("<IQ", buf, off)
        off += 12
        tensor_meta.append((name, shape, ttype, toff))

    align = int(kv.get("general.alignment", 32))
    data_start = (off + align - 1) // align * align

    index_base = int(kv.get("cast.layer_index_base", 0))
    vectors: dict[int, np.ndarray] = {}
    subspaces: dict[int, np.ndarray] = {}
    target_cos: dict[int, np.ndarray] = {}
    extra: dict[str, np.ndarray] = {}

    for name, shape, ttype, toff in tensor_meta:
        if ttype != 0:
            raise ValueError(f"Unsupported tensor type {ttype} for {name}; expected F32 (0)")
        numel = 1
        for d in shape:
            numel *= d
        start = data_start + toff
        arr = np.frombuffer(buf, dtype="<f4", count=numel, offset=start).reshape(shape).copy()
        if name.startswith("direction."):
            lid = int(name.split(".", 1)[1]) - index_base
            vectors[lid] = arr
        elif name.startswith("subspace."):
            lid = int(name.split(".", 1)[1]) - index_base
            subspaces[lid] = arr
        elif name.startswith("target_cos."):
            lid = int(name.split(".", 1)[1]) - index_base
            target_cos[lid] = arr
        else:
            extra[name] = arr

    sidecar: dict[str, Any] = {}
    sidecar_p = p.with_suffix(".json")
    if sidecar_p.exists():
        sidecar = json.loads(sidecar_p.read_text(encoding="utf-8"))

    # Prefer sidecar override if present, otherwise self-contained GGUF KV metadata
    scale = float(sidecar.get("scale", kv.get("cast.default_scale", 1.0)))
    mode = str(sidecar.get("mode", kv.get("cast.mode", "add")))
    arch = str(kv.get("controlvector.model_hint", sidecar.get("arch", "unknown")))

    return Cast4Bundle(
        vectors=vectors,
        subspaces=subspaces,
        target_cos=target_cos,
        extra_tensors=extra,
        kv=kv,
        sidecar=sidecar,
        scale=scale,
        mode=mode,
        layer_index_base=index_base,
        arch=arch,
    )


def load_cast4_gguf(gguf_path: str | Path, verify_security: bool = True) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    """Backward-compatible loader returning `(vectors_by_layer, merged_metadata)`."""
    bundle = load_cast4_bundle(gguf_path, verify_security=verify_security)
    merged = dict(bundle.sidecar)
    merged.setdefault("scale", bundle.scale)
    merged.setdefault("mode", bundle.mode)
    merged.setdefault("arch", bundle.arch)
    merged.setdefault("layer_index_base", bundle.layer_index_base)
    if "cast.content_sha256" in bundle.kv:
        merged.setdefault("content_sha256", bundle.kv["cast.content_sha256"])
    return bundle.vectors, merged
