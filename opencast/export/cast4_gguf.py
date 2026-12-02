"""Deterministic .cast4 GGUF Container Writer (Security-by-Design).

Writes a clean GGUF v3 file containing ONLY numeric steering tensors and typed
schema metadata (zero chat_template/Jinja2, exact 32-byte zero-padded alignment,
base-model SHA256 pin, and timestamp-free content SHA256).
"""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
import numpy as np

from opencast.security.guard import audit_cast_gguf


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv_str(k: str, v: str) -> bytes:
    return _pack_str(k) + struct.pack("<I", 8) + _pack_str(v)


def _pack_kv_u32(k: str, v: int) -> bytes:
    return _pack_str(k) + struct.pack("<I", 4) + struct.pack("<I", int(v))


def write_cast4_gguf(
    out_gguf: str | Path,
    tensors: dict[str, np.ndarray],
    arch: str,
    base_model_sha256: str = "",
    sidecar_meta: dict | None = None,
    alignment: int = 32,
) -> tuple[str, Path]:
    """Write a verified .cast4 GGUF container and optional JSON sidecar.

    Returns:
        (content_sha256, out_gguf_path)
    """
    out_p = Path(out_gguf)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    # Sort tensors deterministically & compute timestamp-free content SHA256
    sorted_names = sorted(tensors.keys())
    h = hashlib.sha256()
    f32_tensors: list[tuple[str, np.ndarray]] = []
    for name in sorted_names:
        arr = np.ascontiguousarray(tensors[name], dtype=np.float32)
        h.update(name.encode("utf-8"))
        h.update(struct.pack("<I", arr.ndim))
        for d in arr.shape:
            h.update(struct.pack("<Q", int(d)))
        h.update(arr.tobytes())
        f32_tensors.append((name, arr))
    content_sha = h.hexdigest()

    kvs: list[bytes] = [
        _pack_kv_str("general.architecture", "controlvector"),
        _pack_kv_str("controlvector.model_hint", arch),
        _pack_kv_u32("general.alignment", alignment),
        _pack_kv_str("cast.format_version", "cast4"),
        _pack_kv_str("cast.content_sha256", content_sha),
    ]
    if base_model_sha256:
        kvs.append(_pack_kv_str("cast.base_model_sha256", base_model_sha256))

    header = bytearray()
    header += b"GGUF"
    header += struct.pack("<I", 3)  # GGUF v3
    header += struct.pack("<Q", len(f32_tensors))
    header += struct.pack("<Q", len(kvs))
    for kv in kvs:
        header += kv

    # Compute relative tensor offsets (each aligned to `alignment`)
    rel_off = 0
    tensor_infos: list[bytes] = []
    padded_blobs: list[bytes] = []
    for name, arr in f32_tensors:
        raw = arr.tobytes()
        # GGUF stores dims in reverse (GGML ne[0] = innermost dim)
        dims = list(reversed(arr.shape))
        ti = bytearray()
        ti += _pack_str(name)
        ti += struct.pack("<I", len(dims))
        for d in dims:
            ti += struct.pack("<Q", int(d))
        ti += struct.pack("<I", 0)  # GGML_TYPE_F32
        ti += struct.pack("<Q", rel_off)
        tensor_infos.append(bytes(ti))

        pad = (alignment - (len(raw) % alignment)) % alignment
        padded_blobs.append(raw + (b"\x00" * pad))
        rel_off += len(raw) + pad

    for ti in tensor_infos:
        header += ti
    h_pad = (alignment - (len(header) % alignment)) % alignment
    header += b"\x00" * h_pad

    with out_p.open("wb") as f:
        f.write(header)
        for blob in padded_blobs:
            f.write(blob)

    # Self-audit immediately with our security guard
    audit = audit_cast_gguf(out_p, expected_base_sha256=base_model_sha256 or None)
    if not audit.ok:
        raise RuntimeError(f"Generated .cast4 GGUF failed security self-audit: {audit.errors}")

    if sidecar_meta is not None:
        meta = dict(sidecar_meta)
        meta["content_sha256"] = content_sha
        if base_model_sha256:
            meta["base_model_sha256"] = base_model_sha256
        out_p.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    return content_sha, out_p
