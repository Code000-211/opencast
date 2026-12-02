"""Supply-Chain Security Guard for .cast4 GGUF containers.

Enforces three non-negotiable invariants before mapping any steering pack:
  1. No embedded chat templates or Jinja2 expressions in GGUF metadata
     (blocks SSTI / hidden agent directive injection).
  2. Exact GGUF byte-boundary check: aligned end of last tensor MUST equal file_size
     with zero non-null padding or trailing malware payload bytes.
  3. Optional base-model SHA256 pinning verification.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct


GGUF_MAGIC = b"GGUF"
FORBIDDEN_META_SUBSTRINGS = ("chat_template", "jinja", "system_directive")
JINJA_MARKERS = ("{{", "{%", "__class__", "__globals__", "cycler", "lipsum")

# GGUF scalar value types -> byte size (None = variable length)
_SCALAR_SIZES = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}

# GGML tensor type -> (block_elems, block_bytes)
_GGML_TYPE_INFO = {
    0: (1, 4),   # F32
    1: (1, 2),   # F16
    30: (1, 2),  # BF16
    24: (1, 1),  # I8
    25: (1, 2),  # I16
    26: (1, 4),  # I32
    27: (1, 8),  # I64
    28: (1, 8),  # F64
}


@dataclass
class SecurityAuditResult:
    ok: bool
    errors: list[str]
    n_tensors: int
    n_kv: int
    file_size: int
    expected_end: int
    metadata_keys: list[str]


def _read_u64(buf: bytes, off: int) -> tuple[int, int]:
    return struct.unpack_from("<Q", buf, off)[0], off + 8


def _read_u32(buf: bytes, off: int) -> tuple[int, int]:
    return struct.unpack_from("<I", buf, off)[0], off + 4


def _read_str(buf: bytes, off: int) -> tuple[str, int]:
    n, off = _read_u64(buf, off)
    s = buf[off : off + n].decode("utf-8", errors="replace")
    return s, off + n


def _skip_value(buf: bytes, off: int, vtype: int) -> tuple[object, int]:
    if vtype in _SCALAR_SIZES:
        sz = _SCALAR_SIZES[vtype]
        raw = buf[off : off + sz]
        val = struct.unpack("<I", raw)[0] if vtype == 4 else raw
        return val, off + sz
    if vtype == 8:  # STRING
        return _read_str(buf, off)
    if vtype == 9:  # ARRAY
        elem_type, off = _read_u32(buf, off)
        count, off = _read_u64(buf, off)
        vals = []
        for _ in range(count):
            v, off = _skip_value(buf, off, elem_type)
            if len(vals) < 16:
                vals.append(v)
        return vals, off
    raise ValueError(f"Unsupported GGUF metadata type {vtype}")


def audit_cast_gguf(path: str | Path, expected_base_sha256: str | None = None) -> SecurityAuditResult:
    """Statically audit a .cast4 / control-vector GGUF file before loading."""
    p = Path(path)
    buf = p.read_bytes()
    file_size = len(buf)
    errors: list[str] = []

    if file_size < 24 or buf[:4] != GGUF_MAGIC:
        return SecurityAuditResult(False, ["Invalid GGUF magic header"], 0, 0, file_size, 0, [])

    version, off = _read_u32(buf, 4)
    if version not in (2, 3):
        errors.append(f"Unsupported GGUF version {version}")
    n_tensors, off = _read_u64(buf, off)
    n_kv, off = _read_u64(buf, off)

    alignment = 32
    keys: list[str] = []
    base_sha = None

    for _ in range(n_kv):
        k, off = _read_str(buf, off)
        keys.append(k)
        vtype, off = _read_u32(buf, off)
        val, off = _skip_value(buf, off, vtype)
        kl = k.lower()
        if any(bad in kl for bad in FORBIDDEN_META_SUBSTRINGS):
            errors.append(f"Forbidden metadata key in CAST pack: '{k}'")
        if isinstance(val, str):
            if any(m in val for m in JINJA_MARKERS):
                errors.append(f"Suspicious template/Jinja expression in key '{k}'")
            if k == "cast.base_model_sha256":
                base_sha = val
        if k == "general.alignment" and isinstance(val, int) and val > 0:
            alignment = val

    if expected_base_sha256 and base_sha != expected_base_sha256:
        errors.append(f"Base-model SHA256 mismatch: got '{base_sha}', expected '{expected_base_sha256}'")

    max_rel_end = 0
    for _ in range(n_tensors):
        tname, off = _read_str(buf, off)
        n_dims, off = _read_u32(buf, off)
        nelem = 1
        for _ in range(n_dims):
            d, off = _read_u64(buf, off)
            nelem *= d
        ttype, off = _read_u32(buf, off)
        rel_off, off = _read_u64(buf, off)
        if ttype not in _GGML_TYPE_INFO:
            errors.append(f"Unsupported tensor type {ttype} for '{tname}'")
            continue
        b_elems, b_bytes = _GGML_TYPE_INFO[ttype]
        t_bytes = ((nelem + b_elems - 1) // b_elems) * b_bytes
        max_rel_end = max(max_rel_end, rel_off + t_bytes)

    data_start = ((off + alignment - 1) // alignment) * alignment
    # Check header alignment padding is all zero
    if any(b != 0 for b in buf[off:data_start]):
        errors.append("Non-zero bytes in GGUF header alignment padding")

    expected_end = data_start + max_rel_end
    aligned_end = ((expected_end + alignment - 1) // alignment) * alignment
    if file_size > aligned_end:
        errors.append(f"Trailing bytes detected: file_size={file_size} > aligned_end={aligned_end}")
    elif file_size < expected_end:
        errors.append(f"Truncated GGUF tensor data: file_size={file_size} < expected_end={expected_end}")
    elif file_size > expected_end and any(b != 0 for b in buf[expected_end:file_size]):
        errors.append("Non-zero trailing padding after last tensor")

    return SecurityAuditResult(
        ok=(len(errors) == 0),
        errors=errors,
        n_tensors=n_tensors,
        n_kv=n_kv,
        file_size=file_size,
        expected_end=expected_end,
        metadata_keys=keys,
    )
