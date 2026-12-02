"""Portable Hub & Library Distribution (`opencast-library.json` + Base-Model SHA256 Auto-Pinning).

Provides:
  - `compute_base_model_sha256(model_path)`: deterministic SHA256 fingerprint from
    `config.json` + `model.safetensors.index.json` (or GGUF/RAD header bytes) for
    automatic supply-chain pinning in `.cast4` GGUFs and `cast-reproduce.json`.
  - `write_library_manifest(...)`: generates a versioned `opencast-library.json`
    (`schema: "opencast.library.v1"`) for sharing vector libraries & multi-route packs on HF Hub.
  - `pull_hub_pack("hf://org/repo[:subpath]", local_dir)`: downloads and statically audits
    all `.cast4` GGUF files via `audit_cast_gguf()` before returning local paths.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from opencast.router.library import scan_vector_library
from opencast.security.guard import audit_cast_gguf


def compute_base_model_sha256(model_path: str | Path) -> str:
    """Compute a deterministic supply-chain SHA256 pin for a local model directory or single weight file."""
    p = Path(model_path)
    if not p.exists():
        return ""
    h = hashlib.sha256()
    if p.is_file():
        # Hash file size + first 1 MiB header (fast even for 25 GiB .rad / .gguf files)
        h.update(str(p.stat().st_size).encode("utf-8"))
        with p.open("rb") as f:
            h.update(f.read(1024 * 1024))
        return h.hexdigest()

    # Directory (HuggingFace snapshot): hash canonical config.json + safetensors index if present
    hashed_any = False
    for fname in ("config.json", "model.safetensors.index.json", "generation_config.json"):
        fp = p / fname
        if fp.exists():
            h.update(fname.encode("utf-8"))
            h.update(fp.read_bytes())
            hashed_any = True
    return h.hexdigest() if hashed_any else ""


def write_library_manifest(
    root_dir: str | Path,
    *,
    repo_id: str,
    base_model: str,
    base_model_sha256: str = "",
) -> Path:
    """Generate a versioned `opencast-library.json` indexing all verified vectors & router packs."""
    root = Path(root_dir)
    entries = scan_vector_library(root)
    packs = []
    for rjson in sorted(root.rglob("router.json")):
        try:
            meta = json.loads(rjson.read_text(encoding="utf-8"))
            packs.append({
                "name": rjson.parent.name,
                "path": str(rjson.parent.relative_to(root)),
                "schema": meta.get("schema", "opencast.router_pack.v1"),
                "router_layer": meta.get("router_layer"),
                "loo_accuracy": meta.get("loo_accuracy"),
                "routes": sorted(meta.get("routes", {}).keys()),
            })
        except Exception:
            continue

    manifest = {
        "schema": "opencast.library.v1",
        "repo_id": repo_id,
        "base_model": base_model,
        "base_model_sha256": base_model_sha256,
        "vectors": {
            name: {
                "path": str(e.gguf_path.relative_to(root)),
                "arch": e.arch,
                "hidden_dim": e.hidden_dim,
                "layer_range": list(e.layer_range),
                "mode": e.mode,
                "scale": e.scale,
                "sha256": e.sha256,
            }
            for name, e in sorted(entries.items())
        },
        "router_packs": packs,
    }
    out_p = root / "opencast-library.json"
    out_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out_p


def pull_hub_pack(uri: str, local_dir: str | Path) -> Path:
    """Download a `.cast4` pack from HuggingFace Hub (`hf://org/repo[:subdir]`) and audit every GGUF."""
    from huggingface_hub import snapshot_download

    clean = uri[5:] if uri.startswith("hf://") else uri
    if ":" in clean:
        repo_id, subdir = clean.split(":", 1)
    else:
        repo_id, subdir = clean, ""

    allow = [f"{subdir}/**"] if subdir else ["*.gguf", "*.json", "*.npz", "*.toml"]
    dest = Path(snapshot_download(repo_id=repo_id, local_dir=str(local_dir), allow_patterns=allow))
    target = (dest / subdir) if subdir else dest

    # Mandatory supply-chain security audit on every downloaded GGUF
    for gguf_p in target.rglob("*.gguf"):
        res = audit_cast_gguf(gguf_p)
        if not res.ok:
            raise ValueError(f"Downloaded GGUF failed security audit ({gguf_p}): {res.errors}")
    return target
