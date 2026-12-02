"""Composable Vector Library Registry & Declarative `router_pack.toml` Spec.

Lets users index local `.cast4` vector libraries, check hidden-dim/architecture
compatibility before packing, and declare Multi-Route CAST Packs cleanly in TOML.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tomllib
from typing import Any

from opencast.io.cast4 import load_cast4_bundle


@dataclass
class LibraryVectorEntry:
    name: str
    gguf_path: Path
    arch: str
    hidden_dim: int
    layer_range: tuple[int, int]
    mode: str
    scale: float
    sha256: str


def scan_vector_library(lib_dir: str | Path) -> dict[str, LibraryVectorEntry]:
    """Scan a directory tree for verified `.cast4` GGUF control vectors."""
    root = Path(lib_dir)
    entries: dict[str, LibraryVectorEntry] = {}
    if not root.exists():
        return entries
    for gguf_p in sorted(root.rglob("*.gguf")):
        try:
            bundle = load_cast4_bundle(gguf_p, verify_security=True)
        except Exception:
            continue
        if not bundle.vectors:
            continue
        lids = sorted(bundle.vectors.keys())
        dim = int(next(iter(bundle.vectors.values())).shape[-1])
        name = gguf_p.parent.name if gguf_p.stem.endswith("control-vector") else gguf_p.stem
        entries[name] = LibraryVectorEntry(
            name=name,
            gguf_path=gguf_p,
            arch=bundle.arch,
            hidden_dim=dim,
            layer_range=(lids[0], lids[-1]),
            mode=bundle.mode,
            scale=bundle.scale,
            sha256=str(bundle.kv.get("cast.content_sha256", bundle.sidecar.get("content_sha256", ""))),
        )
    return entries


def load_router_pack_toml(toml_path: str | Path, lib_dir: str | Path | None = None) -> dict[str, Any]:
    """Load a declarative `router_pack.toml` spec and resolve `lib:<name>` vector references."""
    p = Path(toml_path)
    cfg = tomllib.loads(p.read_text(encoding="utf-8"))
    pack_cfg = cfg.get("pack", {})
    routes_raw = cfg.get("routes", {})
    lib = scan_vector_library(lib_dir) if lib_dir is not None else {}

    resolved_routes: dict[str, Path | None] = {}
    dims_seen: set[int] = set()
    arches_seen: set[str] = set()

    for rname, rspec in routes_raw.items():
        vec_ref = rspec.get("vector") if isinstance(rspec, dict) else rspec
        if vec_ref is None or str(vec_ref).lower() in ("bypass", "none", "off", ""):
            resolved_routes[rname] = None
            continue
        ref_str = str(vec_ref)
        if ref_str.startswith("lib:"):
            key = ref_str.split(":", 1)[1]
            if key not in lib:
                raise KeyError(f"Route '{rname}' references unknown library vector '{key}'. Available: {sorted(lib)}")
            vpath = lib[key].gguf_path
            dims_seen.add(lib[key].hidden_dim)
            arches_seen.add(lib[key].arch)
        else:
            vpath = (p.parent / ref_str).resolve() if not Path(ref_str).is_absolute() else Path(ref_str)
            bundle = load_cast4_bundle(vpath, verify_security=True)
            dims_seen.add(int(next(iter(bundle.vectors.values())).shape[-1]))
            arches_seen.add(bundle.arch)
        resolved_routes[rname] = vpath

    if len(dims_seen) > 1:
        raise ValueError(f"Incompatible hidden_dim across pack routes: {sorted(dims_seen)}")
    if len(arches_seen) > 1:
        raise ValueError(f"Incompatible architectures across pack routes: {sorted(arches_seen)}")

    return {
        "base_model": str(pack_cfg.get("base_model", "")),
        "arch": str(pack_cfg.get("arch", next(iter(arches_seen), "unknown"))),
        "routing_mode": str(pack_cfg.get("routing_mode", "soft")),
        "orthogonalize": str(pack_cfg.get("orthogonalize", "lowdin")),
        "router_layers": pack_cfg.get("router_layers", "auto"),
        "min_margin": float(pack_cfg.get("min_margin", 0.05)),
        "fallback_route": str(pack_cfg.get("fallback_route", "general_qa")),
        "routes": resolved_routes,
    }
