"""Deterministic Reproducibility Manifest (cast-reproduce.json)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_reproduce_manifest(
    out_path: str | Path,
    *,
    base_model: str,
    base_model_sha256: str,
    arch_family: str,
    norm_style: str,
    router_layer: int,
    inject_range: tuple[int, int],
    seeds: list[int],
    kept_components: list[str],
    pruned_components: list[str],
    artifacts: dict[str, str],
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write a compact, timestamp-free cast-reproduce.json manifest."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    doc: dict[str, Any] = {
        "schema": "opencast.reproduce.v1",
        "base_model": base_model,
        "base_model_sha256": base_model_sha256,
        "topology": {
            "arch_family": arch_family,
            "norm_style": norm_style,
            "router_layer": router_layer,
            "inject_range": list(inject_range),
        },
        "seeds": list(seeds),
        "pruning": {
            "kept": list(kept_components),
            "pruned": list(pruned_components),
        },
        "artifacts": dict(artifacts),
    }
    if extra:
        doc["extra"] = extra
    p.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return p
