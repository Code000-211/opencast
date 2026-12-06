#!/usr/bin/env python3
"""Extract HY4-Flash CAST v3 Profile Families (`universal`, `dev`, `legal`) into `.ocv6` v2 Bundles.

100% `.rad`-native & resumable:
  1. Deduplicates specialists across requested profiles (`universal`, `dev`, `legal` share
     7 overlapping specialists -> only 12 unique specialists tapped per model instead of 24).
  2. Taps positive/negative prefill residual states via `OPENCAST_TAP_DIR` into a per-model
     cache directory (`<out_dir>/<model>/taps/<specialist>.npz`), skipping already-cached
     specialists on resume.
  3. Computes winsorized mean-difference directions and applies symmetric Löwdin
     orthogonalization across each profile's 8 experts at every layer in the model's
     steering band.
  4. Attaches the profile's exact `route_map` and `cnp_clamp`, combines with the model's
     trained `router_weights.npz` and `think_end_id` from `artifacts/v062_bundles/<model>/`,
     and exports `<model>_<profile>.ocv6` v2 bundles + JSON metadata + top-level `summary.json`.

Usage:
  python3 scripts/extract_cast_v3_profiles.py --model qwen3.8-27b-iq4r --profiles universal dev legal
  python3 scripts/extract_cast_v3_profiles.py --all-models --profiles universal dev legal
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Callable
import urllib.request

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
WORK_ROOT = Path(os.environ.get("OPENCAST_WORK", "/home/code/opencast_work"))

for _p in (str(REPO_ROOT), str(WORK_ROOT / "opencast_live"), str(Path(__file__).resolve().parent)):
    if Path(_p).exists() and _p not in sys.path:
        sys.path.insert(0, _p)

from opencast.export.ocv6_bundle import Ocv6ExportConfig, export_ocv6_bundle  # noqa: E402
from opencast.extract.cast_v3_profiles import (  # noqa: E402
    CAST_V3_PROFILES,
    SPECIALIST_PROMPT_BANKS,
    SpecialistPromptBank,
    build_route_map_matrix,
    get_profile,
)
from opencast.extract.hygiene import winsorize_activations  # noqa: E402
from opencast.router.ml_router import lowdin_orthogonalize  # noqa: E402


# Priority order matching Phase 3C rollout (fast / priority models first)
PRIORITY_MODEL_ORDER: tuple[str, ...] = (
    "qwen3.8-27b-iq4r",
    "flint-iq8r",
    "inkling-2-mini-iq4r",
    "ling-3.0-tiny-iq8r",
    "qwen3.6-35b-a3b-iq8r",
    "minicpm5-2b-iq8r",
    "gemma4-26b-a4b-dflash-i8",
    "gemma4-31b-exl3",
    "muse-glimmer-30b-iq4r-v4",
    "qwen3.8-next-flash-iqr-v4",
)

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "qwen3.8-27b-iq4r": {
        "name": "qwen3.8-27b-iq4r",
        "arch": "qwen35",
        "path": "/home/code/models/qwen3.8-27b-iqr-v4/qwen3.8-27b-iq4r-v4.rad",
        "tp": 2,
    },
    "flint-iq8r": {
        "name": "flint-iq8r",
        "arch": "flint",
        "path": "/home/code/models/flint-iq8r/flint-iq8r.rad",
        "tp": 2,
    },
    "inkling-2-mini-iq4r": {
        "name": "inkling-2-mini-iq4r",
        "arch": "inkling2",
        "path": "/home/code/models/inkling-2-mini-iq4r-v4/inkling-2-mini-iq4r-v4.rad",
        "tp": 1,
    },
    "ling-3.0-tiny-iq8r": {
        "name": "ling-3.0-tiny-iq8r",
        "arch": "bailinghybrid",
        "path": "/home/code/models/ling-3.0-tiny-iq8r/ling-3.0-tiny-iq8r.rad",
        "tp": 1,
    },
    "qwen3.6-35b-a3b-iq8r": {
        "name": "qwen3.6-35b-a3b-iq8r",
        "arch": "qwen35moe",
        "path": "/home/code/models/qwen3.6-35b-a3b-iq8r/qwen3.6-35b-a3b-iq8r.rad",
        "tp": 2,
    },
    "minicpm5-2b-iq8r": {
        "name": "minicpm5-2b-iq8r",
        "arch": "llama",
        "path": "/home/code/models/minicpm5-2b-iq8r/minicpm5-2b-iq8r.rad",
        "tp": 1,
    },
    "gemma4-26b-a4b-dflash-i8": {
        "name": "gemma4-26b-a4b-dflash-i8",
        "arch": "gemma4",
        "path": "/home/code/models/gemma4-26b-a4b-dflash-i8/gemma4-26b-a4b-dflash-i8.rad",
        "tp": 2,
    },
    "gemma4-31b-exl3": {
        "name": "gemma4-31b-exl3",
        "arch": "gemma4",
        "path": "/home/code/models/gemma4-31b-exl3/gemma4-31b-exl3-4.89bpw.rad",
        "tp": 2,
    },
    "muse-glimmer-30b-iq4r-v4": {
        "name": "muse-glimmer-30b-iq4r-v4",
        "arch": "museglimmer",
        "path": "/home/code/models/muse-glimmer-30b-iq4r-v4/muse-glimmer-30b-iq4r-v4-df2.rad",
        "tp": 2,
    },
    "qwen3.8-next-flash-iqr-v4": {
        "name": "qwen3.8-next-flash-iqr-v4",
        "arch": "qwen4exp",
        "path": "/home/code/models/qwen3.8-next-flash-iqr-v4/qwen3.8-next-flash-iqr-v4.rad",
        "tp": 4,
    },
}


def collect_unique_specialists(profile_names: list[str] | tuple[str, ...]) -> list[str]:
    """Return deduplicated specialist names across all requested profiles in deterministic order."""
    seen: set[str] = set()
    ordered: list[str] = []
    for pname in profile_names:
        prof = get_profile(pname)
        for expert in prof.expert_names:
            if expert not in seen:
                seen.add(expert)
                ordered.append(expert)
    return ordered


def load_v062_model_artifacts(
    model_name: str,
    v062_dir: Path,
) -> dict[str, Any]:
    """Load model geometry, steering params, and trained LinearRouter weights from `v062_bundles`."""
    summary_p = v062_dir / "summary.json"
    model_dir = v062_dir / model_name
    metrics_p = model_dir / "metrics.json"
    router_p = model_dir / "router_weights.npz"

    meta: dict[str, Any] | None = None
    if summary_p.exists():
        summary = json.loads(summary_p.read_text(encoding="utf-8"))
        meta = summary.get("models", {}).get(model_name)
    if meta is None and metrics_p.exists():
        meta = json.loads(metrics_p.read_text(encoding="utf-8"))
    if meta is None:
        raise FileNotFoundError(
            f"Model '{model_name}' metadata not found in {summary_p} or {metrics_p}"
        )
    if not router_p.exists():
        raise FileNotFoundError(f"Missing router weights: {router_p}")

    rz = np.load(router_p)
    mu = np.asarray(rz["mu"], dtype=np.float32)
    W = np.asarray(rz["W"], dtype=np.float32)
    b = np.asarray(rz["b"], dtype=np.float32)
    router_layer = int(rz["router_layer"]) if "router_layer" in rz.files else int(meta["selected_router_layer"])

    band = [int(meta["band"][0]), int(meta["band"][1])]
    sp = dict(meta.get("steering_params") or {})
    return {
        "model": model_name,
        "n_layers": int(meta["n_layers"]),
        "hidden_dim": int(meta["hidden_dim"]),
        "band": (band[0], band[1]),
        "router_layer": router_layer,
        "router_mu": mu,
        "router_W": W,
        "router_b": b,
        "think_end_id": int(sp.get("think_end_id", -1)),
        "alpha_think": float(sp.get("alpha_think", 0.06)),
        "think_ramp_start": int(sp.get("think_ramp_start", 48)),
        "think_ramp_end": int(sp.get("think_ramp_end", 816)),
        "think_phase_cap": int(sp.get("think_phase_cap", 1600)),
        "pid_gain": float(sp.get("pid_gain", 0.4)),
        "pid_decay": float(sp.get("pid_decay", 0.92)),
    }


def specialist_cache_path(tap_dir: Path, specialist: str) -> Path:
    return tap_dir / f"{specialist}.npz"


def load_cached_specialist_tap(
    tap_dir: Path,
    specialist: str,
    expected_layers: list[int],
    expected_pairs: int,
    hidden_dim: int,
) -> dict[int, tuple[np.ndarray, np.ndarray]] | None:
    """Load cached `(pos, neg)` float32 arrays per band layer if valid, else None."""
    p = specialist_cache_path(tap_dir, specialist)
    if not p.exists():
        return None
    try:
        z = np.load(p)
        layers = [int(x) for x in z["layers"].tolist()]
        pos = np.asarray(z["pos"], dtype=np.float32)
        neg = np.asarray(z["neg"], dtype=np.float32)
    except Exception:  # noqa: BLE001
        return None
    if layers != expected_layers:
        return None
    expected_shape = (len(expected_layers), expected_pairs, hidden_dim)
    if pos.shape != expected_shape or neg.shape != expected_shape:
        return None
    return {lid: (pos[i], neg[i]) for i, lid in enumerate(expected_layers)}


def save_specialist_tap_cache(
    tap_dir: Path,
    specialist: str,
    layers: list[int],
    pos_by_layer: dict[int, np.ndarray],
    neg_by_layer: dict[int, np.ndarray],
) -> Path:
    """Atomically save per-specialist `(pos, neg)` activations for all band layers."""
    tap_dir.mkdir(parents=True, exist_ok=True)
    pos_stack = np.stack([np.asarray(pos_by_layer[l], dtype=np.float32) for l in layers], axis=0)
    neg_stack = np.stack([np.asarray(neg_by_layer[l], dtype=np.float32) for l in layers], axis=0)
    target = specialist_cache_path(tap_dir, specialist)
    staging = tap_dir / f".{specialist}.staging.npz"
    np.savez(
        staging,
        layers=np.asarray(layers, dtype=np.int32),
        pos=pos_stack,
        neg=neg_stack,
    )
    staging.replace(target)
    return target


def _post_chat_prefill(port: int, sys_prompt: str, user_prompt: str, timeout: int = 300) -> dict[str, Any]:
    body = {
        "model": "target",
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": 1,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _lane_gpus(tp: int, lane: int) -> str:
    if tp == 4:
        return "0,1,2,3"
    base = 2 * lane
    return str(base) if tp == 1 else f"{base},{base + 1}"


def load_bf16_layer_rows(bf16_path: Path, n_rows: int, hidden_dim: int) -> np.ndarray:
    """Decode `layer_XX.bf16` into `(n_rows, hidden_dim)` float32 array."""
    raw = np.fromfile(bf16_path, dtype=np.uint16)
    actual_rows = raw.size // hidden_dim
    if actual_rows != n_rows:
        raise RuntimeError(
            f"{bf16_path}: decoded {actual_rows} rows (size={raw.size}, E={hidden_dim}) != expected {n_rows}"
        )
    u32 = raw[: n_rows * hidden_dim].reshape(n_rows, hidden_dim).astype(np.uint32) << 16
    return u32.view(np.float32)


def tap_specialists_for_model(
    model_name: str,
    specialists: list[str],
    *,
    band_layers: list[int],
    hidden_dim: int,
    tap_dir: Path,
    raw_tap_dir: Path,
    lane: int = 0,
    port: int | None = None,
    gpus: str | None = None,
    max_model_len: int = 4096,
    offline_only: bool = False,
    tap_fn: Callable[[list[str], list[int], int], dict[str, dict[int, tuple[np.ndarray, np.ndarray]]]] | None = None,
) -> tuple[dict[str, dict[int, tuple[np.ndarray, np.ndarray]]], list[str]]:
    """Collect `(pos, neg)` taps for all unique specialists, reusing cached `.npz` files.

    Returns `(taps_by_specialist, newly_tapped_specialists)`.
    """
    taps: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {}
    missing: list[str] = []

    for spec in specialists:
        bank: SpecialistPromptBank = SPECIALIST_PROMPT_BANKS[spec]
        cached = load_cached_specialist_tap(tap_dir, spec, band_layers, len(bank), hidden_dim)
        if cached is not None:
            taps[spec] = cached
        else:
            missing.append(spec)

    if not missing:
        return taps, []

    if offline_only:
        raise FileNotFoundError(
            f"Offline mode enabled for '{model_name}', but missing cached taps for: {missing}"
        )

    if tap_fn is not None:
        fresh = tap_fn(missing, band_layers, hidden_dim)
        for spec in missing:
            pos_map = {l: fresh[spec][l][0] for l in band_layers}
            neg_map = {l: fresh[spec][l][1] for l in band_layers}
            save_specialist_tap_cache(tap_dir, spec, band_layers, pos_map, neg_map)
            taps[spec] = {l: (pos_map[l], neg_map[l]) for l in band_layers}
        return taps, missing

    # Live Radiance tap on iks (single server session for all uncached specialists)
    if model_name not in MODEL_SPECS:
        raise KeyError(f"Unknown model spec '{model_name}'. Known: {sorted(MODEL_SPECS)}")
    from run_v06_hy4flash_10arch import start_radiance, stop_radiance  # noqa: E402

    spec_cfg = MODEL_SPECS[model_name]
    gpu_ids = gpus if gpus is not None else _lane_gpus(int(spec_cfg["tp"]), lane)
    use_port = port if port is not None else (8098 + lane)

    shutil.rmtree(raw_tap_dir, ignore_errors=True)
    raw_tap_dir.mkdir(parents=True, exist_ok=True)

    # Record exact row spans for each specialist: [pos_start, pos_end), [neg_start, neg_end)
    spans: list[tuple[str, int, int]] = []
    total_rows = 0
    proc = log_f = None
    try:
        proc, log_f = start_radiance(
            spec_cfg,
            use_port,
            gpu_ids,
            tag=f"prof_tap_l{lane}",
            tap_dir=str(raw_tap_dir),
            max_model_len=max_model_len,
        )
        t0 = time.time()
        for spec in missing:
            bank = SPECIALIST_PROMPT_BANKS[spec]
            n_pairs = len(bank)
            start_row = total_rows
            for pair in bank.pairs:
                _post_chat_prefill(use_port, bank.sys_pos, pair.prompt)
                total_rows += 1
            for pair in bank.pairs:
                _post_chat_prefill(use_port, bank.sys_neg, pair.prompt)
                total_rows += 1
            spans.append((spec, start_row, n_pairs))
            print(
                f"  [tap] {model_name}/{spec}: {n_pairs}x2 prefills done ({time.time() - t0:.1f}s)",
                flush=True,
            )
    finally:
        stop_radiance(proc, log_f)

    # Slice and cache each specialist's band-layer activations atomically
    layer_mats: dict[int, np.ndarray] = {}
    for lid in band_layers:
        bf16_p = raw_tap_dir / f"layer_{lid:02d}.bf16"
        layer_mats[lid] = load_bf16_layer_rows(bf16_p, total_rows, hidden_dim)

    for spec, start_row, n_pairs in spans:
        pos_map = {
            lid: layer_mats[lid][start_row : start_row + n_pairs].copy()
            for lid in band_layers
        }
        neg_map = {
            lid: layer_mats[lid][start_row + n_pairs : start_row + 2 * n_pairs].copy()
            for lid in band_layers
        }
        save_specialist_tap_cache(tap_dir, spec, band_layers, pos_map, neg_map)
        taps[spec] = {lid: (pos_map[lid], neg_map[lid]) for lid in band_layers}

    shutil.rmtree(raw_tap_dir, ignore_errors=True)
    return taps, missing


def compute_lowdin_profile_directions(
    profile_name: str,
    taps_by_specialist: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]],
    band_layers: list[int],
    *,
    winsor_q: float = 0.995,
) -> tuple[dict[int, np.ndarray], float]:
    """Compute winsorized mean-diff + symmetric Löwdin orthogonalized `(8, E)` dirs per layer.

    Returns `(expert_dirs_by_layer, max_offdiag_abs_cos)`.
    """
    profile = get_profile(profile_name)
    expert_dirs: dict[int, np.ndarray] = {}
    max_offdiag = 0.0

    for lid in band_layers:
        raw_vecs: dict[str, np.ndarray] = {}
        for expert in profile.expert_names:
            pos_raw, neg_raw = taps_by_specialist[expert][lid]
            pos = winsorize_activations(np.asarray(pos_raw, dtype=np.float64), q=winsor_q)
            neg = winsorize_activations(np.asarray(neg_raw, dtype=np.float64), q=winsor_q)
            diff = np.mean(pos - neg, axis=0)
            norm = float(np.linalg.norm(diff))
            raw_vecs[expert] = (diff / max(norm, 1e-8)).astype(np.float32)

        orth_vecs = lowdin_orthogonalize(raw_vecs)
        mat = np.stack([orth_vecs[e] for e in profile.expert_names], axis=0).astype(np.float32)
        # Re-normalize defensively and measure max off-diagonal cosine
        mat /= np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-8)
        gram = mat.astype(np.float64) @ mat.astype(np.float64).T
        off = np.abs(gram - np.eye(gram.shape[0]))
        max_offdiag = max(max_offdiag, float(np.max(off)))
        expert_dirs[lid] = mat

    return expert_dirs, max_offdiag


def extract_profiles_for_model(
    model_name: str,
    profile_names: list[str],
    *,
    v062_dir: Path,
    out_dir: Path,
    lane: int = 0,
    port: int | None = None,
    gpus: str | None = None,
    max_model_len: int = 4096,
    offline_only: bool = False,
    tap_fn: Callable[[list[str], list[int], int], dict[str, dict[int, tuple[np.ndarray, np.ndarray]]]] | None = None,
) -> dict[str, Any]:
    """Extract all requested CAST v3 profiles for one model and export `.ocv6` v2 bundles."""
    v062 = load_v062_model_artifacts(model_name, v062_dir)
    lo_layer, hi_layer = v062["band"]
    band_layers = list(range(lo_layer, hi_layer + 1))
    hidden_dim = int(v062["hidden_dim"])

    unique_specs = collect_unique_specialists(profile_names)
    model_out = out_dir / model_name
    tap_dir = model_out / "taps"
    raw_tap_dir = model_out / "raw_tap"
    model_out.mkdir(parents=True, exist_ok=True)

    taps, newly_tapped = tap_specialists_for_model(
        model_name,
        unique_specs,
        band_layers=band_layers,
        hidden_dim=hidden_dim,
        tap_dir=tap_dir,
        raw_tap_dir=raw_tap_dir,
        lane=lane,
        port=port,
        gpus=gpus,
        max_model_len=max_model_len,
        offline_only=offline_only,
        tap_fn=tap_fn,
    )

    profile_results: dict[str, Any] = {}
    for pname in profile_names:
        prof = get_profile(pname)
        expert_dirs, max_offdiag = compute_lowdin_profile_directions(pname, taps, band_layers)
        route_map = build_route_map_matrix(pname).tolist()
        alpha_think = float(v062["alpha_think"])
        alpha_answer = round(min(0.025, max(0.014, 0.35 * alpha_think)), 5)

        cfg = Ocv6ExportConfig(
            n_layers=int(v062["n_layers"]),
            hidden_dim=hidden_dim,
            router_layer=int(v062["router_layer"]),
            lo_layer=lo_layer,
            hi_layer=hi_layer,
            think_ramp_start=int(v062["think_ramp_start"]),
            think_ramp_end=int(v062["think_ramp_end"]),
            think_phase_cap=int(v062["think_phase_cap"]),
            alpha_think=alpha_think,
            alpha_answer=alpha_answer,
            cnp_clamp=float(prof.default_cnp_clamp),
            pid_gain=float(v062["pid_gain"]),
            pid_decay=float(v062["pid_decay"]),
            ood_max_orth_res=0.0,
            min_route_margin=float(prof.min_margin),
            think_end_id=int(v062["think_end_id"]),
        )
        bundle_path = model_out / f"{model_name}_{prof.name}.ocv6"
        export_ocv6_bundle(
            bundle_path,
            cfg=cfg,
            router_mu=v062["router_mu"],
            router_W=v062["router_W"],
            router_b=v062["router_b"],
            route_map=route_map,
            ood_basis=np.zeros((0, hidden_dim), dtype=np.float32),
            expert_dirs=expert_dirs,
        )

        meta = {
            "model": model_name,
            "profile": prof.name,
            "bundle_path": str(bundle_path),
            "bundle_bytes": bundle_path.stat().st_size,
            "n_layers": int(v062["n_layers"]),
            "hidden_dim": hidden_dim,
            "router_layer": int(v062["router_layer"]),
            "band": [lo_layer, hi_layer],
            "think_end_id": int(v062["think_end_id"]),
            "alpha_think": alpha_think,
            "alpha_answer": alpha_answer,
            "cnp_clamp": float(prof.default_cnp_clamp),
            "expert_cnp_clamp": list(prof.expert_cnp_clamp),
            "route_names": list(prof.route_names),
            "expert_names": list(prof.expert_names),
            "route_map": route_map,
            "expert_inject_mode": list(prof.expert_inject_mode),
            "think_exit": prof.think_exit,
            "lowdin_max_offdiag_cos": round(max_offdiag, 7),
            "pairs_per_specialist": {e: len(SPECIALIST_PROMPT_BANKS[e]) for e in prof.expert_names},
        }
        meta_path = model_out / f"{model_name}_{prof.name}.json"
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        profile_results[prof.name] = meta

    return {
        "model": model_name,
        "unique_specialists": unique_specs,
        "n_unique_specialists": len(unique_specs),
        "newly_tapped_specialists": newly_tapped,
        "cached_specialists": [s for s in unique_specs if s not in set(newly_tapped)],
        "profiles": profile_results,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Extract HY4-Flash CAST v3 profile families (universal/dev/legal) into .ocv6 v2 bundles."
    )
    ap.add_argument(
        "--model",
        action="append",
        dest="models",
        default=None,
        help="Model name to extract (repeatable).",
    )
    ap.add_argument(
        "--all-models",
        action="store_true",
        help="Extract all 10 OpenCAST models in priority order.",
    )
    ap.add_argument(
        "--profiles",
        nargs="+",
        default=["universal", "dev", "legal"],
        choices=sorted(CAST_V3_PROFILES.keys()),
        help="CAST v3 profiles to extract (default: universal dev legal).",
    )
    ap.add_argument(
        "--v062-dir",
        type=Path,
        default=REPO_ROOT / "artifacts" / "v062_bundles",
        help="Directory containing per-model v062 router_weights.npz and summary.json.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "artifacts" / "cast_v3_profiles",
        help="Output directory for cached taps and exported .ocv6 profile bundles.",
    )
    ap.add_argument("--lane", type=int, default=0, help="GPU lane (0 or 1 for tp<=2).")
    ap.add_argument("--port", type=int, default=None, help="Explicit Radiance HTTP port.")
    ap.add_argument("--gpus", type=str, default=None, help="Explicit ROCR_VISIBLE_DEVICES string.")
    ap.add_argument("--max-model-len", type=int, default=4096, help="Radiance max-model-len for tapping.")
    ap.add_argument(
        "--offline-only",
        action="store_true",
        help="Build bundles from cached taps only (fail if any specialist tap is missing).",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.all_models:
        models = list(PRIORITY_MODEL_ORDER)
    elif args.models:
        models = list(args.models)
    else:
        raise SystemExit("Specify --model <name> (repeatable) or --all-models.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_p = args.out_dir / "summary.json"
    summary: dict[str, Any] = (
        json.loads(summary_p.read_text(encoding="utf-8"))
        if summary_p.exists()
        else {"profiles": list(args.profiles), "models": {}}
    )
    summary["profiles"] = list(args.profiles)

    for m in models:
        print(f"=== Extracting CAST v3 profiles {args.profiles} for {m} ===", flush=True)
        res = extract_profiles_for_model(
            m,
            list(args.profiles),
            v062_dir=args.v062_dir,
            out_dir=args.out_dir,
            lane=args.lane,
            port=args.port,
            gpus=args.gpus,
            max_model_len=args.max_model_len,
            offline_only=args.offline_only,
        )
        summary["models"][m] = res
        summary_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        for pname, pmeta in res["profiles"].items():
            print(
                f"  [ok] {m}_{pname}.ocv6 ({pmeta['bundle_bytes']} B, "
                f"orth_err={pmeta['lowdin_max_offdiag_cos']:.2e}, "
                f"cnp={pmeta['cnp_clamp']}, think_end={pmeta['think_end_id']})",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
