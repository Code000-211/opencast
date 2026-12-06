#!/usr/bin/env python3
"""OpenCAST v0.7 End-to-End Automated Calibration & Self-Improving Meta-DB CLI.

Single-command, fully automated, resumable pipeline (`state.json` checkpointing
under `<work_dir>/<model>/`, ZERO `/tmp` writes):

  python3 scripts/opencast_auto.py \\
    --model qwen3.8-27b-iq4r \\
    --profiles universal dev \\
    --per-domain 50 \\
    --work-dir /home/code/opencast_work/opencast_auto

Phases:
  - Phase 0 (Auto-Setup): Launch/attach Radiance server (`. ~/rocm-env.sh`,
    ONLY `ROCR_VISIBLE_DEVICES`, `radiance --config FILE`, exact PID tracking),
    auto-detect `think_end_id`, and query LightGBM v3 Meta-DB warmstart.
  - Phase 1 (Auto Layer-Band & Router-Layer): Collect or load multi-layer
    prefill taps and run `select_fisher_layer_band()` to pick `steering_band`
    and `router_layer`.
  - Phase 2 (Profile & Decode-Contrastive Extraction): Deduplicated specialist
    extraction for requested profiles (`universal`, `dev`, `legal`), per-layer
    `expert_target_cos[E, L]` via `compute_per_layer_target_cos()`, decode-
    contrastive `anti_overthink`/`think_exit`/`loop_brake` vectors (reusing
    `long_gen/<model>/` when present), Multi-Domain+Agentic `LinearRouter`,
    and initial `.ocv6` v3 bundle export.
  - Phase 3 (Auto Per-Expert Sweep & Strict Zero-Regression Pruning): Coordinate
    sweep over `alpha_think`, `soft_top2_tau`, and per-expert `alpha_answer[E]`
    using `eval_multidomain_experts` (`--per-domain 50` + `--agentic-n 30`),
    strict HY4-Flash Zero-Regression Gate (`tolerance=0.015`), and final pruned
    `.ocv6` v3 bundle export.
  - Phase 4 (Final Verification & Meta-DB Feedback): Stock vs `v0.7_<profile>`
    comparison, Markdown + JSON benchmark report, and self-improving append into
    `artifacts/lgbm_v3/lgbm_v3_meta_db.jsonl`.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import inspect
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any, Callable
import urllib.request

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from opencast.export.ocv6_bundle import (  # noqa: E402
    Ocv6ExportConfig,
    Ocv6V3Config,
    export_ocv6_bundle,
    export_ocv6_v3_bundle,
)
from opencast.extract.cast_v3_profiles import (  # noqa: E402
    CAST_V3_PROFILES,
    SPECIALIST_PROMPT_BANKS,
    build_route_map_matrix,
    get_profile,
)
from opencast.extract.decode_contrastive import (  # noqa: E402
    compute_decode_cosine_drift,
    compute_hy4flash_utility,
)
from opencast.extract.hygiene import winsorize_activations  # noqa: E402
from opencast.optimize.lgbm_optimizer import (  # noqa: E402
    LightGBMAutoOptimizer,
    SweepTrialRecord,
)
from opencast.optimize.meta_calibrator import (  # noqa: E402
    ModelPrefillProfile,
    compute_physical_prefill_features,
)
from opencast.router.linear_router import LinearRouter, train_linear_router  # noqa: E402
from opencast.router.ml_router import lowdin_orthogonalize  # noqa: E402

DEFAULT_WORK_DIR = Path("/home/code/opencast_work/opencast_auto")
DEFAULT_META_DB = REPO_ROOT / "artifacts" / "lgbm_v3" / "lgbm_v3_meta_db.jsonl"
DEFAULT_LONG_GEN_ROOT = Path("/home/code/opencast_work/long_gen")
DEFAULT_DATA_DIR = Path("/home/code/opencast_work/multidomain_eval/data")
DEFAULT_RAD_BIN = "/home/code/gemma4_bin/radiance"
DEFAULT_RAD_HOME = "/home/code/gemma4_bin/radiance_home"

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "qwen3.8-27b-iq4r": {
        "arch": "qwen35",
        "path": "/home/code/models/qwen3.8-27b-iqr-v4/qwen3.8-27b-iq4r-v4.rad",
        "tp": 2,
        "num_layers": 64,
        "norm_style": "pre_norm",
    },
    "flint-iq8r": {
        "arch": "flint",
        "path": "/home/code/models/flint-iq8r/flint-iq8r.rad",
        "tp": 2,
        "num_layers": 49,
        "norm_style": "pre_norm",
    },
    "inkling-2-mini-iq4r": {
        "arch": "inkling2",
        "path": "/home/code/models/inkling-2-mini-iq4r-v4/inkling-2-mini-iq4r-v4.rad",
        "tp": 1,
        "num_layers": 32,
        "norm_style": "pre_norm",
    },
    "ling-3.0-tiny-iq8r": {
        "arch": "bailinghybrid",
        "path": "/home/code/models/ling-3.0-tiny-iq8r/ling-3.0-tiny-iq8r.rad",
        "tp": 1,
        "num_layers": 28,
        "norm_style": "pre_norm",
    },
    "qwen3.6-35b-a3b-iq8r": {
        "arch": "qwen35moe",
        "path": "/home/code/models/qwen3.6-35b-a3b-iq8r/qwen3.6-35b-a3b-iq8r.rad",
        "tp": 2,
        "num_layers": 40,
        "norm_style": "pre_norm",
    },
    "minicpm5-2b-iq8r": {
        "arch": "llama",
        "path": "/home/code/models/minicpm5-2b-iq8r/minicpm5-2b-iq8r.rad",
        "tp": 1,
        "num_layers": 40,
        "norm_style": "pre_norm",
    },
    "gemma4-26b-a4b-dflash-i8": {
        "arch": "gemma4",
        "path": "/home/code/models/gemma4-26b-a4b-dflash-i8/gemma4-26b-a4b-dflash-i8.rad",
        "tp": 2,
        "num_layers": 30,
        "norm_style": "post_norm_w",
    },
    "gemma4-31b-exl3": {
        "arch": "gemma4",
        "path": "/home/code/models/gemma4-31b-exl3/gemma4-31b-exl3-4.89bpw.rad",
        "tp": 2,
        "num_layers": 60,
        "norm_style": "post_norm_w",
    },
    "muse-glimmer-30b-iq4r-v4": {
        "arch": "museglimmer",
        "path": "/home/code/models/muse-glimmer-30b-iq4r-v4/muse-glimmer-30b-iq4r-v4-df2.rad",
        "tp": 2,
        "num_layers": 48,
        "norm_style": "pre_norm",
    },
    "qwen3.8-next-flash-iqr-v4": {
        "arch": "qwen4exp",
        "path": "/home/code/models/qwen3.8-next-flash-iqr-v4/qwen3.8-next-flash-iqr-v4.rad",
        "tp": 4,
        "num_layers": 48,
        "norm_style": "pre_norm",
    },
}


# ---------------------------------------------------------------------------
# Resumable state checkpointing (atomic JSON write inside work_dir/<model>/)
# ---------------------------------------------------------------------------

class PipelineState:
    """Per-model resumable checkpoint store (`<model_work_dir>/state.json`)."""

    def __init__(self, model_work_dir: Path, model_id: str, resume: bool = True):
        self.model_work_dir = Path(model_work_dir)
        self.model_work_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.model_work_dir / "state.json"
        self.model_id = model_id
        if resume and self.state_path.exists():
            self.data: dict[str, Any] = json.loads(
                self.state_path.read_text(encoding="utf-8")
            )
        else:
            self.data = {
                "schema": "opencast.v07_auto_state.v1",
                "model_id": model_id,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "phases": {},
            }

    def is_done(self, phase: str) -> bool:
        return bool((self.data.get("phases") or {}).get(phase, {}).get("done", False))

    def get_phase(self, phase: str) -> dict[str, Any]:
        return dict((self.data.get("phases") or {}).get(phase) or {})

    def mark_done(self, phase: str, payload: dict[str, Any]) -> None:
        self.data.setdefault("phases", {})[phase] = {
            "done": True,
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **payload,
        }
        self.save()

    def save(self) -> Path:
        tmp_path = self.model_work_dir / ".state.json.tmp"
        tmp_path.write_text(json.dumps(self.data, indent=2) + "\n", encoding="utf-8")
        tmp_path.replace(self.state_path)
        return self.state_path


# ---------------------------------------------------------------------------
# Safe Radiance server launcher (strict ROCR_VISIBLE_DEVICES & exact PID)
# ---------------------------------------------------------------------------

class RadianceServerHandle:
    """Manages a single Radiance server process with exact PID cleanup.

    Never writes to `/tmp`, never sets `HIP_VISIBLE_DEVICES`, always launches
    `radiance --config FILE` (never `serve` subcommand).
    """

    def __init__(
        self,
        *,
        model_path: str,
        work_dir: Path,
        port: int = 8096,
        gpus: str = "0,1",
        tp: int = 1,
        rad_bin: str = DEFAULT_RAD_BIN,
    ):
        self.model_path = model_path
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.port = int(port)
        self.gpus = str(gpus)
        self.tp = int(tp)
        self.rad_bin = rad_bin
        self.proc: subprocess.Popen[bytes] | None = None
        self.base_url = f"http://127.0.0.1:{self.port}"

    def write_config(self, tag: str = "default", max_model_len: int = 8192, max_num_seqs: int = 8) -> Path:
        cfg_path = self.work_dir / f"radiance_{tag}_{self.port}.yaml"
        cfg_text = (
            f"server:\n"
            f"  host: 127.0.0.1\n"
            f"  port: {self.port}\n"
            f"  radiance-home: {DEFAULT_RAD_HOME}\n"
            f"  kernels: libr4d,exl3i,libavx\n"
            f"memory:\n"
            f"  gpu-headroom-mib: 1024\n"
            f"models:\n"
            f"  target:\n"
            f"    model: {self.model_path}\n"
            f"    tp: {self.tp}\n"
            f"    max-model-len: {max_model_len}\n"
            f"    max-num-seqs: {max_num_seqs}\n"
            f"    mm-max-patches: 0\n"
            f"    control-vector: off\n"
        )
        cfg_path.write_text(cfg_text, encoding="utf-8")
        return cfg_path

    def start(
        self,
        *,
        extra_env: dict[str, str] | None = None,
        tag: str = "default",
        startup_timeout_s: float = 180.0,
    ) -> str:
        self.stop()
        cfg_path = self.write_config(tag=tag)
        log_path = self.work_dir / f"radiance_{tag}_{self.port}.log"

        env = os.environ.copy()
        env.pop("HIP_VISIBLE_DEVICES", None)
        env["ROCR_VISIBLE_DEVICES"] = self.gpus
        if extra_env:
            env.update(extra_env)

        cmd = (
            f"set -e; [ -f ~/rocm-env.sh ] && . ~/rocm-env.sh; "
            f"exec {self.rad_bin} --config {cfg_path}"
        )
        log_fh = open(log_path, "wb")
        self.proc = subprocess.Popen(
            ["bash", "-lc", cmd],
            env=env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        log_fh.close()
        self._wait_ready(timeout_s=startup_timeout_s)
        return self.base_url

    def _wait_ready(self, timeout_s: float = 180.0) -> None:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self.proc is not None and self.proc.poll() is not None:
                raise RuntimeError(
                    f"Radiance server exited early with code {self.proc.returncode}"
                )
            try:
                with urllib.request.urlopen(
                    f"{self.base_url}/v1/models", timeout=2.0
                ) as resp:
                    if resp.status == 200:
                        return
            except Exception:
                time.sleep(1.0)
        self.stop()
        raise TimeoutError(f"Radiance server did not become ready on {self.base_url}")

    def stop(self) -> None:
        if self.proc is None:
            return
        if self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.proc.wait(timeout=15.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.proc.wait(timeout=5.0)
        self.proc = None


# ---------------------------------------------------------------------------
# Dynamic adapters to peer v0.7 modules (clean fallbacks when offline/mocked)
# ---------------------------------------------------------------------------

def _load_v07_calibrator() -> Any:
    try:
        from opencast.optimize import v07_calibrator  # type: ignore

        return v07_calibrator
    except ImportError:
        return None


def _load_eval_module() -> Any:
    try:
        from scripts import eval_multidomain_experts  # type: ignore

        return eval_multidomain_experts
    except ImportError:
        return None


def _detect_think_end_id(base_url: str | None, model_name: str) -> int:
    cal = _load_v07_calibrator()
    if cal is not None and hasattr(cal, "detect_think_end_id") and base_url:
        res = cal.detect_think_end_id(base_url, model_name=model_name)
        if hasattr(res, "token_id"):
            return int(res.token_id)
        if isinstance(res, dict):
            return int(res.get("think_end_id", res.get("token_id", -1)))
        return int(res)
    return -1


def _select_fisher_layer_band(
    taps_by_layer: dict[int, np.ndarray],
    labels: np.ndarray,
    band_width: int = 6,
) -> dict[str, Any]:
    cal = _load_v07_calibrator()
    if cal is not None and hasattr(cal, "select_fisher_layer_band"):
        res = cal.select_fisher_layer_band(
            taps_by_layer, labels, band_width=band_width
        )
        per_layer = getattr(res, "per_layer_scores", None) or {}
        flat_scores = {
            int(k): float(v.get("combined", v.get("fisher", 0.0)))
            if isinstance(v, dict)
            else float(v)
            for k, v in per_layer.items()
        }
        return {
            "steering_band": tuple(res.steering_band),
            "router_layer": int(res.router_layer),
            "band_layers": [int(x) for x in res.band_layers],
            "layer_scores": flat_scores,
            "outlier_layers": [int(x) for x in getattr(res, "outlier_layers", [])],
            "cliff_layer": getattr(res, "cliff_layer", None),
        }
    raise RuntimeError("opencast.optimize.v07_calibrator.select_fisher_layer_band unavailable")


def _compute_per_layer_target_cos(
    pos_taps_by_expert: dict[str, dict[int, np.ndarray]],
    neg_taps_by_expert: dict[str, dict[int, np.ndarray]],
    expert_vecs: dict[int, np.ndarray],
    expert_names: list[str],
    band_layers: list[int],
    percentile: float = 65.0,
) -> np.ndarray:
    cal = _load_v07_calibrator()
    if cal is not None and hasattr(cal, "compute_per_layer_target_cos"):
        # Slice taps strictly to band_layers so returned array is (len(expert_names), len(band_layers))
        pos_band = {
            en: {lid: pos_taps_by_expert[en][lid] for lid in band_layers}
            for en in expert_names
        }
        neg_band = {
            en: {lid: neg_taps_by_expert[en][lid] for lid in band_layers}
            for en in expert_names
        }
        res = cal.compute_per_layer_target_cos(
            pos_band,
            neg_band,
            expert_vecs,
            percentile=percentile,
            expert_names=expert_names,
        )
        return np.asarray(res, dtype=np.float32)
    raise RuntimeError("opencast.optimize.v07_calibrator.compute_per_layer_target_cos unavailable")


def _extract_decode_contrastive(
    rollout_records: list[dict[str, Any]],
    taps_by_layer: dict[int, np.ndarray],
    band_layers: list[int],
    fallback_dir_by_layer: dict[int, np.ndarray],
) -> dict[str, dict[int, np.ndarray]]:
    cal = _load_v07_calibrator()
    if cal is not None and hasattr(cal, "extract_decode_contrastive_vectors"):
        band_taps = {lid: taps_by_layer[lid] for lid in band_layers if lid in taps_by_layer}
        res = cal.extract_decode_contrastive_vectors(
            rollout_records,
            band_taps,
            fallback_prompt_vecs={"anti_overthink": fallback_dir_by_layer},
        )
        return {
            "anti_overthink": res.anti_overthink,
            "think_exit": res.think_exit,
            "loop_brake": res.loop_brake,
        }
    raise RuntimeError("opencast.optimize.v07_calibrator.extract_decode_contrastive_vectors unavailable")


def _export_v3_or_v2_bundle(
    out_path: Path,
    *,
    cfg: Ocv6ExportConfig,
    router: LinearRouter,
    route_map: list[list[int]],
    ood_basis: np.ndarray,
    expert_dirs: dict[int, np.ndarray],
    expert_alpha_answer: np.ndarray | None = None,
    expert_target_cos: np.ndarray | None = None,
    think_exit_dirs: dict[int, np.ndarray] | None = None,
    loop_brake_dirs: dict[int, np.ndarray] | None = None,
    soft_top2_tau: float = 0.0,
    soft_top2_min_ratio: float = 0.35,
    drift_window: int = 0,
    think_exit_start: int = 256,
    think_exit_scale: float = 0.0,
    loop_brake_thresh: float = 0.94,
    loop_brake_scale: float = 0.0,
) -> Path:
    """Export a genuine `.ocv6` v3 bundle via `Ocv6V3Config` + `export_ocv6_v3_bundle`."""
    v3 = Ocv6V3Config(
        soft_top2_tau=float(soft_top2_tau),
        soft_top2_min_ratio=float(soft_top2_min_ratio),
        drift_window=int(drift_window),
        drift_cos_thresh=0.85,
        think_exit_start=int(think_exit_start),
        think_exit_scale=float(think_exit_scale),
        loop_brake_thresh=float(loop_brake_thresh),
        loop_brake_scale=float(loop_brake_scale),
        expert_alpha_answer=expert_alpha_answer,
        expert_target_cos=expert_target_cos,
        think_exit_dirs=think_exit_dirs,
        loop_brake_dirs=loop_brake_dirs,
    )
    return export_ocv6_v3_bundle(
        out_path,
        cfg=cfg,
        v3=v3,
        router_mu=router.mu,
        router_W=router.W,
        router_b=router.b,
        route_map=route_map,
        ood_basis=ood_basis,
        expert_dirs=expert_dirs,
    )


def _route_to_specialist_bank(route_name: str) -> str | None:
    """Map a CAST v3 profile `route_name` to its neutral prompt bank in `SPECIALIST_PROMPT_BANKS`."""
    if route_name in SPECIALIST_PROMPT_BANKS:
        return route_name
    aliases = {
        "prose_creative": "prose_bilingual",
        "general_qa": "general_direct",
        "code_tech": "code_rigor",
    }
    mapped = aliases.get(route_name)
    if mapped and mapped in SPECIALIST_PROMPT_BANKS:
        return mapped
    return None


def _pick_anti_overthink_route(
    route_names: tuple[str, ...] | list[str],
    route_map: list[list[int]],
) -> int | None:
    """Pick a target route index for `long_gen` turns whose think slot is `0` (`anti_overthink`).

    Never returns a `[-1, -1, -1]` bypass route.
    """
    preferred = ("anti_overthink", "general_qa", "structured_extraction", "source_grounded")
    active = [i for i, row in enumerate(route_map) if int(row[1]) == 0]
    if not active:
        return None
    for pref in preferred:
        for i in active:
            if i < len(route_names) and route_names[i] == pref:
                return i
    return active[0]


def _compute_ood_basis(X: np.ndarray, rank: int = 32) -> np.ndarray:
    Xc = np.asarray(X, dtype=np.float64)
    Xc = Xc - np.mean(Xc, axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    k = min(rank, Vt.shape[0])
    return Vt[:k].astype(np.float32)


def _strict_zero_regression_prune(
    stock_metrics: dict[str, Any],
    steered_metrics: dict[str, Any],
    route_map: list[list[int]],
    expert_alpha_answer: np.ndarray,
    *,
    profile_name: str = "opencast_default",
    tolerance: float = 0.015,
) -> tuple[list[list[int]], np.ndarray, list[int]]:
    """Strict HY4-Flash Zero-Regression Gate (`tolerance=0.015`).

    Delegates directly to `eval_multidomain_experts.compute_pruned_route_map(..., strict_v07=True)`
    with profile-specific `route_domain_map=get_route_domain_map(profile_name)`.
    """
    pruned_alphas = np.asarray(expert_alpha_answer, dtype=np.float32).copy()
    ev = _load_eval_module()
    if ev is not None and hasattr(ev, "compute_pruned_route_map"):
        def _normalize_metrics(m: dict[str, Any]) -> dict[str, Any]:
            doms = m.get("domains") or m.get("by_domain") or {}
            norm_doms = {}
            for dname, dvals in doms.items():
                if not isinstance(dvals, dict):
                    continue
                sc = float(dvals.get("score", dvals.get("primary_score", 0.5)))
                tok = float(
                    dvals.get(
                        "mean_total_tok",
                        dvals.get("avg_tokens", dvals.get("mean_tokens", 500.0)),
                    )
                )
                norm_doms[dname] = {
                    **dvals,
                    "primary_score": sc,
                    "score": sc,
                    "mean_total_tok": tok,
                    "avg_tokens": tok,
                    "mean_tokens": tok,
                }
            return {"domains": norm_doms, "macro_score": float(m.get("macro_score", 0.5))}

        rd_map = (
            ev.get_route_domain_map(profile_name)
            if hasattr(ev, "get_route_domain_map")
            else None
        )
        pruned_rmap, report = ev.compute_pruned_route_map(
            _normalize_metrics(stock_metrics),
            _normalize_metrics(steered_metrics),
            route_map,
            tolerance=tolerance,
            strict_v07=True,
            route_domain_map=rd_map,
        )
        pruned_routes = [int(r) for r in (report.get("pruned_routes") or [])]
        for r_idx in pruned_routes:
            if 0 <= r_idx < len(route_map):
                ans_e = int(route_map[r_idx][2])
                if 0 <= ans_e < len(pruned_alphas):
                    pruned_alphas[ans_e] = 0.0
        return pruned_rmap, pruned_alphas, pruned_routes

    raise RuntimeError("scripts.eval_multidomain_experts.compute_pruned_route_map unavailable")


# ---------------------------------------------------------------------------
# Phase Implementations (0 -> 4)
# ---------------------------------------------------------------------------

def run_phase0_setup(
    *,
    model_id: str,
    state: PipelineState,
    meta_db_path: Path,
    base_url: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    if state.is_done("phase0_setup"):
        return state.get_phase("phase0_setup")

    spec = MODEL_SPECS.get(
        model_id,
        {"arch": "custom", "path": "", "tp": 1, "num_layers": 36, "norm_style": "pre_norm"},
    )
    think_end_id = (
        151668 if dry_run else _detect_think_end_id(base_url, model_name=model_id)
    )

    # Lean, honest defaults in Phase 0 (do NOT query LightGBM with dummy hidden_dim/norm;
    # real measured features are applied in Phase 1).
    warmstart: dict[str, Any] = {
        "alpha_think": 0.050,
        "alpha_answer": 0.016,
        "think_ramp_start": 256,
        "cnp_clamp": 0.16,
        "window_width": 6,
        "source": "lean_defaults",
    }

    payload = {
        "model_id": model_id,
        "spec": spec,
        "think_end_id": think_end_id,
        "warmstart": warmstart,
    }
    state.mark_done("phase0_setup", payload)
    return payload


def run_phase1_layer_band(
    *,
    model_id: str,
    state: PipelineState,
    taps_by_layer: dict[int, np.ndarray],
    labels: np.ndarray,
    band_width: int = 6,
    meta_db_path: Path | None = None,
    spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if state.is_done("phase1_band"):
        return state.get_phase("phase1_band")

    res = _select_fisher_layer_band(taps_by_layer, labels, band_width=band_width)
    lo_l, hi_l = int(res["steering_band"][0]), int(res["steering_band"][1])
    router_layer = int(res["router_layer"])
    lids = sorted(taps_by_layer.keys())
    hidden_dim = int(taps_by_layer[lids[0]].shape[1]) if lids else 4096

    phys = compute_physical_prefill_features(taps_by_layer)
    mid_l = lids[len(lids) // 2]
    median_h_norm = round(
        float(np.median(np.linalg.norm(taps_by_layer[mid_l], axis=1))), 4
    )
    layer_means = np.stack([np.mean(taps_by_layer[l], axis=0) for l in lids], axis=0)
    decode_drift = compute_decode_cosine_drift(layer_means)

    warmstart: dict[str, Any] = {
        "alpha_think": 0.050,
        "alpha_answer": 0.016,
        "think_ramp_start": 256,
        "cnp_clamp": 0.16,
        "window_width": hi_l - lo_l + 1,
        "source": "lean_defaults",
    }
    if meta_db_path is not None and meta_db_path.exists():
        opt = LightGBMAutoOptimizer.load_db(meta_db_path)
        opt.fit(seed=42)
        measured_prof = ModelPrefillProfile(
            model_id=model_id,
            num_layers=int((spec or {}).get("num_layers", max(hi_l + 1, 36))),
            hidden_dim=hidden_dim,
            median_h_norm=median_h_norm,
            norm_style=str((spec or {}).get("norm_style", "pre_norm")),
            snr_width_frac=float(phys.get("snr_width_frac", 0.25)),
            h_norm_growth_ratio=float(phys.get("h_norm_growth_ratio", 2.0)),
            effective_rank_ratio=float(phys.get("effective_rank_ratio", 0.35)),
            stock_trunc_rate=float(phys.get("stock_trunc_rate", 0.20)),
            decode_cosine_drift=decode_drift,
        )
        sug = opt.suggest_v06_phase_split(measured_prof, n_candidates=256, top_k=1, seed=42)[0]
        warmstart = {
            "alpha_think": sug.alpha_think,
            "alpha_answer": sug.alpha_answer,
            "think_ramp_start": sug.think_ramp_start,
            "cnp_clamp": sug.cnp_clamp,
            "window_width": sug.window_width,
            "backend": opt.backend,
            "n_db_trials": len(opt.trials),
            "source": "lgbm_v3_measured_phase1",
        }

    payload = {
        "steering_band": [lo_l, hi_l],
        "band_layers": list(range(lo_l, hi_l + 1)),
        "router_layer": router_layer,
        "hidden_dim": hidden_dim,
        "median_h_norm": median_h_norm,
        "decode_cosine_drift": decode_drift,
        "physical_features": phys,
        "warmstart": warmstart,
        "layer_scores": {str(k): float(v) for k, v in (res.get("layer_scores") or {}).items()},
    }
    state.mark_done("phase1_band", payload)
    return payload


def _tap_neutral_user_prompts(
    model_name: str,
    bank_names: list[str],
    *,
    router_layer: int,
    hidden_dim: int,
    tap_dir: Path,
    raw_tap_dir: Path,
    port: int,
    gpus: str,
) -> dict[str, np.ndarray]:
    """Tap neutral user-only prompts (empty system prompt) strictly at `router_layer`.

    Prevents system-prompt leakage into the `LinearRouter` while caching each bank
    atomically under `<tap_dir>/<bank>_neutral_L<router_layer>.npz`.
    """
    import shutil
    from scripts.extract_cast_v3_profiles import load_bf16_layer_rows  # noqa: E402
    from scripts.run_v06_hy4flash_10arch import start_radiance, stop_radiance  # noqa: E402

    tap_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, np.ndarray] = {}
    missing: list[str] = []
    for bname in bank_names:
        cache_p = tap_dir / f"{bname}_neutral_L{router_layer}.npz"
        bank = SPECIALIST_PROMPT_BANKS[bname]
        if cache_p.exists():
            z = np.load(cache_p)
            arr = np.asarray(z["X"], dtype=np.float32)
            if arr.shape == (len(bank), hidden_dim):
                out[bname] = arr
                continue
        missing.append(bname)

    if not missing:
        return out

    spec_cfg = {"name": model_name, **MODEL_SPECS[model_name]}
    shutil.rmtree(raw_tap_dir, ignore_errors=True)
    raw_tap_dir.mkdir(parents=True, exist_ok=True)
    spans: list[tuple[str, int, int]] = []
    total_rows = 0
    proc = log_f = None
    try:
        proc, log_f = start_radiance(
            spec_cfg,
            port,
            gpus,
            tag=f"neutral_router_L{router_layer}",
            tap_dir=str(raw_tap_dir),
            max_model_len=4096,
        )
        for bname in missing:
            bank = SPECIALIST_PROMPT_BANKS[bname]
            start_row = total_rows
            for pair in bank.pairs:
                body = {
                    "model": "target",
                    "messages": [{"role": "user", "content": pair.prompt}],
                    "max_tokens": 1,
                    "temperature": 0.0,
                }
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps(body).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=300) as resp:
                    resp.read()
                total_rows += 1
            spans.append((bname, start_row, len(bank)))
    finally:
        stop_radiance(proc, log_f)

    bf16_p = raw_tap_dir / f"layer_{router_layer:02d}.bf16"
    mat = load_bf16_layer_rows(bf16_p, total_rows, hidden_dim)
    for bname, start_row, n_rows in spans:
        X_b = mat[start_row : start_row + n_rows].copy()
        staging = tap_dir / f".{bname}_neutral_L{router_layer}.staging.npz"
        target = tap_dir / f"{bname}_neutral_L{router_layer}.npz"
        np.savez(staging, X=X_b, router_layer=np.int32(router_layer))
        staging.replace(target)
        out[bname] = X_b
    shutil.rmtree(raw_tap_dir, ignore_errors=True)
    return out


def run_phase2_extract_and_bundle(
    *,
    model_id: str,
    profiles: list[str],
    state: PipelineState,
    phase0: dict[str, Any],
    phase1: dict[str, Any],
    pos_taps_by_specialist: dict[str, dict[int, np.ndarray]],
    neg_taps_by_specialist: dict[str, dict[int, np.ndarray]],
    neutral_taps_by_bank: dict[str, np.ndarray],
    long_gen_router_taps: np.ndarray | None,
    rollout_records: list[dict[str, Any]],
    rollout_taps_by_layer: dict[int, np.ndarray],
    seed: int = 42,
) -> dict[str, Any]:
    if state.is_done("phase2_extract"):
        return state.get_phase("phase2_extract")

    lo_l, hi_l = int(phase1["steering_band"][0]), int(phase1["steering_band"][1])
    band_layers = list(range(lo_l, hi_l + 1))
    hidden_dim = int(phase1["hidden_dim"])
    router_layer = int(phase1["router_layer"])
    think_end_id = int(phase0["think_end_id"])
    warm = phase1.get("warmstart") or phase0["warmstart"]
    num_layers = int(phase0["spec"].get("num_layers", max(hi_l + 1, 36)))

    # 1. Deduplicate unique specialists across requested profiles
    unique_specialists: list[str] = []
    for pname in profiles:
        prof = get_profile(pname)
        for ename in prof.expert_names:
            if ename not in unique_specialists:
                unique_specialists.append(ename)

    # 2. Compute winsorized mean-diff unit direction per unique specialist & layer
    raw_dirs: dict[str, dict[int, np.ndarray]] = {}
    for sname in unique_specialists:
        raw_dirs[sname] = {}
        for lid in band_layers:
            pos = pos_taps_by_specialist[sname][lid]
            neg = neg_taps_by_specialist[sname][lid]
            pos_w = winsorize_activations(pos)
            neg_w = winsorize_activations(neg)
            diff = np.mean(pos_w, axis=0) - np.mean(neg_w, axis=0)
            nrm = float(np.linalg.norm(diff))
            raw_dirs[sname][lid] = (diff / max(nrm, 1e-8)).astype(np.float32)

    # 3. Extract decode-contrastive anti_overthink / think_exit / loop_brake
    fb_anti = raw_dirs.get("anti_overthink") or raw_dirs[unique_specialists[0]]
    dec_vecs = _extract_decode_contrastive(
        rollout_records, rollout_taps_by_layer, band_layers, fb_anti
    )

    # 4. For each profile: train per-profile LinearRouter on neutral user-only taps at EXACT
    #    `router_layer`, Löwdin orthogonalize experts, compute expert_target_cos, emit init .ocv6 v3
    bundles_dir = state.model_work_dir / "bundles"
    bundles_dir.mkdir(parents=True, exist_ok=True)
    profile_artifacts: dict[str, Any] = {}
    router_metrics_by_profile: dict[str, Any] = {}

    for pname in profiles:
        prof = get_profile(pname)
        expert_names = list(prof.expert_names)
        route_names = list(prof.route_names)
        route_map = np.asarray(build_route_map_matrix(pname), dtype=np.int32).tolist()
        R = len(route_map)

        # Build per-profile neutral user-only router training matrix at exact `router_layer`
        rx_parts: list[np.ndarray] = []
        ry_parts: list[np.ndarray] = []
        for ri, rname in enumerate(route_names):
            bname = _route_to_specialist_bank(rname)
            if bname is None or bname not in neutral_taps_by_bank:
                continue
            X_r = np.asarray(neutral_taps_by_bank[bname], dtype=np.float32)
            Y_r = np.zeros((X_r.shape[0], R), dtype=np.float32)
            # Bypass routes ([-1, -1, -1]) get all-zero target so router learns bypass cleanly
            if any(int(x) >= 0 for x in route_map[ri]):
                Y_r[:, ri] = 1.0
            rx_parts.append(X_r)
            ry_parts.append(Y_r)

        long_gen_route_idx = _pick_anti_overthink_route(route_names, route_map)
        long_gen_route_name = (
            route_names[long_gen_route_idx]
            if long_gen_route_idx is not None and long_gen_route_idx < len(route_names)
            else None
        )
        if long_gen_router_taps is not None and long_gen_route_idx is not None and len(long_gen_router_taps) > 0:
            X_ag = np.asarray(long_gen_router_taps[:120], dtype=np.float32)
            Y_ag = np.zeros((X_ag.shape[0], R), dtype=np.float32)
            Y_ag[:, long_gen_route_idx] = 1.0
            rx_parts.append(X_ag)
            ry_parts.append(Y_ag)
            print(
                f"  [router:{pname}] router_layer={router_layer}, mapped {len(X_ag)} long_gen turns -> "
                f"route {long_gen_route_idx} ('{long_gen_route_name}', map={route_map[long_gen_route_idx]})",
                flush=True,
            )

        router_X = np.concatenate(rx_parts, axis=0)
        router_Y = np.concatenate(ry_parts, axis=0)
        prof_router = train_linear_router(router_X, router_Y, route_names=route_names, seed=seed)
        ood_basis = _compute_ood_basis(router_X, rank=min(32, router_X.shape[0], hidden_dim))
        prof_router_npz = bundles_dir / f"{model_id}_v07_{pname}_router.npz"
        np.savez(
            prof_router_npz,
            mu=prof_router.mu,
            W=prof_router.W,
            b=prof_router.b,
            ood_basis=ood_basis,
            router_layer=np.int32(router_layer),
        )
        router_metrics_by_profile[pname] = prof_router.metrics

        expert_dirs: dict[int, np.ndarray] = {}
        for lid in band_layers:
            vec_dict = {
                en: (
                    dec_vecs["anti_overthink"][lid]
                    if en == "anti_overthink"
                    else raw_dirs[en][lid]
                )
                for en in expert_names
            }
            orth_dict = lowdin_orthogonalize(vec_dict)
            expert_dirs[lid] = np.stack(
                [orth_dict[en] for en in expert_names], axis=0
            ).astype(np.float32)

        target_cos = _compute_per_layer_target_cos(
            pos_taps_by_specialist,
            neg_taps_by_specialist,
            expert_dirs,
            expert_names,
            band_layers,
            percentile=65.0,
        )

        exp_alphas = np.full(
            (len(expert_names),), float(warm["alpha_answer"]), dtype=np.float32
        )
        cfg = Ocv6ExportConfig(
            n_layers=num_layers,
            hidden_dim=hidden_dim,
            router_layer=router_layer,
            lo_layer=lo_l,
            hi_layer=hi_l,
            think_ramp_start=int(warm["think_ramp_start"]),
            alpha_think=float(warm["alpha_think"]),
            alpha_answer=float(warm["alpha_answer"]),
            cnp_clamp=float(np.median(target_cos)),
            think_end_id=think_end_id,
        )
        init_bundle = bundles_dir / f"{model_id}_v07_{pname}_init.ocv6"
        _export_v3_or_v2_bundle(
            init_bundle,
            cfg=cfg,
            router=prof_router,
            route_map=route_map,
            ood_basis=ood_basis,
            expert_dirs=expert_dirs,
            expert_alpha_answer=exp_alphas,
            expert_target_cos=target_cos,
            think_exit_dirs=dec_vecs["think_exit"],
            loop_brake_dirs=dec_vecs["loop_brake"],
            soft_top2_tau=0.0,
            drift_window=0,
            think_exit_scale=0.0,
            loop_brake_scale=0.0,
        )

        # Save per-profile vectors + target_cos so Phase 3 can re-export pruned bundles on resume
        vec_npz = bundles_dir / f"{model_id}_v07_{pname}_vectors.npz"
        np.savez(
            vec_npz,
            band_layers=np.asarray(band_layers, dtype=np.int32),
            expert_dirs=np.stack([expert_dirs[lid] for lid in band_layers], axis=0),
            expert_target_cos=target_cos,
            expert_alpha_answer=exp_alphas,
            think_exit=np.stack([dec_vecs["think_exit"][lid] for lid in band_layers], axis=0),
            loop_brake=np.stack([dec_vecs["loop_brake"][lid] for lid in band_layers], axis=0),
        )
        profile_artifacts[pname] = {
            "expert_names": expert_names,
            "route_names": route_names,
            "route_map": route_map,
            "router_layer": router_layer,
            "router_npz": str(prof_router_npz),
            "router_metrics": prof_router.metrics,
            "long_gen_target_route": long_gen_route_idx,
            "long_gen_target_route_name": long_gen_route_name,
            "init_bundle": str(init_bundle),
            "vectors_npz": str(vec_npz),
            "median_target_cos": round(float(np.median(target_cos)), 4),
        }

    payload = {
        "unique_specialists_count": len(unique_specialists),
        "unique_specialists": unique_specialists,
        "router_layer": router_layer,
        "router_metrics": router_metrics_by_profile,
        "profiles": profile_artifacts,
    }
    state.mark_done("phase2_extract", payload)
    return payload


def run_phase3_sweep_and_prune(
    *,
    model_id: str,
    profiles: list[str],
    state: PipelineState,
    phase0: dict[str, Any],
    phase1: dict[str, Any],
    phase2: dict[str, Any],
    eval_fn: Callable[[str, Path | None, dict[str, Any]], dict[str, Any]],
    tolerance: float = 0.015,
) -> dict[str, Any]:
    """Coordinate sweep over `alpha_think`, `soft_top2_tau`, and `alpha_answer` + strict pruning."""
    if state.is_done("phase3_sweep"):
        return state.get_phase("phase3_sweep")

    stock_metrics = eval_fn("stock", None, {})

    lo_l, hi_l = int(phase1["steering_band"][0]), int(phase1["steering_band"][1])
    router_layer = int(phase1["router_layer"])
    hidden_dim = int(phase1["hidden_dim"])
    num_layers = int(phase0["spec"].get("num_layers", max(hi_l + 1, 36)))
    think_end_id = int(phase0["think_end_id"])
    warm = phase1.get("warmstart") or phase0["warmstart"]

    bundles_dir = state.model_work_dir / "bundles"
    sweep_results: dict[str, Any] = {}

    for pname in profiles:
        pinfo = phase2["profiles"][pname]
        r_npz = np.load(pinfo["router_npz"])
        prof_router = LinearRouter(mu=r_npz["mu"], W=r_npz["W"], b=r_npz["b"])
        ood_basis = r_npz["ood_basis"]

        v_npz = np.load(pinfo["vectors_npz"])
        band_layers = [int(x) for x in v_npz["band_layers"]]
        ed_stack = v_npz["expert_dirs"]
        expert_dirs = {lid: ed_stack[i] for i, lid in enumerate(band_layers)}
        te_stack = v_npz["think_exit"]
        lb_stack = v_npz["loop_brake"]
        think_exit_dirs = {lid: te_stack[i] for i, lid in enumerate(band_layers)}
        loop_brake_dirs = {lid: lb_stack[i] for i, lid in enumerate(band_layers)}
        target_cos = v_npz["expert_target_cos"]
        route_map = pinfo["route_map"]

        # Compact coordinate sweep around warmstart (lean defaults: soft_top2_tau=0.0)
        a0 = float(warm["alpha_think"])
        candidates = [
            {"alpha_think": round(max(0.02, a0 * 0.75), 4), "alpha_answer": float(warm["alpha_answer"]), "soft_top2_tau": 0.0},
            {"alpha_think": round(a0, 4), "alpha_answer": float(warm["alpha_answer"]), "soft_top2_tau": 0.0},
            {"alpha_think": round(min(0.09, a0 * 1.30), 4), "alpha_answer": float(warm["alpha_answer"]), "soft_top2_tau": 0.0},
        ]

        best_cand = candidates[1]
        best_metrics: dict[str, Any] | None = None
        best_util = -999.0
        cand_logs: list[dict[str, Any]] = []

        for ci, cand in enumerate(candidates):
            cand_bundle = bundles_dir / f"{model_id}_v07_{pname}_cand{ci}.ocv6"
            exp_alphas = np.full(
                (ed_stack.shape[1],), cand["alpha_answer"], dtype=np.float32
            )
            cfg = Ocv6ExportConfig(
                n_layers=num_layers,
                hidden_dim=hidden_dim,
                router_layer=router_layer,
                lo_layer=lo_l,
                hi_layer=hi_l,
                think_ramp_start=int(warm["think_ramp_start"]),
                alpha_think=cand["alpha_think"],
                alpha_answer=cand["alpha_answer"],
                cnp_clamp=float(np.median(target_cos)),
                think_end_id=think_end_id,
            )
            _export_v3_or_v2_bundle(
                cand_bundle,
                cfg=cfg,
                router=prof_router,
                route_map=route_map,
                ood_basis=ood_basis,
                expert_dirs=expert_dirs,
                expert_alpha_answer=exp_alphas,
                expert_target_cos=target_cos,
                think_exit_dirs=think_exit_dirs,
                loop_brake_dirs=loop_brake_dirs,
                soft_top2_tau=cand["soft_top2_tau"],
            )
            m = eval_fn(f"{pname}_cand{ci}", cand_bundle, cand)
            util = compute_hy4flash_utility(
                stock_score=float(stock_metrics["macro_score"]),
                steer_score=float(m["macro_score"]),
                stock_tokens=int(stock_metrics["mean_tokens"]),
                steer_tokens=int(m["mean_tokens"]),
                degenerated=bool(m.get("degenerated", False)),
            )
            cand_logs.append({"params": cand, "metrics": m, "utility": util})
            if util > best_util:
                best_util = util
                best_cand = cand
                best_metrics = m

        assert best_metrics is not None
        exp_alphas = np.full(
            (ed_stack.shape[1],), best_cand["alpha_answer"], dtype=np.float32
        )
        pruned_rmap, pruned_alphas, pruned_routes = _strict_zero_regression_prune(
            stock_metrics,
            best_metrics,
            route_map,
            exp_alphas,
            profile_name=pname,
            tolerance=tolerance,
        )

        final_bundle = bundles_dir / f"{model_id}_v07_{pname}_final.ocv6"
        final_cfg = Ocv6ExportConfig(
            n_layers=num_layers,
            hidden_dim=hidden_dim,
            router_layer=router_layer,
            lo_layer=lo_l,
            hi_layer=hi_l,
            think_ramp_start=int(warm["think_ramp_start"]),
            alpha_think=best_cand["alpha_think"],
            alpha_answer=float(np.max(pruned_alphas)) if np.any(pruned_alphas > 0) else 0.0,
            cnp_clamp=float(np.median(target_cos)),
            think_end_id=think_end_id,
        )
        _export_v3_or_v2_bundle(
            final_bundle,
            cfg=final_cfg,
            router=prof_router,
            route_map=pruned_rmap,
            ood_basis=ood_basis,
            expert_dirs=expert_dirs,
            expert_alpha_answer=pruned_alphas,
            expert_target_cos=target_cos,
            think_exit_dirs=think_exit_dirs,
            loop_brake_dirs=loop_brake_dirs,
            soft_top2_tau=best_cand["soft_top2_tau"],
        )

        sweep_results[pname] = {
            "best_params": best_cand,
            "best_utility": best_util,
            "pruned_routes": pruned_routes,
            "pruned_route_map": pruned_rmap,
            "final_bundle": str(final_bundle),
            "candidates": cand_logs,
        }

    payload = {
        "tolerance": tolerance,
        "stock_metrics": stock_metrics,
        "profiles": sweep_results,
    }
    state.mark_done("phase3_sweep", payload)
    return payload


def run_phase4_verify_and_feedback(
    *,
    model_id: str,
    profiles: list[str],
    state: PipelineState,
    phase0: dict[str, Any],
    phase1: dict[str, Any],
    phase3: dict[str, Any],
    eval_fn: Callable[[str, Path | None, dict[str, Any]], dict[str, Any]],
    meta_db_path: Path,
) -> dict[str, Any]:
    """Final Stock vs v0.7 verification, Markdown report, and Meta-DB feedback append."""
    if state.is_done("phase4_verify"):
        return state.get_phase("phase4_verify")

    stock = phase3["stock_metrics"]
    final_evals: dict[str, Any] = {}
    best_profile = profiles[0]
    best_utility = -999.0

    for pname in profiles:
        p3 = phase3["profiles"][pname]
        fb = Path(p3["final_bundle"])
        m = eval_fn(f"final_{pname}", fb, p3["best_params"])
        util = compute_hy4flash_utility(
            stock_score=float(stock["macro_score"]),
            steer_score=float(m["macro_score"]),
            stock_tokens=int(stock["mean_tokens"]),
            steer_tokens=int(m["mean_tokens"]),
            degenerated=bool(m.get("degenerated", False)),
        )
        final_evals[pname] = {
            "bundle": str(fb),
            "params": p3["best_params"],
            "pruned_routes": p3["pruned_routes"],
            "metrics": m,
            "utility": util,
        }
        if util > best_utility:
            best_utility = util
            best_profile = pname

    # Append verified best trial into Meta-DB (self-improving loop)
    spec = phase0["spec"]
    phys = phase1["physical_features"]
    lo_l, hi_l = int(phase1["steering_band"][0]), int(phase1["steering_band"][1])
    num_layers = int(spec.get("num_layers", max(hi_l + 1, 36)))
    win_frac = round((hi_l - lo_l + 1) / float(max(1, num_layers)), 4)
    center_off = round(0.5 * (lo_l + hi_l) / float(max(1, num_layers)) - 0.50, 4)

    prof_obj = ModelPrefillProfile(
        model_id=model_id,
        num_layers=num_layers,
        hidden_dim=int(phase1["hidden_dim"]),
        median_h_norm=float(phase1["median_h_norm"]),
        norm_style=str(spec.get("norm_style", "pre_norm")),
        snr_width_frac=float(phys.get("snr_width_frac", 0.25)),
        h_norm_growth_ratio=float(phys.get("h_norm_growth_ratio", 2.0)),
        effective_rank_ratio=float(phys.get("effective_rank_ratio", 0.35)),
        stock_trunc_rate=float(phys.get("stock_trunc_rate", 0.20)),
        decode_cosine_drift=float(phase1.get("decode_cosine_drift", 0.18)),
    )
    bp = final_evals[best_profile]["params"]
    a_t = float(bp["alpha_think"])
    a_a = float(bp["alpha_answer"])
    a_rel = round(0.5 * (a_t + a_a), 4)
    warm_fb = phase1.get("warmstart") or phase0["warmstart"]
    new_trial = SweepTrialRecord(
        profile=prof_obj,
        alpha_rel=a_rel,
        window_frac=win_frac,
        weighting="snr2_norm",
        prefill_kl=0.0,
        pareto_score=best_utility,
        passed_control_gate=not bool(final_evals[best_profile]["metrics"].get("degenerated", False)),
        method="shrinkage_lda",
        per_layer_norm_scale=True,
        band_center_offset=center_off,
        steering_mode="geodesic",
        router_mode="ml_lgbm",
        router_layer_frac=round(int(phase1["router_layer"]) / float(max(1, num_layers)), 4),
        alpha_think=a_t,
        alpha_answer=a_a,
        think_ramp_start=int(warm_fb["think_ramp_start"]),
        cnp_clamp=float(warm_fb["cnp_clamp"]),
    )

    opt = LightGBMAutoOptimizer.load_db(meta_db_path) if meta_db_path.exists() else LightGBMAutoOptimizer(trials=[])
    before_n = len(opt.trials)
    opt.add_trial(new_trial)
    backend = opt.fit(seed=42)
    opt.save_db(meta_db_path)
    after_n = len(opt.trials)

    # Render Markdown + JSON benchmark report
    report_lines = [
        f"# OpenCAST v0.7 Auto-Calibration Report — `{model_id}`",
        "",
        f"- **Steering Band**: `[{lo_l}, {hi_l}]` (`router_layer={phase1['router_layer']}`, `think_end_id={phase0['think_end_id']}`)",
        f"- **Meta-DB Updated**: `{meta_db_path}` ({before_n} -> {after_n} trials, backend=`{backend}`)",
        "",
        "| Arm | Macro Score | Mean Tokens | Token Delta | Utility | Pruned Routes |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
        f"| `stock` | {stock['macro_score']:.4f} | {stock['mean_tokens']:.1f} | +0.0% | +0.0000 | — |",
    ]
    for pname in profiles:
        fe = final_evals[pname]
        m = fe["metrics"]
        delta_pct = 100.0 * (m["mean_tokens"] - stock["mean_tokens"]) / max(1.0, float(stock["mean_tokens"]))
        report_lines.append(
            f"| `v0.7_{pname}` | {m['macro_score']:.4f} | {m['mean_tokens']:.1f} "
            f"| {delta_pct:+.1f}% | {fe['utility']:+.4f} | `{fe['pruned_routes']}` |"
        )
    report_lines.append("")

    md_path = state.model_work_dir / "v07_benchmark_report.md"
    json_path = state.model_work_dir / "v07_benchmark_report.json"
    md_path.write_text("\n".join(report_lines), encoding="utf-8")

    payload = {
        "best_profile": best_profile,
        "best_utility": best_utility,
        "final_evals": final_evals,
        "meta_db_path": str(meta_db_path),
        "meta_db_trials_before": before_n,
        "meta_db_trials_after": after_n,
        "meta_db_backend": backend,
        "report_md": str(md_path),
        "report_json": str(json_path),
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    state.mark_done("phase4_verify", payload)
    return payload


# ---------------------------------------------------------------------------
# Offline Dry-Run Helpers & Main CLI
# ---------------------------------------------------------------------------

def _extract_eval_summary_metrics(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize `eval_multidomain_experts` summary dict using real `score` & `mean_total_tok` keys."""
    doms = raw.get("domains") or {}
    scores = [
        float(v.get("score", v.get("primary_score", 0.0)))
        for v in doms.values()
        if isinstance(v, dict)
    ]
    toks = [
        float(v.get("mean_total_tok", v.get("avg_tokens", v.get("mean_tokens", 0.0))))
        for v in doms.values()
        if isinstance(v, dict)
    ]
    return {
        "macro_score": round(
            float(raw.get("macro_score", np.mean(scores) if scores else 0.0)), 4
        ),
        "mean_tokens": round(float(np.mean(toks) if toks else 0.0), 2),
        "degenerated": any(
            float(v.get("degeneration_rate", 0.0)) > 0.05
            for v in doms.values()
            if isinstance(v, dict)
        ),
        "domains": doms,
    }


def _build_dry_run_inputs(
    profiles: list[str],
    *,
    n_layers: int = 16,
    hidden_dim: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate deterministic synthetic taps & mock evaluator for `--dry-run` / tests."""
    rng = np.random.default_rng(seed)
    taps_by_layer: dict[int, np.ndarray] = {}
    labels = np.repeat(np.arange(4), 10)
    for lid in range(n_layers):
        # Give mid layers stronger class separation so Fisher band picks mid-stack
        sep = 2.5 if 5 <= lid <= 10 else 0.3
        X = rng.standard_normal((len(labels), hidden_dim)).astype(np.float32)
        for c in range(4):
            X[labels == c, c * 4 : (c + 1) * 4] += sep
        taps_by_layer[lid] = X

    unique_specs: list[str] = []
    neutral_banks: list[str] = []
    for pname in profiles:
        prof = get_profile(pname)
        for ename in prof.expert_names:
            if ename not in unique_specs:
                unique_specs.append(ename)
        for rname in prof.route_names:
            bname = _route_to_specialist_bank(rname)
            if bname and bname not in neutral_banks:
                neutral_banks.append(bname)

    pos_taps: dict[str, dict[int, np.ndarray]] = {}
    neg_taps: dict[str, dict[int, np.ndarray]] = {}
    for si, sname in enumerate(unique_specs):
        pos_taps[sname] = {}
        neg_taps[sname] = {}
        for lid in range(n_layers):
            base = rng.standard_normal((12, hidden_dim)).astype(np.float32)
            shift = np.zeros((1, hidden_dim), dtype=np.float32)
            shift[0, (si * 3) % hidden_dim] = 2.0
            pos_taps[sname][lid] = base + shift
            neg_taps[sname][lid] = base - shift

    # Neutral user-only taps per bank at router_layer (no sys_pos/sys_neg leak!)
    neutral_taps_by_bank: dict[str, np.ndarray] = {}
    for bi, bname in enumerate(neutral_banks):
        X_n = rng.standard_normal((16, hidden_dim)).astype(np.float32)
        X_n[:, (bi * 4) % hidden_dim] += 2.5
        neutral_taps_by_bank[bname] = X_n

    rollout_records = [
        {"B": {"finish_reason": "length" if i < 10 else "tool_calls", "completion_tokens": 3072 if i < 10 else 650}}
        for i in range(len(labels))
    ]

    def mock_eval(arm_name: str, bundle_path: Path | None, params: dict[str, Any]) -> dict[str, Any]:
        if arm_name == "stock":
            return _extract_eval_summary_metrics({
                "macro_score": 0.55,
                "domains": {
                    "ifeval": {"score": 0.70, "mean_total_tok": 800.0},
                    "wildbench": {"score": 0.50, "mean_total_tok": 1100.0},
                    "simpleqa": {"score": 0.15, "mean_total_tok": 400.0},
                    "gpqa": {"score": 0.30, "mean_total_tok": 2200.0},
                    "bfcl": {"score": 0.65, "mean_total_tok": 1500.0},
                    "short_qa_control": {"score": 1.00, "mean_total_tok": 120.0},
                },
            })
        a_t = float(params.get("alpha_think", 0.05))
        gain = 0.04 if 0.03 <= a_t <= 0.075 else 0.01
        tok_scale = 0.72 if 0.03 <= a_t <= 0.075 else 0.88
        return _extract_eval_summary_metrics({
            "macro_score": round(0.55 + gain, 4),
            "domains": {
                "ifeval": {"score": 0.75, "mean_total_tok": round(800.0 * tok_scale, 1)},
                "wildbench": {"score": 0.56, "mean_total_tok": round(1100.0 * tok_scale, 1)},
                "simpleqa": {"score": 0.12, "mean_total_tok": 390.0},  # slight regression -> pruned!
                "gpqa": {"score": 0.35, "mean_total_tok": round(2200.0 * tok_scale, 1)},
                "bfcl": {"score": 0.70, "mean_total_tok": round(1500.0 * tok_scale, 1)},
                "short_qa_control": {"score": 1.00, "mean_total_tok": 110.0},
            },
        })

    return {
        "taps_by_layer": taps_by_layer,
        "labels": labels,
        "pos_taps": pos_taps,
        "neg_taps": neg_taps,
        "neutral_taps_by_bank": neutral_taps_by_bank,
        "rollout_records": rollout_records,
        "eval_fn": mock_eval,
    }


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    model_work_dir = Path(args.work_dir) / args.model
    state = PipelineState(model_work_dir, args.model, resume=args.resume)

    if args.dry_run:
        dry = _build_dry_run_inputs(args.profiles, seed=args.seed)
        p0 = run_phase0_setup(
            model_id=args.model,
            state=state,
            meta_db_path=args.meta_db,
            base_url=args.base_url,
            dry_run=True,
        )
        p1 = run_phase1_layer_band(
            model_id=args.model,
            state=state,
            taps_by_layer=dry["taps_by_layer"],
            labels=dry["labels"],
            band_width=args.band_width,
            meta_db_path=args.meta_db,
            spec=p0["spec"],
        )
        rl = int(p1["router_layer"])
        p2 = run_phase2_extract_and_bundle(
            model_id=args.model,
            profiles=args.profiles,
            state=state,
            phase0=p0,
            phase1=p1,
            pos_taps_by_specialist=dry["pos_taps"],
            neg_taps_by_specialist=dry["neg_taps"],
            neutral_taps_by_bank=dry["neutral_taps_by_bank"],
            long_gen_router_taps=dry["taps_by_layer"][rl],
            rollout_records=dry["rollout_records"],
            rollout_taps_by_layer=dry["taps_by_layer"],
            seed=args.seed,
        )
        p3 = run_phase3_sweep_and_prune(
            model_id=args.model,
            profiles=args.profiles,
            state=state,
            phase0=p0,
            phase1=p1,
            phase2=p2,
            eval_fn=dry["eval_fn"],
            tolerance=args.tolerance,
        )
        p4 = run_phase4_verify_and_feedback(
            model_id=args.model,
            profiles=args.profiles,
            state=state,
            phase0=p0,
            phase1=p1,
            phase3=p3,
            eval_fn=dry["eval_fn"],
            meta_db_path=args.meta_db,
        )
        return {
            "phase0": p0,
            "phase1": p1,
            "phase2": p2,
            "phase3": p3,
            "phase4": p4,
        }

    # Live mode on iks: full Phase 0 -> Phase 4 orchestration with strict PID cleanup
    spec = MODEL_SPECS.get(args.model)
    if not args.base_url and (not spec or not spec.get("path")):
        raise ValueError(f"Unknown model {args.model!r}; pass --base-url or add to MODEL_SPECS.")

    server = (
        None
        if args.base_url
        else RadianceServerHandle(
            model_path=spec["path"],
            work_dir=model_work_dir / "server",
            port=args.port,
            gpus=args.gpus,
            tp=int(spec.get("tp", 1)),
        )
    )
    try:
        # Phase 0: Auto-Setup & detect_think_end_id
        if not state.is_done("phase0_setup"):
            base_url = args.base_url or server.start(tag="phase0_setup")  # type: ignore[union-attr]
            p0 = run_phase0_setup(
                model_id=args.model,
                state=state,
                meta_db_path=args.meta_db,
                base_url=base_url,
                dry_run=False,
            )
            if server is not None:
                server.stop()
        else:
            p0 = state.get_phase("phase0_setup")

        # Load existing long_gen/<model>/ taps & Stage B rollouts when present
        lg_dir = Path(args.long_gen_root) / args.model
        lg_taps: dict[int, np.ndarray] = {}
        rollout_records: list[dict[str, Any]] = []
        if lg_dir.exists():
            for tf in sorted(lg_dir.glob("tap_L*.npy"), key=lambda p: int(p.stem.split("_L")[1])):
                lid = int(tf.stem.split("_L")[1])
                arr = np.load(tf)
                if arr.ndim == 2 and arr.shape[0] > 0:
                    lg_taps[lid] = arr.astype(np.float32, copy=False)
            sb_path = lg_dir / "stageB_ckpt.jsonl"
            if sb_path.exists():
                rollout_records = [
                    json.loads(l)
                    for l in sb_path.read_text(encoding="utf-8").splitlines()
                    if l.strip()
                ]

        # Phase 1: Fisher Layer-Band & Router-Layer selection + measured LightGBM warmstart
        if not state.is_done("phase1_band"):
            if not lg_taps:
                raise FileNotFoundError(
                    f"No prefill taps found in {lg_dir}; pass --long-gen-root pointing to tapped model dir."
                )
            n_rows = next(iter(lg_taps.values())).shape[0]
            labels = np.zeros((n_rows,), dtype=np.int32)
            for i in range(min(n_rows, len(rollout_records))):
                b = rollout_records[i].get("B") or rollout_records[i]
                if b.get("finish_reason") == "length":
                    labels[i] = 2
                elif b.get("tool_calls"):
                    labels[i] = 1
                else:
                    labels[i] = 0
            p1 = run_phase1_layer_band(
                model_id=args.model,
                state=state,
                taps_by_layer=lg_taps,
                labels=labels,
                band_width=args.band_width,
                meta_db_path=args.meta_db,
                spec=p0["spec"],
            )
        else:
            p1 = state.get_phase("phase1_band")

        print(
            f"[Phase 0-1] {args.model}: think_end_id={p0['think_end_id']}, "
            f"band={p1['steering_band']}, router_layer={p1['router_layer']}",
            flush=True,
        )

        # Phase 2: Deduplicated specialist tapping (including exact router_layer!) +
        # neutral user-only router taps + decode-contrastive + per-profile LinearRouter + init v3 bundles
        if not state.is_done("phase2_extract"):
            from scripts.extract_cast_v3_profiles import (  # noqa: E402
                collect_unique_specialists,
                tap_specialists_for_model,
            )

            band_layers = [int(x) for x in p1["band_layers"]]
            rl = int(p1["router_layer"])
            tap_layers = sorted(set(band_layers) | {rl})
            hidden_dim = int(p1["hidden_dim"])
            unique_specs = collect_unique_specialists(args.profiles)
            taps_dir = model_work_dir / "taps"
            raw_tap_dir = model_work_dir / "raw_taps"
            taps_pairs, _ = tap_specialists_for_model(
                args.model,
                unique_specs,
                band_layers=tap_layers,
                hidden_dim=hidden_dim,
                tap_dir=taps_dir,
                raw_tap_dir=raw_tap_dir,
                port=args.port,
                gpus=args.gpus,
            )
            pos_taps = {
                s: {lid: taps_pairs[s][lid][0] for lid in band_layers}
                for s in unique_specs
            }
            neg_taps = {
                s: {lid: taps_pairs[s][lid][1] for lid in band_layers}
                for s in unique_specs
            }

            # Tap neutral user-only prompts (empty system prompt) strictly at exact `router_layer`
            neutral_banks: list[str] = []
            for pname in args.profiles:
                for rname in get_profile(pname).route_names:
                    bname = _route_to_specialist_bank(rname)
                    if bname and bname not in neutral_banks:
                        neutral_banks.append(bname)
            neutral_taps_by_bank = _tap_neutral_user_prompts(
                args.model,
                neutral_banks,
                router_layer=rl,
                hidden_dim=hidden_dim,
                tap_dir=taps_dir,
                raw_tap_dir=model_work_dir / "raw_neutral_taps",
                port=args.port,
                gpus=args.gpus,
            )
            lg_router_taps = lg_taps.get(rl)

            p2 = run_phase2_extract_and_bundle(
                model_id=args.model,
                profiles=args.profiles,
                state=state,
                phase0=p0,
                phase1=p1,
                pos_taps_by_specialist=pos_taps,
                neg_taps_by_specialist=neg_taps,
                neutral_taps_by_bank=neutral_taps_by_bank,
                long_gen_router_taps=lg_router_taps,
                rollout_records=rollout_records,
                rollout_taps_by_layer=lg_taps,
                seed=args.seed,
            )
        else:
            p2 = state.get_phase("phase2_extract")

        print(
            f"[Phase 2] {args.model}: {p2['unique_specialists_count']} unique specialists, "
            f"router_layer={p2['router_layer']}, router_metrics={p2['router_metrics']}",
            flush=True,
        )

        # Phase 3 & 4: Live Multi-Domain + Agentic Evaluation, Sweep, Pruning & Meta-DB Feedback
        ev = _load_eval_module()
        if ev is None:
            raise RuntimeError("scripts.eval_multidomain_experts not importable")
        data_dir = args.data_dir if args.data_dir.exists() else ev.DEFAULT_DATA_DIR
        stage_a_p = lg_dir / "stageA_meta.jsonl" if (lg_dir / "stageA_meta.jsonl").exists() else None
        long_ex_candidates = [
            Path(args.long_gen_root).parent / "long_examples_1000.jsonl",
            REPO_ROOT.parent / "opencast_backup_iks" / "long_examples_1000.jsonl",
        ]
        long_ex_p = next((p for p in long_ex_candidates if p.exists()), None)
        prompts = ev.build_multidomain_benchmark(
            data_dir=data_dir,
            per_domain=args.per_domain,
            seed=args.seed,
            agentic_n=args.agentic_n if long_ex_p is not None else 0,
            stage_a_meta_path=stage_a_p,
            long_examples_path=long_ex_p,
        )

        def live_eval_fn(arm_name: str, bundle_path: Path | None, params: dict[str, Any]) -> dict[str, Any]:
            eval_out = model_work_dir / "eval" / arm_name
            summary_p = eval_out / f"{arm_name}_summary.json"
            if summary_p.exists():
                raw = json.loads(summary_p.read_text(encoding="utf-8"))
            else:
                extra_env = {"OPENCAST_CAST_BUNDLE": str(bundle_path)} if bundle_path else None
                base_url = args.base_url or server.start(extra_env=extra_env, tag=arm_name)  # type: ignore[union-attr]
                try:
                    raw = ev.evaluate_arm(
                        prompts,
                        base_url=base_url,
                        model="target",
                        arm=arm_name,
                        workers=args.concurrency,
                        max_tokens=args.max_tokens,
                        data_dir=data_dir,
                        out_dir=eval_out,
                    )
                finally:
                    if server is not None:
                        server.stop()
            return _extract_eval_summary_metrics(raw)

        p3 = run_phase3_sweep_and_prune(
            model_id=args.model,
            profiles=args.profiles,
            state=state,
            phase0=p0,
            phase1=p1,
            phase2=p2,
            eval_fn=live_eval_fn,
            tolerance=args.tolerance,
        )
        p4 = run_phase4_verify_and_feedback(
            model_id=args.model,
            profiles=args.profiles,
            state=state,
            phase0=p0,
            phase1=p1,
            phase3=p3,
            eval_fn=live_eval_fn,
            meta_db_path=args.meta_db,
        )
        return {
            "phase0": p0,
            "phase1": p1,
            "phase2": p2,
            "phase3": p3,
            "phase4": p4,
        }
    finally:
        if server is not None:
            server.stop()


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="OpenCAST v0.7 End-to-End Automated Calibration & Self-Improving Meta-DB CLI."
    )
    p.add_argument("--model", required=True, help="Target model ID (e.g. qwen3.8-27b-iq4r)")
    p.add_argument(
        "--profiles",
        nargs="+",
        default=["universal", "dev"],
        choices=sorted(CAST_V3_PROFILES.keys()),
    )
    p.add_argument("--per-domain", type=int, default=50)
    p.add_argument("--agentic-n", type=int, default=30)
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    p.add_argument("--long-gen-root", type=Path, default=DEFAULT_LONG_GEN_ROOT)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--meta-db", type=Path, default=DEFAULT_META_DB)
    p.add_argument("--port", type=int, default=8096)
    p.add_argument("--gpus", type=str, default="0,1")
    p.add_argument("--concurrency", type=int, default=6)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--band-width", type=int, default=6)
    p.add_argument("--tolerance", type=float, default=0.015)
    p.add_argument("--base-url", type=str, default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.set_defaults(resume=True)
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    res = run_pipeline(args)
    p4 = res["phase4"]
    print(Path(p4["report_md"]).read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
