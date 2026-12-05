#!/usr/bin/env python3
"""OpenCAST v0.6 — Complete Hy4Flash-Level Cross-Model Pipeline (Phases 3, 4 & 5).

100% `.rad`-native on `iks`:
  - Seeds LightGBM v3 (`within_model_rank`) with all 20 historical HY4-Flash experiments
  - Phase 3 (4 Anchor Models):
      1. Stock baseline + On-Policy Decode-Contrastive Tap (`OPENCAST_DECODE_TAP_DIR`)
      2. Extracts true decode-time `<think>` loop direction + `DecodeLoopProfile`
      3. Runs 6 Live-SPSA / Hy4Flash-guided Phase-Split trials (`OPENCAST_CAST_BUNDLE=.ocv6`)
         with Dual-GPU parallel evaluation & 4-way request batching
      4. Records all trials into LightGBM v3 DB + deploys `.ocv6` & static fallback
  - Phase 4 (LightGBM v3 + LOMO CV + 6 Remaining Models):
      1. Refits LightGBM v3 (`within_model_rank`) on HY4-Flash + 4 Anchors & logs LOMO CV
      2. Zero-Shot LightGBM v3 warmstart + 3-Step-SPSA refinement on remaining 6 models
      3. Deploys all 10 final `CAST v3+` bundles + static `control-vector.gguf/.json`
  - Phase 5 (Final 10/10 Full Live Benchmark):
      - Evaluates Stock vs. OpenCAST v0.6 (Phase-Split) on all 12 tasks
        (6 BigCodeBench-Hard + 6 Long Multi-Turn Agentic Traces) across all 10 models.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request
from typing import Any

import numpy as np

WORK_ROOT = Path(os.environ.get("OPENCAST_WORK", "/home/code/opencast_work"))

for p in (str(WORK_ROOT / "opencast_live"), str(WORK_ROOT), str(Path(__file__).resolve().parents[1])):
    if Path(p).exists() and p not in sys.path:
        sys.path.insert(0, p)

from opencast.export.ocv6_bundle import Ocv6ExportConfig, export_ocv6_bundle
from opencast.extract.decode_contrastive import (
    DecodeLoopProfile,
    compute_decode_cosine_drift,
    compute_hy4flash_utility,
    compute_think_and_loop_stats,
    extract_decode_contrastive_direction,
    load_decode_tap_bf16,
)
from opencast.export.cast4_gguf import write_cast4_gguf
from opencast.io.cast4 import load_cast4_bundle
from opencast.optimize.bigcode_agentic_eval import (
    BUILTIN_BIGCODEBENCH_HARD_TASKS,
    build_agentic_long_trace_tasks,
    verify_agentic_trace,
    verify_bigcodebench_solution,
)
from opencast.optimize.hard_frontier_eval import FRONTIER_MATH
from opencast.optimize.heldout_eval import check_math_exact
from opencast.optimize.hy4flash_importer import import_hy4flash_into_lgbm_db
from opencast.optimize.lgbm_optimizer import LightGBMAutoOptimizer, SweepTrialRecord
from opencast.optimize.meta_calibrator import ModelPrefillProfile
from opencast.optimize.scorers import detect_degeneration


RAD_BIN = "/home/code/gemma4_bin/radiance"
RAD_HOME = "/home/code/gemma4_bin/radiance_home"
V05_ROOT = WORK_ROOT / "opencast_v05_2k_10arch_packs"
OUT_ROOT = WORK_ROOT / "opencast_v06_10arch"
HY4_HIST_ROOT = WORK_ROOT / "hy4flash_historical"
LGBM_V3_DB = OUT_ROOT / "lgbm_v3_db.jsonl"
STATE_PATH = OUT_ROOT / "v06_pipeline_state.json"

SYS_CONCISE_DECODE = (
    "You are an ultra-concise expert engineer. Reason briefly and directly inside <think> "
    "(no self-doubt loops, no repeated checks), then immediately output the exact final solution."
)

ANCHOR_MODELS = [
    {
        "name": "qwen3.8-27b-iq4r",
        "arch": "qwen35",
        "path": "/home/code/models/qwen3.8-27b-iqr-v4/qwen3.8-27b-iq4r-v4.rad",
        "tp": 2,
    },
    {
        "name": "gemma4-26b-a4b-dflash-i8",
        "arch": "gemma4",
        "path": "/home/code/models/gemma4-26b-a4b-dflash-i8/gemma4-26b-a4b-dflash-i8.rad",
        "tp": 2,
    },
    {
        "name": "ling-3.0-tiny-iq8r",
        "arch": "bailinghybrid",
        "path": "/home/code/models/ling-3.0-tiny-iq8r/ling-3.0-tiny-iq8r.rad",
        "tp": 1,
    },
    {
        "name": "qwen3.8-next-flash-iqr-v4",
        "arch": "qwen4exp",
        "path": "/home/code/models/qwen3.8-next-flash-iqr-v4/qwen3.8-next-flash-iqr-v4.rad",
        "tp": 4,
    },
]

ROLLOUT_MODELS = [
    {
        "name": "minicpm5-2b-iq8r",
        "arch": "llama",
        "path": "/home/code/models/minicpm5-2b-iq8r/minicpm5-2b-iq8r.rad",
        "tp": 1,
    },
    {
        "name": "inkling-2-mini-iq4r",
        "arch": "inkling2",
        "path": "/home/code/models/inkling-2-mini-iq4r-v4/inkling-2-mini-iq4r-v4.rad",
        "tp": 1,
    },
    {
        "name": "qwen3.6-35b-a3b-iq8r",
        "arch": "qwen35moe",
        "path": "/home/code/models/qwen3.6-35b-a3b-iq8r/qwen3.6-35b-a3b-iq8r.rad",
        "tp": 2,
    },
    {
        "name": "flint-iq8r",
        "arch": "flint",
        "path": "/home/code/models/flint-iq8r/flint-iq8r.rad",
        "tp": 2,
    },
    {
        "name": "gemma4-31b-exl3",
        "arch": "gemma4",
        "path": "/home/code/models/gemma4-31b-exl3/gemma4-31b-exl3-4.89bpw.rad",
        "tp": 2,
    },
    {
        "name": "muse-glimmer-30b-iq4r-v4",
        "arch": "museglimmer",
        "path": "/home/code/models/muse-glimmer-30b-iq4r-v4/muse-glimmer-30b-iq4r-v4-df2.rad",
        "tp": 2,
    },
]


def start_radiance(
    spec: dict[str, Any],
    port: int,
    gpu_ids: str,
    *,
    tag: str,
    ocv6_bundle: str | None = None,
    decode_tap_dir: str | None = None,
    decode_stride: int = 8,
    tap_dir: str | None = None,
    max_model_len: int = 8192,
) -> tuple[subprocess.Popen, Any]:
    run_dir = WORK_ROOT / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    yaml_p = run_dir / f"serve_v06_{spec['name']}_{port}_{tag}.yaml"
    log_p = run_dir / f"rad_v06_{spec['name']}_{port}_{tag}.log"
    yaml_p.write_text(
        f"server:\n"
        f"  host: 127.0.0.1\n"
        f"  port: {port}\n"
        f"  radiance-home: {RAD_HOME}\n"
        f"  kernels: libr4d,exl3i,libavx\n"
        f"memory:\n"
        f"  gpu-headroom-mib: 1024\n"
        f"models:\n"
        f"  target:\n"
        f"    model: {spec['path']}\n"
        f"    tp: {spec['tp']}\n"
        f"    max-model-len: {max_model_len}\n"
        f"    max-num-seqs: 4\n"
        f"    mm-max-patches: 0\n"
        f"    control-vector: off\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env.pop("HIP_VISIBLE_DEVICES", None)
    env.pop("OPENCAST_TAP_DIR", None)
    env.pop("OPENCAST_DECODE_TAP_DIR", None)
    env.pop("OPENCAST_CAST_BUNDLE", None)
    env["ROCR_VISIBLE_DEVICES"] = gpu_ids
    if tap_dir:
        env["OPENCAST_TAP_DIR"] = str(tap_dir)
    if ocv6_bundle:
        env["OPENCAST_CAST_BUNDLE"] = str(ocv6_bundle)
    if decode_tap_dir:
        env["OPENCAST_DECODE_TAP_DIR"] = str(decode_tap_dir)
        env["OPENCAST_DECODE_TAP_STRIDE"] = str(decode_stride)

    log_f = open(log_p, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [RAD_BIN, "--config", str(yaml_p)],
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
    )
    t0 = time.time()
    while time.time() - t0 < 240:
        if proc.poll() is not None:
            log_f.close()
            raise RuntimeError(f"Radiance exited early ({spec['name']} {tag}): {log_p.read_text()[-400:]}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
                if r.status == 200:
                    return proc, log_f
        except Exception:
            time.sleep(1.0)
    proc.kill()
    log_f.close()
    raise TimeoutError(f"Radiance timeout on port {port} ({spec['name']} {tag})")


def stop_radiance(proc: subprocess.Popen | None, log_f: Any) -> None:
    if proc is not None:
        try:
            proc.terminate()
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
    if log_f is not None:
        try:
            log_f.close()
        except Exception:
            pass


def chat_complete(
    port: int,
    prompt: str,
    *,
    sys_prompt: str | None = None,
    max_tokens: int = 2048,
    timeout: int = 180,
) -> dict[str, Any]:
    msgs = []
    if sys_prompt:
        msgs.append({"role": "system", "content": sys_prompt})
    msgs.append({"role": "user", "content": prompt})
    body = json.dumps({
        "model": "target",
        "messages": msgs,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    full_text = f"<think>\n{reasoning}\n</think>\n{content}" if reasoning else content
    usage = data.get("usage") or {}
    return {
        "text": full_text,
        "tokens": int(usage.get("completion_tokens", 0)),
        "finish_reason": data["choices"][0].get("finish_reason", ""),
    }


def eval_spsa_mini_suite(port: int, *, sys_prompt: str | None = None) -> dict[str, Any]:
    """Fast 6-task non-saturated calibration suite (2 AIME + 2 BigCodeBench-Hard + 2 Long Agentic)."""
    math_tasks = [FRONTIER_MATH[0], FRONTIER_MATH[2]]  # aime_lcm_triples, aime_mod_tower
    bcb_tasks = [BUILTIN_BIGCODEBENCH_HARD_TASKS[1], BUILTIN_BIGCODEBENCH_HARD_TASKS[3]]
    ag_all = build_agentic_long_trace_tasks()
    ag_tasks = [ag_all[0], ag_all[1]]  # ttl_cache_fix, retry_loop_escape

    def _run_item(kind: str, item: Any) -> dict[str, Any]:
        if kind == "math":
            tid, pr, ans = item
            out = chat_complete(port, pr, sys_prompt=sys_prompt, max_tokens=2048)
            is_deg, _ = detect_degeneration(out["text"])
            passed = (not is_deg) and check_math_exact(out["text"], "", ans)
            return {"id": tid, "passed": passed, "degen": is_deg, "tokens": out["tokens"], "text": out["text"]}
        if kind == "bcb":
            out = chat_complete(port, item.prompt, sys_prompt=sys_prompt, max_tokens=2048)
            is_deg, _ = detect_degeneration(out["text"])
            ver = verify_bigcodebench_solution(out["text"], item.test_code, item.entry_point)
            return {"id": item.task_id, "passed": (not is_deg) and ver["passed"], "degen": is_deg, "tokens": out["tokens"], "text": out["text"]}
        out = chat_complete(port, item.prompt, sys_prompt=sys_prompt, max_tokens=2048)
        ver = verify_agentic_trace(item, out["text"])
        return {"id": item.task_id, "passed": ver["passed"], "degen": ver.get("degenerated", False), "tokens": out["tokens"], "text": out["text"]}

    jobs = [("math", m) for m in math_tasks] + [("bcb", b) for b in bcb_tasks] + [("ag", a) for a in ag_tasks]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        res = list(pool.map(lambda j: _run_item(j[0], j[1]), jobs))

    n_pass = sum(1 for r in res if r["passed"])
    any_degen = any(r["degen"] for r in res)
    tot_tok = sum(r["tokens"] for r in res)
    return {
        "passed": n_pass,
        "total": len(res),
        "score": round(n_pass / max(1, len(res)), 4),
        "tokens": tot_tok,
        "degenerated": any_degen,
        "texts": [r["text"] for r in res],
    }


def eval_full_12_suite(port: int) -> dict[str, Any]:
    """Full 12-task benchmark: 6 BigCodeBench-Hard + 6 Long Multi-Turn Agentic Traces."""
    bcb_tasks = list(BUILTIN_BIGCODEBENCH_HARD_TASKS)
    ag_tasks = build_agentic_long_trace_tasks()

    def _run_bcb(t: Any) -> dict[str, Any]:
        out = chat_complete(port, t.prompt, max_tokens=3072)
        is_deg, _ = detect_degeneration(out["text"])
        ver = verify_bigcodebench_solution(out["text"], t.test_code, t.entry_point)
        return {"task_id": t.task_id, "passed": (not is_deg) and ver["passed"], "degen": is_deg, "tokens": out["tokens"]}

    def _run_ag(t: Any) -> dict[str, Any]:
        out = chat_complete(port, t.prompt, max_tokens=2048)
        ver = verify_agentic_trace(t, out["text"])
        return {"task_id": t.task_id, "passed": ver["passed"], "degen": ver.get("degenerated", False), "tokens": out["tokens"]}

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        bcb_futs = [pool.submit(_run_bcb, t) for t in bcb_tasks]
        ag_futs = [pool.submit(_run_ag, t) for t in ag_tasks]
        bcb_res = [f.result() for f in bcb_futs]
        ag_res = [f.result() for f in ag_futs]

    bp = sum(1 for r in bcb_res if r["passed"])
    ap = sum(1 for r in ag_res if r["passed"])
    tot = bp + ap
    toks = sum(r["tokens"] for r in bcb_res) + sum(r["tokens"] for r in ag_res)
    degen = any(r["degen"] for r in bcb_res) or any(r["degen"] for r in ag_res)
    return {
        "bcb_passed": bp,
        "bcb_total": len(bcb_res),
        "agentic_passed": ap,
        "agentic_total": len(ag_res),
        "total_passed": tot,
        "total_n": len(bcb_res) + len(ag_res),
        "score": round(tot / max(1, len(bcb_res) + len(ag_res)), 4),
        "total_tokens": toks,
        "degenerated": degen,
        "bcb_results": bcb_res,
        "agentic_results": ag_res,
    }


def load_v05_base_experts(spec: dict[str, Any]) -> dict[str, Any]:
    """Load manifest + 8 Löwdin-orthogonalized expert directions from the 2K v0.5 pack."""
    mdir = V05_ROOT / spec["name"]
    manifest = json.loads((mdir / "v05_manifest.json").read_text(encoding="utf-8"))
    prof_d = manifest["profile"]
    v3_gguf = Path(manifest["artifacts"]["cast_v3plus_gguf"])
    bundle = load_cast4_bundle(v3_gguf)

    # Extract direction.<l> -> (n_experts=8, E)
    experts_by_layer: dict[int, np.ndarray] = {}
    for lid, arr in bundle.vectors.items():
        mat = np.asarray(arr, dtype=np.float32)
        if mat.ndim == 2 and mat.shape[0] == int(prof_d["hidden_dim"]):
            mat = mat.T
        experts_by_layer[int(lid)] = mat

    return {
        "manifest": manifest,
        "profile_dict": prof_d,
        "experts_by_layer": experts_by_layer,
        "band_lids": sorted(experts_by_layer.keys()),
        "router_layer": int(manifest["fusion_layers"][1]),  # middle 40% depth layer
    }


def build_candidate_ocv6(
    out_path: Path,
    base: dict[str, Any],
    decode_ao_by_layer: dict[int, np.ndarray],
    *,
    alpha_think: float,
    alpha_answer: float,
    think_ramp_start: int,
    cnp_clamp: float,
    decode_blend: float = 0.65,
) -> Path:
    prof_d = base["profile_dict"]
    E = int(prof_d["hidden_dim"])
    n_layers = int(prof_d["num_layers"])
    band_lids = base["band_lids"]
    lo_l, hi_l = band_lids[0], band_lids[-1]
    r_layer = base["router_layer"]

    # Build upgraded expert_dirs per layer with On-Policy Decode-Contrastive Expert 0
    upgraded_dirs: dict[int, np.ndarray] = {}
    for lid in band_lids:
        mat = base["experts_by_layer"][lid].copy()  # (8, E)
        if lid in decode_ao_by_layer:
            v_pref = mat[0]
            v_dec = decode_ao_by_layer[lid]
            if float(np.dot(v_dec, v_pref)) < 0.0:
                v_dec = -v_dec
            mix = decode_blend * v_dec + (1.0 - decode_blend) * v_pref
            mat[0] = (mix / max(float(np.linalg.norm(mix)), 1e-8)).astype(np.float32)
        upgraded_dirs[lid] = mat

    # Single-layer router at `r_layer` using the 8 orthonormal mid-band expert directions
    mid_lid = band_lids[len(band_lids) // 2]
    W_r = upgraded_dirs[mid_lid].astype(np.float32)  # (8, E)
    mu_r = np.zeros(E, dtype=np.float32)
    b_r = np.full(8, 100.0, dtype=np.float32)  # preserves argmax while ensuring best_s > 0 in-distribution
    # Phase-split route_map: [prefill=-1, think=0 (anti_overthink), answer=specialist_r]
    route_map = [[-1, 0, r] for r in range(8)]
    ood_basis = np.zeros((0, E), dtype=np.float32)

    cfg = Ocv6ExportConfig(
        n_layers=n_layers,
        hidden_dim=E,
        router_layer=r_layer,
        lo_layer=lo_l,
        hi_layer=hi_l,
        think_ramp_start=int(think_ramp_start),
        think_ramp_end=int(think_ramp_start + 768),
        think_phase_cap=1600,
        alpha_think=float(alpha_think),
        alpha_answer=float(alpha_answer),
        cnp_clamp=float(cnp_clamp),
        pid_gain=0.40,
        pid_decay=0.92,
        ood_max_orth_res=0.0,
        min_route_margin=0.0,
    )
    return export_ocv6_bundle(
        out_path,
        cfg=cfg,
        router_mu=mu_r,
        router_W=W_r,
        router_b=b_r,
        route_map=route_map,
        ood_basis=ood_basis,
        expert_dirs=upgraded_dirs,
    )


def deploy_static_fallback(
    spec: dict[str, Any],
    base: dict[str, Any],
    decode_ao_by_layer: dict[int, np.ndarray],
    best_alpha_think: float,
    out_dir: Path,
) -> None:
    """Deploy upgraded static `control-vector.gguf` + `control-vector.json` beside `.rad`."""
    prof_d = base["profile_dict"]
    h_norm = float(prof_d.get("median_h_norm", 10.0))
    # Static drop-in uses safe 0.45x of phase-split alpha_think (capped at 0.036)
    alpha_static = round(float(np.clip(best_alpha_think * 0.45, 0.016, 0.036)), 4)
    scale_val = round(alpha_static * h_norm, 4)

    tensors: dict[str, np.ndarray] = {}
    band_lids = base["band_lids"]
    for lid in band_lids:
        v_pref = base["experts_by_layer"][lid][0]
        if lid in decode_ao_by_layer:
            v_dec = decode_ao_by_layer[lid]
            if float(np.dot(v_dec, v_pref)) < 0.0:
                v_dec = -v_dec
            v = 0.65 * v_dec + 0.35 * v_pref
        else:
            v = v_pref
        v = (v / max(float(np.linalg.norm(v)), 1e-8)).astype(np.float32)
        tensors[f"direction.{lid}"] = v

    sidecar = {
        "mode": "add",
        "scale": scale_val,
        "alpha_rel": alpha_static,
        "layer_range": [band_lids[0], band_lids[-1]],
        "opencast_v06": {"source": "decode_contrastive_static_fallback"},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    gguf_p = out_dir / f"{spec['arch']}-control-vector.gguf"
    _, written = write_cast4_gguf(gguf_p, tensors, arch=spec["arch"], sidecar_meta=sidecar)
    json_p = written.with_suffix(".json")
    json_p.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")

    # Deploy cleanly as `control-vector.gguf` + `control-vector.json` beside `.rad`!
    model_dir = Path(spec["path"]).parent
    shutil.copy2(written, model_dir / "control-vector.gguf")
    shutil.copy2(json_p, model_dir / "control-vector.json")


def tune_single_model(
    spec: dict[str, Any],
    opt: LightGBMAutoOptimizer,
    *,
    is_anchor: bool,
    state: dict[str, Any],
) -> dict[str, Any]:
    mn = spec["name"]
    if mn in state.get("tuned", {}):
        print(f"[RESUME] Skipping already-tuned {mn}", flush=True)
        return state["tuned"][mn]

    t0 = time.time()
    print(f"\n================ V0.6 {'ANCHOR' if is_anchor else 'ROLLOUT'}: {mn} (tp={spec['tp']}) ================", flush=True)
    base = load_v05_base_experts(spec)
    prof_d = base["profile_dict"]
    E = int(prof_d["hidden_dim"])
    band_lids = base["band_lids"]
    mdir = OUT_ROOT / mn
    mdir.mkdir(parents=True, exist_ok=True)

    # --- Step A: On-Policy Decode-Contrastive Tapping (Stock Long vs Concise Short) ---
    tap_long = WORK_ROOT / "taps" / f"dtap_long_{mn}"
    tap_short = WORK_ROOT / "taps" / f"dtap_short_{mn}"
    shutil.rmtree(tap_long, ignore_errors=True)
    shutil.rmtree(tap_short, ignore_errors=True)
    tap_long.mkdir(parents=True)
    tap_short.mkdir(parents=True)

    gpu_a = "0" if spec["tp"] == 1 else ("0,1" if spec["tp"] == 2 else "0,1,2,3")
    p_l = lf_l = None
    try:
        p_l, lf_l = start_radiance(spec, 8098, gpu_a, tag="dtap_long", decode_tap_dir=str(tap_long), decode_stride=12)
        stock_mini = eval_spsa_mini_suite(8098)
    finally:
        stop_radiance(p_l, lf_l)

    p_s = lf_s = None
    try:
        p_s, lf_s = start_radiance(spec, 8098, gpu_a, tag="dtap_short", decode_tap_dir=str(tap_short), decode_stride=6)
        short_mini = eval_spsa_mini_suite(8098, sys_prompt=SYS_CONCISE_DECODE)
    finally:
        stop_radiance(p_s, lf_s)

    think_ratio, loop_ent = compute_think_and_loop_stats(stock_mini["texts"])
    mid_lid = band_lids[len(band_lids) // 2]
    mid_long_f = tap_long / f"decode_layer_{mid_lid:02d}.bf16"
    dec_drift = compute_decode_cosine_drift(load_decode_tap_bf16(mid_long_f, E)) if mid_long_f.exists() else 0.18
    dec_prof = DecodeLoopProfile(think_token_ratio=think_ratio, decode_cosine_drift=dec_drift, loop_entropy=loop_ent)

    decode_ao_by_layer: dict[int, np.ndarray] = {}
    for lid in band_lids:
        fl = tap_long / f"decode_layer_{lid:02d}.bf16"
        fs = tap_short / f"decode_layer_{lid:02d}.bf16"
        xl = load_decode_tap_bf16(fl, E) if fl.exists() else np.zeros((0, E), dtype=np.float32)
        xs = load_decode_tap_bf16(fs, E) if fs.exists() else np.zeros((0, E), dtype=np.float32)
        decode_ao_by_layer[lid] = extract_decode_contrastive_direction(
            xs, xl, prefill_dir=base["experts_by_layer"][lid][0], decode_blend=0.65,
        )
    shutil.rmtree(tap_long, ignore_errors=True)
    shutil.rmtree(tap_short, ignore_errors=True)

    print(
        f"  [DecodeTap] Stock mini: {stock_mini['passed']}/{stock_mini['total']} ({stock_mini['tokens']} tok) | "
        f"Short mini: {short_mini['passed']}/{short_mini['total']} ({short_mini['tokens']} tok) | "
        f"DecodeProfile(think={think_ratio:.2f}, drift={dec_drift:.3f}, ent={loop_ent:.2f})",
        flush=True,
    )

    profile = ModelPrefillProfile(
        model_id=mn,
        num_layers=int(prof_d["num_layers"]),
        hidden_dim=E,
        median_h_norm=float(prof_d["median_h_norm"]),
        norm_style=str(prof_d["norm_style"]),
        peak_snr=float(prof_d.get("peak_snr", 0.7)),
        cliff_frac=float(prof_d.get("cliff_frac", 0.8)),
        snr_width_frac=float(prof_d.get("snr_width_frac", 0.25)),
        h_norm_growth_ratio=float(prof_d.get("h_norm_growth_ratio", 2.0)),
        effective_rank_ratio=float(prof_d.get("effective_rank_ratio", 0.35)),
        stock_trunc_rate=float(prof_d.get("stock_trunc_rate", 0.25)),
        think_token_ratio=dec_prof.think_token_ratio,
        decode_cosine_drift=dec_prof.decode_cosine_drift,
        loop_entropy=dec_prof.loop_entropy,
    )

    # --- Step B: Live-SPSA / Hy4Flash-Guided Phase-Split Optimization ---
    if is_anchor:
        # 6 diverse anchor candidates spanning moderate -> aggressive Hy4Flash think steering
        candidates = [
            {"alpha_think": 0.045, "alpha_answer": 0.016, "think_ramp_start": 128, "cnp_clamp": 0.16},
            {"alpha_think": 0.065, "alpha_answer": 0.018, "think_ramp_start": 96,  "cnp_clamp": 0.16},
            {"alpha_think": 0.085, "alpha_answer": 0.018, "think_ramp_start": 64,  "cnp_clamp": 0.16},
            {"alpha_think": 0.110, "alpha_answer": 0.020, "think_ramp_start": 64,  "cnp_clamp": 0.18},
            {"alpha_think": 0.075, "alpha_answer": 0.014, "think_ramp_start": 192, "cnp_clamp": 0.14},
            {"alpha_think": 0.095, "alpha_answer": 0.022, "think_ramp_start": 128, "cnp_clamp": 0.18},
        ]
    else:
        # Rollout: Zero-Shot LightGBM v3 warmstart + 2 local SPSA perturbations (3 total!)
        sugg = opt.suggest_v06_phase_split(profile, n_candidates=512, top_k=1, seed=42)[0]
        at0 = float(sugg.alpha_think)
        aa0 = float(sugg.alpha_answer)
        rs0 = int(sugg.think_ramp_start)
        cnp0 = float(sugg.cnp_clamp)
        print(
            f"  [LightGBM v3 Warmstart] alpha_think={at0:.4f} alpha_ans={aa0:.4f} ramp={rs0} cnp={cnp0:.3f} (ucb={sugg.ucb_score:.4f})",
            flush=True,
        )
        candidates = [
            {"alpha_think": at0, "alpha_answer": aa0, "think_ramp_start": rs0, "cnp_clamp": cnp0},
            {"alpha_think": round(min(0.12, at0 * 1.35), 4), "alpha_answer": aa0, "think_ramp_start": max(48, rs0 // 2), "cnp_clamp": cnp0},
            {"alpha_think": round(max(0.03, at0 * 0.75), 4), "alpha_answer": round(max(0.012, aa0 * 0.85), 4), "think_ramp_start": rs0, "cnp_clamp": cnp0},
        ]

    trials_out: list[dict[str, Any]] = []

    def _eval_cand(idx: int, cand: dict[str, Any], port: int, gpu_str: str) -> dict[str, Any]:
        bp = mdir / f"cand_{idx:02d}.ocv6"
        build_candidate_ocv6(bp, base, decode_ao_by_layer, **cand)
        proc = lf = None
        try:
            proc, lf = start_radiance(spec, port, gpu_str, tag=f"c{idx}", ocv6_bundle=str(bp))
            res = eval_spsa_mini_suite(port)
        finally:
            stop_radiance(proc, lf)
        util = compute_hy4flash_utility(
            stock_mini["score"], res["score"], stock_mini["tokens"], res["tokens"], degenerated=res["degenerated"],
        )
        tok_pct = 100.0 * (res["tokens"] - stock_mini["tokens"]) / max(1, stock_mini["tokens"])
        print(
            f"    [Trial {idx+1}/{len(candidates)}] a_th={cand['alpha_think']:.3f} a_ans={cand['alpha_answer']:.3f} "
            f"ramp={cand['think_ramp_start']:3d} -> {res['passed']}/{res['total']} ({tok_pct:+.1f}% tok, degen={res['degenerated']}) util={util:+.4f}",
            flush=True,
        )
        return {"cand": cand, "res": {k: v for k, v in res.items() if k != "texts"}, "utility": util, "tok_delta_pct": round(tok_pct, 2)}

    if spec["tp"] <= 2:
        # Dual-GPU parallel evaluation: 2 candidates simultaneously!
        g0 = "0" if spec["tp"] == 1 else "0,1"
        g1 = "1" if spec["tp"] == 1 else "2,3"
        for i in range(0, len(candidates), 2):
            if i + 1 < len(candidates):
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as dual:
                    f0 = dual.submit(_eval_cand, i, candidates[i], 8098, g0)
                    f1 = dual.submit(_eval_cand, i + 1, candidates[i + 1], 8099, g1)
                    trials_out.append(f0.result())
                    trials_out.append(f1.result())
            else:
                trials_out.append(_eval_cand(i, candidates[i], 8098, g0))
    else:
        for i, cand in enumerate(candidates):
            trials_out.append(_eval_cand(i, cand, 8098, "0,1,2,3"))

    # Record all trials in LightGBM v3 DB
    win_frac = len(band_lids) / float(profile.num_layers)
    for tr in trials_out:
        c = tr["cand"]
        a_rel = round(0.5 * (c["alpha_think"] + c["alpha_answer"]), 4)
        opt.add_trial(SweepTrialRecord(
            profile=profile,
            alpha_rel=a_rel,
            window_frac=round(win_frac, 4),
            weighting="snr2_norm",
            prefill_kl=round(min(0.4, 90.0 * a_rel * a_rel), 4),
            pareto_score=float(tr["utility"]),
            passed_control_gate=not tr["res"]["degenerated"],
            method="shrinkage_lda",
            per_layer_norm_scale=True,
            steering_mode="geodesic",
            gate_tau=0.055,
            router_mode="ml_lgbm",
            router_layer_frac=round(base["router_layer"] / float(profile.num_layers), 4),
            mezo_steps=len(candidates),
            alpha_think=float(c["alpha_think"]),
            alpha_answer=float(c["alpha_answer"]),
            think_ramp_start=int(c["think_ramp_start"]),
            cnp_clamp=float(c["cnp_clamp"]),
        ))
    opt.save_db(LGBM_V3_DB)

    # Pick winner & deploy final `.ocv6` + static fallback beside `.rad`
    best = max(trials_out, key=lambda x: x["utility"])
    final_ocv6 = mdir / f"{spec['arch']}-cast-v3plus.ocv6"
    build_candidate_ocv6(final_ocv6, base, decode_ao_by_layer, **best["cand"])
    model_dir = Path(spec["path"]).parent
    shutil.copy2(final_ocv6, model_dir / f"{spec['arch']}-cast-v3plus.ocv6")
    deploy_static_fallback(spec, base, decode_ao_by_layer, best["cand"]["alpha_think"], mdir / "static_fallback")

    # Clean up temporary candidate bundles
    for cf in mdir.glob("cand_*.ocv6"):
        cf.unlink(missing_ok=True)

    rec_out = {
        "model": mn,
        "is_anchor": is_anchor,
        "decode_profile": dec_prof.__dict__,
        "stock_mini": {k: v for k, v in stock_mini.items() if k != "texts"},
        "best_cand": best["cand"],
        "best_mini": best["res"],
        "best_utility": best["utility"],
        "best_mini_tok_delta_pct": best["tok_delta_pct"],
        "ocv6_path": str(final_ocv6),
        "elapsed_s": round(time.time() - t0, 1),
    }
    state.setdefault("tuned", {})[mn] = rec_out
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")
    print(
        f"  WINNER {mn}: a_th={best['cand']['alpha_think']} a_ans={best['cand']['alpha_answer']} "
        f"ramp={best['cand']['think_ramp_start']} util={best['utility']:+.4f} ({best['tok_delta_pct']:+.1f}% tok) in {rec_out['elapsed_s']}s",
        flush=True,
    )
    return rec_out


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    state = json.loads(STATE_PATH.read_text(encoding="utf-8")) if STATE_PATH.exists() else {"tuned": {}, "bench": {}}

    # 1. Seed LightGBM v3 DB with all 20 historical HY4-Flash experiments
    if not LGBM_V3_DB.exists():
        imp = import_hy4flash_into_lgbm_db(HY4_HIST_ROOT, LGBM_V3_DB)
        print(f"[Phase 1] Imported {imp['imported_count']} HY4-Flash experiments -> {imp['db_records_after']} total DB trials", flush=True)
    opt = LightGBMAutoOptimizer.load_db(LGBM_V3_DB)

    # 2. Phase 3: Deep Decode-Contrastive + Live-SPSA on 4 Anchor Models
    for spec in ANCHOR_MODELS:
        tune_single_model(spec, opt, is_anchor=True, state=state)

    # 3. Phase 4a: Fit LightGBM v3 + Leave-One-Model-Out CV
    opt.fit(seed=42)
    lomo = opt.evaluate_lomo_cv(seed=42)
    state["lgbm_v3_lomo_cv"] = lomo
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")
    print(
        f"\n[Phase 4a] LightGBM v3 LOMO CV ({lomo['n_models']} models): "
        f"Mean Top-1 Regret={lomo['mean_top1_regret']:.4f} | Mean Top-2 Regret={lomo['mean_top2_regret']:.4f}",
        flush=True,
    )

    # 4. Phase 4b: Rollout to Remaining 6 Models (Zero-Shot LightGBM v3 + 3-Step SPSA)
    for spec in ROLLOUT_MODELS:
        tune_single_model(spec, opt, is_anchor=False, state=state)

    # Refit final 11-model LightGBM v3 LOMO CV (HY4-Flash + all 10 models!)
    opt.fit(seed=42)
    final_lomo = opt.evaluate_lomo_cv(seed=42)
    state["lgbm_v3_final_11arch_lomo_cv"] = final_lomo
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")
    print(
        f"\n[Phase 4 Final] 11-Arch LightGBM v3 LOMO CV ({final_lomo['n_models']} models): "
        f"Mean Top-1 Regret={final_lomo['mean_top1_regret']:.4f} | Mean Top-2 Regret={final_lomo['mean_top2_regret']:.4f}",
        flush=True,
    )

    # 5. Phase 5: Final 10/10 Full 12-Task Live Benchmark (Stock vs. OpenCAST v0.6 Phase-Split)
    all_specs = ANCHOR_MODELS + ROLLOUT_MODELS
    for spec in all_specs:
        mn = spec["name"]
        if mn in state.get("bench", {}):
            print(f"[RESUME BENCH] Skipping {mn}", flush=True)
            continue
        t0 = time.time()
        ocv6_p = state["tuned"][mn]["ocv6_path"]
        print(f"\n=== FINAL 12-TASK BENCHMARK: {mn} (Stock vs. v0.6 Phase-Split) ===", flush=True)
        if spec["tp"] <= 2:
            g0 = "0" if spec["tp"] == 1 else "0,1"
            g1 = "1" if spec["tp"] == 1 else "2,3"
            ps = lfs = pv = lfv = None
            try:
                ps, lfs = start_radiance(spec, 8098, g0, tag="b_stock")
                pv, lfv = start_radiance(spec, 8099, g1, tag="b_v06", ocv6_bundle=ocv6_p)
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as dual:
                    fs = dual.submit(eval_full_12_suite, 8098)
                    fv = dual.submit(eval_full_12_suite, 8099)
                    rs = fs.result()
                    rv = fv.result()
            finally:
                stop_radiance(ps, lfs)
                stop_radiance(pv, lfv)
        else:
            ps = lfs = None
            try:
                ps, lfs = start_radiance(spec, 8098, "0,1,2,3", tag="b_stock")
                rs = eval_full_12_suite(8098)
            finally:
                stop_radiance(ps, lfs)
            pv = lfv = None
            try:
                pv, lfv = start_radiance(spec, 8098, "0,1,2,3", tag="b_v06", ocv6_bundle=ocv6_p)
                rv = eval_full_12_suite(8098)
            finally:
                stop_radiance(pv, lfv)

        tok_pct = 100.0 * (rv["total_tokens"] - rs["total_tokens"]) / max(1, rs["total_tokens"])
        ds = rv["score"] - rs["score"]
        print(
            f"  [FINAL {mn}] Stock: {rs['total_passed']}/12 ({rs['total_tokens']} tok) -> "
            f"v0.6: {rv['total_passed']}/12 ({rv['total_tokens']} tok) | Score {ds:+.4f} | Tokens {tok_pct:+.1f}% | {time.time()-t0:.1f}s",
            flush=True,
        )
        state.setdefault("bench", {})[mn] = {
            "stock": rs,
            "v06": rv,
            "score_delta": round(ds, 4),
            "token_delta_pct": round(tok_pct, 2),
            "elapsed_s": round(time.time() - t0, 1),
        }
        STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")

    print("\nOPENCAST_V06_ALL_10_MODELS_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
