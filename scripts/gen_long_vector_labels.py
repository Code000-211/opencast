#!/usr/bin/env python3
"""Stage C: measure 4 vector settings on the ~15-20% longest/censored turns from Stage B.

Produces paired (stock vs. vector-arm) rollout labels for router/optimizer training:
  - completion_tokens, reasoning_chars, content_chars, finish_reason, tool_calls, gen_s
  - paired token delta vs. Stage B stock rollout
  - tool-call preservation vs. Stage B stock rollout

Reads:
  $OPENCAST_WORK/long_gen/<model>/meta.jsonl
  $OPENCAST_WORK/long_examples_1000.jsonl
  Base `.ocv6` bundle from opencast_v061/<model>/*.ocv6 (preferred) or opencast_v06_10arch/<model>/*.ocv6

Writes:
  $OPENCAST_WORK/long_gen/<model>/stageC_<arm>_ckpt.jsonl   (incremental checkpoint per arm)
  $OPENCAST_WORK/long_gen/<model>/stageC_vectors.jsonl      (merged per-turn table)
  $OPENCAST_WORK/long_gen/<model>/stageC_summary.json       (per-arm aggregate stats)

Usage:
  . ~/rocm-env.sh && python3 gen_long_vector_labels.py MODEL [--lane 0] [--top-k 200] [--max-tokens 3072]
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

WORK_ROOT = Path(os.environ.get("OPENCAST_WORK", "/home/code/opencast_work"))

for p in (str(WORK_ROOT / "opencast_live"), str(WORK_ROOT), str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])):
    if Path(p).exists() and p not in sys.path:
        sys.path.insert(0, p)

from gen_long_examples import ALL, DATA, OUT_ROOT, lane_gpus, post, req_body  # noqa: E402
from opencast.export.ocv6_bundle import OCV6_HEADER_FMT  # noqa: E402
from run_v06_hy4flash_10arch import start_radiance, stop_radiance  # noqa: E402

HEADER_SIZE = struct.calcsize(OCV6_HEADER_FMT)

VECTOR_ARMS: dict[str, dict[str, Any]] = {
    "mild": {"alpha_think": 0.030, "alpha_answer": 0.008, "think_ramp_start": 256, "think_ramp_end": 1536, "cnp_clamp": 0.16, "ood_max_orth_res": 0.65},
    "mid": {"alpha_think": 0.050, "alpha_answer": 0.015, "think_ramp_start": 192, "think_ramp_end": 1280, "cnp_clamp": 0.16, "ood_max_orth_res": 0.65},
    "strong": {"alpha_think": 0.080, "alpha_answer": 0.020, "think_ramp_start": 128, "think_ramp_end": 1024, "cnp_clamp": 0.16, "ood_max_orth_res": 0.65},
    "think_only": {"alpha_think": 0.065, "alpha_answer": 0.000, "think_ramp_start": 128, "think_ramp_end": 1024, "cnp_clamp": 0.16, "ood_max_orth_res": 0.65},
}


def find_base_bundle(model_name: str) -> Path:
    for root in (WORK_ROOT / "opencast_v061", WORK_ROOT / "opencast_v06_10arch"):
        mdir = root / model_name
        if mdir.is_dir():
            found = sorted(mdir.glob("*.ocv6"))
            if found:
                return found[0]
    raise FileNotFoundError(f"No base .ocv6 bundle found for {model_name} under {WORK_ROOT}")


def patch_ocv6_header(base_bundle: Path, out_bundle: Path, overrides: dict[str, Any]) -> Path:
    """Copy an .ocv6 bundle and patch only the 88-byte header parameters."""
    raw = bytearray(base_bundle.read_bytes())
    if len(raw) < HEADER_SIZE:
        raise ValueError(f"{base_bundle} too small ({len(raw)} bytes)")
    fields = list(struct.unpack(OCV6_HEADER_FMT, raw[:HEADER_SIZE]))
    # OCV6_HEADER_FMT indices:
    # 0:magic, 1:ver, 2:n_layers, 3:E, 4:R, 5:X, 6:router_layer, 7:lo_layer, 8:hi_layer, 9:K,
    # 10:think_ramp_start, 11:think_ramp_end, 12:think_phase_cap,
    # 13:alpha_think, 14:alpha_answer, 15:cnp_clamp, 16:pid_gain, 17:pid_decay,
    # 18:ood_max_orth_res, 19:min_route_margin, 20:think_end_id, 21:reserved
    if fields[0] != b"OCV6":
        raise ValueError(f"{base_bundle}: bad magic {fields[0]!r}")
    idx_map = {
        "think_ramp_start": 10,
        "think_ramp_end": 11,
        "think_phase_cap": 12,
        "alpha_think": 13,
        "alpha_answer": 14,
        "cnp_clamp": 15,
        "pid_gain": 16,
        "pid_decay": 17,
        "ood_max_orth_res": 18,
        "min_route_margin": 19,
    }
    for k, v in overrides.items():
        if k in idx_map:
            i = idx_map[k]
            fields[i] = int(v) if i <= 12 else float(v)
    raw[:HEADER_SIZE] = struct.pack(OCV6_HEADER_FMT, *fields)
    out_bundle.parent.mkdir(parents=True, exist_ok=True)
    out_bundle.write_bytes(raw)
    return out_bundle


def select_long_turns(meta_path: Path, top_k: int, min_tokens: int) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in meta_path.open() if line.strip()]
    valid = [r for r in rows if isinstance(r.get("B"), dict) and "completion_tokens" in r["B"]]
    # Prioritize censored (finish_reason == "length") and longest completion_tokens
    valid.sort(key=lambda r: (r["B"].get("finish_reason") == "length", int(r["B"]["completion_tokens"])), reverse=True)
    above = [r for r in valid if r["B"].get("finish_reason") == "length" or int(r["B"]["completion_tokens"]) >= min_tokens]
    selected = above[:top_k] if len(above) >= top_k else valid[:top_k]
    return selected


def load_arm_ckpt(ckpt_path: Path) -> dict[str, dict[str, Any]]:
    res: dict[str, dict[str, Any]] = {}
    if not ckpt_path.exists():
        return res
    for line in ckpt_path.open():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        k = rec.get("id")
        v = rec.get("out")
        if isinstance(k, str) and isinstance(v, dict) and "completion_tokens" in v:
            res[k] = v
    return res


def run_arm(
    spec: dict[str, Any],
    arm_name: str,
    bundle_path: Path,
    exs: list[dict[str, Any]],
    max_tokens: int,
    outdir: Path,
    lane: int,
) -> dict[str, dict[str, Any]]:
    ckpt_path = outdir / f"stageC_{arm_name}_ckpt.jsonl"
    res = load_arm_ckpt(ckpt_path)
    todo = [ex for ex in exs if ex["example_id"] not in res]
    if res:
        print(f"  [C:{arm_name}] RESUMED {len(res)}/{len(exs)} done, {len(todo)} remaining", flush=True)
    if not todo:
        return res

    gpus = lane_gpus(spec["tp"], lane)
    port = 8098 + lane
    proc = lf = None

    def one(ex: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        t0 = time.time()
        try:
            d = post(port, req_body(ex, max_tokens))
            ch = d["choices"][0]
            m = ch["message"]
            rc = m.get("reasoning_content") or ""
            ct = int((d.get("usage") or {}).get("completion_tokens", 0))
            calls = [c["function"]["name"] for c in (m.get("tool_calls") or [])]
            return ex["example_id"], {
                "completion_tokens": ct,
                "reasoning_chars": len(rc),
                "content_chars": len(m.get("content") or ""),
                "finish_reason": ch.get("finish_reason", ""),
                "tool_calls": calls,
                "gen_s": round(time.time() - t0, 2),
            }
        except Exception as e:  # noqa: BLE001
            return ex["example_id"], {"error": str(e)[:160], "gen_s": round(time.time() - t0, 2)}

    try:
        proc, lf = start_radiance(
            spec, port, gpus, tag=f"longC_{arm_name}_{lane}", ocv6_bundle=str(bundle_path), max_model_len=32768
        )
        t0 = time.time()
        done_count = len(res)
        with ckpt_path.open("a") as ckpt_fh, concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(one, ex) for ex in todo]
            for fut in concurrent.futures.as_completed(futs):
                k, v = fut.result()
                res[k] = v
                ckpt_fh.write(json.dumps({"id": k, "out": v}) + "\n")
                ckpt_fh.flush()
                done_count += 1
                if done_count % 50 == 0 or done_count == len(exs):
                    print(f"  [C:{arm_name}] {done_count}/{len(exs)} ({time.time()-t0:.0f}s)", flush=True)
    finally:
        stop_radiance(proc, lf)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=sorted(ALL))
    ap.add_argument("--lane", type=int, default=0)
    ap.add_argument("--top-k", type=int, default=200)
    ap.add_argument("--min-tokens", type=int, default=1024)
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--arms", nargs="+", default=list(VECTOR_ARMS.keys()), choices=list(VECTOR_ARMS.keys()))
    ap.add_argument("--skip-done", action="store_true")
    a = ap.parse_args()

    outdir = OUT_ROOT / a.model
    meta_path = outdir / "meta.jsonl"
    if not meta_path.exists():
        raise FileNotFoundError(f"Stage A/B output not found: {meta_path}")
    summary_path = outdir / "stageC_summary.json"
    if a.skip_done and summary_path.exists():
        print(f"SKIP {a.model} Stage C (already done)", flush=True)
        return 0

    spec = ALL[a.model]
    base_bundle = find_base_bundle(a.model)
    selected_meta = select_long_turns(meta_path, a.top_k, a.min_tokens)
    sel_ids = {r["id"] for r in selected_meta}
    ex_by_id = {}
    for line in DATA.open():
        ex = json.loads(line)
        if ex["example_id"] in sel_ids:
            ex_by_id[ex["example_id"]] = ex
    exs = [ex_by_id[r["id"]] for r in selected_meta if r["id"] in ex_by_id]
    n_cens = sum(1 for r in selected_meta if r["B"].get("finish_reason") == "length")
    print(
        f"{a.model} Stage C: {len(exs)} turns ({n_cens} stock-censored), base={base_bundle.name}, arms={a.arms}",
        flush=True,
    )

    arm_results: dict[str, dict[str, dict[str, Any]]] = {}
    bdir = outdir / "vec_bundles"
    for arm_name in a.arms:
        bp = patch_ocv6_header(base_bundle, bdir / f"{a.model}_{arm_name}.ocv6", VECTOR_ARMS[arm_name])
        arm_results[arm_name] = run_arm(spec, arm_name, bp, exs, a.max_tokens, outdir, a.lane)

    # Merge per-turn table + compute summary
    stock_by_id = {r["id"]: r["B"] for r in selected_meta}
    merged_tmp = outdir / "stageC_vectors.jsonl.tmp"
    with merged_tmp.open("w") as fh:
        for r in selected_meta:
            eid = r["id"]
            rec = {
                "id": eid,
                "task": r["task"],
                "split": r["split"],
                "turn_idx": r["turn_idx"],
                "stock": stock_by_id[eid],
                "arms": {arm: arm_results[arm].get(eid) for arm in a.arms},
            }
            fh.write(json.dumps(rec) + "\n")
    merged_tmp.replace(outdir / "stageC_vectors.jsonl")

    summary: dict[str, Any] = {
        "model": a.model,
        "base_bundle": str(base_bundle),
        "n_turns": len(exs),
        "n_stock_censored": n_cens,
        "stock_mean_tokens": round(float(np.mean([stock_by_id[e["example_id"]]["completion_tokens"] for e in exs])), 1),
        "arms": {},
    }
    for arm in a.arms:
        s_toks, a_toks = [], []
        a_cens = 0
        tool_match = 0
        tool_total = 0
        for e in exs:
            eid = e["example_id"]
            sb = stock_by_id[eid]
            ab = arm_results[arm].get(eid) or {}
            if "completion_tokens" not in ab:
                continue
            s_toks.append(int(sb["completion_tokens"]))
            a_toks.append(int(ab["completion_tokens"]))
            if ab.get("finish_reason") == "length":
                a_cens += 1
            if sb.get("tool_calls"):
                tool_total += 1
                if set(ab.get("tool_calls") or []) & set(sb["tool_calls"]):
                    tool_match += 1
        delta_pct = round(100.0 * (sum(a_toks) - sum(s_toks)) / max(1, sum(s_toks)), 2)
        summary["arms"][arm] = {
            "params": VECTOR_ARMS[arm],
            "n_ok": len(a_toks),
            "mean_tokens": round(float(np.mean(a_toks)), 1) if a_toks else 0.0,
            "delta_pct_vs_stock": delta_pct,
            "n_censored": a_cens,
            "tool_overlap": f"{tool_match}/{tool_total}",
        }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"DONE {a.model} Stage C:\n{json.dumps(summary['arms'], indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
