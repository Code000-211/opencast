#!/usr/bin/env python3
"""Per-model generation on the long agentic prefill set (run on iks).

Stage A  prefill tap   : sequential max_tokens=1 requests with OPENCAST_TAP_DIR -> one hidden row per example and layer
                         (rows are aligned by request order, so this stage is strictly sequential).
Stage B  stock rollout : concurrent (4) stock generations capped at --max-tokens: completion tokens, reasoning share,
                         finish reason (length = censored), tool-call names. Label material for the optimizer.

Output per model: $OPENCAST_WORK/long_gen/<model>/{meta.jsonl, stageA_meta.jsonl, stageB_ckpt.jsonl, tap_L<layer>.npy (float16 [N,E])}
Usage: . ~/rocm-env.sh && python3 gen_long_examples.py MODEL [--n 1000] [--stage A|B|AB] [--max-tokens 3072]
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

WORK_ROOT = Path(os.environ.get("OPENCAST_WORK", "/home/code/opencast_work"))

for p in (str(WORK_ROOT / "opencast_live"), str(WORK_ROOT), str(Path(__file__).resolve().parent)):
    if Path(p).exists() and p not in sys.path:
        sys.path.insert(0, p)

from run_v06_hy4flash_10arch import ANCHOR_MODELS, ROLLOUT_MODELS, start_radiance, stop_radiance  # noqa: E402

ALL = {m["name"]: m for m in ANCHOR_MODELS + ROLLOUT_MODELS}
V05 = WORK_ROOT / "opencast_v05_2k_10arch_packs"
OUT_ROOT = WORK_ROOT / "long_gen"
DATA = WORK_ROOT / "long_examples_1000.jsonl"


def lane_gpus(tp: int, lane: int) -> str:
    """Lane 0 = GPUs 0,1 ; lane 1 = GPUs 2,3 ; tp=4 always uses all four."""
    if tp == 4:
        return "0,1,2,3"
    base = 2 * lane
    return str(base) if tp == 1 else f"{base},{base + 1}"


def post(port: int, body: dict, timeout: int = 900) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def req_body(ex: dict, max_tokens: int) -> dict:
    return {"model": "target", "messages": ex["messages"], "tools": ex["tools"], "max_tokens": max_tokens, "temperature": 0.0}


def load_stage_a_cache(outdir: Path, exs: list[dict], layers: list[int], E: int) -> list[dict] | None:
    """Return cached Stage A rows if stageA_meta.jsonl and all tap_L*.npy match."""
    mp = outdir / "stageA_meta.jsonl"
    if not mp.exists():
        return None
    try:
        rows = [json.loads(line) for line in mp.open() if line.strip()]
    except Exception:  # noqa: BLE001
        return None
    if len(rows) != len(exs) or [r.get("id") for r in rows] != [e["example_id"] for e in exs]:
        return None
    n_ok = sum(1 for r in rows if r.get("ok"))
    for lid in layers:
        p = outdir / f"tap_L{lid}.npy"
        if not p.exists():
            return None
        try:
            arr = np.load(p, mmap_mode="r")
        except Exception:  # noqa: BLE001
            return None
        if arr.shape != (n_ok, E):
            return None
    return rows


def stage_a(spec: dict, exs: list[dict], layers: list[int], E: int, outdir: Path, lane: int = 0) -> list[dict]:
    cached = load_stage_a_cache(outdir, exs, layers, E)
    if cached is not None:
        n_ok = sum(1 for r in cached if r.get("ok"))
        print(f"  [A] RESUMED from cache ({n_ok}/{len(cached)} ok, {len(layers)} layers)", flush=True)
        return cached
    tap = WORK_ROOT / "taps" / f"longtap_{spec['name']}"
    shutil.rmtree(tap, ignore_errors=True)
    tap.mkdir(parents=True)
    gpus = lane_gpus(spec["tp"], lane)
    port = 8098 + lane
    proc = lf = None
    rows: list[dict] = []
    try:
        proc, lf = start_radiance(spec, port, gpus, tag=f"longA{lane}", tap_dir=str(tap), max_model_len=32768)
        t0 = time.time()
        for i, ex in enumerate(exs):
            t1 = time.time()
            try:
                d = post(port, req_body(ex, 1))
                u = d.get("usage") or {}
                rows.append({"id": ex["example_id"], "ok": True, "prompt_tokens": int(u.get("prompt_tokens", 0)), "prefill_s": round(time.time() - t1, 3)})
            except Exception as e:  # noqa: BLE001
                rows.append({"id": ex["example_id"], "ok": False, "err": str(e)[:160], "prefill_s": round(time.time() - t1, 3)})
            if (i + 1) % 100 == 0:
                print(f"  [A] {i+1}/{len(exs)} ({time.time()-t0:.0f}s)", flush=True)
    finally:
        stop_radiance(proc, lf)
    n_ok = sum(r["ok"] for r in rows)
    for lid in layers:
        f = tap / f"layer_{lid:02d}.bf16"
        raw = np.fromfile(f, dtype=np.uint16)
        n = raw.size // E
        if n != n_ok:
            raise RuntimeError(f"layer {lid}: {n} tapped rows != {n_ok} ok requests (alignment lost)")
        arr = (raw[: n * E].reshape(n, E).astype(np.uint32) << 16).view(np.float32).astype(np.float16)
        np.save(outdir / f"tap_L{lid}.npy", arr)
    shutil.rmtree(tap, ignore_errors=True)
    tmp_meta = outdir / "stageA_meta.jsonl.tmp"
    with tmp_meta.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    tmp_meta.replace(outdir / "stageA_meta.jsonl")
    return rows


def load_stage_b_ckpt(ckpt_path: Path) -> dict[str, dict]:
    res: dict[str, dict] = {}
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
        v = rec.get("B")
        if isinstance(k, str) and isinstance(v, dict) and "completion_tokens" in v:
            res[k] = v
    return res


def stage_b(spec: dict, exs: list[dict], max_tokens: int, outdir: Path, lane: int = 0) -> dict[str, dict]:
    ckpt_path = outdir / "stageB_ckpt.jsonl"
    res = load_stage_b_ckpt(ckpt_path)
    todo = [ex for ex in exs if ex["example_id"] not in res]
    if res:
        print(f"  [B] RESUMED from checkpoint: {len(res)}/{len(exs)} done, {len(todo)} remaining", flush=True)
    if not todo:
        return res
    gpus = lane_gpus(spec["tp"], lane)
    port = 8098 + lane
    proc = lf = None

    def one(ex: dict) -> tuple[str, dict]:
        t0 = time.time()
        try:
            d = post(port, req_body(ex, max_tokens))
            ch = d["choices"][0]
            m = ch["message"]
            rc = m.get("reasoning_content") or ""
            ct = int((d.get("usage") or {}).get("completion_tokens", 0))
            calls = [c["function"]["name"] for c in (m.get("tool_calls") or [])]
            return ex["example_id"], {"completion_tokens": ct, "reasoning_chars": len(rc), "content_chars": len(m.get("content") or ""),
                                      "finish_reason": ch.get("finish_reason", ""), "tool_calls": calls, "gen_s": round(time.time() - t0, 2)}
        except Exception as e:  # noqa: BLE001
            return ex["example_id"], {"error": str(e)[:160], "gen_s": round(time.time() - t0, 2)}

    try:
        proc, lf = start_radiance(spec, port, gpus, tag=f"longB{lane}", max_model_len=32768)
        t0 = time.time()
        done_count = len(res)
        with ckpt_path.open("a") as ckpt_fh, concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(one, ex) for ex in todo]
            for fut in concurrent.futures.as_completed(futs):
                k, v = fut.result()
                res[k] = v
                ckpt_fh.write(json.dumps({"id": k, "B": v}) + "\n")
                ckpt_fh.flush()
                done_count += 1
                if done_count % 100 == 0 or done_count == len(exs):
                    print(f"  [B] {done_count}/{len(exs)} ({time.time()-t0:.0f}s)", flush=True)
    finally:
        stop_radiance(proc, lf)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--stride", type=int, default=1, help="take every k-th example (pilot)")
    ap.add_argument("--stage", default="AB")
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--lane", type=int, default=0)
    ap.add_argument("--skip-done", action="store_true")
    a = ap.parse_args()
    spec = ALL[a.model]
    exs = [json.loads(l) for l in open(DATA)][:: a.stride][: a.n]
    man = json.loads((V05 / a.model / "v05_manifest.json").read_text())
    E = int(man["profile"]["hidden_dim"])
    layers = sorted(set(int(x) for x in man["fusion_layers"]) | set(range(int(man["band_range"][0]), int(man["band_range"][1]) + 1)))
    outdir = OUT_ROOT / a.model
    outdir.mkdir(parents=True, exist_ok=True)
    mp = outdir / "meta.jsonl"
    if a.skip_done and mp.exists() and sum(1 for _ in open(mp)) >= len(exs):
        print(f"[SKIP] {a.model} already done", flush=True)
        return
    print(f"{a.model}: {len(exs)} examples, layers {layers}, E={E}, stage {a.stage}", flush=True)
    t0 = time.time()
    rowsA = stage_a(spec, exs, layers, E, outdir, a.lane) if "A" in a.stage else [{"id": e["example_id"]} for e in exs]
    tA = time.time() - t0
    resB: dict[str, dict] = {}
    if "B" in a.stage:
        t1 = time.time()
        resB = stage_b(spec, exs, a.max_tokens, outdir, a.lane)
        tB = time.time() - t1
    else:
        tB = 0.0
    tmp_final = outdir / "meta.jsonl.tmp"
    with tmp_final.open("w") as fh:
        for ex, r in zip(exs, rowsA):
            fh.write(json.dumps({"id": ex["example_id"], "task": ex["task"], "split": ex["split"], "turn_idx": ex["turn_idx"],
                                 "prompt_tokens_ref": ex["prompt_tokens_ref"], "A": r, "B": resB.get(ex["example_id"])}) + "\n")
    tmp_final.replace(outdir / "meta.jsonl")
    ok = [r for r in rowsA if r.get("ok")]
    print(f"DONE {a.model}: A ok {len(ok)}/{len(rowsA)} in {tA:.0f}s ({tA/max(1,len(exs)):.2f}s/ex) | B {len(resB)} in {tB:.0f}s ({tB/max(1,len(exs)):.2f}s/ex)", flush=True)
    if resB:
        v = [r for r in resB.values() if "completion_tokens" in r]
        print(f"  B: errors {len(resB)-len(v)} | mean tokens {np.mean([r['completion_tokens'] for r in v]):.0f} | truncated {sum(r['finish_reason']=='length' for r in v)}/{len(v)}", flush=True)


if __name__ == "__main__":
    main()
