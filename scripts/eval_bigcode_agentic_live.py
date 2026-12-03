#!/usr/bin/env python3
"""Fast Dual-GPU Batched Live Benchmark: Stock vs. OpenCAST v0.5 on
BigCodeBench-Hard + Long Multi-Turn Agentic Traces.

Runs Stock and OpenCAST v0.5 side-by-side on separate GPU pairs (for tp=1/2)
using 4-way concurrent request batching (`max-num-seqs: 4`).
"""
from __future__ import annotations

import concurrent.futures
import importlib.util
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

# Allow running both locally and on iks (/tmp/opencast_live)
for p in ("/tmp/opencast_live", "/tmp", str(Path(__file__).resolve().parents[1])):
    if Path(p).exists() and p not in sys.path:
        sys.path.insert(0, p)

from opencast.optimize.bigcode_agentic_eval import (
    BUILTIN_BIGCODEBENCH_HARD_TASKS,
    BigCodeTask,
    build_agentic_long_trace_tasks,
    load_bigcodebench_hard,
    verify_agentic_trace,
    verify_bigcodebench_solution,
)


RAD_BIN = "/home/code/gemma4_bin/radiance"
RAD_HOME = "/home/code/gemma4_bin/radiance_home"

DEFAULT_BENCH_MODELS = [
    {
        "name": "minicpm5-2b-iq8r",
        "path": "/home/code/models/minicpm5-2b-iq8r/minicpm5-2b-iq8r.rad",
        "v05_dropin": "/tmp/opencast_v05_2k_10arch_packs/minicpm5-2b-iq8r/universal_dropin",
        "tp": 1,
        "max_model_len": 8192,
    },
    {
        "name": "ling-3.0-tiny-iq8r",
        "path": "/home/code/models/ling-3.0-tiny-iq8r/ling-3.0-tiny-iq8r.rad",
        "v05_dropin": "/tmp/opencast_v05_2k_10arch_packs/ling-3.0-tiny-iq8r/universal_dropin",
        "tp": 1,
        "max_model_len": 8192,
    },
    {
        "name": "inkling-2-mini-iq4r",
        "path": "/home/code/models/inkling-2-mini-iq4r-v4/inkling-2-mini-iq4r-v4.rad",
        "v05_dropin": "/tmp/opencast_v05_2k_10arch_packs/inkling-2-mini-iq4r/universal_dropin",
        "tp": 1,
        "max_model_len": 8192,
    },
    {
        "name": "gemma4-26b-a4b-dflash-i8",
        "path": "/home/code/models/gemma4-26b-a4b-dflash-i8/gemma4-26b-a4b-dflash-i8.rad",
        "v05_dropin": "/tmp/opencast_v05_2k_10arch_packs/gemma4-26b-a4b-dflash-i8/universal_dropin",
        "tp": 2,
        "max_model_len": 8192,
    },
    {
        "name": "qwen3.6-35b-a3b-iq8r",
        "path": "/home/code/models/qwen3.6-35b-a3b-iq8r/qwen3.6-35b-a3b-iq8r.rad",
        "v05_dropin": "/tmp/opencast_v05_2k_10arch_packs/qwen3.6-35b-a3b-iq8r/universal_dropin",
        "tp": 2,
        "max_model_len": 8192,
    },
    {
        "name": "flint-iq8r",
        "path": "/home/code/models/flint-iq8r/flint-iq8r.rad",
        "v05_dropin": "/tmp/opencast_v05_2k_10arch_packs/flint-iq8r/universal_dropin",
        "tp": 2,
        "max_model_len": 8192,
    },
    {
        "name": "qwen3.8-27b-iq4r",
        "path": "/home/code/models/qwen3.8-27b-iqr-v4/qwen3.8-27b-iq4r-v4.rad",
        "v05_dropin": "/tmp/opencast_v05_2k_10arch_packs/qwen3.8-27b-iq4r/universal_dropin",
        "tp": 2,
        "max_model_len": 8192,
    },
    {
        "name": "gemma4-31b-exl3",
        "path": "/home/code/models/gemma4-31b-exl3/gemma4-31b-exl3-4.89bpw.rad",
        "v05_dropin": "/tmp/opencast_v05_2k_10arch_packs/gemma4-31b-exl3/universal_dropin",
        "tp": 2,
        "max_model_len": 8192,
    },
    {
        "name": "muse-glimmer-30b-iq4r-v4",
        "path": "/home/code/models/muse-glimmer-30b-iq4r-v4/muse-glimmer-30b-iq4r-v4-df2.rad",
        "v05_dropin": "/tmp/opencast_v05_2k_10arch_packs/muse-glimmer-30b-iq4r-v4/universal_dropin",
        "tp": 2,
        "max_model_len": 8192,
    },
    {
        "name": "qwen3.8-next-flash-iqr-v4",
        "path": "/home/code/models/qwen3.8-next-flash-iqr-v4/qwen3.8-next-flash-iqr-v4.rad",
        "v05_dropin": "/tmp/opencast_v05_2k_10arch_packs/qwen3.8-next-flash-iqr-v4/universal_dropin",
        "tp": 4,
        "max_model_len": 8192,
    },
]


def _libs_available(libs: list[str]) -> bool:
    for lib in libs:
        root = lib.split(".")[0]
        if importlib.util.find_spec(root) is None:
            return False
    return True


def select_runnable_bigcode_tasks(n_hf_extra: int = 6) -> list[BigCodeTask]:
    """Always include the 6 stdlib-only BigCodeBench-Hard tasks + up to `n_hf_extra`
    official HF `bigcode/bigcodebench-hard` tasks whose dependencies are installed."""
    selected: list[BigCodeTask] = list(BUILTIN_BIGCODEBENCH_HARD_TASKS)
    try:
        hf_tasks = load_bigcodebench_hard(
            limit=40,
            allow_network=True,
            cache_path="/tmp/bigcodebench_hard_cache.json",
        )
        added = 0
        for t in hf_tasks:
            if t.source.startswith("builtin"):
                continue
            if _libs_available(t.libs):
                selected.append(t)
                added += 1
                if added >= n_hf_extra:
                    break
    except Exception:
        pass
    return selected


def start_radiance(
    spec: dict[str, Any],
    port: int,
    gpu_ids: str,
    v05_dropin_dir: str | None,
    tag: str,
) -> tuple[subprocess.Popen, Any]:
    yaml_p = Path(f"/tmp/serve_bcb_{spec['name']}_{port}_{tag}.yaml")
    log_p = Path(f"/tmp/rad_bcb_{spec['name']}_{port}_{tag}.log")
    if v05_dropin_dir:
        overlay = Path(f"/tmp/v05_cvec_home_{spec['name']}")
        overlay.mkdir(parents=True, exist_ok=True)
        vec_link = overlay / "vectors"
        if vec_link.is_symlink() or vec_link.exists():
            vec_link.unlink()
        vec_link.symlink_to(Path(v05_dropin_dir))
        rad_home_val = f"{overlay}:{RAD_HOME}"
        cvec_block = "    control-vector: on\n    control-vector-variant: auto\n"
    else:
        rad_home_val = RAD_HOME
        cvec_block = "    control-vector: off\n"
    yaml_p.write_text(
        f"server:\n"
        f"  host: 127.0.0.1\n"
        f"  port: {port}\n"
        f"  radiance-home: {rad_home_val}\n"
        f"  kernels: libr4d,exl3i,libavx\n"
        f"memory:\n"
        f"  gpu-headroom-mib: 1024\n"
        f"models:\n"
        f"  target:\n"
        f"    model: {spec['path']}\n"
        f"    tp: {spec['tp']}\n"
        f"    max-model-len: {spec.get('max_model_len', 8192)}\n"
        f"    max-num-seqs: 4\n"
        f"    mm-max-patches: 0\n"
        f"{cvec_block}",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env.pop("HIP_VISIBLE_DEVICES", None)
    env["ROCR_VISIBLE_DEVICES"] = gpu_ids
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
    raise TimeoutError(f"Radiance failed to start on port {port} ({spec['name']} {tag})")


def stop_radiance(proc: subprocess.Popen, log_f: Any) -> None:
    try:
        proc.terminate()
        proc.wait(timeout=10)
    except Exception:
        proc.kill()
    try:
        log_f.close()
    except Exception:
        pass


def chat_complete(port: int, prompt: str, max_tokens: int = 3072, timeout: int = 180) -> dict[str, Any]:
    body = json.dumps({
        "model": "target",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    content = (msg.get("content") or "")
    reasoning = (msg.get("reasoning_content") or "")
    full_text = f"<think>\n{reasoning}\n</think>\n{content}" if reasoning else content
    usage = data.get("usage") or {}
    return {
        "text": full_text,
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "finish_reason": data["choices"][0].get("finish_reason", ""),
        "elapsed_s": round(time.time() - t0, 2),
    }


def eval_on_port(
    port: int,
    bcb_tasks: list[BigCodeTask],
    agentic_tasks: list[Any],
    max_workers: int = 4,
) -> dict[str, Any]:
    def _run_bcb(task: BigCodeTask) -> dict[str, Any]:
        out = chat_complete(port, task.prompt, max_tokens=3072)
        ver = verify_bigcodebench_solution(out["text"], task.test_code, task.entry_point)
        return {
            "task_id": task.task_id,
            "source": task.source,
            "passed": ver["passed"],
            "tokens": out["completion_tokens"],
            "finish_reason": out["finish_reason"],
            "elapsed_s": out["elapsed_s"],
        }

    def _run_ag(task: Any) -> dict[str, Any]:
        out = chat_complete(port, task.prompt, max_tokens=2048)
        ver = verify_agentic_trace(task, out["text"])
        return {
            "task_id": task.task_id,
            "domain": task.domain,
            "passed": ver["passed"],
            "tokens": out["completion_tokens"],
            "finish_reason": out["finish_reason"],
            "elapsed_s": out["elapsed_s"],
            "detail": ver.get("detail", ""),
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        bcb_futs = [pool.submit(_run_bcb, t) for t in bcb_tasks]
        ag_futs = [pool.submit(_run_ag, t) for t in agentic_tasks]
        bcb_res = [f.result() for f in bcb_futs]
        ag_res = [f.result() for f in ag_futs]

    bcb_pass = sum(1 for r in bcb_res if r["passed"])
    ag_pass = sum(1 for r in ag_res if r["passed"])
    total_pass = bcb_pass + ag_pass
    total_n = len(bcb_res) + len(ag_res)
    total_toks = sum(r["tokens"] for r in bcb_res) + sum(r["tokens"] for r in ag_res)
    return {
        "bcb_passed": bcb_pass,
        "bcb_total": len(bcb_res),
        "agentic_passed": ag_pass,
        "agentic_total": len(ag_res),
        "total_passed": total_pass,
        "total_n": total_n,
        "score": round(total_pass / max(1, total_n), 4),
        "total_tokens": total_toks,
        "bcb_results": bcb_res,
        "agentic_results": ag_res,
    }


def main() -> None:
    out_path = Path("/tmp/bigcode_agentic_live_results.json")
    bcb_tasks = select_runnable_bigcode_tasks(n_hf_extra=6)
    agentic_tasks = build_agentic_long_trace_tasks()
    print(
        f"Loaded {len(bcb_tasks)} BigCodeBench-Hard tasks + {len(agentic_tasks)} Long Agentic Traces",
        flush=True,
    )

    if out_path.exists():
        summary = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        summary = {
            "bcb_task_ids": [t.task_id for t in bcb_tasks],
            "agentic_task_ids": [t.task_id for t in agentic_tasks],
            "models": {},
        }

    for spec in DEFAULT_BENCH_MODELS:
        mn = spec["name"]
        if mn in summary["models"]:
            print(f"[RESUME] Skipping already-evaluated {mn}", flush=True)
            continue
        t0 = time.time()
        print(f"\n=== LIVE BENCHMARK: {mn} (tp={spec['tp']}) ===", flush=True)

        if spec["tp"] >= 4:
            # 4-GPU model: run Stock then OpenCAST v0.5 sequentially on all 4 GPUs
            p_stock = lf_stock = None
            try:
                p_stock, lf_stock = start_radiance(spec, 8098, "0,1,2,3", None, "stock")
                r_stock = eval_on_port(8098, bcb_tasks, agentic_tasks, 4)
            finally:
                if p_stock is not None:
                    stop_radiance(p_stock, lf_stock)
            p_v05 = lf_v05 = None
            try:
                p_v05, lf_v05 = start_radiance(spec, 8098, "0,1,2,3", spec["v05_dropin"], "v05")
                r_v05 = eval_on_port(8098, bcb_tasks, agentic_tasks, 4)
            finally:
                if p_v05 is not None:
                    stop_radiance(p_v05, lf_v05)
        else:
            gpu_stock = "0" if spec["tp"] == 1 else "0,1"
            gpu_v05 = "1" if spec["tp"] == 1 else "2,3"
            p_stock = lf_stock = p_v05 = lf_v05 = None
            try:
                p_stock, lf_stock = start_radiance(spec, 8098, gpu_stock, None, "stock")
                p_v05, lf_v05 = start_radiance(spec, 8099, gpu_v05, spec["v05_dropin"], "v05")
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as dual:
                    f_stock = dual.submit(eval_on_port, 8098, bcb_tasks, agentic_tasks, 4)
                    f_v05 = dual.submit(eval_on_port, 8099, bcb_tasks, agentic_tasks, 4)
                    r_stock = f_stock.result()
                    r_v05 = f_v05.result()
            finally:
                if p_stock is not None:
                    stop_radiance(p_stock, lf_stock)
                if p_v05 is not None:
                    stop_radiance(p_v05, lf_v05)

        tok_delta_pct = (
            100.0 * (r_v05["total_tokens"] - r_stock["total_tokens"]) / max(1, r_stock["total_tokens"])
        )
        score_delta = r_v05["score"] - r_stock["score"]
        print(
            f"  [{mn}] Stock: {r_stock['total_passed']}/{r_stock['total_n']} (BCB {r_stock['bcb_passed']}/{r_stock['bcb_total']}, "
            f"Agentic {r_stock['agentic_passed']}/{r_stock['agentic_total']}, {r_stock['total_tokens']} tok)\n"
            f"  [{mn}] v0.5 : {r_v05['total_passed']}/{r_v05['total_n']} (BCB {r_v05['bcb_passed']}/{r_v05['bcb_total']}, "
            f"Agentic {r_v05['agentic_passed']}/{r_v05['agentic_total']}, {r_v05['total_tokens']} tok) | "
            f"Score {score_delta:+.4f} | Tokens {tok_delta_pct:+.1f}% | {time.time()-t0:.1f}s",
            flush=True,
        )
        summary["models"][mn] = {
            "stock": r_stock,
            "v05": r_v05,
            "score_delta": round(score_delta, 4),
            "token_delta_pct": round(tok_delta_pct, 2),
            "elapsed_s": round(time.time() - t0, 1),
        }
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nBIGCODE_AGENTIC_LIVE_BENCH_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
