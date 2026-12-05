#!/usr/bin/env python3
"""Hy4-Flash token-effect calibration on iks: does a LONGER-budget suite show the ~-50% seen in real sessions?

26 tasks (6 BigCodeBench-Hard + 6 agentic + 8 AIME + 6 hard code), max_tokens=8192 (model len 16384),
2 repetitions, stock vs. Hy4-Flash `dev_think_exit`, run in parallel on GPU pairs 0,1 / 2,3.
Per task we store tokens, finish_reason (truncation!), pass/fail, reasoning share.
Paired token delta is reported ONLY over tasks that finished (finish_reason != 'length') in both arms,
because a truncated task cannot show a token saving.

Usage (on iks):  . ~/rocm-env.sh && python3 /tmp/run_hy4flash_calibration.py
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

WORK_ROOT = Path(os.environ.get("OPENCAST_WORK", "/home/code/opencast_work"))

for p in (str(WORK_ROOT / "opencast_live"), str(WORK_ROOT), str(Path(__file__).resolve().parent)):
    if Path(p).exists() and p not in sys.path:
        sys.path.insert(0, p)

import run_hy4flash_suite as hy  # noqa: E402
import run_v061_phase_split as suite  # noqa: E402
from opencast.optimize.bigcode_agentic_eval import (  # noqa: E402
    BUILTIN_BIGCODEBENCH_HARD_TASKS, build_agentic_long_trace_tasks, strip_think_blocks,
    verify_agentic_trace, verify_bigcodebench_solution,
)
from opencast.optimize.hard_frontier_eval import FRONTIER_CODE, FRONTIER_MATH  # noqa: E402
from opencast.optimize.heldout_eval import check_math_exact  # noqa: E402
from opencast.optimize.scorers import detect_degeneration, verify_python_code_probe  # noqa: E402

suite.MODEL_NAME = "hy4-flash"
MAX_TOK = 8192
OUT = WORK_ROOT / "opencast_hy4flash_calib"
STATE = OUT / "calib_state.json"
REPS = 2


def build_jobs() -> list[tuple[str, str, Any]]:
    jobs: list[tuple[str, str, Any]] = []
    jobs += [("bcb", t.task_id, t) for t in BUILTIN_BIGCODEBENCH_HARD_TASKS]
    jobs += [("agentic", t.task_id, t) for t in build_agentic_long_trace_tasks()]
    jobs += [("math", m[0], m) for m in FRONTIER_MATH]
    jobs += [("code", c[0], c) for c in FRONTIER_CODE]
    return jobs


def run_job(port: int, job: tuple[str, str, Any]) -> dict[str, Any]:
    kind, tid, item = job
    prompt = item.prompt if kind in ("bcb", "agentic") else item[1]
    o = suite.chat(port, prompt, MAX_TOK)
    degen, _ = detect_degeneration(o["text"])
    if kind == "bcb":
        ok = verify_bigcodebench_solution(o["text"], item.test_code, item.entry_point)["passed"]
    elif kind == "agentic":
        ok = bool(verify_agentic_trace(item, o["text"])["passed"])
    elif kind == "math":
        ok = check_math_exact(o["content"], o["reasoning"], item[2])
    else:
        ok = verify_python_code_probe(strip_think_blocks(o["text"]) or o["content"], item[2])
    total_chars = max(1, len(o["reasoning"]) + len(o["content"]))
    return {"id": tid, "kind": kind, "passed": bool(ok) and not degen, "degen": bool(degen), "tokens": o["tokens"],
            "truncated": o["finish_reason"] == "length", "think_share": round(len(o["reasoning"]) / total_chars, 3)}


def run_arm(arm: str, gpus: str, port: int) -> list[list[dict[str, Any]]]:
    proc = log = None
    try:
        proc, log = hy.start(arm, gpus, port)
        jobs = build_jobs()
        reps = []
        for r in range(REPS):
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                res = list(pool.map(lambda j: run_job(port, j), jobs))
            reps.append(res)
            print(f"  [{arm}] rep {r+1}: {sum(x['passed'] for x in res)}/{len(res)} tokens={sum(x['tokens'] for x in res)} "
                  f"truncated={sum(x['truncated'] for x in res)}", flush=True)
        return reps
    finally:
        suite.stop_radiance(proc, log)


def analyse(stock: list[list[dict]], steer: list[list[dict]]) -> dict[str, Any]:
    ids = [r["id"] for r in stock[0]]
    out: dict[str, Any] = {"n_tasks": len(ids)}
    # per-task mean over reps, finished-in-ALL-reps in BOTH arms
    both, ratios = [], []
    for i, tid in enumerate(ids):
        s = [rep[i] for rep in stock]
        c = [rep[i] for rep in steer]
        if not any(x["truncated"] for x in s + c):
            both.append(tid)
            ratios.append(np.mean([x["tokens"] for x in c]) / max(1.0, np.mean([x["tokens"] for x in s])))
    s_tok = [sum(x["tokens"] for x in rep) for rep in stock]
    c_tok = [sum(x["tokens"] for x in rep) for rep in steer]
    out.update({
        "stock_truncated_per_rep": [sum(x["truncated"] for x in rep) for rep in stock],
        "steer_truncated_per_rep": [sum(x["truncated"] for x in rep) for rep in steer],
        "stock_passed_per_rep": [sum(x["passed"] for x in rep) for rep in stock],
        "steer_passed_per_rep": [sum(x["passed"] for x in rep) for rep in steer],
        "stock_tokens_per_rep": s_tok, "steer_tokens_per_rep": c_tok,
        "total_token_delta_pct": round(100 * (np.mean(c_tok) - np.mean(s_tok)) / max(1.0, np.mean(s_tok)), 2),
        "n_finished_both": len(both),
        "finished_both_median_token_ratio": round(float(np.median(ratios)), 3) if ratios else None,
        "finished_both_mean_token_delta_pct": round(100 * (float(np.mean(ratios)) - 1), 2) if ratios else None,
        "stock_mean_think_share": round(float(np.mean([x["think_share"] for rep in stock for x in rep])), 3),
    })
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    hy.OUT = OUT
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fs = pool.submit(run_arm, "stock", "0,1", 8098)
        fc = pool.submit(run_arm, "dev_think_exit", "2,3", 8099)
        stock, steer = fs.result(), fc.result()
    res = analyse(stock, steer)
    STATE.write_text(json.dumps({"analysis": res, "stock": stock, "dev_think_exit": steer,
                                 "elapsed_s": round(time.time() - t0, 1)}, indent=2))
    print("\nANALYSIS " + json.dumps(res, indent=2), flush=True)
    print("\nHY4FLASH_CALIBRATION_DONE", flush=True)


if __name__ == "__main__":
    main()
