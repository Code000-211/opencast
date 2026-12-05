#!/usr/bin/env python3
"""OpenCAST v0.6.1 — corrected phase-split evaluation (run on iks).

Differences to run_v06_hy4flash_10arch.py (see examples/opencast_v06_10arch/README.md):
  * Plugin hook keeps state PER SEQUENCE and switches on the real `</think>` token
    (token id discovered per model from the live server, written into the .ocv6 header v2).
  * Candidate selection happens on a SELECTION suite (4 AIME + 4 hard code tasks) that is
    DISJOINT from the final held-out suite (6 BigCodeBench-Hard + 6 Agentic traces).
  * Stock is measured twice (selection and held-out) so run-to-run noise is visible.
  * The held-out comparison is repeated (2 reps stock, 2 reps steered).
  * A model whose best candidate has utility <= 0 ABSTAINS (no steering deployed).
  * Answer-phase steering is OFF in this iteration (alpha_answer = 0): the router is still a placeholder.

Usage (on iks):  . ~/rocm-env.sh && python3 /tmp/run_v061_phase_split.py [model_name ...]
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import re
import struct
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

WORK_ROOT = Path(os.environ.get("OPENCAST_WORK", "/home/code/opencast_work"))

for p in (str(WORK_ROOT / "opencast_live"), str(WORK_ROOT), str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)):
    if Path(p).exists() and p not in sys.path:
        sys.path.insert(0, p)

from run_v06_hy4flash_10arch import (  # noqa: E402
    ANCHOR_MODELS,
    ROLLOUT_MODELS,
    start_radiance,
    stop_radiance,
)
from opencast.export.ocv6_bundle import Ocv6ExportConfig, export_ocv6_bundle  # noqa: E402
from opencast.extract.decode_contrastive import compute_hy4flash_utility  # noqa: E402
from opencast.optimize.bigcode_agentic_eval import (  # noqa: E402
    BUILTIN_BIGCODEBENCH_HARD_TASKS,
    build_agentic_long_trace_tasks,
    strip_think_blocks,
    verify_agentic_trace,
    verify_bigcodebench_solution,
)
from opencast.optimize.hard_frontier_eval import FRONTIER_CODE, FRONTIER_MATH  # noqa: E402
from opencast.optimize.heldout_eval import check_math_exact  # noqa: E402
from opencast.optimize.scorers import detect_degeneration, verify_python_code_probe  # noqa: E402

OUT_ROOT = WORK_ROOT / "opencast_v061"
STATE_PATH = OUT_ROOT / "v061_state.json"
V06_ROOT = WORK_ROOT / "opencast_v06_10arch"  # previous run: holds decode-contrastive expert directions
ALL_MODELS = ANCHOR_MODELS + ROLLOUT_MODELS

# (alpha_think, think_ramp_start). alpha_answer is 0 (answer phase unsteered) in this iteration.
CANDIDATES = [(0.045, 128), (0.075, 128), (0.110, 128), (0.075, 48)]

MODEL_NAME = "target"  # overridden by run_hy4flash_suite.py ("hy4-flash")

END_MARKERS = ["</think>", "<channel|>", "<|end_of_thought|>", "</thinking>"]


# ------------------------------------------------------------------ ocv6 (v1 or v2) reader
def read_ocv6(path: str | Path) -> dict[str, Any]:
    raw = Path(path).read_bytes()
    version = struct.unpack_from("<I", raw, 4)[0]
    if version == 1:
        fmt = "<4sIiiiiiiiiiiifffffff"
    elif version == 2:
        fmt = "<4sIiiiiiiiiiiifffffffii"
    else:
        raise ValueError(f"unknown ocv6 version {version}")
    hdr = struct.unpack_from(fmt, raw, 0)
    off = struct.calcsize(fmt)
    (_, _, n_layers, E, R, X, router_layer, lo, hi, K, ramp_s, ramp_e, cap) = hdr[:13]

    def take(dtype: Any, count: int) -> np.ndarray:
        nonlocal off
        a = np.frombuffer(raw, dtype=dtype, count=count, offset=off).copy()
        off += a.nbytes
        return a

    mu = take(np.float32, E)
    W = take(np.float32, R * E).reshape(R, E)
    b = take(np.float32, R)
    rmap = take(np.int32, R * 3).reshape(R, 3)
    ood = take(np.float32, K * E).reshape(K, E) if K > 0 else np.zeros((0, E), np.float32)
    B = hi - lo + 1
    dirs = take(np.float32, B * X * E).reshape(B, X, E)
    return {
        "n_layers": n_layers, "E": E, "R": R, "X": X, "router_layer": router_layer, "lo": lo, "hi": hi,
        "mu": mu, "W": W, "b": b, "rmap": rmap, "ood": ood,
        "expert_dirs": {lo + i: dirs[i] for i in range(B)},
    }


def build_bundle(out: Path, base: dict[str, Any], alpha_think: float, ramp_start: int, think_end_id: int) -> Path:
    cfg = Ocv6ExportConfig(
        n_layers=base["n_layers"], hidden_dim=base["E"], router_layer=base["router_layer"],
        lo_layer=base["lo"], hi_layer=base["hi"],
        think_ramp_start=int(ramp_start), think_ramp_end=int(ramp_start + 768), think_phase_cap=1600,
        alpha_think=float(alpha_think), alpha_answer=0.0, cnp_clamp=0.16, pid_gain=0.40, pid_decay=0.92,
        ood_max_orth_res=0.0, min_route_margin=0.0, think_end_id=int(think_end_id),
    )
    return export_ocv6_bundle(
        out, cfg=cfg, router_mu=base["mu"], router_W=base["W"], router_b=base["b"],
        route_map=[[-1, 0, r] for r in range(base["R"])], ood_basis=base["ood"],
        expert_dirs=base["expert_dirs"],
    )


# ------------------------------------------------------------------ server helpers
def _post(port: int, path: str, body: dict[str, Any], timeout: int = 240) -> dict[str, Any]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def chat(port: int, prompt: str, max_tokens: int, logprobs: bool = False) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": MODEL_NAME, "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0, "max_tokens": max_tokens,
    }
    if logprobs:
        body["logprobs"] = True
    d = _post(port, "/v1/chat/completions", body)
    ch = d["choices"][0]
    msg = ch["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    ids: list[int] = []
    if logprobs and ch.get("logprobs") and ch["logprobs"].get("content"):
        ids = [int(e["id"]) for e in ch["logprobs"]["content"] if "id" in e]
    return {
        "content": content, "reasoning": reasoning,
        "text": (f"<think>\n{reasoning}\n</think>\n{content}" if reasoning else content),
        "tokens": int((d.get("usage") or {}).get("completion_tokens", 0)),
        "ids": ids,
        "finish_reason": ch.get("finish_reason", ""),
    }


def discover_think_end_id(port: int) -> int:
    """Find the token id that closes the reasoning block by observing a real generation."""
    cands: dict[str, int] = {}
    for m in END_MARKERS:
        try:
            toks = _post(port, "/tokenize", {"content": m}, timeout=20).get("tokens", [])
        except Exception:
            continue
        if len(toks) == 1:
            cands[m] = int(toks[0])
    if not cands:
        return -1
    for prompt in ("What is 17*23? Answer with just the number.", "Name the capital of France in one word."):
        try:
            out = chat(port, prompt, 900, logprobs=True)
        except Exception:
            continue
        if not out["content"].strip() or not out["ids"]:
            continue
        for marker, tid in cands.items():
            if tid in out["ids"]:
                print(f"    [think-end] marker {marker!r} -> id {tid} (verified in a live generation)", flush=True)
                return tid
    print(f"    [think-end] NOT verified (candidates {cands}); falling back to step-cap", flush=True)
    return -1


# ------------------------------------------------------------------ suites
def run_selection_suite(port: int) -> dict[str, Any]:
    """4 AIME + 4 hard code tasks. Disjoint from the held-out suite."""
    math_t = [FRONTIER_MATH[i] for i in (1, 3, 4, 5)]
    code_t = [FRONTIER_CODE[i] for i in (0, 1, 2, 4)]

    def run(job: tuple[str, Any]) -> dict[str, Any]:
        kind, item = job
        _, prompt, spec = item
        o = chat(port, prompt, 2560)
        degen, _ = detect_degeneration(o["text"])
        if kind == "math":
            ok = check_math_exact(o["content"], o["reasoning"], spec)
        else:
            ok = verify_python_code_probe(strip_think_blocks(o["text"]) or o["content"], spec)
        return {"passed": bool(ok) and not degen, "degen": degen, "tokens": o["tokens"]}

    jobs = [("math", t) for t in math_t] + [("code", t) for t in code_t]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        res = list(pool.map(run, jobs))
    return _agg(res)


def run_heldout_suite(port: int) -> dict[str, Any]:
    """6 BigCodeBench-Hard + 6 long agentic traces (never used for selection)."""
    ag = build_agentic_long_trace_tasks()

    def run_bcb(t: Any) -> dict[str, Any]:
        o = chat(port, t.prompt, 3072)
        degen, _ = detect_degeneration(o["text"])
        ok = verify_bigcodebench_solution(o["text"], t.test_code, t.entry_point)["passed"]
        return {"passed": ok and not degen, "degen": degen, "tokens": o["tokens"]}

    def run_ag(t: Any) -> dict[str, Any]:
        o = chat(port, t.prompt, 2048)
        v = verify_agentic_trace(t, o["text"])
        return {"passed": bool(v["passed"]), "degen": bool(v.get("degenerated")), "tokens": o["tokens"]}

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        fs = [pool.submit(run_bcb, t) for t in BUILTIN_BIGCODEBENCH_HARD_TASKS] + [pool.submit(run_ag, t) for t in ag]
        res = [f.result() for f in fs]
    return _agg(res)


def _agg(res: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(res)
    p = sum(1 for r in res if r["passed"])
    return {
        "passed": p, "total": n, "score": round(p / max(1, n), 4),
        "tokens": sum(r["tokens"] for r in res), "degenerated": any(r["degen"] for r in res),
    }


def _mean(runs: list[dict[str, Any]]) -> dict[str, float]:
    return {
        "passed": float(np.mean([r["passed"] for r in runs])),
        "score": float(np.mean([r["score"] for r in runs])),
        "tokens": float(np.mean([r["tokens"] for r in runs])),
        "degenerated": any(r["degenerated"] for r in runs),
    }


# ------------------------------------------------------------------ per model
def evaluate_model(spec: dict[str, Any], state: dict[str, Any]) -> None:
    mn = spec["name"]
    if mn in state["models"]:
        print(f"[RESUME] {mn}", flush=True)
        return
    if spec["tp"] > 2:
        print(f"[SKIP] {mn}: tp>{2} needs the sequential path (not in this iteration)", flush=True)
        return
    t0 = time.time()
    print(f"\n================ V0.6.1 {mn} (tp={spec['tp']}) ================", flush=True)
    src_bundle = V06_ROOT / mn / f"{spec['arch']}-cast-v3plus.ocv6"
    base = read_ocv6(src_bundle)
    mdir = OUT_ROOT / mn
    mdir.mkdir(parents=True, exist_ok=True)
    gA = "0" if spec["tp"] == 1 else "0,1"
    gB = "1" if spec["tp"] == 1 else "2,3"

    pA, lA = start_radiance(spec, 8098, gA, tag="v061_stock")
    think_end = discover_think_end_id(8098)

    def stock_worker() -> dict[str, Any]:
        sel = [run_selection_suite(8098) for _ in range(2)]
        held = [run_heldout_suite(8098) for _ in range(2)]
        return {"sel": sel, "held": held}

    cand_results: list[dict[str, Any]] = []

    def cand_worker() -> None:
        for i, (a_th, ramp) in enumerate(CANDIDATES):
            bp = build_bundle(mdir / f"cand_{i}.ocv6", base, a_th, ramp, think_end)
            pB = lB = None
            try:
                pB, lB = start_radiance(spec, 8099, gB, tag=f"v061_c{i}", ocv6_bundle=str(bp))
                cand_results.append({"alpha_think": a_th, "ramp": ramp, "sel": run_selection_suite(8099)})
            finally:
                stop_radiance(pB, lB)

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fs = pool.submit(stock_worker)
            fc = pool.submit(cand_worker)
            fc.result()
            stock = fs.result()
    finally:
        stop_radiance(pA, lA)

    st_sel = _mean(stock["sel"])
    st_held = _mean(stock["held"])
    for c in cand_results:
        c["utility"] = compute_hy4flash_utility(
            st_sel["score"], c["sel"]["score"], int(st_sel["tokens"]), c["sel"]["tokens"],
            degenerated=c["sel"]["degenerated"],
        )
        tp = 100.0 * (c["sel"]["tokens"] - st_sel["tokens"]) / max(1.0, st_sel["tokens"])
        print(f"    [select] a_th={c['alpha_think']:.3f} ramp={c['ramp']:3d} -> {c['sel']['passed']}/{c['sel']['total']} "
              f"({tp:+.1f}% tok, degen={c['sel']['degenerated']}) util={c['utility']:+.4f} | stock sel {st_sel['passed']:.1f}/8",
              flush=True)

    best = max(cand_results, key=lambda c: c["utility"])
    rec: dict[str, Any] = {
        "think_end_id": think_end, "stock_selection": stock["sel"], "stock_heldout": stock["held"],
        "candidates": cand_results, "elapsed_s": 0.0,
    }
    if best["utility"] <= 0.0:
        rec["decision"] = "abstain"
        print(f"  ABSTAIN {mn}: best selection utility {best['utility']:+.4f} <= 0 (no steering deployed)", flush=True)
    else:
        rec["decision"] = "steer"
        rec["winner"] = {"alpha_think": best["alpha_think"], "ramp": best["ramp"]}
        final = build_bundle(mdir / f"{spec['arch']}-v061.ocv6", base, best["alpha_think"], best["ramp"], think_end)
        pV = lV = None
        try:
            pV, lV = start_radiance(spec, 8098, gA, tag="v061_final", ocv6_bundle=str(final))
            steered = [run_heldout_suite(8098) for _ in range(2)]
        finally:
            stop_radiance(pV, lV)
        sv = _mean(steered)
        rec["steered_heldout"] = steered
        tok = 100.0 * (sv["tokens"] - st_held["tokens"]) / max(1.0, st_held["tokens"])
        rec["heldout_summary"] = {
            "stock_passed_mean": st_held["passed"], "steered_passed_mean": sv["passed"],
            "stock_tokens_mean": st_held["tokens"], "steered_tokens_mean": sv["tokens"],
            "score_delta": round(sv["score"] - st_held["score"], 4), "token_delta_pct": round(tok, 2),
        }
        print(f"  HELD-OUT {mn}: stock {st_held['passed']:.1f}/12 ({st_held['tokens']:.0f} tok) -> steered "
              f"{sv['passed']:.1f}/12 ({sv['tokens']:.0f} tok) | score {sv['score']-st_held['score']:+.4f} | tokens {tok:+.1f}% "
              f"| stock rep spread {abs(stock['held'][0]['passed']-stock['held'][1]['passed'])} tasks", flush=True)
    for f in mdir.glob("cand_*.ocv6"):
        f.unlink(missing_ok=True)
    rec["elapsed_s"] = round(time.time() - t0, 1)
    state["models"][mn] = rec
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    state = json.loads(STATE_PATH.read_text()) if STATE_PATH.exists() else {"models": {}}
    wanted = set(sys.argv[1:])
    for spec in ALL_MODELS:
        if wanted and spec["name"] not in wanted:
            continue
        evaluate_model(spec, state)
    print("\nOPENCAST_V061_DONE", flush=True)


if __name__ == "__main__":
    main()
