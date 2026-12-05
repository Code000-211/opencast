#!/usr/bin/env python3
"""OpenCAST v0.6.2 — trained prefill router + routed phase-split arms (run on iks).

Per model (tp<=2):
  1. Tap the last-token hidden state of the 3 fusion layers for the 2000-prompt calibration corpus
     (WITHOUT the BigCodeBench / agentic prompts -> no overlap with the held-out suite).
  2. Train the numpy ridge multi-label router (opencast.router.linear_router) per layer, keep the best
     layer (macro-F1 on a held-out split).
  3. Build two routed `.ocv6` bundles that reuse the v0.6.1 winner (alpha_think, ramp):
       arm C: routed think-only  (think steering only for reasoning routes, bypass elsewhere)
       arm B: arm C + answer-phase specialist (alpha_answer) for code_rigor / structured_format / factual_grounded
  4. Held-out (6 BigCodeBench-Hard + 6 agentic) x 2 reps per arm. Stock and the v0.6.1 un-routed arm A are
     taken from v061_state.json (same suite, same prompts).

Usage (on iks):  . ~/rocm-env.sh && python3 /tmp/run_v062_router.py [model_name ...]
"""
from __future__ import annotations

import concurrent.futures
import json
import os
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

from run_v061_phase_split import (  # noqa: E402
    ALL_MODELS,
    OUT_ROOT as V061_ROOT,
    V06_ROOT,
    _mean,
    read_ocv6,
    run_heldout_suite,
    start_radiance,
    stop_radiance,
)
from opencast.export.ocv6_bundle import Ocv6ExportConfig, export_ocv6_bundle  # noqa: E402
from opencast.router.dataset import generate_large_calibration_corpus  # noqa: E402
from opencast.router.linear_router import LinearRouter, train_linear_router  # noqa: E402

OUT_ROOT = WORK_ROOT / "opencast_v062"
STATE_PATH = OUT_ROOT / "v062_state.json"
V05_ROOT = WORK_ROOT / "opencast_v05_2k_10arch_packs"
V061_STATE = V061_ROOT / "v061_state.json"

# EXTENDED_8_ROUTES order: 0 anti_overthink, 1 code_rigor, 2 anti_slop, 3 concise_direct,
#                          4 step_by_step, 5 factual_grounded, 6 structured_format, 7 creative_voice
THINK_ROUTES = {0, 1, 4, 5, 6}
ANSWER_ROUTES = {1, 5, 6}
ALPHA_ANSWER = 0.016


def load_bf16_rows(path: Path, hidden: int) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.uint16)
    n = raw.size // hidden
    return (raw[: n * hidden].reshape(n, hidden).astype(np.uint32) << 16).view(np.float32)


def tap_features(spec: dict[str, Any], gpus: str, prompts: list[str], layers: list[int], hidden: int) -> dict[int, np.ndarray]:
    tap_dir = WORK_ROOT / "taps" / f"rtap_{spec['name']}"
    import shutil
    shutil.rmtree(tap_dir, ignore_errors=True)
    tap_dir.mkdir(parents=True)
    proc = lf = None
    try:
        proc, lf = start_radiance(spec, 8098, gpus, tag="v062_tap", tap_dir=str(tap_dir))
        t0 = time.time()
        for i, pr in enumerate(prompts, 1):
            body = json.dumps({"model": "target", "messages": [{"role": "user", "content": pr}],
                               "max_tokens": 1, "temperature": 0.0}).encode()
            req = urllib.request.Request("http://127.0.0.1:8098/v1/chat/completions", data=body,
                                         headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=180).read()
            if i % 500 == 0:
                print(f"    tapped {i}/{len(prompts)} ({time.time()-t0:.0f}s)", flush=True)
    finally:
        stop_radiance(proc, lf)
    feats = {}
    for lid in layers:
        rows = load_bf16_rows(tap_dir / f"layer_{lid:02d}.bf16", hidden)
        if rows.shape[0] != len(prompts):
            raise RuntimeError(f"{spec['name']} layer {lid}: {rows.shape[0]} tapped rows != {len(prompts)} prompts")
        feats[lid] = rows
    shutil.rmtree(tap_dir, ignore_errors=True)
    return feats


def build_routed_bundle(out: Path, base: dict[str, Any], router: LinearRouter, router_layer: int,
                        alpha_think: float, ramp: int, think_end: int, with_answer: bool) -> Path:
    R = base["R"]
    rmap = []
    for r in range(R):
        think = 0 if r in THINK_ROUTES else -1
        ans = r if (with_answer and r in ANSWER_ROUTES) else -1
        rmap.append([-1, think, ans])
    cfg = Ocv6ExportConfig(
        n_layers=base["n_layers"], hidden_dim=base["E"], router_layer=int(router_layer),
        lo_layer=base["lo"], hi_layer=base["hi"],
        think_ramp_start=int(ramp), think_ramp_end=int(ramp + 768), think_phase_cap=1600,
        alpha_think=float(alpha_think), alpha_answer=float(ALPHA_ANSWER if with_answer else 0.0),
        cnp_clamp=0.16, pid_gain=0.40, pid_decay=0.92, ood_max_orth_res=0.0, min_route_margin=0.0,
        think_end_id=int(think_end),
    )
    return export_ocv6_bundle(
        out, cfg=cfg, router_mu=router.mu, router_W=router.W, router_b=router.b, route_map=rmap,
        ood_basis=np.zeros((0, base["E"]), np.float32), expert_dirs=base["expert_dirs"],
    )


def process_model(spec: dict[str, Any], state: dict[str, Any], v061: dict[str, Any]) -> None:
    mn = spec["name"]
    if mn in state["models"]:
        print(f"[RESUME] {mn}", flush=True)
        return
    rec061 = v061["models"].get(mn)
    if rec061 is None or rec061.get("decision") != "steer":
        print(f"[SKIP] {mn}: no steering winner in v0.6.1 ({'missing' if rec061 is None else rec061.get('decision')})", flush=True)
        return
    t0 = time.time()
    print(f"\n================ V0.6.2 {mn} (tp={spec['tp']}) ================", flush=True)
    base = read_ocv6(V06_ROOT / mn / f"{spec['arch']}-cast-v3plus.ocv6")
    manifest = json.loads((V05_ROOT / mn / "v05_manifest.json").read_text())
    layers = [int(x) for x in manifest["fusion_layers"]]
    E = base["E"]
    mdir = OUT_ROOT / mn
    mdir.mkdir(parents=True, exist_ok=True)

    ds = generate_large_calibration_corpus(n_target=2000, seed=42, include_agentic_and_bigcode=False)
    prompts = [ex.prompt for ex in ds]
    Y = np.array([ex.labels for ex in ds], dtype=np.float64)
    gA = "0" if spec["tp"] == 1 else "0,1"
    gB = "1" if spec["tp"] == 1 else "2,3"
    gpus_tap = gA

    feats = tap_features(spec, gpus_tap, prompts, layers, E)
    best_lid, best = None, None
    for lid in layers:
        rt = train_linear_router(feats[lid], Y, route_names=[f"r{i}" for i in range(Y.shape[1])])
        print(f"    [router] layer {lid:2d}: F1={rt.metrics['macro_f1']:.4f} exact={rt.metrics['exact_match']:.4f} "
              f"bypass={rt.metrics['bypass_specificity']:.4f} route_hit={rt.metrics['route_hit']:.4f} lam={rt.metrics['lambda']}", flush=True)
        if best is None or (rt.metrics["macro_f1"], rt.metrics["route_hit"]) > (best.metrics["macro_f1"], best.metrics["route_hit"]):
            best_lid, best = lid, rt
    assert best is not None and best_lid is not None
    np.savez(mdir / "router.npz", mu=best.mu, W=best.W, b=best.b, layer=best_lid)

    w = rec061["winner"]
    think_end = int(rec061["think_end_id"])
    bC = build_routed_bundle(mdir / "armC.ocv6", base, best, best_lid, w["alpha_think"], w["ramp"], think_end, with_answer=False)
    bB = build_routed_bundle(mdir / "armB.ocv6", base, best, best_lid, w["alpha_think"], w["ramp"], think_end, with_answer=True)

    def run_arm(bundle: Path, gpus: str, port: int, tag: str) -> list[dict[str, Any]]:
        p = l = None
        try:
            p, l = start_radiance(spec, port, gpus, tag=tag, ocv6_bundle=str(bundle))
            return [run_heldout_suite(port) for _ in range(2)]
        finally:
            stop_radiance(p, l)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fC = pool.submit(run_arm, bC, gA, 8098, "v062_C")
        fB = pool.submit(run_arm, bB, gB, 8099, "v062_B")
        armC, armB = fC.result(), fB.result()

    st = _mean(rec061["stock_heldout"])
    arms = {"A_unrouted_think_only": _mean(rec061["steered_heldout"]), "C_routed_think_only": _mean(armC),
            "B_routed_think_plus_answer": _mean(armB)}
    summary = {}
    for name, a in arms.items():
        tok = 100.0 * (a["tokens"] - st["tokens"]) / max(1.0, st["tokens"])
        summary[name] = {"passed_mean": a["passed"], "tokens_mean": a["tokens"],
                         "score_delta": round(a["score"] - st["score"], 4), "token_delta_pct": round(tok, 2),
                         "degenerated": a["degenerated"]}
        print(f"  [{name:28s}] {a['passed']:.1f}/12 vs stock {st['passed']:.1f}/12 | score {a['score']-st['score']:+.4f} "
              f"| tokens {tok:+.1f}% | degen={a['degenerated']}", flush=True)
    state["models"][mn] = {
        "router_layer": best_lid, "router_metrics": best.metrics, "winner_v061": w,
        "stock_passed_mean": st["passed"], "stock_tokens_mean": st["tokens"], "arms": summary,
        "armC_runs": armC, "armB_runs": armB, "elapsed_s": round(time.time() - t0, 1),
    }
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    state = json.loads(STATE_PATH.read_text()) if STATE_PATH.exists() else {"models": {}}
    v061 = json.loads(V061_STATE.read_text())
    wanted = set(sys.argv[1:])
    for spec in ALL_MODELS:
        if (wanted and spec["name"] not in wanted) or spec["tp"] > 2:
            continue
        process_model(spec, state, v061)
    print("\nOPENCAST_V062_DONE", flush=True)


if __name__ == "__main__":
    main()
