#!/usr/bin/env python3
"""Measure Hy4-Flash (stock vs. its trained CAST v3 bundles) on OUR held-out suite (run on iks).

Same suite, same prompts, same 2 repetitions as run_v061_phase_split.py (6 BigCodeBench-Hard + 6 agentic traces).
Answers: is our suite simply too hard / too noisy to show gains, or are our vectors weaker than the Hy4-Flash ones?

Arms (tp=2, /home/code/cast_v3_bin/radiance with the CAST v3 radiance_home overlay):
  stock                : control-vector off
  dev_think_exit       : cast_8expert_dev_v3_think_exit  (best Hy4-Flash dev bundle, phase-split + think_exit + loop_brake)
  universal_v3         : cast_8expert_universal_v3

Usage (on iks):  . ~/rocm-env.sh && python3 /tmp/run_hy4flash_suite.py [arm ...]
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

WORK_ROOT = Path(os.environ.get("OPENCAST_WORK", "/home/code/opencast_work"))

for p in (str(WORK_ROOT / "opencast_live"), str(WORK_ROOT), str(Path(__file__).resolve().parent)):
    if Path(p).exists() and p not in sys.path:
        sys.path.insert(0, p)

import run_v061_phase_split as suite  # noqa: E402

suite.MODEL_NAME = "hy4-flash"
BIN = "/home/code/cast_v3_bin/radiance"
BASE_HOME = "/home/code/cast_v3_bin/radiance_home"
MODEL = "/home/code/models/hy4-flash-iqr-v4/hy4-flash-iqr-v4-u3.rad"
OUT = WORK_ROOT / "opencast_hy4flash_suite"
STATE = OUT / "hy4flash_state.json"
ARMS = {
    "stock": None,
    "dev_think_exit": "/home/code/cast_v3_gguf/cast_8expert_dev_v3_think_exit",
    "universal_v3": "/home/code/cast_v3_gguf/cast_8expert_universal_v3",
}


def start(arm: str, gpus: str, port: int):
    # Radiance requires a vector to exist even with control-vector off -> same home for every arm.
    home = f"{ARMS[arm] or ARMS['dev_think_exit']}:{BASE_HOME}"
    cvec = "on" if ARMS[arm] else "off"
    yaml_p = OUT / f"{arm}.yaml"
    yaml_p.write_text(
        f"server:\n  host: 127.0.0.1\n  port: {port}\n  radiance-home: {home}\n  kernels: libr4d,libavx,spechub\n"
        f"memory:\n  gpu-headroom-mib: 1024\nmodels:\n  hy4-flash:\n    model: {MODEL}\n    tp: 2\n"
        f"    placement: expert_tiered\n    host-pool-mib: 16000\n    ngram-placement: disk\n    max-model-len: 16384\n"
        f"    max-num-batched-tokens: 2048\n    checkpoint-interval: 1984\n    max-num-seqs: 4\n    mm-max-patches: 0\n"
        f"    prefix-resume: nearest\n    prefix-cache-mib: 0\n    busy-prefill-chunk: auto\n    num-speculative-tokens: 5\n"
        f"    draft-window: fixed\n    draft-coupling: on\n    draft-verify: traversal\n    draft-depth: adaptive\n"
        f"    draft-depth-stop: 0.3\n    draft-depth-load: on\n    draft-depth-load-from: 1\n    draft-suffix: on\n"
        f"    draft-suffix-global-mib: 0\n    control-vector: {cvec}\n    control-vector-variant: auto\n"
    )
    env = os.environ.copy()
    env.pop("HIP_VISIBLE_DEVICES", None)
    env["ROCR_VISIBLE_DEVICES"] = gpus
    env["LD_LIBRARY_PATH"] = "/home/code/cast_v3_bin/extra_lib:" + env.get("LD_LIBRARY_PATH", "")
    log = open(OUT / f"{arm}.log", "w")
    proc = subprocess.Popen([BIN, "--config", str(yaml_p)], env=env, stdout=log, stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 1500:
        if proc.poll() is not None:
            log.close()
            raise RuntimeError(f"{arm} exited early: {(OUT / f'{arm}.log').read_text()[-500:]}")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3)
            print(f"  [{arm}] ready after {time.time()-t0:.0f}s", flush=True)
            return proc, log
        except Exception:
            time.sleep(5)
    proc.kill()
    raise TimeoutError(arm)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    arms = sys.argv[1:] or list(ARMS)
    gpu_sets = {0: "0,1", 1: "2,3"}
    for arm in arms:
        if arm in state:
            print(f"[RESUME] {arm}", flush=True)
            continue
        print(f"\n=== Hy4-Flash arm: {arm} ===", flush=True)
        t0 = time.time()
        proc = log = None
        try:
            proc, log = start(arm, "0,1", 8098)
            runs = [suite.run_heldout_suite(8098) for _ in range(2)]
        finally:
            suite.stop_radiance(proc, log)
        m = suite._mean(runs)
        state[arm] = {"runs": runs, "mean": m, "elapsed_s": round(time.time() - t0, 1)}
        STATE.write_text(json.dumps(state, indent=2))
        print(f"  [{arm}] {m['passed']:.1f}/12 | tokens {m['tokens']:.0f} | degen={m['degenerated']} | reps "
              f"{[r['passed'] for r in runs]}", flush=True)
    print("\nHY4FLASH_SUITE_DONE", flush=True)


if __name__ == "__main__":
    main()
