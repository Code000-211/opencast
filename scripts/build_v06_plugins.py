#!/usr/bin/env python3
"""Compile all 13 patched ABI-46 Radiance plugins against opencast_cast_plugin_hook.h (run on iks).

Usage (on iks):  . ~/rocm-env.sh && python3 /tmp/build_v06_plugins.py
Sources live in /tmp/v06_plug (see scripts/README); installed into radiance_home/architectures.
NOTE: no -fvisibility=hidden, otherwise rad_plugin_abi_version is not exported.
"""
import concurrent.futures
import os
import shutil
import subprocess

CXX = "/home/code/rocm-repeatable/lib/llvm/bin/clang++"
HIPFLAGS = os.environ["HIPFLAGS"].split()
WORK_ROOT = os.environ.get("OPENCAST_WORK", "/home/code/opencast_work")
ROOT = f"{WORK_ROOT}/v06_plug"
DEST = "/home/code/gemma4_bin/radiance_home/architectures"
FLAGS = ["-std=c++20", "-O3", "-DNDEBUG", "-fPIC", "-shared"] + HIPFLAGS + [
    f"-I{ROOT}/inc", f"-I{ROOT}/abi", f"-I{ROOT}/arch/common",
    f"-I{ROOT}/plugin/exl3import/include", f"-I{ROOT}/plugin/exl3import/common",
    f"-I{ROOT}/plugin/qwen35_exl3",
]
TARGETS = [
    ("bailing_hybrid.so", "arch/bailing_hybrid/bailing_hybrid.cpp"),
    ("flint.so", "arch/flint/flint.cpp"),
    ("gemma4.so", "arch/gemma4/gemma4.cpp"),
    ("gemma4_exl3.so", "plugin/gemma4_exl3/gemma4_exl3.cpp"),
    ("inkling2.so", "arch/inkling2/inkling2.cpp"),
    ("llama_dense_fp8.so", "arch/llama_dense_fp8/llama_dense_fp8.cpp"),
    ("museglimmer.so", "arch/museglimmer/museglimmer.cpp"),
    ("museglimmer_ct.so", "arch/museglimmer_ct/museglimmer_ct.cpp"),
    ("qwen35_fp8.so", "arch/qwen35_fp8/qwen35_fp8.cpp"),
    ("qwen35_w8a8.so", "arch/qwen35_w8a8/qwen35_w8a8.cpp"),
    ("qwen35moe_fp8.so", "arch/qwen35moe_fp8/qwen35moe_fp8.cpp"),
    ("qwen35moe_w8a8.so", "arch/qwen35moe_w8a8/qwen35moe_w8a8.cpp"),
    ("qwen4exp_fp8.so", "arch/qwen4exp_fp8/qwen4exp_fp8.cpp"),
]


def build(item):
    so_name, rel = item
    out_so = f"{ROOT}/{so_name}"
    p = subprocess.run([CXX] + FLAGS + [f"{ROOT}/{rel}", "-o", out_so], capture_output=True, text=True)
    if p.returncode != 0:
        return so_name, False, p.stderr[-500:]
    shutil.copy2(out_so, f"{DEST}/{so_name}")
    return so_name, True, f"{os.path.getsize(out_so) // 1024}KB"


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(build, TARGETS))
    for name, ok, msg in res:
        print(f"  {name:22s} {'OK' if ok else 'FAIL':4s} {msg}", flush=True)
    n_ok = sum(1 for _, ok, _ in res if ok)
    print(f"COMPILED {n_ok}/{len(TARGETS)}", flush=True)
