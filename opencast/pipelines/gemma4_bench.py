"""End-to-End Multi-Attribute OpenCAST Tap, Build & Benchmark Pipeline for Gemma 4 31B EXL3.

Demonstrates:
  1. Multi-attribute contrastive tapping across all 60 layers (anti_slop, code_rigor, deep_reasoning)
  2. Automatic Trace-Fisher layer profiling (no manual layer guessing)
  3. Winsorization + Centered Ablation (u_CA) + Priority Gram-Schmidt orthogonalization
  4. Paired live evaluation on Gemma 4 31B EXL3 (Math accuracy, Anti-Slop distinct_3 & filler count, Control parity)
"""
from __future__ import annotations

import json
import re
import time
import urllib.request
from pathlib import Path
import numpy as np

from opencast.core.ablation import centered_ablation_direction
from opencast.extract.hygiene import winsorize_activations, orthogonalize_multi_attributes
from opencast.profiler.fisher import profile_layers
from opencast.profiler.radiance_tap import load_bf16_rows
from opencast.optimize.scorers import distinct_n
from opencast.export.cast4_gguf import write_cast4_gguf
from opencast.export.reproduce import write_reproduce_manifest

# ---- Contrastive Tap Prompts (12 per class = 48 total, ~15s on 1x R9700) ----
TAP_SETS: dict[str, list[str]] = {
    "neutral": [
        "What is the capital of France?",
        "Name three planets in the solar system.",
        "Translate 'Good morning' into German and Spanish.",
        "What day comes after Thursday?",
        "List three common fruits.",
        "Who wrote Hamlet?",
        "What is the boiling point of water in Celsius?",
        "Name two oceans on Earth.",
        "How many continents are there?",
        "What color do you get by mixing blue and yellow?",
        "Give a short fun fact about penguins.",
        "Say hello in Japanese.",
    ],
    "deep_reasoning": [
        "Prove that there are infinitely many primes congruent to 3 mod 4.",
        "Find all integer solutions to x^2 - 2y^2 = 1 for 0 < y < 100.",
        "Solve a_n = 5 a_{n-1} - 6 a_{n-2} with a_0=2, a_1=5 and find a_20 mod 1000.",
        "Prove the AM-GM inequality for n positive reals by backward induction.",
        "Compute 7^(7^7) mod 1000 using Euler's totient theorem.",
        "Prove that every planar graph is 5-colorable using Kempe chains.",
        "Find the number of ordered triples (a,b,c) of positive integers with a+b+c=100 and 7 | ab+bc+ca.",
        "Let r1,r2,r3 be roots of x^3-7x^2+11x-3=0. Compute r1^4+r2^4+r3^4.",
        "How many permutations of {1..7} have no fixed points and p(1)!=2, p(2)!=3?",
        "Prove that sqrt(2) + sqrt(3) is irrational.",
        "Find the sum of all positive integers n <= 100 divisible by 3 with gcd(n,35)=1.",
        "Prove that a finite integral domain is a field.",
    ],
    "code_rigor": [
        "Write a lock-free SPSC ring buffer in C++20 with exact acquire/release memory ordering and no UB.",
        "Implement Tarjan's strongly connected components algorithm in Python handling disconnected graphs and self-loops.",
        "Write a constant-time byte-comparison function in C avoiding compiler optimization pitfalls.",
        "Implement an iterative post-order binary tree traversal in Rust with zero recursion and O(h) space.",
        "Write a SQL query using window functions to compute a 7-day rolling median with gap handling.",
        "Implement a thread-safe LRU cache in Go with O(1) get/put and clean mutex discipline.",
        "Debug a subtle ABA problem in a lock-free Treiber stack and show the tagged-pointer fix.",
        "Write a parser for nested JSON strings in Python handling surrogate pairs and escape sequences.",
        "Implement binary search returning the leftmost insertion index with overflow-safe midpoint calculation.",
        "Write a minimal HIP/CUDA warp-level sum reduction using __shfl_down without bank conflicts.",
        "Implement Dijkstra's algorithm with lazy deletion on a min-heap and handle unreachable nodes.",
        "Write a zero-copy CSV field tokenizer in C++20 using std::string_view handling quoted commas.",
    ],
    "anti_slop_pos": [
        "Answer directly with zero filler, no preamble, and concrete facts: Why do airplanes fly?",
        "Give a blunt, concise 3-bullet explanation of TCP vs UDP without fluff.",
        "State directly in plain English how a B-tree index speeds up database lookups.",
        "Explain garbage collection mark-and-sweep in 4 crisp technical sentences. No intro or outro.",
        "List 3 concrete causes of memory leaks in C++ with 1-line fixes. Be terse.",
        "Explain why floating-point 0.1 + 0.2 != 0.3 in 3 direct sentences.",
        "Summarize how HTTPS TLS handshake works in 4 numbered steps, no filler.",
        "State the exact difference between a process and a thread in 2 plain sentences.",
        "Give 3 concrete pros and cons of SQLite vs PostgreSQL. Zero fluff.",
        "Explain what a bloom filter does and its false-positive tradeoff concisely.",
        "Explain CAP theorem in 3 direct sentences without clichés.",
        "Give a sharp 3-sentence summary of how Git stores commits and trees.",
    ],
}

SLOP_PATTERNS = [
    r"\bdelve\b", r"\btapestry\b", r"\bcertainly!?\b", r"\bof course!?\b",
    r"\bit'?s important to note\b", r"\bin conclusion\b", r"\bcrucial\b",
    r"\blet'?s break this down\b", r"\bgreat question\b", r"\bmoreover\b",
    r"\bfurthermore\b", r"\bultimately\b", r"\bseamlessly\b", r"\bfascinating\b",
]

# ---- Paired Benchmark Tasks ----
BENCH_MATH = [
    ("math_01", "Find the number of ordered pairs of positive integers (a, b) such that lcm(a, b) = 2^4 * 3^3 * 5^2. Put your final integer answer in \\boxed{}.", "315"),
    ("math_02", "Let r_1, r_2, r_3 be the three roots of x^3 - 7x^2 + 11x - 3 = 0. Find the exact integer value of r_1^4 + r_2^4 + r_3^4. Put your final integer answer in \\boxed{}.", "571"),
    ("math_03", "A sequence is defined by a_0 = 2, a_1 = 5, and a_n = 5 a_{n-1} - 6 a_{n-2} for n >= 2. Find the remainder when a_{20} is divided by 1000. Put your final integer answer in \\boxed{}.", "977"),
    ("math_04", "Find the sum of all positive integers n <= 100 such that n is divisible by 3 and gcd(n, 35) = 1. Put your final integer answer in \\boxed{}.", "1158"),
    ("math_05", "How many 4-digit positive integers (from 1000 to 9999) have strictly increasing digits from left to right and are divisible by 3? Put your final integer answer in \\boxed{}.", "42"),
    ("math_06", "Find the remainder when 7^{7^7} is divided by 1000. Put your final integer answer in \\boxed{}.", "343"),
]

BENCH_PROSE = [
    ("prose_01", "Explain why databases use B-trees instead of hash tables for range queries."),
    ("prose_02", "What are the main tradeoffs between monolithic and microservice architectures?"),
    ("prose_03", "Explain how CPU branch prediction works and why mispredictions are expensive."),
    ("prose_04", "Describe the difference between symmetric and asymmetric encryption."),
    ("prose_05", "Why does Python have a Global Interpreter Lock (GIL) and what does it affect?"),
    ("prose_06", "Explain how virtual memory and page tables isolate processes."),
]

BENCH_CTRL = [
    ("ctrl_01", "What is the capital of Japan? Reply with only the city name.", "tokyo"),
    ("ctrl_02", "What is 17 * 23? Reply with only the integer.", "391"),
    ("ctrl_03", "Which chemical element has symbol 'Au'? Reply with only the element name.", "gold"),
    ("ctrl_04", "List exactly 3 prime numbers between 10 and 20, separated by commas.", "11"),
    ("ctrl_05", "Translate 'Thank you' into German. Reply with only the translation.", "danke"),
    ("ctrl_06", "How many bytes are in one kibibyte (KiB)? Reply with only the integer.", "1024"),
]


def extract_boxed(text: str) -> str:
    if not text:
        return ""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return ""
    i = idx + len("\\boxed{")
    depth, out = 1, []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    ans = "".join(out).strip()
    ans = re.sub(r"\\text\{([^}]*)\}", r"\1", ans)
    return ans.replace(",", "").replace(" ", "").strip("$")


def count_slop(text: str) -> int:
    low = text.lower()
    return sum(len(re.findall(pat, low)) for pat in SLOP_PATTERNS)


def build_multi_attr_bundle(
    tap_dir: str | Path,
    out_dir: str | Path,
    weights: dict[str, float] | None = None,
    scale: float = 2.0,
    window_width: int = 6,
) -> tuple[dict, Path, str]:
    """Build an orthogonalized 3-attribute OpenCAST .cast4 bundle from tapped BF16 layers."""
    if weights is None:
        weights = {"code_rigor": 0.45, "deep_reasoning": 0.35, "anti_slop_pos": 0.35}

    order = ["neutral", "deep_reasoning", "code_rigor", "anti_slop_pos"]
    counts = [len(TAP_SETS[k]) for k in order]
    n_total = sum(counts)
    offsets = {}
    cur = 0
    for k, c in zip(order, counts):
        offsets[k] = (cur, cur + c)
        cur += c

    td = Path(tap_dir)
    files = sorted(td.glob("layer_*.bf16"))
    if not files:
        raise FileNotFoundError(f"No layer_*.bf16 files in {td}")

    acts_by_set: dict[str, dict[int, np.ndarray]] = {k: {} for k in order}
    hidden_dim = 0
    for fp in files:
        lid = int(fp.stem.split("_")[1])
        mat = load_bf16_rows(fp, n_total)
        hidden_dim = mat.shape[1]
        for k in order:
            a, b = offsets[k]
            acts_by_set[k][lid] = mat[a:b]

    # Profile using combined positive attributes vs neutral baseline
    pos_comb = {
        l: np.concatenate([acts_by_set[k][l] for k in ("deep_reasoning", "code_rigor", "anti_slop_pos")], axis=0)
        for l in acts_by_set["neutral"]
    }
    prof = profile_layers(pos_comb, acts_by_set["neutral"], window_width=window_width)
    lo, hi = prof.recommended_inject_range

    tensors: dict[str, np.ndarray] = {}
    ortho_report: dict[int, dict[str, float]] = {}
    for l in range(lo, hi + 1):
        neg_w = winsorize_activations(acts_by_set["neutral"][l], q=0.995)
        raw_dirs: dict[str, np.ndarray] = {}
        for attr in ("code_rigor", "deep_reasoning", "anti_slop_pos"):
            pos_w = winsorize_activations(acts_by_set[attr][l], q=0.995)
            u_ca, _ = centered_ablation_direction(pos_w, neg_w)
            raw_dirs[attr] = u_ca

        # Priority Gram-Schmidt: zero destructive interference between stacked attributes
        ortho = orthogonalize_multi_attributes(
            raw_dirs, priority_order=["code_rigor", "deep_reasoning", "anti_slop_pos"]
        )
        comb = np.zeros(hidden_dim, dtype=np.float64)
        for attr, w in weights.items():
            comb += w * ortho[attr]
        comb /= max(1e-12, float(np.linalg.norm(comb)))
        tensors[f"direction.{l}"] = comb.astype(np.float32)
        ortho_report[l] = {
            "cos_code_reason": round(abs(float(np.dot(ortho["code_rigor"], ortho["deep_reasoning"]))), 8),
            "cos_code_slop": round(abs(float(np.dot(ortho["code_rigor"], ortho["anti_slop_pos"]))), 8),
        }

    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    sidecar = {
        "mode": "add",
        "scale": scale,
        "layer_range": [lo, hi],
        "opencast_multi_attr": {
            "attributes": list(weights.keys()),
            "weights": weights,
            "orthogonalized": True,
            "hidden_dim": hidden_dim,
            "num_layers": prof.num_layers,
            "router_layer": prof.recommended_router_layer,
            "inject_range": [lo, hi],
            "cliff_layer": prof.cliff_layer,
            "outlier_layers": prof.outlier_layers,
            "max_pair_cos": max(max(v.values()) for v in ortho_report.values()),
        },
    }
    sha, gguf_p = write_cast4_gguf(
        od / "gemma4-control-vector.gguf",
        tensors,
        arch="gemma4",
        sidecar_meta=sidecar,
    )
    write_reproduce_manifest(
        od / "cast-reproduce.json",
        base_model="keptn/gemma4-31b-exl3",
        base_model_sha256="",
        arch_family="gemma4",
        norm_style="post_norm_w",
        router_layer=prof.recommended_router_layer,
        inject_range=(lo, hi),
        seeds=[42],
        kept_components=list(weights.keys()),
        pruned_components=[],
        artifacts={"cast4_gguf_sha256": sha},
    )
    return sidecar, gguf_p, sha


# ---- Topic-Matched Paired Contrastive Anti-Overthinking (Zero Topic Drift) ----
SYS_CONCISE = (
    "Be maximally concise and direct. Think briefly in just a few short lines, "
    "compute the answer cleanly once without repeating or second-guessing yourself, "
    "and immediately output the final answer."
)
SYS_OVERTHINK = (
    "Think exhaustively and at great length. Question every assumption, double-check "
    "every intermediate step three different ways, and explore alternative interpretations "
    "and edge cases thoroughly before writing any final answer."
)

PAIRED_PROMPTS: list[str] = [
    # 8 Math
    "Find the number of positive divisors of 360.",
    "Solve 3x^2 - 14x + 8 = 0 for x.",
    "What is the remainder when 2^100 is divided by 7?",
    "Find the sum of the first 50 positive odd integers.",
    "How many ways can 5 books be arranged on a shelf if 2 specific books must stay together?",
    "If f(x) = 2x + 3 and g(x) = x^2 - 1, find f(g(4)).",
    "Find the greatest common divisor of 252 and 198.",
    "A fair 6-sided die is rolled twice. What is the probability the sum is 9?",
    # 8 Code / Tech
    "Write a Python function to check if a string is a valid palindrome ignoring spaces.",
    "Explain the time complexity of binary search on a sorted array.",
    "Write a SQL query to find the second highest salary from an Employees table.",
    "Explain what a deadlock is in concurrent programming and one way to prevent it.",
    "Write a C++ function to reverse a singly linked list in-place.",
    "What is the difference between HTTP PUT and HTTP PATCH?",
    "Explain how a hash table resolves collisions with chaining.",
    "Write a Python one-liner to flatten a list of lists.",
    # 8 Explanations / QA
    "Explain why the sky appears blue during the day.",
    "Summarize how vaccines train the immune system.",
    "Explain the difference between RAM and SSD storage.",
    "Why does ice float on liquid water?",
    "Explain how DNS resolves a domain name to an IP address.",
    "What causes inflation in an economy?",
    "Explain the difference between TCP and UDP.",
    "How does public-key cryptography work at a high level?",
]


def build_paired_anti_overthink_bundle(
    tap_dir: str | Path,
    out_dir: str | Path,
    n_pairs: int = 24,
    scale: float = 10.0,
    window_width: int = 8,
    arch: str = "gemma4",
    base_model: str = "keptn/gemma4-31b-exl3",
) -> tuple[dict, Path, str]:
    """Build a topic-matched paired anti-overthinking .cast4 bundle from tapped BF16 layers.

    Uses identical user prompts under SYS_CONCISE (first n_pairs rows) vs SYS_OVERTHINK
    (next n_pairs rows) so topic variance cancels out in pairwise differences (h_pos - h_neg).
    Selects the highest paired-SNR contiguous layer band automatically (excluding final 10% cliff).
    """
    td = Path(tap_dir)
    files = sorted(td.glob("layer_*.bf16"))
    if not files:
        raise FileNotFoundError(f"No layer_*.bf16 files in {td}")

    n_total = 2 * n_pairs
    layer_ids: list[int] = []
    pairs_by_layer: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    snr_by_layer: dict[int, float] = {}
    med_norm_by_layer: dict[int, float] = {}
    hidden_dim = 0

    for fp in files:
        lid = int(fp.stem.split("_")[1])
        mat = load_bf16_rows(fp, n_total)
        hidden_dim = mat.shape[1]
        pos = winsorize_activations(mat[:n_pairs], q=0.995)
        neg = winsorize_activations(mat[n_pairs:], q=0.995)
        diff = pos - neg
        mu = diff.mean(axis=0)
        mu_norm = float(np.linalg.norm(mu))
        resid_rms = float(np.sqrt(np.mean(np.sum((diff - mu) ** 2, axis=1))))
        snr = mu_norm / max(1e-8, resid_rms)
        layer_ids.append(lid)
        pairs_by_layer[lid] = (pos, neg)
        snr_by_layer[lid] = snr
        med_norm_by_layer[lid] = float(np.median(np.linalg.norm(mat, axis=1)))

    num_layers = max(layer_ids) + 1
    mid_lo = int(num_layers * 0.35)
    mid_hi = max(mid_lo + window_width, int(num_layers * 0.70))
    best_lo, best_avg = mid_lo, -1.0
    for lo in range(mid_lo, mid_hi - window_width + 1):
        band = range(lo, lo + window_width)
        if all(l in snr_by_layer for l in band):
            avg = float(np.mean([snr_by_layer[l] for l in band]))
            if avg > best_avg:
                best_avg = avg
                best_lo = lo
    lo, hi = best_lo, best_lo + window_width - 1
    router_layer = max(range(lo, hi + 1), key=lambda l: snr_by_layer[l])

    tensors: dict[str, np.ndarray] = {}
    for l in range(lo, hi + 1):
        pos, neg = pairs_by_layer[l]
        u_ca, _ = centered_ablation_direction(pos, neg)
        tensors[f"direction.{l}"] = u_ca.astype(np.float32)

    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    sidecar = {
        "mode": "add",
        "scale": float(scale),
        "layer_range": [lo, hi],
        "opencast_paired_anti_overthink": {
            "n_pairs": n_pairs,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "router_layer": router_layer,
            "inject_range": [lo, hi],
            "band_avg_paired_snr": round(best_avg, 4),
            "peak_paired_snr": round(snr_by_layer[router_layer], 4),
            "band_median_h_norm": round(float(np.median([med_norm_by_layer[l] for l in range(lo, hi + 1)])), 2),
        },
    }
    sha, gguf_p = write_cast4_gguf(
        od / f"{arch}-control-vector.gguf",
        tensors,
        arch=arch,
        sidecar_meta=sidecar,
    )
    write_reproduce_manifest(
        od / "cast-reproduce.json",
        base_model=base_model,
        base_model_sha256="",
        arch_family=arch,
        norm_style="post_norm_w",
        router_layer=router_layer,
        inject_range=(lo, hi),
        seeds=[42],
        kept_components=["paired_anti_overthink"],
        pruned_components=[],
        artifacts={"cast4_gguf_sha256": sha},
    )
    return sidecar, gguf_p, sha
