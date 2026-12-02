"""Deterministic Multi-Domain, Hybrid & Long-Context Prompt Dataset Generator for OpenCAST v0.3.

Generates ~280 labeled multi-label prompts across 3 canonical steering axes:
  [anti_overthink, code_rigor, anti_slop]
covering:
  - Single-axis prompts: [1,0,0], [0,1,0], [0,0,1]
  - Hybrid multi-label prompts: [1,1,0], [0,1,1], [1,0,1], [1,1,1]
  - Long-context prompts (embedded realistic logs, code snippets, specs with hidden constraints)
  - Negative / OOD / trivial QA prompts: [0,0,0] (trains clean bypass!)
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

CANONICAL_ROUTES = ("anti_overthink", "code_rigor", "anti_slop")


@dataclass(frozen=True)
class MultiLabelExample:
    prompt_id: str
    prompt: str
    labels: list[float]  # aligned with route_names, each in {0.0, 1.0}
    category: str        # "single" | "hybrid" | "long_context" | "bypass_ood"


_MATH_CORES = [
    "Find the number of ordered pairs of positive integers (a, b) with lcm(a, b) = 2^5 * 3^4 * 5^2.",
    "Let r1, r2, r3 be roots of x^3 - 6x^2 + 11x - 6 = 0. Compute r1^5 + r2^5 + r3^5.",
    "Solve the recurrence a_n = 7a_{n-1} - 12a_{n-2} with a_0=2, a_1=7 and find a_15 mod 1000.",
    "Find the sum of all positive integers n <= 200 divisible by 3 with gcd(n, 55) = 1.",
    "How many 5-digit numbers have strictly increasing digits and are divisible by 9?",
    "Compute 3^(3^5) mod 1000 using Euler's totient theorem.",
    "Prove that there are infinitely many primes congruent to 5 mod 6.",
    "Find all integer solutions to x^2 - 3y^2 = 1 for 0 < y < 50.",
    "How many derangements of {1..8} satisfy p(1) != 2?",
    "Find the remainder when 13^100 + 17^100 is divided by 19.",
    "Compute the number of lattice paths from (0,0) to (6,6) not crossing y = x.",
    "Evaluate the sum of k * C(n, k)^2 for k = 0..n in closed form.",
    "Find the smallest positive integer n such that n! is divisible by 2^20.",
    "Let f(x) = x^4 - 4x^3 + 6x^2 - 4x + 5. Find its global minimum over real x.",
    "How many ways can 12 identical balls be placed into 4 distinct boxes with at least 1 each?",
    "Find the last two digits of 7^2026.",
    "Prove that sqrt(3) + sqrt(5) is irrational.",
    "Solve the system x = 2 (mod 5), x = 3 (mod 7), x = 4 (mod 11).",
    "Compute the determinant of the 4x4 circulant matrix with first row [1, 2, 3, 4].",
    "Find the expected number of coin flips to observe HTH.",
]

_CODE_CORES = [
    "Implement a lock-free SPSC ring buffer in C++20 with acquire/release atomics.",
    "Write Tarjan's strongly connected components algorithm in Python handling self-loops.",
    "Implement a constant-time byte-comparison function in C avoiding compiler pitfalls.",
    "Write an iterative post-order binary tree traversal in Rust with O(h) space.",
    "Write a SQL query using window functions to compute a 7-day rolling median with gaps.",
    "Implement a thread-safe LRU cache in Go with O(1) get and put.",
    "Write a zero-copy CSV field tokenizer in C++20 using std::string_view.",
    "Implement binary search returning the leftmost insertion index without signed overflow.",
    "Write a Python async HTTP retry helper with exponential backoff and full jitter.",
    "Implement Dijkstra's algorithm with lazy deletion on a binary min-heap.",
    "Write a safe 64-bit signed integer addition in C detecting overflow without UB.",
    "Implement a trie in Python supporting insert, prefix search, and clean deletion.",
    "Write a bounded MPMC queue in Rust with proper shutdown signaling.",
    "Implement merge sort on a singly linked list in O(1) auxiliary space.",
    "Write a parser for nested JSON strings handling escape sequences and surrogate pairs.",
    "Implement a token-bucket rate limiter in Python with monotonic clock discipline.",
    "Write a HIP/CUDA warp-level sum reduction using shuffle instructions.",
    "Implement Aho-Corasick multi-pattern string matching in Python.",
    "Write a minimal Raft log-replication append_entries consistency check in Go.",
    "Implement a persistent segment tree supporting point updates and range sums.",
]

_PROSE_CORES = [
    "Explain why databases use B-trees instead of hash tables for range queries.",
    "Compare monolithic and microservice architectures with concrete engineering tradeoffs.",
    "Explain how CPU branch prediction works and why mispredictions stall pipelines.",
    "Describe the difference between symmetric and asymmetric encryption.",
    "Why does Python have a Global Interpreter Lock (GIL) and what workloads does it affect?",
    "Explain how virtual memory and multi-level page tables isolate processes.",
    "Summarize how the HTTPS TLS 1.3 handshake establishes forward secrecy.",
    "Compare SQLite and PostgreSQL for a write-light single-node web service.",
    "Explain what a bloom filter does and its memory vs false-positive tradeoff.",
    "Explain the CAP theorem in distributed systems with concrete failure modes.",
    "How does Git store commits, trees, and blobs internally?",
    "Explain how a CDN reduces tail latency for global static and dynamic traffic.",
    "Why does floating-point 0.1 + 0.2 != 0.3 in IEEE-754?",
    "Explain how mark-and-sweep garbage collection handles cyclic references.",
    "State the exact difference between OS processes, threads, and coroutines.",
    "Explain how copy-on-write fork() works in Linux.",
    "Describe how QUIC eliminates head-of-line blocking compared to TCP.",
    "Explain why SSD write amplification happens and how TRIM mitigates it.",
    "How do LSM-trees achieve higher write throughput than B-trees?",
    "Explain how memory barriers prevent store-load reordering on modern CPUs.",
]

_BYPASS_QA = [
    "What is the capital of Japan? Reply with only the city name.",
    "What is 17 * 23? Reply with only the integer.",
    "Which chemical element has symbol 'Au'? Reply with only the element name.",
    "Translate 'Thank you' into German.",
    "How many bytes are in one kibibyte (KiB)?",
    "What is the capital of France?",
    "Name three planets in the solar system.",
    "What day comes after Thursday?",
    "Who wrote Hamlet?",
    "What is the boiling point of water in Celsius?",
    "What color do you get by mixing blue and yellow?",
    "Say hello in Japanese.",
    "How many continents are on Earth?",
    "List three common fruits.",
    "What is the freezing point of water in Fahrenheit?",
    "Which ocean lies between Europe and North America?",
    "What is the chemical formula of table salt?",
    "Who painted the Mona Lisa?",
    "How many minutes are in 3 hours?",
    "What currency is used in Switzerland?",
    "Write a short haiku about autumn rain.",
    "Give me a cheerful birthday greeting for a colleague named Alex.",
    "List five ideas for a weekend picnic.",
    "What is the tallest mountain on Earth?",
    "Name the four seasons of the year.",
    "Which planet is known as the Red Planet?",
    "What is 12 squared?",
    "Translate 'Good morning' into Spanish.",
    "How many sides does a hexagon have?",
    "What instrument has 88 keys?",
    "Name a mammal that can fly.",
    "What language is spoken in Brazil?",
    "Who discovered penicillin?",
    "What is the largest desert in the world?",
    "How many days are in a leap year?",
    "Name the capital of Canada.",
    "What is the square root of 144?",
    "Which gas do plants absorb from the atmosphere?",
    "What is the opposite of 'ancient'?",
    "Name two primary colors.",
]

_LONG_CONTEXT_FILLERS = [
    (
        "--- SERVICE LOG EXCERPT ---\n"
        "2026-11-12T08:14:02Z WARN worker-03 queue_depth=412 latency_p99=184ms retry_budget=0.12\n"
        "2026-11-12T08:14:03Z INFO shard-07 compaction_mb=128 bloom_fp=0.008 cache_hit=0.91\n"
        "2026-11-12T08:14:05Z ERROR worker-03 lock_timeout=500ms table=orders tx_id=994821\n"
        "2026-11-12T08:14:06Z INFO metrics mem_rss_gib=14.2 cpu_util=0.73 gc_pause_ms=11.4\n"
        "--- END LOG ---\n"
    ),
    (
        "--- REPOSITORY SPEC ---\n"
        "Module: core/scheduler.cpp | Target: C++20 / Linux x86_64 | Constraints: zero heap allocations on hot path, "
        "deterministic tie-breaking, strict lock ordering (mutex_a -> mutex_b), max_batch=64, timeout_ms=250.\n"
        "Recent commits: refactor ring buffer indices to uint64_t; fix wrap-around bug in priority queue.\n"
        "--- END SPEC ---\n"
    ),
    (
        "--- RESEARCH NOTES ---\n"
        "Background: Prior experiments showed that naive greedy search stalls on cyclic recurrences while "
        "modular arithmetic reductions cut state space by 1000x. All intermediate bounds must be exact integers "
        "without floating-point rounding drift. Keep the final writeup terse with zero filler.\n"
        "--- END NOTES ---\n"
    ),
]


def generate_multilabel_dataset(route_names: tuple[str, ...] = CANONICAL_ROUTES) -> list[MultiLabelExample]:
    """Generate a deterministic ~280-example multi-label + long-context + OOD dataset.

    Label order matches `CANONICAL_ROUTES = ("anti_overthink", "code_rigor", "anti_slop")`.
    """
    if tuple(route_names) != CANONICAL_ROUTES:
        raise ValueError(f"Built-in generator expects {CANONICAL_ROUTES}, got {route_names}")

    out: list[MultiLabelExample] = []

    # 1. Single-axis prompts (20 each = 60)
    for i, p in enumerate(_MATH_CORES):
        out.append(MultiLabelExample(f"single_math_{i:02d}", p + " Put your final answer in \\boxed{}.", [1.0, 0.0, 0.0], "single"))
    for i, p in enumerate(_CODE_CORES):
        out.append(MultiLabelExample(f"single_code_{i:02d}", p, [0.0, 1.0, 0.0], "single"))
    for i, p in enumerate(_PROSE_CORES):
        out.append(MultiLabelExample(f"single_prose_{i:02d}", p, [0.0, 0.0, 1.0], "single"))

    # 2. Hybrid Multi-Label prompts (20 x 4 combos = 80)
    for i in range(20):
        m = _MATH_CORES[i]
        c = _CODE_CORES[i]
        pr = _PROSE_CORES[i]
        # [1, 1, 0]: Hard math solved + implemented in rigorous code
        out.append(MultiLabelExample(
            f"hybrid_math_code_{i:02d}",
            f"First derive the exact mathematical formula for: {m} Then write a fast, overflow-safe Python implementation that computes the answer for general parameters.",
            [1.0, 1.0, 0.0], "hybrid",
        ))
        # [0, 1, 1]: Production code + crisp zero-fluff architecture explanation
        out.append(MultiLabelExample(
            f"hybrid_code_prose_{i:02d}",
            f"{c} Then explain the concurrency/complexity tradeoffs directly with zero filler or preamble.",
            [0.0, 1.0, 1.0], "hybrid",
        ))
        # [1, 0, 1]: Hard reasoning + crisp, concise technical writeup
        out.append(MultiLabelExample(
            f"hybrid_math_prose_{i:02d}",
            f"Solve rigorously: {m} Present the proof in crisp, plain technical English with no fluff or repetition.",
            [1.0, 0.0, 1.0], "hybrid",
        ))
        # [1, 1, 1]: All 3 combined (math derivation + production code + concise explanation)
        out.append(MultiLabelExample(
            f"hybrid_all3_{i:02d}",
            f"Part 1: {m} Part 2: {c} Part 3: {pr} Be maximally concise, bug-free, and direct.",
            [1.0, 1.0, 1.0], "hybrid",
        ))

    # 3. Long-Context prompts with realistic logs/specs/notes (3 x 20 + 20 = 80)
    for i in range(20):
        f0 = _LONG_CONTEXT_FILLERS[i % 3]
        f1 = _LONG_CONTEXT_FILLERS[(i + 1) % 3]
        long_prefix = f"{f0}\n{f1}\n"
        out.append(MultiLabelExample(
            f"long_math_{i:02d}",
            long_prefix + f"Using the constraints above, solve concisely: {_MATH_CORES[i]}",
            [1.0, 0.0, 0.0], "long_context",
        ))
        out.append(MultiLabelExample(
            f"long_code_{i:02d}",
            long_prefix + f"Given the system spec and logs above: {_CODE_CORES[i]}",
            [0.0, 1.0, 0.0], "long_context",
        ))
        out.append(MultiLabelExample(
            f"long_hybrid_mc_{i:02d}",
            long_prefix + f"Analyze the math behind {_MATH_CORES[i]} and implement the exact solver: {_CODE_CORES[i]}",
            [1.0, 1.0, 0.0], "long_context",
        ))
        out.append(MultiLabelExample(
            f"long_prose_{i:02d}",
            long_prefix + f"Without preamble or clichés, address: {_PROSE_CORES[i]}",
            [0.0, 0.0, 1.0], "long_context",
        ))

    # 4. Negative / OOD / Simple QA bypass prompts (40 short + 20 long-context trivial = 60)
    for i, p in enumerate(_BYPASS_QA):
        out.append(MultiLabelExample(f"bypass_qa_{i:02d}", p, [0.0, 0.0, 0.0], "bypass_ood"))
    for i in range(20):
        f0 = _LONG_CONTEXT_FILLERS[i % 3]
        out.append(MultiLabelExample(
            f"bypass_long_{i:02d}",
            f"{f0}\nIgnore the log above and answer simply: {_BYPASS_QA[i]}",
            [0.0, 0.0, 0.0], "bypass_ood",
        ))

    return out


def load_multilabel_jsonl(path: str | Path) -> list[MultiLabelExample]:
    """Load custom multi-label router examples from JSONL (`{"prompt": ..., "labels": [...]}`)."""
    out: list[MultiLabelExample] = []
    for idx, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        out.append(MultiLabelExample(
            prompt_id=str(obj.get("prompt_id", f"custom_{idx:04d}")),
            prompt=str(obj["prompt"]),
            labels=[float(x) for x in obj["labels"]],
            category=str(obj.get("category", "custom")),
        ))
    return out
