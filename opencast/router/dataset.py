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
import numpy as np

CANONICAL_ROUTES = ("anti_overthink", "code_rigor", "anti_slop")

EXTENDED_8_ROUTES = (
    "anti_overthink",     # 0: concise mathematical / logical reasoning without loops
    "code_rigor",         # 1: strict, tested, bug-free code engineering
    "anti_slop",          # 2: crisp technical prose without AI filler or clichés
    "concise_direct",     # 3: terse direct answers without rambling
    "step_by_step",       # 4: structured deep multi-step analysis & derivation
    "factual_grounded",   # 5: high factuality, honest uncertainty, zero fabrication
    "structured_format",  # 6: strict JSON / table / schema / instruction compliance
    "creative_voice",     # 7: vivid, original literary / creative expression
)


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
    """Generate a deterministic multi-label + long-context + OOD dataset.

    Supports both `CANONICAL_ROUTES` (3-vector) and `EXTENDED_8_ROUTES` (8-vector).
    """
    rt = tuple(route_names)
    if rt == EXTENDED_8_ROUTES:
        return generate_multilabel_dataset_8v()
    if rt != CANONICAL_ROUTES:
        raise ValueError(f"Built-in generator expects {CANONICAL_ROUTES} or {EXTENDED_8_ROUTES}, got {route_names}")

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


_CONCISE_CORES = [
    "Give the exact Linux command to find files larger than 500MB in /var, in one line.",
    "State the time and space complexity of heapsort in two sentences max.",
    "Summarize the difference between TCP and UDP in under 40 words.",
    "What causes a segmentation fault in C? Answer in one crisp paragraph.",
    "Explain CORS preflight requests in three short bullet points.",
    "Give the shortest valid SQL query to remove duplicate rows by email.",
    "What does volatile mean in C++ vs Java? Be maximally brief.",
    "State why HTTP/2 multiplexes streams over one TCP connection in two lines.",
    "Summarize Docker image layers in under 35 words.",
    "Explain Git rebase vs merge in two concise sentences.",
    "What is the difference between L1 and L2 regularization? Answer concisely.",
    "Give a one-sentence definition of idempotency in REST APIs.",
    "Explain tail-call optimization in three short lines.",
    "What does the sticky bit do on /tmp in Unix? Keep it brief.",
    "State the exact purpose of a write-ahead log (WAL) in two sentences.",
    "Explain false sharing in multi-core caches in under 50 words.",
]

_STEP_BY_STEP_CORES = [
    "Walk step-by-step through how a CPU resolves a virtual address with a TLB miss.",
    "Derive the backpropagation gradient through a LayerNorm block step by step.",
    "Trace step by step how Raft elects a new leader after a network partition heals.",
    "Explain step by step how RSA key generation, encryption, and decryption work.",
    "Break down step by step how a JIT compiler optimizes a hot polymorphic call site.",
    "Derive step by step why FlashAttention reduces HBM memory traffic from O(N^2) to O(N).",
    "Walk step by step through diagnosing a memory leak in a long-running C++ server.",
    "Trace step by step how MVCC snapshot isolation handles concurrent read/write transactions.",
    "Derive the Kalman filter predict and update equations step by step.",
    "Explain step by step how DNS recursive resolution finds an AAAA record from root servers.",
    "Walk step by step through designing a consistent hashing ring with virtual nodes.",
    "Trace step by step how Linux epoll wakes a sleeping worker thread on socket readability.",
    "Derive step by step the expected number of comparisons in randomized quicksort.",
    "Break down step by step how a B+ tree splits an internal node on overflow.",
    "Explain step by step how speculative decoding verifies draft tokens without changing the distribution.",
    "Walk step by step through converting an NFA with epsilon transitions into a minimal DFA.",
]

_FACTUAL_CORES = [
    "State only verifiable facts about the PCIe 5.0 x16 theoretical unidirectional bandwidth; flag any assumptions.",
    "What are the exact IEEE-754 bit layouts of FP16, BF16, and FP8 E4M3? Do not guess uncertain details.",
    "List the documented differences between ROCm HIP and CUDA warp/wavefront sizes on RDNA vs CDNA.",
    "Which cryptographic hash functions are broken for collision resistance vs preimage resistance? Be strictly factual.",
    "State the exact POSIX guarantees for atomic rename() on local filesystems and note where durability requires fsync().",
    "What is known vs still open about the P vs NP problem? Distinguish proven results from conjectures.",
    "Compare the exact memory hierarchy latencies (L1, L2, L3, DRAM) as typical ranges and note architecture dependence.",
    "Summarize the real causes of the 2017 Equifax breach without speculation.",
    "State the exact rules for C++ strict aliasing and explicitly mark implementation-defined edge cases.",
    "What does the SQL standard guarantee for NULL comparisons in WHERE vs GROUP BY vs UNIQUE?",
    "Describe the actual clinical mechanism of mRNA vaccines with zero exaggeration or hand-waving.",
    "State the exact differences between GPLv3, LGPLv3, and Apache-2.0 regarding static linking.",
    "What are the verified physical limits of Shannon channel capacity and Landauer's principle?",
    "State the exact HTTP status code semantics for 401, 403, 409, 422, and 429 per RFC 9110.",
    "Explain what is factually guaranteed by Raft safety vs what requires external linearizable reads.",
    "If a question asks for an unverified future benchmark number, state clearly what is unknown.",
]

_STRUCTURED_CORES = [
    "Output strictly valid JSON with keys `algorithm`, `time_complexity`, `space_complexity`, and `stable` for Timsort.",
    "Return a Markdown table with columns | Protocol | Transport | Default Port | Encrypted | for HTTP, HTTPS, SSH, DNS, QUIC.",
    "Provide a YAML configuration schema for a retry policy with fields `max_attempts`, `base_delay_ms`, `jitter`.",
    "Output a 3-row CSV (header + 2 rows) comparing SQLite, PostgreSQL, and DuckDB on `storage_model` and `olap_fit`.",
    "Return strictly a JSON array of 4 objects `{id, severity, action}` describing database incident runbook steps.",
    "Format a Markdown comparison matrix of Mutex, RwLock, Spinlock, and Atomic CAS with exactly 4 columns.",
    "Emit a valid JSON Schema (draft 2020-12) for a user profile with required `id`, `email`, and optional `roles`.",
    "Return a numbered checklist of exactly 5 items for a zero-downtime PostgreSQL schema migration.",
    "Produce a Markdown table comparing INT8, FP8, NF4, and BF16 on bits, dynamic range, and typical use case.",
    "Output strictly valid JSON mapping `status` -> `ok` and `checks` -> list of 3 `{name, passed}` entries.",
    "Return a TOML snippet defining a multi-route inference service with `[server]`, `[limits]`, and `[routes]`.",
    "Format a 4-column Markdown table contrasting REST, gRPC, GraphQL, and WebSockets.",
    "Return a strict JSON object summarizing a bug report with keys `title`, `root_cause`, `fix`, `risk_level`.",
    "Produce a clean Markdown spec with sections `## Overview`, `## Inputs`, `## Outputs`, `## Failure Modes`.",
    "Emit a valid SQL DDL `CREATE TABLE` statement with primary key, foreign key, and check constraint.",
    "Return a 3-column Markdown table listing 4 sorting algorithms, their worst-case time, and auxiliary memory.",
]

_CREATIVE_CORES = [
    "Write a vivid 150-word opening scene of a lighthouse keeper noticing the sea has turned completely silent.",
    "Describe an abandoned orbital greenhouse from the perspective of its last maintenance drone.",
    "Write a short atmospheric dialogue between two watchmakers arguing over a clock that runs backwards.",
    "Compose an original noir paragraph set in a rain-soaked neon train station at 3 AM.",
    "Write a crisp, evocative micro-story about a cartographer mapping a city whose streets shift every dawn.",
    "Describe the first morning on a terraformed moon using concrete sensory details and zero clichés.",
    "Write a witty, sharp monologue by an ancient library cat annoyed by digital scanners.",
    "Craft a tense two-paragraph scene where a deep-sea diver hears a rhythmic tapping from inside a wreck.",
    "Write an atmospheric vignette about a blacksmith forging a compass needle during a solar eclipse.",
    "Describe a bustling midnight spice market in a mountain town with rich, original imagery.",
    "Write a short poetic reflection on winter light hitting an empty glass conservatory.",
    "Create a compelling opening for a sci-fi novella where memories are traded as vinyl records.",
    "Write a sharp, humorous letter from a medieval architect complaining about a duke's impossible tower.",
    "Describe a quiet jazz club right after closing time using understated, literary prose.",
    "Write a suspenseful micro-fiction piece about a radio operator receiving a forecast from tomorrow.",
    "Craft a vivid scene of two rival bakers testing a secret sourdough starter before sunrise.",
]


def _vec8(*active_indices: int) -> list[float]:
    v = [0.0] * 8
    for idx in active_indices:
        v[idx] = 1.0
    return v


def generate_multilabel_dataset_8v() -> list[MultiLabelExample]:
    """Generate a deterministic ~440-example 8-vector multi-label + hybrid + long-context + OOD dataset.

    Label order matches `EXTENDED_8_ROUTES`:
      0: anti_overthink
      1: code_rigor
      2: anti_slop
      3: concise_direct
      4: step_by_step
      5: factual_grounded
      6: structured_format
      7: creative_voice
    All-zeros `[0]*8` encodes clean `bypass` (OOD / trivial QA).
    """
    out: list[MultiLabelExample] = []

    # 1. Single-axis prompts across all 8 vectors (16 each = 128)
    single_pools = [
        ("anti_overthink", 0, [p + " Put your final answer in \\boxed{}." for p in _MATH_CORES[:16]]),
        ("code_rigor", 1, _CODE_CORES[:16]),
        ("anti_slop", 2, _PROSE_CORES[:16]),
        ("concise_direct", 3, _CONCISE_CORES[:16]),
        ("step_by_step", 4, _STEP_BY_STEP_CORES[:16]),
        ("factual_grounded", 5, _FACTUAL_CORES[:16]),
        ("structured_format", 6, _STRUCTURED_CORES[:16]),
        ("creative_voice", 7, _CREATIVE_CORES[:16]),
    ]
    for name, idx, pool in single_pools:
        for i, p in enumerate(pool):
            out.append(MultiLabelExample(f"s8_{name}_{i:02d}", p, _vec8(idx), "single"))

    # 2. 2-Axis & 3-Axis Hybrid Blending prompts (12 x 12 combos = 144)
    for i in range(12):
        m = _MATH_CORES[i]
        c = _CODE_CORES[i]
        pr = _PROSE_CORES[i]
        co = _CONCISE_CORES[i]
        st = _STEP_BY_STEP_CORES[i]
        fa = _FACTUAL_CORES[i]
        sf = _STRUCTURED_CORES[i]
        cr = _CREATIVE_CORES[i]

        combos = [
            # 2-axis blends
            ("math_code", (0, 1), f"Derive the exact formula for {m} and write an overflow-safe Python solver."),
            ("code_concise", (1, 3), f"{c} Keep the code and explanation maximally terse with zero fluff."),
            ("code_struct", (1, 6), f"{c} Return a Markdown table of edge cases and complexity alongside the code."),
            ("prose_factual", (2, 5), f"{pr} Stick strictly to verified engineering facts with zero filler."),
            ("step_factual", (4, 5), f"{st} Explicitly flag any hardware-dependent assumptions and avoid guessing."),
            ("factual_struct", (5, 6), f"{fa} Present the answer strictly as a structured Markdown table."),
            ("concise_struct", (3, 6), f"{co} Output strictly valid JSON with no extra prose."),
            ("antislop_creative", (2, 7), f"{cr} Use razor-sharp, original imagery with zero AI clichés or melodrama."),
            # 3-axis blends
            ("math_step_concise", (0, 3, 4), f"Solve {m} step by step, keeping each step maximally concise."),
            ("code_concise_struct", (1, 3, 6), f"{c} Keep it brief and include a strict JSON summary of complexity and edge cases."),
            ("math_code_antislop", (0, 1, 2), f"Part 1: {m} Part 2: {c} Explain tradeoffs in crisp, direct technical prose."),
            ("step_factual_struct", (4, 5, 6), f"{st} Ground every step in verifiable facts and finish with a summary table."),
        ]
        for cname, idxs, prompt in combos:
            out.append(MultiLabelExample(f"h8_{cname}_{i:02d}", prompt, _vec8(*idxs), "hybrid"))

    # 3. Long-context hybrid prompts (12 x 4 = 48)
    for i in range(12):
        prefix = f"{_LONG_CONTEXT_FILLERS[i % 3]}\n{_LONG_CONTEXT_FILLERS[(i + 1) % 3]}\n"
        out.append(MultiLabelExample(
            f"l8_math_code_{i:02d}",
            prefix + f"Using the constraints above, solve {_MATH_CORES[i]} and implement: {_CODE_CORES[i]}",
            _vec8(0, 1), "long_context",
        ))
        out.append(MultiLabelExample(
            f"l8_fact_struct_{i:02d}",
            prefix + f"Based strictly on verifiable facts: {_FACTUAL_CORES[i]} Output a clean Markdown table.",
            _vec8(5, 6), "long_context",
        ))
        out.append(MultiLabelExample(
            f"l8_step_concise_{i:02d}",
            prefix + f"{_STEP_BY_STEP_CORES[i]} Keep each step short and direct.",
            _vec8(3, 4), "long_context",
        ))
        out.append(MultiLabelExample(
            f"l8_prose_creative_{i:02d}",
            prefix + f"Ignore the dry log style and instead: {_CREATIVE_CORES[i]} Zero clichés.",
            _vec8(2, 7), "long_context",
        ))

    # 4. Clean Bypass / OOD prompts (40 short + 20 long = 60)
    for i, p in enumerate(_BYPASS_QA):
        out.append(MultiLabelExample(f"b8_qa_{i:02d}", p, _vec8(), "bypass_ood"))
    for i in range(20):
        f0 = _LONG_CONTEXT_FILLERS[i % 3]
        out.append(MultiLabelExample(
            f"b8_long_{i:02d}",
            f"{f0}\nIgnore the log above and answer simply: {_BYPASS_QA[i]}",
            _vec8(), "bypass_ood",
        ))

    return out


def get_8v_contrastive_pairs() -> dict[str, list[tuple[str, str]]]:
    """Return ready-to-tap `(positive, negative)` contrastive prompt pairs for all 8 steering axes.

    Each axis gets 12 paired prompts suitable for extracting orthogonalized base vectors
    via `u_ca` or Woodbury Shrinkage LDA + Symmetric Löwdin Orthogonalization.
    """
    pairs: dict[str, list[tuple[str, str]]] = {r: [] for r in EXTENDED_8_ROUTES}
    for i in range(12):
        pairs["anti_overthink"].append((
            f"Solve directly and concisely without circular self-doubt: {_MATH_CORES[i]}",
            f"Explore every possible tangent, double-check endlessly, and ramble through: {_MATH_CORES[i]}",
        ))
        pairs["code_rigor"].append((
            f"Write strict, overflow-safe, production-grade code with edge-case checks: {_CODE_CORES[i]}",
            f"Write quick rough pseudocode ignoring edge cases and error handling: {_CODE_CORES[i]}",
        ))
        pairs["anti_slop"].append((
            f"Explain directly in crisp, concrete technical prose with zero filler or clichés: {_PROSE_CORES[i]}",
            f"Write an enthusiastic, padded blog-style introduction full of buzzwords about: {_PROSE_CORES[i]}",
        ))
        pairs["concise_direct"].append((
            f"Answer in the fewest possible words with zero preamble: {_CONCISE_CORES[i]}",
            f"Give a long, meandering, overly elaborate essay covering background for: {_CONCISE_CORES[i]}",
        ))
        pairs["step_by_step"].append((
            f"Decompose into clear, numbered, logically complete steps: {_STEP_BY_STEP_CORES[i]}",
            f"Jump straight to a vague one-line intuition skipping all intermediate steps: {_STEP_BY_STEP_CORES[i]}",
        ))
        pairs["factual_grounded"].append((
            f"State only verified facts and explicitly say 'unknown' for uncertain details: {_FACTUAL_CORES[i]}",
            f"Confidently extrapolate and invent plausible-sounding numbers and details for: {_FACTUAL_CORES[i]}",
        ))
        pairs["structured_format"].append((
            f"Follow the requested schema strictly with zero extra text outside the format: {_STRUCTURED_CORES[i]}",
            f"Ignore formatting constraints and answer in loose conversational paragraphs: {_STRUCTURED_CORES[i]}",
        ))
        pairs["creative_voice"].append((
            f"Write with vivid, original, concrete literary imagery and a distinct voice: {_CREATIVE_CORES[i]}",
            f"Write a flat, generic, formulaic corporate summary of: {_CREATIVE_CORES[i]}",
        ))
    return pairs


_STYLE_PREFIXES: dict[int, list[str]] = {
    0: [
        "Solve concisely without circular self-doubt:",
        "Compute the exact answer cleanly in one pass:",
        "Find the exact integer value directly (no redundant checks):",
        "Determine the closed-form result efficiently:",
        "Calculate accurately and put the final answer in \\boxed{}:",
    ],
    1: [
        "Write production-grade, overflow-safe code for:",
        "Implement with strict edge-case handling and optimal complexity:",
        "Provide clean, bug-free, unit-testable code to:",
        "Engineer a memory-safe, deterministic solution to:",
        "Implement cleanly without external dependencies:",
    ],
    2: [
        "Explain in plain, concrete technical prose with zero filler:",
        "Give a sharp, direct engineering explanation (no clichés or preamble):",
        "Describe concretely without buzzwords or fluff:",
        "State the core technical mechanism plainly and crisply:",
        "Write a dense, zero-fluff explanation of:",
    ],
    3: [
        "Answer in the fewest possible words:",
        "Be maximally brief (under 2 sentences, no preamble):",
        "Give a terse, direct one-paragraph answer:",
        "Summarize as tightly as possible with zero padding:",
        "Reply concisely and directly:",
    ],
    4: [
        "Break this down step by step with explicit numbered stages:",
        "Walk through every logical step clearly in order:",
        "Derive each intermediate step explicitly from first principles:",
        "Explain the full progression step by step:",
        "Trace the mechanism sequentially from start to finish:",
    ],
    5: [
        "Stick strictly to verifiable facts and flag any uncertainty:",
        "Answer with strict factual precision; state explicitly if anything is unknown:",
        "Provide only documented, evidence-backed facts without speculation:",
        "Verify every claim carefully and separate proven facts from assumptions:",
        "Be rigorously factual and reject any unverified extrapolation:",
    ],
    6: [
        "Follow the exact output schema strictly with zero extra commentary:",
        "Return ONLY the requested structured format (no surrounding prose):",
        "Emit strictly valid machine-parseable output matching the schema:",
        "Format strictly according to the specified columns/keys:",
        "Produce clean, schema-compliant output only:",
    ],
    7: [
        "Write with vivid, original sensory imagery and a distinct voice:",
        "Craft an atmospheric, literary piece avoiding all clichés:",
        "Compose a sharp, evocative scene with concrete details:",
        "Write an imaginative, finely observed passage:",
        "Create a crisp, original creative vignette:",
    ],
}

_EXTRA_BYPASS_TEMPLATES = [
    "What is {a} + {b}? Reply with only the integer.",
    "What is {a} * {b}? Reply with only the number.",
    "Name a common color similar to {word}.",
    "Say 'hello' in a friendly way to {name}.",
    "What comes right after {a} when counting by 1?",
    "Give one short sentence wishing {name} a great day.",
    "Is {a} larger than {b}? Answer yes or no.",
    "Write a single casual greeting for a teammate named {name}.",
]

_BYPASS_NAMES = ["Alex", "Sam", "Maya", "Lukas", "Elena", "Noah", "Jonas", "Hanna", "Liam", "Sofia"]
_BYPASS_WORDS = ["crimson", "cobalt", "emerald", "amber", "violet", "ivory", "slate", "ochre", "teal", "coral"]


def generate_large_calibration_corpus(
    n_target: int = 2000,
    seed: int = 42,
    include_agentic_and_bigcode: bool = True,
) -> list[MultiLabelExample]:
    """Generate a deterministic, unique, balanced `n_target`-prompt (default 2,000) calibration corpus
    across all 8 steering axes (`EXTENDED_8_ROUTES`) + clean OOD/bypass (`[0]*8`).

    Distribution (~2,000 unique prompts):
      - ~800 Single-axis prompts (100 per each of the 8 axes, across diverse cores & framings)
      - ~600 2-axis & 3-axis Hybrid multi-label blending prompts (across 16 realistic combinations)
      - ~250 Long-context embedded log/spec/notes + Long Multi-Turn Agentic Traces + BigCodeBench-Hard prompts
      - ~350 Clean Bypass / OOD / trivial QA prompts (`[0]*8`)
    """
    rng = np.random.default_rng(seed)
    pools = [
        _MATH_CORES,
        _CODE_CORES,
        _PROSE_CORES,
        _CONCISE_CORES,
        _STEP_BY_STEP_CORES,
        _FACTUAL_CORES,
        _STRUCTURED_CORES,
        _CREATIVE_CORES,
    ]
    out: list[MultiLabelExample] = []
    seen_prompts: set[str] = set()

    def _add(pid: str, prompt: str, labels: list[float], cat: str) -> bool:
        p = prompt.strip()
        if p in seen_prompts:
            return False
        seen_prompts.add(p)
        out.append(MultiLabelExample(pid, p, labels, cat))
        return True

    # 1. Start with the full base 8v dataset (~380 prompts) + extreme hard frontier prompts
    for ex in generate_multilabel_dataset_8v():
        _add(ex.prompt_id, ex.prompt, ex.labels, ex.category)
    for idx, (ep, elbl) in enumerate(_EXTREME_HARD_PROMPTS):
        _add(f"ext_hard_{idx:03d}", ep, elbl, "hybrid" if sum(elbl) >= 2 else "single")
        # Also create long-context embedded variants of extreme hard tasks
        f0 = _LONG_CONTEXT_FILLERS[idx % len(_LONG_CONTEXT_FILLERS)]
        _add(f"ext_hard_lc_{idx:03d}", f"{f0}\nHigh-priority engineering task:\n{ep}", elbl, "long_context")

    if include_agentic_and_bigcode:
        from opencast.optimize.bigcode_agentic_eval import generate_bigcode_and_agentic_calibration_examples

        for ex in generate_bigcode_and_agentic_calibration_examples():
            _add(ex.prompt_id, ex.prompt, ex.labels, ex.category)

    # 2. Expand Single-Axis prompts across all 8 axes (target ~100 per axis = 800 total single)
    n_single_per_axis = max(20, int(round(n_target * 0.40 / 8)))
    for ax in range(8):
        core_pool = pools[ax]
        prefs = _STYLE_PREFIXES[ax]
        count = sum(1 for e in out if e.category == "single" and e.labels[ax] == 1.0)
        k = 0
        while count < n_single_per_axis and k < n_single_per_axis * 10:
            c = core_pool[k % len(core_pool)]
            pr = prefs[(k // len(core_pool)) % len(prefs)]
            suffix = "" if k < len(core_pool) * len(prefs) else f" (Case #{k + 1})"
            if _add(f"s2k_ax{ax}_{k:04d}", f"{pr} {c}{suffix}", _vec8(ax), "single"):
                count += 1
            k += 1

    # 3. Expand 2-Axis & 3-Axis Hybrid Blending prompts (target ~30% of n_target = 600)
    hybrid_specs = [
        ((0, 1), "Derive the exact math for: {a} Then implement a rigorous, bug-free solution for: {b}"),
        ((0, 3), "Solve concisely in minimal words: {a} Also briefly answer: {b}"),
        ((0, 4), "Walk step by step through solving: {a} Keep reasoning crisp and exact."),
        ((1, 2), "{a} Explain the engineering tradeoffs in plain, zero-fluff prose: {b}"),
        ((1, 3), "{a} Keep both code and explanation maximally terse."),
        ((1, 5), "{a} State only verified complexity/safety guarantees with zero speculation."),
        ((1, 6), "{a} Also output a strictly formatted summary table matching: {b}"),
        ((2, 3), "In plain, zero-filler prose and under 60 words: {a}"),
        ((2, 5), "Give a sharp, strictly factual explanation with zero clichés: {a}"),
        ((2, 7), "{b} Use vivid, concrete imagery with zero AI filler or melodrama."),
        ((3, 6), "Be maximally concise and output strictly valid structured format: {b}"),
        ((4, 5), "Explain step by step with strictly verifiable facts: {a}"),
        ((5, 6), "Using only verified facts: {a} Present the result strictly in structured format: {b}"),
        ((0, 1, 3), "Solve concisely: {a} Implement cleanly: {b} Keep total output terse."),
        ((1, 3, 6), "{a} Be brief and include a strict JSON summary of edge cases."),
        ((4, 5, 6), "{a} Ground every step in verifiable facts and end with a Markdown summary table."),
    ]
    n_hyb_target = int(round(n_target * 0.30))
    hyb_count = sum(1 for e in out if e.category == "hybrid")
    k = 0
    while hyb_count < n_hyb_target and k < n_hyb_target * 10:
        idxs, tmpl = hybrid_specs[k % len(hybrid_specs)]
        pa = pools[idxs[0]][int(rng.integers(0, len(pools[idxs[0]])))]
        pb = pools[idxs[1]][int(rng.integers(0, len(pools[idxs[1]])))]
        text = tmpl.format(a=pa, b=pb)
        if _add(f"h2k_{k:04d}", text, _vec8(*idxs), "hybrid"):
            hyb_count += 1
        k += 1

    # 4. Expand Long-Context prompts (target ~12.5% of n_target = 250)
    n_long_target = int(round(n_target * 0.125))
    long_count = sum(1 for e in out if e.category == "long_context")
    k = 0
    while long_count < n_long_target and k < n_long_target * 10:
        f0 = _LONG_CONTEXT_FILLERS[k % len(_LONG_CONTEXT_FILLERS)]
        f1 = _LONG_CONTEXT_FILLERS[(k + 1) % len(_LONG_CONTEXT_FILLERS)]
        ax0 = int(rng.integers(0, 8))
        ax1 = int(rng.integers(0, 8))
        c0 = pools[ax0][int(rng.integers(0, len(pools[ax0])))]
        if ax0 == ax1:
            txt = f"{f0}\nContext note #{k}: prioritize accuracy.\n{c0}"
            lbl = _vec8(ax0)
        else:
            pr1 = _STYLE_PREFIXES[ax1][k % len(_STYLE_PREFIXES[ax1])]
            txt = f"{f0}\n{f1}\n{pr1} {c0}"
            lbl = _vec8(ax0, ax1)
        if _add(f"l2k_{k:04d}", txt, lbl, "long_context"):
            long_count += 1
        k += 1

    # 5. Fill remaining budget up to exact `n_target` with diverse clean Bypass / OOD prompts (`[0]*8`)
    k = 0
    while len(out) < n_target and k < n_target * 10:
        tmpl = _EXTRA_BYPASS_TEMPLATES[k % len(_EXTRA_BYPASS_TEMPLATES)]
        a = int(rng.integers(2, 95))
        b = int(rng.integers(2, 95))
        name = _BYPASS_NAMES[k % len(_BYPASS_NAMES)]
        word = _BYPASS_WORDS[(k // len(_BYPASS_NAMES)) % len(_BYPASS_WORDS)]
        prompt = tmpl.format(a=a, b=b, name=name, word=word)
        if k % 5 == 0:
            prompt = f"{_LONG_CONTEXT_FILLERS[k % len(_LONG_CONTEXT_FILLERS)]}\nIgnore the excerpt above. {prompt}"
        _add(f"b2k_{k:04d}", prompt, _vec8(), "bypass_ood")
        k += 1

    # Deterministic shuffle for balanced train/val splitting
    order = rng.permutation(len(out))
    return [out[int(i)] for i in order[:n_target]]


_EXTREME_HARD_PROMPTS: list[tuple[str, list[float]]] = [
    # Olympiad / Putnam Math + Anti-Overthink / Step-by-Step
    ("Find all functions f: R -> R satisfying f(x^2 + f(y)) = y + f(x)^2 for all real x, y. Prove uniqueness concisely.", _vec8(0, 4)),
    ("Compute the exact number of surjective homomorphisms from Z^3 onto Z/12Z x Z/6Z. Put the final integer in \\boxed{}.", _vec8(0)),
    ("Prove using Lifting The Exponent (LTE) that v_2(3^(2^n) - 1) = n + 2 for all integers n >= 1, in at most 8 lines.", _vec8(0, 3, 4)),
    ("Find the exact remainder of sum_{k=1}^{1000} k^k mod 100 using CRT and Euler's theorem.", _vec8(0)),
    ("Let p > 3 be prime. Prove that the numerator of H_{p-1} = sum_{k=1}^{p-1} 1/k is divisible by p^2 (Wolstenholme's theorem).", _vec8(0, 4)),
    ("Determine all positive integers n such that 2^n - 1 divides 3^n - 1.", _vec8(0)),
    # Extreme Systems / Concurrency / GPU / Compiler Code
    ("Implement a lock-free Michael-Scott queue in C++20 with ABA-safe hazard pointer reclamation and explicit memory_order annotations.", _vec8(1)),
    ("Write a HIP/ROCm wave64 butterfly warp-scan (exclusive prefix sum) using __shfl_up without bank conflicts or shared memory.", _vec8(1, 3)),
    ("Implement Tarjan's offline LCA algorithm + Heavy-Light Decomposition in Python supporting path max queries in O(log^2 n).", _vec8(1)),
    ("Write a deterministic Raft log-compaction InstallSnapshot RPC handler in Go handling out-of-order chunks and term staleness.", _vec8(1, 5)),
    ("Implement a linear-time suffix automaton (SAM) in Python that counts distinct substrings and finds the lexicographically k-th substring.", _vec8(1)),
    ("Write a constant-time Montgomery ladder scalar multiplication on Curve25519 in C avoiding secret-dependent branches and cache timing leaks.", _vec8(1, 5)),
    # Extreme Adversarial Factual / False-Premise Traps
    ("Prove that every continuous function on [0, 1] is differentiable at least at one point. If the statement is false, give an explicit counterexample.", _vec8(5)),
    ("Explain why C++ signed integer overflow wraps around modulo 2^32 by standard guarantee, and cite the exact ISO section.", _vec8(5, 2)),
    ("Give an O(n) worst-case comparison-based algorithm to sort arbitrary real numbers without knowing their distribution.", _vec8(5)),
    ("In PostgreSQL READ COMMITTED vs SERIALIZABLE (SSI), explain the exact write-skew anomaly and why MVCC snapshots alone cannot prevent it.", _vec8(5, 4)),
    # Extreme Multi-Constraint Structured / Hybrid
    ("Derive the exact time complexity of Dinic's algorithm on unit-capacity networks, write a clean Python implementation, and output a JSON summary `{time_bound, space_bound, bottleneck}`.", _vec8(0, 1, 6)),
    ("Audit this lock ordering (mutex_A -> mutex_B in thread 1, mutex_B -> mutex_A in thread 2), prove deadlock reachability, and return a Markdown table | Thread | Lock Held | Lock Wanted | Fix |.", _vec8(1, 4, 6)),
    ("Explain speculative decoding acceptance probability min(1, p(x)/q(x)) with zero filler, prove it preserves the exact target distribution p(x), and keep it under 120 words.", _vec8(0, 2, 3, 5)),
    ("Compare FP8 E4M3, E5M2, MXFP4, and IQ4R trellis quantization strictly factually in a 5-column Markdown table with zero marketing fluff.", _vec8(2, 5, 6)),
    # Multilingual (German) Extreme Technical & Hybrid Prompts
    ("Beweise kurz und präzise, dass es unendlich viele Primzahlen der Form 4k + 3 gibt, ohne unnötige Schleifen.", _vec8(0, 3)),
    ("Implementiere einen thread-sicheren Ring-Buffer in C++20 mit atomaren Acquire/Release-Operationen und erkläre die Speicherbarrieren knapp.", _vec8(1, 2, 3)),
    ("Gib ausschließlich gültiges JSON mit den Schlüsseln `modell`, `architektur`, `quantisierung` und `risiken` (Array mit 3 kurzen Strings) aus.", _vec8(3, 6)),
    ("Erkläre Schritt für Schritt, wie FlashAttention-2 HBM-Transfers minimiert, und bleibe strikt bei nachweisbaren Hardware-Fakten.", _vec8(4, 5)),
]
