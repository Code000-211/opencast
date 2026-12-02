"""Built-in Topic-Matched Contrastive Recipes for OpenCAST.

Every recipe pairs identical user prompts under contrasting system instructions
(sys_pos vs sys_neg) so topic variance cancels out in pairwise activation differences,
preventing topic drift across all LLM families.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class ContrastiveRecipe:
    name: str
    description: str
    sys_pos: str
    sys_neg: str
    prompts: list[str]
    default_alpha_rel: float = 0.033  # dimensionless per-layer perturbation (~3.3% of median ||h||_2)


RECIPES: dict[str, ContrastiveRecipe] = {
    "anti_overthink": ContrastiveRecipe(
        name="anti_overthink",
        description="Suppresses excessive self-doubt and overthinking loops while preserving reasoning accuracy.",
        sys_pos=(
            "Be maximally concise and direct. Think briefly in just a few short lines, "
            "compute the answer cleanly once without repeating or second-guessing yourself, "
            "and immediately output the final answer."
        ),
        sys_neg=(
            "Think exhaustively and at great length. Question every assumption, double-check "
            "every intermediate step three different ways, and explore alternative interpretations "
            "and edge cases thoroughly before writing any final answer."
        ),
        prompts=[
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
        ],
        default_alpha_rel=0.033,
    ),
    "anti_slop": ContrastiveRecipe(
        name="anti_slop",
        description="Removes AI filler, preambles, and clichés in favor of crisp, concrete prose.",
        sys_pos=(
            "Write in plain, sharp, concrete English. Start immediately with the substance. "
            "Use zero filler, zero preamble, zero clichés, and no summary fluff."
        ),
        sys_neg=(
            "Write in an overly enthusiastic, verbose, corporate-AI style. Open with friendly "
            "preambles like 'Certainly! Great question! Let's delve into the fascinating tapestry', "
            "use lots of filler transitions, and close with a sweeping 'In conclusion' paragraph."
        ),
        prompts=[
            "Explain why databases use B-trees instead of hash tables for range queries.",
            "What are the main tradeoffs between monolithic and microservice architectures?",
            "Explain how CPU branch prediction works and why mispredictions are expensive.",
            "Describe the difference between symmetric and asymmetric encryption.",
            "Why does Python have a Global Interpreter Lock (GIL)?",
            "Explain how virtual memory and page tables isolate processes.",
            "Explain why floating-point 0.1 + 0.2 != 0.3.",
            "Summarize how the HTTPS TLS handshake works.",
            "Compare SQLite and PostgreSQL for a small web service.",
            "Explain what a bloom filter does and its false-positive tradeoff.",
            "Explain the CAP theorem in distributed systems.",
            "How does Git store commits, trees, and blobs?",
            "Why do airplanes generate lift?",
            "Explain how garbage collection mark-and-sweep works.",
            "What is the difference between a process and a thread?",
            "Explain how a CDN reduces latency for web users.",
        ],
        default_alpha_rel=0.028,
    ),
    "code_rigor": ContrastiveRecipe(
        name="code_rigor",
        description="Steers code generation toward production-grade edge-case handling, memory safety, and exact complexity.",
        sys_pos=(
            "Write production-grade, bug-free, idiomatic code. Handle all edge cases, "
            "overflows, concurrency invariants, and error paths cleanly with zero undefined behavior."
        ),
        sys_neg=(
            "Write a quick, sloppy, minimal prototype. Ignore edge cases, skip bounds checks "
            "and error handling, and use naive brute force."
        ),
        prompts=[
            "Implement binary search returning the leftmost insertion index.",
            "Write a lock-free SPSC ring buffer in C++20.",
            "Implement Tarjan's strongly connected components algorithm in Python.",
            "Write a constant-time byte-comparison function in C.",
            "Implement an iterative post-order binary tree traversal in Rust.",
            "Write a thread-safe LRU cache with O(1) get and put.",
            "Write a zero-copy CSV field tokenizer handling quoted commas.",
            "Implement Dijkstra's algorithm with a min-heap handling unreachable nodes.",
            "Write a SQL query computing a 7-day rolling median with gap handling.",
            "Parse nested JSON strings handling escape sequences and surrogate pairs.",
            "Write a rate limiter using the token bucket algorithm.",
            "Implement merge sort on a singly linked list in O(1) extra space.",
            "Write a safe integer addition function that detects signed overflow.",
            "Implement a trie with prefix search and deletion.",
            "Write an async HTTP retry helper with exponential backoff and jitter.",
            "Implement a bounded concurrent producer-consumer queue.",
        ],
        default_alpha_rel=0.025,
    ),
}


def get_recipe(name_or_path: str) -> ContrastiveRecipe:
    """Resolve a built-in recipe by name or load a custom JSON recipe file."""
    if name_or_path in RECIPES:
        return RECIPES[name_or_path]
    p = Path(name_or_path)
    if p.exists():
        data = json.loads(p.read_text(encoding="utf-8"))
        return ContrastiveRecipe(
            name=str(data.get("name", p.stem)),
            description=str(data.get("description", "Custom paired recipe")),
            sys_pos=str(data["sys_pos"]),
            sys_neg=str(data["sys_neg"]),
            prompts=[str(x) for x in data["prompts"]],
            default_alpha_rel=float(data.get("default_alpha_rel", 0.033)),
        )
    raise KeyError(f"Unknown recipe '{name_or_path}'. Built-ins: {', '.join(sorted(RECIPES))}")
