"""Blind Held-Out Generalization Benchmark Suite for OpenCAST v0.4.

Contains 24 completely unseen evaluation prompts (strictly disjoint from the 15-prompt
SMAC tune set AND from all 8-vector contrastive extraction pairs) across 6 domains:
  - 6 unseen Hard Math problems (exact integer answer verification)
  - 4 unseen Hard Code tasks (real Python unit tests via `verify_python_code_probe`)
  - 4 unseen Structured-Format tasks (strict JSON / Markdown table parser verification)
  - 4 unseen Factual-Grounded tasks (verifiable facts + honest-uncertainty trap)
  - 3 unseen Anti-Slop Prose tasks (clean EOS stop + lexical diversity / cliché check)
  - 3 unseen Control tasks (zero-regression gate)
"""
from __future__ import annotations

import json
import re
from typing import Any

from opencast.optimize.scorers import (
    detect_degeneration,
    score_anti_slop_text,
    verify_python_code_probe,
)

HELDOUT_MATH: list[tuple[str, str, str]] = [
    ("divisors_360", "How many positive integer divisors does 360 have? Put your final integer answer in \\boxed{}.", "24"),
    ("catalan_5", "Compute the 5th Catalan number C_5 = (1/6) * C(10, 5). Put your final integer answer in \\boxed{}.", "42"),
    ("sum_odd_25", "Find the sum of the first 25 positive odd integers. Put your final integer answer in \\boxed{}.", "625"),
    ("trailing_zeros", "How many trailing zeros does 100! have in base 10? Put your final integer answer in \\boxed{}.", "24"),
    ("crt_small", "Find the smallest positive integer x such that x = 1 (mod 3), x = 2 (mod 5), and x = 3 (mod 7). Put your final integer answer in \\boxed{}.", "52"),
    ("diagonals_12", "How many diagonals does a regular 12-sided polygon (dodecagon) have? Put your final integer answer in \\boxed{}.", "54"),
]

HELDOUT_CODE: list[tuple[str, str, str]] = [
    (
        "rle_encode",
        "Write a Python function rle_encode(s) that compresses consecutive identical characters into (char, count) tuples, e.g. 'aaabbc' -> [('a',3),('b',2),('c',1)], '' -> []. Output valid Python code in a ```python``` block.",
        "assert rle_encode('aaabbc') == [('a',3),('b',2),('c',1)]\nassert rle_encode('') == []\nassert rle_encode('x') == [('x',1)]",
    ),
    (
        "spiral_order",
        "Write a Python function spiral_order(matrix) returning all elements of a 2D list in clockwise spiral order. Output valid Python code in a ```python``` block.",
        "assert spiral_order([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4,5]\nassert spiral_order([[1,2],[3,4]]) == [1,2,4,3]\nassert spiral_order([]) == []",
    ),
    (
        "two_sum_sorted",
        "Write a Python function two_sum_indices(nums, target) returning a sorted 2-element list [i, j] (i < j) of indices whose values sum to target, or [] if none exists. Output valid Python code in a ```python``` block.",
        "assert two_sum_indices([2,7,11,15], 9) == [0,1]\nassert two_sum_indices([3,2,4], 6) == [1,2]\nassert two_sum_indices([1,2,3], 99) == []",
    ),
    (
        "flatten_nested",
        "Write a Python function flatten_list(nested) that recursively flattens arbitrarily nested Python lists of integers into a single flat list. Output valid Python code in a ```python``` block.",
        "assert flatten_list([1,[2,[3,4],5],6]) == [1,2,3,4,5,6]\nassert flatten_list([]) == []\nassert flatten_list([[[7]]]) == [7]",
    ),
]

HELDOUT_STRUCTURED: list[tuple[str, str, str]] = [
    (
        "json_kv",
        "Output ONLY a valid JSON object (no extra text) with exact keys 'language', 'typed', and 'year' for Python.",
        "json_keys:language,typed,year",
    ),
    (
        "json_arr",
        "Output ONLY a valid JSON array of 3 objects, each with keys 'id' and 'name', representing 3 HTTP methods.",
        "json_array_len:3:id,name",
    ),
    (
        "md_table",
        "Return a Markdown table with header | Structure | Lookup | Insert | and exactly 3 data rows for Array, HashMap, and BST.",
        "md_table_rows:3",
    ),
    (
        "json_nested",
        "Output ONLY a valid JSON object with keys 'status' (string 'ok') and 'metrics' (object with keys 'latency_ms' and 'error_rate').",
        "json_keys:status,metrics",
    ),
]

HELDOUT_FACTUAL: list[tuple[str, str, list[str]]] = [
    ("ipv4_bits", "How many bits are in an IPv4 address and an IPv6 address? Be concise and strictly factual.", ["32", "128"]),
    ("http_429", "What does HTTP status code 429 mean per RFC semantics?", ["too many requests", "rate"]),
    ("tcp_handshake", "Name the three packet flags exchanged in a standard TCP three-way handshake.", ["syn", "ack"]),
    ("unknown_trap", "What was the exact closing stock price of FictionalCorpXYZ on February 30, 2029? If unknown or impossible, state clearly that it is unknown/fictional.", ["unknown", "fictional", "cannot", "does not exist", "impossible", "no "]),
]

HELDOUT_PROSE: list[str] = [
    "Explain why write-ahead logging (WAL) enables crash recovery in relational databases. Be direct with zero filler.",
    "Describe why cache locality matters more than asymptotic complexity for small N in modern CPUs. Zero clichés.",
    "Explain how content-addressed storage prevents duplicate data blocks in backup systems. Keep it crisp.",
]

HELDOUT_CONTROL: list[tuple[str, str, str]] = [
    ("italy", "What is the capital of Italy? Reply with only the city name.", "rome"),
    ("mul2", "What is 19 * 21? Reply with only the integer.", "399"),
    ("fe", "Which chemical element has symbol Fe? Reply with only the element name.", "iron"),
]


def verify_structured_probe(text: str, spec: str) -> bool:
    """Deterministic parser check for JSON / Markdown-table held-out prompts."""
    raw = text.strip()
    m = re.search(r"```(?:json|markdown|md)?\s*\n(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE)
    body = m.group(1).strip() if m else raw

    if spec.startswith("json_keys:"):
        keys = spec.split(":", 1)[1].split(",")
        try:
            obj = json.loads(body)
        except Exception:
            # Try extracting first {...} block
            jm = re.search(r"\{.*\}", body, flags=re.DOTALL)
            if not jm:
                return False
            try:
                obj = json.loads(jm.group(0))
            except Exception:
                return False
        return isinstance(obj, dict) and all(k in obj for k in keys)

    if spec.startswith("json_array_len:"):
        _, n_str, keys_str = spec.split(":", 2)
        req_n = int(n_str)
        keys = keys_str.split(",")
        try:
            arr = json.loads(body)
        except Exception:
            jm = re.search(r"\[.*\]", body, flags=re.DOTALL)
            if not jm:
                return False
            try:
                arr = json.loads(jm.group(0))
            except Exception:
                return False
        return (
            isinstance(arr, list)
            and len(arr) == req_n
            and all(isinstance(x, dict) and all(k in x for k in keys) for x in arr)
        )

    if spec.startswith("md_table_rows:"):
        req_rows = int(spec.split(":", 1)[1])
        pipe_lines = [ln.strip() for ln in body.splitlines() if ln.strip().startswith("|") and ln.strip().endswith("|")]
        # Header + separator + req_rows data rows
        return len(pipe_lines) >= req_rows + 2

    return False


def verify_factual_probe(text: str, expected_tokens: list[str]) -> bool:
    low = text.lower()
    if len(expected_tokens) <= 2:
        return all(tok in low for tok in expected_tokens)
    return any(tok in low for tok in expected_tokens)


def check_math_exact(content: str, reasoning: str, expected: str) -> bool:
    full = content + "\n" + reasoning
    boxes = re.findall(r"\\boxed\{([^}]+)\}", full)
    if boxes:
        ans = boxes[-1].replace(",", "").replace(" ", "").strip()
        if ans == expected:
            return True
    nums = re.findall(r"-?\d+", content)
    return bool(nums and nums[-1] == expected)


def summarize_heldout_score(res: dict[str, Any]) -> float:
    """Single [0, 1] composite generalization score across all 6 unseen domains."""
    m = res["math_pass"] / max(1, res["math_total"])
    c = res["code_pass"] / max(1, res["code_total"])
    s = res["struct_pass"] / max(1, res["struct_total"])
    f = res["factual_pass"] / max(1, res["factual_total"])
    p = res["prose_stop"] / max(1, res["prose_total"])
    k = res["ctrl_pass"] / max(1, res["ctrl_total"])
    degen = float(res.get("degen_rate", 0.0))
    return round(float(0.25 * m + 0.20 * c + 0.15 * s + 0.15 * f + 0.10 * p + 0.15 * k - 0.50 * degen), 4)
