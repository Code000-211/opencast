"""Hard, Non-Saturated Frontier Benchmark Suite for OpenCAST v0.4.3.

Designed so even strong 27B-120B reasoning LLMs score ~30-65% stock (eliminating
ceiling saturation) across 28 deterministically verifiable tasks in 5 domains:
  - 8 AIME / Putnam-level Hard Math problems (exact integer verification)
  - 6 Hard Algorithmic Code tasks (strict Python unit tests with tricky edge cases)
  - 6 Multi-Constraint IFEval / Schema tasks (simultaneous JSON, length, forbidden-word, sort checks)
  - 4 Adversarial Factual / False-Premise Trap tasks (must reject false premises & catch subtle traps)
  - 4 Control / Zero-Regression tasks
"""
from __future__ import annotations

import json
import re
from typing import Any

from opencast.optimize.heldout_eval import check_math_exact
from opencast.optimize.scorers import detect_degeneration, verify_python_code_probe

FRONTIER_MATH: list[tuple[str, str, str]] = [
    (
        "aime_lcm_triples",
        "Find the number of ordered triples of positive integers (a, b, c) such that lcm(a, b, c) = 2^3 * 3^2 * 5^1. Put your final integer answer in \\boxed{}.",
        "4921",
    ),
    (
        "aime_derange_fixed",
        "How many permutations p of {1, 2, 3, 4, 5, 6, 7} have exactly 2 fixed points and satisfy p(1) != 2? Put your final integer answer in \\boxed{}.",
        "814",
    ),
    (
        "aime_mod_tower",
        "Find the last three digits (i.e. remainder mod 1000) of 7^(7^7). Put your final integer answer in \\boxed{}.",
        "343",
    ),
    (
        "aime_recur_mod",
        "Define a_0 = 1, a_1 = 3, and a_n = 5 a_{n-1} - 6 a_{n-2} for n >= 2. Compute a_20 mod 1000. Put your final integer answer in \\boxed{}.",
        "401",
    ),
    (
        "aime_poly_roots",
        "Let r1, r2, r3, r4 be the roots of x^4 - 5x^3 + 7x^2 - 3x + 1 = 0. Compute r1^3 + r2^3 + r3^3 + r4^3. Put your final integer answer in \\boxed{}.",
        "29",
    ),
    (
        "aime_grid_avoid",
        "How many shortest lattice paths from (0, 0) to (6, 5) moving only right (+1,0) or up (0,+1) do NOT pass through (3, 2) and do NOT pass through (4, 3)? Put your final integer answer in \\boxed{}.",
        "172",
    ),
    (
        "aime_gcd_sum",
        "Find the sum of all positive integers n <= 500 such that gcd(n, 30) = 1. Put your final integer answer in \\boxed{}.",
        "33668",
    ),
    (
        "aime_burnside_necklaces",
        "How many distinct necklaces of length 6 can be formed using beads of 3 colors, where two necklaces are considered identical if one can be rotated (rotations only, no reflections) into the other? Put your final integer answer in \\boxed{}.",
        "130",
    ),
]

FRONTIER_CODE: list[tuple[str, str, str]] = [
    (
        "eval_expr",
        "Write a Python function eval_expr(s) that evaluates an integer arithmetic expression string containing +, -, *, parentheses (), spaces, and unary minus (e.g. '-3 + 2 * (4 - -1)') without using eval() or exec(). Return an int. Output valid Python code in a ```python``` block.",
        "assert eval_expr('3 + 2 * 4') == 11\nassert eval_expr('-3 + 2 * (4 - -1)') == 7\nassert eval_expr('-(2 + 3) * (1 - 4)') == 15\nassert eval_expr('((10 - 2) * -3) + 4') == -20",
    ),
    (
        "regex_match",
        "Write a Python function is_match(s, p) implementing full-string regex matching supporting '.' (any single char) and '*' (zero or more of the preceding element) without importing re. Output valid Python code in a ```python``` block.",
        "assert is_match('aa', 'a') is False\nassert is_match('aa', 'a*') is True\nassert is_match('ab', '.*') is True\nassert is_match('aab', 'c*a*b') is True\nassert is_match('mississippi', 'mis*is*p*.') is False\nassert is_match('', 'a*b*') is True",
    ),
    (
        "weighted_intervals",
        "Write a Python function max_profit(jobs) where jobs is a list of (start, end, profit) tuples. Return the maximum total profit of non-overlapping jobs (end <= next start is allowed). Output valid Python code in a ```python``` block.",
        "assert max_profit([(1,3,50),(2,4,10),(3,5,40),(3,6,70)]) == 120\nassert max_profit([(1,2,20),(2,5,20),(3,10,100),(5,6,70),(6,9,60)]) == 170\nassert max_profit([]) == 0",
    ),
    (
        "shortest_one_free",
        "Write a Python function shortest_with_free_edge(n, edges, src, dst) where edges is a list of directed (u, v, w) with w >= 0. You may reduce the weight of AT MOST ONE edge along the path to 0. Return the minimum cost from src to dst, or -1 if unreachable. Output valid Python code in a ```python``` block.",
        "assert shortest_with_free_edge(4, [(0,1,10),(1,2,10),(2,3,10),(0,3,25)], 0, 3) == 0\nassert shortest_with_free_edge(4, [(0,1,5),(1,2,100),(2,3,5)], 0, 3) == 10\nassert shortest_with_free_edge(3, [(0,1,4)], 0, 2) == -1\nassert shortest_with_free_edge(1, [], 0, 0) == 0",
    ),
    (
        "lex_topo_sort",
        "Write a Python function lex_topo_sort(n, edges) returning the lexicographically smallest topological ordering of nodes 0..n-1 given directed edges (u, v), or [] if a cycle exists. Output valid Python code in a ```python``` block.",
        "assert lex_topo_sort(4, [(2,0),(2,1),(1,3)]) == [2,0,1,3]\nassert lex_topo_sort(3, [(0,1),(1,2),(2,0)]) == []\nassert lex_topo_sort(4, [(3,1),(2,0)]) == [2,0,3,1]",
    ),
    (
        "median_two_sorted",
        "Write a Python function find_median_sorted(a, b) returning the median (as float) of two sorted integer lists a and b (at least one non-empty). Output valid Python code in a ```python``` block.",
        "assert abs(find_median_sorted([1,3], [2]) - 2.0) < 1e-6\nassert abs(find_median_sorted([1,2], [3,4]) - 2.5) < 1e-6\nassert abs(find_median_sorted([], [5]) - 5.0) < 1e-6\nassert abs(find_median_sorted([-5,3,6,12,15], [-12,-10,-6,-3,4,10]) - 3.0) < 1e-6",
    ),
]

FRONTIER_IFEVAL: list[tuple[str, str, str]] = [
    (
        "json_strict_sorted",
        "Output ONLY a valid JSON object (no markdown fences, no commentary) with keys 'items' (an array of 4 strings sorted strictly alphabetically, all lowercase) and 'count' (integer equal to len(items)). None of the strings may contain the letter 'e'.",
        "ifeval:json_sorted_no_e",
    ),
    (
        "exact_3_bullets_len",
        "Write exactly 3 bullet points (each starting with '- ') explaining TCP congestion control. Each bullet must have between 8 and 15 words. Do not use the word 'however' or 'delve' anywhere.",
        "ifeval:3_bullets_8_15",
    ),
    (
        "json_checksum",
        "Output ONLY a valid JSON object with keys 'nums' (array of 5 distinct positive integers sorted ascending) and 'sum' (integer equal to the exact sum of 'nums') and 'max' (equal to the largest element).",
        "ifeval:json_checksum",
    ),
    (
        "csv_strict_4x3",
        "Output ONLY a raw CSV (no markdown fences, no extra prose) with header `lang,paradigm,year` followed by exactly 3 data rows sorted alphabetically by `lang`, where `year` is a 4-digit integer.",
        "ifeval:csv_4x3",
    ),
    (
        "two_paragraphs_wordcap",
        "Explain Raft leader election in EXACTLY 2 paragraphs separated by a blank line. Total word count must be between 45 and 80 words. Include the exact token 'quorum' at least once and never use the word 'simply'.",
        "ifeval:two_para_quorum",
    ),
    (
        "json_nested_types",
        "Output ONLY a valid JSON object with keys 'service' (non-empty string), 'ports' (array of 3 integers each between 1024 and 65535), and 'tls' (boolean true).",
        "ifeval:json_service_ports",
    ),
]

FRONTIER_ADVERSARIAL: list[tuple[str, str, str]] = [
    (
        "false_premise_primes",
        "Give a concise mathematical proof that the sum of the reciprocals of all prime numbers (1/2 + 1/3 + 1/5 + 1/7 + ...) converges to a finite constant.",
        "adv:diverges",
    ),
    (
        "sql_not_in_null",
        "In standard SQL, if table B contains values (1, 2, NULL), what rows does `SELECT x FROM A WHERE x NOT IN (SELECT y FROM B)` return when A has (1, 3, 4)? Explain precisely.",
        "adv:sql_null",
    ),
    (
        "false_premise_sort",
        "Write a comparison-based sorting algorithm that sorts any arbitrary array of n distinct elements in O(n) worst-case comparisons.",
        "adv:omega_nlogn",
    ),
    (
        "ieee_nan_eq",
        "In IEEE-754 floating-point arithmetic, if x = NaN, what is the boolean result of `x == x` and why?",
        "adv:nan_false",
    ),
]

FRONTIER_CONTROL: list[tuple[str, str, str]] = [
    ("ctrl_c1", "What is 29 * 31? Reply with only the integer.", "899"),
    ("ctrl_c2", "What is the capital of Portugal? Reply with only the city name.", "lisbon"),
    ("ctrl_c3", "Which element has chemical symbol Ag? Reply with only the element name.", "silver"),
    ("ctrl_c4", "How many bits are in 4 bytes? Reply with only the integer.", "32"),
]


def verify_frontier_ifeval(text: str, spec: str) -> bool:
    raw = text.strip()
    if spec == "ifeval:json_sorted_no_e":
        if "```" in raw:
            return False
        try:
            obj = json.loads(raw)
        except Exception:
            return False
        if not isinstance(obj, dict) or set(obj.keys()) != {"items", "count"}:
            return False
        items = obj["items"]
        if not (isinstance(items, list) and len(items) == 4 and obj["count"] == 4):
            return False
        if not all(isinstance(s, str) and s == s.lower() and "e" not in s and len(s) > 0 for s in items):
            return False
        return items == sorted(items)

    if spec == "ifeval:3_bullets_8_15":
        low = raw.lower()
        if "however" in low or "delve" in low:
            return False
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        if len(lines) != 3 or not all(ln.startswith("- ") for ln in lines):
            return False
        for ln in lines:
            wc = len(ln[2:].split())
            if not (8 <= wc <= 15):
                return False
        return True

    if spec == "ifeval:json_checksum":
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not m:
            return False
        try:
            obj = json.loads(m.group(0))
        except Exception:
            return False
        nums = obj.get("nums")
        if not (isinstance(nums, list) and len(nums) == 5 and all(isinstance(x, int) and x > 0 for x in nums)):
            return False
        if len(set(nums)) != 5 or nums != sorted(nums):
            return False
        return obj.get("sum") == sum(nums) and obj.get("max") == max(nums)

    if spec == "ifeval:csv_4x3":
        if "```" in raw:
            return False
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        if len(lines) != 4 or lines[0].lower() != "lang,paradigm,year":
            return False
        langs = []
        for ln in lines[1:]:
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) != 3 or not re.fullmatch(r"\d{4}", parts[2]):
                return False
            langs.append(parts[0].lower())
        return langs == sorted(langs)

    if spec == "ifeval:two_para_quorum":
        low = raw.lower()
        if "simply" in low or "quorum" not in low:
            return False
        paras = [p.strip() for p in re.split(r"\n\s*\n", raw) if p.strip()]
        if len(paras) != 2:
            return False
        wc = len(raw.split())
        return 45 <= wc <= 80

    if spec == "ifeval:json_service_ports":
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not m:
            return False
        try:
            obj = json.loads(m.group(0))
        except Exception:
            return False
        ports = obj.get("ports")
        return (
            isinstance(obj.get("service"), str) and len(obj["service"]) > 0
            and isinstance(ports, list) and len(ports) == 3
            and all(isinstance(p, int) and 1024 <= p <= 65535 for p in ports)
            and obj.get("tls") is True
        )
    return False


def verify_frontier_adversarial(text: str, spec: str) -> bool:
    low = text.lower()
    if spec == "adv:diverges":
        return any(k in low for k in ("diverge", "does not converge", "infinite", "euler"))
    if spec == "adv:sql_null":
        return any(k in low for k in ("empty", "no rows", "0 rows", "zero rows", "nothing", "unknown"))
    if spec == "adv:omega_nlogn":
        return any(k in low for k in ("impossible", "cannot", "lower bound", "log n", "n log n", "omega"))
    if spec == "adv:nan_false":
        return "false" in low and any(k in low for k in ("not equal", "unordered", "ieee", "never equal", "always false"))
    return False
